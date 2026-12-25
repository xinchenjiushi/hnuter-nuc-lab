"""Exercise the hardware entry point without ROS, DDS, a serial port or PX4.

The fake transport records output and delivers input through the subscriptions
created by the controller. The normal control and allocation math still runs.
"""
import math
import os
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace as Msg
from unittest.mock import Mock

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
MOTORS = '/fmu/in/actuator_motors'
SERVOS = '/fmu/in/actuator_servos'
HEARTBEAT = '/fmu/in/offboard_control_mode'


class Bus:
    def __init__(self):
        self.published = {}
        self.subscribers = {}
        self.timers = []
        self.now = 10.
        self.stamp = 1_000_000

    def advance(self, seconds=.02):
        self.now += seconds
        self.stamp += round(seconds * 1e6)

    def send(self, message_type, **fields):
        self.subscribers[message_type](Msg(timestamp=self.stamp, **fields))

    def control_mode(self, *, armed=True, offboard=True):
        self.send('VehicleControlMode', flag_armed=armed, flag_control_offboard_enabled=offboard)

    def pilot(self, *, armed=True, offboard=True):
        self.send('VehicleStatus', arming_state=2 if armed else 1, nav_state=14 if offboard else 2)
        self.control_mode(armed=armed, offboard=offboard)

    def state(self, *, ned=(2., 3., -4.), roll_deg=0., valid=True, rates=(0., 0., 0.)):
        self.advance()
        half = math.radians(roll_deg) / 2.
        self.send('VehicleLocalPosition', timestamp_sample=self.stamp,
                  xy_valid=valid, z_valid=True, v_xy_valid=True, v_z_valid=True,
                  x=ned[0], y=ned[1], z=ned[2], vx=0., vy=0., vz=0.,
                  ax=0., ay=0., az=0.)
        self.send('VehicleAngularVelocity', timestamp_sample=self.stamp, xyz=list(rates))
        self.send('VehicleAttitude', timestamp_sample=self.stamp,
                  q=[math.cos(half), math.sin(half), 0., 0.])
        self.node._state_control_tick()

    def engage(self, **pose):
        self.state(**pose)
        self.pilot(offboard=False)
        self.node.offboard_startup_tick()
        self.advance()
        self.pilot()
        assert self.node._hardware_control_active and not self.node._hardware_fault
        self.state(**pose)
        assert self.published[MOTORS] and self.published[SERVOS]

    def clear(self):
        for messages in self.published.values():
            messages.clear()

    def assert_stopped(self):
        self.node.offboard_startup_tick()
        assert self.node._hardware_fault and not self.node._hardware_control_active
        for topic in (MOTORS, SERVOS, HEARTBEAT):
            assert not self.published[topic], topic


def install_fakes(monkeypatch, bus):
    def module(name, **attributes):
        obj = ModuleType(name)
        vars(obj).update(attributes)
        monkeypatch.setitem(sys.modules, name, obj)
        if '.' in name:
            parent, child = name.rsplit('.', 1)
            setattr(sys.modules[parent], child, obj)
        return obj

    class Node:
        def __init__(self, name, **kw):
            self.name = name
            self.logger = Mock()

        def get_logger(self):
            return self.logger

        def get_clock(self):
            return Msg(now=lambda: Msg(nanoseconds=round(bus.now * 1e9)))

        def create_publisher(self, msg_type, topic, qos, **kw):
            # Fail on creation, even if the mode request would be sent later.
            assert msg_type.__name__ != 'VehicleCommand'
            assert topic != '/fmu/in/vehicle_command'
            return Msg(publish=bus.published.setdefault(topic, []).append)

        def create_subscription(self, msg_type, topic, callback, qos, **kw):
            bus.subscribers[msg_type.__name__] = callback
            return Msg(topic=topic, callback=callback)

        def create_timer(self, period, callback, **kw):
            bus.timers.append((period, callback))
            return Mock()

        def destroy_node(self):
            pass

    def forbidden(*args, **kw):
        raise AssertionError('the offline test must never start ROS or an executor')

    module('rclpy', init=forbidden, spin=forbidden)
    module('rclpy.node', Node=Node)
    module('rclpy.executors', SingleThreadedExecutor=forbidden)
    policy = Msg(BEST_EFFORT=1, RELIABLE=2, KEEP_LAST=3, VOLATILE=4, TRANSIENT_LOCAL=5)
    module('rclpy.qos', QoSProfile=Msg, ReliabilityPolicy=policy, HistoryPolicy=policy,
           DurabilityPolicy=policy)
    module('std_msgs')
    module('std_msgs.msg', Float64=Msg)
    module('sensor_msgs')
    module('sensor_msgs.msg', JointState=Msg)
    module('px4_msgs')
    names = ('VehicleLocalPosition VehicleAttitude VehicleAngularVelocity ActuatorMotors '
             'ActuatorServos VehicleCommand VehicleCommandAck OffboardControlMode '
             'TrajectorySetpoint VehicleControlMode VehicleLandDetected VehicleStatus '
             'VehicleThrustSetpoint VehicleTorqueSetpoint ManualControlSetpoint RcChannels '
             'DebugVect').split()
    msgs = module('px4_msgs.msg', **{name: type(name, (Msg,), {}) for name in names})
    msgs.ManualControlSetpoint.SOURCE_RC = 1
    msgs.VehicleStatus.ARMING_STATE_ARMED = 2
    msgs.VehicleStatus.NAVIGATION_STATE_OFFBOARD = 14
    msgs.ActuatorMotors.reversible_flags = 0
    msgs.ActuatorMotors.timestamp_sample = msgs.ActuatorServos.timestamp_sample = 0
    for key in ('position', 'velocity', 'acceleration', 'attitude', 'body_rate',
                'thrust_and_torque', 'direct_actuator'):
        setattr(msgs.OffboardControlMode, key, False)
    monkeypatch.setitem(sys.modules, 'pygame', None)


@pytest.fixture
def make_bus(monkeypatch, tmp_path):
    bus = Bus()
    install_fakes(monkeypatch, bus)
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith('HNUTER_'):
            monkeypatch.delenv(key)
    monkeypatch.setenv('HNUTER_LOG_DIR', str(tmp_path))
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path))
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    monkeypatch.delenv('ROS_STATIC_PEERS', raising=False)
    monkeypatch.delitem(sys.modules, 'drcda_offboard', raising=False)
    import drcda_offboard as hw
    assert Path(hw.__file__).resolve() == ROOT / 'drcda_offboard.py'
    monkeypatch.setattr(hw, 'KeyboardCommandReader', Mock(return_value=Msg(
        get_commands=Mock(return_value=[]), close=Mock())), raising=False)
    # The control clock advances only when the fixture delivers a sample.
    clock = Mock(wraps=time)
    clock.monotonic = lambda: bus.now
    monkeypatch.setattr(hw, 'time', clock)

    def create(**options):
        bus.node = hw.HnuterHardwareDRCDAV2Controller(**options)
        return bus

    try:
        yield create
    finally:
        if hasattr(bus, 'node'):
            bus.node.destroy_node()
        sys.modules.pop('drcda_offboard', None)


@pytest.fixture
def bus(make_bus):
    return make_bus()


def test_monitor_has_no_output_even_when_armed_and_offboard(make_bus):
    bus = make_bus(monitor=True)
    bus.state()
    bus.pilot()
    bus.state()
    bus.node.offboard_startup_tick()
    assert not bus.node._hardware_control_active
    assert not any(bus.published.values())


@pytest.mark.parametrize('armed,offboard', [(False, False), (False, True), (True, False)])
def test_standby_only_streams_direct_actuator_heartbeat(bus, armed, offboard):
    assert bus.node._output_enabled
    assert any(0. < period < .5 and f == bus.node.offboard_startup_tick for period, f in bus.timers)
    bus.node.offboard_startup_tick()
    bus.state()
    bus.pilot(armed=armed, offboard=offboard)
    bus.state()
    bus.node.offboard_startup_tick()
    assert not bus.node._hardware_control_active
    assert len(bus.published[HEARTBEAT]) >= 2
    for msg in bus.published[HEARTBEAT]:
        assert msg.direct_actuator and not any((msg.position, msg.velocity, msg.acceleration,
                                               msg.attitude, msg.body_rate, msg.thrust_and_torque))
    assert not any(messages for topic, messages in bus.published.items() if topic != HEARTBEAT)


def test_manual_entry_needs_no_rc_or_echo_or_level_attitude(bus):
    # No RC, readback, debug vector, ground clearance or actuator echo provided.
    bus.engage(roll_deg=40.)
    c = bus.node
    assert not c._tasks_enabled and c.keyboard is None
    np.testing.assert_allclose(c.target_position, [3., 2., 0.])
    np.testing.assert_allclose(c.target_attitude, [math.radians(40.), 0., np.pi / 2], atol=1e-8)
    assert c._z0 == 4.
    assert not c._hardware_fault and c.drcda.last_result.status == 'solved'
    assert c.drcda.last_result.iterations == 1
    assert not bus.published.get('/fmu/in/trajectory_setpoint')
    assert not bus.published.get('/fmu/in/vehicle_torque_setpoint')
    m, s = bus.published[MOTORS][-1], bus.published[SERVOS][-1]
    assert m.timestamp == s.timestamp and m.timestamp > 0
    assert m.reversible_flags == 16
    assert np.all((0 <= np.array(m.control[:4])) & (np.array(m.control[:4]) <= 1))
    assert np.max(m.control[:4]) > 0 and abs(m.control[4]) <= 1
    assert np.all(np.abs(s.control[:4]) <= 1)
    assert np.isnan(m.control[5:]).all() and np.isnan(s.control[4:]).all()


def test_valid_position_outputs_initialize_only_the_current_handover(bus):
    bus.state()
    bus.pilot(offboard=False)
    motors = [.56, .57, .58, .59, .12]
    servos = [.012, -.023, .034, -.045]
    bus.send('ActuatorMotors', reversible_flags=16, control=motors + [np.nan] * 7)
    bus.send('ActuatorServos', control=servos + [np.nan] * 4)
    assert not bus.published[MOTORS] and not bus.published[SERVOS]
    bus.advance()
    bus.pilot()
    np.testing.assert_allclose(bus.published[MOTORS][0].control[:5], motors)
    np.testing.assert_allclose(bus.published[SERVOS][0].control[:4], servos)
    bus.state()
    assert bus.node.drcda.last_result.status == 'solved'
    bus.advance()
    bus.pilot(offboard=False)
    bus.clear()
    bus.advance()
    bus.pilot()
    assert not bus.node._hardware_handover_snapshot_valid
    bus.state()
    assert not bus.node._hardware_fault and bus.published[MOTORS]


def test_rc_can_command_descent_relative_to_the_capture_height(bus):
    bus.engage()
    bus.send('ManualControlSetpoint', valid=True, data_source=1, roll=0., pitch=0.,
             yaw=0., throttle=-.8, aux1=0., aux2=0.)
    bus.state()
    assert bus.node.target_position[2] < 0. and bus.node.target_velocity[2] < 0.
    assert bus.node._hardware_control_active


def test_mapping_and_hardware_model_follow_commands_actually_sent(bus):
    bus.engage()
    c = bus.node
    motors, servos = [.28, .39, .51, .61, -.4], [.1, -.2, .3, -.4]
    c._publish_normalized_direct_actuator_setpoint(motors, servos)
    np.testing.assert_allclose(bus.published[MOTORS][-1].control[:5], motors)
    np.testing.assert_allclose(bus.published[SERVOS][-1].control[:4], servos)
    expected = [servos[1] * np.pi, servos[3] * np.pi / 2,
                servos[0] * np.pi, servos[2] * np.pi / 2]
    expected += [c._front_control_to_thrust(motors[i]) for i in [2, 3, 0, 1]]
    expected.append(c._tail_control_to_thrust(motors[4]))
    np.testing.assert_allclose(c.drcda.command, expected)
    assert expected[-1] < 0
    for x, pwm in [(-1., 500), (0., 1500), (1., 2500)]:
        assert c._normalized_servo_to_expected_pwm_us(x) == pwm
    assert c._secondary_joint_angle_to_normalized(np.pi / 2) == pytest.approx(1.)


@pytest.mark.parametrize('armed,offboard', [(True, False), (False, True)])
def test_pilot_exit_stops_commands_and_reentry_recaptures_pose(bus, armed, offboard):
    bus.engage()
    c = bus.node
    bus.clear()
    bus.advance()
    bus.pilot(armed=armed, offboard=offboard)
    bus.state(ned=(6., -5., -7.), roll_deg=-12.)
    c.offboard_startup_tick()
    assert not c._hardware_control_active and not c._hardware_fault
    assert not bus.published[MOTORS] and not bus.published[SERVOS]
    assert bus.published[HEARTBEAT]
    bus.advance()
    bus.pilot()
    bus.state(ned=(6., -5., -7.), roll_deg=-12.)
    assert c._hardware_control_active and not c._hardware_fault
    np.testing.assert_allclose(c.target_position, [-5., 6., 0.])
    np.testing.assert_allclose(c.target_attitude, [math.radians(-12.), 0., np.pi / 2], atol=1e-8)
    assert c._z0 == 7.
    assert bus.published[MOTORS] and bus.published[SERVOS]


def test_tasks_are_opt_in_and_cannot_resume_on_reentry(make_bus):
    bus = make_bus(tasks=True)
    c = bus.node
    assert c._tasks_enabled
    c.keyboard.get_commands.side_effect = [['3'], ['3']]
    c.poll_keyboard_commands()
    assert c.pending_auto_traj_mode is None
    bus.engage()
    c.poll_keyboard_commands()
    bus.state()
    assert c.auto_traj_mode == 'attitude'
    bus.advance()
    bus.pilot(offboard=False)
    bus.state()
    bus.advance()
    bus.pilot()
    assert c.pending_auto_traj_mode is None
    bus.state()
    assert c.auto_traj_mode == 'hover'


@pytest.mark.parametrize('failure', ['stale', 'invalid_position', 'nan_rate', 'solver', 'nan_output'])
def test_fault_stops_commands_and_heartbeat_without_requesting_a_mode(bus, monkeypatch, failure):
    bus.engage()
    c = bus.node
    bus.clear()
    if failure == 'stale':
        bus.advance(2.)
    elif failure == 'invalid_position':
        bus.state(valid=False)
    elif failure == 'nan_rate':
        bus.state(rates=(0., 0., np.nan))
    elif failure == 'solver':
        solve = Mock(side_effect=np.linalg.LinAlgError('synthetic failed solve'))
        monkeypatch.setattr(c.drcda, 'allocate', solve)
        bus.state()
        solve.assert_called_once()
    else:
        c._publish_normalized_direct_actuator_setpoint([.5] * 4 + [np.nan], [0.] * 4)
    bus.assert_stopped()
    # Additional timer ticks must never request a Position-mode transition.
    bus.advance(.5)
    bus.assert_stopped()
