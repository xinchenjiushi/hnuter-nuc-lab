"""Offline only: every ROS publisher, timer and subscription is mocked."""
import ast
import copy
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace as Msg
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import drcda_offboard as hw


@pytest.fixture
def controller(monkeypatch, tmp_path):
    for key in list(hw.os.environ):
        if key.startswith('HNUTER_'):
            monkeypatch.delenv(key)
    monkeypatch.setenv('HNUTER_LOG_DIR', str(tmp_path))
    monkeypatch.setattr(hw.Node, '__init__', lambda *a, **k: None)
    monkeypatch.setattr(hw.Node, 'get_logger', lambda *a: Mock())
    monkeypatch.setattr(hw.Node, 'get_clock', lambda *a: Msg(
        now=lambda: Msg(nanoseconds=time.time_ns())))
    monkeypatch.setattr(hw.Node, 'create_publisher', lambda *a, **k: Mock())
    monkeypatch.setattr(hw.Node, 'create_subscription', lambda *a, **k: Mock())
    monkeypatch.setattr(hw.Node, 'create_timer', lambda *a, **k: Mock())
    monkeypatch.setattr(hw, 'KeyboardCommandReader', Mock())
    node = hw.HnuterHardwareDRCDAV2Controller()
    yield node
    assert node._event_writer.close()
    node._diagnostic_file.close()


def feed(node, stamp=1_000_000, armed=True, offboard=False):
    node.manual_control_callback(Msg(valid=True, data_source=hw.ManualControlSetpoint.SOURCE_RC,
                                     roll=0., pitch=0., yaw=0., throttle=0., aux1=0., aux2=0.))
    node.local_position_callback(Msg(timestamp=stamp, xy_valid=True, z_valid=True,
                                    v_xy_valid=True, v_z_valid=True,
                                    x=2., y=3., z=-4., vx=0., vy=0., vz=0.))
    node.angular_velocity_callback(Msg(timestamp=stamp, xyz=[0., 0., 0.]))
    node.attitude_callback(Msg(timestamp=stamp, q=[1., 0., 0., 0.]))
    trim = -node._add_firmware_attitude_trim(np.zeros(3))[1]
    tail = trim/node.l2
    main = node._front_thrust_to_control((node.mass*node.gravity-tail)/4)
    node.px4_actuator_motors_callback(Msg(timestamp=stamp, reversible_flags=16,
        control=[main]*4+[node._tail_thrust_to_control(tail)]+[float('nan')]*7))
    node.px4_actuator_servos_callback(Msg(timestamp=stamp, control=[.01, .02, .03, .04]+[float('nan')]*4))
    node.hnuter_attitude_reference_callback(Msg(timestamp=stamp, name='hntr_att', x=0., y=0., z=0.))
    node.status_callback(Msg(timestamp=stamp, arming_state=2 if armed else 1, nav_state=14 if offboard else 2))
    node.control_mode_callback(Msg(timestamp=stamp, flag_armed=armed, flag_control_offboard_enabled=offboard))


def activate(node):
    # Synthetic test fixture only, not evidence of aircraft parameter readback.
    node._firmware_parameters_verified = True
    node._output_enabled = True
    feed(node)
    node.offboard_startup_tick()
    node.control_mode_callback(Msg(timestamp=1_010_000, flag_armed=True, flag_control_offboard_enabled=True))
    assert node._hardware_control_active

