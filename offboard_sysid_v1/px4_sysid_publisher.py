"""Schedule attitude references for the Hnuter position controller on PX4."""
import json
import math
import os
from pathlib import Path
import socket
import time

import rclpy
from nav_msgs.msg import Odometry
from px4_msgs.msg import (
    ManualControlSetpoint, OffboardControlMode, RcChannels, TimesyncStatus,
    TrajectorySetpoint, VehicleAngularVelocity, VehicleAttitude,
    VehicleControlMode, VehicleLocalPosition, VehicleOdometry, VehicleStatus,
)
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from sysid_log import ExperimentLog
from sysid_scene import Sequence, validate_scene


PERIOD_S = 0.05
ENTRY_ANGLE_LIMIT_DEG = 15.0
SCENE_ANGLE_LIMIT_DEG = 20.0
ANGLE_RATE_DEG_S = (8.0, 6.0)
RC_DEADZONE = 0.1
ACTIVE_PHASES = ("TRANSITION", "SETTLING", "RECORDING")


def ned_euler(q):
    w, x, y, z = q
    return (
        math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)),
        math.asin(max(-1., min(1., 2 * (w*y - z*x)))),
        math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)),
    )


class ScenePublisher(Node):
    def __init__(self, run_dir, runtime_dir):
        self.scene = validate_scene(json.loads((run_dir / "scene.json").read_bytes()))
        if any(abs(angle) > SCENE_ANGLE_LIMIT_DEG for pair in self.scene["actions_deg"] for angle in pair):
            raise ValueError(f"Scene exceeds the {SCENE_ANGLE_LIMIT_DEG:g} degree roll/pitch limit")
        super().__init__("hnuter_px4_sysid_scene")
        self.flight_id = run_dir.name
        self.samples = {}
        self.session = 0
        self.sequence = None
        self.phase = "WAITING"
        self.abort_reason = ""
        self.fault = ""
        self.hold = None
        self.last_tick = None

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        streams = (
            ("position", "/fmu/out/vehicle_local_position_v1", VehicleLocalPosition),
            ("attitude", "/fmu/out/vehicle_attitude", VehicleAttitude),
            ("rates", "/fmu/out/vehicle_angular_velocity", VehicleAngularVelocity),
            ("status", "/fmu/out/vehicle_status_v1", VehicleStatus),
            ("mode", "/fmu/out/vehicle_control_mode", VehicleControlMode),
            ("manual", "/fmu/out/manual_control_setpoint", ManualControlSetpoint),
            ("rc", "/fmu/out/rc_channels", RcChannels),
            ("timesync", "/fmu/out/timesync_status", TimesyncStatus),
            ("odometry", "/fastlio2/odometry", Odometry),
            ("odometry", "/hnuter/lio/fastlio2_vehicle_odometry_candidate", VehicleOdometry),
            ("odometry", "/fmu/in/vehicle_visual_odometry", VehicleOdometry),
        )
        for key, topic, message_type in streams:
            self.create_subscription(message_type, topic,
                lambda msg, key=key, topic=topic: self.receive(key, topic, msg), qos)
        self.heartbeat_pub = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", 1)
        self.setpoint_pub = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", 1)
        self.port = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            self.port.setblocking(False)
            self.port.bind(str(runtime_dir / "scene.sock"))
        except OSError:
            self.port.close()
            raise
        self.log = ExperimentLog(run_dir)
        steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(PERIOD_S, self.tick, clock=steady_clock)

    def receive(self, key, topic, msg):
        now = time.monotonic()
        if key != "odometry":
            self.samples[key] = msg, now
        self.log.append("odometry.jsonl" if key == "odometry" else "px4_state_rx.jsonl", now, {
            "topic": topic, "receive_monotonic_s": now, "receive_unix_ns": time.time_ns(), "message": msg,
        })

    @staticmethod
    def position(msg):
        return msg.x, msg.y, msg.z

    @staticmethod
    def velocity(msg):
        return msg.vx, msg.vy, msg.vz

    @staticmethod
    def resets(msg):
        return msg.xy_reset_counter, msg.z_reset_counter, msg.vxy_reset_counter, msg.vz_reset_counter

    def recent(self, key, now, max_age):
        msg, at = self.samples.get(key, (None, -math.inf))
        return msg if now - at <= max_age else None

    def rc_sticks(self, now):
        manual = self.recent("manual", now, 0.5)
        if manual is not None and manual.valid and manual.data_source == ManualControlSetpoint.SOURCE_RC:
            axes = (manual.roll, manual.pitch, manual.yaw, manual.throttle, manual.aux1, manual.aux2)
            if all(map(math.isfinite, axes)):
                return axes
        rc = self.recent("rc", now, 0.5)
        if rc is None or rc.signal_lost:
            return None
        axes = []
        for index, function in enumerate((RcChannels.FUNCTION_ROLL, RcChannels.FUNCTION_PITCH,
                                          RcChannels.FUNCTION_YAW, RcChannels.FUNCTION_THROTTLE,
                                          RcChannels.FUNCTION_AUX_1, RcChannels.FUNCTION_AUX_2)):
            channel = rc.function[function] if function < len(rc.function) else -1
            if 0 <= channel < min(len(rc.channels), rc.channel_count):
                value = rc.channels[channel]
            elif index < 4:
                return None
            else:
                value = 0.
            axes.append(2*value - 1 if index == 3 else value)
        return axes if all(map(math.isfinite, axes)) else None

    def details(self):
        return {
            "session": f"{self.flight_id}/{self.session}", "scene": self.scene["name"],
            "action_id": self.sequence.action_id if self.sequence is not None else None,
            "phase": self.phase, "steady_state_flag": self.phase == "RECORDING",
            "abort_reason": self.abort_reason, "fault": self.fault,
        }

    def event(self, now, name):
        self.log.append("events.jsonl", now, dict(
            self.details(), event=name, monotonic_s=now, unix_ns=time.time_ns(),
            position_ned_m=self.hold, yaw_ned_rad=self.yaw if self.hold is not None else None))

    def abort(self, now, reason, withdraw=False):
        if withdraw and not self.fault:
            self.fault = reason
            self.event(now, "offboard_heartbeat_withdrawn")
            self.get_logger().error(reason)
        if self.phase in ACTIVE_PHASES:
            self.phase = "ABORTED"
            self.abort_reason = reason
            self.event(now, "sysid_aborted")

    def pilot_reason(self, now):
        sticks = self.rc_sticks(now)
        if sticks is None:
            return "RC unavailable"
        if any(abs(axis) > RC_DEADZONE for axis in sticks):
            return "pilot input"
        return ""

    def start_reason(self, now):
        if self.fault:
            return self.fault
        if self.hold is None or self.last_tick is None or now - self.last_tick > 3 * PERIOD_S:
            return "waiting for armed PX4 position Offboard"
        if self.sequence is not None:
            return "already used this Offboard session"
        if any(abs(angle) > ENTRY_ANGLE_LIMIT_DEG for angle in self.angles):
            return "entry attitude exceeds the scene limit"
        return self.pilot_reason(now)

    def poll_request(self, now):
        try:
            data, address = self.port.recvfrom(1024)
        except BlockingIOError:
            return
        try:
            request = json.loads(data)
            if not isinstance(request, dict):
                raise ValueError("expected request object")
            op = request.get("op")
            if op != "status":
                if request.get("session") != self.details()["session"] or not (
                    0 <= now - float(request.get("sent", 0)) <= 0.8
                ):
                    raise ValueError("expired request or changed Offboard session")
                if op == "start":
                    reason = self.start_reason(now)
                    if reason:
                        raise ValueError(reason)
                    self.sequence = Sequence(self.scene, self.angles, ANGLE_RATE_DEG_S, now)
                    self.phase = self.sequence.phase
                    self.event(now, "sysid_start")
                elif op == "cancel":
                    self.abort(now, "operator cancel")
                else:
                    raise ValueError("unknown operation")
            reply = dict(self.details(), ok=True, start_block=self.start_reason(now),
                         dropped_rows=self.log.dropped, log_error=self.log.error)
        except (ValueError, TypeError, OverflowError) as exc:
            reply = {"ok": False, "reason": str(exc)}
        if address:
            try:
                self.port.sendto(json.dumps(reply).encode(), address)
            except OSError:
                pass

    def tick(self):
        self.publish(time.monotonic())
        self.poll_request(time.monotonic())

    def publish(self, now):
        status = self.recent("status", now, 2.)
        mode = self.recent("mode", now, 2.)
        if status is None or mode is None:
            self.abort(now, "stale PX4 mode or status", withdraw=self.hold is not None)
            return
        nav_offboard = status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        if not nav_offboard:
            if self.hold is not None:
                self.abort(now, "PX4 left Offboard")
                self.event(now, "offboard_exit")
                self.hold = None
            if mode.flag_control_offboard_enabled:
                return
            self.fault = ""
        position = self.recent("position", now, 0.25)
        attitude = self.recent("attitude", now, 0.25)
        valid = (position is not None and attitude is not None
                 and all((position.xy_valid, position.z_valid, position.v_xy_valid, position.v_z_valid))
                 and all(map(math.isfinite, (*self.position(position), *self.velocity(position), *attitude.q)))
                 and abs(math.hypot(*attitude.q) - 1.) < 0.01)
        if not valid or self.log.error or self.log.dropped:
            reason = "invalid or stale PX4 pose" if not valid else "experiment logging failed"
            self.abort(now, reason, withdraw=nav_offboard)
            return
        if self.fault:
            return
        stamp = self.get_clock().now().nanoseconds // 1000
        heartbeat = OffboardControlMode()
        heartbeat.timestamp = stamp
        heartbeat.position = True
        if not nav_offboard:
            self.heartbeat_pub.publish(heartbeat)
            return
        if not (mode.flag_control_offboard_enabled and mode.flag_control_position_enabled
                and mode.flag_armed and status.arming_state == VehicleStatus.ARMING_STATE_ARMED):
            self.abort(now, "PX4 position Offboard or arming state lost", withdraw=self.hold is not None)
            return

        pose = self.position(position)
        resets = (*self.resets(position), attitude.quat_reset_counter)
        dt = PERIOD_S if self.hold is None else now - self.last_tick
        if self.hold is None:
            self.session += 1
            self.sequence = None
            self.phase = "WAITING"
            self.abort_reason = ""
            self.hold = pose
            self.pose_resets = resets
            roll, pitch, self.yaw = ned_euler(attitude.q)
            self.angles = math.degrees(roll), -math.degrees(pitch)
            self.event(now, "offboard_entry")
        elif resets != self.pose_resets or dt > 3 * PERIOD_S:
            self.abort(now, "PX4 estimator reset or setpoint timing gap", withdraw=True)
            return
        self.last_tick = now

        distance = math.dist(pose, self.hold)
        if self.phase in ACTIVE_PHASES:
            pilot = self.pilot_reason(now)
            if pilot or distance > self.scene["abort_position_error_m"]:
                self.abort(now, pilot or "position excursion exceeds experiment limit", withdraw=True)
                return
            previous = self.sequence.action_id, self.sequence.phase
            angles = self.sequence.step(now, settled=True, dt=dt)
            if self.sequence.phase == "ABORTED":
                self.abort(now, "scene timing timeout")
            else:
                self.angles = angles
                self.phase = self.sequence.phase
                if (self.sequence.action_id, self.phase) != previous:
                    self.event(now, "sysid_done" if self.phase == "DONE" else "sysid_stage")

        msg = TrajectorySetpoint()
        msg.timestamp = stamp
        msg.position = list(self.hold)
        msg.velocity = msg.acceleration = [0.] * 3
        # Hnuter's PX4 extension carries FRD roll/pitch in the first two jerk fields.
        msg.jerk = [math.radians(self.angles[0]), -math.radians(self.angles[1]), math.nan]
        msg.yaw = float(self.yaw)
        msg.yawspeed = 0.
        self.setpoint_pub.publish(msg)
        self.heartbeat_pub.publish(heartbeat)
        self.log.append("setpoints.jsonl", now, dict(
            self.details(), send_monotonic_s=now, send_unix_ns=time.time_ns(),
            position_error_m=distance, target_roll_pitch_enu_flu_deg=self.angles,
            message=msg))

    def close(self):
        self.abort(time.monotonic(), "service stopped")
        self.port.close()
        if not self.log.close():
            self.get_logger().error("Incomplete experiment log: " + (self.log.error or "writer timeout"))
        self.destroy_node()


def main():
    rclpy.init()
    node = None
    try:
        node = ScenePublisher(Path(os.environ["HNUTER_LOG_DIR"]), Path(os.environ["RUNTIME_DIRECTORY"]))
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
