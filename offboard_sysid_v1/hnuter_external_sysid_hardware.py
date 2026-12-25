"""Run the configured attitude experiment inside the V2 reference loop."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import socket
import time

import numpy as np

import hnuter_external_direct_drcda_v2_hardware as base
from sysid_log import ControlRows, ExperimentLog, json_value
from sysid_scene import Sequence, validate_scene


class ExperimentController(base.HnuterHardwareDRCDAV2Controller):
    def __init__(self):
        self.run_dir = Path(os.environ["HNUTER_LOG_DIR"])
        self.scene = validate_scene(json.loads((self.run_dir / "scene.json").read_bytes()))
        self.phase = "WAITING"
        self.sequence = None
        self.abort_reason = ""
        self.used_session = None
        self.steady_since = None
        self.last_sample = -math.inf
        self.reason = "waiting for control sample"
        self.control_index = self.allocation_index = self.publication_index = 0
        self.control_stamp = None
        self.control_monotonic_gap_s = None
        self._sysid_control_terms = {}
        self.log = ExperimentLog(self.run_dir)
        self.port = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            self.port.setblocking(False)
            self.port.bind(str(Path(os.environ["RUNTIME_DIRECTORY"]) / "scene.sock"))
            super().__init__()
            self.allocation_model = deepcopy(self.drcda.model)
            self.write_metadata()
            self.create_timer(0.1, self.poll_request)
            self.subscribe_odometry()
        except BaseException:
            self.port.close()
            self.log.close()
            raise

    def _open_diagnostic_writer(self):
        self.diagnostic_path = self.run_dir / "control_log.csv"
        self.diagnostic_period_s = 0.
        return ControlRows(self.log)

    def token(self):
        return f"{self.run_dir.name}/{self._control_session_id}"

    def phase_details(self, now):
        action = self.sequence
        return {
            "flight_id": self.run_dir.name, "session": self.token(),
            "action_id": action.action_id if action else None,
            "phase": self.phase, "steady_state_flag": self.phase == "RECORDING",
            "action_elapsed_s": now - action.action_since if action else None,
            "abort_reason": self.abort_reason,
        }

    def finish(self, phase, reason=""):
        if self.phase not in ("WAITING", "DONE", "ABORTED"):
            self.phase = phase
            self.abort_reason = reason
            self._record_event("sysid_" + phase.lower(), self.phase_details(time.monotonic()))

    def _end_hardware_control(self):
        self.finish("ABORTED", self._hardware_fault or "Offboard control ended")
        self.steady_since = None
        self.last_sample = -math.inf
        super()._end_hardware_control()

    def _begin_hardware_control(self):
        super()._begin_hardware_control()
        if self._hardware_control_active and not self._hardware_fault:
            self.sequence = None
            self.phase = "WAITING"
            self.abort_reason = ""
            self.steady_since = None
            self.last_sample = -math.inf

    def actual_relative_position(self):
        pos = self.position.copy()
        pos[2] -= self._z0
        return pos

    def interlock_reason(self):
        if not (self._hardware_control_active and self._hardware_handover_blend >= 1.
                and self.armed and self.is_offboard() and not self._hardware_fault):
            return "waiting for completed Offboard handover"
        if not self.rc_input.valid:
            return "RC unavailable"
        axes = ("raw_vx_b", "raw_vy_b", "vx_b", "vy_b", "vz", "yaw_rate", "roll_rate", "pitch_rate")
        if any(abs(self._last_manual_cmd.get(k, 0.)) > 1e-4 for k in axes):
            return "pilot input"
        if self.log.error or self.log.dropped:
            return "experiment log cannot keep up: " + (self.log.error or str(self.log.dropped))
        return ""

    def is_steady(self, position):
        acceleration_available = self._cascade_acceleration_source in (
            "px4_local_position", "filtered_velocity_difference")
        return bool(acceleration_available
            and np.linalg.norm(self.actual_relative_position() - position) <= self.scene["max_position_error_m"]
            and np.linalg.norm(self.velocity) <= self.scene["max_speed_m_s"]
            and np.linalg.norm(self.angular_velocity_frd) <= math.radians(self.scene["max_body_rate_deg_s"])
            and np.linalg.norm(self._cascade_acceleration_ned) <= self.scene["max_acceleration_m_s2"])

    def start_reason(self, now):
        if now - self.last_sample > 0.1:
            return "no recent control sample"
        reason = self.interlock_reason() or self._readiness_reason()
        if reason:
            return reason
        if self.steady_since is None or now - self.steady_since < 1.:
            return "waiting for stable hover"
        limits = np.minimum([self.manual_roll_limit_rad, self.manual_pitch_limit_rad],
                            self.rc_input.max_attitude_angle_rad)
        entry = [self.manual_des_roll, self.manual_des_pitch]
        if np.any(np.abs(np.vstack((entry, np.radians(self.scene["actions_deg"])))) > limits):
            return "entry or scheduled angles outside controller limits"
        return ""

    def handle_scene_request(self, req, now):
        op = req.get("op")
        reply = {"ok": True, "session": self.token(), "scene": self.scene["name"]}
        if op == "status":
            reply["start_block"] = ("already used this Offboard session" if
                self.used_session == self.token() else self.start_reason(now))
        elif (req.get("session") != self.token() or
              not 0 <= now - float(req.get("sent", 0)) <= 0.8):
            raise ValueError("expired request or changed control session")
        elif op == "cancel":
            self.finish("ABORTED", "operator cancel")
        elif op == "start":
            if self.used_session == self.token():
                raise ValueError("already used this Offboard session")
            reason = self.start_reason(now)
            if reason:
                raise ValueError(reason)
            self.sequence_position = self.target_position.copy()
            self.sequence_yaw = self.manual_des_yaw
            self.sequence = Sequence(self.scene, np.degrees([self.manual_des_roll, self.manual_des_pitch]),
                                     np.degrees(self.rc_input.max_attitude_rate_rad_s), now)
            self.used_session = self.token()
            self.phase = self.sequence.phase
            self._record_event("sysid_start", dict(self.phase_details(now), monotonic_s=now,
                               position_reference_enu_m=self.sequence_position, yaw_enu_rad=self.sequence_yaw))
        else:
            raise ValueError("unknown operation")
        reply.update(self.phase_details(now))
        reply.update(dropped_rows=self.log.dropped, log_error=self.log.error)
        return reply

    def poll_request(self):
        try:
            data, address = self.port.recvfrom(1024)
        except BlockingIOError:
            return
        try:
            request = json.loads(data)
            if not isinstance(request, dict):
                raise ValueError("expected request object")
            reply = self.handle_scene_request(request, time.monotonic())
        except (ValueError, TypeError, OverflowError) as exc:
            reply = {"ok": False, "reason": str(exc)}
        if address:
            try:
                self.port.sendto(json.dumps(reply).encode(), address)
            except OSError:
                pass

    def update_trajectory(self, current_time, dt):
        previous = np.array([self.manual_des_roll, self.manual_des_pitch])
        super().update_trajectory(current_time, dt)
        now = time.monotonic()
        gap = now - self.last_sample
        self.last_sample = self.control_stamp = now
        self.control_monotonic_gap_s = gap if math.isfinite(gap) else None
        self.control_index += 1
        self._sysid_control_terms.clear()
        self.reason = self.interlock_reason()
        if self.reason or gap > 0.1 or not self.is_steady(self.target_position):
            self.steady_since = None
        elif self.steady_since is None:
            self.steady_since = now
        if self.phase in ("WAITING", "DONE", "ABORTED"):
            return
        if self.reason or gap > 0.1 or not math.isfinite(dt) or dt <= 0.:
            self.finish("ABORTED", self.reason or "control timing gap")
            return
        if np.linalg.norm(self.actual_relative_position() - self.sequence_position) > self.scene["abort_position_error_m"]:
            self.finish("ABORTED", "position excursion exceeds experiment limit")
            return
        action = self.sequence.action_id
        # Progress the smooth trajectory on the same bounded interval used by
        # the control loop. Wall-clock time still measures settling and recording.
        target = np.radians(self.sequence.step(now, self.is_steady(self.sequence_position), dt))
        if self.sequence.phase == "ABORTED":
            self.finish("ABORTED", "settling or recording timeout")
            return
        rate = (target - previous) / dt
        if np.any(np.abs(rate) > self.rc_input.max_attitude_rate_rad_s + 1.e-9):
            self.finish("ABORTED", "attitude reference rate exceeds controller limit")
            return
        self.manual_des_pos = self.sequence_position.copy()
        self._manual_reference_velocity[:] = 0.
        self.target_position = self.sequence_position.copy()
        self.target_velocity[:] = self.target_acceleration[:] = 0.
        self.manual_des_roll, self.manual_des_pitch = target
        self.manual_des_yaw = self.sequence_yaw
        self.target_attitude = np.r_[target, self.sequence_yaw]
        self.target_attitude_rate = np.r_[rate, 0.]
        self.target_R_des_ned_frd = None
        if self.sequence.phase == "DONE":
            self.finish("DONE")
        elif self.phase != self.sequence.phase or action != self.sequence.action_id:
            self.phase = self.sequence.phase
            self._record_event("sysid_stage", self.phase_details(now))

    def write_metadata(self):
        model = self.allocation_model
        data = {
            "flight_id": self.run_dir.name, "mass_kg": self.mass,
            "inertia_frd_kg_m2": self.J, "cg_xz_frd_m": [self.cg_x, self.cg_z],
            "rotor_positions_allocator_m": model.positions, "rotor_spin_sign": model.spin_sign,
            "reaction_torque_ratio_m": model.reaction_torque_ratio_m,
            "allocator_force_xy_signs": [self.allocator_force_x_sign, self.allocator_force_y_sign],
            "motor_px4_order": ["right_1", "right_2", "left_1", "left_2", "tail"],
            "servo_px4_order": ["alpha_right", "alpha_left", "beta_right", "beta_left"],
            "q_order": ["alpha_left", "beta_left", "alpha_right", "beta_right",
                        "left_1", "left_2", "right_1", "right_2", "tail"],
        }
        (self.run_dir / "vehicle_model.json").write_text(
            json.dumps(json_value(data), indent=2, allow_nan=False), encoding="utf-8")

    def subscribe_odometry(self):
        from nav_msgs.msg import Odometry
        from px4_msgs.msg import VehicleOdometry
        qos = base.QoSProfile(depth=10, reliability=base.ReliabilityPolicy.BEST_EFFORT,
                              durability=base.DurabilityPolicy.VOLATILE)
        for topic, msg_type in (
            ("/fastlio2/odometry", Odometry),
            ("/hnuter/lio/fastlio2_vehicle_odometry_candidate", VehicleOdometry),
            ("/fmu/in/vehicle_visual_odometry", VehicleOdometry),
        ):
            self._state_receiver.create_subscription(msg_type, topic,
                lambda msg, name=topic: self._sysid_capture_telemetry(name, msg), qos)

    def _sysid_capture_telemetry(self, topic, message):
        now = time.monotonic()
        stream = "odometry.jsonl" if "odometry" in topic else "px4_state_rx.jsonl"
        self.log.append(stream, now, {
            "topic": topic, "receive_monotonic_s": now, "receive_unix_ns": time.time_ns(),
            "message": message,
        })

    def _sysid_capture_allocation(self, result, dt, limits, previous):
        now = time.monotonic()
        self.allocation_index += 1
        solver_dt = float(np.clip(dt, 0.0005, 0.05))
        delta = result.command - previous
        cfg = self.drcda.config
        step_limit = np.r_[cfg.servo_command_rate_rad_s, cfg.thrust_command_rate_n_s] * solver_dt
        rate_at_limit = np.isfinite(step_limit) & np.isclose(np.abs(delta), step_limit, atol=1.e-6)
        physical = np.minimum(cfg.servo_state_limit_rad, limits)
        lower = np.r_[-np.minimum(cfg.servo_command_limit_rad,
                                  physical / np.maximum(cfg.servo_gain_negative, 1.e-6)), cfg.thrust_min_n]
        upper = np.r_[np.minimum(cfg.servo_command_limit_rad,
                                 physical / np.maximum(cfg.servo_gain_positive, 1.e-6)), cfg.thrust_max_n]
        self.log.append("allocation.jsonl", now, dict(
            self.phase_details(now), allocation_index=self.allocation_index,
            control_index=self.control_index, allocation_monotonic_s=now, allocation_dt_s=dt,
            actuator_state=self.drcda.state.copy(), command=result.command.copy(),
            command_delta=delta, command_rate=delta / solver_dt, solver_dt_s=solver_dt,
            previous_sent_command=previous, command_rate_at_limit=rate_at_limit,
            command_at_position_or_thrust_limit=np.isclose(result.command, lower, atol=1.e-6)
                                             | np.isclose(result.command, upper, atol=1.e-6),
            model=self.allocation_model,
            nominal_unit_command_thrust_n=[result.command[4:6].sum(),
                                           result.command[6:8].sum(), result.command[8]],
            predicted_state=result.predicted_state.copy(),
            estimated_wrench=result.estimated_wrench.copy(), predicted_wrench=result.predicted_wrench.copy(),
            desired_wrench=result.desired_wrench.copy(), wrench_residual=result.wrench_residual.copy(),
            wrench_rate_residual=result.wrench_rate_residual.copy(),
            solver_status=result.status, solve_time_ms=result.solve_time_ms, iterations=result.iterations,
            active_angle_limits_rad=np.asarray(limits).copy()))

    def _sysid_capture_published(self, motors, servos, timestamp):
        now = time.monotonic()
        self.publication_index += 1
        self.log.append("actuators.jsonl", now, dict(
            self.phase_details(now), control_index=self.control_index,
            allocation_index=self.allocation_index, publication_index=self.publication_index,
            command_send_monotonic_s=now, px4_timestamp_us=timestamp,
            motors_pre_final_clip=np.asarray(motors).copy(),
            servos_pre_final_clip=np.asarray(servos).copy(),
            motors_sent=self.last_motor_cmd[:5].copy(), servos_sent=self.last_servo_cmd[:4].copy(),
            motors_final_clip_active=np.not_equal(motors, self.last_motor_cmd[:5]),
            servos_final_clip_active=np.not_equal(servos, self.last_servo_cmd[:4]),
            motor_at_limit=(np.abs(self.last_motor_cmd[:5]) >= 1.) |
                           ((self.last_motor_cmd[:5] <= 1.e-8) &
                            np.array([True, True, True, True, not self.allow_tail_reverse])),
            servo_at_limit=np.abs(self.last_servo_cmd[:4]) >= 1.))

    def _diagnostic_extra_header(self):
        return super()._diagnostic_extra_header() + [
            "flight_id", "action_id", "experiment_phase", "steady_state_flag", "action_elapsed_s",
            "abort_reason", "control_index", "allocation_index", "publication_index",
            "control_monotonic_s", "control_monotonic_gap_s", "px4_timestamp_us",
            "sample_timing_json", "control_terms_json",
        ]

    def _diagnostic_extra_values(self):
        return super()._diagnostic_extra_values() + [
            self.run_dir.name, self.sequence.action_id if self.sequence else "", self.phase,
            int(self.phase == "RECORDING"),
            self.control_stamp - self.sequence.action_since if self.sequence and self.control_stamp is not None else None,
            self.abort_reason, self.control_index, self.allocation_index, self.publication_index,
            self.control_stamp, self.control_monotonic_gap_s, self.px4_timestamp,
            {key: {"publication_us": entry[1], "sample_us": entry[2], "receive_monotonic_s": entry[3]}
             for key, entry in self._control_state_samples.items()},
            dict(self._sysid_control_terms,
                 actual_quaternion_ned_frd_wxyz=base.rotation_matrix_to_quaternion(self.R_ned_frd)
                 if np.all(np.isfinite(self.R_ned_frd)) else None,
                 acceleration_used_ned_m_s2=self._cascade_acceleration_ned.copy(),
                 angular_acceleration_frd_rad_s2=self._angular_acceleration()),
        ]

    def _angular_acceleration(self):
        sample = self._control_state_samples.get("rates")
        value = getattr(sample[0], "xyz_derivative", None) if sample else None
        if value is None or not np.all(np.isfinite(value)):
            return None
        return self._attitude_axis_transform @ np.asarray(value)

    def destroy_node(self):
        self.finish("ABORTED", "controller shutdown")
        self.port.close()
        logger = self.get_logger()
        try:
            return super().destroy_node()
        finally:
            if not self.log.close():
                logger.error("Incomplete experiment log: " + (self.log.error or "writer timeout"))


def main():
    base.rclpy.init()
    controller = None
    try:
        controller = ExperimentController()
        controller.start_state_receiver()
        base.rclpy.spin(controller)
    except KeyboardInterrupt:
        pass
    finally:
        if controller is not None:
            controller.destroy_node()
        if base.rclpy.ok():
            base.rclpy.shutdown()


if __name__ == "__main__":
    main()
