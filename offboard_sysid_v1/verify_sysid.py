"""Offline reference-layer regression. No ROS node, publisher, or PX4 connection."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archived_csv", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        os.environ["HNUTER_LOG_DIR"] = scratch
        verify(args.archived_csv)


def verify(csv_path):
    from hnuter_external_sysid_hardware import ExperimentController, base
    from sysid_scene import Sequence, validate_scene

    original = base.HnuterHardwareDRCDAV2Controller
    samples = 0
    sessions = set()
    event_names = []
    nodes = [object.__new__(cls) for cls in (original, ExperimentController)]
    exp = nodes[1]
    exp.run_dir = Path("replay")
    exp._record_event = lambda kind, details: event_names.append(kind)
    exp._readiness_reason = lambda: ""
    exp.scene = validate_scene(json.loads(Path(__file__).with_name("scene.json").read_text()))
    exp.sequence = exp.used_session = exp.steady_since = None
    exp.last_sample = -math.inf
    exp.phase = "WAITING"
    exp.abort_reason = ""
    exp.log = SimpleNamespace(error="", dropped=0)
    exp.control_index = 0
    exp._sysid_control_terms = {}
    exp._cascade_acceleration_source = "px4_local_position"
    exp._cascade_acceleration_ned = np.zeros(3)
    for node in nodes:
        node._hardware_control_active = node.manual_enabled = node.armed = True
        node.control_offboard_enabled = True
        node._hardware_fault = ""
        node._hardware_handover_blend = 1.
        node.pending_auto_traj_mode = None
        node.auto_traj_mode = "hover"
        node._z0 = 0.
        node.manual_max_position_lead_xy = node.manual_max_position_lead_z = 1.
        node.manual_max_yaw_lead_rad = 0.5
        node.manual_roll_limit_rad = node.manual_pitch_limit_rad = 0.25
        node.rc_input = SimpleNamespace(valid=True, max_vxy_body_mps=np.ones(2),
            max_vz=1., max_attitude_angle_rad=.25, max_acc_body_xy_mps2=np.ones(2),
            max_attitude_rate_rad_s=np.ones(2), get_velocity_commands=lambda dt: cmd)

    with csv_path.open() as stream:
        for row in csv.DictReader(stream):
            if row["offboard"] != "1" or row["armed"] != "1":
                continue
            def xyz(pattern, axes):
                return np.array([float(row[pattern.format(axis)]) for axis in axes])
            dt = float(row["control_dt_s"])
            if not math.isfinite(dt) or dt <= 0:
                continue
            session = int(row["v2_control_session_id"])
            pos = xyz("position_{}_enu_m", "xy").tolist() + [float(row["position_z_rel_m"])]
            attitude = np.radians(xyz("{}_deg", ("roll", "pitch", "yaw")))
            cmd = dict(vx_b=float(row["gamepad_vx_body_mps"]), vy_b=float(row["gamepad_vy_body_mps"]),
                vz=float(row["target_vz_enu_mps"]), yaw_rate=0.,
                roll_rate=math.radians(float(row["manual_roll_rate_dps"])),
                pitch_rate=math.radians(float(row["manual_pitch_rate_dps"])))
            for node in nodes:
                node._control_session_id = session
                node.R = node._rotation_enu_flu_from_euler(attitude)
                node.position = np.array(pos)
                node.velocity = xyz("velocity_{}_enu_mps", "xyz")
                node.angular_velocity_frd = xyz("angular_{}_frd_rps", "pqr")
                if session not in sessions:
                    node.manual_des_pos = node.position.copy()
                    node._manual_reference_velocity = np.zeros(3)
                    node.manual_des_roll, node.manual_des_pitch, node.manual_des_yaw = attitude
                node.update_trajectory(float(row["time_s"]), dt)
            for field in ("target_position", "target_velocity", "target_acceleration",
                          "target_attitude", "target_attitude_rate"):
                np.testing.assert_array_equal(getattr(nodes[0], field), getattr(exp, field))
            samples += 1
            sessions.add(session)
    assert samples and sessions
    print(f"Waiting-reference parity: {samples} archived samples, {len(sessions)} sessions")

    # Synthetic settled hover: exercise the command gate, expiry and state transitions.
    exp.position = exp.target_position.copy()
    exp.manual_des_pos = exp.position.copy()
    exp.velocity[:] = exp.angular_velocity_frd[:] = exp._manual_reference_velocity[:] = 0
    cmd = dict.fromkeys(cmd, 0.)
    exp.R = np.eye(3)
    exp.manual_des_roll = exp.manual_des_pitch = exp.manual_des_yaw = 0.
    exp.rc_input.max_attitude_rate_rad_s = np.radians([8., 6.])
    now = time.monotonic()
    with patch("hnuter_external_sysid_hardware.time.monotonic") as clock:
        for tick in range(65):
            clock.return_value = now + tick * .02
            exp.update_trajectory(tick*.02, .02)
        now = clock.return_value
        def send(op, age=0):
            return exp.handle_scene_request(dict(op=op, session=exp.token(), sent=now-age), now)
        def rejected(op, age=0):
            try:
                send(op, age)
            except ValueError:
                return
            raise AssertionError("unexpected acceptance")
        rejected("start", 1.5)
        send("start")
        rejected("start")
        completed = set()
        phases = set()
        for tick in range(1, 16500):
            clock.return_value = now + tick * .02
            exp.update_trajectory(tick * .02, .02)
            assert exp.phase != "ABORTED", exp.abort_reason
            assert np.all(np.abs(exp.target_attitude_rate[:2]) <= exp.rc_input.max_attitude_rate_rad_s + 1.e-9)
            np.testing.assert_array_equal(exp.target_position, exp.sequence_position)
            if exp.phase == "RECORDING":
                completed.add(exp.sequence.action_id)
            phases.add(exp.phase)
            if exp.phase == "DONE":
                break
        assert exp.phase == "DONE" and exp.manual_des_roll == exp.manual_des_pitch == 0
        assert completed == {f"S{i:02d}" for i in range(16)}
        assert phases == {"TRANSITION", "SETTLING", "RECORDING", "DONE"}
        print(f"Completed S00–S15 in {tick * .02:.2f} synthetic seconds")
        exp._control_session_id += 1
        now = clock.return_value
        send("start")
        exp.control_offboard_enabled = False
        exp.update_trajectory(3., .02)
        assert exp.phase == "ABORTED"
        rejected("start")
        assert event_names.count("sysid_start") == 2
    s = Sequence(exp.scene, (0., 0.), (8., 6.), 0.)
    for i in range(1000):
        s.step(i * .02, False, .02)
    assert s.phase == "ABORTED"
    s = Sequence(exp.scene, (0., 0.), (8., 6.), 0.)
    for i in range(350):
        s.step(i * .02, True, .02)
    assert s.phase == "RECORDING"
    s.step(7.01, False, .02)
    assert s.phase == "SETTLING"
    print("Passed expiry, duplicate start, stability loss, settling timeout and Offboard exit")


if __name__ == "__main__":
    main()
