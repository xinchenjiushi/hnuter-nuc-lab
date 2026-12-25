"""Run one isolated Hnuter 6 kg profile under the user systemd manager."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

ROOT = Path(__file__).resolve().parent
CONTROLLER = ROOT / "hnuter_external_direct_drcda_v2_hardware.py"
PROFILES = {
    "baseline": ("tuning_6kg_baseline.json", True),
    "xy15": ("tuning_6kg_xy15.json", True),
    "xy15-tau50": ("tuning_6kg_xy15_tau50.json", True),
    "xy15-tau50-low-gain": ("tuning_6kg_xy15_tau50_low_gain.json", True),
    "xy15-low-gain-servo-delay": ("tuning_6kg_xy15_low_gain_servo_delay.json", True),
    "xy15-low-gain-servo-delay-fast-xy": (
        "tuning_6kg_xy15_low_gain_servo_delay_fast_xy.json", True,
    ),
    "xy15-tau50-monitor": ("tuning_6kg_xy15_tau50.json", False),
}


def lock_controller():
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    descriptor = os.open(runtime / "hnuter-offboard-v2-6kg.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another isolated Offboard profile is running.") from None
    os.set_inheritable(descriptor, True)
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            args = [Path(os.fsdecode(arg)).name for arg in (process / "cmdline").read_bytes().split(b"\0") if arg]
        except OSError:
            continue
        if any(name.startswith("hnuter_external_") and name.endswith("_hardware.py") for name in args[:4]):
            raise SystemExit(f"Another Hnuter hardware controller is running (PID {process.name}).")
    return descriptor


def read_firmware(tuning):
    from pymavlink import mavutil

    expected = json.loads((ROOT / "firmware_reference.json").read_text())["parameters"]
    if len(expected) != 69 or expected.get("HNTR_MASS") != 6.0:
        raise SystemExit("The saved 6 kg firmware parameter reference is incomplete.")
    if tuning.get("HNTR_CG_3D"):
        # The archived baseline snapshot predates the 3D-trim airframe.
        expected.update(HNTR_CG_3D=1, HNTR_CG_X=0.047, HNTR_CG_Y=0.010,
                        HNTR_CG_Z=-0.005, HNTR_PITCH_BIAS=0.0, HNTR_TAU_Y=5.0)
        for key in ("HNTR_CG_3D", "HNTR_CG_X", "HNTR_CG_Y", "HNTR_CG_Z", "HNTR_PITCH_BIAS", "HNTR_TAU_Y"):
            value = tuning["direct_tau_limit"][2] if key == "HNTR_TAU_Y" else tuning[key]
            if not math.isclose(value, expected[key], rel_tol=1e-5, abs_tol=1e-6):
                raise SystemExit(f"3D trim profile disagrees with aircraft reference: {key}")
    link = mavutil.mavlink_connection("udpin:0.0.0.0:14550", source_system=249)
    values = {}
    try:
        heartbeat = link.wait_heartbeat(timeout=6)
        if heartbeat is None:
            raise SystemExit("No live PX4 MAVLink heartbeat.")
        if heartbeat.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
            raise SystemExit("PX4 is armed.")
        missing = set(expected)
        deadline = time.monotonic() + 10
        integer_formats = {1: "<B", 2: "<b", 3: "<H", 4: "<h", 5: "<I", 6: "<i"}
        while missing and time.monotonic() < deadline:
            for key in sorted(missing)[:12]:
                link.mav.param_request_read_send(link.target_system, 1, key.encode(), -1)
            until = time.monotonic() + 0.5
            while time.monotonic() < until:
                message = link.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.05)
                if message is None or (message.get_srcSystem(), message.get_srcComponent()) != (link.target_system, 1):
                    continue
                key = message.param_id
                if isinstance(key, bytes):
                    key = key.decode()
                key = key.rstrip("\0")
                if key not in expected:
                    continue
                value = message.param_value
                if message.param_type in integer_formats:
                    fmt = integer_formats[message.param_type]
                    value = struct.unpack_from(fmt, struct.pack("<f", value))[0]
                values[key] = value
                missing.discard(key)
    finally:
        link.close()
    mismatches = {key: (values.get(key), value) for key, value in expected.items()
                  if key not in values or not math.isclose(values[key], value, rel_tol=1e-5, abs_tol=1e-6)}
    if mismatches:
        raise SystemExit(f"PX4 parameters missing or changed (readback, reference): {mismatches}")
    print(f"PX4 readback matched {len(values)} parameters, mass={values['HNTR_MASS']} kg.")
    return {"source": "live MAVLink PARAM_REQUEST_READ", "read_at_epoch": time.time(),
            "parameters": values, "mismatches": mismatches}


def check_px4():
    import rclpy
    from px4_msgs.msg import VehicleStatus, VehicleControlMode, VehicleLocalPosition, VehicleAttitude, VehicleAngularVelocity
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

    topics = {
        "vehicle_status_v1": VehicleStatus,
        "vehicle_control_mode": VehicleControlMode,
        "vehicle_local_position_v1": VehicleLocalPosition,
        "vehicle_attitude": VehicleAttitude,
        "vehicle_angular_velocity": VehicleAngularVelocity,
    }
    rclpy.init()
    node = rclpy.create_node("hnuter_offboard_isolated_preflight")
    samples = {}
    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
    try:
        for topic, message in topics.items():
            node.create_subscription(message, "/fmu/out/" + topic,
                                     lambda msg, key=topic: samples.update({key: (msg, time.monotonic())}), qos)
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        now = time.monotonic()
        missing = [key for key in topics if key not in samples or now - samples[key][1] > 2]
        if missing:
            raise SystemExit(f"PX4 telemetry missing or stale: {missing}")
        status, mode, position = (samples[key][0] for key in
                                  ("vehicle_status_v1", "vehicle_control_mode", "vehicle_local_position_v1"))
        if status.arming_state != VehicleStatus.ARMING_STATE_DISARMED or mode.flag_armed:
            raise SystemExit("PX4 is armed.")
        if status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD or mode.flag_control_offboard_enabled:
            raise SystemExit("PX4 is already in Offboard.")
        if not all((position.xy_valid, position.z_valid, position.v_xy_valid, position.v_z_valid)):
            raise SystemExit("PX4 position or velocity is invalid.")
        if node.count_publishers("/fmu/in/offboard_control_mode"):
            raise SystemExit("An existing Offboard publisher is present.")
        print(f"PX4 preflight passed: disarmed, nav_state={status.nav_state}, valid position and velocity.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    from datetime import datetime

    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=PROFILES)
    args = parser.parse_args()
    config_name, output = PROFILES[args.profile]
    tuning_bytes = (ROOT / config_name).read_bytes()
    tuning = json.loads(tuning_bytes)
    if tuning["HNTR_MASS"] != 6.0:
        raise SystemExit("This release requires the 6 kg tuning.")
    lock_descriptor = lock_controller()
    readback = read_firmware(tuning) if output else None
    if output:
        check_px4()

    run = ROOT / "runs" / args.profile / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    (run / "config").mkdir(parents=True)
    (run / "tuning.json").write_bytes(tuning_bytes)
    env = os.environ.copy()
    env.update(
        HNUTER_TUNING_FILE=str(run / "tuning.json"), HNUTER_LOG_DIR=str(run),
        ROS_LOG_DIR=str(run / "ros"), HNUTER_HARDWARE_DRCDA_ENABLE=str(int(output)),
        HNUTER_HARDWARE_BOUNDED_TEST="0", HNUTER_HARDWARE_TASKS="0",
        HNUTER_HARDWARE_HANDOVER_S="0.5", HNUTER_ARM_AFTER_O="0",
        ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST", PYTHONUNBUFFERED="1",
    )
    env.pop("HNUTER_HARDWARE_FIRMWARE_PARAMS", None)
    if readback is not None:
        snapshot = run / "config" / "firmware_params_live.json"
        snapshot.write_text(json.dumps(readback, indent=2) + "\n")
        env["HNUTER_HARDWARE_FIRMWARE_PARAMS"] = str(snapshot)
    print(f"Run directory: {run}")
    print(f"Profile={args.profile}; output={output}; max_acc_xy={tuning['max_acc_xy']}; "
          f"servo tau +/- (s)={tuning['hardware_servo_tau_positive_s']}/"
          f"{tuning['hardware_servo_tau_negative_s']}")
    os.execve(sys.executable, [sys.executable, "-u", str(CONTROLLER)], env)


if __name__ == "__main__":
    main()
