"""Write experiment streams on a background thread with bounded memory."""
import csv
import json
import math
import time
from contextlib import ExitStack
from queue import Empty, Full, Queue
from threading import Event, Thread

import numpy as np


def json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return json_value(value.tolist())
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "get_fields_and_field_types"):
        from rosidl_runtime_py.convert import message_to_ordereddict
        return json_value(message_to_ordereddict(value))
    return value


class ExperimentLog:
    def __init__(self, directory):
        self.directory = directory
        self.pending = Queue(maxsize=4096)
        self.stop = Event()
        self.dropped = 0
        self.error = ""
        self.thread = Thread(target=self.write, name="sysid-log", daemon=True)
        self.thread.start()

    def append(self, stream, now, row):
        try:
            self.pending.put_nowait((stream, now, row))
        except Full:
            self.dropped += 1

    def write(self):
        streams = {}
        stats = {}
        try:
            with ExitStack() as stack:
                while not self.stop.is_set() or not self.pending.empty():
                    try:
                        name, now, row = self.pending.get(timeout=0.1)
                    except Empty:
                        continue
                    if name not in streams:
                        stream = stack.enter_context(
                            (self.directory / name).open("w", encoding="utf-8", newline=""))
                        streams[name] = csv.writer(stream) if name.endswith(".csv") else stream
                    if name.endswith(".csv"):
                        streams[name].writerow([
                            json.dumps(json_value(value), allow_nan=False)
                            if isinstance(value, dict) else value for value in row])
                    else:
                        if name == "allocation.jsonl":
                            add_model_vectors(row)
                        streams[name].write(json.dumps(json_value(row), allow_nan=False) + "\n")
                    if now is None:
                        continue
                    count, first, last = stats.get(name, (0, now, now))
                    stats[name] = count + 1, min(first, now), max(last, now)
            summary = {}
            for name, (count, first, last) in stats.items():
                summary[name] = {"rows": count, "time_span_s": last - first,
                                 "mean_hz": (count - 1) / (last - first)
                                 if count > 1 and last > first else None}
            (self.directory / "recording_summary.json").write_text(
                json.dumps({"dropped_rows": self.dropped, "streams": summary}, indent=2),
                encoding="utf-8")
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            self.error = str(exc)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5.)
        return not self.thread.is_alive() and not self.error


class ControlRows:
    def __init__(self, log):
        self.log = log

    def writerow(self, row):
        stamp = None if row[0] == "time_s" else time.monotonic()
        self.log.append("control_log.csv", stamp, row)


def add_model_vectors(row):
    model = row.pop("model")
    state = row["predicted_state"]
    directions = model._rotor_directions(state[:4])
    forces = state[4:, None] * directions
    moments = np.cross(model.positions, forces) + (
        model.spin_sign[:, None] * model.reaction_torque_ratio_m * forces)
    row["nominal_unit_force_n"] = [forces[:2].sum(axis=0), forces[2:4].sum(axis=0), forces[4]]
    row["nominal_unit_moment_nm"] = [moments[:2].sum(axis=0), moments[2:4].sum(axis=0), moments[4]]
    row["nominal_jacobian_at_predicted_state"] = model.jacobian(state)
