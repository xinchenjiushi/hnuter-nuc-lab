"""Compare the baseline and experimental DRCDA allocators without ROS or PX4."""

import argparse
import csv
from dataclasses import dataclass, field, fields
import json
import math
from pathlib import Path
import sys
import time
from types import ModuleType
from typing import Iterable

import numpy as np


CONTROLLER = "hnuter_external_direct_drcda_v2_hardware.py"
WRENCH_FIELDS = (
    "wrench_fx_body_n", "wrench_fy_body_n", "wrench_fz_body_n",
    "wrench_tau_x_nm", "wrench_tau_y_nm", "wrench_tau_z_nm",
)


def load_allocator(path, module_name):
    source = path.read_text(encoding="utf-8")
    start = source.index("# DRCDA actuator layout:")
    end = source.index("\nclass BasicDifferentialAllocator", start)
    wrapper = source.index("CoreDRCDAAllocator = DRCDAAllocator", end)
    wrapper_end = source.index("\nclass HardwareVelocityCascade", wrapper)
    code = "from __future__ import annotations\n" + source[start:end] + "\n" + source[wrapper:wrapper_end]
    module = ModuleType(module_name)
    sys.modules[module_name] = module
    module.__dict__.update(
        np=np, math=math, time=time, Iterable=Iterable, dataclass=dataclass, field=field,
    )
    exec(compile(code, str(path), "exec"), module.__dict__)
    return module


def make_allocator(module, runtime, core=False):
    config = module.DRCDAConfig(**runtime["effective_allocator"])
    tuning = runtime["tuning"]
    model = module.HnuterWrenchModel(
        arm_half_span_m=tuning["HNTR_L1"],
        front_z_m=0.0 if tuning.get("HNTR_CG_3D") else tuning["HNTR_CG_Z"],
        tail_x_m=-tuning["HNTR_L2"],
    )
    allocator = module.CoreDRCDAAllocator if core else module.DRCDAAllocator
    return allocator(model, config)


def assert_equivalent(baseline, candidate, label):
    for item in fields(baseline):
        if item.name == "solve_time_ms":
            continue
        np.testing.assert_array_equal(
            getattr(baseline, item.name), getattr(candidate, item.name),
            err_msg=f"{label}: {item.name}",
        )


def replay(module, runtime, inputs):
    allocator = make_allocator(module, runtime)
    previous_session = None
    outputs = []
    for session, wrench, dt in inputs:
        if session != previous_session:
            allocator.reset(thrust_state=[14., 14., 14., 14., 3.])
            previous_session = session
        outputs.append(allocator.allocate(wrench, dt))
    return outputs


def check_boundaries(baseline, candidate, runtime):
    for module in (baseline, candidate):
        allocator = make_allocator(module, runtime)
        request = np.full(6, np.nan)
        try:
            allocator.allocate(request, .017)
        except ValueError as error:
            assert str(error) == "nonfinite requested wrench"
        else:
            raise AssertionError("An invalid wrench passed the hardware guard")

    # Compare saturation and cover the core allocator without future references.
    for core in (False, True):
        original = make_allocator(baseline, runtime, core)
        optimized = make_allocator(candidate, runtime, core)
        limits = np.full(4, .15)
        requests = (
            np.array([100., -100., 300., 25., -25., 5.]),
            np.array([-100., 100., 0., -25., 25., -5.]),
            np.array([0., 0., 58.86, 0., 0., 0.]),
        )
        for index, request in enumerate(requests):
            kwargs = {"active_angle_limits": limits}
            left = original.allocate(request, .017, **kwargs)
            right = optimized.allocate(request, .017, **kwargs)
            assert_equivalent(left, right, f"saturation case {index}, core={core}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="baseline controller .py")
    parser.add_argument("--run", type=Path, required=True, help="archived run with config and control CSV")
    args = parser.parse_args()
    candidate_path = Path(__file__).resolve().parents[1] / CONTROLLER
    baseline = load_allocator(args.baseline, "baseline_allocator")
    candidate = load_allocator(candidate_path, "experimental_allocator")
    runtime = json.loads((args.run / "config" / "drcda_v2.runtime.json").read_text(encoding="utf-8"))
    logs = sorted((args.run / "external_control" / "hardware" / "drcda_v2").glob("hnuter_*.csv"))
    if len(logs) != 1:
        raise ValueError(f"Expected exactly one control CSV, found {len(logs)} in {args.run}")
    with logs[0].open(encoding="utf-8", newline="") as handle:
        inputs = [
            (row["v2_control_session_id"], np.array([float(row[key]) for key in WRENCH_FIELDS]),
             float(row["control_dt_s"]))
            for row in csv.DictReader(handle)
        ]
    if not inputs:
        raise ValueError(f"No allocation requests found in {logs[0]}")

    check_boundaries(baseline, candidate, runtime)
    timings = {baseline: [], candidate: []}
    for order in ((baseline, candidate), (candidate, baseline), (baseline, candidate)):
        results = {}
        for module in order:
            results[module] = replay(module, runtime, inputs)
            timings[module].extend(row.solve_time_ms for row in results[module])
        for index, (left, right) in enumerate(zip(results[baseline], results[candidate])):
            assert_equivalent(left, right, f"replay sample {index}")

    print(f"{len(inputs)} logged requests matched on three passes. Saturation and invalid input checks passed.")
    for name, module in (("baseline", baseline), ("experiment", candidate)):
        median, p95, p99 = np.percentile(timings[module], [50, 95, 99])
        print(f"{name:10} median {median:.3f} ms, P95 {p95:.3f} ms, P99 {p99:.3f} ms")


if __name__ == "__main__":
    main()
