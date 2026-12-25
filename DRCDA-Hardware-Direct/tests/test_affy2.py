"""Offline regression of the deployed allocator against the original affy2 core.

There is no ROS initialization or communication. Node facilities are mocked
before constructing the controller. The reference shares the hardware model,
actuator prediction and constrained QP primitive with the controller, while
independently assembling the objective and the one-step command.
"""
import copy
import os
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import drcda_offboard as hw
from reference_affy2 import single_step


@pytest.fixture
def controller(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith("HNUTER_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HNUTER_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(hw.Node, "__init__", lambda *a, **kw: None)
    monkeypatch.setattr(hw.Node, "get_logger", lambda *a: Mock())
    monkeypatch.setattr(hw.Node, "get_clock", lambda *a: SimpleNamespace(
        now=lambda: SimpleNamespace(nanoseconds=time.time_ns())))
    for method in ("create_publisher", "create_subscription", "create_timer"):
        monkeypatch.setattr(hw.Node, method, lambda *a, **kw: Mock())
    monkeypatch.setattr(hw, "KeyboardCommandReader", Mock(), raising=False)
    node = hw.HnuterHardwareDRCDAV2Controller()
    try:
        yield node
    finally:
        if getattr(node, "_event_writer", None) is not None:
            node._event_writer.close()
        if getattr(node, "_diagnostic_file", None) is not None:
            node._diagnostic_file.close()


def test_deployed_model(controller):
    a = controller.drcda
    assert isinstance(a, hw.DRCDAAllocator)
    assert isinstance(a.model, hw.HnuterWrenchModel)
    cfg = a.config
    assert cfg.bounded_solver
    assert cfg.horizon_s == pytest.approx(0.1)
    assert cfg.prediction_dt_s == pytest.approx(0.01)
    np.testing.assert_allclose(cfg.servo_state_limit_rad, [np.pi, np.pi / 2] * 2)
    np.testing.assert_allclose(cfg.servo_command_rate_rad_s, [4.7, 2.35] * 2)
    np.testing.assert_allclose(cfg.thrust_min_n, [0., 0., 0., 0., -6.04])
    assert cfg.thrust_max_n[4] == pytest.approx(12.78)
    np.testing.assert_allclose(cfg.command_move_weight, [.035, .05] * 2 + [.006] * 4 + [.008])
    np.testing.assert_allclose(cfg.command_preference_weight, [.003, .004] * 2 + [.001] * 4 + [.002])


@pytest.mark.parametrize("synthetic_lag", [False, True], ids=["hardware", "lag_regression"])
def test_affy2_command(controller, monkeypatch, synthetic_lag):
    a = controller.drcda
    cfg = a.config
    if synthetic_lag:
        # Only this local test instance uses nonzero lag to differentiate the
        # three horizons even for small, unconstrained command increments.
        cfg.servo_tau_positive_s[:] = [.055, .085, .060, .090]
        cfg.servo_tau_negative_s[:] = [.075, .065, .085, .070]
        cfg.motor_tau_up_s[:] = [.015] * 4 + [.04]
        cfg.motor_tau_down_s[:] = [.025] * 4 + [.06]
    ref = copy.deepcopy(a)
    # The frozen reference weights Y twice inside the objective.
    ref.config.wrench_weight[:] = [1.2, 1.2, 2., 3., 3., 2.5]
    ref.config.immediate_wrench_weight = ref.config.wrench_weight.copy()
    primitive = hw.bounded_quadratic_step
    qp = Mock(wraps=primitive)
    monkeypatch.setattr(hw, "bounded_quadratic_step", qp)
    rng = np.random.default_rng(20261214)
    rates = np.r_[cfg.servo_command_rate_rad_s, cfg.thrust_command_rate_n_s]
    worst = 0.
    for i in range(128):
        dt = [.004, .008, .01, .012, .016, .02, .023, .032][i % 8]
        limits = cfg.servo_state_limit_rad.copy()
        if i % 3 == 0:
            limits *= rng.uniform(.15, .95, 4)
        lo = np.r_[-limits, cfg.thrust_min_n]
        hi = np.r_[limits, cfg.thrust_max_n]
        prev = rng.uniform(lo, hi)
        if i % 4 == 0:
            # Exercise both signs, zero main thrust and reversible tail limits.
            prev = np.where((np.arange(9) + i // 4) % 2, lo, hi)
        elif i % 4 == 1:
            prev = np.r_[np.zeros(4), np.full(4, 11.5), 1.]
        initial = np.clip(prev + rng.normal(0., .02, 9) * cfg.command_scale, lo, hi)
        preferred = np.clip(prev + rng.normal(0., .07, 9) * cfg.command_scale, lo, hi)
        desired = a.model.wrench(prev) + rng.normal(0., [3., 6., 5., 1., 1., .3])
        for solver in (a, ref):
            solver.reset(initial[:4], initial[4:])
            solver.accept_published_command(prev.copy())
        # The independent routine expects the state *after* propagation.
        ref._advance_state(dt)
        expected = single_step(ref, primitive, desired, preferred, dt, limits)
        qp.reset_mock()
        actual = a.allocate(desired, dt, preferred, limits)
        assert actual.status == "solved" and actual.iterations == 1
        assert qp.call_count == 1
        np.testing.assert_allclose(a.state, ref.state, rtol=0., atol=1e-12)
        err = np.max(np.abs(actual.command - expected) / cfg.command_scale)
        assert err <= 1e-9, (i, dt, err)
        worst = max(worst, err)
        assert np.all(actual.command >= lo - 1e-10)
        assert np.all(actual.command <= hi + 1e-10)
        assert np.all(np.abs(actual.command - prev) <= rates * dt + 1e-10)
        np.testing.assert_allclose(a.held_solution, actual.command, rtol=0., atol=1e-12)
    print(f"128 cases, synthetic_lag={synthetic_lag}, max scaled error={worst:.3g}")


def test_solver_failure_cannot_supply_an_alternate_command(controller, monkeypatch):
    a = controller.drcda
    a.reset(np.zeros(4), [11., 11., 11., 11., 1.])
    before = a.held_solution.copy()
    failed = Mock(side_effect=np.linalg.LinAlgError("injected failure"))
    monkeypatch.setattr(hw, "bounded_quadratic_step", failed)
    fallback = Mock(side_effect=AssertionError("unexpected replacement allocator"))
    monkeypatch.setattr(a, "_motor_only_fallback", fallback, raising=False)
    with pytest.raises((RuntimeError, ValueError, np.linalg.LinAlgError)):
        a.allocate([1., 2., 46., 0., 0., 0.], .01, before.copy())
    failed.assert_called_once()
    fallback.assert_not_called()
    np.testing.assert_array_equal(a.held_solution, before)
