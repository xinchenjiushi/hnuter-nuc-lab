"""Replayable minimal numeric core of the affy2 SITL treatment.

The caller supplies the *advanced* 9-vector state, accepted previous command,
analytic preference, matched actuator functions and bounds, and requested
wrench. It returns a candidate command only. See check_step.py. The flight
harness retains logging, checks, prelude and terminal diagnostics separately.
"""
import numpy as np

def single_step(allocator, bounded_quadratic_step, desired, preferred, dt, limits):
    cfg = allocator.config
    if not np.isfinite(dt) or dt <= 0 or not np.all(np.isfinite(desired)):
        raise ValueError('invalid input')
    prev = allocator.command
    state = allocator.state
    limits = np.minimum(limits, cfg.servo_state_limit_rad)
    def project(u):
        return allocator._project_command(u, prev, dt, limits)
    u = project(.75*prev + .25*preferred)
    norm = cfg.command_scale
    G = allocator.model.jacobian(state)
    w = allocator.model.wrench(state)
    horizons = [cfg.horizon_s*.5, cfg.horizon_s, cfg.prediction_dt_s]
    states = allocator._predict_horizons(u, limits, horizons)
    far = np.sqrt(cfg.wrench_weight)/cfg.wrench_scale
    near = np.sqrt(cfg.immediate_wrench_weight)/cfg.wrench_scale
    far[1] *= np.sqrt(2.)
    near[1] *= np.sqrt(2.)
    A, residual = [], []
    for (x, B), scale in zip(states, [np.sqrt(.4)*far, far, near]):
        # The common geometry G is evaluated only once per solve.
        A.append(scale[:,None] * (G @ B @ np.diag(norm)))
        residual.append(scale * (w + G @ (x-state) - desired))
    A, residual = np.vstack(A), np.concatenate(residual)
    R, P = cfg.command_move_weight, cfg.command_preference_weight
    H = A.T@A + np.diag(R+P) + 1.e-8*np.eye(len(u))
    g = A.T@residual + R*(u/norm-prev/norm) + P*(u/norm-preferred/norm)
    lo, hi = project(np.full_like(prev,-1.e6)), project(np.full_like(prev,1.e6))
    dz = bounded_quadratic_step(H,g,(lo-u)/norm,(hi-u)/norm)
    if not np.all(np.isfinite(dz)):
        raise ValueError('invalid step')
    return project(u + norm*dz)
