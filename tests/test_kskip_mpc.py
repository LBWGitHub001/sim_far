"""Unit tests for k-skip scheduler, fixed-Q TinyMPC, and 1 kHz inertia-FF dual-gate gimbal."""

from __future__ import annotations

import math

import numpy as np

from sim_far.gimbal_ctrl import GimbalSimulator, make_gimbal_preset
from sim_far.planner import BoundedAccelMpc1D, compute_k_skip


def test_k_skip_heavy_vs_infantry() -> None:
    # Heavy 42mm (a_max=26 rad/s^2) facing 12 rad/s spinning target at 4.4 m -> must skip plates (k >= 2)
    k_heavy = compute_k_skip(vyaw=12.0, dist=4.4, radius=0.2, max_yaw_acc=26.0, prev_k=1)
    assert k_heavy >= 2

    # Slow target (2 rad/s) -> no skip needed
    k_slow = compute_k_skip(vyaw=2.0, dist=4.4, radius=0.2, max_yaw_acc=26.0, prev_k=1)
    assert k_slow == 1


def test_bounded_accel_mpc_tracks_smooth_sine() -> None:
    mpc = BoundedAccelMpc1D(horizon=21, dt=0.01, q_pos=9e6, r_acc=1.0, u_max=26.0)
    t = np.arange(21) * 0.01
    p_ref = 0.04 * np.sin(2.0 * math.pi * 2.0 * t)
    v0 = float((p_ref[1] - p_ref[0]) / 0.01)
    p_opt, _v_opt, u_opt = mpc.solve(p_ref, v0)
    assert np.max(np.abs(u_opt)) <= 26.0 + 1e-6
    assert abs(float(p_opt[10] - p_ref[10])) < 0.005


def test_gimbal_inertia_ff_and_dual_gate_latch() -> None:
    sim = GimbalSimulator(make_gimbal_preset("large_inertia", k_ff=1.0))
    sim.reset(0.0, 0.0)
    # Track a 2 Hz, 0.04 rad sine with inertia feedforward
    errs = []
    for k in range(100):
        t = k * 0.01
        w = 2.0 * math.pi * 2.0
        ref = 0.04 * math.sin(w * t)
        ref_v = 0.04 * w * math.cos(w * t)
        ref_a = -0.04 * w * w * math.sin(w * t)
        gy, _gyv, _gp, _gpv = sim.step(t, 0.01, ref, ref_v, 0.0, 0.0, cmd_yaw_acc=ref_a)
        if k > 20:
            errs.append(abs(gy - ref))
    assert float(np.mean(errs)) < 0.015

    # Dual gate one-shot latch: second call with same shot_seq must return False
    sim.reset(0.1, 0.0)
    sim.step(1.00, 0.01, 0.1, 0.0, 0.0, 0.0, 0.0)
    sim.step(1.01, 0.02, 0.1, 0.0, 0.0, 0.0, 0.0)
    first = sim.check_dual_gate(1.03, True, 1, 0.1, 0.0, 0.0, 0.015, 0.006, 0.5, 0.4)
    second = sim.check_dual_gate(1.031, True, 1, 0.1, 0.0, 0.0, 0.015, 0.006, 0.5, 0.4)
    assert first is True
    assert second is False
