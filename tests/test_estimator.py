"""Unit tests for 15D CV EKF, 15+18D CV-CA IMM, and h_jacobian."""

from __future__ import annotations

import math

import numpy as np

from sim_far.cli import run_simulation
from sim_far.config import NoiseConfig, SimConfig
from sim_far.math_utils import limit_rad, xyz2ypd
from sim_far.tracker import h_armor_xyz, h_jacobian


def test_h_jacobian_matches_finite_diff() -> None:
    x = np.array(
        [5.0, 0.2, 0.3, 0.5, 0.15, 0.0, 0.4, 5.0, 0.26, 0.24, 0.26, 0.24, 0.02, 0.0, 0.02],
        dtype=np.float64,
    )
    armor_id = 1
    H_ana = h_jacobian(x, armor_id, armor_num=4)

    def h_fn(xv: np.ndarray) -> np.ndarray:
        xyz = h_armor_xyz(xv, armor_id, armor_num=4)
        ypd = xyz2ypd(xyz)
        ang = limit_rad(float(xv[6]) + armor_id * math.pi / 2.0)
        return np.array([ypd[0], ypd[1], ypd[2], ang], dtype=np.float64)

    eps = 1e-6
    H_num = np.zeros_like(H_ana)
    for j in range(x.shape[0]):
        xp, xm = x.copy(), x.copy()
        xp[j] += eps
        xm[j] -= eps
        diff = h_fn(xp) - h_fn(xm)
        diff[0] = limit_rad(float(diff[0]))
        diff[1] = limit_rad(float(diff[1]))
        diff[3] = limit_rad(float(diff[3]))
        H_num[:, j] = diff / (2.0 * eps)

    assert np.allclose(H_ana, H_num, rtol=1e-4, atol=1e-5)


def test_noiseless_const_vel_convergence_and_determinism() -> None:
    cfg = SimConfig(
        scenario="const_vel",
        duration_s=3.0,
        fps=100.0,
        seed=7,
        noise=NoiseConfig(pixel_sigma=0.0, imu_sigma_deg=0.0),
    )
    res1 = run_simulation(cfg, estimator_names=["cv_ekf", "cv_ca_imm"])
    res2 = run_simulation(cfg, estimator_names=["cv_ekf", "cv_ca_imm"])

    for name in ("cv_ekf", "cv_ca_imm"):
        m1 = res1.metrics[name]
        m2 = res2.metrics[name]
        assert m1.track_availability_rate > 0.95
        assert m1.vel_rmse_mps < 0.05
        assert m1.pred_armor_3d_rmse_m < 0.02
        assert m1.vel_rmse_mps == m2.vel_rmse_mps
        assert m1.pred_armor_plane_rmse_m == m2.pred_armor_plane_rmse_m
