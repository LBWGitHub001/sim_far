"""Unit tests for PoseSolver (IPPE + 4-DoF analytic BA)."""

from __future__ import annotations

import math

import numpy as np

from sim_far.config import CameraConfig, NoiseConfig
from sim_far.math_utils import ARMOR_PITCH_RAD, SMALL_ARMOR_POINTS, limit_rad
from sim_far.sensor import SensorSimulator
from sim_far.solver import PoseSolver


def test_noiseless_5m_pose_recovery() -> None:
    cam = CameraConfig()
    sensor = SensorSimulator(cam, NoiseConfig(pixel_sigma=0.0, imu_sigma_deg=0.0), seed=0)
    solver = PoseSolver(cam)
    R_g2w = np.eye(3)

    for yaw_deg in (-35.0, 0.0, 28.0):
        gt_xyz = np.array([5.0, 0.4, 0.15], dtype=np.float64)
        gt_yaw = math.radians(yaw_deg)
        pts = sensor.project_armor(gt_xyz, gt_yaw, ARMOR_PITCH_RAD, R_g2w)
        obs = solver.solve(pts, pts, gt_armor_id=0, R_gimbal2world=R_g2w, gt_yaw=gt_yaw)

        assert obs.valid
        assert not obs.ippe_flipped
        assert np.linalg.norm(obs.xyz_in_world - gt_xyz) < 1e-4
        assert abs(limit_rad(obs.ypr_in_world[0] - gt_yaw)) < 1e-4


def test_huber_activation_on_outlier_corner() -> None:
    cam = CameraConfig()
    sensor = SensorSimulator(cam, NoiseConfig(pixel_sigma=0.0, imu_sigma_deg=0.0), seed=0)
    solver = PoseSolver(cam)
    R_g2w = np.eye(3)

    gt_xyz = np.array([5.0, 0.0, 0.1], dtype=np.float64)
    gt_yaw = math.radians(15.0)
    pts_gt = sensor.project_armor(gt_xyz, gt_yaw, ARMOR_PITCH_RAD, R_g2w)
    pts_outlier = pts_gt.copy()
    pts_outlier[0, 1] += 15.0  # non-rigid vertical outlier > 3.0 px Huber delta

    obs = solver.solve(pts_outlier, pts_gt, gt_armor_id=0, R_gimbal2world=R_g2w, gt_yaw=gt_yaw)
    assert obs.valid
    assert obs.huber_activated


def test_ba_analytic_gradient_matches_finite_diff() -> None:
    cam = CameraConfig()
    solver = PoseSolver(cam)
    R_w2c = cam.R_camera2gimbal.T
    sp, cp = math.sin(ARMOR_PITCH_RAD), math.cos(ARMOR_PITCH_RAD)
    q_pts = np.array(
        [[cp * p[0] + sp * p[2], p[1], -sp * p[0] + cp * p[2]] for p in SMALL_ARMOR_POINTS],
        dtype=np.float64,
    )
    t = np.array([0.1, -0.05, 5.0], dtype=np.float64)
    yaw = 0.25
    # Synthetic perturbed observations
    obs_pts = np.array([[710.0, 530.0], [740.0, 531.0], [741.0, 545.0], [709.0, 544.0]])

    ok, cost0, _, g, _ = solver._ba_eval(t, yaw, q_pts, obs_pts, R_w2c, need_hg=True)
    assert ok and g is not None

    eps = 1e-6
    g_num = np.zeros(4, dtype=np.float64)
    for d in range(3):
        t_p, t_m = t.copy(), t.copy()
        t_p[d] += eps
        t_m[d] -= eps
        _, cp_val, _, _, _ = solver._ba_eval(t_p, yaw, q_pts, obs_pts, R_w2c, need_hg=False)
        _, cm_val, _, _, _ = solver._ba_eval(t_m, yaw, q_pts, obs_pts, R_w2c, need_hg=False)
        g_num[d] = (cp_val - cm_val) / (2.0 * eps)
    _, cp_y, _, _, _ = solver._ba_eval(t, yaw + eps, q_pts, obs_pts, R_w2c, need_hg=False)
    _, cm_y, _, _, _ = solver._ba_eval(t, yaw - eps, q_pts, obs_pts, R_w2c, need_hg=False)
    g_num[3] = (cp_y - cm_y) / (2.0 * eps)

    # cost = sum(r^2), so d(cost)/dx = 2 * g
    assert np.allclose(2.0 * g, g_num, rtol=1e-4, atol=1e-3)
