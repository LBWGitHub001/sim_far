"""Configuration dataclasses for sim_far."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np


@dataclass
class CameraConfig:
    """Pinhole camera intrinsics, distortion, and camera-to-gimbal extrinsics.

    Coordinate convention (matching auto_aim_):
    - World / Gimbal: X forward, Y left, Z up
    - Camera (OpenCV): X right, Y down, Z forward
    """

    width: int = 1440
    height: int = 1080
    fx: float = 1800.0
    fy: float = 1800.0
    cx: float = 720.0
    cy: float = 540.0
    dist_coeffs: Tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    # Default optical-to-gimbal rotation: camera Z -> gimbal X, camera X -> -gimbal Y, camera Y -> -gimbal Z
    R_camera2gimbal: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    t_camera2gimbal: np.ndarray = field(
        default_factory=lambda: np.array([0.05, 0.0, 0.04], dtype=np.float64)
    )

    @property
    def camera_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def dist_array(self) -> np.ndarray:
        return np.array(self.dist_coeffs, dtype=np.float64).reshape(1, 5)


@dataclass
class NoiseConfig:
    """Sensor noise configuration (2D pixel corners + slight stationary IMU noise)."""

    pixel_sigma: float = 1.0
    imu_sigma_deg: float = 0.05
    quantize_pixels: bool = False


@dataclass
class EkfConfig:
    """EKF and CV-CA IMM parameters aligned with auto_aim_ target.cpp / tracker.cpp."""

    q_xyz_acc_var: float = 100.0
    q_yaw_acc_var: float = 100.0
    r_yaw: float = 4e-3
    r_pitch: float = 4e-3
    r_dist_base: float = 0.05
    r_angle_base: float = 0.04

    # Motion blur scaling terms (stationary gimbal => gimbal_omega = 0, spin blur still active)
    blur_exposure_s: float = 0.002
    blur_dist_k: float = 0.0
    blur_dist_yaw_ratio: float = 1.0
    blur_ang_k: float = 0.0

    # IMM parameters
    imm_enabled: bool = False
    imm_q_xyz: float = 25.0
    imm_q_jerk: float = 400.0
    imm_q_yaw_ca: float = 100.0
    imm_pi_cv: float = 0.96
    imm_pi_ca: float = 0.90
    imm_mu_cv: float = 0.85
    imm_p0_accel: float = 25.0
    imm_ca_tau: float = 0.5
    imm_ca_tau_pred: float = 0.5
    imm_huber_k: float = 3.0
    imm_accel_retention: float = 0.5
    imm_use_lik_r: bool = False

    # Robot geometry priors
    radius: float = 0.26
    armor_num: int = 4
    p0_15: Tuple[float, ...] = (
        0.25, 16.0, 0.25, 16.0, 0.25, 16.0, 0.4, 100.0,
        0.004, 0.004, 0.004, 0.004,
        0.010, 0.010, 0.010,
    )


@dataclass
class SimConfig:
    """Top-level simulation configuration."""

    scenario: str = "spin"
    duration_s: float = 10.0
    fps: float = 100.0
    seed: int = 42
    bullet_speed: float = 16.0
    nominal_dist: float = 5.0
    dt_pred: float = 5.0 / 16.0  # Fixed benchmark horizon: 0.3125 s
    warmup_s: float = 0.5
    max_view_angle_deg: float = 65.0
    camera: CameraConfig = field(default_factory=CameraConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
