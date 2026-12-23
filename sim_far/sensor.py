"""2D armor corner projection and sensor noise simulator."""

from __future__ import annotations

import math
from typing import List, Tuple

import cv2
import numpy as np

from sim_far.config import CameraConfig, NoiseConfig
from sim_far.math_utils import SMALL_ARMOR_POINTS, armor_rotation_world, rot_x, rot_y, rot_z
from sim_far.types import GroundTruthFrame


class SensorSimulator:
    """Projects ground-truth visible armors using noiseless R_gimbal2world_gt
    and injects 2D pixel noise + slight stationary IMU attitude noise."""

    def __init__(self, camera: CameraConfig, noise: NoiseConfig, seed: int = 42) -> None:
        self.camera = camera
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    def project_armor(
        self,
        xyz_in_world: np.ndarray,
        yaw_in_world: float,
        pitch_in_world: float,
        R_gimbal2world_gt: np.ndarray,
    ) -> np.ndarray:
        """Project 4 small-armor corners to 2D pixel coordinates using GT gimbal pose."""
        R_a2w = armor_rotation_world(yaw_in_world, pitch_in_world)
        R_w2c = self.camera.R_camera2gimbal.T @ R_gimbal2world_gt.T
        R_a2c = R_w2c @ R_a2w
        t_a2c = self.camera.R_camera2gimbal.T @ (
            R_gimbal2world_gt.T @ xyz_in_world - self.camera.t_camera2gimbal
        )
        rvec, _ = cv2.Rodrigues(R_a2c)
        pts, _ = cv2.projectPoints(
            SMALL_ARMOR_POINTS,
            rvec,
            t_a2c.reshape(3, 1),
            self.camera.camera_matrix,
            self.camera.dist_array,
        )
        return pts.reshape(4, 2).astype(np.float64)

    def sample_imu_rotation(self, R_gimbal2world_gt: np.ndarray) -> np.ndarray:
        """Apply slight zero-mean Gaussian attitude noise to stationary gimbal IMU."""
        if self.noise.imu_sigma_deg <= 0.0:
            return R_gimbal2world_gt.copy()
        sigma_rad = math.radians(self.noise.imu_sigma_deg)
        d_roll, d_pitch, d_yaw = self.rng.normal(0.0, sigma_rad, size=3)
        R_noise = rot_z(float(d_yaw)) @ rot_y(float(d_pitch)) @ rot_x(float(d_roll))
        return R_noise @ R_gimbal2world_gt

    def observe_frame(
        self, gt: GroundTruthFrame
    ) -> Tuple[np.ndarray, List[Tuple[int, np.ndarray, np.ndarray, float]]]:
        """Generate noisy IMU rotation and list of (armor_id, pts_noisy, pts_gt, gt_yaw)."""
        R_gimbal_meas = self.sample_imu_rotation(gt.R_gimbal2world_gt)
        detections: List[Tuple[int, np.ndarray, np.ndarray, float]] = []

        for armor in gt.armors:
            if not armor.visible:
                continue
            pts_gt = self.project_armor(
                armor.xyz_in_world,
                armor.yaw_in_world,
                armor.pitch_in_world,
                gt.R_gimbal2world_gt,
            )
            armor.corners_2d_gt = pts_gt
            # Image bounds check
            if (
                np.any(pts_gt[:, 0] < 0.0)
                or np.any(pts_gt[:, 0] >= self.camera.width)
                or np.any(pts_gt[:, 1] < 0.0)
                or np.any(pts_gt[:, 1] >= self.camera.height)
            ):
                continue

            if self.noise.pixel_sigma > 0.0:
                pts_noisy = pts_gt + self.rng.normal(0.0, self.noise.pixel_sigma, size=(4, 2))
            else:
                pts_noisy = pts_gt.copy()

            if self.noise.quantize_pixels:
                pts_noisy = np.round(pts_noisy)

            detections.append((armor.armor_id, pts_noisy, pts_gt, armor.yaw_in_world))

        return R_gimbal_meas, detections
