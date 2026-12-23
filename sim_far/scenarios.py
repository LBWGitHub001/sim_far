"""5 m benchmark scenario and ground-truth trajectory generators."""

from __future__ import annotations

import math
from typing import List

import numpy as np

from sim_far.config import SimConfig
from sim_far.math_utils import ARMOR_PITCH_RAD, limit_rad
from sim_far.types import ArmorGroundTruth, GroundTruthFrame


def _compute_armors(
    center_xyz: np.ndarray,
    yaw: float,
    radii: np.ndarray,
    heights: np.ndarray,
    max_view_angle_rad: float,
) -> List[ArmorGroundTruth]:
    """Compute 4 armor poses and visibility (grazing-angle cutoff)."""
    armors: List[ArmorGroundTruth] = []
    for i in range(4):
        angle = limit_rad(yaw + i * (math.pi / 2.0))
        r = float(radii[i])
        dz = 0.0 if i == 0 else float(heights[i - 1])
        ax = float(center_xyz[0]) - r * math.cos(angle)
        ay = float(center_xyz[1]) - r * math.sin(angle)
        az = float(center_xyz[2]) + dz
        armor_xyz = np.array([ax, ay, az], dtype=np.float64)

        # Line-of-sight azimuth from origin (stationary camera) to armor
        los_yaw = math.atan2(ay, ax)
        # Armor outward normal points along -cos(angle), -sin(angle) in world XY,
        # so when angle == los_yaw the armor faces directly toward the camera.
        view_angle = abs(limit_rad(angle - los_yaw))
        visible = view_angle <= max_view_angle_rad

        armors.append(
            ArmorGroundTruth(
                armor_id=i,
                xyz_in_world=armor_xyz,
                yaw_in_world=angle,
                pitch_in_world=ARMOR_PITCH_RAD,
                view_angle_rad=view_angle,
                visible=visible,
            )
        )
    return armors


def generate_scenario(cfg: SimConfig) -> List[GroundTruthFrame]:
    """Generate deterministic ground-truth frames for a 5 m scenario.

    Supported scenarios:
    - const_vel: constant-velocity lateral + slight oblique strafe at ~5 m.
    - spin: 6 rad/s standard spinning target (小陀螺) with slow lateral drift at ~5 m.
    - accel_reverse: step acceleration & direction reversal at ~5 m.
    """
    n_frames = int(round(cfg.duration_s * cfg.fps))
    dt = 1.0 / cfg.fps
    max_view_rad = math.radians(cfg.max_view_angle_deg)

    # Standard 4-armor chassis geometry (slight asymmetry to test r0..r3, h1..h3)
    radii = np.array([0.26, 0.24, 0.26, 0.24], dtype=np.float64)
    heights = np.array([0.02, 0.0, 0.02], dtype=np.float64)
    R_gimbal_gt = np.eye(3, dtype=np.float64)

    frames: List[GroundTruthFrame] = []

    if cfg.scenario == "const_vel":
        pos = np.array([cfg.nominal_dist, -1.2, 0.15], dtype=np.float64)
        vel = np.array([0.15, 0.60, 0.0], dtype=np.float64)
        acc = np.zeros(3, dtype=np.float64)
        yaw = 0.0
        vyaw = 0.0
        for k in range(n_frames):
            t = k * dt
            p = pos + vel * t
            armors = _compute_armors(p, yaw, radii, heights, max_view_rad)
            frames.append(
                GroundTruthFrame(
                    frame_idx=k,
                    t=t,
                    center_xyz=p.copy(),
                    center_vel=vel.copy(),
                    center_acc=acc.copy(),
                    yaw=yaw,
                    vyaw=vyaw,
                    radii=radii.copy(),
                    heights=heights.copy(),
                    R_gimbal2world_gt=R_gimbal_gt.copy(),
                    armors=armors,
                )
            )
    elif cfg.scenario == "spin":
        pos = np.array([cfg.nominal_dist, -0.8, 0.15], dtype=np.float64)
        vel = np.array([0.05, 0.25, 0.0], dtype=np.float64)
        acc = np.zeros(3, dtype=np.float64)
        yaw0 = 0.15
        vyaw = 6.0  # rad/s
        for k in range(n_frames):
            t = k * dt
            p = pos + vel * t
            yaw = limit_rad(yaw0 + vyaw * t)
            armors = _compute_armors(p, yaw, radii, heights, max_view_rad)
            frames.append(
                GroundTruthFrame(
                    frame_idx=k,
                    t=t,
                    center_xyz=p.copy(),
                    center_vel=vel.copy(),
                    center_acc=acc.copy(),
                    yaw=yaw,
                    vyaw=vyaw,
                    radii=radii.copy(),
                    heights=heights.copy(),
                    R_gimbal2world_gt=R_gimbal_gt.copy(),
                    armors=armors,
                )
            )
    elif cfg.scenario == "accel_reverse":
        pos = np.array([cfg.nominal_dist, -0.6, 0.15], dtype=np.float64)
        vel = np.array([0.0, 0.8, 0.0], dtype=np.float64)
        yaw = 0.05
        vyaw = 0.0
        for k in range(n_frames):
            t = k * dt
            # Periodic step reversal in lateral acceleration
            phase = t % 4.0
            if phase < 1.5:
                acc = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            elif phase < 2.0:
                acc = np.array([0.0, -3.2, 0.0], dtype=np.float64)
            elif phase < 3.5:
                acc = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            else:
                acc = np.array([0.0, 3.2, 0.0], dtype=np.float64)

            armors = _compute_armors(pos, yaw, radii, heights, max_view_rad)
            frames.append(
                GroundTruthFrame(
                    frame_idx=k,
                    t=t,
                    center_xyz=pos.copy(),
                    center_vel=vel.copy(),
                    center_acc=acc.copy(),
                    yaw=yaw,
                    vyaw=vyaw,
                    radii=radii.copy(),
                    heights=heights.copy(),
                    R_gimbal2world_gt=R_gimbal_gt.copy(),
                    armors=armors,
                )
            )
            pos = pos + vel * dt + 0.5 * acc * dt * dt
            vel = vel + acc * dt
    else:
        raise ValueError(f"Unknown scenario: {cfg.scenario}")

    return frames
