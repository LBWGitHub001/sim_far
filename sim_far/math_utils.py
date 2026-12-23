"""Geometry and coordinate-transform utilities aligned with auto_aim_/tools/math_tools.hpp."""

from __future__ import annotations

import math

import numpy as np

# Standard small armor dimensions (matching solver.cpp)
LIGHTBAR_LENGTH = 56e-3  # m
SMALL_ARMOR_WIDTH = 135e-3  # m
ARMOR_PITCH_RAD = math.radians(15.0)

# 4 armor corners in armor local frame (x=0 plane, matching SMALL_ARMOR_POINTS in solver.cpp)
SMALL_ARMOR_POINTS = np.array(
    [
        [0.0, SMALL_ARMOR_WIDTH / 2.0, LIGHTBAR_LENGTH / 2.0],
        [0.0, -SMALL_ARMOR_WIDTH / 2.0, LIGHTBAR_LENGTH / 2.0],
        [0.0, -SMALL_ARMOR_WIDTH / 2.0, -LIGHTBAR_LENGTH / 2.0],
        [0.0, SMALL_ARMOR_WIDTH / 2.0, -LIGHTBAR_LENGTH / 2.0],
    ],
    dtype=np.float64,
)


def limit_rad(angle: float) -> float:
    """Wrap angle in radians into [-pi, pi]."""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def armor_rotation_world(yaw: float, pitch: float = ARMOR_PITCH_RAD) -> np.ndarray:
    """R_armor2world = R_z(yaw) @ R_y(pitch), matching solver.cpp."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array(
        [
            [cy * cp, -sy, cy * sp],
            [sy * cp, cy, sy * sp],
            [-sp, 0.0, cp],
        ],
        dtype=np.float64,
    )


def eulers_zyx(R: np.ndarray) -> np.ndarray:
    """Extract [yaw, pitch, roll] (intrinsic Z-Y-X) matching tools::eulers(R, 2, 1, 0)."""
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-9:
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    else:
        yaw = math.atan2(-float(R[0, 1]), float(R[1, 1]))
        roll = 0.0
    return np.array([yaw, pitch, roll], dtype=np.float64)


def xyz2ypd(xyz: np.ndarray) -> np.ndarray:
    """Convert Cartesian [x, y, z] to spherical [yaw, pitch, dist] matching auto_aim_."""
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    xy = math.hypot(x, y)
    dist = math.sqrt(x * x + y * y + z * z)
    yaw = math.atan2(y, x)
    pitch = math.atan2(z, xy)
    return np.array([yaw, pitch, dist], dtype=np.float64)


def xyz2ypd_jacobian(xyz: np.ndarray) -> np.ndarray:
    """Analytic 3x3 Jacobian d(yaw, pitch, dist)/d(x, y, z) matching tools::xyz2ypd_jacobian."""
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    xy2 = max(x * x + y * y, 1e-12)
    xy = math.sqrt(xy2)
    xyz2 = max(xy2 + z * z, 1e-12)
    xyz_norm = math.sqrt(xyz2)

    return np.array(
        [
            [-y / xy2, x / xy2, 0.0],
            [-x * z / (xyz2 * xy), -y * z / (xyz2 * xy), xy / xyz2],
            [x / xyz_norm, y / xyz_norm, z / xyz_norm],
        ],
        dtype=np.float64,
    )
