"""Core data structures for sim_far."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class ArmorGroundTruth:
    """Ground-truth 3D state of a single armor plate."""

    armor_id: int
    xyz_in_world: np.ndarray  # (3,)
    yaw_in_world: float
    pitch_in_world: float
    view_angle_rad: float
    visible: bool
    corners_2d_gt: Optional[np.ndarray] = None  # (4, 2)


@dataclass
class GroundTruthFrame:
    """Ground-truth target and camera state at a single simulation timestamp."""

    frame_idx: int
    t: float
    center_xyz: np.ndarray  # (3,)
    center_vel: np.ndarray  # (3,)
    center_acc: np.ndarray  # (3,)
    yaw: float
    vyaw: float
    radii: np.ndarray  # (4,)
    heights: np.ndarray  # (3,) h1, h2, h3 relative to armor 0
    R_gimbal2world_gt: np.ndarray  # (3, 3)
    armors: List[ArmorGroundTruth] = field(default_factory=list)


@dataclass
class ArmorObservation:
    """Single-armor 2D detection and PoseSolver (IPPE + 4-DoF BA) output."""

    gt_armor_id: int
    points_2d: np.ndarray  # (4, 2) noisy observed corners
    points_2d_gt: np.ndarray  # (4, 2) ground-truth corners
    points_2d_reproj: Optional[np.ndarray] = None  # (4, 2) BA reprojected corners
    xyz_in_gimbal: np.ndarray = field(default_factory=lambda: np.zeros(3))
    xyz_in_world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ypd_in_world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ypr_in_gimbal: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ypr_in_world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw_raw: float = 0.0
    reproj_error: float = 0.0
    reproj_error_max: float = 0.0
    valid: bool = False
    ippe_flipped: bool = False
    huber_activated: bool = False
    ba_iters: int = 0


@dataclass
class ObservationFrame:
    """All sensor & pose-solver outputs for one frame."""

    frame_idx: int
    t: float
    R_gimbal2world_meas: np.ndarray  # (3, 3)
    armors: List[ArmorObservation] = field(default_factory=list)
    solver_failures: int = 0


@dataclass
class EstimatorFrame:
    """State-estimator output for one frame."""

    frame_idx: int
    t: float
    tracker_state: str  # "lost" | "detecting" | "tracking" | "temp_lost"
    converged: bool
    state_x: np.ndarray  # (15,) or (18,)
    cov_P_diag: np.ndarray  # (15,) or (18,)
    cov_P_6d: np.ndarray  # (6, 6) [x, vx, y, vy, z, vz] covariance for NEES
    nis: float
    nees_6d: float
    mu_cv: float
    mu_ca: float
    pred_armor_xyz: Optional[np.ndarray] = None  # (3,) most camera-facing armor at t + dt_pred
    pred_center_xyz: Optional[np.ndarray] = None  # (3,) predicted center at t + dt_pred
    matched_id: int = -1


@dataclass
class MetricsSummary:
    """Aggregated stage-by-stage error decomposition metrics for one estimator."""

    estimator_name: str
    total_frames: int
    eval_frames: int
    track_availability_rate: float
    ippe_flip_rate: float
    huber_activation_rate: float
    solver_failure_rate: float
    ba_pos_rmse_m: float
    ba_depth_rmse_m: float
    ba_yaw_rmse_deg: float
    pos_rmse_m: float
    vel_rmse_mps: float
    vx_rmse_mps: float
    vy_rmse_mps: float
    vz_rmse_mps: float
    vel_std_mps: float
    vyaw_rmse_radps: float
    nees_6d_mean: float
    nees_6d_exceed_rate: float
    nis_mean: float
    nis_exceed_rate: float
    pred_armor_3d_rmse_m: float
    pred_armor_plane_rmse_m: float
    pred_theoretical_hit_rate: float
    mean_mu_ca: float


@dataclass
class SimulationResult:
    """Full simulation output supporting multi-estimator A/B comparison."""

    scenario: str
    seed: int
    dt_pred: float
    gt_frames: List[GroundTruthFrame]
    obs_frames: List[ObservationFrame]
    estimators: Dict[str, List[EstimatorFrame]]
    metrics: Dict[str, MetricsSummary]
