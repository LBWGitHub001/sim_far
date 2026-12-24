"""Ballistic trajectory solver and Planner ported from auto_aim_/tasks/auto_aim/planner/planner.cpp."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from sim_far.tracker import h_armor_xyz


@dataclass
class PlannerConfig:
    """Planner & fire-gating parameters matching sentry.yaml."""

    bullet_speed: float = 16.0
    base_delay_s: float = 0.04  # low_speed_delay_time / high_speed_delay_time
    fire_thresh_linear: float = 0.060
    fire_dist_min: float = 1.0
    fire_thresh_min: float = 0.003
    fire_thresh_max: float = 0.08
    drag_k: float = 0.01875  # ballistics_fallback_k
    g: float = 9.7833

    # Optional uncertainty-aware fire gating (disabled when None)
    max_pred_sigma_m: Optional[float] = None
    max_nis_gate: Optional[float] = None
    max_mu_ca_gate: Optional[float] = None


@dataclass
class PlanResult:
    """Output of Planner.plan_at() for a single frame."""

    valid: bool
    hit_dt: float = 0.0
    target_dist: float = 0.0
    aim_yaw: float = 0.0
    aim_pitch: float = 0.0
    pred_armor_xyz: Optional[np.ndarray] = None
    pred_sigma_plane_m: float = float("nan")
    fire: bool = False


def solve_ballistic_trajectory(
    bullet_speed: float,
    dist_xy: float,
    z: float,
    drag_k: float = 0.01875,
    g: float = 9.7833,
) -> Tuple[bool, float, float]:
    """Solve (solvable, fly_time, pitch_rad) with linear air drag approximation."""
    if bullet_speed < 5.0 or dist_xy < 0.1 or not (math.isfinite(dist_xy) and math.isfinite(z)):
        return False, 0.0, 0.0

    # Iterative pitch solve with first-order drag
    pitch = math.atan2(z, dist_xy)
    fly_time = dist_xy / bullet_speed
    for _ in range(8):
        cos_p = math.cos(pitch)
        if cos_p < 1e-4:
            return False, 0.0, 0.0
        vx = bullet_speed * cos_p
        # With air drag k: x(t) = (1/k) * ln(1 + k * vx * t) => t = (exp(k*x) - 1) / (k * vx)
        if drag_k > 1e-6:
            fly_time = (math.exp(drag_k * dist_xy) - 1.0) / (drag_k * vx)
        else:
            fly_time = dist_xy / vx
        z_pred = bullet_speed * math.sin(pitch) * fly_time - 0.5 * g * fly_time * fly_time
        err_z = z - z_pred
        if abs(err_z) < 1e-4:
            break
        pitch += math.atan2(err_z, dist_xy)
        if abs(pitch) > 1.2:
            return False, 0.0, 0.0

    if not (math.isfinite(fly_time) and math.isfinite(pitch) and fly_time > 0.0):
        return False, 0.0, 0.0
    return True, fly_time, pitch


def compute_pred_sigma_plane(
    P_6d: np.ndarray,
    dt: float,
    los_xyz: np.ndarray,
) -> float:
    """Propagate [x, vx, y, vy, z, vz] covariance to t + dt and project perpendicular to LOS."""
    # P_pos(dt) = J * P_6d * J^T where J maps [x, vx, y, vy, z, vz] -> [x + vx*dt, y + vy*dt, z + vz*dt]
    J = np.array(
        [
            [1.0, dt, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, dt, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, dt],
        ],
        dtype=np.float64,
    )
    P_pos = J @ P_6d @ J.T
    los_norm = float(np.linalg.norm(los_xyz))
    if los_norm < 1e-6:
        return float(math.sqrt(max(0.0, float(np.trace(P_pos)))))
    u = los_xyz / los_norm
    P_perp = np.eye(3, dtype=np.float64) - np.outer(u, u)
    var_plane = float(np.trace(P_perp @ P_pos @ P_perp))
    return float(math.sqrt(max(0.0, var_plane)))


class AutoAimPlanner:
    """Offline Python port of auto_aim::Planner (solve_hit_dt + closest-armor aim + fire gating)."""

    def __init__(self, cfg: PlannerConfig) -> None:
        self.cfg = cfg

    def fire_thresh(self, dist: float) -> float:
        raw = self.cfg.fire_thresh_linear / max(dist, self.cfg.fire_dist_min)
        return max(self.cfg.fire_thresh_min, min(self.cfg.fire_thresh_max, raw))

    def _closest_armor_xyz(self, x: np.ndarray, armor_num: int = 4) -> Tuple[np.ndarray, float]:
        best_xyz = h_armor_xyz(x, 0, armor_num)
        min_dist = float(math.hypot(best_xyz[0], best_xyz[1]))
        for i in range(1, armor_num):
            xyz = h_armor_xyz(x, i, armor_num)
            d = float(math.hypot(xyz[0], xyz[1]))
            if d < min_dist:
                min_dist = d
                best_xyz = xyz
        return best_xyz, min_dist

    def solve_hit_dt(
        self,
        state_at_fn: Callable[[float], np.ndarray],
        armor_num: int = 4,
    ) -> Tuple[bool, float, float]:
        """3-iteration fixed-point solve for hit_dt = base_delay_s + fly_time."""
        fly_time = 0.0
        target_dist = 0.0
        for _ in range(3):
            x_pred = state_at_fn(self.cfg.base_delay_s + fly_time)
            xyz, min_dist = self._closest_armor_xyz(x_pred, armor_num)
            target_dist = min_dist
            ok, next_fly, _ = solve_ballistic_trajectory(
                self.cfg.bullet_speed,
                min_dist,
                float(xyz[2]),
                drag_k=self.cfg.drag_k,
                g=self.cfg.g,
            )
            if not ok:
                return False, 0.0, 0.0
            if abs(next_fly - fly_time) < 1e-4:
                fly_time = next_fly
                break
            fly_time = next_fly
        return True, self.cfg.base_delay_s + fly_time, target_dist

    def plan(
        self,
        state_at_fn: Callable[[float], np.ndarray],
        P_6d: np.ndarray,
        nis: float,
        mu_ca: float,
        armor_num: int = 4,
    ) -> PlanResult:
        """Compute ballistic aim point at hit_dt and evaluate fire gate."""
        ok, hit_dt, target_dist = self.solve_hit_dt(state_at_fn, armor_num=armor_num)
        if not ok:
            return PlanResult(valid=False)

        x_hit = state_at_fn(hit_dt)
        armor_xyz, min_dist = self._closest_armor_xyz(x_hit, armor_num)
        ok_traj, _, pitch = solve_ballistic_trajectory(
            self.cfg.bullet_speed,
            min_dist,
            float(armor_xyz[2]),
            drag_k=self.cfg.drag_k,
            g=self.cfg.g,
        )
        if not ok_traj:
            return PlanResult(valid=False)

        aim_yaw = math.atan2(float(armor_xyz[1]), float(armor_xyz[0]))
        sigma_plane = compute_pred_sigma_plane(P_6d, hit_dt, armor_xyz)

        fire = True
        if self.cfg.max_pred_sigma_m is not None and sigma_plane > self.cfg.max_pred_sigma_m:
            fire = False
        if self.cfg.max_nis_gate is not None and (not math.isfinite(nis) or nis > self.cfg.max_nis_gate):
            fire = False
        if self.cfg.max_mu_ca_gate is not None and mu_ca > self.cfg.max_mu_ca_gate:
            fire = False

        return PlanResult(
            valid=True,
            hit_dt=hit_dt,
            target_dist=target_dist,
            aim_yaw=aim_yaw,
            aim_pitch=pitch,
            pred_armor_xyz=armor_xyz,
            pred_sigma_plane_m=sigma_plane,
            fire=fire,
        )
