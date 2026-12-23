"""Stage-by-stage error decomposition metrics and JSON/CSV export."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np

from sim_far.ekf import S_VX, S_VY, S_VZ, S_W, S_X, S_Y, S_Z
from sim_far.math_utils import LIGHTBAR_LENGTH, SMALL_ARMOR_WIDTH, limit_rad
from sim_far.types import (
    EstimatorFrame,
    GroundTruthFrame,
    MetricsSummary,
    ObservationFrame,
    SimulationResult,
)

NEES_6D_THRESH_95 = 12.592
NIS_4D_THRESH_95 = 9.488


def _gt_most_facing_armor_xyz(gt: GroundTruthFrame) -> np.ndarray:
    """Return ground-truth armor center with smallest viewing angle to camera."""
    best = min(gt.armors, key=lambda a: a.view_angle_rad)
    return best.xyz_in_world


def compute_metrics(
    estimator_name: str,
    gt_frames: List[GroundTruthFrame],
    obs_frames: List[ObservationFrame],
    est_frames: List[EstimatorFrame],
    dt_pred: float,
    warmup_s: float = 0.5,
) -> MetricsSummary:
    """Compute stage-by-stage metrics excluding warmup frames."""
    n_total = len(gt_frames)
    dt = (gt_frames[1].t - gt_frames[0].t) if n_total >= 2 else 0.01
    pred_step = int(round(dt_pred / dt))

    # Frontend diagnostics across all post-warmup observations
    n_obs_valid = 0
    n_obs_total = 0
    n_ippe_flip = 0
    n_huber = 0
    n_solver_fail = 0
    ba_pos_errs: List[float] = []
    ba_depth_errs: List[float] = []
    ba_yaw_errs_deg: List[float] = []

    # Estimator diagnostics
    eval_indices = [i for i, g in enumerate(gt_frames) if g.t >= warmup_s]
    n_eval = len(eval_indices)
    n_tracked = 0

    pos_errs: List[float] = []
    vx_errs: List[float] = []
    vy_errs: List[float] = []
    vz_errs: List[float] = []
    vyaw_errs: List[float] = []
    nees_vals: List[float] = []
    nis_vals: List[float] = []
    mu_ca_vals: List[float] = []

    pred_3d_errs: List[float] = []
    pred_plane_errs: List[float] = []
    pred_hits = 0
    pred_total = 0

    for i in eval_indices:
        gt = gt_frames[i]
        obs = obs_frames[i]
        est = est_frames[i]

        n_solver_fail += obs.solver_failures
        gt_by_id = {a.armor_id: a for a in gt.armors}
        for a in obs.armors:
            n_obs_total += 1
            if not a.valid:
                continue
            n_obs_valid += 1
            if a.ippe_flipped:
                n_ippe_flip += 1
            if a.huber_activated:
                n_huber += 1
            gt_a = gt_by_id.get(a.gt_armor_id)
            if gt_a is not None:
                dp = a.xyz_in_world - gt_a.xyz_in_world
                ba_pos_errs.append(float(np.linalg.norm(dp)))
                ba_depth_errs.append(float(dp[0]))
                ba_yaw_errs_deg.append(math.degrees(limit_rad(float(a.ypr_in_world[0]) - gt_a.yaw_in_world)))

        if est.tracker_state == "lost" or not est.converged:
            continue
        n_tracked += 1

        x = est.state_x
        p_err = np.array([x[S_X], x[S_Y], x[S_Z]]) - gt.center_xyz
        pos_errs.append(float(np.linalg.norm(p_err)))
        vx_errs.append(float(x[S_VX] - gt.center_vel[0]))
        vy_errs.append(float(x[S_VY] - gt.center_vel[1]))
        vz_errs.append(float(x[S_VZ] - gt.center_vel[2]))
        vyaw_errs.append(float(x[S_W] - gt.vyaw))

        if math.isfinite(est.nees_6d):
            nees_vals.append(est.nees_6d)
        if math.isfinite(est.nis):
            nis_vals.append(est.nis)
        mu_ca_vals.append(est.mu_ca)

        # 0.3125 s forward prediction against GT most-facing armor at t + dt_pred
        j = i + pred_step
        if j < n_total and est.pred_armor_xyz is not None:
            pred_total += 1
            gt_future_xyz = _gt_most_facing_armor_xyz(gt_frames[j])
            diff = est.pred_armor_xyz - gt_future_xyz
            pred_3d_errs.append(float(np.linalg.norm(diff)))
            # Plane perpendicular to camera X-axis (lateral Y, vertical Z)
            dy = abs(float(diff[1]))
            dz = abs(float(diff[2]))
            pred_plane_errs.append(math.hypot(dy, dz))
            if dy <= SMALL_ARMOR_WIDTH / 2.0 and dz <= LIGHTBAR_LENGTH / 2.0:
                pred_hits += 1

    def _rmse(vals: List[float]) -> float:
        return float(np.sqrt(np.mean(np.square(vals)))) if vals else float("nan")

    vel_norms = [math.sqrt(a * a + b * b + c * c) for a, b, c in zip(vx_errs, vy_errs, vz_errs)]

    return MetricsSummary(
        estimator_name=estimator_name,
        total_frames=n_total,
        eval_frames=n_eval,
        track_availability_rate=(n_tracked / n_eval) if n_eval > 0 else 0.0,
        ippe_flip_rate=(n_ippe_flip / n_obs_valid) if n_obs_valid > 0 else 0.0,
        huber_activation_rate=(n_huber / n_obs_valid) if n_obs_valid > 0 else 0.0,
        solver_failure_rate=(n_solver_fail / max(1, n_obs_total + n_solver_fail)),
        ba_pos_rmse_m=_rmse(ba_pos_errs),
        ba_depth_rmse_m=_rmse(ba_depth_errs),
        ba_yaw_rmse_deg=_rmse(ba_yaw_errs_deg),
        pos_rmse_m=_rmse(pos_errs),
        vel_rmse_mps=_rmse(vel_norms),
        vx_rmse_mps=_rmse(vx_errs),
        vy_rmse_mps=_rmse(vy_errs),
        vz_rmse_mps=_rmse(vz_errs),
        vel_std_mps=float(np.std(vel_norms)) if vel_norms else float("nan"),
        vyaw_rmse_radps=_rmse(vyaw_errs),
        nees_6d_mean=float(np.mean(nees_vals)) if nees_vals else float("nan"),
        nees_6d_exceed_rate=(
            sum(1 for v in nees_vals if v > NEES_6D_THRESH_95) / len(nees_vals)
            if nees_vals
            else float("nan")
        ),
        nis_mean=float(np.mean(nis_vals)) if nis_vals else float("nan"),
        nis_exceed_rate=(
            sum(1 for v in nis_vals if v > NIS_4D_THRESH_95) / len(nis_vals)
            if nis_vals
            else float("nan")
        ),
        pred_armor_3d_rmse_m=_rmse(pred_3d_errs),
        pred_armor_plane_rmse_m=_rmse(pred_plane_errs),
        pred_theoretical_hit_rate=(pred_hits / pred_total) if pred_total > 0 else 0.0,
        mean_mu_ca=float(np.mean(mu_ca_vals)) if mu_ca_vals else 0.0,
    )


def export_summary_json(result: SimulationResult, path: Path) -> None:
    payload: Dict[str, object] = {
        "scenario": result.scenario,
        "seed": result.seed,
        "dt_pred": result.dt_pred,
        "estimators": {k: dataclasses.asdict(v) for k, v in result.metrics.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def export_frames_csv(result: SimulationResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    est_names = list(result.estimators.keys())
    headers = [
        "frame_idx",
        "t",
        "gt_x",
        "gt_y",
        "gt_z",
        "gt_vx",
        "gt_vy",
        "gt_vz",
        "gt_vyaw",
        "ippe_flipped",
    ]
    for name in est_names:
        headers.extend(
            [
                f"{name}_x",
                f"{name}_y",
                f"{name}_z",
                f"{name}_vx",
                f"{name}_vy",
                f"{name}_vz",
                f"{name}_vyaw",
                f"{name}_nis",
                f"{name}_nees6d",
                f"{name}_mu_ca",
            ]
        )

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for idx, (gt, obs) in enumerate(zip(result.gt_frames, result.obs_frames)):
            flipped = int(any(a.ippe_flipped for a in obs.armors if a.valid))
            row: List[object] = [
                gt.frame_idx,
                f"{gt.t:.4f}",
                f"{gt.center_xyz[0]:.5f}",
                f"{gt.center_xyz[1]:.5f}",
                f"{gt.center_xyz[2]:.5f}",
                f"{gt.center_vel[0]:.5f}",
                f"{gt.center_vel[1]:.5f}",
                f"{gt.center_vel[2]:.5f}",
                f"{gt.vyaw:.5f}",
                flipped,
            ]
            for name in est_names:
                ef = result.estimators[name][idx]
                x = ef.state_x
                row.extend(
                    [
                        f"{x[S_X]:.5f}",
                        f"{x[S_Y]:.5f}",
                        f"{x[S_Z]:.5f}",
                        f"{x[S_VX]:.5f}",
                        f"{x[S_VY]:.5f}",
                        f"{x[S_VZ]:.5f}",
                        f"{x[S_W]:.5f}",
                        f"{ef.nis:.4f}",
                        f"{ef.nees_6d:.4f}",
                        f"{ef.mu_ca:.4f}",
                    ]
                )
            writer.writerow(row)
