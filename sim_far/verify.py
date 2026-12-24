"""Multi-horizon forward prediction verification against future .rlog observations."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from sim_far.planner import compute_pred_sigma_plane
from sim_far.rlog_replay import RlogData, _compute_plane_err, _ekf_cfg_from_rlog, parse_rlog
from sim_far.tracker import TargetEstimator, h_armor_xyz


@dataclass
class HorizonVerifyMetrics:
    """Verification metrics for one estimator at one forward horizon (ms)."""

    log_name: str
    estimator: str
    horizon_ms: float
    hit_tol_mm: float
    eval_pairs: int
    err_3d_rmse_mm: float
    err_plane_rmse_mm: float
    err_plane_median_mm: float
    err_plane_p95_mm: float
    pass_rate: float
    gated_pairs: int
    gated_plane_rmse_mm: float
    gated_pass_rate: float


def _closest_armor_xyz(x: np.ndarray, armor_num: int = 4) -> np.ndarray:
    best_xyz = h_armor_xyz(x, 0, armor_num)
    min_dist = float(math.hypot(best_xyz[0], best_xyz[1]))
    for i in range(1, armor_num):
        xyz = h_armor_xyz(x, i, armor_num)
        d = float(math.hypot(xyz[0], xyz[1]))
        if d < min_dist:
            min_dist = d
            best_xyz = xyz
    return best_xyz


def verify_rlog_horizons(
    data: RlogData,
    horizons_ms: List[float],
    imm_enabled: bool = True,
    estimator_name: str = "cv_ca_imm",
    hit_tol_mm: float = 67.5,
    max_pred_sigma_mm: float = 55.0,
    match_tol_s: float = 0.025,
) -> List[HorizonVerifyMetrics]:
    """Extrapolate forward by each horizon_ms and verify against future log observations."""
    ekf_cfg = _ekf_cfg_from_rlog(data.config, imm_enabled=imm_enabled)
    obs_frames = data.obs_frames
    n = len(obs_frames)
    t_arr = np.array([o.t for o in obs_frames], dtype=np.float64)

    state = "lost"
    detect_count = 0
    temp_lost_count = 0
    target: Optional[TargetEstimator] = None
    last_t: Optional[float] = None

    # Per-horizon accumulators: list of (t_target, pred_xyz, sigma_mm, nis)
    preds_by_h: Dict[float, List[tuple]] = {h: [] for h in horizons_ms}

    for obs in obs_frames:
        dt = 0.01 if last_t is None else max(1e-4, obs.t - last_t)
        last_t = obs.t
        valid_armors = [a for a in obs.armors if a.valid]
        found = False

        if state == "lost":
            if valid_armors:
                target = TargetEstimator(valid_armors[0], ekf_cfg)
                found = True
        else:
            assert target is not None
            target.predict(dt)
            if valid_armors:
                for a in valid_armors:
                    target.update(a)
                found = True

        if state == "lost":
            if found:
                state = "detecting"
                detect_count = 1
        elif state == "detecting":
            if found:
                detect_count += 1
                if detect_count >= 3:
                    state = "tracking"
            else:
                state = "lost"
                detect_count = 0
                target = None
        elif state == "tracking":
            if not found:
                state = "temp_lost"
                temp_lost_count = 1
        elif state == "temp_lost":
            if found:
                state = "tracking"
                temp_lost_count = 0
            else:
                temp_lost_count += 1
                if temp_lost_count > 15:
                    state = "lost"
                    temp_lost_count = 0
                    target = None

        if state != "lost" and target is not None:
            nis_fails = sum(target.ekf.recent_nis_failures)
            if target.diverged() or (
                len(target.ekf.recent_nis_failures) >= target.ekf.window_size
                and nis_fails >= 0.4 * target.ekf.window_size
            ):
                state = "lost"
                target = None

        if state != "tracking" or target is None:
            continue

        P_6d = target.ekf.P[:6, :6]
        nis = float(target.ekf.last_nis)
        for h_ms in horizons_ms:
            h_s = h_ms * 1e-3
            x_pred = target.state_at(h_s)
            pred_xyz = _closest_armor_xyz(x_pred, ekf_cfg.armor_num)
            sigma_mm = compute_pred_sigma_plane(P_6d, h_s, pred_xyz) * 1000.0
            preds_by_h[h_ms].append((obs.t + h_s, pred_xyz, sigma_mm, nis))

    out: List[HorizonVerifyMetrics] = []
    tol_m = hit_tol_mm * 1e-3

    for h_ms in horizons_ms:
        e3d_list: List[float] = []
        epl_list: List[float] = []
        g_epl_list: List[float] = []
        j = 0
        for t_target, pred_xyz, sigma_mm, nis in preds_by_h[h_ms]:
            while j < n and t_arr[j] < t_target:
                j += 1
            cand = -1
            best_dt = match_tol_s
            for idx in (j - 1, j):
                if 0 <= idx < n:
                    dt_err = abs(t_arr[idx] - t_target)
                    if dt_err < best_dt and obs_frames[idx].armors:
                        best_dt = dt_err
                        cand = idx
            if cand < 0:
                continue
            best_3d = float("inf")
            best_pl = float("inf")
            for obs_a in obs_frames[cand].armors:
                if not obs_a.valid:
                    continue
                e3d, epl = _compute_plane_err(pred_xyz, obs_a.xyz_in_world)
                if e3d < best_3d:
                    best_3d = e3d
                    best_pl = epl
            if math.isfinite(best_pl):
                e3d_list.append(best_3d * 1000.0)
                epl_list.append(best_pl * 1000.0)
                if sigma_mm <= max_pred_sigma_mm and math.isfinite(nis) and nis <= 9.488:
                    g_epl_list.append(best_pl * 1000.0)

        def _rmse(arr: List[float]) -> float:
            return float(math.sqrt(np.mean(np.square(arr)))) if arr else float("nan")

        out.append(
            HorizonVerifyMetrics(
                log_name=Path(data.path).name,
                estimator=estimator_name,
                horizon_ms=h_ms,
                hit_tol_mm=hit_tol_mm,
                eval_pairs=len(epl_list),
                err_3d_rmse_mm=_rmse(e3d_list),
                err_plane_rmse_mm=_rmse(epl_list),
                err_plane_median_mm=float(np.median(epl_list)) if epl_list else float("nan"),
                err_plane_p95_mm=float(np.percentile(epl_list, 95)) if epl_list else float("nan"),
                pass_rate=float(np.mean([e <= hit_tol_mm for e in epl_list])) if epl_list else float("nan"),
                gated_pairs=len(g_epl_list),
                gated_plane_rmse_mm=_rmse(g_epl_list),
                gated_pass_rate=float(np.mean([e <= hit_tol_mm for e in g_epl_list])) if g_epl_list else float("nan"),
            )
        )
    return out


def run_verify(
    log_paths: List[Path],
    horizons_ms: List[float],
    hit_tol_mm: float = 67.5,
    out_path: Optional[Path] = None,
) -> List[HorizonVerifyMetrics]:
    """Run multi-horizon verification across logs and print summary table."""
    t0 = time.perf_counter()
    all_res: List[HorizonVerifyMetrics] = []
    for lp in log_paths:
        data = parse_rlog(lp, target_name="three")
        all_res.extend(verify_rlog_horizons(data, horizons_ms, imm_enabled=False, estimator_name="cv_ekf", hit_tol_mm=hit_tol_mm))
        all_res.extend(verify_rlog_horizons(data, horizons_ms, imm_enabled=True, estimator_name="cv_ca_imm", hit_tol_mm=hit_tol_mm))

    print(f"\n=== Multi-Horizon Prediction Verification ({len(log_paths)} logs, pass_tol={hit_tol_mm} mm) ===")
    print(
        f"{'Horizon':>8} {'Estimator':<10} {'Pairs':>6} {'3D_RMSE':>9} {'PlnRMSE':>9} "
        f"{'PlnMed':>8} {'PlnP95':>8} {'Pass%':>7} {'GatedPln':>9} {'GatedPass':>9}"
    )
    for h_ms in horizons_ms:
        for est in ("cv_ekf", "cv_ca_imm"):
            rs = [r for r in all_res if r.horizon_ms == h_ms and r.estimator == est]
            pairs = sum(r.eval_pairs for r in rs)
            e3d = float(np.mean([r.err_3d_rmse_mm for r in rs]))
            epl = float(np.mean([r.err_plane_rmse_mm for r in rs]))
            med = float(np.mean([r.err_plane_median_mm for r in rs]))
            p95 = float(np.mean([r.err_plane_p95_mm for r in rs]))
            pr = float(np.mean([r.pass_rate for r in rs])) * 100.0
            gpl = float(np.nanmean([r.gated_plane_rmse_mm for r in rs]))
            gpr = float(np.nanmean([r.gated_pass_rate for r in rs])) * 100.0
            print(
                f"{h_ms:>6.1f}ms {est:<10} {pairs:>6} {e3d:>8.1f}mm {epl:>8.1f}mm "
                f"{med:>7.1f}mm {p95:>7.1f}mm {pr:>6.1f}% {gpl:>8.1f}mm {gpr:>8.1f}%"
            )

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in all_res], f, indent=2)
        print(f"\nVerified in {time.perf_counter() - t0:.2f} s. Saved to {out_path.resolve()}")
    return all_res
