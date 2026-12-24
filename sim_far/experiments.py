"""Comparative A/B experiment runner for 16 m/s auto_aim_ prediction schemes on real .rlog data."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from sim_far.config import EkfConfig
from sim_far.ekf import S_VX, S_VY, S_VZ, S_W
from sim_far.planner import AutoAimPlanner, PlannerConfig
from sim_far.rlog_replay import RlogData, _compute_plane_err, _ekf_cfg_from_rlog, parse_rlog
from sim_far.tracker import TargetEstimator


@dataclass
class ExperimentSpec:
    """Configuration for one A/B experiment variant."""

    name: str
    imm_enabled: bool = True
    r_dist_scale: float = 1.0
    q_jerk_override: Optional[float] = None
    ca_tau_pred_override: Optional[float] = None
    max_pred_sigma_m: Optional[float] = None
    max_nis_gate: Optional[float] = None
    max_mu_ca_gate: Optional[float] = None


@dataclass
class ExperimentResult:
    """Aggregated metrics for one experiment variant on one log."""

    log_name: str
    variant: str
    tracking_frames: int
    hit_dt_mean_s: float
    nis_mean: float
    vel_diff_rms_mps: float
    vel_accel_rms_mps2: float
    fire_rate: float
    all_eval_pairs: int
    all_plane_rmse_mm: float
    all_hit_rate: float
    fired_eval_pairs: int
    fired_plane_rmse_mm: float
    fired_hit_rate: float


def run_variant_on_rlog(
    data: RlogData,
    spec: ExperimentSpec,
    bullet_speed: float = 16.0,
    base_delay_s: float = 0.04,
) -> ExperimentResult:
    """Run one estimator + planner variant over a parsed RlogData sequence."""
    ekf_cfg = _ekf_cfg_from_rlog(data.config, imm_enabled=spec.imm_enabled)
    ekf_cfg.r_dist_base *= spec.r_dist_scale
    if spec.q_jerk_override is not None:
        ekf_cfg.imm_q_jerk = spec.q_jerk_override
    if spec.ca_tau_pred_override is not None:
        ekf_cfg.imm_ca_tau_pred = spec.ca_tau_pred_override

    planner = AutoAimPlanner(
        PlannerConfig(
            bullet_speed=bullet_speed,
            base_delay_s=base_delay_s,
            max_pred_sigma_m=spec.max_pred_sigma_m,
            max_nis_gate=spec.max_nis_gate,
            max_mu_ca_gate=spec.max_mu_ca_gate,
        )
    )

    obs_frames = data.obs_frames
    n = len(obs_frames)
    t_arr = np.array([o.t for o in obs_frames], dtype=np.float64)

    state = "lost"
    detect_count = 0
    temp_lost_count = 0
    target: Optional[TargetEstimator] = None
    last_t: Optional[float] = None

    nis_vals: List[float] = []
    vel_diffs: List[float] = []
    vel_accels: List[float] = []
    hit_dts: List[float] = []

    prev_vel: Optional[np.ndarray] = None
    prev_t: Optional[float] = None

    # Store (t_target, pred_armor_xyz, fired) for self-consistency evaluation
    preds: List[tuple] = []
    n_track = 0
    n_fire = 0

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
            prev_vel = None
            prev_t = None
            continue

        n_track += 1
        x = target.ekf.x
        P_6d = target.ekf.P[:6, :6]
        nis = float(target.ekf.last_nis)
        mu_ca = float(target.imm.mu[1]) if target.imm is not None else 0.0
        if math.isfinite(nis):
            nis_vals.append(nis)

        v = np.array([x[S_VX], x[S_VY], x[S_VZ]], dtype=np.float64)
        if prev_vel is not None and prev_t is not None:
            dt_v = obs.t - prev_t
            if 1e-4 < dt_v < 0.1:
                dv = float(np.linalg.norm(v - prev_vel))
                vel_diffs.append(dv)
                vel_accels.append(dv / dt_v)
        prev_vel = v
        prev_t = obs.t

        plan = planner.plan(
            state_at_fn=target.state_at,
            P_6d=P_6d,
            nis=nis,
            mu_ca=mu_ca,
            armor_num=ekf_cfg.armor_num,
        )
        if plan.valid and plan.pred_armor_xyz is not None:
            hit_dts.append(plan.hit_dt)
            if plan.fire:
                n_fire += 1
            preds.append((obs.t + plan.hit_dt, plan.pred_armor_xyz, plan.fire))

    # Evaluate future-observation self-consistency
    all_pl_sq: List[float] = []
    all_hits = 0
    fired_pl_sq: List[float] = []
    fired_hits = 0

    j = 0
    for t_target, pred_xyz, fired in preds:
        while j < n and t_arr[j] < t_target:
            j += 1
        cand = -1
        best_dt = 0.025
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
            all_pl_sq.append(best_pl * best_pl)
            if best_pl <= 0.0675:
                all_hits += 1
            if fired:
                fired_pl_sq.append(best_pl * best_pl)
                if best_pl <= 0.0675:
                    fired_hits += 1

    def _rms(vals: List[float]) -> float:
        return float(math.sqrt(np.mean(np.square(vals)))) if vals else float("nan")

    return ExperimentResult(
        log_name=Path(data.path).name,
        variant=spec.name,
        tracking_frames=n_track,
        hit_dt_mean_s=float(np.mean(hit_dts)) if hit_dts else float("nan"),
        nis_mean=float(np.mean(nis_vals)) if nis_vals else float("nan"),
        vel_diff_rms_mps=_rms(vel_diffs),
        vel_accel_rms_mps2=_rms(vel_accels),
        fire_rate=(n_fire / n_track) if n_track else 0.0,
        all_eval_pairs=len(all_pl_sq),
        all_plane_rmse_mm=(math.sqrt(float(np.mean(all_pl_sq))) * 1000.0) if all_pl_sq else float("nan"),
        all_hit_rate=(all_hits / len(all_pl_sq)) if all_pl_sq else float("nan"),
        fired_eval_pairs=len(fired_pl_sq),
        fired_plane_rmse_mm=(math.sqrt(float(np.mean(fired_pl_sq))) * 1000.0) if fired_pl_sq else float("nan"),
        fired_hit_rate=(fired_hits / len(fired_pl_sq)) if fired_pl_sq else float("nan"),
    )


DEFAULT_SPECS: List[ExperimentSpec] = [
    ExperimentSpec(name="baseline_auto_aim", imm_enabled=True),
    ExperimentSpec(name="cv_ekf_only", imm_enabled=False),
    ExperimentSpec(name="imm_r_dist_2x", imm_enabled=True, r_dist_scale=2.0),
    ExperimentSpec(name="imm_r_dist_4x", imm_enabled=True, r_dist_scale=4.0),
    ExperimentSpec(name="imm_tau_pred_0.05", imm_enabled=True, ca_tau_pred_override=0.05),
    ExperimentSpec(name="imm_tight_q_r2x", imm_enabled=True, r_dist_scale=2.0, q_jerk_override=80.0, ca_tau_pred_override=0.05),
    ExperimentSpec(name="baseline+gate_55mm", imm_enabled=True, max_pred_sigma_m=0.055, max_nis_gate=9.488),
    ExperimentSpec(name="tight_q_r2x+gate_55mm", imm_enabled=True, r_dist_scale=2.0, q_jerk_override=80.0, ca_tau_pred_override=0.05, max_pred_sigma_m=0.055, max_nis_gate=9.488),
]


def run_benchmark(log_paths: List[Path], out_path: Path) -> List[ExperimentResult]:
    """Run all DEFAULT_SPECS on log_paths and print + save comparison table."""
    t0 = time.perf_counter()
    results: List[ExperimentResult] = []
    parsed_logs = [parse_rlog(p, target_name="three") for p in log_paths]

    for data in parsed_logs:
        for spec in DEFAULT_SPECS:
            results.append(run_variant_on_rlog(data, spec))

    # Print aggregated summary across all logs
    print(f"\n=== Aggregated A/B Comparison ({len(log_paths)} logs, 16 m/s + 0.04 s delay) ===")
    print(
        f"{'Variant':<24} {'hit_dt':>6} {'NIS':>5} {'dV_rms':>7} {'AccRMS':>7} "
        f"{'Fire%':>6} {'AllPln':>8} {'AllHit':>7} {'FirePln':>8} {'FireHit':>8}"
    )
    by_var: Dict[str, List[ExperimentResult]] = {}
    for r in results:
        by_var.setdefault(r.variant, []).append(r)

    for spec in DEFAULT_SPECS:
        rs = by_var[spec.name]
        hit_dt = float(np.mean([r.hit_dt_mean_s for r in rs]))
        nis = float(np.mean([r.nis_mean for r in rs]))
        dv = float(np.mean([r.vel_diff_rms_mps for r in rs]))
        acc = float(np.mean([r.vel_accel_rms_mps2 for r in rs]))
        fr = float(np.mean([r.fire_rate for r in rs]))
        all_pl = float(np.mean([r.all_plane_rmse_mm for r in rs]))
        all_hit = float(np.mean([r.all_hit_rate for r in rs]))
        f_pl = float(np.mean([r.fired_plane_rmse_mm for r in rs]))
        f_hit = float(np.mean([r.fired_hit_rate for r in rs]))
        print(
            f"{spec.name:<24} {hit_dt:>5.3f}s {nis:>5.2f} {dv:>7.3f} {acc:>7.2f} "
            f"{fr*100:>5.1f}% {all_pl:>7.1f}mm {all_hit*100:>6.1f}% {f_pl:>7.1f}mm {f_hit*100:>7.1f}%"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"\nDone in {time.perf_counter() - t0:.2f} s. Results saved to {out_path.resolve()}")
    return results


if __name__ == "__main__":
    import sys

    paths = [Path(a) for a in sys.argv[1:]]
    if not paths:
        paths = [
            Path("logs/run_1797949168200200447.rlog"),
            Path("logs/run_1797952058869317554.rlog"),
            Path("logs/run_1797953437252282231.rlog"),
        ]
    run_benchmark(paths, Path("out/ab_bench/results.json"))
