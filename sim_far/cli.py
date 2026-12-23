"""CLI entry point and top-level simulation runner for sim_far."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional

from sim_far.config import EkfConfig, NoiseConfig, SimConfig
from sim_far.metrics import compute_metrics, export_frames_csv, export_summary_json
from sim_far.report_html import generate_html_report
from sim_far.scenarios import generate_scenario
from sim_far.sensor import SensorSimulator
from sim_far.solver import PoseSolver
from sim_far.tracker import TrackerRunner
from sim_far.types import EstimatorFrame, MetricsSummary, ObservationFrame, SimulationResult


def run_simulation(
    cfg: SimConfig,
    estimator_names: Optional[List[str]] = None,
) -> SimulationResult:
    """Execute the full 6-stage deterministic simulation pipeline."""
    if estimator_names is None:
        estimator_names = ["cv_ekf", "cv_ca_imm"]

    gt_frames = generate_scenario(cfg)
    sensor = SensorSimulator(cfg.camera, cfg.noise, seed=cfg.seed)
    solver = PoseSolver(cfg.camera)

    obs_frames: List[ObservationFrame] = []
    for gt in gt_frames:
        R_gimbal_meas, detections = sensor.observe_frame(gt)
        solved_armors = []
        failures = 0
        for armor_id, pts_noisy, pts_gt, gt_yaw in detections:
            a_obs = solver.solve(
                armor_pts=pts_noisy,
                pts_gt=pts_gt,
                gt_armor_id=armor_id,
                R_gimbal2world=R_gimbal_meas,
                gt_yaw=gt_yaw,
            )
            if not a_obs.valid:
                failures += 1
            solved_armors.append(a_obs)
        obs_frames.append(
            ObservationFrame(
                frame_idx=gt.frame_idx,
                t=gt.t,
                R_gimbal2world_meas=R_gimbal_meas,
                armors=solved_armors,
                solver_failures=failures,
            )
        )

    estimators_out: Dict[str, List[EstimatorFrame]] = {}
    metrics_out: Dict[str, MetricsSummary] = {}

    for name in estimator_names:
        if name == "cv_ekf":
            ekf_cfg = EkfConfig(imm_enabled=False)
        elif name == "cv_ca_imm":
            ekf_cfg = EkfConfig(imm_enabled=True)
        else:
            raise ValueError(f"Unknown estimator: {name}")

        runner = TrackerRunner(ekf_cfg, dt_pred=cfg.dt_pred)
        est_frames = runner.run(gt_frames, obs_frames)
        estimators_out[name] = est_frames
        metrics_out[name] = compute_metrics(
            estimator_name=name,
            gt_frames=gt_frames,
            obs_frames=obs_frames,
            est_frames=est_frames,
            dt_pred=cfg.dt_pred,
            warmup_s=cfg.warmup_s,
        )

    return SimulationResult(
        scenario=cfg.scenario,
        seed=cfg.seed,
        dt_pred=cfg.dt_pred,
        gt_frames=gt_frames,
        obs_frames=obs_frames,
        estimators=estimators_out,
        metrics=metrics_out,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="sim-far", description="RoboMaster 5m auto-aim simulator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run a 5 m simulation scenario")
    run_p.add_argument("--scenario", choices=["const_vel", "spin", "accel_reverse"], default="spin")
    run_p.add_argument("--duration", type=float, default=10.0)
    run_p.add_argument("--fps", type=float, default=100.0)
    run_p.add_argument("--noise-px", type=float, default=1.0)
    run_p.add_argument("--imu-sigma-deg", type=float, default=0.05)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--estimators", type=str, default="cv_ekf,cv_ca_imm")
    run_p.add_argument("--out-dir", type=str, default="out/run")

    args = parser.parse_args(argv)
    if args.cmd == "run":
        t0 = time.perf_counter()
        cfg = SimConfig(
            scenario=args.scenario,
            duration_s=args.duration,
            fps=args.fps,
            seed=args.seed,
            noise=NoiseConfig(pixel_sigma=args.noise_px, imu_sigma_deg=args.imu_sigma_deg),
        )
        est_names = [s.strip() for s in args.estimators.split(",") if s.strip()]
        result = run_simulation(cfg, estimator_names=est_names)

        out_dir = Path(args.out_dir)
        export_summary_json(result, out_dir / "summary.json")
        export_frames_csv(result, out_dir / "frames.csv")
        generate_html_report(result, out_dir / "report.html")
        elapsed = time.perf_counter() - t0

        print(f"Scenario: {cfg.scenario} | Frames: {len(result.gt_frames)} | Elapsed: {elapsed:.2f} s")
        print(
            f"{'Estimator':<12} {'Avail':>7} {'IPPEFlip':>9} {'BA_z(mm)':>9} "
            f"{'VelRMSE':>9} {'VyawRMSE':>9} {'NEES6D':>8} {'0.31s(mm)':>10} {'HitRate':>8}"
        )
        for name, m in result.metrics.items():
            print(
                f"{name:<12} {m.track_availability_rate*100:>6.1f}% "
                f"{m.ippe_flip_rate*100:>8.2f}% {m.ba_depth_rmse_m*1000:>9.1f} "
                f"{m.vel_rmse_mps:>9.3f} {m.vyaw_rmse_radps:>9.3f} "
                f"{m.nees_6d_mean:>8.2f} {m.pred_armor_plane_rmse_m*1000:>10.1f} "
                f"{m.pred_theoretical_hit_rate*100:>7.1f}%"
            )
        print(f"Artifacts written to: {out_dir.resolve()}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
