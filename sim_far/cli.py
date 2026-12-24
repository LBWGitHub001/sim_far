"""CLI entry point and top-level simulation runner for sim_far."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional

from sim_far.config import EkfConfig, NoiseConfig, SimConfig
from sim_far.metrics import compute_metrics, export_frames_csv, export_summary_json
from sim_far.rlog_replay import ReplayMetrics, export_replay_summary, replay_rlog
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

    rep_p = sub.add_parser("replay", help="Replay real-vehicle .rlog file(s)")
    rep_p.add_argument("logs", nargs="+", help="Path(s) to .rlog files or directories")
    rep_p.add_argument("--target", type=str, default="three", help="Target armor name filter (or 'all')")
    rep_p.add_argument("--estimators", type=str, default="cv_ekf,cv_ca_imm")
    rep_p.add_argument("--dt-pred", type=float, default=5.0 / 16.0)
    rep_p.add_argument("--out-dir", type=str, default="out/replay")

    srv_p = sub.add_parser("serve", help="Start OmniScope-style interactive visual replay web server")
    srv_p.add_argument("--logs-dir", type=str, default="logs")
    srv_p.add_argument("--log", type=str, default="run_1797949168200200447.rlog")
    srv_p.add_argument("--port", type=int, default=8765)
    srv_p.add_argument("--open", action="store_true")

    ver_p = sub.add_parser("verify", help="Verify forward prediction at specified horizons (ms) against future log observations")
    ver_p.add_argument("logs", nargs="+", help="Path(s) to .rlog files or directories")
    ver_p.add_argument("--horizons-ms", type=str, default="100,200,300,312.5,350,400")
    ver_p.add_argument("--hit-tol-mm", type=float, default=67.5)
    ver_p.add_argument("--out-dir", type=str, default="out/verify")

    args = parser.parse_args(argv)
    if args.cmd == "run":
        from sim_far.report_html import generate_html_report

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

    if args.cmd == "replay":
        t0 = time.perf_counter()
        log_paths: List[Path] = []
        for p_str in args.logs:
            p = Path(p_str)
            if p.is_dir():
                log_paths.extend(sorted(p.glob("*.rlog")))
            else:
                log_paths.append(p)

        est_names = [s.strip() for s in args.estimators.split(",") if s.strip()]
        target_filter = None if args.target == "all" else args.target
        all_metrics: List[ReplayMetrics] = []

        print(
            f"{'Log':<30} {'Est':<10} {'Avail':>6} {'Dist':>5} {'NIS':>6} "
            f"{'dV_rms':>7} {'AccRMS':>7} {'dW_rms':>7} {'muCA':>5} {'0.31sPln':>9} {'Hit%':>6}"
        )
        for lp in log_paths:
            res = replay_rlog(
                lp,
                target_name=target_filter,
                estimator_names=est_names,
                dt_pred=args.dt_pred,
            )
            for name, m in res.items():
                all_metrics.append(m)
                print(
                    f"{m.log_name:<30} {name:<10} {m.track_availability_rate*100:>5.1f}% "
                    f"{m.dist_median_m:>5.2f} {m.nis_mean:>6.2f} "
                    f"{m.vel_diff_rms_mps:>7.3f} {m.vel_accel_rms_mps2:>7.2f} "
                    f"{m.vyaw_diff_rms_radps:>7.3f} {m.mu_ca_mean:>5.2f} "
                    f"{m.pred_armor_plane_rmse_m*1000:>8.1f}mm {m.pred_hit_rate*100:>5.1f}%"
                )

        out_dir = Path(args.out_dir)
        export_replay_summary(all_metrics, out_dir / "replay_summary.json")
        elapsed = time.perf_counter() - t0
        print(f"\nReplayed {len(log_paths)} log(s) in {elapsed:.2f} s. Summary: {(out_dir / 'replay_summary.json').resolve()}")
        return 0

    if args.cmd == "serve":
        from sim_far.web_replay import serve_replay

        serve_replay(
            logs_dir=Path(args.logs_dir),
            default_log=args.log,
            port=args.port,
            open_browser=args.open,
        )
        return 0

    if args.cmd == "verify":
        from sim_far.verify import run_verify

        log_paths = []
        for p_str in args.logs:
            p = Path(p_str)
            if p.is_dir():
                log_paths.extend(sorted(p.glob("*.rlog")))
            else:
                log_paths.append(p)
        horizons = [float(x.strip()) for x in args.horizons_ms.split(",") if x.strip()]
        run_verify(
            log_paths=log_paths,
            horizons_ms=horizons,
            hit_tol_mm=args.hit_tol_mm,
            out_path=Path(args.out_dir) / "verify_summary.json",
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
