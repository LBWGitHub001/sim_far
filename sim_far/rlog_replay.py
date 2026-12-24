"""Real-vehicle .rlog parser, offline replay runner, and self-consistency metrics."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from sim_far.config import EkfConfig
from sim_far.ekf import S_VX, S_VY, S_VZ, S_W, S_X, S_Y, S_Z
from sim_far.tracker import TrackerRunner
from sim_far.types import ArmorObservation, EstimatorFrame, GroundTruthFrame, ObservationFrame

CHI2_4_95 = 9.487729036781154


@dataclass
class LoggedFrame:
    """On-car logged estimator snapshot for a single frame."""

    frame_idx: int
    t: float
    state: str
    ekf_xyz: np.ndarray  # (3,)
    ekf_vel: np.ndarray  # (3,)
    ekf_yaw: float
    ekf_vyaw: float
    nis: float
    mu_cv: float
    mu_ca: float


@dataclass
class RlogData:
    """Parsed .rlog sequence ready for offline replay."""

    path: str
    target_name: str
    config: Dict[str, Any]
    obs_frames: List[ObservationFrame]
    logged_frames: List[LoggedFrame]


@dataclass
class ReplayMetrics:
    """Quantitative metrics for real-log offline replay (no synthetic GT)."""

    log_name: str
    estimator_name: str
    total_frames: int
    tracking_frames: int
    track_availability_rate: float
    duration_s: float
    fps_mean: float
    dist_median_m: float
    nis_mean: float
    nis_p95: float
    nis_exceed_rate: float
    vel_norm_mean_mps: float
    vel_norm_p95_mps: float
    vel_diff_rms_mps: float
    vel_accel_rms_mps2: float
    vyaw_abs_mean_radps: float
    vyaw_diff_rms_radps: float
    mu_ca_mean: float
    mu_ca_gt_05_rate: float
    pred_eval_pairs: int
    pred_armor_3d_rmse_m: float
    pred_armor_plane_rmse_m: float
    pred_hit_rate: float


def iter_rlog_json(path: Path) -> Iterator[Tuple[int, bytes]]:
    """Yield (timestamp_ns, json_bytes) for all type-0 records in an RLG2 file."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"RLG2":
            raise ValueError(f"Unsupported rlog magic in {path}: {magic!r}")
        while True:
            hdr = f.read(13)
            if len(hdr) < 13:
                break
            rec_type, ts, length = struct.unpack("<BQI", hdr)
            if rec_type == 0:
                payload = f.read(length)
                if len(payload) < length:
                    break
                yield ts, payload
            elif rec_type == 1:
                f.seek(length, 1)
                blen_b = f.read(4)
                if len(blen_b) < 4:
                    break
                blen = struct.unpack("<I", blen_b)[0]
                f.seek(blen, 1)
            else:
                break


def _quat_to_rotmat(q: List[float]) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to 3x3 rotation matrix."""
    if len(q) != 4:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def parse_rlog(path: Path, target_name: Optional[str] = "three") -> RlogData:
    """Parse an RLG2 file into ObservationFrame and LoggedFrame sequences."""
    cfg: Dict[str, Any] = {}
    obs_frames: List[ObservationFrame] = []
    logged_frames: List[LoggedFrame] = []

    frame_idx = 0
    for _ts, payload in iter_rlog_json(path):
        if b'"q_xyz_acc_var"' in payload and not cfg:
            try:
                cfg = json.loads(payload)
            except json.JSONDecodeError:
                pass
            continue

        if b'"armors"' not in payload:
            continue

        d = json.loads(payload)
        t_val = d.get("t")
        if t_val is None:
            continue
        t = float(t_val)
        R_g2w = _quat_to_rotmat(d.get("gimbal_q", [1.0, 0.0, 0.0, 0.0]))

        armors_out: List[ArmorObservation] = []
        for a in d.get("armors", []):
            if not a.get("solved", False):
                continue
            if target_name is not None and a.get("name") != target_name:
                continue
            xyz = np.array(a.get("xyz", [0.0, 0.0, 0.0]), dtype=np.float64)
            ypd = np.array(a.get("ypd", [0.0, 0.0, 0.0]), dtype=np.float64)
            ypr = np.array(a.get("ypr", [0.0, 0.0, 0.0]), dtype=np.float64)
            xyz_g = np.array(a.get("xyz_gimbal", [0.0, 0.0, 0.0]), dtype=np.float64)
            ypr_g = np.array(a.get("ypr_gimbal", [0.0, 0.0, 0.0]), dtype=np.float64)
            pts = np.array(a.get("points", [[0.0, 0.0]] * 4), dtype=np.float64)
            if ypd[2] <= 0.1 or not np.all(np.isfinite(xyz)):
                continue
            armors_out.append(
                ArmorObservation(
                    gt_armor_id=-1,
                    points_2d=pts,
                    points_2d_gt=pts,
                    xyz_in_gimbal=xyz_g,
                    xyz_in_world=xyz,
                    ypd_in_world=ypd,
                    ypr_in_gimbal=ypr_g,
                    ypr_in_world=ypr,
                    yaw_raw=float(a.get("yaw_raw", ypr[0])),
                    valid=True,
                )
            )

        obs_frames.append(
            ObservationFrame(
                frame_idx=frame_idx,
                t=t,
                R_gimbal2world_meas=R_g2w,
                armors=armors_out,
                solver_failures=0,
            )
        )
        logged_frames.append(
            LoggedFrame(
                frame_idx=frame_idx,
                t=t,
                state=str(d.get("state", "lost")),
                ekf_xyz=np.array(
                    [float(d.get("ekf_x", 0.0)), float(d.get("ekf_y", 0.0)), float(d.get("ekf_z", 0.0))],
                    dtype=np.float64,
                ),
                ekf_vel=np.array(
                    [float(d.get("ekf_vx", 0.0)), float(d.get("ekf_vy", 0.0)), float(d.get("ekf_vz", 0.0))],
                    dtype=np.float64,
                ),
                ekf_yaw=float(d.get("ekf_yaw", 0.0)),
                ekf_vyaw=float(d.get("ekf_vyaw", 0.0)),
                nis=float(d.get("nis", float("nan"))),
                mu_cv=float(d.get("mu_cv", 1.0)),
                mu_ca=float(d.get("mu_ca", 0.0)),
            )
        )
        frame_idx += 1

    return RlogData(
        path=str(path),
        target_name=target_name or "all",
        config=cfg,
        obs_frames=obs_frames,
        logged_frames=logged_frames,
    )


def _dummy_gt_frames(obs_frames: List[ObservationFrame]) -> List[GroundTruthFrame]:
    """Create lightweight placeholder GroundTruthFrames for TrackerRunner."""
    z3 = np.zeros(3, dtype=np.float64)
    r4 = np.full(4, 0.2, dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    return [
        GroundTruthFrame(
            frame_idx=o.frame_idx,
            t=o.t,
            center_xyz=z3,
            center_vel=z3,
            center_acc=z3,
            yaw=0.0,
            vyaw=0.0,
            radii=r4,
            heights=z3,
            R_gimbal2world_gt=eye3,
        )
        for o in obs_frames
    ]


def _ekf_cfg_from_rlog(rlog_cfg: Dict[str, Any], imm_enabled: bool) -> EkfConfig:
    """Build EkfConfig matching on-car logged parameters when available."""
    base = EkfConfig(imm_enabled=imm_enabled)
    if not rlog_cfg:
        return base
    return EkfConfig(
        imm_enabled=imm_enabled,
        armor_num=int(rlog_cfg.get("normal_armor_num", base.armor_num)),
        radius=float(rlog_cfg.get("normal_radius", base.radius)),
        q_xyz_acc_var=float(rlog_cfg.get("q_xyz_acc_var", base.q_xyz_acc_var)),
        q_yaw_acc_var=float(rlog_cfg.get("q_yaw_acc_var", base.q_yaw_acc_var)),
        r_angle_base=float(rlog_cfg.get("r_angle_base", base.r_angle_base)),
        r_dist_base=float(rlog_cfg.get("r_dist_base", base.r_dist_base)),
        r_yaw=float(rlog_cfg.get("r_yaw", base.r_yaw)),
        r_pitch=float(rlog_cfg.get("r_pitch", base.r_pitch)),
        imm_pi_cv=float(rlog_cfg.get("imm_pi_cv", base.imm_pi_cv)),
        imm_pi_ca=float(rlog_cfg.get("imm_pi_ca", base.imm_pi_ca)),
        imm_mu_cv=float(rlog_cfg.get("imm_mu_cv", base.imm_mu_cv)),
        imm_ca_tau=float(rlog_cfg.get("imm_ca_tau", base.imm_ca_tau)),
        imm_ca_tau_pred=float(rlog_cfg.get("imm_ca_tau_pred", base.imm_ca_tau_pred)),
        imm_q_jerk=float(rlog_cfg.get("imm_q_jerk", base.imm_q_jerk)),
        imm_q_xyz=float(rlog_cfg.get("imm_q_xyz", base.imm_q_xyz)),
        imm_q_yaw_ca=float(rlog_cfg.get("imm_q_yaw_ca", base.imm_q_yaw_ca)),
        imm_p0_accel=float(rlog_cfg.get("imm_p0_accel", base.imm_p0_accel)),
        imm_accel_retention=float(rlog_cfg.get("imm_accel_retention", base.imm_accel_retention)),
        imm_huber_k=float(rlog_cfg.get("imm_huber_k", base.imm_huber_k)),
    )


def _compute_plane_err(pred_xyz: np.ndarray, obs_xyz: np.ndarray) -> Tuple[float, float]:
    """Compute (3D error, armor-plane error perpendicular to LOS)."""
    diff = pred_xyz - obs_xyz
    err_3d = float(np.linalg.norm(diff))
    los_norm = float(np.linalg.norm(obs_xyz))
    if los_norm < 1e-6:
        return err_3d, err_3d
    u_los = obs_xyz / los_norm
    err_plane = float(np.linalg.norm(diff - float(np.dot(diff, u_los)) * u_los))
    return err_3d, err_plane


def compute_replay_metrics(
    log_name: str,
    estimator_name: str,
    obs_frames: List[ObservationFrame],
    est_frames: List[EstimatorFrame],
    dt_pred: float = 5.0 / 16.0,
    armor_num: int = 4,
) -> ReplayMetrics:
    """Compute velocity-noise, NIS, IMM, and future-observation self-consistency metrics."""
    n = len(obs_frames)
    if n == 0:
        raise ValueError(f"No frames in {log_name}")

    t_arr = np.array([o.t for o in obs_frames], dtype=np.float64)
    duration = float(t_arr[-1] - t_arr[0]) if n > 1 else 0.0
    fps_mean = (n - 1) / duration if duration > 1e-6 else 0.0

    dists = [
        float(a.ypd_in_world[2])
        for o in obs_frames
        for a in o.armors
        if a.valid and a.ypd_in_world[2] > 0.1
    ]
    dist_median = float(np.median(dists)) if dists else float("nan")

    track_mask = [e.tracker_state == "tracking" for e in est_frames]
    n_track = sum(track_mask)

    nis_vals = [
        e.nis for e, ok in zip(est_frames, track_mask) if ok and math.isfinite(e.nis)
    ]
    vel_norms: List[float] = []
    vel_diffs: List[float] = []
    vel_accels: List[float] = []
    vyaw_abs: List[float] = []
    vyaw_diffs: List[float] = []
    mu_cas: List[float] = []

    prev_vel: Optional[np.ndarray] = None
    prev_vyaw: Optional[float] = None
    prev_t: Optional[float] = None

    for e, ok in zip(est_frames, track_mask):
        if not ok:
            prev_vel = None
            prev_vyaw = None
            prev_t = None
            continue
        v = np.array([e.state_x[S_VX], e.state_x[S_VY], e.state_x[S_VZ]], dtype=np.float64)
        w = float(e.state_x[S_W])
        vel_norms.append(float(np.linalg.norm(v)))
        vyaw_abs.append(abs(w))
        mu_cas.append(float(e.mu_ca))
        if prev_vel is not None and prev_t is not None:
            dt = e.t - prev_t
            if 1e-4 < dt < 0.1:
                dv = float(np.linalg.norm(v - prev_vel))
                vel_diffs.append(dv)
                vel_accels.append(dv / dt)
                vyaw_diffs.append(abs(w - prev_vyaw))
        prev_vel = v
        prev_vyaw = w
        prev_t = e.t

    # Future-observation self-consistency at t + dt_pred
    pred_3d_sq: List[float] = []
    pred_plane_sq: List[float] = []
    hits = 0
    j = 0
    for i, e in enumerate(est_frames):
        if not track_mask[i] or e.pred_armor_xyz is None:
            continue
        t_target = e.t + dt_pred
        while j < n and t_arr[j] < t_target:
            j += 1
        # Pick closest frame among j-1 and j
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
        # Compare predicted armor against closest actually observed armor at t_target
        best_3d = float("inf")
        best_plane = float("inf")
        for obs_a in obs_frames[cand].armors:
            if not obs_a.valid:
                continue
            e3d, epl = _compute_plane_err(e.pred_armor_xyz, obs_a.xyz_in_world)
            if e3d < best_3d:
                best_3d = e3d
                best_plane = epl
        if math.isfinite(best_3d):
            pred_3d_sq.append(best_3d * best_3d)
            pred_plane_sq.append(best_plane * best_plane)
            if best_plane <= 0.0675:
                hits += 1

    def _rms(vals: List[float]) -> float:
        return float(math.sqrt(np.mean(np.square(vals)))) if vals else float("nan")

    return ReplayMetrics(
        log_name=log_name,
        estimator_name=estimator_name,
        total_frames=n,
        tracking_frames=n_track,
        track_availability_rate=n_track / n,
        duration_s=duration,
        fps_mean=fps_mean,
        dist_median_m=dist_median,
        nis_mean=float(np.mean(nis_vals)) if nis_vals else float("nan"),
        nis_p95=float(np.percentile(nis_vals, 95)) if nis_vals else float("nan"),
        nis_exceed_rate=float(np.mean([v > CHI2_4_95 for v in nis_vals])) if nis_vals else float("nan"),
        vel_norm_mean_mps=float(np.mean(vel_norms)) if vel_norms else float("nan"),
        vel_norm_p95_mps=float(np.percentile(vel_norms, 95)) if vel_norms else float("nan"),
        vel_diff_rms_mps=_rms(vel_diffs),
        vel_accel_rms_mps2=_rms(vel_accels),
        vyaw_abs_mean_radps=float(np.mean(vyaw_abs)) if vyaw_abs else float("nan"),
        vyaw_diff_rms_radps=_rms(vyaw_diffs),
        mu_ca_mean=float(np.mean(mu_cas)) if mu_cas else float("nan"),
        mu_ca_gt_05_rate=float(np.mean([m > 0.5 for m in mu_cas])) if mu_cas else float("nan"),
        pred_eval_pairs=len(pred_3d_sq),
        pred_armor_3d_rmse_m=float(math.sqrt(np.mean(pred_3d_sq))) if pred_3d_sq else float("nan"),
        pred_armor_plane_rmse_m=float(math.sqrt(np.mean(pred_plane_sq))) if pred_plane_sq else float("nan"),
        pred_hit_rate=(hits / len(pred_3d_sq)) if pred_3d_sq else float("nan"),
    )


def replay_rlog(
    path: Path,
    target_name: Optional[str] = "three",
    estimator_names: Optional[List[str]] = None,
    dt_pred: float = 5.0 / 16.0,
) -> Dict[str, ReplayMetrics]:
    """Parse an .rlog file and replay it through the requested estimators."""
    if estimator_names is None:
        estimator_names = ["cv_ekf", "cv_ca_imm"]

    data = parse_rlog(path, target_name=target_name)
    gt_dummy = _dummy_gt_frames(data.obs_frames)
    metrics_out: Dict[str, ReplayMetrics] = {}

    for name in estimator_names:
        if name == "cv_ekf":
            ekf_cfg = _ekf_cfg_from_rlog(data.config, imm_enabled=False)
        elif name == "cv_ca_imm":
            ekf_cfg = _ekf_cfg_from_rlog(data.config, imm_enabled=True)
        else:
            raise ValueError(f"Unknown estimator: {name}")

        runner = TrackerRunner(ekf_cfg, dt_pred=dt_pred)
        est_frames = runner.run(gt_dummy, data.obs_frames)
        metrics_out[name] = compute_replay_metrics(
            log_name=path.name,
            estimator_name=name,
            obs_frames=data.obs_frames,
            est_frames=est_frames,
            dt_pred=dt_pred,
            armor_num=ekf_cfg.armor_num,
        )

    return metrics_out


def export_replay_summary(all_metrics: List[ReplayMetrics], output_path: Path) -> None:
    """Write replay metrics list to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump([asdict(m) for m in all_metrics], f, indent=2)
