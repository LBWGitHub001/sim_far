"""OmniScope-inspired local HTTP visual replay server for sim_far .rlog simulations."""

from __future__ import annotations

import json
import math
import struct
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

from sim_far.ekf import S_VX, S_VY, S_VZ, S_W, S_X, S_Y, S_Z
from sim_far.experiments import DEFAULT_SPECS, ExperimentSpec
from sim_far.gimbal_ctrl import GimbalSimulator, make_gimbal_preset
from sim_far.math_utils import limit_rad
from sim_far.planner import AutoAimPlanner, PlannerConfig
from sim_far.rlog_replay import RlogData, _compute_plane_err, _ekf_cfg_from_rlog, parse_rlog
from sim_far.tracker import TargetEstimator

ROBOT_PRESETS = [
    {"id": "heavy", "label": "重装 (16m/s, 大惯量 PID+前馈)", "bullet_speed": 16.0, "gimbal_mode": "large_inertia_ff1"},
    {"id": "infantry", "label": "步兵 (24m/s, 小惯量 PID+前馈)", "bullet_speed": 24.0, "gimbal_mode": "small_inertia_ff1"},
    {"id": "heavy_ideal", "label": "重装-理想云台对照 (16m/s)", "bullet_speed": 16.0, "gimbal_mode": "ideal"},
    {"id": "infantry_ideal", "label": "步兵-理想云台对照 (24m/s)", "bullet_speed": 24.0, "gimbal_mode": "ideal"},
]


class IndexedRlog:
    """Parsed .rlog with byte-offset index for fast on-demand JPEG frame serving."""

    def __init__(self, path: Path, target_name: str = "three") -> None:
        self.path = path
        self.data: RlogData = parse_rlog(path, target_name=target_name)
        self.jpeg_index: List[Tuple[float, int, int]] = []  # (t_rel_s, offset, length)
        self._build_jpeg_index()

    def _build_jpeg_index(self) -> None:
        t0_ns: Optional[int] = None
        with open(self.path, "rb") as f:
            if f.read(4) != b"RLG2":
                return
            while True:
                hdr = f.read(13)
                if len(hdr) < 13:
                    break
                rec_type, ts, length = struct.unpack("<BQI", hdr)
                if t0_ns is None:
                    t0_ns = ts
                if rec_type == 0:
                    f.seek(length, 1)
                elif rec_type == 1:
                    f.seek(length, 1)
                    blen_b = f.read(4)
                    if len(blen_b) < 4:
                        break
                    blen = struct.unpack("<I", blen_b)[0]
                    offset = f.tell()
                    t_rel = (ts - t0_ns) * 1e-9
                    self.jpeg_index.append((t_rel, offset, blen))
                    f.seek(blen, 1)
                else:
                    break

    def read_jpeg(self, idx: int) -> Optional[bytes]:
        if idx < 0 or idx >= len(self.jpeg_index):
            return None
        _, offset, blen = self.jpeg_index[idx]
        with open(self.path, "rb") as f:
            f.seek(offset)
            return f.read(blen)


def _project_armor_plane_uv(pred_xyz: np.ndarray, obs_xyz: np.ndarray) -> Tuple[float, float]:
    """Project (pred_xyz - obs_xyz) onto horizontal (right) and vertical (up) axes perpendicular to LOS (mm)."""
    diff = pred_xyz - obs_xyz
    los_norm = float(np.linalg.norm(obs_xyz))
    if los_norm < 1e-6:
        return 0.0, 0.0
    u_los = obs_xyz / los_norm
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_right = np.cross(u_los, world_up)
    rn = float(np.linalg.norm(u_right))
    if rn < 1e-6:
        u_right = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        u_right /= rn
    u_up = np.cross(u_right, u_los)
    du_mm = float(np.dot(diff, u_right)) * 1000.0
    dv_mm = float(np.dot(diff, u_up)) * 1000.0
    return du_mm, dv_mm


def run_replay_payload(
    indexed: IndexedRlog,
    spec: ExperimentSpec,
    bullet_speed: float = 16.0,
    base_delay_s: float = 0.04,
    gimbal_mode: str = "ideal",
) -> Dict[str, Any]:
    """Run estimator + planner + optional dual-loop PID gimbal and build JSON payload."""
    data = indexed.data
    ekf_cfg = _ekf_cfg_from_rlog(data.config, imm_enabled=spec.imm_enabled)
    ekf_cfg.r_dist_base *= spec.r_dist_scale
    if spec.q_jerk_override is not None:
        ekf_cfg.imm_q_jerk = spec.q_jerk_override
    if spec.ca_tau_pred_override is not None:
        ekf_cfg.imm_ca_tau_pred = spec.ca_tau_pred_override

    is_heavy = gimbal_mode.startswith("large_inertia") or bullet_speed < 20.0
    planner = AutoAimPlanner(
        PlannerConfig(
            bullet_speed=bullet_speed,
            base_delay_s=0.02,
            feeder_delay_s=0.10 if is_heavy else 0.04,
            feeder_jitter_s=0.005 if is_heavy else 0.010,
            max_yaw_acc=26.0 if is_heavy else 80.0,
            k_skip_enabled=True,
            max_pred_sigma_m=spec.max_pred_sigma_m,
            max_nis_gate=spec.max_nis_gate,
            max_mu_ca_gate=spec.max_mu_ca_gate,
        )
    )

    gimbal: Optional[GimbalSimulator] = None
    if gimbal_mode != "ideal":
        if gimbal_mode.startswith("small_inertia"):
            k_ff = 0.0 if gimbal_mode.endswith("ff0") else 1.0
            gimbal = GimbalSimulator(make_gimbal_preset("small_inertia", k_ff=k_ff))
        elif gimbal_mode.startswith("large_inertia"):
            k_ff = 0.0 if gimbal_mode.endswith("ff0") else 1.0
            gimbal = GimbalSimulator(make_gimbal_preset("large_inertia", k_ff=k_ff))

    obs_frames = data.obs_frames
    n = len(obs_frames)
    t_arr = np.array([o.t for o in obs_frames], dtype=np.float64)
    img_times = np.array([x[0] for x in indexed.jpeg_index], dtype=np.float64) if indexed.jpeg_index else np.array([])

    state = "lost"
    detect_count = 0
    temp_lost_count = 0
    target: Optional[TargetEstimator] = None
    last_t: Optional[float] = None

    frames_out: List[Dict[str, Any]] = []
    vel_diffs: List[float] = []
    nis_vals: List[float] = []
    prev_vel: Optional[np.ndarray] = None
    prev_t: Optional[float] = None
    n_track = 0
    n_fire = 0
    all_pl_sq: List[float] = []
    all_hits = 0
    fired_pl_sq: List[float] = []
    fired_hits = 0
    ctrl_fired_pl_sq: List[float] = []
    ctrl_fired_hits = 0
    ctrl_yaw_err_sq: List[float] = []

    j_fut = 0
    j_img = 0

    def _r(v: float, nd: int = 3) -> Optional[float]:
        return None if (v is None or not math.isfinite(v)) else round(float(v), nd)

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

        # Match closest JPEG frame by relative time
        img_idx = -1
        if len(img_times) > 0:
            while j_img + 1 < len(img_times) and abs(img_times[j_img + 1] - obs.t) <= abs(img_times[j_img] - obs.t):
                j_img += 1
            if abs(img_times[j_img] - obs.t) < 0.15:
                img_idx = j_img

        obs_xy = [round(float(valid_armors[0].xyz_in_world[0]), 3), round(float(valid_armors[0].xyz_in_world[1]), 3)] if valid_armors else None

        if state != "tracking" or target is None:
            prev_vel = None
            prev_t = None
            frames_out.append({
                "t": round(obs.t, 4),
                "st": state,
                "img": img_idx,
                "obs": obs_xy,
                "est": None,
                "pred": None,
                "fut": None,
                "vx": 0.0,
                "vy": 0.0,
                "w": 0.0,
                "nis": None,
                "mu_ca": 0.0,
                "sig": None,
                "fire": 0,
                "err": None,
                "du": None,
                "dv": None,
                "du_id": None,
                "dv_id": None,
                "tyaw": None,
                "myaw": None,
                "gyaw": None,
            })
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
                vel_diffs.append(float(np.linalg.norm(v - prev_vel)))
        prev_vel = v
        prev_t = obs.t

        plan = planner.plan(
            state_at_fn=target.state_at,
            P_6d=P_6d,
            nis=nis,
            mu_ca=mu_ca,
            armor_num=ekf_cfg.armor_num,
        )

        pred_xy = None
        fut_xy = None
        err_mm = None
        du_mm = None
        dv_mm = None
        du_id_mm = None
        dv_id_mm = None
        tyaw_deg = None
        myaw_deg = None
        gyaw_deg = None
        fired = 1 if (plan.valid and plan.fire) else 0
        if fired:
            n_fire += 1

        if plan.valid and plan.pred_armor_xyz is not None:
            tyaw_deg = round(plan.target_yaw * 180.0 / math.pi, 2)
            myaw_deg = round(plan.aim_yaw * 180.0 / math.pi, 2)

            # Step dual-loop PID + velocity feedforward gimbal if enabled
            ctrl_du_mm = 0.0
            ctrl_dv_mm = 0.0
            if gimbal is not None:
                gy, _gyv, gp, _gpv = gimbal.step(
                    t=obs.t,
                    dt=dt,
                    cmd_yaw=plan.aim_yaw,
                    cmd_yaw_vel=plan.aim_yaw_vel,
                    cmd_pitch=plan.aim_pitch,
                    cmd_pitch_vel=plan.aim_pitch_vel,
                    cmd_yaw_acc=plan.aim_yaw_acc,
                )
                gyaw_deg = round(gy * 180.0 / math.pi, 2)
                dy_rad = limit_rad(gy - plan.target_yaw)
                dp_rad = gp - plan.aim_pitch
                ctrl_yaw_err_sq.append((dy_rad * 180.0 / math.pi) ** 2)
                ctrl_du_mm = -plan.target_dist * dy_rad * 1000.0
                ctrl_dv_mm = plan.target_dist * dp_rad * 1000.0
            else:
                gyaw_deg = myaw_deg

            pred_xy = [round(float(plan.pred_armor_xyz[0]), 3), round(float(plan.pred_armor_xyz[1]), 3)]
            t_target = obs.t + plan.hit_dt
            while j_fut < n and t_arr[j_fut] < t_target:
                j_fut += 1
            cand = -1
            best_dt = 0.025
            for idx in (j_fut - 1, j_fut):
                if 0 <= idx < n:
                    dt_err = abs(t_arr[idx] - t_target)
                    if dt_err < best_dt and obs_frames[idx].armors:
                        best_dt = dt_err
                        cand = idx
            if cand >= 0:
                best_3d = float("inf")
                best_pl = float("inf")
                best_obs = None
                for obs_a in obs_frames[cand].armors:
                    if not obs_a.valid:
                        continue
                    e3d, epl = _compute_plane_err(plan.pred_armor_xyz, obs_a.xyz_in_world)
                    if e3d < best_3d:
                        best_3d = e3d
                        best_pl = epl
                        best_obs = obs_a.xyz_in_world
                if best_obs is not None and math.isfinite(best_pl):
                    fut_xy = [round(float(best_obs[0]), 3), round(float(best_obs[1]), 3)]
                    du_ideal, dv_ideal = _project_armor_plane_uv(plan.pred_armor_xyz, best_obs)
                    du_id_mm = round(du_ideal, 1)
                    dv_id_mm = round(dv_ideal, 1)
                    du_tot = du_ideal + ctrl_du_mm
                    dv_tot = dv_ideal + ctrl_dv_mm
                    du_mm = round(du_tot, 1)
                    dv_mm = round(dv_tot, 1)
                    err_tot_m = math.hypot(du_tot, dv_tot) * 1e-3
                    err_mm = round(err_tot_m * 1000.0, 1)
                    all_pl_sq.append(best_pl * best_pl)
                    if best_pl <= 0.0675:
                        all_hits += 1
                    if fired:
                        fired_pl_sq.append(best_pl * best_pl)
                        if best_pl <= 0.0675:
                            fired_hits += 1
                        ctrl_fired_pl_sq.append(err_tot_m * err_tot_m)
                        if abs(du_tot) <= 67.5 and abs(dv_tot) <= 27.5:
                            ctrl_fired_hits += 1

        frames_out.append({
            "t": round(obs.t, 4),
            "st": state,
            "img": img_idx,
            "obs": obs_xy,
            "est": [round(float(x[S_X]), 3), round(float(x[S_Y]), 3)],
            "pred": pred_xy,
            "fut": fut_xy,
            "vx": _r(x[S_VX]),
            "vy": _r(x[S_VY]),
            "w": _r(x[S_W]),
            "nis": _r(nis, 2),
            "mu_ca": _r(mu_ca, 3),
            "sig": _r(plan.pred_sigma_plane_m * 1000.0, 1) if plan.valid else None,
            "fire": fired,
            "err": err_mm,
            "du": du_mm,
            "dv": dv_mm,
            "du_id": du_id_mm,
            "dv_id": dv_id_mm,
            "tyaw": tyaw_deg,
            "myaw": myaw_deg,
            "gyaw": gyaw_deg,
        })

    summary = {
        "log": indexed.path.name,
        "variant": spec.name,
        "gimbal_mode": gimbal_mode,
        "total_frames": n,
        "tracking_frames": n_track,
        "jpeg_frames": len(indexed.jpeg_index),
        "nis_mean": _r(float(np.mean(nis_vals)) if nis_vals else float("nan"), 2),
        "dv_rms": _r(float(math.sqrt(np.mean(np.square(vel_diffs)))) if vel_diffs else float("nan"), 3),
        "fire_rate": _r((n_fire / n_track * 100.0) if n_track else 0.0, 1),
        "all_plane_rmse_mm": _r((math.sqrt(float(np.mean(all_pl_sq))) * 1000.0) if all_pl_sq else float("nan"), 1),
        "all_hit_rate": _r((all_hits / len(all_pl_sq) * 100.0) if all_pl_sq else float("nan"), 1),
        "fired_plane_rmse_mm": _r((math.sqrt(float(np.mean(fired_pl_sq))) * 1000.0) if fired_pl_sq else float("nan"), 1),
        "fired_hit_rate": _r((fired_hits / len(fired_pl_sq) * 100.0) if fired_pl_sq else float("nan"), 1),
        "ctrl_yaw_rmse_deg": _r(math.sqrt(float(np.mean(ctrl_yaw_err_sq))) if ctrl_yaw_err_sq else 0.0, 2),
        "ctrl_fired_rmse_mm": _r((math.sqrt(float(np.mean(ctrl_fired_pl_sq))) * 1000.0) if ctrl_fired_pl_sq else float("nan"), 1),
        "ctrl_fired_box_hit": _r((ctrl_fired_hits / len(ctrl_fired_pl_sq) * 100.0) if ctrl_fired_pl_sq else float("nan"), 1),
    }
    return {"summary": summary, "frames": frames_out}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>sim_far Replay — OmniScope Style</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --green:#3fb950; --red:#f85149; --orange:#d29922; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header { background: var(--panel); border-bottom: 1px solid var(--border); padding: 8px 14px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 13px; }
  header h1 { font-size: 15px; font-weight: 600; color: var(--accent); margin-right: 6px; }
  select, input, button { background: #0d1117; color: var(--text); border: 1px solid var(--border); border-radius: 5px; padding: 4px 8px; font-size: 12px; }
  button { cursor: pointer; background: #21262d; }
  button:hover { border-color: var(--accent); }
  button.primary { background: #1f6feb; border-color: #388bfd; font-weight: 600; }
  .metrics-bar { background: #12171f; border-bottom: 1px solid var(--border); padding: 6px 14px; display: flex; gap: 18px; font-size: 12px; color: var(--muted); flex-wrap: wrap; }
  .metrics-bar b { color: var(--text); font-weight: 600; }
  .metrics-bar .good { color: var(--green); }
  main { flex: 1; display: grid; grid-template-columns: 1.1fr 1fr; grid-template-rows: 1.15fr 1fr; gap: 8px; padding: 8px; min-height: 0; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 6px; display: flex; flex-direction: column; min-height: 0; overflow: hidden; }
  .card-title { padding: 6px 10px; font-size: 12px; font-weight: 600; color: var(--muted); border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; }
  .card-body { flex: 1; position: relative; min-height: 0; display: flex; align-items: center; justify-content: center; }
  #camImg { max-width: 100%; max-height: 100%; object-fit: contain; background: #000; }
  canvas { width: 100%; height: 100%; display: block; }
  .charts-col { grid-column: 1 / 3; display: grid; grid-template-columns: 1fr 1fr; gap: 8px; min-height: 0; }
  footer { background: var(--panel); border-top: 1px solid var(--border); padding: 8px 14px; display: flex; align-items: center; gap: 10px; font-size: 12px; }
  #scrubber { flex: 1; accent-color: var(--accent); }
  .badge { padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }
  .badge.fire { background: rgba(63,185,80,0.2); color: var(--green); }
  .badge.hold { background: rgba(248,81,73,0.2); color: var(--red); }
</style>
</head>
<body>
<header>
  <h1>sim_far Replay</h1>
  <label>Log: <select id="logSelect"></select></label>
  <label>兵种: <select id="robotSelect"></select></label>
  <button class="primary" id="loadBtn">加载回放</button>
  <span id="statusTxt" style="color:var(--muted)">就绪</span>
</header>

<div class="metrics-bar" id="metricsBar">
  <span>请选择日志并点击“加载回放”</span>
</div>

<main>
  <div class="card">
    <div class="card-title"><span>实车相机画面 (.rlog JPEG)</span><span id="camMeta">-</span></div>
    <div class="card-body"><img id="camImg" alt="No JPEG frame" /></div>
  </div>
  <div class="card">
    <div class="card-title">
      <span>装甲板靶面散布对比 (135×55 mm)</span>
      <span id="armorMeta"><span style="color:#3fb950">● FIRE命中</span> <span style="color:#f85149">● FIRE脱靶</span> <span style="color:#8b949e">● HOLD</span> <span style="color:#ffd33d">◉ 当前帧</span></span>
    </div>
    <div class="card-body" style="display:grid;grid-template-columns:1fr 1fr;gap:2px;background:#30363d;">
      <canvas id="idealCanvas"></canvas>
      <canvas id="ctrlCanvas"></canvas>
    </div>
  </div>
  <div class="charts-col">
    <div class="card">
      <div class="card-title"><span>速度 &amp; 角速度 (vx, vy, vyaw)</span><span id="velMeta">-</span></div>
      <div class="card-body"><canvas id="velCanvas"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title">
        <span>Yaw 跟踪对比 (deg): <span style="color:#58a6ff">━ 目标yaw</span> <span style="color:#3fb950">━ MPC滤波yaw</span> <span style="color:#f85149">━ 云台yaw</span></span>
        <span id="errMeta">-</span>
      </div>
      <div class="card-body"><canvas id="errCanvas"></canvas></div>
    </div>
  </div>
</main>

<footer>
  <button id="playBtn">▶ 播放</button>
  <button id="prevBtn">◀ -1</button>
  <button id="nextBtn">+1 ▶</button>
  <select id="speedSel">
    <option value="0.25">0.25x</option>
    <option value="0.5">0.5x</option>
    <option value="1" selected>1.0x</option>
    <option value="2">2.0x</option>
  </select>
  <input id="scrubber" type="range" min="0" max="0" value="0" />
  <span id="timeTxt" style="min-width:130px;text-align:right">0.00s / 0.00s</span>
  <span id="fireBadge" class="badge hold">HOLD</span>
</footer>

<script>
let frames = [];
let curIdx = 0;
let playing = false;
let lastRaf = 0;
let playAcc = 0;
let lastImgIdx = -2;

const logSel = document.getElementById('logSelect');
const robotSel = document.getElementById('robotSelect');
const scrubber = document.getElementById('scrubber');
const camImg = document.getElementById('camImg');
const idealCanvas = document.getElementById('idealCanvas');
const ctrlCanvas = document.getElementById('ctrlCanvas');
const velCanvas = document.getElementById('velCanvas');
const errCanvas = document.getElementById('errCanvas');

async function init() {
  const res = await fetch('/api/init');
  const d = await res.json();
  d.logs.forEach(l => {
    const o = document.createElement('option');
    o.value = l.name; o.textContent = `${l.name} (${l.size_mb} MB)`;
    logSel.appendChild(o);
  });
  (d.robot_presets || []).forEach(r => {
    const o = document.createElement('option');
    o.value = r.id; o.textContent = r.label;
    robotSel.appendChild(o);
  });
  if (d.default_log) logSel.value = d.default_log;
  robotSel.value = 'heavy';
  if (d.logs.length > 0) loadReplay();
}

async function loadReplay() {
  playing = false;
  document.getElementById('playBtn').textContent = '▶ 播放';
  document.getElementById('statusTxt').textContent = '正在解析与回放...';
  const res = await fetch('/api/load', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      log: logSel.value,
      variant: 'baseline_auto_aim',
      robot_preset: robotSel.value
    })
  });
  const d = await res.json();
  if (!res.ok) {
    document.getElementById('statusTxt').textContent = '错误: ' + d.error;
    return;
  }
  frames = d.frames;
  curIdx = 0;
  lastImgIdx = -2;
  scrubber.max = Math.max(0, frames.length - 1);
  scrubber.value = 0;
  const s = d.summary;
  document.getElementById('statusTxt').textContent = `已加载 ${s.total_frames} 帧 (${s.jpeg_frames} 张图像)`;
  document.getElementById('metricsBar').innerHTML = `
    <span>方案: <b>${s.variant}</b></span>
    <span>云台: <b>${s.gimbal_mode}</b> (Yaw跟踪RMSE <b>${s.ctrl_yaw_rmse_deg}°</b>)</span>
    <span>发弹窗口: <b>${s.fire_rate}%</b></span>
    <span>理想云台发弹RMSE/命中: <b>${s.fired_plane_rmse_mm} mm / ${s.fired_hit_rate}%</b></span>
    <span>闭环云台发弹RMSE/板面命中: <b class="good">${s.ctrl_fired_rmse_mm} mm / ${s.ctrl_fired_box_hit}%</b></span>
  `;
  renderFrame(0);
}

function renderFrame(idx) {
  if (!frames.length) return;
  curIdx = Math.max(0, Math.min(frames.length - 1, idx));
  scrubber.value = curIdx;
  const f = frames[curIdx];
  const tEnd = frames[frames.length - 1].t;
  document.getElementById('timeTxt').textContent = `${f.t.toFixed(2)}s / ${tEnd.toFixed(2)}s (#${curIdx})`;
  const fb = document.getElementById('fireBadge');
  fb.textContent = f.fire ? 'FIRE' : 'HOLD';
  fb.className = 'badge ' + (f.fire ? 'fire' : 'hold');
  document.getElementById('camMeta').textContent = `state=${f.st} | img=${f.img}`;
  document.getElementById('velMeta').textContent = `vx=${f.vx ?? '-'} vy=${f.vy ?? '-'} w=${f.w ?? '-'}`;
  document.getElementById('errMeta').textContent = `目标=${f.tyaw ?? '-'}° | MPC=${f.myaw ?? '-'}° | 云台=${f.gyaw ?? '-'}°`;

  if (f.img >= 0 && f.img !== lastImgIdx) {
    lastImgIdx = f.img;
    camImg.src = `/api/frame/${f.img}`;
  }
  drawArmorScatter(idealCanvas, f, 'du_id', 'dv_id', '理想云台对照');
  drawArmorScatter(ctrlCanvas, f, 'du', 'dv', '实际云台 (PID+前馈)');
  drawLineChart(velCanvas, curIdx, [
    {key:'vx', color:'#58a6ff', label:'vx'},
    {key:'vy', color:'#3fb950', label:'vy'},
    {key:'w', color:'#d29922', label:'vyaw'}
  ], -3, 3, false);
  drawLineChart(errCanvas, curIdx, [
    {key:'tyaw', color:'#58a6ff', label:'目标yaw'},
    {key:'myaw', color:'#3fb950', label:'MPC yaw'},
    {key:'gyaw', color:'#f85149', label:'云台yaw'}
  ], -10, 10, true);
}

function drawArmorScatter(canvas, f, duKey, dvKey, subtitle) {
  const ctx = canvas.getContext('2d');
  const w = canvas.width = canvas.clientWidth;
  const h = canvas.height = canvas.clientHeight;
  ctx.fillStyle = '#0d1117'; ctx.fillRect(0, 0, w, h);

  // Scale: show ±160mm horizontally, ±110mm vertically (1:1 aspect ratio)
  const scale = Math.min(w / 320, h / 220);
  const cx = w / 2, cy = h / 2;
  const toX = (du) => cx + du * scale;
  const toY = (dv) => cy - dv * scale;

  // Subtitle
  ctx.fillStyle = '#8b949e'; ctx.font = 'bold 11px sans-serif';
  ctx.fillText(subtitle, 8, 16);

  // Concentric reference rings (50mm, 100mm, 150mm)
  ctx.strokeStyle = '#21262d'; ctx.lineWidth = 1;
  ctx.font = '10px sans-serif'; ctx.fillStyle = '#6e7681';
  [50, 100, 150].forEach(r => {
    ctx.beginPath(); ctx.arc(cx, cy, r * scale, 0, Math.PI * 2); ctx.stroke();
    ctx.fillText(r + 'mm', cx + r * scale + 2, cy - 3);
  });

  // Crosshair axes
  ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(w, cy); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, h); ctx.stroke();

  // Small armor plate (135mm wide x 55mm tall)
  const aw = 135 * scale, ah = 55 * scale;
  ctx.fillStyle = 'rgba(33, 38, 45, 0.85)';
  ctx.strokeStyle = '#58a6ff';
  ctx.lineWidth = 2;
  ctx.fillRect(cx - aw / 2, cy - ah / 2, aw, ah);
  ctx.strokeRect(cx - aw / 2, cy - ah / 2, aw, ah);

  // Glowing left & right lightbars
  const lbw = Math.max(3, 7 * scale);
  ctx.fillStyle = '#ff6b6b';
  ctx.fillRect(cx - aw / 2 - lbw / 2, cy - ah / 2, lbw, ah);
  ctx.fillRect(cx + aw / 2 - lbw / 2, cy - ah / 2, lbw, ah);

  // Armor center label
  ctx.fillStyle = 'rgba(255,255,255,0.12)';
  ctx.font = `bold ${Math.round(ah * 0.65)}px sans-serif`;
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText('3', cx, cy + 1);
  ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';

  // Plot scatter points
  for (let i = 0; i < frames.length; i++) {
    const p = frames[i];
    const du = p[duKey], dv = p[dvKey];
    if (du === null || du === undefined || dv === null || dv === undefined) continue;
    if (Math.abs(du) > 180 || Math.abs(dv) > 130) continue;
    const x = toX(du), y = toY(dv);
    const hit = (Math.abs(du) <= 67.5 && Math.abs(dv) <= 27.5);
    if (!p.fire) {
      ctx.fillStyle = 'rgba(139, 148, 158, 0.22)';
      ctx.fillRect(x - 1, y - 1, 2, 2);
    } else {
      ctx.fillStyle = hit ? 'rgba(63, 185, 80, 0.55)' : 'rgba(248, 81, 73, 0.65)';
      ctx.beginPath(); ctx.arc(x, y, 2.0, 0, Math.PI * 2); ctx.fill();
    }
  }

  // Highlight current frame's landing point
  const fdu = f[duKey], fdv = f[dvKey];
  if (fdu !== null && fdu !== undefined && fdv !== null && fdv !== undefined) {
    const x = toX(Math.max(-155, Math.min(155, fdu)));
    const y = toY(Math.max(-105, Math.min(105, fdv)));
    ctx.strokeStyle = '#ffd33d'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, 6, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = '#ffd33d';
    ctx.beginPath(); ctx.arc(x, y, 2.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#ffd33d'; ctx.font = '10px monospace';
    ctx.fillText(`(${fdu >= 0 ? '+' : ''}${fdu}, ${fdv >= 0 ? '+' : ''}${fdv}) mm`, 8, h - 8);
  }
}

function drawLineChart(canvas, idx, series, yMin, yMax, autoRange) {
  const ctx = canvas.getContext('2d');
  const w = canvas.width = canvas.clientWidth;
  const h = canvas.height = canvas.clientHeight;
  ctx.fillStyle = '#0d1117'; ctx.fillRect(0, 0, w, h);

  const win = 300;
  const i0 = Math.max(0, idx - Math.floor(win * 0.7));
  const i1 = Math.min(frames.length - 1, i0 + win);
  const span = Math.max(1, i1 - i0);

  if (autoRange) {
    let lo = Infinity, hi = -Infinity;
    for (let i = i0; i <= i1; i++) {
      series.forEach(s => {
        const v = frames[i][s.key];
        if (v !== null && v !== undefined) {
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      });
    }
    if (lo < hi) {
      const mid = (lo + hi) / 2;
      const half = Math.max(2.0, (hi - lo) * 0.65);
      yMin = mid - half;
      yMax = mid + half;
    }
  }

  const toX = (i) => ((i - i0) / span) * w;
  const toY = (v) => h - ((v - yMin) / (yMax - yMin)) * h;

  // Center / zero reference line
  ctx.strokeStyle = '#30363d'; ctx.lineWidth = 1;
  const refY = autoRange ? h / 2 : toY(0);
  ctx.beginPath(); ctx.moveTo(0, refY); ctx.lineTo(w, refY); ctx.stroke();

  series.forEach(s => {
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.5;
    ctx.beginPath();
    let started = false;
    for (let i = i0; i <= i1; i++) {
      const v = frames[i][s.key];
      if (v === null || v === undefined) { started = false; continue; }
      const x = toX(i), y = toY(Math.max(yMin, Math.min(yMax, v)));
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
  });

  // Y-axis min/max labels
  ctx.fillStyle = '#6e7681'; ctx.font = '10px monospace';
  ctx.fillText(yMax.toFixed(1), 4, 12);
  ctx.fillText(yMin.toFixed(1), 4, h - 4);

  // Cursor line
  const cx = toX(idx);
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, h); ctx.stroke();
}

function tick(ts) {
  if (playing && frames.length) {
    if (!lastRaf) lastRaf = ts;
    const dt = (ts - lastRaf) / 1000.0;
    lastRaf = ts;
    const speed = parseFloat(document.getElementById('speedSel').value) || 1.0;
    playAcc += dt * speed;
    const tCur = frames[curIdx].t + playAcc;
    let nxt = curIdx;
    while (nxt + 1 < frames.length && frames[nxt + 1].t <= tCur) nxt++;
    if (nxt > curIdx) {
      playAcc = 0;
      renderFrame(nxt);
    }
    if (curIdx >= frames.length - 1) {
      playing = false;
      document.getElementById('playBtn').textContent = '▶ 播放';
    }
  } else {
    lastRaf = 0;
  }
  requestAnimationFrame(tick);
}

document.getElementById('loadBtn').onclick = loadReplay;
document.getElementById('playBtn').onclick = () => {
  playing = !playing;
  document.getElementById('playBtn').textContent = playing ? '⏸ 暂停' : '▶ 播放';
};
document.getElementById('prevBtn').onclick = () => { playing = false; renderFrame(curIdx - 1); };
document.getElementById('nextBtn').onclick = () => { playing = false; renderFrame(curIdx + 1); };
scrubber.oninput = (e) => { playing = false; renderFrame(parseInt(e.target.value, 10)); };
window.addEventListener('keydown', (e) => {
  if (e.code === 'Space') { e.preventDefault(); document.getElementById('playBtn').click(); }
  if (e.code === 'ArrowLeft') renderFrame(curIdx - 1);
  if (e.code === 'ArrowRight') renderFrame(curIdx + 1);
});

requestAnimationFrame(tick);
init();
</script>
</body>
</html>
"""


def serve_replay(
    logs_dir: Path = Path("logs"),
    default_log: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
) -> None:
    """Start the local HTTP visual replay server."""
    specs_by_name: Dict[str, ExperimentSpec] = {s.name: s for s in DEFAULT_SPECS}
    cache_lock = threading.Lock()
    indexed_cache: Dict[str, IndexedRlog] = {}
    active_state: Dict[str, Any] = {"indexed": None}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, obj: Any, code: int = 200) -> None:
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/" or path == "/replay":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/init":
                logs = []
                if logs_dir.is_dir():
                    for p in sorted(logs_dir.glob("*.rlog")):
                        logs.append({"name": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 1)})
                self._send_json({
                    "logs": logs,
                    "variants": [s.name for s in DEFAULT_SPECS],
                    "robot_presets": ROBOT_PRESETS,
                    "default_log": default_log or (logs[0]["name"] if logs else None),
                })
                return

            if path.startswith("/api/frame/"):
                idx_str = path.rsplit("/", 1)[-1]
                try:
                    idx = int(idx_str)
                except ValueError:
                    self.send_error(400)
                    return
                indexed = active_state.get("indexed")
                if indexed is None:
                    self.send_error(409)
                    return
                jpeg = indexed.read_jpeg(idx)
                if not jpeg:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)
                return

            self.send_error(404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/api/load":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            log_name = body.get("log", "")
            var_name = body.get("variant", "baseline_auto_aim")
            preset_id = body.get("robot_preset", "heavy")
            presets_by_id = {r["id"]: r for r in ROBOT_PRESETS}
            preset = presets_by_id.get(preset_id, ROBOT_PRESETS[0])
            gimbal_mode = str(preset["gimbal_mode"])
            bullet_speed = float(preset["bullet_speed"])

            lp = logs_dir / log_name
            if not lp.is_file():
                self._send_json({"error": f"Log not found: {log_name}"}, code=404)
                return
            spec = specs_by_name.get(var_name, DEFAULT_SPECS[0])

            with cache_lock:
                if log_name not in indexed_cache:
                    indexed_cache[log_name] = IndexedRlog(lp, target_name="three")
                indexed = indexed_cache[log_name]
                active_state["indexed"] = indexed

            payload = run_replay_payload(indexed, spec, bullet_speed=bullet_speed, gimbal_mode=gimbal_mode)
            self._send_json(payload)

    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}/replay"
    print(f"sim_far visual replay server running at {url}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Start sim_far visual replay server")
    ap.add_argument("--logs-dir", type=str, default="logs")
    ap.add_argument("--log", type=str, default="run_1797949168200200447.rlog")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()
    serve_replay(logs_dir=Path(args.logs_dir), default_log=args.log, port=args.port, open_browser=args.open)
