"""Self-contained single-file HTML interactive playback and A/B diagnostics report."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

from plotly.offline import get_plotlyjs

from sim_far.ekf import S_VX, S_VY, S_VZ, S_W, S_X, S_Y, S_Z
from sim_far.types import SimulationResult


def _safe_float(v: float) -> Any:
    return None if (v is None or not math.isfinite(v)) else round(float(v), 5)


def generate_html_report(result: SimulationResult, output_path: Path) -> None:
    """Generate a single self-contained offline HTML report with embedded Plotly.js."""
    t_arr = [round(g.t, 4) for g in result.gt_frames]
    gt_x = [round(float(g.center_xyz[0]), 4) for g in result.gt_frames]
    gt_y = [round(float(g.center_xyz[1]), 4) for g in result.gt_frames]
    gt_vx = [round(float(g.center_vel[0]), 4) for g in result.gt_frames]
    gt_vy = [round(float(g.center_vel[1]), 4) for g in result.gt_frames]
    gt_vz = [round(float(g.center_vel[2]), 4) for g in result.gt_frames]
    gt_vyaw = [round(float(g.vyaw), 4) for g in result.gt_frames]

    flip_times: List[float] = []
    ba_x: List[Any] = []
    ba_y: List[Any] = []
    frames_2d: List[Dict[str, Any]] = []

    for g, obs in zip(result.gt_frames, result.obs_frames):
        valid = [a for a in obs.armors if a.valid]
        if any(a.ippe_flipped for a in valid):
            flip_times.append(round(g.t, 4))
        if valid:
            a0 = valid[0]
            ba_x.append(round(float(a0.xyz_in_world[0]), 4))
            ba_y.append(round(float(a0.xyz_in_world[1]), 4))
            frames_2d.append(
                {
                    "gt": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in a0.points_2d_gt],
                    "obs": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in a0.points_2d],
                    "reproj": (
                        [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in a0.points_2d_reproj]
                        if a0.points_2d_reproj is not None
                        else []
                    ),
                }
            )
        else:
            ba_x.append(None)
            ba_y.append(None)
            frames_2d.append({"gt": [], "obs": [], "reproj": []})

    est_series: Dict[str, Dict[str, Any]] = {}
    for name, eframes in result.estimators.items():
        est_series[name] = {
            "x": [_safe_float(ef.state_x[S_X]) if ef.converged else None for ef in eframes],
            "y": [_safe_float(ef.state_x[S_Y]) if ef.converged else None for ef in eframes],
            "vx_err": [
                _safe_float(ef.state_x[S_VX] - g.center_vel[0]) if ef.converged else None
                for ef, g in zip(eframes, result.gt_frames)
            ],
            "vy_err": [
                _safe_float(ef.state_x[S_VY] - g.center_vel[1]) if ef.converged else None
                for ef, g in zip(eframes, result.gt_frames)
            ],
            "vz_err": [
                _safe_float(ef.state_x[S_VZ] - g.center_vel[2]) if ef.converged else None
                for ef, g in zip(eframes, result.gt_frames)
            ],
            "vyaw_err": [
                _safe_float(ef.state_x[S_W] - g.vyaw) if ef.converged else None
                for ef, g in zip(eframes, result.gt_frames)
            ],
            "depth_err": [
                _safe_float(ef.state_x[S_X] - g.center_xyz[0]) if ef.converged else None
                for ef, g in zip(eframes, result.gt_frames)
            ],
            "nis": [_safe_float(ef.nis) if ef.converged else None for ef in eframes],
            "nees": [_safe_float(ef.nees_6d) if ef.converged else None for ef in eframes],
            "mu_ca": [_safe_float(ef.mu_ca) if ef.converged else None for ef in eframes],
            "pred_x": [
                _safe_float(ef.pred_armor_xyz[0]) if (ef.converged and ef.pred_armor_xyz is not None) else None
                for ef in eframes
            ],
            "pred_y": [
                _safe_float(ef.pred_armor_xyz[1]) if (ef.converged and ef.pred_armor_xyz is not None) else None
                for ef in eframes
            ],
        }

    # Build KPI table rows
    kpi_rows_html = []
    for name, m in result.metrics.items():
        kpi_rows_html.append(
            f"""
            <tr>
              <td><strong>{name}</strong></td>
              <td>{m.track_availability_rate * 100:.1f}%</td>
              <td>{m.ippe_flip_rate * 100:.2f}%</td>
              <td>{m.huber_activation_rate * 100:.2f}%</td>
              <td>{m.ba_depth_rmse_m * 1000:.1f} mm</td>
              <td><strong>{m.vel_rmse_mps:.3f} m/s</strong></td>
              <td>{m.vx_rmse_mps:.3f} / {m.vy_rmse_mps:.3f}</td>
              <td>{m.vyaw_rmse_radps:.3f} rad/s</td>
              <td>{m.nees_6d_mean:.2f} ({m.nees_6d_exceed_rate * 100:.1f}%)</td>
              <td>{m.nis_mean:.2f}</td>
              <td><strong>{m.pred_armor_plane_rmse_m * 1000:.1f} mm</strong></td>
              <td><strong>{m.pred_theoretical_hit_rate * 100:.1f}%</strong></td>
            </tr>
            """
        )

    data_blob = json.dumps(
        {
            "t": t_arr,
            "gt_x": gt_x,
            "gt_y": gt_y,
            "gt_vx": gt_vx,
            "gt_vy": gt_vy,
            "gt_vz": gt_vz,
            "gt_vyaw": gt_vyaw,
            "ba_x": ba_x,
            "ba_y": ba_y,
            "flip_times": flip_times,
            "frames_2d": frames_2d,
            "estimators": est_series,
        },
        separators=(",", ":"),
    )

    plotly_js = get_plotlyjs()
    n_frames = len(t_arr)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>sim_far Report — {result.scenario} (seed={result.seed})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 20px; background: #0f172a; color: #e2e8f0; }}
  h1, h2 {{ margin: 0 0 12px 0; font-weight: 600; }}
  .subtitle {{ color: #94a3b8; margin-bottom: 20px; font-size: 14px; }}
  .card {{ background: #1e293b; border-radius: 10px; padding: 16px; margin-bottom: 18px; border: 1px solid #334155; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; text-align: right; border-bottom: 1px solid #334155; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: #94a3b8; font-weight: 500; }}
  .controls {{ display: flex; align-items: center; gap: 12px; margin-bottom: 12px; }}
  .controls button {{ background: #3b82f6; color: white; border: none; border-radius: 6px; padding: 6px 14px; cursor: pointer; font-size: 13px; }}
  .controls button:hover {{ background: #2563eb; }}
  .controls input[type="range"] {{ flex: 1; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 1000px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
</style>
<script>{plotly_js}</script>
</head>
<body>
  <h1>RoboMaster 5 m 自瞄后端状态估计诊断报告</h1>
  <div class="subtitle">Scenario: <strong>{result.scenario}</strong> | Seed: <strong>{result.seed}</strong> | Prediction Horizon: <strong>{result.dt_pred:.4f} s</strong> (5 m @ 16 m/s) | Frames: <strong>{n_frames}</strong></div>

  <div class="card">
    <h2>逐级误差拆解与 A/B 对比指标（已剔除 Warmup）</h2>
    <table>
      <thead>
        <tr>
          <th>Estimator</th>
          <th>Track Avail</th>
          <th>IPPE Flip</th>
          <th>Huber Hit</th>
          <th>BA Depth RMSE</th>
          <th>Vel RMSE</th>
          <th>Vx / Vy RMSE</th>
          <th>Vyaw RMSE</th>
          <th>NEES-6D (Ex95%)</th>
          <th>NIS-4D</th>
          <th>0.31s Plane Err</th>
          <th>0.31s Hit Rate</th>
        </tr>
      </thead>
      <tbody>
        {''.join(kpi_rows_html)}
      </tbody>
    </table>
  </div>

  <div class="card">
    <h2>同步帧回放（2D 相机重投影 & 俯视 XY 轨迹）</h2>
    <div class="controls">
      <button id="playBtn">Play</button>
      <input id="frameSlider" type="range" min="0" max="{max(0, n_frames - 1)}" value="0" />
      <span id="frameLabel">Frame 0 / {n_frames - 1} (t = 0.00 s)</span>
    </div>
    <div class="grid-2">
      <div id="plot2d" style="height:360px;"></div>
      <div id="plotTop" style="height:360px;"></div>
    </div>
  </div>

  <div class="card">
    <h2>速度误差与深度误差时序（红色虚线标注 IPPE 翻转时刻）</h2>
    <div id="plotVel" style="height:320px;"></div>
    <div id="plotVyaw" style="height:260px; margin-top:12px;"></div>
  </div>

  <div class="card">
    <h2>滤波器一致性（NIS / NEES-6D）与 IMM 模式概率（mu_ca）</h2>
    <div class="grid-2">
      <div id="plotNis" style="height:280px;"></div>
      <div id="plotImm" style="height:280px;"></div>
    </div>
  </div>

<script>
const D = {data_blob};
const estNames = Object.keys(D.estimators);
const colors = ["#38bdf8", "#f97316", "#a855f7", "#22c55e"];
const darkLayout = {{
  paper_bgcolor: "#1e293b",
  plot_bgcolor: "#0f172a",
  font: {{ color: "#e2e8f0", size: 12 }},
  margin: {{ l: 55, r: 20, t: 36, b: 40 }},
  xaxis: {{ gridcolor: "#334155" }},
  yaxis: {{ gridcolor: "#334155" }},
  legend: {{ orientation: "h", y: 1.12 }}
}};

const flipShapes = D.flip_times.map(ft => ({{
  type: "line", x0: ft, x1: ft, y0: 0, y1: 1, yref: "paper",
  line: {{ color: "rgba(239,68,68,0.45)", width: 1, dash: "dot" }}
}}));

// 1. Velocity error time-series
const velTraces = [];
estNames.forEach((name, idx) => {{
  const e = D.estimators[name];
  velTraces.push({{ x: D.t, y: e.vx_err, name: name + " vx_err", mode: "lines", line: {{ color: colors[idx % colors.length], width: 1.5 }} }});
  velTraces.push({{ x: D.t, y: e.vy_err, name: name + " vy_err", mode: "lines", line: {{ color: colors[idx % colors.length], width: 1.5, dash: "dash" }} }});
}});
Plotly.newPlot("plotVel", velTraces, {{ ...darkLayout, title: "Linear Velocity Error (vx solid, vy dashed, m/s)", shapes: flipShapes, yaxis: {{ title: "m/s", gridcolor: "#334155" }} }});

// 2. Angular velocity & depth error
const vyawTraces = [];
estNames.forEach((name, idx) => {{
  const e = D.estimators[name];
  vyawTraces.push({{ x: D.t, y: e.vyaw_err, name: name + " vyaw_err (rad/s)", mode: "lines", line: {{ color: colors[idx % colors.length], width: 1.5 }} }});
}});
Plotly.newPlot("plotVyaw", vyawTraces, {{ ...darkLayout, title: "Angular Velocity Error (rad/s)", shapes: flipShapes, yaxis: {{ title: "rad/s", gridcolor: "#334155" }} }});

// 3. NIS & NEES
const nisTraces = [];
estNames.forEach((name, idx) => {{
  const e = D.estimators[name];
  nisTraces.push({{ x: D.t, y: e.nis, name: name + " NIS-4D", mode: "lines", line: {{ color: colors[idx % colors.length], width: 1.3 }} }});
}});
Plotly.newPlot("plotNis", nisTraces, {{ ...darkLayout, title: "NIS (4-DoF, 95% thresh = 9.49)", yaxis: {{ title: "NIS", gridcolor: "#334155" }} }});

// 4. IMM mu_ca
const immTraces = [];
estNames.forEach((name, idx) => {{
  const e = D.estimators[name];
  immTraces.push({{ x: D.t, y: e.mu_ca, name: name + " P(CA)", mode: "lines", line: {{ color: colors[idx % colors.length], width: 1.5 }} }});
}});
Plotly.newPlot("plotImm", immTraces, {{ ...darkLayout, title: "IMM CA Mode Probability (mu_ca)", yaxis: {{ title: "Prob", range: [0, 1.05], gridcolor: "#334155" }} }});

// 5. Synchronized 2D camera & top-down trajectory
function renderFrame(k) {{
  const f2 = D.frames_2d[k];
  const closePoly = pts => pts.length ? [...pts, pts[0]] : [];
  const gtP = closePoly(f2.gt), obsP = closePoly(f2.obs), repP = closePoly(f2.reproj);
  const traces2d = [
    {{ x: gtP.map(p => p[0]), y: gtP.map(p => p[1]), name: "GT Corners", mode: "lines+markers", line: {{ color: "#22c55e" }} }},
    {{ x: obsP.map(p => p[0]), y: obsP.map(p => p[1]), name: "Noisy Obs", mode: "lines+markers", line: {{ color: "#ef4444", dash: "dot" }} }},
    {{ x: repP.map(p => p[0]), y: repP.map(p => p[1]), name: "BA Reproj", mode: "lines+markers", line: {{ color: "#38bdf8" }} }}
  ];
  Plotly.react("plot2d", traces2d, {{
    ...darkLayout,
    title: "2D Camera View (Armor Corners, px)",
    xaxis: {{ title: "u (px)", gridcolor: "#334155" }},
    yaxis: {{ title: "v (px)", autorange: "reversed", gridcolor: "#334155" }}
  }});

  const topTraces = [
    {{ x: D.gt_x, y: D.gt_y, name: "GT Center", mode: "lines", line: {{ color: "#22c55e", width: 2 }} }},
    {{ x: [D.gt_x[k]], y: [D.gt_y[k]], name: "GT Now", mode: "markers", marker: {{ color: "#22c55e", size: 10 }} }},
    {{ x: [D.ba_x[k]], y: [D.ba_y[k]], name: "BA Obs", mode: "markers", marker: {{ color: "#ef4444", size: 8, symbol: "x" }} }}
  ];
  estNames.forEach((name, idx) => {{
    const e = D.estimators[name];
    topTraces.push({{ x: [e.x[k]], y: [e.y[k]], name: name + " Est", mode: "markers", marker: {{ color: colors[idx % colors.length], size: 9 }} }});
    topTraces.push({{ x: [e.pred_x[k]], y: [e.pred_y[k]], name: name + " +0.31s", mode: "markers", marker: {{ color: colors[idx % colors.length], size: 8, symbol: "diamond-open" }} }});
  }});
  Plotly.react("plotTop", topTraces, {{
    ...darkLayout,
    title: "Top-Down World XY (m)",
    xaxis: {{ title: "X / Depth (m)", gridcolor: "#334155" }},
    yaxis: {{ title: "Y / Lateral (m)", gridcolor: "#334155" }}
  }});

  document.getElementById("frameLabel").textContent = `Frame ${{k}} / ${{D.t.length - 1}} (t = ${{D.t[k].toFixed(2)}} s)`;
}}

const slider = document.getElementById("frameSlider");
slider.addEventListener("input", () => renderFrame(parseInt(slider.value, 10)));

let timer = null;
const playBtn = document.getElementById("playBtn");
playBtn.addEventListener("click", () => {{
  if (timer) {{
    clearInterval(timer);
    timer = null;
    playBtn.textContent = "Play";
  }} else {{
    playBtn.textContent = "Pause";
    timer = setInterval(() => {{
      let k = (parseInt(slider.value, 10) + 2) % D.t.length;
      slider.value = k;
      renderFrame(k);
    }}, 50);
  }}
}});

renderFrame(0);
</script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
