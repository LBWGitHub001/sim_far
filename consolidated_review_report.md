# Consolidated Design Review Report (`sim_far_design.md`)

* **Target Document:** `docs/designs/sim_far_design.md` (Lines 1–272; `FeatureRange: 1..181`, `DetailedRange: 182..272`)
* **Date:** 2026-12-23
* **Mode:** Uninterrupted Full Flow (7 Parallel Goldfish Reviewers: `egm-zoom-out`, `egm-inventive-catalyst`, `egm-comprehension`, `egm-design`, `egm-structural`, `egm-style`, `egm-implementation-readiness`)

---

## Executive Summary

本次全流程评审共识别出 **4 项 🔴 Blocker**、**9 项 🟡 Major** 与 **5 项 🟢 Nit**。核心阻塞点集中在：
1. **0.3125 s 前向预测目标与多装甲板可见性定义不清**（小陀螺下 0.3125 s 内目标旋转约 107°，必须明确多装甲板输入规则与预测时刻的目标装甲板选择规则）。
2. **4 装甲板 $\frac{\pi}{2}$ 对称性导致原始 yaw RMSE 与全状态 NEES 失效**（必须规定周期性 ID 对齐、角度归一化及可观公共子空间 NEES）。
3. **单文件离线 HTML 与 `pyproject.toml` 依赖矛盾**（未声明 `plotly` 或内嵌 `plotly.min.js` 策略）。
4. **“1:1 复刻 `auto_aim_`”缺少仓库路径/Commit 锚定与默认参数表**。

---

## Prioritized Action Items

### 🔴 Blocker (Must Fix Before Implementation)

* **B1. 明确每帧多装甲板输入规则与 0.3125 s 前向预测评估目标** *(Design #1, Impl-Readiness #4)*
  * **问题**：4 装甲板底盘单帧可见 1~2 块装甲板，且在 `spin` 场景（4~8 rad/s）下 0.3125 s 内目标旋转 72°~143°。文档未说明 `PoseSolver`/`Estimator` 是接收单帧全部可见装甲板列表还是单块装甲板，也未说明 `t + 0.3125 s` 时评估的是“当前观测板”还是“预测时刻最正对相机的板”。
  * **修复建议**：明确每帧传递全部可见装甲板列表（对齐 `auto_aim_`）；定义 `t + dt_pred` 评估目标为该时刻真值中最正对相机的装甲板，与估计器预测出的最正对相机装甲板中心做匹配对比。

* **B2. 解决 4 装甲板 $\frac{\pi}{2}$ 对称性对 yaw RMSE 与 NEES 的破坏** *(Design #2, Impl-Readiness #4)*
  * **问题**：若跟踪器初始化在第 $k$ 块板而非真值 0 号板，估计 `yaw` 会永久偏移 $k\frac{\pi}{2}$ 且 `r0..r3, h1..h3` 循环错位；同时 15D CV EKF 与 15+18D CV-CA IMM 维度不同，且匀速场景下未观测板的 $r_i, h_i$ 不可观。
  * **修复建议**：评估时对装甲板 ID 做循环对齐并对 `yaw` 残差做 $[-\pi, \pi]$ 归一化；将 NEES 统一限定在公共可观运动学子空间（6D `[x, vx, y, vy, z, vz]` 或 8D `[..., yaw, w]`）上计算，明确自由度与 95% $\chi^2$ 阈值。

* **B3. 解决单文件离线 HTML 与 Plotly.js 打包策略矛盾** *(Zoom-Out #1, Comprehension #1, Design #5, Impl-Readiness #1)*
  * **问题**：NFR 要求单文件离线自包含 HTML，但 `pyproject.toml` 仅声明 `numpy`、`opencv-python`、`pyyaml`（无 `plotly`），未说明 Plotly.js 如何内嵌；且使用 Plotly 声明式 1,000 帧动画会导致文件臃肿与卡顿。
  * **修复建议**：在 `pyproject.toml` 中明确加入 `plotly`（使用 `include_plotlyjs=True` 内嵌）或声明本地 vendored `plotly.min.js`；用轻量级 JS 滑块事件（`Plotly.react`/`restyle`）或静态可缩放多子图替代声明式 1,000 帧动画。

* **B4. 补充 `auto_aim_` 源码路径/Commit 锚定与默认参数/场景数值定义** *(Zoom-Out #2, Comprehension #2, Impl-Readiness #2, #3)*
  * **问题**：多处要求 1:1 复刻 `auto_aim_` `main` 分支，但未给出本地路径或 Commit SHA，也未列出 `CameraConfig`、`EkfConfig` 及 3 类场景（初始位置、速度、加速度阶跃、底盘 $r_0..r_3, h_1..h3$）的具体默认值。
  * **修复建议**：记录 `/Users/lbw/Project/RM2027/auto_aim_` 路径与当前 Commit SHA，并在设计文档中内联默认相机内参、滤波器参数表及 3 类场景的具体运动学参数。

---

### 🟡 Major (Should Fix Before Implementation)

* **M1. 显式分离真值 `R_gimbal2world_gt` 与带噪 `R_gimbal2world_meas`** *(Design #4)*
  * `Sensor/Projection` 与 `Metrics` 必须使用无噪声 `R_gimbal2world_gt`，`PoseSolver` 使用叠加 IMU 噪声后的 `R_gimbal2world_meas`，否则 IMU 噪声会在投影与反投影中相互抵消。

* **M2. 修正掠射角可见性截断阈值（避免人为制造 PnP 退化）** *(Design #3, Impl-Readiness #3)*
  * 仅按 $< 90^\circ$ 背面剔除会把 $75^\circ\text{–}89^\circ$ 极端掠射角装甲板送入 IPPE，制造脱离实车检测器行为的 PnP 爆炸。增加可配置最大入射角阈值（如 `max_view_angle_deg = 65.0`）及图像边界裁剪规则。

* **M3. 引入反事实消融流以实现真正的因果误差归因** *(Inventive-Catalyst #1)*
  * 仅靠被动标记 `ippe_flipped` 只能看相关性；在 `PoseSolver` 与 `Estimator` 间解耦观测流接口，允许同一估计器在 `Oracle GT 位姿`、`真值消歧 BA（无 IPPE 翻转）` 与 `完整 IPPE+BA` 三条流上对比，直接量化各环节对 0.3125 s 预测误差的因果贡献。

* **M4. 补充 Warmup 剔除、跟丢统计与 `PoseSolver` 异常保护** *(Design #6, Impl-Readiness #4)*
  * 定义 `PoseSolver` 遇到 0 解/NaN/奇异 $J^T J$ 时的跳过与计数机制；增加稳态统计前的 Warmup 剔除窗口（如前 0.5 s）；输出 `track_availability_rate` 并明确未收敛/漏检帧在 RMSE 与命中率分母中的处理规则。

* **M5. 在单测中增加数值雅可比校验与合成 Golden Trace 扩展契约** *(Design #7, Inventive-Catalyst #2)*
  * 即使暂不做实车 Golden Trace，也应在 `test_solver.py` / `test_estimator.py` 中强制加入 4-DoF BA 解析雅可比与 EKF $H$ 矩阵的有限差分校验，以及 0 噪声恒等测试；同时保留将合成 2D 角点+IMU 导出为离线夹具的能力。

* **M6. 明确 `run_simulation`、`SimulationResult` 多估计器契约与 JSON/CSV Schema** *(Impl-Readiness #4, #5)*
  * 统一 `SimulationResult` 为多估计器结构（`dict[str, list[EstimatorFrame]]` + `dict[str, MetricsSummary]`），定义 `ippe_flipped` 判定公式及 `summary.json` / `frames.csv` 字段清单。

* **M7. YAGNI 精简未使用的 YAML 配置层与推测性噪声模式** *(Zoom-Out #3, Impl-Readiness #5)*
  * 当前 CLI 未暴露 `--config`，`pyyaml` 与可选 YAML 加载处于悬空状态；首版可移除 `pyyaml`（或补齐 `--config`），并将首版噪声聚焦在“高斯像素噪声 + 轻微 IMU 噪声”。

* **M8. 校准“1:1 复刻”表述并清除营销化措辞** *(Style #1, #2)*
  * 将 `1:1 复刻` 校准为 `按源码逻辑复现（数值对齐待后续 Golden Trace 验证）`；将 `零门槛`、`零部署`、`平滑接入` 替换为客观技术描述。

* **M9. 提升 `## Future Improvements` 为独立 H2 章节** *(Structural #1)*
  * 将 `### Future Improvements` 从 `## Non-Functional Requirements` 下移出并提升为 H2，保持语义层级一致。

---

### 🟢 Nit (Polish & Consistency)

* **N1. 统一性能上界表述为 `≤ 5 秒`** *(Style #3)*：替换 `数秒内` 与 `2~5 秒内`。
* **N2. 补充 `test_estimator.py` 具体数值容差** *(Impl-Readiness #6)*：例如无噪声 `state_at(0.3125)` 3D 误差 `< 1e-2 m`。
* **N3. 明确 `dt_pred` 为固定基准常量 `0.3125 s`** *(Design #8)*：而非随瞬时距离动态变化。
* **N4. 补充 `auto_aim_` 专有缩写与字段释义** *(Comprehension #3, #4, #5)*：首次出现时解释 `ypd`、`expand_p0_15`、`huber_k`、`r0..r3`/`h1..h3` 及 `NEES`/`NIS`。
* **N5. 统一列表符号（`* `）、分隔线（`---`）与中英文标题风格** *(Structural #2, #3, #4; Style #4; Zoom-Out #4)*。

---

## Traceability Matrix

| Consolidated Item | Source Reviewer Findings |
| :--- | :--- |
| **B1** (0.3125 s Target & Multi-Armor) | `egm-design` #1, `egm-implementation-readiness` #4 |
| **B2** (4-Armor Symmetry & NEES Subspace) | `egm-design` #2, `egm-implementation-readiness` #4 |
| **B3** (Plotly.js Bundling & Offline HTML) | `egm-zoom-out` #1, `egm-comprehension` #1, `egm-design` #5, `egm-implementation-readiness` #1 |
| **B4** (`auto_aim_` Path/Commit & Defaults) | `egm-zoom-out` #2, `egm-comprehension` #2, `egm-implementation-readiness` #2, #3 |
| **M1** (GT vs. Noisy `R_gimbal2world`) | `egm-design` #4 |
| **M2** (Grazing-Angle Visibility Cutoff) | `egm-design` #3, `egm-implementation-readiness` #3 |
| **M3** (Counterfactual Causal Attribution) | `egm-inventive-catalyst` #1 |
| **M4** (Warmup, Track-Loss & Solver Guards) | `egm-design` #6, `egm-implementation-readiness` #4 |
| **M5** (Finite-Diff Jacobian & Fixture Contract) | `egm-design` #7, `egm-inventive-catalyst` #2 |
| **M6** (Multi-Estimator Schema & JSON/CSV) | `egm-implementation-readiness` #4, #5 |
| **M7** (YAGNI YAML & Speculative Noise) | `egm-zoom-out` #3, `egm-implementation-readiness` #5 |
| **M8** (Calibrate 1:1 Claim & Style) | `egm-style` #1, #2 |
| **M9** (Promote Future Improvements H2) | `egm-structural` #1 |
| **N1–N5** (Nits & Polish) | `egm-style` #3, #4, `egm-implementation-readiness` #6, `egm-design` #8, `egm-comprehension` #3–#5, `egm-structural` #2–#4, `egm-zoom-out` #4 |

---

## Comprehension Paraphrase (Stage 6 Verbatim)

### Feature Spec paraphrase
> This document proposes `sim_far`, a standalone pure-Python simulation and diagnostics framework designed to isolate why an existing RoboMaster auto-aim backend produces excessive velocity estimation noise at 5 m range (where a 16 m/s projectile requires a ~0.3125 s forward prediction). The simulator generates deterministic 3D ground-truth trajectories for a 4-armor target across three 5 m motion scenarios (`const_vel`, `spin`, `accel_reverse`), projects visible armor corners to 2D with configurable pixel and IMU noise, and runs a 1:1 Python port of the upstream `auto_aim_` frontend (`solvePnPGeneric(IPPE)` + 4-DoF analytical BA) and backend estimators (15D CV EKF and 15+18D CV-CA IMM) on the exact same observation stream. It outputs stage-by-stage error attribution metrics (PnP/BA pose error, IPPE flip rate, Huber activation rate, velocity RMSE, NEES/NIS, and 0.3125 s forward-predicted armor center error) as JSON/CSV alongside a single-file self-contained Plotly.js HTML report for synchronized 2D/3D/time-series A/B comparison.

### Implementation Plan paraphrase
> The implementation plan creates a Python >= 3.10 package (`sim_far`) with `numpy`, `opencv-python`, and `pyyaml` as runtime dependencies and a `sim-far` CLI entry point. It decomposes the six-stage pipeline into modular files: typed configs (`config.py`), frame/result schemas (`types.py`), geometry helpers (`math_utils.py`), 5 m scenario generation (`scenarios.py`), 2D projection and noise injection (`sensor.py`), the IPPE + 4-DoF BA frontend (`solver.py`), generic EKF and 15+18D CV-CA IMM engines (`ekf.py`), target tracking and state machine (`tracker.py`), stage-wise metrics and JSON/CSV export (`metrics.py`), single-file Plotly.js HTML generation (`report_html.py`), and CLI orchestration (`cli.py`). Verification consists of unit tests for the solver and estimators (`test_solver.py`, `test_estimator.py`), an end-to-end CLI test (`test_e2e_cli.py`), `ruff` linting, and a manual 10 s `spin` run checked for 2–5 s runtime and interactive HTML rendering.
