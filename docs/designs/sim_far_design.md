# RoboMaster 5 m 远距离自瞄后端状态估计仿真（sim_far）

* **Author:** lbw
* **Status:** Proposed
* **Date:** 2026-12-23

---

## Overview

`sim_far` 是一个纯 Python 独立仿真与诊断框架，用于在离线环境中复现并分析 RoboMaster 重装发射端（弹速 16 m/s、距离 5 m，对应约 0.31 s 预测时域）打击非重装标准装甲板目标时的状态估计表现。框架生成确定性的目标 3D 运动真值与带噪 2D 装甲板角点投影，1:1 复刻 `auto_aim_`（`main` 分支）的前端位姿求解（`solvePnPGeneric(IPPE)` 多解甄别 + 4-DoF 解析 BA）与后端状态估计器（15 维 CV EKF 与 15+18 维 CV-CA IMM），逐级拆解误差来源，并输出支持 A/B 对比的单文件 HTML 交互式回放报告。

## The Problem

在 5 m 远距离、16 m/s 弹速工况下，现有自瞄后端存在**估计速度噪声过大**的问题，直接导致约 0.31 s 前向预测位置产生较大偏差。造成该问题的根因在实车调试中难以隔离：

1. **几何观测噪声放大**：5 m 处标准小装甲板（135 mm × 56 mm）在图像中仅占十余至二十余像素，亚像素级角点抖动会引起径向深度误差按 $O(z^2)$ 放大。
2. **前端解算非平滑跳变**：远距离下平面 PnP 的两个镜像解重投影误差接近，IPPE 选解翻转或 4-DoF BA 落入局部极小会引发 yaw 跳变，并通过旋转半径耦合进速度估计；同时 Huber 阈值 $\delta = 3.0\text{ px}$ 在 5 m 处相对装甲板像素尺寸偏大，难以有效抑制异常角点。
3. **后端滤波器参数与模型失配**：观测噪声矩阵 $R$、过程噪声 $Q$ 以及 CV-CA IMM 的模式切换在 5 m 高噪声下可能放大速度方差。
4. **实车测试不可控、难复现**：缺乏已知真值与可控噪声的离线仿真环境，无法逐级量化“PnP/BA 原始误差 → IPPE 翻转 → 滤波器放大 → 0.31 s 预测误差”的贡献比例，也难以快速对比不同滤波器配置（如 CV EKF 与 CV-CA IMM）。

## Goals

* **1:1 复现现有后端算法基线**：在纯 Python 中严格对照 `auto_aim_` `main` 分支源码，复现 `solver.cpp`（IPPE 多解甄别 + 4-DoF 解析 BA）与 `target.cpp` / `tracker.cpp`（15 维 CV EKF 与 15+18 维 CV-CA IMM，含距离与斜视角自适应观测方差 $R$、装甲板匹配及 NIS 收敛检测）。
* **覆盖典型 5 m 运动与噪声工况**：支持匀速平移、小陀螺旋转、急停/加减速变向 3 类标准 5 m 场景；在云台固定、IMU 无时间戳错配但带轻微噪声的假设下，支持可配置的 2D 角点像素噪声模型。
* **逐级量化速度噪声根因**：输出分阶段诊断指标，包括原始 PnP/BA 位姿误差、IPPE 翻转率、Huber 触发率、线速度/角速度 RMSE、NEES/NIS 滤波器一致性指标，以及 **0.31 s 前向预测装甲板中心误差**。
* **提供零门槛交互式回放与 A/B 对比**：每次运行生成单个自包含 HTML 报告（基于 Plotly.js），支持 2D 相机重投影视角、3D/俯视轨迹与速度/误差时序图联动，默认支持同一真值下 `15 维 CV EKF` 与 `15+18 维 CV-CA IMM` 的叠加对比。
* **快速可复现执行**：通过 CLI 一键运行确定性场景（固定随机种子），单次 10 s（100 Hz）场景运行耗时控制在数秒内，并同步导出 JSON/CSV 指标便于后续参数扫描。

## Non-Goals

* **不接入现有 C++ 代码**：不通过 `pybind11`、ROS2 或进程通信链接 `auto_aim_` 实时程序。
* **不包含下游控制与弹道**：暂不实现重力/空气阻力弹道解算、火控发弹窗口判定、云台动力学或 PID 跟踪控制。
* **不包含非目标工况建模**：暂不仿真 IMU 时间戳错配、重装目标（大装甲板）、前哨站/平衡步兵特判，也不做 3D 图像渲染或 YOLO 检测器仿真。
* **首版不做离线 Golden Trace 回归**：因当前尚无实车录制数据，首版通过代码逐行核对保证一致性，Golden Trace 校验留待后续扩展。

## Open Questions

* 当前阶段所有关键架构边界均已在 `concepts_brief.md` 中确认，无阻塞性未决问题。

## Critical User Journeys (CUJs)

### CUJ 1: 运行标准 5 m 场景并定位速度噪声来源

* **Given**: 用户已安装 Python 依赖（`numpy`、`opencv-python` 等），工作区包含 `sim_far` 包及默认相机/滤波器配置。
* **When**: 用户在终端执行 CLI 命令运行指定 5 m 场景（例如小陀螺或急停变向，固定随机种子与像素噪声水平）。
* **Then**: 程序在数秒内完成仿真，终端打印逐级误差摘要（PnP/BA 原始误差、IPPE 翻转率、速度 RMSE、NEES/NIS、0.31 s 预测误差），并在输出目录生成 JSON/CSV 指标文件与单个自包含 HTML 报告。

### CUJ 2: 在 HTML 报告中对比 CV EKF 与 CV-CA IMM 表现

* **Given**: 用户已针对同一 5 m 真值与观测序列完成了 `15 维 CV EKF` 与 `15+18 维 CV-CA IMM` 的 A/B 仿真运行。
* **When**: 用户在浏览器中直接打开生成的 `.html` 报告，拖动时间轴或缩放速度误差曲线。
* **Then**: 页面同步展示 2D 相机平面（真值角点、带噪角点、BA 重投影角点）、俯视/3D 轨迹（真值、BA 观测、EKF/IMM 估计及 0.31 s 预测点）以及速度误差与 NIS 曲线，用户可直观识别速度尖峰是否由 IPPE 翻转、深度噪声或 IMM 模式切换引起。

---

## Technical Plan (Architecture)

### 系统数据流

仿真器采用确定性、单向数据流的六阶段模块化架构。同一条真值与观测序列可并行输入多个估计器（如 `15 维 CV EKF` 与 `15+18 维 CV-CA IMM`），确保 A/B 对比完全公平：

```text
+-------------------+     +---------------------+     +---------------------------+
|  1. Scenario/GT   | --> | 2. Sensor/Projection| --> | 3. PoseSolver (IPPE + BA) |
|  4-Armor 3D 真值   |     | 2D 投影 + 像素噪声   |     | solvePnPGeneric(IPPE)     |
|  (5m, 3类运动场景) |     | + 轻微 IMU 姿态噪声  |     | select_pnp + 4-DoF 解析BA |
+-------------------+     +---------------------+     +-------------+-------------+
                                                                    |
                          +-----------------------------------------+
                          | (同一份 Armor 观测序列 + 诊断标记)
                          v
          +---------------+---------------+
          |                               |
          v                               v
+-------------------+           +-------------------+
| 4a. CV EKF (15D)  |           | 4b. CV-CA IMM     |
| target/tracker    |           | (15D + 18D)       |
+---------+---------+           +---------+---------+
          |                               |
          +---------------+---------------+
                          v
             +-------------------------+     +----------------------------+
             | 5. Metrics & Diagnostics| --> | 6. Self-Contained HTML     |
             | 逐级误差拆解 / NEES/NIS  |     | Plotly.js 同步时间轴 + A/B |
             | 0.31s 前向预测误差       |     | + JSON/CSV 指标导出         |
             +-------------------------+     +----------------------------+
```

### 核心模块设计

#### 1. 坐标系与物理约定（对齐 `auto_aim_`）
- **世界系（World）**：与 `auto_aim_` 一致，右手系，X 向前（目标约在 $x \approx 5.0\text{ m}$）、Y 向左、Z 向上。
- **云台系（Gimbal）与 IMU**：云台固定不动；每帧从固定姿态叠加轻微零均值高斯角度噪声（无时间戳错配），生成 `R_gimbal2world`。
- **相机系（Camera）**：采用可配置默认内参（1440×1080、100 Hz、标准针孔焦距与零/轻微畸变）及默认 `R_camera2gimbal`、`t_camera2gimbal`。
- **目标装甲板几何**：非重装标准 4 装甲板底盘（默认小装甲板 135 mm × 56 mm，倾角固定 `pitch = +15°`，对称半径 $r_0..r_3$ 与高度差 $h_1..h_3$ 可配）。

#### 2. 场景与真值生成器（`Scenario / GT`）
- 内置 3 类 5 m 基准场景，均由固定随机种子驱动：
  1. **匀速平移（`const_vel`）**：目标在 5 m 处沿横向/斜向匀速移动，用于暴露纯几何 $O(z^2)$ 深度噪声导致的静态速度抖动与 IMM 模式误切换。
  2. **小陀螺旋转（`spin`）**：目标在 5 m 处以典型转速（如 4~8 rad/s）自旋并叠加平移，用于暴露装甲板切换跳变、大倾角斜视角观测退化与 IPPE 镜像解翻转。
  3. **急停/加减速变向（`accel_reverse`）**：目标在 5 m 处做阶跃加减速与方向反转，用于评估 CV EKF 滞后与 CV-CA IMM 响应速度之间的权衡。
- 每帧输出目标中心真值状态（位置、速度、加速度、yaw、角速度）及 4 块装甲板的 3D 位姿，并根据装甲板法向与视线夹角剔除背面不可见装甲板。

#### 3. 传感器与投影模型（`Sensor / Projection`）
- 将可见装甲板的 4 个 3D 角点通过 `cv2.projectPoints` 投影至 2D 像素平面。
- 支持可插拔噪声配置：默认加性高斯像素噪声（可配 $\sigma_{px}$，如 0.5 / 1.0 / 1.5 px），并可选开启像素量化（取整）、随机离群角点扰动与随机漏检帧，以便区分几何下限与检测器异常。

#### 4. 前端位姿求解器（`PoseSolver` — 1:1 复刻 `solver.cpp`）
- 调用 `cv2.solvePnPGeneric(..., flags=cv2.SOLVEPNP_IPPE)` 获取全部平面 PnP 候选解。
- 严格按 `Solver::select_pnp_solution` 逻辑筛选：深度合法性检查（四角点均在相机前方）→ 重投影误差差值 > 0.5 px 取小者 → 云台系下 `|roll| < 10°` 判据。
- 严格按 `Solver::optimize_pose_ba` 逻辑执行 4-DoF 解析 BA：先用 `cv2.undistortPoints` 去畸变，固定 `pitch = +15°`、`roll = 0°`，使用解析雅可比与 Huber 损失（$\delta = 3.0\text{ px}$）联合优化世界系下的 `(t_x, t_y, t_z, yaw)`。
- **逐帧诊断输出**：额外记录 `ippe_flipped`（与真值 yaw 对比是否落入镜像分支）、`huber_activated`（是否有角点残差超过 3.0 px）、BA 迭代次数与重投影误差。

#### 5. 后端状态估计器（`Estimator` — 1:1 复刻 `target.cpp` / `tracker.cpp`）
- 统一 `Estimator` 接口，支持在同一观测流上并行运行多个配置：
  - **Baseline A**：15 维单模型 CV EKF（`[x, vx, y, vy, z, vz, yaw, w, r0, r1, r2, r3, h1, h2, h3]`）。
  - **Baseline B**：15+18 维 CV-CA IMM（在 CA 模型中扩展 `[ax, ay, az]`，含马尔可夫转移、模式概率混合、Huber 鲁棒更新与加速度衰减 `ca_tau`）。
- 完整复刻距离平方与斜视角自适应观测方差 $R$（`dist_scale`、`oblique_dist`、`oblique_ang`）、装甲板 ID 匹配（归一化视线角误差 + `0.5 * yaw_err`）以及 NIS 收敛/发散判定。
- 每帧额外调用 `state_at(dt_pred)`（默认 `dt_pred = 5.0 / 16.0 = 0.3125 s`），输出 0.3125 s 后的前向预测装甲板中心位置。

#### 6. 指标计算与单文件 HTML 报告（`Metrics` & `HTML Reporter`）
- **逐级误差拆解**：
  1. **前端观测层**：IPPE 翻转率、Huber 触发率、BA 位置/深度/yaw RMSE。
  2. **滤波估计层**：线速度 $(v_x, v_y, v_z)$ RMSE 与标准差、角速度 $\omega$ RMSE、NEES（状态估计一致性）与 NIS（新息一致性）均值及超限率、IMM 模式概率（CV vs CA）。
  3. **预测效果层（0.3125 s）**：前向预测装甲板中心 3D 误差、垂直视线平面误差，以及落入标准小装甲板尺寸（135 mm × 56 mm）范围内的理论命中率。
- **单文件自包含 HTML（Plotly.js）**：
  - 顶部 KPI 对比卡片（直接并排展示 CV EKF 与 CV-CA IMM 的核心指标差异）。
  - 同步交互视图：2D 相机重投影视图（真值角点 vs. 带噪角点 vs. BA 重投影）、俯视/3D 轨迹视图（真值 vs. BA 观测 vs. EKF/IMM 估计与 0.3125 s 预测）、以及速度误差 / 深度误差 / NIS / IMM 模式概率时序图（标注 IPPE 翻转时刻）。
  - 同步导出 `summary.json` 与 `frames.csv`，支持后续批量参数扫描。

---

## Alternatives Considered

### Alternative A: 使用 `pybind11` 封装 C++ `auto_aim_` 代码

* **Pros**: 可直接复用 C++ 二进制逻辑，消除手写 Python 移植的数值漂移风险。
* **Cons**: 引入 CMake/C++ 编译链、OpenCV/Eigen/YAML 依赖绑定及跨平台构建问题；修改滤波器或 BA 内部公式时需要重新编译，拖慢参数扫描与算法迭代速度。
* **Reason for Rejection**: Rejected by author: 明确要求不接入现有 C++ 代码，采用纯 Python 快速开发；首版通过逐行对照源码保证逻辑一致，离线 Golden Trace 回归留待后续有实测数据时补充。

### Alternative B: 直接在 3D 位姿上叠加各向异性高斯噪声（跳过 2D 投影与 PnP/BA）

* **Pros**: 实现简单，无需模拟相机内参、角点投影和非线性优化。
* **Cons**: 无法还原 5 m 远距离下特有的非线性退化现象——包括平面 PnP 的 IPPE 镜像解翻转、yaw 与旋转中心半径的强耦合，以及 Huber $\delta = 3.0\text{ px}$ 阈值在远距离失效的问题，会导致速度噪声的根因诊断失真。
* **Reason for Rejection**: Rejected by author: 明确要求走完整的 2D 投影与求解器 BA 流程，以真实暴露前端位姿求解引入的速度噪声。

### Alternative C: 搭建自定义 React + Three.js 前端应用做可视化回放

* **Pros**: 可高度定制 3D 场景渲染与交互控件。
* **Cons**: 引入 Node.js 构建链与前后端维护成本；单次 10 s、100 Hz 仿真仅 1,000 帧数据，独立前端工程属于过度设计。
* **Reason for Rejection**: Rejected: 单文件自包含 HTML + Plotly.js 即可提供 2D/3D 交互缩放、帧同步滑块与 A/B 曲线叠加，零部署成本且易于分享归档。

### Alternative D: 仅输出当前帧位置/速度 RMSE

* **Pros**: 指标计算代码极简。
* **Cons**: 无法区分速度噪声是来自前端几何/IPPE 翻转还是后端滤波器 $Q/R$ 失配，也无法直接衡量对 16 m/s、5 m（0.3125 s 提前量）工况的实际影响。
* **Reason for Rejection**: Rejected: 必须结合逐级误差拆解、NEES/NIS 一致性检验与 0.3125 s 前向预测误差，才能闭环定位问题并验证改进效果。

---

## Non-Functional Requirements

* **确定性与可复现性**：所有场景生成与噪声采样均通过显式 `seed` 控制，相同配置与种子必须产生完全一致的指标输出。
* **运行性能**：单次 10 s、100 Hz（1,000 帧）场景包含 IPPE + 4-DoF BA 与双估计器（CV EKF + CV-CA IMM）并行运行，总耗时控制在 2~5 秒内，满足快速迭代与参数扫描需求。
* **零部署回放**：生成的 `.html` 报告为单文件自包含格式，双击即可在本地浏览器打开，不依赖本地 HTTP 服务或前端构建工具。

### Future Improvements

* **离线 Golden Trace 回归校验**：待日后采集到实车数据时，补充从 `auto_aim_` 导出确定性输入/输出样本的脚本，在 Python 单元测试中做逐帧数值对齐校验。
* **下游弹道与火控扩展**：在状态估计噪声问题收敛后，可在 `Estimator` 下游平滑接入 42 mm 大弹丸空气阻力弹道解算、发弹延迟与云台动力学闭环。

---

## Detailed Implementation Plan

### Target Files to Create/Modify

#### 1. `pyproject.toml` (Create)
* **Type / Scope**: Python 项目配置与依赖声明
* **Proposed Changes**: 定义 `sim_far` 包元数据、Python >= 3.10 约束、核心依赖（`numpy`、`opencv-python`、`pyyaml`）与开发测试依赖（`pytest`、`ruff`），并注册 CLI 入口 `sim-far = sim_far.cli:main`。

#### 2. `sim_far/__init__.py` (Create)
* **Type / Scope**: 包入口
* **Proposed Changes**: 导出包版本号与核心运行入口 `run_simulation`。

#### 3. `sim_far/config.py` (Create)
* **Type / Scope**: 配置数据模型（Dataclasses）
* **Proposed Changes**: 定义强类型配置结构：`CameraConfig`（默认 1440×1080、100 Hz、默认内参矩阵与畸变系数、外参 `R_camera2gimbal` / `t_camera2gimbal`）、`NoiseConfig`（像素高斯噪声 $\sigma_{px}$、是否启用像素量化、离群角点概率/幅度、漏检率、IMU 姿态噪声 $\sigma_{imu}$）、`EkfConfig`（完整对齐 `auto_aim_` 的 `q_xyz_acc_var`、`q_yaw_acc_var`、`r_yaw`、`r_pitch`、`r_dist_base`、`r_angle_base`、IMM 转移概率/模式参数 `ca_tau` / `huber_k` 及默认 `p0`）、`SimConfig`（场景名、时长、帧率、随机种子、弹速 16 m/s、预测时域 `dt_pred`）。提供默认工厂函数与可选 YAML 覆盖加载。

#### 4. `sim_far/types.py` (Create)
* **Type / Scope**: 核心数据结构与帧级日志 Schema
* **Proposed Changes**: 定义 `ArmorObservation`（4 个 2D 角点、求解后的 `xyz_in_world`、`ypd_in_world`、`ypr_in_world`、`yaw_raw`、`reproj_error`、`ippe_flipped`、`huber_activated`、`ba_iters`）、`GroundTruthFrame`（时间戳、目标中心位置/速度/加速度/yaw/角速度、4 块装甲板 3D 位姿与可见性）、`EstimatorFrame`（估计器名称、15/18 维状态向量、协方差对角线、NIS、NEES、IMM 模式概率 `mu_cv`/`mu_ca`、0.3125 s 前向预测装甲板中心）、`SimulationResult`（完整帧序列与聚合指标）。

#### 5. `sim_far/math_utils.py` (Create)
* **Type / Scope**: 几何与坐标变换工具（对齐 `auto_aim_/tools/math_tools.hpp`）
* **Proposed Changes**: 实现 `limit_rad(angle)`（归一化至 $[-\pi, \pi]$）、`eulers_zyx(R)`（与 `tools::eulers(R, 2, 1, 0)` 一致）、`xyz2ypd(xyz)` 与 `ypd2xyz(ypd)`、四元数与旋转矩阵互转、以及小装甲板 4 角点本地坐标常量 `SMALL_ARMOR_POINTS`（宽 135 mm、灯条高 56 mm）。

#### 6. `sim_far/scenarios.py` (Create)
* **Type / Scope**: 5 m 基准运动场景与真值生成器
* **Proposed Changes**: 实现 `ScenarioGenerator`，按固定帧率与随机种子生成 `list[GroundTruthFrame]`，内置 3 个标准 5 m 场景：
  * `const_vel`：5 m 距离匀速横向/斜向平移。
  * `spin`：5 m 距离小陀螺自旋（可配转速，默认 6 rad/s）叠加慢速平移。
  * `accel_reverse`：5 m 距离阶跃加减速与方向反转。
  计算 4 块装甲板世界系位姿并按视线法向夹角做背面剔除。

#### 7. `sim_far/sensor.py` (Create)
* **Type / Scope**: 2D 投影与观测噪声模型
* **Proposed Changes**: 实现 `SensorSimulator`，根据 `GroundTruthFrame` 生成带轻微高斯姿态噪声的固定云台 IMU 旋转矩阵 `R_gimbal2world`（无时间戳错配）；使用 `cv2.projectPoints` 将可见装甲板 4 角点投影到图像平面，并按 `NoiseConfig` 叠加高斯噪声、可选像素取整、离群角点扰动与随机漏检。

#### 8. `sim_far/solver.py` (Create)
* **Type / Scope**: 前端位姿求解器（1:1 复刻 `auto_aim_/tasks/auto_aim/solver.cpp`）
* **Proposed Changes**: 实现 `PoseSolver` 类：
  * `solve(armor_pts, R_gimbal2world, gt_yaw=None) -> ArmorObservation`
  * `_select_pnp_solution(rvecs, tvecs, armor_pts)`：严格复刻深度检查、重投影误差差值 > 0.5 px 判据与云台系 `|roll| < 10°` 判据。
  * `_optimize_pose_ba(armor, rvecs, tvecs)`：去畸变后在世界系下固定 `pitch = +15°`、`roll = 0°`，使用解析雅可比与 Huber 核（$\delta = 3.0\text{ px}$）做 4-DoF `(t_x, t_y, t_z, yaw)` 迭代优化。
  * 记录并返回 `ippe_flipped`、`huber_activated`、`ba_iters` 与重投影误差。

#### 9. `sim_far/ekf.py` (Create)
* **Type / Scope**: 通用 EKF 与 15+18 维 CV-CA IMM 核心引擎（1:1 复刻 `extended_kalman_filter` 与 `CvCaImm`）
* **Proposed Changes**: 实现 `ExtendedKalmanFilter`（支持自定义 `x_add` 角度归一化、NIS 计算与滑动窗口失败计数）与 `CvCaImm`（15 维 CV 与 18 维 CA 交互多模型：状态交互混合、各自 predict/update、Huber 鲁棒更新、模式概率更新与融合输出、以及 `extrapolate(x, dt)`）。

#### 10. `sim_far/tracker.py` (Create)
* **Type / Scope**: 目标状态估计器与跟踪状态机（1:1 复刻 `auto_aim_/tasks/auto_aim/target.cpp` 与 `tracker.cpp`）
* **Proposed Changes**: 实现 `TargetEstimator` 与 `TrackerRunner`：
  * 复刻 15 维状态初始化与 `expand_p0_15`、Piecewise White Noise 过程噪声 $Q$、距离平方与斜视角自适应观测方差 $R$（`dist_scale`、`oblique_dist`、`oblique_ang`）、装甲板 ID 匹配（归一化视线角 + `0.5 * yaw_err`）、`state_at(dt_pred)` 前向预测，以及发散/NIS 收敛状态机。
  * 支持以配置开关实例化 `cv_ekf`（15 维单模型）与 `cv_ca_imm`（15+18 维 IMM）两个 baseline。

#### 11. `sim_far/metrics.py` (Create)
* **Type / Scope**: 逐级误差拆解与统计指标计算
* **Proposed Changes**: 实现 `compute_metrics(gt_frames, obs_frames, est_frames, dt_pred)`：
  * 前端指标：IPPE 翻转率、Huber 触发率、BA 位置/深度/yaw RMSE。
  * 估计器指标：位置 RMSE、线速度 $(v_x, v_y, v_z)$ RMSE 与标准差、角速度 $\omega$ RMSE、NEES 均值与 95% 置信区间超限率、NIS 均值与超限率。
  * 预测指标（`dt_pred = 0.3125 s`）：前向预测装甲板中心 3D 误差、垂直视线平面横向/纵向误差、以及落入 135 mm × 56 mm 小装甲板边界内的理论命中率。
  * 提供 `export_summary_json` 与 `export_frames_csv`。

#### 12. `sim_far/report_html.py` (Create)
* **Type / Scope**: 单文件自包含 HTML 交互式回放报告生成器（Plotly.js）
* **Proposed Changes**: 实现 `generate_html_report(result, output_path)`：将帧数据与多估计器（CV EKF / CV-CA IMM）A/B 对比指标序列化为内嵌 JSON，生成单个 `.html` 文件。页面包含：
  * 顶部 KPI 对比卡片（并排展示 EKF 与 IMM 各项核心指标及差值）。
  * 同步帧滑块与播放控件，联动更新：2D 相机重投影图（真值角点、带噪角点、BA 重投影角点）、俯视/3D 轨迹图（真值、BA 观测、EKF/IMM 估计及 0.3125 s 预测点）。
  * 时序诊断图组：线速度误差 $(v_x, v_y, v_z)$、深度误差、角速度误差、NIS/NEES 曲线、IMM 模式概率曲线，并在时间轴上高亮标注 IPPE 翻转时刻。

#### 13. `sim_far/cli.py` (Create)
* **Type / Scope**: 命令行入口
* **Proposed Changes**: 使用 `argparse` 提供子命令 `run`（指定 `--scenario`、`--duration`、`--fps`、`--noise-px`、`--seed`、`--estimators cv_ekf,cv_ca_imm`、`--out-dir`），串联六阶段流水线，在终端打印简洁的逐级误差对比表，并写出 `report.html`、`summary.json`、`frames.csv`。

#### 14. `tests/test_solver.py` (Create)
* **Type / Scope**: 前端位姿求解单元测试
* **Proposed Changes**: 验证无噪声投影下 IPPE + 4-DoF BA 可精确恢复 5 m 处真值 `(x, y, z, yaw)`（误差 `< 1e-4`）；验证 `select_pnp_solution` 在斜视角下能正确剔除大 roll 镜像解；验证异常角点偏移超过 3 px 时 `huber_activated` 正确置位。

#### 15. `tests/test_estimator.py` (Create)
* **Type / Scope**: 后端 EKF / IMM 状态估计单元测试
* **Proposed Changes**: 验证 `const_vel` 与 `spin` 场景下 15 维 CV EKF 与 15+18 维 CV-CA IMM 均能稳定收敛、无 NaN/发散；验证 `state_at(0.3125)` 前向预测在无噪声场景下与真值吻合；验证相同种子下两次运行输出完全一致（确定性）。

#### 16. `tests/test_e2e_cli.py` (Create)
* **Type / Scope**: 端到端集成测试
* **Proposed Changes**: 通过 CLI 运行短时（如 2 s）A/B 对比场景，断言返回码为 0，且输出目录成功生成非空的 `report.html`、`summary.json` 与 `frames.csv`，并校验 `summary.json` 包含全部逐级拆解字段。

#### 17. `README.md` (Create)
* **Type / Scope**: 项目说明与快速上手文档
* **Proposed Changes**: 说明安装依赖、CLI 常用命令示例、3 类 5 m 场景含义及 HTML 报告各图表解读方式。

### Verification Plan

* **Unit Tests**: `pytest tests/test_solver.py tests/test_estimator.py` — 覆盖无噪声位姿精确恢复、IPPE 选解、Huber 触发、EKF/IMM 收敛与确定性复现。
* **Static Analysis & Linting**: `ruff check sim_far tests` — 确保代码风格与静态检查无报错。
* **E2E/Integration**: `pytest tests/test_e2e_cli.py` 及手动执行 `python -m sim_far.cli run --scenario spin --duration 10 --noise-px 1.0 --seed 42 --out-dir ./out/spin_demo`，确认耗时在 2~5 秒内，并在浏览器中打开 `out/spin_demo/report.html` 验证 2D/3D 联动、A/B 对比与时序图渲染正常。

---

*Drafted with EGM*
