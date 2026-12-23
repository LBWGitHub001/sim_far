# RoboMaster 5 m 远距离自瞄后端状态估计仿真（sim_far）

* **Author:** lbw
* **Date:** 2026-12-23

## Overview

本项目在纯 Python 独立仿真环境中，针对 RoboMaster 重装发射端（弹速 16 m/s、距离 5 m，对应约 0.31 s 预测时域）打击非重装标准装甲板目标的工况，复现 `auto_aim_`（`main` 分支）的前端位姿求解与后端状态估计链路。仿真器生成目标运动真值与带像素噪声的 2D 装甲板角点投影，1:1 复刻 `solver.cpp` 的 `solvePnPGeneric(SOLVEPNP_IPPE)` 多解甄别与 4-DoF 解析 BA（Huber 阈值 $\delta = 3.0\text{ px}$，固定 pitch = ±15°、roll = 0°），在云台固定、IMU 无时间戳错配但带轻微噪声的条件下，运行现有 `target.cpp` / `tracker.cpp` 中的 15 维 CV EKF 与 15+18 维 CV-CA IMM 作为 baseline。核心目标是定位并量化 5 m 远距离下“估计速度噪声过大”的根因，并输出单文件 HTML 交互式回放与状态估计指标报告。

## Analysis

### 核心风险与盲区

1. **纯 Python 复刻的静默数值漂移**
   - 将 C++ 的 IPPE 多解甄别、4-DoF 解析 BA、15 维 CV EKF / 15+18 维 CV-CA IMM 移植到 Python/NumPy 时，欧拉角顺序、角度归一化（$\pm\pi$ 跳变）、OpenCV 版本间的 IPPE 候选解排序、BA 阻尼与终止条件、以及 IMM 协方差混合与 Joseph 形式更新，均可能引入不易察觉的数值差异。
   - 若无基准对照，仿真中观察到的速度噪声可能来自移植误差而非真实算法问题。

2. **5 m 远距离下速度估计噪声的几何与滤波根因**
   - **深度误差随距离平方放大**：5 m 处标准小装甲板（135 mm × 56 mm）在图像中仅占约十余到二十余像素，0.5~1.0 px 的角点抖动会导致径向深度 $z$ 误差呈 $O(z^2)$ 放大。
   - **IPPE 双解翻转与 4-DoF BA 局部极小**：5 m 处平面 PnP 的两个镜像解重投影误差几乎一致；若 `select_pnp_solution` 选错分支，4-DoF BA 会落入镜像局部极小，引发 yaw 跳变，并通过旋转中心半径耦合进线速度与角速度估计。
   - **Huber 阈值在 5 m 处可能失效**：$\delta = 3.0\text{ px}$ 相对于 5 m 处十余像素的装甲板过大，常规噪声几乎全部落在二次区间内，无法抑制异常角点。
   - **IMM 模式切换抖动**：在匀速或弱机动工况下，5 m 处的观测噪声可能诱发 CV-CA 模式概率频繁切换，反而放大速度估计方差。
   - **0.31 s 预测时域放大效应**：速度估计标准差 $\sigma_v$ 会直接线性放大为约 $0.31\,\sigma_v$ 的前向预测位置误差，仅看当前帧位置 RMSE 无法反映真实影响。

3. **观测噪声模型失真风险**
   - 若仅对 2D 角点加独立同分布高斯白噪声，会低估真实 5 m 场景中的像素量化误差、灯条端点抖动、漏检与离群帧；需要支持可插拔的噪声配置，以区分“几何/滤波理论下限”与“检测器异常”。

4. **HTML 可视化过度设计风险**
   - 10 s、100~200 Hz 的单次仿真仅 1,000~2,000 帧数据。若搭建独立前端工程（React/WebGL），开发与维护成本会超过仿真核心本身。

### 核心矛盾与理想最终解（IFR）

* **矛盾 1（1:1 真实性 vs. 纯 Python 快速迭代）**：既要保证与 C++ `auto_aim_` 行为一致，又不希望引入实车 C++ 运行时耦合。
  * **解法（验证分离）**：仿真器保持 100% 纯 Python 实现，通过从 `auto_aim_` 导出少量确定性输入/输出样本（Golden Trace，约 50~100 帧）做离线单元测试，锁死数值一致性。
* **矛盾 2（深度诊断信息 vs. 零门槛回放）**：既要同步查看 2D 重投影、3D 轨迹、IPPE 翻转、BA 残差与 EKF/IMM 协方差，又要界面清晰、零部署成本。
  * **解法（单文件静态 HTML 报告）**：每次运行生成单个自包含 `.html` 文件（内嵌 JSON 数据 + Plotly.js 同步时间轴），浏览器直接打开即可交互回放和对比。
* **理想最终解（IFR）**：一条 CLI 命令在 2 秒内跑完确定性 5 m 场景，将 0.31 s 前向预测误差逐级拆解为“几何/PnP 下限 → IPPE 翻转 → BA 偏差 → EKF/IMM 滤波放大”，并输出单文件交互式 HTML 报告及可批量对比的 JSON/CSV 指标。

## Goals vs. Non-Goals

* **In-Scope Goals:**
  * 纯 Python 独立仿真框架，模块化拆分：`Scenario/GT` → `Sensor/Projection` → `PoseSolver (IPPE+4-DoF BA)` → `Estimator (15-dim EKF / CV-CA IMM)` → `Metrics` → `HTML Reporter`。
  * 1:1 复现 `auto_aim_` `main` 分支的 `solvePnPGeneric(IPPE)` + `select_pnp_solution` + 4-DoF 解析 BA（Huber $\delta=3.0\text{ px}$）及 `target.cpp` / `tracker.cpp` 中的 15 维 CV EKF / 15+18 维 CV-CA IMM。
  * 覆盖 3 类典型 5 m 运动场景：匀速平移、小陀螺旋转、急停/加减速变向。
  * 逐级诊断指标：原始 PnP/BA 位姿误差、IPPE 翻转率、Huber 触发率、速度 RMSE、NEES/NIS 一致性检验，以及 **0.31 s 前向预测装甲板中心误差**。
  * 单文件自包含 HTML 交互式回放（2D 相机重投影视角、俯视/3D 轨迹、速度与误差时序图），支持同一真值轨迹下不同估计器（如 CV EKF vs. CV-CA IMM）的 A/B 叠加对比。

* **Out-of-Scope Non-Goals:**
  * 直接接入或编译链接 `auto_aim_` 实时 C++ 节点/进程。
  * 弹道解算（重力/空气阻力）、火控窗口判定、云台动力学与 PID 跟踪控制。
  * IMU 时间戳错配仿真、重装目标（大装甲板）特殊建模、前哨站/平衡步兵特判。
  * 完整图像渲染与 YOLO 检测器仿真。

## Alternatives Weighed

* **使用 `pybind11` 封装 C++ `auto_aim_` 代码**
  * *Rejected by author / scope constraint*: 明确要求不接入现有 C++ 代码、使用纯 Python 快速开发。改为纯 Python 复刻 + 可选离线 Golden Trace 回归校验。
* **使用自定义 React + Three.js Web 应用做回放**
  * *Rejected*: 引入前端构建链与维护成本，对 1,000~2,000 帧离线诊断属于过度设计。改为单文件自包含 HTML + Plotly.js。
* **仅评估当前帧位置/速度 RMSE**
  * *Rejected*: 无法定位速度噪声是来自前端几何/IPPE 翻转还是后端滤波器 $Q/R$ 失配，也无法直接量化对 16 m/s、5 m（0.31 s 提前量）工况的实际影响。改为逐级误差拆解 + NEES/NIS + 0.31 s 前向预测误差。

## Key Decisions & Staging for Next Steps

以下关键决策已确认，直接带入 `/egm-draft` 正式设计阶段：

1. **相机内参、畸变与帧率**：首版采用可配置的默认参数（如 100 Hz、1440×1080 标准针孔模型与默认焦距/畸变），不强依赖外部实车 yaml 文件。
2. **1:1 数值一致性校验**：首版仅通过逐行对照 `auto_aim_` `main` 分支源码（`solver.cpp` / `target.cpp` / `tracker.cpp`）保证逻辑一致；离线 Golden Trace 校验留待日后有实测数据时再补齐。
3. **逐级误差拆解与核心指标**：完整实现逐级误差拆解（原始 PnP/BA 位姿误差、IPPE 翻转率、Huber 触发率、速度 RMSE、NEES/NIS 一致性检验，以及 0.31 s 前向预测装甲板中心误差）。
4. **HTML A/B 对比**：首版单文件自包含 HTML（Plotly.js）默认支持在同一真值轨迹下，对 `15 维 CV EKF` 与 `15+18 维 CV-CA IMM` 进行叠加对比回放。
