# 高速小陀螺目标的云台控制、轨迹规划与击发策略设计文档

* **作者：** lbw
* **日期：** 2026-12-24
* **状态：** 已修订（已修复评审 Blocker B1–B3 及主要架构项 M1–M3）

---

## 1. 问题陈述（The Problem）

在 RoboMaster 4–5 m 中远距离交战中，重装兵种（42 mm 发射机构，弹速 16 m/s，大惯量 $J_{\text{yaw}} \approx 0.065\text{ kg}\cdot\text{m}^2$，拨弹盘延迟 $100 \pm 5\text{ ms}$）与步兵（17 mm 发射机构，弹速 24 m/s，小惯量 $J_{\text{yaw}} \approx 0.015\text{ kg}\cdot\text{m}^2$，拨弹盘延迟 $40 \pm 10\text{ ms}$）在打击 10–12 rad/s 高速小陀螺目标时，当前 `auto_aim_` 链路暴露出两难的物理矛盾：

1. **硬追最近单板超出云台物理带宽**
   - 当目标以 $\omega = 12\text{ rad/s}$ 原地旋转时，4 块装甲板每 `131 ms` 切换一次，最近装甲板的方位角参考信号是频率 **7.64 Hz**、幅值约 **$\pm 2.7^\circ$** 的锯齿波。
   - 对大惯量重装（电机最大力矩 $\tau_{\max} \approx 1.8\text{ N}\cdot\text{m}$，最大角加速度 $a_{\max} \approx 28\text{ rad/s}^2$），在 $\pm 2.7^\circ$ 摆幅下不饱和的物理频率上限仅约 **3.9 Hz**；硬追 7.64 Hz 锯齿波会导致严重幅值衰减与相位滞后。实车日志回放表明，约 `1.7°` 的云台跟踪误差在 4.4 m 处即映射为 `~130 mm` 靶面偏差，使 `135×55 mm` 装甲板命中率从理想云台的 `98.5%` 骤降至 `20%–40%`。
2. **瞄准车体中心不跟板无法抵抗拨弹盘延迟抖动**
   - 由于拨弹盘出膛延迟存在不可消除的随机抖动（步兵 `40±10 ms`、重装 `100±5 ms`），如果云台停在车体中心不跟板，高速掠过中心的装甲板有效击发窗口过窄，延迟稍有抖动就会脱靶，实战中不可行。
3. **当前开火判定与控制环脱节**
   - 现有 `Planner` 仅依据理想轨迹残差下发开火信号，未将实际云台跟踪误差与角速度匹配度纳入闭环击发判定，导致云台尚未追上或正在回拉换向时即错误发弹。

---

## 2. 概述（Overview）

本设计面向 `auto_aim_` 后端规划、串口通信协议与 1 kHz 下位机云台控制器的联合升级（并在 `sim_far` 仿真平台上先行验证），目标是在**不采用“锁中心不跟板”策略**的前提下，让大惯量重装与小惯量步兵在面对 10–12 rad/s 高速小陀螺时均能稳定形成**宽且抗拨弹延迟抖动的击发窗口**。

核心思路是将“高频锯齿硬追”转化为**“低频周期性同速拦截”**：
- 利用 **次谐波跳板（$k$-skip）** 将轨迹频率从 7.64 Hz 降至云台物理能力以内（2.5–3.8 Hz）；
- 复用并升级现有 TinyMPC，通过 **时变权重 $Q_k$** 与兵种真实加速度约束生成平滑“回拉-锁速”轨迹；
- 将加速度前馈下发至 1 kHz 下位机，叠加 **惯量前馈 + 静摩擦换向补偿** 消除跟踪滞后；
- 在 1 kHz 下位机侧执行 **位置 + 角速度双门控击发**，仅在云台与装甲板角度对准且速度同步时开火，以抵御 `±5–10 ms` 拨弹盘延迟抖动。

---

## 3. 目标（Goals）

1. **统一参数化架构**：同一套规划与控制框架同时支持重装（16 m/s，大惯量，100±5 ms 拨弹延迟）与步兵（24 m/s，小惯量，40±10 ms 拨弹延迟），仅通过物理参数配置切换。
2. **带宽内无滞后跟板**：在 4–5 m、10–12 rad/s 小陀螺工况下，通过 $k$-skip 降频与下位机力矩/摩擦前馈，使锁板击发段内的云台角度误差满足 $|\psi_{\text{gimbal}} - \psi_{\text{target}}| < 67.5\text{ mm} / d$ 且角速度与装甲板同步。
3. **闭环抗拨弹延迟命中**：按实际开火语义（满足阈值下发开火指令，在 `拨弹盘延迟 + 弹道飞行时间` 后判定 `135×55 mm` 装甲板是否命中）显著提升大惯量重装与小惯量步兵的闭环命中率。
4. **复用现有代码资产**：尽量复用 `auto_aim_` 现有 EKF/IMM 与 TinyMPC 求解器框架，避免在 1 kHz 下位机引入重型数值优化器。

---

## 4. 非目标（Non-Goals）

1. **不采用瞄准车体中心不跟板策略**：因拨弹盘延迟抖动导致有效击发窗口过小，明确排除。
2. **不改动机械结构或更换电机**：所有改进在现有云台惯量与力矩上限内完成。
3. **不在 1 kHz 下位机运行在线 QP/MPC 求解**：优化求解保留在上位机，下位机仅执行确定性的低算力轨迹求值、前馈与双环 PID。
4. **不涉及视觉前端装甲板识别与 PnP 求解算法改造**：本设计聚焦于目标状态估计输出之后（`Planner` $\to$ 串口协议 $\to$ 云台控制 $\to$ 击发判定）。

---

## 5. 技术方案（Technical Plan）

### 5.1 系统端到端数据流

```mermaid
flowchart LR
    EKF["EKF/IMM 状态估计\n(x, v, yaw, vyaw, r, P)"] --> Lead["不动点提前量解算\nhit_dt = t_comm + t_feed + t_fly"]
    Lead --> KSkip["k-skip 跳板调度器\n& 状态机"]
    KSkip --> MPC["时变权重 TinyMPC\nQ_k = w_k * cos^2(alpha_k) * Q_max\n|u| <= a_max(兵种)"]
    MPC -->|"yaw, vyaw, ayaw\npitch, vpitch, apitch\nfire_armed, target_yaw"| UART["串口协议 VisionToGimbal\n(含时间戳)"]
    UART --> MCU["1 kHz 下位机控制器\n双环PID + 速度前馈\n+ J*ayaw + tau_c*sgn(vyaw)"]
    MCU --> Gate["1 kHz 位置+速度双门控\n|e_yaw| < 67.5mm/d\n|e_vyaw| < v_tol"]
    Gate -->|"触发拨弹"| Feeder["拨弹盘 (t_feed ± sigma)\n& 弹道飞行 (t_fly)"]
```

---

### 5.2 核心模块设计

#### 模块 A：瞄准提前量与拨弹触发提前量解耦（修复 B1）
- **云台跟踪提前量（不含 `t_feed`）**：云台在任意时刻 $\tau$ 只跟踪：
  $$t_{\text{aim}} = t_{\text{comm}} + t_{\text{fly}}(d(\tau + t_{\text{aim}}), z(\tau + t_{\text{aim}}), v_b)$$
  通过 3 次不动点迭代求解。这样无论弹丸在 $t_0 + t_{\text{feed,nom}} \pm \sigma$ 的哪一刻出膛，只要云台在出膛瞬间处于同速锁板状态，枪口都恰好对准 $t_{\text{exit}} + t_{\text{fly}}$ 所需的命中点，彻底避免 `t_feed` 被双重计入。
- **拨弹触发提前量（仅用于击发时机）**：在时刻 $t_0$ 允许触发拨弹的前提是，预测的出膛时刻 $t_{\text{exit}} = t_0 + t_{\text{feed,nom}}$ 及其抖动区间 $[t_{\text{exit}} - \sigma, t_{\text{exit}} + \sigma]$ 完全落在目标板的 `LOCK` 窗口内（允许在 `SLEW` 末段提前触发拨弹，使出膛点精准落在 `LOCK` 窗口中段）。

#### 模块 B：次谐波 $k$-skip 跳板调度器与极简两态机（修复 B3、M2）
- **带滞回的动态 $k$ 值计算**：给定目标转速 $|\hat{\omega}|$、切板频率 $f_{\text{plate}} = \frac{4|\hat{\omega}|}{2\pi}$ 以及扣除目标平移角加速度裕度后的可用频率上限 $f_{\max} = \frac{1}{2\pi}\sqrt{\frac{\max(5.0,\, a_{\max} - a_{\text{trans}})}{A}}$：
  $$k = \operatorname{clip}\!\left(\left\lceil \frac{f_{\text{plate}}}{0.85 \, f_{\max}} \right\rceil,\; 1,\; 4\right)$$
  相邻 $k$ 档位间增加 $\pm 0.6\text{ rad/s}$ 施密特滞回防止临界转速抖动。
- **极简两态 + 板号承诺（替代冗余 5 态机）**：
  - 仅维护 `locked_plate_id` 与两态：`SLEW`（平滑回拉对准第 `locked_plate_id` 块板入场边缘）与 `LOCK`（装甲板正对角 $|\alpha| \le \alpha_{\text{lock}} = 30^\circ$，同速跟板）。
  - EKF 转速方差收敛（`P_vyaw < 4.0 rad²/s²` 且连续跟踪 $\ge 5$ 帧）仅作为 `fire_armed` 的门控条件，不作为独立阻塞状态。
  - **异常回退**：若目标丢失超过 `150 ms`、或 $\hat{\omega}$ 反向过零（$\hat{\omega} \cdot \hat{\omega}_{\text{lock}} < -1.0\text{ rad/s}$）、或回拉超时（$> 0.5\text{ s}$），立即释放 `locked_plate_id` 重新选板。

#### 模块 C：固定 $Q$ TinyMPC + 分段平滑参考轨迹（修复 M1）
- 保留现有 21 步（`DT = 0.01 s`）TinyMPC 的**固定 $Q$ 离线 Riccati 预计算缓存**（不破坏求解速度），将动态性前移到参考轨迹 `Xref`：
  - **`LOCK` 段**：`Xref` 为锁定装甲板在 $t_{\text{aim}}$ 处的真实位置与角速度曲线；
  - **`SLEW` 段**：用连接当前云台状态 $(\psi_0, \dot{\psi}_0)$ 与下一块目标板 `LOCK` 入口 $(\psi_{\text{in}}, \dot{\psi}_{\text{in}})$ 的**最小加加速度三次/五次多项式**生成平滑回拉参考 `Xref`，彻底解决 200 ms 窗口短于 393 ms $k$-skip 周期的短视问题。
- **兵种物理加速度约束**：`max_yaw_acc` 设为真实电机上限（大惯量重装 `26 rad/s²`，小惯量步兵 `80 rad/s²`）；窗口初速度 $v_0$ 取差分速度中位数防切板尖刺。

#### 模块 D：串口下行协议升级（`VisionToGimbal`，修复 B2、N2）
- 协议统一采用 `__attribute__((packed))` 小端序与现有 CRC8 校验；**所有角度/角速度/角加速度字段在上位机发包前统一换算约定**（或下位机解包入口统一执行 `deg -> rad` 转换，控制器内部全弧度制）：
  - 保留原有 `yaw`（deg）、`pitch`（deg）、`w_yaw`（deg/s）、`w_pitch`（deg/s）、`distance`（m）；
  - 新增 `float a_yaw`（deg/s²，去掉无必要的 `a_pitch`）；
  - 新增 `float target_yaw`（deg）与 `float target_vyaw`（deg/s），供下位机 1 kHz 双门控比对；
  - 新增 `float yaw_tol`（deg，上位机已按 $\frac{0.0675\cos\alpha - r_{\text{margin}}}{d}$ 算好）与 `float pitch_tol`（deg，按 $\frac{0.0275 - r_{\text{margin}}}{d}$ 算好）；
  - 新增 `uint8_t fire_armed`（bit0: 锁板使能）与 `uint8_t shot_seq`（期望击发周期号，用于下位机单发锁存）。
- **下位机本地外推与超时保护**：$\Delta t$ 以**下位机本地收包时刻**起算（不依赖跨端时钟同步），设置硬上限 $\Delta t_{\max} = 20\text{ ms}$；超时后立即清零 `fire_armed` 并将 `a_yaw` 衰减至 0。

#### 模块 E：1 kHz 下位机控制器与双门控击发（修复 B2、B3、M2、N1）
- **控制律（每 1 ms 执行，全弧度制）**：
  $$\omega_{\text{ref}} = \text{PID}_{\text{pos}}(\psi_{\text{ref}} - \psi_{\text{gimbal}}) + \dot{\psi}_{\text{ref}}$$
  $$\tau = \operatorname{clip}\!\Big(\text{PID}_{\text{vel}}(\omega_{\text{ref}} - \omega_{\text{gimbal}}) + J \cdot \ddot{\psi}_{\text{ref}} + b \cdot \dot{\psi}_{\text{ref}},\; -\tau_{\max},\; \tau_{\max}\Big)$$
  （静摩擦前馈 $\tau_c \tanh(\dot{\psi}_{\text{ref}}/\epsilon)$ 降级为可选消融项，默认关闭。）
- **1 kHz 双门控 + 单发锁存击发**：
  同时满足以下 5 个条件时触发一次拨弹：
  1. `fire_armed == 1` 且距上次收包 $\Delta t \le 20\text{ ms}$；
  2. **单发锁存与冷却**：`shot_seq != last_fired_seq` 且距上次拨弹超过最小冷却时间（重装 `400 ms` / 步兵 `80 ms`）；
  3. **Yaw 位置门控**：$|\psi_{\text{gimbal}} - \psi_{\text{target}}(t)| < \text{yaw\_tol}$；
  4. **Pitch 位置门控**：$|\theta_{\text{gimbal}} - \theta_{\text{target}}(t)| < \text{pitch\_tol}$；
  5. **Yaw 角速度同步门控**：$|\omega_{\text{gimbal}} - \dot{\psi}_{\text{target}}(t)| < v_{\text{tol}}$，其中 $v_{\text{tol}} = \max\!\left(0.3\text{ rad/s},\; \frac{0.025}{d \cdot \sigma_{\text{feed}}}\right)$（保证 $\pm\sigma_{\text{feed}}$ 抖动引入的额外位移小于 25 mm）。

---

## 6. 备选方案（Alternatives Considered）

### 方案 1：瞄准车体中心不跟板（Center-Aim / 等板策略）
- **机制**：高转速小陀螺下云台仅瞄准旋转中心，预测装甲板转正时刻提前下发开火指令。
- **结论**：**作者否决（Rejected by author）** — 拨弹盘存在不可消除的延迟抖动（步兵 `40±10 ms`、重装 `100±5 ms`）。不跟板时，12 rad/s 旋转的装甲板掠过枪口中心的时间窗口过窄，延迟稍有抖动即脱靶，实战中无法稳定命中。

### 方案 2：保持现有双环 PID + 速度前馈硬追 7.6 Hz 全锯齿波
- **机制**：不跳板、不加惯量/摩擦前馈，仅通过调大 PID 增益或缩短预测衰减来追逐每一块最近装甲板。
- **结论**：**否决** — 大惯量重装在 $\pm 2.7^\circ$ 摆幅下的电机力矩不饱和频率上限仅约 `3.9 Hz`，远低于 12 rad/s 目标的 `7.64 Hz` 切板频率。实车日志闭环仿真显示，该方案跟踪误差达 `~1.7°`（4.4 m 处 ~130 mm），导致 `135×55 mm` 板面命中率从理想云台的 `98.5%` 跌至 `20%–40%`。

### 方案 3：在 1 kHz 下位机（MCU）直接运行在线 QP/MPC 求解
- **机制**：上位机仅下发目标状态，由下位机单片机每 1 ms 实时求解带约束 QP。
- **结论**：**否决** — 在 1 kHz MCU 上运行在线数值优化对算力、浮点确定性和调参稳定性要求过高；相比之下，“上位机 100 Hz TinyMPC 规划 + 下位机 1 kHz 局部外推与力矩前馈”在保证同等级性能的同时显著降低下位机复杂度与失稳风险。

### 方案 4：单步因果 PD 平滑滤波替代对称窗口 TinyMPC
- **机制**：用单步因果 PD 限加速度跟踪器平滑目标 yaw 曲线。
- **结论**：**否决** — 实测在不对称锯齿波上引入严重相位滞后和均值下偏（绿色滤波曲线落入锯齿波谷），无法在锁板段对齐目标角度。

---

## 7. 详细实施计划（Detailed Implementation）

本实施计划分为两个阶段：**阶段一在 `sim_far` 仿真平台完成全链路闭环建模与实车日志对比验证**；**阶段二将验证通过的参数与算法回迁至 `auto_aim_` 实车代码与下位机**。所有涉及文件清单与改动说明如下：

### 阶段一：`sim_far` 仿真平台闭环实现与验证

1. **修改 `./sim_far/planner.py`**
   - **改动内容**：
     - 在 `PlannerConfig` 中新增 `feeder_delay_s`（重装 `0.10 s`、步兵 `0.04 s`）、`feeder_jitter_s`（重装 `0.005 s`、步兵 `0.010 s`）、`k_skip_enabled`、`q_pos_max`、`q_vel_max`、`slew_q_scale` 参数；
     - 在 `AutoAimPlanner` 中实现 **$k$-skip 跳板调度器与 5 态状态机**（`IDLE` / `ACQUIRE` / `SLEW_TO_INTERCEPT` / `VELOCITY_LOCK` / `POST_FIRE_COAST`），并维护锁定板号防止中途换板抖动；
     - 升级 `BoundedAccelMpc1D` 支持按步长传入时变权重向量 $Q_{\text{pos},k} = w_k \cos^2(\alpha_k) Q_{\text{pos},\max}$ 与 $Q_{\text{vel},k} = w_k \cos^2(\alpha_k) Q_{\text{vel},\max}$，并在 `PlanResult` 中新增 `aim_yaw_acc`、`aim_pitch_acc`、`fire_armed`、`k_skip`、`phase` 字段。
   - **原因**：实现低频次谐波拦截与时变权重平滑轨迹生成，并输出下位机惯量前馈所需的角加速度。

2. **修改 `./sim_far/gimbal_ctrl.py`**
   - **改动内容**：
     - 在 `AxisConfig` 中新增 `coulomb_tau`（库仑静摩擦补偿力矩 $\tau_c$）与 `stiction_eps`（$\tanh$ 平滑过渡区）；
     - 在 `GimbalAxisSim.step()` 中增加 `ref_acc_ff` 输入，实现完整前馈控制律：$\tau_{\text{ff}} = J\ddot{\psi}_{\text{ref}} + b\dot{\psi}_{\text{ref}} + \tau_c\tanh(\dot{\psi}_{\text{ref}}/\epsilon)$；
     - 在 `GimbalSimulator` 的 1 kHz 子步循环中实现基于 `stamp` 的本地二阶外推与 **1 kHz 位置+速度双门控击发判定**（`fire_armed` 且 $|\psi - \psi^*| < 67.5\text{ mm}/d$ 且 $|\omega - \dot{\psi}^*| < v_{\text{tol}}$）；
     - 新增 **拨弹盘延迟与抖动模型**（`feeder_delay_s ± feeder_jitter_s` 均匀/高斯采样），记录每颗实发弹丸的真实出膛时刻 $t_{\text{exit}}$ 与出膛姿态 $(\psi(t_{\text{exit}}), \theta(t_{\text{exit}}))$。
   - **原因**：真实还原 1 kHz 下位机力矩前馈、静摩擦换向补偿、双门控击发与拨弹盘随机延迟。

3. **修改 `./sim_far/web_replay.py`**
   - **改动内容**：
     - 将靶面散布与命中率统计升级为基于“真实出膛时刻 + 弹道飞行时间（$t_{\text{exit}} + t_{\text{fly}}$）”的闭环命中判定；
     - 在指标栏新增显示当前 $k$-skip 值、有效击发窗口时长（ms）以及电机峰值力矩利用率（$\tau / \tau_{\max}$）。
   - **原因**：在 OmniScope 风格回放界面中直观对比改进前后的靶面散布与 Yaw 跟踪曲线。

4. **新增 `./tests/test_kskip_mpc.py`**
   - **改动内容**：覆盖 $k$-skip 频率计算、时变权重 `BoundedAccelMpc1D` 求解收敛性、1 kHz 力矩/摩擦前馈闭环跟踪误差以及拨弹盘延迟抖动下的双门控命中判定单元测试。
   - **原因**：保证规划器、状态机与控制器数学正确性及回归稳定性。

---

### 阶段二：`auto_aim_` 实车代码与协议回迁

5. **修改 `../auto_aim_/configs/sentry.yaml`**
   - **改动内容**：新增 `feeder_delay_s`、`k_skip_enabled`、`max_yaw_acc`（按重装/步兵区分）、`Q_yaw_vel`、`slew_q_scale` 及 `fire_vyaw_tol` 配置项。
   - **原因**：将兵种物理参数与动态 TinyMPC 权重配置化，实现重装与步兵统一代码库切换。

6. **修改 `../auto_aim_/tasks/auto_aim/planner/planner.cpp`（及对应头文件）**
   - **改动内容**：
     - 将 `feeder_delay_s` 纳入 `compute_base_dt` / `solve_hit_dt`；
     - 集成 $k$-skip 跳板调度状态机与锁板承诺逻辑；
     - 在 `get_trajectory` 中按阶段与正对角 $\cos^2\alpha_k$ 调整参考轨迹或权重，并将 TinyMPC 输出的 `plan.yaw_acc / plan.pitch_acc` 与 `fire_armed` 透传给通信层。
   - **原因**：将仿真验证通过的规划策略部署到实车上位机。

7. **修改 `../auto_aim_/io/gimbal/gimbal.hpp`（及对应 `.cpp` 与下位机协议端）**
   - **改动内容**：在 `VisionToGimbal` 结构体中扩展 `a_yaw`、`a_pitch`、`target_yaw`、`fire_armed`、`stamp_ms` 字段并更新帧长与 `static_assert` 校验；下位机 1 kHz 接收端同步升级前馈控制律与双门控击发逻辑。
   - **原因**：打通上位机加速度前馈与下位机 1 kHz 确定性击发门控的通信链路。
