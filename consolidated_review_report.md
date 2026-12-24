# 综合评审报告（Consolidated Review Report）

* **评审目标文档**：[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md)（`FeatureRange: 1..136`，`DetailedRange: 137..185`）
* **执行模式**：Uninterrupted Full Flow（`egm-zoom-out`、`egm-inventive-catalyst`、`egm-comprehension`、`egm-design`、`egm-implementation-readiness`）
* **日期**：2026-12-24

---

## 一、优先整改清单（Prioritized Action Items）

### 🔴 Blocker（阻断级 — 必须先修正才能进入实现）

#### B1. 拨弹盘延迟在“云台跟踪提前量”与“连续跟板”中被双重计入（物理模型致命错误）
* **引用位置**：[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L72-L76)（`#### 模块 A：含拨弹盘延迟的不动点提前量解算`，“将 `Planner::solve_hit_dt` 中的基础延迟扩展为：$t_{\text{base}} = t_{\text{comm}} + t_{\text{feed,nom}}$”）、[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L109-L113)（`#### 模块 E：1 kHz 下位机控制器与双门控击发`）
* **问题根因**：若云台跟踪的是包含 `t_feed`（重装 `100 ms`）的参考角，且在 $t_0$ 触发拨弹后云台继续沿轨迹跟板，则弹丸在 $t_0 + 100\text{ ms}$ 出膛时枪口实际指向 $t_0 + 200\text{ ms} + t_{\text{fly}}$（**重复计入 `100 ms`**，12 rad/s 下偏转 $68.8^\circ$）。反之若触发后冻结云台，则破坏了“同速跟板抵御拨弹抖动”的核心前提。
* **整改方案**：将**瞄准提前量**与**拨弹触发提前量**解耦：
  1. 云台轨迹仅跟踪 `t_comm + t_fly`（**不含 `t_feed`**），确保弹丸在锁板段任意出膛时刻 $t_{\text{exit}}$，枪口都恰好对准 $t_{\text{exit}} + t_{\text{fly}}$ 的命中点；
  2. `t_feed` 仅用于**击发触发提前判定**：在 $t_0$ 触发拨弹的前提是预期 $[t_0, t_0 + t_{\text{feed}} + \sigma]$ 潜伏期结束时的出膛点 $t_{\text{exit}}$ 落在 `VELOCITY_LOCK` 窗口内（必要时在回拉末段提前触发拨弹）。

#### B2. `VisionToGimbal` 串口协议缺失 1 kHz 双门控必需字段，且存在单位/时钟域/超时漏洞
* **引用位置**：[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L97-L102)（`#### 模块 D：串口下行协议升级`）、[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L109-L113)（`#### 模块 E`，“$|\psi_{\text{gimbal}} - \psi_{\text{target}}(t)| < \frac{0.0675}{d}$”）、[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L183-L185)（阶段二步骤 7）
* **问题根因**：
  1. 协议仅新增 `a_yaw, a_pitch, target_yaw, fire_armed, stamp_ms`，**缺少 `target_vyaw`（目标角速度）与 `distance`（或预计算的 `yaw_tol`）**，下位机无法执行双门控；
  2. 协议用 `deg / deg/s²`，控制器与门控公式用 `rad / rad/s²`，未明确转换边界；
  3. 上位机 `stamp_ms` 与下位机无时钟同步，且丢包时二阶外推 $\frac{1}{2}\ddot{\psi}\Delta t^2$ 无超时上限，30–50 ms 丢包即二次发散。
* **整改方案**：补全 `VisionToGimbal` 字节偏移表（含 `target_vyaw`、`yaw_tol`、端序/打包/CRC），统一物理单位转换边界；外推 $\Delta t$ 改用下位机本地收包时刻起算并加硬上限 $\Delta t_{\max} \approx 15\text{–}20\text{ ms}$（超时清零 `fire_armed` 并衰减 `a_yaw`）。

#### B3. 1 kHz 双门控与 5 态状态机缺少精确转换阈值、单发锁存及上下位机闭环
* **引用位置**：[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L83-L85)（`#### 模块 B`，“状态机与板号承诺”）、[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L109-L113)（`#### 模块 E`）、[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L146) & [L154-L155](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L154-L155)
* **问题根因**：
  1. 1 kHz 门控缺少单发锁存（one-shot latch）与冷却时间，进入窗口会在数毫秒内重复触发拨弹；
  2. 上位机 `VELOCITY_LOCK -> POST_FIRE_COAST` 需要知晓下位机已击发，但上行协议无回传机制；
  3. $\alpha_{\text{lock}}$、`P_vyaw` 收敛阈值、`v_tol`（`fire_vyaw_tol`）、`POST_FIRE_COAST` 时长及目标反转/急停/丢帧时的异常回退条件全部缺失。
* **整改方案**：简化状态机（去除冗余的 `ACQUIRE` 与 `POST_FIRE_COAST`，收缩为 `locked_plate_id + SLEW/LOCK` 两态），补充完整转换阈值表、下位机单发锁存/冷却时间及 `v_tol` 量化公式。

---

### 🟡 Major（重要级 — 架构简化与鲁棒性必改）

#### M1. 时变权重 $Q_k$ 破坏 TinyMPC 离线缓存且 200 ms 时域不足以覆盖 $k$-skip 周期（262–393 ms）
* **引用位置**：[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L87-L95)（`#### 模块 C：时变权重 TinyMPC 规划器`）、[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L147) & [L180](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L180)
* **问题与建议**：时变 $Q_k$ 使 TinyMPC 离线 Riccati 预计算失效；同时 21 步（200 ms）窗口短于重装 $k=3$ 的 393 ms 周期，回拉前半段“看不见”锁板入口。建议**直接定稿采用固定 $Q$ + 回拉段解析三次/五次多项式参考轨迹 `Xref`**（或非均匀步长网格），既保留 TinyMPC 预计算速度，又消除 L180 二选一未决问题。

#### M2. $k$ 值计算缺少施密特滞回、忽略目标平移分量，且位置门控未考虑 $\cos\alpha$ 投影与 Pitch 轴
* **引用位置**：[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L79-L82)（`动态 k 值计算`）、[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L112)（位置门控公式）
* **问题与建议**：临界转速处 $k$ 值会在 2↔3 抖动，需加滞回带并在 $a_{\max}$ 中扣除目标平移角加速度裕度；位置门控应修正为 $\frac{0.0675\cos\alpha - r_{\text{margin}}}{d}$，并补充 Pitch 轴容差判定（`55 mm` 高度比水平宽度更窄）。

#### M3. 缺少消融验证顺序、参数默认值、拨弹随机分布定义与量化验收标准
* **引用位置**：[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L143-L166)（阶段一）、[design_draft.md](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L172-L185)（阶段二）
* **问题与建议**：补充各新增参数默认值表、固定拨弹抖动分布（如截断高斯 + RNG seed）、明确阶段一消融顺序（先验证 `k-skip + J*a_yaw`，确认 100 Hz 上位机门控确实不足再下沉 1 kHz MCU 门控）及阶段一→阶段二的量化命中率准入门槛。

---

### 🟢 Nit（细节优化）

- **N1. 换向静摩擦前馈 $\tau_c$ 降级为可选消融项**：实车易随温度/线束漂移，且 $k$-skip 锁板段已单向运动，先验证纯惯量前馈 $J\ddot{\psi}_{\text{ref}}$；若保留需补充辨识方法与 70%–80% 保守系数。
- **N2. 砍掉 `a_pitch` 协议字段（YAGNI）**：4–5 m 小陀螺 Pitch 轴缓变，无需为 Pitch 增加加速度前馈与串口字段。
- **N3. 统一两阶段命名并补齐符号/术语说明**：统一 `q_vel_max / Q_yaw_vel`、`aim_yaw_acc / plan.yaw_acc / a_yaw`；删除 [L133](file:///home/lbw/Project/RM2027/sim_far/design_draft.md#L133) 悬空的“绿色滤波曲线”引用；说明 `sentry.yaml` 为统一实车配置文件。

---

## 二、追踪矩阵（Traceability Matrix）

| 综合条目 | 严重度 | 来源评审员与原始编号 |
| :--- | :---: | :--- |
| **B1** 拨弹盘延迟双重计入与窗口错位 | 🔴 Blocker | `egm-inventive-catalyst` #1、`egm-design` #1 |
| **B2** 串口协议缺失字段 + 单位/时钟/超时漏洞 | 🔴 Blocker | `egm-comprehension` #1/#2、`egm-design` #2、`egm-implementation-readiness` #2/#3、`egm-inventive-catalyst` #3 |
| **B3** 状态机/双门控缺失阈值、单发锁存与闭环 | 🔴 Blocker | `egm-design` #3、`egm-implementation-readiness` #1/#3、`egm-comprehension` #3、`egm-zoom-out` #2 |
| **M1** 时变 $Q_k$ 破坏缓存 + 200 ms 时域失配 | 🟡 Major | `egm-zoom-out` #1、`egm-inventive-catalyst` #2、`egm-design` #4、`egm-implementation-readiness` #4 |
| **M2** $k$ 值滞回/平移裕度 + $\cos\alpha$/Pitch 门控 | 🟡 Major | `egm-design` #4/#5、`egm-comprehension` #4 |
| **M3** 消融顺序、默认值、分布定义与验收标准 | 🟡 Major | `egm-zoom-out` #3/#5、`egm-implementation-readiness` #4/#5/#6 |
| **N1–N3** 静摩擦降级、`a_pitch` YAGNI、命名/术语 | 🟢 Nit | `egm-zoom-out` #3/#4、`egm-design` #6、`egm-comprehension` #5/#6、`egm-implementation-readiness` #7 |
