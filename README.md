# sim_far — RoboMaster 5 m 自瞄后端状态估计仿真

纯 Python 独立仿真与诊断框架，针对重装发射端（弹速 16 m/s、距离 5 m，0.3125 s 预测时域）打击非重装标准装甲板目标的工况，复现 `auto_aim_`（`main` 分支）的 `IPPE 多解甄别 + 4-DoF 解析 BA` 与 `15 维 CV EKF / 15+18 维 CV-CA IMM`，用于定位和量化 5 m 远距离下“估计速度噪声过大”的根因。

## 快速运行

```bash
# 运行 5 m 小陀螺场景（10 s, 100 Hz, 1.0 px 角点噪声），同步对比 CV EKF 与 CV-CA IMM
python3 -m sim_far.cli run --scenario spin --duration 10 --noise-px 1.0 --seed 42 --out-dir out/spin_demo

# 运行匀速平移场景
python3 -m sim_far.cli run --scenario const_vel --duration 10 --noise-px 1.0 --seed 42 --out-dir out/const_vel_demo

# 运行急停/加减速变向场景
python3 -m sim_far.cli run --scenario accel_reverse --duration 10 --noise-px 1.0 --seed 42 --out-dir out/accel_demo
```

运行完成后，直接双击打开输出目录中的 `report.html` 即可在浏览器中查看交互式 2D/俯视回放与 A/B 误差对比（离线单文件自包含，无需本地服务器）。

## 运行测试

```bash
pytest -v
```
