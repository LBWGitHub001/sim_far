"""Dual-loop PID + velocity feedforward gimbal controller and 1 kHz 2-axis plant."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Tuple

from sim_far.math_utils import limit_rad


@dataclass
class PidParams:
    kp: float
    ki: float
    kd: float
    i_limit: float
    out_limit: float


@dataclass
class AxisConfig:
    """Physical plant + dual-loop PID parameters for one gimbal axis (yaw or pitch)."""

    inertia_j: float  # kg*m^2
    damping_b: float  # N*m*s/rad
    tau_max: float  # N*m
    pos_pid: PidParams
    vel_pid: PidParams
    k_ff: float = 1.0  # velocity feedforward gain


@dataclass
class GimbalConfig:
    """Full 2-axis gimbal configuration + communication delay."""

    name: str
    yaw: AxisConfig
    pitch: AxisConfig
    comm_delay_s: float = 0.02  # serial + MCU control delay
    substep_dt: float = 0.001  # 1 kHz inner loop


def make_gimbal_preset(preset: str, k_ff: float = 1.0) -> GimbalConfig:
    """Create standard gimbal presets: 'small_inertia' (from rlog) or 'large_inertia' (heavy 42mm)."""
    if preset == "small_inertia":
        # Calibrated to match real sentry rlog (~30 ms tracking lag, ~1.2 deg RMSE)
        return GimbalConfig(
            name=f"small_inertia_ff{k_ff:g}",
            yaw=AxisConfig(
                inertia_j=0.015,
                damping_b=0.08,
                tau_max=1.2,
                pos_pid=PidParams(kp=28.0, ki=1.0, kd=0.35, i_limit=1.5, out_limit=12.0),
                vel_pid=PidParams(kp=0.55, ki=4.5, kd=0.002, i_limit=0.6, out_limit=1.2),
                k_ff=k_ff,
            ),
            pitch=AxisConfig(
                inertia_j=0.008,
                damping_b=0.05,
                tau_max=0.8,
                pos_pid=PidParams(kp=32.0, ki=1.5, kd=0.30, i_limit=1.5, out_limit=12.0),
                vel_pid=PidParams(kp=0.38, ki=3.5, kd=0.0015, i_limit=0.5, out_limit=0.8),
                k_ff=k_ff,
            ),
            comm_delay_s=0.015,
        )
    if preset == "large_inertia":
        # Heavy/Hero 42mm turret (~4.3x yaw inertia, ~4x pitch inertia, lower max accel)
        return GimbalConfig(
            name=f"large_inertia_ff{k_ff:g}",
            yaw=AxisConfig(
                inertia_j=0.065,
                damping_b=0.18,
                tau_max=1.8,
                pos_pid=PidParams(kp=14.0, ki=0.6, kd=0.45, i_limit=1.2, out_limit=8.0),
                vel_pid=PidParams(kp=1.10, ki=6.0, kd=0.005, i_limit=1.0, out_limit=1.8),
                k_ff=k_ff,
            ),
            pitch=AxisConfig(
                inertia_j=0.032,
                damping_b=0.12,
                tau_max=1.2,
                pos_pid=PidParams(kp=16.0, ki=0.8, kd=0.40, i_limit=1.2, out_limit=8.0),
                vel_pid=PidParams(kp=0.75, ki=4.5, kd=0.004, i_limit=0.8, out_limit=1.2),
                k_ff=k_ff,
            ),
            comm_delay_s=0.020,
        )
    raise ValueError(f"Unknown gimbal preset: {preset}")


class _PidState:
    def __init__(self, params: PidParams) -> None:
        self.p = params
        self.integral = 0.0
        self.prev_err = 0.0
        self.initialized = False

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_err = 0.0
        self.initialized = False

    def step(self, err: float, dt: float) -> float:
        if not self.initialized:
            self.prev_err = err
            self.initialized = True
        d_err = (err - self.prev_err) / dt if dt > 1e-6 else 0.0
        self.prev_err = err
        self.integral = max(-self.p.i_limit, min(self.p.i_limit, self.integral + err * dt))
        out = self.p.kp * err + self.p.ki * self.integral + self.p.kd * d_err
        return max(-self.p.out_limit, min(self.p.out_limit, out))


class GimbalAxisSim:
    """Single-axis dual-loop PID + velocity feedforward + 2nd-order rigid body plant."""

    def __init__(self, cfg: AxisConfig, wrap_angle: bool = True) -> None:
        self.cfg = cfg
        self.wrap_angle = wrap_angle
        self.pos_pid = _PidState(cfg.pos_pid)
        self.vel_pid = _PidState(cfg.vel_pid)
        self.angle = 0.0
        self.vel = 0.0
        self.last_tau = 0.0

    def reset(self, angle: float, vel: float = 0.0) -> None:
        self.angle = angle
        self.vel = vel
        self.last_tau = 0.0
        self.pos_pid.reset()
        self.vel_pid.reset()

    def step(
        self,
        ref_angle: float,
        ref_vel_ff: float,
        dt: float,
        ref_acc_ff: float = 0.0,
    ) -> Tuple[float, float]:
        err = limit_rad(ref_angle - self.angle) if self.wrap_angle else (ref_angle - self.angle)
        w_ref = self.pos_pid.step(err, dt) + self.cfg.k_ff * ref_vel_ff
        w_ref = max(-self.cfg.pos_pid.out_limit, min(self.cfg.pos_pid.out_limit, w_ref))
        tau_fb = self.vel_pid.step(w_ref - self.vel, dt)
        tau_ff = self.cfg.k_ff * (self.cfg.inertia_j * ref_acc_ff + self.cfg.damping_b * ref_vel_ff)
        tau = max(-self.cfg.tau_max, min(self.cfg.tau_max, tau_fb + tau_ff))
        acc = (tau - self.cfg.damping_b * self.vel) / self.cfg.inertia_j
        self.vel += acc * dt
        self.angle = limit_rad(self.angle + self.vel * dt) if self.wrap_angle else (self.angle + self.vel * dt)
        self.last_tau = tau
        return self.angle, self.vel


class GimbalSimulator:
    """2-axis gimbal simulator with VisionToGimbal FIFO delay and 1 kHz substepping."""

    def __init__(self, cfg: GimbalConfig) -> None:
        self.cfg = cfg
        self.yaw = GimbalAxisSim(cfg.yaw, wrap_angle=True)
        self.pitch = GimbalAxisSim(cfg.pitch, wrap_angle=False)
        self._cmd_queue: Deque[Tuple[float, float, float, float, float, float]] = deque()
        self._active_cmd: Tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
        self._active_rx_t: float = 0.0
        self._initialized = False
        self.last_fired_seq: int = -1
        self.last_fire_t: float = -1e9

    def reset(self, yaw: float, pitch: float) -> None:
        self.yaw.reset(yaw, 0.0)
        self.pitch.reset(pitch, 0.0)
        self._cmd_queue.clear()
        self._active_cmd = (yaw, 0.0, 0.0, pitch, 0.0)
        self._active_rx_t = 0.0
        self._initialized = True
        self.last_fired_seq = -1
        self.last_fire_t = -1e9

    def step(
        self,
        t: float,
        dt: float,
        cmd_yaw: float,
        cmd_yaw_vel: float,
        cmd_pitch: float,
        cmd_pitch_vel: float,
        cmd_yaw_acc: float = 0.0,
    ) -> Tuple[float, float, float, float]:
        """Push new VisionToGimbal command and integrate gimbal dynamics over dt with 1 kHz substepping."""
        if not self._initialized:
            self.reset(cmd_yaw, cmd_pitch)
            self._active_rx_t = t

        self._cmd_queue.append(
            (t + self.cfg.comm_delay_s, cmd_yaw, cmd_yaw_vel, cmd_yaw_acc, cmd_pitch, cmd_pitch_vel)
        )

        n_sub = max(1, int(round(dt / self.cfg.substep_dt)))
        sub_dt = dt / n_sub
        for k in range(n_sub):
            t_cur = t + (k + 1) * sub_dt
            while self._cmd_queue and self._cmd_queue[0][0] <= t_cur:
                rx_t, ry, ryv, rya, rp, rpv = self._cmd_queue.popleft()
                self._active_cmd = (ry, ryv, rya, rp, rpv)
                self._active_rx_t = rx_t
            ry, ryv, rya, rp, rpv = self._active_cmd
            # Local 1 kHz 2nd-order extrapolation with 20 ms timeout protection (B2)
            dt_ext = max(0.0, t_cur - self._active_rx_t)
            if dt_ext <= 0.020:
                ry_e = limit_rad(ry + ryv * dt_ext + 0.5 * rya * dt_ext * dt_ext)
                ryv_e = ryv + rya * dt_ext
                rya_e = rya
                rp_e = rp + rpv * dt_ext
            else:
                ry_e, ryv_e, rya_e, rp_e = ry, ryv, 0.0, rp
            self.yaw.step(ry_e, ryv_e, sub_dt, ref_acc_ff=rya_e)
            self.pitch.step(rp_e, rpv, sub_dt, ref_acc_ff=0.0)

        return self.yaw.angle, self.yaw.vel, self.pitch.angle, self.pitch.vel

    def check_dual_gate(
        self,
        t: float,
        fire_armed: bool,
        shot_seq: int,
        target_yaw: float,
        target_vyaw: float,
        target_pitch: float,
        yaw_tol: float,
        pitch_tol: float,
        vyaw_tol: float,
        cooldown_s: float,
    ) -> bool:
        """1 kHz dual-gate + one-shot latch + cooldown check (B2, B3)."""
        if not fire_armed:
            return False
        if (t - self._active_rx_t) > 0.020:
            return False
        if shot_seq == self.last_fired_seq or (t - self.last_fire_t) < cooldown_s:
            return False
        if abs(limit_rad(self.yaw.angle - target_yaw)) >= yaw_tol:
            return False
        if abs(self.pitch.angle - target_pitch) >= pitch_tol:
            return False
        if abs(self.yaw.vel - target_vyaw) >= vyaw_tol:
            return False
        self.last_fired_seq = shot_seq
        self.last_fire_t = t
        return True
