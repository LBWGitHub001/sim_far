"""Ballistic trajectory solver and Planner ported from auto_aim_/tasks/auto_aim/planner/planner.cpp."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from sim_far.math_utils import limit_rad
from sim_far.tracker import h_armor_xyz

PLANNER_DT = 0.01
PLANNER_HORIZON = 21
PLANNER_HALF = 10
SHOOT_OFFSET = 2


class BoundedAccelMpc1D:
    """Exact 1D receding-horizon QP matching TinyMPC in auto_aim_/planner.cpp.

    Solves:
      min_{u in [-u_max, u_max]} sum_{k=0}^{N-1} Q0*(p_k - p_ref_k)^2 + R*u_k^2
      s.t. p_{k+1} = p_k + DT*v_k,  v_{k+1} = v_k + DT*u_k,  (p_0, v_0) = x0
    """

    def __init__(
        self,
        horizon: int = PLANNER_HORIZON,
        dt: float = PLANNER_DT,
        q_pos: float = 9e6,
        r_acc: float = 1.0,
        u_max: float = 50.0,
    ) -> None:
        self.N = horizon
        self.M = horizon - 1
        self.dt = dt
        self.u_max = u_max

        # Linear rollout: p = Sx @ x0 + Su @ u,  v = Vx @ x0 + Vu @ u
        A = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        B = np.array([[0.0], [dt]], dtype=np.float64)
        Sx = np.zeros((self.N, 2), dtype=np.float64)
        Su = np.zeros((self.N, self.M), dtype=np.float64)
        Vx = np.zeros((self.N, 2), dtype=np.float64)
        Vu = np.zeros((self.N, self.M), dtype=np.float64)

        Ak = np.eye(2, dtype=np.float64)
        for k in range(self.N):
            Sx[k] = Ak[0]
            Vx[k] = Ak[1]
            for j in range(k):
                # A^(k-1-j) @ B
                p_pow = k - 1 - j
                Su[k, j] = p_pow * dt * dt
                Vu[k, j] = dt
            Ak = A @ Ak

        self.Sx, self.Su = Sx, Su
        self.Vx, self.Vu = Vx, Vu

        # QP: 0.5 * u^T H u + g^T u, where H = q_pos * Su^T Su + r_acc * I
        self.q_pos = q_pos
        self.H = q_pos * (Su.T @ Su) + r_acc * np.eye(self.M, dtype=np.float64)
        # Precompute ADMM factorization: (H + rho*I)^(-1)
        self.rho = float(np.max(np.diag(self.H))) * 0.1
        self.K_inv = np.linalg.inv(self.H + self.rho * np.eye(self.M, dtype=np.float64))

    def solve(self, p_ref: np.ndarray, v0: float, max_iter: int = 12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve box-constrained QP via ADMM; returns (p_opt, v_opt, u_opt)."""
        x0 = np.array([float(p_ref[0]), float(v0)], dtype=np.float64)
        err0 = self.Sx @ x0 - p_ref
        g = self.q_pos * (self.Su.T @ err0)

        z = np.zeros(self.M, dtype=np.float64)
        y = np.zeros(self.M, dtype=np.float64)
        u = np.zeros(self.M, dtype=np.float64)
        for _ in range(max_iter):
            u = self.K_inv @ (self.rho * (z - y) - g)
            z = np.clip(u + y, -self.u_max, self.u_max)
            y = y + u - z

        p_opt = self.Sx @ x0 + self.Su @ z
        v_opt = self.Vx @ x0 + self.Vu @ z
        return p_opt, v_opt, z


@dataclass
class PlannerConfig:
    """Planner & fire-gating parameters matching revised design_draft.md."""

    bullet_speed: float = 16.0
    base_delay_s: float = 0.02  # comm + vision delay ONLY (t_feed decoupled per B1)
    feeder_delay_s: float = 0.10  # heavy 100ms, infantry 40ms
    feeder_jitter_s: float = 0.005  # heavy 5ms, infantry 10ms
    fire_thresh_linear: float = 0.060
    fire_dist_min: float = 1.0
    fire_thresh_min: float = 0.003
    fire_thresh_max: float = 0.08
    max_yaw_acc: float = 26.0  # physical limit: heavy ~26, infantry ~80 rad/s^2
    max_pitch_acc: float = 100.0
    k_skip_enabled: bool = True
    lock_alpha_rad: float = math.radians(32.0)
    drag_k: float = 0.01875  # ballistics_fallback_k
    g: float = 9.7833

    # Optional uncertainty-aware fire gating (disabled when None)
    max_pred_sigma_m: Optional[float] = None
    max_nis_gate: Optional[float] = None
    max_mu_ca_gate: Optional[float] = None


@dataclass
class PlanResult:
    """Output of Planner.plan() for a single frame."""

    valid: bool
    hit_dt: float = 0.0
    target_dist: float = 0.0
    target_yaw: float = 0.0
    target_vyaw: float = 0.0
    aim_yaw: float = 0.0
    aim_yaw_vel: float = 0.0
    aim_yaw_acc: float = 0.0
    aim_pitch: float = 0.0
    aim_pitch_vel: float = 0.0
    yaw_tol: float = 0.015
    pitch_tol: float = 0.006
    pred_armor_xyz: Optional[np.ndarray] = None
    pred_sigma_plane_m: float = float("nan")
    fire_mpc: bool = False
    fire_armed: bool = False
    shot_seq: int = 0
    k_skip: int = 1
    phase: str = "LOCK"
    fire: bool = False


def solve_ballistic_trajectory(
    bullet_speed: float,
    dist_xy: float,
    z: float,
    drag_k: float = 0.01875,
    g: float = 9.7833,
) -> Tuple[bool, float, float]:
    """Solve (solvable, fly_time, pitch_rad) with linear air drag approximation."""
    if bullet_speed < 5.0 or dist_xy < 0.1 or not (math.isfinite(dist_xy) and math.isfinite(z)):
        return False, 0.0, 0.0

    # Iterative pitch solve with first-order drag
    pitch = math.atan2(z, dist_xy)
    fly_time = dist_xy / bullet_speed
    for _ in range(8):
        cos_p = math.cos(pitch)
        if cos_p < 1e-4:
            return False, 0.0, 0.0
        vx = bullet_speed * cos_p
        # With air drag k: x(t) = (1/k) * ln(1 + k * vx * t) => t = (exp(k*x) - 1) / (k * vx)
        if drag_k > 1e-6:
            fly_time = (math.exp(drag_k * dist_xy) - 1.0) / (drag_k * vx)
        else:
            fly_time = dist_xy / vx
        z_pred = bullet_speed * math.sin(pitch) * fly_time - 0.5 * g * fly_time * fly_time
        err_z = z - z_pred
        if abs(err_z) < 1e-4:
            break
        pitch += math.atan2(err_z, dist_xy)
        if abs(pitch) > 1.2:
            return False, 0.0, 0.0

    if not (math.isfinite(fly_time) and math.isfinite(pitch) and fly_time > 0.0):
        return False, 0.0, 0.0
    return True, fly_time, pitch


def compute_pred_sigma_plane(
    P_6d: np.ndarray,
    dt: float,
    los_xyz: np.ndarray,
) -> float:
    """Propagate [x, vx, y, vy, z, vz] covariance to t + dt and project perpendicular to LOS."""
    # P_pos(dt) = J * P_6d * J^T where J maps [x, vx, y, vy, z, vz] -> [x + vx*dt, y + vy*dt, z + vz*dt]
    J = np.array(
        [
            [1.0, dt, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, dt, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, dt],
        ],
        dtype=np.float64,
    )
    P_pos = J @ P_6d @ J.T
    los_norm = float(np.linalg.norm(los_xyz))
    if los_norm < 1e-6:
        return float(math.sqrt(max(0.0, float(np.trace(P_pos)))))
    u = los_xyz / los_norm
    P_perp = np.eye(3, dtype=np.float64) - np.outer(u, u)
    var_plane = float(np.trace(P_perp @ P_pos @ P_perp))
    return float(math.sqrt(max(0.0, var_plane)))


def compute_k_skip(
    vyaw: float,
    dist: float,
    radius: float,
    max_yaw_acc: float,
    prev_k: int = 1,
    armor_num: int = 4,
    lam_wait: float = 0.8,
    switch_penalty: float = 0.35,
) -> int:
    """Select optimal skip s in {0,1,2,3} (k = s+1) via frequency/jerk cost + switch penalty."""
    w = abs(vyaw)
    if w < 1.5 or dist < 0.5:
        return 1
    f_plate = armor_num * w / (2.0 * math.pi)
    t_plate = 1.0 / max(1e-3, f_plate)
    amp = max(0.01, radius / dist)
    a_avail = max(5.0, max_yaw_acc - 3.0)
    f_max = math.sqrt(a_avail / amp) / (2.0 * math.pi)

    r_u = 1.0 / (a_avail * a_avail)
    r_jerk = r_u / ((2.0 * math.pi * f_max) ** 2)
    prev_s = max(0, min(armor_num - 1, prev_k - 1))

    best_s = prev_s
    best_cost = float("inf")
    for s in range(armor_num):
        k = s + 1
        f_eff = f_plate / k
        omega_f = 2.0 * math.pi * f_eff
        a_need = (omega_f * omega_f) * amp
        a_sat = max(0.0, a_need - a_avail)
        err_cost = 12.0 * (a_sat / a_avail) ** 2
        u_cost = r_u * (min(a_need, a_avail) ** 2)
        jerk_cost = r_jerk * ((omega_f * a_need) ** 2) * 0.35
        wait_cost = lam_wait * s * t_plate * 4.0
        sw_cost = switch_penalty if s != prev_s else 0.0
        tot = err_cost + u_cost + jerk_cost + wait_cost + sw_cost
        if tot < best_cost:
            best_cost = tot
            best_s = s
    return best_s + 1


class AutoAimPlanner:
    """Offline Python port of auto_aim::Planner with k-skip + fixed-Q TinyMPC + decoupled t_feed."""

    def __init__(self, cfg: PlannerConfig) -> None:
        self.cfg = cfg
        self.yaw_mpc = BoundedAccelMpc1D(
            horizon=PLANNER_HORIZON, dt=PLANNER_DT, q_pos=9e6, r_acc=1.0, u_max=cfg.max_yaw_acc
        )
        self.pitch_mpc = BoundedAccelMpc1D(
            horizon=PLANNER_HORIZON, dt=PLANNER_DT, q_pos=9e6, r_acc=1.0, u_max=cfg.max_pitch_acc
        )
        self.locked_plate_id: Optional[int] = None
        self.prev_k: int = 1
        self.w_filt: float = 0.0
        self.shot_seq: int = 0
        self.lock_vyaw_sign: float = 0.0

    def fire_thresh(self, dist: float) -> float:
        raw = self.cfg.fire_thresh_linear / max(dist, self.cfg.fire_dist_min)
        return max(self.cfg.fire_thresh_min, min(self.cfg.fire_thresh_max, raw))

    def _closest_armor_xyz(self, x: np.ndarray, armor_num: int = 4) -> Tuple[np.ndarray, float]:
        best_xyz = h_armor_xyz(x, 0, armor_num)
        min_dist = float(math.hypot(best_xyz[0], best_xyz[1]))
        for i in range(1, armor_num):
            xyz = h_armor_xyz(x, i, armor_num)
            d = float(math.hypot(xyz[0], xyz[1]))
            if d < min_dist:
                min_dist = d
                best_xyz = xyz
        return best_xyz, min_dist

    def solve_hit_dt(
        self,
        state_at_fn: Callable[[float], np.ndarray],
        armor_num: int = 4,
    ) -> Tuple[bool, float, float]:
        """3-iteration fixed-point solve for hit_dt = base_delay_s + fly_time."""
        fly_time = 0.0
        target_dist = 0.0
        for _ in range(3):
            x_pred = state_at_fn(self.cfg.base_delay_s + fly_time)
            xyz, min_dist = self._closest_armor_xyz(x_pred, armor_num)
            target_dist = min_dist
            ok, next_fly, _ = solve_ballistic_trajectory(
                self.cfg.bullet_speed,
                min_dist,
                float(xyz[2]),
                drag_k=self.cfg.drag_k,
                g=self.cfg.g,
            )
            if not ok:
                return False, 0.0, 0.0
            if abs(next_fly - fly_time) < 1e-4:
                fly_time = next_fly
                break
            fly_time = next_fly
        return True, self.cfg.base_delay_s + fly_time, target_dist

    def plan(
        self,
        state_at_fn: Callable[[float], np.ndarray],
        P_6d: np.ndarray,
        nis: float,
        mu_ca: float,
        armor_num: int = 4,
    ) -> PlanResult:
        """Compute ballistic aim point at hit_dt and evaluate fire gate."""
        ok, hit_dt, target_dist = self.solve_hit_dt(state_at_fn, armor_num=armor_num)
        if not ok:
            return PlanResult(valid=False)

        x_hit = state_at_fn(hit_dt)
        vyaw_est = float(x_hit[7]) if x_hit.shape[0] > 7 else 0.0
        r_est = float(x_hit[8]) if x_hit.shape[0] > 8 else 0.2
        # Layer 3 anti-chatter: EMA low-pass filter on |vyaw|
        self.w_filt = 0.95 * self.w_filt + 0.05 * abs(vyaw_est)

        # Select committed armor plate (SLEW / LOCK 2-state machine, B3)
        def _armor_facing_alpha(x_s: np.ndarray, aid: int) -> Tuple[np.ndarray, float, float]:
            axyz = h_armor_xyz(x_s, aid, armor_num)
            d_xy = float(math.hypot(axyz[0], axyz[1]))
            ang = limit_rad(float(x_s[6]) + aid * 2.0 * math.pi / armor_num)
            los = math.atan2(float(axyz[1]), float(axyz[0]))
            alpha = limit_rad(ang - los)
            return axyz, d_xy, alpha

        # Layer 2 anti-chatter: only update k_skip at cycle boundaries (not mid-lock)
        if not self.cfg.k_skip_enabled:
            k_skip = 1
            self.prev_k = 1
        elif self.locked_plate_id is None:
            k_skip = compute_k_skip(self.w_filt, target_dist, r_est, self.cfg.max_yaw_acc, self.prev_k, armor_num)
            self.prev_k = k_skip
        else:
            k_skip = self.prev_k

        if k_skip > 1:
            # Check reversal fallback
            if self.locked_plate_id is not None and self.lock_vyaw_sign * vyaw_est < -1.0:
                self.locked_plate_id = None

            if self.locked_plate_id is None:
                best_id = min(range(armor_num), key=lambda i: _armor_facing_alpha(x_hit, i)[1])
                self.locked_plate_id = best_id
                self.lock_vyaw_sign = 1.0 if vyaw_est >= 0 else -1.0
                self.shot_seq += 1
            else:
                _, _, cur_alpha = _armor_facing_alpha(x_hit, self.locked_plate_id)
                # Once locked plate rotates past exit edge, re-evaluate k_skip and commit to next plate
                if (vyaw_est > 0 and cur_alpha > self.cfg.lock_alpha_rad) or (
                    vyaw_est < 0 and cur_alpha < -self.cfg.lock_alpha_rad
                ):
                    k_skip = compute_k_skip(self.w_filt, target_dist, r_est, self.cfg.max_yaw_acc, self.prev_k, armor_num)
                    self.prev_k = k_skip
                    step = -k_skip if vyaw_est > 0 else k_skip
                    self.locked_plate_id = (self.locked_plate_id + step) % armor_num
                    self.shot_seq += 1

            armor_xyz, min_dist, alpha_hit = _armor_facing_alpha(x_hit, self.locked_plate_id)
            phase = "LOCK" if abs(alpha_hit) <= self.cfg.lock_alpha_rad else "SLEW"
        else:
            self.locked_plate_id = None
            armor_xyz, min_dist = self._closest_armor_xyz(x_hit, armor_num)
            best_id = min(range(armor_num), key=lambda i: _armor_facing_alpha(x_hit, i)[1])
            _, _, alpha_hit = _armor_facing_alpha(x_hit, best_id)
            phase = "LOCK"

        ok_traj, _, pitch = solve_ballistic_trajectory(
            self.cfg.bullet_speed,
            min_dist,
            float(armor_xyz[2]),
            drag_k=self.cfg.drag_k,
            g=self.cfg.g,
        )
        if not ok_traj:
            return PlanResult(valid=False)

        aim_yaw = math.atan2(float(armor_xyz[1]), float(armor_xyz[0]))
        sigma_plane = compute_pred_sigma_plane(P_6d, hit_dt, armor_xyz)

        # Build symmetric 21-step reference trajectory centered at hit_dt
        yaw_ref = np.zeros(PLANNER_HORIZON, dtype=np.float64)
        pitch_ref = np.zeros(PLANNER_HORIZON, dtype=np.float64)
        traj_ok = True
        for i in range(PLANNER_HORIZON):
            ti = max(0.0, hit_dt + (i - PLANNER_HALF) * PLANNER_DT)
            xi = state_at_fn(ti)
            if self.locked_plate_id is not None:
                ai, di, _ = _armor_facing_alpha(xi, self.locked_plate_id)
            else:
                ai, di = self._closest_armor_xyz(xi, armor_num)
            oki, _, pi = solve_ballistic_trajectory(
                self.cfg.bullet_speed, di, float(ai[2]), self.cfg.drag_k, self.cfg.g
            )
            if not oki:
                traj_ok = False
                break
            yaw_ref[i] = limit_rad(math.atan2(float(ai[1]), float(ai[0])) - aim_yaw)
            pitch_ref[i] = pi

        if traj_ok:
            dy_steps = np.array([limit_rad(yaw_ref[k + 1] - yaw_ref[k]) / PLANNER_DT for k in range(PLANNER_HORIZON - 1)])
            dp_steps = np.diff(pitch_ref) / PLANNER_DT
            v0_y = float(np.median(dy_steps))
            v0_p = float(np.median(dp_steps))
            py_opt, vy_opt, uy_opt = self.yaw_mpc.solve(yaw_ref, v0_y)
            pp_opt, vp_opt, _ = self.pitch_mpc.solve(pitch_ref, v0_p)

            mpc_yaw = limit_rad(float(py_opt[PLANNER_HALF]) + aim_yaw)
            yaw_vel = float(vy_opt[PLANNER_HALF])
            yaw_acc = float(uy_opt[min(PLANNER_HALF, len(uy_opt) - 1)])
            mpc_pitch = float(pp_opt[PLANNER_HALF])
            pitch_vel = float(vp_opt[PLANNER_HALF])
            target_vyaw = float(dy_steps[PLANNER_HALF])

            idx_fire = PLANNER_HALF + SHOOT_OFFSET
            err_fire = math.hypot(
                float(yaw_ref[idx_fire] - py_opt[idx_fire]),
                float(pitch_ref[idx_fire] - pp_opt[idx_fire]),
            )
            fire_mpc = err_fire < self.fire_thresh(target_dist)
        else:
            mpc_yaw = aim_yaw
            yaw_vel = 0.0
            yaw_acc = 0.0
            mpc_pitch = pitch
            pitch_vel = 0.0
            target_vyaw = 0.0
            fire_mpc = True

        # Projection-corrected tolerances (M2)
        cos_a = max(0.3, math.cos(alpha_hit))
        yaw_tol = max(0.003, (0.0675 * cos_a - 0.005) / max(0.5, target_dist))
        pitch_tol = max(0.002, (0.0275 - 0.003) / max(0.5, target_dist))

        fire_armed = (phase == "LOCK") and fire_mpc
        if self.cfg.max_pred_sigma_m is not None and sigma_plane > self.cfg.max_pred_sigma_m:
            fire_armed = False
        if self.cfg.max_nis_gate is not None and (not math.isfinite(nis) or nis > self.cfg.max_nis_gate):
            fire_armed = False
        if self.cfg.max_mu_ca_gate is not None and mu_ca > self.cfg.max_mu_ca_gate:
            fire_armed = False

        return PlanResult(
            valid=True,
            hit_dt=hit_dt,
            target_dist=target_dist,
            target_yaw=aim_yaw,
            target_vyaw=target_vyaw,
            aim_yaw=mpc_yaw,
            aim_yaw_vel=yaw_vel,
            aim_yaw_acc=yaw_acc,
            aim_pitch=mpc_pitch,
            aim_pitch_vel=pitch_vel,
            yaw_tol=yaw_tol,
            pitch_tol=pitch_tol,
            pred_armor_xyz=armor_xyz,
            pred_sigma_plane_m=sigma_plane,
            fire_mpc=fire_mpc,
            fire_armed=fire_armed,
            shot_seq=self.shot_seq,
            k_skip=k_skip,
            phase=phase,
            fire=fire_armed,
        )
