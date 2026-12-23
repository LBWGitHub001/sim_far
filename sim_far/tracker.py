"""Target state estimator and tracker state machine.

Ported from /Users/lbw/Project/RM2027/auto_aim_/tasks/auto_aim/target.cpp and tracker.cpp.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from sim_far.config import EkfConfig
from sim_far.ekf import (
    CV_DIM,
    S_H1,
    S_R0,
    S_R1,
    S_R2,
    S_R3,
    S_VX,
    S_VY,
    S_VZ,
    S_W,
    S_X,
    S_Y,
    S_YAW,
    S_Z,
    CvCaImm,
    ExtendedKalmanFilter,
)
from sim_far.math_utils import limit_rad, xyz2ypd, xyz2ypd_jacobian
from sim_far.types import ArmorObservation, EstimatorFrame, GroundTruthFrame, ObservationFrame

RADIUS_CLAMP_MIN = 0.12
RADIUS_CLAMP_MAX = 0.45
HEIGHT_CLAMP_ABS = 0.25


def h_armor_xyz(x: np.ndarray, armor_id: int, armor_num: int = 4) -> np.ndarray:
    """Compute armor center xyz from 15D/18D target state."""
    angle = limit_rad(float(x[S_YAW]) + armor_id * 2.0 * math.pi / armor_num)
    r = float(x[S_R0 + armor_id])
    ax = float(x[S_X]) - r * math.cos(angle)
    ay = float(x[S_Y]) - r * math.sin(angle)
    az = float(x[S_Z]) + (0.0 if armor_id == 0 else float(x[S_H1 + armor_id - 1]))
    return np.array([ax, ay, az], dtype=np.float64)


def h_jacobian(x: np.ndarray, armor_id: int, armor_num: int = 4) -> np.ndarray:
    """Analytic measurement Jacobian H = d(ypda)/dx matching Target::h_jacobian."""
    angle = limit_rad(float(x[S_YAW]) + armor_id * 2.0 * math.pi / armor_num)
    r = float(x[S_R0 + armor_id])
    dx_da = r * math.sin(angle)
    dy_da = -r * math.cos(angle)
    dx_dr = -math.cos(angle)
    dy_dr = -math.sin(angle)

    H_xyza = np.zeros((4, x.shape[0]), dtype=np.float64)
    H_xyza[0, S_X] = 1.0
    H_xyza[0, S_YAW] = dx_da
    H_xyza[0, S_R0 + armor_id] = dx_dr
    H_xyza[1, S_Y] = 1.0
    H_xyza[1, S_YAW] = dy_da
    H_xyza[1, S_R0 + armor_id] = dy_dr
    H_xyza[2, S_Z] = 1.0
    if armor_id != 0:
        H_xyza[2, S_H1 + armor_id - 1] = 1.0
    H_xyza[3, S_YAW] = 1.0

    armor_xyz = h_armor_xyz(x, armor_id, armor_num)
    H_ypd = xyz2ypd_jacobian(armor_xyz)
    H_ypda = np.zeros((4, 4), dtype=np.float64)
    H_ypda[:3, :3] = H_ypd
    H_ypda[3, 3] = 1.0
    return H_ypda @ H_xyza


def most_facing_armor_xyz(x: np.ndarray, armor_num: int = 4) -> np.ndarray:
    """Select the predicted armor center most directly facing the stationary camera at origin."""
    best_xyz = h_armor_xyz(x, 0, armor_num)
    best_angle = float("inf")
    for i in range(armor_num):
        xyz = h_armor_xyz(x, i, armor_num)
        angle = limit_rad(float(x[S_YAW]) + i * 2.0 * math.pi / armor_num)
        los_yaw = math.atan2(float(xyz[1]), float(xyz[0]))
        err = abs(limit_rad(angle - los_yaw))
        if err < best_angle:
            best_angle = err
            best_xyz = xyz
    return best_xyz


class TargetEstimator:
    """Single-target EKF / CV-CA IMM state estimator matching auto_aim::Target."""

    def __init__(self, first_armor: ArmorObservation, cfg: EkfConfig) -> None:
        self.cfg = cfg
        self.armor_num = cfg.armor_num
        self.update_count = 0
        self.last_id = 0

        r = cfg.radius
        xyz = first_armor.xyz_in_world
        yaw = float(first_armor.ypr_in_world[0])
        cx = float(xyz[0]) + r * math.cos(yaw)
        cy = float(xyz[1]) + r * math.sin(yaw)
        cz = float(xyz[2])

        x0 = np.array(
            [cx, 0.0, cy, 0.0, cz, 0.0, yaw, 0.0, r, r, r, r, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        p0_15 = np.array(cfg.p0_15, dtype=np.float64)

        self.imm_enabled = cfg.imm_enabled
        if self.imm_enabled:
            self.imm: Optional[CvCaImm] = CvCaImm(
                x0_15=x0,
                p0_15=p0_15,
                p0_accel=cfg.imm_p0_accel,
                pi_cv=cfg.imm_pi_cv,
                pi_ca=cfg.imm_pi_ca,
                mu_cv=cfg.imm_mu_cv,
                ca_tau=cfg.imm_ca_tau,
                huber_k=cfg.imm_huber_k,
                accel_retention=cfg.imm_accel_retention,
                ca_tau_pred=cfg.imm_ca_tau_pred,
            )
            self.ekf = ExtendedKalmanFilter(x0, np.diag(p0_15))
            self._sync_from_imm()
        else:
            self.imm = None
            self.ekf = ExtendedKalmanFilter(x0, np.diag(p0_15))

    def _sync_from_imm(self) -> None:
        if self.imm is None:
            return
        self.ekf.x = self.imm.x_fused.copy()
        self.ekf.P = self.imm.P_fused.copy()
        dom = self.imm.dominant()
        self.ekf.last_nis = dom.last_nis
        self.ekf.recent_nis_failures = dom.recent_nis_failures

    def _clamp_geometry(self, x: np.ndarray) -> None:
        for i in range(self.armor_num):
            x[S_R0 + i] = float(np.clip(x[S_R0 + i], RADIUS_CLAMP_MIN, RADIUS_CLAMP_MAX))
        for k in range(3):
            x[S_H1 + k] = float(np.clip(x[S_H1 + k], -HEIGHT_CLAMP_ABS, HEIGHT_CLAMP_ABS))

    def predict(self, dt: float) -> None:
        if self.imm_enabled and self.imm is not None:
            q_xyz = self.cfg.imm_q_xyz if self.cfg.imm_q_xyz > 0.0 else self.cfg.q_xyz_acc_var
            self.imm.predict(
                dt,
                q_xyz=q_xyz,
                q_yaw_cv=self.cfg.q_yaw_acc_var,
                q_jerk=self.cfg.imm_q_jerk,
                q_yaw_ca=self.cfg.imm_q_yaw_ca,
            )
            self._sync_from_imm()
            return

        F = np.eye(CV_DIM, dtype=np.float64)
        F[S_X, S_VX] = dt
        F[S_Y, S_VY] = dt
        F[S_Z, S_VZ] = dt
        F[S_YAW, S_W] = dt

        v1 = self.cfg.q_xyz_acc_var
        v2 = self.cfg.q_yaw_acc_var
        a = (dt**4) / 4.0
        b = (dt**3) / 2.0
        c = dt**2
        Q = np.zeros((CV_DIM, CV_DIM), dtype=np.float64)
        for k in (S_X, S_Y, S_Z):
            Q[k, k] = a * v1
            Q[k, k + 1] = Q[k + 1, k] = b * v1
            Q[k + 1, k + 1] = c * v1
        Q[S_YAW, S_YAW] = a * v2
        Q[S_YAW, S_W] = Q[S_W, S_YAW] = b * v2
        Q[S_W, S_W] = c * v2
        self.ekf.predict(F, Q)

    def _match_armor_id(self, armor: ArmorObservation) -> int:
        """Match observed armor to predicted armor slot [0..3] matching Target::update."""
        cands: List[Tuple[float, int, np.ndarray, float]] = []
        for i in range(self.armor_num):
            xyz = h_armor_xyz(self.ekf.x, i, self.armor_num)
            angle = limit_rad(float(self.ekf.x[S_YAW]) + i * 2.0 * math.pi / self.armor_num)
            ypd = xyz2ypd(xyz)
            cands.append((float(ypd[2]), i, ypd, angle))

        cands.sort(key=lambda item: item[0])
        center_azim = math.atan2(float(self.ekf.x[S_Y]), float(self.ekf.x[S_X]))

        best_id = cands[0][1]
        min_cost = float("inf")
        found_front = False
        for idx in range(min(3, len(cands))):
            _, armor_id, ypd, angle = cands[idx]
            facing_err = abs(limit_rad(angle - center_azim))
            if idx >= 2 and facing_err > 1.75:
                continue
            delta_bearing = math.hypot(
                limit_rad(float(armor.ypd_in_world[0] - ypd[0])),
                limit_rad(float(armor.ypd_in_world[1] - ypd[1])),
            )
            angle_error = float(ypd[2]) * delta_bearing / 0.08
            yaw_err = abs(limit_rad(float(armor.ypr_in_world[0]) - angle))
            cost = angle_error + 0.5 * yaw_err
            if not found_front or cost < min_cost:
                best_id = armor_id
                min_cost = cost
                found_front = True
        return best_id

    def update(self, armor: ArmorObservation) -> int:
        armor_id = self._match_armor_id(armor)
        self.last_id = armor_id
        self.update_count += 1

        # Adaptive observation covariance R matching Target::update_ypda
        center_yaw = math.atan2(float(armor.xyz_in_world[1]), float(armor.xyz_in_world[0]))
        delta_angle = limit_rad(float(armor.ypr_in_world[0]) - center_yaw)
        dist = max(0.2, float(armor.ypd_in_world[2]))
        cos_a = max(0.25, math.cos(abs(delta_angle)))
        oblique_dist = min(25.0, max(1.0, 1.0 / (cos_a**4)))
        oblique_ang = min(6.0, max(1.0, 1.0 / (cos_a**2)))
        dist_scale = max(1.0, (dist / 1.5) ** 2)

        r_avg = float(
            np.clip(
                0.25 * (self.ekf.x[S_R0] + self.ekf.x[S_R1] + self.ekf.x[S_R2] + self.ekf.x[S_R3]),
                RADIUS_CLAMP_MIN,
                RADIUS_CLAMP_MAX,
            )
        )
        target_spin_rate = abs(float(self.ekf.x[S_W])) * r_avg / dist
        blur_rate = self.cfg.blur_dist_yaw_ratio * target_spin_rate
        blur_d = self.cfg.blur_dist_k * dist * dist * self.cfg.blur_exposure_s * blur_rate
        r_dist = self.cfg.r_dist_base * dist_scale * oblique_dist + blur_d * blur_d
        r_yaw = self.cfg.r_yaw
        r_pitch = self.cfg.r_pitch
        rel_blur = blur_d / dist
        r_angle = (self.cfg.r_angle_base + math.log(dist + 1.0) / 200.0) * oblique_ang + min(
            4.0, 2.0 * rel_blur * rel_blur
        )
        R = np.diag([r_yaw, r_pitch, r_dist, r_angle])

        z = np.array(
            [
                float(armor.ypd_in_world[0]),
                float(armor.ypd_in_world[1]),
                float(armor.ypd_in_world[2]),
                float(armor.ypr_in_world[0]),
            ],
            dtype=np.float64,
        )

        def h_of(xv: np.ndarray) -> np.ndarray:
            xyz_a = h_armor_xyz(xv, armor_id, self.armor_num)
            ypd_a = xyz2ypd(xyz_a)
            ang = limit_rad(float(xv[S_YAW]) + armor_id * 2.0 * math.pi / self.armor_num)
            return np.array([ypd_a[0], ypd_a[1], ypd_a[2], ang], dtype=np.float64)

        def z_sub(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            c = a - b
            c[0] = limit_rad(float(c[0]))
            c[1] = limit_rad(float(c[1]))
            c[3] = limit_rad(float(c[3]))
            return c

        if self.imm_enabled and self.imm is not None:
            R_lik = np.diag([1e-4, 1e-4, 4e-4, 1e-4]) if self.cfg.imm_use_lik_r else None
            self.imm.update(
                z,
                R,
                H_of=lambda xv: h_jacobian(xv, armor_id, self.armor_num),
                h_of=h_of,
                z_sub=z_sub,
                clamp_fn=self._clamp_geometry,
                R_lik=R_lik,
            )
            self._sync_from_imm()
        else:
            H = h_jacobian(self.ekf.x, armor_id, self.armor_num)
            self.ekf.update(z, H, R, h_of, z_sub)
            self._clamp_geometry(self.ekf.x)

        return armor_id

    def diverged(self) -> bool:
        for i in range(self.armor_num):
            r = float(self.ekf.x[S_R0 + i])
            if not math.isfinite(r) or r <= 0.05 or r >= 0.5:
                return True
        return False

    def converged(self) -> bool:
        return self.update_count > 3 and not self.diverged()

    def state_at(self, dt: float) -> np.ndarray:
        if self.imm_enabled and self.imm is not None:
            return self.imm.state_at(dt)
        return CvCaImm.extrapolate(self.ekf.x, dt, use_ca=False)


class TrackerRunner:
    """Runs TargetEstimator over an entire ObservationFrame sequence."""

    def __init__(self, cfg: EkfConfig, dt_pred: float = 5.0 / 16.0) -> None:
        self.cfg = cfg
        self.dt_pred = dt_pred
        self.min_detect_count = 3
        self.max_temp_lost_count = 15

    def run(
        self,
        gt_frames: List[GroundTruthFrame],
        obs_frames: List[ObservationFrame],
    ) -> List[EstimatorFrame]:
        state = "lost"
        detect_count = 0
        temp_lost_count = 0
        target: Optional[TargetEstimator] = None
        last_t: Optional[float] = None
        results: List[EstimatorFrame] = []

        for gt, obs in zip(gt_frames, obs_frames):
            dt = 0.01 if last_t is None else max(1e-4, obs.t - last_t)
            last_t = obs.t

            valid_armors = [a for a in obs.armors if a.valid]
            found = False
            matched_id = -1

            if state == "lost":
                if valid_armors:
                    target = TargetEstimator(valid_armors[0], self.cfg)
                    found = True
                    matched_id = 0
            else:
                assert target is not None
                target.predict(dt)
                if valid_armors:
                    for a in valid_armors:
                        matched_id = target.update(a)
                    found = True

            # State machine matching Tracker::state_machine
            if state == "lost":
                if found:
                    state = "detecting"
                    detect_count = 1
            elif state == "detecting":
                if found:
                    detect_count += 1
                    if detect_count >= self.min_detect_count:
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
                    if temp_lost_count > self.max_temp_lost_count:
                        state = "lost"
                        temp_lost_count = 0
                        target = None

            # Divergence / NIS check
            if state != "lost" and target is not None:
                nis_fails = sum(target.ekf.recent_nis_failures)
                if target.diverged() or (
                    len(target.ekf.recent_nis_failures) >= target.ekf.window_size
                    and nis_fails >= 0.4 * target.ekf.window_size
                ):
                    state = "lost"
                    target = None

            if target is not None and state != "lost":
                x = target.ekf.x.copy()
                P = target.ekf.P
                P_6d = P[:6, :6].copy()
                gt_6d = np.array(
                    [
                        gt.center_xyz[0], gt.center_vel[0],
                        gt.center_xyz[1], gt.center_vel[1],
                        gt.center_xyz[2], gt.center_vel[2],
                    ],
                    dtype=np.float64,
                )
                err_6d = x[:6] - gt_6d
                try:
                    nees_6d = float(err_6d.T @ np.linalg.inv(P_6d + 1e-12 * np.eye(6)) @ err_6d)
                except np.linalg.LinAlgError:
                    nees_6d = float("nan")

                x_pred = target.state_at(self.dt_pred)
                pred_armor = most_facing_armor_xyz(x_pred, self.cfg.armor_num)
                pred_center = np.array([x_pred[S_X], x_pred[S_Y], x_pred[S_Z]], dtype=np.float64)
                mu_cv = float(target.imm.mu[0]) if target.imm is not None else 1.0
                mu_ca = float(target.imm.mu[1]) if target.imm is not None else 0.0

                results.append(
                    EstimatorFrame(
                        frame_idx=obs.frame_idx,
                        t=obs.t,
                        tracker_state=state,
                        converged=target.converged(),
                        state_x=x,
                        cov_P_diag=np.diag(P).copy(),
                        cov_P_6d=P_6d,
                        nis=float(target.ekf.last_nis),
                        nees_6d=nees_6d,
                        mu_cv=mu_cv,
                        mu_ca=mu_ca,
                        pred_armor_xyz=pred_armor,
                        pred_center_xyz=pred_center,
                        matched_id=matched_id,
                    )
                )
            else:
                results.append(
                    EstimatorFrame(
                        frame_idx=obs.frame_idx,
                        t=obs.t,
                        tracker_state="lost",
                        converged=False,
                        state_x=np.zeros(CV_DIM, dtype=np.float64),
                        cov_P_diag=np.zeros(CV_DIM, dtype=np.float64),
                        cov_P_6d=np.eye(6, dtype=np.float64),
                        nis=float("nan"),
                        nees_6d=float("nan"),
                        mu_cv=1.0,
                        mu_ca=0.0,
                        pred_armor_xyz=None,
                        pred_center_xyz=None,
                        matched_id=-1,
                    )
                )

        return results
