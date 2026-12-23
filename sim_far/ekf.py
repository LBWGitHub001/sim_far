"""Extended Kalman Filter (15D CV) and 15+18D CV-CA IMM core engines.

Ported from /Users/lbw/Project/RM2027/auto_aim_/tools/extended_kalman_filter and CvCaImm.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Callable, Deque, Optional, Tuple

import numpy as np

from sim_far.math_utils import limit_rad

# State indices matching target.cpp
S_X, S_VX = 0, 1
S_Y, S_VY = 2, 3
S_Z, S_VZ = 4, 5
S_YAW, S_W = 6, 7
S_R0, S_R1, S_R2, S_R3 = 8, 9, 10, 11
S_H1, S_H2, S_H3 = 12, 13, 14
S_AX, S_AY, S_AZ = 15, 16, 17

CV_DIM = 15
CA_DIM = 18

# 95% chi-squared threshold for 4-DoF innovation (ypda)
NIS_THRESH_4D = 9.488


def _wrap_yaw_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    c = a + b
    c[S_YAW] = limit_rad(float(c[S_YAW]))
    return c


class ExtendedKalmanFilter:
    """Standard EKF with Joseph-form covariance update and NIS tracking."""

    def __init__(
        self,
        x0: np.ndarray,
        P0: np.ndarray,
        x_add: Callable[[np.ndarray, np.ndarray], np.ndarray] = _wrap_yaw_add,
        window_size: int = 100,
    ) -> None:
        self.x = x0.astype(np.float64).copy()
        self.P = P0.astype(np.float64).copy()
        self.x_add = x_add
        self.window_size = window_size
        self.recent_nis_failures: Deque[int] = deque(maxlen=window_size)
        self.last_nis: float = 0.0
        self.last_log_likelihood: float = 0.0

    def predict(
        self,
        F: np.ndarray,
        Q: np.ndarray,
        f: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        if f is not None:
            self.x = f(self.x)
        else:
            self.x = F @ self.x
            self.x[S_YAW] = limit_rad(float(self.x[S_YAW]))
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    def update(
        self,
        z: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
        h: Callable[[np.ndarray], np.ndarray],
        z_sub: Callable[[np.ndarray, np.ndarray], np.ndarray],
        huber_k: float = 0.0,
        R_lik: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """Perform EKF update with optional Huber inflation; returns (nis, log_likelihood)."""
        y = z_sub(z, h(self.x))
        S = H @ self.P @ H.T + R
        S = 0.5 * (S + S.T) + 1e-12 * np.eye(S.shape[0])

        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(S)

        nis = float(y.T @ S_inv @ y)
        self.last_nis = nis
        self.recent_nis_failures.append(1 if nis > NIS_THRESH_4D else 0)

        # Optional Huber scaling of R when innovation exceeds threshold
        R_eff = R
        if huber_k > 0.0 and nis > huber_k * huber_k:
            scale = math.sqrt(nis) / huber_k
            R_eff = R * scale
            S_eff = 0.5 * (H @ self.P @ H.T + R_eff + (H @ self.P @ H.T + R_eff).T) + 1e-12 * np.eye(S.shape[0])
            S_inv_eff = np.linalg.inv(S_eff)
        else:
            S_inv_eff = S_inv

        # Likelihood for IMM mode probability update
        S_lik = S if R_lik is None else (H @ self.P @ H.T + R_lik)
        sign, logdet = np.linalg.slogdet(S_lik)
        if sign <= 0:
            logdet = 0.0
        nis_lik = float(y.T @ np.linalg.pinv(S_lik) @ y)
        log_lik = -0.5 * (z.shape[0] * math.log(2.0 * math.pi) + logdet + nis_lik)
        self.last_log_likelihood = log_lik

        K = self.P @ H.T @ S_inv_eff
        self.x = self.x_add(self.x, K @ y)

        I_KH = np.eye(self.x.shape[0]) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_eff @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return nis, log_lik


class CvCaImm:
    """15-dim CV + 18-dim CA Interacting Multiple Model filter."""

    def __init__(
        self,
        x0_15: np.ndarray,
        p0_15: np.ndarray,
        p0_accel: float = 25.0,
        pi_cv: float = 0.96,
        pi_ca: float = 0.90,
        mu_cv: float = 0.85,
        ca_tau: float = 0.5,
        huber_k: float = 3.0,
        accel_retention: float = 0.5,
        ca_tau_pred: float = 0.5,
    ) -> None:
        self.pi_cv = pi_cv
        self.pi_ca = pi_ca
        self.ca_tau = max(ca_tau, 1e-3)
        self.ca_tau_pred = max(ca_tau_pred, 1e-3)
        self.huber_k = huber_k
        self.accel_retention = accel_retention

        # Markov transition matrix P_tr[i, j] = P(mode_k = j | mode_{k-1} = i)
        self.P_tr = np.array(
            [
                [pi_cv, 1.0 - pi_cv],
                [1.0 - pi_ca, pi_ca],
            ],
            dtype=np.float64,
        )
        self.mu = np.array([mu_cv, 1.0 - mu_cv], dtype=np.float64)

        x_cv = x0_15.astype(np.float64).copy()
        P_cv = np.diag(p0_15.astype(np.float64))

        x_ca = np.zeros(CA_DIM, dtype=np.float64)
        x_ca[:CV_DIM] = x_cv
        p0_ca = np.concatenate([p0_15.astype(np.float64), np.full(3, p0_accel, dtype=np.float64)])
        P_ca = np.diag(p0_ca)

        self.ekf_cv = ExtendedKalmanFilter(x_cv, P_cv)
        self.ekf_ca = ExtendedKalmanFilter(x_ca, P_ca)

        self.x_fused = x_ca.copy()
        self.P_fused = P_ca.copy()
        self._fuse()

    @staticmethod
    def extrapolate(x: np.ndarray, dt: float, use_ca: bool = False, ca_tau: float = 0.5) -> np.ndarray:
        """Extrapolate 15D CV or 18D CA state forward by dt seconds."""
        out = x.copy()
        out[S_YAW] = limit_rad(float(out[S_YAW] + out[S_W] * dt))
        if use_ca and out.shape[0] >= CA_DIM:
            # Exponentially decaying acceleration (Singer-like CA)
            tau = max(ca_tau, 1e-3)
            e = math.exp(-dt / tau)
            c_v = tau * (1.0 - e)
            c_p = tau * (dt - c_v)
            for p_idx, v_idx, a_idx in ((S_X, S_VX, S_AX), (S_Y, S_VY, S_AY), (S_Z, S_VZ, S_AZ)):
                a = float(out[a_idx])
                out[p_idx] += out[v_idx] * dt + c_p * a
                out[v_idx] += c_v * a
                out[a_idx] = e * a
        else:
            out[S_X] += out[S_VX] * dt
            out[S_Y] += out[S_VY] * dt
            out[S_Z] += out[S_VZ] * dt
        return out

    def _mix(self) -> None:
        """IMM interaction / mixing step between CV (15D) and CA (18D)."""
        c_bar = self.mu @ self.P_tr  # (2,)
        c_bar = np.maximum(c_bar, 1e-12)
        mu_cond = (self.mu[:, None] * self.P_tr) / c_bar[None, :]  # [i, j] = P(i | j)

        x_cv_ext = np.zeros(CA_DIM, dtype=np.float64)
        x_cv_ext[:CV_DIM] = self.ekf_cv.x
        P_cv_ext = np.zeros((CA_DIM, CA_DIM), dtype=np.float64)
        P_cv_ext[:CV_DIM, :CV_DIM] = self.ekf_cv.P
        P_cv_ext[CV_DIM:, CV_DIM:] = np.eye(3) * 1.0

        xs = [x_cv_ext, self.ekf_ca.x]
        Ps = [P_cv_ext, self.ekf_ca.P]

        mixed_x = []
        mixed_P = []
        for j in range(2):
            w0, w1 = float(mu_cond[0, j]), float(mu_cond[1, j])
            # Circular mean for yaw
            yaw0, yaw1 = float(xs[0][S_YAW]), float(xs[1][S_YAW])
            dyaw = limit_rad(yaw1 - yaw0)
            xm = w0 * xs[0] + w1 * xs[1]
            xm[S_YAW] = limit_rad(yaw0 + w1 * dyaw)
            if j == 1:
                xm[CV_DIM:] = self.accel_retention * xm[CV_DIM:]

            Pm = np.zeros((CA_DIM, CA_DIM), dtype=np.float64)
            for i, wi in enumerate((w0, w1)):
                d = xs[i] - xm
                d[S_YAW] = limit_rad(float(d[S_YAW]))
                Pm += wi * (Ps[i] + np.outer(d, d))
            Pm = 0.5 * (Pm + Pm.T)
            mixed_x.append(xm)
            mixed_P.append(Pm)

        self.ekf_cv.x = mixed_x[0][:CV_DIM].copy()
        self.ekf_cv.P = mixed_P[0][:CV_DIM, :CV_DIM].copy()
        self.ekf_ca.x = mixed_x[1].copy()
        self.ekf_ca.P = mixed_P[1].copy()
        self.mu = c_bar / np.sum(c_bar)

    def predict(
        self,
        dt: float,
        q_xyz: float,
        q_yaw_cv: float,
        q_jerk: float,
        q_yaw_ca: float,
    ) -> None:
        self._mix()

        # 1. CV predict (15D)
        F_cv = np.eye(CV_DIM, dtype=np.float64)
        F_cv[S_X, S_VX] = dt
        F_cv[S_Y, S_VY] = dt
        F_cv[S_Z, S_VZ] = dt
        F_cv[S_YAW, S_W] = dt

        a = (dt**4) / 4.0
        b = (dt**3) / 2.0
        c = dt**2
        Q_cv = np.zeros((CV_DIM, CV_DIM), dtype=np.float64)
        for k in (S_X, S_Y, S_Z):
            Q_cv[k, k] = a * q_xyz
            Q_cv[k, k + 1] = Q_cv[k + 1, k] = b * q_xyz
            Q_cv[k + 1, k + 1] = c * q_xyz
        Q_cv[S_YAW, S_YAW] = a * q_yaw_cv
        Q_cv[S_YAW, S_W] = Q_cv[S_W, S_YAW] = b * q_yaw_cv
        Q_cv[S_W, S_W] = c * q_yaw_cv
        self.ekf_cv.predict(F_cv, Q_cv)

        # 2. CA predict (18D, exponentially decaying acceleration)
        tau = self.ca_tau
        e = math.exp(-dt / tau)
        c_v = tau * (1.0 - e)
        c_p = tau * (dt - c_v)
        F_ca = np.eye(CA_DIM, dtype=np.float64)
        F_ca[S_YAW, S_W] = dt
        for p_idx, v_idx, a_idx in ((S_X, S_VX, S_AX), (S_Y, S_VY, S_AY), (S_Z, S_VZ, S_AZ)):
            F_ca[p_idx, v_idx] = dt
            F_ca[p_idx, a_idx] = c_p
            F_ca[v_idx, a_idx] = c_v
            F_ca[a_idx, a_idx] = e

        Q_ca = np.zeros((CA_DIM, CA_DIM), dtype=np.float64)
        q_a = q_jerk * dt
        for p_idx, v_idx, a_idx in ((S_X, S_VX, S_AX), (S_Y, S_VY, S_AY), (S_Z, S_VZ, S_AZ)):
            g_vec = np.array([0.5 * dt * dt, dt, 1.0], dtype=np.float64)
            blk = q_a * np.outer(g_vec, g_vec)
            idxs = [p_idx, v_idx, a_idx]
            for r_i, ri in enumerate(idxs):
                for c_i, ci in enumerate(idxs):
                    Q_ca[ri, ci] = blk[r_i, c_i]
        Q_ca[S_YAW, S_YAW] = a * q_yaw_ca
        Q_ca[S_YAW, S_W] = Q_ca[S_W, S_YAW] = b * q_yaw_ca
        Q_ca[S_W, S_W] = c * q_yaw_ca
        self.ekf_ca.predict(F_ca, Q_ca)

        self._fuse()

    def update(
        self,
        z: np.ndarray,
        R: np.ndarray,
        H_of: Callable[[np.ndarray], np.ndarray],
        h_of: Callable[[np.ndarray], np.ndarray],
        z_sub: Callable[[np.ndarray, np.ndarray], np.ndarray],
        clamp_fn: Callable[[np.ndarray], None],
        R_lik: Optional[np.ndarray] = None,
    ) -> None:
        _, ll_cv = self.ekf_cv.update(
            z, H_of(self.ekf_cv.x), R, h_of, z_sub, huber_k=self.huber_k, R_lik=R_lik
        )
        clamp_fn(self.ekf_cv.x)

        _, ll_ca = self.ekf_ca.update(
            z, H_of(self.ekf_ca.x), R, h_of, z_sub, huber_k=self.huber_k, R_lik=R_lik
        )
        clamp_fn(self.ekf_ca.x)

        # Log-domain mode probability update with floor
        log_w = np.array(
            [math.log(max(float(self.mu[0]), 1e-12)) + ll_cv, math.log(max(float(self.mu[1]), 1e-12)) + ll_ca],
            dtype=np.float64,
        )
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        self.mu = np.clip(w / np.sum(w), 1e-3, 1.0 - 1e-3)
        self.mu /= np.sum(self.mu)
        self._fuse()

    def _fuse(self) -> None:
        x_cv_ext = np.zeros(CA_DIM, dtype=np.float64)
        x_cv_ext[:CV_DIM] = self.ekf_cv.x
        P_cv_ext = np.zeros((CA_DIM, CA_DIM), dtype=np.float64)
        P_cv_ext[:CV_DIM, :CV_DIM] = self.ekf_cv.P

        w0, w1 = float(self.mu[0]), float(self.mu[1])
        dyaw = limit_rad(float(self.ekf_ca.x[S_YAW] - x_cv_ext[S_YAW]))
        xf = w0 * x_cv_ext + w1 * self.ekf_ca.x
        xf[S_YAW] = limit_rad(float(x_cv_ext[S_YAW]) + w1 * dyaw)

        d0 = x_cv_ext - xf
        d0[S_YAW] = limit_rad(float(d0[S_YAW]))
        d1 = self.ekf_ca.x - xf
        d1[S_YAW] = limit_rad(float(d1[S_YAW]))
        Pf = w0 * (P_cv_ext + np.outer(d0, d0)) + w1 * (self.ekf_ca.P + np.outer(d1, d1))
        self.x_fused = xf
        self.P_fused = 0.5 * (Pf + Pf.T)

    def dominant(self) -> ExtendedKalmanFilter:
        return self.ekf_cv if self.mu[0] >= self.mu[1] else self.ekf_ca

    def state_at(self, dt: float) -> np.ndarray:
        x_cv_p = np.zeros(CA_DIM, dtype=np.float64)
        x_cv_p[:CV_DIM] = self.extrapolate(self.ekf_cv.x, dt, use_ca=False)
        x_ca_p = self.extrapolate(self.ekf_ca.x, dt, use_ca=True, ca_tau=self.ca_tau_pred)
        w0, w1 = float(self.mu[0]), float(self.mu[1])
        out = w0 * x_cv_p + w1 * x_ca_p
        dyaw = limit_rad(float(x_ca_p[S_YAW] - x_cv_p[S_YAW]))
        out[S_YAW] = limit_rad(float(x_cv_p[S_YAW]) + w1 * dyaw)
        return out
