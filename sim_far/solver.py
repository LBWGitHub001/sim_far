"""Frontend pose solver: IPPE multi-solution selection + 4-DoF analytic BA.

Ported from /Users/lbw/Project/RM2027/auto_aim_/tasks/auto_aim/solver.cpp (main branch).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from sim_far.config import CameraConfig
from sim_far.math_utils import (
    ARMOR_PITCH_RAD,
    SMALL_ARMOR_POINTS,
    armor_rotation_world,
    eulers_zyx,
    limit_rad,
    xyz2ypd,
)
from sim_far.types import ArmorObservation

HUBER_DELTA_PX = 3.0


class PoseSolver:
    """Reproduces Solver::solve (solvePnPGeneric IPPE + select_pnp_solution + optimize_pose_ba)."""

    def __init__(self, camera: CameraConfig) -> None:
        self.camera = camera
        self.K = camera.camera_matrix
        self.dist = camera.dist_array
        self.R_c2g = camera.R_camera2gimbal
        self.t_c2g = camera.t_camera2gimbal

    def _select_pnp_solution(
        self,
        rvecs: List[np.ndarray],
        tvecs: List[np.ndarray],
        armor_pts: np.ndarray,
    ) -> Optional[int]:
        """Select best IPPE candidate matching Solver::select_pnp_solution."""
        if not rvecs or len(rvecs) != len(tvecs):
            return None
        if len(rvecs) == 1:
            return 0 if float(tvecs[0].reshape(-1)[2]) > 0.0 else None

        cands: List[Tuple[int, float, float, bool]] = []
        for i in range(len(rvecs)):
            tv = tvecs[i].reshape(3)
            tz = float(tv[2])
            depth_ok = tz > 0.0
            rmat, _ = cv2.Rodrigues(rvecs[i])
            if depth_ok:
                for p in SMALL_ARMOR_POINTS:
                    z = float(rmat[2, 0] * p[0] + rmat[2, 1] * p[1] + rmat[2, 2] * p[2] + tz)
                    if z <= 0.0:
                        depth_ok = False
                        break

            proj, _ = cv2.projectPoints(SMALL_ARMOR_POINTS, rvecs[i], tvecs[i], self.K, self.dist)
            proj2d = proj.reshape(4, 2)
            reproj_err = float(np.mean(np.linalg.norm(proj2d - armor_pts, axis=1)))

            R_a2g = self.R_c2g @ rmat
            ypr = eulers_zyx(R_a2g)
            roll = abs(float(ypr[2]))
            cands.append((i, reproj_err, roll, depth_ok))

        valid = [c for c in cands if c[3]]
        if not valid:
            return None
        if len(valid) == 1:
            return valid[0][0]

        valid.sort(key=lambda c: c[1])
        if valid[0][1] + 0.5 < valid[1][1]:
            return valid[0][0]

        max_roll = math.radians(10.0)
        upright = [c for c in valid if c[2] < max_roll]
        if len(upright) == 1:
            return upright[0][0]

        pool = upright if upright else valid
        best = min(pool, key=lambda c: c[2])
        return best[0]

    def _ba_eval(
        self,
        t: np.ndarray,
        yaw: float,
        q_pts: np.ndarray,
        obs_pts: np.ndarray,
        R_w2c: np.ndarray,
        need_hg: bool = True,
    ) -> Tuple[bool, float, Optional[np.ndarray], Optional[np.ndarray], bool]:
        """Evaluate 4-DoF Huber cost, analytic Hessian H (4x4), gradient g (4,), and huber flag."""
        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        cx, cy = float(self.K[0, 2]), float(self.K[1, 2])
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)

        cost = 0.0
        H = np.zeros((4, 4), dtype=np.float64) if need_hg else None
        g = np.zeros(4, dtype=np.float64) if need_hg else None
        huber_hit = False

        for i in range(4):
            qx, qy, qz = float(q_pts[i, 0]), float(q_pts[i, 1]), float(q_pts[i, 2])
            p_w = np.array(
                [cos_y * qx - sin_y * qy, sin_y * qx + cos_y * qy, qz], dtype=np.float64
            )
            p_c = R_w2c @ p_w + t
            if not np.all(np.isfinite(p_c)) or p_c[2] <= 1e-3:
                return False, float("inf"), None, None, False

            inv_z = 1.0 / float(p_c[2])
            inv_z2 = inv_z * inv_z
            u_pred = np.array([fx * p_c[0] * inv_z + cx, fy * p_c[1] * inv_z + cy], dtype=np.float64)
            r = u_pred - obs_pts[i]
            err2 = float(r[0] * r[0] + r[1] * r[1])
            err = math.sqrt(err2)

            if err > HUBER_DELTA_PX:
                rho = 2.0 * HUBER_DELTA_PX * err - HUBER_DELTA_PX * HUBER_DELTA_PX
                w = HUBER_DELTA_PX / err
                huber_hit = True
            else:
                rho = err2
                w = 1.0
            cost += rho

            if need_hg and H is not None and g is not None:
                dp_c_dyaw = R_w2c @ np.array([-p_w[1], p_w[0], 0.0], dtype=np.float64)
                J_pi = np.array(
                    [
                        [fx * inv_z, 0.0, -fx * p_c[0] * inv_z2],
                        [0.0, fy * inv_z, -fy * p_c[1] * inv_z2],
                    ],
                    dtype=np.float64,
                )
                J = np.empty((2, 4), dtype=np.float64)
                J[:, :3] = J_pi
                J[:, 3] = J_pi @ dp_c_dyaw
                H += w * (J.T @ J)
                g += w * (J.T @ r)

        return math.isfinite(cost), cost, H, g, huber_hit

    def _run_lm(
        self,
        t_init: np.ndarray,
        yaw_init: float,
        q_pts: np.ndarray,
        obs_pts: np.ndarray,
        R_w2c: np.ndarray,
    ) -> Tuple[bool, np.ndarray, float, float, int, bool]:
        """Single-seed Levenberg-Marquardt matching Solver::optimize_pose_ba."""
        t = t_init.copy()
        yaw = float(yaw_init)
        lam = 1e-2
        ok, cost, H, g, huber_hit = self._ba_eval(t, yaw, q_pts, obs_pts, R_w2c, need_hg=True)
        if not ok or H is None or g is None:
            return False, t, yaw, float("inf"), 0, False

        iters = 0
        for it in range(20):
            iters = it + 1
            H_damped = H.copy()
            for d in range(4):
                H_damped[d, d] += lam * max(float(H[d, d]), 1e-6)
            try:
                dx = np.linalg.solve(H_damped, -g)
            except np.linalg.LinAlgError:
                lam = min(lam * 5.0, 1e7)
                if lam >= 1e7:
                    break
                continue

            if not np.all(np.isfinite(dx)):
                lam = min(lam * 5.0, 1e7)
                if lam >= 1e7:
                    break
                continue

            dt_norm = float(np.linalg.norm(dx[:3]))
            dyaw_abs = abs(float(dx[3]))
            if dt_norm < 1e-5 and dyaw_abs < 1e-6:
                break
            if dt_norm > 2.0 or dyaw_abs > 0.5 * math.pi:
                lam = min(lam * 5.0, 1e7)
                if lam >= 1e7:
                    break
                continue

            t_try = t + dx[:3]
            yaw_try = limit_rad(yaw + float(dx[3]))
            ok_try, cost_try, H_try, g_try, huber_try = self._ba_eval(
                t_try, yaw_try, q_pts, obs_pts, R_w2c, need_hg=True
            )
            if ok_try and cost_try < cost and H_try is not None and g_try is not None:
                improvement = cost - cost_try
                t, yaw, cost, H, g, huber_hit = t_try, yaw_try, cost_try, H_try, g_try, huber_try
                lam = max(lam / 3.0, 1e-7)
                if improvement < 1e-10 * (1.0 + cost) and dt_norm < 1e-4 and dyaw_abs < 1e-5:
                    break
            else:
                lam = min(lam * 5.0, 1e7)
                if lam >= 1e7:
                    break

        return True, t, limit_rad(yaw), cost, iters, huber_hit

    def solve(
        self,
        armor_pts: np.ndarray,
        pts_gt: np.ndarray,
        gt_armor_id: int,
        R_gimbal2world: np.ndarray,
        gt_yaw: Optional[float] = None,
    ) -> ArmorObservation:
        """Run IPPE + select_pnp_solution + 4-DoF BA on 4 observed 2D armor corners."""
        obs = ArmorObservation(
            gt_armor_id=gt_armor_id,
            points_2d=armor_pts.copy(),
            points_2d_gt=pts_gt.copy(),
        )
        if armor_pts.shape != (4, 2) or not np.all(np.isfinite(armor_pts)):
            return obs

        try:
            n_sol, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                SMALL_ARMOR_POINTS,
                armor_pts.astype(np.float64),
                self.K,
                self.dist,
                flags=cv2.SOLVEPNP_IPPE,
            )
        except cv2.error:
            return obs

        if n_sol <= 0 or not rvecs:
            return obs

        best_idx = self._select_pnp_solution(list(rvecs), list(tvecs), armor_pts)
        if best_idx is None:
            return obs

        # Reorder so selected candidate is at index 0
        rvec_list = list(rvecs)
        tvec_list = list(tvecs)
        rvec_list[0], rvec_list[best_idx] = rvec_list[best_idx], rvec_list[0]
        tvec_list[0], tvec_list[best_idx] = tvec_list[best_idx], tvec_list[0]

        t0 = tvec_list[0].reshape(3).astype(np.float64)
        if not np.all(np.isfinite(t0)) or t0[2] <= 0.0:
            return obs

        rmat0, _ = cv2.Rodrigues(rvec_list[0])
        xyz_g = self.R_c2g @ t0 + self.t_c2g
        xyz_w = R_gimbal2world @ xyz_g
        R_a2g = self.R_c2g @ rmat0
        R_a2w = R_gimbal2world @ R_a2g
        ypr_w = eulers_zyx(R_a2w)
        yaw_raw = float(ypr_w[0])
        ypd_w = xyz2ypd(xyz_w)

        obs.xyz_in_gimbal = xyz_g
        obs.xyz_in_world = xyz_w
        obs.ypd_in_world = ypd_w
        obs.ypr_in_gimbal = eulers_zyx(R_a2g)
        obs.ypr_in_world = ypr_w
        obs.yaw_raw = yaw_raw
        obs.valid = True

        # Undistort observed corners once for 4-DoF BA
        undist = cv2.undistortPoints(
            armor_pts.reshape(-1, 1, 2).astype(np.float64), self.K, self.dist, P=self.K
        ).reshape(4, 2)

        sp, cp = math.sin(ARMOR_PITCH_RAD), math.cos(ARMOR_PITCH_RAD)
        q_pts = np.empty((4, 3), dtype=np.float64)
        for i in range(4):
            ox, oy, oz = SMALL_ARMOR_POINTS[i]
            q_pts[i] = [cp * ox + sp * oz, oy, -sp * ox + cp * oz]

        R_w2c = self.R_c2g.T @ R_gimbal2world.T

        # Multi-seed BA matching solver.cpp
        seeds: List[Tuple[np.ndarray, float]] = [
            (t0, yaw_raw),
            (t0, limit_rad(2.0 * float(ypd_w[0]) - yaw_raw)),
        ]
        if abs(limit_rad(yaw_raw - float(ypd_w[0]))) > math.radians(80.0):
            seeds.append((t0, float(ypd_w[0])))
        if len(rvec_list) >= 2:
            t1 = tvec_list[1].reshape(3).astype(np.float64)
            if np.all(np.isfinite(t1)) and t1[2] > 0.1:
                rmat1, _ = cv2.Rodrigues(rvec_list[1])
                yaw1 = float(eulers_zyx(R_gimbal2world @ self.R_c2g @ rmat1)[0])
                if math.isfinite(yaw1):
                    seeds.append((t1, yaw1))

        base_ok, base_cost, _, _, _ = self._ba_eval(t0, yaw_raw, q_pts, undist, R_w2c, need_hg=False)
        max_front = math.radians(85.0)

        has_best = False
        best_t = t0
        best_yaw = yaw_raw
        best_cost = float("inf")
        best_iters = 0
        best_huber = False

        for s_t, s_yaw in seeds:
            ok, t_opt, yaw_opt, cost_opt, iters, huber_hit = self._run_lm(
                s_t, s_yaw, q_pts, undist, R_w2c
            )
            if not ok or not np.all(np.isfinite(t_opt)) or not math.isfinite(yaw_opt):
                continue
            if t_opt[2] <= 0.1 or t_opt[2] >= 30.0:
                continue
            if float(np.linalg.norm(t_opt - s_t)) >= max(0.5, 0.35 * float(s_t[2])):
                continue
            xyz_w_opt = R_gimbal2world @ (self.R_c2g @ t_opt + self.t_c2g)
            los_yaw = math.atan2(float(xyz_w_opt[1]), float(xyz_w_opt[0]))
            if abs(limit_rad(yaw_opt - los_yaw)) >= max_front:
                continue
            if base_ok and cost_opt > base_cost + 1e-9:
                continue
            if not has_best or cost_opt < best_cost:
                has_best = True
                best_t, best_yaw, best_cost = t_opt, yaw_opt, cost_opt
                best_iters, best_huber = iters, huber_hit

        if has_best:
            obs.xyz_in_gimbal = self.R_c2g @ best_t + self.t_c2g
            obs.xyz_in_world = R_gimbal2world @ obs.xyz_in_gimbal
            obs.ypd_in_world = xyz2ypd(obs.xyz_in_world)
            obs.ypr_in_world = np.array([best_yaw, ARMOR_PITCH_RAD, 0.0], dtype=np.float64)
            R_a2w_opt = armor_rotation_world(best_yaw, ARMOR_PITCH_RAD)
            obs.ypr_in_gimbal = eulers_zyx(R_gimbal2world.T @ R_a2w_opt)
            obs.ba_iters = best_iters
            obs.huber_activated = best_huber

            rvec_opt, _ = cv2.Rodrigues(R_w2c @ R_a2w_opt)
            proj, _ = cv2.projectPoints(
                SMALL_ARMOR_POINTS, rvec_opt, best_t.reshape(3, 1), self.K, self.dist
            )
            proj2d = proj.reshape(4, 2)
            errs = np.linalg.norm(proj2d - armor_pts, axis=1)
            obs.points_2d_reproj = proj2d
            obs.reproj_error = float(np.mean(errs))
            obs.reproj_error_max = float(np.max(errs))

        # Check IPPE flip: whether raw IPPE yaw or BA yaw jumped to mirror branch (> 30 deg from GT)
        if gt_yaw is not None:
            obs.ippe_flipped = abs(limit_rad(obs.ypr_in_world[0] - gt_yaw)) > math.radians(30.0)

        return obs
