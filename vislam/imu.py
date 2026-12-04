"""
imu.py - gyroscope integration, gravity direction, gyro bias, camera-IMU rotation.

Measurement models (Android, phone-fixed frame I):
    gyro   w_m = w_I + b_w + n_w                       (rad/s)
    accel  a_m = R_W_I^T (a_W - g_W) + b_a + n_a       (m/s^2, g_W = (0, 0, -9.81))
At rest a_m ~ +9.81 m/s^2 pointing UP, so a_m / |a_m| estimates the world up
direction expressed in I (valid while the walker's own acceleration is small
compared with g - a stated approximation; the graph weights it loosely).

Orientation propagation between keyframes (bias removed, piecewise constant):
    R_Ii_Ij = prod_k exp((w_k - b_w) dt_k)

This estimator uses the IMU LOOSELY: relative rotation and gravity direction
only. It does not double-integrate the accelerometer, so velocity and
accelerometer bias are not states (see report, limitations).
"""

from __future__ import annotations

import numpy as np

from . import se3


def gyro_bias(t: np.ndarray, w: np.ndarray, window_s: float = 1.0) -> tuple[np.ndarray, float]:
    """Mean gyro over the stillest window (lowest |w| spread). Returns (bias, std of that window)."""
    if t[-1] - t[0] < window_s:
        return np.zeros(3), float("inf")
    best, best_std = np.zeros(3), float("inf")
    step = window_s / 4
    for t0 in np.arange(t[0], t[-1] - window_s, step):
        m = (t >= t0) & (t < t0 + window_s)
        if m.sum() < 10:
            continue
        s = float(np.linalg.norm(w[m].std(axis=0)))
        if s < best_std:
            best_std, best = s, w[m].mean(axis=0)
    return best, best_std


def integrate_rotation(t: np.ndarray, w: np.ndarray, t0: float, t1: float, bias=np.zeros(3)) -> np.ndarray:
    """R_I(t0)_I(t1): orientation at t1 expressed in the body frame at t0."""
    if t1 <= t0:
        return np.eye(3)
    i0 = max(int(np.searchsorted(t, t0)) - 1, 0)
    i1 = min(int(np.searchsorted(t, t1)), len(t) - 1)
    R = np.eye(3)
    for k in range(i0, i1):
        a, b = max(t[k], t0), min(t[k + 1], t1)
        if b <= a:
            continue
        wk = 0.5 * (w[k] + w[k + 1]) - bias
        R = R @ se3.exp_SO3(wk * (b - a))
    return R


def gravity_up(t: np.ndarray, a: np.ndarray, tq: float, half_window: float = 0.25) -> np.ndarray | None:
    """Unit 'up' direction in the IMU frame from the mean accelerometer near tq."""
    m = (t >= tq - half_window) & (t <= tq + half_window)
    if m.sum() < 3:
        return None
    v = a[m].mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None


def estimate_R_cam_imu(rv_cam: np.ndarray, rv_imu: np.ndarray, min_angle=np.radians(2)) -> tuple[np.ndarray | None, dict]:
    """Rotation part of camera-IMU extrinsics from paired relative rotations.

    If R_ci_cj = R_c_i R_ii_ij R_c_i^T then the rotation vectors satisfy
    rv_cam = R_cam_imu rv_imu. Solve the Wahba / Kabsch problem on pairs with
    enough rotation.
    """
    rv_cam, rv_imu = np.asarray(rv_cam), np.asarray(rv_imu)
    use = (np.linalg.norm(rv_cam, axis=1) > min_angle) & (np.linalg.norm(rv_imu, axis=1) > min_angle)
    info = {"pairs_used": int(use.sum())}
    if use.sum() < 10:
        return None, info
    A, B = rv_cam[use], rv_imu[use]
    U, _, Vt = np.linalg.svd(A.T @ B)
    S = np.eye(3)
    S[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ S @ Vt
    resid = np.linalg.norm(A - B @ R.T, axis=1)
    info["median_residual_deg"] = float(np.degrees(np.median(resid)))
    info["rms_residual_deg"] = float(np.degrees(np.sqrt(np.mean(resid ** 2))))
    return R, info
