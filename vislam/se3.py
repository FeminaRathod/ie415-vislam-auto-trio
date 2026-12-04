"""
se3.py - rigid-body transforms. THE convention for the whole project.

Convention
----------
    T_A_B  maps coordinates from frame B into frame A:
        p_A = T_A_B @ p_B          (p as homogeneous 4-vector)
    Read the same matrix the other way: it is the pose of frame B
    expressed in frame A.

Composition cancels the adjacent inner frames:
    T_A_C = T_A_B @ T_B_C
Inversion swaps the frames:
    T_B_A = inv(T_A_B)

Variable names in code always follow this pattern: T_world_cam,
T_cam_marker, T_imu_cam. A product is correct only if the inner names match
(T_world_cam @ T_cam_marker -> T_world_marker).

Frames
------
    W  world / room: origin at a surveyed room corner, z up (metres)
    C  camera: OpenCV convention, x right, y down, z forward (optical axis)
    I  IMU body frame (Android sensor frame)
    M  marker: origin at the marker centre, x right, y up, z out of the face
       (the frame OpenCV's IPPE_SQUARE corner order implies)
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def R_of(T: np.ndarray) -> np.ndarray:
    return T[:3, :3]


def t_of(T: np.ndarray) -> np.ndarray:
    return T[:3, 3]


def inv(T: np.ndarray) -> np.ndarray:
    """Closed-form inverse of a rigid transform: [R t]^-1 = [R^T, -R^T t]."""
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Transform points. p is (3,) or (N, 3)."""
    p = np.asarray(p, dtype=float)
    return (p @ T[:3, :3].T) + T[:3, 3]


def from_rvec_tvec(rvec, tvec) -> np.ndarray:
    """OpenCV solvePnP output -> T_cam_object (maps object points into the camera)."""
    R = Rotation.from_rotvec(np.asarray(rvec, float).reshape(3)).as_matrix()
    return make_T(R, np.asarray(tvec, float).reshape(3))


def to_params(T: np.ndarray) -> np.ndarray:
    """6-vector [rotation vector (rad), translation (m)] used by the optimizer."""
    return np.concatenate([Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])


def from_params(x: np.ndarray) -> np.ndarray:
    return make_T(Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6])


def log_SO3(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (axis * angle, rad)."""
    return Rotation.from_matrix(R).as_rotvec()


def exp_SO3(w: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(np.asarray(w, float)).as_matrix()


def rot_angle(R: np.ndarray) -> float:
    """Magnitude of a rotation, radians, in [0, pi]."""
    return float(np.linalg.norm(log_SO3(R)))


def pose_error(T_est: np.ndarray, T_ref: np.ndarray) -> tuple[float, float]:
    """(translation error m, rotation error rad) between two poses of the same frame."""
    dT = inv(T_ref) @ T_est
    return float(np.linalg.norm(t_of(T_est) - t_of(T_ref))), rot_angle(dT[:3, :3])


def interpolate_pose(t_query: float, times: np.ndarray, poses: list[np.ndarray]) -> np.ndarray:
    """Pose at t_query by linear translation + slerp rotation between bracketing keyframes."""
    times = np.asarray(times)
    if t_query <= times[0]:
        return poses[0].copy()
    if t_query >= times[-1]:
        return poses[-1].copy()
    j = int(np.searchsorted(times, t_query))
    i = j - 1
    a = (t_query - times[i]) / (times[j] - times[i])
    Ri, Rj = Rotation.from_matrix(poses[i][:3, :3]), Rotation.from_matrix(poses[j][:3, :3])
    dr = (Ri.inv() * Rj).as_rotvec()
    R = (Ri * Rotation.from_rotvec(a * dr)).as_matrix()
    t = (1 - a) * poses[i][:3, 3] + a * poses[j][:3, 3]
    return make_T(R, t)


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares s, R, t with dst ~= s R src + t  (Umeyama 1991). src, dst: (N, 3)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t
