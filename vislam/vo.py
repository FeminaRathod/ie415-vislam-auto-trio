"""
vo.py - monocular visual odometry between keyframes (KLT tracking + essential matrix).

For two keyframes i, j with tracked, undistorted, normalised image points
x_i, x_j, the essential matrix E = [t]x R satisfies x_j^T E x_i = 0, where
(R, t) map points from camera i into camera j:  X_j = R X_i + t.
recoverPose picks the one of four decompositions that puts points in front
of both cameras. t has unit length: MONOCULAR SCALE IS UNOBSERVABLE.

We return the relative pose in the project convention:
    R_ci_cj = R^T            (orientation of camera j in camera i)
    u_i     = -R^T t / |t|   (direction to camera j's centre, in camera i)

Parallax check: rotating x_i by R and comparing with x_j removes the
rotational part of the flow; what remains is caused by translation. If it is
tiny (pure rotation or standing still), the translation direction is noise
and the edge is flagged low-parallax.

Pure rotation makes the essential matrix degenerate (no baseline), so when the
essential-matrix fit fails or the parallax is low, the rotation is instead fitted
directly to the bearing vectors, b_j ~ R^T b_i (Kabsch on RANSAC homography
inliers). Turning on the spot therefore still yields a rotation measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RelPose:
    ok: bool               # rotation is valid
    R_ci_cj: np.ndarray
    u_i: np.ndarray
    inliers: int
    parallax_px: float
    tracked: int
    trans_ok: bool = False  # translation direction is valid (enough parallax)
    method: str = "essential"


def rotation_only(a: np.ndarray, b: np.ndarray, f: float):
    """R_ci_cj from normalised points under a pure-rotation model (homography RANSAC + Kabsch)."""
    if len(a) < 8:
        return None, 0
    H, mask = cv2.findHomography(a, b, cv2.RANSAC, 2.0 / f)
    if H is None:
        return None, 0
    m = mask.ravel().astype(bool)
    if m.sum() < 8:
        return None, int(m.sum())
    A = np.column_stack([a[m], np.ones(m.sum())])
    B = np.column_stack([b[m], np.ones(m.sum())])
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    # bearings: B ~ R_j_i A  (points of cam i rotated into cam j)
    U, _, Vt = np.linalg.svd(B.T @ A)
    S = np.eye(3)
    S[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R_j_i = U @ S @ Vt
    return R_j_i.T, int(m.sum())


def normalise(pts_px: np.ndarray, K, dist) -> np.ndarray:
    return cv2.undistortPoints(pts_px.reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(-1, 2)


def relative_pose(p_i: np.ndarray, p_j: np.ndarray, K, dist, min_inliers=30, min_parallax_px=3.0) -> RelPose:
    f = float(K[0, 0])
    n = len(p_i)
    if n < 8:
        return RelPose(False, np.eye(3), np.zeros(3), 0, 0.0, n)
    a, b = normalise(p_i, K, dist), normalise(p_j, K, dist)
    E, mask = cv2.findEssentialMat(a, b, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC,
                                   prob=0.999, threshold=1.0 / f)
    if E is None or E.shape != (3, 3):
        R_rot, n_rot = rotation_only(a, b, f)
        if R_rot is not None and n_rot >= min_inliers:
            return RelPose(True, R_rot, np.zeros(3), n_rot, 0.0, n, trans_ok=False, method="rotation-only")
        return RelPose(False, np.eye(3), np.zeros(3), 0, 0.0, n, method="failed")
    inl, R, t, mask2 = cv2.recoverPose(E, a, b, focal=1.0, pp=(0.0, 0.0), mask=mask)
    m = mask2.ravel().astype(bool)
    inl = int(m.sum())
    # rotation-compensated parallax (pixels) over inliers
    if inl > 0:
        ha = np.column_stack([a[m], np.ones(inl)]) @ R.T
        ha = ha[:, :2] / ha[:, 2:3]
        parallax = float(np.median(np.linalg.norm(ha - b[m], axis=1)) * f)
    else:
        parallax = 0.0
    t = t.ravel()
    u = -R.T @ t
    nu = np.linalg.norm(u)
    u = u / nu if nu > 0 else u
    ok = inl >= min_inliers
    if ok and parallax >= min_parallax_px:
        return RelPose(True, R.T, u, inl, parallax, n, trans_ok=True, method="essential")
    R_rot, n_rot = rotation_only(a, b, f)
    if R_rot is not None and n_rot >= min_inliers:
        return RelPose(True, R_rot, np.zeros(3), n_rot, parallax, n, trans_ok=False, method="rotation-only")
    return RelPose(False, np.eye(3), np.zeros(3), max(inl, n_rot), parallax, n, trans_ok=False, method="failed")


class KLTTracker:
    """Tracks features from the current keyframe; decides when a new keyframe is due."""

    def __init__(self, cfg: dict):
        v = cfg["vo"]
        self.max_features = int(v["max_features"])
        self.min_features = int(v["min_features"])
        self.kf_min_disp = float(v["kf_min_disp_px"])
        self.kf_max_dt = float(v["kf_max_dt_s"])
        self.kf_min_dt = float(v["kf_min_dt_s"])
        self.lk = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.prev = None
        self.kf_pts = None     # positions at the keyframe
        self.cur_pts = None    # same tracks, positions in the latest frame
        self.kf_t = None

    def _detect(self, gray):
        h, w = gray.shape
        pts = cv2.goodFeaturesToTrack(gray, self.max_features, 0.01, max(8, w // 60), blockSize=7)
        return np.zeros((0, 2), np.float32) if pts is None else pts.reshape(-1, 2).astype(np.float32)

    def start(self, gray, t):
        self.prev = gray
        self.kf_pts = self._detect(gray)
        self.cur_pts = self.kf_pts.copy()
        self.kf_t = t

    def step(self, gray, t) -> bool:
        """Track into this frame. Returns True if this frame should become a keyframe."""
        if len(self.cur_pts):
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.cur_pts.reshape(-1, 1, 2), None, **self.lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, nxt, None, **self.lk)
            fb = np.linalg.norm(back.reshape(-1, 2) - self.cur_pts, axis=1)
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
            h, w = gray.shape
            nxt = nxt.reshape(-1, 2)
            good &= (nxt[:, 0] >= 0) & (nxt[:, 0] < w) & (nxt[:, 1] >= 0) & (nxt[:, 1] < h)
            self.kf_pts, self.cur_pts = self.kf_pts[good], nxt[good]
        self.prev = gray
        dt = t - self.kf_t
        if dt < self.kf_min_dt:
            return False
        disp = float(np.median(np.linalg.norm(self.cur_pts - self.kf_pts, axis=1))) if len(self.cur_pts) else 0.0
        few = len(self.cur_pts) < self.min_features
        return disp > self.kf_min_disp or few or (dt > self.kf_max_dt and disp > 2.0)

    def matches(self):
        return self.kf_pts.copy(), self.cur_pts.copy()


def translation_given_rotation(p_i: np.ndarray, p_j: np.ndarray, R_ci_cj: np.ndarray, K, dist,
                               thresh_px: float = 1.5, iters: int = 300, rng=None):
    """Translation DIRECTION between two views when the rotation is already known (from the gyro).

    Epipolar constraint with R_j_i = R_ci_cj^T and unknown t (X_j = R_j_i X_i + t):
        b^T [t]x R_j_i a = 0   <=>   t . c = 0,   c = (R_j_i a) x b
    Every correspondence gives one LINEAR constraint on t, two determine it (t = c1 x c2), so
    RANSAC uses 2-point samples and the final t is the smallest singular vector of the inlier c's.
    Unlike the 5-point essential matrix this is not degenerate for planar scenes (walls).
    Idea: Kneip, Chli & Siegwart, "Robust Real-Time Visual Odometry with a Single Camera and an
    IMU", BMVC 2011 (IMU rotation lets RANSAC hypotheses use two points). Implementation ours.
    Returns (u_i unit direction to camera j in camera i, inliers, rotation-compensated parallax px).
    """
    rng = rng or np.random.default_rng(0)
    f = float(K[0, 0])
    n = len(p_i)
    if n < 8:
        return None, 0, 0.0
    a, b = normalise(p_i, K, dist), normalise(p_j, K, dist)
    A = np.column_stack([a, np.ones(n)])
    B = np.column_stack([b, np.ones(n)])
    R_ji = R_ci_cj.T
    RA = A @ R_ji.T
    proj = RA[:, :2] / RA[:, 2:3]
    parallax = float(np.median(np.linalg.norm(proj - b, axis=1)) * f)
    C = np.cross(RA, B)

    def errors(t):
        E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R_ji
        l = A @ E.T                        # epipolar lines in image j
        return np.abs(np.sum(B * l, axis=1)) / np.maximum(np.linalg.norm(l[:, :2], axis=1), 1e-12) * f

    best, best_in = None, np.zeros(n, bool)
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        t = np.cross(C[i], C[j])
        nt = np.linalg.norm(t)
        if nt < 1e-12:
            continue
        inl = errors(t / nt) < thresh_px
        if inl.sum() > best_in.sum():
            best, best_in = t / nt, inl
    if best is None or best_in.sum() < 8:
        return None, int(best_in.sum()), parallax
    _, _, Vt = np.linalg.svd(C[best_in])
    t = Vt[-1]
    # cheirality: points must lie in front of both cameras
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    for sgn in (1.0, -1.0):
        P2 = np.hstack([R_ji, (sgn * t).reshape(3, 1)])
        X = cv2.triangulatePoints(P1, P2, a[best_in].T, b[best_in].T)
        X = X[:3] / X[3]
        z1 = X[2]
        z2 = (R_ji @ X + (sgn * t).reshape(3, 1))[2]
        if np.mean((z1 > 0) & (z2 > 0)) > 0.5:
            t = sgn * t
            break
    u = -R_ci_cj @ t
    return u / np.linalg.norm(u), int(best_in.sum()), parallax


def rotation_parallax(p_i: np.ndarray, p_j: np.ndarray, K, dist) -> float:
    """Median image motion (px) left after the BEST-FIT pure rotation is removed.

    Independent of the gyro (and so of any residual camera-IMU time offset): near zero when the
    camera only rotated, large when it translated relative to the scene.
    """
    f = float(K[0, 0])
    if len(p_i) < 8:
        return 0.0
    a, b = normalise(p_i, K, dist), normalise(p_j, K, dist)
    R, n = rotation_only(a, b, f)
    if R is None:
        return float("inf")
    A = np.column_stack([a, np.ones(len(a))]) @ R          # rotate bearings of i into j: R_j_i = R^T
    proj = A[:, :2] / A[:, 2:3]
    return float(np.median(np.linalg.norm(proj - b, axis=1)) * f)
