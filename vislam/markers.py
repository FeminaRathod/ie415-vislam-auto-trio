"""
markers.py - ArUco detection and camera-to-marker pose (T_cam_marker).

For each detected marker of known side length L, the four corners in the
marker frame M are (IPPE_SQUARE order, matching OpenCV's detected corner
order top-left, top-right, bottom-right, bottom-left):

    (-L/2,  L/2, 0), ( L/2,  L/2, 0), ( L/2, -L/2, 0), (-L/2, -L/2, 0)

cv2.solvePnPGeneric(..., SOLVEPNP_IPPE_SQUARE) returns BOTH solutions of the
planar pose ambiguity, sorted by reprojection error. If the second solution
explains the corners almost as well as the first (ratio below a threshold),
the rotation is ambiguous: the observation is kept for position but its
rotation is down-weighted in the graph.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import se3


@dataclass
class Observation:
    frame: int
    t: float                      # camera time, s from first frame
    marker_id: int
    T_cam_marker: np.ndarray      # 4x4, maps marker-frame points into the camera frame
    reproj_px: float
    reproj_alt_px: float          # error of the second IPPE solution
    ambiguous: bool
    side_px: float
    corners: np.ndarray           # (4, 2) image corners, full resolution

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.T_cam_marker[:3, 3]))

    def to_row(self) -> dict:
        r = se3.to_params(self.T_cam_marker)
        return {"frame": self.frame, "t": self.t, "id": self.marker_id,
                "rx": r[0], "ry": r[1], "rz": r[2], "tx": r[3], "ty": r[4], "tz": r[5],
                "reproj_px": self.reproj_px, "reproj_alt_px": self.reproj_alt_px,
                "ambiguous": self.ambiguous, "side_px": self.side_px,
                "c0x": self.corners[0, 0], "c0y": self.corners[0, 1], "c1x": self.corners[1, 0],
                "c1y": self.corners[1, 1], "c2x": self.corners[2, 0], "c2y": self.corners[2, 1],
                "c3x": self.corners[3, 0], "c3y": self.corners[3, 1]}

    @staticmethod
    def from_row(r) -> "Observation":
        T = se3.from_params(np.array([r["rx"], r["ry"], r["rz"], r["tx"], r["ty"], r["tz"]], float))
        c = np.array([[r["c0x"], r["c0y"]], [r["c1x"], r["c1y"]], [r["c2x"], r["c2y"]], [r["c3x"], r["c3y"]]])
        return Observation(int(r["frame"]), float(r["t"]), int(r["id"]), T, float(r["reproj_px"]),
                           float(r["reproj_alt_px"]), bool(r["ambiguous"]), float(r["side_px"]), c)


def marker_object_points(L: float) -> np.ndarray:
    h = L / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


class MarkerDetector:
    def __init__(self, K, dist, cfg: dict, sizes: dict[int, float] | None = None):
        mc = cfg["markers"]
        self.K = np.asarray(K, np.float64)
        self.dist = np.asarray(dist, np.float64).reshape(-1, 1)
        self.sizes = sizes or {}
        self.default_size = float(mc["default_size_m"])
        self.min_side_px = float(mc["min_side_px"])
        self.max_reproj = float(mc["max_reproj_px"])
        self.amb_ratio = float(mc["ambiguity_ratio"])
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, mc["dictionary"]))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self.rejected_stats = {"too_small": 0, "reproj": 0, "pnp_failed": 0}

    def size_of(self, mid: int) -> float:
        return float(self.sizes.get(int(mid), self.default_size))

    def detect(self, image: np.ndarray, frame: int = 0, t: float = 0.0) -> list[Observation]:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        out: list[Observation] = []
        if ids is None:
            return out
        for c, mid in zip(corners, ids.ravel()):
            c = c.reshape(4, 2).astype(np.float64)
            side = float(np.mean(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)))
            if side < self.min_side_px:
                self.rejected_stats["too_small"] += 1
                continue
            obj = marker_object_points(self.size_of(mid))
            try:
                n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
                    obj, c, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            except cv2.error:
                n = 0
            if not n:
                self.rejected_stats["pnp_failed"] += 1
                continue
            errs = np.asarray(errs).ravel()
            best = int(np.argmin(errs))
            e1 = float(errs[best])
            e2 = float(errs[1 - best]) if n > 1 else float("inf")
            if e1 > self.max_reproj:
                self.rejected_stats["reproj"] += 1
                continue
            T = se3.from_rvec_tvec(rvecs[best], tvecs[best])
            if T[2, 3] <= 0:                      # behind the camera: impossible
                self.rejected_stats["pnp_failed"] += 1
                continue
            amb = bool(e2 < self.amb_ratio * max(e1, 1e-3))
            out.append(Observation(frame, t, int(mid), T, e1, e2, amb, side, c))
        return out


def draw(image: np.ndarray, obs: list[Observation], K, dist, sizes=None, default=0.16) -> np.ndarray:
    """Overlay corners, ids and marker axes."""
    img = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for o in obs:
        pts = o.corners.astype(np.int32).reshape(-1, 1, 2)
        color = (0, 165, 255) if o.ambiguous else (0, 220, 0)
        cv2.polylines(img, [pts], True, color, 2)
        rvec = cv2.Rodrigues(o.T_cam_marker[:3, :3])[0]
        L = (sizes or {}).get(o.marker_id, default)
        cv2.drawFrameAxes(img, np.asarray(K, float), np.asarray(dist, float), rvec,
                          o.T_cam_marker[:3, 3], L * 0.5, 2)
        cv2.putText(img, f"id {o.marker_id}  {o.distance:.2f} m", tuple(int(v) for v in o.corners[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img
