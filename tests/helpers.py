"""Test helpers: render planar textures (markers, boards) into a pinhole camera. SYNTHETIC."""

import cv2
import numpy as np


def render_plane(texture: np.ndarray, metres_per_px: float, T_cam_plane: np.ndarray, K: np.ndarray,
                 size=(1280, 720), background=127) -> np.ndarray:
    """Render a texture lying on the plane z=0 of frame P, centred at its origin,
    texture x to the right (+X) and rows downward (-Y)."""
    h, w = texture.shape[:2]
    A = np.array([[metres_per_px, 0, -w * metres_per_px / 2],
                  [0, -metres_per_px, h * metres_per_px / 2],
                  [0, 0, 1]])
    R, t = T_cam_plane[:3, :3], T_cam_plane[:3, 3]
    H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ A
    return cv2.warpPerspective(texture, H, size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=background)


def marker_texture(dictionary, mid: int, side_px=400, quiet_px=80) -> np.ndarray:
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    m = cv2.aruco.generateImageMarker(d, mid, side_px)
    return cv2.copyMakeBorder(m, quiet_px, quiet_px, quiet_px, quiet_px, cv2.BORDER_CONSTANT, value=255)


def look_at(cam_pos, target, up=(0, 0, 1)):
    """T_world_cam for an OpenCV camera at cam_pos looking at target (z forward, y down)."""
    cam_pos, target, up = (np.asarray(v, float) for v in (cam_pos, target, up))
    z = target - cam_pos
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = cam_pos
    return T
