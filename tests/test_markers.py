import numpy as np
import pytest

from vislam import se3
from vislam.config import load_config
from vislam.markers import MarkerDetector
from tests.helpers import marker_texture, render_plane

K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
L = 0.16


def _render(T_cam_marker, mid=3):
    tex = marker_texture("DICT_4X4_50", mid, side_px=400, quiet_px=80)
    return render_plane(tex, L / 400, T_cam_marker, K)


@pytest.mark.parametrize("dist_m,yaw_deg", [(1.0, 0), (1.5, 30), (2.5, 45), (3.0, -20)])
def test_pose_recovered(dist_m, yaw_deg):
    cfg = load_config()
    det = MarkerDetector(K, np.zeros(5), cfg, sizes={3: L})
    # Marker in front of the camera, rotated about its vertical axis.
    R = se3.exp_SO3(np.radians([180.0, yaw_deg, 0.0]))  # flip so marker faces the camera
    T_true = se3.make_T(R, [0.1, -0.05, dist_m])
    obs = det.detect(_render(T_true), frame=0, t=0.0)
    assert len(obs) == 1 and obs[0].marker_id == 3
    e_t, e_r = se3.pose_error(obs[0].T_cam_marker, T_true)
    assert e_t < 0.01 * dist_m ** 2 + 0.005, f"translation error {e_t:.4f} m"
    if not obs[0].ambiguous:
        assert np.degrees(e_r) < 3.0


def test_small_marker_rejected():
    cfg = load_config()
    det = MarkerDetector(K, np.zeros(5), cfg, sizes={3: L})
    T = se3.make_T(se3.exp_SO3(np.radians([180, 0, 0])), [0, 0, 8.0])   # ~18 px wide at 8 m
    assert det.detect(_render(T)) == []


def test_marker_frame_convention():
    """Marker z axis must point out of the face, toward the camera."""
    cfg = load_config()
    det = MarkerDetector(K, np.zeros(5), cfg, sizes={3: L})
    T_true = se3.make_T(se3.exp_SO3(np.radians([180, 20, 0])), [0, 0, 1.2])
    o = det.detect(_render(T_true))[0]
    z_marker_in_cam = o.T_cam_marker[:3, 2]
    to_camera = -o.T_cam_marker[:3, 3] / np.linalg.norm(o.T_cam_marker[:3, 3])
    assert z_marker_in_cam @ to_camera > 0.5
