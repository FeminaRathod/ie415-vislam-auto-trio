"""The transform convention, checked numerically. T_A_B maps frame-B coordinates into frame A."""

import numpy as np

from vislam import se3


def test_convention_and_composition():
    # Camera 2 m along world x, looking along world +x (camera z -> world x).
    R_world_cam = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    T_world_cam = se3.make_T(R_world_cam, [2.0, 0.0, 1.5])
    # Marker 3 m in front of the camera.
    T_cam_marker = se3.make_T(np.eye(3), [0.0, 0.0, 3.0])
    T_world_marker = T_world_cam @ T_cam_marker               # inner 'cam' cancels
    assert np.allclose(se3.t_of(T_world_marker), [5.0, 0.0, 1.5])
    # A point 1 m along the camera's optical axis lands 1 m further along world x.
    assert np.allclose(se3.apply(T_world_cam, [0, 0, 1.0]), [3.0, 0.0, 1.5])


def test_handout_equations():
    rng = np.random.default_rng(0)
    T_world_marker = se3.make_T(se3.exp_SO3(rng.normal(size=3)), rng.normal(size=3))
    T_world_cam = se3.make_T(se3.exp_SO3(rng.normal(size=3)), rng.normal(size=3))
    T_cam_marker = se3.inv(T_world_cam) @ T_world_marker       # what the detector would measure
    # W_T_C = W_T_M (C_T_M)^-1
    assert np.allclose(T_world_marker @ se3.inv(T_cam_marker), T_world_cam)
    # W_T_M = W_T_C C_T_M
    assert np.allclose(T_world_cam @ T_cam_marker, T_world_marker)


def test_inverse_and_params_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        T = se3.make_T(se3.exp_SO3(rng.normal(size=3)), rng.normal(size=3))
        assert np.allclose(T @ se3.inv(T), np.eye(4))
        assert np.allclose(se3.from_params(se3.to_params(T)), T)


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(2)
    src = rng.normal(size=(30, 3))
    R = se3.exp_SO3([0.2, -0.4, 1.1])
    dst = 1.7 * src @ R.T + [1.0, -2.0, 0.5]
    s, R2, t = se3.umeyama(src, dst, with_scale=True)
    assert abs(s - 1.7) < 1e-9 and np.allclose(R2, R) and np.allclose(t, [1.0, -2.0, 0.5])


def test_interpolation_midpoint():
    T0 = se3.make_T(np.eye(3), [0, 0, 0])
    T1 = se3.make_T(se3.exp_SO3([0, 0, np.pi / 2]), [2, 0, 0])
    Tm = se3.interpolate_pose(0.5, np.array([0.0, 1.0]), [T0, T1])
    assert np.allclose(se3.t_of(Tm), [1, 0, 0])
    assert abs(se3.rot_angle(Tm[:3, :3]) - np.pi / 4) < 1e-9
