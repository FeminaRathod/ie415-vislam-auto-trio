"""Visual odometry geometry and IMU processing on SYNTHETIC points and rates."""

import numpy as np
import pytest

from vislam import imu, se3
from vislam.vo import relative_pose, rotation_only, normalise, translation_given_rotation

K = np.array([[500.0, 0, 320], [0, 500.0, 180], [0, 0, 1]])
D = np.zeros(5)


def _project(X_cam):
    uv = X_cam @ K.T
    return uv[:, :2] / uv[:, 2:3]


def _two_views(planar: bool, t_j_in_i, R_ci_cj, n=300, seed=0):
    rng = np.random.default_rng(seed)
    if planar:   # a wall 1.5 m in front of camera i
        X = np.column_stack([rng.uniform(-1.2, 1.2, n), rng.uniform(-0.7, 0.7, n), np.full(n, 1.5)])
    else:
        X = np.column_stack([rng.uniform(-2, 2, n), rng.uniform(-1, 1, n), rng.uniform(2, 6, n)])
    T_ci_cj = se3.make_T(R_ci_cj, t_j_in_i)
    Xj = se3.apply(se3.inv(T_ci_cj), X)
    pi, pj = _project(X), _project(Xj)
    pj += rng.normal(0, 0.3, pj.shape)
    keep = (Xj[:, 2] > 0.1) & (pj[:, 0] > 0) & (pj[:, 0] < 640) & (pj[:, 1] > 0) & (pj[:, 1] < 360)
    return pi[keep], pj[keep]


def _angle(u, v):
    return np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))


def test_essential_matrix_general_scene():
    R = se3.exp_SO3(np.radians([1, 4, 0.5]))
    t = np.array([0.15, 0.0, 0.05])
    pi, pj = _two_views(False, t, R)
    rp = relative_pose(pi, pj, K, D)
    assert rp.ok and rp.trans_ok
    # sideways translation and yaw are partly ambiguous for a narrow view: tolerances reflect that
    assert np.degrees(se3.rot_angle(rp.R_ci_cj.T @ R)) < 1.5
    assert _angle(rp.u_i, t) < 10.0


@pytest.mark.parametrize("planar", [True, False])
def test_translation_given_rotation_including_walls(planar):
    """Gyro-aided 2-point translation must work on a single wall (essential matrix struggles)."""
    R = se3.exp_SO3(np.radians([0.5, 2.0, 0.3]))
    t = np.array([0.06, 0.005, 0.0])           # sideways step past a wall
    pi, pj = _two_views(planar, t, R)
    u, n_in, par = translation_given_rotation(pi, pj, R, K, D)
    assert u is not None and n_in > 100
    assert _angle(u, t) < 3.0
    assert par > 5.0


def test_rotation_only_fit_for_turning_on_the_spot():
    R = se3.exp_SO3(np.radians([0, 8, 0]))
    pi, pj = _two_views(False, np.zeros(3), R)
    Rf, n = rotation_only(normalise(pi, K, D), normalise(pj, K, D), 500.0)
    assert n > 100 and np.degrees(se3.rot_angle(Rf.T @ R)) < 0.2


def test_gyro_integration_and_bias():
    t = np.arange(0, 3, 0.005)
    w_true = np.column_stack([0.3 * np.sin(t), np.full_like(t, 0.5), np.zeros_like(t)])
    bias = np.array([0.01, -0.02, 0.005])
    w = w_true + bias
    w[:200] = bias                              # first second: still
    b, s = imu.gyro_bias(t, w, 0.8)
    assert np.allclose(b, bias, atol=1e-6) and s < 1e-6
    R = imu.integrate_rotation(t, w, 1.0, 2.0, b)
    R_ref = np.eye(3)
    for k in range(200, 400):
        R_ref = R_ref @ se3.exp_SO3(0.5 * (w_true[k] + w_true[k + 1]) * 0.005)
    assert np.degrees(se3.rot_angle(R.T @ R_ref)) < 0.01


def test_extrinsic_rotation_recovered():
    rng = np.random.default_rng(3)
    R_cam_imu = se3.exp_SO3([0.3, -1.2, 2.0])
    rv_imu = rng.normal(0, 0.2, (40, 3))
    rv_cam = rv_imu @ R_cam_imu.T + rng.normal(0, 0.002, (40, 3))
    R, info = imu.estimate_R_cam_imu(rv_cam, rv_imu)
    assert np.degrees(se3.rot_angle(R.T @ R_cam_imu)) < 0.5
