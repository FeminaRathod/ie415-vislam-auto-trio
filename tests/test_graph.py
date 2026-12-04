"""Back end on SYNTHETIC measurement-level data: markers must make the estimate metric and consistent."""

import numpy as np
import pytest

from vislam import mapio, se3
from vislam.config import load_config
from vislam.graph import optimise
from vislam.synthetic import room_markers, synthetic_frontend


@pytest.fixture(scope="module")
def world():
    # direction noise 0.5 deg: conservative vs the ~0.2 deg the gyro-aided front end achieves on rendered video
    fe, walk, markers = synthetic_frontend(seed=4, kf_dt=0.4, outlier_rate=0.03, dir_noise_deg=0.5)
    truth = np.array([walk.pose(t)[:3, 3] for t in fe.kf_t])
    return fe, walk, markers, truth


def _rmse(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def test_anchored_is_metric_and_accurate(world):
    fe, walk, markers, truth = world
    res = optimise(fe, load_config(), "anchored", fixed_markers={m: T for m, T, _, _ in markers})
    assert _rmse(res.poses[:, :3, 3], truth) < 0.12
    assert len(res.summary["outliers_dropped"]) >= 1          # injected outliers are caught


def test_slam_beats_best_case_baseline(world):
    fe, walk, markers, truth = world
    cfg = load_config()
    gt = {m: T[:3, 3] for m, T, _, _ in markers}
    base = optimise(fe, cfg, "baseline")
    s, R, t = se3.umeyama(base.poses[:, :3, 3], truth, with_scale=True)       # generous to baseline
    e_base = _rmse((s * base.poses[:, :3, 3] @ R.T) + t, truth)
    slam = optimise(fe, cfg, "slam")
    ids = sorted(slam.markers)
    s2, R2, t2 = se3.umeyama(np.array([slam.markers[m][:3, 3] for m in ids]), np.array([gt[m] for m in ids]), False)
    e_slam = _rmse(slam.poses[:, :3, 3] @ R2.T + t2, truth)
    assert e_slam < e_base, (e_slam, e_base)
    marker_err = [np.linalg.norm(R2 @ slam.markers[m][:3, 3] + t2 - gt[m]) for m in ids]
    assert np.mean(marker_err) < 0.25


def test_survey_map_roundtrip(tmp_path):
    import pandas as pd
    rows = [{"id": m, "size_m": L, "x": T[0, 3], "y": T[1, 3], "z": T[2, 3], "nx": T[0, 2], "ny": T[1, 2],
             "nz": T[2, 2]} for m, T, L, _ in room_markers()]
    mp = mapio.from_survey(pd.DataFrame(rows))
    mapio.save(mp, tmp_path / "m.json")
    back = mapio.poses(mapio.load(tmp_path / "m.json"))
    for m, T, _, _ in room_markers():
        assert np.allclose(back[m], T, atol=1e-9)        # upright wall marker reconstructed exactly
