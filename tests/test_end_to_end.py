"""SYNTHETIC end-to-end test: rendered video + IMU -> sync -> front end -> 3 modes -> evaluation.

Slow (about 3-5 minutes). Run with:  python -m pytest -m slow
"""

import json

import pytest

from vislam.dataset import load_recording
from vislam.evaluate import evaluate_run
from vislam.pipeline import run
from vislam.synthetic import write_synthetic_dataset
from vislam.sync import check_recording


@pytest.mark.slow
def test_full_pipeline_on_rendered_video(tmp_path):
    run_dir = write_synthetic_dataset(tmp_path, seed=0)
    rec = load_recording(run_dir)
    rep = check_recording(rec)
    assert rep["usable"], rep["problems"]
    assert abs(rep["offset"]["delta_whole_ms"] - 12.0) < 20.0        # true offset 12 ms
    rec.manifest["time_offset_s"] = rep["offset"]["delta_whole_ms"] / 1000
    rec.save_manifest()
    for mode in ("baseline", "slam", "anchored"):
        run(run_dir, mode, progress=lambda f, m: None)
    fe_meta = json.loads((run_dir / "results" / "slam" / "diagnostics.json").read_text())["frontend"]
    assert abs(fe_meta["time_offset_refined_s"] - 0.012) < 0.003
    out = evaluate_run(run_dir, make_plots=True)
    m = out["modes"]
    assert m["slam"]["rmse_m"] < m["baseline"]["rmse_m"]
    assert m["anchored"]["rmse_m"] < 0.10
    assert m["slam"]["marker_err_mean_m"] < 0.10
    assert m["anchored"]["relocalization"]["success"]
    assert out["detection"]["marker_free_intervals"], "the east wall should give a marker-free interval"
    for p in ("plot_topdown.png", "plot_waypoint_errors.png", "plot_marker_timeline.png", "metrics.json"):
        assert (run_dir / "results" / p).exists()
