"""
pipeline.py - one command from a recording folder to a trajectory and a marker map.

    python -m vislam.pipeline data/runs/E1_run1 --mode slam
    python -m vislam.pipeline data/runs/E4_run1 --mode anchored --map data/runs/E1_run1/results/slam/markers_room.json

Modes (all use the SAME cached front end, so they differ only in the graph):
    baseline  visual-inertial odometry, no marker factors            -> requirement 11 baseline
    slam      markers are unknown landmarks estimated with the poses  -> mapping, loop closure
    anchored  markers fixed from a saved map or the survey            -> relocalisation (map reuse)

Outputs in <run>/results/<mode>/:
    trajectory.csv     t, x, y, z, qx, qy, qz, qw   (keyframes; T_world_cam)
    markers.json       marker map (this run's world frame)
    observations.csv   per marker observation: residual at the solution, used / rejected
    diagnostics.json   front-end and optimiser summary
    config_used.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from . import mapio
from .config import load_config, save_config
from .dataset import load_recording
from .frontend import run_frontend
from .graph import MODES, optimise


def write_trajectory(path, t, poses):
    q = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    df = pd.DataFrame({"t": t, "x": poses[:, 0, 3], "y": poses[:, 1, 3], "z": poses[:, 2, 3],
                       "qx": q[:, 0], "qy": q[:, 1], "qz": q[:, 2], "qw": q[:, 3]})
    df.to_csv(path, index=False, float_format="%.6f")


def read_trajectory(path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    R = Rotation.from_quat(df[["qx", "qy", "qz", "qw"]].to_numpy()).as_matrix()
    T = np.tile(np.eye(4), (len(df), 1, 1))
    T[:, :3, :3] = R
    T[:, :3, 3] = df[["x", "y", "z"]].to_numpy()
    return df["t"].to_numpy(), T


def run(run_dir, mode: str, cfg: dict | None = None, map_path=None, progress=None, use_cache=True) -> dict:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    cfg = cfg or load_config()
    say = progress or (lambda f, m: print(f"[{f * 100:5.1f}%] {m}"))
    t0 = time.perf_counter()
    rec = load_recording(run_dir)
    calib = rec.calibration()
    if calib is None:
        raise FileNotFoundError(f"no calibration: set 'calibration' in {rec.folder / 'manifest.yaml'}")
    survey = rec.survey()
    sizes = {int(r.id): float(r.size_m) for _, r in survey.iterrows()} if survey is not None else {}

    fixed = None
    if mode == "anchored":
        mp = map_path or rec.manifest.get("relocalization_map")
        if mp:
            mp = Path(mp) if Path(mp).is_absolute() else (rec.folder / mp).resolve() \
                if not Path(mp).exists() else Path(mp)
            m = mapio.load(mp)
            map_source = str(mp)
        elif survey is not None:
            m = mapio.from_survey(survey)
            map_source = "survey"
        else:
            raise FileNotFoundError("anchored mode needs --map or a survey")
        fixed = mapio.poses(m)
        sizes = {**mapio.sizes(m), **sizes}

    def fe_progress(f, msg):
        say(0.7 * f, msg)

    fe = run_frontend(rec, calib, cfg, sizes, progress=fe_progress, use_cache=use_cache)
    say(0.72, f"front end: {len(fe.kf_t)} keyframes, {len(fe.observations)} marker detections")
    res = optimise(fe, cfg, mode, fixed_markers=fixed, progress=lambda f, m: say(0.72 + 0.25 * f, m))

    out = rec.results_dir(mode)
    write_trajectory(out / "trajectory.csv", res.kf_t, res.poses)
    frame = "room" if mode == "anchored" else f"{mode}:{rec.name}"
    mapio.save(mapio.from_result(res, sizes, frame, f"{mode} run {rec.name}"), out / "markers.json")
    cols = ["t", "kf", "id", "dist_m", "trans_err_m", "rot_err_deg", "ambiguous", "used"]
    pd.DataFrame(res.obs_table, columns=cols).to_csv(out / "observations.csv", index=False, float_format="%.5f")
    diag = {"run": rec.name, "mode": mode, "synthetic": bool(rec.manifest.get("synthetic")),
            "map_source": map_source if mode == "anchored" else None,
            "frontend": {k: v for k, v in fe.meta.items() if k != "cache_key"},
            "frames": int(len(fe.frame_t)), "frames_with_detection": int((fe.det_per_frame > 0).sum()),
            "detections_total": int(len(fe.observations)),
            "detections_per_marker": pd.Series([o.marker_id for o in fe.observations]).value_counts()
            .sort_index().to_dict() if fe.observations else {},
            "graph": res.summary, "total_runtime_s": round(time.perf_counter() - t0, 2)}
    (out / "diagnostics.json").write_text(json.dumps(diag, indent=2, default=lambda o: o.tolist()
                                                     if hasattr(o, "tolist") else str(o)))
    save_config(cfg, out / "config_used.yaml")
    say(1.0, f"done: {mode} in {diag['total_runtime_s']} s -> {out}")
    return {"result": res, "frontend": fe, "diagnostics": diag, "out": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the IE415 visual-inertial SLAM pipeline on one recording.")
    ap.add_argument("run_dir")
    ap.add_argument("--mode", choices=MODES + ("all",), default="all")
    ap.add_argument("--map", help="marker map JSON for anchored mode (default: manifest, else survey)")
    ap.add_argument("--config", help="YAML file overriding config/default.yaml")
    ap.add_argument("--no-cache", action="store_true", help="recompute the front end")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    modes = MODES if a.mode == "all" else (a.mode,)
    for m in modes:
        try:
            run(a.run_dir, m, cfg, a.map, use_cache=not a.no_cache)
        except FileNotFoundError as e:
            print(f"[skip {m}] {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
