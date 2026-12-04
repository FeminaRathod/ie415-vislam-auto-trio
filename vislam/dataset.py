"""
dataset.py - the on-disk dataset format, loading, and import from OpenCamera Sensors.

Layout
------
    data/
      calibration/camera.json          intrinsics from tools/calibrate.py
      room/marker_survey.csv           tape-measured marker positions (ground truth)
      runs/<run_name>/
        manifest.yaml                  metadata: experiment, conditions, paths, time offset
        video.mp4
        imu_gyro.csv                   x, y, z (rad/s), timestamp (ns)
        imu_accel.csv                  x, y, z (m/s^2), timestamp (ns)
        frame_timestamps.csv           timestamp (ns), one per video frame
        waypoints.csv                  optional ground truth: name, x, y, z, t_s
        results/                       written by the pipeline

Time
----
All times inside the pipeline are seconds on the CAMERA clock, measured from
the first video frame. IMU samples are moved onto that clock with
    t_cam = t_imu - delta          (delta from the sync check; t_imu = t_cam + delta)
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

NS = 1e-9
VIDEO_EXT = (".mp4", ".MP4", ".3gp", ".mkv", ".mov", ".avi")

MANIFEST_TEMPLATE = {
    "name": "",
    "experiment": "",              # E1 simple | E2 marker-loss | E3 loop | E4 repeat | E5 difficult | calib
    "date": "",
    "operator": "",
    "phone": "",
    "conditions": "",              # lighting, speed, anything unusual
    "route": "",
    "calibration": "../../calibration/camera.json",
    "survey": "../../room/marker_survey.csv",
    "time_offset_s": None,         # filled by the sync check
    "relocalization_map": None,    # E4: path to a markers.json from an earlier run
    "camera_height_m": 1.4,        # phone height above the floor crosses (waypoints without z)
    "notes": "",
    "synthetic": False,            # True ONLY for generated test data
}


# --------------------------------------------------------------------------
# CSV readers (robust to header rows and stray whitespace)
# --------------------------------------------------------------------------
def read_sensor_csv(path: Path, n_values: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Rows `v1..vn, timestamp_ns` -> (t_ns int64 (N,), values float (N, n))."""
    df = pd.read_csv(path, header=None, dtype=str, skipinitialspace=True)
    df = df.iloc[:, : n_values + 1]
    num = df.apply(pd.to_numeric, errors="coerce")
    num = num[num.notna().all(axis=1)]
    if num.shape[1] < n_values + 1 or len(num) == 0:
        raise ValueError(f"{path.name}: expected {n_values + 1} numeric columns")
    t = num.iloc[:, n_values].to_numpy(float).round().astype(np.int64)
    v = num.iloc[:, :n_values].to_numpy(float)
    order = np.argsort(t, kind="stable")
    return t[order], v[order]


def read_frame_timestamps(path: Path) -> np.ndarray:
    df = pd.read_csv(path, header=None, dtype=str, skipinitialspace=True)
    col = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
    return col.to_numpy(float).round().astype(np.int64)


# --------------------------------------------------------------------------
# Calibration and survey
# --------------------------------------------------------------------------
@dataclass
class Calibration:
    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]          # (width, height)
    rms_px: float | None = None
    meta: dict = field(default_factory=dict)

    def scaled(self, width: int) -> "Calibration":
        """Intrinsics for an image resized to `width` (same aspect ratio)."""
        s = width / self.image_size[0]
        K = self.K.copy()
        K[0, :] *= s
        K[1, :] *= s
        K[2, 2] = 1.0
        return Calibration(K, self.dist.copy(), (width, round(self.image_size[1] * s)), self.rms_px, self.meta)

    def save(self, path: Path) -> None:
        d = {"K": self.K.tolist(), "dist": self.dist.ravel().tolist(),
             "image_size": list(self.image_size), "rms_px": self.rms_px, **self.meta}
        Path(path).write_text(json.dumps(d, indent=2))

    @staticmethod
    def load(path: Path) -> "Calibration":
        d = json.loads(Path(path).read_text())
        meta = {k: v for k, v in d.items() if k not in ("K", "dist", "image_size", "rms_px")}
        return Calibration(np.array(d["K"], float), np.array(d["dist"], float),
                           tuple(d["image_size"]), d.get("rms_px"), meta)


def load_survey(path: Path) -> pd.DataFrame:
    """marker_survey.csv: id, size_m, x, y, z, nx, ny, nz, wall, notes."""
    df = pd.read_csv(path, comment="#", skipinitialspace=True)
    df.columns = [c.strip().lower() for c in df.columns]
    need = {"id", "size_m", "x", "y", "z", "nx", "ny", "nz"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df["id"] = df["id"].astype(int)
    return df


def load_waypoints(path: Path) -> pd.DataFrame:
    """waypoints.csv: name, x, y, [z], t_s, [yaw_deg]
    t_s = camera time (s from first frame) while standing on the cross. Leave z blank to score
    horizontal error only (the phone's exact height is rarely known)."""
    df = pd.read_csv(path, comment="#", skipinitialspace=True)
    df.columns = [c.strip().lower() for c in df.columns]
    need = {"name", "x", "y", "t_s"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if "z" not in df.columns:
        df["z"] = np.nan
    return df.dropna(subset=["t_s"]).sort_values("t_s").reset_index(drop=True)


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------
@dataclass
class Recording:
    folder: Path
    manifest: dict
    video: Path
    t_frames_ns: np.ndarray
    t_gyro_ns: np.ndarray
    gyro: np.ndarray
    t_accel_ns: np.ndarray
    accel: np.ndarray

    @property
    def name(self) -> str:
        return self.manifest.get("name") or self.folder.name

    @property
    def t0_ns(self) -> int:
        return int(self.t_frames_ns[0])

    def frame_times_s(self) -> np.ndarray:
        return (self.t_frames_ns - self.t0_ns) * NS

    def imu_times_s(self, t_ns: np.ndarray, delta_s: float) -> np.ndarray:
        """IMU timestamps on the camera clock: t_cam = t_imu - delta."""
        return (t_ns - self.t0_ns) * NS - delta_s

    def resolve(self, key: str) -> Path | None:
        rel = self.manifest.get(key)
        if not rel:
            return None
        p = Path(rel)
        return p if p.is_absolute() else (self.folder / p).resolve()

    def calibration(self) -> Calibration | None:
        p = self.resolve("calibration")
        return Calibration.load(p) if p and p.exists() else None

    def survey(self) -> pd.DataFrame | None:
        p = self.resolve("survey")
        return load_survey(p) if p and p.exists() else None

    def waypoints(self) -> pd.DataFrame | None:
        p = self.folder / "waypoints.csv"
        return load_waypoints(p) if p.exists() else None

    def results_dir(self, mode: str | None = None) -> Path:
        d = self.folder / "results" / (mode or "")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_manifest(self) -> None:
        with open(self.folder / "manifest.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(self.manifest, f, sort_keys=False)


def _find(folder: Path, *suffixes: str) -> Path | None:
    for s in suffixes:
        hits = sorted(folder.glob(f"*{s}"))
        if hits:
            return hits[0]
    return None


def load_recording(folder: str | Path) -> Recording:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"not a folder: {folder}")
    manifest = dict(MANIFEST_TEMPLATE)
    mpath = folder / "manifest.yaml"
    if mpath.exists():
        with open(mpath, encoding="utf-8") as f:
            manifest.update(yaml.safe_load(f) or {})
    gyro_p = _find(folder, "_gyro.csv")
    accel_p = _find(folder, "_accel.csv")
    frames_p = _find(folder, "_timestamps.csv")
    videos = [p for p in sorted(folder.iterdir()) if p.suffix in VIDEO_EXT]
    missing = [n for n, p in (("gyro csv", gyro_p), ("accel csv", accel_p),
                              ("frame timestamps csv", frames_p)) if p is None]
    if not videos:
        missing.append("video")
    if missing:
        raise FileNotFoundError(f"{folder}: missing {', '.join(missing)}")
    t_g, g = read_sensor_csv(gyro_p)
    t_a, a = read_sensor_csv(accel_p)
    t_f = read_frame_timestamps(frames_p)
    return Recording(folder, manifest, videos[0], t_f, t_g, g, t_a, a)


def import_opencamera(src_csv_folder: str | Path, dst_runs_root: str | Path, run_name: str,
                      video: str | Path | None = None, **manifest_fields) -> Path:
    """Copy one OpenCamera Sensors recording into data/runs/<run_name>/ with standard names."""
    src = Path(src_csv_folder)
    dst = Path(dst_runs_root) / run_name
    if dst.exists():
        raise FileExistsError(f"{dst} already exists; choose another run name")
    gyro, accel, frames = _find(src, "_gyro.csv"), _find(src, "_accel.csv"), _find(src, "_timestamps.csv")
    if not (gyro and accel and frames):
        raise FileNotFoundError(f"{src}: expected *_gyro.csv, *_accel.csv, *_timestamps.csv")
    if video is None:
        prefix = gyro.name.replace("_gyro.csv", "")
        cands = [p for base in (src, src.parent) for p in sorted(base.iterdir())
                 if p.suffix in VIDEO_EXT and (p.stem == prefix or base == src)]
        if not cands:
            raise FileNotFoundError("video not found next to the CSV folder; pass video=")
        video = cands[0]
    video = Path(video)
    dst.mkdir(parents=True)
    shutil.copy2(video, dst / f"video{video.suffix.lower()}")
    shutil.copy2(gyro, dst / "imu_gyro.csv")
    shutil.copy2(accel, dst / "imu_accel.csv")
    shutil.copy2(frames, dst / "frame_timestamps.csv")
    man = dict(MANIFEST_TEMPLATE, name=run_name, source=str(src), **manifest_fields)
    with open(dst / "manifest.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(man, f, sort_keys=False)
    return dst
