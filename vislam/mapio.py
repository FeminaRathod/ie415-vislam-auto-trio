"""
mapio.py - persistent marker maps.

A map is JSON:
    {"frame": "room" | "slam:<run>",  "created": ..., "source": ...,
     "markers": [{"id", "size_m", "T_world_marker" (4x4), "sigma_pos_m", "n_obs", "fixed"}]}

Three ways to get a map:
  * from_survey(): tape-measured positions + wall normals -> full poses, in the room frame
  * a 'slam' run's estimate (its own arbitrary world frame), optionally
  * transformed into the room frame with the rigid alignment found during evaluation,
    so a later 'anchored' run (Experiment 4, repeat run) localises directly in room coordinates.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import se3


def marker_pose_from_survey(pos, normal, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Marker mounted upright on a wall: z_M = outward face normal, y_M = up (projected), x_M = y x z."""
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    u = np.asarray(up, float) - (np.asarray(up, float) @ n) * n
    if np.linalg.norm(u) < 1e-6:          # marker on floor / ceiling: pick any in-plane 'up'
        u = np.array([0.0, 1.0, 0.0]) - n[1] * n
    u /= np.linalg.norm(u)
    x = np.cross(u, n)
    return se3.make_T(np.column_stack([x, u, n]), pos)


def from_survey(survey: pd.DataFrame) -> dict:
    markers = []
    for _, r in survey.iterrows():
        T = marker_pose_from_survey([r.x, r.y, r.z], [r.nx, r.ny, r.nz])
        markers.append({"id": int(r.id), "size_m": float(r.size_m), "T_world_marker": T.tolist(),
                        "sigma_pos_m": None, "n_obs": None, "fixed": True})
    return {"frame": "room", "created": dt.datetime.now().isoformat(timespec="seconds"),
            "source": "survey", "markers": markers}


def from_result(res, sizes: dict[int, float], frame: str, source: str, T_room_world=None) -> dict:
    markers = []
    for m in sorted(res.markers):
        T = res.markers[m] if T_room_world is None else T_room_world @ res.markers[m]
        markers.append({"id": int(m), "size_m": float(sizes.get(m, 0.0)) or None, "T_world_marker": T.tolist(),
                        "sigma_pos_m": res.marker_sigma_pos.get(m), "n_obs": res.marker_nobs.get(m),
                        "fixed": bool(res.marker_fixed.get(m, False))})
    return {"frame": frame, "created": dt.datetime.now().isoformat(timespec="seconds"),
            "source": source, "markers": markers}


def save(map_: dict, path) -> None:
    Path(path).write_text(json.dumps(map_, indent=2))


def load(path) -> dict:
    return json.loads(Path(path).read_text())


def poses(map_: dict) -> dict[int, np.ndarray]:
    return {int(m["id"]): np.array(m["T_world_marker"], float) for m in map_["markers"]}


def sizes(map_: dict) -> dict[int, float]:
    return {int(m["id"]): float(m["size_m"]) for m in map_["markers"] if m.get("size_m")}
