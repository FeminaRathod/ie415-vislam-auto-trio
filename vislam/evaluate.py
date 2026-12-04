"""
evaluate.py - quantitative evaluation of one run against its ground truth.

    python -m vislam.evaluate data/runs/E3_run1

Ground truth (all tape-measured in the room frame):
    room/marker_survey.csv   marker centre positions + facing normals
    <run>/waypoints.csv      floor crosses: name, x, y, z, t_s (camera time standing on the cross)
                             optional column yaw_deg (direction the camera faced)

Alignment, stated per mode because it decides whether a comparison is fair:
    baseline   Sim(3) (scale, rotation, translation) fitted to the waypoints: the baseline's
               BEST case, since monocular scale is unobservable without markers.
    slam       SE(3) (no scale) fitted on estimated vs surveyed MARKER positions - independent
               of the waypoints being scored. Fallback: SE(3) on waypoints.
    anchored   none - the map is already in the room frame.
Every mode additionally reports the Sim(3) scale it would need (1.0 = metrically correct).

Metrics (p = position):
    e_p(k)        = || p_est(t_k) - p_gt(k) ||_2                        waypoint error
    RMSE          = sqrt(mean_k e_p(k)^2)
    endpoint      = e_p(last waypoint)
    drift / metre = endpoint / L,  L = sum_k || p_gt(k+1) - p_gt(k) ||    (surveyed path length)
    heading error = |wrap(yaw_est - yaw_gt)|          (if yaw_deg given)
    marker error  = || p_marker_est - p_marker_survey ||
    revisit gap   = distance between the marker position implied by the first visit and by
                    each later visit (T_W_C(t) Z): the loop-closure discrepancy
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import mapio, se3
from .config import load_config
from .dataset import load_recording
from .pipeline import read_trajectory, write_trajectory

MODES = ("baseline", "slam", "anchored")


def _yaw(T):
    z = T[:3, 2]
    return float(np.degrees(np.arctan2(z[1], z[0])))


def _apply(s, R, t, T):
    out = T.copy()
    out[:3, :3] = R @ T[:3, :3]
    out[:3, 3] = s * R @ T[:3, 3] + t
    return out


def _visits(times, gap):
    groups, cur = [], [0]
    for i in range(1, len(times)):
        if times[i] - times[i - 1] > gap:
            groups.append(cur)
            cur = []
        cur.append(i)
    groups.append(cur)
    return groups


def gaps_without_markers(frame_t, det, min_s=2.0):
    seen = det > 0
    out, start = [], None
    for k in range(len(seen)):
        if not seen[k] and start is None:
            start = k
        if (seen[k] or k == len(seen) - 1) and start is not None:
            end = k
            dur = float(frame_t[end] - frame_t[start])
            if dur >= min_s:
                out.append({"t_start": round(float(frame_t[start]), 2), "t_end": round(float(frame_t[end]), 2),
                            "duration_s": round(dur, 2)})
            start = None
    return out


def evaluate_run(run_dir, cfg=None, modes=MODES, make_plots=True) -> dict:
    cfg = cfg or load_config()
    rec = load_recording(run_dir)
    survey = rec.survey()
    wp = rec.waypoints()
    res_root = rec.folder / "results"
    fe = None
    if (res_root / "frontend.pkl").exists():
        with open(res_root / "frontend.pkl", "rb") as f:
            fe = pickle.load(f)
    out = {"run": rec.name, "experiment": rec.manifest.get("experiment"),
           "synthetic": bool(rec.manifest.get("synthetic")), "modes": {}}
    if fe is not None:
        n = len(fe.det_per_frame)
        ids = pd.Series([o.marker_id for o in fe.observations])
        out["detection"] = {"frames": int(n), "frames_with_detection": int((fe.det_per_frame > 0).sum()),
                            "detection_rate": round(float((fe.det_per_frame > 0).mean()), 4) if n else None,
                            "mean_detections_per_frame": round(float(fe.det_per_frame.mean()), 3) if n else None,
                            "ambiguous_fraction": round(float(np.mean([o.ambiguous for o in fe.observations])), 4)
                            if fe.observations else None,
                            "mean_reproj_px": round(float(np.mean([o.reproj_px for o in fe.observations])), 3)
                            if fe.observations else None,
                            "per_marker": ids.value_counts().sort_index().to_dict() if len(ids) else {},
                            "marker_free_intervals": gaps_without_markers(fe.frame_t, fe.det_per_frame)}
    survey_pos = {int(r.id): np.array([r.x, r.y, r.z]) for _, r in survey.iterrows()} if survey is not None else {}
    traj_plot = {}
    for mode in modes:
        d = res_root / mode
        if not (d / "trajectory.csv").exists():
            continue
        t, T = read_trajectory(d / "trajectory.csv")
        mk = mapio.load(d / "markers.json")
        mpos = {m: P[:3, 3] for m, P in mapio.poses(mk).items()}
        diag = json.loads((d / "diagnostics.json").read_text()) if (d / "diagnostics.json").exists() else {}
        m: dict = {"keyframes": int(len(t))}
        # ---------------- alignment
        s, R, tr, how = 1.0, np.eye(3), np.zeros(3), "none (map in room frame)"
        est_wp = None
        horizontal_only = False
        if wp is not None and len(wp):
            est_wp = np.array([se3.interpolate_pose(tq, t, list(T))[:3, 3] for tq in wp.t_s])
            gt_wp = wp[["x", "y", "z"]].to_numpy(float)
            if np.isnan(gt_wp[:, 2]).any():      # height not measured: phone held at camera_height_m
                horizontal_only = True
                gt_wp[:, 2] = float(rec.manifest.get("camera_height_m") or 1.4)
        if mode == "baseline":
            if est_wp is not None and len(wp) >= 3:
                s, R, tr = se3.umeyama(est_wp, gt_wp, with_scale=True)
                how = "Sim(3) on waypoints (baseline best case)"
            else:
                how = "none (fewer than 3 waypoints)"
        elif mode == "slam":
            common = [k for k in mpos if k in survey_pos]
            if len(common) >= 3:
                s, R, tr = se3.umeyama(np.array([mpos[k] for k in common]),
                                       np.array([survey_pos[k] for k in common]), with_scale=False)
                how = f"SE(3) on {len(common)} surveyed markers"
            elif est_wp is not None and len(wp) >= 3:
                s, R, tr = se3.umeyama(est_wp, gt_wp, with_scale=False)
                how = "SE(3) on waypoints (too few surveyed markers)"
            else:
                how = "none"
            if how.startswith("SE(3)"):
                T_room_world = se3.make_T(R, tr)
                room_map = dict(mk, frame="room", source=mk["source"] + f", aligned to room by {how}")
                for e in room_map["markers"]:
                    e["T_world_marker"] = (T_room_world @ np.array(e["T_world_marker"])).tolist()
                mapio.save(room_map, d / "markers_room.json")
        m["alignment"] = how
        m["alignment_scale"] = round(float(s), 4)
        Ta = np.array([_apply(s, R, tr, Tk) for Tk in T])
        traj_plot[mode] = Ta
        write_trajectory(d / "trajectory_room.csv", t, Ta)         # room frame, after the alignment above
        # ---------------- waypoints
        if est_wp is not None:
            est_a = (s * (R @ est_wp.T)).T + tr
            dims = slice(0, 2) if horizontal_only else slice(0, 3)
            e = np.linalg.norm((est_a - gt_wp)[:, dims], axis=1)
            m["error_dims"] = "horizontal (x, y)" if horizontal_only else "3D"
            L = float(np.sum(np.linalg.norm(np.diff(gt_wp, axis=0), axis=1)))
            m["waypoints"] = [{"name": n, "t_s": float(tt), "err_m": round(float(x), 4)}
                              for n, tt, x in zip(wp.name, wp.t_s, e)]
            m["rmse_m"] = round(float(np.sqrt(np.mean(e ** 2))), 4)
            m["mean_err_m"] = round(float(e.mean()), 4)
            m["max_err_m"] = round(float(e.max()), 4)
            m["endpoint_err_m"] = round(float(e[-1]), 4)
            m["path_length_m"] = round(L, 3)
            m["drift_per_m"] = round(float(e[-1] / L), 4) if L > 0 else None
            if len(wp) >= 3:
                s2, _, _ = se3.umeyama(est_wp, gt_wp, with_scale=True)
                m["sim3_scale_needed"] = round(float(s2), 4)
            if "yaw_deg" in wp.columns and wp.yaw_deg.notna().any():
                yerr = []
                for tq, yg in zip(wp.t_s, wp.yaw_deg):
                    if pd.isna(yg):
                        continue
                    Te = _apply(s, R, tr, se3.interpolate_pose(tq, t, list(T)))
                    yerr.append(abs((_yaw(Te) - yg + 180) % 360 - 180))
                m["heading_err_deg_mean"] = round(float(np.mean(yerr)), 3)
                m["heading_err_deg_max"] = round(float(np.max(yerr)), 3)
        # ---------------- markers vs survey
        anchored_on_survey = mode == "anchored" and diag.get("map_source") == "survey"
        if survey_pos and not anchored_on_survey:
            errs = {}
            for k, p in mpos.items():
                if k in survey_pos:
                    errs[k] = round(float(np.linalg.norm(s * R @ p + tr - survey_pos[k])), 4)
            if errs:
                m["marker_err_m"] = errs
                m["marker_err_mean_m"] = round(float(np.mean(list(errs.values()))), 4)
        # ---------------- loop closure: re-visit discrepancy
        if fe is not None and fe.observations:
            gap = float(cfg["evaluation"]["revisit_gap_s"])
            rv = {}
            obs_by = {}
            for o in fe.observations:
                obs_by.setdefault(o.marker_id, []).append(o)
            for k, lst in obs_by.items():
                lst.sort(key=lambda o: o.t)
                vis = _visits([o.t for o in lst], gap)
                if len(vis) < 2:
                    continue
                cents = []
                for v in vis:
                    pts = [(se3.interpolate_pose(lst[i].t, t, list(Ta)) @ lst[i].T_cam_marker)[:3, 3] for i in v]
                    cents.append(np.median(pts, axis=0))
                rv[k] = round(float(max(np.linalg.norm(c - cents[0]) for c in cents[1:])), 4)
            if rv:
                m["revisit_discrepancy_m"] = rv
                m["revisit_discrepancy_max_m"] = max(rv.values())
        try:
            ob = pd.read_csv(d / "observations.csv")
        except (FileNotFoundError, pd.errors.EmptyDataError):
            ob = pd.DataFrame()
        if True:
            if len(ob):
                used = ob[ob.used]
                m["marker_residual_trans_m_mean"] = round(float(used.trans_err_m.mean()), 4) if len(used) else None
                m["marker_residual_rot_deg_mean"] = round(float(used.rot_err_deg.mean()), 3) if len(used) else None
                m["marker_observations_rejected"] = int((~ob.used).sum())
        # ---------------- relocalisation (anchored = map reuse)
        if mode == "anchored" and fe is not None:
            mapped = set(mpos) if diag.get("map_source") else set()
            hits = sorted({o.t for o in fe.observations if o.marker_id in mapped})
            m["relocalization"] = {
                "map_source": diag.get("map_source"),
                "map_markers": len(mapped),
                "map_markers_recognised": len({o.marker_id for o in fe.observations if o.marker_id in mapped}),
                "time_to_first_mapped_marker_s": round(float(hits[0]), 3) if hits else None,
                "success": bool(hits)}
        g = diag.get("graph", {})
        m["runtime_s"] = diag.get("total_runtime_s")
        m["optimiser_converged"] = g.get("success")
        m["outliers_dropped"] = len(g.get("outliers_dropped", []))
        out["modes"][mode] = m
    (res_root / "metrics.json").write_text(json.dumps(out, indent=2, default=str))
    rows = []
    for mode, m in out["modes"].items():
        rows.append({"run": rec.name, "experiment": out["experiment"], "mode": mode,
                     **{k: m.get(k) for k in ("rmse_m", "mean_err_m", "max_err_m", "endpoint_err_m",
                                              "drift_per_m", "heading_err_deg_mean", "marker_err_mean_m",
                                              "revisit_discrepancy_max_m", "alignment_scale",
                                              "sim3_scale_needed", "runtime_s", "alignment")}})
    pd.DataFrame(rows).to_csv(res_root / "metrics_table.csv", index=False)
    if make_plots:
        plot_run(rec, out, traj_plot, survey, wp, fe, res_root)
    return out


def plot_run(rec, out, traj, survey, wp, fe, res_root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"baseline": "#9a9a9a", "slam": "#1f6fd1", "anchored": "#d1701f"}
    tag = " [SYNTHETIC]" if out["synthetic"] else ""
    fig, ax = plt.subplots(figsize=(8, 7))
    for mode, Ta in traj.items():
        ax.plot(Ta[:, 0, 3], Ta[:, 1, 3], color=colors[mode], lw=1.6, label=f"{mode} ({out['modes'][mode]['alignment']})")
    if survey is not None:
        ax.scatter(survey.x, survey.y, marker="s", s=60, c="k", label="markers (survey)", zorder=5)
        for _, r in survey.iterrows():
            ax.annotate(str(int(r.id)), (r.x, r.y), textcoords="offset points", xytext=(5, 5))
            ax.arrow(r.x, r.y, 0.3 * r.nx, 0.3 * r.ny, head_width=0.06, color="k")
    if wp is not None:
        ax.scatter(wp.x, wp.y, marker="x", s=80, c="crimson", label="waypoints (tape)", zorder=6)
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"{rec.name}: trajectory, top view{tag}")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout(); fig.savefig(res_root / "plot_topdown.png", dpi=140); plt.close(fig)
    if wp is not None and any("waypoints" in m for m in out["modes"].values()):
        fig, ax = plt.subplots(figsize=(9, 4))
        names = list(wp.name)
        x = np.arange(len(names))
        modes = [m for m in out["modes"] if "waypoints" in out["modes"][m]]
        w = 0.8 / max(len(modes), 1)
        for i, mode in enumerate(modes):
            ax.bar(x + i * w, [p["err_m"] for p in out["modes"][mode]["waypoints"]], w, color=colors[mode], label=mode)
        ax.set_xticks(x + w * (len(modes) - 1) / 2, names); ax.set_ylabel("position error (m)")
        ax.set_title(f"{rec.name}: error at each surveyed waypoint{tag}"); ax.legend(); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(res_root / "plot_waypoint_errors.png", dpi=140); plt.close(fig)
    if fe is not None and fe.observations:
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ids = sorted({o.marker_id for o in fe.observations})
        for o in fe.observations:
            ax.plot(o.t, ids.index(o.marker_id), "|", color="#e07b00" if o.ambiguous else "#1f6fd1", ms=8)
        for gp in out.get("detection", {}).get("marker_free_intervals", []):
            ax.axvspan(gp["t_start"], gp["t_end"], color="0.85", zorder=0)
        ax.set_yticks(range(len(ids)), [f"id {i}" for i in ids]); ax.set_xlabel("camera time (s)")
        ax.set_title(f"{rec.name}: marker detections over time (grey = no marker visible){tag}")
        fig.tight_layout(); fig.savefig(res_root / "plot_marker_timeline.png", dpi=140); plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate one run against its ground truth.")
    ap.add_argument("run_dir")
    a = ap.parse_args(argv)
    out = evaluate_run(a.run_dir)
    print(json.dumps({k: v for k, v in out.items() if k != "detection"}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
