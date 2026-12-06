"""
IE415 Visual-Inertial SLAM - user interface (The Auto Trio).

    streamlit run app.py

Acquisition happens on the phone (OpenCamera Sensors: start / stop recording there).
This app imports recordings, checks sensors and synchronisation, shows marker
detections, runs the estimator in each mode, and shows the trajectory, the marker
map and the metrics. Everything it displays is read from the files the pipeline
writes - it never draws an illustrative trajectory.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.spatial.transform import Rotation

from vislam import mapio
from vislam.config import load_config
from vislam.dataset import Calibration, import_opencamera, load_recording
from vislam.evaluate import evaluate_run
from vislam.markers import MarkerDetector, draw
from vislam.pipeline import read_trajectory, run
from vislam.sync import check_recording, plot_check, public

st.set_page_config(page_title="IE415 VI-SLAM", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 2.1rem; max-width: 1500px;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  [data-testid="stSidebar"] {border-right: 1px solid rgba(244,240,230,.12);}
  [data-testid="stSidebar"] h1 {font-size: 1.3rem; margin-bottom: .15rem;}
  .stTabs [data-baseweb="tab-list"] {gap: 1.7rem;
      border-bottom: 1px solid rgba(244,240,230,.14);}
  .stTabs [data-baseweb="tab"] {padding: .45rem 0; font-weight: 500;}
  [data-testid="stMetricValue"] {font-size: 1.55rem;}
  div[data-testid="stExpander"] details {
      border: 1px solid rgba(244,240,230,.14); border-radius: 6px;}
</style>
""", unsafe_allow_html=True)
MODE_COLOR = {"baseline": "#8c8c8c", "slam": "#1f6fd1", "anchored": "#d1701f"}
MODE_HELP = {
    "baseline": "visual-inertial odometry only, no marker factors (the comparison baseline)",
    "slam": "markers are unknown landmarks, estimated together with the trajectory",
    "anchored": "markers fixed from a saved map or the survey (relocalisation / map reuse)",
}

# ---------------------------------------------------------------- sidebar
st.sidebar.title("IE415 VI-SLAM")
st.sidebar.caption("Visual-inertial SLAM with fiducial landmark anchors - The Auto Trio")
root = Path(st.sidebar.text_input("Data folder", value="data"))
runs_dir = root / "runs"
runs = sorted([p.name for p in runs_dir.iterdir() if p.is_dir()]) if runs_dir.exists() else []

with st.sidebar.expander("Import a recording from the phone"):
    st.caption("Copy the OpenCamera Sensors folder (DCIM/OpenCamera/<date>) to the laptop first.")
    src = st.text_input("Folder with *_gyro.csv, *_accel.csv, *_timestamps.csv")
    vid = st.text_input("Video file (blank = look next to the CSVs)")
    new_name = st.text_input("Run name", placeholder="E1_simple_run1")
    exp = st.selectbox("Experiment", ["E1 simple", "E2 marker-loss", "E3 closed-loop", "E4 repeat run",
                                      "E5 difficult", "calib", "other"])
    cond = st.text_input("Conditions (lighting, speed, anything unusual)")
    if st.button("Import"):
        try:
            p = import_opencamera(src, runs_dir, new_name, video=vid or None, experiment=exp.split()[0],
                                  conditions=cond)
            st.success(f"Imported to {p}")
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(str(e))

if not runs:
    st.info(f"No runs in {runs_dir.resolve()}. Import a recording (sidebar), or point the data folder "
            "at the synthetic test set (python tools/make_synthetic_dataset.py --out data_synthetic).")
    st.stop()

run_name = st.sidebar.selectbox("Run", runs)
run_dir = runs_dir / run_name
try:
    rec = load_recording(run_dir)
except Exception as e:  # noqa: BLE001
    st.error(f"Cannot load {run_dir}: {e}")
    st.stop()
cfg = load_config()
calib = rec.calibration()
survey = rec.survey()

def status_row(ok, label, detail):
    colour = "#58A6A3" if ok else "#D4712A"
    st.sidebar.markdown(
        f"<div style='display:flex;align-items:baseline;gap:.5rem;margin:.2rem 0'>"
        f"<span style='color:{colour};font-size:.65rem'>&#9679;</span>"
        f"<span style='font-size:.87rem'>{label}"
        f"<span style='color:#7E8795'> &middot; {detail}</span></span></div>",
        unsafe_allow_html=True)

st.sidebar.markdown("**Pipeline status**")
status_row(bool(calib), "Calibration",
           f"RMS {calib.rms_px:.3f} px" if calib and calib.rms_px is not None else "missing")
status_row(survey is not None, "Marker survey",
           f"{len(survey)} markers" if survey is not None else "missing")
status_row(rec.waypoints() is not None, "Ground truth",
           "waypoints loaded" if rec.waypoints() is not None else "none")
off = rec.manifest.get("time_offset_s")
status_row(off is not None, "Camera-IMU offset",
           f"{off * 1e3:.1f} ms" if off is not None else "not checked")

if rec.manifest.get("synthetic"):
    st.warning("SYNTHETIC TEST DATA - generated by the software, not recorded. "
               "Use it to check the pipeline; never report these numbers as experimental results.")

tabs = st.tabs(["Dataset & sensors", "Markers", "Process", "Trajectory & map",
                "Metrics & export", "Compare all runs", "Replay"])

# ------------------------------------------------------------- dataset tab
with tabs[0]:
    st.subheader(f"Run: {rec.name}")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Manifest**")
        st.json({k: v for k, v in rec.manifest.items() if v not in (None, "")})
    with c2:
        cap = cv2.VideoCapture(str(rec.video))
        st.markdown("**Streams**")
        st.table(pd.DataFrame({
            "stream": ["video", "frame timestamps", "gyroscope", "accelerometer"],
            "samples": [int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(rec.t_frames_ns), len(rec.t_gyro_ns),
                        len(rec.t_accel_ns)],
            "rate (Hz)": [round(cap.get(cv2.CAP_PROP_FPS), 2)] + [
                round((len(t) - 1) / ((t[-1] - t[0]) * 1e-9), 1) for t in (rec.t_frames_ns, rec.t_gyro_ns, rec.t_accel_ns)],
        }))
        st.caption(f"Resolution {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))} x {int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}. "
                   "Recording is started and stopped on the phone (OpenCamera Sensors).")
        cap.release()
    st.markdown("**Synchronisation check** - camera and IMU clocks, units, rates, time offset")
    if st.button("Run sync check"):
        with st.spinner("Computing optical flow and the offset sweep..."):
            rep = check_recording(rec)
            st.session_state["sync"] = rep
    rep = st.session_state.get("sync")
    if rep:
        if rep["usable"]:
            st.success(f"Usable. Offset delta = {rep['offset']['delta_whole_ms']} ms (t_imu = t_cam + delta).")
        else:
            st.error("Not usable yet: " + "; ".join(rep["problems"]))
        st.pyplot(plot_check(rep))
        with st.expander("Full report"):
            st.json(public(rep))
        if rep["offset"]["delta_whole_ms"] is not None and st.button("Save this offset to the manifest"):
            rec.manifest["time_offset_s"] = rep["offset"]["delta_whole_ms"] / 1000.0
            rec.save_manifest()
            (rec.results_dir() / "sync_report.json").write_text(json.dumps(public(rep), indent=2))
            st.success("Saved. The front end refines it further from rotations.")

# -------------------------------------------------------------- markers tab
with tabs[1]:
    if calib is None:
        st.error("No calibration: run tools/calibrate.py and set 'calibration' in the manifest.")
    else:
        sizes = {int(r.id): float(r.size_m) for _, r in survey.iterrows()} if survey is not None else {}
        det = MarkerDetector(calib.K, calib.dist, cfg, sizes)
        n = len(rec.t_frames_ns)
        f = st.slider("Frame", 0, max(n - 1, 0), 0)
        cap = cv2.VideoCapture(str(rec.video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        cap.release()
        if ok:
            obs = det.detect(img, f, float(rec.frame_times_s()[f]))
            st.image(cv2.cvtColor(draw(img, obs, calib.K, calib.dist, sizes, cfg["markers"]["default_size_m"]),
                                  cv2.COLOR_BGR2RGB), caption=f"frame {f}, t = {rec.frame_times_s()[f]:.2f} s "
                                                              "(green = good, orange = ambiguous rotation)")
            if obs:
                st.dataframe(pd.DataFrame([{"id": o.marker_id, "distance_m": round(o.distance, 3),
                                            "reproj_px": round(o.reproj_px, 3),
                                            "ambiguous": o.ambiguous, "side_px": round(o.side_px, 1),
                                            "x_cam": round(o.T_cam_marker[0, 3], 3), "y_cam": round(o.T_cam_marker[1, 3], 3),
                                            "z_cam": round(o.T_cam_marker[2, 3], 3)} for o in obs]))
            else:
                st.info("No marker accepted in this frame.")
        tl = rec.folder / "results" / "plot_marker_timeline.png"
        if tl.exists():
            st.image(str(tl), caption="Detections over the whole run (from the last evaluation)")

# -------------------------------------------------------------- process tab
with tabs[2]:
    st.markdown("All modes reuse the same cached front end, so they differ only in the factor graph.")
    modes = st.multiselect("Modes", list(MODE_HELP), default=["baseline", "slam"],
                           format_func=lambda m: f"{m} - {MODE_HELP[m]}")
    map_choice = None
    if "anchored" in modes:
        cands = ["survey (tape-measured)"] + [f"{r}/results/slam/markers_room.json" for r in runs
                                               if (runs_dir / r / "results" / "slam" / "markers_room.json").exists()
                                               and r != run_name]
        pick = st.selectbox("Map for anchored mode", cands,
                            help="Experiment 4: pick the map built by an EARLIER run (map reuse, not rebuilding).")
        map_choice = None if pick.startswith("survey") else str(runs_dir / pick)
    if st.button("Run processing", type="primary", disabled=not modes):
        bar = st.progress(0.0)
        msg = st.empty()
        for i, m in enumerate(modes):
            def cb(fr, text, i=i):
                bar.progress(min(1.0, (i + fr) / len(modes)))
                msg.write(f"**{m}**: {text}")
            try:
                run(run_dir, m, cfg, map_choice if m == "anchored" else None, progress=cb)
            except Exception as e:  # noqa: BLE001
                st.error(f"{m} failed: {e}")
        msg.write("Evaluating...")
        try:
            evaluate_run(run_dir, cfg)
            msg.write("Done.")
        except Exception as e:  # noqa: BLE001
            st.error(f"evaluation failed: {e}")
    for m in MODE_HELP:
        p = rec.folder / "results" / m / "diagnostics.json"
        if p.exists():
            d = json.loads(p.read_text())
            g = d["graph"]
            with st.expander(f"{m}: {g['keyframes']} keyframes, {g['marker_observations_used']} marker observations, "
                             f"{d['total_runtime_s']} s, converged: {g['success']}"):
                st.json(d)

# ----------------------------------------------------------- trajectory tab
with tabs[3]:
    res_root = rec.folder / "results"
    shown = [m for m in MODE_HELP if (res_root / m / "trajectory_room.csv").exists()]
    if not shown:
        st.info("Process the run first (Process tab). Trajectories appear here in the room frame.")
    else:
        pick = st.multiselect("Show", shown, default=shown)
        view3d = st.toggle("3D view")
        fig = go.Figure()
        for m in pick:
            t, T = read_trajectory(res_root / m / "trajectory_room.csv")
            xyz = T[:, :3, 3]
            kw = dict(mode="lines", name=m, line=dict(color=MODE_COLOR[m], width=3))
            fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], **kw) if view3d
                          else go.Scatter(x=xyz[:, 0], y=xyz[:, 1], **kw))
            mp = res_root / m / ("markers_room.json" if m == "slam" else "markers.json")
            if m != "baseline" and mp.exists():
                P = mapio.poses(mapio.load(mp))
                ids = sorted(P)
                pts = np.array([P[i][:3, 3] for i in ids])
                kw = dict(mode="markers+text", text=[str(i) for i in ids], name=f"{m} markers",
                          marker=dict(color=MODE_COLOR[m], symbol="diamond", size=8))
                fig.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], **kw) if view3d
                              else go.Scatter(x=pts[:, 0], y=pts[:, 1], textposition="top center", **kw))
        if survey is not None:
            kw = dict(mode="markers", name="markers (survey)", marker=dict(color="black", symbol="square", size=9))
            fig.add_trace(go.Scatter3d(x=survey.x, y=survey.y, z=survey.z, **kw) if view3d
                          else go.Scatter(x=survey.x, y=survey.y, **kw))
        wp = rec.waypoints()
        if wp is not None and not view3d:
            fig.add_trace(go.Scatter(x=wp.x, y=wp.y, mode="markers+text", text=wp.name, name="waypoints (tape)",
                                     marker=dict(color="crimson", symbol="x", size=11), textposition="bottom center"))
        if view3d:
            fig.update_layout(scene=dict(aspectmode="data"), height=650)
        else:
            fig.update_layout(yaxis=dict(scaleanchor="x"), height=650, xaxis_title="x (m)", yaxis_title="y (m)")
        st.plotly_chart(fig, width="stretch")
        mj = res_root / "metrics.json"
        if mj.exists():
            mm = json.loads(mj.read_text())["modes"]
            st.caption("Alignment used to put each mode in the room frame: " +
                       "; ".join(f"{m}: {v.get('alignment')}" for m, v in mm.items() if m in pick))

# -------------------------------------------------------------- metrics tab
with tabs[4]:
    res_root = rec.folder / "results"
    mt = res_root / "metrics_table.csv"
    if not mt.exists():
        st.info("No metrics yet: process the run (Process tab).")
    else:
        if st.button("Re-evaluate"):
            evaluate_run(run_dir, cfg)
        st.dataframe(pd.read_csv(mt))
        mj = json.loads((res_root / "metrics.json").read_text())
        if "detection" in mj:
            d = mj["detection"]
            c = st.columns(4)
            c[0].metric("Frames with a marker", f"{d['detection_rate'] * 100:.1f} %")
            c[1].metric("Detections / frame", d["mean_detections_per_frame"])
            c[2].metric("Mean corner reprojection", f"{d['mean_reproj_px']} px")
            c[3].metric("Marker-free intervals", len(d["marker_free_intervals"]))
        for p in ("plot_topdown.png", "plot_waypoint_errors.png", "plot_marker_timeline.png"):
            if (res_root / p).exists():
                st.image(str(res_root / p))
        with st.expander("All metrics (JSON)"):
            st.json(mj)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for p in res_root.rglob("*"):
                if p.is_file() and p.suffix != ".pkl":
                    z.write(p, p.relative_to(rec.folder))
        st.download_button("Download all results (zip)", buf.getvalue(), file_name=f"{rec.name}_results.zip")

# --------------------------------------------------- compare all runs tab
with tabs[5]:
    st.markdown("Every processed run side by side. This is the view the report's "
                "summary table is built from.")
    frames = [pd.read_csv(runs_dir / r / "results" / "metrics_table.csv")
              for r in runs if (runs_dir / r / "results" / "metrics_table.csv").exists()]
    if not frames:
        st.info("No run has been processed yet. Use the Process tab on at least one run.")
    else:
        allm = pd.concat(frames, ignore_index=True)
        rmse = allm.pivot_table(index="experiment", columns="mode", values="rmse_m")
        rev = allm.pivot_table(index="experiment", columns="mode",
                               values="revisit_discrepancy_max_m")

        if {"baseline", "slam"} <= set(rev.columns):
            b, s = rev["baseline"].mean(), rev["slam"].mean()
            wins = int((rev["slam"] < rev["baseline"]).sum())
            c = st.columns(4)
            c[0].metric("Mean revisit, baseline", f"{b:.3f} m")
            c[1].metric("Mean revisit, SLAM", f"{s:.3f} m",
                        delta=f"{s - b:.3f} m", delta_color="inverse")
            c[2].metric("Improvement factor", f"{b / s:.1f}x" if s else "-")
            c[3].metric("Runs improved", f"{wins} / {len(rev)}")

        st.markdown("**Waypoint RMSE by mode (m)** - lower is better")
        st.dataframe(rmse.round(3), width="stretch")

        fig = go.Figure()
        for m in [x for x in ("baseline", "slam", "anchored") if x in rmse.columns]:
            fig.add_bar(x=list(rmse.index), y=list(rmse[m]), name=m,
                        marker_color=MODE_COLOR.get(m))
        fig.update_layout(barmode="group", height=380, xaxis_title="experiment",
                          yaxis_title="waypoint RMSE (m)",
                          legend=dict(orientation="h", y=1.14))
        st.plotly_chart(fig, width="stretch")

        st.markdown("**Revisit discrepancy by mode (m)** - the loop-closure result")
        st.dataframe(rev.round(3), width="stretch")

        with st.expander("Full metrics, every run and every mode"):
            st.dataframe(allm, width="stretch")
        st.download_button("Download combined metrics (CSV)",
                           allm.to_csv(index=False).encode(),
                           file_name="all_runs_metrics.csv")

# -------------------------------------------------------------- replay tab
with tabs[6]:
    res_root = rec.folder / "results"
    have = [m for m in MODE_HELP if (res_root / m / "trajectory_room.csv").exists()]
    if not have:
        st.info("Process the run first (Process tab). The replay reads the estimated "
                "trajectories, so it only appears once a mode has been solved.")
    else:
        st.markdown("Step through the run keyframe by keyframe. Every mode is drawn from "
                    "the same recording, so the gap that opens between them **is** the "
                    "error the markers remove.")

        TR = {}
        for m in have:
            tt, TT = read_trajectory(res_root / m / "trajectory_room.csv")
            TT = np.asarray(TT)
            TR[m] = (np.asarray(tt), TT[:, :3, 3], TT[:, :3, :3])
        n = min(len(v[0]) for v in TR.values())

        if "rpos" not in st.session_state:
            st.session_state.rpos = n - 1
        st.session_state.rpos = min(st.session_state.rpos, n - 1)

        def _seek(v):
            """Move the playhead. Drops the slider's widget state so it re-reads value."""
            st.session_state.rpos = int(v)
            st.session_state.pop("rkf_w", None)

        step = max(1, n // 60)
        c = st.columns([1, 1, 1, 1, 6])
        if c[0].button("Start", width="stretch"):
            _seek(0); st.rerun()
        if c[1].button("Back", width="stretch"):
            _seek(max(0, st.session_state.rpos - step)); st.rerun()
        if c[2].button("Forward", width="stretch"):
            _seek(min(n - 1, st.session_state.rpos + step)); st.rerun()
        trail = c[3].selectbox("Trail", ["full", "recent"], label_visibility="collapsed")
        k = c[4].slider("Keyframe", 0, n - 1, value=st.session_state.rpos,
                        key="rkf_w", label_visibility="collapsed")
        if k != st.session_state.rpos:          # the user dragged it
            st.session_state.rpos = int(k)
        k = st.session_state.rpos
        st.caption("Drag the slider to scrub through the run, or step with the buttons. "
                   "The plot and every number below move together.")
        lo = 0 if trail == "full" else max(0, k - 60)

        left, right = st.columns([3, 2])

        with left:
            fig = go.Figure()
            if survey is not None:
                fig.add_trace(go.Scatter(x=survey.x, y=survey.y, mode="markers",
                                         name="markers (survey)",
                                         marker=dict(color="#8d99ae", symbol="square", size=11)))
            wp = rec.waypoints()
            if wp is not None:
                fig.add_trace(go.Scatter(x=wp.x, y=wp.y, mode="markers+text", text=wp.name,
                                         name="ground truth", textposition="bottom center",
                                         marker=dict(color="crimson", symbol="x", size=12)))
            for m in have:
                _, P, _ = TR[m]
                fig.add_trace(go.Scatter(x=P[lo:k + 1, 0], y=P[lo:k + 1, 1], mode="lines",
                                         name=m, line=dict(color=MODE_COLOR[m], width=3)))
                fig.add_trace(go.Scatter(x=[P[k, 0]], y=[P[k, 1]], mode="markers",
                                         showlegend=False, hoverinfo="skip",
                                         marker=dict(color=MODE_COLOR[m], size=15,
                                                     line=dict(color="white", width=2))))
            fig.update_layout(height=560, xaxis_title="x (m)", yaxis_title="y (m)",
                              yaxis=dict(scaleanchor="x"), margin=dict(l=0, r=0, t=10, b=0),
                              legend=dict(orientation="h", y=1.08))
            st.plotly_chart(fig, width="stretch")

        with right:
            t_now = TR[have[0]][0][k]
            pts = np.array([TR[m][1][k] for m in have])
            spread = max((float(np.linalg.norm(a - b)) for a in pts for b in pts), default=0.0)
            s = st.columns(2)
            s[0].metric("Elapsed", f"{t_now:.1f} s")
            s[1].metric("Spread between modes", f"{spread:.3f} m",
                        help="Largest distance between any two modes at this keyframe. "
                             "The modes are aligned differently (baseline by Sim(3) on the "
                             "waypoints, anchored not at all), so this is not zero at the "
                             "start - what matters is how it grows.")

            st.markdown("**Camera pose by mode**")
            rows = []
            for m in have:
                _, P, R = TR[m]
                rpy = Rotation.from_matrix(R[k]).as_euler("xyz", degrees=True)
                rows.append({"mode": m, "x": round(float(P[k, 0]), 3),
                             "y": round(float(P[k, 1]), 3), "z": round(float(P[k, 2]), 3),
                             "roll": round(float(rpy[0])), "pitch": round(float(rpy[1])),
                             "yaw": round(float(rpy[2]))})
            st.dataframe(pd.DataFrame(rows).set_index("mode"), width="stretch")

            obs_p = next((res_root / m / "observations.csv" for m in ("slam", "anchored", "baseline")
                          if (res_root / m / "observations.csv").exists()), None)
            if obs_p is not None:
                obs = pd.read_csv(obs_p)
                now = sorted(obs[(obs.kf >= k - 2) & (obs.kf <= k + 2)].id.unique().tolist())
                st.markdown("**Markers in view**")
                st.markdown(" ".join(f"`id {i}`" for i in now) if now
                            else "_none at this keyframe - running on visual-inertial factors alone_")

                st.markdown("**Landmark registry**")
                reg = (obs.groupby("id")
                          .agg(observations=("id", "size"),
                               mean_dist_m=("dist_m", "mean"),
                               mean_err_m=("trans_err_m", "mean"),
                               used=("used", "sum"))
                          .round(3))
                st.dataframe(reg, width="stretch", height=200)

