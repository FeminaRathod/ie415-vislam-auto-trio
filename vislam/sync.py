"""
sync.py - recording validation and camera-IMU time-offset estimation.

Method: the gyroscope rotation-rate magnitude |w(t)| and the image motion
m(t) (median optical-flow magnitude between consecutive frames) both spike
during the deliberate wiggles at the start and end of every recording. We
search the offset delta that maximises the Spearman (rank) correlation

    rho(delta) = corr( rank m(t_k), rank |w|(t_k + delta) )

over frame times t_k inside the high-rotation bursts only (while walking,
image motion is dominated by translation, which the gyro does not see).
Ranks make the estimate robust to optical flow saturating on very fast motion. Convention: t_imu = t_cam + delta. Estimating delta
separately on the first and last 30% of the recording gives the clock drift.
"""

from __future__ import annotations

import cv2
import numpy as np

from .dataset import NS, Recording

GRAVITY = 9.81
LAG_RANGE_S = 1.0
LAG_STEP_S = 0.001
FLOW_WIDTH = 160


def stream_stats(t_ns: np.ndarray) -> dict:
    dt = np.diff(t_ns) * NS
    dur = (t_ns[-1] - t_ns[0]) * NS
    return {
        "samples": int(len(t_ns)),
        "duration_s": round(float(dur), 3),
        "mean_rate_hz": round(float((len(t_ns) - 1) / dur), 2) if dur > 0 else None,
        "dt_median_ms": round(float(np.median(dt) * 1e3), 3),
        "dt_std_ms": round(float(np.std(dt) * 1e3), 3),
        "max_gap_ms": round(float(dt.max() * 1e3), 2),
        "non_increasing_steps": int((dt <= 0).sum()),
    }


def image_motion(video, n_use: int, width: int = FLOW_WIDTH) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open {video}")
    out, prev = [], None
    for _ in range(n_use):
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 5, 21, 3, 5, 1.2, 0)
            out.append(float(np.median(np.linalg.norm(flow, axis=2))))
        prev = g
    cap.release()
    return np.asarray(out)


def _rank(x):
    """Ranks (Spearman): robust to the flow saturating during very fast motion."""
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def _z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 0 else x * 0.0


def correlation_vs_lag(t_m, m, t_g, g, lags):
    """Spearman rank correlation of image motion m(t) with gyro |w|(t + lag), for each lag."""
    out = np.full(len(lags), np.nan)
    for i, lag in enumerate(lags):
        tq = t_m + lag
        ok = (tq >= t_g[0]) & (tq <= t_g[-1])
        if ok.sum() < 20:
            continue
        out[i] = float(np.mean(_z(_rank(m[ok])) * _z(_rank(np.interp(tq[ok], t_g, g)))))
    return out


def _best(corr, lags):
    if np.all(np.isnan(corr)):
        return None, None
    i = int(np.nanargmax(corr))
    return float(lags[i]), float(corr[i])


def check_recording(rec: Recording) -> dict:
    """Full validation report. Keys 'series' hold arrays for plotting (not JSON-serialised)."""
    t_f, t_g, t_a = rec.t_frames_ns, rec.t_gyro_ns, rec.t_accel_ns
    rep: dict = {"gyro": stream_stats(t_g), "accel": stream_stats(t_a), "frames": stream_stats(t_f)}

    cap = cv2.VideoCapture(str(rec.video))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rep["video"] = {"frames_in_header": n_video,
                    "fps_in_header": round(float(cap.get(cv2.CAP_PROP_FPS)), 3),
                    "resolution": f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}",
                    "frame_timestamps": int(len(t_f)), "count_difference": int(n_video - len(t_f))}
    cap.release()

    acc_mag = np.linalg.norm(rec.accel, axis=1)
    gyro_mag = np.linalg.norm(rec.gyro, axis=1)
    rep["units_check"] = {
        "accel_median_magnitude": round(float(np.median(acc_mag)), 3),
        "accel_looks_like_m_s2": bool(abs(np.median(acc_mag) - GRAVITY) < 1.5),
        "gyro_max_magnitude": round(float(gyro_mag.max()), 3),
        "gyro_looks_like_rad_s": bool(gyro_mag.max() < 40.0),
    }
    start_gap = (t_f[0] - t_g[0]) * NS
    end_gap = (t_g[-1] - t_f[-1]) * NS
    same_clock = bool(abs(start_gap) < 10 and abs(end_gap) < 10)
    rep["clock_check"] = {"first_frame_minus_first_gyro_s": round(float(start_gap), 4),
                          "last_gyro_minus_last_frame_s": round(float(end_gap), 4),
                          "timestamps_overlap": same_clock}

    n_use = min(n_video if n_video > 0 else len(t_f), len(t_f))
    m = image_motion(rec.video, n_use)
    tfs = (t_f[: len(m) + 1] - t_f[0]) * NS
    t_m = 0.5 * (tfs[:-1] + tfs[1:])
    t_gs = (t_g - t_f[0]) * NS
    lags = np.arange(-LAG_RANGE_S, LAG_RANGE_S + LAG_STEP_S / 2, LAG_STEP_S)
    frame_dt = float(np.median(np.diff(tfs)))
    span = t_m[-1] - t_m[0]
    # Use only the high-rotation bursts (the deliberate shakes, and sharp turns): while
    # walking, image motion is dominated by translation, which the gyro cannot see.
    kern = max(1, int(round(0.2 / max(np.median(np.diff(t_gs)), 1e-4))))
    g_s = np.convolve(gyro_mag, np.ones(kern) / kern, mode="same")
    g_at_m = np.interp(t_m, t_gs, g_s)
    burst = g_at_m > 0.4 * g_at_m.max()
    win = np.zeros_like(burst)
    for tb in t_m[burst]:
        win |= np.abs(t_m - tb) < 0.6
    if win.sum() < 30:
        win[:] = True
    rep["sync_windows_s"] = round(float(win.mean() * span), 2)
    early = win & (t_m < t_m[0] + 0.3 * span)
    late = win & (t_m > t_m[-1] - 0.3 * span)
    if early.sum() < 20 or late.sum() < 20:
        early = t_m < t_m[0] + 0.3 * span
        late = t_m > t_m[-1] - 0.3 * span
    c_all = correlation_vs_lag(t_m[win], m[win], t_gs, gyro_mag, lags)
    c_e = correlation_vs_lag(t_m[early], m[early], t_gs, gyro_mag, lags)
    c_l = correlation_vs_lag(t_m[late], m[late], t_gs, gyro_mag, lags)
    d_all, p_all = _best(c_all, lags)
    d_e, p_e = _best(c_e, lags)
    d_l, p_l = _best(c_l, lags)
    drift = res = None
    if d_e is not None and d_l is not None:
        dtc = t_m[late].mean() - t_m[early].mean()
        drift = (d_l - d_e) / dtc * 1e6
        # each delta estimate is good to roughly a quarter of a frame period at best
        res = 2 * max(LAG_STEP_S, frame_dt / 4) / dtc * 1e6
    r = lambda v, k=1: None if v is None else round(v, k)
    rep["offset"] = {"convention": "t_imu = t_cam + delta",
                     "delta_whole_ms": r(d_all and d_all * 1e3), "peak_correlation_whole": r(p_all, 3),
                     "delta_start_ms": r(d_e and d_e * 1e3), "peak_correlation_start": r(p_e, 3),
                     "delta_end_ms": r(d_l and d_l * 1e3), "peak_correlation_end": r(p_l, 3),
                     "delta_uncertainty_ms_approx": r(max(LAG_STEP_S, frame_dt / 4) * 1e3),
                     "drift_ppm": r(drift), "drift_resolution_ppm": r(res),
                     "drift_significant": None if drift is None else bool(abs(drift) > res)}

    problems = []
    if not rep["units_check"]["accel_looks_like_m_s2"]:
        problems.append("accelerometer magnitude is not near 9.81: check units or axis data")
    if not rep["units_check"]["gyro_looks_like_rad_s"]:
        problems.append("gyro values look too large for rad/s: maybe deg/s")
    if rep["gyro"]["mean_rate_hz"] and rep["gyro"]["mean_rate_hz"] < 90:
        problems.append("gyro rate under 90 Hz: raise the sensor rate in the app if possible")
    if rep["frames"]["non_increasing_steps"] or rep["gyro"]["non_increasing_steps"]:
        problems.append("timestamps go backwards somewhere")
    if not same_clock:
        problems.append("frame and IMU timestamps do not overlap: different clocks")
    if p_all is None or p_all < 0.5:
        problems.append("weak gyro-to-image correlation: shakes too gentle, or sync broken")
    if d_all is not None and abs(d_all) > 0.9 * LAG_RANGE_S:
        problems.append("offset is at the edge of the search range: clocks are far apart")
    rep["problems"] = problems
    rep["usable"] = not problems
    rep["series"] = {"t_gyro": t_gs, "gyro_mag": gyro_mag, "t_motion": t_m, "motion": m,
                     "lags": lags, "corr_whole": c_all, "corr_start": c_e, "corr_end": c_l,
                     "delta_s": d_all}
    return rep


def plot_check(rep: dict, path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = rep["series"]
    fig, ax = plt.subplots(3, 1, figsize=(11, 9))
    ax[0].plot(s["t_gyro"], s["gyro_mag"], lw=0.7, label="gyro |w| (rad/s)")
    ax[0].set_ylabel("rad/s")
    axb = ax[0].twinx()
    axb.plot(s["t_motion"], s["motion"], color="tab:orange", lw=0.9, label="image motion (px/frame)")
    axb.set_ylabel("px / frame")
    ax[0].set_title("Raw signals on their own timestamps (s from first frame)")
    ax[0].legend(loc="upper left"); axb.legend(loc="upper right")
    if s["delta_s"] is not None:
        ax[1].plot(s["t_motion"], _z(s["motion"]), lw=0.9, color="tab:orange", label="image motion")
        gs = np.interp(s["t_motion"] + s["delta_s"], s["t_gyro"], s["gyro_mag"])
        ax[1].plot(s["t_motion"], _z(gs), lw=0.9, color="tab:blue",
                   label=f"gyro shifted by delta = {s['delta_s'] * 1e3:.1f} ms")
        ax[1].legend(loc="upper right")
    ax[1].set_title("After alignment: curves should overlap")
    ax[1].set_xlabel("camera time (s)")
    for k, lab in (("corr_whole", "whole"), ("corr_start", "start window"), ("corr_end", "end window")):
        ax[2].plot(s["lags"] * 1e3, s[k], lw=1, label=lab)
    ax[2].set_xlabel("candidate delta (ms)"); ax[2].set_ylabel("correlation")
    ax[2].set_title("Offset sweep: one sharp peak, same place for start and end")
    ax[2].legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def public(rep: dict) -> dict:
    """Report without the plotting arrays (JSON-serialisable)."""
    return {k: v for k, v in rep.items() if k != "series"}
