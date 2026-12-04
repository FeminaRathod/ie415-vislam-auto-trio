"""
frontend.py - turns a recording into measurements for the graph.

One pass over the video:
  * ArUco detection + PnP on every n-th frame (full resolution)
  * KLT tracking on a downscaled copy; keyframe selection; essential-matrix
    relative pose between consecutive keyframes
Then, per keyframe edge:
  * gyro-integrated relative rotation, and
  * accelerometer gravity direction per keyframe.

The SAME front-end output feeds every back-end mode (baseline / slam /
anchored), so a comparison between modes differs only in which factors the
graph contains. It is cached in results/frontend.pkl.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import imu as imu_mod
from . import se3
from .dataset import Calibration, Recording
from .markers import MarkerDetector, Observation
from .vo import KLTTracker, relative_pose, rotation_parallax, translation_given_rotation


@dataclass
class Edge:
    i: int
    j: int
    dt: float
    R_vo: np.ndarray            # R_ci_cj from VO
    u: np.ndarray               # unit direction to cam j, in cam i
    vo_ok: bool
    low_parallax: bool
    inliers: int
    parallax_px: float
    R_imu: np.ndarray | None = None   # R_ci_cj from the gyro (camera frame)
    method: str = "essential"         # essential | rotation-only | failed


@dataclass
class FrontEnd:
    kf_frames: np.ndarray
    kf_t: np.ndarray
    edges: list[Edge]
    grav_cam: np.ndarray        # (K, 3) unit up-vector in each keyframe camera frame, NaN if unknown
    observations: list[Observation]
    det_per_frame: np.ndarray
    frame_t: np.ndarray
    meta: dict = field(default_factory=dict)
    # mean specific force (accelerometer, m/s^2) in the camera frame of keyframe e+1,
    # averaged between the midpoints of edges e and e+1; NaN where unavailable
    acc_pair: np.ndarray | None = None
    dt_pair: np.ndarray | None = None

    def kf_observations(self) -> list[tuple[int, Observation]]:
        idx = {int(f): k for k, f in enumerate(self.kf_frames)}
        return [(idx[o.frame], o) for o in self.observations if o.frame in idx]


def pd_counts(xs):
    out = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


def accel_pairs(edges, kf_t, ta, accel, R_cam_imu):
    """Mean accelerometer reading between consecutive edge midpoints, in the camera frame."""
    E = len(edges)
    acc = np.full((max(E - 1, 0), 3), np.nan)
    dts = np.zeros(max(E - 1, 0))
    for e in range(E - 1):
        t0 = 0.5 * (kf_t[edges[e].i] + kf_t[edges[e].j])
        t1 = 0.5 * (kf_t[edges[e + 1].i] + kf_t[edges[e + 1].j])
        dts[e] = t1 - t0
        m = (ta >= t0) & (ta <= t1)
        if m.sum() >= 3:
            acc[e] = R_cam_imu @ accel[m].mean(axis=0)
    return acc, dts


FRONTEND_VERSION = 6      # bump when the front-end algorithm changes: invalidates caches


def _cache_key(cfg, calib: Calibration, delta: float) -> str:
    d = {k: cfg[k] for k in ("markers", "vo", "imu")}
    d["version"] = FRONTEND_VERSION
    d["calib"] = calib.K.round(4).tolist() + calib.dist.round(6).tolist()
    d["delta"] = round(float(delta), 6)
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


def run_frontend(rec: Recording, calib: Calibration, cfg: dict, sizes: dict[int, float] | None = None,
                 progress=None, use_cache=True) -> FrontEnd:
    delta = cfg["imu"]["time_offset_s"]
    if delta is None:
        delta = rec.manifest.get("time_offset_s") or 0.0
    delta = float(delta)
    key = _cache_key(cfg, calib, delta)
    cache = rec.results_dir() / "frontend.pkl"
    if use_cache and cache.exists():
        try:
            with open(cache, "rb") as f:
                fe = pickle.load(f)
            if fe.meta.get("cache_key") == key:
                return fe
        except Exception:
            pass

    timings = {}
    t_start = time.perf_counter()
    t_frames = rec.frame_times_s()
    cap = cv2.VideoCapture(str(rec.video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {rec.video}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_frames = min(n_frames, len(t_frames)) if n_frames > 0 else len(t_frames)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    if W != calib.image_size[0]:
        raise ValueError(f"video width {W} != calibration width {calib.image_size[0]}: "
                         "calibrate at the same resolution and orientation as the experiments")
    vo_cal = calib.scaled(int(cfg["vo"]["width"]))
    det = MarkerDetector(calib.K, calib.dist, cfg, sizes)
    every = max(1, int(cfg["markers"]["detect_every_n_frames"]))
    trk = KLTTracker(cfg)
    observations: list[Observation] = []
    det_per_frame = np.zeros(n_frames, int)
    kf_frames, raw_edges = [0], []
    t_det = t_vo = 0.0
    for f in range(n_frames):
        ok, img = cap.read()
        if not ok:
            n_frames = f
            det_per_frame = det_per_frame[:f]
            break
        t = float(t_frames[f])
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        a = time.perf_counter()
        if f % every == 0:
            obs = det.detect(gray, f, t)
            observations.extend(obs)
            det_per_frame[f] = len(obs)
        b = time.perf_counter()
        small = cv2.resize(gray, vo_cal.image_size, interpolation=cv2.INTER_AREA)
        if f == 0:
            trk.start(small, t)
        elif trk.step(small, t):
            p_i, p_j = trk.matches()
            rp = relative_pose(p_i, p_j, vo_cal.K, vo_cal.dist, int(cfg["vo"]["min_inliers"]),
                               float(cfg["vo"]["min_parallax_px"]))
            raw_edges.append((kf_frames[-1], f, rp, p_i, p_j))
            kf_frames.append(f)
            trk.start(small, t)
        t_vo += time.perf_counter() - b
        t_det += b - a
        if progress and f % 30 == 0:
            progress(f / max(n_frames, 1), f"front end: frame {f}/{n_frames}")
    cap.release()
    timings["marker_detection_s"] = round(t_det, 2)
    timings["visual_odometry_s"] = round(t_vo, 2)

    kf_frames = np.array(kf_frames)
    kf_t = t_frames[kf_frames]
    edges = []
    for k, (fi, fj, rp, _, _) in enumerate(raw_edges):
        low = not rp.trans_ok
        edges.append(Edge(k, k + 1, float(t_frames[fj] - t_frames[fi]), rp.R_ci_cj, rp.u_i, rp.ok, low,
                          rp.inliers, rp.parallax_px, method=rp.method))

    # ---- IMU ---------------------------------------------------------------
    a = time.perf_counter()
    bias, bias_std = imu_mod.gyro_bias(rec.imu_times_s(rec.t_gyro_ns, delta), rec.gyro,
                                       float(cfg["imu"]["bias_window_s"]))
    if bias_std > 0.05:                       # never still: do not trust that "bias"
        bias = np.zeros(3)

    def imu_rotations(d):
        tg_ = rec.imu_times_s(rec.t_gyro_ns, d)
        return [imu_mod.integrate_rotation(tg_, rec.gyro, kf_t[e.i], kf_t[e.j], bias) for e in edges]

    R_imu_edges = imu_rotations(delta)
    cfg_R = cfg["imu"]["R_cam_imu"]

    def estimate_extrinsic(R_list):
        # rotation-dominated edges (turns, wiggles): the rotation-only fit is exact there
        use = [e.vo_ok and e.method == "rotation-only" for e in edges]
        if sum(use) < 10:
            use = [e.vo_ok for e in edges]
        return imu_mod.estimate_R_cam_imu([se3.log_SO3(e.R_vo) for e, u in zip(edges, use) if u],
                                          [se3.log_SO3(R) for R, u in zip(R_list, use) if u]), use

    (R_est, info), use = estimate_extrinsic(R_imu_edges)
    imu_usable = True
    if cfg_R is not None:
        R_ci, how = np.asarray(cfg_R, float), "config"
    elif R_est is not None and info.get("median_residual_deg", 99) < 3.0:
        R_ci, how = R_est, "estimated (VO vs gyro rotations)"
    else:
        # Never guess the extrinsic: a wrong one makes every IMU factor contradict the camera.
        R_ci, how, imu_usable = np.eye(3), "UNKNOWN - IMU factors disabled (too little rotation to calibrate)", False

    # Refine the time offset on the same rotation-dominated edges: the gyro-integrated rotation
    # must match the image rotation. Frame-rate-limited sync gives ~frame/4; this does better.
    delta_refined = delta
    if imu_usable and sum(use) >= 10:
        idx = [k for k, u in enumerate(use) if u and se3.rot_angle(edges[k].R_vo) > np.radians(2)]
        if len(idx) >= 8:
            def cost(d):
                tg_ = rec.imu_times_s(rec.t_gyro_ns, d)
                return float(np.median([se3.rot_angle(edges[k].R_vo.T @ (R_ci @ imu_mod.integrate_rotation(
                    tg_, rec.gyro, kf_t[edges[k].i], kf_t[edges[k].j], bias) @ R_ci.T)) for k in idx]))
            cands = delta + np.arange(-0.04, 0.0405, 0.002)
            costs = [cost(d) for d in cands]
            d0 = cands[int(np.argmin(costs))]
            fine = d0 + np.arange(-0.002, 0.00205, 0.0005)
            fcost = [cost(d) for d in fine]
            delta_refined = float(fine[int(np.argmin(fcost))])
            R_imu_edges = imu_rotations(delta_refined)
            if cfg_R is None:
                (R2, info2), _ = estimate_extrinsic(R_imu_edges)
                if R2 is not None and info2.get("median_residual_deg", 99) <= info.get("median_residual_deg", 99):
                    R_ci, info = R2, info2
    tg = rec.imu_times_s(rec.t_gyro_ns, delta_refined)
    ta = rec.imu_times_s(rec.t_accel_ns, delta_refined)
    for e, R in zip(edges, R_imu_edges):
        e.R_imu = R_ci @ R @ R_ci.T if imu_usable else None
    # Visual-inertial translation: with the gyro rotation known, solve the translation direction
    # linearly from the tracks (no planar degeneracy). Remaining flow after removing the gyro
    # rotation is parallax from translation; the threshold allows for residual timing error.
    tol_timing = float(cfg["vo"].get("timing_tolerance_s", 0.002))
    if imu_usable:
        rng = np.random.default_rng(0)
        for e, (_, _, rp, p_i, p_j) in zip(edges, raw_edges):
            u, n_in, par = translation_given_rotation(p_i, p_j, e.R_imu, vo_cal.K, vo_cal.dist, rng=rng)
            rate = se3.rot_angle(e.R_imu) / max(e.dt, 1e-3)
            thr = max(float(cfg["vo"]["min_parallax_px"]), 3.0 * vo_cal.K[0, 0] * rate * tol_timing)
            e.parallax_px = par
            if u is not None and n_in >= int(cfg["vo"]["min_inliers"]) and par >= thr:
                e.u, e.low_parallax, e.inliers, e.method = u, False, n_in, "gyro-rotation + 2-point translation"
            else:
                e.u, e.low_parallax = np.zeros(3), True
                e.method = "rotation-only" if rp.method == "rotation-only" else "low-parallax"
            e.vo_ok = rp.ok and e.low_parallax and rp.method == "rotation-only"
    half = float(cfg["imu"]["gravity_window_s"])
    grav = np.full((len(kf_t), 3), np.nan)
    for k, t in enumerate(kf_t):
        up = imu_mod.gravity_up(ta, rec.accel, t, half)
        if up is not None and imu_usable:
            grav[k] = R_ci @ up
    acc_pair, dt_pair = accel_pairs(edges, kf_t, ta, rec.accel, R_ci)
    if not imu_usable:
        acc_pair[:] = np.nan
    timings["imu_s"] = round(time.perf_counter() - a, 2)
    timings["frontend_total_s"] = round(time.perf_counter() - t_start, 2)

    fe = FrontEnd(kf_frames, kf_t, edges, grav, observations, det_per_frame, t_frames[:n_frames],
                  acc_pair=acc_pair, dt_pair=dt_pair, meta={
        "cache_key": key, "n_frames": int(n_frames), "time_offset_s": delta,
        "time_offset_refined_s": delta_refined,
        "R_cam_imu": R_ci.tolist(), "R_cam_imu_source": how, "R_cam_imu_fit": info, "imu_usable": imu_usable,
        "vo_methods": pd_counts([e.method for e in edges]),
        "gyro_bias": bias.tolist(), "gyro_bias_window_std": bias_std,
        "rejected_detections": det.rejected_stats, "timings": timings,
        "vo_edges": len(edges), "vo_failed": int(sum(not e.vo_ok for e in edges)),
        "vo_low_parallax": int(sum(e.low_parallax for e in edges)),
        "vo_imu_rotation_disagreement_deg_median": float(np.degrees(np.median(
            [se3.rot_angle(e.R_vo.T @ e.R_imu) for e in edges if e.vo_ok and e.R_imu is not None])))
        if any(e.vo_ok and e.R_imu is not None for e in edges) else None,
    })
    with open(cache, "wb") as f:
        pickle.dump(fe, f)
    return fe
