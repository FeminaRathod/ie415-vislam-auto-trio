"""
synthetic.py - a SYNTHETIC room, walk and sensor data, for testing only.

Nothing produced here is experimental data. Every synthetic dataset is
written with `synthetic: true` in its manifest and its folder name starts
with "SYNTH_". It exists so that the code can be tested end to end, with
known ground truth, before any real recording exists.

Room: 6 m (x) by 5 m (y) by 3 m (z), origin at a floor corner, z up.
Markers: 8, 0.16 m, at 1.4 m height on three walls. The x = 6 wall has no
markers, so the walk along it is a marker-loss segment. The walk is a
counter-clockwise rectangle (camera looking outward at the walls) that ends
where it began: a closed loop that re-observes the first markers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import se3
from .frontend import Edge, FrontEnd
from .markers import Observation

ROOM = (6.0, 5.0, 3.0)
MARKER_SIZE = 0.16
MARKER_H = 1.4
INSET = 1.3
WALK_SPEED = 0.45


def _wall_frame(n, up=(0, 0, 1)):
    """Marker/surface frame with z = inward normal n, y = up, x = right as seen from inside."""
    n, up = np.asarray(n, float), np.asarray(up, float)
    r = np.cross(up, n)
    return np.column_stack([r, up, n])


def room_markers() -> list[tuple[int, np.ndarray, float, str]]:
    X, Y, _ = ROOM
    spec = [  # id, position on wall, inward normal, wall name
        (0, (1.4, 0.0), (0, 1, 0), "south"), (1, (3.0, 0.0), (0, 1, 0), "south"), (2, (4.6, 0.0), (0, 1, 0), "south"),
        (3, (1.5, Y), (0, -1, 0), "north"), (4, (3.1, Y), (0, -1, 0), "north"), (5, (4.5, Y), (0, -1, 0), "north"),
        (6, (0.0, 1.8), (1, 0, 0), "west"), (7, (0.0, 3.4), (1, 0, 0), "west"),
    ]
    out = []
    for mid, (x, y), n, wall in spec:
        T = se3.make_T(_wall_frame(n), [x, y, MARKER_H])
        out.append((mid, T, MARKER_SIZE, wall))
    return out


def _smoother(s):
    s = np.clip(s, 0, 1)
    return s * s * s * (s * (6 * s - 15) + 10)


@dataclass
class Segment:
    kind: str           # still | shake | walk | turn
    t0: float
    t1: float
    a: np.ndarray       # start position
    b: np.ndarray       # end position
    yaw0: float
    yaw1: float


class Walk:
    """Ground-truth camera trajectory T_world_cam(t)."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        X, Y, _ = ROOM
        c = [np.array([INSET, INSET]), np.array([X - INSET, INSET]),
             np.array([X - INSET, Y - INSET]), np.array([INSET, Y - INSET])]
        heading = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]       # direction of travel per side
        segs, t = [], 0.0
        yaw = heading[0] - np.pi / 2

        def add(kind, dur, a, b, y0, y1):
            nonlocal t
            segs.append(Segment(kind, t, t + dur, a, b, y0, y1))
            t += dur

        add("still", 2.0, c[0], c[0], yaw, yaw)
        add("shake", 1.6, c[0], c[0], yaw, yaw)
        add("still", 1.0, c[0], c[0], yaw, yaw)
        self.waypoints = [("WP0", c[0], t)]
        for side in range(4):
            a, b = c[side], c[(side + 1) % 4]
            add("walk", np.linalg.norm(b - a) / WALK_SPEED, a, b, yaw, yaw)
            add("still", 1.5, b, b, yaw, yaw)
            self.waypoints.append((f"WP{side + 1}", b, t - 0.75))
            ny = heading[(side + 1) % 4] - np.pi / 2 + (2 * np.pi if side == 3 else 0.0)
            add("turn", 1.2, b, b, yaw, ny)      # last turn faces the start wall again: loop closure
            yaw = ny
        add("still", 1.5, c[0], c[0], yaw, yaw)
        self.waypoints.append(("WP5", c[0], t - 0.75))
        add("shake", 1.6, c[0], c[0], yaw, yaw)
        add("still", 2.0, c[0], c[0], yaw, yaw)
        self.segs, self.duration = segs, t
        # irregular shake signal: sum of sines with random frequencies/phases
        self.shake_f = self.rng.uniform(3, 9, (3, 4))
        self.shake_p = self.rng.uniform(0, 2 * np.pi, (3, 4))

    def _seg(self, t):
        for s in self.segs:
            if t < s.t1:
                return s
        return self.segs[-1]

    def pose(self, t: float) -> np.ndarray:
        s = self._seg(t)
        u = 0.0 if s.t1 == s.t0 else (t - s.t0) / (s.t1 - s.t0)
        e = _smoother(u)
        xy = s.a + (s.b - s.a) * e
        yaw = s.yaw0 + (s.yaw1 - s.yaw0) * e
        z = 1.45
        pitch = np.radians(-6.0)
        if s.kind == "walk":                      # gait bob and sway (zero at segment ends: continuous)
            env = np.sin(np.pi * u)
            z += 0.012 * env * np.sin(2 * np.pi * 1.8 * (t - s.t0))
            yaw += np.radians(1.5) * env * np.sin(2 * np.pi * 0.9 * (t - s.t0))
        f = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
        zc = f / np.linalg.norm(f)
        xc = np.cross(zc, [0, 0, 1.0])
        xc /= np.linalg.norm(xc)
        yc = np.cross(zc, xc)
        R = np.column_stack([xc, yc, zc])
        if s.kind == "shake":
            env = np.sin(np.pi * u) ** 2
            w = np.array([np.sum(np.sin(2 * np.pi * self.shake_f[i] * t + self.shake_p[i])) for i in range(3)])
            R = R @ se3.exp_SO3(np.radians(4.0) * env * w / 2)     # brisk wiggle, ~2-4 rad/s
        return se3.make_T(R, [xy[0], xy[1], z])


# -------------------------------------------------------------------- frontend
def visible_markers(T_wc, K, size, markers, max_dist=4.5):
    out = []
    for mid, T_wm, L, _ in markers:
        T_cm = se3.inv(T_wc) @ T_wm
        p = T_cm[:3, 3]
        if p[2] < 0.3 or np.linalg.norm(p) > max_dist:
            continue
        facing = T_cm[:3, 2] @ (-p / np.linalg.norm(p))
        if facing < 0.35:
            continue
        uv = K @ p
        uv = uv[:2] / uv[2]
        m = 20
        if m < uv[0] < size[0] - m and m < uv[1] < size[1] - m:
            out.append((mid, T_cm, L))
    return out


def synthetic_frontend(seed=0, kf_dt=0.2, K=None, size=(640, 360), dir_noise_deg=1.5, rot_noise_deg=0.3,
                       imu_noise_deg=0.15, outlier_rate=0.02, marker_noise=1.0,
                       acc_noise=0.05, acc_bias=(0.03, -0.02, 0.04)) -> tuple[FrontEnd, Walk, list]:
    """Measurement-level synthetic data (no images) for back-end tests."""
    rng = np.random.default_rng(seed)
    walk = Walk(seed)
    markers = room_markers()
    K = K if K is not None else np.array([[500.0, 0, size[0] / 2], [0, 500.0, size[1] / 2], [0, 0, 1]])
    kf_t = np.arange(0.0, walk.duration, kf_dt)
    T = [walk.pose(t) for t in kf_t]
    edges = []
    for k in range(len(kf_t) - 1):
        Trel = se3.inv(T[k]) @ T[k + 1]
        R_true, t_true = Trel[:3, :3], Trel[:3, 3]
        n = np.linalg.norm(t_true)
        low = n < 0.03
        u = t_true / n if n > 0 else np.zeros(3)
        if not low:
            u = se3.exp_SO3(rng.normal(0, np.radians(dir_noise_deg), 3)) @ u
        Rvo = R_true @ se3.exp_SO3(rng.normal(0, np.radians(rot_noise_deg), 3))
        Rimu = R_true @ se3.exp_SO3(rng.normal(0, np.radians(imu_noise_deg), 3))
        edges.append(Edge(k, k + 1, kf_dt, Rvo, u, True, low, 200, 0.0 if low else 10.0, Rimu))
    grav = np.array([Tk[:3, :3].T @ np.array([0, 0, 1.0]) + rng.normal(0, 0.02, 3) for Tk in T])
    grav /= np.linalg.norm(grav, axis=1, keepdims=True)
    obs, det = [], np.zeros(len(kf_t), int)
    for k, (t, Tk) in enumerate(zip(kf_t, T)):
        for mid, T_cm, L in visible_markers(Tk, K, size, markers):
            d = np.linalg.norm(T_cm[:3, 3])
            ray = T_cm[:3, 3] / d
            noise_t = marker_noise * (rng.normal(0, 0.01 * d ** 2) * ray + rng.normal(0, 0.004 * d, 3))
            Z = se3.make_T(T_cm[:3, :3] @ se3.exp_SO3(rng.normal(0, marker_noise * np.radians(1.0), 3)), T_cm[:3, 3] + noise_t)
            if rng.random() < outlier_rate:                      # gross outlier
                Z = se3.make_T(Z[:3, :3] @ se3.exp_SO3([0, np.pi / 2, 0]), Z[:3, 3] * 1.4)
            obs.append(Observation(k, float(t), mid, Z, 0.3, 3.0, False, 60.0, np.zeros((4, 2))))
            det[k] += 1
    # accelerometer: mean specific force between edge midpoints, in the camera frame
    E = len(edges)
    acc, dts = np.full((E - 1, 3), np.nan), np.zeros(E - 1)
    for e in range(E - 1):
        t0, t1 = kf_t[e] + kf_dt / 2, kf_t[e + 1] + kf_dt / 2
        dts[e] = t1 - t0
        ts = np.arange(t0, t1, 0.005)
        f = [specific_force(walk, t) for t in ts]
        acc[e] = np.mean(f, axis=0) + rng.normal(0, acc_noise, 3) + acc_bias
    fe = FrontEnd(np.arange(len(kf_t)), kf_t, edges, grav, obs, det, kf_t, acc_pair=acc, dt_pair=dts,
                  meta={"synthetic": True, "R_cam_imu": np.eye(3).tolist(), "time_offset_s": 0.0})
    return fe, walk, markers


def specific_force(walk: "Walk", t: float, h: float = 0.004) -> np.ndarray:
    """Accelerometer reading (m/s^2) in the camera frame: R_W_C^T (a_W - g_W)."""
    p = lambda tt: walk.pose(tt)[:3, 3]
    a_w = (p(t + h) - 2 * p(t) + p(t - h)) / h ** 2
    return walk.pose(t)[:3, :3].T @ (a_w + np.array([0.0, 0.0, 9.81]))


# ------------------------------------------------------------------ renderer
PPM = 400                                   # texture pixels per metre
R_CAM_IMU_SYNTH = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)


class RoomRenderer:
    """Ray-casts the box room: textured walls, floor and ceiling, ArUco markers on the walls."""

    def __init__(self, seed=0, dictionary="DICT_4X4_50"):
        import cv2
        self.cv2 = cv2
        rng = np.random.default_rng(seed)
        X, Y, H = ROOM
        faces = {  # (axis, side) -> inward normal, up
            (0, 0): ((1, 0, 0), (0, 0, 1)), (0, 1): ((-1, 0, 0), (0, 0, 1)),
            (1, 0): ((0, 1, 0), (0, 0, 1)), (1, 1): ((0, -1, 0), (0, 0, 1)),
            (2, 0): ((0, 0, 1), (0, 1, 0)), (2, 1): ((0, 0, -1), (0, 1, 0)),
        }
        lo, hi = np.zeros(3), np.array(ROOM)
        self.faces = {}
        tiles, row = [], 0
        for key, (n, up) in faces.items():
            n, up = np.array(n, float), np.array(up, float)
            r = np.cross(up, n)
            axis, side = key
            corners = []
            for a in (lo[(axis + 1) % 3], hi[(axis + 1) % 3]):
                for b in (lo[(axis + 2) % 3], hi[(axis + 2) % 3]):
                    p = np.zeros(3)
                    p[axis] = hi[axis] if side else lo[axis]
                    p[(axis + 1) % 3], p[(axis + 2) % 3] = a, b
                    corners.append(p)
            corners = np.array(corners)
            us, vs = corners @ r, corners @ up
            u0, v0, U, V = us.min(), vs.min(), us.max() - us.min(), vs.max() - vs.min()
            w, h = int(round(U * PPM)), int(round(V * PPM))
            tex = self._texture(rng, h, w)
            self.faces[key] = dict(r=r, up=up, u0=u0, v0=v0, V=V, row=row, w=w, h=h)
            tiles.append(tex)
            row += h
        width = max(t.shape[1] for t in tiles)
        self.atlas = np.vstack([np.pad(t, ((0, 0), (0, width - t.shape[1])), constant_values=128) for t in tiles])
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
        for mid, T, L, _ in room_markers():
            n = T[:3, 2]
            axis = int(np.argmax(np.abs(n)))
            side = 0 if n[axis] > 0 else 1
            f = self.faces[(axis, side)]
            c = T[:3, 3]
            side_px = int(round(L * PPM))
            quiet = int(round(0.03 * PPM))
            img = cv2.aruco.generateImageMarker(d, mid, side_px)
            img = cv2.copyMakeBorder(img, quiet, quiet, quiet, quiet, cv2.BORDER_CONSTANT, value=255)
            col = int(round((c @ f["r"] - f["u0"]) * PPM)) - img.shape[1] // 2
            rowp = f["row"] + int(round((f["V"] - (c @ f["up"] - f["v0"])) * PPM)) - img.shape[0] // 2
            self.atlas[rowp:rowp + img.shape[0], col:col + img.shape[1]] = img

    @staticmethod
    def _texture(rng, h, w):
        import cv2
        t = np.zeros((h, w), np.float32)
        for sigma, amp in ((2.0, 0.5), (8.0, 0.8), (30.0, 1.0)):
            n = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
            t += amp * n / (n.std() + 1e-6)
        t = 128 + 40 * t / t.std()
        return np.clip(t, 30, 225).astype(np.uint8)

    def render(self, T_wc, K, size):
        W, H = size
        if not hasattr(self, "_rays") or self._rays_key != (W, H, K.tobytes()):
            u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
            self._rays = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3) @ np.linalg.inv(K).T
            self._rays_key = (W, H, K.tobytes())
        c = T_wc[:3, 3]
        d = self._rays @ T_wc[:3, :3].T
        hi = np.array(ROOM)
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = np.where(d > 0, (hi - c) / d, -c / d)
        tt[~np.isfinite(tt)] = np.inf
        axis = np.argmin(tt, axis=1)
        tmin = tt[np.arange(len(tt)), axis]
        p = c + d * tmin[:, None]
        side = (d[np.arange(len(d)), axis] > 0).astype(int)
        mx = np.zeros(len(p), np.float32)
        my = np.zeros(len(p), np.float32)
        for key, f in self.faces.items():
            m = (axis == key[0]) & (side == key[1])
            if not m.any():
                continue
            pu = p[m] @ f["r"] - f["u0"]
            pv = p[m] @ f["up"] - f["v0"]
            mx[m] = pu * PPM - 0.5
            my[m] = f["row"] + (f["V"] - pv) * PPM - 0.5
        img = self.cv2.remap(self.atlas, mx.reshape(H, W), my.reshape(H, W), self.cv2.INTER_LINEAR,
                             borderMode=self.cv2.BORDER_REPLICATE)
        return img


def write_synthetic_dataset(root, seed=0, run_name=None, fps=30.0, size=(640, 360), delta_s=0.012,
                            progress=None):
    """Write a complete SYNTHETIC dataset (room survey, calibration, one run) under root."""
    import cv2
    import pandas as pd
    import yaml
    from .dataset import Calibration, MANIFEST_TEMPLATE

    root = __import__("pathlib").Path(root)
    rng = np.random.default_rng(seed + 100)
    K = np.array([[500.0, 0, size[0] / 2], [0, 500.0, size[1] / 2], [0, 0, 1]])
    (root / "calibration").mkdir(parents=True, exist_ok=True)
    (root / "room").mkdir(parents=True, exist_ok=True)
    Calibration(K, np.zeros(5), size, 0.0, {"synthetic": True, "note": "exact intrinsics of the renderer"}
                ).save(root / "calibration" / "camera.json")
    rows = []
    for mid, T, L, wall in room_markers():
        rows.append({"id": mid, "size_m": L, "x": T[0, 3], "y": T[1, 3], "z": T[2, 3],
                     "nx": T[0, 2], "ny": T[1, 2], "nz": T[2, 2], "wall": wall, "notes": "SYNTHETIC"})
    pd.DataFrame(rows).to_csv(root / "room" / "marker_survey.csv", index=False)

    walk = Walk(seed)
    name = run_name or f"SYNTH_loop_seed{seed}"
    run = root / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    renderer = RoomRenderer(seed=0)
    n = int(walk.duration * fps)
    t_cam = np.arange(n) / fps + rng.normal(0, 3e-4, n)
    t_cam[0] = 0.0
    t_cam = np.sort(t_cam)
    boot = 987_654_321_000
    vw = cv2.VideoWriter(str(run / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for k, t in enumerate(t_cam):
        img = renderer.render(walk.pose(min(t, walk.duration - 1e-3)), K, size)
        img = np.clip(img.astype(np.float32) + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        vw.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        if progress and k % 60 == 0:
            progress(k / n, f"rendering frame {k}/{n}")
    vw.release()
    np.savetxt(run / "frame_timestamps.csv", (boot + t_cam * 1e9).astype(np.int64), fmt="%d")
    # IMU at ~200 Hz, IMU clock = camera clock + delta
    base = np.arange(0.0, walk.duration - 0.01, 0.005)
    t_ev = np.sort(np.clip(base + rng.normal(0, 2e-4, len(base)), 0, walk.duration - 0.01))
    R_ic = R_CAM_IMU_SYNTH.T
    gyro, acc = [], []
    b_g, b_a = np.array([0.008, -0.006, 0.004]), np.array([0.04, -0.03, 0.05])
    for t in t_ev:
        R0, R1 = walk.pose(max(t - 0.001, 0))[:3, :3], walk.pose(min(t + 0.001, walk.duration - 1e-3))[:3, :3]
        w_c = se3.log_SO3(R0.T @ R1) / 0.002
        gyro.append(R_ic @ w_c + b_g + rng.normal(0, 0.004, 3))
        acc.append(R_ic @ specific_force(walk, float(np.clip(t, 0.005, walk.duration - 0.005))) + b_a
                   + rng.normal(0, 0.05, 3))
    t_imu_ns = (boot + (t_ev + delta_s) * 1e9).astype(np.int64)
    for fname, arr in (("imu_gyro.csv", gyro), ("imu_accel.csv", acc)):
        with open(run / fname, "w") as f:
            for v, tn in zip(arr, t_imu_ns):
                f.write(f"{v[0]:.6f},{v[1]:.6f},{v[2]:.6f},{tn}\n")
    wp = pd.DataFrame([{"name": nme, "x": p[0], "y": p[1], "z": np.nan, "t_s": tt,
                        "yaw_deg": np.degrees(np.arctan2(walk.pose(tt)[1, 2], walk.pose(tt)[0, 2]))}
                       for nme, p, tt in walk.waypoints])
    wp.to_csv(run / "waypoints.csv", index=False)
    man = dict(MANIFEST_TEMPLATE, name=name, experiment="SYNTH", date="synthetic",
               operator="generator", phone="none (rendered)", conditions="synthetic render, no blur",
               route="closed rectangle, marker-free east wall, ends facing the start wall",
               camera_height_m=1.45, synthetic=True,
               notes=f"SYNTHETIC test data. True time offset {delta_s * 1e3:.1f} ms; "
                     f"true R_cam_imu {R_CAM_IMU_SYNTH.tolist()}.")
    with open(run / "manifest.yaml", "w") as f:
        yaml.safe_dump(man, f, sort_keys=False)
    return run
