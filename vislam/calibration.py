"""
calibration.py - ChArUco camera calibration (pinhole + Brown-Conrady distortion).

Model: a point X_C = (X, Y, Z) in the camera frame projects to
    x' = X/Z, y' = Y/Z
    distorted (x'', y'') with radial k1, k2, k3 and tangential p1, p2
    u = fx x'' + cx,   v = fy y'' + cy
OpenCV's calibrateCamera minimises the total squared reprojection error over
all detected ChArUco corners in all views; the RMS of that error is the
headline quality number (target < 0.5 px).

IMPORTANT: calibrate from video recorded with the SAME app, resolution,
orientation and focus lock as the experiments - intrinsics change with all four.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import cv2
import numpy as np

from .dataset import Calibration

BOARD_DEFAULT = {"squares_x": 7, "squares_y": 5, "square_m": 0.035, "marker_m": 0.026,
                 "dictionary": "DICT_5X5_100"}   # different dictionary from the room markers


def make_board(spec: dict = BOARD_DEFAULT) -> cv2.aruco.CharucoBoard:
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    return cv2.aruco.CharucoBoard((spec["squares_x"], spec["squares_y"]),
                                  spec["square_m"], spec["marker_m"], d)


def _frames(source: Path, every_n: int):
    source = Path(source)
    if source.is_dir():
        files = sorted([p for p in source.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")])
        for i, p in enumerate(files):
            if i % every_n == 0:
                img = cv2.imread(str(p))
                if img is not None:
                    yield p.name, img
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {source}")
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % every_n == 0:
                yield f"frame{i:05d}", img
            i += 1
        cap.release()


def collect_views(source, spec=BOARD_DEFAULT, every_n=10, min_corners=10):
    board = make_board(spec)
    det = cv2.aruco.CharucoDetector(board)
    objs, imgs, names, size = [], [], [], None
    for name, img in _frames(source, every_n):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        ch_corners, ch_ids, _, _ = det.detectBoard(gray)
        if ch_ids is None or len(ch_ids) < min_corners:
            continue
        obj, imp = board.matchImagePoints(ch_corners, ch_ids)
        if obj is None or len(obj) < min_corners:
            continue
        objs.append(obj.astype(np.float32))
        imgs.append(imp.astype(np.float32))
        names.append(name)
    return objs, imgs, names, size


def _per_view_errors(objs, imgs, K, dist, rvecs, tvecs):
    errs = []
    for o, i, r, t in zip(objs, imgs, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        errs.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - i.reshape(-1, 2)) ** 2, axis=1)))))
    return np.array(errs)


def calibrate(source, spec=BOARD_DEFAULT, every_n=10, max_views=60, reject_factor=2.5) -> tuple[Calibration, dict]:
    objs, imgs, names, size = collect_views(source, spec, every_n)
    if len(objs) < 8:
        raise RuntimeError(f"only {len(objs)} usable board views; need at least 8 (aim for 25-40)")
    if len(objs) > max_views:                       # keep an even spread over the recording
        keep = np.linspace(0, len(objs) - 1, max_views).round().astype(int)
        objs, imgs, names = [objs[k] for k in keep], [imgs[k] for k in keep], [names[k] for k in keep]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objs, imgs, size, None, None)
    errs = _per_view_errors(objs, imgs, K, dist, rvecs, tvecs)
    rejected = []
    bad = errs > reject_factor * np.median(errs)
    if bad.any() and (~bad).sum() >= 8:              # one pass of outlier-view rejection
        rejected = [names[k] for k in np.where(bad)[0]]
        objs = [o for o, b in zip(objs, bad) if not b]
        imgs = [i for i, b in zip(imgs, bad) if not b]
        names = [n for n, b in zip(names, bad) if not b]
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objs, imgs, size, None, None)
        errs = _per_view_errors(objs, imgs, K, dist, rvecs, tvecs)
    meta = {"n_views": len(objs), "per_view_rms_px": errs.round(4).tolist(), "views": names,
            "rejected_views": rejected, "board": spec, "source": str(source),
            "date": dt.datetime.now().isoformat(timespec="seconds"),
            "opencv": cv2.__version__}
    calib = Calibration(K, dist.ravel(), size, float(rms), meta)
    return calib, meta


def undistort_preview(img, calib: Calibration):
    return cv2.undistort(img, calib.K, calib.dist)
