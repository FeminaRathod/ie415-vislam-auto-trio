"""
ChArUco camera calibration.

    python tools/calibrate.py path\\to\\calib_video.mp4 --out data/calibration/camera.json --square-mm 35 --marker-mm 26

Record ~40 s of the printed board with the SAME app, resolution, orientation and locked focus
as the experiments: fill the frame, tilt it, move it to the corners, vary distance.
Use the square and marker sizes you MEASURED on the print, in millimetres.
Target: RMS reprojection error below 0.5 px.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vislam.calibration import BOARD_DEFAULT, calibrate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="calibration video, or a folder of images")
    ap.add_argument("--out", default="data/calibration/camera.json")
    ap.add_argument("--square-mm", type=float, default=BOARD_DEFAULT["square_m"] * 1000)
    ap.add_argument("--marker-mm", type=float, default=BOARD_DEFAULT["marker_m"] * 1000)
    ap.add_argument("--every", type=int, default=10, help="use every n-th video frame")
    a = ap.parse_args()
    spec = dict(BOARD_DEFAULT, square_m=a.square_mm / 1000, marker_m=a.marker_mm / 1000)
    calib, meta = calibrate(a.source, spec, every_n=a.every)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    calib.save(out)
    print(f"views used: {meta['n_views']}  (rejected: {len(meta['rejected_views'])})")
    print(f"RMS reprojection error: {calib.rms_px:.3f} px   {'OK' if calib.rms_px < 0.5 else 'HIGH - see README'}")
    print(f"fx={calib.K[0, 0]:.1f} fy={calib.K[1, 1]:.1f} cx={calib.K[0, 2]:.1f} cy={calib.K[1, 2]:.1f}")
    print(f"distortion {[round(float(v), 4) for v in calib.dist.ravel()]}")
    print(f"image size {calib.image_size}")
    print(f"saved {out}")
    # undistorted preview of one view for the report
    cap = cv2.VideoCapture(a.source) if Path(a.source).is_file() else None
    if cap is not None:
        ok, img = cap.read()
        if ok:
            prev = cv2.hconcat([img, cv2.undistort(img, calib.K, calib.dist)])
            cv2.imwrite(str(out.with_suffix(".preview.jpg")), prev)
            print(f"preview (original | undistorted): {out.with_suffix('.preview.jpg')}")
    (out.with_suffix(".report.json")).write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
