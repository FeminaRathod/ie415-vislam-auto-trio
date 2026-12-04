"""
Validate one recording: rates, gaps, units, same-clock check, camera-IMU time offset.

    python tools/check_recording.py data/runs/E1_run1            # imported run
    python tools/check_recording.py "C:\\...\\OpenCamera\\<date>"  # raw OpenCamera folder (video next to it)
    python tools/check_recording.py data/runs/E1_run1 --save     # also write the offset into manifest.yaml

Writes check_plot.png and check_report.json into the folder.
Convention: t_imu = t_cam + delta.
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vislam.dataset import VIDEO_EXT, load_recording  # noqa: E402
from vislam.sync import check_recording, plot_check, public  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--video", help="video path, if it is not in (or next to) the folder")
    ap.add_argument("--save", action="store_true", help="store delta in manifest.yaml")
    a = ap.parse_args()
    folder = Path(a.folder)
    tmp = None
    has_video = any(p.suffix in VIDEO_EXT for p in folder.iterdir())
    if not has_video:          # raw OpenCamera layout: the video sits one level up
        vids = [Path(a.video)] if a.video else [p for p in folder.parent.iterdir() if p.suffix in VIDEO_EXT
                                                 and folder.name.split("_")[0] in p.stem] or \
            [p for p in folder.parent.iterdir() if p.suffix in VIDEO_EXT]
        if not vids:
            print("[error] no video found; pass --video")
            return 1
        tmp = Path(tempfile.mkdtemp())
        for p in folder.iterdir():
            if p.suffix == ".csv":
                shutil.copy2(p, tmp / p.name)
        shutil.copy2(vids[0], tmp / vids[0].name)       # copy (symlinks need admin rights on Windows)
        rec = load_recording(tmp)
    else:
        rec = load_recording(folder)
    print(f"video {rec.video}")
    print("Computing optical flow (this takes a moment)...")
    rep = check_recording(rec)
    plot_check(rep, folder / "check_plot.png")
    (folder / "check_report.json").write_text(json.dumps(public(rep), indent=2))
    print("\n=== Recording check ===")
    for k in ("video", "frames", "gyro", "accel", "units_check", "clock_check", "offset"):
        print(f"{k}: {json.dumps(rep[k])}")
    print("\nUSABLE" if rep["usable"] else "\nNOT USABLE YET:")
    for p in rep["problems"]:
        print(f"  - {p}")
    if a.save and tmp is None and rep["offset"]["delta_whole_ms"] is not None:
        rec.manifest["time_offset_s"] = rep["offset"]["delta_whole_ms"] / 1000.0
        rec.save_manifest()
        print(f"saved time_offset_s = {rec.manifest['time_offset_s']} to manifest.yaml")
    print(f"\nSaved {folder / 'check_plot.png'} and {folder / 'check_report.json'}")
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
