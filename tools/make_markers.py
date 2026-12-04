"""
Generate printable ArUco markers and the ChArUco calibration board.

    python tools/make_markers.py --out print --ids 0 1 2 3 4 5 6 7 8 9 --size-mm 160

Each marker is a PNG at 300 dpi with a white quiet zone, a dashed cut line and its ID.
Print at 100 % ("actual size", no "fit to page"), then MEASURE the black square with a ruler
and put the measured size in room/marker_survey.csv - the printer may scale it.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vislam.calibration import BOARD_DEFAULT, make_board  # noqa: E402

DPI = 300


def mm2px(mm):
    return int(round(mm / 25.4 * DPI))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="print")
    ap.add_argument("--ids", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--size-mm", type=float, default=160.0, help="black square side length")
    ap.add_argument("--dictionary", default="DICT_4X4_50")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a.dictionary))
    side = mm2px(a.size_mm)
    quiet = mm2px(20)
    for i in a.ids:
        m = cv2.aruco.generateImageMarker(d, i, side)
        img = cv2.copyMakeBorder(m, quiet, quiet + mm2px(12), quiet, quiet, cv2.BORDER_CONSTANT, value=255)
        h, w = img.shape
        for x in range(0, w, 30):                      # dashed cut line
            cv2.line(img, (x, 0), (min(x + 15, w - 1), 0), 160, 2)
            cv2.line(img, (x, h - 1), (min(x + 15, w - 1), h - 1), 160, 2)
        for y in range(0, h, 30):
            cv2.line(img, (0, y), (0, min(y + 15, h - 1)), 160, 2)
            cv2.line(img, (w - 1, y), (w - 1, min(y + 15, h - 1)), 160, 2)
        cv2.putText(img, f"{a.dictionary} id {i}   black square {a.size_mm:.0f} mm   (top edge up)",
                    (quiet, h - mm2px(5)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)
        cv2.imwrite(str(out / f"marker_{i:02d}.png"), img)
    b = BOARD_DEFAULT
    board = make_board(b)
    wpx, hpx = mm2px(b["squares_x"] * b["square_m"] * 1000), mm2px(b["squares_y"] * b["square_m"] * 1000)
    img = board.generateImage((wpx, hpx), marginSize=0)
    img = cv2.copyMakeBorder(img, mm2px(10), mm2px(18), mm2px(10), mm2px(10), cv2.BORDER_CONSTANT, value=255)
    cv2.putText(img, f"ChArUco {b['squares_x']}x{b['squares_y']}, square {b['square_m'] * 1000:.0f} mm, "
                     f"marker {b['marker_m'] * 1000:.0f} mm, {b['dictionary']} - measure after printing",
                (mm2px(10), img.shape[0] - mm2px(6)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    cv2.imwrite(str(out / "charuco_board.png"), img)
    print(f"wrote {len(a.ids)} markers and charuco_board.png to {out.resolve()} (300 dpi)")
    print("Print at 100 % scale, mount flat on card or foam board, then measure and record the real sizes.")


if __name__ == "__main__":
    main()
