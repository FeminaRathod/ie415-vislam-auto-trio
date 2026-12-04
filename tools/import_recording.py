"""
Copy one OpenCamera Sensors recording into data/runs/<name>/ with standard file names and a manifest.

    python tools/import_recording.py "D:\\phone\\DCIM\\OpenCamera\\20261103_101500" --name E1_simple_run1 --experiment E1 --conditions "lights on, normal pace"
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vislam.dataset import import_opencamera  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_folder")
    ap.add_argument("--name", required=True)
    ap.add_argument("--video")
    ap.add_argument("--runs", default="data/runs")
    ap.add_argument("--experiment", default="")
    ap.add_argument("--operator", default="")
    ap.add_argument("--conditions", default="")
    ap.add_argument("--route", default="")
    a = ap.parse_args()
    p = import_opencamera(a.csv_folder, a.runs, a.name, video=a.video, experiment=a.experiment,
                          operator=a.operator, conditions=a.conditions, route=a.route)
    print(f"imported -> {p}")
    print("next: python tools/check_recording.py", p, "--save")


if __name__ == "__main__":
    main()
