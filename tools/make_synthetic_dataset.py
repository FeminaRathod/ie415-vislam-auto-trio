"""
Generate a SYNTHETIC dataset (rendered video + IMU + survey + waypoints) for testing.

    python tools/make_synthetic_dataset.py --out data_synthetic

Everything it writes is marked synthetic (folder names start with SYNTH_, manifests
carry synthetic: true, survey notes say SYNTHETIC). Use it to check that the software
works before you have recordings, and to demo the app. NEVER report its numbers as
experimental results.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vislam.synthetic import write_synthetic_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synthetic")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1],
                    help="one run per seed; the second can be used as a repeat run (E4)")
    a = ap.parse_args()
    for s in a.seeds:
        run = write_synthetic_dataset(a.out, seed=s,
                                      progress=lambda f, m: print(f"  [{f * 100:4.0f}%] {m}", end="\r"))
        print(f"\nwrote {run}")
    print("Done. These are SYNTHETIC test data.")


if __name__ == "__main__":
    main()
