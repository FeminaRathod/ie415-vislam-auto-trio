"""
Process and evaluate every run, then build the comparison table for the report.

    python tools/run_all.py --data data
    python tools/run_all.py --data data --only E1_simple_run1 E3_loop_run1

For each run: baseline + slam + anchored (anchored uses the manifest's relocalization_map if
set - Experiment 4 - otherwise the survey), then evaluation. Writes data/results_summary.csv.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vislam.config import load_config  # noqa: E402
from vislam.evaluate import evaluate_run  # noqa: E402
from vislam.pipeline import run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--modes", nargs="+", default=["baseline", "slam", "anchored"])
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    runs = sorted(p for p in (Path(a.data) / "runs").iterdir() if p.is_dir())
    if a.only:
        runs = [p for p in runs if p.name in a.only]
    tables = []
    for r in runs:
        print(f"\n=== {r.name}")
        for m in a.modes:
            try:
                run(r, m, cfg)
            except Exception as e:  # noqa: BLE001
                print(f"  [{m}] skipped: {e}")
        try:
            evaluate_run(r, cfg)
            tables.append(pd.read_csv(r / "results" / "metrics_table.csv"))
        except Exception as e:  # noqa: BLE001
            print(f"  [evaluate] failed: {e}")
    if tables:
        out = Path(a.data) / "results_summary.csv"
        pd.concat(tables).to_csv(out, index=False)
        print(f"\nsummary -> {out}")


if __name__ == "__main__":
    main()
