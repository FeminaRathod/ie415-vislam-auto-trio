"""
Turn evaluated runs into the values for the report's [[PLACEHOLDER]] tokens.

    python tools/fill_report.py --data data                       # writes data/placeholders.csv
    python tools/fill_report.py --data data --fill report.md      # also writes report.filled.md

Runs are grouped by the 'experiment' field of their manifest (E1..E5). With several runs of one
experiment the value is "mean +- std (n=k)". SYNTHETIC runs are always skipped. A token with no
data stays as [[TOKEN]] so a missing result can never be mistaken for a real one.

Tokens:  [[E<n>_<METRIC>_<MODE>]]   METRIC: RMSE ENDPOINT DRIFT MAXERR HEADING MARKERERR REVISIT
                                     MODE:   BASE SLAM ANCH          (metres, except HEADING deg, DRIFT m/m)
         [[E<n>_DETRATE]] [[E<n>_LOSS_S]] [[E<n>_RUNS]] [[E<n>_PATH_M]]
         [[E4_RELOC_TIME_S]] [[E4_RELOC_RECOG]]
         [[CALIB_RMS_PX]] [[CALIB_VIEWS]] [[SYNC_DELTA_MS]] [[SYNC_REFINED_MS]] [[RCI_RESID_DEG]]
         [[GYRO_RATE_HZ]] [[ACCEL_RATE_HZ]] [[FPS]] [[RUNTIME_S]]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MODES = {"baseline": "BASE", "slam": "SLAM", "anchored": "ANCH"}
METRICS = {"rmse_m": "RMSE", "endpoint_err_m": "ENDPOINT", "drift_per_m": "DRIFT", "max_err_m": "MAXERR",
           "heading_err_deg_mean": "HEADING", "marker_err_mean_m": "MARKERERR", "revisit_discrepancy_max_m": "REVISIT"}


def fmt(vals, digits=3):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return None
    if len(vals) == 1:
        return f"{vals[0]:.{digits}f}"
    return f"{np.mean(vals):.{digits}f} +- {np.std(vals, ddof=1):.{digits}f} (n={len(vals)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--fill", help="a .md or .txt export of the report to fill in")
    a = ap.parse_args()
    data = Path(a.data)
    groups = {}
    for mj in sorted((data / "runs").glob("*/results/metrics.json")):
        m = json.loads(mj.read_text())
        if m.get("synthetic"):
            continue
        exp = (m.get("experiment") or "").strip().upper()[:2]
        if re.fullmatch(r"E[1-5]", exp):
            groups.setdefault(exp, []).append((mj.parent.parent, m))
    tok = {}
    diag_all = []
    for exp, items in groups.items():
        tok[f"{exp}_RUNS"] = str(len(items))
        for mode, mt in MODES.items():
            for key, name in METRICS.items():
                v = fmt([it[1]["modes"].get(mode, {}).get(key) for it in items], 1 if name == "HEADING" else 3)
                if v:
                    tok[f"{exp}_{name}_{mt}"] = v
        det = [it[1].get("detection", {}) for it in items]
        v = fmt([d.get("detection_rate") * 100 if d.get("detection_rate") is not None else None for d in det], 1)
        if v:
            tok[f"{exp}_DETRATE"] = v
        v = fmt([max([g["duration_s"] for g in d.get("marker_free_intervals", [])], default=None) for d in det], 1)
        if v:
            tok[f"{exp}_LOSS_S"] = v
        v = fmt([it[1]["modes"].get("slam", it[1]["modes"].get("baseline", {})).get("path_length_m") for it in items], 2)
        if v:
            tok[f"{exp}_PATH_M"] = v
        if exp == "E4":
            rl = [it[1]["modes"].get("anchored", {}).get("relocalization", {}) for it in items]
            v = fmt([r.get("time_to_first_mapped_marker_s") for r in rl], 2)
            if v:
                tok["E4_RELOC_TIME_S"] = v
            rec = [f"{r.get('map_markers_recognised')}/{r.get('map_markers')}" for r in rl if r]
            if rec:
                tok["E4_RELOC_RECOG"] = ", ".join(rec)
        for run_dir, _ in items:
            p = run_dir / "results" / "slam" / "diagnostics.json"
            if p.exists():
                diag_all.append(json.loads(p.read_text()))
    if diag_all:
        fe = [d["frontend"] for d in diag_all]
        v = fmt([f.get("time_offset_s", 0) * 1e3 for f in fe], 1)
        tok["SYNC_DELTA_MS"] = v
        tok["SYNC_REFINED_MS"] = fmt([f.get("time_offset_refined_s", 0) * 1e3 for f in fe], 1)
        tok["RCI_RESID_DEG"] = fmt([f.get("R_cam_imu_fit", {}).get("median_residual_deg") for f in fe], 2)
        tok["RUNTIME_S"] = fmt([d.get("total_runtime_s") for d in diag_all], 1)
    calib = data / "calibration" / "camera.json"
    if calib.exists():
        c = json.loads(calib.read_text())
        if not c.get("synthetic"):
            tok["CALIB_RMS_PX"] = f"{c['rms_px']:.3f}"
            tok["CALIB_VIEWS"] = str(c.get("n_views"))
    for rep in sorted((data / "runs").glob("*/results/sync_report.json"))[:1]:
        r = json.loads(rep.read_text())
        tok["GYRO_RATE_HZ"] = str(r["gyro"]["mean_rate_hz"])
        tok["ACCEL_RATE_HZ"] = str(r["accel"]["mean_rate_hz"])
        tok["FPS"] = str(r["frames"]["mean_rate_hz"])
    out = data / "placeholders.csv"
    with open(out, "w", encoding="utf-8") as f:
        f.write("token,value\n")
        for k in sorted(tok):
            if tok[k] is not None:
                f.write(f"[[{k}]],\"{tok[k]}\"\n")
    print(f"{len(tok)} tokens -> {out}")
    if a.fill:
        src = Path(a.fill)
        text = src.read_text(encoding="utf-8")
        filled = re.sub(r"\[\[([A-Z0-9_]+)\]\]", lambda m: tok.get(m.group(1)) or m.group(0), text)
        dst = src.with_name(src.stem + ".filled" + src.suffix)
        dst.write_text(filled, encoding="utf-8")
        left = sorted(set(re.findall(r"\[\[([A-Z0-9_]+)\]\]", filled)))
        print(f"filled -> {dst};  still missing: {', '.join(left) if left else 'none'}")


if __name__ == "__main__":
    main()
