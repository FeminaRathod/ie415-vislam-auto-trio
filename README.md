# IE415 — Visual–Inertial SLAM with Fiducial Landmark Anchors

*IE415 · Control of Autonomous Systems · The Auto Trio (Group 10)*

One Android phone, six surveyed ArUco markers, and a factor graph — indoor
trajectories that are metric, loop-consistent and in room coordinates, with no
tripod, motion capture or external sensors.

*Headline result: loop-closure discrepancy improves 9.7× in 5 of 5 experiments*
(mean revisit 1.334 m → 0.137 m). Metric scale to within 2 % from the printed
marker size alone.

![E1 trajectory, three modes](data/runs/E1_simple_run1/results/plot_topdown.png)

*Baseline drifts and needs a 0.742 Sim(3) scale fitted to ground truth; anchored
mode comes out at 0.980 — metric, in room coordinates, with no alignment.*

**The Auto Trio** — Sejal Patel (202401155), Purvi Nakum (202401172), Femina Rathod (202401457)

An Android phone records video, gyroscope and accelerometer data while a person walks through a room
with 8–10 ArUco markers. A Python pipeline on a laptop calibrates the camera and synchronises the sensor
clocks. It then tracks the camera with visual–inertial odometry and builds a marker map in a factor graph,
where every marker detection is a constraint. It shows the trajectory on the map and measures accuracy
against tape-measured ground truth.

Architecture: phone–laptop hybrid (handout §4.3) with offline processing (§4.5).

---

## 1. Install (Windows, PowerShell)

```powershell
# Python 3.11, 3.12 or 3.13 from python.org (tick "Add python.exe to PATH")
cd C:\IE415\ie415_vislam
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
python -m pytest                      # 21 fast tests, about 30 s
```

Linux / macOS: the same commands, but activate with `source .venv/bin/activate`.

If `import cv2` fails or ArUco is missing, run `pip uninstall opencv-python opencv-contrib-python`, then
`pip install opencv-contrib-python`. Having both packages installed breaks OpenCV.

## 2. Try it before you have data (synthetic)

```powershell
python tools\make_synthetic_dataset.py --out data_synthetic      # renders 2 runs, ~1 min each
streamlit run app.py                                             # set "Data folder" to data_synthetic
```

The synthetic data is a rendered 6 × 5 m room with 8 markers. It has one marker-free wall, a closed-loop
walk, a known 12 ms clock offset and a known camera–IMU rotation. **It is test data only.** It is labelled
`SYNTHETIC` everywhere, and `tools\fill_report.py` refuses to use it. Never report its numbers as results.

## 3. Full workflow with real data

| Step | Command / action | Output |
| --- | --- | --- |
| Print markers and board | `python tools\make_markers.py --out print --ids 0 1 2 3 4 5 6 7 8 9 --size-mm 160` | `print\marker_XX.png`, `print\charuco_board.png` (300 dpi) |
| Mount and survey | Fill `templates\marker_survey.csv` → `data\room\marker_survey.csv` | Marker ground truth |
| Calibrate | Record ~40 s of the board, then `python tools\calibrate.py calib.mp4 --out data\calibration\camera.json --square-mm <measured> --marker-mm <measured>` | `camera.json` (target RMS < 0.5 px) |
| Record | OpenCamera Sensors, following `templates\recording_checklist.md` | Video + CSVs on the phone |
| Import | `python tools\import_recording.py <phone CSV folder> --name E1_simple_run1 --experiment E1` | `data\runs\E1_simple_run1\` |
| Check sync | `python tools\check_recording.py data\runs\E1_simple_run1 --save` | `check_plot.png`, offset saved to manifest |
| Ground truth | Copy `templates\waypoints.csv` into the run folder; add the times you stood on each cross | `waypoints.csv` |
| Process | `python -m vislam.pipeline data\runs\E1_simple_run1` (all modes) or the app's **Process** tab | `results\<mode>\` |
| Evaluate | `python -m vislam.evaluate data\runs\E1_simple_run1` | `results\metrics.json`, `metrics_table.csv`, plots |
| All runs at once | `python tools\run_all.py --data data` | `data\results_summary.csv` |
| Report numbers | `python tools\fill_report.py --data data --fill report.md` | `data\placeholders.csv`, filled report |

**Experiment 4 (repeat run, map reuse):** after evaluating a slam run, its map in room coordinates is
`results\slam\markers_room.json`. In the repeat run's `manifest.yaml`, set
`relocalization_map: ../E1_simple_run1/results/slam/markers_room.json`, then run anchored mode. The second
run localises against the first run's map; it does not build a new one.

### Typical runtimes (laptop, one 45 s recording)
Front end 15–30 s, cached and shared by all modes. Optimiser 20–60 s per mode.

## 4. The three modes (same front end; they differ only in the factor graph)

| Mode | Marker factors | Gauge (fixes the free reference frame) | Used for |
| --- | --- | --- | --- |
| `baseline` | none | first pose fixed; scale from the accelerometer factor only | the required baseline (§6, item 11) |
| `slam` | markers are unknown variables | first pose fixed | mapping, loop closure, E1–E3, E5 |
| `anchored` | markers fixed (survey or saved map) | the fixed markers | relocalisation, E4 |

## 5. What is ours and what is reused (handout §13)

| Component | Status |
| --- | --- |
| OpenCV: ArUco detection, `solvePnPGeneric` (IPPE square), ChArUco detection and `calibrateCamera`, KLT, essential matrix, homography | reused, unmodified |
| SciPy: `least_squares` (trust-region solver), `Rotation` | reused, unmodified |
| Dataset format, import, validation | implemented by us (`dataset.py`) |
| Camera–IMU time-offset estimation (rank correlation on wiggle bursts) and rotation-based refinement | implemented by us (`sync.py`, `frontend.py`) |
| Camera–IMU rotation calibration from VO versus gyro rotations (Kabsch) | implemented by us (`imu.py`) |
| Gyro-aided two-point translation solver (avoids the planar-wall degeneracy) | implemented by us (`vo.py`); the idea follows Kneip, Chli & Siegwart, BMVC 2011 |
| Keyframing, parallax test, rotation-only fallback | implemented by us (`vo.py`, `frontend.py`) |
| Factor graph: all residuals, anisotropic marker noise model, accelerometer speed factor, on-manifold re-linearisation, robust marker initialisation, orientation pre-gating, chi-square gating | implemented by us (`graph.py`) |
| Marker map persistence, survey → pose, relocalisation | implemented by us (`mapio.py`, `pipeline.py`) |
| Evaluation metrics, alignment policy, plots | implemented by us (`evaluate.py`) |
| Streamlit interface | implemented by us (`app.py`) |
| Synthetic renderer and IMU simulator for testing | implemented by us (`synthetic.py`) |

## 6. Conventions (never mix them)

* `T_A_B` maps coordinates from frame B into frame A, so `p_A = T_A_B p_B`. Variables are named
  `T_world_cam`, `T_cam_marker`, and so on.
* Frames: **W** is the room (surveyed corner, z up). **C** is the camera (OpenCV: x right, y down,
  z forward). **I** is the IMU. **M** is the marker (centre; z out of the face).
* Time is seconds on the camera clock from the first frame, with `t_imu = t_cam + delta`.
* Units are metres, seconds, radians (degrees only in reports) and m/s².

## 7. Layout

```
app.py                 Streamlit interface
config/default.yaml    every tunable number, with units
vislam/                the package (se3, dataset, sync, calibration, markers, vo, imu, frontend,
                       graph, mapio, pipeline, evaluate, synthetic)
tools/                 command-line helpers (markers, calibrate, import, check, run_all, fill_report)
templates/             survey, waypoints, logbook, manifest, recording checklist
tests/                 pytest; `python -m pytest -m slow` adds the end-to-end rendered-video test
```

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `video width ... != calibration width` | Calibrated at another resolution or orientation | Recalibrate with the same app settings |
| Sync check: "weak correlation" | Wiggle too gentle, too violent, or missing | Re-record with a brisk 2 s wiggle at both ends |
| `R_cam_imu_source: UNKNOWN - IMU factors disabled` | Too little rotation to calibrate the extrinsic | Include the wiggles and at least one turn on the spot |
| Calibration RMS > 0.5 px | Blur, bent board, too few angles | Slower motion, flatter board, more tilted views |
| Many `ambiguous` detections | Markers seen nearly head-on and small | Larger markers, or more oblique viewing |
| Trajectory jumps at one instant | A wrong marker detection | Check `results\<mode>\observations.csv` (`used` column) and `outliers_dropped` in `diagnostics.json` |

## Results (The Auto Trio, Dec 2026)

Five experiments, 65.8 m of walking, three estimator modes on identical front-end output.

| Run | Baseline RMSE | SLAM | Anchored | Revisit (base to SLAM) |
|-----|------|------|------|------|
| E1 simple    | 1.159 | 1.107 | **0.613** | 0.271 to 0.237 |
| E2 loss 26 s | 1.322 | 1.333 | **1.034** | 0.685 to **0.001** |
| E3 loop x2   | **1.673** | 2.256 | 2.484 | 1.951 to **0.087** |
| E4 reloc     | 1.415 | **0.745** | 0.860 | 1.909 to 0.353 |
| E5 low light | 0.880 | 1.114 | **0.694** | 1.853 to **0.009** |

All metres. Headline: loop-closure discrepancy improves **9.7x in 5/5 runs**
(mean 1.334 to 0.137). Waypoint RMSE improves in 4/5; E3 is analysed in the report.
Calibration 0.446 px over 60 views. Camera-IMU offset 472 ms. Relocalisation 6/6 markers.

### Recordings

Raw video is excluded (GitHub caps files at 100 MB). The repository carries the
IMU streams, timestamps, manifests, calibration, marker survey and all results,
which is everything needed to re-run the estimator. Video is in the dataset
archive submitted alongside this repository.

### Raw recordings

All six source videos (ChArUco calibration plus the five experiment runs) are here:
https://drive.google.com/drive/folders/1bKIc3oO6UkCqRHIlUb72ZwB_7ffzzKnJ

They are excluded from this repository because GitHub caps files at 100 MB.
Everything else needed to re-run the estimator - IMU streams, frame timestamps,
manifests, calibration, marker survey and results - is in the repository and in
the dataset archive.
