# IE415 dataset - The Auto Trio (Group 10)

Five recorded experiments in a 4.23 x 3.02 m room with six surveyed ArUco markers
(DICT_4X4_50), captured on one OPPO F27 Pro+ 5G using OpenCamera Sensors.

## What is here

data/runs/<RUN>/manifest.yaml       operator, phone, lighting, route, camera height,
                                    camera-IMU time offset, calibration and survey refs
data/runs/<RUN>/imu_gyro.csv        gyroscope, ~399 Hz
data/runs/<RUN>/imu_accel.csv       accelerometer, ~399 Hz
data/runs/<RUN>/frame_timestamps.csv  per-frame capture times
data/runs/<RUN>/results/            metrics.json and plots for all three modes
data/calibration/camera.json        intrinsics, 0.446 px RMS over 60 ChArUco views
data/room/marker_survey.csv         marker id, side length, position, normal, wall
data/room/waypoints_*.csv           ground-truth waypoint positions and times

## Runs

E1_simple_run1      rectangle, all lights on
E2_markerloss_run1  rectangle with a deliberate marker-free stretch
E3_loop_run1        two laps, closed loop
E4_repeat_run1      same route as E3, relocalised against E3's saved map
E5_difficult_run1   rectangle, half the ceiling lights off, exposure held fixed

## Conventions

Lengths in metres, angles in degrees, times in seconds.
Room frame: origin at the surveyed corner, z up. Camera frame: OpenCV (x right, y down, z forward).
T_A_B maps frame-B coordinates into frame A.

## Video

Raw video is not in this archive (115-246 MB per run). All six source videos,
including the ChArUco calibration recording, are here:
https://drive.google.com/drive/folders/1bKIc3oO6UkCqRHIlUb72ZwB_7ffzzKnJ

## Reproducing

See the repository README: https://github.com/FeminaRathod/ie415-vislam-auto-trio (tag v1.0)
Section 2 runs the whole pipeline on synthetic data with no recordings needed.
