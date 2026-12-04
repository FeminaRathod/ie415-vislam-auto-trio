# Recording checklist (print one per session)

## Once per room (before any experiment)
- [ ] 8-10 markers printed at 100 %, mounted FLAT on card / foam board, black square measured with a ruler
- [ ] Markers at 1.2-1.6 m height on at least 3 walls, varied orientations; one stretch of wall left EMPTY (Experiment 2)
- [ ] Room corner chosen as origin; x and y walls marked; photo of the room taken
- [ ] Every marker surveyed (centre x, y, z, facing wall) into marker_survey.csv - measured twice
- [ ] 5-8 floor crosses taped and surveyed (x, y)
- [ ] ChArUco board printed, mounted, squares measured

## Phone settings (check EVERY session - they reset)
- [ ] OpenCamera Sensors: Camera2 API on, "Enable sync video IMU recording" on
- [ ] Video stabilisation OFF, OIS off if offered
- [ ] Same resolution as the calibration video (e.g. 1920x1080, 30 fps), same orientation (landscape)
- [ ] Focus locked, exposure locked, white balance locked
- [ ] Audio recording off (it can add frames)

## Every recording
- [ ] Hold still 3 s
- [ ] Brisk wrist wiggle for ~2 s: quick back-and-forth rotations, irregular, about 2-4 per second (not a violent shake)
- [ ] Hold still 1 s, then walk at a steady, normal pace (~0.5 m/s)
- [ ] Stop for 2 s on each floor cross (camera time for waypoints.csv)
- [ ] Turn on the spot at corners smoothly, not in one jerk
- [ ] At the end: hold still 1 s, wiggle ~2 s, hold still 3 s, stop
- [ ] Logbook row filled straight away
- [ ] Copy files to the laptop the same day; import; run tools/check_recording.py --save; check it says USABLE

## Calibration video (once, same settings as experiments)
- [ ] ~40 s, board filling a quarter to the whole frame, tilted up to ~45 deg, moved to all corners, slow motion
