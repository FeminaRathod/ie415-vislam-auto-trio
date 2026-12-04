import os, shutil, subprocess, sys, pathlib, yaml
PH = r"C:\IE415\phone"
PR = pathlib.Path.cwd()
R = [("20261203_014624","E1_simple_run1","E1"),("20261203_024759","E2_markerloss_run1","E2"),
     ("20261203_031500","E3_loop_run1","E3"),("20261203_033850","E4_repeat_run1","E4"),
     ("20261203_035845","E5_difficult_run1","E5")]
P = {"WP0":(0.604,0.604),"WP1":(3.624,0.604),"WP2":(3.624,2.416),"WP3":(0.604,2.416)}
W = {"E1_simple_run1":[("WP0",6.24),("WP1",15.58),("WP2",25.83),("WP3",34.10),("WP0_end",43.82)],
 "E2_markerloss_run1":[("WP0",3.75),("WP1",17.22),("WP2",35.22),("WP3",46.91)],
 "E3_loop_run1":[("WP0",7.04),("WP1",19.65),("WP2",25.35),("WP3",36.09),("WP0b",44.75),("WP1b",57.35),("WP2b",61.93),("WP3b",71.28),("WP0_end",82.81)],
 "E4_repeat_run1":[("WP0",8.24),("WP1",20.43),("WP2",33.98),("WP3",43.62),("WP0b",58.18),("WP1b",69.06),("WP2b",81.49),("WP3b",89.04),("WP0_end",103.21)],
 "E5_difficult_run1":[("WP0",7.88),("WP1",19.14),("WP2",30.29),("WP3",39.51),("WP0_end",52.98)]}
def find(n, d=False):
    for root, dirs, files in os.walk(PH):
        for x in (dirs if d else files):
            if x == n: return pathlib.Path(root)/x
ok = 0
for vid, name, exp in R:
    v, f = find("VID_%s.mp4" % vid), find(vid, True)
    if not v or not f:
        print("!! MISSING", name); continue
    s = PR/"stage"/vid; s.mkdir(parents=True, exist_ok=True)
    for a, b in [("gyro","x_gyro"),("accel","x_accel"),("_imu_timestamps","x_timestamps")]:
        shutil.copyfile(f/("VID_%s%s.csv" % (vid, a)), s/(b+".csv"))
    d = PR/"data"/"runs"/name
    if d.exists(): shutil.rmtree(d)
    subprocess.run([sys.executable,"tools/import_recording.py",str(s),"--name",name,"--experiment",exp,
                    "--operator","Femina Rathod","--conditions","see logbook","--route","WP0-WP1-WP2-WP3-WP0",
                    "--video",str(v)], cwd=PR, check=True)
    m = yaml.safe_load((d/"manifest.yaml").read_text())
    m.update({"time_offset_s":0.472,"phone":"OPPO F27 Pro+ 5G (CPH2643)","camera_height_m":1.4,
              "calibration":"../../calibration/camera.json","survey":"../../room/marker_survey.csv","synthetic":False})
    (d/"manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
    L = ["# waypoint times recovered from stationary gyro intervals","name,x,y,z,t_s,yaw_deg"]
    for n, t in W[name]:
        x, y = P[n.rstrip("b").replace("_end","")]; L.append("%s,%.3f,%.3f,,%.2f," % (n,x,y,t))
    (d/"waypoints.csv").write_text("\n".join(L)+"\n")
    print("   OK", name, "(%d waypoints)" % len(W[name])); ok += 1
print("\n%d/5 runs ready." % ok)
