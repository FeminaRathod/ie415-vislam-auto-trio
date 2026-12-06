import glob, os, subprocess, imageio_ffmpeg
d = os.path.expanduser(r'~\Videos\Captures')
f = sorted(glob.glob(os.path.join(d, '*.mp4')))
order = []
for key in ['only marker', 'purvi', 'IE415']:
    m = [x for x in f if key.lower() in os.path.basename(x).lower()]
    if not m: raise SystemExit('MISSING: ' + key)
    order.append(m[0])
for i, p in enumerate(order, 1): print(i, os.path.basename(p))
ff = imageio_ffmpeg.get_ffmpeg_exe()
cmd = [ff, '-y']
for p in order: cmd += ['-i', p]
fc = ''
for i in range(3):
    fc += f'[{i}:v]scale=1920:1080:force_original_aspect_ratio=decrease,'
    fc += f'pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30[v{i}];'
    fc += f'[{i}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a{i}];'
fc += '[v0][a0][v1][a1][v2][a2]concat=n=3:v=1:a=1[v][a]'
out = os.path.join(os.path.expanduser('~'), 'Downloads', 'IE415_AutoTrio_Demo.mp4')
cmd += ['-filter_complex', fc, '-map', '[v]', '-map', '[a]',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-c:a', 'aac', out]
subprocess.run(cmd, check=True)
print('DONE ->', out, round(os.path.getsize(out)/1048576, 1), 'MB')
