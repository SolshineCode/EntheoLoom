"""Sound: compare a recording with its source track in 100 ms steps (offset jumps and silences = dropouts).
Picture: count repeated frames."""
import subprocess, sys, numpy as np
R = 11025
src = np.load("demo2/track.npy")[::4].astype(np.float32)
for f in sys.argv[1:]:
    a = np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",f,"-vn","-ac","1","-ar",str(R),"-f","f32le","-"],capture_output=True,check=True).stdout, np.float32)
    w = R // 4
    n = 1 << int(np.ceil(np.log2(len(src) + w)))
    S = np.fft.rfft(src, n)
    offs, holes = [], 0
    for i in range(0, len(a) - w, w):
        x = a[i:i+w]
        if np.sqrt((x**2).mean()) < 0.005:
            continue
        c = np.fft.irfft(S * np.conj(np.fft.rfft(x, n)), n)[:len(src)-w]
        offs.append((i / R, (np.argmax(c) - i) / R))
        z = np.abs(x) < 1e-4
        run = best = 0
        for v in z:
            run = run + 1 if v else 0; best = max(best, run)
        holes += best > R // 200
    o = np.array([p[1] for p in offs])
    jumps = int((np.abs(np.diff(o)) > 0.015).sum())
    fr = subprocess.run(["ffmpeg","-v","error","-i",f,"-an","-vf","scale=160:90,format=gray","-f","rawvideo","-"],capture_output=True,check=True).stdout
    v = np.frombuffer(fr, np.uint8).reshape(-1, 90, 160).astype(np.int16)
    d = np.abs(np.diff(v, axis=0)).mean((1,2))
    dup = d < 0.05
    print(f"{f.split('/')[-1]}: {len(a)/R:.1f}s sound, {jumps} timing jumps in {len(o)} quarter-seconds, drift {o.min():.2f}..{o.max():.2f}s, {holes} with a silent gap;"
          f" picture: {len(v)} frames, {int(dup.sum())} repeats")
