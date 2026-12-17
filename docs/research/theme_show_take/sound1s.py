"""Sound, in 1 s steps: where each second of a recording sits in the source track (a repeating bar cannot fool a
whole second). Prints the median offset and every second that is more than 15 ms away from it."""
import subprocess, sys, numpy as np
R = 11025
src = np.load("demo2/track.npy")[::4].astype(np.float32)
for f in sys.argv[1:]:
    a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-vn", "-ac", "1", "-ar", str(R), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)
    n = 1 << int(np.ceil(np.log2(len(src) + R)))
    S = np.fft.rfft(src, n)
    offs = []
    for i in range(0, len(a) - R, R):
        c = np.fft.irfft(S * np.conj(np.fft.rfft(a[i:i + R], n)), n)[:len(src) - R]
        offs.append((np.argmax(c) - i) / R)
    o = np.array(offs)
    med = float(np.median(o))
    bad = [(i, round(float(v), 3)) for i, v in enumerate(o) if abs(v - med) > 0.015]
    print(f"{f.split('/')[-1]}: {len(o)} seconds of sound, median offset {med:.3f} s, seconds off the median by more than 15 ms: {bad}")
