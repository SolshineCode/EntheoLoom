"""Does the small ffmpeg do everything the program asks of it, with the same result as a full build?

    python compare.py OLD_FOLDER NEW_FOLDER WORK_FOLDER [--report FILE.md]        (folders that hold ffmpeg.exe and ffprobe.exe)

Every call goes through the program's own functions. Reading: the full build makes a file of every kind people import,
and both must give the same pictures, the same sound and the same facts about it. Writing: both write what the program
writes, and the stored pictures and sound are compared packet by packet. Run in the workflow; needs a checkout with numpy.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import traceback
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from loopkit import encode as lk_encode  # noqa: E402
from loopkit import ingest_media as im  # noqa: E402
from loopkit import stills  # noqa: E402
from stage import avsync, demo_pilot, offline, offline_audio, quality, reactcheck, recorder  # noqa: E402
from stage.decode.mov import Movie  # noqa: E402

W, H, N, FPS = 192, 108, 48, 24
ROWS = []


def row(part, what, same, detail=""):
    ROWS.append((part, what, same, str(detail)))
    print(f"{'same     ' if same else 'DIFFERENT'} {part:8} {what}  {str(detail)[:300]}", flush=True)


def attempt(part, what, fn):
    """fn() -> (same, detail); an exception is a difference with its reason."""
    try:
        row(part, what, *fn())
    except Exception as ex:                                                 # noqa: BLE001
        traceback.print_exc()
        row(part, what, False, f"{type(ex).__name__}: {ex}"[:300])


def run(cmd, data=None):
    r = subprocess.run([str(c) for c in cmd], input=data, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"{' '.join(str(c) for c in cmd)[:200]}: {r.stderr.decode('utf-8', 'replace').strip()[-300:]}")
    return r.stdout


def moving(n=N, w=W, h=H, alpha=False):
    """Test pictures: colours, hard edges, noise and movement."""
    y, x = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 40, (h, w), np.uint8)
    out = []
    for i in range(n):
        p = np.stack([(x * 2 + i * 5) % 256, (y * 3 + i * 3) % 256, ((x // 12 + y // 12 + i) % 2) * 200 + noise], -1).astype(np.uint8)
        if alpha:
            r = np.hypot(x - w / 2 - 20 * np.sin(i / 5), y - h / 2)
            p = np.dstack([p, np.clip((44 - r) * 12, 0, 255).astype(np.uint8)])
        out.append(p)
    return out


def packets(full, path, stream):
    """What is stored, packet by packet, as the full build sees it: [(time, length, digest)]."""
    text = run([full, "-v", "error", "-i", path, "-map", f"0:{stream}:0", "-c", "copy", "-f", "framemd5", "-"]).decode()
    return [tuple(x.strip() for x in line.split(",")[1:]) for line in text.splitlines() if line and not line.startswith("#")]


def decoded(full, path, stream):
    """The pictures (or sound) in a file as the full build decodes them."""
    fmt = ["-pix_fmt", "yuv420p"] if stream == "v" else ["-c:a", "pcm_f32le"]
    return run([full, "-v", "error", "-i", path, "-map", f"0:{stream}:0", *fmt, "-f", "rawvideo" if stream == "v" else "f32le", "-"])


def alike(full, p, q, stream):
    """(same?, how): the stored bytes, else the decoded pictures or sound (an encoder's note of its own version may differ)."""
    a, b = packets(full, p, stream), packets(full, q, stream)
    if a == b:
        return True, "stored bytes identical"
    x, y = decoded(full, p, stream), decoded(full, q, stream)
    note = f"{sum(i != j for i, j in zip(a, b))} of {len(b)} packets differ"
    if x == y and len(a) == len(b):
        return True, f"decoded result identical ({note})"
    if len(x) != len(y):
        return False, f"lengths {len(x)} and {len(y)}"
    if stream == "a":
        d = np.abs(np.frombuffer(x, "<f4") - np.frombuffer(y, "<f4"))
        return bool(d.max() < 1 / 16384), f"sound differs by at most {d.max():.7f} of full scale ({note})"
    d = np.abs(np.frombuffer(x, np.uint8).astype(int) - np.frombuffer(y, np.uint8))
    return False, f"pictures differ by at most {d.max()}, {d.mean():.4f} on average ({note})"


def pcm(seconds=3.0, sr=48000):
    t = np.arange(int(seconds * sr)) / sr
    x = np.stack([0.4 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 1330 * t), 0.3 * np.sin(2 * np.pi * (200 + 300 * t) * t)], 1)
    return (x * 32767).astype("<i2").tobytes()


VIDEOS = {                                                                  # name: (file, encoder arguments, needs alpha pictures)
    "H.264 mp4": ("h264.mp4", "-c:v libx264 -pix_fmt yuv420p", 0), "H.264 10 bit mkv": ("h264_10.mkv", "-c:v libx264 -pix_fmt yuv420p10le", 0),
    "H.265 mov": ("hevc.mov", "-c:v libx265 -pix_fmt yuv420p -tag:v hvc1", 0), "H.265 10 bit mp4": ("hevc10.mp4", "-c:v libx265 -pix_fmt yuv420p10le", 0),
    "AV1 mp4": ("av1.mp4", "-c:v libsvtav1 -pix_fmt yuv420p", 0), "AV1 webm": ("av1.webm", "-c:v libaom-av1 -cpu-used 8 -pix_fmt yuv420p", 0),
    "VP9 webm": ("vp9.webm", "-c:v libvpx-vp9 -pix_fmt yuv420p", 0), "VP8 webm": ("vp8.webm", "-c:v libvpx -b:v 1M -pix_fmt yuv420p", 0),
    "VP9 webm, transparent": ("vp9a.webm", "-c:v libvpx-vp9 -pix_fmt yuva420p", 1), "VP8 webm, transparent": ("vp8a.webm", "-c:v libvpx -b:v 1M -auto-alt-ref 0 -pix_fmt yuva420p", 1),
    "ProRes 422 mov": ("prores.mov", "-c:v prores_ks -profile:v 3", 0), "ProRes 4444 mov, transparent": ("prores4.mov", "-c:v prores_ks -profile:v 4 -pix_fmt yuva444p10le", 1),
    "DNxHR mov": ("dnxhr.mov", "-c:v dnxhd -profile:v dnxhr_hq -s 1280x720 -pix_fmt yuv422p", 0), "CineForm mov": ("cfhd.mov", "-c:v cfhd -s 256x144 -pix_fmt yuv422p10le", 0),
    "Animation mov, transparent": ("qtrle.mov", "-c:v qtrle -pix_fmt argb", 1), "PNG mov, transparent": ("png.mov", "-c:v png -pix_fmt rgba", 1),
    "Motion JPEG avi": ("mjpeg.avi", "-c:v mjpeg -q:v 3 -pix_fmt yuvj420p", 0), "MPEG-4 avi": ("mpeg4.avi", "-c:v mpeg4 -q:v 3", 0), "Xvid avi": ("xvid.avi", "-c:v libxvid -q:v 3", 0),
    "MPEG-2 mkv": ("mpeg2.mkv", "-c:v mpeg2video -q:v 3", 0), "Windows Media in avi": ("wmv.avi", "-c:v wmv2 -q:v 3", 0), "H.263 avi": ("h263.avi", "-c:v flv -q:v 3", 0),
    "FFV1 mkv": ("ffv1.mkv", "-c:v ffv1 -pix_fmt yuv444p", 0), "UT Video avi": ("ut.avi", "-c:v utvideo -pix_fmt gbrp", 0), "HuffYUV avi": ("huff.avi", "-c:v huffyuv -pix_fmt yuv422p", 0),
    "raw avi": ("raw.avi", "-c:v rawvideo -pix_fmt bgr24", 0), "Theora mkv": ("theora.mkv", "-c:v libtheora -q:v 7", 0), "Cinepak avi": ("cinepak.avi", "-c:v cinepak", 0),
    "Hap mov": ("hap.mov", "-c:v hap -format hap", 0), "Hap Alpha mov": ("hapa.mov", "-c:v hap -format hap_alpha", 1), "Hap Q mov": ("hapq.mov", "-c:v hap -format hap_q", 0),
    "animated GIF": ("anim.gif", "-c:v gif", 0), "animated PNG": ("anim.png", "-c:v apng -f apng", 1), "turned phone video": ("turned.mp4", "", 0), "uneven frame times mkv": ("vfr.mkv", "", 0),
}
STILLS = {"PNG": ("s.png", "-c:v png -pix_fmt rgba"), "PNG 16 bit": ("s16.png", "-c:v png -pix_fmt rgba64be"), "PNG grey": ("sg.png", "-c:v png -pix_fmt gray"),
          "PNG palette": ("sp.png", "-c:v png -pix_fmt pal8"), "JPEG": ("s.jpg", "-c:v mjpeg -q:v 3 -pix_fmt yuvj420p"), "JPEG 4:4:4": ("s444.jpeg", "-c:v mjpeg -q:v 3 -pix_fmt yuvj444p"),
          "WebP": ("s.webp", "-c:v libwebp -pix_fmt yuva420p"), "WebP lossless": ("sl.webp", "-c:v libwebp -lossless 1 -pix_fmt bgra"), "BMP": ("s.bmp", "-c:v bmp -pix_fmt bgr24"),
          "TIFF": ("s.tif", "-c:v tiff -compression_algo raw -pix_fmt rgba"), "TIFF LZW": ("slzw.tiff", "-c:v tiff -compression_algo lzw -pix_fmt rgb24"),
          "TIFF deflate": ("sdef.tiff", "-c:v tiff -compression_algo deflate -pix_fmt rgb48le"), "GIF": ("s.gif", "-c:v gif")}
SOUNDS = {"MP3": ("a.mp3", "-c:a libmp3lame"), "WAV": ("a.wav", "-c:a pcm_s16le"), "WAV 24 bit": ("a24.wav", "-c:a pcm_s24le"), "FLAC": ("a.flac", "-c:a flac"), "AAC m4a": ("a.m4a", "-c:a aac"),
          "Ogg Vorbis": ("a.ogg", "-c:a libvorbis"), "Opus": ("a.opus", "-c:a libopus"), "ALAC m4a": ("alac.m4a", "-c:a alac"), "44.1 kHz mono WAV": ("a44.wav", "-ar 44100 -ac 1")}


def read_videos(old, new, work):
    raw = {a: b"".join(p.tobytes() for p in moving(alpha=bool(a))) for a in (0, 1)}
    for name, (file, args, alpha) in VIDEOS.items():
        p = work / file

        def one():
            if file == "turned.mp4":
                run([old, "-y", "-v", "error", "-display_rotation", "90", "-i", work / "h264.mp4", "-c", "copy", p])
            elif file == "vfr.mkv":
                run([old, "-y", "-v", "error", "-i", work / "h264.mp4", "-vf", "select=not(eq(mod(n\\,5)\\,2))", "-fps_mode", "vfr", "-c:v", "libx264", p])
            else:
                run([old, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba" if alpha else "rgb24", "-s", f"{W}x{H}", "-r", FPS, "-i", "-", *args.split(), p], raw[alpha])
            a, b = im.probe(p, str(old)), im.probe(p, str(new))
            fmt = "rgba" if im.has_alpha(p, str(old), a) else "rgb24"
            same = a == b and im.has_alpha(p, str(new), b) == (fmt == "rgba")
            size = (a.width, a.height)
            fa, fb = (list(im.iter_frames(p, str(f), size, info=i, pix_fmt=fmt)) for f, i in ((old, a), (new, b)))
            cut = [np.stack(list(im.iter_frames(p, str(f), (96, 54), 5, 12, i))) for f, i in ((old, a), (new, b))]
            same = same and len(fa) == len(fb) > 0 and all(np.array_equal(x, y) for x, y in zip(fa, fb)) and np.array_equal(*cut)
            return same, f"{len(fb)} frames, {fmt}" + ("" if a == b else f", {a} / {b}")
        attempt("read", name, one)


def read_stills(old, new, work):
    pic = moving(1, alpha=True)[0].tobytes()
    for name, (file, args) in STILLS.items():
        p = work / file

        def one():
            run([old, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-i", "-", *args.split(), "-frames:v", "1", p], pic)
            got = []
            for f in (old, new):
                info = stills.still_info(p, str(f))
                got.append((info, stills.decode_still(p, str(f), 2048, info), stills.decode_still(p, str(f), 60, info)))
            (ia, a, sa), (ib, b, sb) = got
            return ia == ib and ia is not None and np.array_equal(a, b) and np.array_equal(sa, sb), f"{b.shape[1]}x{b.shape[0]}, and scaled to {sb.shape[1]}x{sb.shape[0]}"
        attempt("read", f"still {name}", one)

    def turned():
        from PIL import Image
        im_ = Image.fromarray(moving(1)[0])
        ex = Image.Exif()
        ex[0x0112] = 6
        p = work / "exif.jpg"
        im_.save(p, exif=ex, quality=92)
        a, b = (stills.decode_still(p, str(f), 2048) for f in (old, new))
        return np.array_equal(a, b) and b.shape[0] > b.shape[1], f"stored {W}x{H}, shown {b.shape[1]}x{b.shape[0]}"
    attempt("read", "still JPEG turned by its EXIF note", turned)

    def animated_webp():
        from PIL import Image
        p = work / "anim.webp"
        fr = [Image.fromarray(x) for x in moving(6)]
        fr[0].save(p, save_all=True, append_images=fr[1:], duration=50, lossless=True)
        out = []
        for f in (old, new):
            try:
                out.append((im.probe(p, str(f)), len(list(im.iter_frames(p, str(f))))))
            except (ValueError, RuntimeError) as ex:
                out.append(type(ex).__name__)
        return out[0] == out[1], out[1]
    attempt("read", "animated WebP", animated_webp)


def read_sounds(old, new, work):
    for name, (file, args) in SOUNDS.items():
        p = work / file

        def one():
            run([old, "-y", "-v", "error", "-f", "s16le", "-ar", "48000", "-ac", "2", "-i", "-", *args.split(), p], pcm())
            a, b = offline_audio.decode_audio(p, old), offline_audio.decode_audio(p, new)
            c, d = avsync.decode_audio(p, old), avsync.decode_audio(p, new)
            worst = float(np.abs(a - b).max()) if a.shape == b.shape else None
            ok = worst is not None and worst < 1 / 16384 and c.shape == d.shape and float(np.abs(c - d).max()) < 1 / 16384    # at most the last bit
            return ok, f"{len(b)} samples, " + ("identical" if np.array_equal(a, b) and np.array_equal(c, d) else f"largest difference {worst} of full scale")
        attempt("read", f"sound {name}", one)


def write_loops(old, new, work):
    for codec in ("hap", "hap_alpha", "hap_q", "h264_intra"):
        def one():
            out = []
            for tag, f in (("old", old), ("new", new)):
                p = work / f"loop_{codec}_{tag}{'.mp4' if codec == 'h264_intra' else '.mov'}"
                with lk_encode.LoopWriter(str(f), p, (W // 4 * 4, H // 4 * 4), Fraction(30000, 1001), codec, 24) as w:
                    for x in moving(24, W // 4 * 4, H // 4 * 4, alpha=codec == "hap_alpha"):
                        w.write(x)
                out.append(p)
            ok, how = alike(old, *out, "v")
            facts = [(m.codec, m.width, m.height, m.rate, m.declared) for m in map(Movie, out)]
            tags = [run([old.with_name("ffprobe.exe"), "-v", "error", "-of", "json", "-show_entries", "stream=color_range,color_space,color_primaries,color_transfer,pix_fmt", p]) for p in out]
            return ok and facts[0] == facts[1] and tags[0] == tags[1], f"{facts[1][4]} frames, {out[1].stat().st_size} bytes (old {out[0].stat().st_size}), {how}"
        attempt("write", f"library clip {codec}", one)

    def thumb():
        a, b = work / "t_old.jpg", work / "t_new.jpg"
        for f, p in ((old, a), (new, b)):
            im.write_thumbnail(moving(1)[0], str(f), p)
        return alike(old, a, b, "v")
    attempt("write", "thumbnail JPEG", thumb)


def write_recordings(old, new, work):
    pics = b"".join(np.dstack([p, np.zeros(p.shape[:2], np.uint8)])[::-1].tobytes() for p in moving(150, 320, 180))
    (work / "sound.pcm").write_bytes(pcm(5.0))
    have = {f: set(recorder.probe_encoders(str(f))) for f in (old, new)}
    row("write", "recording encoders that work on this machine", have[old] == have[new], f"{sorted(have[new])} (old {sorted(have[old])})")
    for enc in sorted(have[old] & have[new]):
        def one():
            detail, same = [], True
            for quality_ in recorder.QUALITIES:
                kept = []
                for tag, f in (("old", old), ("new", new)):
                    d = work / f"rec_{enc}_{quality_}_{tag}"
                    d.mkdir(exist_ok=True)
                    run(recorder.encode_cmd(str(f), (320, 180), 30, enc, quality_, "native", d / "video.mp4"), pics)
                    run(recorder.encode_cmd(str(f), (320, 180), 30, enc, quality_, "native", d / "seg_%03d.ts", segment=60), pics)
                    (d / "all.txt").write_text("".join(f"file '{p.name}'\n" for p in sorted(d.glob("seg_*.ts"))))
                    run(recorder.mux_cmd(str(f), d / "video.mp4", work / "sound.pcm", d / "take.mp4"))
                    run(recorder.mux_cmd(str(f), d / "video.mp4", work / "sound.pcm", d / "padded.mp4", pad=True))
                    run(recorder.mux_cmd(str(f), d / "all.txt", work / "sound.pcm", d / "replay.mp4", concat=True))
                    run(recorder.mux_cmd(str(f), d / "video.mp4", None, d / "silent.mp4"))
                    kept.append([d, [len(list(d.glob("seg_*.ts"))), (d / "list.csv").read_text(), recorder.probe_duration(str(f), d / "take.mp4")]])
                looks = [alike(old, kept[0][0] / n, kept[1][0] / n, s) for n, s in
                         (("video.mp4", "v"), ("take.mp4", "v"), ("take.mp4", "a"), ("padded.mp4", "a"), ("replay.mp4", "v"), ("replay.mp4", "a"), ("silent.mp4", "v"))]
                same = same and all(x[0] for x in looks) and kept[0][1] == kept[1][1]
                detail.append(f"{quality_}: {kept[1][1][0]} segments, {kept[1][1][2][1]} s, " + "; ".join(sorted({x[1] for x in looks})))
            return same, "; ".join(detail)
        attempt("write", f"recording with {enc}: take, sound, replay from segments", one)


def write_exports(old, new, work):
    def one():
        kept, files = [], []
        for tag, f in (("old", old), ("new", new)):
            v, out = work / f"off_{tag}.mp4", work / f"off_{tag}_sound.mp4"
            run(offline.encode_cmd(f, v, (320, 180), 60), b"".join(p.tobytes() for p in moving(120, 320, 180)))
            wav = work / "track.wav"
            run([old, "-y", "-v", "error", "-f", "s16le", "-ar", "48000", "-ac", "2", "-i", "-", wav], pcm(2.0))
            run(offline_audio.mux_cmd(f, v, wav, out))
            silent = work / f"off_{tag}_silent.mp4"
            silent.write_bytes(out.read_bytes())
            assert demo_pilot.probe_has_audio(silent, str(f)) and demo_pilot.make_silent(silent, str(f)) and not demo_pilot.probe_has_audio(silent, str(f))
            files.append((v, out, silent))
            kept.append([quality.probe_fps(out, str(f)),
                         repr(quality.check_recording(out, str(f))), hashlib.sha256(reactcheck.decode_rgb(out, f).tobytes()).hexdigest(),
                         hashlib.sha256(b"".join(x.tobytes() for x in quality.decode_frames(out, str(f)))).hexdigest(), hashlib.sha256(avsync.decode_gray(out, f).tobytes()).hexdigest()])
        (v0, o0, s0), (v1, o1, s1) = files
        looks = [alike(old, v0, v1, "v"), alike(old, o0, o1, "v"), alike(old, o0, o1, "a"), alike(old, s0, s1, "v")]
        return all(x[0] for x in looks) and kept[0] == kept[1], f"{kept[1][0]:g} fps, checks give the same numbers, " + "; ".join(sorted({x[1] for x in looks}))
    attempt("write", "offline export with a soundtrack, its checks, sound removed", one)


def devices(old, new, _work):
    def one():
        out = []
        for f in (old, new):
            r = subprocess.run([str(f), "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"], capture_output=True, timeout=60)
            out.append(sorted(re.sub(r"^\[[^]]*\]\s*", "", x) for x in r.stderr.decode("utf-8", "replace").splitlines() if x.strip()))
        return out[0] == out[1], " / ".join(out[1])[:200]
    attempt("devices", "listing the webcams", one)


def facts(folder):
    f = folder / "ffmpeg.exe"
    v = run([f, "-version"]).decode().splitlines()
    text = " ".join(run([f, "-hide_banner", "-L"]).decode().split())
    m = re.search(r"version (\d)[^.]*?of the License", text)
    names = {w: sum(1 for x in run([f, "-hide_banner", f"-{w}"]).decode().splitlines()[1:] if re.match(r"^ [A-Z. |]{2,8} \S", x)) for w in ("decoders", "encoders", "filters", "demuxers", "muxers")}
    need = [p for p in folder.iterdir() if p.suffix in (".exe", ".dll") and p.name != "ffplay.exe"]
    t = []
    for _ in range(5):
        a = time.perf_counter()
        run([f, "-version"])
        t.append(time.perf_counter() - a)
    return dict(version=v[0].split()[2], licence="GPL version " + (m[1] if m else "?") + " or later", mb=sum(p.stat().st_size for p in need) / 1e6, start_ms=min(t) * 1000, **names)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("old", "new", "work"):
        ap.add_argument(a, type=Path)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()
    old, new = a.old.resolve() / "ffmpeg.exe", a.new.resolve() / "ffmpeg.exe"
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    for part in (read_videos, read_stills, read_sounds, write_loops, write_recordings, write_exports, devices):
        part(old, new, work)
    fo, fn = facts(old.parent), facts(new.parent)
    good = sum(r[2] for r in ROWS)
    lines = [f"### Small ffmpeg against the full build: {good} of {len(ROWS)} the same", "", "| | full build | small build |", "|---|---|---|"]
    lines += [f"| {k} | {fo[k]:.1f} | {fn[k]:.1f} |" if isinstance(fo[k], float) else f"| {k} | {fo[k]} | {fn[k]} |" for k in fo]
    lines += ["", "| | | what | detail |", "|---|---|---|---|"] + [f"| {'same' if s else '**DIFFERENT**'} | {p} | {w} | {d.replace('|', '/').replace(chr(10), ' ')[:300]} |" for p, w, s, d in ROWS]
    text = "\n".join(lines) + "\n"
    print(text)
    if a.report:
        a.report.write_text(text, encoding="utf-8")
        a.report.with_suffix(".json").write_text(json.dumps(dict(old=fo, new=fn, rows=ROWS), indent=1), encoding="utf-8")
    return 0 if good == len(ROWS) else 1


if __name__ == "__main__":
    sys.exit(main())
