"""Videos with real transparency (an animated GIF with a transparent background, ProRes 4444, VP9 with alpha) keep it:
the clip is Hap Alpha with alpha "channel", the crossfade blends alpha too, and an opaque source stays on the old path.
The test GIFs are drawn with Pillow (ffmpeg cannot write a GIF with a transparent background from lavfi easily)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import encode as enc  # noqa: E402
from loopkit import ingest as ing  # noqa: E402
from loopkit import ingest_loops as il  # noqa: E402
from loopkit import ingest_media as im  # noqa: E402

INFO = enc.find_ffmpeg()
FF = INFO.path
needs_ff = pytest.mark.skipif(not FF, reason="no ffmpeg")
needs_hap = pytest.mark.skipif(not (FF and INFO.hap), reason="no ffmpeg with a HAP encoder")
NOWIN = dict(creationflags=0x08000000) if sys.platform == "win32" else {}
W, H = 64, 48


def square_frames(n=60, period=20):
    """RGBA frames: transparent background, an opaque red 12x16 square sliding right."""
    out = np.zeros((n, H, W, 4), np.uint8)
    for i in range(n):
        x = 4 + (i % period) * 2
        out[i, 16:32, x:x + 12] = (255, 40, 40, 255)
    return out


def make_alpha_gif(path, n=60, fps=25):
    Image = pytest.importorskip("PIL.Image")
    frames = [Image.fromarray(f, "RGBA") for f in square_frames(n)]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, disposal=2,
                   transparency=0)
    return Path(path)


def make_opaque_gif(path, frames=60, rate=25):
    r = subprocess.run([FF, "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size={W}x{H}:rate={rate}",
                        "-frames:v", str(frames), "-loop", "0", str(path)], capture_output=True, **NOWIN)
    assert r.returncode == 0, r.stderr
    return Path(path)


def encode_raw(path, frames, args):
    n, h, w, _ = frames.shape
    r = subprocess.run([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
                        "-framerate", "25", "-i", "-"] + args + [str(path)],
                       input=np.ascontiguousarray(frames).tobytes(), capture_output=True, **NOWIN)
    assert r.returncode == 0, r.stderr.decode()
    return Path(path)


def decode_all_rgba(path, w, h):
    r = subprocess.run([FF, "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgba", "-"],
                       capture_output=True, **NOWIN)
    assert r.returncode == 0, r.stderr.decode()
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, h, w, 4)


def check_alpha_clip(clip, frames_expected=None):
    sc = clip.sidecar
    assert sc["codec"] == "hap_alpha" and sc["alpha"] == "channel" and sc["alpha_premultiplied"] is False
    assert sc["video"].endswith(".mov")
    out = decode_all_rgba(clip.dir / sc["video"], sc["width"], sc["height"])
    assert len(out) == sc["frames"]
    if frames_expected is not None:
        assert len(out) == frames_expected
    a = out[..., 3]
    assert (a[:, :4, :4] == 0).all() and (a[:, -4:, -4:] == 0).all()   # the background corners are see-through
    peak = a.reshape(len(out), -1).max(axis=1)
    assert (peak >= 100).all() and (peak >= 250).mean() > 0.5          # a visible subject (half see-through mid-dissolve)
    assert ((a > 0).mean(axis=(1, 2)) < 0.4).all()                      # and most of every frame is transparent
    solid = out[a >= 200]
    assert solid[:, 0].mean() > 200 and solid[:, 1].mean() < 110        # the subject is red, no white leaked in
    return out


# ---------------------------------------------------------------- pure pieces

def test_alpha_capable_pixel_formats():
    for p in ("rgba", "bgra", "argb", "abgr", "pal8", "ya8", "yuva420p", "yuva444p10le", "gbrap", "gbrap16le",
              "rgba64le", "bgra64be"):
        assert im.alpha_capable(p), p
    for p in ("yuv420p", "rgb24", "bgr0", "gbrp", "gray", "nv12", None, ""):
        assert not im.alpha_capable(p), p


def test_ffprobe_json_records_pixel_format_and_vp9_alpha_mode():
    i = im.parse_ffprobe_json('{"streams": [{"codec_type": "video", "codec_name": "vp9", "width": 64, "height": 48,'
                              ' "avg_frame_rate": "25/1", "nb_frames": "10", "pix_fmt": "yuv420p",'
                              ' "tags": {"alpha_mode": "1"}}], "format": {}}')
    assert i.pix_fmt == "yuv420p" and i.alpha_decoder == "libvpx-vp9"
    j = im.parse_ffprobe_json('{"streams": [{"codec_type": "video", "width": 64, "height": 48,'
                              ' "avg_frame_rate": "25/1", "pix_fmt": "bgra"}], "format": {}}')
    assert j.pix_fmt == "bgra" and j.alpha_decoder is None


def test_old_six_field_video_info_still_works():
    from fractions import Fraction
    i = im.VideoInfo(64, 48, Fraction(25), 10, 0.4, False)
    assert i.pix_fmt is None and i.alpha_decoder is None


def test_rgba_blend_mixes_colour_by_alpha_so_the_hidden_colour_never_shows():
    a = np.zeros((1, 2, 2, 4), np.uint8)
    a[..., :3] = 255                                   # fully transparent WHITE (what a GIF decodes to)
    b = np.zeros((1, 2, 2, 4), np.uint8)
    b[...] = (255, 0, 0, 255)                          # opaque red
    out = il.blend(a, b, np.array([0.5]))
    assert out.shape == a.shape
    assert abs(int(out[0, 0, 0, 3]) - 128) <= 1        # alpha mixes linearly
    assert tuple(out[0, 0, 0, :3]) == (255, 0, 0)      # colour comes only from the visible frame


def test_rgba_blend_of_two_opaque_frames_matches_the_rgb_blend():
    rng = np.random.default_rng(1)
    rgb_a = rng.integers(0, 256, (3, 4, 4, 3), dtype=np.uint8)
    rgb_b = rng.integers(0, 256, (3, 4, 4, 3), dtype=np.uint8)
    w = np.array([0.0, 0.3, 0.8])
    full = np.full((3, 4, 4, 1), 255, np.uint8)
    out = il.blend(np.concatenate([rgb_a, full], 3), np.concatenate([rgb_b, full], 3), w)
    assert (out[..., 3] == 255).all()
    assert np.abs(out[..., :3].astype(int) - il.blend(rgb_a, rgb_b, w).astype(int)).max() <= 1


def test_rgba_blend_of_two_transparent_pixels_stays_transparent():
    a = np.zeros((1, 1, 1, 4), np.uint8)
    out = il.blend(a, a.copy(), np.array([0.5]))
    assert out[0, 0, 0, 3] == 0


# ---------------------------------------------------------------- detection

@needs_ff
def test_a_gif_with_a_transparent_background_is_detected(tmp_path):
    gif = make_alpha_gif(tmp_path / "a.gif")
    assert im.has_alpha(gif, FF, im.probe(gif, FF)) is True


@needs_ff
def test_an_opaque_gif_is_not_detected_even_though_ffmpeg_decodes_it_as_bgra(tmp_path):
    gif = make_opaque_gif(tmp_path / "o.gif")
    info = im.probe(gif, FF)
    assert im.alpha_capable(info.pix_fmt)
    assert im.has_alpha(gif, FF, info) is False


@needs_ff
def test_iter_frames_can_decode_rgba(tmp_path):
    gif = make_alpha_gif(tmp_path / "a.gif", n=10)
    fr = list(im.iter_frames(gif, FF, start=2, count=3, pix_fmt="rgba"))
    assert len(fr) == 3 and fr[0].shape == (H, W, 4)
    assert fr[0][0, 0, 3] == 0 and fr[0][20, 10, 3] == 255


# ---------------------------------------------------------------- ingest

@needs_hap
def test_an_animated_gif_with_a_transparent_background_keeps_it(tmp_path):
    gif = make_alpha_gif(tmp_path / "spark.gif")
    made = ing.ingest(gif, tmp_path / "lib", bpm=120, beat_lengths=(2,), max_clips=1)
    assert len(made) == 1
    check_alpha_clip(made[0], frames_expected=25)
    assert "alpha" in made[0].sidecar["tags"] and "image" not in made[0].sidecar["tags"]
    assert "transparency kept" in made[0].sidecar["provenance"]["closure_detail"]


@needs_hap
def test_the_crossfade_blends_alpha_too(tmp_path):
    gif = make_alpha_gif(tmp_path / "spark.gif")
    made = ing.ingest(gif, tmp_path / "lib", bpm=120, beat_lengths=(2,), max_clips=1, closure="crossfade",
                      overlap_beats=0.25)
    assert made[0].sidecar["loop_closure"] == "crossfade"
    out = check_alpha_clip(made[0])
    a = out[..., 3]
    partial = (a > 20) & (a < 235)
    assert partial[:3].any()                            # the dissolve frames hold the two squares half see-through


@needs_hap
def test_pingpong_works_on_rgba(tmp_path):
    gif = make_alpha_gif(tmp_path / "spark.gif")
    made = ing.ingest(gif, tmp_path / "lib", bpm=125, beat_lengths=(2,), max_clips=1, closure="pingpong")
    check_alpha_clip(made[0])


@needs_hap
def test_a_size_not_divisible_by_4_is_padded_with_transparent_pixels(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    fr = np.zeros((60, 46, 62, 4), np.uint8)
    for i in range(60):
        fr[i, 14:30, 4 + (i % 20) * 2:16 + (i % 20) * 2] = (255, 40, 40, 255)
    p = tmp_path / "odd.gif"
    ims = [Image.fromarray(f, "RGBA") for f in fr]
    ims[0].save(p, save_all=True, append_images=ims[1:], duration=40, loop=0, disposal=2, transparency=0)
    made = ing.ingest(p, tmp_path / "lib", bpm=120, beat_lengths=(2,), max_clips=1)
    sc = made[0].sidecar
    assert (sc["width"], sc["height"]) == (64, 48)
    check_alpha_clip(made[0])


@needs_hap
def test_an_opaque_animated_gif_stays_on_the_old_path(tmp_path):
    gif = make_opaque_gif(tmp_path / "o.gif")
    made = ing.ingest(gif, tmp_path / "lib", bpm=120, beat_lengths=(2,), max_clips=1)
    sc = made[0].sidecar
    assert sc["alpha"] == "none" and sc["codec"] == "hap" and "alpha" not in sc["tags"]


@needs_hap
def test_asking_for_plain_hap_drops_the_transparency(tmp_path):
    gif = make_alpha_gif(tmp_path / "spark.gif")
    made = ing.ingest(gif, tmp_path / "lib", bpm=120, beat_lengths=(2,), max_clips=1, codec="hap")
    assert made[0].sidecar["alpha"] == "none" and made[0].sidecar["codec"] == "hap"


@needs_hap
def test_prores_4444_with_alpha_keeps_it(tmp_path):
    src = encode_raw(tmp_path / "p.mov", square_frames(60),
                     ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"])
    made = ing.ingest(src, tmp_path / "lib", bpm=120, beat_lengths=(2,), max_clips=1)
    check_alpha_clip(made[0], frames_expected=25)


@needs_hap
def test_vp9_webm_with_alpha_keeps_it(tmp_path):
    src = encode_raw(tmp_path / "v.webm", square_frames(60),
                     ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "20", "-auto-alt-ref", "0"])
    info = im.probe(src, FF)
    if info.alpha_decoder is None:
        pytest.skip("this ffmpeg did not tag the WebM as having alpha")
    made = ing.ingest(src, tmp_path / "lib", bpm=120, beat_lengths=(2,), max_clips=1)
    check_alpha_clip(made[0], frames_expected=25)
