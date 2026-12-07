"""Still images as loop clips: sizing, transparent-colour dilation, and the whole path with real ffmpeg.

An image becomes ONE library clip, a single-frame Hap Alpha video with a normal sidecar. The decode here uses ffmpeg
only (no Pillow in loopkit); Pillow is used in this file only to build a rotated JPEG, and only when it imports.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import encode as enc  # noqa: E402
from loopkit import ingest as ing  # noqa: E402
from loopkit import library as lib  # noqa: E402
from loopkit import sidecar as sc  # noqa: E402
from loopkit import stills  # noqa: E402

INFO = enc.find_ffmpeg()
FF = INFO.path
needs_hap = pytest.mark.skipif(not INFO.hap, reason="no ffmpeg with a HAP encoder")
NOWIN = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


# ---------------------------------------------------------------- helpers

def write_image(path, rgba=None, rgb=None, quality=None):
    """Write an image file through ffmpeg from raw pixels (RGBA for png/webp, RGB for jpg)."""
    a = rgba if rgba is not None else rgb
    h, w, c = a.shape
    pix = "rgba" if rgba is not None else "rgb24"
    cmd = [FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-i", "-",
           "-frames:v", "1"]
    if quality:
        cmd += ["-q:v", str(quality)]
    r = subprocess.run(cmd + [str(path)], input=np.ascontiguousarray(a).tobytes(), capture_output=True, **NOWIN)
    assert r.returncode == 0, r.stderr.decode()
    return Path(path)


def decode_rgba(path, size=None):
    """The first frame of any media file as (H, W, 4) uint8, through ffmpeg."""
    if size is None:
        size = probe_size(path)
    w, h = size
    r = subprocess.run([FF, "-loglevel", "error", "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt",
                        "rgba", "-"], capture_output=True, **NOWIN)
    assert r.returncode == 0, r.stderr.decode()
    return np.frombuffer(r.stdout, np.uint8).reshape(h, w, 4)


def probe_size(path):
    from loopkit import ingest_media as im
    i = im.probe(path, FF)
    return i.width, i.height


def soft_picture(w, h, alpha=True):
    """A smooth multi-coloured picture; with alpha, a soft-edged disc on a transparent background."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0] = 60 + 160 * xx / max(w - 1, 1)
    img[..., 1] = 40 + 160 * yy / max(h - 1, 1)
    img[..., 2] = 120
    img[..., 3] = 255
    if alpha:
        r = min(w, h) * 0.4
        d = np.hypot(xx - w / 2, yy - h / 2)
        img[..., 3] = np.clip((r - d) * 4 + 128, 0, 255)
    return img


def only_clip(root):
    res = lib.scan(root)
    assert res.errors == [], res.errors
    assert len(res.clips) == 1
    return res.clips[0]


def clip_rgba(root, clip):
    d = Path(root) / "clips" / clip.slug
    return decode_rgba(d / clip.data["video"], (clip.data["width"], clip.data["height"]))


# ---------------------------------------------------------------- pure helpers

@pytest.mark.parametrize("name,ok", [("a.png", True), ("A.PNG", True), ("a.JpEg", True), ("a.jpg", True),
                                     ("a.webp", True), ("a.tif", True), ("a.TIFF", True), ("a.bmp", True),
                                     ("a.gif", False), ("a.mp4", False), ("a.mov", False), ("png", False)])
def test_image_extension(name, ok):
    assert stills.has_image_extension(name) is ok


def test_canvas_odd_size_is_padded_not_cropped():
    c = stills.fit_canvas(301, 199, 2048)
    assert (c.scaled_w, c.scaled_h) == (301, 199)
    assert (c.width, c.height) == (304, 200)
    assert (c.pad_left, c.pad_right, c.pad_top, c.pad_bottom) == (1, 2, 0, 1)


def test_canvas_never_scales_up_and_scales_down_to_the_longer_side():
    assert stills.fit_canvas(100, 60, 2048).scaled_w == 100
    c = stills.fit_canvas(5000, 3000, 2048)
    assert (c.scaled_w, c.scaled_h) == (2048, 1229)
    assert (c.width, c.height) == (2048, 1232)
    assert stills.fit_canvas(3000, 5000, 2048).scaled_h == 2048


def test_canvas_tiny_and_bounds():
    c = stills.fit_canvas(3, 3, 2048)
    assert (c.width, c.height, c.pad_left, c.pad_right, c.pad_top, c.pad_bottom) == (4, 4, 0, 1, 0, 1)
    assert stills.fit_canvas(1, 1, 2048).width == 4
    assert stills.fit_canvas(9000, 100, 8192).scaled_w == 8192
    for bad in (0, 3, 8193, -1, 2.5, True):
        with pytest.raises(ValueError):
            stills.fit_canvas(100, 100, bad)
    with pytest.raises(ValueError):
        stills.fit_canvas(0, 10, 2048)


def test_dilation_fills_transparent_neighbours_with_the_nearest_colour():
    a = np.zeros((9, 9, 4), np.uint8)
    a[4, 4] = (200, 10, 30, 255)
    out = stills.dilate_transparent(a, 3)
    assert out.shape == a.shape and out.dtype == np.uint8
    assert (out[..., 3] == a[..., 3]).all()                       # alpha is never touched
    assert (out[4, 4] == a[4, 4]).all()                           # opaque pixels are never touched
    assert tuple(out[4, 5, :3]) == (200, 10, 30) and tuple(out[2, 2, :3]) == (200, 10, 30)
    assert tuple(out[0, 0, :3]) == (0, 0, 0)                      # beyond 3 steps nothing is filled
    assert (stills.dilate_transparent(a, 0) == a).all()


def test_dilation_ignores_fully_empty_image():
    a = np.zeros((8, 8, 4), np.uint8)
    assert (stills.dilate_transparent(a, 4) == a).all()


# ---------------------------------------------------------------- alpha quality through the real encoder

def disc_with_black_transparency(n=64):
    """A fully bright hue-wheel disc with a soft 1 px edge; every fully transparent pixel is black in the source."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d = np.hypot(xx - n / 2 + 0.5, yy - n / 2 + 0.5)
    a = np.clip((n * 0.35 - d) + 0.5, 0, 1) * 255
    h6 = ((np.arctan2(yy - n / 2, xx - n / 2) / (2 * np.pi)) % 1) * 6
    i, f = h6.astype(int) % 6, h6 - np.floor(h6)

    def pick(opts):
        return np.select([i == k for k in range(6)], opts)
    img = np.zeros((n, n, 4), np.uint8)
    img[..., 0] = pick([1, 1 - f, 0, 0, f, 1]) * 255
    img[..., 1] = pick([f, 1, 1, 1 - f, 0, 0]) * 255
    img[..., 2] = pick([0, 0, f, 1, 1, 1 - f]) * 255
    img[..., 3] = a
    img[a == 0, :3] = 0
    return img


def encode_decode(rgba, tmp_path, name):
    h, w = rgba.shape[:2]
    out = tmp_path / f"{name}.mov"
    with enc.LoopWriter(FF, out, (w, h), 1, "hap_alpha", 1) as wr:
        wr.write(rgba)
    return decode_rgba(out, (w, h))


def dark_visible_pixels(out, src, drop=12):
    """Visible edge pixels (alpha above 0.1, source not fully opaque) whose brightness fell more than `drop` below the
    source's."""
    vis = (out[..., 3] > 0.1 * 255) & (src[..., 3] < 255)
    return int((vis & (src[..., :3].max(2).astype(int) - out[..., :3].max(2) > drop)).sum())


def edge_colour_error(out, src):
    """Mean largest per-channel colour error over the soft edge (source alpha strictly between 0 and 255)."""
    edge = (src[..., 3] > 0) & (src[..., 3] < 255)
    return float(np.abs(out[..., :3].astype(int) - src[..., :3].astype(int)).max(2)[edge].mean())


@needs_hap
def test_dilation_keeps_transparent_colour_out_of_the_edges(tmp_path):
    """ffmpeg's HAP encoder pulls the colour of transparent (black) pixels into the soft edge of this disc; spreading
    the disc's colour outward first removes most of that. With this encoder the contamination shows up as a colour
    error on the edge pixels (the picture's brightest channel is 255 everywhere) rather than as a dark rim."""
    src = disc_with_black_transparency()
    fixed_src = stills.dilate_transparent(src)
    assert (fixed_src[..., 3] == src[..., 3]).all()
    plain = encode_decode(src, tmp_path, "plain")
    fixed = encode_decode(fixed_src, tmp_path, "fixed")
    assert dark_visible_pixels(fixed, src) == 0
    e_plain, e_fixed = edge_colour_error(plain, src), edge_colour_error(fixed, src)
    assert e_plain > 2 * e_fixed, (e_plain, e_fixed)
    assert e_fixed < 5, e_fixed


# ---------------------------------------------------------------- the whole path

@needs_hap
def test_png_with_alpha_end_to_end(tmp_path):
    src = soft_picture(300, 200)
    png = write_image(tmp_path / "pic.png", rgba=src)
    root = tmp_path / "lib"
    made = ing.ingest_image(png, root, name="buddha", tags=("image",))
    assert made.slug == "buddha"
    clip = only_clip(root)
    d = clip.data
    assert clip.slug == "buddha"
    assert (d["codec"], d["frames"], d["alpha"], d["alpha_premultiplied"]) == ("hap_alpha", 1, "channel", False)
    assert (d["loop_closure"], d["seam"], d["beats"], d["bpm"]) == ("exact", None, 4, 120.0)
    assert (d["width"], d["height"]) == (300, 200)
    assert "image" in d["tags"] and "ingest" in d["tags"] and d["tags"].count("image") == 1
    assert d["palette"] and d["thumbnail"] == "buddha.jpg"
    assert (tmp_path / "lib" / "clips" / "buddha" / "buddha.jpg").is_file()
    prov = d["provenance"]
    assert prov["source_name"] == "pic.png" and prov["source_hash"]
    assert "300x200" in prov["closure_detail"] and "pad" in prov["closure_detail"]
    out = clip_rgba(root, clip)
    opaque = src[..., 3] == 255
    assert opaque.sum() > 1000
    assert np.abs(out[..., :3].astype(int) - src[..., :3].astype(int))[opaque].mean() < 6
    assert np.abs(out[..., 3].astype(int) - src[..., 3].astype(int)).mean() < 4
    assert out[0, 0, 3] == 0 and src[0, 0, 3] == 0


@needs_hap
def test_palette_uses_opaque_pixels_only(tmp_path):
    img = np.zeros((64, 64, 4), np.uint8)             # black and fully transparent...
    img[16:48, 16:48] = (0, 200, 0, 255)              # ...with a green square
    root = tmp_path / "lib"
    ing.ingest_image(write_image(tmp_path / "g.png", rgba=img), root)
    pal = only_clip(root).data["palette"]
    assert pal == ["#00c800"], pal


@needs_hap
def test_jpeg_without_alpha_is_opaque(tmp_path):
    src = soft_picture(256, 128, alpha=False)
    jpg = write_image(tmp_path / "photo.jpg", rgb=src[..., :3], quality=2)
    root = tmp_path / "lib"
    ing.ingest_image(jpg, root, name="photo")
    clip = only_clip(root)
    assert clip.data["alpha"] == "channel" and clip.data["codec"] == "hap_alpha"
    out = clip_rgba(root, clip)
    assert (out[..., 3] == 255).all()
    assert np.abs(out[..., :3].astype(int) - src[..., :3].astype(int)).mean() < 8


@needs_hap
def test_odd_size_is_padded_with_transparency_and_centred(tmp_path):
    src = soft_picture(301, 199, alpha=False)
    root = tmp_path / "lib"
    ing.ingest_image(write_image(tmp_path / "odd.png", rgba=src), root, name="odd")
    clip = only_clip(root)
    d = clip.data
    assert (d["width"], d["height"]) == (304, 200)
    out = clip_rgba(root, clip)
    assert (out[:, 0, 3] == 0).all() and (out[-1, :, 3] == 0).all()           # left column, bottom row are padding
    assert (out[:199, 1:302, 3] > 250).all()                                   # the picture is not cropped
    assert np.abs(out[:199, 1:302, :3].astype(int) - src[..., :3].astype(int)).mean() < 6
    detail = d["provenance"]["closure_detail"]
    assert "301x199" in detail and "304x200" in detail


@needs_hap
def test_large_image_is_scaled_to_max_side(tmp_path):
    src = soft_picture(5000, 3000, alpha=False)
    root = tmp_path / "lib"
    ing.ingest_image(write_image(tmp_path / "big.png", rgba=src), root, name="big")
    d = only_clip(root).data
    assert (d["width"], d["height"]) == (2048, 1232)
    detail = d["provenance"]["closure_detail"]
    assert "5000x3000" in detail and "2048x1229" in detail


@needs_hap
def test_max_side_argument(tmp_path):
    src = soft_picture(400, 200)
    root = tmp_path / "lib"
    ing.ingest_image(write_image(tmp_path / "m.png", rgba=src), root, name="m", max_side=100)
    d = only_clip(root).data
    assert (d["width"], d["height"]) == (100, 52)


@needs_hap
def test_tiny_image(tmp_path):
    src = np.zeros((3, 3, 4), np.uint8)
    src[...] = (250, 20, 20, 255)
    root = tmp_path / "lib"
    ing.ingest_image(write_image(tmp_path / "t.png", rgba=src), root, name="tiny")
    clip = only_clip(root)
    assert (clip.data["width"], clip.data["height"]) == (4, 4)
    out = clip_rgba(root, clip)
    assert out[..., 3].sum() > 0 and (out[1, 1, :3].astype(int) > [200, 0, 0]).all()


@needs_hap
def test_bad_files_leave_the_library_untouched(tmp_path):
    root = tmp_path / "lib"
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    text = tmp_path / "text.png"
    text.write_text("this is not a picture\n")
    for bad in (empty, text):
        with pytest.raises(ValueError) as e:
            ing.ingest(bad, root, name="bad")
        assert bad.name in str(e.value) or "image" in str(e.value)
        with pytest.raises(ValueError):
            ing.ingest_image(bad, root, name="bad")
    clips = root / "clips"
    assert not clips.exists() or list(clips.iterdir()) == []
    assert lib.scan(root).clips == []


@needs_hap
def test_missing_file_is_a_value_error(tmp_path):
    with pytest.raises(ValueError):
        ing.ingest(tmp_path / "nope.png", tmp_path / "lib")


@needs_hap
def test_ingest_routes_images_and_returns_a_list(tmp_path):
    png = write_image(tmp_path / "pic.png", rgba=soft_picture(64, 48))
    root = tmp_path / "lib"
    made = ing.ingest(png, root, tags=["floater"])
    assert len(made) == 1 and made[0].slug == "pic"
    assert made[0].sidecar["frames"] == 1 and made[0].after["score"] is None
    assert set(made[0].sidecar["tags"]) >= {"image", "ingest", "floater"}
    # a second ingest of the same name gets its own slug
    again = ing.ingest(png, root)
    assert again[0].slug == "pic-2"
    assert len(lib.scan(root).clips) == 2


@needs_hap
def test_extra_tags_and_image_tag_never_duplicate(tmp_path):
    png = write_image(tmp_path / "a.png", rgba=soft_picture(64, 64))
    root = tmp_path / "lib"
    ing.ingest_image(png, root, tags=("image", "ingest", "Symbol"))
    tags = only_clip(root).data["tags"]
    assert tags.count("image") == 1 and tags.count("ingest") == 1 and "symbol" in tags


@needs_hap
def test_animated_webp_is_not_treated_as_an_image(tmp_path):
    enc_list = subprocess.run([FF, "-hide_banner", "-encoders"], capture_output=True, text=True, **NOWIN).stdout
    if "libwebp_anim" not in enc_list:
        pytest.skip("this ffmpeg cannot write animated WebP")
    webp = tmp_path / "anim.webp"
    frames = np.stack([soft_picture(64, 64)[..., :3] * 0 + i * 30 for i in range(8)]).astype(np.uint8)
    r = subprocess.run([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64",
                        "-framerate", "10", "-i", "-", "-c:v", "libwebp_anim", "-loop", "0", str(webp)],
                       input=frames.tobytes(), capture_output=True, **NOWIN)
    assert r.returncode == 0, r.stderr
    # this ffmpeg may not read animated WebP at all; either way it is not taken as a still image
    for call in (lambda: ing.ingest_image(webp, tmp_path / "lib"), lambda: ing.ingest(webp, tmp_path / "lib")):
        with pytest.raises(ValueError) as e:
            call()
        assert "anim.webp" in str(e.value) or "frame" in str(e.value)
    assert not (tmp_path / "lib" / "clips").exists() or list((tmp_path / "lib" / "clips").iterdir()) == []


@needs_hap
def test_rotated_jpeg_is_upright(tmp_path):
    PIL = pytest.importorskip("PIL.Image")
    src = soft_picture(128, 64, alpha=False)
    src[:, :16, :3] = (255, 0, 0)                      # a red band on the left of the stored picture
    im = PIL.fromarray(src[..., :3])
    ex = im.getexif()
    ex[0x0112] = 6                                      # stored sideways: show rotated 90 degrees clockwise
    jpg = tmp_path / "rot.jpg"
    im.save(jpg, exif=ex, quality=95)
    root = tmp_path / "lib"
    ing.ingest_image(jpg, root, name="rot")
    clip = only_clip(root)
    assert (clip.data["width"], clip.data["height"]) == (64, 128)       # turned upright
    out = clip_rgba(root, clip)
    assert out[:16, :, 0].mean() > 200 and out[:16, :, 1].mean() < 60      # the left band is now along the top
    assert "128x64" in clip.data["provenance"]["closure_detail"] or "64x128" in clip.data["provenance"]["closure_detail"]


@needs_hap
def test_cli_routes_image_and_takes_max_side(tmp_path, capsys):
    png = write_image(tmp_path / "pic.png", rgba=soft_picture(400, 300))
    root = tmp_path / "lib"
    rc = ing.main([str(png), "--library", str(root), "--name", "buddha", "--tag", "image", "--max-side", "200"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "buddha" in out and "frames=1" in out
    d = only_clip(root).data
    assert (d["width"], d["height"]) == (200, 152)


@needs_hap
def test_cli_error_line_for_a_bad_image(tmp_path, capsys):
    bad = tmp_path / "bad.png"
    bad.write_text("nope")
    assert ing.main([str(bad), "--library", str(tmp_path / "lib")]) == 1
    assert capsys.readouterr().err.startswith("error:")


@needs_hap
def test_one_frame_sidecar_numbers(tmp_path):
    png = write_image(tmp_path / "p.png", rgba=soft_picture(64, 64))
    root = tmp_path / "lib"
    ing.ingest_image(png, root, name="p", beats=8, bpm=90)
    d = only_clip(root).data
    assert d["frames"] == 1 and d["beats"] == 8 and d["bpm"] == pytest.approx(90.0)
    assert d["duration_s"] == pytest.approx(8 * 60 / 90)
    raw = json.loads((root / "clips" / "p" / "p.loop.json").read_text())
    assert sc.validate(raw) == raw


def test_bad_arguments(tmp_path):
    with pytest.raises(ValueError):
        ing.ingest_image(tmp_path / "x.png", tmp_path / "lib", max_side=2)
    with pytest.raises(ValueError):
        ing.ingest_image(tmp_path / "x.png", tmp_path / "lib", beats=0)
    with pytest.raises(ValueError):
        ing.ingest_image(tmp_path / "x.png", tmp_path / "lib", bpm=float("nan"))
