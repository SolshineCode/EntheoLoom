"""A phone photo as an extra view: opening it, the still marker pattern, reading it on corners, steps and objects, and checking it
against a scan. Simulated rooms whose truth is known; no projector, no camera."""
import functools
import io
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
cv2 = pytest.importorskip("cv2")
from PIL import Image  # noqa: E402

from stage.rig import markers as MK, photos as PH, sim, views as V  # noqa: E402

PROJ = (1280, 800)
PHONE = dict(projector=PROJ, camera=(1400, 1050), k1=0.02, noise=2.5, blur=0.8)
PLACES = {"right": dict(camera_at=(0.7, -0.4, -0.2), look=(0.0, -0.65, 2.0)), "far left": dict(camera_at=(-1.1, -0.9, 0.1), look=(0.05, -0.65, 2.0)),
          "low": dict(camera_at=(0.35, 0.1, 0.4), look=(0.0, -0.7, 2.0))}


@functools.lru_cache(maxsize=None)
def phone(scene="corner", where="right", kind="large", rolled=0.0, **kw):
    """A photo (RGB) of the pattern, and the room it was taken in."""
    r = sim.Room(scene, **{**PHONE, **PLACES[where], **kw})
    if rolled:
        a = np.radians(rolled)
        r.cam_R = r.cam_R @ np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    r.display.b = MK.pattern(PROJ, kind)
    r.display.start = -9.0
    return np.repeat(r.picture(0.0)[..., None], 3, 2), r


def error(view, r):
    """How far the dense map is from the truth, in projector px, where it claims to know; and how much of the lit picture it covers."""
    px, py, lit = r.truth()
    k = r.csize[0] / view["ok"].shape[1]
    ys, xs = np.nonzero(view["ok"])
    j, i = np.minimum((ys + 0.5) * k, r.csize[1] - 1).astype(int), np.minimum((xs + 0.5) * k, r.csize[0] - 1).astype(int)
    on = lit[j, i]
    e = np.hypot(view["px"][ys, xs] - px[j, i], view["py"][ys, xs] - py[j, i])
    return e[on], float(on.sum() / max(lit.sum() / k ** 2, 1)), float((~on).mean())


# ------------------------------------------------------------------ the pattern

@pytest.mark.parametrize("size", [(1920, 1080), (1280, 800), (1280, 720), (1024, 768), (3840, 2160)])
@pytest.mark.parametrize("kind", ["large", "small"])
def test_every_marker_of_the_pattern_is_read_back_at_its_own_place(size, kind):
    p = MK.pattern(size, kind)
    assert p.shape == (size[1], size[0]) and p.max() == MK.LEVEL and 0.4 < p.mean() / MK.LEVEL < 0.85, "not so bright that a phone is blinded"
    r = MK.read(p, size, (kind,))
    lay = MK.layout(size, kind)
    assert len(r.ids) >= 0.99 * lay.count and r.dropped == 0
    assert np.abs(r.photo - r.projector).max() < 0.6
    assert lay.cols * lay.cell > 0.93 * size[0] and lay.rows * lay.cell > 0.9 * size[1], "it fills the picture"


# ------------------------------------------------------------------ photos of a room

@pytest.mark.parametrize("scene, where, rolled", [("uneven", "far left", 0), ("corner", "low", 90), ("objects", "far left", 0), ("ledge", "low", -23)])
def test_a_photo_from_anywhere_tells_which_pixel_lights_what(scene, where, rolled, capsys):
    img, r = phone(scene, where, rolled=rolled)
    got = MK.read(img, PROJ)
    v = MK.view(got, img)
    e, cover, wrong = error(v, r)
    with capsys.disabled():
        print(f"\n  {scene} from {where}, turned {rolled}: {len(got.ids)} markers, {got.dropped} dropped; {np.median(e):.2f} px off, 95 % {np.percentile(e, 95):.2f}; {cover:.0%} of the lit picture")
    assert got.layout.kind == "large" and np.median(e) < 0.6 and np.percentile(e, 95) < 2.5 and cover > 0.5 and wrong < 0.02


def test_the_small_pattern_is_finer_from_close_by(capsys):
    """It is meant for a second photo of a part of the picture: here the box and the disc from about a metre."""
    near = dict(camera_at=(0.35, -0.75, 0.9), look=(0.15, -0.8, 2.0), camera=(1200, 900))
    a, r = phone_near("large", **near)
    b, r2 = phone_near("small", **near)
    va, vb = (MK.view(MK.read(i, PROJ), i) for i in (a, b))
    (ea, ca, _), (eb, cb, _) = error(va, r), error(vb, r2)
    with capsys.disabled():
        print(f"\n  large: {va['markers']} markers, {ca:.0%}, {np.median(ea):.2f} px; small: {vb['markers']} markers, {cb:.0%}, {np.median(eb):.2f} px")
    assert vb["markers"] > 1.5 * va["markers"] and cb > ca and np.median(eb) < 0.6


def phone_near(kind, **kw):
    r = sim.Room("objects", **{**PHONE, **kw})
    r.display.b = MK.pattern(PROJ, kind)
    r.display.start = -9.0
    return np.repeat(r.picture(0.0)[..., None], 3, 2), r


@pytest.mark.parametrize("what", ["blur", "dark", "glare", "part", "tiny"])
def test_poor_photos_still_work_or_say_why(what):
    img, r = phone("corner", "right", blur=2.2) if what == "blur" else phone("corner", "right")
    if what == "dark":
        img = (img * 0.12).astype(np.uint8)
    if what == "glare":
        y, x = np.mgrid[0:1050, 0:1400]
        img = np.clip(img + 400 * np.exp(-((x - 700) ** 2 + (y - 440) ** 2) / 2 / 130 ** 2)[..., None], 0, 255).astype(np.uint8)
    if what == "part":
        img = img[260:800, 440:1050]
    if what == "tiny":
        img = cv2.resize(img, (400, 300), interpolation=cv2.INTER_AREA)
    try:
        got = MK.read(img, PROJ)
    except MK.NoMatch as ex:
        assert what in ("tiny", "blur") and "could not be read" in str(ex)
        return
    assert what != "tiny" or len(got.ids) >= MK.LEAST
    lit_at = np.array([440, 260]) if what == "part" else np.zeros(2)
    if what != "tiny":
        px, py, _ = r.truth()
        c = np.clip((got.photo.reshape(-1, 2) + lit_at).astype(int), 0, (1399, 1049))
        e = np.hypot(px[c[:, 1], c[:, 0]] - got.projector.reshape(-1, 2)[:, 0], py[c[:, 1], c[:, 0]] - got.projector.reshape(-1, 2)[:, 1])
        assert np.median(e) < (2.5 if what == "blur" else 1.2) and np.percentile(e, 90) < 6


@pytest.mark.parametrize("what, words", [("black", "dark"), ("white", "overexposed"), ("wall", "blurred|still on the wall"), ("noise", "could not be read")])
def test_a_photo_without_the_pattern_is_refused_in_plain_words(what, words):
    rng = np.random.default_rng(0)
    img = dict(black=np.full((900, 1200, 3), 3, np.uint8), white=np.full((900, 1200, 3), 255, np.uint8), noise=rng.integers(0, 255, (900, 1200, 3), np.uint8),
               wall=np.repeat(cv2.GaussianBlur(rng.integers(90, 160, (900, 1200), np.uint8), (0, 0), 25)[..., None], 3, 2))[what]
    with pytest.raises(MK.NoMatch, match=words):
        MK.read(img, PROJ)


def test_false_markers_and_mirrored_photos_do_not_get_through():
    img, r = phone("flat", "right")
    lay, d = MK.layout(PROJ), MK._dictionary("large")
    for k, i in enumerate((5, 77, 200, 260)):                                 # a poster with real markers, in the wrong places
        one = np.kron(cv2.aruco.generateImageMarker(d, i, 8), np.ones((9, 9), np.uint8))
        img[940:1040, 200 + 300 * k:300 + 300 * k] = 255
        img[954:1026, 214 + 300 * k:286 + 300 * k] = one[..., None]
    got = MK.read(img, PROJ)
    e, _, _ = error(MK.view(got, img), r)
    assert np.percentile(e, 99) < 4 and lay.count > 200
    try:
        m = MK.read(img[:, ::-1].copy(), PROJ)
        assert len(m.ids) < 0.05 * lay.count
    except MK.NoMatch:
        pass


# ------------------------------------------------------------------ against a scan, and what is missing

def as_scan(r, noise=0.1):
    px, py, lit = r.truth()
    rng = np.random.default_rng(1)
    return dict(px=px + rng.normal(0, noise, px.shape).astype(np.float32), py=py + rng.normal(0, noise, py.shape).astype(np.float32), ok=lit, size=PROJ,
                sigma=np.full(px.shape, noise, np.float32), white=np.where(lit, 200.0, 5.0), black=np.zeros(px.shape))


@functools.lru_cache(maxsize=None)
def webcam(scene, **kw):
    return sim.Room(scene, projector=PROJ, camera=(960, 540), k1=0.0, **kw)


@pytest.mark.parametrize("scene", ["flat", "objects"])
def test_a_photo_and_a_scan_of_one_room_agree(scene, capsys):
    img, _ = phone(scene, "far left")
    c = V.compare(as_scan(webcam(scene)), MK.view(MK.read(img, PROJ), img))
    with capsys.disabled():
        print(f"\n  {scene}: {c}")
    assert c["verdict"] == "same" and c["share"] > 0.9 and c["off"] < 1.5


def test_a_photo_of_another_room_or_a_moved_projector_does_not(capsys):
    img, _ = phone("corner", "far left")
    v = MK.view(MK.read(img, PROJ), img)
    other = V.compare(as_scan(webcam("objects")), v)
    s = as_scan(webcam("corner"))
    moved = dict(s, px=s["px"] + 60 * np.sin(s["py"] / 90.0), py=s["py"] + 45 * np.cos(s["px"] / 120.0))
    bad = V.compare(moved, v)
    with capsys.disabled():
        print(f"\n  another room: {other['share']}, a picture bent since: {bad['share']}")
    assert bad["verdict"] == "other" and other["verdict"] == "unsure", "the same wall with other things on it fits only partly"
    few = dict(s, ok=s["ok"] & (s["px"] < 40) & (s["py"] < 200))
    assert V.compare(few, v)["verdict"] == "little"


def test_what_is_missing_is_said_and_a_photo_fills_it():
    img, _ = phone("flat", "right")
    s, v = as_scan(webcam("flat")), MK.view(MK.read(img, PROJ), img)
    half = dict(s, ok=s["ok"] & (s["px"] < 640))
    a, b = V.coverage([half]), V.coverage([half, v])
    assert abs(a["share"] - 0.5) < 0.02 and {p for p, _ in a["missing"]} >= {"top right", "right", "bottom right"} and "Still missing most" in a["words"]
    assert b["share"] > 0.93 and b["twice"] > 0.4 and "from two places" in b["words"]


# ------------------------------------------------------------------ the file itself

def jpeg(img, **kw):
    b = io.BytesIO()
    Image.fromarray(img).save(b, "JPEG", **kw)
    return b.getvalue()


def test_a_photo_is_turned_upright_and_loses_what_the_phone_wrote(tmp_path):
    a = np.zeros((600, 800, 3), np.uint8)
    a[:100] = 255                                                             # the top as the sensor has it
    ex = Image.Exif()
    ex[0x0112] = 6                                                           # to be turned a quarter clockwise
    ex[0x010F] = "SecretPhone"
    ex.get_ifd(0x8825)[1] = "N"
    ex.get_ifd(0x8825)[2] = (47.0, 36.0, 0.0)
    data = jpeg(a, exif=ex, comment=b"taken at home")
    got = PH.load(data)
    assert got.shape == (800, 600, 3) and got[:, -50:].mean() > 200 and got[:, :400].mean() < 20
    PH.keep(got, tmp_path / "a.jpg")
    kept = (tmp_path / "a.jpg").read_bytes()
    im = Image.open(tmp_path / "a.jpg")
    assert b"SecretPhone" in data and b"SecretPhone" not in kept and b"home" not in kept and b"Exif" not in kept and not dict(im.getexif())


@pytest.mark.parametrize("data, words", [(b"", "empty"), (b"not a photo at all" * 50, "could not be opened"), (b"\0\0\0\x18ftypheic" + b"\0" * 200, "HEIC"), (jpeg(np.zeros((300, 200, 3), np.uint8)), "only 200 x 300"),
                                         (jpeg(np.zeros((600, 800, 3), np.uint8))[:900], "could not be opened")])
def test_files_that_cannot_be_used_say_what_to_do(data, words):
    with pytest.raises(PH.Unreadable, match=words):
        PH.load(data)


def test_a_photo_of_200_megapixels_is_opened_at_a_fraction_of_its_size():
    data = jpeg(np.zeros((12240, 16320, 3), np.uint8) + np.uint8(90), quality=50)
    a = PH.load(data)
    assert a.shape == (3060, 4080, 3) and 85 < a.mean() < 95


def test_a_file_that_claims_to_be_huge_is_not_opened():
    b = io.BytesIO()
    Image.new("1", (20000, 20000)).save(b, "PNG")
    with pytest.raises(PH.Unreadable, match="too many pixels|could not be opened"):
        PH.load(b.getvalue())
