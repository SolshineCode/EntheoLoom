"""Opening a photo somebody took with a phone: safely, the right way up, and without what the phone wrote into it.

`load(data)` takes the bytes of an upload and gives the picture as RGB. Only the pixels go on from here: where and when it was taken, the
phone's name and the thumbnail inside the file are never read into anything that is kept. `keep(img, path)` writes a new JPEG from the
pixels alone. Problems are `Unreadable`, with what to do in plain words."""
import io

import numpy as np

MAX_BYTES = 120 * 1024 * 1024   # a 200 megapixel JPEG is 40 to 80 MB
MAX_PIXELS = dict(jpeg=220_000_000, other=70_000_000)      # a JPEG is opened at a fraction of its size, the others only whole
WANT = 4000                    # px across: more than this adds time, not marks
MIN_SIDE = 400
KINDS = "JPEG, PNG or WebP"
HEIC = ("This is a HEIC photo, which this computer cannot open. Take it again as a JPEG: on a Samsung phone switch off High efficiency pictures "
        "in the camera's settings (Advanced picture options), on an iPhone choose Settings, Camera, Formats, Most Compatible.")


class Unreadable(ValueError):
    """Why a file cannot be used, for the person who sent it."""


def is_heic(data):
    return data[4:8] == b"ftyp" and data[8:12] in (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1", b"avif")


def load(data):
    """RGB uint8 (h, w, 3) from the bytes of a photo, turned upright. A very large JPEG comes out smaller, at least WANT px across."""
    from PIL import Image, ImageOps, JpegImagePlugin
    if not data:
        raise Unreadable("The file is empty.")
    if len(data) > MAX_BYTES:
        raise Unreadable(f"The file is larger than {MAX_BYTES // 1024 ** 2} MB. Send it as an ordinary {KINDS} photo.")
    if is_heic(data):
        try:
            import pillow_heif                                    # optional: used when somebody has installed it
            pillow_heif.register_heif_opener()
        except ImportError:
            raise Unreadable(HEIC) from None
    try:
        # a JPEG is opened directly: Pillow's own limit is below the 200 megapixels of today's phones, ours is checked just below
        jpeg = data[:2] == b"\xff\xd8"
        im = JpegImagePlugin.JpegImageFile(io.BytesIO(data)) if jpeg else Image.open(io.BytesIO(data))
        w, h = im.size
        if im.format not in ("JPEG", "MPO", "PNG", "WEBP", "HEIF", "AVIF"):
            raise Unreadable(f"This kind of file cannot be used. Send a {KINDS} photo.")
        if w * h > MAX_PIXELS["jpeg" if jpeg else "other"]:
            raise Unreadable("The photo has far too many pixels. Send it as a JPEG in the phone's normal size.")
        if jpeg and max(w, h) >= 2 * WANT:
            im.draft("RGB", (max(1, w * WANT // max(w, h)), max(1, h * WANT // max(w, h))))
        im = ImageOps.exif_transpose(im).convert("RGB")
        a = np.asarray(im)
    except Unreadable:
        raise
    except Exception:                                             # noqa: BLE001  whatever a broken file provokes in a decoder
        raise Unreadable(f"The file could not be opened as a photo. Send a {KINDS} photo.") from None
    if min(a.shape[:2]) < MIN_SIDE:
        raise Unreadable(f"The photo is only {a.shape[1]} x {a.shape[0]} pixels. Send the original, not a preview or a thumbnail.")
    return a.copy()


def keep(img, path, quality=90):
    """A fresh JPEG of the pixels: nothing the phone wrote into its file is in it."""
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(img)).save(path, "JPEG", quality=quality)
