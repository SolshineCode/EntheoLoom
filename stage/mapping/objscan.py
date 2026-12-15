"""A stripe scan as a helper for calibrating a real object (stage.mapping.objects): the operator clicks a spot in the
scan's photo, on the laptop and in the light, and gets the projector pixel that lights that spot. Pure numpy.

The scan is made outside Stage by tools/room_scan.py (`capture`, then `points OUTDIR`), which leaves in OUTDIR

    photo.jpg    what the camera saw with the projector all white
    decode.npz   px, py (float32, camera height x width: the projector pixel that lights each camera pixel),
                 ok (bool: whether to trust it), size (the projector's w, h)

Stage reads them from the folder `objscan` in its state folder (ScanBox), never opens a camera and never shows a
stripe itself. Honest limit: the stripes are 4 projector pixels wide, so a looked-up point is good to about 2 px and
worst at an object's edges; it is a starting point for the arrow keys, not a final one.
"""
import math
import threading
import zipfile
import zlib
from pathlib import Path

import numpy as np

REACH = 3                 # camera pixels round the click whose answers are pooled
MIN_TRUSTED = 5           # fewer trusted pixels than this: no answer
MAX_SPREAD = 4.0          # projector pixels (one stripe): a wider scatter is an edge, half on the object, half behind
MAX_SIDE = 8192


class Scan:
    def __init__(self, px, py, ok, size):
        self.px, self.py, self.ok = px, py, ok
        self.size = (int(size[0]), int(size[1]))
        self.photo = (int(px.shape[1]), int(px.shape[0]))


def _check_headers(path):
    """Refuse a decode.npz by its arrays' headers alone, before any array is unpacked (a small file can unpack into
    gigabytes): exactly px, py (2D floats of one shape, each side 8 to MAX_SIDE), ok (bool, that shape) and size (a
    few integers), none larger in the file than its header says."""
    seen = {}
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        if len(infos) != 4:
            raise ValueError("wrong arrays")
        for info in infos:
            if not info.filename.endswith(".npy"):
                raise ValueError("wrong arrays")
            with z.open(info) as fh:
                version = np.lib.format.read_magic(fh)
                read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, _, dtype = read(fh)
            if dtype.hasobject or info.file_size > int(np.prod(shape, dtype=np.float64)) * dtype.itemsize + 4096:
                raise ValueError("wrong arrays")
            seen[info.filename[:-4]] = (tuple(shape), dtype)
    if set(seen) != {"px", "py", "ok", "size"}:
        raise ValueError("wrong arrays")
    shape = seen["px"][0]
    if (len(shape) != 2 or not all(8 <= v <= MAX_SIDE for v in shape) or seen["py"][0] != shape or seen["ok"][0] != shape
            or any(seen[k][1].kind != "f" or seen[k][1].itemsize not in (4, 8) for k in ("px", "py"))
            or seen["ok"][1].kind != "b" or seen["size"][1].kind not in "iu" or int(np.prod(seen["size"][0])) not in (2,)):
        raise ValueError("wrong arrays")


def load(folder):
    """The Scan in a folder, or ValueError with what is missing."""
    folder = Path(folder)
    path = folder / "decode.npz"
    if not path.is_file() or not (folder / "photo.jpg").is_file():
        raise ValueError("no scan here: run tools/room_scan.py capture, then points, into this folder")
    try:
        _check_headers(path)
        with np.load(path, allow_pickle=False) as d:
            px, py = np.asarray(d["px"], np.float32), np.asarray(d["py"], np.float32)
            ok, size = np.asarray(d["ok"], bool), [int(v) for v in np.asarray(d["size"]).ravel()[:2]]
    except Exception as ex:
        raise ValueError(f"the scan could not be read ({type(ex).__name__})") from None
    if (px.ndim != 2 or px.shape != py.shape or px.shape != ok.shape or len(size) != 2
            or not all(16 <= v <= 16384 for v in size) or not all(8 <= v <= MAX_SIDE for v in px.shape)):
        raise ValueError("the scan could not be read (its arrays do not fit together)")
    ok = ok & np.isfinite(px) & np.isfinite(py)               # a pixel that is not a number is never trusted
    return Scan(px, py, ok, size)


def lookup(scan, cam_x, cam_y):
    """The projector pixel under a camera pixel of the photo: {x, y, spread, n}. The trusted pixels within REACH are
    fitted with a plane (a camera pixel is about two projector pixels wide, so their plain median would be coarse
    and their scatter would always look like an edge); `spread` is how far they lie off that plane. ValueError with
    the reason when there is no honest answer."""
    if not (isinstance(cam_x, (int, float)) and isinstance(cam_y, (int, float)) and math.isfinite(cam_x) and math.isfinite(cam_y)):
        raise ValueError("x and y must be numbers")
    w, h = scan.photo
    x, y = int(round(cam_x)), int(round(cam_y))
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("that is outside the photo")
    ys, xs = slice(max(0, y - REACH), y + REACH + 1), slice(max(0, x - REACH), x + REACH + 1)
    ok = scan.ok[ys, xs] & np.isfinite(scan.px[ys, xs]) & np.isfinite(scan.py[ys, xs])
    n = int(ok.sum())
    if n < MIN_TRUSTED:
        raise ValueError("the projector does not reach that spot, or too little of its light comes back from it "
                         "(dark, glossy or in shadow)")
    gy, gx = np.mgrid[ys, xs]
    a = np.column_stack([np.ones(n), gx[ok] - cam_x, gy[ok] - cam_y]).astype(np.float64)
    if np.linalg.matrix_rank(a) < 3:                           # the trusted pixels are in one line: their mean
        a = a[:, :1]
    out, spread = [], 0.0
    for v in (scan.px[ys, xs][ok].astype(np.float64), scan.py[ys, xs][ok].astype(np.float64)):
        coef = np.linalg.lstsq(a, v, rcond=None)[0]
        out.append(float(coef[0]))
        spread = max(spread, float(np.percentile(np.abs(a @ coef - v), 90)))
    mx, my = out
    if not (math.isfinite(mx) and math.isfinite(my) and math.isfinite(spread)):
        raise ValueError("the scan has no usable answer at that spot")
    if spread > MAX_SPREAD:
        raise ValueError("that spot is on an edge (part of it is the object, part what is behind): click a little "
                         "inside the object, then use the arrow keys")
    return dict(x=mx, y=my, spread=spread, n=n)


class ScanBox:
    """The scan of a folder for the server's routes: read once a file time, on the HTTP thread (never the render
    thread). `info()` None when there is no usable scan."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self._lock = threading.Lock()
        self._have = None                    # (key, Scan | None, reason)

    def _key(self):
        try:
            return tuple((self.folder / n).stat().st_mtime_ns for n in ("decode.npz", "photo.jpg"))
        except OSError:
            return None

    def _scan(self):
        key = self._key()
        with self._lock:
            if self._have is None or self._have[0] != key:
                if key is None:
                    self._have = (key, None, "no scan here: run tools/room_scan.py capture, then points, into "
                                             f"{self.folder}")
                else:
                    try:
                        self._have = (key, load(self.folder), "")
                    except ValueError as ex:
                        self._have = (key, None, str(ex))
            return self._have

    def info(self):
        key, scan, _ = self._scan()
        if scan is None:
            return None
        return dict(size=list(scan.size), photo=list(scan.photo), trusted=round(float(scan.ok.mean()), 3),
                    stamp=zlib.crc32(repr(key).encode()))

    def photo(self):
        """The photo's bytes (JPEG), or None."""
        if self._scan()[1] is None:
            return None
        try:
            data = (self.folder / "photo.jpg").read_bytes()
        except OSError:
            return None
        return data if len(data) <= 16 * 1024 * 1024 else None

    def lookup(self, x, y):
        _, scan, reason = self._scan()
        if scan is None:
            raise ValueError(reason)
        return lookup(scan, x, y)
