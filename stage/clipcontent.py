"""What a clip's own picture can take: a cheap read of its thumbnail, so the reactive chain can hold back where it would hurt.

  monochrome  (mean saturation under MONO_SAT) a grey or sepia painting: a rainbow RGB split and a hue swing break its palette,
              so the chromatic reactions (rx.snare, the kaleidoscope's phrase opening) are scaled to CHROMA_MONO.
  letterbox   (the top and bottom rows are black over LETTERBOX_ROWS of the height) a widescreen clip in a 16:9 frame: a camera
              roll tilts the black bars and an RGB split fringes them, so the roll is flattened (ROLL_LETTERBOX) and the chromatic
              reactions are scaled to CHROMA_LETTERBOX.

Used by the offline render at each cut (`Reactor.set_content`). Needs Pillow; without it, or without a thumbnail, a clip is
left at 1.0 (nothing held back). Live Stage does not call this."""
import json
from pathlib import Path

import numpy as np

MONO_SAT = 0.15
LETTERBOX_ROWS = 0.08
BLACK = 40                      # a row whose brightest pixel is under this (of 255) is black
CHROMA_MONO = 0.3
CHROMA_LETTERBOX = 0.55
ROLL_LETTERBOX = 0.0


def thumbnail(folder):
    folder = Path(folder)
    try:
        name = json.loads((folder / f"{folder.name}.loop.json").read_text("utf-8")).get("thumbnail")
        if isinstance(name, str) and name and "/" not in name and "\\" not in name and (folder / name).is_file():
            return folder / name
    except (OSError, ValueError, AttributeError):
        pass
    p = folder / f"{folder.name}.jpg"
    return p if p.is_file() else None


def describe_image(rgb):
    """(mean saturation 0..1, black share of the top and bottom bands) of an (h, w, 3) uint8 picture."""
    a = np.asarray(rgb, np.float32)
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = float(np.mean((mx - mn) / np.maximum(mx, 1.0)))
    rows = a.max(axis=(1, 2))
    h = len(rows)
    k = max(1, int(h * LETTERBOX_ROWS))
    black_top = float(np.mean(rows[:k] < BLACK))
    black_bot = float(np.mean(rows[-k:] < BLACK))
    return sat, min(black_top, black_bot)


def restraint(folder):
    """dict(chroma, roll, why) for a library clip folder; 1.0 each when nothing is known or nothing needs holding back."""
    out = dict(chroma=1.0, roll=1.0, why="")
    th = thumbnail(folder)
    if th is None:
        return out
    try:
        from PIL import Image
        with Image.open(th) as im:
            im = im.convert("RGB")
            im.thumbnail((160, 160))
            sat, bars = describe_image(np.asarray(im))
    except Exception:
        return out
    why = []
    if sat < MONO_SAT:
        out["chroma"] = min(out["chroma"], CHROMA_MONO)
        why.append("monochrome")
    if bars >= 0.6:
        out["chroma"] = min(out["chroma"], CHROMA_LETTERBOX)
        out["roll"] = ROLL_LETTERBOX
        why.append("letterbox")
    out["why"] = "+".join(why)
    return out
