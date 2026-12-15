"""A box of measured sides as a 3D model, for projecting onto a real box (docs/MAPPING_AN_OBJECT.md).

    python tools/make_box_model.py WIDTH HEIGHT DEPTH <library>/models

The sides in millimetres as a tape measure gives them: width (x, left to right), height (y, up), depth (z, front to
back). Writes box_<W>x<H>x<D>.glb into that folder (made if it is missing; a half millimetre is written "p", as in
box_300p5x200x150.glb). Only the proportions matter to Stage: a model is drawn at radius 1 whatever its units.

Its landmarks for calibrating (GET /api/model_points, the dots the Mapping view's Object card offers first) are the
8 corners and the centre of each of the 6 faces. Mark the face centres on the real box before calibrating (two pencil
diagonals a face): seven corners alone were measured too few for the accuracy wanted, ten points (7 corners and the 3
face centres the projector sees) were enough.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("make_demo_models_for_box", Path(__file__).with_name("make_demo_models.py"))
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)

MIN_MM, MAX_MM = 1.0, 100000.0
COLOUR = (0.85, 0.85, 0.85)


def face_centres(size):
    """The 6 face centres in the model's normalised space (box centred, corners at radius 1)."""
    half = np.asarray(size, np.float64) / float(np.linalg.norm(size))
    return [[float(s * half[a]) if i == a else 0.0 for i in range(3)] for a in range(3) for s in (-1.0, 1.0)]


def box_glb(size):
    """The .glb bytes of a box of these three sides."""
    half = np.asarray(size, np.float64) / 2.0
    return demo.glb_bytes([(demo.box(-half, half), COLOUR)], extras=dict(stage_landmarks=face_centres(size)))


def _text(v):
    return f"{v:g}"


def main(argv):
    usage = ("usage: python tools/make_box_model.py WIDTH HEIGHT DEPTH <library>/models\n"
             f"       the three sides in millimetres, each from {MIN_MM:g} to {MAX_MM:g}")
    if len(argv) != 5:
        print(usage, file=sys.stderr)
        return 2
    try:
        size = [float(v) for v in argv[1:4]]
    except ValueError:
        print(usage, file=sys.stderr)
        return 2
    if not all(np.isfinite(v) and MIN_MM <= v <= MAX_MM for v in size):
        print(usage, file=sys.stderr)
        return 2
    out = Path(argv[4])
    out.mkdir(parents=True, exist_ok=True)
    name = "box_" + "x".join(_text(v).replace(".", "p") for v in size) + ".glb"     # no dot in a model's name
    (out / name).write_bytes(box_glb(size))
    print(f"{name}: {_text(size[0])} x {_text(size[1])} x {_text(size[2])} mm, 14 landmarks (8 corners, 6 face centres). "
          f"In Stage it is model:{name[:-4]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
