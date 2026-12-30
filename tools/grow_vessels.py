"""Grows the fine lines inside the hands and writes stage/mapping/vessels.npz. To be run again when the hand's skin changes: python tools/grow_vessels.py"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage.mapping import vessels as V  # noqa: E402

if __name__ == "__main__":
    t = V.grow()
    out = ROOT / "stage" / "mapping" / "vessels.npz"
    np.savez_compressed(out, points=t.points.astype(np.float16).astype(np.float32), up=t.up.astype(np.int16), bones=t.bones.astype(np.uint8), much=t.much.astype(np.float16), along=t.along, wide=t.wide.astype(np.float16),
                        skin=np.round(V.under_skin(t) * 255).astype(np.uint8))
    print(f"{len(t.points)} points, {out.stat().st_size // 1024} KB")
