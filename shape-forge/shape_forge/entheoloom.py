"""Find EntheoLoom, to check that its own reader accepts a model. ENTHEOLOOM names its folder; else the folder
that holds shape-forge (shape-forge ships inside EntheoLoom); else ../EntheoLoom beside a standalone checkout."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def root():
    for cand in (os.environ.get("ENTHEOLOOM"), ROOT.parent, ROOT.parent / "EntheoLoom"):
        if cand and (Path(cand) / "stage" / "meshes.py").exists():
            return Path(cand)
    return None


def meshes():
    """EntheoLoom's stage.meshes module (pure numpy), or None when EntheoLoom is not found."""
    r = root()
    if r is None:
        return None
    if str(r) not in sys.path:
        sys.path.insert(0, str(r))
    from stage import meshes as m
    return m
