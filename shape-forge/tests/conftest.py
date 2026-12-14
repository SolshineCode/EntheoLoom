import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def sculta(tmp_path):
    """Build a Sculta-Pipe script into a .glb and return its path."""
    from shape_forge.build import run_sculta
    if not shutil.which("node") or not (ROOT / "node_modules" / "sculta-3d").is_dir():
        pytest.skip("Sculta is not installed: run npm ci in shape-forge")

    def make(code, name="part"):
        src = tmp_path / f"{name}.sculta"
        src.write_text(code, encoding="utf-8")
        out = tmp_path / f"{name}.glb"
        run_sculta(src, out)
        return out
    return make
