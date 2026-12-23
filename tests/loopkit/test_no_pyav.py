"""PyAV is for the tests alone: Stage reads clip files itself (stage/decode/mov.py), everything else asks ffmpeg."""
import ast
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SKIP = {"tests", "node_modules", "build", "dist", "site-packages"}


def imports_av(text):
    for n in ast.walk(ast.parse(text)):
        names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) and not n.level else []
        if any(m.split(".")[0] == "av" for m in names):
            return True
    return False


def test_the_check_sees_an_import_wherever_it_stands():
    assert imports_av("def f():\n    import av") and imports_av("from av.video import frame") and imports_av("import os, av as x")
    assert not imports_av("from . import avsync as av\nimport average")


def test_nothing_outside_the_tests_imports_pyav():
    files = [p for p in ROOT.rglob("*.py") if not any(d in SKIP or d.startswith(".") for d in p.relative_to(ROOT).parts[:-1])]
    assert len(files) > 100
    assert [p.relative_to(ROOT).as_posix() for p in files if imports_av(p.read_text("utf-8-sig"))] == []


def test_the_drawing_tools_read_a_clip_with_ffmpeg(tmp_path):
    from stage.recorder import find_ffmpeg
    from tools.warp_sim import read_clip
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        pytest.skip("no ffmpeg")
    clip = tmp_path / "clip.mov"
    grey = np.concatenate([np.full((36, 64, 3), 20 * i, np.uint8) for i in range(1, 11)])
    subprocess.run([ffmpeg, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x36", "-r", "25", "-i", "-", "-c:v", "png", str(clip)],
                   input=grey.tobytes(), check=True)
    frames, fps = read_clip(clip, (32, 18))
    assert len(frames) == 10 and fps == pytest.approx(25) and frames[0].shape == (18, 32, 3)
    assert [round(float(f.mean())) for f in frames] == pytest.approx([20 * i for i in range(1, 11)], abs=2)
    assert len(read_clip(clip, (32, 18), 3)[0]) == 3
