"""Live hands is not part of Lean Mode: no camera, no model, one line that says so; and a program without the folder stage/livehands runs."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage_engine import env, errors, run  # noqa: E402,F401  (env is a fixture)

from stage.livehands import desk  # noqa: E402

LINE = "Live hands needs the full program: Lean Mode leaves it out."


@pytest.mark.parametrize("preset", ["venue11", "lean-generic"])
def test_in_lean_mode_one_line_says_it_and_nothing_opens(env, preset):  # noqa: F811
    from stage.lean import gate, profile
    sel = profile.select_profile(mode="on", preset=preset)
    assert sel.profile.active and not sel.profile.camera_allowed
    env.attach_lean(sel, gate=gate.CapabilityGate(sel.profile))
    env.submit(dict(cmd="livehands", on=True), source="panel")
    run(env, 2)
    p = env.live()["livehands"]
    assert p["available"] is False and p["status"] == LINE == desk.LEAN and set(p) == set(desk.without(""))
    assert LINE in errors(env)[-1]["error"] and env.livehands is None


def test_the_app_makes_no_hands_in_lean_mode():
    text = (ROOT / "stage" / "app.py").read_text("utf-8")
    i = text.index('getattr(engine, "attach_livehands"')
    assert "not lean_prof.active" in text[i:i + 120] and text.count("LiveHands(") == 1


def test_a_lean_pack_brings_neither_the_model_nor_the_package(tmp_path):
    from stage.bake.pack import build_pack
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "models").mkdir()
    for d in ("models/camera", "hand_moves"):
        (tmp_path / "lib" / d).mkdir(parents=True, exist_ok=True)
    (tmp_path / "lib" / "models" / "camera" / "hand_landmarker.task").write_bytes(b"x")
    (tmp_path / "lib" / "hand_moves" / "wave.json").write_text("{}")
    build_pack(tmp_path / "lib", tmp_path / "out")
    names = [str(p.relative_to(tmp_path / "out")).lower() for p in (tmp_path / "out").rglob("*") if p.is_file()]
    assert names and not [n for n in names if "hand" in n or n.endswith((".task", ".tflite", ".py"))]


WITHOUT = """
import sys, json
class No:
    def find_spec(self, name, path=None, target=None):
        if name == "stage.livehands" or name.startswith("stage.livehands."):
            raise ImportError(name)
sys.meta_path.insert(0, No())
import tempfile, pathlib
from stage import engine, assistant, mcp_server, server, settings
d = pathlib.Path(tempfile.mkdtemp())
(d / "lib").mkdir()
class An:
    def features(self): return {}
e = engine.Engine(d / "lib", d / "state", analyzer=An())
e.settings.update(livehands=dict(mode="follow"))
e.submit(dict(cmd="livehands", on=True), source="panel")
for _ in range(3): e.frame(1 / 60)
p = e.live()["livehands"]
print(json.dumps([p["available"], p["status"], len(assistant.build_manual()) > 3000, "stage.livehands" in sys.modules]))
e.close()
"""


def test_a_program_without_the_folder_runs():
    r = subprocess.run([sys.executable, "-c", WITHOUT], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    assert json.loads(r.stdout.strip().splitlines()[-1]) == [False, "Live hands is not available in this run", True, False]


def test_nothing_of_it_is_loaded_until_it_is_switched_on():
    """The model file, OpenCV's networks and the camera wait for the person: a start costs only the small desk."""
    code = ("import sys, tempfile\nfrom stage.livehands.desk import LiveHands\nd = LiveHands(tempfile.mkdtemp())\nd.frame(1 / 60)\nd.packet()\n"
            "print('cv2' in sys.modules, 'mediapipe' in sys.modules, d._thread, d.camera._thread)")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    assert r.stdout.split() == ["False", "False", "None", "None"], r.stderr[-500:]
