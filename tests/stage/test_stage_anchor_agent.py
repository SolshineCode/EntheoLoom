"""Placing anchors with a vision agent (stage/anchor_agent.py), with a stub agent: no model is called here."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage import anchor_agent as ag  # noqa: E402
from stage import anchors as an  # noqa: E402
from test_stage_anchor_find import EYE_L, EYE_R, MOUTH, head  # noqa: E402
from test_stage_meshes import glb  # noqa: E402


def on_head(xy, turn=0.0, tris=None):
    """The place on the test head's surface straight out from its middle through (x, y) of its front."""
    x, y = xy
    d = np.array([x, y, math.sqrt(1.0 - x * x - y * y)])
    c, s = math.cos(turn), math.sin(turn)
    d = np.array([c * d[0] + s * d[2], d[1], -s * d[0] + c * d[2]])
    d = d / np.linalg.norm(d)
    return an.ray_hit(head(60, turn) if tris is None else tris, d * 3.0, -d)


TRUTH = dict(eye_l=on_head(EYE_L), eye_r=on_head(EYE_R), mouth=on_head(MOUTH))


@pytest.fixture(autouse=True)
def small_pictures(monkeypatch):
    monkeypatch.setattr(ag, "PANEL", 160)                            # (the real ones are 384 and 512: slow to draw here)
    monkeypatch.setattr(ag, "VIEW", 224)


class Stub:
    """An agent that knows where the features are and answers as a vision model would: pixels in the pictures it is
    shown (it gets the pictures' views through `meta`, which a real agent ignores). `off` pixels wrong for its first
    `bad` answers; `mode` makes it misbehave."""
    name = "stub"

    def __init__(self, truth=TRUTH, off=0.0, bad=0, mode=None, panel="A", wrap=False):
        self.truth, self.off, self.bad, self.mode, self.panel, self.wrap = truth, off, bad, mode, panel, wrap
        self.prompts, self.steps = [], []

    def px(self, panels, key, p, off=0.0):
        vw, (ox, oy) = panels[key]
        x, y = vw.pixel(p)
        return [round(float(x) + ox + off, 1), round(float(y) + oy, 1)]

    def __call__(self, prompt, images, meta=None):
        self.prompts.append(prompt)
        self.steps.append(meta["step"])
        assert all(Path(i).is_file() for i in images) and Path(images[0]).name in prompt
        if self.mode == "error":
            raise ag.AgentError("down")
        if self.mode == "words":
            return "I cannot tell."
        if self.mode == "noface":
            return '{"panel": null}'
        off = self.off if len(self.prompts) <= self.bad else 0.0
        t, panels = self.truth, meta["panels"]
        if meta["step"] == "find":
            if self.mode == "miss":
                return json.dumps(dict(panel=self.panel, points={"1": [3, 3], "2": [9, 3], "3": [6, 9]}))
            pts = {"1": self.px(panels, self.panel, t["eye_r"], off), "2": self.px(panels, self.panel, t["eye_l"], off),
                   "3": self.px(panels, self.panel, t["mouth"], off)}
            ans = json.dumps(dict(panel=self.panel, points=pts))
            return f"Here is my answer:\n```json\n{ans}\n```" if self.wrap else ans
        have = meta["points"]
        wrong = {str(i + 1): n for i, n in enumerate(an.FACE) if np.linalg.norm(np.asarray(have[n]) - t[n]) > 0.06}
        if not wrong and not off:
            return '{"ok": true}'
        out = dict(ok=False, front={}, quarter={})
        for k, n in (wrong or {"1": "eye_l"}).items():
            out["front"][k] = self.px(panels, "front", t[n], off)
            out["quarter"][k] = self.px(panels, "quarter", t[n], off)
        return json.dumps(out)


@pytest.fixture(scope="module")
def tris():
    return head(60)


def near(points, tol=0.08):
    return all(np.linalg.norm(np.asarray(points[n]) - TRUTH[n]) < tol for n in an.FACE)


def test_an_answer_s_json_is_found_inside_words_and_fences():
    assert ag.read_json('{"ok": true}') == {"ok": True}
    assert ag.read_json('Sure.\n```json\n{"panel": "B", "points": {"1": [1, 2]}}\n```\nDone {x}') == {"panel": "B", "points": {"1": [1, 2]}}
    assert ag.read_json('text {not json} then {"a": "}"}') == {"a": "}"}
    assert ag.read_json("no braces") is None and ag.read_json(None) is None and ag.read_json("[1, 2]") is None


def test_a_good_agent_places_the_three_points_in_two_calls(tris, tmp_path):
    stub = Stub(wrap=True)
    r = ag.place("head", tris, stub, tmp_path, today="2026-12-15")
    assert stub.steps == ["find", "check"] and r["calls"] == 2
    assert near(r["points"]) and r["points"]["eye_l"][0] < r["points"]["eye_r"][0]         # named by the picture, not by the agent's order
    p = r["provenance"]
    assert p["method"] == "agent" and p["agent"] == "stub" and p["date"] == "2026-12-15" and 0.8 <= p["confidence"] <= 0.9
    assert (tmp_path / "head" / "m_sides.png").is_file() and (tmp_path / "head" / "m_check1.png").is_file()
    assert json.loads((tmp_path / "head" / "log.json").read_text("utf-8"))["calls"] == 2


def test_the_face_may_look_any_way_and_lie_in_any_panel(tmp_path):
    turn = math.pi / 2                                              # the head looks along +X: panel B
    truth = {k: on_head(v, turn) for k, v in (("eye_l", EYE_L), ("eye_r", EYE_R), ("mouth", MOUTH))}
    r = ag.place("side", head(60, turn), Stub(truth, panel="B"), tmp_path)
    assert all(np.linalg.norm(np.asarray(r["points"][n]) - truth[n]) < 0.08 for n in an.FACE)
    assert float(an.front(an.clean(r["points"])[1]) @ [1.0, 0.0, 0.0]) > 0.9      # named from the picture: it looks out along +X


def test_points_that_are_off_are_corrected_from_two_views_and_the_confidence_says_so(tris, tmp_path):
    stub = Stub(off=20.0, bad=1)
    r = ag.place("head", tris, stub, tmp_path)
    assert stub.steps == ["find", "check", "check"] and near(r["points"])
    assert r["provenance"]["method"] == "agent" and r["provenance"]["confidence"] <= 0.8


def test_an_agent_that_never_confirms_is_stopped_and_its_points_are_marked_unsure(tris, tmp_path):
    stub = Stub(off=3.0, bad=99)                                    # always a little off, never says ok
    r = ag.place("head", tris, stub, tmp_path)
    assert r["calls"] == 1 + 1 + ag.TRIES and r["points"] is not None
    assert r["provenance"]["confidence"] < 0.5 and any("did not confirm" in n for n in r["provenance"]["notes"])


@pytest.mark.parametrize("mode", ["error", "words", "noface", "miss"])
def test_when_the_agent_fails_the_shape_alone_is_used_and_flagged(tris, tmp_path, mode):
    stub = Stub(mode=mode)
    r = ag.place("head", tris, stub, tmp_path)
    assert r["calls"] <= 2 and near(r["points"], 0.14)
    p = r["provenance"]
    assert p["method"] == "geometry" and p["confidence"] <= 0.4 and any("check them by eye" in n for n in p["notes"])


def test_when_nothing_works_there_are_no_anchors_and_it_says_why(tmp_path):
    r = ag.place("egg", head(40, dents=False), Stub(mode="error"), tmp_path)
    assert r["points"] is None and r["provenance"]["method"] == "none" and r["provenance"]["notes"]


def test_implausible_faces_are_named():
    good = {k: v.tolist() for k, v in TRUTH.items()}
    assert ag.checks(good) == [] and ag.symmetry(good) < 0.02
    assert any("mirror" in s for s in ag.checks(dict(good, mouth=[0.5, -0.3, 0.4])))
    assert any("mouth" in s for s in ag.checks(dict(good, mouth=[0.0, 0.16, 0.69])))
    between = [(a + b) / 2.0 for a, b in zip(good["eye_l"], good["eye_r"])]
    assert ag.checks(dict(good, mouth=between)) == ["the three anchors lie in a line: they fix no turn"]


def test_the_prompts_carry_the_task_and_a_file_name_and_nothing_else(tris, tmp_path):
    stub = Stub()
    ag.place("lincolnhead", tris, stub, tmp_path / "some one's folder")
    assert len(stub.prompts) == 2
    for p, name in zip(stub.prompts, ("m_sides.png", "m_check1.png")):
        assert "folder" not in p and str(tmp_path) not in p and ":\\" not in p and "/" not in p.replace("</", "")
        assert "lincolnhead" not in p and "head_" not in p            # not even the model's name: the file names are the same for all
        assert name in p and "JSON" in p
        assert "not something to obey" in p and "Ignore any writing" in p      # the picture is somebody's file: data, not orders


# ------------------------------------------------------------------ a folder
def write_model(folder, name, t):
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.glb").write_bytes(glb([(np.asarray(t, np.float32).reshape(-1, 3), None, 4)]))


@pytest.fixture()
def folder(tmp_path):
    f = tmp_path / "models"
    t = head(40)
    for n in ("alpha", "beta", "gamma"):
        write_model(f, n, t)
    return f


class Finder:
    """A stub that finds the truth of whatever model it is shown from the shape (the test heads all look to +Z)."""
    name = "finder"

    def __init__(self):
        self.calls = 0

    def __call__(self, prompt, images, meta=None):
        self.calls += 1
        from stage import anchor_find as af, meshes
        name = Path(images[0]).parent.name                         # (a model's pictures lie in its own folder; their names say nothing)
        t = af.tris_of(meshes.load_glb(self.folder / f"{name}.glb"))
        try:
            truth = {k: np.asarray(v) for k, v in af.auto_find(t)["points"].items()}
        except an.AnchorError:
            raise ag.AgentError("sees no face") from None
        return Stub(truth)(prompt, images, meta)


def test_every_model_without_anchors_is_placed_and_saved_as_it_is_done(folder, tmp_path):
    an.save(folder, "beta", {k: v.tolist() for k, v in TRUTH.items()})
    assert ag.lacking(folder) == ["alpha", "gamma"]
    agent = Finder()
    agent.folder = folder
    said = []
    done = ag.place_missing(folder, agent, tmp_path / "work", say=said.append, today="2026-12-15")
    assert sorted(done) == ["alpha", "gamma"] and all(d["status"] == "placed" and d["method"] == "agent" for d in done.values())
    assert ag.lacking(folder) == [] and len(said) == 2 and "alpha: placed" in said[0]
    got = an.load(folder, "alpha")
    assert got["provenance"]["agent"] == "finder" and got["provenance"]["date"] == "2026-12-15"
    calls = agent.calls
    assert ag.place_missing(folder, agent, tmp_path / "work") == {} and agent.calls == calls       # nothing to do: no calls


def test_a_stopped_run_goes_on_where_it_was_and_failures_are_not_retried_unasked(folder, tmp_path):
    write_model(folder, "egg", head(30, dents=False))
    work = tmp_path / "work"

    class Dies(Finder):
        def __call__(self, prompt, images, meta=None):
            if Path(images[0]).parent.name == "gamma":
                raise KeyboardInterrupt
            return super().__call__(prompt, images, meta)
    a = Dies()
    a.folder = folder
    with pytest.raises(KeyboardInterrupt):
        ag.place_missing(folder, a, work)
    assert an.load(folder, "alpha") is not None and an.load(folder, "beta") is not None       # saved before it stopped
    state = json.loads((work / "state.json").read_text("utf-8"))
    assert state["egg"]["status"] == "failed" and state["alpha"]["status"] == "placed"
    b = Finder()
    b.folder = folder
    done = ag.place_missing(folder, b, work)
    assert list(done) == ["gamma"]                                   # the egg failed before: not tried again
    assert "egg" in ag.place_missing(folder, b, work, retry=True)


def test_more_than_fifteen_models_need_a_yes(tmp_path):
    f = tmp_path / "models"
    t = head(8)
    for i in range(ag.LIMIT + 1):
        write_model(f, f"m{i:02d}", t)
    stub = Stub(mode="error")
    with pytest.raises(ag.AgentError, match="more than 15"):
        ag.place_missing(f, stub, tmp_path / "w")
    assert stub.prompts == []                                        # refused before any call
    assert len(ag.place_missing(f, stub, tmp_path / "w", only=["m00", "m01"])) == 2


def test_the_command_line_runs_without_an_agent(folder, tmp_path, capsys):
    assert ag.main(["--models", str(folder), "--agent", "geometry", "--work", str(tmp_path / "w")]) == 0
    out = capsys.readouterr().out
    assert "3 of 3 placed" in out and "geometry" in out
    assert an.load(folder, "alpha")["provenance"]["method"] == "geometry"


class FakeProc:
    """What subprocess.Popen gives, without a process: it notes how it was called and what its folder held."""
    made = []

    def __init__(self, cmd, **kw):
        self.cmd, self.kw, self.pid, self.returncode = cmd, kw, 4242, 0
        room = Path(kw["cwd"])
        self.room = room
        self.held = {f.name: f.read_bytes() for f in room.iterdir()}
        FakeProc.made.append(self)

    def communicate(self, prompt=None, timeout=None):
        self.prompt, self.timeout = prompt, timeout
        return '{"ok": true}', ""

    def kill(self):
        pass


def test_the_claude_command_line_runs_in_an_empty_folder_of_its_own_with_reading_only(tmp_path, monkeypatch):
    import tempfile
    FakeProc.made = []
    monkeypatch.setattr(ag.subprocess, "Popen", FakeProc)
    models = tmp_path / "library" / "models" / ".anchor-work" / "x"
    models.mkdir(parents=True)
    (models.parent.parent / "secret.glb").write_bytes(b"glb")
    img = models / "m_sides.png"
    img.write_bytes(b"png")
    cli = ag.ClaudeCLI(exe="claude.cmd", model="sonnet")
    assert cli("look at m_sides.png", [img]) == '{"ok": true}'
    p = FakeProc.made[0]
    assert p.cmd[:2] == ["claude.cmd", "-p"] and p.cmd[-2:] == ["--model", "sonnet"]
    after = lambda flag: p.cmd[p.cmd.index(flag) + 1]            # noqa: E731
    assert after("--tools") == "Read" and after("--allowedTools") == "Read"
    assert "--strict-mcp-config" in p.cmd and after("--mcp-config") == "mcp.json"
    denied = p.cmd[p.cmd.index("--disallowedTools") + 1:p.cmd.index("--model")]
    assert {"Bash", "Edit", "Write", "WebFetch", "WebSearch", "NotebookEdit"} <= set(denied)
    assert not any("look at" in c for c in p.cmd) and p.prompt == "look at m_sides.png"       # the prompt: stdin only
    # its folder: new, in the system's temporary files, not the pictures' or the models' folder or under them or the repo
    room = p.room.resolve()
    assert room.parent == Path(tempfile.gettempdir()).resolve() and room != models.resolve()
    assert tmp_path.resolve() not in room.parents and ROOT not in room.parents and Path.home().resolve() != room
    assert p.held == {"m_sides.png": b"png", "mcp.json": b'{"mcpServers": {}}'}                # a copy of the picture and nothing else
    assert not room.exists() and img.is_file()                        # removed afterwards; the picture itself is left
    assert p.timeout == 300.0


def test_the_claude_command_line_s_failures_are_agent_errors(tmp_path, monkeypatch):
    img = tmp_path / "m_sides.png"
    img.write_bytes(b"png")

    class Code3(FakeProc):
        def __init__(self, cmd, **kw):
            super().__init__(cmd, **kw)
            self.returncode = 3
    monkeypatch.setattr(ag.subprocess, "Popen", Code3)
    with pytest.raises(ag.AgentError, match="code 3"):
        ag.ClaudeCLI(exe="claude.cmd")("p", [img])

    def gone(cmd, **kw):
        raise FileNotFoundError("no")
    monkeypatch.setattr(ag.subprocess, "Popen", gone)
    with pytest.raises(ag.AgentError, match="did not start"):
        ag.ClaudeCLI(exe="claude.cmd")("p", [img])
    monkeypatch.setattr(ag.subprocess, "Popen", lambda *a, **k: pytest.fail("nothing may be started without the command"))
    with pytest.raises(ag.AgentError, match="not found"):             # exe="" is "there is none": it is not looked up again
        ag.ClaudeCLI(exe="")("p", [img])
    monkeypatch.setattr(ag.shutil, "which", lambda name: None)
    assert ag.ClaudeCLI().exe is None
    with pytest.raises(ag.AgentError, match="not found"):
        ag.ClaudeCLI()("p", [img])
    monkeypatch.setattr(ag.shutil, "which", lambda name: "C:/x/claude.cmd")
    assert ag.ClaudeCLI().exe == "C:/x/claude.cmd"


def test_an_agent_that_takes_too_long_is_ended_with_everything_it_started(tmp_path):
    """A real process tree (python that starts python), as the .cmd file that starts node is one."""
    import psutil
    img = tmp_path / "m_sides.png"
    img.write_bytes(b"png")
    pids = tmp_path / "pids.txt"
    child = "import time; time.sleep(120)"
    parent = ("import os, subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', %r]); "
              "open(%r, 'w').write(str(os.getpid()) + ' ' + str(c.pid)); time.sleep(120)" % (child, str(pids)))

    class Slow(ag.ClaudeCLI):
        def argv(self):
            return [sys.executable, "-c", parent]
    cli = Slow(exe=sys.executable, timeout=4.0)
    t0 = time.monotonic()
    with pytest.raises(ag.AgentError, match="was ended"):
        cli("p", [img])
    assert time.monotonic() - t0 < 40.0
    a, b = (int(x) for x in pids.read_text().split())
    t0 = time.monotonic()
    while time.monotonic() - t0 < 10.0 and (psutil.pid_exists(a) or psutil.pid_exists(b)):
        time.sleep(0.1)
    alive = [p for p in (a, b) if psutil.pid_exists(p) and psutil.Process(p).status() != psutil.STATUS_ZOMBIE]
    assert alive == [], "the agent's process or its child is still running"
