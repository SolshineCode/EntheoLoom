"""stage.checks: the Checks card's engine side: the order, the words, who may, and that no check needs a network or a model."""
import ast
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from stage import checks as C

ROOT = Path(__file__).resolve().parents[2]


class Picture:
    def __init__(self):
        self.am, self.lights, self.words, self.sent = NS(running=None), [], "", []

    def command(self, c, who):
        self.sent.append((c["do"], who))
        self.am.running = "picture"

    def stop(self):
        self.am.running = None

    def state(self):
        return "good"


@pytest.fixture
def box(tmp_path):
    b = NS(clock=0.0, rec=[], on=False, why="", clips={"a": tmp_path / "a.mp4", "b": tmp_path / "b.mp4"}, used=["a", "b", "gone"], seen=[], dir=tmp_path)
    flick = lambda p, stopped, loops: b.seen.append((p.name, loops)) or dict(state="stop" if p.name == "b.mp4" else "good", words=f"{p.name} was looked at.")
    b.c = C.Checks(Picture(), tmp_path, lambda: b.clips, lambda: b.used, tmp_path / "recordings", b.rec.append, lambda: b.on, lambda: b.why, now=lambda: b.clock,
                   speed=lambda s, wait, say: (wait(0), dict(state="good", words="It holds.", parts=[dict(words="The map: holds.")]))[1], flicker=flick, sound=lambda p, stopped: dict(state="good", words=f"{p.name}: no holes."))

    def go(n=400):
        for _ in range(n):
            b.c.tick()
            if b.c.thread is None and not b.c.running():
                return
            if b.c._picture_from is not None:
                b.c.picture.am.running, b.c.picture.lights, b.c.picture.words = None, [1], "All is well."
            time.sleep(0.005)
        raise AssertionError("it never ended")
    b.go = go
    b.items = lambda: {i["name"]: i for i in b.c.packet()["items"]}
    return b


def test_all_runs_one_after_the_other_and_each_says_one_thing(box):
    (box.dir / "recordings").mkdir()
    (box.dir / "recordings" / "stage_1.mp4").write_bytes(b"x")
    assert all(i["state"] == "none" for i in box.items().values())
    box.c.command(dict(cmd="checks", do="run", what="all"))
    assert box.c.packet()["running"]
    box.go()
    d = box.items()
    assert [d[n]["state"] for n in C.ORDER] == ["good", "stop", "good", "good"], d
    assert box.c.picture.sent == [("run", "panel")] and box.seen == [("a.mp4", True), ("b.mp4", True)] and "b.mp4" in d["flicker"]["words"] and "stage_1.mp4" in d["sound"]["words"]


def test_nothing_starts_in_a_running_show_nor_by_an_ai_nor_twice(box):
    box.why = "the Full show is running"
    with pytest.raises(ValueError, match="Full show"):
        box.c.command(dict(cmd="checks", do="run", what="all"))
    box.why = ""
    with pytest.raises(ValueError, match="person"):
        box.c.command(dict(cmd="checks", do="run", what="speed"), person=False)
    box.c.command(dict(cmd="checks", do="run", what="sound"))
    with pytest.raises(ValueError, match="is running"):
        box.c.command(dict(cmd="checks", do="run", what="speed"))
    box.go()
    assert "Record a minute" in box.items()["sound"]["words"]


def test_only_clips_and_recordings_by_name_never_another_file(box):
    (box.dir / "secret.mp4").write_bytes(b"x")
    for bad in ("../secret.mp4", str(box.dir / "secret.mp4"), "secret.mp4"):
        box.c.command(dict(cmd="checks", do="run", what="sound", file=bad))
        box.go()
        assert box.items()["sound"]["state"] == "none" and "no such" in box.items()["sound"]["words"]
    for bad in (dict(do="run"), dict(do="run", what="x"), dict(do="run", what="speed", file="a"), dict(do="fly"), dict(do="stop", path="x")):
        with pytest.raises(ValueError):
            C.clean(dict(bad, cmd="checks"))


def test_a_minute_is_recorded_and_then_listened_to(box):
    (box.dir / "recordings").mkdir()
    box.c.command(dict(cmd="checks", do="record"))
    assert box.rec == [dict(cmd="rec", op="start", seconds=60.0)]
    box.on = True
    box.c.tick()
    assert box.c.packet()["running"] and "minute" in box.c.packet()["doing"]
    (box.dir / "recordings" / "stage_2.mp4").write_bytes(b"x")
    box.clock, box.on = 62.0, False
    box.go()
    assert "stage_2.mp4" in box.items()["sound"]["words"]
    box.c.command(dict(cmd="checks", do="record"))
    box.c.command(dict(cmd="checks", do="stop"))
    assert box.rec[-1] == dict(cmd="rec", op="stop") and not box.c.running()


def test_no_check_reaches_for_a_network_an_ai_or_a_key():
    """They must work without an account and without the internet: no such module is imported in any of them. The speed check asks its own hidden Stage, on this computer only."""
    files = ["checks.py", "filecheck.py", "speedcheck.py", "picturecheck.py", "bake/flashes.py", "rig/picture.py", "rig/indicators.py", "rig/places.py", "rig/markers.py"]
    never = {"requests", "httpx", "socket", "anthropic", "openai", "google", "torch", "transformers", "ollama", "aiohttp", "localmodel", "assistant", "assistant_backends"}
    for f in files:
        text = (ROOT / "stage" / f).read_text("utf-8")
        names = set()
        for n in ast.walk(ast.parse(text)):
            names |= {p for a in n.names for p in a.name.split(".")} if isinstance(n, ast.Import) else set((n.module or "").split(".")) | {a.name for a in n.names} if isinstance(n, ast.ImportFrom) else set()
        assert not names & never, (f, names & never)
        assert ("urllib" in names) == (f == "speedcheck.py"), f
        assert all("127.0.0.1" in line or "127\\.0\\.0\\.1" in line for line in text.splitlines() if "http" in line and "://" in line), f
