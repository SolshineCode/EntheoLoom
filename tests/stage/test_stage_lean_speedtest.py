"""stage.lean.speedtest: the test somebody runs on a small tablet and sends back. Nothing here needs a graphics card, a projector or
a camera: the drawing part is driven by hand and the camera part by the rig's simulated room."""
import getpass
import json
import os
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.lean import camtest as C, patterns, speedstages as D, speedtest as T  # noqa: E402


# ------------------------------------------------------------------ the loops it makes itself

def test_the_loops_are_real_hap_clips_with_moving_pictures(tmp_path):
    from loopkit import library
    from stage.decode import hap
    ids = patterns.make_library(tmp_path, loops=2, size=(64, 32), count=6)
    found = {c.data["id"]: c for c in library.scan(tmp_path).clips}
    assert set(ids) == set(found) and not library.scan(tmp_path).errors
    r = hap.open_hap(library.clip_paths(tmp_path, "speed-test-1").video)
    pics = list(r.iter_frames())
    assert (r.width, r.height, r.frames, r.texture_format, r.fps) == (64, 32, 6, "hap", 30)
    assert len(set(pics)) == 6 and all(len(p) == 64 * 32 // 2 for p in pics)


def test_three_of_them_fill_the_clip_memory_as_the_starter_loops_did():
    s = D.LOOPS
    mb = s["loops"] * s["count"] * s["size"][0] * s["size"][1] / 2 / 2 ** 20
    assert 180 < mb < 215, "the tablet held three loops in 211 of its 224 MB"


# ------------------------------------------------------------------ the plan

def test_the_plan_covers_what_was_asked_in_about_ten_minutes():
    plan = D.plan(room=True)
    have = {(s["size"], s["loops"], s["mapping"]) for s in plan if s["draw"] == "full"}
    assert {(s["size"], s["mapping"]) for s in plan if s["draw"] == "960x540"} >= {(z, m) for z in ((1280, 720), (1920, 1080)) for m in ("flat4", "flat12", "curved4", "cutout")}
    for loops in (1, 2, 3):
        for m in ("none", "flat1", "flat4", "flat12", "curved1", "curved4", "cutout"):
            assert ((854, 480), loops, m) in have
    for size in ((1280, 720), (1920, 1080)):
        for m in ("none", "flat4", "flat12", "curved4", "cutout"):
            assert (size, 3, m) in have
    assert any(s["mapping"] == "room" for s in plan) and not any(s["mapping"] == "room" for s in D.plan(room=False))
    total = sum(s["settle"] + s["measure"] for s in plan)
    assert 480 <= total <= 690 and all(s["measure"] >= 8 and s["settle"] >= 2.5 for s in plan)
    assert plan[-1]["measure"] >= 60, "the last one is long: that is where heat shows"


@pytest.mark.parametrize("kind,count", [("flat1", 1), ("flat4", 4), ("flat12", 12), ("curved1", 1), ("curved4", 4), ("cutout", 1)])
@pytest.mark.parametrize("size", [(854, 480), (1920, 1080)])
def test_stage_accepts_every_mapping_of_the_plan(kind, count, size):
    from stage.mapping import outputs, warp
    st = outputs.MappingStore(None, program_size=(854, 480))
    st.attach_output(None, size)
    for c in D.mapping_commands(kind, size):
        st.command(c)
    s = st.output().set.surfaces
    assert len(s) == count and sum(warp.active(x) for x in s) == (count if kind.startswith("curved") else 0)
    assert (kind == "cutout") == (outputs.blend_active(st.output().blend) and s[0]["shape"] == "poly")


# ------------------------------------------------------------------ one stage after the other, with a made-up clock

class Fake:
    """What the director asks of Stage: a clock, a window size, commands, and what is drawn."""
    def __init__(self, work=lambda s: 0.012, screen=(1920, 1080), clock_share=lambda t: 1.0):
        self.t, self.work, self.screen, self.share, self.sent, self.stage, self.closed = 0.0, work, screen, clock_share, [], None, []

    def now(self):
        return self.t

    def resize(self, size):
        self.size = size

    def setup(self, stage):
        self.stage = stage
        self.sent.append((stage["size"], stage["loops"], stage["mapping"]))

    def drawn(self):
        return dict(mode="direct" if self.stage["mapping"] == "none" else "mapped", loops=self.stage["loops"])

    def machine(self):
        return dict(rss_mb=380.0, clips_mb=199.0, cpu=0.2, cpu_all=0.3, clock=self.share(self.t))

    def ready(self):
        return True


def drive(f, plan, limit=100000):
    out = []
    d = D.Director(f, plan, out.append)
    n = 0
    while not d.frame() and n < limit:
        busy = f.work(f.stage) if f.stage else 0.01
        f.t += busy
        d.worked(gpu_ms=busy * 700)
        f.t += max(0.0, 1 / 30 - busy)
        n += 1
    return d, out


SHORT = [dict(s, settle=1.0, measure=3.0) for s in D.plan(room=False)]


def test_a_machine_that_keeps_up_gets_every_stage_and_held():
    f = Fake()
    d, out = drive(f, SHORT)
    rows = [r for r in out if r["kind"] == "stage"]
    assert len(rows) == len(SHORT) and d.why == "done"
    r = rows[0]
    assert abs(r["fps"] - 30) < 0.5 and r["late"] == 0 and abs(r["work_p95"] - 12) < 0.5 and abs(r["gpu_p95"] - 8.4) < 0.5 and r["held"] is True
    assert r["rss_mb"] == 380 and r["clips_mb"] == 199 and r["clock_min"] == 1.0


def test_late_pictures_are_not_held():
    k = [0]

    def work(s):
        k[0] += 1
        return 0.055 if s["mapping"] == "flat12" and k[0] % 10 == 0 else 0.012
    _, out = drive(Fake(work), SHORT)
    by = {(tuple(r["size"]), r["loops"], r["mapping"]): r for r in out if r["kind"] == "stage"}
    assert by[((854, 480), 3, "flat12")]["held"] is False and by[((854, 480), 3, "flat4")]["held"] is True


def test_a_stage_that_crawls_is_cut_short_and_what_is_heavier_is_left_out():
    f = Fake(lambda s: 0.2 if s["size"] == (1920, 1080) else 0.012)
    d, out = drive(f, SHORT)
    big = [r for r in out if r["kind"] == "stage" and tuple(r["size"]) == (1920, 1080)]
    assert big[0]["cut"] and all(r.get("skipped") for r in big[1:]) and d.why == "done"
    f = Fake(lambda s: 0.6)
    d, out = drive(f, SHORT)
    assert d.why == "slow" and f.t < 40, "a machine that cannot draw even one loop is not tortured for ten minutes"


def test_heat_ends_it_and_a_processor_that_merely_rests_does_not():
    f = Fake(lambda s: 0.05, clock_share=lambda t: 1.0 if t < 30 else 0.4)
    d, _ = drive(f, SHORT)
    assert d.why == "hot" and f.t < 70
    d, _ = drive(Fake(clock_share=lambda t: 0.4), SHORT)
    assert d.why == "done", "pictures on time: it saves power"


def test_esc_or_two_taps_end_it():
    f = Fake()
    d = D.Director(f, SHORT, lambda r: None)
    assert not d.frame()
    d.stop("asked")
    assert d.frame() and d.why == "asked"
    assert D.Taps(lambda: f.t).tap() is False
    taps = D.Taps(lambda: f.t)
    taps.tap()
    f.t += 0.5
    assert taps.tap() is True
    f.t += 5
    assert taps.tap() is False


def test_a_picture_larger_than_the_screen_is_said_not_measured():
    f = Fake(screen=(1280, 800))
    _, out = drive(f, SHORT)
    big = [r for r in out if r["kind"] == "stage" and tuple(r["size"]) == (1920, 1080)]
    assert big and all(r["skipped"] == "the screen is smaller than this" for r in big)


def test_a_mapping_that_was_not_drawn_is_not_called_held():
    f = Fake()
    f.drawn = lambda: dict(mode="direct", loops=f.stage["loops"])
    _, out = drive(f, SHORT)
    by = [r for r in out if r["kind"] == "stage" and r["mapping"] == "flat4"]
    assert by and all(r["held"] is False and "not drawn" in r["note"] for r in by)


# ------------------------------------------------------------------ the text file

def rows(**kw):
    f = Fake(**kw)
    d, out = drive(f, SHORT)
    return [dict(kind="machine", gpu="Intel(R) HD Graphics 4200", cpu="Intel(R) Core(TM) i5-4210Y CPU @ 1.50GHz", ram_mb=4000, windows="10.0.19045", version="abc1234",
                 screen=[1920, 1080], power="mains", lean="venue11", gpu_timer=True)] + out + [dict(kind="end", why=d.why)]


def test_the_report_has_one_plain_sentence_for_every_stage():
    text = T.report(rows(work=lambda s: 0.05 if s["mapping"] == "flat12" else 0.012))
    assert "3 loops, 4 flat surfaces, picture 854 x 480: 30 fps held" in text
    assert "3 loops, 12 flat surfaces, picture 854 x 480: 30 fps not held (20 fps)" in text
    assert "3 loops, no mapping, picture 1920 x 1080: 30 fps held" in text and "Intel(R) HD Graphics 4200" in text
    assert "part 2 (camera): not asked for" in text.lower()


def test_a_stopped_or_crashed_test_still_gives_a_report():
    some = rows()[:6]
    assert "ended before its end" in T.report(some)
    assert "Esc" in T.report(some + [dict(kind="end", why="asked")]) and "too hot" in T.report(some + [dict(kind="end", why="hot")])
    assert "No stage was measured" in T.report([])


def test_nothing_personal_is_in_the_file(tmp_path):
    text = T.report([T.machine_facts()] + rows() + [dict(kind="error", words=f"could not open {Path.home()}\\x on {socket.gethostname()} for {getpass.getuser()}")])
    low = text.lower()
    for secret in (getpass.getuser(), socket.gethostname(), str(Path.home()), os.environ.get("USERPROFILE", "?")):
        if len(secret) > 2:
            assert secret.lower() not in low, secret
    assert ":\\" not in text


def test_the_questions_default_to_no_camera_and_never_wait_for_nobody():
    assert T.ask("x", stdin=None) is False
    assert T.questions(lambda words, **k: False) == dict(camera=False, keep=False, which=None)
    asked = []

    def yes(words, **k):
        asked.append(words)
        return len(asked) == 1
    got = T.questions(yes, cameras=lambda: ["Front Camera", "Rear Camera"])
    assert got == dict(camera=True, keep=False, which=1)
    assert "slowly" in asked[0] and "stripes" in asked[0], "the changing patterns are named before the answer"


# ------------------------------------------------------------------ the camera part, in a simulated room

def test_the_camera_part_measures_a_scan_and_keeps_no_picture(tmp_path):
    from stage.rig import sim
    room = sim.Room("uneven", projector=(640, 400), camera=(640, 360))
    got = []
    C.measure(room.display, room.camera, room.clock, got.append)
    by = {r["what"]: r for r in got}
    assert 0.05 < by["delay"]["seconds"] < 0.3 and by["noise"]["levels"] > 0
    s = by["scan"]
    assert s["trusted"] > 0.8 and s["pictures"] > 25 and s["seconds_per_picture"] > 0 and s["processing_s"] >= 0 and s["shapes"] >= 1 and s["peak_mb"] >= 0
    assert "photo" not in json.dumps(got) and list(tmp_path.iterdir()) == []
    text = T.report(rows() + [dict(r, kind="camera") for r in got])
    assert "of the lit picture was measured" in text


def test_photos_are_kept_only_when_asked(tmp_path):
    from stage.rig import sim
    room = sim.Room("flat", projector=(640, 400), camera=(640, 360))
    C.measure(room.display, room.camera, room.clock, lambda r: None, keep=tmp_path)
    assert (tmp_path / "photo.jpg").is_file()


def test_the_names_of_cameras_stay_here():
    assert C.facing("Surface Camera Rear") == "rear" and C.facing("Integrated Webcam (front)") == "front" and C.facing("Anna's phone") == "unknown side"
    assert C.choose(["Front", "Rear"]) == 1 and C.choose(["A", "B"]) == 0 and C.choose([]) is None


def test_the_sizes_a_camera_really_gives():
    import numpy as np

    class Cap:
        def __init__(self, size):
            self.size, self.n = size, 0

        def read(self):
            clock[0] += 1 / 15
            return True, np.zeros((self.size[1], self.size[0], 3), np.uint8)

        def release(self):
            closed.append(1)
    clock, closed = [0.0], []

    def opener(index, size, fps):
        if size[0] > 1280:
            raise RuntimeError("no")
        return Cap(size if size[0] >= 1280 else (640, 480))
    got = C.sizes(0, opener=opener, now=lambda: clock[0])
    assert got[0]["got"] == [640, 480] and abs(got[0]["fps"] - 15) < 1 and got[-1]["got"] is None and len(closed) == len(got) - 1


def test_the_command_is_there_and_refuses_while_stage_plays(monkeypatch, capsys):
    from entheoloom import cli
    assert "speed-test" in cli.COMMANDS
    monkeypatch.setattr(cli, "_running", lambda state: (dict(pid=1), True))
    assert T.main([]) == 1 and "close" in capsys.readouterr().out.lower()


# ------------------------------------------------------------------ when things go wrong

def test_a_name_with_a_space_does_not_get_through(monkeypatch):
    monkeypatch.setattr(getpass, "getuser", lambda: "John Smith")
    for words in ("cannot open 'C:\\Users\\John Smith\\Downloads\\x.mov' now", "no C:\\Users\\John Smith\\a b\\x.mov", "John Smith's file"):
        assert "smith" not in T.clean(words).lower() and "x.mov" not in T.clean(words)
    monkeypatch.setattr(getpass, "getuser", lambda: "jsmith")
    assert T.clean("panel at http://127.0.0.1:80/?k=secret now") == "panel at (an address) now"
    assert "smith" not in T.clean("cannot open 'C:\\Users\\John Smith\\x.mov'").lower()


def test_a_worker_that_hangs_is_ended(tmp_path, monkeypatch):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "__init__.py").write_text("")
    (tmp_path / "x" / "hang.py").write_text("import time\ntime.sleep(60)\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    assert T._worker("x.hang", dict(out=str(tmp_path / "rows")), tmp_path, stall=1.0) == "stuck"


def test_a_worker_that_is_done_ends_cleanly_while_its_window_is_open(tmp_path, monkeypatch):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "__init__.py").write_text("")
    (tmp_path / "x" / "done.py").write_text("import json, sys, time\nfrom stage.lean import orphan\n"
                                            "orphan.watch(lambda: None, json.load(open(sys.argv[1]))['tmp'])\ntime.sleep(0.5)\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + str(ROOT))
    assert T._worker("x.done", dict(out=str(tmp_path / "rows")), tmp_path) == 0


def test_a_worker_whose_window_was_closed_ends_and_clears_up(tmp_path):
    from stage.lean import orphan
    folder = tmp_path / "tmp"
    folder.mkdir()
    (folder / "loop.mov").write_bytes(b"x")
    told = []
    orphan.watch(lambda: told.append("stop"), folder, read=lambda: b"", grace=0.05, leave=told.append).join(5)
    assert told == ["stop", 1] and not folder.exists()


def test_part_one_is_safe_and_a_protected_desktop_is_no_loss(tmp_path, monkeypatch, capsys):
    from entheoloom import cli
    ran = []

    def worker(module, config, tmp, show=None, **kw):
        ran.append(module)
        if module.endswith("speedstages"):
            with open(config["out"], "a", encoding="utf-8") as f:
                for r in rows():
                    f.write(json.dumps(r) + "\n")
            return 0
        return "stuck"
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(cli, "_running", lambda state: (None, False))
    monkeypatch.setattr(patterns, "make_library", lambda *a, **k: ["a", "b", "c"])
    monkeypatch.setattr(T, "_worker", worker)
    monkeypatch.setattr(T, "questions", lambda: dict(camera=True, keep=False, which=0))
    monkeypatch.setattr(T, "_cameras", lambda: [])
    monkeypatch.setattr(Path, "home", lambda: home)
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    assert T.main(["--out", str(blocked / "result.txt")]) == 0
    text = (home / "result.txt").read_text("utf-8")
    assert len(ran) == 2 and "PART 1" in text and "did not answer any more" in text and "30 fps held" in capsys.readouterr().out
