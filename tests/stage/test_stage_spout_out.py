"""stage.spout_out: the setting, the command and the live packet; the sender's life with a fake Spout and a fake GL
context (names, retries, a missing library, a receiver that blocks); the feedback guard; flags, Lean Mode and the loop."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import app  # noqa: E402
from stage import spout_out as SO  # noqa: E402
from test_stage_app import Counting, FakeBackend, ScriptedEngine, fakes, run_loop  # noqa: E402,F401


class Settings(dict):
    def update(self, **kw):
        dict.update(self, kw)


# ------------------------------------------------------------------ the setting, the command, the packet
def test_off_by_default_and_a_damaged_setting_falls_back():
    c = SO.SpoutControl(Settings())
    assert c.config() == dict(enabled=False, name="EntheoLoom Stage", picture="program") and not c.wanted
    assert c.packet() == dict(enabled=False, name="EntheoLoom Stage", picture="program", state="off", sent_as=None, size=None, message=None)
    assert SO.clean_settings(dict(enabled="yes", name="", picture=3)) == SO.defaults()
    assert SO.clean_settings(dict(enabled=True, name="  Main ", picture="mapped")) == dict(enabled=True, name="Main", picture="mapped")
    assert SO.clean_settings([1]) == SO.defaults()


@pytest.mark.parametrize("bad", [{}, dict(enabled=1), dict(name=""), dict(name="x" * 49), dict(name="a\nb"), dict(name="B\u00fchne"),
                                 dict(name=5), dict(picture="window"), dict(size=[1, 2]), dict(enabled=True, name="")])
def test_a_bad_command_changes_nothing(bad):
    s = Settings()
    c = SO.SpoutControl(s)
    with pytest.raises(ValueError):
        c.command(dict(bad, cmd="spout_out"))
    assert s == {} and c.config() == SO.defaults() and c.gen == 0


def test_the_command_saves_and_the_flags_are_for_this_run_only():
    s = Settings()
    c = SO.SpoutControl(s)
    c.override(enabled=True, name="Tonight")
    assert c.wanted and c.config()["name"] == "Tonight" and s == {}
    c.command(dict(cmd="spout_out", picture="mapped"))
    assert s["spout_out"] == dict(enabled=False, name="EntheoLoom Stage", picture="mapped"), "the overrides are not saved"
    assert c.wanted and c.config()["name"] == "Tonight"
    c.command(dict(cmd="spout_out", enabled=False))
    assert not c.wanted and c.config()["name"] == "Tonight"


def test_the_engine_command_is_saved_restored_and_in_the_live_packet(tmp_path):
    from stage.engine import Engine
    (tmp_path / "lib").mkdir()
    eng = Engine(tmp_path / "lib", tmp_path / "state")
    try:
        eng.submit(dict(cmd="spout_out", enabled=True, name="Wall"))
        eng.submit(dict(cmd="spout_out", name=""))
        eng.frame(1 / 60)
        eng.frame(1 / 60)
        live = eng.live()
        live = json.loads(live) if isinstance(live, (str, bytes)) else live
        assert live["spout_out"]["enabled"] is True and live["spout_out"]["name"] == "Wall" and live["spout_out"]["state"] == "starting"
        assert any(e["cmd"] == "spout_out" for e in live["errors"])
    finally:
        eng.close()
    eng = Engine(tmp_path / "lib", tmp_path / "state")
    try:
        assert eng.spout_out.config() == dict(enabled=True, name="Wall", picture="program")
    finally:
        eng.close()


def test_flags_parse_and_a_bad_name_is_refused(capsys):
    a = app.parse_args([])
    assert a.spout_out is None and a.spout_name is None
    a = app.parse_args(["--spout-out", "on", "--spout-name", " Wall "])
    c = SO.SpoutControl(Settings())
    app.apply_spout_flags(c, a)
    assert c.config() == dict(enabled=True, name="Wall", picture="program")
    with pytest.raises(SystemExit):
        app.parse_args(["--spout-name", ""])


def test_lean_mode_rules_it_out_with_a_reason(capsys):
    from stage.lean.gate import CapabilityGate
    from stage.lean.profile import PRESETS
    for name, off in (("off", False), ("venue11", True), ("lean-generic", True)):
        c = SO.SpoutControl(Settings())
        app.apply_spout_flags(c, app.parse_args(["--spout-out", "on"]), CapabilityGate(PRESETS[name]))
        assert c.wanted is (not off)
        if off:
            assert "Lean Mode" in c.packet()["message"] and c.packet()["state"] == "unavailable"
            with pytest.raises(ValueError, match="Lean Mode"):
                c.command(dict(cmd="spout_out", enabled=True))
            c.command(dict(cmd="spout_out", enabled=False))


def test_fit_keeps_the_shape_and_free_name_steps_aside():
    assert SO.fit((1280, 720), (1280, 720)) == (0, 0, 1280, 720) == SO.fit((1920, 1080), (1280, 720)) == SO.fit((1366, 768), (1280, 720))
    assert SO.fit((1280, 800), (1280, 720)) == (64, 0, 1152, 720)
    assert SO.fit((2560, 720), (1280, 720)) == (0, 180, 1280, 360)
    assert SO.free_name("A", []) == "A" and SO.free_name("A", ["A", "A 2"]) == "A 3"


# ------------------------------------------------------------------ the sender, faked
class FakeSpout:
    """A computer's Spout: senders by name, with switches for what goes wrong."""

    def __init__(self):
        self.senders, self.made, self.ok, self.gldx, self.took, self.others, self.boom = {}, 0, True, True, 0.0, [], None
        self.t = 0.0

    def names(self):
        return list(self.senders) + self.others

    def sender(self):
        world = self
        world.made += 1

        class Sender:
            name = None

            def setAutoShare(self, on):
                self.auto = on

            def setSenderName(self, name):
                self.name = name

            def sendTexture(self, glo, target, w, h, invert, host):
                if world.boom:
                    raise RuntimeError(world.boom)
                assert target == 0x0DE1 and invert is True and self.auto is False
                world.t += world.took
                world.senders[self.name] = (glo, w, h)
                return world.ok

            def isGLDXReady(self):
                return world.gldx

            def releaseSender(self):
                world.senders.pop(self.name, None)
        return Sender()


@pytest.fixture
def rig(monkeypatch):
    from stage.sources import glutil
    monkeypatch.setattr(glutil, "save_state", lambda: (0,) * 6)
    monkeypatch.setattr(glutil, "restore_state", lambda s: None)

    class Rig:
        def __init__(self, load=None, **kw):
            self.w, self.now, self.lines = FakeSpout(), 0.0, []
            self.c = SO.SpoutControl(Settings())
            self.o = SO.SpoutOutput(None, self.c, load=load or (lambda: (self.w.sender, self.w.names)), clock=lambda: self.now,
                                    timer=lambda: self.w.t, log=self.lines.append, background=False)
            made.append(self.o)

        def cmd(self, **kw):
            self.c.command(dict(kw, cmd="spout_out"))

        def frame(self, size=(64, 36), glo=7):
            if self.o.tick():
                self.o.from_texture("program", glo, size)
                return True
            return False
    made = []
    yield Rig
    for o in made:
        o.close()
    assert not SO._own_names


def test_off_makes_nothing_and_on_off_starts_and_releases(rig):
    r = rig(load=lambda: pytest.fail("the library must not be loaded while it is off"))
    assert not r.frame() and not r.o.active and r.lines == []
    r = rig()
    r.cmd(enabled=True)
    assert r.frame() and r.w.senders == {"EntheoLoom Stage": (7, 64, 36)}
    assert r.c.packet()["state"] == "sending" and r.c.packet()["size"] == [64, 36] and r.c.packet()["sent_as"] == "EntheoLoom Stage"
    r.frame((128, 72))
    assert r.w.senders["EntheoLoom Stage"][1:] == (128, 72) and r.c.packet()["size"] == [128, 72] and r.w.made == 1
    r.cmd(enabled=False)
    assert not r.frame() and r.w.senders == {} and r.c.packet()["state"] == "off" and not SO._own_names
    r.cmd(enabled=True)
    assert r.frame() and len(r.w.senders) == 1
    r.o.close()
    assert r.w.senders == {} and not SO._own_names


def test_renaming_moves_the_sender_and_a_taken_name_gets_a_number(rig):
    r = rig()
    r.w.others = ["Wall"]
    r.cmd(enabled=True)
    r.frame()
    r.cmd(name="Wall")
    r.frame()
    assert list(r.w.senders) == ["Wall 2"] and r.c.packet()["sent_as"] == "Wall 2" and r.c.packet()["name"] == "Wall"
    assert SO.is_own_sender("Wall 2") and not SO.is_own_sender("Wall") and not SO.is_own_sender("EntheoLoom Stage")


def test_a_missing_library_is_said_once_and_tried_again_only_on_a_command(rig):
    calls = []

    def load():
        calls.append(1)
        raise SO.Unavailable("the Spout library could not be loaded")
    r = rig(load=load)
    r.cmd(enabled=True)
    for _ in range(50):
        r.now += 1.0
        assert not r.frame()
    assert len(calls) == 1 and len(r.lines) == 1 and not r.o.active
    assert r.c.packet()["state"] == "unavailable" and "library" in r.c.packet()["message"]
    r.cmd(enabled=True)
    r.frame()
    assert len(calls) == 2


def test_the_real_loader_explains_other_systems_and_a_missing_package(monkeypatch):
    with pytest.raises(SO.Unavailable, match="Windows only"):
        SO.load_library("linux")
    monkeypatch.setitem(sys.modules, "SpoutGL", None)
    with pytest.raises(SO.Unavailable, match="pip install SpoutGL"):
        SO.load_library("win32")


def test_a_card_that_cannot_share_is_unavailable_never_a_cpu_copy(rig):
    r = rig()
    r.w.gldx = False
    r.cmd(enabled=True)
    r.frame()
    assert r.c.packet()["state"] == "unavailable" and "graphics card" in r.c.packet()["message"] and r.w.senders == {}


def test_a_driver_error_is_a_status_and_a_later_retry(rig):
    r = rig()
    r.cmd(enabled=True)
    r.frame()
    r.w.boom = "device removed"
    r.frame()
    assert r.c.packet()["state"] == "error" and "device removed" in r.c.packet()["message"]
    assert not r.frame() and r.o.active, "waiting, not dead"
    r.w.boom, r.now = None, SO.RETRY_S + 0.1
    assert r.frame() and r.c.packet()["state"] == "sending"
    r.w.ok = False
    for _ in range(SO.FAIL_N):
        r.frame()
    assert r.c.packet()["state"] == "error"


def test_a_receiver_that_blocks_every_send_makes_it_pause_longer_and_longer(rig):
    r = rig()
    r.cmd(enabled=True)
    r.frame()
    r.w.took, r.w.ok = 0.067, False
    lost, at = 0, r.w.t
    for _ in range(60 * 60):                                       # a minute at 60 frames a second
        r.now += 1 / 60
        lost += bool(r.frame())
    assert lost <= SO.SLOW_N + 6 and r.w.t - at < 0.7, (lost, r.w.t - at)
    assert r.c.packet()["state"] == "error" and "holding" in r.c.packet()["message"]
    r.w.took, r.w.ok = 0.0, True
    r.now += SO.PAUSE_MAX_S
    assert r.frame() and r.c.packet()["state"] == "sending" and r.o._pause == SO.PAUSE_S


def test_a_freeze_repeats_the_last_picture_of_the_same_kind(rig):
    r = rig()
    r.cmd(enabled=True)
    r.frame(glo=11)
    assert r.o.has("program") and not r.o.has("mapped")
    r.w.senders.clear()
    r.o.repeat()
    assert r.w.senders == {"EntheoLoom Stage": (11, 64, 36)}


# ------------------------------------------------------------------ no feedback loop
def test_stages_own_sender_is_neither_listed_nor_received(monkeypatch):
    from stage.sources import registry
    from stage.sources.listing import list_spout
    from stage.sources.spout import SpoutSource

    class Rcv:
        def getSenderList(self):
            return ["EntheoLoom Stage", "Resolume"]

        def getSenderInfo(self, n):
            return type("I", (), dict(width=4, height=4))
    names = lambda: [s["name"] for s in list_spout(Rcv)]          # noqa: E731
    assert names() == ["EntheoLoom Stage", "Resolume"], "another Stage's output is a fair input"
    monkeypatch.setattr(SO, "_own_names", {"EntheoLoom Stage"})
    assert names() == ["Resolume"]
    src = SpoutSource(registry.parse("live:spout:EntheoLoom Stage"), None, receiver_factory=lambda: pytest.fail("must not be received"))
    src.service()
    assert src.state == "failed" and "own Spout output" in src.error and src.frames_ready == 0


# ------------------------------------------------------------------ the loop
class Sending(Counting):
    spout_active = True

    def __init__(self, ev):
        super().__init__(ev)
        self.sends = []

    def send_spout(self, drawn):
        self.sends.append(drawn)


def _run(fakes, monkeypatch, pipe, fb=None, freeze=range(0), frames=8):
    backend = FakeBackend(fakes, closes_after=frames)
    orig = backend.open_window

    def opened(args):
        w = orig(args)
        w.fb = fb or w.fb
        return w

    def make(window, args, rp):
        backend.pipeline = pipe(fakes)
        return backend.pipeline
    backend.open_window, backend.make_pipeline = opened, make
    assert run_loop(fakes, monkeypatch, lambda *a, **k: ScriptedEngine(*a, freeze=freeze, **k), backend) == 0
    return backend


def test_the_loop_sends_each_frame_and_a_held_one_while_frozen(fakes, monkeypatch):
    b = _run(fakes, monkeypatch, Sending, freeze=range(3, 6))
    assert b.pipeline.sends == [True, True, True, False, False, True, True, True]


def test_a_minimised_window_is_still_drawn_and_paced_for_the_receivers(fakes, monkeypatch):
    b = _run(fakes, monkeypatch, Sending, fb=(0, 0), frames=4)
    assert b.pipeline.rendered == 4 and b.pipeline.sends == [True] * 4 and b.window.swaps == 0
    assert b.window.polls == [None] * 4, "it does not idle at the minimised rate"


def test_a_failing_send_never_stops_the_loop(fakes, monkeypatch):
    class Broken(Sending):
        def send_spout(self, drawn):
            raise RuntimeError("no")
    b = _run(fakes, monkeypatch, Broken)
    assert b.window.swaps == 8 and b.pipeline.rendered == 8
