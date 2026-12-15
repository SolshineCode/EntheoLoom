"""stage.obs: the session log (who did what, what they could see, where it is in the recording). No GL, no sound."""
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from stage import engine as se  # noqa: E402
from stage import obs  # noqa: E402
from stage.clock import Clock  # noqa: E402

FEATURES = ["level", "low", "mid", "high", "flux", "silence", "stale", "kick", "snare", "hat", "onset",
            "kick_n", "snare_n", "hat_n", "onset_n"] + [f"band{i}" for i in range(8)]
CLIP = {"id": "clip-a", "name": "Clip A", "beats": 4, "frames": 48, "fps": 24}


class Analyzer:
    def __init__(self):
        self.f = {k: 0.0 for k in FEATURES}

    def features(self):
        return dict(self.f)


class T:
    """A clock the test moves."""

    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


def lines(log):
    """Everything the session wrote, parsed, in order (all parts)."""
    log.flush()
    out = []
    for p in sorted(Path(log.folder).glob("session_*.jsonl")):
        for ln in p.read_text("utf-8").splitlines():
            out.append(json.loads(ln))
    return out


def kinds(rows, kind):
    return [r for r in rows if r["kind"] == kind]


@pytest.fixture
def log(tmp_path):
    lg = obs.SessionLog(tmp_path / "sessions", clock=T(), thread=False)
    yield lg
    lg.close()


# ------------------------------------------------------------------ the file

def test_one_jsonl_file_per_session_with_schema_times_and_musical_position(tmp_path):
    clock = T(50.0)
    lg = obs.SessionLog(tmp_path / "sessions", clock=clock, wall=lambda: 1797000000.5, thread=False)
    lg.pos = (128.0, 9.5, 4.0)                       # bpm, absolute beat, beats per bar
    clock.t = 52.25
    lg.emit("note", obs.actor("panel"), text="hello")
    rows = lines(lg)
    lg.close()
    files = list((tmp_path / "sessions").glob("session_*.jsonl"))
    assert len(files) == 1
    head, ev = rows[0], rows[1]
    assert head["kind"] == "session" and head["v"] == obs.SCHEMA == 1 and head["part"] == 1 and head["session"]
    assert ev["v"] == 1 and ev["seq"] == head["seq"] + 1
    assert ev["t"] == pytest.approx(2.25) and ev["wall"] == pytest.approx(1797000000.5)
    assert (ev["bpm"], ev["bar"], ev["beat"], ev["abeat"]) == (128.0, 2, 1.5, 9.5)
    assert ev["actor"] == {"kind": "human", "via": "panel"} and ev["text"] == "hello"
    assert lines(lg)[-1]["kind"] == "session_end"
    assert (tmp_path / "sessions" / ".gitignore").read_text() .strip() == "*"


def test_actor_never_guesses():
    assert obs.actor(None) == {"kind": "unknown"}
    assert obs.actor(None, dict(via="http")) == {"kind": "unknown", "via": "http"}
    assert obs.actor("something new") == {"kind": "unknown", "via": "something new"}
    for via in ("panel", "keyboard", "midi", "osc"):
        assert obs.actor(via) == {"kind": "human", "via": via}
    assert obs.actor("assistant", dict(request=3)) == {"kind": "assistant", "request": 3}
    a = obs.actor("agent", dict(server="entheoloom-stage", client=dict(name="claude-code", version="2.1"), tool="stage_cue"))
    assert a["kind"] == "mcp" and a["client"]["name"] == "claude-code" and a["tool"] == "stage_cue"
    assert obs.actor("agent") == {"kind": "mcp", "client": None}            # an agent that did not say who it is
    assert obs.actor("showpilot") == {"kind": "showpilot"} and obs.actor("copilot") == {"kind": "copilot"}
    assert obs.actor("autopilot") == {"kind": "autopilot"}


def test_secrets_long_text_and_file_paths_never_reach_the_file(log):
    log.emit("note", None, token="abc123SECRET", headers={"X-Token": "abc123SECRET", "Cookie": "abc123SECRET"},
             k="abc123SECRET", api_key="abc123SECRET", text="x" * 5000, file=r"C:\Users\somebody\Videos\take.mp4",
             other="/home/somebody/clips/loop.mov", path="layer/0/opacity", bad=float("nan"), raw=b"\x00\x01")
    text = "".join(p.read_text("utf-8") for p in Path(log.folder).glob("*.jsonl")) if log.flush() or True else ""
    assert "abc123SECRET" not in text and "somebody" not in text
    ev = kinds(lines(log), "note")[0]
    assert len(ev["text"]) <= obs.TEXT_MAX + 3 and ev["file"] == "take.mp4" and ev["other"] == "loop.mov"
    assert ev["path"] == "layer/0/opacity" and ev["bad"] is None and "raw" in ev and "\\x00" not in json.dumps(ev)


def test_a_full_queue_drops_and_counts_and_never_blocks(tmp_path):
    lg = obs.SessionLog(tmp_path / "s", queue_max=10, thread=False, clock=T())
    writes, real = [], lg._write_text
    lg._write_text = lambda text: (writes.append(text), real(text))[1]  # (no stopwatch: a busy machine made that one flaky)
    took = [lg.emit("note", None, i=i) for i in range(1000)]
    assert all(took[:5]) and not any(took[10:])                         # a full queue says no at once: it never waits for room
    assert writes == []                                                 # and emit never touches the disk
    st = lg.status()
    assert st["dropped"] >= 990
    rows = lines(lg)
    assert len(kinds(rows, "note")) <= 10
    assert max(r.get("dropped", 0) for r in rows) == st["dropped"]      # a line says how many were lost before it
    lg.emit("note", None, i=-1)
    assert lines(lg)[-1]["i"] == -1
    lg.close()


def test_emit_from_many_threads_keeps_every_line_whole(tmp_path):
    lg = obs.SessionLog(tmp_path / "s", queue_max=100000)
    def work(n):
        for i in range(500):
            lg.emit("note", obs.actor("panel"), n=n, i=i)
    ths = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    rows = kinds(lines(lg), "note")
    lg.close()
    assert len(rows) == 4000 and [r["seq"] for r in rows] == sorted(r["seq"] for r in rows)


def test_rotation_at_the_file_cap_and_the_folder_cap_deletes_the_oldest(tmp_path):
    folder = tmp_path / "s"
    folder.mkdir()
    old = folder / "session_20200101_000000_1.jsonl"
    old.write_text("x" * 5000)
    os.utime(old, (time.time() - 7200, time.time() - 7200))
    lg = obs.SessionLog(folder, file_max=2000, total_max=9000, thread=False, clock=T())
    for i in range(60):
        lg.emit("note", None, pad="y" * 100, i=i)
        lg.flush()
    parts = sorted(folder.glob(f"session_*{lg.session}*.jsonl"))
    assert len(parts) >= 2 and all(p.stat().st_size <= 2000 + 400 for p in parts)
    assert not old.exists()                                           # the oldest session went first
    assert sum(p.stat().st_size for p in folder.glob("*.jsonl")) <= 9000 + 2400
    heads = [json.loads(p.read_text("utf-8").splitlines()[0]) for p in parts]
    assert all(h["kind"] == "session" and h["session"] == lg.session for h in heads)
    assert parts[-1].name == lg.status()["file"]
    lg.close()


def test_a_disk_that_fails_never_raises_and_logging_comes_back(tmp_path, monkeypatch):
    lg = obs.SessionLog(tmp_path / "s", thread=False, clock=T())
    lg.emit("note", None, i=1)
    lg.flush()
    real = lg._write_text

    def full(text):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(lg, "_write_text", full)
    for i in range(5):
        lg.emit("note", None, i=i)
        lg.flush()                                                    # must not raise
    st = lg.status()
    assert "space" in st["error"].lower() and st["dropped"] >= 5
    monkeypatch.setattr(lg, "_write_text", real)
    lg._retry_at = 0.0
    lg.emit("note", None, i=99)
    assert lines(lg)[-1]["i"] == 99 and lg.status()["error"] is None
    lg.close()


def test_a_folder_that_cannot_be_made_never_raises(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    lg = obs.SessionLog(blocker / "sessions", thread=False, clock=T())
    lg.emit("note", None, i=1)
    lg.flush()
    assert lg.status()["error"] and lg.status()["on"] is True
    lg.close()


def test_off_writes_nothing_and_says_who_switched_it(log):
    log.emit("note", None, i=1)
    log.set_enabled(False, obs.actor("panel"))
    log.emit("note", None, i=2)
    assert log.status()["on"] is False
    log.set_enabled(True, obs.actor("panel"))
    log.emit("note", None, i=3)
    rows = lines(log)
    assert [r["i"] for r in kinds(rows, "note")] == [1, 3]
    sw = kinds(rows, "logging")
    assert [(r["on"], r["actor"]["via"]) for r in sw] == [(False, "panel"), (True, "panel")]


def test_starting_off_makes_no_file(tmp_path):
    lg = obs.SessionLog(tmp_path / "s", enabled=False, thread=False, clock=T())
    lg.emit("note", None, i=1)
    lg.flush()
    lg.close()
    assert not list((tmp_path / "s").glob("*.jsonl")) and lg.status()["on"] is False


def test_fader_drags_are_merged_but_order_with_other_commands_is_kept(tmp_path):
    clock = T()
    lg = obs.SessionLog(tmp_path / "s", clock=clock, thread=False)
    who = obs.actor("panel")
    for i in range(30):                                               # 30 values in 60 ms on one fader
        clock.t += 0.002
        lg.emit("cmd", who, id=i, ok=True, cmd=dict(cmd="set", path="layer/0/opacity", value=i / 30))
    lg.emit("cmd", who, id=99, ok=True, cmd=dict(cmd="go"))
    clock.t += 1.0
    lg.emit("cmd", who, id=100, ok=True, cmd=dict(cmd="set", path="layer/0/opacity", value=0.1))
    rows = kinds(lines(lg), "cmd")
    lg.close()
    assert [r["cmd"]["cmd"] for r in rows] == ["set", "go", "set"]
    assert rows[0]["cmd"]["value"] == pytest.approx(29 / 30) and rows[0]["n"] == 30 and rows[0]["id"] == 29
    assert rows[0]["t0"] < rows[0]["t"] and "n" not in rows[2]


def test_a_failed_set_or_another_actor_is_never_merged_away(tmp_path):
    clock = T()
    lg = obs.SessionLog(tmp_path / "s", clock=clock, thread=False)
    c = dict(cmd="set", path="layer/0/opacity", value=0.5)
    lg.emit("cmd", obs.actor("panel"), id=1, ok=True, cmd=c)
    lg.emit("cmd", obs.actor("midi"), id=2, ok=True, cmd=c)
    lg.emit("cmd", obs.actor("midi"), id=3, ok=False, error="no such control", cmd=c)
    rows = kinds(lines(lg), "cmd")
    lg.close()
    assert [(r["actor"]["via"], r["ok"]) for r in rows] == [("panel", True), ("midi", True), ("midi", False)]


# ------------------------------------------------------------------ what the decision maker could see

def live_packet(**kw):
    d = dict(revision=7,
             clock=dict(bpm=120.0, beat=17.0),
             audio=dict(level=0.4321, low=0.5, mid=0.2, high=0.1, kick=1.0, snare=0.0, hat=0.0, silence=0.0, stale=0.0,
                        bands=[0.1] * 8, spectrum=[0.5] * 64, voice=0.2, voice_on=True,
                        input=dict(name="Microphone (Somebody's Headset)", kind="input", ok=True, error=None)),
             transport=dict(playing={"0": dict(cell=[0, 2], position=0.25, name="Neon City"), "2": dict(cell=None, position=0.1, name="Direct")},
                            cued={"1": [0, 3]}, pending=dict(layers=[1], in_beats=2.0), cued_stops=[], live_column=[0, 2]),
             values={"comp/master": 1.0, "comp/crossfade": 0.5, "comp/fx/0/mix": 0.3, "layer/0/opacity": 0.8, "layer/1/opacity": 1.0,
                     "layer/2/opacity": 0.25, "layer/0/fx/0/amount": 0.7},
             adjust=dict(pending=2), selected=dict(layer=0, cell=[0, 0, 2]), fps=59.9,
             safety=dict(blackout=False, blackout_restore=None, frozen=False),
             rec=dict(active=True, starting=False, file="stage_x.mp4"),
             autopilot=dict(on=False), showpilot=dict(on=True, style="flow", energy=0.61, phase="build", paused_by_operator=False, reason="scene 3"),
             copilot=dict(on=True, proposal=dict(id=4, label="Column 4", why="lifts the energy")),
             lyrics=dict(on=True, lines=["these are the secret lyric words"]),
             room=dict(on=True, crowd=0.3), errors=[dict(id=1, cmd="x", error="y")], show=dict(name="friday", dirty=True),
             midi=dict(last="cc 1"), settings=dict(senses=dict(lyrics=True)))
    d.update(kw)
    return d


def test_compact_state_has_what_plays_key_values_sound_and_fps_and_nothing_private():
    s = obs.compact_state(live_packet())
    assert s["layers"] == [dict(l=0, clip="Neon City", cell=[0, 2], op=0.8),
                           dict(l=1, cued=[0, 3], op=1.0),
                           dict(l=2, clip="Direct", op=0.25)]
    assert s["vals"] == {"master": 1.0, "crossfade": 0.5}
    assert s["audio"]["level"] == 0.43 and len(s["audio"]["bands"]) == 8 and s["audio"]["kick"] == 1.0
    assert s["fps"] == 59.9 and s["rev"] == 7 and s["show"] == "friday"
    assert s["pilot"] == dict(full=dict(on=True, style="flow", energy=0.61, phase="build", paused=False),
                              co=dict(on=True, idea=4), auto=False)
    assert s["safety"] == dict(blackout=False, frozen=False) and s["rec"] is True and s["next"] == 2 and s["sel"] == dict(layer=0, cell=[0, 0, 2])
    text = json.dumps(s)
    for private in ("lyric", "secret", "Headset", "spectrum", "room", "crowd"):
        assert private not in text
    assert len(text) < 900


def test_compact_state_survives_a_broken_packet():
    assert isinstance(obs.compact_state({}), dict)
    assert isinstance(obs.compact_state(dict(transport="x", values=[1], audio=None, showpilot=3)), dict)
    assert obs.compact_state(None) == {}


def test_snapshots_are_periodic_and_on_change(tmp_path):
    clock = T()
    packet = live_packet()
    lg = obs.SessionLog(tmp_path / "s", clock=clock, thread=False, state_fn=lambda: packet)
    lg.tick()
    assert len(kinds(lines(lg), "state")) == 1                         # the first look
    for _ in range(40):                                                # nothing changes for 4 s: no new line
        clock.t += 0.1
        lg.tick()
    assert len(kinds(lines(lg), "state")) == 1
    clock.t += obs.STATE_IDLE_EVERY
    lg.tick()
    assert len(kinds(lines(lg), "state")) == 2                         # ... but a line now and then even so
    packet = live_packet(fps=31.0)                                     # the frame rate alone is not a change
    clock.t += 1.1
    lg.tick()
    assert len(kinds(lines(lg), "state")) == 2
    packet = live_packet(transport=dict(playing={}, cued={}))
    clock.t += 1.1
    lg.tick()
    rows = kinds(lines(lg), "state")
    assert len(rows) == 3 and all("clip" not in l for l in rows[-1]["state"]["layers"])
    lg.close()


def test_a_command_brings_a_snapshot_soon_after(tmp_path):
    clock = T()
    n = [0]

    def state():
        return live_packet(adjust=dict(pending=n[0]))
    lg = obs.SessionLog(tmp_path / "s", clock=clock, thread=False, state_fn=state)
    lg.tick()
    clock.t += 0.3
    n[0] = 5
    lg.emit("cmd", obs.actor("panel"), id=1, ok=True, cmd=dict(cmd="go"))
    lg.tick()
    clock.t += obs.STATE_AFTER_CMD + 0.01
    lg.tick()
    rows = lines(lg)
    lg.close()
    order = [r["kind"] for r in rows if r["kind"] in ("state", "cmd")]
    assert order == ["state", "cmd", "state"] and kinds(rows, "state")[-1]["state"]["next"] == 5


def test_the_grid_is_logged_when_the_structure_changes(tmp_path):
    clock = T()
    rev = [3]
    struct = dict(comp=dict(layers=[dict(name="Back"), dict(name="Front", fx_layer=True)],
                            decks=[dict(columns=8, slots={"0:2": dict(name="Neon City", clip=dict(id="c1", name="neon-city", beats=4.0)),
                                                          "1:0": dict(name="Gen", clip=dict(id="gen:plasma", name="Plasma"))})]))
    lg = obs.SessionLog(tmp_path / "s", clock=clock, thread=False, state_fn=lambda: live_packet(revision=rev[0]),
                        grid_fn=lambda: (rev[0], json.dumps(struct)))
    lg.tick()
    clock.t += 2
    lg.tick()
    assert len(kinds(lines(lg), "grid")) == 1
    rev[0] = 4
    clock.t += 2
    lg.tick()
    rows = kinds(lines(lg), "grid")
    lg.close()
    assert len(rows) == 2 and rows[0]["rev"] == 3
    assert rows[0]["decks"] == [dict(columns=8, cells={"0:2": dict(id="c1", name="Neon City"), "1:0": dict(id="gen:plasma", name="Gen")})]
    assert rows[0]["layers"] == [dict(name="Back"), dict(name="Front", fx=True)]


def thumb_log(tmp_path, cams, frame):
    """A log whose picture source is `frame` = [bytes, the log time it was captured at]; `shots` counts the asks."""
    clock = T()
    shots = [0]

    def thumb():
        shots[0] += 1
        return (frame[0], (clock.t - 100.0) - frame[1]) if frame[0] else None    # (the picture, how old it is)
    lg = obs.SessionLog(tmp_path / "s", clock=clock, thread=False, thumb_fn=thumb, camera_fn=lambda: cams[0])
    return lg, clock, shots


def turns(lg, clock, seconds, dt=0.05):
    for _ in range(int(round(seconds / dt))):
        clock.t += dt
        lg.tick()


def test_thumbnails_are_off_by_default_and_low_rate(tmp_path):
    cams, frame = [False], [b"\xff\xd8first", 0.0]
    lg, clock, shots = thumb_log(tmp_path, cams, frame)
    turns(lg, clock, 30.0, 1.0)
    assert shots[0] == 0 and lg.status()["thumbs"] is False            # off unless asked for
    lg.set_thumbs(True, obs.actor("panel"))
    for k in range(int(obs.THUMB_EVERY * 3 / 0.5)):
        clock.t += 0.5
        frame[0], frame[1] = b"\xff\xd8fresh%d" % k, clock.t - 100.0   # the renderer keeps making new pictures
        lg.tick()
    rows = [r for r in kinds(lines(lg), "thumb") if r.get("file")]
    assert 2 <= len(rows) <= 3
    f = Path(lg.folder) / rows[0]["file"]
    assert f.read_bytes().startswith(b"\xff\xd8fresh") and f.parent.name.endswith(".thumbs") and rows[0]["age_s"] < 1.0
    lg.close()


def test_a_thumbnail_is_never_an_old_picture(tmp_path):
    """The monitor hands out the last picture it made, which can be seconds old (made when a camera, since closed, was
    still on the output). Only a picture captured after the log asked for one is kept."""
    cams, frame = [False], [b"\xff\xd8STALE-with-a-face", 0.0]
    lg, clock, shots = thumb_log(tmp_path, cams, frame)
    lg.set_thumbs(True, obs.actor("panel"))
    turns(lg, clock, obs.THUMB_EVERY * 2.5)                            # the same old picture every time it asks
    assert shots[0] >= 2 and not [r for r in kinds(lines(lg), "thumb") if r.get("file")]
    assert not list(Path(lg.folder).glob("*.thumbs/*.jpg"))
    turns(lg, clock, obs.THUMB_EVERY)                                  # ... until the renderer makes a new one after an ask
    for _ in range(int(obs.THUMB_EVERY * 2 / 0.05)):
        clock.t += 0.05
        frame[0], frame[1] = b"\xff\xd8NEW", clock.t - 100.0
        lg.tick()
    files = list(Path(lg.folder).glob("*.thumbs/*.jpg"))
    assert files and all(f.read_bytes() == b"\xff\xd8NEW" for f in files)
    lg.close()


def test_no_thumbnail_while_a_camera_is_open_or_was_open_since_the_ask(tmp_path):
    cams, frame = [True], [b"\xff\xd8x", 0.0]
    lg, clock, shots = thumb_log(tmp_path, cams, frame)
    lg.set_thumbs(True, obs.actor("panel"))
    for _ in range(int(obs.THUMB_EVERY * 3 / 0.05)):
        clock.t += 0.05
        frame[1] = clock.t - 100.0
        lg.tick()
    assert shots[0] == 0                                               # a camera is open: the picture is not even asked for
    skipped = [r for r in kinds(lines(lg), "thumb") if r.get("skipped")]
    assert len(skipped) == 1 and "camera" in skipped[0]["skipped"]
    # the camera closes; the log asks; the camera opens for a moment before the fresh picture arrives: not kept
    cams[0] = False
    frame[1] = -1000.0
    n = shots[0]
    while shots[0] == n:
        clock.t += 0.05
        lg.tick()
    cams[0] = True
    clock.t += 0.05
    lg.tick()
    cams[0] = False
    clock.t += 0.05
    frame[1] = clock.t - 100.0                                         # fresh, but a camera was open since the ask
    lg.tick()
    turns(lg, clock, 1.0)
    assert not list(Path(lg.folder).glob("*.thumbs/*.jpg"))
    lg.close()


# ------------------------------------------------------------------ recording: an event's place in the video

def test_events_carry_their_time_in_the_recording(tmp_path):
    clock = T(10.0)
    lg = obs.SessionLog(tmp_path / "s", clock=clock, thread=False)
    lg.emit("cmd", obs.actor("panel"), id=1, ok=True, cmd=dict(cmd="rec", op="toggle"))      # REC pressed
    clock.t = 11.5                                                     # the encoder is open 1.5 s later
    lg.rec_started("stage_20261214_200000.mp4", ago=0.25, fps=30)      # video time 0 was 0.25 s ago
    clock.t = 14.0
    lg.emit("cmd", obs.actor("midi"), id=2, ok=True, cmd=dict(cmd="go"))
    clock.t = 20.0
    lg.rec_stopped("stage_20261214_200000.mp4", seconds=8.7)
    clock.t = 21.0
    lg.emit("cmd", obs.actor("midi"), id=3, ok=True, cmd=dict(cmd="go"))
    rows = lines(lg)
    lg.close()
    start = [r for r in kinds(rows, "rec") if r["what"] == "start"][0]
    assert start["file"] == "stage_20261214_200000.mp4" and start["t0"] == pytest.approx(1.25) and start["fps"] == 30
    cmds = kinds(rows, "cmd")
    assert "vt" not in cmds[0]                                         # pressed before the video began
    assert cmds[1]["vt"] == pytest.approx(2.75) and cmds[1]["t"] - start["t0"] == pytest.approx(cmds[1]["vt"])
    assert "vt" not in cmds[2]
    stop = [r for r in kinds(rows, "rec") if r["what"] == "stop"][0]
    assert stop["seconds"] == 8.7 and stop["vt"] == pytest.approx(8.75)


@pytest.fixture
def env(tmp_path):
    now = T(1000.0)
    an = Analyzer()
    root = tmp_path / "lib"
    root.mkdir()
    eng = se.Engine(root, tmp_path / "state", analyzer=an, clock=Clock(bpm=120.0, now=now), now=now)
    eng.now, eng.an = now, an
    eng.log = obs.SessionLog(tmp_path / "state" / "sessions", clock=now, thread=False)
    eng.attach_obs(eng.log)
    yield eng
    eng.close()


def run(eng, seconds, dt=1 / 30):
    for _ in range(max(1, int(round(seconds / dt)))):
        eng.now.t += dt
        eng.an.f["level"] = 0.6
        eng.an.f["kick_n"] = float(math.floor(eng.clock.state().beat))
        eng.frame(dt)


def fill(eng, cols=4, layers=2):
    for l in range(layers):
        for c in range(cols):
            eng.submit(dict(cmd="slot_set", deck=0, layer=l, column=c,
                            clip=dict(id=f"c{l}{c}", name=f"C {l} {c}", beats=4, frames=48, fps=24)), source="panel")
    run(eng, 0.1)


def cmds(eng, name=None):
    rows = kinds(lines(eng.log), "cmd")
    return [r for r in rows if name is None or r["cmd"].get("cmd") == name]


def test_every_command_is_logged_with_its_actor_result_and_position(env):
    run(env, 1.0)                                                       # 2 beats in at 120 bpm
    ids = [env.submit(dict(cmd="bpm", value=100), source="panel"),
           env.submit(dict(cmd="tap"), source="keyboard"),
           env.submit(dict(cmd="set", path="layer/0/opacity", value=0.5), source="osc"),
           env.submit(dict(cmd="freeze", op="on")),
           env.submit(dict(cmd="set", path="layer/9/opacity", value=0.5), source="panel"),
           env.submit(dict(cmd="cue_column", deck=0, column=1), source="agent",
                      who=dict(server="entheoloom-stage", client=dict(name="claude-code", version="2.1"), tool="stage_cue")),
           env.submit(dict(cmd="set", path="layer/1/opacity", value=0.2), source="assistant", who=dict(request=7))]
    run(env, 0.1)
    rows = cmds(env)
    assert [r["id"] for r in rows] == ids
    assert [r["actor"]["kind"] for r in rows] == ["human", "human", "human", "unknown", "human", "mcp", "assistant"]
    assert [r["actor"].get("via") for r in rows[:3]] == ["panel", "keyboard", "osc"]
    assert [r["ok"] for r in rows] == [True, True, True, True, False, True, True]
    assert "error" in rows[4] and rows[4]["error"] and "error" not in rows[0]
    assert rows[5]["actor"]["client"] == dict(name="claude-code", version="2.1") and rows[5]["actor"]["tool"] == "stage_cue"
    assert rows[6]["actor"]["request"] == 7
    assert rows[0]["cmd"] == dict(cmd="bpm", value=100) and rows[0]["bpm"] == 120.0 and rows[0]["abeat"] > 1.9
    assert rows[0]["wait_ms"] >= 0


def test_the_engine_still_treats_the_new_human_sources_as_the_operator(env):
    before = env.live()["operator_commands"]
    for src in ("panel", "keyboard", "osc", None):
        env.submit(dict(cmd="tap"), source=src)
    env.submit(dict(cmd="tap"), source="assistant")
    run(env, 0.1)
    assert env.live()["operator_commands"] == before + 4
    assert env.flash_limit_state()["by"] == "assistant"


def test_without_a_log_nothing_changes_and_the_packet_says_so(tmp_path):
    now = T()
    eng = se.Engine(tmp_path / "lib", tmp_path / "state", analyzer=Analyzer(), clock=Clock(now=now), now=now)
    try:
        eng.submit(dict(cmd="tap"), source="panel", who=dict(x=1))
        eng.frame(1 / 60)
        assert eng.live()["obs"] is None and eng.obs_status() == dict(available=False, on=False)
        assert not eng._who
    finally:
        eng.close()


def test_the_live_packet_shows_the_human_that_logging_is_on(env):
    run(env, 0.1)
    assert env.live()["obs"] == dict(on=True, dropped=0)
    env.set_session_log(False, obs.actor("panel"))
    run(env, 0.1)
    assert env.live()["obs"]["on"] is False and env.obs_status()["on"] is False
    assert env.settings.get("session_log") is False                     # remembered for the next start
    env.set_session_log(True, obs.actor("panel"))
    assert env.settings.get("session_log") is True


def test_no_command_can_switch_the_log_off(env):
    for c in (dict(cmd="settings", session_log=False), dict(cmd="session_log", on=False), dict(cmd="obs", on=False)):
        env.submit(c, source="agent")
    run(env, 0.1)
    assert env.live()["obs"]["on"] is True and env.settings.get("session_log") is not False
    assert all(r["ok"] is False for r in cmds(env)[-3:])
    from stage import assistant as sa
    for name in ("session_log", "obs", "settings"):
        with pytest.raises(sa._Bad):
            sa.check_command(dict(cmd=name, on=False, session_log=False))


def test_a_dropped_command_and_a_midi_move_are_logged(env, monkeypatch):
    env._midi_emit(dict(cmd="set", path="layer/0/opacity", value=0.3))
    monkeypatch.setattr(se, "MAX_QUEUE", 0)
    cid = env.submit(dict(cmd="go"), source="panel")
    run(env, 0.1)
    rows = cmds(env)
    assert rows[0]["actor"] == dict(kind="human", via="midi") and rows[0]["ok"] is True
    assert rows[1]["id"] == cid and rows[1]["ok"] is False and "queue full" in rows[1]["error"]


def test_engine_errors_that_belong_to_no_command_are_logged_once(env):
    for _ in range(3):
        env._err(0, "audio", "the sound card went away")
    rows = kinds(lines(env.log), "error")
    assert len(rows) == 1 and rows[0]["error"] == "the sound card went away" and rows[0]["actor"] == dict(kind="system")


def test_snapshots_and_the_grid_come_from_the_real_engine(env):
    fill(env)
    env.submit(dict(cmd="launch_cell", deck=0, layer=0, column=2, unit="now"), source="panel")
    run(env, 0.3)
    env.log.tick()
    rows = lines(env.log)
    st = kinds(rows, "state")[-1]["state"]
    assert st["layers"][0]["clip"] == "C 0 2" and st["layers"][0]["cell"] == [0, 2] and "master" in st["vals"]
    assert st["audio"]["level"] == 0.6 and st["fps"] > 0
    g = kinds(rows, "grid")[-1]
    assert g["decks"][0]["cells"]["0:2"] == dict(id="c02", name="C 0 2") and len(g["layers"]) == 4


def test_full_show_commands_and_decisions_are_logged_with_reason_and_energy(env):
    fill(env)
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=4), source="panel")
    run(env, 20.0)
    rows = lines(env.log)
    mine = [r for r in kinds(rows, "cmd") if r["actor"]["kind"] == "showpilot"]
    assert any(r["cmd"]["cmd"] == "go" for r in mine) and all(r["ok"] for r in mine)
    dec = kinds(rows, "showpilot")
    scenes = [d for d in dec if d["reason"].startswith("scene")]
    assert len(scenes) >= 2 and all(d["actor"] == dict(kind="showpilot") for d in dec)
    assert all(0.0 <= d["energy"] <= 1.0 and d["phase"] and d["style"] == "flow" for d in scenes)
    assert [d["scenes"] for d in scenes] == sorted(d["scenes"] for d in scenes)
    assert [r["actor"] for r in cmds(env, "showpilot")] == [dict(kind="human", via="panel")]


def test_copilot_ideas_offered_taken_skipped_and_let_go(env):
    fill(env)
    env.submit(dict(cmd="copilot", on=True, every_bars=4, source="pilot", expire_bars=2), source="panel")
    run(env, 2.5)
    offered = [r for r in kinds(lines(env.log), "copilot") if r["what"] == "offered"]
    assert len(offered) == 1 and offered[0]["why"] and offered[0]["label"] and offered[0]["made_by"] == "pilot"
    assert offered[0]["actor"] == dict(kind="copilot") and offered[0]["cells"] and 0.0 <= offered[0]["energy"] <= 1.0
    cue = [r for r in kinds(lines(env.log), "cmd") if r["actor"]["kind"] == "copilot"]
    assert cue and all(r["cmd"]["cmd"].startswith("cue") for r in cue)
    env.submit(dict(cmd="go", unit="now"), source="midi")
    run(env, 0.2)
    taken = [r for r in kinds(lines(env.log), "copilot") if r["what"] == "taken"]
    assert len(taken) == 1 and taken[0]["idea"] == offered[0]["idea"] and taken[0]["by"] == dict(kind="human", via="midi")
    run(env, 8.0)                                                      # the next idea comes and nobody takes it: it expires
    whats = [r["what"] for r in kinds(lines(env.log), "copilot")]
    assert whats.count("offered") >= 2 and "let_go" in whats
    for _ in range(400):                                               # until the next idea is in the PREVIEW
        if (env.live()["copilot"]["proposal"] or {}).get("state") == "cued":
            break
        run(env, 0.25)
    env.submit(dict(cmd="copilot_skip"), source="panel")
    run(env, 0.2)
    last = [r for r in kinds(lines(env.log), "copilot") if r["what"] == "skipped"]
    assert last and last[-1]["by"] == dict(kind="human", via="panel")


def test_the_clip_autopilot_logs_the_launch_it_schedules_and_its_rule(env):
    fill(env, cols=3, layers=1)
    env.submit(dict(cmd="layer_set", layer=0, autopilot=dict(action="next", after=1, unit="bars")), source="panel")
    env.submit(dict(cmd="autopilot", on=True), source="panel")
    env.submit(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), source="panel")
    run(env, 6.0)
    rows = kinds(lines(env.log), "autopilot")
    assert len(rows) >= 2 and rows[0]["actor"] == dict(kind="autopilot")
    assert rows[0]["layer"] == 0 and rows[0]["from"] == 0 and rows[0]["to"] == 1
    assert rows[0]["rule"] == dict(action="next", after=1, unit="bars") and rows[0]["at_beat"] > 0


def test_recording_start_and_stop_are_logged_with_the_file_and_the_video_clock(env):
    rec = dict(file=None)
    env.recorder_timing = lambda: dict(file=rec["file"], ago=0.5, fps=30, source="output") if rec["file"] else None
    run(env, 1.0)
    rec["file"] = "stage_20261214_210000.mp4"
    run(env, 2.0)
    env.submit(dict(cmd="tap"), source="panel")
    run(env, 0.1)
    rec["file"] = None
    run(env, 0.5)
    rows = lines(env.log)
    start, stop = [r for r in kinds(rows, "rec") if r["what"] == "start"], [r for r in kinds(rows, "rec") if r["what"] == "stop"]
    assert len(start) == 1 and len(stop) == 1 and start[0]["file"] == stop[0]["file"] == "stage_20261214_210000.mp4"
    assert start[0]["t0"] == pytest.approx(start[0]["t"] - 0.5, abs=1e-6) and start[0]["fps"] == 30
    tap = cmds(env, "tap")[0]
    assert tap["vt"] == pytest.approx(tap["t"] - start[0]["t0"], abs=1e-3) and 2.4 < tap["vt"] < 2.8
    assert stop[0]["seconds"] == pytest.approx(stop[0]["vt"], abs=0.05)


def test_closing_the_engine_ends_the_session_file(tmp_path):
    now = T()
    eng = se.Engine(tmp_path / "lib", tmp_path / "state", analyzer=Analyzer(), clock=Clock(now=now), now=now)
    lg = obs.SessionLog(tmp_path / "state" / "sessions", clock=now, thread=False)
    eng.attach_obs(lg)
    eng.submit(dict(cmd="tap"), source="panel")
    eng.frame(1 / 60)
    eng.close()
    rows = lines(lg)
    assert rows[0]["kind"] == "session" and rows[-1]["kind"] == "session_end" and kinds(rows, "cmd")


def test_logging_costs_the_frame_almost_nothing(env):
    """Not a benchmark (tools/showlog.py bench is): only that a frame with 64 logged commands stays cheap."""
    env.log.flush()
    writes = []
    real = env.log._write_text
    env.log._write_text = lambda text: (writes.append(len(text)), real(text))[1]
    for _ in range(3):
        for i in range(64):
            env.submit(dict(cmd="set", path="layer/0/opacity", value=i / 64), source="panel")
        env.frame(1 / 60)
    assert writes == [] and len(env.log._q) >= 3 * 64                   # the frame only queues: no disk, no JSON text (no stopwatch here:
    env.log.flush()                                                     # a wall-clock limit failed now and then on a busy machine)
    assert writes


# ================================================================== the server: who is asking, and the human's switch

import urllib.error  # noqa: E402
import urllib.request  # noqa: E402

from stage import library as sl  # noqa: E402
from stage import server as ss  # noqa: E402

TOKEN = "obs-test-token"
PANEL = {"X-Stage-Client": "panel"}
AGENT = {"X-Agent": "mcp", "X-Agent-Info": json.dumps(dict(server="entheoloom-stage", version="1", tool="stage_set", stage="main",
                                                            client=dict(name="claude-code", version="2.1.0")))}


@pytest.fixture
def srv(tmp_path):
    now = T(1000.0)
    root = tmp_path / "lib"
    root.mkdir()
    lib = sl.Library(root)
    eng = se.Engine(root, tmp_path / "state", analyzer=Analyzer(), clock=Clock(bpm=120.0, now=now), now=now, library=lib)
    eng.now, eng.an = now, eng.analyzer
    eng.opened = []
    eng.log = obs.SessionLog(tmp_path / "state" / "sessions", clock=now, thread=False)
    eng.attach_obs(eng.log)
    (tmp_path / "panel").mkdir()
    server = ss.StageServer(eng, lib, tmp_path / "panel", port=0, token=TOKEN)
    server.start()
    eng.base = f"http://127.0.0.1:{server.port}"
    yield eng
    server.stop()
    eng.close()
    lib.close()


def call(eng, path, body=None, headers=None, token=TOKEN, method=None):
    h = {"X-Token": token} if token else {}
    h.update(headers or {})
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    rq = urllib.request.Request(eng.base + path, data=data, headers=h, method=method or ("GET" if body is None else "POST"))
    try:
        with urllib.request.urlopen(rq, timeout=10) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def test_http_commands_are_labelled_by_what_the_sender_says_and_unknown_otherwise(srv):
    go = [dict(cmd="tap")]
    assert call(srv, "/api/cmd", go, PANEL)[0] == 200
    assert call(srv, "/api/cmd", go)[0] == 200
    assert call(srv, "/api/cmd", go, AGENT)[0] == 200
    assert call(srv, "/api/cmd", go, {"X-Agent": "mcp"})[0] == 200
    assert call(srv, "/api/cmd", go, {"X-Agent": "mcp", "X-Agent-Info": "{not json"})[0] == 200
    assert call(srv, "/api/cmd", go, {"X-Agent": "mcp", "X-Agent-Info": json.dumps(dict(client="x" * 5000, token="SECRET"))})[0] == 200
    run(srv, 0.1)
    a = [r["actor"] for r in cmds(srv, "tap")]
    assert a[0] == dict(kind="human", via="panel")
    assert a[1] == dict(kind="unknown", via="http")
    assert a[2] == dict(kind="mcp", server="entheoloom-stage", version="1", tool="stage_set", stage="main",
                        client=dict(name="claude-code", version="2.1.0"))
    assert a[3] == dict(kind="mcp", client=None) and a[4] == dict(kind="mcp", client=None)
    assert a[5]["kind"] == "mcp" and "SECRET" not in json.dumps(a[5]) and len(json.dumps(a[5])) < 300


def test_the_human_sees_the_log_and_switches_it_off_and_on(srv):
    st, d = call(srv, "/api/obs")
    assert st == 200 and d["available"] is True and d["on"] is True and d["folder"].endswith("sessions") and d["thumbs"] is False
    assert call(srv, "/api/obs", token=None)[0] == 403
    st, d = call(srv, "/api/obs", dict(on=False), PANEL)
    assert st == 200 and d["on"] is False
    call(srv, "/api/cmd", [dict(cmd="tap")], PANEL)
    run(srv, 0.1)
    assert srv.live()["obs"]["on"] is False and cmds(srv, "tap") == []
    st, d = call(srv, "/api/obs", dict(on=True, thumbs=True), PANEL)
    assert st == 200 and d["on"] is True and d["thumbs"] is True
    sw = kinds(lines(srv.log), "logging")
    assert [r.get("on") for r in sw if "on" in r] == [False, True] and sw[0]["actor"] == dict(kind="human", via="panel")
    for bad in (dict(on="yes"), dict(), [1], dict(on=True, delete=True)):
        assert call(srv, "/api/obs", bad, PANEL)[0] == 400


def test_an_agent_cannot_switch_the_log_off_or_open_the_folder(srv):
    for path, body in (("/api/obs", dict(on=False)), ("/api/obs", dict(thumbs=True))):
        st, d = call(srv, path, body, AGENT)
        assert st == 403 and "human" in d["error"]
    assert srv.obs_status()["on"] is True and srv.obs_status()["thumbs"] is False and srv.opened == []
    for method in ("DELETE", "PUT"):                                    # and there is no way to delete a log at all
        assert call(srv, "/api/obs", headers=PANEL, method=method)[0] == 405


def test_an_mcp_server_reports_its_own_refusals(srv):
    body = dict(kind="refused", tool="stage_go", reason="refused on stage main: go (it launches). This stage is PREVIEW-only",
                commands=[dict(cmd="go", unit="bar")], target="next")
    assert call(srv, "/api/obs/event", body, AGENT) == (200, dict(ok=True))
    rows = kinds(lines(srv.log), "refused")
    assert len(rows) == 1 and rows[0]["actor"]["kind"] == "mcp" and rows[0]["actor"]["client"]["name"] == "claude-code"
    assert rows[0]["tool"] == "stage_go" and "PREVIEW-only" in rows[0]["reason"] and rows[0]["commands"] == [dict(cmd="go", unit="bar")]
    assert rows[0]["by"] == "mcp server"
    assert call(srv, "/api/obs/event", body, PANEL)[0] == 403           # only for a program that says it is an agent
    assert call(srv, "/api/obs/event", dict(body, kind="logging"), AGENT)[0] == 400
    assert call(srv, "/api/obs/event", dict(body, kind="cmd"), AGENT)[0] == 400
    big = dict(kind="refused", tool="t" * 500, reason="r" * 5000, commands=[dict(cmd="go")] * 500, token="SECRET", extra=1)
    assert call(srv, "/api/obs/event", big, AGENT)[0] == 200
    last = kinds(lines(srv.log), "refused")[-1]
    assert len(last["commands"]) <= 64 and len(last["reason"]) <= obs.TEXT_MAX + 3 and "SECRET" not in json.dumps(last) and "extra" not in last


def test_the_routes_without_a_log(tmp_path):
    now = T()
    lib = sl.Library(tmp_path)
    eng = se.Engine(tmp_path, tmp_path / "state", analyzer=Analyzer(), clock=Clock(now=now), now=now, library=lib)
    (tmp_path / "panel").mkdir()
    server = ss.StageServer(eng, lib, tmp_path / "panel", port=0, token=TOKEN)
    server.start()
    eng.base = f"http://127.0.0.1:{server.port}"
    try:
        assert call(eng, "/api/obs") == (200, dict(available=False, on=False))
        assert call(eng, "/api/obs", dict(on=True), PANEL)[0] == 409
        assert call(eng, "/api/obs/event", dict(kind="refused", reason="x"), AGENT) == (200, dict(ok=False))
    finally:
        server.stop()
        eng.close()
        lib.close()


# ================================================================== the program: the default, the switch, the labels

from stage import app  # noqa: E402


def app_args(tmp_path, *more):
    return app.parse_args(["--library", str(tmp_path / "lib"), "--state", str(tmp_path / "state"), "--hidden", "--no-browser", *more])


@pytest.fixture
def bare(tmp_path):
    now = T()
    eng = se.Engine(tmp_path / "lib", tmp_path / "state", analyzer=Analyzer(), clock=Clock(now=now), now=now)
    yield eng
    eng.close()


def test_the_log_is_on_by_default_and_the_command_line_can_switch_it_off_for_one_run(tmp_path, bare):
    assert app.parse_args([]).session_log is None and app.parse_args([]).session_thumbs is False
    assert app.parse_args(["--session-log", "off"]).session_log == "off"
    lg = app.make_session_log(bare, app_args(tmp_path))
    assert lg is bare.obs and lg.status()["on"] is True and lg.status()["thumbs"] is False
    assert Path(lg.status()["folder"]) == tmp_path / "state" / "sessions"
    lg = app.make_session_log(bare, app_args(tmp_path, "--session-log", "off"))
    assert bare.obs is lg and lg.status()["on"] is False
    assert bare.settings.get("session_log") is None                    # the switch on the command line is for this run only
    lg = app.make_session_log(bare, app_args(tmp_path, "--session-thumbs"))
    assert lg.status()["on"] is True and lg.status()["thumbs"] is True


def test_the_humans_saved_choice_is_kept_and_the_command_line_wins_for_one_run(tmp_path, bare):
    bare.settings.update(session_log=False, session_thumbs=True)
    lg = app.make_session_log(bare, app_args(tmp_path))
    assert lg.status()["on"] is False and lg.status()["thumbs"] is True
    lg = app.make_session_log(bare, app_args(tmp_path, "--session-log", "on"))
    assert lg.status()["on"] is True and bare.settings.get("session_log") is False


def test_a_program_without_the_log_still_starts(tmp_path):
    class Old:
        pass
    assert app.make_session_log(Old(), app_args(tmp_path)) is None


def test_keys_and_osc_say_where_they_come_from(bare):
    seen = []
    bare.submit = lambda c, source=None, who=None: seen.append((c, source))
    app.labelled(bare, "keyboard")(dict(cmd="go"))
    app.labelled(bare, "osc")(dict(cmd="tap"))
    assert seen == [(dict(cmd="go"), "keyboard"), (dict(cmd="tap"), "osc")]

    class Old:
        def submit(self, c):
            seen.append(c)
    app.labelled(Old(), "keyboard")(dict(cmd="x"))                     # an engine whose submit has no `source`
    assert seen[-1] == dict(cmd="x")


def test_the_recorder_says_when_its_video_began(tmp_path):
    sys.path.insert(0, str(Path(__file__).parent))
    import test_stage_recorder as tr
    r, clock, _ = tr.make(tmp_path)
    assert r.timing() is None
    r.command(dict(cmd="rec", op="start"))
    clock.t += 2.0
    tm = r.timing()
    assert tm["file"] == r.rec.name and tm["file"].endswith(".mp4") and tm["fps"] == r.rec.fps and tm["source"] == "output"
    assert tm["ago"] == pytest.approx(clock.t - r.rec.t0) and tm["ago"] > 2.0     # video time 0 is the primer frame
    r.command(dict(cmd="rec", op="stop"))
    assert r.timing() is None
    tr.wait_idle(r)
    r.close()


# ================================================================== the built-in Assistant

from stage import assistant as sa  # noqa: E402
from stage import assistant_backends as sb  # noqa: E402


class NoLibrary:
    def get(self, clip_id):
        return None

    def search(self, **kw):
        return []


def reply(**kw):
    d = dict(mode="do", say="Layer 1 is at half now.", steps=["one"], commands=[], highlight=[])
    d.update(kw)
    return json.dumps(d)


def assistant(env, backend, **kw):
    a = sa.Assistant(env, NoLibrary(), backend, now=env.now, poll=False, **kw)
    a.set_settings(enabled=True, backend=backend.name)
    return a


def wait_reply(env, a, i):
    for _ in range(500):
        e = next(x for x in a.state()["conversation"] if x["id"] == i)
        if e["status"] != "thinking":
            return e
        time.sleep(0.01)
    raise AssertionError("the assistant never answered")


def arows(env, what=None):
    return [r for r in kinds(lines(env.log), "assistant") if what is None or r["what"] == what]


def test_assistant_do_mode_logs_request_reply_latency_and_what_was_applied_or_refused(env):
    good, bad = dict(cmd="set", path="layer/0/opacity", value=0.5), dict(cmd="set", path="comp/master", value=0.0)
    b = sb.FakeBackend([reply(commands=[good, bad, dict(cmd="show_save", name="x")])], delay=0.05)
    b.model = "tiny-dj-1"
    a = assistant(env, b)
    i = a.ask("bring layer 1 down to half", mode="do", target="live")
    wait_reply(env, a, i)
    run(env, 0.2)
    rq, rp = arows(env, "request"), arows(env, "reply")
    assert len(rq) == 1 and len(rp) == 1 and all(r["actor"] == dict(kind="assistant") for r in rq + rp)
    assert rq[0]["request"] == i and rq[0]["text"] == "bring layer 1 down to half" and rq[0]["mode"] == "do" and rq[0]["target"] == "live"
    assert rq[0]["backend"] == "fake" and rq[0]["model"] == "tiny-dj-1" and rq[0]["run"] == 1
    assert rp[0]["request"] == i and rp[0]["status"] == "ready" and rp[0]["say"] == "Layer 1 is at half now." and rp[0]["steps"] == ["one"]
    assert rp[0]["latency_s"] >= 0.04 and rp[0]["backend"] == "fake" and rp[0]["model"] == "tiny-dj-1"
    st = [(c["cmd"]["cmd"], c["status"]) for c in rp[0]["commands"]]
    assert st == [("set", "applied"), ("set", "rejected"), ("show_save", "rejected")]
    assert all(c["reason"] for c in rp[0]["commands"][1:]) and rp[0]["applied"] == 1 and rp[0]["refused"] == 2
    mine = [r for r in cmds(env) if r["actor"]["kind"] == "assistant"]
    assert len(mine) == 1 and mine[0]["actor"]["request"] == i and mine[0]["ok"] is True and mine[0]["id"] in rp[0]["ids"]
    assert mine[0]["cmd"]["path"] == "layer/0/opacity" and mine[0]["cmd"]["adjust"] == "live"
    a.close()


def test_assistant_with_an_unknown_model_says_null_not_a_guess(env):
    a = assistant(env, sb.FakeBackend([reply(mode="coach", say="Press GO.")]))
    wait_reply(env, a, a.ask("how do I launch?", mode="coach"))
    assert arows(env, "request")[0]["model"] is None and arows(env, "reply")[0]["commands"] == []
    a.close()


def test_assistant_suggest_then_apply_and_a_failed_run_are_logged(env):
    good = dict(cmd="set", path="layer/0/opacity", value=0.25)
    a = assistant(env, sb.FakeBackend([reply(mode="suggest", commands=[good, dict(good, value=0.75)])]))
    i = wait_reply(env, a, a.ask("two ideas", mode="suggest"))["id"]
    assert [c["status"] for c in arows(env, "reply")[0]["commands"]] == ["pending", "pending"] and not cmds(env)
    a.apply(i, indexes=[1])
    run(env, 0.2)
    ap = arows(env, "apply")
    assert len(ap) == 1 and ap[0]["request"] == i and ap[0]["applied"] == 1 and ap[0]["remaining"] == 1 and ap[0]["indexes"] == [1]
    assert [r["cmd"]["value"] for r in cmds(env) if r["actor"]["kind"] == "assistant"] == [0.75]
    a.close()
    a2 = assistant(env, sb.FakeBackend(fail=sb.BackendError("the tool is not signed in")))
    wait_reply(env, a2, a2.ask("anything", mode="do"))
    bad = arows(env, "reply")[-1]
    assert bad["status"] == "failed" and "signed in" in bad["say"] and bad["commands"] == []
    a2.close()


def test_assistant_reply_text_is_left_out_while_lyrics_are_shared_with_it(env):
    env.submit(dict(cmd="settings", senses=dict(lyrics=True, share_lyrics=True)), source="panel")
    run(env, 0.1)
    assert env.live()["settings"]["senses"]["share_lyrics"] is True
    a = assistant(env, sb.FakeBackend([reply(say="They sing: the secret lyric words", steps=["the secret lyric words"])]))
    wait_reply(env, a, a.ask("what are they singing", mode="coach"))
    rp = arows(env, "reply")[0]
    assert "say" not in rp and "steps" not in rp and rp["text_left_out"]
    assert "secret lyric" not in json.dumps(lines(env.log))
    a.close()


def test_assistant_stop_settings_and_the_pilots_questions_are_logged(env):
    b = sb.FakeBackend([json.dumps(dict(style="calm", mood="slow", tags=["water"]))], delay=0.0)
    a = assistant(env, b)
    done = threading.Event()
    a.direction(dict(style="flow", energy=0.4, phase="groove"), lambda d: done.set())
    assert done.wait(5)
    time.sleep(0.05)
    d = arows(env, "direction")
    assert len(d) == 1 and d[0]["ok"] is True and d[0]["answer"]["style"] == "calm" and d[0]["backend"] == "fake" and d[0]["latency_s"] >= 0
    a.set_settings(enabled=False)
    sw = arows(env, "settings")
    assert [r["enabled"] for r in sw] == [True, False] and sw[0]["backend"] == "fake"
    a.close()


# ================================================================== an MCP agent: it says who it is, and what it refused

from stage import mcp_server as ms  # noqa: E402
from stage.panel import dev_server  # noqa: E402


@pytest.fixture
def mock():
    httpd, m, stop = dev_server.serve(0, TOKEN, quiet=True)
    m.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield m
    stop()


def hub_for(mock, **kw):
    return ms.Hub([ms.Stage("main", mock.url, TOKEN, **kw)], settle_s=0.05)


def test_the_mcp_server_says_who_it_is_with_every_command(mock):
    hub = hub_for(mock)
    hub.caller(client=dict(name="claude-code", version="2.1.0"))
    hub.tool_cue(column=1)
    info = mock.senders[-1]
    assert info["agent"] == "mcp" and info["path"] == "/api/cmd"
    assert info["info"] == dict(server="entheoloom-stage", version=ms.VERSION, tool="stage_cue", stage="main",
                                client=dict(name="claude-code", version="2.1.0"))
    hub2 = hub_for(mock)                                               # a caller that never said who it is: null, not a guess
    hub2.tool_cue(column=2)
    assert mock.senders[-1]["info"]["client"] is None and mock.senders[-1]["info"]["tool"] == "stage_cue"
    assert ss.agent_info(json.dumps(info["info"])) == info["info"]     # and the real server reads exactly this


def test_refusals_the_mcp_server_makes_itself_are_reported_to_the_stage(mock):
    hub = hub_for(mock)
    hub.caller(client=dict(name="hermes", version="1"))
    with pytest.raises(ms.StageError) as ex:
        hub.tool_go(unit="bar")                                        # a PREVIEW-only stage: GO is refused by the server
    ev = mock.obs_events[-1]
    assert ev["body"]["kind"] == "refused" and ev["body"]["tool"] == "stage_go" and ev["body"]["commands"] == [dict(cmd="go", unit="bar")]
    assert "PREVIEW-only" in ev["body"]["reason"] and ev["body"]["reason"] in str(ex.value)
    assert ev["info"]["client"] == dict(name="hermes", version="1") and ev["info"]["tool"] == "stage_go"
    assert not [s for s in mock.senders if s["path"] == "/api/cmd"]    # and nothing was sent
    n = len(mock.obs_events)
    with pytest.raises(ms.StageError):
        hub.tool_set(path="comp/master", value=0.0)                    # the validators' refusal
    with pytest.raises(ms.StageError):
        hub.tool_safety(action="blackout_on")                          # the safety grant
    with pytest.raises(ms.StageError):
        hub.tool_command(commands=[dict(cmd="settings", session_log=False)])   # the log's switch is not a command at all
    got = mock.obs_events[n:]
    assert [e["body"]["tool"] for e in got] == ["stage_set", "stage_safety", "stage_command"]
    assert "master" in got[0]["body"]["reason"] and "human" in got[1]["body"]["reason"]
    assert got[2]["body"]["commands"] == [dict(cmd="settings", session_log=False)]


def test_the_rate_limit_refusal_is_reported_too(mock):
    hub = hub_for(mock, per_minute=1)
    hub.tool_cue(column=1)
    with pytest.raises(ms.StageError):
        hub.tool_cue(column=2)
    ev = mock.obs_events[-1]["body"]
    assert "rate limit" in ev["reason"] and ev["commands"][0]["cmd"] == "cue_column"


def test_a_stage_that_cannot_take_the_report_changes_nothing_for_the_agent(mock):
    mock.obs_broken = True                                             # an older Stage: no such route
    hub = hub_for(mock)
    with pytest.raises(ms.StageError) as ex:
        hub.tool_go(unit="bar")
    assert "PREVIEW-only" in str(ex.value) and "obs" not in str(ex.value)
    gone = ms.Hub([ms.Stage("main", "http://127.0.0.1:9", TOKEN)], timeout_s=0.3)
    with pytest.raises(ms.StageError) as ex:
        gone.tool_go(unit="bar")
    assert "unreachable" in str(ex.value)


def test_through_a_real_mcp_session_the_client_names_itself_and_no_tool_touches_the_log(mock):
    mcp = pytest.importorskip("mcp")
    anyio = pytest.importorskip("anyio")
    types = pytest.importorskip("mcp_types")
    server = ms.build_server(hub_for(mock))

    async def go():
        async with mcp.Client(server, client_info=types.Implementation(name="test-agent", version="9.9")) as c:
            await c.call_tool("stage_cue", dict(column=1))
            return await c.list_tools()
    tools = anyio.run(go)
    info = mock.senders[-1]["info"]
    assert info["client"] == dict(name="test-agent", version="9.9") and info["tool"] == "stage_cue"
    names = [t.name for t in getattr(tools, "tools", tools)]
    assert sorted(names) == sorted(ms.TOOLS) and not any("log" in n or "obs" in n for n in names)
    assert not any("ctx" in json.dumps(getattr(t, "input_schema", None) or getattr(t, "inputSchema", {})) for t in getattr(tools, "tools", tools))


def test_the_mock_stage_shows_the_log_switch_like_the_real_one(mock):
    def get(path, body=None, headers=None):
        srv = type("E", (), dict(base=mock.url))
        return call(srv, path, body, headers)
    st, d = get("/api/obs")
    assert st == 200 and d["available"] is True and d["on"] is True
    assert get("/api/obs", dict(on=False), PANEL)[1]["on"] is False
    assert get("/api/obs", dict(on=True), AGENT)[0] == 403
    for _ in range(250):                                               # the mock publishes its packet once a frame: wait for that
        if get("/api/live")[1]["obs"] == dict(on=False, dropped=0):
            break
        time.sleep(0.02)
    assert get("/api/live")[1]["obs"] == dict(on=False, dropped=0)


# ================================================================== tools/showlog.py: a summary, and training examples

import showlog  # noqa: E402


@pytest.fixture
def session(tmp_path):
    """A short scripted session: a human, the assistant, an MCP agent, the co-pilot and the Full show, with a recording."""
    clock = T(0.0)
    packet = [live_packet(rec=dict(active=False))]
    lg = obs.SessionLog(tmp_path / "sessions", clock=clock, thread=False, state_fn=lambda: packet[0],
                        grid_fn=lambda: (7, json.dumps(dict(comp=dict(layers=[dict(name="A")], decks=[dict(columns=4, slots={
                            "0:2": dict(name="Neon City", clip=dict(id="c1"))})])))))
    human, agent = obs.actor("panel"), obs.actor("agent", dict(server="entheoloom-stage", tool="stage_cue", client=dict(name="claude-code", version="2")))

    def step(dt, kind=None, who=None, **f):
        clock.t += dt
        lg.pos = (120.0, clock.t * 2.0, 4.0)
        if kind:
            lg.emit(kind, who, **f)
        lg.tick()
    step(0.0)
    step(1.0, "cmd", human, id=1, ok=True, cmd=dict(cmd="launch_cell", deck=0, layer=0, column=2, unit="bar"))
    clock.t += 0.5
    lg.rec_started("stage_take.mp4", ago=0.0, fps=30)
    step(0.5, "assistant", obs.actor("assistant"), what="request", request=1, text="make it calmer", mode="do", target="next", backend="claude", model=None, run=1)
    step(2.0, "assistant", obs.actor("assistant"), what="reply", request=1, status="ready", latency_s=2.0, applied=1, refused=1, backend="claude", model=None,
         commands=[dict(cmd=dict(cmd="set", path="layer/0/opacity", value=0.4), status="applied", reason=""),
                   dict(cmd=dict(cmd="set", path="comp/master", value=0), status="rejected", reason="master is the operator's")])
    step(0.01, "cmd", obs.actor("assistant", dict(request=1)), id=2, ok=True, cmd=dict(cmd="set", path="layer/0/opacity", value=0.4, adjust="next"))
    packet[0] = live_packet(rec=dict(active=True), adjust=dict(pending=1))
    step(1.5, "cmd", agent, id=3, ok=True, cmd=dict(cmd="cue_column", deck=0, column=3))
    step(0.1, "refused", agent, by="mcp server", tool="stage_go", reason="PREVIEW-only", category="permission", commands=[dict(cmd="go")])
    step(0.5, "copilot", obs.actor("copilot"), what="offered", idea=1, label="Column 4", why="lifts the energy", made_by="pilot", energy=0.6)
    step(1.0, "cmd", human, id=4, ok=True, cmd=dict(cmd="go"))
    step(0.0, "copilot", obs.actor("copilot"), what="taken", idea=1, by=human)
    step(0.5, "copilot", obs.actor("copilot"), what="offered", idea=2, label="Column 1", why="x", made_by="pilot", energy=0.5)
    step(4.0, "copilot", obs.actor("copilot"), what="let_go", idea=2)
    step(0.5, "showpilot", obs.actor("showpilot"), on=True, reason="scene 1 (flow): column 2", energy=0.7, phase="build", style="flow", scenes=1)
    step(0.01, "cmd", obs.actor("showpilot"), id=5, ok=True, cmd=dict(cmd="go", unit="bar"))
    step(0.5, "cmd", human, id=6, ok=False, error="no such layer", cmd=dict(cmd="set", path="layer/9/opacity", value=1))
    step(0.2, "cmd", None, id=7, ok=True, cmd=dict(cmd="tap"))
    step(0.2, "autopilot", obs.actor("autopilot"), layer=0, to=1, rule=dict(action="next", after=1, unit="bars"))
    clock.t += 1.0
    lg.rec_stopped("stage_take.mp4", seconds=12.5)
    step(1.0)
    lg.close()
    return sorted((tmp_path / "sessions").glob("session_*.jsonl"))[0]


def test_showlog_reads_a_session_from_a_file_or_its_folder_and_skips_a_torn_line(session):
    rows = showlog.load(session)
    assert rows[0]["kind"] == "session" and rows[-1]["kind"] == "session_end" and [r["seq"] for r in rows] == sorted(r["seq"] for r in rows)
    assert showlog.load(session.parent) == rows                        # a folder: its newest session
    with open(session, "a", encoding="utf-8") as f:
        f.write('{"v":1,"seq":999,"kind":"cmd","t":')                   # the program was killed mid-line
    assert showlog.load(session) == rows


def test_showlog_summary_counts_by_actor_and_says_what_the_agents_did(session):
    s = showlog.summarise(showlog.load(session))
    assert s["commands"]["human"] == dict(applied=2, refused=1) and s["commands"]["assistant"] == dict(applied=1, refused=0)
    assert s["commands"]["mcp"] == dict(applied=1, refused=0) and s["commands"]["showpilot"] == dict(applied=1, refused=0)
    assert s["commands"]["unknown"] == dict(applied=1, refused=0)
    assert s["assistant"] == dict(requests=1, replies=1, failed=0, applied=1, refused=1, mean_latency_s=2.0, backends=["claude"])
    assert s["mcp"]["refused_by_server"] == 1 and s["mcp"]["clients"] == ["claude-code"]
    assert s["copilot"] == dict(offered=2, taken=1, skipped=0, let_go=1, edited=0)
    assert s["showpilot"]["decisions"] == 1 and s["autopilot"]["launches"] == 1
    assert s["recordings"] == [dict(file="stage_take.mp4", seconds=12.5)]
    assert s["seconds"] > 10 and s["states"] >= 2 and s["schema"] == 1 and s["dropped"] == 0
    text = showlog.format_summary(s)
    assert "human" in text and "claude-code" in text and "stage_take.mp4" in text


def test_showlog_exports_state_actor_action_examples(session, tmp_path):
    rows = showlog.load(session)
    ex = list(showlog.examples(rows))
    assert [e["action"]["cmd"] for e in ex] == ["launch_cell", "set", "cue_column", "go", "go", "tap", "launch_cell"]      # applied commands only
    assert [e["actor"]["kind"] for e in ex] == ["human", "assistant", "mcp", "human", "showpilot", "unknown", "autopilot"]
    first = ex[0]
    assert first["state"]["layers"][0]["clip"] == "Neon City" and first["state_age_s"] == pytest.approx(1.0)
    assert first["bpm"] == 120.0 and first["bar"] == 0 and first["beat"] == 2.0 and first["session"] and first["seq"]
    # each sees the newest picture written BEFORE it, never the one after (which would show the answer): the picture
    # changed in the same moment as the agent's command, so that command still has the old one
    assert ex[1]["state"]["next"] == 2 and ex[2]["state"]["next"] == 2 and ex[3]["state"]["next"] == 1
    assert ex[1]["vt"] == pytest.approx(2.51) and ex[1]["video"] == "stage_take.mp4" and "vt" not in first
    assert ex[1]["context"]["request"]["text"] == "make it calmer"      # the assistant's action, with the request it answered
    assert ex[3]["context"]["copilot"]["idea"] == 1 and ex[3]["context"]["copilot"]["why"] == "lifts the energy"
    assert ex[4]["context"]["showpilot"]["reason"].startswith("scene 1") and ex[4]["context"]["showpilot"]["energy"] == 0.7
    assert [e["actor"]["kind"] for e in showlog.examples(rows, actors=["human"])] == ["human", "human"]
    neg = [e for e in showlog.examples(rows, refused=True) if not e["ok"]]
    assert [(e["actor"]["kind"], e["action"]["cmd"]) for e in neg] == [("mcp", "go"), ("human", "set")]
    assert neg[0]["refused_by"] == "mcp server" and neg[0]["error"] == "PREVIEW-only" and neg[1]["error"] == "no such layer"
    with_grid = list(showlog.examples(rows, grid=True))[0]
    assert with_grid["grid"]["decks"][0]["cells"]["0:2"]["id"] == "c1"
    out = tmp_path / "train.jsonl"
    assert showlog.main(["export", str(session), "-o", str(out), "--actors", "human,assistant"]) == 0
    got = [json.loads(l) for l in out.read_text("utf-8").splitlines()]
    assert [g["actor"]["kind"] for g in got] == ["human", "assistant", "human"] and set(got[0]) >= {"state", "actor", "action"}


def test_showlog_maps_an_event_to_its_place_in_the_video(session, capsys):
    rows = showlog.load(session)
    go = next(r for r in rows if r["kind"] == "cmd" and r["cmd"]["cmd"] == "go")
    assert showlog.video_time(rows, go["seq"]) == ("stage_take.mp4", pytest.approx(go["t"] - 1.5))
    assert showlog.video_time(rows, 2) is None                         # before the recording began
    assert showlog.video_time(rows, t=5.0) == ("stage_take.mp4", 3.5) and showlog.video_time(rows, t=1.0) is None
    assert showlog.video_time(rows, t=rows[-1]["t"]) is None            # after it stopped
    assert showlog.main(["at", str(session), "--seq", str(go["seq"])]) == 0
    out = capsys.readouterr().out
    assert "stage_take.mp4" in out and "00:00:0" in out
    assert showlog.main(["summary", str(session)]) == 0 and "copilot" in capsys.readouterr().out
    assert showlog.main(["summary", str(session), "--json"]) == 0 and json.loads(capsys.readouterr().out)["schema"] == 1
    assert showlog.main(["summary", str(session.parent / "nope.jsonl")]) == 2


def test_showlog_bench_measures_the_cost(capsys):
    r = showlog.bench(n=2000)
    assert 0 < r["emit_us"] < 200 and r["emit_off_us"] < r["emit_us"] + 5 and r["written"] + r["dropped"] == 2000



# ================================================================== after the review (2026-12-14)

def test_paths_are_cut_out_wherever_they_stand_in_a_text():
    c = obs.clean
    assert c(r"could not open C:\Users\alex\Videos\take 1\loop.mp4: permission denied") == "could not open loop.mp4: permission denied"
    assert c("FileNotFoundError: [Errno 2] No such file: 'C:/Users/Some Body/lib/a.hap'") == "FileNotFoundError: [Errno 2] No such file: 'a.hap'"
    assert c("see /home/alex/.config/stage/x.json and /Users/alex/Movies/b.mov") == "see x.json and b.mov"
    assert c(r"\\nas\share\alex\clip.mov failed") == "clip.mov failed"
    assert c("file:///C:/Users/alex/a.png was read; ~/secret/notes.txt too") == "a.png was read; notes.txt too"
    assert c(r"C:\Users\alex\Videos\loop.mp4") == "loop.mp4" and c("D:\\") == "[path]"
    assert "alex" not in json.dumps(c(dict(error=r"x C:\Users\alex\a.txt y", deep=[dict(msg="at /home/alex/b.py line 3")])))
    for plain in ("layer/0/opacity", "comp/master", "clip/0/1/2", "a/b", "12:30", "http://127.0.0.1:8770/api", "gen:solid", "1/2 and 3/4"):
        assert c(plain) == plain                                       # control paths and ordinary words stay


def test_a_dict_that_is_cut_says_so(log):
    out = obs.clean({f"k{i}": i for i in range(250)})
    assert len(out) == 201 and out["..."] == "50 more"


def test_a_line_has_a_hard_size_cap(log):
    log.emit("note", obs.actor("agent", dict(tool="stage_command")), blob=[dict(text="x" * 399, n=i) for i in range(64)] * 1,
             more={f"k{i}": "y" * 399 for i in range(190)})
    log.emit("note", None, i=2)
    rows = kinds(lines(log), "note")
    raw = [ln for p in sorted(Path(log.folder).glob("session_*.jsonl")) for ln in p.read_bytes().splitlines()]
    assert all(len(ln) <= obs.LINE_MAX for ln in raw)
    assert rows[0]["cut"] is True and rows[0]["bytes"] > obs.LINE_MAX and rows[0]["actor"]["kind"] == "mcp" and "blob" not in rows[0]
    assert rows[1]["i"] == 2 and "cut" not in rows[1]


def test_repeated_errors_are_one_line_with_a_count_even_when_they_alternate(tmp_path):
    clock = T()
    lg = obs.SessionLog(tmp_path / "s", clock=clock, thread=False)
    for i in range(600):                                               # two errors taking turns, 20 a second for 30 s
        clock.t += 0.05
        lg.emit("error", dict(kind="system"), where="decode" if i % 2 else "audio", error="it broke" if i % 2 else "no device")
        lg.tick()
    rows = kinds(lines(lg), "error")
    assert len(rows) == 2 and {r["where"] for r in rows} == {"decode", "audio"}
    clock.t += obs.ERROR_EVERY
    lg.emit("error", dict(kind="system"), where="audio", error="no device")
    lg.emit("error", dict(kind="system"), where="midi", error="new one")
    rows = kinds(lines(lg), "error")
    assert len(rows) == 4 and rows[2]["where"] == "audio" and rows[2]["repeats"] == 299 and "repeats" not in rows[3]
    lg.close()                                                         # what was still being counted is said at the end
    last = [r for r in kinds(lines_of(lg.folder), "error") if r["where"] == "decode"][-1]
    assert last["repeats"] == 299


def lines_of(folder):
    return [json.loads(ln) for p in sorted(Path(folder).glob("session_*.jsonl")) for ln in p.read_text("utf-8").splitlines()]


def test_the_folder_cap_never_deletes_a_file_another_running_stage_is_writing(tmp_path):
    folder = tmp_path / "s"
    folder.mkdir()
    other = folder / "session_20200101_000000_1.jsonl"                 # old by its name, but written to a moment ago
    other.write_text("x" * 6000)
    gone = folder / "session_20190101_000000_2.jsonl"
    gone.write_text("x" * 3000)
    thumbs = folder / "session_20190101_000000_2.thumbs"
    thumbs.mkdir()
    (thumbs / "000001.jpg").write_bytes(b"j" * 3000)
    for f in (gone, thumbs / "000001.jpg", thumbs):
        os.utime(f, (time.time() - 7200, time.time() - 7200))
    lg = obs.SessionLog(folder, file_max=2000, total_max=9000, thread=False, clock=T())
    for i in range(60):
        lg.emit("note", None, pad="y" * 100, i=i)
        lg.flush()
    assert other.exists() and other.stat().st_size == 6000
    assert not gone.exists() and not thumbs.exists()                   # a session goes whole: its files and its pictures
    lg.close()


def test_a_big_grid_is_written_whole_over_several_lines(tmp_path):
    slots = {f"{l}:{c}": dict(name=f"N{l}-{c}", clip=dict(id=f"c{l}-{c}")) for l in range(8) for c in range(60)}       # 480 cells
    struct = json.dumps(dict(comp=dict(layers=[dict(name=f"L{i}") for i in range(8)], decks=[dict(columns=60, slots=slots), dict(columns=4, slots={"0:1": dict(name="B", clip=dict(id="b"))})])))
    clock = T()
    lg = obs.SessionLog(tmp_path / "s", clock=clock, thread=False, state_fn=live_packet, grid_fn=lambda: (7, struct))
    lg.tick()
    rows = lines(lg)
    head, more = kinds(rows, "grid"), kinds(rows, "grid_more")
    assert len(head) == 1 and head[0]["more"] == len(more) >= 2
    cells = dict(head[0]["decks"][0]["cells"])
    other = dict(head[0]["decks"][1]["cells"])
    for m in more:
        assert m["rev"] == 7 and m["deck"] in (0, 1) and len(m["cells"]) <= obs.GRID_CELLS_PER_LINE
        (cells if m["deck"] == 0 else other).update(m["cells"])
    assert len(cells) == 480 and cells["7:59"] == dict(id="c7-59", name="N7-59") and "..." not in cells
    assert other == {"0:1": dict(id="b", name="B")} and head[0]["decks"][1]["columns"] == 4
    ex_rows = rows + [dict(v=1, seq=rows[-1]["seq"] + 1, t=1.0, kind="cmd", actor=dict(kind="human"), ok=True, cmd=dict(cmd="go"))]
    g = next(showlog.examples(ex_rows, grid=True))["grid"]
    assert len(g["decks"][0]["cells"]) == 480 and g["decks"][0]["cells"]["3:30"]["id"] == "c3-30" and g["decks"][1]["cells"]["0:1"]["id"] == "b"
    lg.close()


def test_free_text_from_ai_is_left_out_while_lyrics_are_shared(log):
    words = "these are the secret lyric words"
    ai, human = obs.actor("agent", dict(tool="stage_command", client=dict(name="claude-code", version="2"))), obs.actor("panel")
    log.hush = True
    log.emit("cmd", ai, id=1, ok=True, cmd=dict(cmd="deck_rename", deck=0, name=words))
    log.emit("cmd", obs.actor(None, dict(via="http")), id=2, ok=False, error=words, cmd=dict(cmd="fx_add", target="layer/0", type="kaleido", note=words))
    log.emit("refused", ai, by="mcp server", tool="stage_command", reason=f"bad: {words}", category="invalid", commands=[dict(cmd="set", path="layer/0/opacity", value=0.5, why=words)])
    log.emit("assistant", obs.actor("assistant"), what="reply", request=1, status="ready", notes=[words], backend="claude", model="m",
             commands=[dict(cmd=dict(cmd="set", path="comp/crossfade", value=0.2), status="rejected", reason=words)])
    log.emit("showpilot", obs.actor("showpilot"), on=True, reason="scene 2 (flow): column 3", style="flow", direction=dict(style="calm", mood=words))
    log.emit("copilot", obs.actor("copilot"), what="offered", idea=1, label=words, why=words, made_by="ai")
    log.emit("copilot", obs.actor("copilot"), what="offered", idea=2, label="Column 2", why="lifts the energy", made_by="pilot")
    log.emit("cmd", human, id=3, ok=True, cmd=dict(cmd="deck_rename", deck=0, name="Friday night"))
    rows = lines(log)
    assert "secret lyric" not in json.dumps(rows)
    c = kinds(rows, "cmd")
    assert c[0]["cmd"] == dict(cmd="deck_rename", deck=0, name=obs.LEFT_OUT) and c[0]["actor"]["client"]["name"] == "claude-code"
    assert c[1]["cmd"]["type"] == "kaleido" and c[1]["cmd"]["target"] == "layer/0" and c[1]["error"] == obs.LEFT_OUT
    r = kinds(rows, "refused")[0]
    assert r["tool"] == "stage_command" and r["category"] == "invalid" and r["commands"][0]["path"] == "layer/0/opacity" and r["commands"][0]["value"] == 0.5
    a = kinds(rows, "assistant")[0]
    assert a["backend"] == "claude" and a["commands"][0]["status"] == "rejected" and a["commands"][0]["cmd"]["path"] == "comp/crossfade"
    sp = kinds(rows, "showpilot")[0]
    assert sp["reason"].startswith("scene 2") and sp["direction"]["style"] == "calm" and sp["direction"]["mood"] == obs.LEFT_OUT
    cp = kinds(rows, "copilot")
    assert cp[0]["label"] == obs.LEFT_OUT and cp[1]["label"] == "Column 2" and cp[1]["why"] == "lifts the energy"
    assert c[2]["cmd"]["name"] == "Friday night"                       # the human's own words stay
    log.hush = False
    log.emit("cmd", ai, id=4, ok=True, cmd=dict(cmd="deck_rename", deck=0, name="Agent deck"))
    assert kinds(lines(log), "cmd")[-1]["cmd"]["name"] == "Agent deck"


def test_the_engine_tells_the_log_when_lyrics_are_shared(env):
    run(env, 0.1)
    assert env.log.hush is False
    env.submit(dict(cmd="settings", senses=dict(lyrics=True, share_lyrics=True)), source="panel")
    run(env, 0.1)
    assert env.log.hush is True


def test_a_clip_from_the_library_is_logged_as_it_was_sent(env):
    env.submit(dict(cmd="slot_from_generator", deck=0, layer=0, column=1, generator="solid"), source="panel")
    env.submit(dict(cmd="slot_from_library", deck=0, layer=0, column=2, clip_id="no-such-clip"), source="panel")
    run(env, 0.1)
    rows = cmds(env)
    assert rows[0]["cmd"] == dict(cmd="slot_from_generator", deck=0, layer=0, column=1, generator="solid") and rows[0]["ok"] is True
    assert rows[0]["resolved"]["cmd"] == "slot_set" and rows[0]["resolved"]["clip"]["id"] == "gen:solid"
    assert rows[1]["cmd"]["cmd"] == "slot_from_library" and rows[1]["cmd"]["clip_id"] == "no-such-clip" and rows[1]["ok"] is False


def test_a_go_that_lands_later_still_says_who_took_the_copilots_idea(env):
    fill(env)
    env.submit(dict(cmd="copilot", on=True, every_bars=4, source="pilot", expire_bars=4), source="panel")
    for _ in range(200):
        run(env, 0.1)
        if (env.copilot.proposal or {}).get("state") == "cued":
            break
    env.submit(dict(cmd="go", unit="bar"), source="keyboard")          # lands on the next bar, frames after the command
    run(env, 3.0)
    taken = [r for r in kinds(lines(env.log), "copilot") if r["what"] == "taken"]
    assert len(taken) == 1 and taken[0]["by"] == dict(kind="human", via="keyboard")


def test_engine_thumbnail_source_gives_the_picture_with_its_age(env):
    assert env._obs_thumb() is None                                    # no renderer
    env.monitor_jpeg_at = lambda name: (b"\xff\xd8pic", 0.25) if name == "output" else None
    assert env._obs_thumb() == (b"\xff\xd8pic", 0.25)


def test_refusal_reports_are_small_and_rate_limited(srv):
    big = [dict(cmd="set", path="layer/0/opacity", value=0.5, pad="p" * 5000) for _ in range(40)]
    st, d = call(srv, "/api/obs/event", dict(kind="refused", tool="stage_command", reason="r" * 9000, category="invalid", commands=big), AGENT)
    assert st == 200 and d["ok"] is True
    row = kinds(lines(srv.log), "refused")[0]
    assert len(json.dumps(row)) <= 4096 and len(row["reason"]) <= 403 and row["category"] == "invalid"
    assert row["commands"] and all(c["cmd"] == "set" for c in row["commands"]) and row["commands_cut"] is True
    assert call(srv, "/api/obs/event", dict(kind="refused", tool="t", reason="x", category="made up", commands=[]), AGENT)[0] == 200
    assert kinds(lines(srv.log), "refused")[1]["category"] == "other"
    codes = [call(srv, "/api/obs/event", dict(kind="refused", tool="t", reason="x", commands=[]), AGENT)[0] for _ in range(ss.OBS_EVENTS_PER_MINUTE + 20)]
    assert codes.count(200) <= ss.OBS_EVENTS_PER_MINUTE and codes[-1] == 429
    rows = lines(srv.log)
    assert len(kinds(rows, "refused")) <= ss.OBS_EVENTS_PER_MINUTE
    over = [r for r in rows if r["kind"] == "error" and "refusal reports" in r["error"]]
    assert len(over) == 1                                              # said once, not once per report


def test_an_agent_is_not_told_where_the_log_is(srv):
    st, d = call(srv, "/api/obs", None, AGENT)
    assert st == 200 and d["on"] is True and "folder" not in d and "file" not in d
    assert "folder" in call(srv, "/api/obs", None, PANEL)[1]


def test_mcp_refusals_say_what_kind_they_are(mock):
    hub = hub_for(mock, per_minute=2)
    for fn, kw in ((hub.tool_go, dict(unit="bar")), (hub.tool_set, dict(path="comp/master", value=0.0)), (hub.tool_safety, dict(action="blackout_on"))):
        with pytest.raises(ms.StageError):
            fn(**kw)
    hub.tool_cue(column=1)
    hub.tool_cue(column=1)
    with pytest.raises(ms.StageError):
        hub.tool_cue(column=2)
    assert [e["body"]["category"] for e in mock.obs_events] == ["permission", "invalid", "safety", "rate_limit"]
    big = [dict(cmd="set", path="comp/master", value=0.0, pad="p" * 3000)] * 40
    with pytest.raises(ms.StageError):
        hub.tool_command(commands=big)
    assert len(json.dumps(mock.obs_events[-1]["body"])) <= 4096


def test_export_does_not_turn_rate_limits_and_safety_refusals_into_bad_commands(tmp_path):
    lg = obs.SessionLog(tmp_path / "s", clock=T(), thread=False)
    ai = obs.actor("agent", dict(tool="stage_go"))
    lg.emit("refused", ai, by="mcp server", tool="stage_cue", reason="rate limit", category="rate_limit", commands=[dict(cmd="cue_column", deck=0, column=1)])
    lg.emit("refused", ai, by="mcp server", tool="stage_safety", reason="belongs to the human", category="safety", commands=[dict(action="blackout_on")])
    lg.emit("refused", ai, by="mcp server", tool="stage_go", reason="PREVIEW-only", category="permission", commands=[dict(cmd="go")])
    lg.emit("refused", ai, by="mcp server", tool="stage_set", reason="master is off limits", category="invalid", commands=[dict(cmd="set", path="comp/master", value=0)])
    lg.emit("refused", ai, by="mcp server", tool="stage_set", reason="old log, no category", commands=[dict(cmd="set", path="comp/master", value=1)])
    lg.emit("autopilot", obs.actor("autopilot"), layer=1, deck=0, to=3, rule=dict(action="next", after=1, unit="bars"), unit="bar", at_beat=16.0, **{"from": 2})
    lg.emit("cmd", obs.actor("panel"), id=1, ok=True, cmd=None)        # not a command object
    lg.close()
    rows = showlog.load(tmp_path / "s")
    neg = [e for e in showlog.examples(rows, refused=True) if not e["ok"]]
    assert [(e["action"]["cmd"], e["refused_category"]) for e in neg] == [("go", "permission"), ("set", "invalid")]
    auto = [e for e in showlog.examples(rows) if e["actor"]["kind"] == "autopilot"]
    assert len(auto) == 1 and auto[0]["action"] == dict(cmd="launch_cell", deck=0, layer=1, column=3, unit="bar") and auto[0]["derived"] is True
    assert auto[0]["context"]["autopilot"]["rule"] == dict(action="next", after=1, unit="bars") and auto[0]["context"]["autopilot"]["from"] == 2
    s = showlog.summarise(rows)                                        # and a line whose cmd is not an object does not stop it
    assert s["mcp"]["refused_by_server"] == 5 and s["mcp"]["refused_by_category"]["rate_limit"] == 1 and s["commands"]["human"]["applied"] == 1


def test_the_assistant_is_never_left_busy_by_the_log(env, monkeypatch):
    a = assistant(env, sb.FakeBackend([reply(), reply()]))
    monkeypatch.setattr(a, "_log_reply", lambda *x, **k: 1 / 0)
    wait_reply(env, a, a.ask("one", mode="coach"))
    for _ in range(200):
        if not a._busy:
            break
        time.sleep(0.01)
    assert a._busy is False
    a.close()




def test_stage_never_opens_windows_for_the_session_log():
    from pathlib import Path
    stage = Path(obs.__file__).resolve().parent
    for name in ("obs.py", "server.py", "panel/setup_log.js"):
        text = (stage / name).read_text(encoding="utf-8")
        assert not any(w in text for w in ("startfile", "xdg-open", "explorer", "/api/obs/open")), name


def test_showlog_summary_says_what_the_flight_and_the_local_model_did(tmp_path):
    clock = T(0.0)
    lg = obs.SessionLog(tmp_path / "sessions", clock=clock, thread=False)
    fl, lo = dict(kind="showpilot", part="flight"), dict(kind="copilot", part="local")
    for ev in (dict(what="move", move="approach", clip="model:ship", why="the music is loud", energy=0.8, targets=dict(close=0.7)),
               dict(what="move", move="orbit", clip="model:ship", why="a turn", energy=0.5, targets=dict(orbit=0.3)),
               dict(what="hands_off", clip="model:ship", control="orbit"), dict(what="restore", clip="model:ship")):
        clock.t += 1.0
        lg.emit("flight", fl, **ev)
    m = "hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M"
    for ev in (dict(what="pick", ok=True, model=m, pick=2, latency_s=4.0, options=[]), dict(what="pick", ok=True, model=m, pick=1, latency_s=2.0, options=[]),
               dict(what="pick", ok=False, model=m, pick=None, latency_s=60.0, error="TimeoutError", options=[]),
               dict(what="aside", why="the frame rate dropped", wait_s=30.0, model=m), dict(what="look", model=m, seen=dict(busyness="calm"), latency_s=9.0)):
        clock.t += 1.0
        lg.emit("local", lo, **ev)
    lg.flush()
    lg.close()
    s = showlog.summarise(showlog.load(tmp_path / "sessions"))
    assert s["flight"] == dict(moves=2, hands_off=1, by_move=dict(approach=1, orbit=1))
    assert s["local"] == dict(picks=2, no_pick=1, stood_aside=1, looks=1, mean_latency_s=3.0, models=[m])
    text = showlog.format_summary(s)
    assert "camera moves on 3D models: 2" in text and "local model: 2 picks" in text and "mean 3.0 s" in text and "stood aside 1" in text
    assert "local model" not in showlog.format_summary(showlog.summarise(showlog.load(tmp_path / "sessions")) | dict(local=dict(picks=0, no_pick=0, stood_aside=0, looks=0, mean_latency_s=None, models=[])))


# ================================================================== calibrating a real object (objcal) is in the log too

def test_an_agents_calibration_commands_are_logged_with_who_sent_them(env):
    who = dict(server="entheoloom-stage", tool="stage_command", client=dict(name="hermes", version="1"))
    env.submit(dict(cmd="objcal", op="begin", model="model:nothing_here"), source="mcp", who=who)
    env.submit(dict(cmd="objcal", op="point_add", p=[0.1, 0.2, 0.3], x=400.0, y=300.0), source="mcp", who=who)
    env.submit(dict(cmd="objcal", op="cancel"), source="mcp", who=who)
    env.submit(dict(cmd="objcal", op="accept"), source="mcp", who=who)          # nothing is being calibrated any more
    env.submit(dict(cmd="objcal", op="lens_clear"), source="panel")
    run(env, 0.2)
    got = cmds(env, "objcal")
    assert [r["cmd"]["op"] for r in got] == ["begin", "point_add", "cancel", "accept", "lens_clear"]
    assert [r["actor"]["kind"] for r in got] == ["mcp", "mcp", "mcp", "mcp", "human"]
    assert got[0]["actor"]["client"] == dict(name="hermes", version="1") and got[0]["actor"]["tool"] == "stage_command"
    assert got[0]["ok"] is True and got[0]["cmd"]["model"] == "model:nothing_here"
    assert got[3]["ok"] is False and got[3]["error"]                                                      # refused by the engine: logged as refused
    assert got[1]["cmd"]["p"] == [0.1, 0.2, 0.3] and got[1]["cmd"]["x"] == 400.0                          # the point as it was sent
    assert "error" not in got[1] and got[2]["ok"] is True


def test_calibration_refusals_by_the_mcp_server_are_reported_and_sorted(mock):
    hub = hub_for(mock, allow_live=True, allow_safety=True, allow_camera=True)       # every grant but mapping
    hub.caller(client=dict(name="hermes", version="1"))
    begin = dict(cmd="objcal", op="begin", model="model:box")
    with pytest.raises(ms.StageError, match="mapping grant"):
        hub.tool_command(commands=[begin], target="live")
    ev = mock.obs_events[-1]["body"]
    assert ev["kind"] == "refused" and ev["category"] == "permission" and ev["commands"] == [begin] and ev["tool"] == "stage_command"
    full = hub_for(mock, allow_live=True, allow_safety=True, allow_camera=True, allow_mapping=True)
    with pytest.raises(ms.StageError):
        full.tool_command(commands=[dict(cmd="objcal", op="explode")], target="live")
    assert mock.obs_events[-1]["body"]["category"] == "invalid"
    with pytest.raises(ms.StageError):
        full.tool_command(commands=[dict(cmd="surf", op="undo")], target="live")     # surfaces stay the operator's, with every grant
    assert mock.obs_events[-1]["body"]["commands"] == [dict(cmd="surf", op="undo")]
    assert not [s for s in mock.senders if s["path"] == "/api/cmd"]                   # nothing of all that was sent
    full.tool_command(commands=[begin], target="live")
    sent = [s for s in mock.senders if s["path"] == "/api/cmd"]
    assert len(sent) == 1 and sent[0]["agent"] == "mcp" and sent[0]["info"]["tool"] == "stage_command"   # and the stage logs who


def test_showlog_summary_says_what_the_theme_show_did():

    rows = [dict(kind="session", v=1, session="s", started="x", t=0.0),
            dict(kind="theme", t=1.0, what="planned", theme="Human Evolution", planner="model", chapters=4, matched=6, fillers=1, asked=7, used=3),
            dict(kind="theme", t=2.0, what="planned", theme="Ocean", planner="rules", chapters=3, matched=2, fillers=2),
            dict(kind="theme", t=3.0, what="failed", error="theme: nothing to show"),
            dict(kind="theme", t=4.0, what="started", theme="Ocean", chapters=3), dict(kind="theme", t=5.0, what="chapter", chapter=0),
            dict(kind="theme", t=9.0, what="chapter", chapter=1), dict(kind="theme", t=9.5, what="record", seconds=60)]
    s = showlog.summarise(rows)
    assert s["theme"] == dict(planned=2, started=1, chapters=2, recorded=1, failed=1, by_planner=dict(model=1, rules=1), model_asked=7, model_used=3,
                              fillers=3)
    line = [ln for ln in showlog.format_summary(s).splitlines() if ln.startswith("theme show:")][0]
    assert "2 storyboards (model x1, rules x1; 3 fillers; the local model was asked 7 times and 3 answers were usable)" in line
    assert "started 1 times, 2 chapters played, 1 recorded, 1 plans failed" in line
    assert not [ln for ln in showlog.format_summary(showlog.summarise(rows[:1])).splitlines() if ln.startswith("theme show:")]
