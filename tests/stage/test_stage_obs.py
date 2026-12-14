"""stage.obs: the session log (who did what, what they could see, where it is in the recording). No GL, no sound."""
import json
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
    t0 = time.perf_counter()
    for i in range(1000):
        lg.emit("note", None, i=i)
    assert time.perf_counter() - t0 < 0.5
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


def test_thumbnails_are_off_by_default_low_rate_and_never_show_a_camera(tmp_path):
    clock = T()
    cams = [False]
    shots = [0]

    def thumb():
        shots[0] += 1
        return b"\xff\xd8jpeg-bytes"
    lg = obs.SessionLog(tmp_path / "s", clock=clock, thread=False, thumb_fn=thumb, camera_fn=lambda: cams[0])
    for _ in range(30):
        clock.t += 1.0
        lg.tick()
    assert shots[0] == 0 and lg.status()["thumbs"] is False            # off unless asked for
    lg.set_thumbs(True, obs.actor("panel"))
    for _ in range(int(obs.THUMB_EVERY * 3)):
        clock.t += 1.0
        lg.tick()
    assert 2 <= shots[0] <= 4
    rows = kinds(lines(lg), "thumb")
    f = Path(lg.folder) / rows[0]["file"]
    assert f.read_bytes() == b"\xff\xd8jpeg-bytes" and f.parent.name.endswith(".thumbs")
    cams[0], before = True, shots[0]
    for _ in range(int(obs.THUMB_EVERY * 3)):
        clock.t += 1.0
        lg.tick()
    assert shots[0] == before                                          # a camera is open: no picture is taken at all
    skipped = [r for r in kinds(lines(lg), "thumb") if r.get("skipped")]
    assert len(skipped) == 1 and "camera" in skipped[0]["skipped"]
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


def test_open_folder_uses_the_opener_and_never_raises(tmp_path):
    seen = []
    lg = obs.SessionLog(tmp_path / "s", thread=False, clock=T(), opener=seen.append)
    assert lg.open_folder() is True and seen == [str(tmp_path / "s")]
    lg.opener = lambda p: (_ for _ in ()).throw(OSError("no"))
    assert lg.open_folder() is False
    lg.close()
