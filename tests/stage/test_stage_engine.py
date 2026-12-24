"""stage.engine: command queue, frame step, live packet, structure cache, show files, autosave, threads."""
import json
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import library as lk_lib  # noqa: E402
from loopkit import sidecar as lk_sc  # noqa: E402
from stage.mapping.room import NAMES as ROOM  # noqa: E402
from stage.mapping.fairies import NAMES as FAIRIES  # noqa: E402
from stage import engine as se  # noqa: E402
from stage import library as sl  # noqa: E402
from stage.clock import Clock  # noqa: E402

CLIP = {"id": "clip-a", "name": "Clip A", "beats": 4, "frames": 48, "fps": 24}
SENSES_DEFAULT = dict(voice=True, lyrics=False, room=True, pose=False, share_lyrics=False)     # settings.senses (stage.senses)
FEATURE_KEYS = ["level", "low", "mid", "high", "flux", "silence", "stale", "kick", "snare", "hat", "onset",
                "kick_n", "snare_n", "hat_n", "onset_n"] + [f"band{i}" for i in range(8)]


class FakeNow:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


class FakeAnalyzer:
    def __init__(self):
        self.f = {k: 0.0 for k in FEATURE_KEYS}

    def features(self):
        return dict(self.f)


def make_clip(root, slug, beats=4):
    p = lk_lib.clip_paths(root, slug)
    p.dir.mkdir(parents=True, exist_ok=True)
    p.video.write_bytes(b"not really a video")
    p.thumbnail.write_bytes(b"not really a jpeg")
    cid = str(uuid.uuid4())
    data = lk_sc.new_sidecar(video=p.video_name, width=64, height=48, fps={"num": 24, "den": 1}, frames=int(beats * 12),
                             beats=beats, codec="hap", tags=["x"], thumbnail=p.thumbnail_name, id=cid,
                             palette=["#112233"], provenance={"program": "loopkit.ingest", "source_name": None})
    lk_sc.save(p.sidecar, data)
    return cid


@pytest.fixture
def env(tmp_path):
    now = FakeNow()
    an = FakeAnalyzer()
    root = tmp_path / "lib"
    root.mkdir()
    eng = se.Engine(root, tmp_path / "state", analyzer=an, clock=Clock(bpm=120.0, now=now), now=now)
    eng.now, eng.an, eng.root, eng.tmp = now, an, root, tmp_path
    yield eng
    eng.close()


def run(eng, n=1, dt=1 / 60):
    plan = None
    for _ in range(n):
        eng.now.advance(dt)
        plan = eng.frame(dt)
    return plan


def send(eng, *cmds, frames=1):
    ids = [eng.submit(c) for c in cmds]
    run(eng, frames)
    return ids


def settle(eng):
    """Let the 100 ms structure rate limit pass, then run one frame."""
    eng.now.advance(0.11)
    eng.frame(0.0)


def comp(eng):
    settle(eng)
    return json.loads(eng.structure()[1])["comp"]


def load(eng, name):
    """show_load reads on the worker thread: wait for it, then let the render thread swap the show in."""
    cid = eng.submit(dict(cmd="show_load", name=name))
    run(eng)
    eng.flush()
    run(eng)
    return cid


def errors(eng):
    return eng.live()["errors"]


def slot_cell(eng, layer=0, col=0, clip=CLIP):
    send(eng, dict(cmd="slot_set", deck=0, layer=layer, column=col, clip=clip))


# ------------------------------------------------------------------ basics

def test_submit_returns_increasing_ids_and_never_raises(env):
    a = env.submit({"cmd": "tap"})
    b = env.submit("not a dict")
    c = env.submit(None)
    assert a < b < c
    run(env)
    assert {e["id"] for e in errors(env)} == {b, c}


def test_structural_command_changes_structure(env):
    rev0 = env.structure()[0]
    send(env, dict(cmd="layer_set", layer=0, name="Zed"))
    rev1, text = env.structure()
    assert rev1 > rev0
    assert json.loads(text)["comp"]["layers"][0]["name"] == "Zed"


def test_model_commands_round_trip(env):
    slot_cell(env)
    steps = [
        (dict(cmd="slot_opts", deck=0, layer=0, column=0, sync="half"),
         lambda c: c["decks"][0]["slots"]["0:0"]["sync"] == "half"),
        (dict(cmd="layer_set", layer=1, blend="screen", name="Back"),
         lambda c: c["layers"][1]["blend"] == "screen" and c["layers"][1]["name"] == "Back"),
        (dict(cmd="layer_add"), lambda c: len(c["layers"]) == 5),
        (dict(cmd="fx_add", target="layer/0", type="glow"), lambda c: len(c["layers"][0]["effects"]) == 1),
        (dict(cmd="driver_add", path="layer/0/opacity", spec=dict(kind="lfo")),
         lambda c: len(c["layers"][0]["params"]["opacity"]["drivers"]) == 1),
        (dict(cmd="deck_add"), lambda c: len(c["decks"]) == 2),
        (dict(cmd="deck_select", deck=1), lambda c: c["deck"] == 1),
        (dict(cmd="column_add", deck=0), lambda c: c["decks"][0]["columns"] == 9),
        (dict(cmd="slot_clear", deck=0, layer=0, column=0), lambda c: "0:0" not in c["decks"][0]["slots"]),
    ]
    for cmd, check in steps:
        send(env, cmd)
        assert check(comp(env)), cmd
    assert errors(env) == []


def test_undo_and_redo_change_revision(env):
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.2))
    send(env, dict(cmd="layer_set", layer=0, name="Zed"))
    settle(env)
    r_edit = env.structure()[0]
    send(env, dict(cmd="undo"))
    settle(env)
    r_undo = env.structure()[0]
    assert r_undo != r_edit and comp(env)["layers"][0]["name"] == "Layer 1"
    send(env, dict(cmd="redo"))
    settle(env)
    assert env.structure()[0] not in (r_edit, r_undo)
    assert comp(env)["layers"][0]["name"] == "Zed"


def test_slot_from_library(env):
    cid = make_clip(env.root, "neon-city")
    lib = sl.Library(env.root)
    lib.rescan()
    env.library = lib
    send(env, dict(cmd="slot_from_library", deck=0, layer=1, column=2, clip_id=cid))
    slot = comp(env)["decks"][0]["slots"]["1:2"]
    assert slot["clip"]["id"] == cid and slot["name"] == "Neon City"
    ids = send(env, dict(cmd="slot_from_library", deck=0, layer=1, column=3, clip_id="nope"))
    assert errors(env)[-1]["id"] == ids[0] and "clip" in errors(env)[-1]["error"]
    assert "1:3" not in comp(env)["decks"][0]["slots"]
    lib.close()


def test_slot_from_library_with_lazy_library(env):
    cid = make_clip(env.root, "lazy")
    sl.Library(env.root).rescan()
    send(env, dict(cmd="slot_from_library", deck=0, layer=0, column=0, clip_id=cid))
    assert "0:0" in comp(env)["decks"][0]["slots"]


def test_select_and_meters(env):
    slot_cell(env, layer=1, col=3)
    send(env, dict(cmd="driver_add", path="clip/0/1/3/speed", spec=dict(kind="lfo")),
         dict(cmd="fx_add", target="clip/0/1/3", type="glow"))
    send(env, dict(cmd="driver_add", path="clip/0/1/3/fx/0/amount", spec=dict(kind="lfo")),
         dict(cmd="driver_add", path="layer/1/opacity", spec=dict(kind="lfo")),
         dict(cmd="fx_add", target="layer/1", type="hue"))
    send(env, dict(cmd="driver_add", path="layer/1/fx/0/amount", spec=dict(kind="lfo")),
         dict(cmd="fx_select", target="layer/1", index=0, kind="luma"))
    send(env, dict(cmd="driver_add", path="layer/1/fx/0/sel/lo", spec=dict(kind="lfo")))
    assert env.live()["meters"] == {}                      # nothing selected yet: layer 0
    send(env, dict(cmd="select", layer=1, cell=[0, 1, 3]), frames=2)
    live = env.live()
    assert live["selected"] == {"layer": 1, "cell": [0, 1, 3]}
    assert set(live["meters"]) == {"layer/1/opacity", "layer/1/fx/0/amount", "layer/1/fx/0/sel/lo",
                                   "clip/0/1/3/speed", "clip/0/1/3/fx/0/amount"}
    send(env, dict(cmd="select", cell=None))
    assert env.live()["selected"] == {"layer": 1, "cell": None}
    assert set(env.live()["meters"]) == {"layer/1/opacity", "layer/1/fx/0/amount", "layer/1/fx/0/sel/lo"}


def test_select_rejects_bad_values(env):
    send(env, dict(cmd="select", layer=99), dict(cmd="select", cell=[0, 0]), dict(cmd="select", cell=[0, 0, 99]),
         dict(cmd="select", layer="a"))
    assert len(errors(env)) == 4
    assert env.live()["selected"] == {"layer": 0, "cell": None}


def test_kick_counter_drives_trigger_driver(env):
    send(env, dict(cmd="driver_add", path="layer/0/opacity", spec=dict(kind="trigger", source="kick")))
    run(env, 2)
    assert env.live()["meters"]["layer/0/opacity"][0] == pytest.approx(0.0, abs=1e-6)
    env.an.f["kick_n"] = 1.0
    run(env)
    assert env.live()["meters"]["layer/0/opacity"][0] > 0.9
    run(env, 60)
    assert env.live()["meters"]["layer/0/opacity"][0] < 0.5


# ------------------------------------------------------------------ transport and clock

def test_cue_column_go_bar_changes_playing(env):
    slot_cell(env, 0, 0)
    slot_cell(env, 1, 0)
    send(env, dict(cmd="cue_column", deck=0, column=0))
    assert set(env.live()["transport"]["cued"]) == {"0", "1"}
    send(env, dict(cmd="go", unit="bar"))
    t = env.live()["transport"]
    assert t["playing"] == {} and t["pending"] is not None and t["pending"]["beats_left"] > 0
    for _ in range(100):                                        # 1.67 s = 3.3 beats at 120 bpm: still waiting
        run(env)
    assert env.live()["transport"]["playing"] == {}
    for _ in range(40):                                         # past the bar line at 2.0 s
        run(env)
    t = env.live()["transport"]
    assert set(t["playing"]) == {"0", "1"} and t["pending"] is None and t["live_column"] == [0, 0]
    assert errors(env) == []


def test_launch_cell_stop_and_cancel(env):
    slot_cell(env, 0, 0)
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=2)
    assert "0" in env.live()["transport"]["playing"]
    send(env, dict(cmd="stop_layer", layer=0, unit="now"), frames=2)
    assert env.live()["transport"]["playing"] == {}
    send(env, dict(cmd="cue_cell", deck=0, layer=0, column=0))
    assert env.live()["transport"]["cued"] == {"0": [0, 0]}
    send(env, dict(cmd="cancel"))
    assert env.live()["transport"]["cued"] == {} and env.live()["transport"]["pending"] is None
    send(env, dict(cmd="go", unit="beat", transition=dict(kind="cut")))
    assert errors(env) == []


def test_clock_gestures(env):
    send(env, dict(cmd="bpm", value=100.0))
    assert env.live()["clock"]["bpm"] == pytest.approx(100.0)
    send(env, dict(cmd="half"))
    assert env.live()["clock"]["bpm"] == pytest.approx(50.0)
    send(env, dict(cmd="double"))
    assert env.live()["clock"]["bpm"] == pytest.approx(100.0)
    run(env, 30)
    assert env.live()["clock"]["beat"] > 0.5
    send(env, dict(cmd="resync"))
    assert env.live()["clock"]["beat"] < 0.1
    send(env, dict(cmd="nudge", rate=0.1))
    assert env.clock.nudge_rate == pytest.approx(0.1)
    env.submit(dict(cmd="tap"))
    run(env, 30)
    env.submit(dict(cmd="tap"))
    run(env)
    assert env.live()["clock"]["bpm"] == pytest.approx(120.0, rel=0.05)      # two taps 0.5 s apart
    assert errors(env) == []


def test_signals_merge_audio_and_clock(env):
    seen = {}
    real = env.transport.tick

    def spy(dt, clock, signals):
        seen.update(signals)
        seen["clock"] = clock
        return real(dt, clock, signals)
    env.transport.tick = spy
    env.an.f["low"] = 0.7
    run(env)
    assert seen["low"] == 0.7 and "beat_phase" in seen and "bar_phase" in seen and "kick_n" in seen
    assert set(seen["clock"]) >= {"beat", "bpm", "epoch"}


# ------------------------------------------------------------------ errors and limits

BAD = [
    dict(cmd="set", path="nope/0", value=1),
    dict(cmd="nonsense"),
    dict(cmd=5),
    dict(cmd="slot_set", deck=9, layer=0, column=0, clip=CLIP),
    dict(cmd="cue_column", deck=0, column=99),
    dict(cmd="go", unit="fortnight"),
    dict(cmd="go", unit=["bar"]),
    dict(cmd="launch_cell", deck=0, layer=99, column=0, unit="bar"),
    dict(cmd="stop_layer", layer="x", unit="bar"),
    dict(cmd="bpm", value="fast"),
    dict(cmd="nudge", rate=None),
    dict(cmd="slot_from_library", deck=0, layer=0, column=0, clip_id=7),
    dict(cmd="show_load", name="does-not-exist"),
    dict(cmd="show_save", name=""),
    dict(cmd="show_save"),
    {"no": "cmd"},
    dict(cmd="driver_add", path="layer/0/opacity", spec="junk"),
]


def test_bad_commands_make_error_entries_and_never_raise(env):
    ids = [env.submit(c) for c in BAD if c.get("cmd") != "show_load"]     # show_load fails later, on the worker
    run(env)
    errs = errors(env)
    assert len(errs) == 8                                       # only the last 8 are kept
    assert [e["id"] for e in errs] == ids[-8:]
    for e in errs:
        assert set(e) == {"id", "cmd", "error"} and isinstance(e["error"], str) and e["error"]


@pytest.mark.parametrize("cmd", BAD)
def test_each_bad_command_is_recorded(env, cmd):
    cid = env.submit(cmd)
    run(env)
    env.flush()
    run(env)
    assert [e["id"] for e in errors(env)] == [cid]


def test_frame_applies_at_most_64_commands(env):
    ids = [env.submit(dict(cmd="set", path="comp/macro0", value=i / 200)) for i in range(150)]
    run(env)
    assert env.pending() == 150 - 64
    run(env)
    assert env.pending() == 150 - 128
    run(env)
    assert env.pending() == 0
    assert ids == sorted(ids)
    last = env.live()["values"]["comp/macro0"]
    assert last == pytest.approx(149 / 200)                     # in order: the last one wins


def test_commands_apply_in_order(env):
    env.submit(dict(cmd="set", path="layer/0/opacity", value=0.9))
    env.submit(dict(cmd="set", path="layer/0/opacity", value=0.1))
    run(env)
    assert env.live()["values"]["layer/0/opacity"] == pytest.approx(0.1)


def test_queue_is_bounded(env):
    ids = [env.submit(dict(cmd="set", path="comp/master", value=0.5)) for _ in range(2100)]
    assert len(set(ids)) == 2100
    assert env.pending() == 2000
    run(env)
    assert any("full" in e["error"] for e in errors(env))
    for _ in range(40):
        run(env)
    assert env.pending() == 0


def test_error_list_keeps_last_eight_and_frame_survives_transport_failure(env):
    env.transport.tick = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    run(env)
    assert env.live()["errors"][-1]["cmd"] == "frame"


def test_threads_submit_while_frames_run(env):
    stop = time.time() + 1.0
    seen_ids, problems = [[], []], []

    def producer(k):
        try:
            i = 0
            while time.time() < stop:
                seen_ids[k].append(env.submit(dict(cmd="set", path="comp/macro1", value=(i % 100) / 100)))
                if i % 7 == 0:
                    env.submit(dict(cmd="bogus"))
                i += 1
                time.sleep(0.0005)
        except Exception as ex:                                  # pragma: no cover
            problems.append(ex)

    def renderer():
        try:
            while time.time() < stop:
                env.now.advance(1 / 60)
                env.frame(1 / 60)
                env.live(), env.structure()
                time.sleep(0.002)
        except Exception as ex:                                  # pragma: no cover
            problems.append(ex)

    ts = [threading.Thread(target=producer, args=(0,)), threading.Thread(target=producer, args=(1,)),
          threading.Thread(target=renderer)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert problems == []
    allids = seen_ids[0] + seen_ids[1]
    assert len(allids) == len(set(allids)) > 100
    for _ in range(100):
        run(env)
    assert env.pending() == 0


# ------------------------------------------------------------------ live packet and structure

def test_live_packet_shape_and_size(env):
    for layer in range(4):
        for col in range(8):
            slot_cell(env, layer, col, dict(CLIP, id=f"clip-{layer}-{col}", name=f"Clip {layer} {col}"))
    for i in range(4):
        send(env, dict(cmd="driver_add", path="layer/0/opacity", spec=dict(kind="lfo")))
        send(env, dict(cmd="fx_add", target="layer/0", type="glow"))
        send(env, dict(cmd="driver_add", path=f"layer/0/fx/{i}/amount", spec=dict(kind="lfo")))
    send(env, dict(cmd="select", layer=0, cell=[0, 0, 0]))
    for p in ("speed", "scale", "x", "y"):
        send(env, dict(cmd="driver_add", path=f"clip/0/0/0/{p}", spec=dict(kind="audio", source="low")))
    send(env, dict(cmd="show_save", name="big"), *[dict(cmd="bogus") for _ in range(8)])
    live = env.live()
    text = json.dumps(live)
    assert len(text.encode()) < 16 * 1024
    assert {"revision", "clock", "audio", "transport", "meters", "values", "selected", "errors", "show", "fps",
            "adjust", "values_next"} <= set(live)
    assert set(live["clock"]) == {"bpm", "beat", "beat_phase", "bar_phase", "phrase_phase", "source", "paused"}
    assert {"level", "low", "mid", "high", "bands", "kick", "snare", "hat", "stale", "silence"} <= set(live["audio"])
    assert len(live["audio"]["bands"]) == 8
    assert set(live["transport"]) >= {"playing", "pending", "cued", "live_column"}
    assert live["show"] == {"name": "big", "dirty": False}
    assert all(isinstance(v, float) for v in live["values"].values())


def test_structure_text_matches_live_revision(env):
    slot_cell(env)
    rev, text = env.structure()
    data = json.loads(text)
    assert data["revision"] == rev == env.live()["revision"]
    assert data["comp"]["format"] == "stage-comp" and data["comp"]["layers"] and "meta" in data
    assert env.structure() == (rev, text)
    assert env.structure()[1] is text                           # cached, not rebuilt


def test_structure_not_rebuilt_without_change(env):
    _, text = env.structure()
    run(env, 5)
    assert env.structure()[1] is text


def test_fps_is_smoothed_from_injected_now(env):
    run(env, 120, dt=1 / 50)
    assert env.live()["fps"] == pytest.approx(50.0, rel=0.05)
    run(env, 200, dt=1 / 20)
    assert env.live()["fps"] == pytest.approx(20.0, rel=0.1)


def test_frame_returns_transport_plan(env):
    plan = run(env)
    assert set(plan) >= {"beat", "master", "layers", "preview"} and len(plan["layers"]) == 4


# ------------------------------------------------------------------ show files

def shows_dir(env):
    return env.tmp / "state" / "shows"


def test_show_save_load_new(env):
    slot_cell(env)
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.33))
    assert env.live()["show"] == {"name": None, "dirty": True}
    send(env, dict(cmd="show_save", name="My Show"))
    env.flush()
    path = shows_dir(env) / "my-show.json"
    assert path.exists()
    assert json.loads(path.read_text("utf-8"))["format"] == "stage-comp"
    assert env.live()["show"] == {"name": "my-show", "dirty": False}
    settle(env)
    assert "my-show" in json.loads(env.structure()[1])["meta"]["shows"]
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.9))
    assert env.live()["show"]["dirty"] is True
    rev = env.structure()[0]
    load(env, "My Show")
    assert env.live()["values"]["layer/0/opacity"] == pytest.approx(0.33)
    settle(env)
    assert env.structure()[0] != rev and env.live()["show"] == {"name": "my-show", "dirty": False}
    send(env, dict(cmd="show_new"))
    c = comp(env)
    assert len(c["layers"]) == 4 and c["decks"][0]["columns"] == 8 and c["decks"][0]["slots"] == {}
    assert env.live()["show"] == {"name": None, "dirty": False}
    assert errors(env) == []


def test_show_new_and_load_change_revision_even_when_comp_revision_repeats(env):
    send(env, dict(cmd="show_save", name="a"))
    env.flush()
    seen = {env.structure()[0]}
    for step in (lambda: load(env, "a"), lambda: send(env, dict(cmd="show_new")), lambda: load(env, "a")):
        step()
        settle(env)
        r = env.structure()[0]
        assert r not in seen
        seen.add(r)


def test_show_load_resets_transport(env):
    slot_cell(env)
    send(env, dict(cmd="show_save", name="t"))
    env.flush()
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=3)
    send(env, dict(cmd="cue_cell", deck=0, layer=0, column=0))
    assert env.live()["transport"]["playing"]
    load(env, "t")
    run(env, 2)
    t = env.live()["transport"]
    assert t["playing"] == {} and t["cued"] == {} and t["pending"] is None


def test_show_names_are_sanitised(env):
    for name in ("../../evil", "a/b\\c:d", "CON", "  spaced  name  ", "x" * 300, "☃ snow"):
        send(env, dict(cmd="show_save", name=name))
    env.flush()
    files = sorted(p.name for p in shows_dir(env).iterdir())
    assert all(f.endswith(".json") for f in files) and len(files) == 6
    assert all(set(f[:-5]) <= set("abcdefghijklmnopqrstuvwxyz0123456789-_") for f in files)
    assert all(len(f) <= 60 for f in files)
    assert not any(p.name not in ("shows", "autosave.json") for p in (env.tmp / "state").iterdir() if p.name.endswith(".json"))
    assert not (env.tmp / "evil.json").exists() and not (env.tmp.parent / "evil.json").exists()
    assert errors(env) == []


def test_corrupt_show_file_is_an_error_and_leaves_composition(env):
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.25))
    shows_dir(env).mkdir(parents=True, exist_ok=True)
    (shows_dir(env) / "bad.json").write_text("{ not json", "utf-8")
    (shows_dir(env) / "list.json").write_text("[1, 2]", "utf-8")
    (shows_dir(env) / "other.json").write_text(json.dumps({"format": "something-else", "version": 1}), "utf-8")
    (shows_dir(env) / "future.json").write_text(json.dumps({"format": "stage-comp", "version": 99}), "utf-8")
    (shows_dir(env) / "binary.json").write_bytes(b"\xff\xfe\x00junk")
    rev = env.structure()[0]
    for name in ("bad", "list", "other", "future", "binary"):
        cid = load(env, name)
        assert errors(env)[-1]["id"] == cid, name
        assert env.live()["values"]["layer/0/opacity"] == pytest.approx(0.25)
    assert env.structure()[0] == rev
    assert "newer" in [e for e in errors(env) if "newer" in e["error"]][0]["error"]


# ------------------------------------------------------------------ autosave

def test_autosave_and_restore_across_engines(env):
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.61))
    slot_cell(env, 2, 5)
    env.flush()
    auto = env.tmp / "state" / "autosave.json"
    assert auto.exists()
    first = auto.read_text("utf-8")
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.62))      # within 5 s: not written yet
    env.flush()
    assert auto.read_text("utf-8") == first
    run(env, 6, dt=1.0)
    env.flush()
    assert auto.read_text("utf-8") != first
    now2 = FakeNow()
    eng2 = se.Engine(env.root, env.tmp / "state", analyzer=FakeAnalyzer(), clock=Clock(now=now2), now=now2)
    try:
        c = json.loads(eng2.structure()[1])["comp"]
        assert c["layers"][0]["params"]["opacity"]["base"] == pytest.approx(0.62)
        assert "2:5" in c["decks"][0]["slots"]
        assert eng2.live()["show"]["dirty"] is True
        assert eng2.live()["errors"] == []
    finally:
        eng2.close()


def test_autosave_remembers_show_name(env):
    send(env, dict(cmd="show_save", name="gig"))
    env.flush()
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.5))
    run(env, 6, dt=1.0)
    env.flush()
    now2 = FakeNow()
    eng2 = se.Engine(env.root, env.tmp / "state", analyzer=FakeAnalyzer(), clock=Clock(now=now2), now=now2)
    try:
        assert eng2.live()["show"] == {"name": "gig", "dirty": True}
    finally:
        eng2.close()


def test_close_writes_pending_autosave(env):
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.11))
    env.flush()
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.12))
    env.close()
    data = json.loads((env.tmp / "state" / "autosave.json").read_text("utf-8"))
    assert data["layers"][0]["params"]["opacity"]["base"] == pytest.approx(0.12)


def test_corrupt_autosave_starts_fresh_with_error(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "autosave.json").write_text("{{{{", "utf-8")
    now = FakeNow()
    eng = se.Engine(tmp_path, tmp_path / "state", analyzer=FakeAnalyzer(), clock=Clock(now=now), now=now)
    try:
        assert len(json.loads(eng.structure()[1])["comp"]["layers"]) == 4
        assert eng.live()["errors"] and eng.live()["errors"][0]["cmd"] == "restore"
    finally:
        eng.close()


def test_no_file_writes_on_the_render_thread(env, monkeypatch):
    names = []
    real = se.os.replace

    def spy(a, b):
        names.append(threading.current_thread().name)
        return real(a, b)
    monkeypatch.setattr(se.os, "replace", spy)
    send(env, dict(cmd="show_save", name="thr"))
    env.flush()
    assert names and threading.current_thread().name not in names


def test_default_analyzer_does_not_open_a_device(tmp_path):
    now = FakeNow()
    eng = se.Engine(tmp_path, tmp_path / "state", now=now)
    try:
        eng.now = now
        run(eng, 3)
        assert "level" in eng.live()["audio"]
    finally:
        eng.close()


# ------------------------------------------------------------------ values, structure rate limit (finding 1)

def spy_structure(eng):
    calls = []
    real = eng._publish_structure

    def spy():
        calls.append(eng.now())
        return real()
    eng._publish_structure = spy
    return calls


def test_plain_set_does_not_change_the_structure_revision(env):
    rev, text = env.structure()
    calls = spy_structure(env)
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.4), dict(cmd="set", path="comp/master", value=0.5))
    settle(env)
    assert env.structure() == (rev, text) and calls == []
    assert env.live()["revision"] == rev and env.live()["values"]["layer/0/opacity"] == pytest.approx(0.4)
    assert env.live()["show"]["dirty"] is True                  # the edit still counts as unsaved work


def test_live_values_cover_comp_layers_and_the_selected_layer_and_clip(env):
    slot_cell(env, layer=1, col=3)
    send(env, dict(cmd="fx_add", target="layer/1", type="glow"), dict(cmd="fx_add", target="layer/1", type="hue"),
         dict(cmd="fx_select", target="layer/1", index=0, kind="luma"), dict(cmd="fx_add", target="clip/0/1/3", type="glow"))
    send(env, dict(cmd="set", path="comp/macro3", value=0.7), dict(cmd="set", path="layer/2/opacity", value=0.25),
         dict(cmd="set", path="layer/1/fx/0/sel/lo", value=0.3), dict(cmd="set", path="clip/0/1/3/speed", value=0.6))
    base = set(env.live()["values"])
    assert base >= {"comp/master", "comp/crossfade"} | {f"comp/macro{i}" for i in range(8)}
    assert {f"layer/{i}/opacity" for i in range(4)} <= base
    assert not any(k.startswith(("layer/1/fx", "clip/")) for k in base)      # not selected yet
    send(env, dict(cmd="select", layer=1, cell=[0, 1, 3]))

    def paths(prefix, o):
        out = {f"{prefix}/{n}" for n in o["params"]}
        if "selection" in o:
            out |= {f"{prefix}/sel/{n}" for n in o["selection"]["params"]}
        for j, e in enumerate(o["effects"]):
            out |= {f"{prefix}/fx/{j}/{n}" for n in e["params"]} | {f"{prefix}/fx/{j}/sel/{n}" for n in e["selection"]["params"]}
        return out
    settle(env)
    c = json.loads(env.structure()[1])["comp"]
    want = ({"comp/master", "comp/crossfade"} | {f"comp/macro{i}" for i in range(8)} | {f"comp/{n}" for n in (*ROOM, *FAIRIES)} | {f"layer/{i}/opacity" for i in range(4)}
            | paths("layer/1", c["layers"][1]) | paths("clip/0/1/3", c["decks"][0]["slots"]["1:3"]))
    assert set(env.live()["values"]) == want
    v = env.live()["values"]
    assert v["comp/macro3"] == pytest.approx(0.7) and v["layer/2/opacity"] == pytest.approx(0.25)
    assert v["layer/1/fx/0/sel/lo"] == pytest.approx(0.3) and v["clip/0/1/3/speed"] == pytest.approx(0.6)
    send(env, dict(cmd="select", cell=None))
    assert not any(k.startswith("clip/") for k in env.live()["values"])


def test_live_values_are_reused_until_a_value_or_the_selection_changes(env):
    send(env, dict(cmd="set", path="comp/master", value=0.5))
    first = env.live()["values"]
    run(env, 5)
    assert env.live()["values"] is first
    send(env, dict(cmd="set", path="comp/master", value=0.6))
    second = env.live()["values"]
    assert second is not first and second["comp/master"] == pytest.approx(0.6) and first["comp/master"] == pytest.approx(0.5)
    run(env, 2)
    assert env.live()["values"] is second
    send(env, dict(cmd="select", layer=2))
    assert env.live()["values"] is not second
    third = env.live()["values"]
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.5))
    fourth = env.live()["values"]
    send(env, dict(cmd="undo"))
    assert env.live()["values"] is not fourth and env.live()["values"]["layer/0/opacity"] == pytest.approx(1.0)


def test_structure_is_rebuilt_at_most_every_100ms_and_once_per_frame(env):
    calls = spy_structure(env)
    for i in range(30):                                          # 0.5 s of structural edits, one a frame
        send(env, dict(cmd="layer_set", layer=0, name=f"N{i}"))
    assert 1 <= len(calls) <= 6
    assert all(b - a >= 0.1 - 1e-9 for a, b in zip(calls, calls[1:]))
    stale_rev, stale = env.structure()
    assert stale_rev == env.structure()[0] and json.loads(stale)["comp"]["layers"][0]["name"] != "N29"
    settle(env)
    assert json.loads(env.structure()[1])["comp"]["layers"][0]["name"] == "N29"
    assert env.live()["revision"] == env.structure()[0]
    n = len(calls)
    run(env, 10)
    assert len(calls) == n                                       # clean again: nothing more is built


def test_fader_drag_never_builds_the_structure_and_frames_stay_cheap(tmp_path):
    from stage import model as md
    now = FakeNow()
    eng = se.Engine(tmp_path, tmp_path / "state", analyzer=FakeAnalyzer(), clock=Clock(bpm=120.0, now=now), now=now)
    try:
        c = md.Composition.new(16, 32)
        for l in range(16):
            for col in range(32):
                c.apply(dict(cmd="slot_set", deck=0, layer=l, column=col, clip=dict(CLIP, id=f"c{l}-{col}")))
        for _ in range(4):
            c.apply(dict(cmd="fx_add", target="layer/0", type="glow"))
        eng._swap(c, None, False)
        eng.submit(dict(cmd="select", layer=0))
        now.advance(0.2)
        eng.frame(1 / 60)
        calls = spy_structure(eng)
        eng.now = now
        times = []
        for i in range(600):
            now.advance(1 / 60)
            if i % 2 == 0:
                eng.submit(dict(cmd="set", path="layer/0/opacity", value=(i % 100) / 100, g=1))
            t0 = time.perf_counter()
            eng.frame(1 / 60)
            times.append(time.perf_counter() - t0)
        assert calls == []
        assert sum(times) / len(times) < 0.006, sum(times) / len(times)
        assert len(json.dumps(eng.live()).encode()) < 16 * 1024
        assert len(eng.live()["values"]) > 30
    finally:
        eng.close()


# ------------------------------------------------------------------ file and SQLite work off the render thread (finding 6)

def test_show_load_reads_parses_and_validates_on_the_worker_thread(env, monkeypatch):
    slot_cell(env)
    send(env, dict(cmd="show_save", name="w"))
    env.flush()
    seen = {}
    real_read, real_from = se.Engine._read_comp, se._md.Composition.from_json

    def read(self, path):
        seen["read"] = threading.current_thread().name
        return real_read(self, path)

    def from_json(data):
        seen["from_json"] = threading.current_thread().name
        return real_from(data)
    monkeypatch.setattr(se.Engine, "_read_comp", read)
    monkeypatch.setattr(se._md.Composition, "from_json", staticmethod(from_json))
    me = threading.current_thread().name
    send(env, dict(cmd="show_new"))
    env.submit(dict(cmd="show_load", name="w"))
    run(env)                                                    # the render thread only queues the job
    assert env.comp.decks[0].slots == {} or "read" in seen
    env.flush()
    run(env)
    assert seen["read"] != me and seen["from_json"] != me
    assert (0, 0) in env.comp.decks[0].slots


def test_show_files_over_4_mb_are_refused(env):
    assert se.MAX_FILE_BYTES == 4 * 1024 * 1024
    shows_dir(env).mkdir(parents=True, exist_ok=True)
    data = json.dumps({"format": "stage-comp", "version": 1, "pad": "x" * (4 * 1024 * 1024 + 10)})
    (shows_dir(env) / "huge.json").write_text(data, "utf-8")
    cid = load(env, "huge")
    assert errors(env)[-1]["id"] == cid and "large" in errors(env)[-1]["error"]


class CountingLibrary:
    """A library whose lookups record the thread they ran on."""

    def __init__(self, real):
        self.real, self.threads = real, []

    def get(self, clip_id):
        self.threads.append(threading.current_thread().name)
        return self.real.get(clip_id)


def test_slot_from_library_is_resolved_on_the_submitting_thread(env):
    cid = make_clip(env.root, "neon-city")
    real = sl.Library(env.root)
    real.rescan()
    env.library = lib = CountingLibrary(real)
    me = threading.current_thread().name
    box = {}
    t = threading.Thread(target=lambda: box.update(id=env.submit(dict(cmd="slot_from_library", deck=0, layer=1, column=2, clip_id=cid, g=7))),
                         name="http-thread")
    t.start()
    t.join()
    assert lib.threads == ["http-thread"]
    assert env.clip_paths[cid].endswith("neon-city.mov")
    send(env, dict(cmd="noop-to-run-a-frame"))
    assert lib.threads == ["http-thread"] and me not in lib.threads        # the frame did not ask the library
    assert comp(env)["decks"][0]["slots"]["1:2"]["clip"]["id"] == cid
    real.close()


def test_slot_from_library_unknown_clip_is_an_error_with_the_original_name(env):
    real = sl.Library(env.root)
    env.library = real
    ids = send(env, dict(cmd="slot_from_library", deck=0, layer=1, column=3, clip_id="nope"),
               dict(cmd="slot_from_library", deck=0, layer=1, column=3, clip_id=7))
    errs = errors(env)
    assert [e["id"] for e in errs] == ids and all(e["cmd"] == "slot_from_library" for e in errs)
    assert "1:3" not in comp(env)["decks"][0]["slots"]
    real.close()


def test_slot_set_error_from_a_library_clip_keeps_the_library_command_name(env):
    cid = make_clip(env.root, "neon-city")
    env.library = real = sl.Library(env.root)
    real.rescan()
    (i,) = send(env, dict(cmd="slot_from_library", deck=9, layer=0, column=0, clip_id=cid))
    assert errors(env)[-1]["id"] == i and errors(env)[-1]["cmd"] == "slot_from_library"
    real.close()


def test_show_load_fills_clip_paths_for_every_slot_on_the_worker(env):
    a, b = make_clip(env.root, "one"), make_clip(env.root, "two")
    env.library = real = CountingLibrary(sl.Library(env.root))
    real.real.rescan()
    for i, cid in enumerate((a, b)):
        send(env, dict(cmd="slot_set", deck=0, layer=i, column=0, clip=dict(CLIP, id=cid)))
    env.flush()
    send(env, dict(cmd="show_save", name="p"))
    env.flush()
    env.clip_paths.clear()
    real.threads.clear()
    load(env, "p")
    assert set(env.clip_paths) == {a, b} and set(real.threads) == {"stage-engine-files"}
    real.real.close()


def test_unknown_clip_path_is_retried_later_not_cached(env):
    env.library = real = sl.Library(env.root)
    real.rescan()
    assert env.clip_paths.get("late") is None
    cid = make_clip(env.root, "late-clip")
    real.rescan()
    env.request_path(cid)
    env.flush()
    assert env.clip_paths[cid].endswith("late-clip.mov")
    env.request_path("ghost")                                  # not in the library: nothing is stored
    env.flush()
    assert "ghost" not in env.clip_paths
    real.close()


# ------------------------------------------------------------------ tap tempo with client timestamps (finding 8)

def tap_bpm(jitter, own=True, seed=1, n=16, bpm=128.0, with_t=True, frame=1 / 60):
    import random
    rng = random.Random(seed)
    now = FakeNow()
    tmp = Path(tempfile.mkdtemp())
    eng = se.Engine(tmp, tmp / "state", analyzer=FakeAnalyzer(), now=now)
    try:
        iv, client_epoch = 60.0 / bpm, 5000.0
        start = now()
        taps = [(start + 0.3 + k * iv) for k in range(n)]              # true tap moments in engine time
        arrivals = sorted((t + 0.05 + rng.uniform(-jitter, jitter), t) for t in taps)
        i = 0
        end = taps[-1] + 0.5
        while now() < end:
            now.advance(frame)
            while i < len(arrivals) and arrivals[i][0] <= now():
                # the arrival happens at its own time: the fake clock is moved there for submit()
                saved = now.t
                now.t = arrivals[i][0]
                cmd = dict(cmd="tap")
                if with_t:
                    cmd["t"] = (arrivals[i][1] - start + client_epoch) * 1000.0
                eng.submit(cmd)
                now.t = saved
                i += 1
            eng.frame(frame)
        return eng.live()["clock"]["bpm"]
    finally:
        eng.close()


def test_tap_with_client_time_removes_arrival_jitter():
    errs_t = [abs(tap_bpm(0.04, seed=s) - 128.0) for s in range(12)]
    errs_plain = [abs(tap_bpm(0.04, seed=s, with_t=False) - 128.0) for s in range(12)]
    assert max(errs_t) < 0.5, errs_t
    assert sum(errs_t) < sum(errs_plain)


def test_tap_without_t_behaves_as_before(env):
    env.submit(dict(cmd="tap"))
    run(env, 30)
    env.submit(dict(cmd="tap"))
    run(env)
    assert env.live()["clock"]["bpm"] == pytest.approx(120.0, rel=0.05)


def test_tap_with_a_bad_t_falls_back_to_arrival_and_never_raises(env):
    for t in ("x", None, float("nan"), True, 1e300, [1]):
        env.submit(dict(cmd="tap", t=t))
        run(env, 3)
    assert errors(env) == []


def test_tap_offset_restarts_after_a_pause(env):
    env.submit(dict(cmd="tap", t=1000.0))
    run(env, 5)
    assert env._tap_off is not None
    first = env._tap_off
    env.now.advance(5.0)
    env.submit(dict(cmd="tap", t=1000.0 + 90000.0))             # the client clock restarted far away: a new run
    run(env)
    assert env._tap_off != first


# ------------------------------------------------------------------ second review (neon): B1, H3, H4, H5, H7, H8, M3, M4, M10, L4, L7

def test_b1_clips_unknown_at_first_are_resolved_later_without_a_restart(env):
    """A clip in the restored show that the library had not scanned yet is found once the scan is done."""
    cid = str(uuid.uuid4())
    lib = sl.Library(env.root)                                   # empty index: the scan has not run
    env.library = lib
    send(env, dict(cmd="slot_set", deck=0, layer=0, column=0, clip=dict(CLIP, id=cid)))
    env.flush()
    assert cid not in env.clip_paths
    p = lk_lib.clip_paths(env.root, "late")
    p.dir.mkdir(parents=True, exist_ok=True)
    p.video.write_bytes(b"x")
    data = lk_sc.new_sidecar(video=p.video_name, width=64, height=48, fps={"num": 24, "den": 1}, frames=48, beats=4,
                             codec="hap", id=cid, provenance={"program": "loopkit.ingest", "source_name": None})
    lk_sc.save(p.sidecar, data)
    lib.rescan()
    changed = []
    env.on_paths_changed = lambda: changed.append(threading.current_thread().name)
    env.refresh_paths()
    env.flush()
    assert env.clip_paths[cid].endswith("late.mov") and changed == ["stage-engine-files"]
    env.refresh_paths()                                          # nothing new: the callback is not repeated
    env.flush()
    assert len(changed) == 1
    lib.close()


def test_h3_a_show_new_or_a_second_load_issued_during_a_load_wins(env, monkeypatch):
    slot_cell(env)
    send(env, dict(cmd="show_save", name="old"))
    env.flush()
    send(env, dict(cmd="show_new"))
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.5))
    send(env, dict(cmd="show_save", name="other"))
    env.flush()
    gate = threading.Event()
    real = se.Engine._read_comp

    def slow(self, path):
        if path.stem == "old":
            gate.wait(5)
        return real(self, path)
    monkeypatch.setattr(se.Engine, "_read_comp", slow)
    env.submit(dict(cmd="show_load", name="old"))
    run(env)
    env.submit(dict(cmd="show_new"))
    run(env)
    gate.set()
    env.flush()
    run(env, 2)
    assert env.live()["show"] == {"name": None, "dirty": False} and comp(env)["decks"][0]["slots"] == {}
    gate.clear()
    env.submit(dict(cmd="show_load", name="old"))
    run(env)
    env.submit(dict(cmd="show_load", name="other"))
    run(env)
    gate.set()
    env.flush()
    run(env, 2)
    assert env.live()["show"]["name"] == "other"


def test_h4_an_unreadable_autosave_is_moved_aside_not_overwritten(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    original = json.dumps({"format": "stage-comp", "version": 99, "precious": True})
    (state / "autosave.json").write_text(original, "utf-8")
    now = FakeNow()
    eng = se.Engine(tmp_path, state, analyzer=FakeAnalyzer(), clock=Clock(now=now), now=now)
    try:
        err = [e for e in eng.live()["errors"] if e["cmd"] == "restore"]
        assert err and "moved aside" in err[0]["error"]
        aside = [p for p in state.iterdir() if p.name.startswith("autosave.json.bak-")]
        assert len(aside) == 1 and aside[0].read_text("utf-8") == original
        eng.submit(dict(cmd="set", path="layer/0/opacity", value=0.5))
        now.advance(6.0)
        eng.frame(1 / 60)
        eng.flush()
        assert json.loads((state / "autosave.json").read_text("utf-8"))["version"] == 1
        assert aside[0].read_text("utf-8") == original
    finally:
        eng.close()


def test_h5_a_failed_autosave_is_retried_at_the_next_interval_and_on_close(env, monkeypatch):
    real = se.os.replace
    fail = [True]

    def flaky(a, b):
        if fail[0]:
            raise OSError("locked")
        return real(a, b)
    monkeypatch.setattr(se.os, "replace", flaky)
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.3))
    env.flush()
    auto = env.tmp / "state" / "autosave.json"
    assert not auto.exists() and env.live()["show"]["dirty"] is True
    fail[0] = False
    run(env, 2)
    assert env.flush() and not auto.exists()                     # not due yet
    run(env, 6, dt=1.0)
    env.flush()
    assert auto.exists()
    # and on close
    fail[0] = True
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.4))
    run(env, 6, dt=1.0)
    env.flush()
    fail[0] = False
    env.close()
    assert json.loads(auto.read_text("utf-8"))["layers"][0]["params"]["opacity"]["base"] == pytest.approx(0.4)


def test_h5_a_failed_show_save_is_not_listed(env, monkeypatch):
    real = se.os.replace
    monkeypatch.setattr(se.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("disk full")))
    (cid,) = send(env, dict(cmd="show_save", name="ghost"))
    env.flush()
    run(env)
    settle(env)
    assert "ghost" not in json.loads(env.structure()[1])["meta"]["shows"]
    assert any(e["cmd"] == "show_save" for e in errors(env))
    monkeypatch.setattr(se.os, "replace", real)
    send(env, dict(cmd="show_save", name="real"))
    env.flush()
    settle(env)
    assert "real" in json.loads(env.structure()[1])["meta"]["shows"]


def test_h7_comp_controls_with_drivers_have_meters(env):
    send(env, dict(cmd="driver_add", path="comp/master", spec=dict(kind="lfo")),
         dict(cmd="driver_add", path="comp/crossfade", spec=dict(kind="lfo")),
         dict(cmd="driver_add", path="comp/macro2", spec=dict(kind="lfo")),
         dict(cmd="driver_add", path="layer/0/opacity", spec=dict(kind="lfo")), frames=2)
    assert set(env.live()["meters"]) == {"comp/master", "comp/crossfade", "comp/macro2", "layer/0/opacity"}
    assert errors(env) == []


def test_h8_selection_follows_layers_and_slots_through_removal_move_and_undo(env):
    slot_cell(env, layer=3, col=7)
    send(env, dict(cmd="select", layer=3, cell=[0, 3, 7]))
    assert env.live()["selected"] == {"layer": 3, "cell": [0, 3, 7]}
    send(env, dict(cmd="layer_remove", layer=0))
    assert env.live()["selected"] == {"layer": 2, "cell": [0, 2, 7]}      # same layer, same clip, new index
    send(env, dict(cmd="column_add", deck=0), dict(cmd="column_remove", deck=0, column=0))
    assert env.live()["selected"] == {"layer": 2, "cell": [0, 2, 6]}
    send(env, dict(cmd="layer_move", layer=2, to=0))
    assert env.live()["selected"] == {"layer": 0, "cell": [0, 0, 6]}
    send(env, dict(cmd="slot_clear", deck=0, layer=0, column=6))
    assert env.live()["selected"]["cell"] is None and env.live()["selected"]["layer"] == 0
    send(env, dict(cmd="undo"))
    assert env.live()["selected"]["cell"] == [0, 0, 6]           # review L1: undo brings the same slot (same uid) back
    send(env, dict(cmd="layer_remove", layer=0))
    sel = env.live()["selected"]
    assert sel["layer"] is None and sel["cell"] is None
    assert env.live()["meters"] == {} and not any(k.startswith(("layer/", "clip/")) and k.count("/") > 2 for k in env.live()["values"])


def test_m3_a_client_that_is_behind_gets_a_structure_with_current_values(env):
    send(env, dict(cmd="set", path="comp/master", value=0.25), dict(cmd="set", path="layer/0/opacity", value=0.4))
    settle(env)
    stale = json.loads(env.structure()[1])["comp"]["params"]["master"]["base"]
    assert stale == pytest.approx(1.0)                           # a plain set does not rebuild by itself
    rev = env.structure()[0]
    env.want_fresh_structure()                                    # a client asked for the full structure
    settle(env)
    rev2, text = env.structure()
    assert rev2 > rev and json.loads(text)["comp"]["params"]["master"]["base"] == pytest.approx(0.25)
    env.want_fresh_structure()                                    # nothing changed since: no rebuild, no new revision
    settle(env)
    assert env.structure()[0] == rev2


def test_m4_bookkeeping_is_bounded_and_autosaves_coalesce(env):
    for i in range(3000):
        env.request_path(f"ghost-{i}")
    assert len(env._paths_tried) <= se.PATHS_TRIED_MAX
    env.flush()
    gate = threading.Event()
    env._post_job(lambda: gate.wait(5))                           # a stalled disk
    for i in range(20):
        env._edit += 1
        env._autosave()
    assert env._wq.qsize() <= 2
    gate.set()
    env.flush()


def test_m10_close_releases_a_library_the_engine_made_itself(tmp_path):
    now = FakeNow()
    eng = se.Engine(tmp_path, tmp_path / "state", analyzer=FakeAnalyzer(), clock=Clock(now=now), now=now)
    lib = eng._get_library()
    eng.close()
    assert lib._closed is True
    eng.close()
    eng._post_job(lambda: None)                                   # after close: dropped, no new thread, no error


def test_m10_an_injected_library_is_left_open(env):
    lib = sl.Library(env.root)
    env.library = lib
    env._own_library = False
    env.close()
    assert lib._closed is False
    lib.close()


def test_l4_only_loadable_show_names_are_listed(env):
    shows_dir(env).mkdir(parents=True, exist_ok=True)
    for n in ("My Show", "Gig", "ok-name", "x_1"):
        (shows_dir(env) / f"{n}.json").write_text("{}", "utf-8")
    env._scan_shows()
    assert env._shows == {"ok-name", "x_1"}


def test_l7_cancel_really_clears_the_cue(env):
    slot_cell(env, 0, 0)
    send(env, dict(cmd="cue_cell", deck=0, layer=0, column=0))
    assert env.live()["transport"]["cued"] == {"0": [0, 0]}
    send(env, dict(cmd="cancel"))
    assert env.live()["transport"]["cued"] == {} and env.live()["transport"]["pending"] is None


def test_cue_only_and_uncue_reach_the_transport(env):
    slot_cell(env, 0, 0)
    slot_cell(env, 1, 0)
    send(env, dict(cmd="cue_only", deck=0, layer=1, column=0))
    t = env.live()["transport"]
    assert t["cued"] == {"1": [0, 0]} and 0 in t["cued_stops"]
    send(env, dict(cmd="uncue", layer=0))
    t = env.live()["transport"]
    assert t["cued"] == {"1": [0, 0]} and 0 not in t["cued_stops"]
    assert errors(env) == []


# ------------------------------------------------------------------ motions

def test_motion_commands_reach_the_model_the_structure_the_values_and_the_plan(env):
    slot_cell(env)
    send(env, dict(cmd="select", cell=[0, 0, 0]),
         dict(cmd="slot_motion", deck=0, layer=0, column=0, kind="approach"),
         dict(cmd="set", path="clip/0/0/0/motion/speed", value=2.0),
         dict(cmd="driver_add", path="clip/0/0/0/motion/size", spec=dict(kind="lfo")))
    assert not env.live()["errors"]
    slot = comp(env)["decks"][0]["slots"]["0:0"]
    assert slot["motion"]["kind"] == "approach" and slot["motion"]["params"]["speed"]["base"] == 2.0
    live = env.live()
    assert live["values"]["clip/0/0/0/motion/speed"] == 2.0 and "clip/0/0/0/motion/far_fade" in live["values"]
    assert "clip/0/0/0/motion/size" in live["meters"]
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=2)
    plan = run(env, 3)
    m = plan["layers"][0]["draws"][0]["motion"]
    assert m["kind"] == "approach" and m["values"]["speed"] == 2.0 and m["phase"] > 0.0
    send(env, dict(cmd="slot_motion", deck=0, layer=0, column=0, kind="bogus"))
    assert env.live()["errors"][-1]["cmd"] == "slot_motion"


# ------------------------------------------------------------------ adjust target: LIVE or NEXT

def playing(env):
    """Two clips on layer 0 (columns 0 and 1), column 0 playing, layer 0 and that cell selected."""
    slot_cell(env, 0, 0)
    slot_cell(env, 0, 1, dict(CLIP, id="clip-b", name="Clip B"))
    send(env, dict(cmd="select", layer=0, cell=[0, 0, 0]), dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=3)


def test_the_live_packet_always_carries_adjust_and_values_next(env):
    live = env.live()
    assert live["adjust"] == {"pending": 0}
    assert live["values_next"] == live["values"]
    assert json.loads(env.structure()[1])["next"] == dict(layers=[], slots=[])


def test_a_next_edit_changes_values_next_not_values_and_never_marks_the_show_dirty(env):
    playing(env)
    send(env, dict(cmd="show_save", name="s"))
    env.flush()
    run(env, 2)
    assert env.live()["show"]["dirty"] is False
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.3, target="next"),
         dict(cmd="set", path="clip/0/0/0/opacity", value=0.4, target="next"))
    live = env.live()
    assert not live["errors"] and live["adjust"] == {"pending": 2}
    assert live["values"]["layer/0/opacity"] == 1.0 and live["values"]["clip/0/0/0/opacity"] == 1.0
    assert live["values_next"]["layer/0/opacity"] == 0.3 and live["values_next"]["clip/0/0/0/opacity"] == 0.4
    assert set(live["values_next"]) == set(live["values"])
    assert live["show"]["dirty"] is False
    st = comp(env)
    assert st["layers"][0]["params"]["opacity"]["base"] == 1.0
    nxt = json.loads(env.structure()[1])["next"]
    assert [l["layer"] for l in nxt["layers"]] == [0] and nxt["layers"][0]["params"]["opacity"]["base"] == 0.3
    assert nxt["slots"][0]["cell"] == [0, 0, 0] and nxt["slots"][0]["slot"]["params"]["opacity"]["base"] == 0.4
    plan = run(env)
    assert plan["layers"][0]["opacity"] == 1.0
    pv = [l for l in plan["preview"] if l["layer"] == 0][0]
    assert pv["opacity"] == 0.3 and pv["draws"][0]["opacity"] == 0.4


def test_go_commits_and_the_live_values_equal_what_values_next_showed(env):
    playing(env)
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.3, target="next"),
         dict(cmd="fx_add", target="layer/0", adjust="next", type="glow"),
         dict(cmd="set", path="layer/0/fx/0/amount", value=0.8, target="next"),
         dict(cmd="set", path="clip/0/0/0/scale", value=1.5, target="next"))
    shown = dict(env.live()["values_next"])
    assert "layer/0/fx/0/amount" in shown and "layer/0/fx/0/amount" not in env.live()["values"]
    send(env, dict(cmd="cue_cell", deck=0, layer=0, column=1), dict(cmd="go", unit="now"), frames=2)
    live = env.live()
    assert live["adjust"] == {"pending": 0} and not live["errors"]
    assert live["values"] == shown and live["values_next"] == live["values"]
    assert comp(env)["layers"][0]["effects"][0]["type"] == "glow"
    assert json.loads(env.structure()[1])["next"] == dict(layers=[], slots=[])


def test_cancel_adjust_discard_and_adjust_commit_commands(env):
    playing(env)
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.3, target="next"))
    send(env, dict(cmd="cancel"))
    assert env.live()["adjust"] == {"pending": 0} and env.live()["values"]["layer/0/opacity"] == 1.0
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.3, target="next"), dict(cmd="cue_column", deck=0, column=1))
    send(env, dict(cmd="adjust_discard"))
    assert env.live()["adjust"] == {"pending": 0} and env.live()["transport"]["cued"] != {}
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.3, target="next"))
    send(env, dict(cmd="adjust_commit"))
    assert env.live()["values"]["layer/0/opacity"] == 0.3 and env.live()["adjust"] == {"pending": 0}
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.6, target="next"), dict(cmd="adjust_commit", unit="bar"))
    assert env.live()["values"]["layer/0/opacity"] == 0.3
    run(env, 600)                                                   # 10 s: at 120 bpm, 5 bars
    assert env.live()["values"]["layer/0/opacity"] == 0.6
    send(env, dict(cmd="adjust_commit", unit="fortnight"))
    assert env.live()["errors"][-1]["cmd"] == "adjust_commit"


def test_master_the_crossfader_and_tempo_ignore_next_and_structure_is_refused(env):
    playing(env)
    send(env, dict(cmd="set", path="comp/master", value=0.5, target="next"),
         dict(cmd="set", path="comp/crossfade", value=0.5, target="next"),
         dict(cmd="bpm", value=100, target="next"))
    live = env.live()
    assert live["values"]["comp/master"] == 0.5 and live["values_next"]["comp/master"] == 0.5
    assert live["adjust"] == {"pending": 0} and live["clock"]["bpm"] == 100
    before = comp(env)
    send(env, dict(cmd="layer_add", target="next"), dict(cmd="slot_clear", deck=0, layer=0, column=0, target="next"),
         dict(cmd="slot_set", deck=0, layer=0, column=0, clip=CLIP, target="next"))
    errs = env.live()["errors"]
    assert [e["cmd"] for e in errs[-3:]] == ["layer_add", "slot_clear", "slot_set"] and "NEXT" in errs[-1]["error"]
    assert comp(env) == before and env.live()["adjust"] == {"pending": 0}
    send(env, dict(cmd="slot_set", deck=0, layer=0, column=2, clip=CLIP, target="next"))      # filling the grid is fine
    assert comp(env)["decks"][0]["slots"]["0:2"]["clip"]["id"] == "clip-a"


def test_next_edits_on_a_cued_slot_go_to_the_slot_and_a_removed_layer_drops_its_copy(env):
    playing(env)
    send(env, dict(cmd="cue_cell", deck=0, layer=0, column=1),
         dict(cmd="set", path="clip/0/0/1/opacity", value=0.2, target="next"))
    assert env.live()["adjust"] == {"pending": 0}
    assert comp(env)["decks"][0]["slots"]["0:1"]["params"]["opacity"]["base"] == 0.2
    send(env, dict(cmd="set", path="layer/1/opacity", value=0.2, target="next"))
    assert env.live()["adjust"] == {"pending": 1}
    send(env, dict(cmd="layer_remove", layer=1))
    assert env.live()["adjust"] == {"pending": 0} and not any(e["cmd"] in ("frame", "transport") for e in env.live()["errors"])
    assert json.loads(env.structure()[1])["next"]["layers"] == []


def test_a_bad_target_is_an_error_not_a_crash(env):
    playing(env)
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.3, target="sideways"))
    assert env.live()["errors"][-1]["cmd"] == "set" and env.live()["adjust"] == {"pending": 0}


def test_slot_from_library_on_next_fills_an_idle_cell_and_is_refused_on_the_playing_one(env):
    cid = make_clip(env.root, "neon-city")
    lib = sl.Library(env.root)
    lib.rescan()
    env.library = lib
    playing(env)
    send(env, dict(cmd="slot_from_library", deck=0, layer=0, column=5, clip_id=cid, target="next"))
    assert comp(env)["decks"][0]["slots"]["0:5"]["clip"]["id"] == cid
    send(env, dict(cmd="slot_from_library", deck=0, layer=0, column=0, clip_id=cid, target="next"))
    err = env.live()["errors"][-1]
    assert err["cmd"] == "slot_from_library" and "NEXT" in err["error"]
    assert comp(env)["decks"][0]["slots"]["0:0"]["clip"]["id"] == "clip-a"
    lib.close()


# ------------------------------------------------------------------ timeline (arrangement) integration

def tl_ids(eng):
    """(layer uids, slot uids by 'layer:column') of the composition as published."""
    c = comp(eng)
    return [l["uid"] for l in c["layers"]], {k: s["uid"] for k, s in c["decks"][0]["slots"].items()}


def tl_rig(eng, cols=3):
    """Slots on layers 0 and 1 in columns 0..cols-1; returns (layer uids, slot uids)."""
    for col in range(cols):
        slot_cell(eng, 0, col, dict(CLIP, id=f"a{col}"))
        slot_cell(eng, 1, col, dict(CLIP, id=f"b{col}"))
    return tl_ids(eng)


def tl_arr(eng):
    settle(eng)
    return json.loads(eng.timeline_structure()[1])["arrangement"]


def tl_beat(eng):
    return eng.live()["timeline"]["beat"]


def tl_playing(eng):
    return set(eng.live()["transport"]["playing"])


def test_timeline_packet_shape_when_idle(env):
    t = env.live()["timeline"]
    assert set(t) >= {"playing", "beat", "bar", "section", "holding", "rec", "loop", "upcoming", "revision"}
    assert t["playing"] is False and t["beat"] == 0.0 and t["bar"] == 1 and t["section"] is None and t["loop"] is None
    assert t["upcoming"] == [] and t["rec"] is False and t["holding"] is False
    json.dumps(t)
    rev, text = env.timeline_structure()
    assert json.loads(text) == dict(revision=rev, arrangement=json.loads(text)["arrangement"])
    assert json.loads(text)["arrangement"]["format"] == "stage-arrangement"


def test_timeline_play_blocks_and_cue_land_on_the_right_beats(env):
    layers, slots = tl_rig(env)
    cut = dict(kind="cut")
    send(env,
         dict(cmd="tl_add", kind="block", layer=layers[0], start=2, length=4, slot=slots["0:0"], transition=cut),
         dict(cmd="tl_add", kind="block", layer=layers[1], start=4, length=2, slot=slots["1:0"], transition=cut),
         dict(cmd="tl_add", kind="cue", beat=8, deck=0, column=2, transition=cut))
    assert errors(env) == []
    assert len(tl_arr(env)["blocks"]) == 2 and len(tl_arr(env)["cues"]) == 1
    send(env, dict(cmd="tl_play"))
    seen, last = [], set()                       # (timeline beat, playing layers) each time the set changes
    for _ in range(600):
        run(env)
        now = tl_playing(env)
        if now != last:
            seen.append((tl_beat(env), now))
            last = now
        if tl_beat(env) > 10:
            break
    one_frame = 1.0 / 30.0
    want = [(2.0, {"0"}), (4.0, {"0", "1"}), (6.0, set()), (8.0, {"0", "1"})]
    assert [x[1] for x in seen] == [w[1] for w in want], seen
    for (gb, _), (wb, _) in zip(seen, want):
        assert wb <= gb <= wb + one_frame + 1e-6
    assert errors(env) == []
    assert env.live()["transport"]["playing"]["0"]["cell"] == [0, 2]      # the cue launched column 2


def test_timeline_block_end_followed_by_a_block_does_not_stop_the_layer(env):
    layers, slots = tl_rig(env)
    cut = dict(kind="cut")
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=2, slot=slots["0:0"], transition=cut),
         dict(cmd="tl_add", kind="block", layer=layers[0], start=2, length=2, slot=slots["0:1"], transition=cut),
         dict(cmd="tl_play"))
    cells = []
    for _ in range(150):
        run(env)
        p = env.live()["transport"]["playing"].get("0")
        cells.append(p["cell"] if p else None)
    assert cells[0] in (None, [0, 0]) and [0, 0] in cells and [0, 1] in cells
    first_1 = cells.index([0, 1])
    assert None not in cells[cells.index([0, 0]):first_1 + 1]            # no gap between the two blocks


def test_timeline_block_uses_its_own_transition_else_the_layers(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=8, slot=slots["0:0"],
                   transition=dict(kind="iris", beats=2)), dict(cmd="tl_play"), frames=3)
    plan = env.frame(0.0)
    d = plan["layers"][0]["draws"]
    assert d and d[0]["reveal"] is not None and d[0]["reveal"]["kind"] == "iris"


def test_timeline_automation_moves_a_value_without_undo_or_structure_revision(env):
    send(env, dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=0, value=0.0, curve="linear"),
         dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=8, value=1.0))
    settle(env)
    rev, undo, comp_rev = env.structure()[0], list(env.comp._undo), env.comp.revision
    send(env, dict(cmd="tl_play"))
    while tl_beat(env) < 4.0:
        run(env)
    v = env.live()["values"]["layer/0/opacity"]
    assert v == pytest.approx(0.5, abs=0.05) and v == pytest.approx(tl_beat(env) / 8.0, abs=0.01)
    assert env.comp.revision == comp_rev and env.comp._undo == undo
    settle(env)
    assert env.structure()[0] == rev                                     # values travel in the live packet only
    assert errors(env) == []
    while tl_beat(env) < 8.5:
        run(env)
    assert env.live()["values"]["layer/0/opacity"] == pytest.approx(1.0)


def test_timeline_hand_set_takes_over_until_release(env):
    send(env, dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=0, value=0.0),
         dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=40, value=1.0), dict(cmd="tl_play"))
    run(env, 30)
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.9))
    run(env, 60)
    assert env.live()["values"]["layer/0/opacity"] == pytest.approx(0.9)
    assert env.live()["timeline"]["suspended"] == ["layer/0/opacity"]
    send(env, dict(cmd="tl_release", path="layer/0/opacity"), frames=2)
    assert env.live()["values"]["layer/0/opacity"] == pytest.approx(tl_beat(env) / 40.0, abs=0.01)
    assert env.live()["timeline"]["suspended"] == []
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.9))
    send(env, dict(cmd="tl_release"), frames=2)                           # no path: every lane
    assert env.live()["values"]["layer/0/opacity"] < 0.5


def test_timeline_next_block_on_the_layer_gives_the_lane_back(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=0, value=0.0),
         dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=40, value=1.0),
         dict(cmd="tl_add", kind="block", layer=layers[0], start=4, length=2, slot=slots["0:0"]), dict(cmd="tl_play"))
    run(env, 20)
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.9))
    run(env, 20)
    assert env.live()["values"]["layer/0/opacity"] == pytest.approx(0.9)
    while tl_beat(env) < 4.2:
        run(env)
    assert env.live()["values"]["layer/0/opacity"] == pytest.approx(tl_beat(env) / 40.0, abs=0.02)


def test_timeline_hand_launch_wins_over_the_blocks_end(env):
    layers, slots = tl_rig(env)
    cut = dict(kind="cut")
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=4, slot=slots["0:0"], transition=cut),
         dict(cmd="tl_play"))
    run(env, 30)
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=1, unit="now", transition=cut), frames=3)
    assert env.live()["transport"]["playing"]["0"]["cell"] == [0, 1]
    while tl_beat(env) < 5.0:
        run(env)
    assert env.live()["transport"]["playing"]["0"]["cell"] == [0, 1]     # the block ended at 4, the hand's clip stays


def test_timeline_missing_slot_is_skipped_and_reported_once(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=2, slot=slots["0:0"]),
         dict(cmd="tl_add", kind="block", layer=layers[1], start=1, length=2, slot=99999),
         dict(cmd="tl_set", id="b1", slot=slots["0:0"]), dict(cmd="slot_clear", deck=0, layer=0, column=0))
    send(env, dict(cmd="tl_loop", start=0, end=4), dict(cmd="tl_play"))
    for _ in range(600):                                                  # several loop passes
        run(env)
    errs = [e for e in errors(env) if e["cmd"] == "timeline"]
    assert len(errs) == 2 and all("slot" in e["error"] for e in errs)
    assert len({e["error"] for e in errs}) == 2
    assert tl_playing(env) == set()


def test_timeline_own_clip_block_plays_through_a_transient_slot(env):
    layers, _ = tl_rig(env)
    cut = dict(kind="cut")
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=2, clip=dict(CLIP, id="own", name="Own"),
                   transition=cut), dict(cmd="tl_play"), frames=5)
    p = env.live()["transport"]["playing"]["0"]
    assert p["cell"] is None and p["name"] == "Own"
    assert errors(env) == []
    run(env, 80)                                                          # past the 2 beat block (1 s at 120 bpm)
    assert tl_playing(env) == set() and errors(env) == []


def test_timeline_own_clip_block_starts_in_phase_between_frames(env):
    layers, _ = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0.51, length=8, clip=dict(CLIP, id="own", name="Own"),
                   transition=dict(kind="cut")), dict(cmd="tl_play"))
    for _ in range(40):
        run(env)
        if tl_playing(env):
            break
    p = env.live()["transport"]["playing"]["0"]
    assert p["name"] == "Own"
    assert p["position"] == pytest.approx((tl_beat(env) - 0.51) / 4.0, abs=0.002)


def test_timeline_own_clip_block_follows_a_grid_block_on_the_same_layer(env):
    layers, slots = tl_rig(env)
    cut = dict(kind="cut")
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=2, slot=slots["0:0"], transition=cut),
         dict(cmd="tl_add", kind="block", layer=layers[0], start=2, length=2, clip=dict(CLIP, id="own", name="Own"), transition=cut),
         dict(cmd="tl_play"), frames=5)
    assert env.live()["transport"]["playing"]["0"]["cell"] == [0, 0]
    while tl_beat(env) < 2.3:
        run(env)
    p = env.live()["transport"]["playing"]["0"]
    assert p["cell"] is None and p["name"] == "Own"


def test_timeline_cue_skips_effect_layers_without_an_error(env):
    layers, _ = tl_rig(env)
    send(env, dict(cmd="layer_set", layer=1, fx_layer=True), dict(cmd="tl_add", kind="cue", beat=0, deck=0, column=1,
                                                                  transition=dict(kind="cut")), dict(cmd="tl_play"), frames=5)
    assert tl_playing(env) == {"0"} and errors(env) == []


def test_timeline_slot_on_another_layer_is_skipped(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[1], start=0, length=2, slot=slots["0:0"]), dict(cmd="tl_play"), frames=5)
    assert any("another layer" in e["error"] for e in errors(env)) and tl_playing(env) == set()


def test_timeline_edit_commands_and_errors(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=1.1, length=2, slot=slots["0:0"], snap=1, g="x"))
    a = tl_arr(env)
    bid = a["blocks"][0]["id"]
    assert (a["blocks"][0]["start"], a["blocks"][0]["length"]) == (1.0, 2.0)
    send(env, dict(cmd="tl_move", id=bid, beat=5.4, snap=1), dict(cmd="tl_resize", id=bid, end=11.2, snap=1))
    b = tl_arr(env)["blocks"][0]
    assert (b["start"], b["length"]) == (5.0, 6.0)
    send(env, dict(cmd="tl_set", id=bid, clip=CLIP))
    b = tl_arr(env)["blocks"][0]
    assert b["slot"] is None and b["clip"]["id"] == "clip-a"
    send(env, dict(cmd="tl_undo"))
    assert tl_arr(env)["blocks"][0]["slot"] == slots["0:0"]
    send(env, dict(cmd="tl_redo"))
    assert tl_arr(env)["blocks"][0]["slot"] is None
    send(env, dict(cmd="tl_remove", id=bid))
    assert tl_arr(env)["blocks"] == [] and errors(env) == []
    before = json.dumps(tl_arr(env))
    send(env, dict(cmd="tl_add", kind="block", layer=0, start=0, length=1, slot=1), dict(cmd="tl_move", id="b99", beat=1),
         dict(cmd="tl_add", kind="nope"), dict(cmd="tl_seek", beat=-4), dict(cmd="tl_rec", on="yes"),
         dict(cmd="tl_loop", start=4, end=4), dict(cmd="tl_jump", marker="m9"))
    assert len(errors(env)) == 7 and json.dumps(tl_arr(env)) == before


def test_timeline_revision_moves_with_edits_not_with_playback(env):
    r0 = env.timeline_structure()[0]
    send(env, dict(cmd="tl_add", kind="marker", beat=4, name="A"))
    settle(env)
    r1 = env.timeline_structure()[0]
    assert r1 > r0 and env.live()["timeline"]["revision"] == r1
    send(env, dict(cmd="tl_play"))
    run(env, 60)
    settle(env)
    assert env.timeline_structure()[0] == r1
    assert env.structure()[0] == env.live()["revision"]


def test_timeline_resync_holds_the_playhead(env):
    send(env, dict(cmd="tl_play"))
    run(env, 90)
    b = tl_beat(env)
    assert b > 2.5
    env.now.advance(0.37)
    send(env, dict(cmd="resync"))
    run(env, 2)
    assert abs(tl_beat(env) - b) < 0.2


def test_timeline_loop_seek_jump_and_hold_commands(env):
    send(env, dict(cmd="tl_add", kind="marker", beat=20, name="Drop"),
         dict(cmd="tl_add", kind="section", start=8, end=12, name="Wait", hold=True))
    m = tl_arr(env)["markers"][0]["id"]
    send(env, dict(cmd="tl_loop", start=0, end=4), dict(cmd="tl_play"))
    assert env.live()["timeline"]["loop"] == dict(start=0.0, end=4.0)
    run(env, 600)
    assert 0.0 <= tl_beat(env) < 4.0
    send(env, dict(cmd="tl_loop"))
    assert env.live()["timeline"]["loop"] is None
    send(env, dict(cmd="tl_seek", beat=7.5))
    while tl_beat(env) < 8.5:
        run(env)
    assert env.live()["timeline"]["section"] == "Wait" and env.live()["timeline"]["holding"] is True
    run(env, 300)
    assert 8.0 <= tl_beat(env) < 12.0
    send(env, dict(cmd="tl_hold_release"))
    run(env, 200)
    assert tl_beat(env) > 12.0 and env.live()["timeline"]["holding"] is False
    send(env, dict(cmd="tl_jump", marker=m, unit="now"))
    run(env)
    assert tl_beat(env) >= 20.0
    send(env, dict(cmd="tl_stop"))
    b = tl_beat(env)
    run(env, 60)
    assert tl_beat(env) == b and env.live()["timeline"]["playing"] is False


def test_timeline_packet_upcoming_lists_the_next_events(env):
    layers, slots = tl_rig(env)
    for i in range(6):
        send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=i * 4, length=2, slot=slots["0:0"]))
    send(env, dict(cmd="tl_play"), frames=2)
    up = env.live()["timeline"]["upcoming"]
    assert len(up) == 4 and [e["kind"] for e in up] == ["block_end", "block_start", "block_end", "block_start"]
    assert up[0]["beat"] == 2.0 and up[1]["beat"] == 4.0 and all("id" in e for e in up)
    assert len(json.dumps(env.live())) < 16 * 1024


def test_timeline_record_a_jam_and_play_it_back_to_the_same_result(env):
    layers, slots = tl_rig(env)
    cut = dict(kind="cut")
    send(env, dict(cmd="tl_rec", on=True, snap=1), dict(cmd="tl_play"))
    trace = []
    script = {2: lambda: send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now", transition=cut)),
              4: lambda: send(env, dict(cmd="cue_column", deck=0, column=1), dict(cmd="go", unit="now", transition=cut)),
              6: lambda: send(env, dict(cmd="stop_layer", layer=0, unit="now", transition=cut))}
    done, last_half = set(), -1
    while tl_beat(env) < 9.0:
        b = tl_beat(env)
        k = int(b)
        if k in script and k not in done and b - k < 1.0 / 30.0 * 1.5:     # just after the beat line
            script[k]()
            done.add(k)
        if 3.0 <= b < 5.0:
            send(env, dict(cmd="set", path="layer/1/opacity", value=round(0.2 + (b - 3.0) * 0.35, 3)))
        run(env)
        h = int(tl_beat(env) * 2)
        if h != last_half:
            last_half = h
            trace.append((h, tuple(sorted(tl_playing(env))), env.live()["values"]["layer/1/opacity"]))
    assert done == {2, 4, 6}
    send(env, dict(cmd="tl_stop"), dict(cmd="tl_rec", on=False))
    a = tl_arr(env)
    assert errors(env) == []
    assert len(a["blocks"]) >= 1 and len(a["cues"]) == 1 and a["cues"][0]["column"] == 1 and a["cues"][0]["beat"] == 4.0
    assert [b["start"] for b in a["blocks"]][0] == 2.0
    assert "layer/1/opacity" in a["lanes"] and len(a["lanes"]["layer/1/opacity"]) < 30
    # play it back from a clean state: the same layers sound at the same half beats
    send(env, dict(cmd="stop_layer", layer=0, unit="now", transition=cut), dict(cmd="stop_layer", layer=1, unit="now", transition=cut),
         dict(cmd="set", path="layer/1/opacity", value=1.0), dict(cmd="tl_seek", beat=0), frames=3)
    assert tl_playing(env) == set()
    send(env, dict(cmd="tl_play"))
    again, last_half = [], -1
    while tl_beat(env) < 9.0:
        run(env)
        h = int(tl_beat(env) * 2)
        if h != last_half:
            last_half = h
            again.append((h, tuple(sorted(tl_playing(env))), env.live()["values"]["layer/1/opacity"]))
    assert [t[:2] for t in again] == [t[:2] for t in trace]
    for x, y in zip(trace, again):                                        # before its first point a lane holds that point's value
        if x[0] >= 7:
            assert x[2] == pytest.approx(y[2], abs=0.1)
    assert errors(env) == []


def test_timeline_recording_a_fader_move_makes_a_short_curve(env):
    send(env, dict(cmd="tl_rec", on=True, snap=1), dict(cmd="tl_play"))
    for i in range(300):                                                  # 5 s = 10 beats of dragging
        send(env, dict(cmd="set", path="layer/0/opacity", value=round(0.5 + 0.5 * __import__("math").sin(i / 40.0), 4), g="drag"))
    send(env, dict(cmd="tl_stop"))
    pts = tl_arr(env)["lanes"]["layer/0/opacity"]
    assert 4 <= len(pts) <= 40


def test_timeline_in_show_file_and_autosave_and_show_new(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=4, length=2, slot=slots["0:0"]),
         dict(cmd="tl_add", kind="marker", beat=8, name="Drop"),
         dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=0, value=0.25))
    before = tl_arr(env)
    assert before["blocks"] and before["markers"] and before["lanes"]
    send(env, dict(cmd="show_save", name="arr"))
    env.flush()
    saved = json.loads((shows_dir(env) / "arr.json").read_text("utf-8"))
    assert saved["timeline"] == before
    send(env, dict(cmd="show_new"))
    assert tl_arr(env)["blocks"] == [] and tl_arr(env)["lanes"] == {} and env.live()["timeline"]["playing"] is False
    load(env, "arr")
    assert tl_arr(env) == before
    # autosave carries it too
    send(env, dict(cmd="tl_add", kind="marker", beat=16, name="End"))
    run(env, 6, dt=1.0)
    env.flush()
    now2 = FakeNow()
    eng2 = se.Engine(env.root, env.tmp / "state", analyzer=FakeAnalyzer(), clock=Clock(now=now2), now=now2)
    try:
        a2 = json.loads(eng2.timeline_structure()[1])["arrangement"]
        assert [m["name"] for m in a2["markers"]] == ["Drop", "End"] and a2["blocks"][0]["id"] == before["blocks"][0]["id"]
        assert eng2.live()["errors"] == []
    finally:
        eng2.close()


def test_timeline_edit_marks_the_show_dirty_and_loads_old_files_without_one(env):
    send(env, dict(cmd="show_save", name="plain"))
    env.flush()
    run(env)
    assert env.live()["show"]["dirty"] is False
    send(env, dict(cmd="tl_add", kind="marker", beat=1, name="x"))
    assert env.live()["show"]["dirty"] is True
    p = shows_dir(env) / "plain.json"
    d = json.loads(p.read_text("utf-8"))
    d.pop("timeline", None)
    p.write_text(json.dumps(d), "utf-8")
    load(env, "plain")
    assert tl_arr(env)["markers"] == [] and errors(env) == []


def test_timeline_newer_file_version_is_refused_on_load(env):
    send(env, dict(cmd="show_save", name="future"))
    env.flush()
    p = shows_dir(env) / "future.json"
    d = json.loads(p.read_text("utf-8"))
    d["timeline"] = dict(format="stage-arrangement", version=99)
    p.write_text(json.dumps(d), "utf-8")
    send(env, dict(cmd="show_load", name="future"))
    env.flush()
    run(env)
    assert any("newer" in e["error"] for e in errors(env))


# ------------------------------------------------------------------ effect layers and the operator counter

def test_fx_layer_commands_and_the_plan_and_structure(env):
    send(env, dict(cmd="layer_add", fx_layer=True))
    plan = run(env, 2)
    assert [l["fx_layer"] for l in plan["layers"]] == [False] * 4 + [True]
    assert [l["fx_layer"] for l in comp(env)["layers"]] == [False] * 4 + [True]
    send(env, dict(cmd="layer_set", layer=0, fx_layer="yes"))
    assert errors(env)[-1]["cmd"] == "layer_set" and "fx_layer" in errors(env)[-1]["error"]


def test_engine_launch_skips_an_effect_layer_and_slot_from_library_is_refused_there(env):
    slot_cell(env, 0, 0)
    send(env, dict(cmd="layer_set", layer=0, fx_layer=True), dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=4)
    assert tl_playing(env) == set() and errors(env) == []
    send(env, dict(cmd="slot_set", deck=0, layer=0, column=1, clip=CLIP))
    assert "effect layer" in errors(env)[-1]["error"]


def op(env):
    return env.live()["operator_commands"]


def test_operator_commands_counts_commands_that_are_not_from_the_assistant(env):
    assert op(env) == 0
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.5))
    assert op(env) == 1
    env.submit(dict(cmd="set", path="layer/0/opacity", value=0.6), source="assistant")
    env.submit(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), source="assistant")
    run(env, 2)
    assert op(env) == 1
    send(env, dict(cmd="cue_column", deck=0, column=0), dict(cmd="go", unit="now"), dict(cmd="launch_cell", deck=0, layer=0, column=0),
         dict(cmd="stop_layer", layer=0), dict(cmd="tap"))
    assert op(env) == 6


def test_operator_commands_counts_rejected_commands_and_never_goes_down(env):
    seen = [op(env)]
    for c in (dict(cmd="nonsense"), "not even a dict", dict(cmd="set", path="bad", value=1), dict(cmd="undo")):
        send(env, c)
        seen.append(op(env))
    assert seen == [0, 1, 2, 3, 4]
    run(env, 5)
    assert op(env) == 4


def test_operator_commands_ignores_the_workers_show_load_and_timeline_launches(env):
    send(env, dict(cmd="show_save", name="a"))
    env.flush()
    before = op(env)
    load(env, "a")
    assert op(env) == before + 1                                          # the show_load itself, not the swap
    layers, slots = tl_rig(env)
    n = op(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=2, slot=slots["0:0"]), dict(cmd="tl_play"), frames=1)
    assert op(env) == n + 2
    run(env, 30)
    assert op(env) == n + 2                                               # blocks that fire launches are not the operator


def test_submit_source_is_remembered_only_for_queued_commands(env):
    env.submit(dict(cmd="set", path="layer/0/opacity", value=0.4), source="assistant")
    assert env.submit(dict(cmd="tap"), source="nobody") > 0                # an unknown source counts as the operator
    run(env, 2)
    assert op(env) == 1
    assert not env._own_ids


# ------------------------------------------------------------------ recording (the app registers the recorder's callbacks)
REC_KEYS = {"active", "starting", "saving", "elapsed", "mb", "file", "dropped", "encoder", "settings", "notice"}


def test_rec_without_a_recorder_is_a_reported_error_and_the_packet_still_has_rec(env):
    assert REC_KEYS <= set(env.live()["rec"]) and env.live()["rec"]["active"] is False
    send(env, dict(cmd="rec", op="toggle"))
    assert errors(env)[-1]["cmd"] == "rec" and "not available" in errors(env)[-1]["error"]


def test_rec_commands_go_to_the_registered_recorder_on_the_render_thread(env):
    got = []

    def command(c):
        got.append((c, threading.current_thread()))
        if c.get("op") == "explode":
            raise ValueError("unknown rec op")
    env.recorder_command = command
    env.recorder_state = lambda: dict(active=True, starting=False, saving=False, elapsed=1.5, mb=2.0, file="stage_x.mp4",
                                      dropped=0, encoder="h264_nvenc", settings={"fps": 30}, notice=None)
    send(env, dict(cmd="rec", op="start"), dict(cmd="rec", op="set", fps=60), dict(cmd="rec", op="explode"))
    assert [c["op"] for c, _ in got] == ["start", "set", "explode"]
    assert all(th is threading.current_thread() for _, th in got)        # applied inside frame(), not in submit()
    assert got[1][0]["fps"] == 60
    assert errors(env)[-1] == dict(id=errors(env)[-1]["id"], cmd="rec", error="unknown rec op")
    assert env.live()["rec"]["file"] == "stage_x.mp4" and env.live()["rec"]["elapsed"] == 1.5
    assert len(json.dumps(env.live())) < 16 * 1024


def test_a_failing_recorder_state_never_breaks_the_live_packet(env):
    def boom():
        raise RuntimeError("gone")
    env.recorder_state = boom
    run(env, 3)
    live = env.live()
    assert live["rec"]["active"] is False and live["fps"] >= 0
    assert sum(1 for e in live["errors"] if e["cmd"] == "rec") == 1


# ------------------------------------------------------------------ show-day safety net: blackout, freeze, input, fallback
def master(env):
    return env.comp.bank.base("master")


def test_blackout_toggle_follows_the_panels_rule_through_the_engine(env):
    send(env, dict(cmd="set", path="comp/master", value=0.7))
    assert env.live()["safety"] == dict(blackout=False, blackout_restore=None, frozen=False)
    send(env, dict(cmd="blackout", op="toggle"))
    assert master(env) == 0.0 and env.live()["safety"] == dict(blackout=True, blackout_restore=0.7, frozen=False)
    send(env, dict(cmd="blackout", op="toggle"))
    assert master(env) == pytest.approx(0.7) and env.live()["safety"]["blackout"] is False
    send(env, dict(cmd="blackout", op="toggle"))
    send(env, dict(cmd="set", path="comp/master", value=0.4))             # raised by other means in between
    assert env.live()["safety"]["blackout"] is False
    send(env, dict(cmd="blackout", op="toggle"))
    assert master(env) == 0.0                                              # blacks out again, never restores the old 0.7
    send(env, dict(cmd="blackout", op="toggle"))
    assert master(env) == pytest.approx(0.4)
    send(env, dict(cmd="set", path="comp/master", value=0.0))              # dark by the fader: that alone is no blackout
    assert env.live()["safety"]["blackout"] is False and env.mapping.dark is False
    send(env, dict(cmd="blackout", op="toggle"))                           # a press is one: what does not hang on the master goes out too
    assert master(env) == 0.0 and env.live()["safety"]["blackout"] is True and env.mapping.dark is True
    send(env, dict(cmd="blackout", op="toggle"))                           # the next press ends it and never raises the master
    assert master(env) == 0.0 and env.live()["safety"]["blackout"] is False and env.mapping.dark is False and errors(env) == []


def test_blackout_on_off_and_a_stale_store_cannot_restore_later(env):
    send(env, dict(cmd="blackout", op="on"), dict(cmd="blackout", op="on"))
    assert master(env) == 0.0 and env.live()["safety"]["blackout_restore"] == 1.0
    send(env, dict(cmd="blackout", op="off"))
    assert master(env) == 1.0 and env.live()["safety"]["blackout"] is False
    send(env, dict(cmd="blackout", op="on"))
    send(env, dict(cmd="set", path="comp/master", value=0.5))              # lit by other means
    send(env, dict(cmd="set", path="comp/master", value=0.0))              # ... and dark again by a fader
    send(env, dict(cmd="blackout", op="toggle"))
    assert master(env) == 0.0                                              # the stale 1.0 is gone: nothing is raised
    assert env.live()["safety"] == dict(blackout=True, blackout_restore=0.0, frozen=False)
    send(env, dict(cmd="blackout", op="toggle"))
    assert master(env) == 0.0 and env.live()["safety"]["blackout"] is False


def test_blackout_is_a_performance_move_not_an_undo_step_or_a_structure_change(env):
    run(env, 3)
    settle(env)
    rev, undo = env.structure()[0], len(env.comp._undo)
    send(env, dict(cmd="blackout", op="toggle"), dict(cmd="blackout", op="toggle"))
    settle(env)
    assert env.structure()[0] == rev and len(env.comp._undo) == undo


def test_bad_safety_commands_are_rejected_not_raised(env):
    send(env, dict(cmd="blackout", op="flip"), dict(cmd="freeze"), dict(cmd="freeze", op=3), dict(cmd="blackout"))
    assert [e["cmd"] for e in errors(env)] == ["blackout", "freeze", "freeze", "blackout"] and master(env) == 1.0


def test_freeze_is_one_shared_flag_and_blackout_releases_it(env):
    assert env.frozen is False
    send(env, dict(cmd="freeze", op="toggle"))
    assert env.frozen is True and env.live()["safety"]["frozen"] is True
    send(env, dict(cmd="freeze", op="toggle"))
    assert env.frozen is False
    send(env, dict(cmd="freeze", op="on"), dict(cmd="freeze", op="on"))
    assert env.frozen is True
    send(env, dict(cmd="freeze", op="off"))
    assert env.frozen is False
    send(env, dict(cmd="freeze", op="on"))
    send(env, dict(cmd="blackout", op="toggle"))                           # B releases the freeze
    assert env.frozen is False and env.live()["safety"] == dict(blackout=True, blackout_restore=1.0, frozen=False)
    send(env, dict(cmd="freeze", op="on"))                                 # the engine keeps running while frozen
    p1 = env.live()["clock"]["beat"]
    run(env, 30)
    assert env.live()["clock"]["beat"] > p1


def test_a_new_show_forgets_the_old_shows_stored_level_but_stays_dark(env):
    """Changed 2026-12-10 (review finding 1): this used to assert that show_new ends the blackout (restore None), which
    lit the output the moment the next show landed. The old show's level is still forgotten; the blackout is not."""
    send(env, dict(cmd="set", path="comp/master", value=0.7), dict(cmd="blackout", op="toggle"))
    assert env.live()["safety"]["blackout_restore"] == 0.7
    send(env, dict(cmd="show_new"))
    assert env.live()["safety"] == dict(blackout=True, blackout_restore=1.0, frozen=False)


def test_live_packet_carries_input_issues_health_and_settings_defaults(env):
    live = env.live()
    assert live["audio"]["input"] == dict(name="none", kind="none", ok=True, error=None)
    assert live["clip_issues"] == [] and live["health"] is None and live["settings"] == dict(fallback_clip=None, launch_unit="bar", flash_limit=False, flash_limit_auto=False, senses=SENSES_DEFAULT)
    env.clip_issues = [dict(clip_id="a", name="A", reason="file missing")] * 12
    env.health = dict(fps=60.0)
    run(env)
    live = env.live()
    assert len(live["clip_issues"]) == 8 and live["health"] == dict(fps=60.0)
    assert len(json.dumps(live)) < 16 * 1024


def test_audio_input_command_goes_to_the_registered_switcher_and_is_remembered(env):
    send(env, dict(cmd="audio_input", device="Line In"))
    assert errors(env)[-1]["cmd"] == "audio_input" and "no sound capture" in errors(env)[-1]["error"]
    seen = []

    def switch(c):
        seen.append((c, threading.current_thread()))
        if c.get("device") == "Nope":
            raise ValueError("no sound input named 'Nope'")
        return dict(name=c["device"], kind="input")
    env.audio_input_command = switch
    env.audio_input_state = lambda: dict(name="Line In", kind="input", ok=True, error=None)
    send(env, dict(cmd="audio_input", device="Line In"), dict(cmd="audio_input", device="Nope"), dict(cmd="audio_input", device=5))
    assert [c["device"] for c, _ in seen[:2]] == ["Line In", "Nope"] and all(t is threading.current_thread() for _, t in seen)
    assert errors(env)[-2]["error"] == "no sound input named 'Nope'" and errors(env)[-1]["cmd"] == "audio_input"
    assert env.live()["audio"]["input"]["name"] == "Line In"
    assert env.settings.flush() and json.loads((env.state_dir / "settings.json").read_text("utf-8"))["audio_input"] == dict(name="Line In", kind="input")


def test_settings_command_sets_and_remembers_the_fallback_clip_and_rejects_bad_input(env):
    send(env, dict(cmd="settings", fallback_clip="clip-a"))
    assert env.fallback_clip == "clip-a" and env.live()["settings"] == dict(fallback_clip="clip-a", launch_unit="bar", flash_limit=False, flash_limit_auto=False, senses=SENSES_DEFAULT)
    env.settings.flush()
    assert json.loads((env.state_dir / "settings.json").read_text("utf-8"))["fallback_clip"] == "clip-a"
    send(env, dict(cmd="settings", fallback_clip=None))
    assert env.fallback_clip is None
    n = len(errors(env))
    send(env, dict(cmd="settings", fallback_clip="bad id!"), dict(cmd="settings", fallback_clip=4), dict(cmd="settings", other=1),
         dict(cmd="settings"))
    assert len(errors(env)) == min(8, n + 4) and env.fallback_clip is None


def test_the_fallback_clip_is_restored_at_start_and_its_path_looked_up(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    cid = make_clip(root, "fb-loop")
    state = tmp_path / "state"
    state.mkdir()
    (state / "settings.json").write_text(json.dumps(dict(fallback_clip=cid)), "utf-8")
    from stage import library as sl
    lib = sl.Library(root)
    lib.rescan()
    eng = se.Engine(root, state, analyzer=FakeAnalyzer(), library=lib)
    try:
        assert eng.fallback_clip == cid and eng.live()["settings"] == dict(fallback_clip=cid, launch_unit="bar", flash_limit=False, flash_limit_auto=False, senses=SENSES_DEFAULT)
        eng.flush()
        assert eng.clip_paths.get(cid, "").endswith(".mov") or cid in eng.clip_paths      # looked up on the worker
    finally:
        eng.close()
        lib.close()


# ------------------------------------------------------------------ live sources (stage.sources) in the engine

LIVE = "live:spout:Resolume Output"


def test_slot_from_source_fills_the_slot_with_the_live_clip_dict_and_keeps_it_out_of_clip_paths(env):
    send(env, dict(cmd="slot_from_source", deck=0, layer=1, column=2, source_id=LIVE, g=5))
    assert errors(env) == []
    slot = comp(env)["decks"][0]["slots"]["1:2"]
    assert slot["clip"]["id"] == LIVE and slot["clip"]["name"] == "Live: Resolume Output" and slot["name"] == "Live: Resolume Output"
    assert slot["clip"]["frames"] == 1
    env.flush()
    assert not [k for k in env.clip_paths if k.startswith("live:")]


def test_a_live_id_is_never_looked_up_in_the_library_not_even_for_a_show_or_a_refresh(env):
    class Lib:
        asked = []

        def get(self, cid):
            Lib.asked.append(cid)
            return None

        def close(self):
            pass
    env.library = Lib()
    send(env, dict(cmd="slot_from_source", deck=0, layer=0, column=0, source_id=LIVE),
         dict(cmd="slot_set", deck=0, layer=0, column=1, clip=dict(CLIP, id="live:camera:0")))
    env.request_path(LIVE)
    env.refresh_paths()
    env.flush()
    send(env, dict(cmd="show_save", name="live show"))           # review L1: the test's name says "a show": do one
    env.flush()
    send(env, dict(cmd="show_load", name="live-show"))
    env.flush()
    send(env)
    assert comp(env)["decks"][0]["slots"]["0:0"]["clip"]["id"] == LIVE   # the load really happened
    assert not [c for c in Lib.asked if c.startswith("live:")]
    assert not any(k.startswith("live:") for k in env.clip_paths)


def test_slot_from_source_carries_the_gesture_and_the_adjust_choice(env):
    playing(env)
    send(env, dict(cmd="slot_from_source", deck=0, layer=0, column=5, source_id=LIVE, target="next"))
    assert errors(env) == [] and comp(env)["decks"][0]["slots"]["0:5"]["clip"]["id"] == LIVE
    send(env, dict(cmd="slot_from_source", deck=0, layer=0, column=0, source_id=LIVE, target="next"))      # the playing cell
    assert errors(env)[-1]["cmd"] == "slot_from_source" and "NEXT" in errors(env)[-1]["error"]


@pytest.mark.parametrize("bad", ["live:nope:x", "live:spout:", "live:spout: padded ", "clip-a", 7, None, "live:camera:01",
                                 "live:spout:" + "x" * 60, "live:spout:a\nb"])
def test_slot_from_source_rejects_a_bad_id_by_name_and_changes_nothing(env, bad):
    (i,) = send(env, dict(cmd="slot_from_source", deck=0, layer=1, column=3, source_id=bad))
    assert errors(env)[-1]["id"] == i and errors(env)[-1]["cmd"] == "slot_from_source"
    assert "1:3" not in comp(env)["decks"][0]["slots"]


def test_slot_from_source_is_validated_on_the_submitting_thread(env, monkeypatch):
    from stage.sources import registry
    seen = []
    real = registry.parse
    monkeypatch.setattr(registry, "parse", lambda cid: (seen.append(threading.current_thread().name), real(cid))[1])
    t = threading.Thread(target=lambda: env.submit(dict(cmd="slot_from_source", deck=0, layer=0, column=0, source_id=LIVE)),
                         name="http-thread")
    t.start()
    t.join()
    assert seen == ["http-thread"]
    run(env)
    assert seen == ["http-thread"]                              # the render thread did not parse it again
    assert comp(env)["decks"][0]["slots"]["0:0"]["clip"]["id"] == LIVE


def test_engine_list_sources_asks_the_package_without_cameras_by_default_and_with_the_cache_time_when_asked(env):
    seen = []

    def lister(busy_cameras=(), include_cameras=True, camera_cache_s=30.0, **kw):
        seen.append((tuple(busy_cameras), include_cameras, camera_cache_s))
        out = [dict(id="live:spout:A", name="A", kind="spout", size=[64, 32], ok=True),
               dict(id=None, name="x" * 80, kind="spout", size=[0, 0], ok=False, error="too long"),
               dict(id="live:spout:Z", name="Z", kind="spout", size=[0, 0], ok=False)]
        if include_cameras:
            out.append(dict(id="live:camera:0", name="Camera 0", kind="camera", size=[640, 480], ok=True, busy=True))
        return out
    env.sources_lister = lister
    env.live_source_ids_fn = lambda: ["live:camera:2", "live:spout:A", "live:camera:Logitech"]
    got = env.list_sources()
    assert seen == [((2,), False, 30.0)]                         # only camera indexes are "busy"; no cameras unless asked
    assert [g["id"] for g in got] == ["live:spout:A", None, "live:spout:Z"]
    assert got[0] == dict(id="live:spout:A", name="A", kind="spout", size=[64, 32], ok=True)
    assert got[1]["ok"] is False and got[1]["reason"] == "too long"
    assert got[2]["ok"] is False and got[2]["reason"]            # a sender with no size yet says why
    got = env.list_sources(cameras=True)
    assert seen[-1][1] is True and got[-1]["kind"] == "camera" and "busy" not in got[-1]
    json.dumps(got)


def test_engine_list_sources_survives_a_failing_lister(env):
    def boom(**kw):
        raise RuntimeError("driver")
    env.sources_lister = boom
    assert env.list_sources() == []


# ------------------------------------------------------------------ GO releases a held timeline section

def hold_rig(env):
    """A hold section 8..12 on the timeline, the playhead inside it and holding; one column cued on layer 0."""
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="section", start=8, end=12, name="Wait", hold=True), dict(cmd="tl_seek", beat=7.5),
         dict(cmd="tl_play"))
    while tl_beat(env) < 8.5:
        run(env)
    assert env.live()["timeline"]["holding"] is True
    return layers, slots


def test_go_releases_a_held_section_and_the_playhead_carries_on(env):
    hold_rig(env)
    run(env, 200)
    assert 8.0 <= tl_beat(env) < 12.0 and env.live()["timeline"]["holding"] is True
    send(env, dict(cmd="go", unit="now"))
    assert env.live()["timeline"]["holding"] is False
    run(env, 300)
    assert tl_beat(env) > 12.0 and errors(env) == []


def test_go_with_a_cue_does_both_it_launches_and_releases_the_hold(env):
    hold_rig(env)
    send(env, dict(cmd="cue_cell", deck=0, layer=0, column=1))
    send(env, dict(cmd="go", unit="now"), frames=3)
    assert env.live()["timeline"]["holding"] is False
    assert env.live()["transport"]["playing"]["0"]["cell"] == [0, 1] and errors(env) == []


def test_go_when_the_timeline_is_not_holding_changes_nothing_on_the_timeline(env):
    send(env, dict(cmd="tl_add", kind="section", start=8, end=12, name="Wait", hold=True), dict(cmd="tl_play"))
    run(env, 30)
    assert env.live()["timeline"]["holding"] is False
    send(env, dict(cmd="go", unit="now"))
    run(env, 4)
    assert env.live()["timeline"]["playing"] is True and errors(env) == []
    send(env, dict(cmd="tl_seek", beat=8.5))                    # a go that came before the hold is not remembered
    run(env, 3)
    assert env.live()["timeline"]["holding"] is True


def test_go_with_the_timeline_stopped_does_not_release_a_hold_for_later(env):
    send(env, dict(cmd="tl_add", kind="section", start=0, end=4, name="Wait", hold=True))
    send(env, dict(cmd="go", unit="now"))
    send(env, dict(cmd="tl_play"), frames=3)
    assert env.live()["timeline"]["holding"] is True


def test_tl_hold_release_still_works(env):
    hold_rig(env)
    send(env, dict(cmd="tl_hold_release"))
    assert env.live()["timeline"]["holding"] is False


# ------------------------------------------------------------------ the launch unit setting

def test_launch_unit_defaults_to_bar_and_is_in_the_live_settings(env):
    assert env.launch_unit == "bar" and env.live()["settings"]["launch_unit"] == "bar"


@pytest.mark.parametrize("unit", ["now", "beat", "bar", "4bars", "phrase"])
def test_a_go_without_a_unit_uses_the_launch_unit_setting(env, unit):
    slot_cell(env, 0, 0)
    send(env, dict(cmd="settings", launch_unit=unit), dict(cmd="cue_cell", deck=0, layer=0, column=0))
    assert env.live()["settings"]["launch_unit"] == unit and errors(env) == []
    send(env, dict(cmd="go"))
    t = env.live()["transport"]
    if unit == "now":
        run(env, 2)
        assert env.live()["transport"]["playing"]["0"]["cell"] == [0, 0]
    else:
        assert t["pending"]["unit"] == unit


def test_a_go_with_its_own_unit_ignores_the_setting(env):
    slot_cell(env, 0, 0)
    send(env, dict(cmd="settings", launch_unit="phrase"), dict(cmd="cue_cell", deck=0, layer=0, column=0), dict(cmd="go", unit="beat"))
    assert env.live()["transport"]["pending"]["unit"] == "beat"


def test_launch_cell_and_stop_layer_without_a_unit_follow_the_setting_too(env):
    slot_cell(env, 0, 0)
    send(env, dict(cmd="settings", launch_unit="4bars"), dict(cmd="launch_cell", deck=0, layer=0, column=0))
    assert env.live()["transport"]["pending"]["unit"] == "4bars"


def test_launch_unit_is_remembered_between_runs_and_validated(env, tmp_path):
    send(env, dict(cmd="settings", launch_unit="phrase"))
    env.flush()                                                  # the worker's own write of it is finished
    assert env.settings.flush()
    assert json.loads((env.state_dir / "settings.json").read_text("utf-8"))["launch_unit"] == "phrase"
    again = se.Engine(env.root, env.state_dir, analyzer=FakeAnalyzer(), clock=Clock(bpm=120.0, now=env.now), now=env.now)
    try:
        assert again.launch_unit == "phrase" and again.live()["settings"]["launch_unit"] == "phrase"
    finally:
        again.close()
    n = len(errors(env))
    send(env, dict(cmd="settings", launch_unit="sometime"), dict(cmd="settings", launch_unit=3), dict(cmd="settings", launch_unit=None),
         dict(cmd="settings", launch_unit="phrase", fallback_clip="bad id!"))
    assert len(errors(env)) == min(8, n + 4) and env.launch_unit == "phrase" and env.fallback_clip is None


def test_settings_takes_both_keys_in_one_command(env):
    send(env, dict(cmd="settings", launch_unit="beat", fallback_clip="clip-a"))
    assert env.launch_unit == "beat" and env.fallback_clip == "clip-a" and errors(env) == []


# ------------------------------------------------------------------ a block moved to another layer

def test_a_slot_block_moved_to_another_layer_becomes_an_own_clip_block_with_that_slots_clip(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=4, slot=slots["0:1"]))
    bid = tl_arr(env)["blocks"][0]["id"]
    send(env, dict(cmd="tl_move", id=bid, layer=layers[1]))
    assert errors(env) == []
    b = tl_arr(env)["blocks"][0]
    assert b["layer"] == layers[1] and b["slot"] is None
    assert b["clip"]["id"] == "a1" and b["clip"]["name"] == CLIP["name"]
    send(env, dict(cmd="tl_play"), frames=5)
    assert tl_playing(env) == {"1"} and errors(env) == []              # the transport plays it through launch_clip
    assert env.live()["transport"]["playing"]["1"]["cell"] is None


def test_a_cross_layer_move_with_a_slot_on_the_target_layer_uses_that_slot(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=4, slot=slots["0:0"]))
    bid = tl_arr(env)["blocks"][0]["id"]
    send(env, dict(cmd="tl_move", id=bid, layer=layers[1], slot=slots["1:2"]))
    b = tl_arr(env)["blocks"][0]
    assert b["layer"] == layers[1] and b["slot"] == slots["1:2"] and b["clip"] is None
    send(env, dict(cmd="tl_play"), frames=5)
    assert tl_playing(env) == {"1"} and env.live()["transport"]["playing"]["1"]["cell"] == [0, 2] and errors(env) == []


def test_a_cross_layer_move_with_a_slot_on_the_wrong_layer_is_refused_and_changes_nothing(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=4, slot=slots["0:0"]))
    bid = tl_arr(env)["blocks"][0]["id"]
    before = json.dumps(tl_arr(env))
    send(env, dict(cmd="tl_move", id=bid, layer=layers[1], slot=slots["0:1"]),           # that slot is on layer 0
         dict(cmd="tl_move", id=bid, layer=layers[1], slot=99999))
    assert len(errors(env)) == 2 and json.dumps(tl_arr(env)) == before


def test_a_move_in_time_on_the_same_layer_keeps_the_slot_and_a_same_layer_move_is_not_converted(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=4, slot=slots["0:0"]))
    bid = tl_arr(env)["blocks"][0]["id"]
    send(env, dict(cmd="tl_move", id=bid, beat=8), dict(cmd="tl_move", id=bid, layer=layers[0]))
    b = tl_arr(env)["blocks"][0]
    assert b["start"] == 8.0 and b["slot"] == slots["0:0"] and b["clip"] is None and errors(env) == []


def test_an_own_clip_block_moved_to_another_layer_keeps_its_clip(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=4, clip=dict(CLIP, id="own")))
    bid = tl_arr(env)["blocks"][0]["id"]
    send(env, dict(cmd="tl_move", id=bid, layer=layers[1], beat=2))
    b = tl_arr(env)["blocks"][0]
    assert b["layer"] == layers[1] and b["clip"]["id"] == "own" and b["slot"] is None and b["start"] == 2.0 and errors(env) == []


def test_a_cross_layer_move_is_one_undo_step(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=4, slot=slots["0:1"]))
    bid = tl_arr(env)["blocks"][0]["id"]
    send(env, dict(cmd="tl_move", id=bid, layer=layers[1]))
    send(env, dict(cmd="tl_undo"))
    b = tl_arr(env)["blocks"][0]
    assert b["layer"] == layers[0] and b["slot"] == slots["0:1"] and b["clip"] is None


def test_a_cross_layer_move_of_a_block_whose_slot_is_gone_is_an_error(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=4, slot=slots["0:1"]),
         dict(cmd="slot_clear", deck=0, layer=0, column=1))
    bid = tl_arr(env)["blocks"][0]["id"]
    send(env, dict(cmd="tl_move", id=bid, layer=layers[1]))
    assert errors(env)[-1]["cmd"] == "tl_move" and tl_arr(env)["blocks"][0]["layer"] == layers[0]


def test_a_move_on_the_same_layer_with_a_slot_switches_to_that_slot_and_a_slot_alone_is_refused(env):
    layers, slots = tl_rig(env)
    send(env, dict(cmd="tl_add", kind="block", layer=layers[0], start=0, length=4, slot=slots["0:0"]))
    bid = tl_arr(env)["blocks"][0]["id"]
    send(env, dict(cmd="tl_move", id=bid, layer=layers[0], slot=slots["0:2"]))
    assert tl_arr(env)["blocks"][0]["slot"] == slots["0:2"] and errors(env) == []
    send(env, dict(cmd="tl_move", id=bid, slot=slots["0:1"]))                       # no layer: nothing to attach it to
    assert len(errors(env)) == 1 and tl_arr(env)["blocks"][0]["slot"] == slots["0:2"]


def test_blackout_is_dark_even_with_a_sound_source_on_master(env):
    send(env, dict(cmd="set", path="comp/master", value=0.8),
         dict(cmd="driver_add", path="comp/master", spec=dict(kind="lfo", shape="square", rate_beats=1, mode="add", depth=1.0)))
    send(env, dict(cmd="blackout", op="on"), frames=30)
    for _ in range(40):                                  # across LFO phases: never any light
        run(env, 1)
        assert env._plan["master"] == 0.0
    send(env, dict(cmd="blackout", op="off"), frames=2)
    assert env.live()["safety"]["blackout"] is False


# ------------------------------------------------------------------ generators as sources (2026-12-06)
def test_slot_from_generator_fills_the_slot_with_a_generator_and_keeps_it_out_of_clip_paths(env):
    send(env, dict(cmd="slot_from_generator", deck=0, layer=1, column=2, generator="noise", g=3))
    assert errors(env) == []
    slot = comp(env)["decks"][0]["slots"]["1:2"]
    assert slot["clip"]["id"] == "gen:noise" and slot["name"] == "Noise" and "scale" in slot["gen"]
    send(env, dict(cmd="set", path="clip/0/1/2/gen/scale", value=9.0))
    assert errors(env) == [] and env.comp.slot(0, 1, 2).gen.base("scale") == 9.0     # a plain set: values, not structure
    env.request_path("gen:noise")
    env.flush()
    assert not [k for k in env.clip_paths if k.startswith("gen:")]


def test_only_empty_reaches_the_slot_through_the_lookup(env):
    send(env, dict(cmd="slot_from_generator", deck=0, layer=1, column=2, generator="noise", only_empty=True))
    assert errors(env) == []
    send(env, dict(cmd="slot_from_generator", deck=0, layer=1, column=2, generator="solid", only_empty=True))
    assert "filled a moment ago" in errors(env)[-1]["error"] and comp(env)["decks"][0]["slots"]["1:2"]["clip"]["id"] == "gen:noise"


@pytest.mark.parametrize("bad", ["nope", 7, None, "gen:noise", ""])
def test_slot_from_generator_rejects_an_unknown_generator_by_name(env, bad):
    (i,) = send(env, dict(cmd="slot_from_generator", deck=0, layer=1, column=3, generator=bad))
    assert errors(env)[-1]["id"] == i and errors(env)[-1]["cmd"] == "slot_from_generator"
    assert "unknown generator" in errors(env)[-1]["error"]          # review L1 / H16: the handler's own message
    assert "1:3" not in comp(env)["decks"][0]["slots"]


# ------------------------------------------------------------------ the flash limiter is a switch, off by default
def test_flash_limit_is_off_by_default_and_is_a_remembered_setting(env):
    assert env.flash_limit is False and env.live()["settings"]["flash_limit"] is False
    send(env, dict(cmd="settings", flash_limit=True))
    assert env.flash_limit is True and env.live()["settings"]["flash_limit"] is True
    assert env.settings.get("flash_limit") is True
    send(env, dict(cmd="settings", flash_limit=False))
    assert env.flash_limit is False and env.settings.get("flash_limit") is False


@pytest.mark.parametrize("bad", [1, 0, "on", None, [True]])
def test_flash_limit_takes_only_true_or_false(env, bad):
    n = len(env.live()["errors"])
    send(env, dict(cmd="settings", flash_limit=bad))
    assert env.flash_limit is False and len(env.live()["errors"]) == n + 1


# ------------------------------------------------------------------ review 2026-12-10: dark stays dark, and is never saved
def dark(env):
    return env.live()["safety"]["blackout"] is True and env._plan["master"] == 0.0


def test_a_new_show_while_blacked_out_stays_dark_until_restore(env):
    send(env, dict(cmd="set", path="comp/master", value=0.7), dict(cmd="blackout", op="on"))
    send(env, dict(cmd="show_new"), frames=3)
    assert dark(env) and env.live()["safety"]["blackout_restore"] == 1.0     # the new show's own master level
    send(env, dict(cmd="blackout", op="toggle"), frames=2)
    assert env.live()["safety"]["blackout"] is False and env._plan["master"] == 1.0 and errors(env) == []


def test_a_show_loaded_while_blacked_out_stays_dark_and_restore_brings_its_master(env):
    send(env, dict(cmd="set", path="comp/master", value=0.6), dict(cmd="show_save", name="lit"))
    env.flush()
    send(env, dict(cmd="set", path="comp/master", value=1.0), dict(cmd="blackout", op="on"))
    load(env, "lit")
    run(env, 3)
    assert dark(env) and env.live()["safety"]["blackout_restore"] == pytest.approx(0.6)
    send(env, dict(cmd="blackout", op="off"), frames=2)
    assert env._plan["master"] == pytest.approx(0.6) and env.live()["safety"]["blackout"] is False


def test_a_show_loaded_while_lit_is_not_blacked_out(env):
    send(env, dict(cmd="blackout", op="on"), dict(cmd="blackout", op="off"), dict(cmd="show_new"), frames=2)
    assert env.live()["safety"] == dict(blackout=False, blackout_restore=None, frozen=False) and env._plan["master"] == 1.0


def test_a_timeline_master_lane_cannot_light_a_blackout(env):
    send(env, dict(cmd="tl_add", kind="point", path="comp/master", beat=0, value=1.0))
    send(env, dict(cmd="blackout", op="on"))
    send(env, dict(cmd="tl_play"), frames=30)                        # a first play after the blackout
    assert dark(env)
    send(env, dict(cmd="tl_stop"), dict(cmd="tl_play"), frames=30)   # and a stop + play, which forgets hand take-overs
    assert dark(env)
    send(env, dict(cmd="blackout", op="off"), frames=5)
    assert env.live()["safety"]["blackout"] is False and env._plan["master"] == 1.0


def test_a_blackout_is_not_recorded_into_the_arrangement(env):
    send(env, dict(cmd="tl_rec", on=True, snap=1), dict(cmd="tl_play"), frames=10)
    send(env, dict(cmd="blackout", op="on"), frames=10)
    send(env, dict(cmd="blackout", op="off"), frames=10)
    send(env, dict(cmd="tl_stop"), dict(cmd="tl_rec", on=False))
    assert "comp/master" not in tl_arr(env)["lanes"] and errors(env) == []


def test_a_blackout_is_never_saved_the_restore_level_is(env):
    send(env, dict(cmd="set", path="comp/master", value=0.8), dict(cmd="blackout", op="on"))
    send(env, dict(cmd="show_save", name="dark"))
    run(env, 6, dt=1.0)                                              # past the autosave interval
    env.flush()
    state = env.tmp / "state"
    for f in (state / "shows" / "dark.json", state / "autosave.json"):
        assert json.loads(f.read_text("utf-8"))["params"]["master"]["base"] == pytest.approx(0.8), f.name
    assert dark(env) and master(env) == 0.0                          # saving changed nothing on stage
    now2 = FakeNow()
    eng2 = se.Engine(env.root, state, analyzer=FakeAnalyzer(), clock=Clock(now=now2), now=now2)
    try:
        assert eng2.comp.bank.base("master") == pytest.approx(0.8) and eng2.live()["safety"]["blackout"] is False
    finally:
        eng2.close()


def test_a_show_saved_dark_by_an_older_version_loads_with_a_master_the_panel_can_raise(env):
    send(env, dict(cmd="set", path="comp/master", value=0.0), dict(cmd="show_save", name="old-dark"))
    env.flush()
    send(env, dict(cmd="show_new"))
    load(env, "old-dark")
    assert master(env) == 0.0 and env.live()["safety"] == dict(blackout=False, blackout_restore=None, frozen=False)
    send(env, dict(cmd="blackout", op="toggle"))                     # nothing stored: a press does nothing ...
    assert master(env) == 0.0
    send(env, dict(cmd="set", path="comp/master", value=1), frames=2)   # ... and the panel's Raise master works
    assert env._plan["master"] == 1.0
    send(env, dict(cmd="blackout", op="on"))                         # the same file loaded while blacked out
    load(env, "old-dark")
    send(env, dict(cmd="blackout", op="off"))
    assert env.live()["safety"]["blackout"] is False
    send(env, dict(cmd="set", path="comp/master", value=1), frames=2)
    assert env._plan["master"] == 1.0 and env.live()["safety"]["blackout"] is False


# ------------------------------------------------------------------ review 2026-12-10: frame() never raises, blackout is last
def test_a_malformed_command_does_not_raise_or_drop_the_rest_of_the_batch(env):
    for bad in (dict(cmd=[]), dict(cmd={}), [], None, 7):
        env.submit(bad)
    env.submit(dict(cmd="set", path="layer/0/opacity", value=0.25))
    env.submit(dict(cmd="blackout", op="on"))
    run(env)                                                         # must not raise
    assert env.comp.layers[0].bank.base("opacity") == 0.25 and dark(env)
    assert len(errors(env)) == 5 and all("not a command" in e["error"] for e in errors(env))


def test_the_publishing_tail_cannot_stop_the_render_loop(env, monkeypatch):
    send(env, dict(cmd="blackout", op="on"))

    def boom(*a, **k):
        raise RuntimeError("packet builder broke")
    for name in ("_publish_live", "_publish_structure", "_tl_publish", "_autosave", "_settle_blackout"):
        monkeypatch.setattr(env, name, boom)
    send(env, dict(cmd="layer_add"))                                 # a structural change: structure and autosave are due
    plan = run(env, 6, dt=1.0)
    assert isinstance(plan, dict) and plan["master"] == 0.0 and "layers" in plan
    assert any("packet builder broke" in e["error"] for e in env._errors)


def test_the_forced_blackout_is_the_last_word_even_when_a_pilot_raises(env, monkeypatch):
    send(env, dict(cmd="set", path="comp/master", value=0.8),
         dict(cmd="driver_add", path="comp/master", spec=dict(kind="lfo", shape="square", rate_beats=1, mode="add", depth=1.0)))
    send(env, dict(cmd="blackout", op="on"), frames=5)

    def boom(*a, **k):
        raise RuntimeError("pilot broke")
    monkeypatch.setattr(env, "_showpilot_frame", boom)
    monkeypatch.setattr(env, "_copilot_frame", boom)
    for _ in range(40):                                              # across LFO phases
        assert run(env)["master"] == 0.0
    assert any("pilot broke" in e["error"] for e in env._errors)


# ------------------------------------------------------------------ the flash limiter is opt-in: never on unless switched on
def flash(env):
    return env.live()["flash_limit"]


OFF = dict(on=False, setting=False, auto=False, by=None)


def test_flash_limit_is_off_by_default_while_the_full_show_plays(env):
    assert flash(env) == OFF and env.flash_limit_in_force() is False
    send(env, dict(cmd="showpilot", on=True))
    assert flash(env) == dict(OFF, by="showpilot") and env.flash_limit_in_force() is False   # reported, not forced
    assert env.flash_limit is False and env.settings.get("flash_limit") is not True
    assert env.live()["settings"]["flash_limit"] is False and env.live()["settings"]["flash_limit_auto"] is False
    send(env, dict(cmd="showpilot", on=False))
    assert flash(env) == OFF


def test_flash_limit_is_off_by_default_while_the_copilot_is_on(env):
    send(env, dict(cmd="copilot", on=True))
    assert flash(env) == dict(OFF, by="copilot") and env.flash_limit_in_force() is False
    send(env, dict(cmd="copilot", on=False))
    assert flash(env) == OFF


def test_flash_limit_is_off_by_default_while_the_assistant_or_an_agent_sends_commands(env):
    for source in ("assistant", "agent", "mcp"):
        env.submit(dict(cmd="set", path="layer/0/opacity", value=0.5), source=source)
        assert env.flash_limit_in_force() is False
        run(env)
        assert flash(env) == dict(OFF, by="assistant"), source
        run(env, 2, dt=se.AGENT_FLASH_HOLD / 2 + 1)
        assert flash(env) == OFF, source


def test_the_auto_setting_limits_while_an_automatic_performer_plays(env):
    send(env, dict(cmd="settings", flash_limit_auto=True))
    assert env.settings.get("flash_limit_auto") is True and env.live()["settings"]["flash_limit_auto"] is True
    assert flash(env) == dict(OFF, auto=True) and env.flash_limit_in_force() is False   # nobody automatic plays
    send(env, dict(cmd="showpilot", on=True))
    assert flash(env) == dict(on=True, setting=False, auto=True, by="showpilot") and env.flash_limit_in_force() is True
    env.showpilot.paused = True                                       # the operator took over: the pilot plays nothing
    run(env)
    assert flash(env)["on"] is False
    env.showpilot.paused = False
    send(env, dict(cmd="showpilot", on=False), dict(cmd="copilot", on=True))
    assert flash(env) == dict(on=True, setting=False, auto=True, by="copilot")
    send(env, dict(cmd="copilot", on=False))
    env.submit(dict(cmd="set", path="layer/0/opacity", value=0.5), source="agent")
    assert env.flash_limit_in_force() is True                        # from the moment it is queued
    run(env)
    assert flash(env) == dict(on=True, setting=False, auto=True, by="assistant")
    run(env, 2, dt=se.AGENT_FLASH_HOLD / 2 + 1)
    assert flash(env) == dict(OFF, auto=True)
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.6))    # the operator's own command is not automatic
    assert flash(env)["on"] is False
    send(env, dict(cmd="settings", flash_limit_auto=False), dict(cmd="showpilot", on=True))
    assert flash(env) == dict(OFF, by="showpilot")


def test_the_performers_switch_alone_turns_the_limiter_on(env):
    send(env, dict(cmd="settings", flash_limit=True))
    assert flash(env) == dict(on=True, setting=True, auto=False, by=None) and env.flash_limit_in_force() is True
    send(env, dict(cmd="showpilot", on=True))
    assert flash(env) == dict(on=True, setting=True, auto=False, by="showpilot")
    send(env, dict(cmd="settings", flash_limit=False))               # the operator's own command (it pauses the Full show)
    assert flash(env)["on"] is False and env.flash_limit_in_force() is False and env.settings.get("flash_limit") is False


def test_the_auto_setting_is_checked_and_kept_between_runs(env):
    for bad in ("yes", 1, None):
        with pytest.raises(ValueError):
            env._cmd_settings(0, dict(cmd="settings", flash_limit_auto=bad), 0.0)
    assert env.settings.get("flash_limit_auto") is not True
    send(env, dict(cmd="settings", flash_limit_auto=True))
    assert env.settings.get("flash_limit_auto") is True and env.flash_limit_auto is True


# ------------------------------------------------------------------ review 2026-12-10: minor findings
def test_a_rejected_go_does_not_count_the_copilots_idea_as_taken(env, monkeypatch):
    calls = []
    env.copilot.proposal = dict(kind="test")
    monkeypatch.setattr(env.copilot, "went", lambda state: calls.append(state))
    send(env, dict(cmd="go", unit="fortnight"))
    assert "unknown launch unit" in errors(env)[-1]["error"] and calls == []
    send(env, dict(cmd="go", unit="now"))
    assert len(calls) == 1


def test_commands_the_full_show_queued_for_the_old_show_do_not_reach_the_new_one(env):
    env.submit(dict(cmd="show_new"))
    env.submit(dict(cmd="set", path="layer/0/opacity", value=0.3), source="showpilot")
    run(env, 2)
    assert env.comp.layers[0].bank.base("opacity") == 1.0 and env.live()["show"]["dirty"] is False
    env.submit(dict(cmd="set", path="layer/0/opacity", value=0.3), source="showpilot")    # one for the new show applies
    run(env)
    assert env.comp.layers[0].bank.base("opacity") == pytest.approx(0.3)


def test_after_a_restart_a_layer_is_selected_even_when_the_first_one_was_removed(env):
    send(env, dict(cmd="layer_remove", layer=0))
    assert errors(env) == []
    env.close()
    now2 = FakeNow()
    eng2 = se.Engine(env.root, env.tmp / "state", analyzer=FakeAnalyzer(), clock=Clock(now=now2), now=now2)
    try:
        assert eng2.live()["selected"] == dict(layer=0, cell=None)
    finally:
        eng2.close()


def test_a_timeline_edit_and_a_save_in_one_frame_leave_the_show_clean(env):
    send(env, dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=0, value=0.5), dict(cmd="show_save", name="tl"))
    env.flush()
    run(env, 2)
    assert env.live()["show"] == dict(name="tl", dirty=False)


def test_the_full_shows_own_set_does_not_take_a_timeline_lane_over_or_get_recorded(env):
    send(env, dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=0, value=0.0),
         dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=40, value=1.0),
         dict(cmd="tl_rec", on=True, snap=1), dict(cmd="tl_play"))
    run(env, 30)
    env.submit(dict(cmd="set", path="layer/1/opacity", value=0.4), source="showpilot")
    env.submit(dict(cmd="set", path="layer/0/opacity", value=0.9), source="showpilot")
    run(env, 10)
    assert env.live()["timeline"]["suspended"] == []
    send(env, dict(cmd="tl_stop"), dict(cmd="tl_rec", on=False))
    assert "layer/1/opacity" not in tl_arr(env)["lanes"] and errors(env) == []


def test_no_class_in_stage_defines_a_method_twice():
    """Two branches each added `Engine._show_json`; after the merge the second silently replaced the first."""
    import ast
    import collections
    bad = []
    for f in sorted((Path(se.__file__).parent).rglob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            plain = [x.name for x in node.body if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and not x.decorator_list]
            bad += [f"{f.name}:{node.name}.{k}" for k, v in collections.Counter(plain).items() if v > 1]
    assert bad == []


# ------------------------------------------------------------------ BLACKOUT from every side

@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("before", ["lit", "dimmed", "at 0", "at 0, lit by sound"])
@pytest.mark.parametrize("ops", [("toggle", "toggle"), ("on", "off")])        # key B and MIDI toggles; panel, phone, OSC, a held pad, agents
def test_blackout_is_the_same_from_every_side_and_everything_comes_back(env, ops, before, frozen):
    level = {"lit": 1.0, "dimmed": 0.35}.get(before, 0.0)
    send(env, dict(cmd="set", path="comp/master", value=level))
    if "sound" in before:
        send(env, dict(cmd="driver_add", path="comp/master", spec=dict(kind="lfo", shape="square", beats=4, mode="add", amount=1.0)))
    if frozen:
        send(env, dict(cmd="freeze", op="on"))
    seen = []
    env.lights = type("L", (), dict(active=False, frame=lambda s, sig, master, dark, held, limit: seen.append((dark, held)), stop=lambda s: None, close=lambda s: None))()
    try:
        send(env, dict(cmd="blackout", op=ops[0]))
        for _ in range(5):
            plan = env.frame(1 / 60)
            assert plan["master"] == 0.0 and env.mapping.dark is True and seen[-1] == (True, False), "picture, mapped surfaces and lights"
        send(env, dict(cmd="freeze", op="on"))                              # FREEZE in the dark holds the dark
        env.frame(1 / 60)
        assert env.mapping.dark is True and env.safety_state()["blackout"] is True and env.frozen is True
        send(env, dict(cmd="blackout", op=ops[1]))
        env.frame(1 / 60)
        assert env.mapping.dark is False and seen[-1] == (False, False) and env.frozen is False
        assert master(env) == pytest.approx(level) and errors(env) == []
    finally:
        env.lights = None


def test_a_blackout_with_the_master_at_0_is_never_saved(env):
    send(env, dict(cmd="set", path="comp/master", value=0.0), dict(cmd="show_save", name="plain"), dict(cmd="blackout", op="on"),
         dict(cmd="show_save", name="dark"))
    assert dark(env)
    env.flush()
    shows = env.tmp / "state" / "shows"
    plain, black = (json.loads((shows / f"{n}.json").read_text("utf-8")) for n in ("plain", "dark"))
    assert plain["params"]["master"] == black["params"]["master"] and "blackout" not in json.dumps(black) and set(plain) == set(black)
    send(env, dict(cmd="blackout", op="off"), dict(cmd="show_new"))
    load(env, "dark")
    assert master(env) == 0.0 and env.live()["safety"]["blackout"] is False and env.mapping.dark is False


@pytest.mark.parametrize("level", [1.0, 0.0])
def test_the_room_look_goes_out_with_every_blackout_and_comes_back(env, level):
    room = env.mapping.room
    send(env, dict(cmd="set", path="comp/room_on", value=1.0), dict(cmd="set", path="comp/master", value=level), dict(cmd="freeze", op="on"))
    assert room.level == level
    send(env, dict(cmd="blackout", op="on"), dict(cmd="freeze", op="on"))      # both at once, over a held picture
    assert room.level == 0.0 and env.mapping.dark is True
    send(env, dict(cmd="blackout", op="off"))
    assert room.level == level and env.mapping.dark is False and errors(env) == []


def test_a_blocks_transition_takes_the_wall_that_was_there_away(env):
    for col in (0, 1):
        slot_cell(env, 0, col)
    send(env, dict(cmd="layer_set", layer=0, transition=dict(kind="cut", beats=0)), dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=3)
    send(env, dict(cmd="layer_set", layer=0, transition=dict(kind="blocks", unit="seconds", seconds=1.0, beats=0)), frames=2)
    assert env.mapping.room.soon and env._plan["wall"] is None
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=1, unit="now"), frames=5)
    assert env._plan["wall"]["room"] is False and not env._plan["wall"]["shows"], "no measured room: over the whole picture"
    run(env, 70)
    assert env._plan["wall"] is None
    send(env, dict(cmd="set", path="comp/room_kind", value=2.0), dict(cmd="set", path="comp/room_on", value=1.0), frames=3)
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=5)
    assert env._plan["wall"]["room"] is True and env._plan["wall"]["shows"] and env._plan["wall"]["phase"] >= 0.3
    run(env, 70)
    assert env._plan["wall"] is None and env.comp.bank.base("room_on") == 0.0 and not env.mapping.room.gone and errors(env) == []


def test_hands_that_are_switched_on_stand_alone_unless_a_shape_is_asked_for_afterwards(env):
    base = env.comp.bank.base
    send(env, dict(cmd="set", path="comp/room_shape", value=2.0), dict(cmd="set", path="comp/room_hands", value=2.0))
    assert base("room_hands") == 2.0 and base("room_shape") == 0.0
    send(env, dict(cmd="set", path="comp/room_shape", value=2.0), dict(cmd="set", path="comp/room_hands", value=1.0))
    assert base("room_shape") == 2.0, "asked for with the hands there: both stay"
    send(env, dict(cmd="set", path="comp/room_hands", value=0.0), dict(cmd="mudra", names=["gyan"]))
    assert base("room_hands") == 2.0 and base("room_shape") == 0.0 and errors(env) == []
    send(env, dict(cmd="mudra", names=[]), dict(cmd="mudra", save="wave", pose=[0.1] * 19), dict(cmd="mudra", names=["wave", "gyan"]), dict(cmd="set", path="comp/room_hands", value=0.0), dict(cmd="mudra", forget="wave"))
    assert base("room_hands") == 0.0, "to forget a pose brings no hands"
    send(env, dict(cmd="set", path="comp/room_shape", value=2.0), dict(cmd="set", path="comp/room_hands", value=2.0), dict(cmd="undo"))
    assert base("room_hands") == 0.0 and base("room_shape") == 0.0
    send(env, dict(cmd="undo"))
    assert base("room_shape") == 2.0 and errors(env) == []
