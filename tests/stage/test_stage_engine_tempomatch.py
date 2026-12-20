"""The engine's tempo match: the setting, when the music's tempo counts as known, the sidecar's motion block for the
transport, and following a locked audio tempo. See stage.tempomatch."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from test_stage_engine import CLIP, env, make_clip, run, send  # noqa: E402,F401
from loopkit import library as lk_lib  # noqa: E402
from loopkit import sidecar as lk_sc  # noqa: E402
from stage import library as sl  # noqa: E402


def tm(env):
    return env.live()["tempo_match"]


def test_default_is_off_and_nothing_is_known(env):
    run(env)
    assert env.tempo_match == "off" and tm(env) == dict(mode="off", known=False, source=None)
    assert env.transport.tempo_match == "off" and env.transport.tempo_known is False


def test_setting_is_remembered_and_checked(env):
    send(env, dict(cmd="settings", tempo_match="auto"))
    assert env.tempo_match == "auto" and env.settings.get("tempo_match") == "auto" and tm(env)["mode"] == "auto"
    assert env.transport.tempo_match == "auto"
    n = len(env.live()["errors"])
    send(env, dict(cmd="settings", tempo_match="warp"))
    assert env.tempo_match == "auto" and len(env.live()["errors"]) == n + 1
    send(env, dict(cmd="settings", tempo_match="half-double"))
    assert env.tempo_match == "half-double"
    send(env, dict(cmd="settings", tempo_match="off"))
    assert env.tempo_match == "off"


def test_a_typed_tempo_or_taps_make_it_known(env):
    send(env, dict(cmd="settings", tempo_match="auto"))
    assert tm(env)["known"] is False
    send(env, dict(cmd="bpm", value=100))
    assert tm(env) == dict(mode="auto", known=True, source="ctl")
    assert env.transport.tempo_known is True


def test_taps_count(env):
    send(env, dict(cmd="settings", tempo_match="auto"))
    send(env, dict(cmd="tap"))
    env.now.advance(0.5)
    send(env, dict(cmd="tap"))
    assert tm(env)["known"] is True and tm(env)["source"] == "tap"


def test_the_sidecar_motion_block_reaches_the_transport(env):
    cid = make_clip(env.root, "mo-clip", beats=4)
    p = lk_lib.clip_paths(env.root, "mo-clip").sidecar
    d = lk_sc.load(p)
    d["motion"] = dict(source="estimated", method="autocorr-v1", bpm=120.0, beats=4.0, confidence=0.9,
                       phase_offset_beats=0.25, phase_strength=0.8, peak_frames=[3, 15, 27, 39], raw_bpm=120.0)
    lk_sc.save(p, d)
    lib = sl.Library(env.root)
    lib.rescan()
    env.library = lib
    got = env._clip_motion(cid)
    assert got["phase_offset_beats"] == 0.25 and got["source"] == "estimated"
    assert env._clip_motion("no-such-clip") is None
    run(env)
    assert env.transport.motion_of(cid)["confidence"] == 0.9


def test_a_clip_without_motion_has_none(env):
    cid = make_clip(env.root, "plain", beats=4)
    lib = sl.Library(env.root)
    lib.rescan()
    env.library = lib
    assert env._clip_motion(cid) is None


def audio(env, tempo, conf, seconds, step=0.1):
    env.an.f["tempo"], env.an.f["tempo_confidence"] = tempo, conf
    for _ in range(int(seconds / step)):
        env.now.advance(step)
        env.frame(step)


def test_auto_follows_a_steady_confident_audio_tempo(env):
    send(env, dict(cmd="settings", tempo_match="auto"))
    audio(env, 100.0, 0.9, 2.0)
    assert tm(env)["known"] is False                       # not yet steady for long enough
    audio(env, 100.0, 0.9, 2.5)
    assert tm(env) == dict(mode="auto", known=True, source="audio")
    assert env.clock.bpm == pytest.approx(100.0, abs=0.5)


def test_a_weak_or_wandering_audio_tempo_is_not_followed(env):
    send(env, dict(cmd="settings", tempo_match="auto"))
    audio(env, 100.0, 0.3, 6.0)
    assert tm(env)["known"] is False and env.clock.bpm == pytest.approx(120.0)
    for t in (100.0, 130.0, 100.0, 130.0, 100.0, 130.0):
        audio(env, t, 0.9, 1.5)
    assert tm(env)["known"] is False


def test_off_never_follows_audio_and_a_set_tempo_is_not_overridden(env):
    audio(env, 100.0, 0.9, 6.0)
    assert env.clock.bpm == pytest.approx(120.0) and tm(env)["known"] is False
    send(env, dict(cmd="settings", tempo_match="auto"), dict(cmd="bpm", value=140))
    audio(env, 100.0, 0.9, 6.0)
    assert env.clock.bpm == pytest.approx(140.0, abs=0.5) and tm(env)["source"] == "ctl"


def test_offline_marks_its_soundtrack_tempo_known(env):
    env.set_music_tempo_known("soundtrack")
    send(env, dict(cmd="settings", tempo_match="auto"))
    assert tm(env) == dict(mode="auto", known=True, source="soundtrack")
