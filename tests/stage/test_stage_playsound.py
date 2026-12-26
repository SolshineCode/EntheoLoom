"""stage.playsound: one instrument heard through a microphone, on made-up notes with a room's noise (tools/play_sound_check.py makes them).
No input is opened. The limits here are loose; docs/PLAY_ALONG.md has the measured numbers, misses included."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import play_sound_check as C  # noqa: E402
from stage import player as pl  # noqa: E402
from stage import playsound as ps  # noqa: E402


@pytest.mark.parametrize("kind, snr, most_missed, most_false", [("pluck", 25, 0.10, 3), ("pluck", 15, 0.15, 3), ("bell", 25, 0.15, 6), ("bass", 25, 0.30, 24)])
def test_most_notes_in_a_noisy_room_are_heard_soon(kind, snr, most_missed, most_false):
    r = C.run(*C.scene(kind, 4, snr, True, 10, seed=3))
    assert r["missed"] <= most_missed * r["notes"] and r["false"] <= most_false
    assert np.median(r["delays"]) < 0.04


def test_a_room_alone_is_not_an_instrument():
    for gain in (0.0002, 0.001, 0.02):
        x = (C.noise(12 * C.SR, np.random.default_rng(4)) * gain).astype(np.float32)
        assert C.run(x, [])["false"] <= 1, gain
    assert C.run(np.zeros(5 * C.SR, np.float32), [])["false"] == 0


def test_the_note_is_found_and_goes_up_with_the_tune():
    r = C.run(*C.scene("pluck", 2, 30, False, 10, seed=1))
    assert r["pitch"] > 0.8


def follower(x, clock):
    f = ps.SoundFollower(C.SR, now=lambda: clock[0])
    for k in range(0, len(x) - C.BLOCK, C.BLOCK):
        clock[0] = (k + C.BLOCK) / C.SR
        f.feed(x[k:k + C.BLOCK])
        yield f


def scene(notes, seconds, quiet=1.0):
    rng = np.random.default_rng(0)
    x = C.noise(int(seconds * C.SR), rng) * 0.0003
    for t, m, hard in notes:
        y = C.note("pluck", m, hard, rng) * 0.1
        a = int(t * C.SR)
        x[a:a + len(y)] += y[:len(x) - a]
    return (x * quiet).astype(np.float32)


def test_loud_and_soft_playing_give_the_same_strengths_from_a_near_and_a_far_microphone():
    got = []
    for quiet in (1.0, 0.03):
        clock, hards, p = [0.0], [], pl.Player()
        f = None
        for f in follower(scene([(1, 60, 1.0), (2, 60, 0.15), (3, 60, 1.0), (4, 60, 0.4)], 5, quiet), clock):
            if p.sound is None:
                p.use("sound", 0.0, f)
            s = p.step(clock[0])
            if s["play.hit_n"] > len(hards):
                hards.append(0.0)
            if hards:
                hards[-1] = s["play.hard"]
        got.append(hards)
        assert len(hards) == 4 and hards[2] > hards[3] > hards[1]
    assert np.allclose(got[0], got[1], atol=0.05)


def test_the_same_names_come_out_as_from_midi_and_a_note_ends():
    clock, p, seen = [0.0], pl.Player(), []
    for f in follower(scene([(1, 72, 0.9)], 4), clock):
        if p.sound is None:
            p.use("sound", 0.0, f)
        seen.append((clock[0], p.step(clock[0])))
    assert set(seen[0][1]) == set(pl.IDLE)
    at = lambda t: next(s for a, s in seen if a >= t)      # noqa: E731
    assert at(0.9)["play.held"] == 0 and at(1.05)["play.held"] == 1 and at(3.8)["play.held"] == 0
    assert at(1.2)["play.pitch"] == pytest.approx(pl.pitch01(72), abs=0.02) and at(1.05)["play.hit"] > 0.4 and at(3.8)["play.level"] < 0.05


def test_broken_blocks_do_no_harm():
    f = ps.SoundFollower()
    for b in (np.zeros((0, 2)), np.full((512, 2), np.nan), np.full(700, np.inf), np.full((4096, 1), 1e30), np.zeros(5)):
        f.feed(b)
    f.skipped(100)
    hits, now = f.take()
    assert all(v is None or np.isfinite(v) for v in now.values())


def test_the_permit_is_off_at_first_and_ends_ten_minutes_after_the_last_playing():
    t = [0.0]
    p = ps.Permit(now=lambda: t[0])
    with pytest.raises(ValueError, match="Allow it first"):
        p.check()
    p.allow()
    p.check()
    t[0] = 599
    p.used()
    t[0] = 1190
    assert not p.over() and p.packet() == dict(on=True, left_s=9)
    t[0] = 1200
    assert p.over()
    p.forbid()
    with pytest.raises(ValueError):
        p.check()


def test_a_microphone_that_is_pulled_out_leaves_no_note_hanging():
    clock, p, f = [0.0], pl.Player(), None
    for f in follower(scene([(1, 72, 0.9)], 1.4), clock):
        if p.sound is None:
            p.use("sound", 0.0, f)
        s = p.step(clock[0])
    assert s["play.held"] == 1.0
    clock[0] += 1.0                                      # no more blocks arrive
    s = p.step(clock[0])
    assert s["play.held"] == 0.0 and s["play.level"] == 0.0
