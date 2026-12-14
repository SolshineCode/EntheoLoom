"""3D scene physics (stage/scene_physics.py): several models in one box, bouncing off the walls and each other, pushed
by kicks, or passing through each other. Pure Python, no GL."""
import math
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import scene_physics as sp  # noqa: E402

V = dict(size=0.85, scene_bounce=1.0, scene_kick=0.5, scene_drift=0.3)


def run(sim, beats, vals=V, kicks=None, per=1 / 30):
    """Advance in ticks of `per` beats; `kicks` maps tick index -> kick counter value."""
    k = 0.0
    out = None
    n = int(round(beats / per))
    for i in range(n + 1):
        if kicks and i in kicks:
            k = kicks[i]
        out = sim.advance(i * per, vals, k)
    return out


def test_the_layout_depends_only_on_the_seed_and_the_count():
    assert sp.layout(4, 7, 0.85) == sp.layout(4, 7, 0.85)
    assert sp.layout(4, 7, 0.85) != sp.layout(4, 8, 0.85)
    assert len(sp.layout(3, 1, 0.85)) == 3


def test_the_layout_starts_inside_the_box_with_no_overlap():
    for n in range(1, sp.MAX_MEMBERS + 1):
        pl = sp.layout(n, 3, 0.85)
        for x, y, z, r in pl:
            assert abs(x) <= sp.ASPECT - r + 1e-9 and abs(y) <= 1.0 - r + 1e-9 and abs(z) <= sp.DEPTH
        for i in range(n):
            for j in range(i + 1, n):
                assert math.dist(pl[i][:3], pl[j][:3]) >= pl[i][3] + pl[j][3] - 1e-9 or n * 2 * pl[i][3] > 2 * sp.ASPECT


def test_members_stay_inside_the_box_whatever_the_kicks():
    sim = sp.SceneSim(4, 5)
    kicks = {i: float(i // 3) for i in range(0, 600, 3)}
    for i in range(600):
        pl = sim.advance(i / 30.0, dict(V, scene_kick=1.0, scene_drift=1.0), kicks.get(i, (i // 3)))
        for x, y, z, r in pl:
            assert abs(x) <= sp.ASPECT - r + 1e-6 and abs(y) <= 1.0 - r + 1e-6 and abs(z) <= max(sp.DEPTH - r, 0.0) + 1e-6


def test_a_head_on_elastic_pair_conserves_momentum_and_swaps_velocities(monkeypatch):
    monkeypatch.setattr(sp, "WANDER", 0.0)                    # a straight line, so the swap is exact
    sim = sp.SceneSim(2, 1)
    s = 0.3 * sp.DRIFT_MAX
    sim.p = [[-0.6, 0.0, 0.0], [0.6, 0.0, 0.0]]
    sim.v = [[s, 0.0, 0.0], [-s, 0.0, 0.0]]
    r = sp.radius(0.85)
    sim.advance(0.0, V, 0.0)
    before = sum(v[0] for v in sim.v)
    for i in range(1, 200):
        sim.advance(i / 30.0, V, 0.0)
        if sim.v[0][0] < 0:
            break
    assert sim.v[0][0] == pytest.approx(-s, rel=1e-6) and sim.v[1][0] == pytest.approx(s, rel=1e-6)
    assert sum(v[0] for v in sim.v) == pytest.approx(before, abs=1e-9)
    assert math.dist(sim.p[0], sim.p[1]) >= 2 * r - 1e-9


def test_bounce_zero_lets_them_pass_through_each_other(monkeypatch):
    monkeypatch.setattr(sp, "WANDER", 0.0)
    sim = sp.SceneSim(2, 1)
    s = 0.3 * sp.DRIFT_MAX
    sim.p = [[-0.6, 0.0, 0.0], [0.6, 0.0, 0.0]]
    sim.v = [[s, 0.0, 0.0], [-s, 0.0, 0.0]]
    vals = dict(V, scene_bounce=0.0)
    sim.advance(0.0, vals, 0.0)
    for i in range(1, 90):                         # 3 beats: they meet in the middle and carry on
        sim.advance(i / 30.0, vals, 0.0)
    assert sim.p[0][0] > 0.0 and sim.p[1][0] < 0.0
    assert sim.v[0][0] > 0.0 and sim.v[1][0] < 0.0


def test_a_kick_counter_step_gives_one_impulse_and_the_level_alone_gives_none():
    base, kicked = sp.SceneSim(3, 2), sp.SceneSim(3, 2)
    a = run(base, 2.0, kicks={0: 5.0})                       # the counter starts at 5: not a kick
    b = run(kicked, 2.0, kicks={0: 5.0, 30: 6.0})            # one kick at beat 1
    assert a != b
    c = run(sp.SceneSim(3, 2), 2.0, kicks={0: 5.0, 30: 6.0})
    assert b == c                                            # and the same inputs give the same answer, bit for bit


def test_kick_zero_ignores_kicks():
    a = run(sp.SceneSim(3, 2), 2.0, dict(V, scene_kick=0.0), kicks={0: 0.0})
    b = run(sp.SceneSim(3, 2), 2.0, dict(V, scene_kick=0.0), kicks={0: 0.0, 10: 1.0, 20: 2.0})
    assert a == b


def test_the_result_depends_on_the_beat_not_on_how_it_was_sliced_into_frames():
    a = run(sp.SceneSim(4, 9), 4.0, per=1 / 30)
    b = run(sp.SceneSim(4, 9), 4.0, per=1 / 15)
    c = run(sp.SceneSim(4, 9), 4.0, per=1 / 7.5)
    assert a == b == c


def test_a_long_stall_is_not_caught_up_step_by_step():
    sim = sp.SceneSim(4, 1)
    sim.advance(0.0, V, 0.0)
    t0 = time.perf_counter()
    sim.advance(1000.0, V, 0.0)                              # a thousand beats in one tick
    assert time.perf_counter() - t0 < 0.5
    assert sim.steps_done == math.floor(1000.0 * sp.STEPS_PER_BEAT)


def test_the_beat_going_backwards_holds_the_members():
    sim = sp.SceneSim(2, 1)
    run(sim, 2.0)
    held = sim.advance(1.0, V, 0.0)
    assert held == sim.advance(1.0, V, 0.0)


def test_drift_zero_settles_them_and_drift_keeps_them_moving():
    still = run(sp.SceneSim(3, 4), 8.0, dict(V, scene_drift=0.0))
    later = run(sp.SceneSim(3, 4), 8.1, dict(V, scene_drift=0.0))
    assert max(math.dist(a[:3], b[:3]) for a, b in zip(still, later)) < 1e-3
    a = run(sp.SceneSim(3, 4), 8.0, dict(V, scene_drift=1.0))
    b = run(sp.SceneSim(3, 4), 8.1, dict(V, scene_drift=1.0))
    assert max(math.dist(p[:3], q[:3]) for p, q in zip(a, b)) > 0.01


def test_size_sets_the_radius_and_the_radius_fits_the_box():
    assert sp.radius(1.0) == pytest.approx(sp.RADIUS)
    assert sp.radius(3.0) <= 1.0 and sp.radius(0.0) > 0.0


def test_bad_inputs_do_not_break_it():
    sim = sp.SceneSim(2, 1)
    for beat, k in ((float("nan"), 0.0), (0.0, float("nan")), (float("inf"), None), (1.0, "x"), (None, None)):
        pl = sim.advance(beat, dict(V, scene_kick=float("nan")), k)
        assert all(math.isfinite(c) for m in pl for c in m)


def test_one_tick_of_four_members_is_cheap():
    sim = sp.SceneSim(4, 1)
    vals = dict(V, scene_drift=1.0)
    ts = []
    for i in range(400):                                     # 120 bpm at 60 fps: half a beat... 1/30 beat a tick
        t0 = time.perf_counter()
        sim.advance(i / 30.0, vals, float(i // 15))
        ts.append(time.perf_counter() - t0)
    ts.sort()
    assert ts[len(ts) // 2] < 0.002                          # generous: measured about 0.1 ms on the show laptop


# ---------------------------------------------------------------- 2026-12-13 (later): phasing through is the default
def test_by_default_they_pass_through_each_other():
    assert sp.DEFAULTS["scene_bounce"] == 0.0


def overlaps(sim, beats, vals, per=1 / 30, kicks=None):
    """Per tick, the set of pairs that overlap."""
    out = []
    k = 0.0
    for i in range(int(round(beats / per)) + 1):
        if kicks and i in kicks:
            k = kicks[i]
        pl = sim.advance(i * per, vals, k)
        out.append({(a, b) for a in range(len(pl)) for b in range(a + 1, len(pl))
                    if math.dist(pl[a][:3], pl[b][:3]) < pl[a][3] + pl[b][3]})
    return out


def test_passing_through_they_meet_and_come_apart_again_and_never_sit_merged():
    vals = dict(sp.DEFAULTS)
    for seed in range(6):
        ov = overlaps(sp.SceneSim(4, seed), 96.0, vals)
        longest, run_, met = {}, {}, set()
        for t in ov:
            for pr in list(run_):
                if pr not in t:
                    longest[pr] = max(longest.get(pr, 0), run_.pop(pr))
            for pr in t:
                run_[pr] = run_.get(pr, 0) + 1
                met.add(pr)
        for pr, n in run_.items():
            longest[pr] = max(longest.get(pr, 0), n)
        assert met, seed                                             # they do meet
        assert max(longest.values()) <= 6 * 30, (seed, longest)      # and come apart: no meeting lasts 6 beats
        # (with four members at the default size some pair is crossing most of the time: that is the look)


def test_a_middle_bounce_makes_some_meetings_bounce_and_the_rest_pass_the_same_way_every_time():
    vals = dict(sp.DEFAULTS, scene_bounce=0.5, scene_drift=0.8)
    a, b = sp.SceneSim(4, 3), sp.SceneSim(4, 3)
    run(a, 96.0, vals)
    run(b, 96.0, vals)
    assert a.met == b.met and a.met["bounced"] > 0 and a.met["passed"] > 0
    full = sp.SceneSim(4, 3)
    run(full, 96.0, dict(vals, scene_bounce=1.0))
    assert full.met["passed"] == 0 and full.met["bounced"] > 0
    none = sp.SceneSim(4, 3)
    run(none, 96.0, dict(vals, scene_bounce=0.0))
    assert none.met["bounced"] == 0 and none.met["passed"] > 0


def test_phase_fades_members_in_turn_and_loops_every_phase_period():
    n = 4
    assert sp.fades(3.3, n, 0.0) == [0.0] * n
    seen_hi, seen_lo = [0.0] * n, [1.0] * n
    for i in range(800):
        beat = i * sp.PHASE_BEATS / 800
        f = sp.fades(beat, n, 1.0)
        assert sum(1 for v in f if v > 0.5) <= 1                     # one at a time
        assert f == pytest.approx(sp.fades(beat + sp.PHASE_BEATS, n, 1.0), abs=1e-9)
        seen_hi = [max(a, b) for a, b in zip(seen_hi, f)]
        seen_lo = [min(a, b) for a, b in zip(seen_lo, f)]
    assert min(seen_hi) > 0.99 and max(seen_lo) < 0.01
    assert sp.fades(1.0, 3, 0.5) == pytest.approx([0.5 * v for v in sp.fades(1.0, 3, 1.0)])
    assert sp.fades(float("nan"), 2, 1.0) == [0.0, 0.0] and sp.fades(1.0, 2, float("nan")) == [0.0, 0.0]
