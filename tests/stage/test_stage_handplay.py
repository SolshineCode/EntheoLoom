"""stage.mapping.handplay and touches: the drawn hands touch real things on the beat, and the light there answers. The drawing tests need a graphics card, are small and off screen."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("cv2")
from stage.mapping import handplay as P, hands as H, room as R, things as T, touches as A  # noqa: E402
from test_stage_neon import NEON, steady  # noqa: E402
from test_stage_room_look import Show, box, ctx, store  # noqa: E402,F401
from test_stage_things import room  # noqa: E402

PLAY = dict(NEON, room_play=1.0, room_sweep=0.0)
W, Hh = 320, 200


class Stand:
    """A room look without a window: the engine's part, frame by frame."""

    def __init__(self, st=None, bpm=120.0, **v):
        self.st = st or room()
        self.r, self.bpm, self.beat, self.fps = self.st.room, bpm, 0.0, 30
        self.r.things = T.Finder(threaded=False)
        self.r.play.threaded = False
        self.r.things.want(self.st.output().set)
        self.v = dict(PLAY, **v)

    def step(self, **kw):
        self.beat += self.bpm / 60 / self.fps
        self.r.frame(self.v, 1 / self.fps, sig=dict(beat=self.beat, bpm=self.bpm, beats_per_bar=4, phrase_beats=16, level=0.4), **kw)
        self.bodies = self.r.sweeps.hands.bodies(self.r.space((W, Hh)))
        return self.r.play


def only(do):
    return {f"room_play_{a}": float(a == do) for a in P.ACTIONS}


def run(s, seconds, each=lambda: None):
    for _ in range(int(seconds * s.fps)):
        s.step()
        each()


# ------------------------------------------------------------------ truth of contact

@pytest.mark.parametrize("do", ["knock", "stroke", "pinch", "draw"])
@pytest.mark.parametrize("seen", [dict(), dict(room_seen=1.0, room_vx=0.5, room_vy=0.25, room_vz=-0.3)])
def test_the_drawn_fingertip_is_on_the_thing_when_it_touches_and_on_the_beat(do, seen):
    s, got = Stand(**only(do), room_play_life=1.0, **seen), []

    def look():
        log = s.r.play.log
        if len(log) > len(got):
            beat, name, sid, x, y = log[-1]
            tips = [f for f in s.r.sweeps.hands.fingertips()]
            near = min(math.hypot(f[0] - x, f[1] - y) for k, f in enumerate(tips) if k % 5 == 1)
            got.append((s.beat - beat, near, name, sid))
    run(s, 16, look)
    assert len(got) >= 3, "it plays"
    assert all(-1e-9 <= late < 0.07 for late, *_ in got), "on the beat, to a frame"
    assert max(near for _, near, *_ in got) < 1.0, "to a pixel"
    assert {name for *_, name, _ in got} == {do}
    beats = [b for b, *_ in s.r.play.log]
    assert all(abs(b * 2 - round(b * 2)) < 0.02 for b in beats)


def test_strokes_go_to_leaves_and_run_along_them():
    s, on = Stand(**only("stroke"), room_play_life=1.0), []

    def look():
        for p in s.r.play.plans.values():
            u = (s.beat - p.hit) * p.beat
            if 0.02 < u < p.more - 0.02:
                r = P.ACTS["stroke"](u, p.beat, p.target)
                on.append(s.r.things.now.at(r.x, r.y) == p.target.thing.n)
                assert p.target.thing.kind == "leaf"
    run(s, 20, look)
    assert len(on) > 100 and np.mean(on) > 0.95


@pytest.mark.parametrize("big", [0.35, 0.56, 0.9])
def test_hands_stay_whole_in_the_picture_while_they_play(big):
    s, out = Stand(room_play_life=1.0, room_hand_big=big), []

    def look():
        hands, space = s.r.sweeps.hands, s.r.space((W, Hh))
        for o, (b, m) in zip(hands.each, s.bodies):
            if o.x[18] < 0.95:                                          # still coming out of the wall: not hand play's
                continue
            lo, hi, _ = hands._extent(space, hands._keys(b[None], m[None]), [float(np.linalg.norm(m[:3, 1]))])
            out.append(float(np.maximum(-lo, hi - 1.0).max()))            # what the picture's edge cuts off, in shares of it
    run(s, 25, look)
    most = 0.0 if big < 0.6 else 0.012                                   # a very large hand may lose a sliver on its way
    assert max(out) <= most, (np.percentile(out, 99), max(out))


def test_nothing_jumps():
    s, was, jump = Stand(room_play_life=1.0), {}, []

    def look():
        for k, f in enumerate(s.r.sweeps.hands.fingertips()):
            if k in was:
                jump.append(math.hypot(f[0] - was[k][0], f[1] - was[k][1]) / W)
            was[k] = f
    run(s, 25, look)
    assert max(jump) < 0.09, "no fingertip crosses a tenth of the picture within a thirtieth of a second"


# ------------------------------------------------------------------ choice, phrases, wishes

def test_it_chooses_by_itself_takes_turns_and_rests():
    s, hands, busy = Stand(room_play_life=0.6), [], []

    def look():
        for h, p in s.r.play.plans.items():
            if (h, p.hit) not in hands:
                hands.append((h, p.hit))
        busy.append(bool(s.r.play.plans))
    run(s, 60, look)
    assert {n for _, n, *_ in s.r.play.log} and len(hands) >= 8
    assert {h for h, _ in hands} == {0, 1}
    assert 0.2 < np.mean(busy) < 0.95, "there are rests"
    quiet = Stand(room_play_life=0.05)
    some = []
    run(quiet, 60, lambda: some.append(bool(quiet.r.play.plans)))
    assert 0 < np.mean(some) < np.mean(busy)


def test_a_bare_wall_is_enough_and_so_is_a_mapping_without_shapes():
    for st in (store(dict(corners=box(0, 0, W, Hh))), store()):
        s = Stand(st, room_play_life=1.0)
        run(s, 20)
        assert s.r.play.log and s.r.play.error == ""


def test_an_action_can_be_asked_for_and_falls_on_the_bar():
    s = Stand(room_play_life=0.0)
    run(s, 2)
    s.r.play.ask("knock", "back wall", "bar", "left")
    s.r.play.ask("stroke", "small leaf")
    run(s, 12)
    a, b = s.r.play.log[0], s.r.play.log[-1]
    assert a[1] == "knock" and a[2] == 1 and a[0] % 4 == 0
    assert b[1] == "stroke" and b[2] == 5 and b[0] % 4 == 0 and b[0] > a[0], "one after the other"
    for bad in (dict(do="punch"), dict(do="knock", at="dragon"), dict(do="knock", when="never"), dict(do="knock", hand="third")):
        with pytest.raises(ValueError):
            s.r.play.ask(**bad)
    assert "Back wall" in s.r.play.words()


def test_only_the_chosen_things_are_touched_and_unknown_ones_do_not_stop_it():
    s = Stand(room_play_life=1.0)
    s.r.play.pick([3])
    run(s, 25)
    assert s.r.play.log and {sid for _, _, sid, *_ in s.r.play.log} == {3}
    s.r.play.pick([99])
    n = len(s.r.play.log)
    run(s, 20)
    assert s.r.play.log[-1][0] > s.beat - 30 and n


def test_every_action_works_by_itself():
    for do in P.ACTIONS:
        s, codes = Stand(**only(do), room_play_life=1.0), set()
        run(s, 14, lambda: codes.update(a.code for a in s.r.touches.each.values()))
        assert {n for _, n, *_ in s.r.play.log} == {do}, do
        assert codes, do


def test_every_drumming_finger_falls_on_the_table():
    s, on = Stand(**only("drum"), room_play_life=1.0), []

    def look():
        for _, _, sid, x, y in s.r.play.log[-1:]:
            t = s.r.things.now
            on.append(t.edge(x, y, t.named(sid).n)[4] < 1.0)
    run(s, 15, look)
    assert len(on) > 50 and np.mean(on) > 0.95


def test_the_ball_goes_to_and_fro_and_is_in_the_hand_that_catches_it():
    s, near = Stand(**only("throw"), room_play_life=0.0), []
    run(s, 3)
    s.r.play.ask("throw", "pot", "beat")

    def look():
        b = s.r.play._ball
        for beat, who, x, y in (b["flights"] if b else ()):
            if who >= 0 and 0 <= s.beat - beat < 0.067:
                got = s.r.touches.ball
                palms = [(f @ (bo[0] @ P.PALM))[:3] for bo, f in s.bodies]
                px = P.pixels(s.r.space((W, Hh)), np.array(palms))
                near.append((math.hypot(got[0] * W - x, got[1] * Hh - y), float(np.hypot(px[:, 0] - got[0], (px[:, 1] - got[1]) * Hh / W).min())))
    run(s, 9, look)
    assert len(near) >= 4 and max(a for a, _ in near) < 8 and max(b for _, b in near) < 0.03


def test_a_hand_with_nothing_to_do_goes_into_the_wall_and_comes_when_it_is_called():
    s, away, there = Stand(room_play_life=0.3), [], []

    def look():
        for o in s.r.sweeps.hands.each:
            (there if o.n in s.r.play.plans else away).append(o.x[18])
    run(s, 60, look)
    assert min(there) > 0.9 and np.mean(np.array(away) < 0.05) > 0.15 and len(s.r.play.log) > 4


def test_at_the_wall_it_chooses_places_where_one_sees_the_hand():
    s, seen = Stand(**only("knock"), room_play_life=1.0), []
    whole = s.r.play._whole
    begin = s.r.play._begin
    s.r.play._begin = lambda *a, **k: (seen.append(a[7][1][2]), begin(*a, **k))[1]
    run(s, 40)
    assert whole and len(seen) >= 6 and max(seen) < 0.12 and np.mean(seen) < 0.05


def test_the_resting_hand_is_lower_and_darker_than_the_one_that_plays():
    s = Stand(**only("knock"), room_play_life=0.0)
    run(s, 3)
    y = np.mean([f[1] for f in s.r.sweeps.hands.fingertips() if f[5] == 0])
    s.r.play.ask("knock", "back wall", "now", "right")
    while not s.r.play.log:
        s.step()
    rest, act_ = s.r.play.bright(2)
    assert rest < 0.75 and act_ > 1.4
    assert np.mean([f[1] for f in s.r.sweeps.hands.fingertips() if f[5] == 0]) > y


def test_acts_are_functions_of_progress():
    t = P.Target(None, 100.0, 60.0, path=((100.0, 60.0), (140.0, 60.0)))
    for do in P.ACTIONS:
        c = P.contact(do, t)
        r, sure = P.act(do, c, t)
        assert r.goal.shape == (25,) and np.isfinite(r.goal).all() and sure > 0.99
        assert r.out < 0.01 or do == "throw"
        assert P.act(do, 0.0, t)[1] == 0.0 and P.act(do, 1.0, t)[1] < 0.02


def test_without_music_and_through_jumps_of_the_clock_it_goes_on():
    s = Stand(room_play_life=1.0)
    for k in range(60 * 20):
        s.r.frame(s.v, 1 / 60)
        s.r.sweeps.hands.bodies(s.r.space((W, Hh)))
    assert s.r.play.log
    s = Stand(room_play_life=1.0)
    run(s, 8)
    s.beat -= 300
    run(s, 10)
    s.beat += 5000
    run(s, 10)
    assert s.r.play.log[-1][0] > s.beat - 30


def test_off_it_is_not_there_and_freeze_and_lean_mode_stop_it():
    s = Stand(room_play=0.0)
    run(s, 1)
    assert s.r.sweeps.hands.play is None and not s.r.sweeps.hands.on and s.r.play.words() == ""
    s.v["room_play"] = 1.0
    run(s, 8)
    assert s.r.sweeps.hands.on, "it brings the hands along"
    a = s.r.play.beat
    s.step(frozen=True)
    assert s.r.play.beat == a
    s.v["room_play"] = 0.0
    run(s, 4)
    assert s.r.sweeps.hands.play is None and not s.r.play.plans and not s.r.sweeps.hands.on
    s.v["room_play"], s.r.lean = 1.0, "simple"
    assert not s.r.play.on


def test_a_mudra_that_is_wished_for_comes_even_in_lively_play():
    s = Stand(room_play_life=1.0)
    run(s, 8)
    s.r.mudras.play(["gyan"], 0)
    run(s, 9)
    assert any(o.told is not None and o.told[2] > 0.9 or s.r.mudras.tell(o.n) is None or s.r.mudras.tell(o.n).hold > 0.9 for o in s.r.sweeps.hands.each)
    assert not s.r.play.plans


def test_when_the_look_goes_off_or_the_things_are_lost_nothing_stays():
    s = Stand(**only("hold"), room_play_life=1.0)
    while not any(a.held for a in s.r.touches.each.values()):
        s.step()
    s.v["room_on"] = 0.0
    for _ in range(300):
        s.r.frame(s.v, 1 / 30, sig=dict(beat=s.beat, bpm=120.0))
    assert not s.r.play.plans and s.r.touches.count == 0 and s.r.play.much == 0 and s.r.sweeps.hands.play is None
    s = Stand(**only("throw"), room_play_life=1.0)
    while s.r.touches.ball is None:
        s.step()
    s.r.things.now = None
    run(s, 0.2)
    assert s.r.touches.ball is None and not s.r.play.plans


def test_the_second_hand_comes_out_of_the_wall_and_goes_back_into_it():
    s = Stand(room_play=0.0, room_hands=1.0)
    run(s, 4)
    assert len(s.bodies) == 1
    s.v["room_play"] = 1.0
    s.step()
    left = s.r.sweeps.hands.each[0]
    assert left.x[18] < 0.2, "not there at once"
    run(s, 5)
    assert left.x[18] > 0.9 and len(s.bodies) == 2
    s.v["room_play"] = 0.0
    s.step()
    assert len(s.bodies) == 2
    run(s, 6)
    assert len(s.bodies) == 1


def test_with_the_flash_limiter_on_the_light_answers_twice_a_second_at_most():
    s, seen = Stand(**only("drum"), room_play_life=1.0, bpm=170.0), []
    beats = lambda: [b for b, *_ in s.r.play.log]
    for _ in range(30 * 14):
        s.step(limiter=True)
        seen += [b for b in beats() if b not in seen]
    gaps = np.diff(sorted(seen)) * s.r.play.spb
    assert len(seen) >= 5 and gaps.min() > 0.45
    u = s.r.touches
    u.touched(A.Touch(1, 0.5, 0.5))
    assert u.uniforms((1920, 1080), 5.0)["tC"][:, 0].max() / (5.6 * 5.0) <= R.CALM_HZ


def test_a_wish_is_not_forgotten_when_the_clock_jumps_back():
    s = Stand(room_play_life=0.0)
    run(s, 40)
    s.r.play.ask("knock", "back wall", "beat")
    run(s, 3)
    n = len(s.r.play.log)
    s.beat -= 60
    run(s, 1)
    s.r.play.ask("knock", "back wall", "beat")
    run(s, 5)
    assert len(s.r.play.log) > n


# ------------------------------------------------------------------ answers do not care who touched

def test_answers_live_and_die_and_there_are_never_too_many():
    a = A.Answers()
    a.frame(0.0, T.find(room().output().set))
    keys = [a.touched(A.Touch(1, 0.1 * k, 0.5)) for k in range(12)]
    assert a.count == A.MOST and len(set(keys)) == 12
    assert a.uniforms((W, Hh))["touches"] == 0, "what gives no light yet is not drawn"
    a.frame(1 / 60)
    u = a.uniforms((W, Hh))
    assert u["touches"] == A.MOST and u["tA"].dtype == np.float32
    for _ in range(420):
        a.frame(1 / 60)
    assert a.count == 0
    assert a.touched(A.Touch(4, 0.5, 0.5, "land")) and a.each[max(a.each)].code == "tremble", "a leaf trembles whoever lands on it"
    assert a.touched(A.Touch(None, 0.5, 0.5), "none") is None
    k = a.touched(A.Touch(1, 0.5, 0.5, "brush"), held=True)
    for x in np.linspace(0.5, 0.6, 300):
        a.move(k, float(x), 0.5)
        a.frame(1 / 60)
    assert k in a.each and len(a.each[k].trail) <= A.TRAIL
    a.release(k)
    for _ in range(420):
        a.frame(1 / 60)
    assert a.count == 0
    with pytest.raises(ValueError):
        a.touched(A.Touch(1, float("nan"), 0.5))
    with pytest.raises(ValueError):
        a.touched(A.Touch(1, 0.5, 0.5, "bite"))


def test_a_persons_own_hand_touches_a_leaf_and_the_leaf_answers():
    s = Stand(room_play_life=0.0, room_hands=2.0, room_hand_big=0.4)
    run(s, 2)
    leaf = s.r.things.now.named("small leaf")
    at = [0.75]
    goal = P.POINT.copy()
    s.r.sweeps.hands.live = lambda n: (goal, 1.0, (0.0,) * 4, (0.0, math.pi / 2, 0.0, at[0], -0.25, 0.3)) if n == 0 else None
    got = []
    for k in range(60 * 6):
        at[0] = 0.75 - 1.5 * k / 360
        s.step()
        got += [t.touch for t in s.r.touches.each.values() if t.touch.who == "own hand 0"]
    assert any(t.thing == leaf.id and t.how == "pluck" for t in got), "its fingertip came over the leaf"


# ------------------------------------------------------------------ the picture

def drawn(show, answers, seconds, **v):
    out = []
    for _ in range(int(seconds * 60)):
        out.append(show.frame(values=dict(NEON, room_sweep=0.0, room_speed=0.0, **v), dt=1 / 60, settle=False).astype(int))
    return out


def test_a_knock_runs_through_the_lines_and_a_stroke_makes_only_its_leaf_tremble(ctx):  # noqa: F811
    st = room()
    show = Show(ctx, st)
    before = steady(show, room_sweep=0.0, room_speed=0.0).astype(int)
    st.room.things = T.Finder(threaded=False)
    t = st.room.things.want(st.output().set)
    assert np.abs(drawn(show, st.room.touches, 0.1)[-1] - before).max() <= 2, "nothing is touched, nothing changes"
    st.room.touches.touched(A.Touch(1, 0.15, 0.4))
    pics = drawn(show, st.room.touches, 0.7)
    d = [np.abs(p - before).sum(-1) for p in pics]
    y, x = np.mgrid[0:Hh, 0:W]
    r = np.hypot(x - 48, y - 80)
    far = [float((r * a)[a > 60].sum() / max(a[a > 60].sum(), 1)) for a in (d[8], d[35])]
    assert far[1] > far[0] + 15, "the ring runs outwards"
    drawn(show, st.room.touches, 5.0)
    leaf = t.named("small leaf")
    st.room.touches.touched(A.Touch(leaf.id, leaf.centre[0] / W, leaf.centre[1] / Hh, "pluck"))
    pics = drawn(show, st.room.touches, 0.5)
    change = np.abs(pics[-1] - before).sum(-1)
    inside = (t.label == leaf.n) & (t.dist < 0)
    outside = (t.dist > 8) | (t.label != leaf.n)
    assert change[inside].mean() > 12 and change[outside].mean() < 0.15 * change[inside].mean(), "the rest only steps back a little"


def test_blackout_stays_black_whatever_is_touched(ctx):  # noqa: F811
    st = room()
    show = Show(ctx, st)
    steady(show)
    st.room.things = T.Finder(threaded=False)
    st.room.things.want(st.output().set)
    st.room.touches.touched(A.Touch(1, 0.3, 0.4))
    assert show.frame(values=PLAY, dt=1 / 60, dark=True).max() == 0
    assert show.frame(values=dict(PLAY, room_kind=2.0), dt=1 / 60, dark=True).max() == 0


def test_blocks_sink_in_where_they_are_knocked_and_hands_stand_before_them(ctx):  # noqa: F811
    st = store(dict(corners=box(0, 0, W, Hh)))
    show = Show(ctx, st)
    v = dict(PLAY, room_kind=2.0, room_play=0.0, room_ripple=0.6, room_block=0.05)
    for _ in range(60):
        show.frame(values=v, dt=1 / 60)
    b = show.out._blocks

    def heights():
        return np.frombuffer(b.fields[b.now].read(), np.dtype("f2") if b.fields[b.now].dtype == "f2" else np.float32).reshape(128, -1)[:, :128].astype(float)
    a = heights()
    st.room.touches.touched(A.Touch(None, 0.5, 0.5))
    for _ in range(8):
        show.frame(values=v, dt=1 / 60, settle=False)
    c = heights()
    assert c[63:65, 63:65].mean() < 0.3 * a[63:65, 63:65].mean(), "sunk in round the finger"
    for _ in range(20):
        show.frame(values=v, dt=1 / 60, settle=False)
    assert (heights() - a).max() > 0.1, "then a wave runs out"
    v["room_play"] = 1.0
    st.room.touches.each.clear()
    for _ in range(90):
        pic = show.frame(values=v, dt=1 / 60, settle=False)
        time.sleep(0.002)
    assert show.out.gate.error == "" and st.room.sweeps.hands.on
    assert len(st.room.sweeps.hands.fingertips()) == 10 and pic.max() > 100
    light = []
    for on in (1.0, 0.5, 0.02):
        for _ in range(3):
            pic = show.frame(values=dict(v, room_on=on), dt=0.0, settle=False)
        light.append(float(np.abs(pic - 100).mean()))                     # the show behind it is a plain grey of 100
    assert light[0] > light[1] > light[2] and light[2] < 0.1 * light[0], "the look's fader holds for the hands too"
