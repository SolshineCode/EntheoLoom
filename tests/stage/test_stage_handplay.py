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
import anatomy  # noqa: E402
from stage.mapping import arm as Arm, handplay as P, hands as H, room as R, things as T, touches as A  # noqa: E402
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
    run(s, 28, look)                                                    # an act takes 6 to 8 s, from the wall and back into it
    assert s.r.play.error == ""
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
    assert len(on) > 40 and np.mean(on) > 0.95


# ------------------------------------------------------------------ an arm that can only do what an arm can do

@pytest.mark.parametrize("name", list(anatomy.ROOMS))
def test_no_hand_ever_does_what_no_person_could(name):
    p, w, acts = anatomy.run(name, 40)
    assert w.seen > 300 and sum(acts.values()) >= 4, "it plays"
    assert w.found["any"] == 0, (dict(w.found), w.worst)


@pytest.mark.parametrize("do", P.ACTIONS)
def test_every_act_is_one_a_person_could_do_at_any_tempo(do):
    for bpm in (74.0, 175.0):
        p, w, acts = anatomy.run("flat", 30, bpm=bpm, **only(do))
        assert acts[do] and w.found["any"] == 0, (bpm, dict(w.found), w.worst)


def test_an_arm_is_solved_exactly_and_refuses_what_it_cannot():
    r = Arm.Root(np.array([0.1, 0.2, 1.0]), 0, np.array([0, 0, -1.0]), np.array([0, -1.0, 0]), np.array([1.0, 0, 0]), 0.01, 0)
    tip = np.array([-3.0, 14.0, -10.0])
    s = Arm.State(0.6, 0.35, 14.0)
    X = (Arm.matrix(r, s) @ np.append(tip, 1.0))[:3]
    assert Arm.solve(r, tip, X) == pytest.approx(s)
    az, el, out = Arm.solve_all(r, r.at[None], tip[None], X[None])
    assert (az[0], el[0], out[0]) == pytest.approx(s) and np.allclose(Arm.matrices(r, r.at[None], az, el, out)[0], Arm.matrix(r, s))
    assert Arm.solve(r, tip, r.at) is None
    b = H.bones(np.r_[np.zeros(15), 0.3, math.radians(60), 0.0, 0.0])[0]
    assert Arm.wrong(s, 0, b) and not Arm.wrong(s, 0, H.bones(np.r_[np.zeros(15), 0.3, math.radians(-40), 0.0, 0.0])[0])
    assert Arm.wrong(s._replace(az=2.6), 0, H.bones(np.zeros(19))[0]), "not straight down, thumb inside out"


def test_what_no_arm_could_do_is_not_played_and_said():
    tiny = dict(corners=box(0, 0, W, Hh), name="Wall"), dict(corners=box(4, 4, W - 4, Hh - 4), role="object", name="Board")
    s = Stand(store(*tiny), room_play_life=0.0)
    run(s, 1)
    s.r.play.ask("press", "board", "now")
    run(s, 6)
    assert not s.r.play.log and "no arm" in s.r.play.error


def test_broken_off_in_mid_act_a_hand_goes_back_calmly():
    p, w, _ = anatomy.run("flat", 0), anatomy.Watch(1 / 30), None
    p = p[0]
    n = 0
    while not (p.r.play.plans and next(iter(p.r.play.shots[k] for k in p.r.play.plans), None) is not None and n > 30):
        p.step()
        w.look(p.bodies, p.space)
        n = n + 1 if p.r.play.out else 0
    p.v["room_play"] = 0.0
    for _ in range(90):
        p.step()
        w.look(p.bodies, p.space)
    assert w.found["any"] == 0 and not p.r.play.plans, (dict(w.found), w.worst)


# ------------------------------------------------------------------ choice, phrases, wishes

def test_it_chooses_by_itself_takes_turns_and_rests():
    s, hands, busy = Stand(room_play_life=0.6), [], []

    def look():
        for h, p in s.r.play.plans.items():
            if (h, p.hit) not in hands:
                hands.append((h, p.hit))
        busy.append(bool(s.r.play.plans))
    run(s, 90, look)
    assert {n for _, n, *_ in s.r.play.log} and len(hands) >= 8
    assert {h for h, _ in hands} == {0, 1}
    assert 0.2 < np.mean(busy) < 0.95, "there are rests"
    quiet = Stand(room_play_life=0.05)
    some = []
    run(quiet, 60, lambda: some.append(bool(quiet.r.play.plans)))
    assert 0 < np.mean(some) < np.mean(busy)


def test_the_hands_take_the_walls_colour_slowly_and_as_soon_as_it_is_seen():
    p = Stand().r.play
    p._dt = 1 / 30
    look = dict(tone=(0.2, 0.5), steps=4, fronts=[-9.0, -9.0])
    old = p._kin(look)
    new = [p._kin(dict(look, fronts=[0.5, -9.0])) for _ in range(300)]
    p._hue = None
    goal = p._kin(dict(look, steps=5))                                  # the same colour, once its front has left the picture

    def off(a, b):
        return abs(math.remainder(a - b, 1.0))
    assert off(old, goal) > 0.02 and off(new[-1], goal) < 0.002
    assert off(new[0], old) < 0.05 * off(old, goal), "no jump"


def test_an_arm_is_drawn_from_where_it_leaves_the_wall():
    s, seen = Stand(room_play_life=1.0), []

    def look():
        play, n = s.r.play, len(s.bodies)
        d = dict(touches=None, bodies=s.bodies, held=0.0, tone=(0.2, 0.5), steps=1, fronts=[-9.0])
        play.dress(d)
        for i, (_, m), root in zip((0, 1)[-n:] if n else (), s.bodies, d["roots"] or ()):
            if play.shots[i] is not None and root < -2.0:
                at = m[:3, 3] + m[:3, 1] * root                         # that far down the forearm
                seen.append(float(np.linalg.norm(at - play.shots[i].root.at)) / np.linalg.norm(m[:3, 1]))
    run(s, 12, look)
    assert len(seen) > 60 and max(seen) < 0.5, "to half a centimetre"


def test_no_arm_comes_out_of_a_corner():
    p, n = anatomy.Play("corner", bpm=112.0, room_play_life=1.0), 0
    for _ in range(60 * 30):
        p.beat += 112.0 / 60 / 30
        p.r.frame(p.v, 1 / 30, sig=dict(beat=p.beat, bpm=112.0, beats_per_bar=4, phrase_beats=16, level=0.5))
        space = p.r.space(p.size)
        for q in p.r.play.plans.values():
            off = space.normals @ q.root.at - space.off
            assert abs(off[q.root.wall]) < 0.2 * q.root.k and off[space.normals @ space.normals[q.root.wall] < 0.8].min(initial=9.0) > 2.4 * q.root.k
            n += 1
    assert n > 100


def test_no_act_on_a_wall_that_is_seen_edge_on():
    s, n = Stand(room_play_life=1.0), 0

    def look():
        nonlocal n
        eye = s.r.space((W, Hh)).eye
        for p in s.r.play.plans.values():
            d = eye - p.root.at
            assert p.root.n @ d / np.linalg.norm(d) > 0.6
            n += 1
    run(s, 40, look)
    assert n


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
    assert len(near) >= 4 and max(a for a, _ in near) < 8 and max(b for _, b in near) < 0.045


def test_acts_are_functions_of_progress():
    t = P.Target(None, 100.0, 60.0, path=((100.0, 60.0), (140.0, 60.0)))
    for do in P.ACTIONS:
        c = P.contact(do, t)
        r, sure = P.act(do, c, t)
        assert r.goal.shape == (25,) and np.isfinite(r.goal).all() and sure > 0.99
        assert r.out < 0.01 or do in ("throw", "press")                   # (a palm is as thick as that)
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
    seen = []
    run(s, 14, lambda: seen.append(s.r.sweeps.hands.on))
    assert any(seen), "it brings the hands along"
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
    assert s.r.touches.ball is None
    run(s, 2.5)
    assert not s.r.play.plans, "the hands went back calmly"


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
    st.room.play.threaded = False                                        # on a slow computer it would still be thinking when we look,
    st.room.things = T.Finder(threaded=False)                            # or looking for what is in the room
    st.room.things.want(st.output().set)
    st.room.touches.each.clear()
    for _ in range(90):
        pic = show.frame(values=v, dt=1 / 60, settle=False)
        time.sleep(0.002)
    assert show.out.gate.error == "" and st.room.sweeps.hands.on
    assert len(st.room.sweeps.hands.fingertips()) in (5, 10) and pic.max() > 100      # one hand or both; one that waits in the wall has no fingertips
    light = []
    for on in (1.0, 0.5, 0.02):
        for _ in range(3):
            pic = show.frame(values=dict(v, room_on=on), dt=0.0, settle=False)
        light.append(float(np.abs(pic - 100).mean()))                     # the show behind it is a plain grey of 100
    assert light[0] > light[1] > light[2] and light[2] < 0.1 * light[0], "the look's fader holds for the hands too"
