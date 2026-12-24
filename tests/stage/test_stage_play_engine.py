"""Scenes of figures: the data, the sentences, the engine (stage/play). No graphics."""
import copy
import math
import time

import pytest

pytest.importorskip("cv2")
from stage.play.room import find
from stage.play import acts, figures, scene as Sc, testroom
from stage.play.at import At, spot
from stage.play.engine import Player, choose


@pytest.fixture(scope="module")
def room():
    return find(testroom.sset())


@pytest.fixture(scope="module")
def bare():
    return find(testroom.sset(only=("wall",)))


def one(**rule):
    return Sc.clean(dict(figures=[dict(kind="wisp")], rules=[dict(dict(when=dict(on="bars", every=4), act="peek", to=dict(kind="leaf")), **rule)]))


def play(p, room, beats, sig=None, dt=1 / 60, bpm=120, events=None):
    out = []
    for i in range(int(round(beats * 60 / bpm / dt))):
        b = i * dt * bpm / 60
        out.append((b, p.frame(b, dt, sig(b) if sig else {}, room, events(b) if events else ())))
    return out


def test_the_made_up_room_has_every_kind(room):
    assert {"leaf", "ledge", "pot", "cloth", "wall"} <= {t.kind for t in room.all}


def test_ready_made_scenes_are_valid_and_read_as_sentences():
    for s in Sc.READY.values():
        c = Sc.clean(copy.deepcopy(s))
        assert Sc.clean(c) == c
        for r in c["rules"]:
            t = Sc.text(c, r)
            assert t.endswith(".") and "None" not in t and "_" not in t
    s = one()
    assert Sc.text(s, s["rules"][0]) == "Every 4 bars the wisp peeks out from behind a leaf for 6 beats, and it answers in its own way."


@pytest.mark.parametrize("change, says", [
    (dict(rules=[dict(act="peek", who="nobody")]), "no figure"), (dict(rules=[dict(act="juggle")]), "can do"), (dict(figures=[dict(kind="dragon")]), "kind"),
    (dict(rules=[dict(act="peek", when=dict(on="noon"))]), "when"), (dict(rules=[dict(act="peek", to=dict(kind="sofa"))]), "to.kind"), (dict(extra=1), "not known"),
    (dict(rules=[dict(act="peek", when=dict(on="after", rule="r9"))]), "waits for"), (dict(figures=[dict(kind="wisp")] * 7), "at most"),
    (dict(figures=[dict(kind="model", model="../x")]), "model"), (dict(rules=[dict(act="peek", who=[])]), "no figure"), (dict(name="x" * 99), "letters")])
def test_what_is_wrong_is_said(change, says):
    with pytest.raises(ValueError, match=says):
        Sc.clean(dict(dict(figures=[dict(kind="wisp")], rules=[]), **change))


def test_a_rule_runs_on_its_bars_and_touches_a_leaf(room):
    got = play(Player(one()), room, 40)
    assert [round(b) for b, f in got if f.ran] == [0, 16, 32]
    touch = [t for _, f in got for t in f.touches]
    leaves = {t.id for t in room.all if t.kind == "leaf"}
    assert len(touch) == 3 and all(t.thing in leaves and 0 < t.x < 1 and 0 < t.y < 1 for t in touch)


def test_nothing_jumps(room):
    sig = lambda b: dict(level=0.8 if int(b) % 24 > 12 else 0.1, low=0.9 if int(b) % 24 > 12 else 0.0, kick=float(b % 1 < 0.1))
    for key, s in Sc.READY.items():
        last = {}
        for b, f in play(Player(Sc.clean(copy.deepcopy(s))), room, 96, sig):
            for d in f.figures:
                if d.id in last:
                    a = last[d.id]
                    assert math.hypot(d.at.x - a.x, d.at.y - a.y) < 0.045, (key, b, a, d.at)
                    assert abs(d.at.out - a.out) < 0.4 and abs(d.at.shown - a.shown) < 0.25 and abs(d.at.size - a.size) < 0.15, (key, b, a, d.at)
                last[d.id] = d.at


@pytest.mark.parametrize("act, kind", [("knock", "wall"), ("stroke", "leaf"), ("draw", "wall"), ("press", "cloth")])
def test_two_hands_do_not_lie_over_each_other(room, act, kind):
    import numpy as np
    from stage.mapping import blocks, facing, hands as H
    space = facing.Space(blocks.flat(room.output))
    p = Player(Sc.clean(dict(figures=[dict(kind="hands")], rules=[dict(act=act, to=dict(kind=kind), when=dict(on="bars", every=3), beats=8)])))
    close = both = 0
    for i in range(30 * 36):
        t = p.frame(i / 30, 1 / 60, {}, room, space=space).troupes["hands"]
        if len(t.bodies) == 2 and i % 3 == 0 and min(o.x[18] for o in t.hands.each) > 0.45:
            a, b = (H.pixels(space, np.array([(m @ (B[j] @ np.array([*H._TP[k][:3], 1.0])))[:3] for k, j in enumerate(H._TB[:5])])) for B, m in t.bodies)
            both += 1
            close += np.abs(a[:, None] - b[None]).max(-1).min() < 0.04
    assert close <= 0.02 * both, (close, both)                       # (for most acts one of them is in the wall)


def test_a_mudra_ends_calmly_before_the_hands_do_the_next_thing(room):
    from stage.mapping import blocks, facing
    space = facing.Space(blocks.flat(room.output))
    p = Player(Sc.clean(dict(figures=[dict(kind="hands")], rules=[dict(id="m", act="mudra_anjali", when=dict(on="start"), beats=8), dict(id="k", act="knock", to=dict(kind="wall"), when=dict(on="after", rule="m"), beats=8)])))
    held = knocked = 0
    for i in range(30 * 16):
        t = p.frame(i / 30, 1 / 60, {}, room, space=space).troupes["hands"]
        told = any(o.told is not None for o in t.hands.each)
        held += told
        knocked += bool(t.play.plans)
        assert not (told and t.play.plans)
    assert held > 30 and knocked > 10


@pytest.mark.parametrize("kind", ["hand", "hands"])
def test_a_hand_comes_out_of_the_wall_where_it_can_reach_and_then_knocks_on_a_beat(room, kind):
    from stage.mapping import blocks, facing
    space, bpm = facing.Space(blocks.flat(room.output)), 120
    p = Player(Sc.clean(dict(figures=[dict(kind=kind)], rules=[dict(act="knock", to=dict(kind="wall"), when=dict(on="start"), beats=12)])))
    hits, had = [], set()
    for i in range(60 * 8):
        f = p.frame(i / 60 * bpm / 60, 1 / 60, {}, room, space=space)
        t = f.troupes[kind]
        fresh = set(t.play.plans) - had
        assert all(t.hands.each[n].x[18] < 0.05 for n in fresh)                           # what moved freely is in the wall first: no hand turns round in the air
        had = set(t.play.plans)
        hits += [i / 30 for m in f.marks if m.age == 0.0 and m.how == "knock"]
    assert hits and abs(hits[0] - round(hits[0])) < 0.12, hits


def _touches(room, scene, bpm, seconds):
    """[(act that was cued, the beat of its cue)], [(how, beat) of what the hands touched]."""
    from stage.mapping import blocks, facing
    space, p, cues, touched = facing.Space(blocks.flat(room.output)), Player(Sc.clean(scene)), [], []
    for i in range(seconds * 60):
        b = i / 60 * bpm / 60
        f = p.frame(b, 1 / 60, dict(level=0.6), room, space=space)
        d = f.figures[0].doing
        if d is not None and (d.act, d.start) not in cues:
            cues.append((d.act, d.start))
        touched += [(m, b) for m in f.marks if m.age == 0.0]
    return cues, touched


@pytest.mark.parametrize("bpm", [120, 150])
def test_every_knock_that_there_is_time_for_happens(room, bpm):
    """An arm takes longer than the rule lasts: the cue waits for it, again and again, not only the first time."""
    cues, touched = _touches(room, dict(figures=[dict(kind="hands")], rules=[dict(act="knock", to=dict(kind="wall"), when=dict(on="bars", every=8), beats=4, answer="glow")]), bpm, 60)
    done = [any(b0 < b < b0 + 32 for _, b in touched) for _, b0 in cues[:-1]]
    assert len(done) >= 2 and all(done), (cues, [b for _, b in touched])
    assert all(m.answer == "glow" for m, _ in touched)                                    # also when the touch comes after the rule is over


def test_two_rules_that_follow_each_other_quickly_both_get_their_turn(room):
    _, touched = _touches(room, dict(figures=[dict(kind="hands")], rules=[dict(id="a", act="knock", to=dict(kind="wall"), when=dict(on="bars", every=2), beats=4),
                                                                           dict(id="b", act="stroke", to=dict(kind="leaf"), when=dict(on="after", rule="a"), beats=4)]), 140, 60)
    assert {"knock", "pluck"} <= {m.how for m, _ in touched}, {m.how for m, _ in touched}


@pytest.mark.parametrize("act, kind", [("press", "cloth"), ("drum", "ledge")])
def test_the_hand_that_has_nothing_to_do_does_not_peep_out_of_the_wall(room, act, kind):
    from stage.mapping import blocks, facing
    space = facing.Space(blocks.flat(room.output))
    p, most = Player(Sc.clean(dict(figures=[dict(kind="hands")], rules=[dict(act=act, to=dict(kind=kind), when=dict(on="bars", every=4), beats=8)]))), 0.0
    for i in range(60 * 30):
        t = p.frame(i / 30, 1 / 60, {}, room, space=space).troupes["hands"]
        if i > 60 * 3:                                                                       # they were in the wall by then
            most = max([most] + [t.hands.each[n].x[18] for n in (0, 1) if n not in t.play.plans])
    assert most < 0.05, most


def test_light_is_cast_once_the_hands_are_out(room):
    _, touched = _touches(room, dict(figures=[dict(kind="hands")], rules=[dict(act="cast", when=dict(on="bars", every=4), beats=6)]), 120, 12)
    assert sum(m.how == "cast" for m, _ in touched) >= 2


def test_two_players_do_the_same(room):
    s = Sc.clean(copy.deepcopy(Sc.READY["peekaboo"]))
    a, b = (play(Player(s), room, 32) for _ in range(2))
    assert [f._replace(troupes={}) for _, f in a] == [f._replace(troupes={}) for _, f in b]


def test_every_act_with_every_kind_of_thing_stays_in_the_picture(room):
    for name, a in acts.ALL.items():
        for t in room.all if a.target else [None]:
            for seed in (0.1, 0.6):
                s = spot(room, t, seed) if t is not None else None
                for i in range(41):
                    at = a.fn(i / 40, At(0.1, 0.1), s, 0.09)
                    assert all(isinstance(v, (int, float)) and v == v for v in (at.x, at.y, at.out, at.yaw, at.roll, at.size)), name
                    assert abs(at.x) < 1.35 and abs(at.y) < 1.0 and 0 <= at.shown <= 1.001, (name, t and t.name, i)


def test_peeking_begins_hidden_and_comes_out(room):
    W, H = room.output
    under = lambda at: room.at((at.x + 1) * W / 2, H / 2 - at.y * W / 2)
    for leaf in (t for t in room.items if t.kind == "leaf"):
        s = spot(room, leaf, 0.3)
        assert under(acts.peek(0.23, At(s.x, s.y), s, 0.04)) == leaf.n, leaf.name        # its middle is behind the leaf
        assert under(acts.peek(0.6, At(s.x, s.y), s, 0.04)) != leaf.n, leaf.name


def test_targets_by_kind_name_and_when_missing(room, bare):
    at = At()
    big = choose(room, dict(kind="leaf", pick="largest"), 0.5, 0, at, None)
    assert big.kind == "leaf" and big.area == max(t.area for t in room.all if t.kind == "leaf")
    assert choose(room, dict(kind="leaf", pick="any", name="Pot"), 0.5, 0, at, None).name == "Pot"
    assert choose(room, dict(kind="leaf", pick="any", name="Not there"), 0.5, 0, at, None).kind == "leaf"
    assert choose(bare, dict(kind="leaf", pick="any"), 0.5, 0, at, None).kind == "wall"
    assert len({choose(room, dict(kind="leaf", pick="next"), 0, n, at, None).n for n in range(9)}) == 9
    assert all(len(f.figures) == 1 for _, f in play(Player(one()), bare, 20))              # a leaf scene in a bare room plays on


def test_moments(room):
    def when(w, beats=64, sig=None, events=None):
        s = Sc.clean(dict(figures=[dict(kind="wisp")], rules=[dict(when=w, act="look", beats=0.5)]))
        return [round(b, 1) for b, f in play(Player(s), room, beats, sig, events=events) if f.ran]
    assert when(dict(on="beats", every=2), 8) == [0, 2, 4, 6] and when(dict(on="phrases", every=1), 40) == [0, 16, 32]
    assert when(dict(on="start")) == [0] and when(dict(on="told")) == []
    assert len(when(dict(on="kick", every=4), 16, lambda b: dict(kick=float(b % 1 < 0.2)))) == 4
    song = lambda b: dict(low=0.9, level=0.9) if b % 32 > 16 else dict(low=0.05, level=0.3)
    got = when(dict(on="drop"), 64, song)
    assert len(got) == 2 and 16 <= got[0] < 17 and 48 <= got[1] < 49
    assert 16 <= when(dict(on="loud"), 30, song)[0] < 18.5 and 32 <= when(dict(on="quiet"), 60, song)[0] < 34.5
    assert 4 <= len(when(dict(on="sometimes", every=4), 256)) <= 32
    wave = lambda b: (("gesture", "open", "left"),) if 3 < b < 3.04 else ()
    assert when(dict(on="gesture", gesture="open"), 8, events=wave) and not when(dict(on="gesture", gesture="open", hand="right"), 8, events=wave)
    assert when(dict(on="key", key="3"), 8, events=lambda b: (("key", "3"),) if 3 <= b < 3.01 else ()) == [3]


def test_after_off_and_told(room):
    s = Sc.clean(dict(figures=[dict(kind="wisp")], rules=[dict(when=dict(on="bars", every=4), act="peek", to=dict(kind="leaf"), beats=4),
                                                         dict(when=dict(on="after", rule="r1"), act="land", to=dict(kind="ledge"), beats=4)]))
    assert [(round(b), f.ran[0]) for b, f in play(Player(s), room, 16) if f.ran] == [(0, "r1"), (4, "r2")]
    s["rules"][0]["off"] = True
    assert not any(f.ran for _, f in play(Player(s), room, 16))
    told = play(Player(s), room, 4, events=lambda b: (("told", "r1"),) if 1 <= b < 1.01 else ())
    assert [f.ran for _, f in told if f.ran] == [("r1",)]                                  # what is off still plays when it is told to


def test_a_busy_figure_makes_a_rule_wait_or_cuts_in(room):
    rules = [dict(when=dict(on="start"), act="hide", to=dict(kind="plant"), beats=6), dict(when=dict(on="key", key="1"), act="look", beats=2)]
    key = lambda b: (("key", "1"),) if 3 <= b < 3.01 else ()
    s = Sc.clean(dict(figures=[dict(kind="wisp")], rules=rules))
    assert [round(b) for b, f in play(Player(s), room, 10, events=key) if "r2" in f.ran] == [6]
    s["rules"][1]["now"] = True
    assert [round(b) for b, f in play(Player(s), room, 10, events=key) if "r2" in f.ran] == [3]


def test_changing_a_scene_while_it_plays_keeps_everybody_in_place(room):
    s = one()
    p = Player(s)
    before = play(p, room, 2)[-1][1].figures[0].at
    n = copy.deepcopy(s)
    n["rules"][0]["act"], n["figures"][0]["hue"] = "land", 0.7
    p.load(Sc.clean(n))
    after = p.frame(2.0, 1 / 60, {}, room).figures[0]
    assert abs(after.at.x - before.x) + abs(after.at.y - before.y) < 0.03 and after.hue == 0.7


def test_the_music_may_jump_and_the_room_may_change(room, bare):
    p = Player(one())
    play(p, room, 3)
    p.frame(900.0, 1 / 60, {}, room)
    p.frame(2.0, 1 / 60, {}, room)
    assert p.frame(2.1, 1 / 60, {}, None).figures == ()
    assert len(p.frame(2.2, 1 / 60, {}, bare).figures) == 1


def test_one_file_is_enough_for_a_new_act_and_figure(room):
    figures.add(figures.Figure("moth", "Moth", "a test", ("glow",), 0.5, 0.05, None))
    try:
        @acts.act("bow", "Bow to", "bows to", beats=2, only=("moth",))
        def bow(u, a, s, big):
            return a._replace(pitch=-u)
        s = Sc.clean(dict(figures=[dict(kind="moth")], rules=[dict(act="bow", when=dict(on="start"))]))
        assert Sc.text(s, s["rules"][0]) == "At the start the moth bows to a thing for 2 beats."
        assert play(Player(s), room, 1)[-1][1].figures[0].at.pitch < 0
        with pytest.raises(ValueError):
            one(act="bow")
    finally:
        del figures.ALL["moth"]
        acts.ALL.pop("bow", None)


@pytest.mark.parametrize("kind", ["wisp", "fairy"])
def test_the_engine_is_fast(room, kind):
    """The best of ten stretches of 5 s each: what it costs when no other program is in the way."""
    many = list(acts.of(kind))
    s = Sc.clean(dict(figures=[dict(kind=kind) for _ in range(6)],
                      rules=[dict(who=kind if i % 6 == 0 else f"{kind}{i % 6 + 1}", act=many[i % len(many)], when=dict(on="beats", every=1 + i % 5), beats=2) for i in range(24)]))
    p, took = Player(s), []
    for k in range(10):
        t = time.perf_counter()
        for i in range(k * 300, k * 300 + 300):
            p.frame(i / 30, 1 / 60, dict(kick=float(i % 30 < 3), level=0.5), room)
        took.append(1000 * (time.perf_counter() - t) / 300)
    ms = min(took)
    print(f"engine: 6 of {kind} and 24 rules, {ms:.3f} ms a frame")
    assert ms < (3.0 if kind == "wisp" else 8.0)       # generous: the test computer may be busy all the time.
