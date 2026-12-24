"""stage.mapping.stories: a hand touches a real plant, and the light goes on from there by itself. No graphics card but for the last test."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
cv2 = pytest.importorskip("cv2")
import anatomy  # noqa: E402
from stage.mapping import stories as Y, things as T  # noqa: E402
from test_stage_handplay import Stand, W, Hh, only  # noqa: E402
from test_stage_room_look import box, ctx, store  # noqa: E402,F401


def plant(*more):
    """A thin branch with three leaves above a pot, drawn as one shape without a name, as a scan gives it."""
    m = np.zeros((Hh, W), np.uint8)
    for a, b in (((150, 150), (120, 95)), ((150, 150), (175, 70)), ((150, 150), (215, 110))):
        cv2.line(m, a, b, 255, 3)
    for c, ax, turn in (((112, 82), (17, 8), 60), ((180, 55), (17, 8), -70), ((230, 108), (17, 8), 10)):
        cv2.ellipse(m, c, ax, turn, 0, 360, 255, -1)
    rings = [[(float(x), float(y)) for x, y in cv2.approxPolyDP(r, 0.6, True)[:, 0]] for r in cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]]      # few points, as a mapping keeps them
    return store(dict(corners=box(0, 0, W, Hh)), dict(name="Thing 1", role="object", corners=box(0, 0, W, Hh), cut=dict(rings=rings, off=False)),
                 dict(name="Thing 2", role="object", corners=box(134, 152, 166, 188)), *more)


def told(name, seconds=40, **v):
    s = Stand(plant(), bpm=100.0, room_play_life=0.0, **v)
    for _ in range(5):
        s.step()
    s.r.play.tell(name)
    rows = []
    for _ in range(int(seconds * s.fps)):
        s.step()
        rows.append((s.beat, s.r.touches.story, len(s.r.play.log), s.r.play.out))
        if s.r.play.story is None:
            break
    return s, rows


def test_a_thin_branch_with_leaves_is_a_plant_and_its_leaves_are_known():
    t = T.find(plant().output().set)
    x = next(q for q in t.items if q.name == "Thing 1")
    assert x.kind == "plant" and len(x.leaves) == 3
    for tip in ((104, 68), (186, 39), (247, 111)):
        assert min(math.dist(l.tip, tip) for l in x.leaves) < 7
    for l in x.leaves:                                                 # a leaf begins where its stem is
        assert math.dist(l.base, (150, 150)) < math.dist(l.tip, (150, 150))
    assert math.dist(x.foot, (150, 150)) < 8, "it stands in its pot"


def test_a_leaf_that_hangs_on_a_stem_is_no_pot():
    leaf = [[200, 116], [232, 116], [232, 140], [200, 140]]             # broad, unnamed, right under the stem of the right leaf
    x, pot = Y.pair(T.find(plant(dict(name="Thing 3", role="object", corners=leaf)).output().set))
    assert pot.name == "Thing 2"


def test_the_way_from_a_leaf_to_the_pot_follows_the_stem():
    t = T.find(plant().output().set)
    x, pot = Y.pair(t)
    assert (x.name, pot.name) == ("Thing 1", "Thing 2")
    for l in x.leaves:
        way = Y.way(t, x, l.base, pot)
        assert math.dist(way[0], l.base) < 4 and math.dist(way[-1], x.foot) < 8 and abs(way[-1][1] - pot.box[1]) < 12
        dense = np.concatenate([np.linspace(a, b, 12) for a, b in zip(way, way[1:])])
        assert np.mean([t.dist[int(y), int(q)] < 1.5 or t.label[int(y), int(q)] != x.n for q, y in dense]) > 0.95, "on the plant all the way"
        assert np.abs(np.diff(way[:, 1])).sum() < 1.6 * abs(way[-1, 1] - way[0, 1]) + 25, "no wandering"


@pytest.mark.parametrize("seen", [dict(), dict(room_seen=1.0, room_vx=0.5, room_vy=0.25, room_vz=-0.3)])
def test_the_leaf_gives_its_light_to_the_pot(seen):
    s, rows = told("leaf", **seen)
    assert s.r.play.error == "" and s.r.play.log[0][1] == "stroke"
    first = next(i for i, r in enumerate(rows) if r[2])
    assert all(r[1] is None or (r[1].runs == () and r[1].fill == 0.0) for r in rows[:first]), "nothing answers before the touch"
    hush = [r[1].hush * (1.0 - r[1].back) if r[1] is not None else 0.0 for r in rows]
    assert hush[first - 1] > 0.98 and hush[0] == 0.0 and hush[-1] < 0.03, "the room is quiet when it touches, and comes back"
    light = [r[1] for r in rows[first:] if r[1] is not None]
    runs = [q for q in light if q.runs and q.runs[0].bright > 0.05]
    heads = [q.runs[0].head / q.runs[0].long for q in runs]
    assert min(heads) < 0.05 and max(heads) > 0.99 and all(b >= a - 1e-6 for a, b in zip(heads, heads[1:])), "one way, from the leaf to the pot"
    full = [q.fill for q in light]
    begin = next(i for i, q in enumerate(light) if q.fill > 0.01)
    assert light[begin].runs[0].head > 0.9 * light[begin].runs[0].long, "the pot fills with what arrives"
    assert max(full) > 0.99 and light[-1].level < 0.03, "it fills, and it fades at the end"
    assert math.dist(runs[0].runs[0].way[0], s.r.play.log[0][3:5]) < 80
    assert 18 < (rows[-1][0] - rows[0][0]) * 0.6 < 40


def test_the_plant_thanks_leaf_by_leaf_and_the_room_comes_back_from_there():
    from stage.mapping.stories import uniforms
    _, rows = told("leaf")
    light = [r[1] for r in rows if r[1] is not None and r[1].veins]
    full = next(i for i, q in enumerate(light) if q.fill > 0.75)
    assert light[60].veins[0][1] > 0.8 and max(v[1] for v in light[full].veins) < 0.35, "the leaf that is stroked shows its veins, and rests again"
    when = [next(i for i, q in enumerate(light) if i > full and q.veins[k][1] > 0.5) for k in range(3)]
    back = next(i for i, q in enumerate(light) if q.back > 0.3)
    assert full < min(when) and max(when) < back, "first it drinks, then it opens, then the room comes back"
    assert min(np.diff(sorted(when))) > 25, "one after the other"
    assert light[back].level == 1.0, "and its own light is still there then"
    home = [uniforms(q)["home"] for q in light]
    assert home[0][2] <= -home[0][3] + 1e-6 and home[-1][2] >= max(math.dist(light[0].plant.foot, (x, y)) for x in (0, W) for y in (0, Hh)) - 1 and all(b[2] >= a[2] - 1e-6 for a, b in zip(home, home[1:]))


def test_nothing_in_a_story_jumps():
    for name in Y.STORIES:
        _, rows = told(name)
        q = [(r[1].fill * r[1].level, r[1].hush * (1.0 - r[1].back), *[r[1].level * v[1] for v in (*r[1].veins, *((None, 0.0),) * 3)[:3]], *[r[1].level * g.bright for g in (*r[1].runs, *(Y.NONE,) * 3)[:3]], *[r[1].level * b[3] for b in (*r[1].blooms, *((0, 0, 0, 0),) * 3)[:3]]) if r[1] is not None else (0,) * 11 for r in rows]
        assert np.abs(np.diff(np.array(q, float), axis=0)).max() < 0.08, name        # a full rise takes at least 0.4 s


def test_the_pot_is_held_and_its_light_rises_into_every_leaf():
    s, rows = told("pot")
    assert s.r.play.error == "" and {r[1] for r in s.r.play.log} == {"hold"}
    light = [r[1] for r in rows if r[1] is not None and r[1].level > 0]
    begin = next(i for i, q in enumerate(light) if q.runs and q.runs[0].bright > 0.05)
    assert light[begin].fill > 0.9, "first it is full"
    assert max(len(q.blooms) for q in light) == 3 and all(max(q.blooms[k][3] for q in light if len(q.blooms) > k) > 0.8 for k in range(3))
    assert light[begin].runs[0].way[0][1] > light[begin].runs[0].way[-1][1], "upwards"


def test_the_hand_offers_the_touch():
    """Soft at both ends, still before it leaves, the wrist first and the fingertip after it."""
    from stage.mapping import hands as H
    s, rows, fps = Stand(plant(), bpm=100.0, room_play_life=0.0), [], 60
    s.fps = fps
    for _ in range(10):
        s.step()
    s.r.play.tell("leaf")
    for _ in range(16 * fps):
        s.step()
        p = next(iter(s.r.play.plans.values()), None)
        if p is None or s.r.play.shots[p.hand] is None:
            if rows:
                break
            continue
        b, m = s.bodies[p.hand if len(s.bodies) == 2 else 0]
        k = float(np.linalg.norm(m[:3, 1]))                            # a cm of the hand
        tip = (m @ (b[H._TB[1]] @ H._TP[1]))[:3]
        rows.append(((s.beat - p.hit) * p.beat, p.last, *(m[:3, 3] / k), *(tip / k)))
    a = np.array(rows)
    t, last = a[:, 0], a[0, 1]
    wrist, tip = (np.convolve(np.linalg.norm(np.gradient(a[:, i:i + 3], 1 / fps, axis=0), axis=1), np.ones(5) / 5, "same") for i in (2, 5))
    at = lambda v, x: float(np.interp(x, t, v))
    assert at(tip, -0.05) < 2.0, "it lands softly"
    assert max(at(tip, last + x) for x in (0.0, 0.1, 0.2, 0.3)) < 1.5, "it rests a moment before it leaves"
    after = t > last + 0.05
    first = lambda v: t[after][np.argmax(v[after] > 3.0)]
    assert first(tip) - first(wrist) > 0.25, "the wrist leads, the fingertip follows"
    assert max(wrist[t < 0].max(), wrist[after].max()) < 36.0, "no haste"


def test_a_story_does_nothing_a_person_could_not():
    for name in Y.STORIES:
        s, watch = Stand(plant(), bpm=100.0, room_play_life=0.0), anatomy.Watch(1 / 30)
        for _ in range(5):
            s.step()
        s.r.play.tell(name)
        for _ in range(30 * 30):
            s.step()
            watch.look(s.bodies, s.r.space((W, Hh)), s.r.things.now.lit)
        assert watch.seen > 60 and watch.found["any"] == 0, (name, dict(watch.found), watch.worst)


def test_without_a_plant_it_says_so_and_the_play_goes_on():
    s = Stand(store(dict(corners=box(0, 0, W, Hh))), room_play_life=1.0)
    for _ in range(5):
        s.step()
    with pytest.raises(ValueError, match="plant"):
        s.r.play.tell("leaf")
    with pytest.raises(ValueError, match="one of"):
        s.r.play.tell("dragon")
    for _ in range(20 * 30):
        s.step()
    assert s.r.play.log and s.r.touches.story is None


def test_it_is_asked_for_like_an_act_and_a_plant_can_be_named():
    s = Stand(plant(), room_play_life=0.0)
    for _ in range(5):
        s.step()
    s.r.play.ask("story leaf", "Thing 1")
    assert s.r.play.story.name == "leaf" and s.r.play.story.plant.name == "Thing 1"
    for wrong in (dict(at="dragon"), dict(at="Surface 1"), dict(when="never")):
        with pytest.raises(ValueError):
            Stand.__init__(s, plant(), room_play_life=0.0)
            s.step()
            s.r.play.ask("story pot", **wrong)


def test_switching_off_ends_a_story():
    s = Stand(plant(), bpm=100.0, **only("knock"), room_play_life=0.0)
    for _ in range(5):
        s.step()
    s.r.play.tell("leaf")
    for _ in range(8 * 30):
        s.step()
    s.v["room_play"] = 0.0
    for _ in range(6 * 30):
        s.step()
    assert s.r.play.story is None and s.r.touches.story is None


def test_the_leaf_is_the_lamp_and_the_hand_gives_first():
    from stage.mapping import neon as N
    s = Stand(plant(), bpm=100.0, room_play_life=0.0)
    for _ in range(5):
        s.step()
    s.r.play.tell("leaf")
    rows = []
    for _ in range(18 * 30):
        s.step()
        p = next(iter(s.r.play.plans.values()), None)
        d = dict(touches=None, bodies=s.bodies, held=0.0, tone=(0.2, 0.5), steps=1, fronts=[-9.0], space=s.r.space((W, Hh)))
        s.r.play.dress(d)
        if p is not None and s.r.play.shots[p.hand] is not None:
            rows.append(((s.beat - p.hit) * p.beat, d["glow_a"][3], d["gift_a"][3], d["gift_b"][3], np.linalg.norm(np.array(d["glow_a"][:3]) - d["gift_a"][:3]) / d["glow_b"][3]))
    a = np.array(rows)
    t, lamp, gift, way, near = a.T
    assert lamp[t < -0.1].max() == 0.0 and lamp[(t > 1.2) & (t < 2.3)].min() > 0.9 and lamp[t > 6.0].max(initial=0.0) < 0.2, "dark, awake, and dim again when its light runs off"
    assert gift[(t > -1.1) & (t < -0.2)].min() > 0.9 and gift[t > 0.55].max() == 0.0 and (np.diff(way[(t > -1.6) & (t < 0)]) <= 1e-9).all() and way[np.argmin(np.abs(t))] < 0.5, "it is at the fingertip when that touches"
    assert near[np.argmin(np.abs(t - 1.0))] < 12, "the lamp hangs where the leaf is"
    assert np.abs(np.diff(lamp)).max() < 0.08 and np.abs(np.diff(gift)).max() < 0.14


def test_the_leaf_wakes_golden_where_the_finger_lies_and_the_drop_cools_on_its_way():
    s, rows = told("leaf")
    light = [r[1] for r in rows if r[1] is not None and r[1].level > 0]
    gold = np.array([q.gold for q in light])
    size = math.dist(s.r.play.log[0][3:5], (0, 0)) and max(gold[:, 2])
    assert gold[0, 3] < 0.1 and gold[30:80, 3].min() > 0.95 and gold[-1, 3] == 0.0 and np.abs(np.diff(gold[:, 3])).max() < 0.14
    assert math.dist(gold[2, :2], s.r.play.log[0][3:5]) < 3 and gold[60, 2] > 1.8 * gold[2, 2] and size > 20, "it begins under the finger and spreads"
    hot = [(q.runs[0].head / q.runs[0].long, q.runs[0].hot) for q in light if q.runs and q.runs[0].bright > 0.05]
    assert hot[0][1] == 1.0 and hot[-1][1] < 0.05 and all(b[1] <= a[1] + 1e-9 for a, b in zip(hot, hot[1:]))


def test_the_room_is_dark_before_the_hand_comes_and_returns_slowly_to_the_eye():
    from stage.mapping.stories import uniforms
    _, rows = told("leaf")
    out = next(i for i, r in enumerate(rows) if r[3])
    assert rows[out + 8][1].hush > 0.95, "a dark hand before a bright wall is a ghost"
    grid = np.stack(np.meshgrid(np.linspace(0, W, 24), np.linspace(0, Hh, 14)), -1)

    def seen(q):                                                       # how much of the room is there, over the whole picture
        u = uniforms(q)
        x = np.clip((np.linalg.norm(grid - u["home"][:2], axis=-1) - u["home"][2]) / u["home"][3], 0, 1)
        return 1.0 - u["fill_"][2] * float((x * x * (3 - 2 * x)).mean())
    a = np.array([seen(r[1]) for r in rows[out + 30:] if r[1] is not None])
    first, last = np.argmax(a > 0.1), np.argmax(a > 0.9)
    assert last - first > 4.0 * 30 and np.abs(np.diff(a)).max() < 0.012, ((last - first) / 30, np.abs(np.diff(a)).max())


def test_nothing_is_left_that_could_jump_when_the_story_ends():
    for name in Y.STORIES:
        _, rows = told(name)
        light = [r[1] for r in rows if r[1] is not None]
        assert light[-1].hush < 0.02 and light[-1].level < 0.03 and np.abs(np.diff([q.hush for q in light])).max() < 0.08, name
