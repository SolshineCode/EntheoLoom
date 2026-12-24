"""stage.mapping.mudras: the gestures are formed as docs/MUDRAS.md says, touch where they should, and are held calmly."""
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.mapping import facing as F, hands as H, mudras as MU, neon as N, room as R  # noqa: E402
from test_stage_panel_static import browser, fresh, tw  # noqa: E402,F401
from test_stage_automap_panel import page_of  # noqa: E402

THUMB, INDEX, MIDDLE, RING, LITTLE = range(5)
TOUCH = dict(gyan=(INDEX,), chin=(INDEX,), prana=(RING, LITTLE), apana=(MIDDLE, RING))
STRAIGHT = dict(gyan=(MIDDLE, RING, LITTLE), chin=(MIDDLE, RING, LITTLE), prana=(INDEX, MIDDLE), apana=(INDEX, LITTLE), surya=(INDEX, MIDDLE, LITTLE), karana=(INDEX, LITTLE), abhaya=(1, 2, 3, 4), varada=(1, 2, 3, 4),
                anjali=(1, 2, 3, 4), dharmachakra=(MIDDLE, RING, LITTLE))


def skin(q):
    """Where the points of the skin are, which digit's tip each belongs to (-1: none), in the hand's cm."""
    p, _ = H.skin()
    b = H.bones(np.asarray(q)[None])[0]
    at = (np.einsum("nkij,nj->nki", b[p[:, 8:12].astype(int)], np.append(p[:, :3], np.ones((len(p), 1)), 1)) * p[:, 12:, None]).sum(1)[:, :3]
    main = p[np.arange(len(p)), 8].astype(int)
    tip = np.where(main >= 2, (main - 2) // 3, -1)
    return at, np.where((main - 2) % 3 == 2, tip, -1), tip


def apart(a, b):
    return min(float(np.sqrt(((a[k:k + 200, None] - b[None]) ** 2).sum(-1)).min()) for k in range(0, len(a), 200))


def test_every_gesture_has_its_place_in_the_document_with_two_sources():
    doc = (ROOT / "docs" / "MUDRAS.md").read_text("utf-8")
    for name, m in MU.MUDRAS.items():
        row = next(l for l in doc.splitlines() if l.startswith(f"| `{name}`"))
        assert len(re.findall(r"\[\d+\]", row)) >= 2, name
        assert m.what and m.tradition and m.label
    assert set(re.findall(r"^\| `(\w+)`", doc, re.M)) == set(MU.MUDRAS), "nothing is described that is not there, and the other way round"


@pytest.mark.parametrize("name", sorted(TOUCH))
def test_fingertips_that_should_touch_do_and_nothing_passes_through(name):
    at, tips, _ = skin(MU.shapes()[MU.MUDRAS[name].shape[0]])
    for k in TOUCH[name]:
        d = apart(at[tips == THUMB], at[tips == k])
        assert d < 0.22, f"finger {k} is {d:.2f} cm from the thumb"
    centre = lambda k: at[tips == k].mean(0)
    for k in TOUCH[name]:
        assert np.linalg.norm(centre(THUMB) - centre(k)) > 0.6, "side by side, not one in the other"


@pytest.mark.parametrize("name", sorted(STRAIGHT))
def test_fingers_that_should_be_straight_are(name):
    q = MU.shapes()[MU.MUDRAS[name].shape[0]]
    for k in STRAIGHT[name]:
        assert q[3 * k:3 * k + 3].max() < 0.12, (name, k)


def fronts():
    """name -> (fingers up, palm at the viewer) of the right hand: 1 fully, -1 the other way."""
    out = {}
    for name, m in MU.MUDRAS.items():
        r = np.asarray(m.rel[0])
        out[name] = (float(r[1, 1]), float(-r[2, 2]), float(-r[1, 2]))      # fingers up; palm towards the viewer; palm up
    return out


def test_palms_look_the_way_the_sources_say():
    f = fronts()
    assert f["abhaya"][0] > 0.95 and f["abhaya"][1] > 0.95
    assert f["varada"][0] < -0.95 and f["varada"][1] > 0.95
    assert f["karana"][0] > 0.95 and f["karana"][1] > 0.9
    assert f["gyan"][2] < -0.5 and f["chin"][2] > 0.5, "the same fingers: palms down, palms up"
    for one in ("abhaya", "varada", "karana"):
        assert MU.MUDRAS[one].shape[1] is None, "the right hand alone"
    for m in MU.MUDRAS.items():
        for r, left in zip(m[1].rel, (False, True)):
            if r is not None:
                assert (np.linalg.det(np.asarray(r)[:3, :3]) < 0) == left, "a right hand and a left one"


def world(name, eye=(0.0, 0.0, 0.0)):
    """The skin of both hands in the world while a gesture is held, as the show draws it."""
    s, v, p = N.Sweeps(), {**R.DEFAULTS, "room_hands": 2.0, "room_sweep": 0.6}, MU.Player()
    s.hands.show = p.tell
    p.play([name])
    st = R.State()
    st.frame(dict(room_seen=1.0, room_vx=eye[0], room_vy=eye[1], room_vz=eye[2]), 0.0)
    space = st.space((1920, 1080))
    for k in range(60 * 5):
        p.frame(1 / 60)
        s.frame(v, dict(level=0.5, kick=float(k % 30 < 4)), 1 / 60)
    return s, p, space, v


@pytest.mark.parametrize("eye", [(0.0, 0.0, 0.0), (0.3, 0.1, -0.2)])
def test_hands_that_belong_together_touch_in_the_room_from_every_place(eye):
    for name in [n for n in ("anjali", "dhyana", "dharmachakra") if n in MU.MUDRAS]:
        s, p, space, _ = world(name, eye)
        got = []
        for o, (b, m) in zip(s.hands.each, s.hands.bodies(space)):
            at, tips, digit = skin(np.append(o.x[:18], o.x[24]))
            keep = H.skin()[0][:, 1] > -2
            got.append(((np.append(at, np.ones((len(at), 1)), 1) @ m.T)[:, :3][keep] / np.linalg.norm(m[:3, 1]), tips[keep]))
        (a, ta), (b, tb) = got
        if name == "dhyana":
            a, b = a[ta == THUMB], b[tb == THUMB]
        elif name == "dharmachakra":
            a, b = a[(ta == THUMB) | (ta == INDEX)], b[(tb == THUMB) | (tb == INDEX)]
        assert apart(a, b) < 0.35, (name, apart(a, b))


def test_in_dhyana_the_thumbs_meet_tip_to_tip_and_make_an_oval_one_sees():
    """That is the very point of the gesture: not one thumb laid on the other."""
    import json
    from pathlib import Path
    have = json.loads((Path(MU.__file__).parent / "mudras.json").read_text(encoding="utf-8"))
    ends, rise, ring = [], [], []
    for name, rel in zip(("dhyana", "dhyana_left"), have["_pairs"]["dhyana"]):
        b, m = H.bones(np.array(have[name])[None])[0], np.array(rel).reshape(4, 4)
        at = lambda bone, where: (m @ b[bone] @ np.append(where, 1.0))[:3]
        root, knuckle, joint, tip = at(2, H.THUMB["root"]), at(2, H.THUMB["knuckle"]), at(3, H.THUMB["joint"]), at(4, H.THUMB["tip"])
        ends.append(tip + 0.55 * (tip - joint) / np.linalg.norm(tip - joint))      # so far the skin reaches beyond the bone
        rise.append(np.degrees(np.arctan2(tip[1] - knuckle[1], abs(tip[0] - knuckle[0]))))
        ring.append([root, knuckle, joint, tip])
    assert np.linalg.norm(ends[0] - ends[1]) < 0.8, "half a finger's width"
    assert abs(rise[0] - rise[1]) < 15 and min(rise) > 8, rise
    assert abs(ends[0][0] + ends[1][0]) < 3.0, "over the middle of the palms"
    p = np.array(ring[0] + ring[1][::-1])
    n = 0.5 * sum(np.cross(p[i] - p.mean(0), p[(i + 1) % 8] - p.mean(0)) for i in range(8))
    assert abs(n[2]) > 0.8 * np.linalg.norm(n) and np.linalg.norm(n) > 40, "seen from the front it is wide open"


@pytest.mark.parametrize("name", ["anjali", "dhyana", "dharmachakra"])
def test_two_hands_stand_to_each_other_in_the_room_as_the_gesture_says(name):
    """As far apart, measured in their own size, or what touches in the gesture would not touch on the wall."""
    import json
    from pathlib import Path
    told = [np.array(m).reshape(4, 4) for m in json.loads((Path(MU.__file__).parent / "mudras.json").read_text(encoding="utf-8"))["_pairs"][name]]
    s, _, space, _ = world(name)
    (_, a), (_, b) = s.hands.bodies(space)
    want, got = np.linalg.norm(told[1][:3, 3] - told[0][:3, 3]), np.linalg.norm(b[:3, 3] - a[:3, 3]) / np.linalg.norm(a[:3, 1])
    assert abs(want - got) < 0.1, (want, got)


def test_the_hand_that_a_gesture_does_not_need_leaves_nothing_on_the_wall():
    for name in ("karana", "abhaya", "varada", "gyan"):
        s, p, space, _ = world(name)
        there = [o[0][3] for o in H.openings(s.hands.bodies(space), space)]
        assert sum(x > 0.001 for x in there) == (2 if name == "gyan" else 1), (name, there)


def test_a_gesture_is_held_still_breathes_and_no_finger_moves_by_itself():
    s, p, space, v = world("gyan")
    joints, wrist = [], []
    for k in range(60 * 6):
        p.frame(1 / 60)
        s.frame(v, dict(level=0.9, low=0.9, kick=float(k % 30 < 4)), 1 / 60)
        joints.append(s.hands.each[0].x[:18].copy())
        wrist.append(s.hands.bodies(space)[0][1][:3, 3].copy())
    assert np.ptp(joints, axis=0).max() < 0.004, "beats do not shake it"
    moved = np.ptp(wrist, axis=0).max()
    assert 0.0005 < moved < 0.03, "alive, a little"
    assert s.hands.charge() < 0.01, "and it is no means to throw light"


def test_gestures_follow_each_other_with_the_music_and_without_a_jump():
    p, s, v = MU.Player(), N.Sweeps(), {**R.DEFAULTS, "room_hands": 1.0, "room_sweep": 0.0}
    s.hands.show = p.tell
    p.play(["abhaya", "gyan", "varada"], 2)
    space, seen, was, worst = R.State().space((1920, 1080)), [], None, 0.0
    for k in range(60 * 26):
        p.frame(1 / 60, bar=k / 60 / 2.0)                               # 120 beats a minute
        s.frame(v, {}, 1 / 60)
        if not seen or seen[-1] != p.said:
            seen.append(p.said)
        if k > 200:
            at = [b[1][:3, 3] if o.x[18] > 0.02 else None for o, b in zip(s.hands.each, s.hands.bodies(space))]      # (one that is wholly in the wall may change its place)
            assert len(at) == 2
            worst = max([worst] + [np.linalg.norm(x - y) for x, y in zip(at, was or []) if x is not None and y is not None])
            was = at
    assert seen[:4] == ["abhaya", "gyan", "varada", "abhaya"] and worst < 0.035
    p.play([])
    for _ in range(360):
        p.frame(1 / 60)
        s.frame(v, {}, 1 / 60)
    assert p.tell(0) is None and s.hands.shown == 1, "free again, and as many hands as were wanted"


def test_the_command_keeps_what_is_said_and_refuses_what_it_does_not_know(tmp_path):
    from stage.mapping.outputs import MappingStore
    st = MappingStore(tmp_path / "mapping.json", program_size=(1280, 720))
    st.mudra_command(dict(names=["gyan", "anjali"], every=4))
    st.mudra_command(dict(save="wave-1", pose=[0.1] * 15 + [0.5, 0.2, 0.0, 0.1]))
    st._write(st.file_text())
    again = MappingStore(tmp_path / "mapping.json", program_size=(1280, 720)).room.mudras
    assert again.names == ("gyan", "anjali") and again.every == 4 and list(again.own) == ["wave-1"]
    st.mudra_command(dict(names="wave-1"))
    assert st.room.mudras.names == ("wave-1",) and st.room.mudras.every == 0
    st.mudra_command(dict(forget="wave-1"))
    assert st.room.mudras.names == ()
    for bad in (dict(names=["disco"]), dict(names=["gyan", "chin"], every=3), dict(names=5), dict(save="gyan", pose=[0.0] * 19), dict(save="x", pose=[0.0] * 18), dict(save="x", pose=[float("nan")] * 19),
                dict(save="../x", pose=[0.0] * 19), dict(forget="nobody")):
        with pytest.raises(ValueError):
            st.mudra_command(bad)
    assert "mudras" not in MappingStore(None, program_size=(1280, 720)).file_dict(), "a mapping without gestures is written as it always was"


def test_the_assistant_may_use_them_and_is_told_what_they_are():
    from stage import assistant as A
    assert A.check_command(dict(cmd="mudra", names=["abhaya"], every=0)) and "mudra" in A.allowed_commands()
    for bad in (dict(cmd="mudra", names=["Disco Fever"]), dict(cmd="mudra", names=["gyan"], every=5), dict(cmd="mudra", names=["gyan"], save="x")):
        with pytest.raises(A._Bad):
            A.check_command(bad)
    m = A.build_manual()
    assert all(n in m for n in MU.MUDRAS) and "Religious and cultural gestures: show them calmly and whole, never as flashing decoration" in m


def test_a_pose_of_ones_own_is_made_safe():
    assert MU.clean_pose([5.0] * 15 + [9, -9, 0, 3])[:2] == [1.25, 1.25] and len(MU.clean_pose([0] * 19)) == 19
    m = MU._mix(np.eye(4), MU._frame((0, -1, 0), (0, 0, 1), False, (2, 0, 0)), 0.5)
    assert abs(np.linalg.det(m[:3, :3]) - 1) < 1e-9 and m[0, 3] == 1.0 and math.isfinite(m.sum())


def test_browser_the_panel_picks_several_and_makes_ones_own(browser, fresh):  # noqa: F811
    import os
    mock, page, bad = page_of(browser, fresh)
    m = mock.mapping.room.mudras
    card = page.get_by_role("region", name="Room look", exact=True)
    card.locator('[data-nfold="roomhands"] > summary').click()
    pick = card.get_by_role("group", name="Mudras")
    assert tw(lambda: pick.locator(".mudra").count() == len(MU.MUDRAS))
    pick.get_by_role("button", name="Hold Gyan (Jnana)").click()
    assert tw(lambda: m.names == ("gyan",)) and tw(lambda: pick.get_by_role("button", name="Hold Gyan (Jnana)").get_attribute("aria-pressed") == "true")
    pick.get_by_role("button", name="Several").click()
    pick.get_by_role("button", name="Hold Anjali").click()
    assert tw(lambda: m.names == ("gyan", "anjali") and m.every == 4)
    pick.get_by_label("Bars until the next gesture").select_option("8")
    assert tw(lambda: m.every == 8 and m.names == ("gyan", "anjali"))
    if os.environ.get("ROOM_SHOTS"):
        pick.screenshot(path=str(Path(os.environ["ROOM_SHOTS"]) / "mudra_picker.png"))
    card.locator('[data-nfold="ownpose"] > summary').click()
    card.get_by_label("Pose: index finger").evaluate("(e) => { e.value = 0.8; e.dispatchEvent(new Event('input', { bubbles: true })); }")
    assert tw(lambda: m.names == ("draft",) and abs(m.own["draft"][4] - 0.8) < 0.01)
    card.get_by_label("Name of the pose").fill("My Wave!")
    card.get_by_role("button", name="Save", exact=True).last.click()
    assert tw(lambda: m.names == ("my-wave",) and "my-wave" in m.own)
    pick.get_by_role("button", name="Free movement").click()
    assert tw(lambda: m.names == ())
    pick.get_by_role("button", name="Forget my-wave").click()
    assert tw(lambda: "my-wave" not in m.own)
    assert not bad, bad
    page.close()

def test_a_pose_of_ones_own_bends_the_wrist_both_ways():
    p = MU.Player()
    p.own["mine"] = [0.1] * 15 + [0.3, 0.4, 0.6, 0.1]
    p.play(["mine"])
    for _ in range(200):
        p.frame(1 / 60)
    assert list(np.round(p.tell(1).goal[16:18], 2)) == [0.4, 0.6]


def test_a_broken_file_costs_only_what_is_broken_and_is_kept(tmp_path):
    import json
    from stage.mapping.outputs import MappingStore
    good = [0.1] * 19
    path = tmp_path / "mapping.json"
    raw = json.loads(MappingStore(None, program_size=(1280, 720)).file_text())
    raw["mudras"] = dict(names=["gyan", "nobody", 3], every=7, own={"wave": good, "gyan": good, "huge": [10 ** 400] * 19, "../x": good, "short": [1], **{f"p{k}": good for k in range(40)}})
    path.write_text(json.dumps(raw), encoding="utf-8")
    st = MappingStore(path, program_size=(1280, 720))
    m = st.room.mudras
    assert st.status == "loaded" and st.backup_first
    assert m.names == ("gyan",) and m.every == 0 and "wave" in m.own and "gyan" not in m.own and "huge" not in m.own and len(m.own) == MU.MOST
    for bad in ([], "x", dict(own=[1]), dict(names="gyan")):
        raw["mudras"] = bad
        path.write_text(json.dumps(raw), encoding="utf-8")
        st = MappingStore(path, program_size=(1280, 720))
        assert st.status == "loaded" and st.backup_first and st.room.mudras.names == ()


def test_the_pose_being_tried_is_nobodys_place(tmp_path):
    from stage.mapping.outputs import MappingStore
    st = MappingStore(None, program_size=(1280, 720))
    for k in range(MU.MOST):
        st.mudra_command(dict(save=f"p{k}", pose=[0.1] * 19))
    st.mudra_command(dict(save="draft", pose=[0.2] * 19))
    st.mudra_command(dict(names=["draft"]))
    with pytest.raises(ValueError):
        st.mudra_command(dict(save="one-more", pose=[0.1] * 19))
    d = st.file_dict()["mudras"]
    assert len(d["own"]) == MU.MOST and "draft" not in d["own"] and d["names"] == []


def test_browser_the_assistant_says_in_words_what_the_hands_will_do(browser, fresh):  # noqa: F811
    _, page, bad = page_of(browser, fresh)
    say = lambda **c: page.evaluate("async (c) => (await import('/static/assistant_text.js')).describeCommand(c)", dict(cmd="mudra", **c))
    assert say(names=["abhaya"], every=0) == say(names="abhaya") == 'Let the neon hands hold the gesture "abhaya"'
    assert say(names=["gyan", "anjali"], every=8) == 'Let the neon hands hold these gestures in turn: "gyan", "anjali", a new one every 8 bars'
    assert say(names=[]) == "Let the neon hands move freely again"
    assert say(every=1).endswith("every bar")
    assert not bad, bad
    page.close()
