"""Clocks that close (stage.mapping.looptime), the made-up beat, and that a live show is untouched by them. No graphics card."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.bake import beatgrid as G  # noqa: E402
from stage.mapping import blocks as B, facing, neon as N, room as R  # noqa: E402
from stage.mapping.looptime import Clock, rate  # noqa: E402


def test_live_nothing_changes():
    assert rate(12.3, 0.37) == 0.37 and rate(Clock(1.0), 0.2, 1.0) == 0.2
    a, b = R.State(), R.State()
    for i in range(200):
        a.frame(dict(room_on=1.0, room_hands=2.0), 1 / 60, sig=G.signals(i / 30), loud=0.5)
        b.frame(dict(room_on=1.0, room_hands=2.0), 1 / 60, sig=G.signals(i / 30), loud=0.5)
    assert a.t == b.t and type(a.t) is float and abs(a.t - 200 / 60 * min(1.0, 0.25 + 3 * 0.24)) < 1e-9


def test_in_a_loop_every_speed_makes_whole_turns():
    t = Clock(0.0, 8.0)
    for k in (0.11, 0.37, 1.55, 2.2):
        turns = rate(t, k) * 8.0 / math.tau
        assert abs(turns - round(turns)) < 1e-9 and abs(rate(t, k) - k) <= math.pi / 8.0 + 1e-9


@pytest.mark.parametrize("beats,bpm,fps", [(8, 90, 30), (16, 120, 60), (16, 175, 30), (32, 140, 30)])
def test_the_music_and_the_state_are_the_same_again_after_the_loop(beats, bpm, fps):
    v = dict(R.DEFAULTS, room_on=1.0, room_hands=2.0, room_music=0.6, room_shape=2.0, room_turn=0.35)
    secs = beats * 60.0 / bpm
    n = round(secs * fps)
    st, dt = R.State(), secs / n
    st.loop = secs
    g = B.flat((640, 360))
    space = facing.Space(g)

    def shot():
        b = B.settings(v, g, st.t, dt, st.beat)
        m = N.settings(v, st.sweeps, st.t, space, hands=st.sweeps.hands)
        hands = [x.x.copy() for x in st.sweeps.hands.each]
        return np.concatenate([np.ravel(b[k]) for k in ("depth", "turn", "look", "wave", "lamps", "lights", "rings")] + [np.ravel(m[k]) for k in ("line", "beat", "fronts")] + hands + [[st.phase % 1.0, st.t]])
    seen = {}
    rounds = max(3, math.ceil(14.0 / secs) + 1)
    for i in range((rounds + 1) * n):
        beat = (i % n) * beats / n
        if i % n in (0, n // 2):
            st.sweeps._since = 9.0
            st.sweeps.cast()
        s = G.signals(beat)
        st.frame(v, dt, sig=s, loud=s["level"])
        if i // n >= rounds - 1 and i % n % 7 == 0:
            seen.setdefault(i % n, []).append(shot())
    pairs = [x for x in seen.values() if len(x) == 2]
    assert len(pairs) > 10 and max(np.abs(a - b).max() for a, b in pairs) < 2e-3


def test_the_beat_is_on_the_grid_and_a_rise_ends_where_it_began():
    kicks = [G.signals(b / 100)["kick"] for b in range(1600)]
    assert all(kicks[i * 100] == 1.0 for i in range(16)) and max(kicks[50:99]) < 0.15
    assert G.signals(1.0)["snare"] == 1.0 and G.signals(0.5)["snare"] == 0.0 and G.signals(3.25) == G.signals(7.25)
    r = [G.rise(b / 10, 16) for b in range(161)]
    assert r[0] == r[160] == 0.0 and max(r) == 1.0 and max(abs(a - b) for a, b in zip(r, r[1:])) < 0.05


def test_a_corner_is_a_room_seen_by_an_ordinary_camera():
    from stage.bake.scene import corner
    g = corner((1920, 1080))
    w, h = g.size
    assert g.centre == (w / 2, h / 2) and not g.measured
    X, who = B.on_walls(g, [(w * 0.75, h * 0.6), (w * 0.1, h * 0.6), (w * 0.5, h * 0.03), (w * 0.02, h * 0.97), (w * 0.98, h * 0.97)])
    assert list(who[:3]) == [0, 1, 2] and np.isfinite(X).all(), "back wall, side wall, ceiling; and no hole in the picture"
    line = [B.on_walls(g, [(x, h * 0.6)])[1][0] for x in range(0, w, 4)]
    assert abs(line.index(0) * 4 / w - 1 / 3) < 0.01, "they meet a third from the left"
    n = g.walls[0][0]
    assert abs(math.degrees(math.acos(-n[2])) - 27) < 0.01 and abs(g.walls[0][0] @ g.walls[1][0]) < 1e-9


def test_flashes_are_counted_as_the_guidelines_do():
    pytest.importorskip("cv2")
    from stage.bake.flashes import Meter

    def run(f, n=120, fps=60, half=False):
        m = Meter()
        for i in range(n):
            p = np.zeros((54, 96, 3), np.uint8)
            p[:, :(10 if half else 96)] = int(np.clip(f(i / fps), 0, 1) * 255)
            m.add(p)
        return m.result(fps)
    strobe = run(lambda t: (t * 5) % 1 < 0.5)
    assert strobe["area"] == 1.0 and 4.5 <= strobe["most"] <= 5.5 and strobe["flashes"] >= 4.5 and not strobe["safe"]
    assert run(lambda t: (t * 2) % 1 < 0.5)["area"] == 0.0, "two a second"
    assert run(lambda t: 0.5 + 0.05 * math.sin(60 * t))["most"] == 0.0, "too small to count"
    small = run(lambda t: (t * 5) % 1 < 0.5, half=True)
    assert 0.08 < small["area"] < 0.14 and small["safe"]
    m = Meter()                                                          # every spot flickers, but never together: snow, not a flash
    rng = np.random.default_rng(1)
    phase = rng.random((27, 48))
    for i in range(120):
        on = ((i / 60 * 4 + phase) % 1 < 0.5).astype(np.uint8) * 200
        m.add(np.repeat(np.repeat(on, 2, 0), 2, 1)[..., None].repeat(3, 2))
    r = m.result(60)
    assert r["area"] > 0.9 and r["flashes"] == 0.0, "as much up as down is no flash of the picture as a whole"
    assert r["swings"] > 3 and not r["safe"], "but a quarter of it and more turns with every step, and that counts"


def test_the_calm_beat_swells_and_never_strikes():
    hard, soft = ([G.signals(b / 100, calm=c)["low"] for b in range(401)] for c in (False, True))
    jump = lambda v: max(b - a for a, b in zip(v, v[1:]))      # noqa: E731
    assert jump(hard) > 0.5 and jump(soft) < 0.05 and soft[100] == max(soft[60:140]) and abs(soft[0] - soft[400]) < 1e-9
    assert max(G.signals(b / 100, calm=True)["snare"] for b in range(400)) == 0.0


@pytest.mark.parametrize("kind, most", [("Hands", 0.08), ("Gentle", 0.03)])
def test_hands_that_cast_are_the_same_eight_beats_later_and_never_jump(kind, most):
    import numpy as np
    from stage.bake import casting as C
    h, was = getattr(C, kind)(), None
    for i in range(0, 801):
        h.beat = i / 100
        now = [h.tell(n) for n in (0, 1)]
        assert all(t.hold == 1.0 and np.isfinite(t.goal).all() and np.isfinite(t.rel).all() for t in now)
        if was is not None:
            assert max(np.abs(a.goal - b.goal).max() for a, b in zip(now, was)) < most and max(np.abs(a.rel - b.rel).max() for a, b in zip(now, was)) < 0.4
        was = now
        if i == 0:
            first = now
    assert all(np.allclose(a.goal, b.goal) and np.allclose(a.rel, b.rel) for a, b in zip(first, now))
    gather, thrown = zip(*(C.cast(b / 10) for b in range(80)))
    assert thrown[0] == 1.0 and max(gather) > 0.9 and gather[0] == 0.0


def test_what_brightens_here_and_darkens_there_counts_as_swings_too():
    """The limit of a bake: a quarter of the picture is enough, whatever the rest does meanwhile."""
    import numpy as np
    from stage.bake.flashes import Meter

    def film(times):
        m = Meter()
        for i in range(120):
            f = np.full((90, 160, 3), 60, np.uint8)
            on = int(i * times / 60) % 2
            f[:, :80] = 220 if on else 60
            f[:, 80:] = 60 if on else 220
            m.add(f)
        return m.result(60, loops=False)
    fast, slow = film(8), film(1)
    assert fast["swings"] > 3 and not fast["safe"] and fast["flashes"] <= 3, "both halves cancel in the sum, not for an eye"
    assert film(0)["swings"] == 0 and film(0)["safe"] and slow["swings"] < fast["swings"]


def test_swings_are_counted_in_seconds_and_over_the_worse_background():
    import numpy as np
    from stage.bake.flashes import Meter

    def blink(fps, times, alpha=None):
        m = Meter()
        for i in range(2 * fps):
            on = int(i * 2 * times / fps) % 2
            f = np.full((90, 160, 3), 0, np.uint8) if alpha else np.full((90, 160, 3), 220 if on else 30, np.uint8)
            m.add(np.dstack([f, np.full((90, 160), 230 if on else 0, np.uint8)]) if alpha else f)
        return m.result(fps, loops=False)["swings"]
    assert blink(24, 1) == blink(30, 1) == blink(60, 1) <= 3 < blink(24, 3)
    assert blink(30, 3, alpha=True) > 3, "black that comes and goes is nothing over black and a flash over white"


def test_a_head_that_faces_the_viewer_stays_within_ten_degrees_and_looks_straight_before_the_burst():
    import math
    from stage.bake import scene as SC

    class P(SC._Player):
        def __init__(self, scene):
            self.s, self.secs, self.v = scene, scene.beats * 60.0 / scene.bpm, {}
    w = P(SC.Scene("wipe", model="m", beats=16, calm=True, facing=True))
    turns = [math.degrees(w._look(b / 10, 9.9)) for b in range(160)]
    assert max(map(abs, turns)) <= 10 and all(abs(t) < 1e-6 for t in turns[70:80]), "the half second before beat 8"
    c = P(SC.Scene("blocks", room="corner", model="m", beats=16, facing=True))
    assert abs(math.degrees(c._look(0, 9.9)) + 14) < 0.01 and abs(c._look(0, 0) - c._look(16, 0)) < 1e-9
    assert P(SC.Scene("blocks", room="corner", model="m", beats=16))._look(3, 0.3) == 0.3, "the older clips can be made again as they were"


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_no_rate_of_strobe_hides_from_the_swings(fps):
    """Pictures exactly a fifth of a second apart look alike in a strobe of 5, 10 or 15 a second: every point has to remember its own last high and low instead."""
    import numpy as np
    from stage.bake.flashes import Meter

    def swings(value, seconds=3, loops=False):
        m = Meter()
        for i in range(seconds * fps):
            m.add(np.full((90, 160, 3), value(i), np.uint8))
        return m.result(fps, loops=loops)
    for hz in (1, 2, 3, 4, 5, 6, 7.5, 10, 15, 30):
        if 2 * hz > fps:
            continue                                                       # faster than the pictures come
        r = swings(lambda i: 230 if int(i * 2 * hz / fps + 1e-6) % 2 else 20)
        assert abs(r["swings"] - 2 * hz) <= 1, (hz, r)
        assert r["safe"] is (r["swings"] <= 3)
    assert swings(lambda i: 128)["swings"] == 0
    assert swings(lambda i: 250 * i // (3 * fps))["swings"] <= 1, "one slow way up is one swing, not many"


def test_a_clip_whose_spots_flicker_over_a_quarter_of_the_picture_is_not_safe():
    """Small blocks that fly past: no swing of a quarter together, but every spot by itself changes faster than three times a second."""
    import numpy as np
    from stage.bake.flashes import Meter

    def film(share):
        m, rng = Meter(), np.random.default_rng(3)
        phase, who = rng.random((27, 48)), rng.random((27, 48)) < share
        for i in range(120):
            on = np.where(who & ((i / 60 * 4.5 + phase) % 1 < 0.5), 200, 0).astype(np.uint8)
            m.add(np.repeat(np.repeat(on, 4, 0), 4, 1)[..., None].repeat(3, 2))
        return m.result(60)
    few, many = film(0.12), film(0.40)
    assert few["area"] < 0.2 and few["swings"] <= 3 and few["safe"]
    assert many["area"] > 0.3 and not many["safe"]
