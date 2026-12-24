"""Live hands, the desk: made-up readings in, drawn hands, words, signals and commands out. No camera, no model file, no thread."""
import json
import math
import time

import numpy as np
import pytest

import hand_pictures as P
from stage.livehands import camera as C, desk as D, gesture as G, moves as V, retarget as R
from stage.livehands.forms import FORMS, form
from stage.livehands.track import Hand
from test_stage_livehands_retarget import person

FLIP = np.diag([-1.0, 1, 1])


class NoCamera:
    def __init__(self):
        self.on, self.number, self.state, self.error, self.shared, self.starts, self.held, self.silent = False, None, "off", "", False, [], None, False

    def start(self, number):
        self.on, self.number, self.state = True, number, "ready"
        self.starts.append(number)

    def stop(self, wait=0):
        self.on, self.state = False, "off"

    close = stop


class Seen:
    """A tracker that sees what the test shows it."""
    bright = 200.0

    def __init__(self):
        self.hands = []

    def see(self, bgr, t):
        return self.hands


def hand(pose, side="right", turn=P.PALM, at=(0.3, 0.6), size=0.03, **k):
    return Hand(side, person(pose, side, turn, **k), np.zeros((21, 2)) + at, size, 0.95)


class Rig:
    def __init__(self, tmp_path, **k):
        self.t, self.kept = 100.0, []
        self.tr = Seen()
        self.d = D.LiveHands(tmp_path, tracker=lambda: self.tr, camera=NoCamera(), now=lambda: self.t, keep=self.kept.append, **k)
        self.d._run = lambda: None                                     # the thread's work is done by hand
        self.got = []

    def on(self):
        self.d.command(dict(on=True), "panel")
        return self

    def go(self, seconds, hands=None, fps=60, rate=30, each=None):
        if hands is not None:
            self.tr.hands = hands
        for i in range(int(round(seconds * fps))):
            self.t += 1 / fps
            if self.d.on and i % (fps // rate) == 0:
                if each is not None:
                    self.tr.hands = each(i / fps)
                self.d.read(self.tr, np.zeros((4, 4, 3), np.uint8), self.t)
            self.got += self.d.frame(1 / fps)
        return self


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def test_off_at_the_start_and_only_a_person_switches_it_on(rig):
    assert not rig.d.on and rig.d.packet()["on"] is False
    for who in ("agent", "assistant", "mcp", None, "osc", "midi"):
        with pytest.raises(ValueError, match="Hands tab"):
            rig.d.command(dict(on=True), who)
        with pytest.raises(ValueError, match="Hands tab"):
            rig.d.command(dict(camera=1), who)
    assert not rig.d.camera.starts
    rig.d.command(dict(on=True, camera=2), "panel")
    assert rig.d.on and rig.d.camera.starts == [2]
    assert all("on" not in k for k in rig.kept) and rig.kept[-1]["camera"] == 2


def test_it_does_not_open_a_camera_the_scan_uses(tmp_path):
    r = Rig(tmp_path, busy=lambda: "the wall scan uses the camera")
    with pytest.raises(ValueError, match="wall scan"):
        r.on()
    assert not r.d.on and not r.d.camera.starts


def test_the_right_hand_moves_the_right_one_and_can_be_switched(rig):
    rig.on().go(1.0, [hand(P.POSES["fist"])])
    assert rig.d.live(0) is None
    goal, hold, arm, whole = rig.d.live(1)
    assert hold == 1.0 and goal.shape == (25,) and goal[3:15].min() > 0.8 and whole[3] > 0
    rig.d.command(dict(mirror=False), "panel")
    rig.go(2.0)
    assert rig.d.live(1) is None and rig.d.live(0)[1] == 1.0 and rig.d.live(0)[3][3] < 0
    rig.d.command(dict(mirror=True, follow="left"), "panel")
    rig.go(2.0)
    assert rig.d.live(0) is None and rig.d.live(1) is None


def test_a_hand_eases_in_and_out_and_rides_out_a_dropout(rig):
    rig.on()
    hold = lambda: rig.d.live(1)[1] if rig.d.live(1) else 0.0
    holds = []
    for _ in range(40):
        rig.go(1 / 30, [hand(P.POSES["open"])])
        holds.append(hold())
    assert holds[0] < 0.1 and holds[-1] == 1 and max(np.diff(holds)) < 0.15
    rig.go(0.2, [])                                                    # a few pictures without it
    assert hold() == 1
    out = []
    for _ in range(60):
        rig.go(1 / 30, [])
        out.append(hold())
    assert out[-1] == 0 and min(np.diff(out)) > -0.1


def test_place_follows_within_a_range_and_a_hand_nearer_comes_nearer(rig):
    rig.on().go(1, [hand(P.POSES["open"], at=(0.35, 0.6))])
    a = rig.d.live(1)[3]
    rig.go(1, [hand(P.POSES["open"], at=(0.05, 0.2))])
    b = rig.d.live(1)[3]
    assert b[3] > a[3] + 0.1 and b[4] > a[4] + 0.1
    rig.go(1, [hand(P.POSES["open"], at=(-3, -3))])
    c = rig.d.live(1)[3]
    assert c[3] <= 0.86 and c[4] <= 0.43
    rig.go(0.5, [hand(P.POSES["open"], at=(0.35, 0.6), size=0.045)])
    assert rig.d.live(1)[0][19] > 0.6 and rig.d.live(1)[3][5] > a[5] + 0.1


def test_it_follows_fast_and_holds_still(rig):
    rig.on().go(1, [hand(P.POSES["open"])])
    n = 0
    rig.tr.hands = [hand(P.POSES["fist"])]
    while rig.d.live(1)[0][4] < 0.63 and n < 60:
        rig.go(1 / 60)
        n += 1
    assert n / 60 < 0.09, f"{n / 60 * 1000:.0f} ms"
    rig.go(1)
    raw, out = [], []
    for i in range(60):
        h = hand(P.POSES["rest"], noise=0.12, seed=i)
        raw.append(R.fit(h.points).pose[3:15])
        rig.go(1 / 30, [h])
        out.append(rig.d.live(1)[0][3:15])
    assert np.std(out[16:], 0).mean() < 0.55 * np.std(raw[16:], 0).mean()


@pytest.mark.parametrize("pose,name", [("open", "open"), ("fist", "fist"), ("point", "point"), (1, "gyan"), (2, "shuni"), (3, "prithvi"), (4, "buddhi")])
@pytest.mark.parametrize("side", ["left", "right"])
def test_gestures_have_names(rig, pose, name, side):
    rig.on().go(0.6, [hand(P.touching(pose) if isinstance(pose, int) else P.POSES[pose], side)])
    w = rig.d.packet()["hands"][side]
    assert w["seen"] and w["gesture"] == name and w["mudra"] == (name if name in G.MUDRAS else None)
    assert [x[1] for x in rig.got] == [name]


@pytest.mark.parametrize("name", list(G.MUDRAS))
def test_every_mudra_is_what_it_is_called(name):
    assert set(FORMS) == set(G.MUDRAS)
    from stage.livehands import signs
    c, t = signs.judge(*signs.measure(person(form(name))), signs.References())
    assert G.shape(c, t)[0] == name, (c, t)
    tip = R.joints(form(name))[0, :, 3]
    for i in range(1, 5):
        gap = np.linalg.norm(tip[i] - tip[0])
        assert gap < R.TOUCH[i - 1] + 0.3 if i in G.MUDRAS[name] else gap > 3.0, (i, gap)


def test_mudra_mode_gives_the_clean_form(rig):
    rig.d.command(dict(mode="mudra"), "panel")
    rig.on().go(1.0, [hand(P.touching(3), noise=0.05)])
    goal = rig.d.live(1)[0]
    assert np.abs(np.r_[goal[:16], goal[24]] - form("prithvi")).max() < 0.03
    rig.go(1.0, [hand(P.POSES["open"])])
    assert np.abs(rig.d.live(1)[0][:15] - form("prithvi")[:15]).max() < 0.03      # held until another is shown


def test_a_push_of_the_palm_is_a_push_and_a_step_nearer_is_not(rig):
    rig.on().go(0.5, [hand(P.POSES["open"], size=0.03)])
    rig.got.clear()
    rig.go(0.3, each=lambda t: [hand(P.POSES["open"], size=0.03 * math.exp(1.6 * t))])
    assert [x[1] for x in rig.got] == ["push"]
    rig.got.clear()
    rig.go(1.5)
    rig.go(2.0, each=lambda t: [hand(P.POSES["open"], size=0.045 * math.exp(0.2 * t))])
    rig.go(1.0, [hand(P.POSES["fist"], size=0.03)])
    rig.go(0.3, each=lambda t: [hand(P.POSES["fist"], size=0.03 * math.exp(1.6 * t))])
    assert "push" not in [x[1] for x in rig.got]


def test_a_gesture_does_what_was_set_once_per_showing(rig):
    rig.d.command(dict(trigger=dict(gesture="fist", do="column", column=2, transition="fade")), "agent")
    rig.d.command(dict(trigger=dict(gesture="gyan", hand="left", do="cast")), "panel")
    assert [t["says"] for t in rig.d.packet()["triggers"]] == ["column 3 with fade", "casts"]
    rig.on().go(1.0, [hand(P.POSES["fist"])])
    did = [x for x in rig.got if x[2]]
    assert len(did) == 1 and did[0][2]["column"] == 2 and rig.d.packet()["recent"][-1]["did"] == "column 3 with fade"
    rig.go(1.0, [hand(P.touching(1))])                                # the right hand; the left one was meant
    assert len([x for x in rig.got if x[2]]) == 1
    rig.d.command(dict(trigger=dict(gesture="fist", do="none")), "agent")
    assert len(rig.d.packet()["triggers"]) == 1


BAD = [dict(), dict(x=1), dict(on=1), dict(mode="up"), dict(smoothing=2), dict(smoothing=True), dict(camera="0"), dict(camera=-1), dict(mudra="fist"), dict(record="../x"), dict(play="a/b"),
       dict(trigger=dict(gesture="wave", do="cast")), dict(trigger=dict(gesture="fist", do="column")), dict(trigger=dict(gesture="fist", do="look", look="a", to="nowhere")),
       dict(trigger=dict(gesture="fist", do="blackout")), dict(delete="not there"), dict(play="not there"), dict(record=False), dict(record="a"), dict(mode=[]), dict(trigger=[])]


@pytest.mark.parametrize("n", range(len(BAD)))
def test_what_makes_no_sense_is_refused_and_changes_nothing(rig, n):
    before = json.dumps(rig.d.packet())
    with pytest.raises(ValueError):
        rig.d.command(BAD[n], "panel")
    assert json.dumps(rig.d.packet()) == before


def test_the_persons_hands_win_over_the_ai(rig):
    rig.d.command(dict(mudra="gyan"), "agent")
    rig.on().go(1.0, [])
    assert np.abs(rig.d.live(1)[0][:15] - form("gyan")[:15]).max() < 0.02
    rig.go(1.5, [hand(P.POSES["fist"])])
    assert rig.d.live(1)[0][3:15].min() > 0.8 and np.abs(rig.d.live(0)[0][:15] - form("gyan")[:15]).max() < 0.02
    for c in (dict(mode="free"), dict(mudra=""), dict(play=""), dict(on=False)):
        with pytest.raises(ValueError, match="go first"):
            rig.d.command(c, "assistant")
    with pytest.raises(ValueError, match="by a person"):
        rig.d.command(dict(smoothing=0.1), "agent")
    rig.d.command(dict(trigger=dict(gesture="open", do="cast")), "agent")
    rig.go(1.5, [])
    rig.d.command(dict(mode="free"), "assistant")
    assert rig.d.c["mode"] == "free"


def test_an_ai_can_ask_and_a_person_answers(rig):
    rig.d.command(dict(ask=True), "agent")
    assert rig.d.packet()["asked"]["by"] == "agent" and not rig.d.on
    rig.go(61)
    assert rig.d.packet()["asked"] is None
    rig.d.command(dict(ask=True), "assistant")
    rig.d.command(dict(ask=False), "panel")
    for who in ("assistant", "agent"):
        with pytest.raises(ValueError, match="said no"):
            rig.d.command(dict(ask=True), who)
    rig.t += D.NO_S
    rig.d.command(dict(ask=True), "assistant")
    rig.on()
    assert rig.d.packet()["asked"] is None


def test_a_movement_is_recorded_kept_and_played_as_a_loop(rig, tmp_path):
    rig.on()
    rig.d.command(dict(record="Slow Wave"), "panel")
    rig.go(2.0, each=lambda t: [hand(P.POSES["open"] * (1 - t / 2) + P.POSES["fist"] * t / 2)])
    assert rig.d.packet()["recording"]["seconds"] > 1.8
    rig.d.command(dict(record=False), "panel")
    assert rig.d.packet()["moves"] == ["slow wave"]
    assert (tmp_path / "hand_moves" / "slow_wave.npz").stat().st_size < 100_000
    rig.d.command(dict(on=False), "panel")
    rig.go(1.5)
    assert rig.d.live(1) is None
    rig.d.command(dict(play="slow wave"), "agent")
    got = []
    for _ in range(180):
        rig.go(1 / 60)
        got.append(rig.d.live(1)[0][4] if rig.d.live(1) else 0)
    got = np.array(got[60:])
    assert got.max() > 0.7 and got.min() < 0.35 and np.abs(np.diff(got)).max() < 0.12      # goes round, and the seam does not jump
    assert rig.d.live(0) is None                                      # that hand was not there
    rig.d.command(dict(play=""), "agent")
    rig.go(1.5)
    assert rig.d.live(1) is None
    rig.d.command(dict(delete="slow wave"), "panel")
    assert rig.d.packet()["moves"] == []


def test_a_foreign_file_is_not_played(tmp_path):
    s = V.Shelf(tmp_path)
    for write in (lambda f: f.write_text("{"), lambda f: np.savez(f, version=1), lambda f: np.savez(f, version=1, rate=30, rows=np.zeros((40, 2, V.WIDTH)) + 1e9, there=np.ones((40, 2)))):
        write(tmp_path / "a.npz")
        with pytest.raises(ValueError):
            s.load("a")


def test_signals_follow_the_hand_and_are_0_without_one(rig):
    assert rig.d.signals() == D.ZERO
    rig.on().go(1, [hand(P.POSES["open"], at=(0.2, 0.25))])
    s = rig.d.signals()
    assert set(s) == set(D.SOURCES) and s["hand.seen"] == 1 and s["hand.right_open"] > 0.8 and s["hand.right_x"] == pytest.approx(0.8, abs=.02) and s["hand.right_y"] == pytest.approx(0.75, abs=.02)
    assert s["hand.left_x"] == 0 and all(0 <= v <= 1 for v in s.values())
    rig.go(1, [hand(P.touching(1))])
    assert rig.d.signals()["hand.right_pinch"] > 0.9
    rig.go(3.5, [])
    assert rig.d.signals() == D.ZERO


def test_the_packet_is_words_and_numbers_and_the_view_is_apart(rig):
    rig.on().go(1, [hand(P.POSES["open"])])
    text = json.dumps(rig.d.packet())
    assert len(text) < 3000 and "points" not in text
    assert len(rig.d.view()["hands"][0]["points"]) == 21
    json.dumps(rig.d.view())


def test_off_closes_the_camera_and_forgets_the_picture(rig):
    rig.on()
    rig.d.view()
    rig.go(0.2, [hand(P.POSES["open"])])
    assert rig.d._small is not None
    rig.d.command(dict(on=False), "panel")
    assert not rig.d.camera.on and rig.d._small is None and rig.d.picture() is None and rig.d.view()["hands"] == []


def test_what_is_remembered_is_checked():
    assert D.clean_kept(None) == D.DEFAULTS
    assert D.clean_kept(dict(mode="x", smoothing="a", on=True, triggers=[1, dict(gesture="fist", do="cast")])) == dict(D.DEFAULTS, triggers=[dict(gesture="fist", hand="any", do="cast")])


def test_without_the_model_file_it_says_so_and_closes_the_camera(tmp_path, monkeypatch):
    monkeypatch.setattr(D._model, "HERE", tmp_path / "no")
    cam = NoCamera()
    d = D.LiveHands(tmp_path, camera=cam)
    try:
        d.command(dict(on=True), "panel")
        d._picture(np.zeros((4, 4, 3), np.uint8), time.monotonic())
        wait(lambda: d.error)
        assert "python -m stage.livehands.model" in d.packet()["status"] and not d.on and not cam.on
    finally:
        d.close()


# ------------------------------------------------------------------ the camera

class Cap:
    def __init__(self, log, n):
        self.log, self.n = log, n
        log.append(("open", n))

    def read(self):
        time.sleep(0.004)
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        self.log.append(("release", self.n))


def wait(fn, s=5.0):
    end = time.monotonic() + s
    while not fn() and time.monotonic() < end:
        time.sleep(0.005)
    assert fn()


def test_one_camera_is_opened_once_and_shared():
    log, got = [], []
    c = C.Camera(lambda b, t: got.append(t), opener=lambda n, size, fps: Cap(log, n))
    try:
        c.start(1)
        wait(lambda: len(got) > 3)
        assert log == [("open", 1)] and not c.shared
        c.claim("source", 1)                                           # a camera source is about to open it: it is free when claim returns
        assert log == [("open", 1), ("release", 1)] and c.held is None
        n = len(got)
        c.offer("source", np.zeros((4, 4, 3), np.uint8))
        assert len(got) == n + 1 and c.shared and c.state == "ready"
        c.claim("other", 5)
        c.offer("other", np.zeros((4, 4, 3), np.uint8))
        assert len(got) == n + 1                                       # another camera's pictures are not looked at
        c.free("source")
        wait(lambda: log[-1] == ("open", 1) and not c.shared)
        c.stop(wait=2)
        assert log[-1] == ("release", 1) and not c.on
    finally:
        c.close()


def test_a_camera_that_does_not_open_is_said_and_tried_again():
    n = []

    def opener(*a):
        n.append(1)
        if len(n) < 2:
            raise RuntimeError("in use")
        return Cap([], 0)
    c = C.Camera(lambda b, t: None, opener=opener)
    try:
        c.start(0)
        wait(lambda: c.state == "failed")
        assert "in use" in c.error
        wait(lambda: c.state == "ready")
    finally:
        c.close()


def test_the_readings_can_be_capped_and_the_newest_picture_is_taken(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "READINGS", 10.0)
    seen, sent = [], []

    class Tr:
        bright = 200.0

        def see(self, bgr, t):
            seen.append((t, time.monotonic()))
            return []

        def forget(self):
            pass
    d = D.LiveHands(tmp_path, tracker=Tr, camera=NoCamera())
    try:
        d.command(dict(on=True), "panel")
        end = time.monotonic() + 2.0
        while time.monotonic() < end:
            sent.append(time.monotonic())
            d._picture(np.zeros((4, 4, 3), np.uint8), sent[-1])
            time.sleep(0.01)
    finally:
        d.close()
    assert 10 <= len(seen) <= 21 and np.median([at - t for t, at in seen]) < 0.05


# ------------------------------------------------------------------ the small forecast

def wave(tmp_path, where, seconds=4.0, late=0.09, every=5, fps=60, ahead=None):
    """The drawn hand's way outwards while a hand's place follows `where(t)`. every: frames between two readings; late: seconds until a reading is there. -> (times, drawn, true)."""
    rig = Rig(tmp_path)
    rig.on()
    queue, out = [], []
    keep = D.AHEAD
    D.AHEAD = keep if ahead is None else ahead
    try:
        for i in range(int(seconds * fps)):
            rig.t += 1 / fps
            if i % every == 0:
                queue.append((rig.t, hand(P.POSES["open"], at=(0.3 - where(i / fps), 0.6))))
            while queue and rig.t - queue[0][0] >= late:
                t, h = queue.pop(0)
                rig.tr.hands = [h]
                rig.d.read(rig.tr, np.zeros((4, 4, 3), np.uint8), t)
            rig.d.frame(1 / fps)
            got = rig.d.live(1)
            true = rig.d.people["right"].place((0.3 - where(i / fps), 0.6), rig.d.c["reach"])[0]
            out.append((i / fps, got[3][3] if got else np.nan, true))
    finally:
        D.AHEAD = keep
    return np.array(out).T


def lag(t, drawn, true, after=1.5):
    """Seconds by which the drawn way must be moved to fit the true one best."""
    k = t > after
    best = min(np.arange(0, 0.4, 0.005), key=lambda d: np.abs(np.interp(t[k] - d, t, true) - drawn[k]).mean())
    return float(best)


def test_a_moving_hand_is_drawn_less_late_with_the_forecast(tmp_path):
    way = lambda t: 0.12 * math.sin(2 * math.pi * 0.7 * t)
    without, with_ = (lag(*wave(tmp_path, way, ahead=a)) for a in (0.0, None))
    assert without > 0.12 and with_ < without - 0.05, (without, with_)


def test_a_hand_that_stops_or_turns_round_is_not_thrown_past_its_place(tmp_path):
    stop = lambda t: 0.25 * min(max(t - 1.5, 0.0), 0.6) / 0.6
    t, drawn, true = wave(tmp_path, stop)
    t, plain, _ = wave(tmp_path, stop, ahead=0.0)
    far = true[-1] - true[60]
    assert np.nanmax(drawn[60:]) - true[-1] < 0.12 * far and abs(drawn[-1] - true[-1]) < 0.02
    assert np.nanmax(np.abs(np.diff(drawn[60:]))) < 1.7 * np.nanmax(np.abs(np.diff(plain[60:])))      # and no jump


def test_a_still_hand_stays_still_with_the_forecast(tmp_path):
    rng = np.random.default_rng(1)
    shake = {}
    tremble = lambda t: shake.setdefault(round(t, 3), rng.normal(0, 0.002))
    a = np.nanstd(wave(tmp_path, tremble)[1][90:])
    b = np.nanstd(wave(tmp_path, tremble, ahead=0.0)[1][90:])
    assert a < 1.1 * b + 1e-4


def test_turns_as_an_axis_go_there_and_back():
    from stage.livehands.smooth import turn_of, turned_by
    rng = np.random.default_rng(0)
    for _ in range(50):
        v = rng.normal(size=3)
        v *= rng.uniform(0, 3.0) / np.linalg.norm(v)
        a = turn_of(rng.normal(size=3))
        assert np.allclose(turned_by(a, turn_of(v) @ a), v, atol=1e-6)
    assert np.allclose(turned_by(np.eye(3), np.eye(3)), 0)


def test_the_forecast_can_be_switched_off_by_the_person_and_that_is_remembered(tmp_path, monkeypatch):
    way = lambda t: 0.12 * math.sin(2 * math.pi * 0.7 * t)
    assert D.DEFAULTS["forecast"] is True and D.clean_kept(dict(forecast="x"))["forecast"] is True and D.clean_kept(dict(forecast=False))["forecast"] is False
    plain = wave(tmp_path, way, ahead=0.0)[1]
    monkeypatch.setitem(D.DEFAULTS, "forecast", False)
    assert np.allclose(wave(tmp_path, way)[1], plain, equal_nan=True)
    assert Rig(tmp_path).d.packet()["forecast"] is False
