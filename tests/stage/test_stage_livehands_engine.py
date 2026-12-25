"""Live hands in the engine and the server: the `livehands` command, gestures that do something, the drivers' signals, the wall scan, and who may see the camera's picture."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hand_pictures as P  # noqa: E402
from test_stage_engine import env, errors, run, slot_cell  # noqa: E402,F401  (env is a fixture)
from test_stage_livehands_desk import NoCamera, Seen, hand  # noqa: E402

from stage import drivers, engine as se, obs  # noqa: E402
from stage.livehands import desk as D  # noqa: E402

SHOWN = [("comp/room_on", 1), ("comp/room_kind", 6), ("comp/room_hands", 2)]


@pytest.fixture
def hands(env):
    tr = Seen()
    d = D.LiveHands(env.tmp / "state", tracker=lambda: tr, camera=NoCamera(), now=env.now, keep=lambda k: env.settings.update(livehands=k))
    d._run = lambda: None
    env.attach_livehands(d)
    for path, v in SHOWN:
        env.submit(dict(cmd="set", path=path, value=v))
    env.tr, env.d = tr, d
    run(env, 2)
    assert errors(env) == []
    return env


def cmd(env, source="panel", **c):
    env.submit(dict(cmd="livehands", **c), source=source)
    run(env)


def go(env, seconds, *seen):
    env.tr.hands = list(seen)
    for i in range(int(seconds * 30)):
        env.d.read(env.tr, np.zeros((4, 4, 3), np.uint8), env.now())
        run(env, 2)


def test_without_it_the_packet_says_so_and_the_signals_are_0(env):
    run(env)
    p = env.live()["livehands"]
    assert p["available"] is False and p["on"] is False and "not available" in p["status"]
    env.submit(dict(cmd="livehands", on=True), source="panel")
    run(env)
    assert "not available" in errors(env)[-1]["error"]
    assert all(env._last_signals[k] == 0 for k in drivers.HAND_SOURCES)


def test_a_persons_hand_moves_the_drawn_one(hands):
    env = hands
    cmd(env, on=True)
    go(env, 2.0, hand(P.POSES["fist"]))
    drawn = env.mapping.room.sweeps.hands
    assert drawn.each[1].hold > 0.99 and drawn.each[1].x[3:15].min() > 0.75 and drawn.each[0].hold == 0
    assert env.live()["livehands"]["hands"]["right"]["gesture"] == "fist" and errors(env) == []
    go(env, 2.5)
    assert drawn.each[1].hold == 0


@pytest.mark.parametrize("source", ["agent", "assistant", None, "osc"])
def test_only_a_person_switches_the_camera_on(hands, source):
    cmd(hands, source=source, on=True)
    assert not hands.d.on and "Hands tab" in errors(hands)[-1]["error"]


def test_a_gesture_launches_a_column_and_counts_as_the_persons_doing(hands):
    env = hands
    slot_cell(env, 0, 1)
    slot_cell(env, 1, 1)
    slot_cell(env, 0, 2)
    cmd(env, source="agent", trigger=dict(gesture="fist", do="next", transition="fade"))
    cmd(env, on=True)
    seen, real = [], env.submit
    env.submit = lambda c, source=None, who=None: (seen.append((c, source, who)), real(c, source=source, who=who))[1]
    go(env, 0.6, hand(P.POSES["fist"]))
    assert [(c["cmd"], c["layer"], c["column"], c["transition"]) for c, _, _ in seen] == [("launch_cell", 0, 1, dict(kind="fade")), ("launch_cell", 1, 1, dict(kind="fade"))]
    assert seen[0][1] == "hands" and obs.actor("hands", seen[0][2]) == dict(kind="human", via="hands", gesture="fist", hand="right")
    run(env, 200)
    assert errors(env) == []
    assert {v["cell"][1] for v in env.transport.state()["playing"].values()} == {1}
    go(env, 0.6, hand(P.POSES["open"]))
    go(env, 0.6, hand(P.POSES["fist"]))
    assert [(c["layer"], c["column"]) for c, _, _ in seen[2:]] == [(0, 2)]


def test_scenes_with_rules_hear_every_gesture_and_cannot_stop_its_trigger(hands):
    env, heard = hands, []

    def event(*a):
        heard.append(a)
        raise RuntimeError("a scene went wrong")
    env.figures = getattr(env, "figures", None) or type("F", (), {})()      # the program's own part for figures, where it has one: the frame needs all of it
    env.figures.event = event
    slot_cell(env, 0, 1)
    cmd(env, trigger=dict(gesture="fist", do="next"))
    cmd(env, on=True)
    go(env, 0.6, hand(P.POSES["fist"]))
    run(env, 200)
    assert heard == [("gesture", "fist", "right")] and {v["cell"][1] for v in env.transport.state()["playing"].values()} == {1}


def test_a_push_casts_and_can_be_switched_off(hands):
    env = hands
    casts, sw = [], env.mapping.room.sweeps
    real = sw.cast
    sw.cast = lambda: casts.append(1) or real()
    cmd(env, on=True)
    cmd(env, trigger=dict(gesture="gyan", do="cast"))

    def push():
        go(env, 0.5, hand(P.POSES["open"], size=0.03))
        for i in range(12):
            go(env, 1 / 30 + 1e-6, hand(P.POSES["open"], size=0.03 * 1.055 ** i))
        go(env, 0.8, hand(P.POSES["open"], size=0.03))
    casts.clear()
    env._last_signals = {}
    push()
    n = len(casts)
    assert n >= 1
    cmd(env, push_casts=False)
    casts.clear()
    push()
    assert len(casts) < n or n == 0
    casts.clear()
    go(env, 0.6, hand(P.touching(1)))
    assert casts


def test_blackout_stays_black_and_freeze_freezes(hands):
    env = hands
    cmd(env, on=True)
    go(env, 1.5, hand(P.POSES["open"]))
    env.submit(dict(cmd="freeze", op="on"), source="panel")
    run(env, 2)
    before = env.mapping.room.sweeps.hands.each[1].x.copy()
    go(env, 1.0, hand(P.POSES["fist"]))
    assert np.abs(env.mapping.room.sweeps.hands.each[1].x - before).max() < 1e-9
    env.submit(dict(cmd="freeze", op="off"), source="panel")
    env.submit(dict(cmd="blackout", op="on"), source="panel")
    go(env, 1.0, hand(P.POSES["fist"]))
    assert env.mapping.room.level == 0.0 and env.safety_state()["blackout"]


def test_a_control_can_follow_a_hand(hands):
    env = hands
    spec = dict(kind="audio", source="hand.right_y", mode="range", lo=0, hi=1, attack_ms=0, release_ms=0)
    env.submit(dict(cmd="driver_add", path="layer/0/opacity", spec=spec))
    cmd(env, on=True)
    go(env, 1.5, hand(P.POSES["open"], at=(0.3, 0.1)))
    assert errors(env) == [] and env._last_signals["hand.right_y"] > 0.85
    high = env.comp.layers[0].bank.values(1 / 60, env._last_signals)["opacity"]
    go(env, 1.5, hand(P.POSES["open"], at=(0.3, 0.9)))
    assert high > 0.8 and env.comp.layers[0].bank.values(1 / 60, env._last_signals)["opacity"] < 0.3


def test_the_scan_and_the_hands_keep_out_of_each_others_way(hands):
    env = hands
    cmd(env, on=True)
    env.submit(dict(cmd="automap", op="check", agree=True), source="panel")
    run(env)
    assert "Live hands uses a camera" in errors(env)[-1]["error"]
    cmd(env, on=False)
    env.automap.running = "scan"
    cmd(env, on=True)
    assert "wall scan" in errors(env)[-1]["error"] and not env.d.on
    env.automap.running = None


def test_what_is_set_is_kept_and_that_it_was_on_is_not(hands):
    env = hands
    cmd(env, on=True, camera=1, smoothing=0.7, mode="mudra")
    cmd(env, trigger=dict(gesture="open", do="cast"))
    kept = env.settings.get("livehands")
    assert kept["camera"] == 1 and kept["smoothing"] == 0.7 and kept["mode"] == "mudra" and len(kept["triggers"]) == 1 and "on" not in kept
    d = D.LiveHands(env.tmp / "state", kept=kept, tracker=lambda: None, camera=NoCamera())
    assert not d.on and d.c["mode"] == "mudra"


def test_it_never_takes_the_full_show_over_by_itself(hands):
    assert "livehands" in se.PILOT_NOT_OPERATOR


# ------------------------------------------------------------------ the server

class H:
    def __init__(self, addr="127.0.0.1", **headers):
        self.headers, self.client_address = headers, (addr, 5)


def server(engine):
    from stage.server import StageServer
    return StageServer(engine, None, Path(__file__).parent, token="t")


def test_the_live_view_stays_on_this_computer_and_is_not_for_agents(hands):
    from stage.server import _Reply
    env = hands
    s = server(env)
    cmd(env, on=True)
    go(env, 0.3, hand(P.POSES["open"]))
    panel = {"X-Stage-Client": "panel"}
    for route in (s.r_hands_view, s.r_hands_picture, s.r_hands_cameras):
        for h in (H("192.168.1.7", **panel), H("127.0.0.1", **panel, **{"X-Agent": "1"}), H("127.0.0.1")):
            with pytest.raises(_Reply) as e:
                route(h, {}, b"")
            assert e.value.status == 403
    st, _, data, _ = s.r_hands_view(H(**panel), {}, b"")
    assert st == 200 and len(json.loads(data)["hands"][0]["points"]) == 21
    pytest.importorskip("cv2")
    env.d.read(env.tr, np.zeros((480, 640, 3), np.uint8), env.now())
    st, ctype, data, headers = s.r_hands_picture(H(**panel), {}, b"")
    assert ctype == "image/jpeg" and data[:2] == b"\xff\xd8" and headers["Cache-Control"] == "no-store"
    assert "points" not in json.dumps(env.live()["livehands"])


def test_a_camera_source_shares_its_camera():
    import time

    from stage.livehands.camera import Camera
    from stage.sources.camera import CameraSource
    from stage.sources.registry import parse
    log, got = [], []

    class Cap:
        def __init__(self, who):
            self.who = who
            log.append("open " + who)

        def read(self):
            time.sleep(0.004)
            return True, np.zeros((8, 8, 3), np.uint8)

        def release(self):
            log.append("close " + self.who)
    cam = Camera(lambda b, t: got.append(t), opener=lambda *a: Cap("hands"))
    CameraSource.hands = cam
    src = None

    def until(fn):
        end = time.monotonic() + 5
        while not fn() and time.monotonic() < end:
            time.sleep(0.005)
        assert fn(), log
    try:
        cam.start(0)
        until(lambda: got)
        src = CameraSource(parse("live:camera:0"), None, opener=lambda *a: Cap("source"))
        until(lambda: cam.shared)
        assert log == ["open hands", "close hands", "open source"]
        src._stop.set()
        src._kick.set()
        until(lambda: log[-1] == "open hands" and not cam.shared)
        assert log == ["open hands", "close hands", "open source", "close source", "open hands"]
    finally:
        CameraSource.hands = None
        cam.close()
        if src is not None:
            src._stop.set()
