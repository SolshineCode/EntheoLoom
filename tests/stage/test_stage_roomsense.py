"""stage.roomsense and stage.senses: movement from synthetic frame sequences, the rate limit, the hand-off between
threads, the camera worker hook (fake capture), drivers following the room, and the engine's packet. No camera is
opened, no frame is stored and no model is loaded or downloaded."""
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import engine as se  # noqa: E402
from stage import roomsense as rs  # noqa: E402
from stage import senses as sn  # noqa: E402
from stage import voice as vo  # noqa: E402
from stage.clock import Clock  # noqa: E402
from stage.drivers import AUDIO_SOURCES, ROOM_SOURCES, DriverRuntime, validate  # noqa: E402
from stage.sources import registry  # noqa: E402
from stage.sources.camera import CameraSource  # noqa: E402

W, H = 320, 180


class FakeNow:
    def __init__(self, t=50.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def scene(seed=0):
    """A still room: soft gradients and a few shapes, BGR uint8."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W]
    g = 60 + 40 * np.sin(x / 37.0) + 30 * np.cos(y / 23.0)
    img = np.stack([g, g * 0.9 + 10, g * 0.8 + 20], axis=2)
    for _ in range(6):
        cx, cy, r = rng.integers(20, W - 20), rng.integers(20, H - 20), rng.integers(6, 18)
        img[(x - cx) ** 2 + (y - cy) ** 2 < r * r] += rng.integers(20, 60)
    return np.clip(img, 20, 200).astype(np.uint8)


def with_blob(base, cx, cy, r=22, value=230):
    img = base.copy()
    y, x = np.mgrid[0:H, 0:W]
    img[(x - cx) ** 2 + (y - cy) ** 2 < r * r] = value
    return img


def room(**kw):
    now = FakeNow()
    kw.setdefault("rate_hz", 10.0)
    return rs.RoomSense(now=now, **kw), now


def play(r, now, frames, dt=0.1):
    out = []
    for f in frames:
        now.advance(dt)
        r.submit(f, owner="cam")
        out.append(r.features())
    return out


def jiggle(base, cx, cy, n, amp=12, seed=0):
    """A blob that keeps moving around (cx, cy)."""
    rng = np.random.default_rng(seed)
    return [with_blob(base, cx + int(rng.integers(-amp, amp + 1)), cy + int(rng.integers(-amp, amp + 1))) for _ in range(n)]


# ------------------------------------------------------------------------------------------------- the small picture
@pytest.mark.parametrize("shape", [(720, 1280, 3), (720, 1280, 4), (480, 640), (90, 160, 3), (54, 96, 3), (30, 40)])
def test_frames_shrink_to_a_small_gray_picture(shape):
    f = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    g = rs.to_gray_small(f)
    assert g.dtype == np.float32 and g.ndim == 2 and g.shape[1] <= 2 * rs.WIDTH and g.size <= 20000
    assert g.shape[1] >= min(shape[1], rs.WIDTH // 2)
    assert 0.0 <= float(g.min()) and float(g.max()) <= 255.0


@pytest.mark.parametrize("bad", [None, "x", np.zeros((4, 4), np.float32), np.zeros((4, 4, 2), np.uint8), np.zeros((1, 1, 3), np.uint8), np.zeros(7, np.uint8)])
def test_a_frame_that_is_not_a_picture_is_skipped_without_an_error(bad):
    r, now = room()
    assert rs.to_gray_small(bad) is None if bad is not None else True
    assert r.submit(bad, owner="cam") is False
    assert r.features()["motion"] == 0.0


# ------------------------------------------------------------------------------------------------------- movement
def test_a_still_scene_reads_no_movement():
    r, now = room()
    base = scene()
    out = play(r, now, [base] * 30)
    assert all(o["motion"] == 0.0 and o["crowd"] == 0.0 for o in out) and out[-1]["on"] is True
    assert out[-1]["motion_x"] == 0.0 and out[-1]["motion_y"] == 0.0


@pytest.mark.parametrize("side,cx", [("left", 50), ("right", 270)])
def test_a_moving_blob_reads_as_movement_on_its_side(side, cx):
    r, now = room()
    base = scene()
    out = play(r, now, [base] * 3 + jiggle(base, cx, 90, 30))
    last = out[-1]
    assert last["motion"] > 0.3, last
    assert (last["motion_x"] < -0.4) if side == "left" else (last["motion_x"] > 0.4), last
    assert abs(last["motion_y"]) < 0.35
    sig = r.signals()
    assert sig["room_on"] == 1.0 and sig["room.motion"] == last["motion"]
    assert (sig["room.x"] < 0.3) if side == "left" else (sig["room.x"] > 0.7)


def test_movement_at_the_top_reads_up_and_at_the_bottom_down():
    base = scene()
    r, now = room()
    top = play(r, now, [base] * 2 + jiggle(base, 160, 30, 25, amp=8))[-1]
    r2, now2 = room()
    bottom = play(r2, now2, [base] * 2 + jiggle(base, 160, 150, 25, amp=8))[-1]
    assert top["motion_y"] > 0.4 and bottom["motion_y"] < -0.4 and abs(top["motion_x"]) < 0.3


def test_a_blob_crossing_the_picture_moves_the_centre_from_left_to_right():
    r, now = room()
    base = scene()
    out = play(r, now, [base] * 2 + [with_blob(base, x, 90) for x in range(30, 300, 9)])
    xs = [o["motion_x"] for o in out[4:]]
    assert xs[2] < -0.3 and xs[-1] > 0.5 and all(b >= a - 0.05 for a, b in zip(xs, xs[1:]))


def test_sensor_noise_and_compression_flicker_do_not_read_as_movement():
    base = scene().astype(np.float32)
    for sigma in (2.0, 6.0, 12.0):
        rng = np.random.default_rng(int(sigma))
        r, now = room()
        frames = [np.clip(base + rng.normal(0, sigma, base.shape), 0, 255).astype(np.uint8) for _ in range(60)]
        out = play(r, now, frames)
        assert max(o["motion"] for o in out[5:]) == 0.0, sigma           # after the noise level is known: nothing
        assert max(o["motion"] for o in out) < 0.2, sigma


def test_the_whole_room_getting_brighter_or_darker_is_not_movement():
    base = scene().astype(np.float32)
    r, now = room()
    frames = []
    for i in range(40):                                                   # a light that pulses, and the exposure stepping
        gain, lift = 1.0 + 0.2 * math.sin(i * 1.9), 10.0 * math.cos(i * 0.7)
        frames.append(np.clip(base * gain + lift, 0, 255).astype(np.uint8))
    out = play(r, now, frames)
    assert max(o["motion"] for o in out) < 0.05


def test_movement_still_shows_over_noise():
    base = scene().astype(np.float32)
    rng = np.random.default_rng(4)
    r, now = room()
    noisy = lambda f: np.clip(f + rng.normal(0, 6.0, f.shape), 0, 255).astype(np.uint8)   # noqa: E731
    out = play(r, now, [noisy(base) for _ in range(10)] + [noisy(f.astype(np.float32)) for f in jiggle(base.astype(np.uint8), 250, 90, 25)])
    assert out[9]["motion"] == 0.0 and out[-1]["motion"] > 0.3 and out[-1]["motion_x"] > 0.3


def test_crowd_is_a_slow_average_of_movement():
    r, now = room()
    base = scene()
    out = play(r, now, [base] * 2 + jiggle(base, 160, 90, 20))
    assert out[-1]["motion"] > 0.35 and 0.02 < out[-1]["crowd"] < 0.5 * out[-1]["motion"]
    out = play(r, now, jiggle(base, 160, 90, 200, seed=2))
    lively = out[-1]["crowd"]
    assert lively > 0.35 and lively == pytest.approx(np.mean([o["motion"] for o in out[-80:]]), abs=0.12)
    out = play(r, now, [base] * 20)
    assert out[-1]["motion"] < 0.05 and out[-1]["crowd"] > 0.6 * lively   # the room stays "lively" for a while


def test_automatic_gain_follows_a_bigger_crowd_and_values_stay_in_range():
    r, now = room()
    base = scene()
    small = play(r, now, [base] * 2 + jiggle(base, 160, 90, 20, amp=6))[-1]["motion"]
    rng = np.random.default_rng(1)
    big = []
    for _ in range(20):                                                    # a full dance floor: a dozen people moving at once
        f = base
        for _ in range(12):
            f = with_blob(f, int(rng.integers(20, W - 20)), int(rng.integers(20, H - 20)), r=16)
        big.append(f)
    out = play(r, now, big)
    assert small > 0.2 and out[-1]["motion"] > 0.8
    after = play(r, now, jiggle(base, 160, 90, 10, amp=6, seed=3))[-1]["motion"]
    assert after < 0.6 * small                                            # the same small movement now reads smaller
    for o in out:
        assert 0.0 <= o["motion"] <= 1.0 and -1.0 <= o["motion_x"] <= 1.0 and -1.0 <= o["motion_y"] <= 1.0 and 0.0 <= o["crowd"] <= 1.0


# ----------------------------------------------------------------------------------------------- sway with the beat
def test_sway_score_finds_movement_that_repeats_with_the_beat():
    t = np.arange(80) / 10.0
    on_beat = 0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t)                    # 120 BPM = 2 Hz
    rng = np.random.default_rng(0)
    assert rs.sway_score(on_beat, 10.0, 120.0) > 0.8
    assert rs.sway_score(rng.random(80), 10.0, 120.0) < 0.3
    assert rs.sway_score(on_beat, 10.0, 0.0) == 0.0 and rs.sway_score(on_beat, 10.0, None) == 0.0
    assert rs.sway_score(on_beat[:10], 10.0, 120.0) == 0.0              # under four beats of history
    assert rs.sway_score(np.full(80, 0.3), 10.0, 120.0) == 0.0          # constant: no rhythm
    side = np.sin(2 * np.pi * 1.0 * t)                                  # left and back takes two beats
    assert rs.sway_score(np.full(80, 0.5), 10.0, 120.0, xs=side) > 0.8


def test_beat_sway_rises_for_a_crowd_moving_in_time_and_needs_a_tempo():
    base = scene()
    frames = [with_blob(base, 160 + int(60 * math.sin(2 * math.pi * 1.0 * i / 10.0)), 90) for i in range(100)]   # sways at half of 120 BPM
    r, now = room()
    assert play(r, now, frames)[-1]["beat_sway"] == 0.0                  # no tempo known
    r, now = room()
    r.set_tempo(120.0)
    assert play(r, now, frames)[-1]["beat_sway"] > 0.5
    r, now = room()
    r.set_tempo(120.0)
    assert play(r, now, [base] * 2 + jiggle(base, 160, 90, 98, amp=30))[-1]["beat_sway"] < 0.4


# -------------------------------------------------------------------------------------------- rate, threads, owners
def test_analysis_runs_about_ten_times_a_second_whatever_the_camera_rate():
    base = scene()
    for fps in (30, 60, 120):
        r, now = room()
        frames = jiggle(base, 160, 90, 12)
        for i in range(fps * 3):
            now.advance(1.0 / fps)
            r.submit(frames[i % len(frames)], owner="cam")
        assert 27 <= r.analysed <= 34, (fps, r.analysed)
        assert r.skipped == fps * 3 - r.analysed
    r, now = room(rate_hz=5.0)
    for i in range(90):
        now.advance(1.0 / 30)
        r.submit(base, owner="cam")
    assert 14 <= r.analysed <= 17


def test_a_skipped_frame_costs_almost_nothing():
    r, now = room()
    big = np.zeros((720, 1280, 3), np.uint8)
    r.submit(big, owner="cam")
    t0 = time.perf_counter()
    for _ in range(2000):
        r.submit(big, owner="cam")                                       # all inside the rate limit
    assert (time.perf_counter() - t0) / 2000 < 50e-6
    assert r.analysed == 1


def test_one_analysis_of_a_720p_frame_is_cheap():
    r, now = room()
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8) for _ in range(4)]
    costs = []
    for i in range(24):
        now.advance(0.1)
        r.submit(frames[i % 4], owner="cam")
        costs.append(r.last_ms)
    assert float(np.median(costs)) < 8.0, np.median(costs)                # measured about 1 ms; ten a second


def test_no_camera_reads_zero_everywhere_and_raises_nothing():
    r, now = room()
    f = r.features()
    assert f == dict(on=False, motion=0.0, motion_x=0.0, motion_y=0.0, crowd=0.0, beat_sway=0.0, hands_up=0.0)
    assert r.signals() == rs.ZERO_SIGNALS and set(rs.ZERO_SIGNALS) == set(rs.SIGNAL_KEYS) | {"room_on"}
    p = r.packet()
    assert p["on"] is False and p["enabled"] is True and all(p[k] == 0.0 for k in rs.ROOM_KEYS) and p["pose"]["status"] == "off"
    assert set(ROOM_SOURCES) == set(rs.SIGNAL_KEYS) and all(s in AUDIO_SOURCES for s in ROOM_SOURCES)


def test_values_fall_to_zero_when_the_camera_stops_and_a_gap_does_not_fake_movement():
    r, now = room()
    base = scene()
    play(r, now, [base] * 2 + jiggle(base, 160, 90, 20))
    before = r.features()
    assert before["on"] is True and before["motion"] > 0.3
    now.advance(1.2)
    f = r.features()
    assert f["on"] is False and 0.0 < f["motion"] < before["motion"]      # fading
    now.advance(5.0)
    assert r.features() == dict(on=False, motion=0.0, motion_x=0.0, motion_y=0.0, crowd=0.0, beat_sway=0.0, hands_up=0.0)
    assert r.signals() == rs.ZERO_SIGNALS
    r.submit(with_blob(base, 30, 30), owner="cam")                        # back after a long gap, a different picture
    assert r.features()["on"] is True and r.features()["motion"] == 0.0  # not compared with the old one


def test_switched_off_it_takes_no_frames_and_reads_zero():
    r, now = room(enabled=False)
    base = scene()
    out = play(r, now, [base] * 2 + jiggle(base, 160, 90, 10))
    assert r.analysed == 0 and out[-1]["on"] is False and out[-1]["motion"] == 0.0 and r._m.prev is None
    r.set_enabled(True)
    assert play(r, now, [base] * 2 + jiggle(base, 160, 90, 10))[-1]["motion"] > 0.3
    r.set_enabled(False)
    assert r.features()["motion"] == 0.0 and r.packet()["enabled"] is False


def test_only_one_camera_drives_the_sensing_at_a_time():
    r, now = room()
    base = scene()
    for i in range(20):
        now.advance(0.05)
        a = r.submit(base, owner="a")
        now.advance(0.05)
        b = r.submit(with_blob(base, 30 + 10 * (i % 5), 90), owner="b")   # a second camera with lots of movement
        assert b is False
    assert a is True and r.features()["motion"] == 0.0
    r.forget("a")
    now.advance(0.1)
    assert r.submit(base, owner="b") is True
    now.advance(3.0)                                                       # and a stale owner loses it by itself
    assert r.submit(base, owner="c") is True


def test_features_can_be_read_from_other_threads_while_frames_arrive():
    r = rs.RoomSense(rate_hz=1000.0)
    base = scene()
    frames = jiggle(base, 160, 90, 16)
    stop, bad, reads = threading.Event(), [], [0]

    def reader():
        while not stop.is_set():
            try:
                f, s, p = r.features(), r.signals(), r.packet()
                ok = (isinstance(f["on"], bool) and all(isinstance(f[k], float) and math.isfinite(f[k]) for k in rs.ROOM_KEYS)
                      and 0.0 <= f["motion"] <= 1.0 and -1.0 <= f["motion_x"] <= 1.0 and 0.0 <= f["crowd"] <= 1.0
                      and all(0.0 <= s[k] <= 1.0 for k in rs.SIGNAL_KEYS) and set(p) >= set(rs.ROOM_KEYS))
                if not ok:
                    bad.append(f)
                reads[0] += 1
            except Exception as ex:   # noqa: BLE001
                bad.append(ex)

    def writer(owner):
        for i in range(300):
            r.submit(frames[i % len(frames)], owner=owner)
            time.sleep(0.0005)
    readers = [threading.Thread(target=reader) for _ in range(3)]
    writers = [threading.Thread(target=writer, args=(o,)) for o in ("a", "b")]
    for t in readers + writers:
        t.start()
    for t in writers:
        t.join(20.0)
    stop.set()
    for t in readers:
        t.join(5.0)
    assert bad == [] and reads[0] > 100 and r.analysed > 20


# ------------------------------------------------------------------------------------------------------------ pose
def test_hands_up_score():
    person = lambda wl, wr: dict(nose=(0.5, 0.2), shoulders=[(0.4, 0.4), (0.6, 0.4)], wrists=[(0.35, wl), (0.65, wr)])   # noqa: E731
    assert rs.hands_up_score([]) == 0.0 and rs.hands_up_score(None) == 0.0
    assert rs.hands_up_score([person(0.7, 0.7)]) == 0.0                  # arms down
    assert rs.hands_up_score([person(0.1, 0.1)]) == 1.0                  # both above the head
    assert rs.hands_up_score([person(0.1, 0.7)]) == pytest.approx(0.5)
    assert 0.3 < rs.hands_up_score([person(0.3, 0.3)]) < 0.7             # between shoulder and head
    assert rs.hands_up_score([person(0.1, 0.1), person(0.7, 0.7)]) == pytest.approx(0.5)
    assert rs.hands_up_score([dict(wrists=[(0, 0.1)]), "x", person(0.1, 0.1)]) == 1.0   # broken entries are skipped


def test_pose_is_off_by_default_and_runs_on_its_own_thread_with_an_injected_model():
    seen = []

    def factory():
        def pose(img):
            seen.append((img.shape, threading.current_thread().name))
            return [dict(nose=(0.5, 0.2), shoulders=[(0.4, 0.4), (0.6, 0.4)], wrists=[(0.35, 0.1), (0.65, 0.1)])]
        return pose
    r = rs.RoomSense(rate_hz=200.0, pose_rate_hz=100.0, pose_factory=factory)
    frame = np.zeros((720, 1280, 3), np.uint8)
    for _ in range(5):
        r.submit(frame, owner="cam")
        time.sleep(0.01)
    assert seen == [] and r.features()["hands_up"] == 0.0 and r.packet()["pose"] == dict(on=False, status="off", detail="")
    r.set_pose(True)
    t0 = time.monotonic()
    while r.features()["hands_up"] < 0.5 and time.monotonic() - t0 < 5.0:
        r.submit(frame, owner="cam")
        time.sleep(0.01)
    try:
        assert r.features()["hands_up"] > 0.5 and r.signals()["room.hands"] > 0.5
        assert all(name == "stage-room-pose" for _, name in seen) and seen[0][0][1] <= 2 * rs.POSE_WIDTH   # a small copy
        assert r.packet()["pose"]["status"] == "ready"
        r.set_pose(False)
        assert r.features()["hands_up"] == 0.0
    finally:
        r.close()


def test_pose_without_its_model_says_what_is_missing_and_stays_zero(tmp_path):
    r = rs.RoomSense(rate_hz=200.0, pose_rate_hz=100.0, pose_model=str(tmp_path / "models" / "pose_landmarker.task"))
    r.set_pose(True)
    frame = np.zeros((90, 160, 3), np.uint8)
    t0 = time.monotonic()
    while r.packet()["pose"]["status"] != "unavailable" and time.monotonic() - t0 < 5.0:
        r.submit(frame, owner="cam")
        time.sleep(0.01)
    p = r.packet()["pose"]
    assert p["status"] == "unavailable" and "model file" in p["detail"] and r.features()["hands_up"] == 0.0
    assert r.submit(frame, owner="cam") in (True, False)                 # the movement sensing goes on
    r.close()


# ------------------------------------------------------------------------------------------- camera worker, drivers
class FakeCapture:
    def __init__(self, frames):
        self.frames, self.i = frames, 0

    def read(self):
        f = self.frames[self.i % len(self.frames)]
        self.i += 1
        return True, f

    def release(self):
        pass


def _wait(pred, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_the_camera_worker_feeds_the_room_and_the_picture_still_arrives():
    base = scene()
    r = rs.RoomSense(rate_hz=20.0)
    cam = CameraSource(registry.parse("live:camera:0"), None, opener=lambda i, s, f: FakeCapture(jiggle(base, 250, 90, 12)), fps=60, room=r)
    try:
        assert _wait(lambda: r.analysed >= 8 and r.features()["motion"] > 0.3)
        f = r.features()
        assert f["on"] is True and f["motion_x"] > 0.3
        assert cam.frames_captured > r.analysed                          # the sensing took only some of the frames
        frame = cam.take_frame()
        assert frame is not None and frame.shape == (H, W, 4)           # the render thread's hand-off is untouched
        assert threading.current_thread().name != cam._thread.name
    finally:
        cam.release()
    assert r._owner is None and r.features()["on"] is False              # released: the room reads "no camera" at once


def test_a_room_that_raises_never_stops_the_camera():
    class Broken(rs.RoomSense):
        def _pose_offer(self, frame):
            raise RuntimeError("no")
    r = Broken(rate_hz=50.0)
    r.pose_on = True
    cam = CameraSource(registry.parse("live:camera:0"), None, opener=lambda i, s, f: FakeCapture([scene()]), fps=60, room=r)
    try:
        assert _wait(lambda: cam.frames_captured >= 10)
        assert cam._w_state == "ready" and cam._w_error is None
    finally:
        cam.release()


def test_cameras_have_no_room_unless_one_is_attached():
    assert CameraSource.room is None


def test_a_control_follows_room_movement_and_position():
    r, now = room()
    base = scene()
    d = DriverRuntime(validate(dict(kind="audio", source="room.motion", attack_ms=0, release_ms=0)))
    x = DriverRuntime(validate(dict(kind="audio", source="room.x", attack_ms=0, release_ms=0)))
    b = DriverRuntime(validate(dict(kind="breath", source="room.crowd")))
    assert d.step(0.1, r.signals()) == 0.0 and x.step(0.1, r.signals()) == 0.0   # no camera: zeros
    play(r, now, [base] * 2 + jiggle(base, 270, 90, 20))
    sig = r.signals()
    assert d.step(0.1, sig) == pytest.approx(r.features()["motion"]) and d.out > 0.3
    assert x.step(0.1, sig) > 0.7
    assert 0.0 <= b.step(0.1, sig) <= 1.0
    for s in ROOM_SOURCES:
        assert validate(dict(kind="audio", source=s))["source"] == s


# ------------------------------------------------------------------------------------------------ senses and engine
def test_senses_setting_is_checked_and_merged():
    assert sn.clean(None) == dict(voice=True, lyrics=False, room=True, pose=False, share_lyrics=False)
    assert sn.clean(dict(lyrics=True)) == dict(voice=True, lyrics=True, room=True, pose=False, share_lyrics=False)
    assert sn.clean(dict(room=False), dict(voice=False, lyrics=False, room=True, pose=True)) == dict(voice=False, lyrics=False, room=False, pose=True)
    for bad in ("x", 3, dict(voice=1), dict(nope=True), dict(lyrics="yes")):
        with pytest.raises(ValueError):
            sn.clean(bad)


def make_senses(now, config=None):
    det = vo.VoiceDetector(model_factory=lambda: (lambda chunk: 0.9), threaded=False, now=now)
    return sn.Senses(config, voice=det, room=rs.RoomSense(now=now))


def test_senses_switch_the_parts_and_lyrics_stay_off_until_asked():
    now = FakeNow()
    s = make_senses(now)
    assert s.voice.enabled and s.room.enabled and not s.lyrics.enabled and not s.room.pose_on
    assert s.lyrics.feed in s.voice.listeners
    assert s.packet_lyrics() == dict(on=False, status="off", detail="", lines=[])
    s.apply(dict(lyrics=True, voice=False))
    assert not s.voice.enabled and not s.lyrics.enabled                  # lyrics need the voice gate
    s.apply(dict(lyrics=True, pose=True, room=False))
    assert s.lyrics.enabled and not s.room.enabled and not s.room.pose_on
    s.close()


class FakeAnalyzer:
    def __init__(self):
        self.f = dict(level=0.5, silence=0.0)
        self.voice = None

    def features(self):
        f = dict(self.f)
        if self.voice is not None:
            f.update(self.voice.features())
        return f


@pytest.fixture
def eng(tmp_path):
    now = FakeNow(1000.0)
    an = FakeAnalyzer()
    (tmp_path / "lib").mkdir()
    e = se.Engine(tmp_path / "lib", tmp_path / "state", analyzer=an, clock=Clock(bpm=120.0, now=now), now=now)
    e.now, e.an = now, an
    yield e
    e.close()


def step(e, n=1, dt=1 / 60):
    for _ in range(n):
        e.now.advance(dt)
        e.frame(dt)


def test_engine_without_senses_reports_them_off_and_room_signals_are_zero(eng):
    step(eng, 2)
    live = eng.live()
    assert live["room"]["on"] is False and all(live["room"][k] == 0.0 for k in rs.ROOM_KEYS)
    assert live["lyrics"] == dict(on=False, status="off", detail="", lines=[])
    assert live["audio"]["voice"] == 0.0 and live["audio"]["voice_on"] is False and live["audio"]["voice_status"]["state"] == "off"
    assert live["settings"]["senses"] == sn.DEFAULTS
    assert all(eng._last_signals[k] == 0.0 for k in rs.SIGNAL_KEYS) and live["errors"] == []


def test_engine_carries_room_and_voice_into_signals_drivers_and_the_live_packet(eng):
    s = make_senses(eng.now)
    eng.an.voice = s.voice
    eng.attach_senses(s)
    base = scene()
    eng.submit(dict(cmd="driver_add", path="layer/0/opacity", spec=dict(kind="audio", source="room.motion", attack_ms=0, release_ms=0)))
    meter = lambda: eng.live()["meters"]["layer/0/opacity"][0]            # noqa: E731
    step(eng, 2)
    assert meter() == pytest.approx(0.0, abs=1e-6)                        # no camera yet: nothing pushes the control
    for f in [base] * 2 + jiggle(base, 250, 90, 20):
        s.room.submit(f, owner="cam")
        s.voice.push(0.5 * np.ones(1600, np.float32), 16000)
        step(eng, 6)                                                      # 0.1 s of show time per camera frame
    live = eng.live()
    assert live["errors"] == []
    assert live["room"]["on"] is True and live["room"]["motion"] > 0.3 and live["room"]["motion_x"] > 0.3
    assert eng._last_signals["room.motion"] == pytest.approx(live["room"]["motion"], abs=1e-3) and eng._last_signals["room_on"] == 1.0
    assert meter() == pytest.approx(live["room"]["motion"], abs=0.02)
    assert s.room._bpm == 120.0                                           # the tempo reaches the sway estimate
    assert live["audio"]["voice_on"] is True and live["audio"]["voice"] > 0.8 and live["audio"]["voice_status"]["state"] == "ready"
    step(eng, 60 * 6)                                                     # the camera went away
    live = eng.live()
    assert live["room"]["on"] is False and live["room"]["motion"] == 0.0 and meter() == pytest.approx(0.0, abs=1e-6)


def test_senses_setting_is_a_remembered_command_that_names_only_what_changes(eng, tmp_path):
    s = make_senses(eng.now)
    eng.attach_senses(s)
    eng.submit(dict(cmd="settings", senses=dict(lyrics=True)))
    step(eng, 2)
    live = eng.live()
    assert live["settings"]["senses"] == dict(voice=True, lyrics=True, room=True, pose=False, share_lyrics=False) and live["errors"] == []
    assert s.lyrics.enabled and live["lyrics"]["on"] is True and live["lyrics"]["lines"] == []
    assert eng.settings.get("senses") == dict(voice=True, lyrics=True, room=True, pose=False, share_lyrics=False)
    eng.submit(dict(cmd="settings", senses=dict(room=False)))
    step(eng, 2)
    assert eng.live()["settings"]["senses"]["lyrics"] is True and not s.room.enabled and eng.live()["room"]["enabled"] is False
    n = len(eng.live()["errors"])
    for bad in (dict(), dict(lyrics="yes"), dict(other=True), "on", None):
        eng.submit(dict(cmd="settings", senses=bad))
    step(eng, 2)
    assert len(eng.live()["errors"]) == n + 5 and eng.live()["settings"]["senses"] == dict(voice=True, lyrics=True, room=False, pose=False, share_lyrics=False)
    eng.flush()
    now = FakeNow(5.0)
    e2 = se.Engine(tmp_path / "lib", tmp_path / "state", analyzer=FakeAnalyzer(), clock=Clock(bpm=120.0, now=now), now=now)
    try:
        s2 = make_senses(now)
        e2.attach_senses(s2)
        assert e2.senses_config == dict(voice=True, lyrics=True, room=False, pose=False, share_lyrics=False) and s2.lyrics.enabled and not s2.room.enabled
    finally:
        e2.close()


def test_lyrics_lines_reach_the_live_packet_and_the_assistant_summary(eng):
    from stage import assistant as sa
    s = make_senses(eng.now)
    s.lyrics._transcribe, s.lyrics._threaded = (lambda audio: "we are the light"), False
    eng.an.voice = s.voice
    eng.attach_senses(s)                                                  # the saved setting decides: lyrics are off
    assert not s.lyrics.enabled
    eng.submit(dict(cmd="settings", senses=dict(lyrics=True)))
    step(eng, 2)
    for _ in range(40):
        s.voice.push(0.5 * np.ones(1600, np.float32), 16000)             # a voice for 4 s ...
    s.voice.smoother.reset()
    s.voice._model = lambda chunk: 0.0
    for _ in range(15):
        s.voice.push(0.5 * np.ones(1600, np.float32), 16000)             # ... then none: the phrase is finished
    step(eng, 2)
    live = eng.live()
    assert live["lyrics"] == dict(on=True, status="listening", detail="", lines=["we are the light"])
    text = sa.summarise(eng.structure()[1], live, [])
    assert "LYRICS" not in text and "we are the light" not in text       # the words stay here unless sharing is switched on
    eng.submit(dict(cmd="settings", senses=dict(share_lyrics=True)))
    step(eng, 2)
    text = sa.summarise(eng.structure()[1], eng.live(), [])
    assert "LYRICS heard" in text and "we are the light" in text
    eng.submit(dict(cmd="settings", senses=dict(lyrics=False)))
    step(eng, 2)
    assert eng.live()["lyrics"]["lines"] == [] and "LYRICS" not in sa.summarise(eng.structure()[1], eng.live(), [])


def test_the_assistant_cannot_change_the_senses():
    from stage import assistant as sa
    assert sa.COMMANDS["settings"]["allow"] is False
