"""stage.sources without a GL context: ids, SourceCache routing and lifetime (fake sources), the camera worker
(fake capture), listing. The GL and real Spout checks are in test_stage_sources_gl.py."""
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage.model import clean_clip  # noqa: E402
from stage.sources import registry  # noqa: E402
from stage.sources.base import LiveSource, SourceStatus  # noqa: E402
from stage.sources.cache import FORMAT_ID, SAMPLE_GLSL, SourceCache  # noqa: E402
from stage.sources.camera import CameraSource, list_cameras  # noqa: E402
from stage.sources.listing import list_spout  # noqa: E402


# ------------------------------------------------------------------------------------------------------ ids
def test_parse_valid_ids():
    s = registry.parse("live:spout:PsyProjector")
    assert (s.kind, s.name, s.id) == ("spout", "PsyProjector", "live:spout:PsyProjector")
    assert registry.parse("live:spout:My Sender (2)").name == "My Sender (2)"
    assert registry.parse("live:spout:a:b:c").name == "a:b:c"             # the name may hold colons
    assert registry.parse("live:camera:0").name == "0"
    assert registry.camera_index(registry.parse("live:camera:3")) == 3
    named = registry.parse("live:camera:Logitech BRIO")
    assert registry.camera_index(named) is None and named.name == "Logitech BRIO"
    assert registry.parse("live:spout:Projektör 投影").name == "Projektör 投影"


@pytest.mark.parametrize("bad", [
    None, 5, b"live:spout:x", ["live:spout:x"], "", "live:", "live:spout", "live:spout:", "live:Spout:x",
    "LIVE:spout:x", "live:ndi:x", "spout:x", "live:camera:", "live:camera:01", "live:camera:-1", "live:camera:+1",
    "live:camera:64", "live:camera:1.5", "live:camera:١", "live:spout: x", "live:spout:x ", "live:spout:a\nb",
    "live:spout:a\x00b", "live:spout:a\tb", "live:spout:a\x7fb", "live:spout:a​b", "live:spout:a‮b",
    "live:spout:a b", "live:spout:\ud800", "live:spout:" + "x" * 60, "live:camera:" + "x" * 60,
    "live:spout:../../etc/passwd\x00",
])
def test_parse_rejects_hostile_ids(bad):
    with pytest.raises(registry.SourceIdError):
        registry.parse(bad)
    assert registry.validate(bad) is False


def test_id_length_limit_matches_the_model():
    ok = "live:spout:" + "x" * (registry.MAX_ID - len("live:spout:"))
    assert registry.validate(ok) and len(ok) == 64
    assert not registry.validate(ok + "x")
    clean_clip(registry.clip_dict(ok))                                     # the model accepts the longest id


def test_is_live_id_is_prefix_only():
    assert registry.is_live_id("live:garbage") and registry.is_live_id("live:")
    assert not registry.is_live_id("abc123") and not registry.is_live_id(None) and not registry.is_live_id(3)


def test_clip_dict_is_what_slot_set_takes():
    d = registry.clip_dict("live:spout:PsyProjector")
    assert d == dict(id="live:spout:PsyProjector", name="Live: PsyProjector", beats=4, frames=1, fps=30)
    clip = clean_clip(d)
    assert clip["id"] == d["id"] and clip["name"] == "Live: PsyProjector" and clip["frames"] == 1
    assert registry.clip_dict("live:camera:2")["name"] == "Live: camera 2"
    assert registry.clip_dict("live:camera:BRIO")["name"] == "Live: BRIO"
    with pytest.raises(ValueError):
        registry.clip_dict("live:nope")


def test_model_slot_set_takes_a_live_clip():
    from stage.model import Composition
    comp = Composition.new()
    comp.apply(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=registry.clip_dict("live:spout:PsyProjector")))
    assert comp.decks[0].slots[(0, 0)].clip_id == "live:spout:PsyProjector"


def test_make_id_validates():
    assert registry.make_id("camera", 1) == "live:camera:1"
    with pytest.raises(registry.SourceIdError):
        registry.make_id("spout", "bad\nname")


# ------------------------------------------------------------------------------------------ SourceCache with fakes
class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class FakeClips:
    SAMPLE_GLSL, FORMAT_ID = "x", {}

    def __init__(self):
        self.calls, self.budget_bytes = [], 123

    def want(self, i, p):
        self.calls.append(("want", i, p))

    def get(self, i):
        self.calls.append(("get", i))
        return "clip-handle"

    def pin(self, ids):
        self.calls.append(("pin", sorted(ids)))

    def status(self, i):
        return "clip-status"

    def stats(self):
        return dict(clips=2, bytes=10, budget=99)

    def service(self):
        self.calls.append(("service",))

    def forget_failed(self):
        self.calls.append(("forget_failed",))

    def release(self):
        self.calls.append(("release",))

    def drop(self, i):
        self.calls.append(("drop", i))


class FakeSource(LiveSource):
    made = []

    def __init__(self, sid, ctx, clock):
        super().__init__(sid, ctx, clock)
        self.serviced = self.released = self.retried = 0
        FakeSource.made.append(self)

    def service(self):
        self.serviced += 1
        if self.serviced >= 2:
            self.frames_ready, self.state = 1, "ready"

    def retry_now(self):
        self.retried += 1

    def release(self):
        self.released += 1
        super().release()


@pytest.fixture
def sc():
    FakeSource.made = []
    clk = Clock()
    clips = FakeClips()
    cache = SourceCache(clips, None, source_factory=lambda sid, ctx: FakeSource(sid, ctx, clk), clock=clk)
    return cache, clips, clk


def test_non_live_ids_are_delegated_unchanged(sc):
    cache, clips, _ = sc
    cache.want("abc", "/p.mov")
    assert cache.get("abc") == "clip-handle" and cache.status("abc") == "clip-status"
    cache.pin(["abc", "def"])
    cache.service()
    cache.forget_failed()
    cache.drop("abc")
    assert ("want", "abc", "/p.mov") in clips.calls and ("pin", ["abc", "def"]) in clips.calls
    assert ("service",) in clips.calls and ("drop", "abc") in clips.calls
    assert not FakeSource.made
    assert cache.budget_bytes == 123                                       # other attributes fall through


def test_live_ids_go_to_a_source_and_not_to_the_clip_cache(sc):
    cache, clips, _ = sc
    cache.want("live:spout:A", "ignored")
    assert [c for c in clips.calls if c[0] == "want"] == []
    assert cache.get("live:spout:A") is None                               # no frame yet: draw is skipped
    assert cache.status("live:spout:A").state == "loading"
    cache.service()
    assert cache.get("live:spout:A") is None
    cache.service()
    h = cache.get("live:spout:A")
    assert h is not None and h.frames_ready == 1 and h.frames == 1 and h.format == "live"
    assert h.format_id == FORMAT_ID["live"] == 3 and cache.status("live:spout:A").state == "ready"
    assert len(FakeSource.made) == 1                                       # one source per id


def test_get_and_pin_create_the_source_even_if_resolve_path_returned_nothing(sc):
    cache, clips, _ = sc
    cache.get("live:camera:0")
    cache.pin(["live:spout:B", "clipx"])
    assert set(cache.sources()) == {"live:camera:0", "live:spout:B"}
    assert ("pin", ["clipx"]) in clips.calls                               # only clip ids reach the clip cache


def test_unused_source_is_released_after_ten_seconds_and_use_keeps_it(sc):
    cache, _, clk = sc
    cache.want("live:spout:A")
    cache.want("live:spout:B")
    src_a, src_b = FakeSource.made
    clk.t += 9.0
    cache.get("live:spout:A")                                              # the compositor drew A
    cache.service()
    assert src_a.released == src_b.released == 0
    clk.t += 2.0                                                           # B idle 11 s, A idle 2 s
    cache.service()
    assert src_b.released == 1 and src_a.released == 0
    assert set(cache.sources()) == {"live:spout:A"}
    assert cache.status("live:spout:B") is None
    clk.t += 20
    cache.pin(["live:spout:A"])                                            # pinned counts as wanted
    cache.service()
    assert src_a.released == 0


def test_invalid_live_ids_report_a_failed_status_and_never_open_anything(sc):
    cache, _, _ = sc
    for bad in ("live:nope", "live:spout:", "live:camera:99", "live:spout:a\nb"):
        cache.want(bad, "p")
        assert cache.get(bad) is None
        st = cache.status(bad)
        assert st.state == "failed" and st.error
    assert not FakeSource.made
    cache.forget_failed()
    assert cache.status("live:nope") is None


def test_source_count_is_bounded(sc):
    cache, _, _ = sc
    for i in range(20):
        cache.want(f"live:spout:s{i}")
    assert len(cache.sources()) == 8
    assert cache.status("live:spout:s19").state == "failed"


def test_factory_exception_becomes_a_failed_status():
    def boom(sid, ctx):
        raise RuntimeError("no device")
    cache = SourceCache(FakeClips(), None, source_factory=boom)
    cache.want("live:camera:0")
    assert cache.status("live:camera:0").state == "failed" and "no device" in cache.status("live:camera:0").error


def test_pin_status_stats_forget_failed_release_work_across_both(sc):
    cache, clips, _ = sc
    cache.want("live:spout:A")
    cache.service(); cache.service()
    st = cache.stats()
    assert st["clips"] == 2 and st["live"] == 1 and st["live_sources"][0]["id"] == "live:spout:A"
    cache.forget_failed()
    assert FakeSource.made[0].retried == 1 and ("forget_failed",) in clips.calls
    cache.drop("live:spout:A")
    assert FakeSource.made[0].released == 1 and not cache.sources()
    cache.want("live:spout:C")
    c = FakeSource.made[-1]
    cache.release()
    assert c.released == 1 and ("release",) in clips.calls and not cache.sources()


def test_a_failing_source_does_not_stop_the_others(sc):
    cache, _, _ = sc
    cache.want("live:spout:A"); cache.want("live:spout:B")
    a, b = FakeSource.made
    a.service = lambda: (_ for _ in ()).throw(RuntimeError("driver"))
    cache.service()
    assert b.serviced == 1


def test_glsl_and_format_table_are_what_the_compositor_expects():
    assert "stage_sample(sampler2DArray tex, vec2 uv, float frame, int format)" in SAMPLE_GLSL
    assert SourceCache.SAMPLE_GLSL is SAMPLE_GLSL and SourceCache.FORMAT_ID is FORMAT_ID
    assert FORMAT_ID["hap"] == 0 and FORMAT_ID["hap_q"] == 2 and FORMAT_ID["live"] == 3
    assert SAMPLE_GLSL.count("vec4 stage_sample(") == 1                    # the clip one is renamed, not duplicated


# ------------------------------------------------------------------------------------------------------ camera
class FakeCapture:
    def __init__(self, frames=None, size=(64, 48), fail_after=None, block=None):
        self.size, self.n, self.fail_after, self.block = size, 0, fail_after, block
        self.released = False
        self.times = []

    def read(self):
        if self.block is not None:
            self.block.wait()
        self.n += 1
        self.times.append(time.monotonic())
        if self.fail_after is not None and self.n > self.fail_after:
            return False, None
        w, h = self.size
        img = np.full((h, w, 3), self.n % 250, np.uint8)
        return True, img

    def release(self):
        self.released = True


def _wait(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def _cam(opener, **kw):
    return CameraSource(registry.parse("live:camera:0"), None, opener=opener, **kw)


def test_camera_frames_are_paced_at_the_requested_rate_even_if_the_device_returns_instantly():
    cap = FakeCapture()
    cam = _cam(lambda ident, size, fps: cap, fps=50)
    try:
        assert _wait(lambda: cap.n >= 2)
        t0, n0 = time.monotonic(), cap.n
        time.sleep(0.6)
        rate = (cap.n - n0) / (time.monotonic() - t0)
        assert 35 < rate < 65, rate                                        # about 50 per second, not a spin
    finally:
        cam.release()


def test_camera_hands_over_only_the_newest_frame_and_counts_drops():
    cap = FakeCapture()
    cam = _cam(lambda *a: cap, fps=100)
    try:
        assert _wait(lambda: cam.frames_captured >= 5)
        f = cam.take_frame()
        assert f is not None and f.shape == (48, 64, 4) and f.dtype == np.uint8
        assert cam.frames_dropped >= 2                                     # nobody was reading: older ones replaced
        newest = cam.frames_captured
        assert _wait(lambda: cam.frames_captured > newest)
        g = cam.take_frame()
        assert int(g[0, 0, 0]) != int(f[0, 0, 0])
    finally:
        cam.release()


def test_camera_frame_buffer_is_not_overwritten_while_the_render_thread_holds_it():
    cap = FakeCapture()
    cam = _cam(lambda *a: cap, fps=200)
    try:
        assert _wait(lambda: cam.frames_captured >= 1)
        f = cam.take_frame()
        while f is None:
            f = cam.take_frame()
        first = int(f[0, 0, 0])
        snapshot = f.copy()
        time.sleep(0.15)                                                   # ~30 more frames written by the worker
        assert (f == snapshot).all() and int(f[0, 0, 0]) == first
    finally:
        cam.release()


def test_camera_reader_never_waits_for_a_blocked_device():
    gate = threading.Event()
    cap = FakeCapture(block=gate)
    cam = _cam(lambda *a: cap)
    try:
        time.sleep(0.1)                                                    # worker is stuck inside read()
        t0 = time.perf_counter()
        for _ in range(1000):
            cam.take_frame()
            cam.status()
        assert time.perf_counter() - t0 < 0.2
        t0 = time.perf_counter()
        cam.release()                                                      # does not join the stuck worker
        assert time.perf_counter() - t0 < 0.5
    finally:
        gate.set()


def test_camera_open_that_blocks_does_not_block_the_caller():
    gate = threading.Event()

    def slow_open(*a):
        gate.wait()
        return FakeCapture()
    t0 = time.perf_counter()
    cam = _cam(slow_open)
    try:
        assert time.perf_counter() - t0 < 0.2
        assert cam.status().state == "loading"
    finally:
        gate.set()
        cam.release()


def test_camera_reconnects_with_backoff_when_it_disappears_and_when_it_cannot_open():
    opens = []

    def opener(ident, size, fps):
        opens.append(time.monotonic())
        if len(opens) == 1:
            return FakeCapture(fail_after=3)                               # delivers 3 frames then dies
        if len(opens) in (2, 3):
            raise RuntimeError("device busy")
        return FakeCapture()
    cam = _cam(opener, fps=100, backoff=(0.05, 0.1, 0.2), stall_s=0.1)
    try:
        assert _wait(lambda: len(opens) >= 4 and cam.frames_captured > 3, 5.0)
        gaps = [b - a for a, b in zip(opens, opens[1:])]
        assert gaps[1] >= 0.08 and gaps[2] >= 0.16 and gaps[2] > gaps[1], gaps                   # backoff grows between failed opens
        assert cam._w_retries >= 3
        assert _wait(lambda: cam._w_state == "ready")
    finally:
        cam.release()


def test_camera_status_reports_the_reason_while_reconnecting_and_retry_now_skips_the_wait():
    calls = []

    def opener(*a):
        calls.append(time.monotonic())
        if len(calls) == 1:
            return FakeCapture(fail_after=1)
        raise RuntimeError("unplugged")
    cam = _cam(opener, fps=100, backoff=(5.0,), stall_s=0.05)
    try:
        assert _wait(lambda: cam._w_error is not None)
        assert "unplugged" in cam._w_error or "stopped" in cam._w_error
        n = len(calls)
        time.sleep(0.2)
        assert len(calls) == n                                             # a 5 s backoff is being waited out
        cam.retry_now()
        assert _wait(lambda: len(calls) > n)
    finally:
        cam.release()


def test_camera_failure_to_open_never_raises_into_the_caller_and_release_stops_the_thread():
    cam = _cam(lambda *a: (_ for _ in ()).throw(OSError("denied")), backoff=(0.01,))
    assert _wait(lambda: cam._w_retries >= 2)
    cam.release()
    assert _wait(lambda: not cam._thread.is_alive())


def test_camera_releases_the_device_on_release():
    cap = FakeCapture()
    cam = _cam(lambda *a: cap)
    assert _wait(lambda: cam.frames_captured >= 1)
    cam.release()
    assert _wait(lambda: cap.released)


def test_camera_odd_frames_are_normalised_or_rejected():
    class Odd(FakeCapture):
        def read(self):
            self.n += 1
            return True, [np.zeros((10, 12), np.uint8), np.zeros((10, 12, 4), np.uint8), np.zeros((10, 12), np.float32)][self.n % 3]
    cam = _cam(lambda *a: Odd(), fps=200, stall_s=5)
    try:
        assert _wait(lambda: cam.frames_captured >= 4)
        f = cam.take_frame()
        assert f.shape == (10, 12, 4) and f.dtype == np.uint8
    finally:
        cam.release()


def test_camera_size_change_gives_new_buffers():
    class Grow(FakeCapture):
        def read(self):
            self.n += 1
            return True, np.zeros((48, 64, 3) if self.n < 5 else (72, 96, 3), np.uint8)
    cam = _cam(lambda *a: Grow(), fps=200)
    try:
        assert _wait(lambda: cam.frames_captured >= 8)
        f = None
        for _ in range(100):
            f = cam.take_frame() if f is None or f.shape[0] != 72 else f
            time.sleep(0.005)
        assert f.shape == (72, 96, 4)
    finally:
        cam.release()


def test_camera_by_name_passes_the_name_and_by_index_passes_an_int():
    seen = []
    cam = CameraSource(registry.parse("live:camera:Logitech BRIO"), None, opener=lambda i, s, f: seen.append(i) or FakeCapture())
    cam2 = CameraSource(registry.parse("live:camera:2"), None, opener=lambda i, s, f: seen.append(i) or FakeCapture())
    assert _wait(lambda: len(seen) >= 2)
    cam.release(); cam2.release()
    assert set(seen) == {"Logitech BRIO", 2}


# ------------------------------------------------------------------------------------------------------ listing
def test_list_cameras_with_fake_devices_releases_every_one_and_survives_a_hung_probe():
    opened, hang = [], threading.Event()

    class Cap:
        def __init__(self, i):
            self.i = i

        def get(self, prop):
            return 1280 if prop == 3 else 720

        def release(self):
            opened.append(("released", self.i))

    def opener(i):
        if i == 4:
            hang.wait()
        return Cap(i) if i in (0, 2, 4) else None
    t0 = time.perf_counter()
    try:
        out = list_cameras(opener=opener, timeout=0.5)
        assert time.perf_counter() - t0 < 1.5
        assert [c["index"] for c in out] == [0, 2] and all(c["ok"] for c in out)
        assert {("released", 0), ("released", 2)} <= set(opened)
    finally:
        hang.set()
    again = list_cameras(opener=lambda i: Cap(i) if i in (0, 2) else None, timeout=0.5, skip=(0,))
    assert [c["index"] for c in again] == [2]                              # a busy camera is not opened again


def test_list_spout_with_a_fake_receiver():
    class Info:
        def __init__(self, w, h):
            self.width, self.height = w, h

    class Rcv:
        def getSenderList(self):
            return ["PsyProjector", "x" * 80, "ok two", "bad\nname"]

        def getSenderInfo(self, n):
            return Info(1280, 800) if n == "PsyProjector" else Info(0, 0) if n == "ok two" else Info(64, 64)
    out = {d["name"]: d for d in list_spout(Rcv)}
    assert out["PsyProjector"] == dict(name="PsyProjector", kind="spout", size=[1280, 800], id="live:spout:PsyProjector", ok=True)
    assert out["ok two"]["ok"] is False                                    # zero size: nothing to show yet
    assert out["x" * 80]["ok"] is False and out["x" * 80]["id"] is None and "error" in out["x" * 80]
    assert out["bad\nname"]["ok"] is False


def test_list_spout_without_spoutgl_is_an_empty_list():
    def broken():
        raise ImportError("no SpoutGL")
    assert list_spout(broken) == []
