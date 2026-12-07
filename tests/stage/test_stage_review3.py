"""Reproducers for the round-3 independent review (research/neon_review_stage_round3_2026-12-06.md), the findings in
mapping, several outputs, OSC, the app loop, live sources, the fallback clip, settings, sound input and the recorder.
Each test failed before its fix. GL tests use a standalone context or HIDDEN, unfocused glfw windows."""
import json
import math
import os
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import app  # noqa: E402
from stage import osc  # noqa: E402
from stage import safety as sf  # noqa: E402
from stage import settings as ss  # noqa: E402
from stage.mapping import multiout as M  # noqa: E402
from stage.mapping import outputs as O  # noqa: E402
from stage.mapping import surfaces as S  # noqa: E402
from stage.render import flashlimit as fl  # noqa: E402

LAPTOP = ("Built-in", 1920, 1200, 0, 0)
TWIN_A = ("BenQ MW632ST", 1280, 800, 1920, 0)
TWIN_B = ("BenQ MW632ST", 1280, 800, 3200, 0)


# ================================================================== GL helpers (standalone context)

@pytest.fixture(scope="module")
def _ctx():
    moderngl = pytest.importorskip("moderngl")
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


@pytest.fixture
def ctx(_ctx):
    with _ctx:                                              # current again (a glfw test may have made another one current)
        yield _ctx


def _view(ctx, store, value_rgb, size=(160, 90)):
    """An OutputView over a program texture filled with one encoded colour (0..255)."""
    from stage.mapping.output_pass import OutputView
    tex = ctx.texture((64, 36), 4, bytes(list(value_rgb) + [255]) * (64 * 36))
    v = OutputView(ctx, store, tex, (64, 36), index=0)
    fbo = ctx.framebuffer([ctx.texture(size, 4)])
    return v, tex, fbo


def _read(fbo):
    w, h = fbo.size
    return np.frombuffer(fbo.read(components=3), np.uint8).reshape(h, w, 3)[::-1].astype(np.float64) / 255.0


def _store(size=(160, 90)):
    st = O.MappingStore(None, program_size=(64, 36))
    st.attach_output(None, size)
    return st


# ================================================================== B2: the edge-blend lift must not amplify flashing

def test_b2_lift_never_increases_a_luminance_step(ctx):
    """A dark strobe 0 <-> 80/255 (linear step 0.08, under the limiter's 0.10) through a black-level lift of 0.25 must not
    become a step of 0.10 or more on the wall (it was 0.149 with the lift in encoded values)."""
    st = _store()
    st.command(dict(cmd="surf", op="blend", edge="left", width=10, lift=0.25))
    outs = []
    for v in (0, 80):
        view, tex, fbo = _view(ctx, st, (v, v, v))
        view.draw(fbo, 160, 90, 1 / 60)
        outs.append(_read(fbo)[45, 80])
        view.release(); tex.release(); fbo.release()
    y_in = fl.luminance(np.array([[80 / 255.0] * 3]))[0] - fl.luminance(np.array([[0.0] * 3]))[0]
    y_out = fl.luminance(outs[1][None, :])[0] - fl.luminance(outs[0][None, :])[0]
    assert y_in < fl.DELTA_Y
    assert y_out <= y_in + 0.005, (y_in, y_out)
    assert abs(outs[0][0] - 0.25) < 1.5 / 255, "the black level itself is where it was (0.25 encoded)"


# ================================================================== H11: lift stays out of every blend band

def test_h11_lift_is_zero_inside_any_band_when_two_edges_have_lift(ctx):
    st = _store()
    for e in ("left", "right"):
        st.command(dict(cmd="surf", op="blend", edge=e, width=40, lift=0.2))
    view, tex, fbo = _view(ctx, st, (0, 0, 0))
    view.draw(fbo, 160, 90, 1 / 60)
    row = _read(fbo)[45, :, 0]
    view.release(); tex.release(); fbo.release()
    assert row[:39].max() <= 1 / 255 and row[-39:].max() <= 1 / 255, "no lift in either overlap band"
    assert abs(row[80] - 0.2) < 1.5 / 255, "the lift in the single-projector middle"


# ================================================================== H12: aids are premultiplied once

def test_h12_a_half_faded_white_frame_over_white_is_white(ctx):
    from stage.mapping.output_pass import OutputView
    st = _store()
    st.command(dict(cmd="surf", op="pattern", kind="white"))
    view, tex, fbo = _view(ctx, st, (255, 255, 255))
    for _ in range(30):                                    # the white frame fades in over 1 s: about half way
        view.draw(fbo, 160, 90, 1 / 60)
    lvl = view.aids.levels()["white"]
    out = _read(fbo)
    view.release(); tex.release(); fbo.release()
    assert 0.2 < lvl < 0.8
    assert out.min() >= 0.99, out.min()


# ================================================================== B4: freeze with several outputs uses this frame's dt

class _Win:
    def __init__(self, frames):
        self.left, self.renderer, self.size, self.help = frames, "NVIDIA", (64, 36), app.HelpState()

    def should_close(self):
        return self.left <= 0

    def framebuffer_size(self):
        self.left -= 1
        return (64, 36)

    def swap(self):
        pass

    def poll(self, wait=None):
        pass

    def service(self):
        pass


class _Eng:
    frozen = False

    def frame(self, dt):
        return dict(beat=0.0, master=1.0, layers=[], preview=[])


def test_b4_frozen_frames_hand_the_aid_fader_the_real_time_step():
    seen = []

    class MO:
        extra_outputs, program_frames = [1], 1

        class store:
            @staticmethod
            def attach_window(*a):
                pass

        def render(self, comp, plan, target, fw, fh, dt):
            pass

        def redraw(self, target, fw, fh, dt):
            seen.append(dt)

    p = app.GlfwPipeline.__new__(app.GlfwPipeline)

    class Ctx:
        screen = object()
    p.ctx, p.comp, p.mapping, p._hold, p._painter, p.recorder = Ctx(), None, MO(), None, None, None
    p.pin = p.service = lambda *a: None
    p.render_preview = lambda plan: None
    p.render({}, 64, 36, 0.25)                              # a hitch just before F
    eng = _Eng()
    eng.frozen = True
    args = app.parse_args(["--hidden", "--frames", "6"])
    app._loop(args, _Win(10), eng, p, app.Once(log=lambda m: None))
    assert seen and max(seen) < 0.1, seen


# ================================================================== H13: a free twin projector is not parked

class FakeGlfw:
    FLOATING = 1

    def __init__(self, monitors):
        self.monitors, self.calls, self.current = list(monitors), [], None

    def get_monitors(self):
        return list(self.monitors)

    def get_video_mode(self, m):
        class VM:
            class size:
                width, height = m[1], m[2]
        return VM

    def get_monitor_pos(self, m):
        return m[3], m[4]

    def get_monitor_name(self, m):
        return m[0].encode()

    def set_monitor_callback(self, cb):
        self.cb = cb

    def make_context_current(self, w):
        self.current = w

    def __getattr__(self, name):
        return lambda *a: self.calls.append((name,) + a)


def _manager(outputs, monitors):
    from test_stage_outputs_app import FakeMO, FakeOpener, FakeSettings, FakeMain
    from stage import extra_outputs as XO
    g = FakeGlfw(monitors)
    store = O.MappingStore(None)

    class Pipe:
        mapping = FakeMO(store)
    oc = M.OutputsControl(FakeSettings(dict(outputs=outputs)), store)
    hooks = []
    ex = XO.ExtraOutputs(g, FakeMain(), Pipe(), oc, opener=FakeOpener(), log=lambda m: None, on_monitors=hooks.append)
    return ex, g, oc, store, hooks


def test_h13_adding_a_second_twin_output_gets_the_free_projector():
    ex, g, oc, store, _ = _manager([dict(name="main"), dict(name="a", display="BenQ MW632ST", mode="fullscreen")],
                                   (LAPTOP, TWIN_A, TWIN_B))
    ex.tick()
    oc.command(dict(cmd="output_add", name="b", display="BenQ MW632ST", mode="fullscreen"))
    ex.tick()
    plan = ex.opener.opened[-1][2]
    assert plan["parked"] is False and plan["pos"] == (3200, 0), plan


# ================================================================== H14: removing an output takes its mapping with it

def test_h14_output_remove_shifts_the_mapping_with_the_config():
    st = O.MappingStore(None)
    oc = M.OutputsControl(None, st)

    class Sett:
        data = dict(outputs=[dict(name="main"), dict(name="A"), dict(name="B")])

        def get(self, k, d=None):
            return json.loads(json.dumps(self.data.get(k))) if self.data.get(k) is not None else d

        def update(self, **kw):
            self.data.update(kw)
    oc.settings = Sett()
    for k, n in ((1, "A"), (2, "B")):
        st.attach_window(k, (1280, 800), name=n)
        st.command(dict(cmd="surf", op="add", output=k, name=f"Surf{n}"))
    oc.command(dict(cmd="output_remove", index=1))
    assert [o["name"] for o in oc.config()] == ["main", "B"]
    assert st.output(1).name == "B" and [s["name"] for s in st.output(1).set.surfaces] == ["SurfB"]


# ================================================================== H15: hot-plug and the main window

def test_h15_the_main_window_does_not_move_onto_an_extra_windows_twin_projector(capsys):
    from test_stage_app import FakeGlfw as AppGlfw
    g = AppGlfw([LAPTOP, TWIN_A, TWIN_B])
    w = app.GlfwWindow(g, "win", None, "gpu", app.output_mode(app.parse_args(["--monitor", "1"])), TWIN_A[:3])
    w.taken = lambda: {TWIN_B}                              # the extra output's window sits on twin B
    g.monitors = [LAPTOP, TWIN_B]                           # twin A (the main window's) is unplugged
    g.cb(None, 0)
    w.service()
    assert ("set_window_pos", "win", 3200, 0) not in g.calls, "must not jump onto the extra window's projector"
    assert ("iconify_window", "win") in g.calls


def test_h15_an_output_change_in_the_same_frame_as_a_hot_plug_does_not_hide_it():
    outs = [dict(name="main"), dict(name="a", display="BenQ MW632ST", mode="fullscreen"),
            dict(name="b", display="BenQ MW632ST", mode="fullscreen")]
    ex, g, oc, store, hooks = _manager(outs, (LAPTOP, TWIN_A, TWIN_B))
    ex.tick()
    g.monitors = [LAPTOP, TWIN_A]                           # twin B unplugged ...
    hooks[0]()
    oc.command(dict(cmd="output_set", index=1, name="renamed"))   # ... and an output edited in the same frame
    ex.tick()
    ex.service()
    assert ex.windows[2].parking.parked, "output 3's window parks"


# ================================================================== H17: no depth maps for live sources

def test_h17_depth_ids_skip_live_sources():
    from stage.render import compositor as C
    plan = dict(layers=[dict(draws=[dict(clip_id="live:camera:0"), dict(clip_id="clip-a")],
                             selection=dict(kind="depth"), effects=[])], preview=[])
    ids = C.depth_ids(plan)
    assert not any(i.startswith("live:") for i in ids) and ids == {"clip-a" + C.DEPTH_SUFFIX}


# ================================================================== H18: live-source lifecycle

def test_h18_a_source_refused_for_the_cap_is_retried_once_there_is_room():
    from test_stage_sources import Clock, FakeClips, FakeSource
    from stage.sources.cache import MAX_SOURCES, SourceCache
    FakeSource.made = []
    clk = Clock()
    cache = SourceCache(FakeClips(), None, source_factory=lambda sid, c: FakeSource(sid, c, clk), clock=clk)
    for i in range(MAX_SOURCES):
        cache.want(f"live:spout:S{i}")
    cache.want("live:spout:extra")
    assert cache.status("live:spout:extra").state == "failed"
    clk.t += 60.0
    cache.service()                                         # the others idle out and close
    assert len(cache.sources()) == 0
    cache.want("live:spout:extra")
    assert "live:spout:extra" in cache.sources()


def test_h18_a_camera_that_never_opens_is_reported_failed_so_the_fallback_can_take_over():
    from stage.sources import registry
    from stage.sources.camera import CameraSource

    def opener(*a):
        raise RuntimeError("no camera")
    cam = CameraSource(registry.parse("live:camera:7"), None, opener=opener, backoff=(0.01,))
    try:
        t0 = time.monotonic()
        while cam._w_retries < 3 and time.monotonic() - t0 < 3:
            time.sleep(0.01)
        cam._service()
        assert cam.state == "failed" and "no camera" in (cam.error or "")
    finally:
        cam.release()


def test_h18_a_busy_camera_is_listed_once():
    from stage.sources import camera as cam_mod
    from stage.sources import listing
    cam_mod._probe_cache.update(t=0.0, value=None)

    class Cap:
        def get(self, k):
            return 640 if k == 3 else 480

        def release(self):
            pass
    listing.list_sources(busy_cameras=(), camera_opener=lambda i: Cap() if i == 0 else None, spout_factory=lambda: None,
                         camera_cache_s=30.0)
    rows = listing.list_sources(busy_cameras=(0,), camera_opener=lambda i: None, spout_factory=lambda: None, camera_cache_s=30.0)
    ids = [r["id"] for r in rows if r["kind"] == "camera"]
    assert ids.count("live:camera:0") == 1, ids
    cam_mod._probe_cache.update(t=0.0, value=None)


# ================================================================== H19: OSC host values and the coalescing table

@pytest.mark.parametrize("bad", [0, False, True, 2130706433])
def test_h19_non_text_hosts_are_refused(bad):
    with pytest.raises(ValueError):
        osc.merge_settings(osc.clean_settings(None), dict(cmd="osc_settings", in_host=bad))
    assert osc.clean_settings(dict(in_host=bad))["in_host"] == "127.0.0.1"


def test_h19_the_coalescing_table_is_capped():
    rx = osc.OscIn(lambda c: None)
    for i in range(5000):
        rx.handle(osc.encode_message(f"/stage/set/layer/{i}/opacity", [0.5]))
    assert len(rx._sets) <= osc.MAX_PENDING_SETS and rx.state()["limited"] > 0


# ================================================================== H20: nothing slow on the render thread (my files)

def test_h20_switching_osc_off_does_not_wait_for_a_busy_receiver_thread():
    gate = threading.Event()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    class Sett:
        data = {}

        def get(self, k, d=None):
            return self.data.get(k, d)

        def update(self, **kw):
            self.data.update(kw)
    b = osc.OscBridge(lambda c: gate.wait(3.0), lambda: {}, settings=Sett())
    try:
        b.command(dict(cmd="osc_settings", in_enabled=True, in_port=port))
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        tx.sendto(osc.encode_message("/stage/tap", []), ("127.0.0.1", port))
        tx.close()
        t0 = time.monotonic()
        while b.rx.state()["received"] < 1 and time.monotonic() - t0 < 2:
            time.sleep(0.01)
        time.sleep(0.05)                                     # the receiver thread is now stuck in submit
        t0 = time.monotonic()
        b.command(dict(cmd="osc_settings", in_enabled=False))
        assert time.monotonic() - t0 < 0.3
    finally:
        gate.set()
        b.close()


def test_h20_a_slow_disk_never_stalls_the_fallback_check():
    def slow_exists(p):
        time.sleep(1.0)
        return True

    class Cache:
        def status(self, c):
            return None

    probe = sf.ClipProbe(Cache(), lambda c: "X:/gone/clip.mov", exists=slow_exists, background=True)
    t0 = time.monotonic()
    probe.reason("clip-a")
    assert time.monotonic() - t0 < 0.2


def test_h20_forget_failed_from_another_thread_runs_on_the_render_thread():
    calls = []

    class Cache:
        def forget_failed(self):
            calls.append(threading.current_thread().name)

        def service(self):
            pass
    p = app.GlfwPipeline.__new__(app.GlfwPipeline)
    p.cache = Cache()
    t = threading.Thread(target=p.forget_failed, name="server")
    t.start()
    t.join()
    assert calls == [], "not on the server thread"
    p.service()
    assert calls == [threading.current_thread().name]


# ================================================================== M7: duplicating near the overscan edge

def test_m7_dup_near_the_overscan_edge_keeps_a_convex_quad():
    st = S.SurfaceSet((1280, 800))
    st.apply(S.validate_cmd(dict(cmd="surf", op="add")))
    pts = [[1900, 100], [1920, 100], [1920, 400], [1900, 400]]
    assert st.apply(S.validate_cmd(dict(cmd="surf", op="corners", id=1, pts=pts)))
    assert st.apply(S.validate_cmd(dict(cmd="surf", op="dup", id=1)))
    dup = st.surfaces[-1]
    assert S.is_convex(dup["corners"]), dup["corners"]


# ================================================================== M8: blend widths and spans

def test_m8_resize_keeps_blend_bands_within_half_the_output():
    o = O.Output(size=(1280, 800))
    o.blend["left"]["width"] = o.blend["right"]["width"] = 600.0
    o.resize((800, 600))
    assert o.blend["left"]["width"] <= 400 and o.blend["right"]["width"] <= 400


def test_m8_a_span_clears_a_stale_lift_on_the_outer_edges():
    st = O.MappingStore(None)
    st.command(dict(cmd="surf", op="blend", edge="left", lift=0.2, output=0))
    st.apply_span(M.span_layout([(1280, 800)] * 2, 100), [(1280, 800)] * 2)
    assert st.output(0).blend["left"]["lift"] == 0.0


# ================================================================== M9: mapping GL robustness

def test_m9_a_failing_overlay_never_takes_the_output_down(ctx):
    st = _store()
    st.command(dict(cmd="surf", op="add"))
    st.command(dict(cmd="surf", op="outline", on=True))
    view, tex, fbo = _view(ctx, st, (128, 128, 128))
    lines = []
    view.log = lines.append

    def boom(*a, **k):
        raise RuntimeError("no fonts")
    view.surf.render_overlay = boom
    try:
        for _ in range(30):
            mode = view.draw(fbo, 160, 90, 1 / 60)
        assert mode == "mapped" and any("no fonts" in l for l in lines) and len(lines) == 1
    finally:
        view.release(); tex.release(); fbo.release()


def test_m9_no_fence_means_the_program_is_finished_before_others_sample(ctx, monkeypatch):
    from stage.mapping import output_pass as OP
    calls = []
    monkeypatch.setattr(OP, "make_fence", lambda: None)
    monkeypatch.setattr(OP, "_finish", lambda c: calls.append(c))

    class Comp:
        def render(self, plan, target, dt=None):
            pass

    st = _store()
    st.attach_window(1, (160, 90))
    mo = OP.MappingOutput(ctx, st, program_size=(64, 36))
    mo.extra_outputs = [1]
    fbo = ctx.framebuffer([ctx.texture((160, 90), 4)])
    try:
        mo.render(Comp(), {}, fbo, 160, 90, 1 / 60)
        assert calls == [ctx]
    finally:
        mo.release(); fbo.release()


def test_m9_a_failed_target_allocation_keeps_the_old_target(ctx):
    st = _store()
    view, tex, fbo = _view(ctx, st, (0, 0, 0))
    try:
        old = view._mapped_target(32, 32)
        real = view.ctx

        class Broken:
            def texture(self, *a, **k):
                raise RuntimeError("out of memory")

            def __getattr__(self, n):
                return getattr(real, n)
        view.ctx = Broken()
        with pytest.raises(RuntimeError):
            view._mapped_target(64, 64)
        view.ctx = real
        assert view.mapped[0] == (32, 32) and view.mapped[1] is old[0]
        old[1].clear(1.0, 0.0, 0.0, 1.0)                    # still a live framebuffer
        assert old[0].read()[:1] == b"\xff"
    finally:
        view.release(); tex.release(); fbo.release()


# ================================================================== M10: concurrent mapping writes

def test_m10_two_threads_writing_the_mapping_file_never_fail(tmp_path):
    st = O.MappingStore(tmp_path / "mapping.json")
    fails = []

    def writer():
        for _ in range(60):
            if not st._write(st.file_text()):
                fails.append(1)
    ts = [threading.Thread(target=writer) for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert fails == []


# ================================================================== M11: freeze edge cases

def test_m11_a_failed_render_is_never_held_as_the_frozen_picture():
    held = []

    class Pipe:
        holding = False

        def pin(self, ids):
            pass

        def service(self):
            pass

        def present_held(self, fw, fh):
            return False

        def render(self, plan, fw, fh, dt):
            raise RuntimeError("driver hiccup")

        def hold(self, fw, fh):
            held.append(1)

        def render_preview(self, plan):
            pass
    eng = _Eng()
    eng.frozen = True
    app._loop(app.parse_args(["--hidden", "--frames", "3"]), _Win(5), eng, Pipe(), app.Once(log=lambda m: None))
    assert held == []


# ================================================================== M12: the fallback clip

class _St:
    def __init__(self, state, frames=10):
        self.state, self.frames, self.error = state, frames, "bad data"


def test_m12_a_failed_clip_that_is_retrying_keeps_the_fallback_instead_of_blinking_black():
    states = {"broken": _St("failed"), "fb": _St("ready")}

    class Cache:
        def status(self, c):
            return states.get(c)

        def get(self, c):
            return object() if states[c].state == "ready" else None

        def want(self, c, p):
            pass
    probe = sf.ClipProbe(Cache(), lambda c: f"C:/clips/{c}.mov", exists=lambda p: True)
    plan = dict(layers=[dict(draws=[dict(clip_id="broken", position=0.5)])])
    shown, _ = sf.substitute(plan, "fb", probe)
    assert shown["layers"][0]["draws"][0]["clip_id"] == "fb"
    states["broken"] = _St("loading")                        # the cache retries the broken file
    shown, issues = sf.substitute(plan, "fb", probe)
    assert shown["layers"][0]["draws"][0]["clip_id"] == "fb", "no black frames while it retries"
    states["broken"] = _St("ready")
    shown, _ = sf.substitute(plan, "fb", probe)
    assert shown["layers"][0]["draws"][0]["clip_id"] == "broken"


def test_m12_the_fallback_clip_is_pinned_before_it_is_needed():
    pinned = []

    class Eng(_Eng):
        fallback_clip = "fb"

    class Pipe:
        def pin(self, ids):
            pinned.append(set(ids))

        def service(self):
            pass

        def render(self, *a):
            pass

        def render_preview(self, plan):
            pass
    app._loop(app.parse_args(["--hidden", "--frames", "2"]), _Win(3), Eng(), Pipe(), app.Once(log=lambda m: None))
    assert pinned and all("fb" in s for s in pinned)


# ================================================================== M13: OSC protocol details

def test_m13_every_launch_unit_is_accepted():
    from stage.clock import LAUNCH_UNITS
    for u in LAUNCH_UNITS:
        assert osc.to_commands("/stage/go", [u]) == [dict(cmd="go", unit=u)]


def test_m13_unicode_digits_are_an_osc_error_not_a_crash():
    with pytest.raises(osc.OscError):
        osc.to_commands("/stage/launch/\u00b2/0/0", [])
    with pytest.raises(osc.OscError):
        osc.to_commands("/stage/cue/column/\u0663", [])


def test_m13_a_word_is_not_a_trigger():
    for addr in ("/stage/tap", "/stage/cancel", "/stage/resync", "/stage/cue/column/2"):
        with pytest.raises(osc.OscError):
            osc.to_commands(addr, ["off"])


def test_m13_a_bad_command_line_port_keeps_osc_out_working():
    class Sett:
        data = dict(osc=dict(out_enabled=True, out_port=9999))

        def get(self, k, d=None):
            return self.data.get(k, d)

        def update(self, **kw):
            self.data.update(kw)
    b = osc.OscBridge(lambda c: None, lambda: {}, settings=Sett(), in_port_override=70000)
    try:
        p = b.packet()
        assert p["out"]["sending"] is True and p["in"]["listening"] is False and p["in"]["error"]
    finally:
        b.close()


def test_m13_huge_beat_numbers_still_send_and_recovery_clears_the_error():
    data, last = osc.live_bundle(dict(clock=dict(beat=3e9, bpm=120.0)), (None, None))
    assert data is not None and osc.decode_packet(data)
    tx = osc.OscOut(lambda: dict(clock=dict(beat=1.0)), host="127.0.0.1", port=9)
    tx._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tx.error, tx.errors = "earlier failure", 1
    tx.tick()
    assert tx.error is None and tx.sent == 1
    tx._sock.close()


# ================================================================== M14: sound input shows a second loss

def test_m14_a_capture_that_stops_delivering_says_so():
    t = [100.0]
    from stage.audio_input import AudioInput, NO_BLOCK_S

    class Src:
        taps = []

        def start(self):
            pass

        def stop(self):
            pass
    ai = AudioInput(object(), choice=dict(name="loopback", kind="loopback"), devices=lambda: [],
                    make_source=lambda *a: Src(), now=lambda: t[0])
    ai._arrived(None, 0)
    assert ai.state()["ok"]
    t[0] += NO_BLOCK_S + 1
    st = ai.state()
    assert st["ok"] is False and st["error"], st


# ================================================================== M15: settings and window size

def test_m15_deeply_nested_settings_fall_back_to_defaults(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text("[" * 3000 + "]" * 3000)
    st = ss.Settings(p, log=lambda m: None)
    assert st.get("outputs") is None and st.error


def test_m15_output_1_size_beats_the_remembered_window_size():
    mem = dict(window=dict(x=10, y=10, w=900, h=500), output=dict(name="main", display=None, mode="windowed", size=[800, 600]))
    assert app.plan_window(app.parse_args([]), mem, [LAPTOP])["size"] == (800, 600)
    assert app.plan_window(app.parse_args(["--size", "640x360"]), mem, [LAPTOP])["size"] == (640, 360)


# ================================================================== M16: nothing visible, nothing rendered; a GLFW hiccup

def test_m16_no_gpu_work_when_every_window_is_minimised_or_parked():
    rendered = []

    class Extras:
        active = True

        def tick(self):
            pass

        def any_visible(self):
            return False

        def frame(self, dt):
            pass

        def service(self):
            pass

    class Pipe:
        extras = Extras()

        def pin(self, ids):
            pass

        def service(self):
            pass

        def render(self, *a):
            rendered.append(1)

        def render_preview(self, plan):
            pass

    class Win(_Win):
        def framebuffer_size(self):
            self.left -= 1
            return (0, 0)
    app._loop(app.parse_args(["--hidden", "--frames", "3"]), Win(5), _Eng(), Pipe(), app.Once(log=lambda m: None))
    assert rendered == []


def test_m16_a_window_place_lookup_that_raises_does_not_stop_the_loop():
    class Remember:
        def tick(self):
            raise RuntimeError("glfw error 65544")

    class Pipe:
        def pin(self, ids):
            pass

        def service(self):
            pass

        def render(self, *a):
            pass

        def render_preview(self, plan):
            pass
    app._loop(app.parse_args(["--hidden", "--frames", "3"]), _Win(5), _Eng(), Pipe(), app.Once(log=lambda m: None),
              remember=Remember())


# ================================================================== M18: the encoder probe

def test_m18_the_probe_result_is_a_copy_and_a_custom_order_does_not_poison_the_cache(tmp_path, monkeypatch):
    from stage import recorder as rec
    monkeypatch.setattr(rec, "_probe_cache", {})
    ff = tmp_path / "ffmpeg.exe"
    ff.write_bytes(b"MZ" + b"0" * 100)
    ok = {"h264_nvenc", "libx264", "h264_mf"}

    class P:
        def __init__(self, cmd, **kw):
            self.enc = cmd[cmd.index("-c:v") + 1]

        def wait(self, timeout=None):
            return 0 if self.enc in ok else 1

    a = rec.probe_encoders(str(ff), P, cache_dir=tmp_path)
    a.clear()
    assert rec.probe_encoders(str(ff), P, cache_dir=tmp_path), "the cache was not emptied through the returned list"
    monkeypatch.setattr(rec, "_probe_cache", {})
    (tmp_path / rec.CACHE_FILE).unlink()
    assert rec.probe_encoders(str(ff), P, order=("libx264",), cache_dir=tmp_path) == ["libx264"]
    monkeypatch.setattr(rec, "_probe_cache", {})
    assert "h264_nvenc" in rec.probe_encoders(str(ff), P, cache_dir=tmp_path)


def test_m18_a_killed_probe_is_reaped():
    from stage import recorder as rec
    seen = []

    class P:
        def __init__(self, cmd, **kw):
            self.waits = 0

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                import subprocess
                raise subprocess.TimeoutExpired("ffmpeg", timeout)
            seen.append("reaped")
            return -9

        def kill(self):
            seen.append("killed")
    assert rec._probe_one("ffmpeg", "libx264", P) is False
    assert seen == ["killed", "reaped"]


# ================================================================== M19 (spout part): no unpack buffer during a receive

def test_m19_spout_receives_with_no_pixel_unpack_buffer_bound(ctx):
    from OpenGL import GL as gl
    from stage.sources import registry
    from stage.sources.spout import SpoutSource
    from test_stage_sources_gl import FakeReceiver
    seen = []

    class R(FakeReceiver):
        def receiveTexture(self, tid, target, invert, fbo):
            seen.append(int(gl.glGetIntegerv(gl.GL_PIXEL_UNPACK_BUFFER_BINDING)))
            return super().receiveTexture(tid, target, invert, fbo)
    pic = np.zeros((8, 8, 4), np.uint8)
    src = SpoutSource(registry.parse("live:spout:S"), ctx, receiver_factory=lambda: R(ctx, {"S": pic}))
    from stage.sources.glutil import drain_errors
    drain_errors()                                          # an earlier test's deliberately broken target leaves an error
    name = int(gl.glGenBuffers(1))                          # made in whatever context is current, as the source sees it
    try:
        gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, name)
        gl.glBufferData(gl.GL_PIXEL_UNPACK_BUFFER, 1024, None, gl.GL_STREAM_DRAW)
        src.service()
        src.service()
        assert seen and all(b == 0 for b in seen), seen
        assert int(gl.glGetIntegerv(gl.GL_PIXEL_UNPACK_BUFFER_BINDING)) == name, "and it is put back afterwards"
    finally:
        gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, 0)
        gl.glDeleteBuffers(1, [name])
        src.release()


# (last in the file: it makes a glfw context current, which the standalone-context tests above must not inherit)
def test_m11_resizing_a_frozen_window_scales_the_held_picture_instead_of_showing_a_live_frame():
    glfw = pytest.importorskip("glfw")
    moderngl = pytest.importorskip("moderngl")
    if not glfw.init():
        pytest.skip("no window system")
    glfw.default_window_hints()
    for h, v in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE),
                 (glfw.OPENGL_FORWARD_COMPAT, True), (glfw.VISIBLE, False), (glfw.FOCUSED, False)):
        glfw.window_hint(h, v)
    win = glfw.create_window(320, 200, "m11", None, None)
    if not win:
        pytest.skip("no hidden window")
    try:
        glfw.make_context_current(win)
        c = moderngl.create_context()
        p = app.GlfwPipeline.__new__(app.GlfwPipeline)
        p.ctx, p._hold, p._painter = c, None, None
        c.screen.use()
        c.viewport = (0, 0, 320, 200)
        c.clear(1.0, 0.0, 0.0)
        p.hold(320, 200)
        glfw.set_window_size(win, 400, 250)
        fw, fh = glfw.get_framebuffer_size(win)
        c.screen.clear(0.0, 1.0, 0.0)
        assert p.present_held(fw, fh) is True
        px = tuple(c.screen.read(viewport=(fw // 2, fh // 2, 1, 1), components=3))
        assert px[0] > 240 and px[1] < 20, px
        p.release_hold()
    finally:
        glfw.make_context_current(None)
        glfw.destroy_window(win)


def test_h20_switching_to_an_unknown_input_never_waits_long_for_the_sound_system():
    from stage.audio_input import AudioInput
    calls = [0]

    def slow_devices():
        calls[0] += 1
        if calls[0] > 1:
            time.sleep(2.0)                                 # the second (fresh) list hangs in the sound system
        return [dict(name="Speakers", kind="loopback", default=True)]
    clock = [100.0]
    ai = AudioInput(object(), devices=slow_devices, make_source=lambda *a: None, now=lambda: clock[0])
    ai.devices()                                            # the warm list
    clock[0] += 10.0                                        # ... now older than its reuse time
    t0 = time.monotonic()
    with pytest.raises(ValueError):
        ai.resolve("USB Mic")
    assert time.monotonic() - t0 < 0.5
