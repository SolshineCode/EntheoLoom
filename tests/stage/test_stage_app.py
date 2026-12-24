"""stage.app: the pure helpers, and a hidden-window smoke run of the whole program."""
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import json  # noqa: E402

from stage import app  # noqa: E402


def test_clip_ids_collects_live_and_preview_clips_and_ignores_junk():
    plan = dict(layers=[dict(draws=[dict(clip_id="a"), dict(clip_id="b")]), dict(draws=[]), dict()],
                preview=[dict(draws=[dict(clip_id="c"), dict(clip_id=7), dict()])])
    assert app.clip_ids(plan) == {"a", "b", "c"}
    assert app.clip_ids({}) == set() and app.clip_ids(dict(layers=None, preview=None)) == set()


def test_clip_ids_pins_depth_maps_of_depth_selections_and_skips_generators():
    dsel = dict(kind="depth", values={})
    plan = dict(layers=[dict(draws=[dict(clip_id="a", effects=[dict(type="invert", selection=dsel)]), dict(clip_id="gen:noise")]),
                        dict(selection=dsel, draws=[dict(clip_id="b")])], preview=[])
    assert app.clip_ids(plan) == {"a", "a#depth", "b", "b#depth"}


def test_size_parsing():
    assert app._size("1280x720") == (1280, 720) and app._size("1920X1080") == (1920, 1080)
    for bad in ("big", "10x10", "1280", "1280x720x2", "99999x99999"):
        with pytest.raises(SystemExit):
            app._size(bad)


def test_args_defaults():
    a = app.parse_args([])
    assert a.port == 8770 and a.host == "127.0.0.1" and a.monitor is None and a.frames == 0


def test_once_logs_the_first_failure_and_then_keeps_count():
    out = []
    warn = app.Once(log=out.append)
    for _ in range(5):
        warn("draw", ValueError("x"))
    warn("engine", KeyError("y"))
    assert len(out) == 2 and "draw" in out[0] and "engine" in out[1]


def test_a_missing_library_is_a_clear_exit(tmp_path):
    with pytest.raises(SystemExit) as e:
        app.main(["--library", str(tmp_path / "nope"), "--hidden", "--frames", "1"])
    assert "library" in str(e.value)


def test_a_hidden_run_of_a_few_frames_exits_cleanly_with_an_empty_library(tmp_path):
    """Opens a hidden window on an empty temporary library, draws 40 frames and exits cleanly."""
    pytest.importorskip("glfw")
    pytest.importorskip("stage.render")
    lib = tmp_path / "library"
    (lib / "clips").mkdir(parents=True)
    r = subprocess.run([sys.executable, "-m", "stage", "--hidden", "--frames", "40", "--no-audio", "--no-browser",
                        "--port", "0", "--library", str(lib), "--state", str(tmp_path / "state")],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "control panel: http://" in r.stdout
    assert "Traceback" not in r.stdout + r.stderr
    quiet = ("[stage] graphics:", "[stage] control panel:", "[stage] note:", "[stage] lean mode:")
    assert [l for l in r.stdout.splitlines() if "[stage]" in l and not l.startswith(quiet)] == []      # no warning of any kind


def _make_hap_library(root):
    """A library of two tiny real Hap clips (64x32) with their sidecars. Returns {slug: clip id}."""
    from loopkit import library as lk_lib
    from loopkit import sidecar as lk_sc
    from loopkit.encode import LoopWriter, find_ffmpeg
    import numpy as np
    ff = find_ffmpeg()
    if not ff.hap:
        pytest.skip("no ffmpeg with a hap encoder")
    w, h, nf, fps = 64, 32, 24, 24
    ids = {}
    for slug, shift in (("red-loop", 0), ("blue-loop", 2)):
        p = lk_lib.clip_paths(root, slug)
        p.dir.mkdir(parents=True, exist_ok=True)
        with LoopWriter(ff.path, p.video, (w, h), fps, "hap", nf) as wr:
            for i in range(nf):
                f = np.zeros((h, w, 3), np.uint8)
                f[..., shift] = 120 + (i * 5) % 100
                f[..., 1] = (np.arange(w)[None, :] * 3 + i * 4) % 200
                wr.write(f)
        data = lk_sc.new_sidecar(video=p.video_name, width=w, height=h, fps={"num": fps, "den": 1}, frames=nf, beats=2.0,
                                 codec="hap", tags=["test"], provenance={"program": "loopkit.ingest", "source_name": None})
        lk_sc.save(p.sidecar, data)
        ids[slug] = data["id"]
    return ids


def test_the_whole_program_plays_two_clips_hidden_through_the_http_api(tmp_path):
    """Starts the real program hidden against a small library built here, fills two slots through the HTTP API,
    cues and goes (--lean off: on software graphics Lean Mode would switch the monitor, the recorder and Spout off),
    and checks the live packet, the monitor picture and the output for warnings. Ends it with
    Ctrl+Break and checks it leaves promptly and cleanly."""
    pytest.importorskip("glfw")
    pytest.importorskip("stage.render")
    pytest.importorskip("PIL")
    import http.client
    import io
    import json
    import os
    import re
    import signal
    from PIL import Image
    lib = tmp_path / "library"
    ids = _make_hap_library(lib)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc = subprocess.Popen([sys.executable, "-u", "-m", "stage", "--hidden", "--lean", "off", "--frames", "2400", "--no-audio", "--no-browser",
                             "--port", "0", "--library", str(lib), "--state", str(tmp_path / "state")],
                            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, creationflags=flags)
    lines = []
    reader = threading.Thread(target=lambda: [lines.append(l.rstrip("\n")) for l in proc.stdout], daemon=True)
    reader.start()

    def wait_for(fn, what, timeout=30.0):
        end = time.time() + timeout
        last = None
        while time.time() < end:
            if proc.poll() is not None:
                pytest.fail(f"the program exited early ({proc.returncode}) while waiting for {what}:\n" + "\n".join(lines[-20:]))
            try:
                last = fn()
            except (OSError, ValueError):
                last = None
            if last:
                return last
            time.sleep(0.1)
        pytest.fail(f"timed out waiting for {what}; last {last!r}\n" + "\n".join(lines[-20:]))

    try:
        url = wait_for(lambda: next((re.search(r"http://\S+", l).group(0) for l in lines if "control panel:" in l), None), "the panel url", 60)
        m = re.match(r"http://127\.0\.0\.1:(\d+)/\?k=(\S+)", url)
        port, token = int(m.group(1)), m.group(2)

        def call(method, path, body=None):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            c.request(method, path, body=None if body is None else json.dumps(body), headers={"X-Token": token})
            r = c.getresponse()
            data = r.read()
            c.close()
            return r.status, data

        def jget(path):
            st, data = call("GET", path)
            assert st == 200, (path, st, data[:200])
            return json.loads(data)

        wait_for(lambda: jget("/api/library")["total"] == 2, "the library scan")
        cmds = [dict(cmd="slot_from_library", deck=0, layer=0, column=0, clip_id=ids["red-loop"]),
                dict(cmd="slot_from_library", deck=0, layer=1, column=0, clip_id=ids["blue-loop"])]
        assert call("POST", "/api/cmd", cmds)[0] == 200
        wait_for(lambda: len(jget("/api/structure")["comp"]["decks"][0]["slots"]) == 2, "two filled slots")
        assert call("POST", "/api/cmd", [dict(cmd="cue_column", deck=0, column=0), dict(cmd="go", unit="now")])[0] == 200
        live = wait_for(lambda: (lambda l: l if {"0", "1"} <= set(l["transport"]["playing"]) else None)(jget("/api/live")),
                        "both layers playing")
        assert live["errors"] == []

        def picture():
            st, data = call("GET", "/monitor/output.jpg")
            if st != 200:
                return None
            img = Image.open(io.BytesIO(data))
            img.load()
            return img if max(img.convert("RGB").getextrema()[i][1] for i in range(3)) > 40 else None
        img = wait_for(picture, "a monitor picture that is not black", 30)
        assert img.format == "JPEG" and img.size[0] > 0
        assert jget("/api/live")["errors"] == []
        t0 = time.time()
        proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        code = proc.wait(timeout=15)
        assert time.time() - t0 < 6.0 and code == 0, (code, lines[-10:])
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        reader.join(5)
    quiet = ("[stage] graphics:", "[stage] control panel:", "[stage] note:", "[stage] stopping")
    bad = [l for l in lines if "[stage]" in l and not l.startswith(quiet)]
    assert bad == [], bad
    assert not any("Traceback" in l for l in lines), lines[-20:]


# ------------------------------------------------------------------ start-up, clean-up, hot-plug, idle (findings 2, 3, 7)

import threading  # noqa: E402
import time  # noqa: E402


class Events(list):
    pass


class FakeWindow:
    def __init__(self, ev, size=(640, 360), closes_after=3, fail_close=False):
        self.ev, self.renderer, self.size = ev, "Fake GPU NVIDIA", size
        self.fb, self.frames_left, self.polls, self.swaps, self.services = size, closes_after, [], 0, 0

    def should_close(self):
        return self.frames_left <= 0

    def framebuffer_size(self):
        self.frames_left -= 1
        return self.fb

    def swap(self):
        self.swaps += 1

    def poll(self, wait=None):
        self.polls.append(wait)

    def service(self):
        self.services += 1

    def close(self):
        self.ev.append("window")


class FakePipeline:
    def __init__(self, ev):
        self.ev, self.rendered, self.previews = ev, 0, 0

    def pin(self, ids):
        pass

    def service(self):
        pass

    def render(self, plan, fw, fh, dt):
        self.rendered += 1

    def render_preview(self, plan):
        self.previews += 1

    def monitor_jpeg(self, name):
        return None

    def release(self):
        self.ev.append("pipeline")


class FakeBackend:
    def __init__(self, ev, fail=None, **window_kw):
        self.ev, self.fail, self.window_kw, self.window, self.pipeline = ev, fail, window_kw, None, None

    def open_window(self, args):
        if self.fail == "window":
            raise RuntimeError("no display")
        self.window = FakeWindow(self.ev, **self.window_kw)
        return self.window

    def make_pipeline(self, window, args, resolve_path):
        if self.fail == "pipeline":
            raise RuntimeError("shader failed\nsecond line")
        self.pipeline = FakePipeline(self.ev)
        self.resolve_path = resolve_path
        return self.pipeline


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    ev = Events()

    class FakeLibrary:
        def __init__(self, root):
            if getattr(app, "_fail", None) == "library":
                raise RuntimeError("db locked")

        def rescan(self):
            return None

        def close(self):
            ev.append("library")

    class FakeEngine:
        def __init__(self, root, state, analyzer=None, library=None):
            if getattr(app, "_fail", None) == "engine":
                raise RuntimeError("bad state dir")
            self.clip_paths, self.monitor_jpeg, self.requested = {}, None, []
            type(self).last = self

        def frame(self, dt):
            return dict(beat=0.0, master=1.0, layers=[], preview=[])

        def request_path(self, cid):
            self.requested.append(cid)

        def close(self):
            ev.append("engine")

    class FakeServer:
        ports = []

        def __init__(self, engine, library, panel, host="127.0.0.1", port=8770, token=None, warn=print, on_imported=None,
                     assistant=None, pairing=None, on_token_rotated=None):
            self.host, self.port, self.url = host, port, f"http://{host}:{port}/?k=t"
            self.on_imported, self.assistant = on_imported, assistant
            self.pairing, self.on_token_rotated = pairing, on_token_rotated
            FakeServer.last = self

        def start(self):
            if getattr(app, "_fail", None) == "server":
                raise RuntimeError("boom")
            if self.port == 8770:
                raise PermissionError(13, "An attempt was made to access a socket in a way forbidden by its access permissions")
            self.port = self.port or 51234
            self.url = f"http://{self.host}:{self.port}/?k=t"
            FakeServer.ports.append(self.port)

        def stop(self):
            ev.append("server")

    class FakeSource:
        made = []

        def __init__(self, analyzer, **kw):
            FakeSource.made.append(kw)

        def start(self):
            pass

        def stop(self):
            ev.append("sound")

    monkeypatch.setattr(app, "Library", FakeLibrary)
    monkeypatch.setattr(app, "Engine", FakeEngine)
    monkeypatch.setattr(app, "StageServer", FakeServer)
    monkeypatch.setattr(app.audio_mod, "LoopbackSource", FakeSource)
    monkeypatch.setattr(app.audio_mod, "Analyzer", lambda **kw: object())    # the sidechain's is made with tempo=False
    monkeypatch.setattr(app, "_fail", None, raising=False)
    (tmp_path / "lib").mkdir()
    ev.args = app.parse_args(["--library", str(tmp_path / "lib"), "--state", str(tmp_path / "state"), "--hidden", "--no-browser", "--lean", "off"])
    ev.args_audio = app.parse_args(["--library", str(tmp_path / "lib"), "--state", str(tmp_path / "state"), "--hidden",
                                    "--no-browser", "--port", "0", "--lean", "off"])
    ev.FakeServer = FakeServer
    ev.FakeSource = FakeSource
    FakeSource.made.clear()
    ev.Engine = FakeEngine
    return ev


def test_run_releases_everything_in_reverse_order_of_creation(fakes):
    assert app.run(fakes.args_audio, FakeBackend(fakes)) == 0
    assert fakes == ["server", "pipeline", "engine", "sound", "library", "window"]


@pytest.mark.parametrize("fail,expected", [
    ("window", []),
    ("library", ["window"]),
    ("engine", ["sound", "library", "window"]),
    ("pipeline", ["engine", "sound", "library", "window"]),
    ("server", ["pipeline", "engine", "sound", "library", "window"]),
])
def test_a_failure_at_any_start_up_step_releases_what_was_created_with_one_clear_line(fakes, capsys, monkeypatch, fail, expected):
    monkeypatch.setattr(app, "_fail", fail, raising=False)
    code = app.run(fakes.args_audio, FakeBackend(fakes, fail=fail))
    out = capsys.readouterr()
    assert code == 1 and fakes == expected
    lines = [l for l in (out.out + out.err).splitlines() if "could not start" in l]
    assert len(lines) == 1 and "Traceback" not in out.out + out.err and "\n" not in lines[0]
    assert fail in lines[0] or {"window": "output window", "pipeline": "renderer", "server": "control panel"}.get(fail, "") in lines[0]


def test_a_busy_port_falls_back_to_a_free_one_and_says_which(fakes, capsys):
    args = app.parse_args(["--library", fakes.args.library, "--state", fakes.args.state, "--hidden", "--no-browser", "--no-audio"])
    assert args.port == 8770
    assert app.run(args, FakeBackend(fakes)) == 0
    out = capsys.readouterr().out
    assert "port 8770" in out and "51234" in out and "instead" in out
    assert "control panel: http://127.0.0.1:51234" in out


def test_start_server_falls_back_on_a_real_busy_port(tmp_path, capsys):
    from stage import engine as se
    from stage import library as sl
    from stage import server as ss
    lib_root = tmp_path / "lib"
    lib_root.mkdir()
    lib = sl.Library(lib_root)
    eng = se.Engine(lib_root, tmp_path / "state", library=lib)
    first = ss.StageServer(eng, lib, tmp_path, port=0)
    first.start()
    second = None
    try:
        second = app.start_server(eng, lib, tmp_path, "127.0.0.1", first.port)
        assert second.port != first.port and second.port > 0
        out = capsys.readouterr().out
        assert str(first.port) in out and str(second.port) in out and "instead" in out
        import urllib.request
        for srv in (first, second):
            rq = urllib.request.Request(f"http://127.0.0.1:{srv.port}/api/live", headers={"X-Token": srv.token})
            assert urllib.request.urlopen(rq, timeout=5).status == 200
        with pytest.raises(OSError):
            app.start_server(eng, lib, tmp_path, "256.256.256.256", 0)       # not a busy port: no fallback, a clear error
    finally:
        first.stop()
        if second is not None:
            second.stop()
        eng.close()
        lib.close()


def test_ctrl_c_is_a_normal_exit_with_everything_released(fakes, capsys):
    class Interrupting(FakeBackend):
        def make_pipeline(self, window, args, resolve_path):
            p = super().make_pipeline(window, args, resolve_path)

            def boom(*a):
                raise KeyboardInterrupt
            p.render = boom
            return p
    window_kw = dict(closes_after=50)
    assert app.run(fakes.args_audio, Interrupting(fakes, **window_kw)) == 0
    assert fakes == ["server", "pipeline", "engine", "sound", "library", "window"]
    assert "Traceback" not in capsys.readouterr().out


def test_a_hanging_close_step_cannot_hold_the_exit_for_long(fakes, monkeypatch):
    def hang():
        time.sleep(30)
    class Slow:
        def __init__(self, root):
            pass

        def rescan(self):
            return None

        close = staticmethod(hang)
    monkeypatch.setattr(app, "Library", Slow)
    t0 = time.time()
    assert app.run(fakes.args_audio, FakeBackend(fakes)) == 0
    assert time.time() - t0 < 4.0 and fakes[-1] == "window"


def test_a_minimised_window_does_not_spin_and_draws_nothing(fakes):
    backend = FakeBackend(fakes, closes_after=6)
    orig = backend.open_window

    def open_window(args):
        w = orig(args)
        w.fb = (0, 0)
        return w
    backend.open_window = open_window
    assert app.run(fakes.args_audio, backend) == 0
    assert backend.pipeline.rendered == 0 and backend.pipeline.previews == 0 and backend.window.swaps == 0
    assert backend.window.polls and all(w == 0.05 for w in backend.window.polls)


def test_a_visible_window_draws_swaps_and_polls_without_waiting(fakes):
    backend = FakeBackend(fakes, closes_after=5)
    assert app.run(fakes.args_audio, backend) == 0
    assert backend.pipeline.rendered >= 3 and backend.window.swaps >= 3 and all(w is None for w in backend.window.polls)
    assert backend.window.services >= 3


def test_resolve_path_reads_only_the_engines_dict_and_never_caches_a_miss(fakes):
    backend = FakeBackend(fakes, closes_after=1)
    app.run(fakes.args_audio, backend)
    rp = backend.resolve_path
    assert rp("abc") is None and rp("abc") is None            # a miss, asked again each time (retried, not cached)
    assert fakes.Engine.last.requested == ["abc", "abc"]


def test_resolve_path_returns_a_live_id_itself_and_never_asks_the_library_for_it(fakes):
    backend = FakeBackend(fakes, closes_after=1)
    app.run(fakes.args_audio, backend)
    rp = backend.resolve_path
    assert rp("live:spout:Resolume Output") == "live:spout:Resolume Output"
    assert rp("live:camera:0") == "live:camera:0"
    assert rp("live:bogus") == "live:bogus"                    # an id that starts with live: is never a library clip
    assert rp("liveclip") is None                              # only the exact prefix


def test_the_engine_is_told_which_live_sources_are_open_so_cameras_in_use_are_not_probed(fakes, monkeypatch):
    class Cache:
        def sources(self):
            return {"live:camera:1": object(), "live:spout:A": object()}

    class B(FakeBackend):
        def make_pipeline(self, window, args, resolve_path):
            p = super().make_pipeline(window, args, resolve_path)
            p.cache = Cache()
            return p
    backend, box = B(fakes, closes_after=1), []
    real = fakes.Engine

    class E(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            box.append(self)
    monkeypatch.setattr(app, "Engine", E)
    assert app.run(fakes.args_audio, backend) == 0
    assert sorted(box[0].live_source_ids_fn()) == ["live:camera:1", "live:spout:A"]


def test_a_pipeline_without_a_source_cache_leaves_the_engine_alone(fakes, monkeypatch):
    box = []
    real = fakes.Engine

    class E(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            box.append(self)
    monkeypatch.setattr(app, "Engine", E)
    assert app.run(fakes.args_audio, FakeBackend(fakes, closes_after=1)) == 0
    assert getattr(box[0], "live_source_ids_fn", None) is None


# ---- the output window when its display goes away

PROJ = ("DELL U2720Q", 1920, 1080, 1920, 0)
LAPTOP = ("Built-in", 1920, 1200, 0, 0)


def test_monitor_action_decisions():
    f = app.monitor_action
    remembered = PROJ[:3]
    assert f([LAPTOP, PROJ], [LAPTOP, PROJ], remembered) == ("none", None)
    assert f([LAPTOP, PROJ], [LAPTOP], remembered) == ("park", None)
    assert f([LAPTOP], [LAPTOP, PROJ], remembered) == ("restore", PROJ)
    assert f([LAPTOP], [LAPTOP], remembered) == ("none", None)
    moved = ("DELL U2720Q", 1920, 1080, -1920, 0)
    assert f([LAPTOP, PROJ], [moved, LAPTOP], remembered) == ("move", moved)             # reordered and moved: found by name
    renamed = ("Generic PnP", 1920, 1080, 1920, 0)
    assert f([LAPTOP], [LAPTOP, renamed], remembered) == ("restore", renamed)            # driver renamed it: same size, not the first display
    assert f([LAPTOP, PROJ], [("Built-in", 1920, 1080, 0, 0)], remembered) == ("park", None)   # the laptop never counts as the projector
    assert f([], [], remembered) == ("none", None)


def test_output_mode_windowed_has_a_close_button_and_full_screen_floats():
    full = app.output_mode(app.parse_args(["--monitor", "1"]))
    win = app.output_mode(app.parse_args([]))
    hid = app.output_mode(app.parse_args(["--monitor", "1", "--hidden"]))
    assert full == dict(fullscreen=True, decorated=False, floating=True)
    assert win == dict(fullscreen=False, decorated=True, floating=False)
    assert hid["fullscreen"] is False and hid["decorated"] is True


def test_the_output_window_registers_no_key_handler_so_escape_cannot_close_it():
    """The only key handler is the recording key (Ctrl+R, registered by run() when a recorder exists): Escape or any
    other key does nothing, and nothing in the handler can close the window."""
    src = (ROOT / "stage" / "app.py").read_text("utf-8")
    assert src.count("set_key_callback") == 1 and "set_window_should_close" not in src

    class G:
        KEY_R, KEY_ESCAPE, PRESS = 82, 256, 1
        MOD_CONTROL, MOD_ALT = 2, 4

        def set_key_callback(self, win, cb):
            self.cb = cb
    g, fired = G(), []
    w = app.GlfwWindow.__new__(app.GlfwWindow)
    w.glfw, w.win = g, object()
    w.on_record_key(lambda: fired.append(1))
    for key, mods in ((g.KEY_ESCAPE, 0), (g.KEY_ESCAPE, g.MOD_CONTROL), (g.KEY_R, 0)):
        g.cb(w.win, key, 0, g.PRESS, mods)
    assert fired == []
    g.cb(w.win, g.KEY_R, 0, g.PRESS, g.MOD_CONTROL)
    assert fired == [1]


class FakeGlfw:
    FLOATING = 1

    def __init__(self, monitors):
        self.monitors, self.calls, self.cb = monitors, [], None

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

    def __getattr__(self, name):
        return lambda *a: self.calls.append((name,) + a)


def test_the_window_parks_when_its_display_goes_and_returns_when_it_comes_back(capsys):
    g = FakeGlfw([LAPTOP, PROJ])
    w = app.GlfwWindow(g, "win", None, "gpu", app.output_mode(app.parse_args(["--monitor", "1"])), PROJ[:3])
    w.service()
    assert g.calls == []                                         # no callback fired: nothing to do
    g.monitors = [LAPTOP]
    g.cb(None, 0)
    w.service()
    assert ("set_window_attrib", "win", 1, False) in g.calls and ("iconify_window", "win") in g.calls
    assert ("set_window_pos", "win", 1920, 0) not in g.calls
    g.calls.clear()
    w.service()                                                  # the flag was consumed: one action per change
    assert g.calls == []
    g.monitors = [LAPTOP, PROJ]
    g.cb(None, 1)
    w.service()
    assert ("restore_window", "win") in g.calls and ("set_window_attrib", "win", 1, True) in g.calls
    assert ("set_window_pos", "win", 1920, 0) in g.calls and ("set_window_size", "win", 1920, 1080) in g.calls
    out = capsys.readouterr().out
    assert out.count("[stage] output display") == 2              # one log line per change


# ------------------------------------------------------------------ second review (neon): B1, H1

def test_b1_a_finished_library_scan_refreshes_the_engines_clip_paths(fakes, monkeypatch):
    class Engine2(fakes.Engine):
        def refresh_paths(self):
            fakes.append("refresh")

    monkeypatch.setattr(app, "Engine", Engine2)
    backend = FakeBackend(fakes, closes_after=30)
    app.run(fakes.args_audio, backend)
    deadline = time.time() + 3
    while "refresh" not in fakes and time.time() < deadline:
        time.sleep(0.02)
    assert "refresh" in fakes


def test_b1_the_pipeline_forgets_failed_clips_when_paths_change():
    calls = []

    class Cache:
        def forget_failed(self):
            calls.append("cache")

        def service(self):
            pass
    pipe = app.GlfwPipeline(None, Cache(), None, None, None, None)
    pipe.forget_failed()
    pipe.service()                                    # done on the render thread's next frame (review round 3, H20)
    assert calls == ["cache"]
    app.GlfwPipeline(None, object(), None, None, None, None).forget_failed()      # a cache without it is fine


def test_h1_the_pipeline_releases_the_preview_target_and_every_part_even_when_one_fails():
    rel = []

    class R:
        def __init__(self, n, boom=False):
            self.n, self.boom = n, boom

        def release(self):
            rel.append(self.n)
            if self.boom:
                raise RuntimeError("x")

        close = release
    pipe = app.GlfwPipeline(None, R("cache"), R("loader"), R("comp", boom=True), R("fbo"), R("tex"))
    pipe.release()
    assert set(rel) == {"cache", "loader", "comp", "fbo", "tex"}


def test_h1_a_second_ctrl_c_during_teardown_does_not_skip_the_remaining_steps():
    done = []

    def interrupted():
        raise KeyboardInterrupt
    stack = [("window", lambda: done.append("window"), False), ("sound", lambda: done.append("sound"), True),
             ("engine", interrupted, False), ("server", lambda: done.append("server"), True)]
    app._unwind(stack)
    assert done == ["server", "sound", "window"]


def test_a_finished_import_refreshes_the_engines_paths_and_the_cache(fakes, monkeypatch):
    class Engine2(fakes.Engine):
        def refresh_paths(self):
            fakes.append("refresh")
    monkeypatch.setattr(app, "Engine", Engine2)
    backend = FakeBackend(fakes, closes_after=2)
    orig = backend.make_pipeline

    def make(window, args, rp):
        p = orig(window, args, rp)
        p.forget_failed = lambda: fakes.append("forget")
        return p
    backend.make_pipeline = make
    app.run(fakes.args_audio, backend)
    fakes.clear()
    assert callable(fakes.FakeServer.last.on_imported)
    fakes.FakeServer.last.on_imported()
    assert "refresh" in fakes and "forget" in fakes


# ------------------------------------------------------------------ recording (stage.recorder)
class FakeRecorder:
    def __init__(self, ev):
        self.ev, self.frames, self.commands = ev, [], []

    def frame(self, readers):
        self.frames.append(readers)

    def command(self, c):
        self.commands.append(c)

    def state(self):
        return dict(active=False)

    def close(self, crash=False, budget=4.0):
        self.ev.append("recorder")


class RecordingBackend(FakeBackend):
    """A backend that has a recorder: the pipeline captures after the screen render, before the preview."""

    def __init__(self, ev, **kw):
        super().__init__(ev, **kw)
        self.recorder, self.keys, self.got_source = None, [], "unset"

    def open_window(self, args):
        w = super().open_window(args)
        w.on_record_key = self.keys.append
        return w

    def make_pipeline(self, window, args, resolve_path):
        p = super().make_pipeline(window, args, resolve_path)
        order = self.order = []
        p.render = lambda plan, fw, fh, dt: order.append("render")
        p.render_preview = lambda plan: order.append("preview")
        p.capture = lambda drawn: (order.append("capture" if drawn else "capture-idle"), self.recorder.frame({}))
        return p

    def make_recorder(self, window, pipeline, args, source):
        self.got_source = source
        self.recorder = FakeRecorder(self.ev)
        return self.recorder


def test_the_recorder_is_made_after_the_renderer_captures_each_frame_and_closes_before_it(fakes):
    class Engine2(fakes.Engine):
        def submit(self, c):
            fakes.append(("submit", c))
    import pytest as _p
    mp = _p.MonkeyPatch()
    mp.setattr(app, "Engine", Engine2)
    try:
        b = RecordingBackend(fakes, closes_after=3)
        assert app.run(fakes.args_audio, b) == 0
    finally:
        mp.undo()
    assert b.order == ["render", "capture", "preview"] * 3                # after the screen render, before the preview
    assert len(b.recorder.frames) == 3
    assert [e for e in fakes if isinstance(e, str)] == ["server", "recorder", "pipeline", "engine", "sound", "library", "window"]
    assert b.got_source is not None                                     # the analyser's capture is handed over
    assert len(b.keys) == 1                                             # Ctrl+R handler registered on the window
    b.keys[0]()
    assert ("submit", {"cmd": "rec", "op": "toggle"}) in fakes          # it goes through the engine like the panel


def test_a_minimised_window_still_ticks_the_recorder_without_a_picture(fakes):
    b = RecordingBackend(fakes, closes_after=2)
    b.window_kw["closes_after"] = 2
    orig = b.open_window

    def tiny(args):
        w = orig(args)
        w.fb = (0, 0)
        return w
    b.open_window = tiny
    assert app.run(fakes.args, b) == 0
    assert b.order == ["capture-idle", "capture-idle"]                  # no picture, but the writer keeps time


def test_a_recorder_that_cannot_start_never_stops_the_show(fakes, capsys):
    class Broken(RecordingBackend):
        def make_recorder(self, window, pipeline, args, source):
            raise RuntimeError("no ffmpeg")
    b = Broken(fakes, closes_after=2)
    assert app.run(fakes.args_audio, b) == 0
    assert "recorder" not in fakes and "no ffmpeg" in capsys.readouterr().out


def test_ctrl_r_is_the_only_recording_key():
    class G:
        KEY_R, KEY_S, PRESS, RELEASE, REPEAT = 82, 83, 1, 0, 2
        MOD_SHIFT, MOD_CONTROL, MOD_ALT, MOD_SUPER = 1, 2, 4, 8
    g = G()
    assert app.record_key(g.KEY_R, g.PRESS, g.MOD_CONTROL, g)
    assert not app.record_key(g.KEY_R, g.PRESS, 0, g)                   # plain R
    assert not app.record_key(g.KEY_R, g.REPEAT, g.MOD_CONTROL, g)      # held key: one toggle only
    assert not app.record_key(g.KEY_R, g.RELEASE, g.MOD_CONTROL, g)
    assert not app.record_key(g.KEY_R, g.PRESS, g.MOD_CONTROL | g.MOD_ALT, g)   # AltGr
    assert not app.record_key(g.KEY_S, g.PRESS, g.MOD_CONTROL, g)


# ------------------------------------------------------------------ recording end to end (real GL, real ffmpeg, hidden)
def _h264_ffmpeg(cache_dir=None):
    """(ffmpeg, ffprobe, working encoders). With `cache_dir` the probe's answer is also written there (the recorder's
    own folder in the program's state), so the program under test finds it instead of launching ffmpeg again."""
    from stage import recorder as srec
    ff = srec.find_ffmpeg()
    encs = srec.probe_encoders(ff, cache_dir=cache_dir) if ff else []
    if not encs:
        pytest.skip("no working ffmpeg H.264 encoder")
    import shutil
    probe = shutil.which("ffprobe") or (str(Path(ff).with_name("ffprobe.exe")) if Path(ff).with_name("ffprobe.exe").exists() else None)
    if not probe:
        pytest.skip("no ffprobe next to ffmpeg")
    return ff, probe, encs


def _record_through_the_program(tmp_path, audio_args, settings, seconds=3.0):
    """Start the program hidden, play two clips, record `seconds` through the HTTP API, stop, wait for the file.
    Returns (path of the MP4, ffprobe, ffmpeg, the lines the program printed, the seconds the recorder says it ran)."""
    pytest.importorskip("glfw")
    pytest.importorskip("stage.render")
    import http.client
    import json
    import os
    import re
    import signal
    ff, probe, encs = _h264_ffmpeg(tmp_path / "state" / "recordings")      # the program then skips its own encoder probe
    lib = tmp_path / "library"
    ids = _make_hap_library(lib)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc = subprocess.Popen([sys.executable, "-u", "-m", "stage", "--hidden", "--lean", "off", "--frames", "6000", "--no-browser",
                             "--port", "0", "--library", str(lib), "--state", str(tmp_path / "state")] + audio_args,
                            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, creationflags=flags)
    lines = []
    reader = threading.Thread(target=lambda: [lines.append(l.rstrip("\n")) for l in proc.stdout], daemon=True)
    reader.start()

    def wait_for(fn, what, timeout=30.0, every=0.1):
        end = time.time() + timeout
        last = None
        while time.time() < end:
            if proc.poll() is not None:
                if any("could not start" in l and "output window" in l for l in lines):
                    pytest.skip("no OpenGL window can be opened here")
                pytest.fail(f"the program exited early ({proc.returncode}) while waiting for {what}:\n" + "\n".join(lines[-20:]))
            try:
                last = fn()
            except (OSError, ValueError, KeyError, TypeError):
                last = None
            if last:
                return last
            time.sleep(every)
        pytest.fail(f"timed out waiting for {what}; last {last!r}\n" + "\n".join(lines[-20:]))

    try:
        url = wait_for(lambda: next((re.search(r"http://\S+", l).group(0) for l in lines if "control panel:" in l), None), "the panel url", 60)
        m = re.match(r"http://127\.0\.0\.1:(\d+)/\?k=(\S+)", url)
        port, token = int(m.group(1)), m.group(2)

        def call(method, path, body=None):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            c.request(method, path, body=None if body is None else json.dumps(body), headers={"X-Token": token})
            r = c.getresponse()
            data = r.read()
            c.close()
            return r.status, data

        def jget(path):
            st, data = call("GET", path)
            assert st == 200, (path, st, data[:200])
            return json.loads(data)

        wait_for(lambda: jget("/api/library")["total"] == 2, "the library scan")
        call("POST", "/api/cmd", [dict(cmd="slot_from_library", deck=0, layer=0, column=0, clip_id=ids["red-loop"]),
                                  dict(cmd="slot_from_library", deck=0, layer=1, column=0, clip_id=ids["blue-loop"])])
        wait_for(lambda: len(jget("/api/structure")["comp"]["decks"][0]["slots"]) == 2, "two filled slots")
        call("POST", "/api/cmd", [dict(cmd="cue_column", deck=0, column=0), dict(cmd="go", unit="now")])
        wait_for(lambda: {"0", "1"} <= set(jget("/api/live")["transport"]["playing"]), "both layers playing")
        time.sleep(1.0)                                                    # let the clips load and show
        assert call("POST", "/api/cmd", [dict(settings, cmd="rec", op="set"), dict(cmd="rec", op="start")])[0] == 200
        wait_for(lambda: (lambda r: r["active"] and not r["starting"])(jget("/api/live")["rec"]), "recording", 90, 0.02)
        wait_for(lambda: jget("/api/live")["rec"]["elapsed"] >= seconds, "the take", seconds + 10, 0.02)
        assert call("POST", "/api/cmd", [dict(cmd="rec", op="stop")])[0] == 200
        live = jget("/api/live")
        taken = live["rec"]["elapsed"]                                       # how long the recorder itself ran (the stop can lag on a busy machine)
        assert not [e for e in live["errors"] if e["cmd"] == "rec"], live["errors"]
        rows = wait_for(lambda: [r for r in jget("/api/recordings")["recordings"] if r["secs"]], "the finished MP4", 60)
        assert jget("/api/live")["rec"]["notice"]["level"] == "info", jget("/api/live")["rec"]["notice"]
        out = tmp_path / "state" / "recordings" / rows[0]["name"]
        t0 = time.time()
        proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        code = proc.wait(timeout=15)
        assert time.time() - t0 < 6.0 and code == 0, (code, lines[-10:])
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        reader.join(5)
    assert not any("Traceback" in l for l in lines), lines[-20:]
    quiet = ("[stage] graphics:", "[stage] control panel:", "[stage] note:", "[stage] stopping")
    assert [l for l in lines if "[stage]" in l and not l.startswith(quiet)] == []
    return out, probe, ff, lines, max(taken, seconds)


def _ffprobe(probe, path):
    import json
    r = subprocess.run([probe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _frame_brightness(ff, path, at):
    import numpy as np
    r = subprocess.run([ff, "-v", "error", "-ss", str(at), "-i", str(path), "-frames:v", "1", "-f", "rawvideo",
                        "-pix_fmt", "gray", "-"], capture_output=True, timeout=60)
    assert r.returncode == 0 and r.stdout, r.stderr[-500:]
    return float(np.frombuffer(r.stdout, np.uint8).mean())


def test_recording_3_seconds_through_the_whole_program_gives_an_h264_mp4_of_3_seconds(tmp_path):
    """REC through the HTTP API on the real program (hidden window, real compositor, real fenced readback, real
    encoder): an H.264 MP4 of about 3 s at the asked frame rate, with a picture that is not black."""
    out, probe, ff, lines, taken = _record_through_the_program(tmp_path, ["--no-audio"], dict(audio="off", fps=30))
    info = _ffprobe(probe, out)
    v = [s for s in info["streams"] if s["codec_type"] == "video"]
    assert len(v) == 1 and v[0]["codec_name"] == "h264" and not [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert "mp4" in info["format"]["format_name"]
    assert v[0]["r_frame_rate"] == "30/1" and v[0]["avg_frame_rate"] == "30/1"
    assert 3.0 - 0.3 <= float(info["format"]["duration"]) <= taken + 0.4, (info["format"]["duration"], taken)   # as long as the take ran
    assert (int(v[0]["width"]), int(v[0]["height"])) == (1280, 720)
    assert _frame_brightness(ff, out, 1.5) > 15.0                                  # the clips, not a black frame


def _pitches(x, sr=48000, part=0.25):
    """The tone's frequency in each quarter second, by the length of its periods. (Not by one spectrum of it all: where a busy
    computer made the recorder leave out some late sound, the phase jumps, and that alone moves a spectrum's peak.)"""
    import numpy as np
    n, out = int(part * sr), []
    for i in range(0, len(x) - n + 1, n):
        y = x[i:i + n].astype(float)
        up = np.nonzero((y[:-1] < 0) & (y[1:] >= 0))[0]
        out.append(sr / float(np.median(np.diff(up - y[up] / (y[up + 1] - y[up])))))
    return np.array(out)


def test_pitches_sees_a_bend_and_not_a_jump_of_phase():
    import numpy as np
    t = np.arange(48000) / 48000
    tone = lambda hz, ph=0.0: 0.3 * np.sin(2 * np.pi * hz * t + ph)                                # noqa: E731
    jump = np.where(t < 0.4, tone(440), np.where(t < 0.7, tone(440, 2.5), tone(440, 4.0)))
    assert np.abs(_pitches(jump) - 440).max() < 0.1
    assert np.abs(_pitches(np.where(t < 0.7, tone(440), tone(442))) - 440).max() > 1.9


def test_recording_with_the_analysers_input_has_an_aac_track_as_long_as_the_picture(tmp_path):
    """The same through the analyser's own capture: a generated 440 Hz sine goes through LoopbackSource's tap list
    (no sound device), so the file's AAC track holds it, as long as the video."""
    import numpy as np
    out, probe, ff, lines, taken = _record_through_the_program(tmp_path, ["--test-tone", "440"], dict(audio="input", fps=60))
    info = _ffprobe(probe, out)
    v = [s for s in info["streams"] if s["codec_type"] == "video"]
    a = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert len(v) == 1 and len(a) == 1 and v[0]["codec_name"] == "h264" and a[0]["codec_name"] == "aac"
    assert v[0]["r_frame_rate"] == "60/1"
    vd, ad = float(v[0]["duration"]), float(a[0]["duration"])
    assert 3.0 - 0.3 <= vd <= taken + 0.4 and abs(ad - vd) <= 0.05, (vd, ad, taken)
    r = subprocess.run([ff, "-v", "error", "-ss", "1", "-t", "1", "-i", str(out), "-vn", "-f", "f32le", "-ac", "1",
                        "-ar", "48000", "-"], capture_output=True, timeout=60)
    x = np.frombuffer(r.stdout, np.float32)
    assert x.size > 40000 and 0.15 < float(np.sqrt(np.mean(x ** 2))) < 0.3         # the sine (amplitude 0.3), not silence
    hz = _pitches(x)
    assert np.abs(hz - 440).max() < 440 * 0.003, hz                 # at its pitch all the way (the recorder may bend it by 0.2 percent)


def test_no_midi_flag_and_start_midi(tmp_path):
    from stage import engine as se
    from stage import midi as sm
    assert app.parse_args([]).no_midi is False and app.parse_args(["--no-midi"]).no_midi is True
    eng = se.Engine(tmp_path / "lib", tmp_path / "state", analyzer=type("A", (), {"features": lambda self: {}})())
    assert app.start_midi(eng, tmp_path / "state", enabled=False) is None and eng.midi is None
    be = sm.MemoryBackend()
    be.add_port("APC mini mk2 0")
    ctl = app.start_midi(eng, tmp_path / "state", backend=be)
    try:
        assert ctl is eng.midi and ctl.host is not None
        end = time.time() + 3
        while time.time() < end and not ctl.input.ports():
            time.sleep(0.02)
        assert [p["name"] for p in ctl.input.ports()] == ["APC mini mk2 0"]
    finally:
        ctl.close()
        eng.close()


# ------------------------------------------------------------------ show-day safety net: keys, freeze, fallback, remembered window
class KG:
    """A fake glfw with the key constants the output window uses."""
    PRESS, RELEASE, REPEAT = 1, 0, 2
    MOD_SHIFT, MOD_CONTROL, MOD_ALT, MOD_SUPER = 1, 2, 4, 8
    KEY_ESCAPE, KEY_SPACE, KEY_BACKSPACE, KEY_ENTER, KEY_B, KEY_F, KEY_T, KEY_R, KEY_H = 256, 32, 259, 257, 66, 70, 84, 82, 72
    KEY_LEFT_BRACKET, KEY_RIGHT_BRACKET, KEY_0, KEY_1 = 91, 93, 48, 49

    def __init__(self):
        self.cb = None

    def set_key_callback(self, win, cb):
        self.cb = cb


def keyed_window(deck=(0, 3)):
    from stage.keys import HelpState
    g = KG()
    w = app.GlfwWindow.__new__(app.GlfwWindow)
    w.glfw, w.win, w.help = g, object(), HelpState()
    sent, rec = [], []
    w.on_record_key(lambda: rec.append(1))
    w.on_key_commands(sent.append, lambda: deck)
    return w, g, sent, rec


def test_the_window_turns_keys_into_engine_commands_and_ctrl_r_still_records():
    w, g, sent, rec = keyed_window()
    for key, mods in ((g.KEY_B, 0), (g.KEY_F, 0), (g.KEY_SPACE, 0), (g.KEY_BACKSPACE, 0), (g.KEY_ENTER, 0), (g.KEY_T, 0),
                      (g.KEY_R, 0), (g.KEY_1, 0), (g.KEY_0, 0), (g.KEY_LEFT_BRACKET, 0), (g.KEY_RIGHT_BRACKET, 0)):
        g.cb(w.win, key, 0, g.PRESS, mods)
    assert sent == [dict(cmd="blackout", op="toggle"), dict(cmd="freeze", op="toggle"), dict(cmd="go"), dict(cmd="cancel"),
                    dict(cmd="go", unit="now"), dict(cmd="tap"), dict(cmd="resync"), dict(cmd="cue_column", deck=0, column=0),
                    dict(cmd="cue_column", deck=0, column=9), dict(cmd="deck_select", deck=2), dict(cmd="deck_select", deck=1)]
    assert rec == []
    sent.clear()
    g.cb(w.win, g.KEY_R, 0, g.PRESS, g.MOD_CONTROL)                    # Ctrl+R is record, not resync
    assert rec == [1] and sent == []
    for key in (g.KEY_ESCAPE, 999):
        g.cb(w.win, key, 0, g.PRESS, 0)
    g.cb(w.win, g.KEY_B, 0, g.RELEASE, 0)
    g.cb(w.win, g.KEY_B, 0, g.REPEAT, 0)
    assert sent == []                                                  # Esc, unknown keys, releases and repeats do nothing


def test_h_shows_the_help_and_a_broken_deck_lookup_is_harmless(capsys):
    w, g, sent, _ = keyed_window(deck=None)
    assert not w.help.visible
    g.cb(w.win, g.KEY_H, 0, g.PRESS, 0)
    g.cb(w.win, g.KEY_H, 0, g.RELEASE, 0)
    assert w.help.visible and sent == []
    g.cb(w.win, g.KEY_H, 0, g.PRESS, 0)
    assert not w.help.visible
    g.cb(w.win, g.KEY_1, 0, g.PRESS, 0)                                # no deck known: the column key does nothing, no crash
    assert sent == []
    w2, g2, sent2, _ = keyed_window()
    w2._cmd_fn = lambda c: 1 / 0                                       # a failing submit is logged, never raised into glfw
    g2.cb(w2.win, g2.KEY_B, 0, g2.PRESS, 0)
    assert "[stage] key" in capsys.readouterr().out


def test_the_key_handler_never_calls_the_close_function():
    src = (ROOT / "stage" / "app.py").read_text("utf-8")
    assert src.count("set_key_callback") == 1 and "set_window_should_close" not in src


class WindowGlfw(FakeGlfw):
    ICONIFIED = 5

    def __init__(self, monitors, pos=(100, 50), size=(900, 500), iconified=False):
        super().__init__(monitors)
        self.p, self.s, self.icon = pos, size, iconified

    def get_window_pos(self, win):
        return self.p

    def get_window_size(self, win):
        return self.s

    def get_window_attrib(self, win, attr):
        return self.icon


def test_geometry_reports_a_windowed_output_only_when_it_is_worth_remembering():
    mode = dict(fullscreen=False, decorated=True, floating=False)
    g = WindowGlfw([LAPTOP])
    w = app.GlfwWindow(g, "win", None, "gpu", mode)
    assert w.geometry() == dict(x=100, y=50, w=900, h=500)
    g.icon = True
    assert w.geometry() is None                                       # minimised: Windows says -32000,-32000
    g.icon, g.s = False, (0, 0)
    assert w.geometry() is None
    assert app.GlfwWindow(WindowGlfw([LAPTOP]), "win", None, "gpu", dict(fullscreen=True, decorated=False, floating=True)).geometry() is None


def args_of(*a):
    return app.parse_args(list(a))


INFOS = [LAPTOP, PROJ]


def test_plan_window_defaults_and_command_line_overrides():
    f = app.plan_window
    p = f(args_of(), {}, INFOS)
    assert p["monitor"] is None and p["size"] == (1280, 720) and p["pos"] is None and p["note"] is None
    p = f(args_of("--size", "800x450"), dict(window=dict(x=10, y=10, w=1000, h=600)), INFOS)
    assert p["size"] == (800, 450)                                    # the command line wins over what was remembered
    p = f(args_of("--monitor", "1"), dict(monitor=dict(index=0, name="Built-in", w=1920, h=1200)), INFOS)
    assert p["monitor"] == 1 and p["note"] is None                    # --monitor overrides the remembered display
    p = f(args_of("--windowed"), dict(monitor=dict(index=1, name=PROJ[0], w=1920, h=1080)), INFOS)
    assert p["monitor"] is None and p["note"] is None


def test_plan_window_restores_the_remembered_display_window_and_position():
    f = app.plan_window
    mem = dict(window=dict(x=300, y=200, w=1000, h=600), monitor=dict(index=1, name=PROJ[0], w=1920, h=1080))
    p = f(args_of(), mem, INFOS)
    assert p["monitor"] == 1                                          # found by name and size, not by the remembered index
    p = f(args_of(), mem, [PROJ, LAPTOP])
    assert p["monitor"] == 0
    p = f(args_of(), dict(window=mem["window"]), INFOS)
    assert p["monitor"] is None and p["size"] == (1000, 600) and p["pos"] == (300, 200)


def test_plan_window_absent_display_opens_windowed_with_one_line_and_never_off_screen():
    f = app.plan_window
    mem = dict(window=dict(x=300, y=200, w=1000, h=600), monitor=dict(index=1, name=PROJ[0], w=1920, h=1080))
    p = f(args_of(), mem, [LAPTOP])
    assert p["monitor"] is None and p["pos"] is None and p["size"] == (1000, 600)
    assert p["note"].startswith("remembered display") and PROJ[0] in p["note"] and "\n" not in p["note"] and "primary" in p["note"]
    gone = dict(window=dict(x=5000, y=100, w=800, h=450))             # remembered on a display that is no longer there
    p = f(args_of(), gone, [LAPTOP])
    assert p["pos"] is None and p["size"] == (800, 450)
    on_second = dict(window=dict(x=2000, y=100, w=800, h=450))
    assert f(args_of(), on_second, INFOS)["pos"] == (2000, 100)


def test_plan_window_ignores_everything_remembered_for_a_hidden_test_run():
    mem = dict(window=dict(x=300, y=200, w=1000, h=600), monitor=dict(index=1, name=PROJ[0], w=1920, h=1080))
    p = app.plan_window(args_of("--hidden"), mem, INFOS)
    assert p == dict(monitor=None, size=(1280, 720), pos=None, note=None)


def test_new_flags_do_not_change_the_old_defaults():
    a = app.parse_args([])
    assert a.windowed is False and a.size is None and a.monitor is None
    assert app.output_mode(app.parse_args(["--monitor", "1"]))["fullscreen"] is True


# ---- the frame loop: freeze, the fallback and the guard
class Counting(FakePipeline):
    """A pipeline that can hold a picture, like GlfwPipeline."""

    def __init__(self, ev):
        super().__init__(ev)
        self.holds, self.presents, self.releases, self.holding, self.render_plans, self.pinned, self.helps = 0, 0, 0, False, [], [], 0

    def pin(self, ids):
        self.pinned.append(set(ids))

    def render(self, plan, fw, fh, dt):
        super().render(plan, fw, fh, dt)
        self.render_plans.append(plan)

    def hold(self, fw, fh):
        self.holds += 1
        self.holding = True

    def present_held(self, fw, fh):
        if not self.holding:
            return False
        self.presents += 1
        return True

    def release_hold(self):
        self.releases += 1
        self.holding = False

    def draw_help(self, fw, fh, lines):
        self.helps += 1


class ScriptedEngine:
    """An engine whose frozen flag and plan follow a script of frame numbers."""

    def __init__(self, root, state, analyzer=None, library=None, plan=None, freeze=range(0), help_on=range(0)):
        self.clip_paths, self.monitor_jpeg, self.n = {}, None, 0
        self.frozen_at, self.plan = set(freeze), plan or dict(beat=0.0, master=1.0, layers=[], preview=[])
        self.fallback_clip, self.clip_issues, self.health = None, [], None

    @property
    def frozen(self):
        return self.n in self.frozen_at

    def frame(self, dt):
        self.n += 1
        return self.plan

    def request_path(self, cid):
        pass

    def close(self):
        pass


def run_loop(fakes, monkeypatch, engine_cls, backend, args=None):
    monkeypatch.setattr(app, "Engine", engine_cls)
    return app.run(args or fakes.args_audio, backend)


def test_freeze_skips_the_compositor_and_holds_the_last_picture_until_released(fakes, monkeypatch):
    backend = FakeBackend(fakes, closes_after=14)
    made = []
    orig = backend.make_pipeline

    def make(window, args, rp):
        p = Counting(fakes)
        made.append(p)
        backend.pipeline = p
        backend.resolve_path = rp
        return p
    backend.make_pipeline = make
    cls = lambda *a, **k: ScriptedEngine(*a, freeze=range(4, 9), **k)           # noqa: E731
    assert run_loop(fakes, monkeypatch, cls, backend) == 0
    p = made[0]
    assert p.holds == 1                                                        # one snapshot, taken on the first frozen frame
    assert p.presents == 4                                                     # frames 5 to 8 re-present it
    assert len(p.render_plans) == 14 - 4                                       # no compositor render while frozen
    assert p.releases == 1 and p.holding is False                              # released when the freeze ends
    assert backend.window.swaps == 14                                          # the window keeps presenting throughout
    assert p.previews == 14                                                    # the preview keeps running (the operator can prepare)


def test_the_renderer_follows_the_flash_limiter_in_force_not_only_the_saved_switch(fakes, monkeypatch):
    """The loop hands the engine's flash_limit_in_force() to the pipeline, not only the saved switch (with the
    optional auto setting on, a pilot playing puts it in force while the switch stays off; review 2026-12-10, A2)."""
    backend = FakeBackend(fakes, closes_after=8)
    seen = []

    class Limited(Counting):
        def set_flash_limit(self, on):
            seen.append(on)

    def make(window, args, rp):
        backend.pipeline = Limited(fakes)
        backend.resolve_path = rp
        return backend.pipeline
    backend.make_pipeline = make

    class PilotEngine(ScriptedEngine):
        flash_limit = False                                                     # the saved switch stays off

        def flash_limit_in_force(self):
            return self.n >= 4
    assert run_loop(fakes, monkeypatch, PilotEngine, backend) == 0
    assert seen == [False, True]


def test_the_flash_limit_flags_are_off_by_default_and_apply_for_this_run_only(tmp_path):
    from stage import engine as se
    a = app.parse_args([])
    assert a.flash_limit is None and a.flash_limit_auto is None
    eng = se.Engine(tmp_path / "lib", tmp_path / "state")
    try:
        app.apply_flash_flags(eng, a)
        assert eng.flash_limit is False and eng.flash_limit_auto is False      # nothing switched on: never in force
        eng.showpilot.on = True
        assert eng.flash_limit_in_force() is False
        app.apply_flash_flags(eng, app.parse_args(["--flash-limit-auto", "on"]))
        assert eng.flash_limit_auto is True and eng.flash_limit is False and eng.flash_limit_in_force() is True
        assert eng.settings.get("flash_limit_auto") is not True               # this run only
        app.apply_flash_flags(eng, app.parse_args(["--flash-limit", "on", "--flash-limit-auto", "off"]))
        assert eng.flash_limit is True and eng.flash_limit_auto is False and eng.settings.get("flash_limit") is not True
    finally:
        eng.close()


def test_a_pipeline_that_cannot_hold_just_keeps_drawing(fakes, monkeypatch):
    backend = FakeBackend(fakes, closes_after=6)
    cls = lambda *a, **k: ScriptedEngine(*a, freeze=range(0, 10), **k)          # noqa: E731
    assert run_loop(fakes, monkeypatch, cls, backend) == 0
    assert backend.pipeline.rendered == 6


def test_a_frozen_minimised_window_draws_nothing_and_does_not_spin(fakes, monkeypatch):
    backend = FakeBackend(fakes, closes_after=5)
    orig = backend.open_window

    def tiny(args):
        w = orig(args)
        w.fb = (0, 0)
        return w
    backend.open_window = tiny
    cls = lambda *a, **k: ScriptedEngine(*a, freeze=range(0, 10), **k)          # noqa: E731
    assert run_loop(fakes, monkeypatch, cls, backend) == 0
    assert backend.pipeline.rendered == 0 and backend.window.swaps == 0


def test_help_is_drawn_after_the_picture_and_the_recorder_and_only_while_visible(fakes, monkeypatch):
    from stage.keys import HelpState

    class HelpWindow(FakeWindow):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.help = HelpState()
            self.n = 0

        def poll(self, wait=None):
            self.n += 1
            if self.n in (2, 4):                                               # H pressed (shown), pressed again (hidden)
                self.help.press()
            super().poll(wait)

    class B(RecordingBackend):
        def open_window(self, args):
            self.window = HelpWindow(self.ev, **self.window_kw)
            return self.window

        def make_pipeline(self, window, args, resolve_path):
            p = super().make_pipeline(window, args, resolve_path)
            p.draw_help = lambda fw, fh, lines: self.order.append("help")
            return p
    b = B(fakes, closes_after=6)
    assert run_loop(fakes, monkeypatch, ScriptedEngine, b) == 0
    assert b.order.count("help") == 2                                          # the two frames between the presses
    for i, name in enumerate(b.order):
        if name == "help":
            assert b.order[i - 3:i] == ["render", "capture", "preview"]        # after the picture, the recorder and the preview


def test_a_broken_clip_is_replaced_by_the_fallback_before_the_compositor_and_listed(fakes, monkeypatch, tmp_path):
    here = tmp_path / "fb.mov"
    here.write_bytes(b"x")

    class Cache:
        def __init__(self):
            self.wanted = []

        def status(self, cid):
            return type("S", (), dict(state="ready", error=None, frames=24, frames_ready=24))() if cid == "fb" else None

        def get(self, cid):
            return object() if cid == "fb" else None

        def want(self, cid, path):
            self.wanted.append(cid)

        def stats(self):
            return dict(clips=1, loading=0, failed=0, bytes=1048576, budget=4194304)

    class Comp:
        @staticmethod
        def stats():
            return dict(flash_limit=dict(engaged=False, engaged_s=0.0))
    plan = dict(beat=0.0, master=1.0, preview=[], layers=[dict(layer=0, draws=[dict(clip_id="gone", name="Lost", position=0.5, frame=3,
                                                                                    frames=8, opacity=0.5, reveal=None)])])

    class E(ScriptedEngine):
        def __init__(self, *a, **k):
            super().__init__(*a, plan=plan, **k)
            self.fallback_clip = "fb"
            self.clip_paths = {"gone": str(tmp_path / "nope.mov"), "fb": str(here)}
            E.last = self
    backend = FakeBackend(fakes, closes_after=4)

    def make(window, args, rp):
        p = Counting(fakes)
        p.cache, p.comp = Cache(), Comp()
        backend.pipeline = p
        return p
    backend.make_pipeline = make
    assert run_loop(fakes, monkeypatch, E, backend) == 0
    p, eng = backend.pipeline, E.last
    d = p.render_plans[-1]["layers"][0]["draws"][0]
    assert d["clip_id"] == "fb" and d["frames"] == 24 and d["opacity"] == 0.5
    assert plan["layers"][0]["draws"][0]["clip_id"] == "gone"                  # the engine's plan is untouched
    assert eng.clip_issues == [dict(clip_id="gone", name="Lost", reason="file missing")]
    assert {"gone", "fb"} <= p.pinned[-1]                                      # both stay loaded: the broken one can retry
    assert eng.health is not None and eng.health["cache"]["clips"] == 1


# ---- the remembered window and the remembered sound input
def test_the_window_place_is_saved_at_exit_and_when_it_moves(fakes, monkeypatch, tmp_path):
    from stage.settings import Settings

    class E(ScriptedEngine):
        def __init__(self, root, state, **k):
            super().__init__(root, state, **k)
            self.settings = Settings(Path(state) / "settings.json", log=lambda m: None)

    class W(FakeWindow):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.geo = dict(x=10, y=20, w=800, h=450)
            self.monitor_choice = None

        def geometry(self):
            return dict(self.geo)
    backend = FakeBackend(fakes, closes_after=3)
    backend.open_window = lambda args: setattr(backend, "window", W(fakes, **backend.window_kw)) or backend.window
    args = app.parse_args(["--library", fakes.args.library, "--state", fakes.args.state, "--no-browser", "--port", "0"])   # not --hidden
    assert run_loop(fakes, monkeypatch, E, backend, args) == 0
    saved = Settings(Path(fakes.args.state) / "settings.json").get("window")
    assert saved == dict(x=10, y=20, w=800, h=450)


def test_a_hidden_run_never_saves_a_window_place(fakes, monkeypatch):
    from stage.settings import Settings

    class E(ScriptedEngine):
        def __init__(self, root, state, **k):
            super().__init__(root, state, **k)
            self.settings = Settings(Path(state) / "settings.json", log=lambda m: None)
    backend = FakeBackend(fakes, closes_after=3)
    orig = backend.open_window
    backend.open_window = lambda args: setattr(orig(args), "geometry", lambda: dict(x=1, y=2, w=300, h=200)) or backend.window
    assert run_loop(fakes, monkeypatch, E, backend) == 0
    assert not (Path(fakes.args.state) / "settings.json").exists()


def test_the_remembered_sound_input_is_restored_and_the_engine_can_switch_it(fakes, monkeypatch):
    state = Path(fakes.args.state)
    state.mkdir(parents=True, exist_ok=True)
    (state / "settings.json").write_text('{"audio_input": {"name": "Line In (USB Mixer)", "kind": "input"}}', "utf-8")
    box = []

    class E(ScriptedEngine):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            box.append(self)
    backend = FakeBackend(fakes, closes_after=2)
    assert run_loop(fakes, monkeypatch, E, backend) == 0
    eng = box[0]
    assert callable(eng.audio_input_command) and callable(eng.audio_input_state) and callable(eng.audio_devices_fn)
    assert eng.audio_input_state()["name"] == "Line In (USB Mixer)" and eng.audio_input_state()["kind"] == "input"
    assert fakes.FakeSource.made and fakes.FakeSource.made[0]["capture"] is not None          # an input capture, not the loopback default
    assert "sound" in fakes


def test_no_audio_means_no_input_picker(fakes, monkeypatch):
    box = []

    class E(ScriptedEngine):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            box.append(self)
    args = app.parse_args(["--library", fakes.args.library, "--state", fakes.args.state, "--hidden", "--no-browser", "--port", "0", "--no-audio"])
    assert run_loop(fakes, monkeypatch, E, FakeBackend(fakes, closes_after=2), args) == 0
    assert getattr(box[0], "audio_input_command", None) is None
    assert getattr(box[0], "sidechain_input_command", None) is None and getattr(box[0], "sidechain_analyzer", None) is None
    assert fakes.FakeSource.made == [] and "sound" not in fakes               # no capture of any kind was opened


def test_no_sidechain_chosen_opens_no_second_capture_and_costs_the_engine_nothing(fakes, monkeypatch):
    """The default sidechain input is "none": one capture only (the main one), no thread for the second input, and the
    engine holds no sidechain analyzer to read each frame. The picker is still there to choose one later."""
    import threading
    box, started = [], []
    real_start = threading.Thread.start
    monkeypatch.setattr(threading.Thread, "start", lambda self: (started.append(self.name), real_start(self))[1])

    class E(ScriptedEngine):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            box.append(self)
    assert run_loop(fakes, monkeypatch, E, FakeBackend(fakes, closes_after=2)) == 0
    eng = box[0]
    assert len(fakes.FakeSource.made) == 1                                       # the main input only
    assert started.count("stage-audio-list") == 1 and "stage-audio-switch" not in started
    assert getattr(eng, "sidechain_analyzer", None) is None
    assert callable(eng.sidechain_input_command) and eng.sidechain_input_state()["kind"] == "none"
    assert [e for e in fakes if e == "sound"] == ["sound"]                       # and one capture was released


def test_a_remembered_sidechain_input_is_opened_given_to_the_engine_and_released_at_exit(fakes, monkeypatch):
    state = Path(fakes.args.state)
    state.mkdir(parents=True, exist_ok=True)
    (state / "settings.json").write_text('{"sidechain_input": {"name": "DAW Bus 1", "kind": "input"}}', "utf-8")
    box = []

    class E(ScriptedEngine):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            box.append(self)
    assert run_loop(fakes, monkeypatch, E, FakeBackend(fakes, closes_after=2)) == 0
    eng = box[0]
    assert len(fakes.FakeSource.made) == 2 and fakes.FakeSource.made[1]["capture"] is not None     # main, then the sidechain input
    assert eng.sidechain_analyzer is not None and eng.sidechain_input_state()["name"] == "DAW Bus 1"
    assert [e for e in fakes if e == "sound"] == ["sound", "sound"]              # both captures were released at exit
    assert fakes[-2:] == ["library", "window"]


# ---- real GL, hidden window: keys through the handler, the live packet, a held picture
def test_keys_freeze_and_help_in_a_real_hidden_window(tmp_path, monkeypatch):
    """Runs the whole program in this process on a real hidden window and presses keys through the window's own handler.
    The compositor's render is wrapped to paint a colour that changes every frame, so a held picture is visible."""
    pytest.importorskip("glfw")
    pytest.importorskip("stage.render")
    pytest.importorskip("PIL")
    from stage import engine as se
    lib = tmp_path / "library"
    (lib / "clips").mkdir(parents=True)
    made = {}

    class E(se.Engine):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made["engine"] = self
    monkeypatch.setattr(app, "Engine", E)

    class Script(app.GlfwBackend):
        def __init__(self):
            self.live, self.renders, self.shots, self.log, self.step, self.n = {}, 0, [], [], 0, 0
            self.notes = {}

        def make_pipeline(self, window, args, resolve_path):
            pipe = super().make_pipeline(window, args, resolve_path)
            real_render, ctx = pipe.render, window.ctx

            def render(plan, fw, fh, dt):
                real_render(plan, fw, fh, dt)
                self.renders += 1
                ctx.screen.use()
                ctx.clear(((self.renders * 7) % 200) / 255.0, 0.3, 0.6)             # a picture that changes every frame
            pipe.render = render
            real_capture = pipe.capture

            def capture(drawn):
                real_capture(drawn)
                self.notes.setdefault("capture_px", []).append(self.pixel(window, 40, window.size[1] - 40))   # where the help panel sits
            pipe.capture = capture
            self.pipe = pipe
            real_swap = window.swap

            def swap():
                self.shots.append((self.renders, self.pixel(window, 40, window.size[1] - 40), ctx.screen.read(components=3), self.n))
                real_swap()
                ctx.screen.clear(0.0, 1.0, 0.0)                                      # the back buffer is junk after a swap
            window.swap = swap
            real_poll = window.poll

            def poll(wait=None):
                real_poll(wait)
                self.n += 1
                self.script(window)
            window.poll = poll
            return pipe

        @staticmethod
        def pixel(window, x, y):
            return tuple(window.ctx.screen.read(viewport=(x, y, 1, 1), components=3))

        def press(self, window, key, action=None):
            g = window.glfw
            window.handle_key(key, g.PRESS if action is None else action, 0)

        def script(self, window):
            g, eng, n = window.glfw, made["engine"], self.n
            at = lambda k: n == k                                                    # noqa: E731
            if at(10):
                self.press(window, g.KEY_B)
            if at(14):
                self.notes["black"] = (dict(eng.live()["safety"]), eng.comp.bank.base("master"))
                self.press(window, g.KEY_B)
            if at(18):
                self.notes["restored"] = (dict(eng.live()["safety"]), eng.comp.bank.base("master"))
                self.press(window, g.KEY_F)
            if at(22):
                self.notes["frozen"] = (dict(eng.live()["safety"]), self.renders, len(self.shots))
            if at(40):
                self.notes["held"] = (self.renders, len(self.shots))
                self.press(window, g.KEY_B)                                          # B releases the freeze and blacks out
            if at(45):
                self.notes["released"] = (dict(eng.live()["safety"]), self.renders)
                self.press(window, g.KEY_B)
            if at(50):
                self.press(window, g.KEY_H)
                self.press(window, g.KEY_H, g.RELEASE)
            if at(56):
                self.notes["help_on"] = len(self.shots)
                self.press(window, g.KEY_H)
            if at(62):
                self.notes["help_off"] = len(self.shots)
            if at(66):
                before = eng.live()["operator_commands"]
                for k in (g.KEY_SPACE, g.KEY_BACKSPACE, g.KEY_ENTER, g.KEY_T, g.KEY_R, g.KEY_LEFT_BRACKET, g.KEY_RIGHT_BRACKET, g.KEY_1):
                    self.press(window, k)
                self.notes["ops_before"] = before
            if at(72):
                self.notes["ops_after"] = eng.live()["operator_commands"]
                self.notes["errors"] = list(eng.live()["errors"])
                self.notes["rec_hook"] = hasattr(window, "_rec_fn")
    backend = Script()
    args = app.parse_args(["--library", str(lib), "--state", str(tmp_path / "state"), "--hidden", "--frames", "80", "--no-audio",
                           "--no-browser", "--port", "0", "--no-midi"])
    code = app.run(args, backend)
    n = backend.notes
    if code != 0:
        from test_stage_outputs_app import can_open_hidden_window
        if not can_open_hidden_window():
            pytest.skip("no OpenGL window can be opened here")
        pytest.fail("the program failed although a hidden window can be opened here")
    assert n["black"][0] == dict(blackout=True, blackout_restore=1.0, frozen=False) and n["black"][1] == 0.0      # B: blackout
    assert n["restored"][0] == dict(blackout=False, blackout_restore=None, frozen=False) and n["restored"][1] == 1.0   # B again: restored
    assert n["frozen"][0]["frozen"] is True                                                                  # F: frozen, seen in the packet
    held = [s for s in backend.shots if 24 <= s[3] <= 39]
    assert len(held) >= 15
    assert len({s[0] for s in held}) == 1                                                                    # the compositor did not render
    assert len({s[2] for s in held}) == 1 and held[0][1] != (0, 255, 0)                                      # the very same picture, not junk
    live = [s for s in backend.shots if 2 <= s[3] <= 17]
    assert len({s[2] for s in live}) > 5                                                                     # (it changed every frame before)
    assert n["released"][0] == dict(blackout=True, blackout_restore=1.0, frozen=False)                       # B released the freeze and blacked out
    assert n["released"][1] > held[-1][0]                                                                    # drawing again
    shown = [s[1][2] for s in backend.shots if 52 <= s[3] <= 55]
    hidden = [s[1][2] for s in backend.shots if 59 <= s[3] <= 64]
    assert shown and hidden and max(shown) < 90 and min(hidden) >= 140                                      # H: the dark help panel, then gone
    assert all(px[2] >= 140 for px in n["capture_px"])                                                       # but never in what the recorder takes
    assert n["ops_after"] - n["ops_before"] == 8                                                             # every key was one engine command
    assert [e for e in n["errors"]] == []


# ------------------------------------------------------------------ a live Spout source through the whole program
def test_a_spout_sender_made_in_this_process_shows_on_the_programs_output_through_the_http_api(tmp_path):
    """The real program, hidden, in its own process; a real Spout sender made HERE sending one flat colour. The sender
    is found through GET /api/sources, put in a slot with `slot_from_source`, launched, and /monitor/output.jpg shows
    the colour. Skipped cleanly when SpoutGL cannot run headless here (no import, no GL context, a sender that cannot
    send or that this machine's Spout does not list)."""
    pytest.importorskip("glfw")
    pytest.importorskip("stage.render")
    pytest.importorskip("PIL")
    moderngl = pytest.importorskip("moderngl")
    SpoutGL = pytest.importorskip("SpoutGL")
    import http.client
    import io
    import json
    import os
    import re
    import signal
    import numpy as np
    from PIL import Image
    name = f"StageE2E-{os.getpid()}"
    colour = (200, 60, 30)
    pic = np.zeros((36, 64, 4), np.uint8)
    pic[..., :3], pic[..., 3] = colour, 255

    stop_send, proc, first, began = threading.Event(), None, [], threading.Event()

    def pump():                                                          # a sender keeps sending, as a real one does: its OpenGL is
        try:                                                             # this thread's own (another thread's draws nothing)
            gl_ctx = moderngl.create_standalone_context(require=330)
        except Exception as ex:                                          # noqa: BLE001
            first.append(f"no OpenGL context for the sender: {ex}")
            began.set()
            return
        snd = SpoutGL.SpoutSender()
        snd.setSenderName(name)
        tex = gl_ctx.texture((64, 36), 4)
        try:
            while not stop_send.is_set():
                tex.write(np.ascontiguousarray(pic[::-1]).tobytes())
                ok = snd.sendTexture(tex.glo, 0x0DE1, 64, 36, True, 0)
                gl_ctx.finish()
                if not began.is_set():
                    first.append("" if ok else "SpoutGL could not send from a standalone context here")
                    began.set()
                stop_send.wait(1 / 30)
        finally:
            began.set()
            snd.releaseSender()
            gl_ctx.release()
    pumper = threading.Thread(target=pump, daemon=True)
    try:
        pumper.start()
        assert began.wait(30) and first, "the sender did not start"
        if first[0]:
            pytest.skip(first[0])
        lib = tmp_path / "library"
        (lib / "clips").mkdir(parents=True)
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        proc = subprocess.Popen([sys.executable, "-u", "-m", "stage", "--hidden", "--lean", "off", "--frames", "6000", "--no-audio", "--no-browser",
                                 "--no-midi", "--port", "0", "--library", str(lib), "--state", str(tmp_path / "state")],
                                cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, creationflags=flags)
        lines = []
        reader = threading.Thread(target=lambda: [lines.append(l.rstrip("\n")) for l in proc.stdout], daemon=True)
        reader.start()

        def wait_for(fn, what, timeout=60.0):
            end = time.time() + timeout
            last = None
            while time.time() < end:
                if proc.poll() is not None:
                    if any("could not start" in l and "output window" in l for l in lines):
                        pytest.skip("no OpenGL window can be opened here")
                    pytest.fail(f"the program exited early ({proc.returncode}) while waiting for {what}:\n" + "\n".join(lines[-20:]))
                try:
                    last = fn()
                except (OSError, ValueError, KeyError, TypeError):
                    last = None
                if last:
                    return last
                time.sleep(0.1)
            pytest.fail(f"timed out waiting for {what}; last {last!r}\n" + "\n".join(lines[-20:]))

        url = wait_for(lambda: next((re.search(r"http://\S+", l).group(0) for l in lines if "control panel:" in l), None), "the panel url", 90)
        m = re.match(r"http://127\.0\.0\.1:(\d+)/\?k=(\S+)", url)
        port, token = int(m.group(1)), m.group(2)

        def call(method, path, body=None):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
            c.request(method, path, body=None if body is None else json.dumps(body), headers={"X-Token": token})
            r = c.getresponse()
            data = r.read()
            c.close()
            return r.status, data

        def jget(path):
            st, data = call("GET", path)
            assert st == 200, (path, st, data[:200])
            return json.loads(data)
        sid = f"live:spout:{name}"
        listed = None
        end = time.time() + 15
        while time.time() < end and listed is None:                      # this machine's Spout lists the sender in the program
            listed = next((s for s in jget("/api/sources")["sources"] if s["id"] == sid), None)
            time.sleep(0.2)
        if listed is None:
            pytest.skip("this machine's Spout does not show a sender made in the test process to the program")
        assert listed["ok"] is True and listed["kind"] == "spout" and listed["size"] == [64, 36] and listed["name"] == name
        assert call("POST", "/api/cmd", [dict(cmd="slot_from_source", deck=0, layer=0, column=0, source_id=sid),
                                         dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now")])[0] == 200
        wait_for(lambda: "0" in jget("/api/live")["transport"]["playing"], "the live source playing", 30)

        def output_colour():
            st, data = call("GET", "/monitor/output.jpg")
            if st != 200:
                return None
            img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=float)
            mean = img.reshape(-1, 3).mean(axis=0)
            return tuple(int(round(v)) for v in mean) if max(abs(mean - colour)) < 14 else None
        got = wait_for(output_colour, "the output to show the sender's colour", 45)
        assert max(abs(g - c) for g, c in zip(got, colour)) < 14
        live = jget("/api/live")
        assert live["errors"] == [] and [c for c in live["clip_issues"]] == []

        def source_ready():                                              # the health readout is rebuilt every half second
            h = jget("/api/live")["health"]
            return any(x["id"] == sid and x["state"] == "ready" for x in (h["live_sources"] if h else []))
        wait_for(source_ready, "the health readout to list the live source as ready", 10)
        t0 = time.time()
        proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        assert proc.wait(timeout=30) == 0 and time.time() - t0 < 20
        assert not any("Traceback" in l for l in lines), lines[-20:]
    finally:
        stop_send.set()
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        if pumper.is_alive():
            pumper.join(timeout=5)


def test_a_setting_reaches_the_renderer_once_per_change():
    """The flash limiter switch: the render loop hands the engine's setting to the pipeline when it changes, not on
    every frame, and a pipeline without the hook is left alone."""
    from stage.app import Follow
    seen = []
    f = Follow(seen.append)
    for v in (False, False, True, True, True, False):
        f(v)
    assert seen == [False, True, False]
    Follow(None)(True)                                    # no hook: nothing happens, nothing raises

    def boom(v):
        raise RuntimeError("driver said no")
    g = Follow(boom)
    g(True)
    g(True)                                               # a failing hook is not retried every frame


# ---------------------------------------------------------------- the Assistant is part of the real program

def test_the_app_creates_the_assistant_switched_off_and_gives_it_to_the_server(tmp_path):
    from stage import app as sapp
    from stage import engine as se
    from stage import library as sl
    root = tmp_path / "lib"
    (root / "clips").mkdir(parents=True)
    lib = sl.Library(root)
    eng = se.Engine(root, tmp_path / "state", library=lib)
    try:
        a = sapp.make_assistant(eng, lib)
        assert a is not None
        st = a.state() if hasattr(a, "state") else {}
        assert st.get("enabled") is False                       # nothing is sent to any AI until the operator turns it on
        assert getattr(eng, "showpilot_ai", None) == a.direction    # the Full show's AI box reaches it
        srv = sapp.start_server(eng, lib, sapp.HERE / "panel", "127.0.0.1", 0, assistant=a)
        try:
            assert srv.assistant is a
        finally:
            srv.stop()
        a.close()
    finally:
        eng.close()
        lib.close()


def test_run_wires_the_assistant_into_the_server_and_closes_it():
    src = (Path(__file__).resolve().parents[2] / "stage" / "app.py").read_text("utf-8")
    assert "make_assistant(engine, library" in src and "assistant=assistant" in src
    assert '("assistant", assistant.close' in src


def test_the_frame_log_writes_one_line_a_second_with_mean_and_longest_step(tmp_path):
    t = [0.0]
    log = app.FrameLog(str(tmp_path / "f.jsonl"), clock=lambda: t[0], wall=lambda: 100.0)
    for step_ms in (2, 2, 10) * 30:                        # 90 frames of 14 ms: over a second
        log.start()
        t[0] += step_ms / 1000.0
        log.mark("render")
        t[0] += 0.012
        log.mark("sleep")
        log.end()
    rows = [json.loads(x) for x in (tmp_path / "f.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["t"] == 100.0
    r = rows[0]["ms"]["render"]
    assert 4.0 < r[0] < 5.5 and r[1] == 10.0, r           # mean and the longest
    assert rows[0]["ms"]["sleep"][1] == 12.0


# ------------------------------------------------------- waiting for the graphics card without holding up the audio
def test_the_loop_waits_for_the_graphics_card_after_every_swap(fakes, monkeypatch):
    calls = []
    backend = FakeBackend(fakes)
    monkeypatch.setattr(app.gpu_wait, "finish", lambda: calls.append(backend.window.swaps))
    assert app.run(fakes.args_audio, backend) == 0
    assert backend.window.swaps == 3 and calls == [1, 2, 3]


def test_a_minimised_window_has_nothing_to_wait_for(fakes, monkeypatch):
    calls = []
    monkeypatch.setattr(app.gpu_wait, "finish", lambda: calls.append(1))
    assert app.run(fakes.args_audio, FakeBackend(fakes, size=(0, 0))) == 0
    assert calls == []


# ------------------------------------------------------------------ hands-on flying in the output window (stage.humanfly)
class FlyG(KG):
    KEY_W, KEY_A, KEY_S, KEY_D, KEY_V, KEY_C = 87, 65, 83, 68, 86, 67
    KEY_LEFT_SHIFT, KEY_LEFT_CONTROL = 340, 341

    def __init__(self):
        super().__init__()
        self.focus_cb = None

    def set_window_focus_callback(self, win, cb):
        self.focus_cb = cb


def fly_window():
    from stage.keys import HelpState
    g, state = FlyG(), dict(on=False)
    w = app.GlfwWindow.__new__(app.GlfwWindow)
    w.glfw, w.win, w.help = g, object(), HelpState()
    sent = []
    w.on_key_commands(sent.append, lambda: (0, 3))
    w.on_fly_keys(sent.append, lambda: state["on"])
    return w, g, sent, state


def test_the_window_s_fly_keys_take_space_and_r_only_while_flying_is_on():
    w, g, sent, state = fly_window()
    for key in (g.KEY_SPACE, g.KEY_R):
        g.cb(w.win, key, 0, g.PRESS, 0)
    g.cb(w.win, g.KEY_W, 0, g.PRESS, 0)
    assert sent == [dict(cmd="go"), dict(cmd="resync")]                   # off: Space is GO, R is resync, W is nothing
    sent.clear()
    g.cb(w.win, g.KEY_V, 0, g.PRESS, 0)
    assert sent == [dict(cmd="humanfly", toggle="on")]
    state["on"] = True
    sent.clear()
    g.cb(w.win, g.KEY_W, 0, g.PRESS, 0)
    g.cb(w.win, g.KEY_SPACE, 0, g.PRESS, 0)
    g.cb(w.win, g.KEY_R, 0, g.PRESS, 0)
    g.cb(w.win, g.KEY_B, 0, g.PRESS, 0)
    assert [c["cmd"] for c in sent] == ["humanfly", "humanfly", "humanfly", "blackout"]       # B is always blackout
    assert sent[0]["axes"]["z"] == 1.0 and sent[1] == dict(cmd="humanfly", stop=True) and sent[2] == dict(cmd="humanfly", reset=True)


def test_a_held_fly_key_is_said_again_each_frame_and_losing_the_focus_lets_go():
    w, g, sent, state = fly_window()
    state["on"] = True
    g.cb(w.win, g.KEY_D, 0, g.PRESS, 0)
    sent.clear()
    w.fly_service(now=100.0)
    w.fly_service(now=100.1)
    w.fly_service(now=100.7)
    assert len(sent) == 2 and all(c["axes"]["x"] == 1.0 for c in sent)
    sent.clear()
    g.focus_cb(w.win, 0)                                                  # the window lost the focus: no release will come
    assert sent == [dict(cmd="humanfly", axes=dict(x=0.0, y=0.0, z=0.0, lx=0.0, ly=0.0), fast=False, slow=False)]
    w.fly_service(now=102.0)
    assert len(sent) == 1


def test_the_fly_sign_is_drawn_on_the_output_only_when_the_setting_says_so(fakes, monkeypatch):
    from stage.keys import HelpState

    class W(FakeWindow):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.help = HelpState()

    class E(ScriptedEngine):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.humanfly = type("H", (), {})()
            self.humanfly.on, self.humanfly.on_output, self.humanfly.mode = True, False, "model"

        def frame(self, dt):
            if self.n == 3:
                self.humanfly.on_output = True
            return super().frame(dt)

    class B(RecordingBackend):
        def open_window(self, args):
            self.window = W(self.ev, **self.window_kw)
            return self.window

        def make_pipeline(self, window, args, resolve_path):
            p = super().make_pipeline(window, args, resolve_path)
            p.draw_help = lambda fw, fh, lines: self.order.append(("sign", tuple(lines)))
            return p
    b = B(fakes, closes_after=6)
    assert run_loop(fakes, monkeypatch, E, b) == 0
    signs = [x for x in b.order if isinstance(x, tuple)]
    assert signs and len(signs) < 6 and all(s == ("sign", ("FLY: MODEL",)) for s in signs)      # not before the setting was on
    for i, name in enumerate(b.order):
        if isinstance(name, tuple):
            assert "record" not in b.order[i + 1:i + 2]                                         # after the recorder: never recorded


# ------------------------------------------------------------------ --anchor-agent (stage.anchor_desk)
def test_the_anchor_agent_is_off_unless_asked_for_and_test_runs_never_have_an_agent(monkeypatch):
    from stage import anchor_agent as ag
    from stage import app

    class Desk:
        auto, agent = False, None
    warned = []
    warn = lambda *a: warned.append(a)    # noqa: E731
    monkeypatch.setattr(ag.shutil, "which", lambda name: "C:/x/claude.cmd")
    assert app.parse_args([]).anchor_agent == "off"
    with pytest.raises(SystemExit):
        app.parse_args(["--anchor-agent", "auto"])
    e = type("E", (), dict(anchor_desk=Desk()))()
    app._attach_anchor_agent(e, app.parse_args([]), warn)               # off: the agent is there for a person's click only
    assert isinstance(e.anchor_desk.agent, ag.ClaudeCLI) and e.anchor_desk.auto is False
    e = type("E", (), dict(anchor_desk=Desk()))()
    app._attach_anchor_agent(e, app.parse_args(["--anchor-agent", "on"]), warn)
    assert isinstance(e.anchor_desk.agent, ag.ClaudeCLI) and e.anchor_desk.auto is True and not warned
    for argv in (["--frames", "3"], ["--frames", "3", "--anchor-agent", "on"]):
        e = type("E", (), dict(anchor_desk=Desk()))()
        app._attach_anchor_agent(e, app.parse_args(argv), warn)
        assert e.anchor_desk.agent is None and e.anchor_desk.auto is False   # a test run spends nobody's credits
    monkeypatch.setattr(ag.shutil, "which", lambda name: None)
    e = type("E", (), dict(anchor_desk=Desk()))()
    app._attach_anchor_agent(e, app.parse_args([]), warn)
    assert e.anchor_desk.agent is None and not warned                   # not asked for: nothing to warn about
    e = type("E", (), dict(anchor_desk=Desk()))()
    app._attach_anchor_agent(e, app.parse_args(["--anchor-agent", "on"]), warn)
    assert e.anchor_desk.agent is None and e.anchor_desk.auto is False and "not found" in str(warned[-1])
    app._attach_anchor_agent(object(), app.parse_args([]), warn)        # an engine without a desk: nothing happens


@pytest.mark.parametrize("overlay", [False, True])
@pytest.mark.parametrize("help_on", [False, True])
def test_nothing_the_loop_draws_over_the_picture_is_lit_in_a_blackout_and_it_all_comes_back(fakes, monkeypatch, overlay, help_on):
    frames = []

    class E(ScriptedEngine):
        humanfly = type("Fly", (), dict(on=True, on_output=True, mode="camera"))()

        def frame(self, dt):
            frames.append([])
            return super().frame(dt)

        def safety_state(self):
            return dict(blackout=self.n in (3, 4), blackout_restore=None, frozen=False)

    class B(FakeBackend):
        def open_window(self, args):
            w = super().open_window(args)
            w.help = type("H", (), dict(visible=help_on))()
            return w

        def make_pipeline(self, window, args, resolve_path):
            p = super().make_pipeline(window, args, resolve_path)
            p.draw_help = lambda fw, fh, lines: frames[-1].append("sign" if lines[0].startswith("FLY") else "help")
            p.draw_qr = lambda fw, fh, key, make: frames[-1].append("qr")
            return p
    fakes.args_audio.qr_overlay = overlay
    monkeypatch.setattr(app.StageServer, "display_host", "here", raising=False)
    monkeypatch.setattr(app.StageServer, "phone_url", "http://here/", raising=False)
    assert run_loop(fakes, monkeypatch, E, B(fakes, closes_after=6)) == 0
    qr = ["qr"] if overlay else []
    lit, dark = (["help"] if help_on else ["sign"]) + qr, []
    assert frames[:6] == [lit, lit, dark, dark, lit, lit]


def test_a_picture_held_by_freeze_is_never_shown_in_a_blackout(fakes, monkeypatch):
    """BLACKOUT and FREEZE sent together: the picture held before must not stay on the extra windows or the Spout output."""
    class E(ScriptedEngine):
        frozen = property(lambda self: self.n > 2)

        def safety_state(self):
            return dict(blackout=self.n > 4, blackout_restore=None, frozen=self.frozen)
    log = []

    class B(FakeBackend):
        def make_pipeline(self, window, args, resolve_path):
            p = self.pipeline = Counting(self.ev)
            real, held, let = p.render, p.present_held, p.release_hold
            p.render = lambda *a: (log.append("live"), real(*a))[1]
            p.present_held = lambda *a: (log.append("asked"), held(*a))[1]
            p.release_hold = lambda *a: (log.append("released"), let(*a))[1]
            return p
    assert run_loop(fakes, monkeypatch, E, B(fakes, closes_after=8)) == 0
    dark = log[log.index("released"):]
    assert "asked" in log[:log.index("released")] and "asked" not in dark and dark.count("live") >= 3


def test_in_a_blackout_the_last_thing_before_the_swap_is_black_and_the_terminal_says_where_the_qr_code_went(fakes, monkeypatch, capsys):
    order = []

    class E(ScriptedEngine):
        def safety_state(self):
            return dict(blackout=self.n in (1, 2, 5), blackout_restore=None, frozen=False)

    class B(FakeBackend):
        def open_window(self, args):
            w = super().open_window(args)
            swap = w.swap
            w.swap = lambda: (order.append("swap"), swap())[1]
            return w

        def make_pipeline(self, window, args, resolve_path):
            p = super().make_pipeline(window, args, resolve_path)
            p.black_out = lambda: order.append("black")
            p.draw_qr = lambda fw, fh, key, make: order.append("qr")
            return p
    monkeypatch.setattr(app.StageServer, "display_host", "here", raising=False)
    monkeypatch.setattr(app.StageServer, "phone_url", "http://here/", raising=False)
    fakes.args_audio.qr_overlay = True
    assert run_loop(fakes, monkeypatch, E, B(fakes, closes_after=7)) == 0       # it starts in the dark
    assert order[:12] == ["black", "swap", "black", "swap", "qr", "swap", "qr", "swap", "black", "swap", "qr", "swap"]
    out = capsys.readouterr()
    assert (out.out + out.err).count("pairing QR code is hidden while BLACKOUT is on") == 2, "once for each blackout, not every frame"
