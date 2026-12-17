"""Tests for headless CLI flags (--host 0.0.0.0, --no-browser, --headless, --qr-overlay),
terminal QR banner, projector QR overlay rendering hook, and surviving phone disconnects.
Uses fake window/pipeline backends (no real windows or GPU needed)."""
import io
import socket
import sys
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import app  # noqa: E402
from stage import pairing  # noqa: E402
from stage import server as ss  # noqa: E402


# ------------------------------------------------------------------ CLI flag parsing
def test_parse_args_headless_implies_lan_no_browser_no_midi():
    a = app.parse_args(["--headless"])
    assert a.headless is True
    assert a.host == "0.0.0.0"
    assert a.no_browser is True
    assert a.no_midi is True
    assert a.qr_overlay is False


def test_parse_args_headless_respects_explicit_host_and_qr_overlay():
    a = app.parse_args(["--headless", "--host", "192.168.1.50", "--qr-overlay"])
    assert a.headless is True
    assert a.host == "192.168.1.50"
    assert a.no_browser is True
    assert a.qr_overlay is True


def test_parse_args_defaults_remain_loopback_and_non_headless():
    a = app.parse_args([])
    assert a.host == "127.0.0.1"
    assert a.no_browser is False
    assert a.headless is False
    assert a.qr_overlay is False
    assert a.no_qr is False


# ------------------------------------------------------------------ headless fullscreen projector choice
def test_headless_plan_window_picks_external_projector_or_sole_display_fullscreen():
    two_displays = [("Laptop", 1920, 1080, 0, 0), ("DLP-Projector", 854, 480, 1920, 0)]
    one_display = [("DLP-Projector", 854, 480, 0, 0)]

    a = app.parse_args(["--headless"])
    plan2 = app.plan_window(a, {}, two_displays)
    assert plan2["monitor"] == 1

    plan1 = app.plan_window(a, {}, one_display)
    assert plan1["monitor"] == 0

    # Explicit --monitor overrides headless default
    a_mon = app.parse_args(["--headless", "--monitor", "0"])
    assert app.plan_window(a_mon, {}, two_displays)["monitor"] == 0

    # Explicit --windowed overrides headless fullscreen
    a_win = app.parse_args(["--headless", "--windowed"])
    assert app.plan_window(a_win, {}, two_displays)["monitor"] is None

    # Non-headless still defaults to windowed (no regression)
    a_norm = app.parse_args([])
    assert app.plan_window(a_norm, {}, two_displays)["monitor"] is None


# ------------------------------------------------------------------ terminal pairing banner & QR
def test_pairing_banner_uses_lan_url_and_prints_qr_only_when_lan_bound():
    class FakeSrv:
        host = "0.0.0.0"
        port = 8770
        lan_host = "192.168.43.12"
        url = "http://192.168.43.12:8770/?k=tok123"
        phone_url = "http://192.168.43.12:8770/?phone=1&k=tok123"

    stream = io.StringIO()
    lines = app.format_pairing_banner(FakeSrv(), show_qr=True, stream=stream)
    joined = "\n".join(lines)
    assert "http://192.168.43.12:8770/?k=tok123" in joined
    assert "http://192.168.43.12:8770/?phone=1&k=tok123" in joined
    assert "127.0.0.1" not in joined
    assert "##" in joined  # ASCII QR rendered for StringIO (no utf-8 encoding attribute)

    # Loopback server prints only the control panel line and no QR
    class LocalSrv:
        host = "127.0.0.1"
        port = 8770
        lan_host = None
        url = "http://127.0.0.1:8770/?k=tok123"
        phone_url = "http://127.0.0.1:8770/?phone=1&k=tok123"

    local_lines = app.format_pairing_banner(LocalSrv(), show_qr=True, stream=stream)
    assert local_lines == ["[stage] control panel: http://127.0.0.1:8770/?k=tok123"]


# ------------------------------------------------------------------ fake backend headless run + QR overlay + disconnect survival
class _FakeWindow:
    renderer = "FakeGPU"

    def __init__(self, frames_limit=10):
        self._closed = False
        self._qr_fn = None
        self.swaps = 0
        self.size = (854, 480)
        self.monitor_choice = dict(index=0, name="Projector", w=854, h=480)

    def should_close(self):
        return self._closed

    def framebuffer_size(self):
        return self.size

    def swap(self):
        self.swaps += 1

    def poll(self, wait=None):
        pass

    def service(self):
        pass

    def on_qr_key(self, fn):
        self._qr_fn = fn

    def close(self):
        self._closed = True


class _FakePipeline:
    def __init__(self):
        self.renders = 0
        self.qr_calls = []

    def pin(self, ids):
        pass

    def service(self):
        pass

    def render(self, plan, fw, fh, dt):
        self.renders += 1

    def render_preview(self, plan):
        pass

    def monitor_jpeg(self, name):
        return None

    def draw_qr(self, fw, fh, key, make_image):
        img = make_image()
        self.qr_calls.append((fw, fh, key, img is not None))

    def release(self):
        pass


class _FakeBackend:
    def __init__(self):
        self.window = _FakeWindow()
        self.pipeline = _FakePipeline()

    def open_window(self, args):
        return self.window

    def make_pipeline(self, window, args, resolve_path):
        return self.pipeline


def test_headless_run_draws_qr_overlay_when_asked_and_survives_phone_disconnect(tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    (lib / "clips").mkdir(parents=True)
    state = tmp_path / "state"
    monkeypatch.setattr(ss, "_lan_addresses", lambda: ["192.168.43.88"])

    said = []
    monkeypatch.setattr(app, "_say", said.append)
    opened_browser = []
    monkeypatch.setattr(app.webbrowser, "open", lambda u: opened_browser.append(u))

    captured_srv = []
    real_start = app.start_server

    def spy_start(*a, **k):
        srv = real_start(*a, **k)
        captured_srv.append(srv)
        return srv

    monkeypatch.setattr(app, "start_server", spy_start)

    backend = _FakeBackend()
    # On frame 2, simulate a phone connecting, disconnecting abruptly mid-socket, and reconnecting
    orig_render = backend.pipeline.render

    def render_with_disconnect(plan, fw, fh, dt):
        orig_render(plan, fw, fh, dt)
        if backend.pipeline.renders == 2 and captured_srv:
            srv = captured_srv[0]
            # Abrupt half-sent request followed by immediate close (simulates dropped Wi-Fi)
            s = socket.create_connection(("127.0.0.1", srv.port), timeout=2)
            s.sendall(b"GET /api/live HTTP/1.1\r\nHost: 127.0.0.1\r\n")
            s.close()
            # Subsequent request after disconnect succeeds cleanly
            rq = urllib.request.Request(f"http://127.0.0.1:{srv.port}/api/live", headers={"X-Token": srv.token})
            with urllib.request.urlopen(rq, timeout=3) as resp:
                assert resp.status == 200
            # Toggle QR overlay off via pairing state (as phone panel would)
            srv.pairing.set_overlay(False)

    backend.pipeline.render = render_with_disconnect

    args = app.parse_args([
        "--headless", "--qr-overlay", "--no-audio", "--no-vsync", "--port", "0",
        "--frames", "5", "--library", str(lib), "--state", str(state),
    ])
    code = app.run(args, backend)
    assert code == 0
    assert opened_browser == []                           # --headless never opens a desktop browser
    assert backend.pipeline.renders == 5                  # survived abrupt phone disconnect and kept rendering
    assert backend.window.swaps == 5
    # QR overlay was drawn on frames 1 and 2, then stopped once toggled off on frame 2
    assert len(backend.pipeline.qr_calls) == 1 or len(backend.pipeline.qr_calls) == 2
    assert all(ok for _, _, _, ok in backend.pipeline.qr_calls)
    assert any("192.168.43.88" in line for line in said)
    assert not any("control panel: http://127.0.0.1" in line for line in said)
