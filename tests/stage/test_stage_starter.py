"""stage.server: the "Get starter loops" routes (GET/POST /api/library/starter) around entheoloom.starter. The pack is
served by a local http server, so nothing touches the network."""
import hashlib
import http.client
import http.server
import io
import json
import socket
import sys
import threading
import time
import types
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import library as lk_lib  # noqa: E402
from loopkit import sidecar as lk_sc  # noqa: E402
from stage import library as sl  # noqa: E402
from stage import server as ss  # noqa: E402

TOKEN = "starter-token"


def clip_zip(tmp, slug):
    """A zip of one real library clip folder (video + sidecar), so a rescan indexes it."""
    p = lk_lib.clip_paths(tmp, slug)
    p.dir.mkdir(parents=True, exist_ok=True)
    p.video.write_bytes(b"not really a video " + slug.encode())
    lk_sc.save(p.sidecar, lk_sc.new_sidecar(video=p.video_name, width=64, height=48, fps={"num": 24, "den": 1}, frames=96,
                                            beats=8, codec="hap", tags=["starter"], thumbnail=None, palette=["#112233"],
                                            provenance={"program": "loopstudio", "source_name": None}))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f in p.dir.iterdir():
            z.write(f, f"{slug}/{f.name}")
    return buf.getvalue()


class Site:
    """The pack from memory. `gate`, when set, holds every zip download until it is released."""

    def __init__(self):
        self.files, self.gate = {}, None
        site = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.endswith(".zip") and site.gate is not None:
                    site.gate.wait(10)
                data = site.files.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def add_pack(self, tmp, slugs):
        items = []
        for slug in slugs:
            data = clip_zip(tmp / "src", slug)
            self.files[f"/{slug}.zip"] = data
            items.append(dict(slug=slug, file=f"{slug}.zip", bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        self.files["/starter-pack.json"] = json.dumps(dict(format="entheoloom-starter", version=1, licence="CC BY-SA 4.0",
                                                           licence_url="https://creativecommons.org/licenses/by-sa/4.0/",
                                                           clips=items)).encode()
        return self.base + "/starter-pack.json"

    def close(self):
        if self.gate is not None:
            self.gate.set()
        self.httpd.shutdown()


def dead_url():
    """An address where nothing listens (a port that was free a moment ago)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}/starter-pack.json"


class Web:
    pass


@pytest.fixture
def web(tmp_path):
    w = Web()
    w.site = Site()
    root = tmp_path / "lib"
    (root / "clips").mkdir(parents=True)
    w.lib = sl.Library(root)
    w.engine = types.SimpleNamespace(state_dir=tmp_path / "state", refreshed=[])
    w.engine.refresh_paths = lambda: w.engine.refreshed.append(1)
    w.imported = []
    w.panel = tmp_path / "panel"
    w.panel.mkdir()
    w.srv = ss.StageServer(w.engine, w.lib, w.panel, port=0, token=TOKEN, on_imported=lambda: w.imported.append(1),
                           starter_url=w.site.add_pack(tmp_path, ["aurora-8b", "kene-earth-s1-8b", "lotus-4b"]))
    w.srv.start()
    w.port = w.srv.port
    yield w
    w.srv.stop()
    w.site.close()
    w.lib.close()


def call(w, method, path, body=None, token=True):
    c = http.client.HTTPConnection("127.0.0.1", w.port, timeout=15)
    h = {"X-Token": TOKEN, "Content-Type": "application/json"} if token else {}
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    try:
        return r.status, json.loads(data)
    except ValueError:
        return r.status, data


def state(w):
    s, out = call(w, "GET", "/api/library/starter")
    assert s == 200
    return out


def wait_for(fn, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.03)
    raise AssertionError("timed out")


def test_the_default_address_is_the_release_manifest(tmp_path):
    from entheoloom import starter
    lib = sl.Library(tmp_path / "lib", create=True)
    try:
        srv = ss.StageServer(types.SimpleNamespace(), lib, tmp_path, port=0, token=TOKEN)
        assert srv.starter_url == starter.DEFAULT_URL
    finally:
        lib.close()


def test_idle_until_started(web):
    s = state(web)
    assert s["state"] == "idle" and s["done"] == 0 and s["total"] == 0 and s["current"] is None
    assert s["installed"] == [] and s["skipped"] == [] and s["failed"] == []


def test_the_manifest_check_reports_size_licence_and_count(web):
    st, out = call(web, "GET", "/api/library/starter?manifest=1")
    assert st == 200, out
    assert out["clips"] == 3 and out["licence"] == "CC BY-SA 4.0" and 0 < out["mb"] < 1
    assert out["licence_url"].startswith("https://creativecommons.org/")
    assert state(web)["state"] == "idle"                                  # a check starts nothing


def test_start_downloads_every_clip_rescans_and_the_clips_are_listed(web):
    st, out = call(web, "POST", "/api/library/starter/start", b"{}")
    assert st == 200 and out["ok"] is True
    wait_for(lambda: state(web)["state"] == "done")
    s = state(web)
    assert sorted(s["installed"]) == ["aurora-8b", "kene-earth-s1-8b", "lotus-4b"] and s["failed"] == []
    assert s["done"] == s["total"] == 3 and s["licence"] == "CC BY-SA 4.0" and s["mb"] > 0
    lib = call(web, "GET", "/api/library?limit=10")[1]                    # no manual Rescan needed
    assert sorted(c["slug"] for c in lib["clips"]) == ["aurora-8b", "kene-earth-s1-8b", "lotus-4b"]
    assert web.imported and web.engine.refreshed


def test_a_second_run_skips_what_is_already_there(web):
    call(web, "POST", "/api/library/starter/start", b"{}")
    wait_for(lambda: state(web)["state"] == "done")
    call(web, "POST", "/api/library/starter/start", b"{}")
    wait_for(lambda: state(web)["state"] == "done" and state(web)["skipped"])
    s = state(web)
    assert s["installed"] == [] and sorted(s["skipped"]) == ["aurora-8b", "kene-earth-s1-8b", "lotus-4b"]


def test_progress_while_running_and_a_second_start_is_409(web):
    web.site.gate = threading.Event()
    assert call(web, "POST", "/api/library/starter/start", b"{}")[0] == 200
    wait_for(lambda: state(web)["current"] == "aurora-8b")
    s = state(web)
    assert s["state"] == "running" and s["done"] == 0 and s["total"] == 3
    st, out = call(web, "POST", "/api/library/starter/start", b"{}")
    assert st == 409 and "already" in out["error"]
    web.site.gate.set()
    wait_for(lambda: state(web)["state"] == "done")


def test_offline_the_check_is_502_and_a_start_fails_with_a_reason(web):
    web.srv.starter_url = dead_url()
    st, out = call(web, "GET", "/api/library/starter?manifest=1")
    assert st == 502 and out["offline"] is True
    assert call(web, "POST", "/api/library/starter/start", b"{}")[0] == 200
    wait_for(lambda: state(web)["state"] == "failed")
    s = state(web)
    assert s["offline"] is True and s["error"]
    assert web.imported == []


def test_a_bad_manifest_is_a_failure_that_is_not_offline(web):
    web.site.files["/starter-pack.json"] = b'{"format": "something else"}'
    st, out = call(web, "GET", "/api/library/starter?manifest=1")
    assert st == 502 and out["offline"] is False and "starter pack" in out["error"]
    call(web, "POST", "/api/library/starter/start", b"{}")
    wait_for(lambda: state(web)["state"] == "failed")
    assert state(web)["offline"] is False


def test_the_routes_need_the_header_token(web):
    assert call(web, "GET", "/api/library/starter", token=False)[0] == 403
    assert call(web, "POST", "/api/library/starter/start", b"{}", token=False)[0] == 403
    assert state(web)["state"] == "idle"


# ------------------------------------------------------------------ room, cancel, a lost connection (the first steps screen)

def test_the_check_says_what_is_missing_and_how_much_room_there_is(web, monkeypatch):
    out = call(web, "GET", "/api/library/starter?manifest=1")[1]
    assert out["missing"] == 3 and out["missing_mb"] == out["mb"] and out["free_mb"] > 0 and out["need_mb"] >= 200
    (web.lib.root / "clips" / "aurora-8b").mkdir()
    out = call(web, "GET", "/api/library/starter?manifest=1")[1]
    assert out["missing"] == 2 and out["missing_mb"] < out["mb"]


def test_a_full_disk_is_said_before_anything_is_downloaded(web, monkeypatch):
    from stage import starter_job
    monkeypatch.setattr(starter_job, "free_bytes", lambda folder: 1000)
    call(web, "POST", "/api/library/starter/start", b"{}")
    wait_for(lambda: state(web)["state"] == "failed")
    s = state(web)
    assert s["reason"] == "disk" and s["offline"] is False and "space" in s["error"]
    assert list((web.lib.root / "clips").iterdir()) == []


def test_cancel_stops_in_the_middle_of_a_clip_and_a_new_start_goes_on(web):
    web.site.gate = threading.Event()
    call(web, "POST", "/api/library/starter/start", b"{}")
    wait_for(lambda: state(web)["current"] == "aurora-8b")
    assert call(web, "POST", "/api/library/starter/cancel", b"{}")[0] == 200
    web.site.gate.set()
    wait_for(lambda: state(web)["state"] == "cancelled")
    assert list((web.lib.root / "clips").iterdir()) == [] and not list(web.lib.root.glob(".starter-*"))   # no half clip, no leftovers
    call(web, "POST", "/api/library/starter/start", b"{}")
    wait_for(lambda: state(web)["state"] == "done")
    assert len(state(web)["installed"]) == 3


def test_cancel_with_nothing_running_is_harmless_and_needs_the_token(web):
    assert call(web, "POST", "/api/library/starter/cancel", b"{}")[0] == 200
    assert state(web)["state"] == "idle"
    assert call(web, "POST", "/api/library/starter/cancel", b"{}", token=False)[0] == 403


def test_the_progress_counts_bytes(web):
    call(web, "POST", "/api/library/starter/start", b"{}")
    wait_for(lambda: state(web)["state"] == "done")
    s = state(web)
    assert s["got_mb"] == pytest.approx(s["mb"], abs=0.01) and s["reason"] is None


def test_a_connection_that_is_lost_ends_the_run_instead_of_trying_every_clip(tmp_path, monkeypatch):
    import urllib.error
    from entheoloom import starter as st
    site = Site()
    try:
        url = site.add_pack(tmp_path, [f"loop-{i}" for i in range(9)])
        real, tried = st._get, []

        def get(u, limit, **kw):
            if u.endswith(".zip"):
                tried.append(u)
                if len(tried) > 2:
                    raise urllib.error.URLError("no route")
            return real(u, limit, **kw)
        monkeypatch.setattr(st, "_get", get)
        from stage.starter_job import StarterJob
        job = StarterJob(tmp_path / "lib", url)
        (tmp_path / "lib").mkdir()
        job.start()
        wait_for(lambda: job.state()["state"] != "running")
        s = job.state()
        assert s["state"] == "failed" and s["reason"] == "offline" and s["offline"] and len(s["installed"]) == 2
        assert len(tried) == 5                                              # three in a row is enough to know
    finally:
        site.close()


def test_a_disk_that_fills_up_on_the_way_ends_the_run(tmp_path, monkeypatch):
    import errno
    from entheoloom import starter as st
    from stage.starter_job import StarterJob
    site = Site()
    try:
        url = site.add_pack(tmp_path, [f"loop-{i}" for i in range(5)])
        real, tried = st._install_one, []

        def one(*a, **k):
            tried.append(1)
            if len(tried) == 2:
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(*a, **k)
        monkeypatch.setattr(st, "_install_one", one)
        (tmp_path / "lib").mkdir()
        job = StarterJob(tmp_path / "lib", url)
        job.start()
        wait_for(lambda: job.state()["state"] == "failed")
        s = job.state()
        assert s["reason"] == "disk" and not s["offline"] and len(s["installed"]) == 1 and len(tried) == 2
    finally:
        site.close()


def test_the_first_loops_are_listed_while_the_rest_still_comes(tmp_path):
    from stage.starter_job import FIRST_LIST, StarterJob
    site = Site()
    try:
        url = site.add_pack(tmp_path, [f"loop-{i}" for i in range(FIRST_LIST + 2)])
        seen = []
        (tmp_path / "lib").mkdir()
        job = StarterJob(tmp_path / "lib", url, after=lambda: seen.append(len(list((tmp_path / "lib" / "clips").iterdir()))))
        job.start()
        wait_for(lambda: job.state()["state"] == "done")
        assert seen == [FIRST_LIST, FIRST_LIST + 2] and job.state()["ready"] == FIRST_LIST + 2
    finally:
        site.close()
