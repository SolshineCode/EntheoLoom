"""stage.importer: the job queue around loopkit.ingest, with a fake process; and the upload route end to end."""
import http.client
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import importer as imp  # noqa: E402


class FakeProc:
    """A stand-in for the ingest process. `gate` holds it running; `lines` is what it prints; `code` its exit code."""

    def __init__(self, args, kw, lines=(), code=0, gate=None):
        self.args, self.kw, self.lines, self.code, self.gate = args, kw, list(lines), code, gate
        self.killed = threading.Event()
        self.stdout = self._out()
        self.returncode = None

    def _out(self):
        for l in self.lines:
            yield l + "\n"
        if self.gate is not None:
            while not self.gate.wait(0.01):
                if self.killed.is_set():
                    break

    def wait(self):
        self.returncode = -9 if self.killed.is_set() else self.code
        return self.returncode

    def kill(self):
        self.killed.set()


class Fakes:
    def __init__(self):
        self.procs, self.script, self.read = [], [], []

    def __call__(self, args, **kw):
        spec = self.script.pop(0) if self.script else {}
        if spec.get("raise"):
            raise spec["raise"]
        self.read.append(Path(args[3]).read_bytes() if Path(args[3]).exists() else None)
        p = FakeProc(args, kw, **{k: v for k, v in spec.items() if k != "raise"})
        self.procs.append(p)
        return p


def wait_for(fn, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.01)
    raise AssertionError("timed out")


@pytest.fixture
def mk(tmp_path):
    made = []

    def make(**kw):
        fakes = Fakes()
        done = []
        im = imp.Importer(tmp_path / "lib", tmp_path / "imports", popen=fakes, on_done=done.append, python="PY", **kw)
        made.append(im)
        im.fakes, im.done = fakes, done
        return im
    yield make
    for im in made:
        im.close()


def upload(im, filename="clip.mp4", data=b"video", **kw):
    p = im.new_temp_path(".mp4")
    p.write_bytes(data)
    return im.add(p, filename, **kw), p


def state(im, jid):
    return next(j for j in im.jobs() if j["id"] == jid)


# ------------------------------------------------------------------ validation

@pytest.mark.parametrize("bad", ["", "  ", "a/b.mp4", "a\\b.mp4", "..\\x.mp4", "x\x00.mp4", "x\n.mp4", "x\x1f.mp4", "..", "x" * 300 + ".mp4"])
def test_file_names_with_separators_or_control_characters_are_refused(bad):
    with pytest.raises(ValueError):
        imp.clean_filename(bad)


def test_the_filename_header_is_percent_decoded_utf8_and_still_checked():
    assert imp.decode_filename("caf%C3%A9%20loop.mp4") == "café loop.mp4"
    for bad in ("..%2Fevil.mp4", "a%5Cb.mp4", "x%00.mp4", "%FF.mp4", None):
        with pytest.raises(ValueError):
            imp.decode_filename(bad)


def test_only_video_extensions_are_allowed():
    for ok in ("a.mp4", "a.MOV", "a.m4v", "a.mkv", "a.webm", "a.avi"):
        assert imp.extension_of(ok)
    for bad in ("a.exe", "a", "a.mp4.txt", "a.svg", ".mp4x"):
        assert imp.extension_of(bad) is None


def test_names_tags_beats_bpm_and_closure_are_cleaned_and_clamped():
    assert imp.clean_name(None, "My Veo clip_01.mp4") == "My Veo clip 01"
    assert imp.clean_name("  --evil;rm -rf  ", "x.mp4") == "evil rm -rf"
    assert imp.clean_name("???", "x.mp4") == "import" and len(imp.clean_name("a" * 200, "x.mp4")) <= 48
    assert imp.clean_tag_list("Neon, city ,, NEON") == ["imported", "neon", "city"]
    assert imp.clean_tag_list("") == ["imported"] and imp.clean_tag_list("imported") == ["imported"]
    assert imp.parse_beats("") == (4, 8, 16) and imp.parse_beats(None) == (4, 8, 16)
    assert imp.parse_beats("16, 4,4") == (4, 16)
    for bad in ("3", "64", "0", "-4", "x", "4,,x", "4.5"):
        with pytest.raises(ValueError):
            imp.parse_beats(bad)
    assert imp.parse_bpm(None) == 120.0 and imp.parse_bpm("5") == 20.0 and imp.parse_bpm("9999") == 400.0 and imp.parse_bpm("128.5") == 128.5
    for bad in ("fast", "nan", "inf"):
        with pytest.raises(ValueError):
            imp.parse_bpm(bad)
    assert imp.parse_closure(None) == "auto" and imp.parse_closure("pingpong") == "pingpong"
    with pytest.raises(ValueError):
        imp.parse_closure("none")


# ------------------------------------------------------------------ jobs

def test_an_upload_without_a_tempo_leaves_it_to_be_read_from_the_picture(mk):
    """No bpm typed: ingest estimates it (loopkit.tempo); a typed one is passed on and wins."""
    im = mk()
    im.fakes.script.append(dict(lines=["a-1 beats=4 frames=48 fps=24 closure=exact seam_before=0.1 seam_after=0.0"]))
    jid, _ = upload(im, "Plain.mp4")
    wait_for(lambda: state(im, jid)["state"] == "done")
    assert "--bpm" not in im.fakes.procs[0].args


def test_a_job_runs_the_ingest_tool_with_safe_arguments(mk):
    im = mk()
    im.fakes.script.append(dict(lines=["neon-1 beats=4 frames=48 fps=24 closure=exact seam_before=0.1 seam_after=0.0",
                                       "neon-2 beats=8 frames=96 fps=24 closure=crossfade seam_before=0.2 seam_after=0.1"]))
    jid, path = upload(im, "Veo Clip.mp4", name="-rf evil", tags="Neon,city", beats="4,8", bpm="128",
                       closure="crossfade")
    wait_for(lambda: state(im, jid)["state"] == "done")
    args = im.fakes.procs[0].args
    assert args[:3] == ["PY", "-m", "loopkit.ingest"] and args[3] == str(path)
    assert "--library" in args and args[args.index("--library") + 1] == str(im.library_root)
    assert "--name=rf evil" in args and "--tag=imported" in args and "--tag=neon" in args and "--tag=city" in args
    assert args[args.index("--beats") + 1] == "4,8" and args[args.index("--bpm") + 1] == "128.0"
    assert args[args.index("--closure") + 1] == "crossfade"
    assert not any(a.startswith("-") and not a.startswith("--") for a in args[1:] if a != "-m")
    kw = im.fakes.procs[0].kw
    assert kw["stdin"] == subprocess.DEVNULL and kw["stderr"] == subprocess.STDOUT
    if os.name == "nt":
        assert kw["creationflags"] & 0x08000000                                  # CREATE_NO_WINDOW
    j = state(im, jid)
    assert j["clips"] == ["neon-1", "neon-2"] and len(j["lines"]) == 2 and j["error"] is None
    assert j["filename"] == "Veo Clip.mp4" and j["name"] == "rf evil" and j["seconds"] >= 0
    assert set(j) == {"id", "filename", "name", "state", "clips", "lines", "error", "seconds", "vision", "keep_bpm"}
    assert not path.exists()                                                       # the temp file is gone
    wait_for(lambda: len(im.done) == 1)
    assert im.done[0]["state"] == "done"


def test_a_name_that_starts_with_a_dash_cannot_become_an_option(mk):
    im = mk()
    jid, _ = upload(im, "x.mp4", name="--library=/etc")
    wait_for(lambda: im.fakes.procs)
    args = im.fakes.procs[0].args
    assert [a for a in args if a.startswith("--name")] == ["--name=library etc"]


def test_a_failing_job_reports_the_tools_last_line_and_still_deletes_the_file(mk):
    im = mk()
    im.fakes.script.append(dict(lines=["error: this video is shorter than 4 beats"], code=1))
    jid, path = upload(im)
    wait_for(lambda: state(im, jid)["state"] == "failed")
    j = state(im, jid)
    assert "shorter than 4 beats" in j["error"] and j["clips"] == [] and not path.exists()
    wait_for(lambda: im.done and im.done[0]["state"] == "failed")


def test_a_tool_that_cannot_start_is_a_failed_job(mk):
    im = mk()
    im.fakes.script.append({"raise": FileNotFoundError("no python")})
    jid, path = upload(im)
    wait_for(lambda: state(im, jid)["state"] == "failed")
    assert "could not run" in state(im, jid)["error"] and not path.exists()


def test_jobs_run_one_at_a_time_in_order(mk):
    im = mk()
    gate = threading.Event()
    im.fakes.script += [dict(gate=gate, lines=["a-1 beats=4"]), dict(lines=["b-1 beats=4"])]
    a, pa = upload(im, "a.mp4")
    b, pb = upload(im, "b.mp4")
    wait_for(lambda: state(im, a)["state"] == "running")
    time.sleep(0.2)
    assert state(im, b)["state"] == "queued" and len(im.fakes.procs) == 1
    gate.set()
    wait_for(lambda: state(im, b)["state"] == "done")
    assert [p.args[3] for p in im.fakes.procs] == [str(pa), str(pb)]


def test_the_queue_holds_eight_waiting_jobs(mk):
    im = mk()
    gate = threading.Event()
    im.fakes.script.append(dict(gate=gate))
    first, _ = upload(im)
    wait_for(lambda: state(im, first)["state"] == "running")
    for _ in range(8):
        upload(im)
    with pytest.raises(imp.QueueFull):
        upload(im)
    gate.set()


def test_cancel_a_queued_job_never_runs_it_and_deletes_its_file(mk):
    im = mk()
    gate = threading.Event()
    im.fakes.script.append(dict(gate=gate))
    a, _ = upload(im)
    b, pb = upload(im)
    wait_for(lambda: state(im, a)["state"] == "running")
    assert im.cancel(b) == "cancelled" and state(im, b)["state"] == "cancelled" and not pb.exists()
    gate.set()
    wait_for(lambda: state(im, a)["state"] == "done")
    assert len(im.fakes.procs) == 1
    assert im.cancel(9999) is None


def test_cancel_a_running_job_kills_the_process(mk):
    im = mk()
    gate = threading.Event()
    im.fakes.script.append(dict(gate=gate))
    a, pa = upload(im)
    wait_for(lambda: state(im, a)["state"] == "running" and im.fakes.procs)
    im.cancel(a)
    wait_for(lambda: state(im, a)["state"] == "cancelled")
    assert im.fakes.procs[0].killed.is_set() and not pa.exists()


def test_close_kills_a_running_job_and_removes_waiting_files(mk):
    im = mk()
    gate = threading.Event()
    im.fakes.script.append(dict(gate=gate))
    a, _ = upload(im)
    b, pb = upload(im)
    wait_for(lambda: state(im, a)["state"] == "running" and im.fakes.procs)
    t0 = time.time()
    im.close()
    assert im.fakes.procs[0].killed.is_set() and not pb.exists() and time.time() - t0 < 4


def test_a_job_that_runs_past_the_time_limit_is_killed_and_failed(mk):
    im = mk(time_limit=0.3)
    im.fakes.script.append(dict(gate=threading.Event()))
    a, _ = upload(im)
    wait_for(lambda: state(im, a)["state"] == "failed")
    assert "minutes" in state(im, a)["error"] and im.fakes.procs[0].killed.is_set()


def test_the_list_is_newest_first_and_at_most_20(mk):
    im = mk()
    ids = [upload(im)[0] for _ in range(6)]
    wait_for(lambda: all(state(im, i)["state"] == "done" for i in ids))
    assert [j["id"] for j in im.jobs()] == sorted(ids, reverse=True)
    for _ in range(30):
        i, _ = upload(im)
        wait_for(lambda: state(im, i)["state"] == "done")
    assert len(im.jobs()) == 20


def test_an_upload_in_progress_is_listed_and_an_abort_fails_it(mk):
    im = mk()
    jid = im.begin("big.mov")
    assert state(im, jid)["state"] == "uploading"
    im.abort(jid, "the upload stopped")
    assert state(im, jid)["state"] == "failed" and state(im, jid)["error"] == "the upload stopped"


def test_temporary_files_from_a_previous_run_are_deleted_at_start(tmp_path):
    work = tmp_path / "imports"
    work.mkdir()
    (work / "old1.mp4").write_bytes(b"x")
    (work / "old2.bin").write_bytes(b"y")
    imp.Importer(tmp_path / "lib", work, popen=Fakes()).close()
    assert list(work.iterdir()) == []


def test_temp_names_are_made_here_not_taken_from_the_client(mk):
    im = mk()
    p = im.new_temp_path(".mov")
    assert p.parent == im.work_dir and p.suffix == ".mov" and len(p.stem) == 16
    assert im.new_temp_path(".exe").suffix == ".bin"


# ------------------------------------------------------------------ still images

def test_still_image_extensions_are_allowed_too():
    from loopkit import stills
    for e in stills.IMAGE_EXTS:
        assert e in imp.EXTENSIONS
        assert imp.extension_of("pic" + e.upper()) == e
    for e in (".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"):
        assert e in imp.EXTENSIONS
    assert imp.extension_of("a.GIF") == ".gif" and imp.extension_of("a.svg") is None


def test_an_image_job_keeps_its_extension_and_runs_the_same_tool(mk):
    im = mk()
    im.fakes.script.append(dict(lines=["buddha-4b beats=4 frames=1 fps=1 closure=exact seam_before=0 seam_after=0"]))
    path = im.new_temp_path(imp.extension_of("Buddha.PNG"))
    path.write_bytes(b"png")
    jid = im.add(path, "Buddha.PNG")
    assert path.suffix == ".png"                                   # ingest routes stills by extension
    wait_for(lambda: state(im, jid)["state"] == "done")
    args = im.fakes.procs[0].args
    assert args[3] == str(path) and "--name=Buddha" in args
    assert state(im, jid)["clips"] == ["buddha-4b"]


def test_the_upload_route_takes_an_image(web):
    web.fakes.script.append(dict(lines=["sun-4b beats=4 frames=1 fps=1 closure=exact seam_before=0 seam_after=0"]))
    s, out = post_video(web, b"i" * 2000, filename="sun.webp", query="?beats=4")
    assert s == 200, out
    wait_for(lambda: jobs(web) and jobs(web)[0]["state"] == "done")
    assert web.fakes.procs[0].args[3].endswith(".webp")
    s, out = post_video(web, b"i" * 2000, filename="anim.svg")
    assert s == 415


# ------------------------------------------------------------------ the upload routes

import shutil  # noqa: E402
import socket  # noqa: E402
import types  # noqa: E402

from stage import library as sl  # noqa: E402
from stage import server as ss  # noqa: E402

TOKEN = "import-token"


class Web:
    pass


@pytest.fixture
def web(tmp_path):
    w = Web()
    w.tmp = tmp_path
    root = tmp_path / "lib"
    (root / "clips").mkdir(parents=True)
    w.lib = sl.Library(root)
    w.engine = types.SimpleNamespace(state_dir=tmp_path / "state", refreshed=[])
    w.engine.refresh_paths = lambda: w.engine.refreshed.append(1)
    w.fakes, w.done, w.imported = Fakes(), [], []
    w.work = tmp_path / "imports"
    w.imp = imp.Importer(root, w.work, popen=w.fakes, python="PY", max_waiting=4)
    w.panel = tmp_path / "panel"
    w.panel.mkdir()
    w.srv = ss.StageServer(w.engine, w.lib, w.panel, port=0, token=TOKEN, importer=w.imp, on_imported=lambda: w.imported.append(1))
    w.srv.import_timeout = 1.5
    w.srv.start()
    w.port = w.srv.port
    yield w
    w.srv.stop()
    w.imp.close()
    w.lib.close()


def call(w, method, path, body=None, headers=None, token=True, chunks=None):
    c = http.client.HTTPConnection("127.0.0.1", w.port, timeout=15)
    h = {"X-Token": TOKEN} if token else {}
    h.update(headers or {})
    c.request(method, path, body=body if chunks is None else chunks, headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    try:
        return r.status, json.loads(data)
    except ValueError:
        return r.status, data


def post_video(w, data=b"v" * 5000, filename="My%20Clip.mp4", query="", **kw):
    h = {"X-Filename": filename, "Content-Type": "application/octet-stream"}
    h.update(kw.pop("headers", {}))
    return call(w, "POST", "/api/library/import" + query, data, h, **kw)


def jobs(w):
    return call(w, "GET", "/api/library/imports")[1]["jobs"]


def test_upload_streams_to_a_temp_file_runs_the_tool_and_reports_the_job(web):
    data = os.urandom(3 * 1024 * 1024 + 17)
    web.fakes.script.append(dict(lines=["neon-1 beats=4 frames=48 fps=24 closure=exact seam_before=0 seam_after=0"]))
    s, out = post_video(web, data, query="?name=Neon%20Run&tags=Neon,city&beats=4,8&bpm=128&closure=pingpong")
    assert s == 200 and out["ok"] is True and isinstance(out["job"], int)
    wait_for(lambda: jobs(web) and jobs(web)[0]["state"] == "done")
    j = jobs(web)[0]
    assert j["id"] == out["job"] and j["filename"] == "My Clip.mp4" and j["name"] == "Neon Run" and j["clips"] == ["neon-1"]
    assert web.fakes.read == [data]                                      # the whole body reached the temp file intact
    args = web.fakes.procs[0].args
    assert "--tag=neon" in args and "--tag=city" in args and "--tag=imported" in args and args[args.index("--bpm") + 1] == "128.0"
    assert list(web.work.iterdir()) == []                                # and the temp file is gone
    wait_for(lambda: web.imported)                                       # a rescan finished and the app's callback ran
    assert web.engine.refreshed


def test_a_failed_import_does_not_rescan(web):
    web.fakes.script.append(dict(lines=["error: bad video"], code=1))
    post_video(web)
    wait_for(lambda: jobs(web) and jobs(web)[0]["state"] == "failed")
    time.sleep(0.5)
    assert web.imported == []


def test_the_import_routes_need_the_header_token_and_this_origin(web):
    assert post_video(web, token=False)[0] == 403
    assert post_video(web, headers={"Cookie": "stage_token=" + web.srv.page_token}, token=False)[0] == 403
    assert post_video(web, headers={"Origin": "http://evil.example"})[0] == 403
    assert call(web, "GET", "/api/library/imports", token=False)[0] == 403
    assert call(web, "GET", "/api/library/imports?k=" + TOKEN, token=False)[0] == 403
    assert call(web, "POST", "/api/library/imports/cancel", b'{"job": 1}', token=False)[0] == 403
    assert web.fakes.procs == [] and list(web.work.iterdir()) == []


def test_a_body_must_come_with_a_length_inside_the_cap(web, monkeypatch):
    c = http.client.HTTPConnection("127.0.0.1", web.port, timeout=10)
    c.putrequest("POST", "/api/library/import")
    c.putheader("X-Token", TOKEN)
    c.putheader("X-Filename", "a.mp4")
    c.endheaders()
    assert c.getresponse().status == 411
    c.close()
    monkeypatch.setattr(ss, "IMPORT_MAX", 1000)
    s = socket.create_connection(("127.0.0.1", web.port))
    s.sendall(f"POST /api/library/import HTTP/1.1\r\nHost: 127.0.0.1:{web.port}\r\nX-Token: {TOKEN}\r\nX-Filename: a.mp4\r\n"
              "Content-Length: 2000\r\n\r\n".encode())                      # promises 2000 bytes, sends none: answered before reading
    s.settimeout(5)
    assert b" 413 " in s.recv(4096).split(b"\r\n")[0]
    s.close()
    assert post_video(web, b"")[0] == 400                                  # an empty file
    assert web.fakes.procs == []


@pytest.mark.parametrize("filename,expect", [("a.exe", 415), ("noext", 415), ("a.mp4.txt", 415), ("..%2Fevil.mp4", 400),
                                              ("a%5Cb.mp4", 400), ("x%00.mp4", 400), ("%FF.mp4", 400)])
def test_bad_file_names_are_refused_before_the_body_is_read(web, filename, expect):
    assert post_video(web, filename=filename)[0] == expect
    assert list(web.work.iterdir()) == [] and web.fakes.procs == []


def test_a_missing_filename_header_is_refused(web):
    assert call(web, "POST", "/api/library/import", b"abc", {"Content-Type": "application/octet-stream"})[0] == 400


@pytest.mark.parametrize("query", ["?beats=3", "?beats=64", "?bpm=fast", "?closure=none", "?beats=4,x"])
def test_bad_parameters_are_400(web, query):
    assert post_video(web, query=query)[0] == 400


def test_numeric_parameters_are_clamped(web):
    post_video(web, query="?bpm=9999")
    wait_for(lambda: web.fakes.procs)
    assert web.fakes.procs[0].args[web.fakes.procs[0].args.index("--bpm") + 1] == "400.0"


def test_a_full_queue_is_429(web):
    gate = threading.Event()
    web.fakes.script.append(dict(gate=gate))
    assert post_video(web)[0] == 200
    wait_for(lambda: web.fakes.procs)
    for _ in range(4):
        assert post_video(web)[0] == 200
    assert post_video(web)[0] == 429
    gate.set()


def test_not_enough_disk_space_is_507(web, monkeypatch):
    size = 5000
    monkeypatch.setattr(ss.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10**12, 10**12 - 1, 3 * size + 1024**3 - 1))
    assert post_video(web, b"v" * size)[0] == 507
    monkeypatch.setattr(ss.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10**12, 10**12 - 1, 3 * size + 1024**3))
    assert post_video(web, b"v" * size)[0] == 200


def test_an_upload_that_stalls_is_aborted_and_cleaned_up(web):
    s = socket.create_connection(("127.0.0.1", web.port))
    s.sendall(f"POST /api/library/import HTTP/1.1\r\nHost: 127.0.0.1:{web.port}\r\nX-Token: {TOKEN}\r\nX-Filename: a.mp4\r\n"
              "Content-Length: 100000\r\n\r\n".encode() + b"x" * 500)
    wait_for(lambda: jobs(web) and jobs(web)[0]["state"] == "uploading")
    wait_for(lambda: jobs(web)[0]["state"] == "failed", timeout=6)
    assert "upload" in jobs(web)[0]["error"] and list(web.work.iterdir()) == [] and web.fakes.procs == []
    s.close()


def test_a_client_that_leaves_mid_upload_fails_the_job(web):
    s = socket.create_connection(("127.0.0.1", web.port))
    s.sendall(f"POST /api/library/import HTTP/1.1\r\nHost: 127.0.0.1:{web.port}\r\nX-Token: {TOKEN}\r\nX-Filename: a.mp4\r\n"
              "Content-Length: 100000\r\n\r\n".encode() + b"x" * 500)
    wait_for(lambda: jobs(web) and jobs(web)[0]["state"] == "uploading")
    s.close()
    wait_for(lambda: jobs(web)[0]["state"] == "failed")
    assert list(web.work.iterdir()) == []


def test_a_slow_upload_is_not_cut_by_the_whole_request_deadline(web):
    other = imp.Importer(web.lib.root, web.tmp / "imports2", popen=web.fakes, python="PY")
    srv = ss.StageServer(web.engine, web.lib, web.panel, port=0, token=TOKEN, importer=other, request_timeout=0.5)
    srv.import_timeout = 2.0
    srv.start()
    try:
        s = socket.create_connection(("127.0.0.1", srv.port))
        body = b"z" * 4000
        s.sendall(f"POST /api/library/import HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\nX-Token: {TOKEN}\r\nX-Filename: slow.mp4\r\n"
                  f"Content-Length: {len(body)}\r\n\r\n".encode())
        for i in range(0, len(body), 1000):                              # 1.2 s in total, each pause well inside the per-read limit
            s.sendall(body[i:i + 1000])
            time.sleep(0.3)
        s.settimeout(5)
        assert b" 200 " in s.recv(4096).split(b"\r\n")[0]
        s.close()
        wait_for(lambda: web.fakes.read == [body])
    finally:
        srv.stop()
        other.close()


def test_cancel_route(web):
    gate = threading.Event()
    web.fakes.script.append(dict(gate=gate))
    jid = post_video(web)[1]["job"]
    wait_for(lambda: jobs(web)[0]["state"] == "running")
    assert call(web, "POST", "/api/library/imports/cancel", json.dumps({"job": jid}).encode())[1]["ok"] is True
    wait_for(lambda: jobs(web)[0]["state"] == "cancelled")
    assert call(web, "POST", "/api/library/imports/cancel", json.dumps({"job": 999}).encode())[0] == 404
    assert call(web, "POST", "/api/library/imports/cancel", b"{bad")[0] == 400
    assert call(web, "POST", "/api/library/imports/cancel", b'{"job": "x"}')[0] == 400
    assert call(web, "GET", "/api/library/imports/cancel")[0] == 405


def test_the_json_body_cap_does_not_apply_to_uploads(web):
    big = b"q" * (ss.BODY_MAX + 5000)
    assert post_video(web, big)[0] == 200
    wait_for(lambda: web.fakes.read == [big])


def test_stopping_the_server_stops_the_importer(web):
    gate = threading.Event()
    web.fakes.script.append(dict(gate=gate))
    post_video(web)
    wait_for(lambda: web.fakes.procs)
    web.srv.stop()
    assert web.fakes.procs[0].killed.is_set()


FF = None
try:
    from loopkit.encode import find_ffmpeg
    FF = find_ffmpeg()
except Exception:                                                        # pragma: no cover
    FF = None


@pytest.mark.skipif(FF is None or not getattr(FF, "path", None), reason="no ffmpeg")
def test_end_to_end_a_real_video_becomes_library_clips(tmp_path):
    from stage import engine as se
    src = tmp_path / "synthetic.mp4"
    r = subprocess.run([FF.path, "-y", "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30:duration=3", "-pix_fmt", "yuv420p",
                        str(src)], capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    root = tmp_path / "lib"
    (root / "clips").mkdir(parents=True)
    lib = sl.Library(root)
    eng = se.Engine(root, tmp_path / "state", library=lib)
    panel = tmp_path / "panel"
    panel.mkdir()
    srv = ss.StageServer(eng, lib, panel, port=0, token=TOKEN)
    srv.start()
    try:
        w = types.SimpleNamespace(port=srv.port)
        s, out = call(w, "POST", "/api/library/import?name=Synthetic%20Test&tags=test&beats=4&bpm=120&closure=auto", src.read_bytes(),
                      {"X-Filename": "synthetic.mp4", "Content-Type": "application/octet-stream"})
        assert s == 200, out
        wait_for(lambda: jobs(w) and jobs(w)[0]["state"] in ("done", "failed"), timeout=240)
        j = jobs(w)[0]
        assert j["state"] == "done", j
        assert j["clips"]
        wait_for(lambda: call(w, "GET", "/api/library")[1]["total"] >= 1, timeout=60)
        clips = call(w, "GET", "/api/library")[1]["clips"]
        assert j["clips"][0] in {c["slug"] for c in clips}
        assert all("imported" in c["tags"] and "test" in c["tags"] for c in clips)
        assert list((tmp_path / "state" / "imports").iterdir()) == []
    finally:
        srv.stop()
        eng.close()
        lib.close()


@pytest.mark.skipif(FF is None or not getattr(FF, "path", None), reason="no ffmpeg")
def test_end_to_end_a_png_becomes_one_still_clip(tmp_path):
    import numpy as np
    from PIL import Image
    from stage import engine as se
    rgba = np.zeros((48, 64, 4), np.uint8)
    rgba[8:40, 16:48] = (255, 200, 40, 255)                     # an opaque square on a transparent field
    src = tmp_path / "sun.png"
    Image.fromarray(rgba, "RGBA").save(src)
    root = tmp_path / "lib"
    (root / "clips").mkdir(parents=True)
    lib = sl.Library(root)
    eng = se.Engine(root, tmp_path / "state", library=lib)
    panel = tmp_path / "panel"
    panel.mkdir()
    srv = ss.StageServer(eng, lib, panel, port=0, token=TOKEN)
    srv.start()
    try:
        w = types.SimpleNamespace(port=srv.port)
        s, out = call(w, "POST", "/api/library/import?name=Sun%20Disc&tags=test&beats=8,16&bpm=120", src.read_bytes(),
                      {"X-Filename": "sun.png", "Content-Type": "application/octet-stream"})
        assert s == 200, out
        wait_for(lambda: jobs(w) and jobs(w)[0]["state"] in ("done", "failed"), timeout=120)
        j = jobs(w)[0]
        assert j["state"] == "done", j
        assert len(j["clips"]) == 1                                  # a still is one clip, whatever lengths were asked
        wait_for(lambda: call(w, "GET", "/api/library")[1]["total"] >= 1, timeout=60)
        clips = {c["slug"]: c for c in call(w, "GET", "/api/library")[1]["clips"]}
        c = clips[j["clips"][0]]
        assert c["frames"] == 1 and c["beats"] == 8.0 and c["alpha"]   # the first length asked; transparency kept
        assert "imported" in c["tags"] and "test" in c["tags"]
        assert list((tmp_path / "state" / "imports").iterdir()) == []
    finally:
        srv.stop()
        eng.close()
        lib.close()


def _import_e2e(tmp_path, src, query):
    """Upload `src` through a real server and a real loopkit ingest; returns (job, {slug: clip})."""
    from stage import engine as se
    root = tmp_path / "lib"
    (root / "clips").mkdir(parents=True)
    lib = sl.Library(root)
    eng = se.Engine(root, tmp_path / "state", library=lib)
    panel = tmp_path / "panel"
    panel.mkdir()
    srv = ss.StageServer(eng, lib, panel, port=0, token=TOKEN)
    srv.start()
    try:
        w = types.SimpleNamespace(port=srv.port)
        s, out = call(w, "POST", "/api/library/import?" + query, src.read_bytes(),
                      {"X-Filename": src.name, "Content-Type": "application/octet-stream"})
        assert s == 200, out
        wait_for(lambda: jobs(w) and jobs(w)[0]["state"] in ("done", "failed"), timeout=240)
        j = jobs(w)[0]
        assert j["state"] == "done", j
        wait_for(lambda: call(w, "GET", "/api/library")[1]["total"] >= 1, timeout=60)
        clips = {c["slug"]: c for c in call(w, "GET", "/api/library")[1]["clips"]}
        assert list((tmp_path / "state" / "imports").iterdir()) == []
        return j, clips
    finally:
        srv.stop()
        eng.close()
        lib.close()


@pytest.mark.skipif(FF is None or not getattr(FF, "path", None), reason="no ffmpeg")
def test_end_to_end_a_still_gif_becomes_one_still_clip_with_its_transparency(tmp_path):
    from PIL import Image
    img = Image.new("P", (64, 48), 0)
    img.putpalette([0, 0, 0, 255, 200, 40] + [0] * 762)
    img.paste(1, (16, 8, 48, 40))
    src = tmp_path / "star.gif"
    img.save(src, transparency=0)
    j, clips = _import_e2e(tmp_path, src, "name=Star&beats=4&bpm=120")
    assert len(j["clips"]) == 1
    c = clips[j["clips"][0]]
    assert c["frames"] == 1 and c["alpha"]


@pytest.mark.skipif(FF is None or not getattr(FF, "path", None), reason="no ffmpeg")
def test_end_to_end_an_animated_gif_becomes_a_moving_clip(tmp_path):
    from PIL import Image
    frames = []
    for i in range(48):                                           # 2 s at 24 fps: a square sliding across
        f = Image.new("RGB", (64, 48), (0, 0, 0))
        f.paste((255, 120, 40), (i, 12, i + 16, 36))
        frames.append(f)
    src = tmp_path / "slide.gif"
    frames[0].save(src, save_all=True, append_images=frames[1:], duration=42, loop=0)
    j, clips = _import_e2e(tmp_path, src, "name=Slide&beats=4&bpm=120&closure=auto")
    assert j["clips"]
    assert all(clips[s]["frames"] > 1 for s in j["clips"])


# ------------------------------------------------------------------ where the file is from (origin, credit)

def test_origin_is_one_of_three_or_unknown():
    assert imp.parse_origin(None) is None and imp.parse_origin("") is None
    for o in ("made", "owned", "external"):
        assert imp.parse_origin(o) == o
    for bad in ("stolen", "MADE", "made ", "-rf"):
        with pytest.raises(ValueError, match="origin"):
            imp.parse_origin(bad)


def test_credit_is_cleaned_and_capped():
    assert imp.clean_credit(None) == "" and imp.clean_credit("  ") == ""
    assert imp.clean_credit(" https://example.org/x\n ") == "https://example.org/x"
    assert len(imp.clean_credit("y" * 999)) == 200


def test_a_job_passes_origin_and_credit_to_the_tool(mk):
    im = mk()
    jid, _ = upload(im, "x.mp4", origin="owned", credit="--library=/etc  by me")
    wait_for(lambda: im.fakes.procs)
    args = im.fakes.procs[0].args
    assert "--origin=owned" in args and "--credit=--library=/etc by me" in args
    assert not any(a == "--library=/etc" for a in args)                  # glued to its option, never its own argument


def test_a_job_without_origin_passes_none(mk):
    im = mk()
    upload(im, "x.mp4", credit="  ")
    wait_for(lambda: im.fakes.procs)
    args = im.fakes.procs[0].args
    assert not any(a.startswith(("--origin", "--credit")) for a in args)


def test_a_bad_origin_is_refused_before_a_job_exists(mk):
    im = mk()
    with pytest.raises(ValueError):
        im.begin("x.mp4", origin="stolen")
    assert im.jobs() == []


def test_the_upload_route_passes_origin_and_credit(web):
    s, out = post_video(web, query="?origin=made&credit=Ada%20%2F%20phone")
    assert s == 200, out
    wait_for(lambda: web.fakes.procs)
    args = web.fakes.procs[0].args
    assert "--origin=made" in args and "--credit=Ada / phone" in args


def test_the_upload_route_refuses_a_bad_origin(web):
    assert post_video(web, query="?origin=stolen")[0] == 400


# ------------------------------------------------------------------ vision events (opt-in, per import)

def test_vision_events_is_off_unless_named():
    assert imp.parse_vision(None) == "off" and imp.parse_vision("") == "off" and imp.parse_vision("off") == "off"
    assert imp.parse_vision("local") == "local" and imp.parse_vision("agy") == "agy"
    assert imp.parse_vision("both") == "both"
    for bad in ("cloud", "LOCAL ", "-rf", "on"):
        with pytest.raises(ValueError, match="vision"):
            imp.parse_vision(bad)


def test_a_job_passes_vision_events_to_the_tool_only_when_asked(mk):
    im = mk()
    upload(im, "a.mp4")
    upload(im, "b.mp4", vision_events="local")
    upload(im, "c.mp4", vision_events="agy", confirm_external="1")
    upload(im, "d.mp4", vision_events="both", confirm_external=True)
    wait_for(lambda: len(im.fakes.procs) >= 4)
    flags = [a[a.index("--vision-events") + 1] if "--vision-events" in a else None for a in (p.args for p in im.fakes.procs)]
    assert sorted(map(str, flags)) == ["None", "agy", "both", "local"]
    ext = [a for a in (p.args for p in im.fakes.procs) if "--vision-events" in a and a[a.index("--vision-events") + 1] in ("agy", "both")]
    assert len(ext) == 2 and all("--confirm-external" in a for a in ext)
    assert not any("--confirm-external" in p.args for p in im.fakes.procs if "local" not in p.args and "--vision-events" not in p.args)


def test_the_importer_refuses_agy_or_both_without_confirm_external(mk):
    im = mk()
    for v in ("agy", "both"):
        for c in (None, "", "no", False):
            with pytest.raises(ValueError, match="confirm_external"):
                upload(im, "a.mp4", vision_events=v, confirm_external=c)
    assert not im.fakes.procs
    upload(im, "ok.mp4", vision_events="local")                         # local needs none


def test_the_panel_offers_vision_events_off_by_default_and_says_agy_leaves_the_computer():
    js = (Path(__file__).resolve().parents[2] / "stage" / "panel" / "importer.js").read_text("utf-8")
    shared = (Path(__file__).resolve().parents[2] / "stage" / "panel" / "vision.js").read_text("utf-8")
    assert "vision_events" in js and "visionPicker()" in js                      # the picker starts at its default, off
    assert "initial = 'off'" in shared and "leave this computer" in shared


def test_upload_route_passes_vision_and_the_consent_gate(web):
    s, out = post_video(web, query="?name=a&vision_events=agy")
    assert s == 400 and "confirm_external" in out["error"]
    s, out = post_video(web, query="?name=a&vision_events=both&confirm_external=1")
    assert s == 200
    wait_for(lambda: web.fakes.procs)
    a = web.fakes.procs[0].args
    assert a[a.index("--vision-events") + 1] == "both" and "--confirm-external" in a


def test_keep_bpm_is_passed_through_only_when_asked(web):
    post_video(web, query="?name=a&vision_events=local")
    wait_for(lambda: web.fakes.procs)
    assert "--keep-bpm" not in web.fakes.procs[0].args                       # the default: the key points may set the tempo
    s, _ = post_video(web, query="?name=b&vision_events=local&keep_bpm=1")
    assert s == 200
    wait_for(lambda: len(web.fakes.procs) >= 2)
    assert "--keep-bpm" in web.fakes.procs[1].args
    assert call(web, "GET", "/api/library/imports")[1]["jobs"][0]["vision"] in ("local",)


def test_only_clip_lines_become_clip_names_not_indented_or_label_lines(mk):
    im = mk()
    im.fakes.script.append(dict(lines=[
        "note: vision events skipped for neon-1: timed out",
        "neon-1 beats=4 frames=48 fps=24 closure=exact seam_before=0.1 seam_after=0.0",
        "  vision neon-1: 5 key moments",
        "  uiup-whole: 3 points",
        "  tempo: kept your entered tempo",
        "tempo: 120 BPM",
        "neon-2 long frames=96 duration=4s fps=24 closure=exact",
        "",
        "error: something"]))
    jid, _ = upload(im, "Clip.mp4")
    wait_for(lambda: state(im, jid)["state"] == "done")
    assert state(im, jid)["clips"] == ["neon-1", "neon-2"]


def test_neon_is_for_pictures_and_only_when_asked(mk):
    im = mk()
    with pytest.raises(ValueError, match="neon is made from a picture"):
        upload(im, "a.mp4", neon="still")
    with pytest.raises(ValueError, match="neon must be"):
        upload(im, "a.png", neon="blink")


def test_neon_reaches_the_tool(web):
    s, _ = post_video(web, query="?name=a&neon=run", filename="a.png")
    assert s == 200
    wait_for(lambda: web.fakes.procs)
    assert "--neon=run" in web.fakes.procs[0].args
    s, _ = post_video(web, query="?name=b", filename="b.png")
    wait_for(lambda: len(web.fakes.procs) >= 2)
    assert not [x for x in web.fakes.procs[1].args if x.startswith("--neon")]
