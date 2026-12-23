"""stage.server: token, every route, static containment, limits, library routes, concurrency."""
import http.client
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import library as lk_lib  # noqa: E402
from loopkit import sidecar as lk_sc  # noqa: E402
from stage import engine as se  # noqa: E402
from stage import library as sl  # noqa: E402
from stage import server as ss  # noqa: E402
from stage.clock import Clock  # noqa: E402

FEATURES = ["level", "low", "mid", "high", "flux", "silence", "stale", "kick", "snare", "hat", "onset",
            "kick_n", "snare_n", "hat_n", "onset_n"] + [f"band{i}" for i in range(8)]
TOKEN = "test-token-123"
THUMB_BYTES = b"\xff\xd8thumb-bytes\xff\xd9"


class Analyzer:
    def features(self):
        return {k: 0.0 for k in FEATURES}


def make_clip(root, slug, beats=4, tags=(), thumb=True):
    p = lk_lib.clip_paths(root, slug)
    p.dir.mkdir(parents=True, exist_ok=True)
    p.video.write_bytes(b"not really a video")
    if thumb:
        p.thumbnail.write_bytes(THUMB_BYTES)
    cid = str(uuid.uuid4())
    data = lk_sc.new_sidecar(video=p.video_name, width=64, height=48, fps={"num": 24, "den": 1}, frames=int(beats * 12),
                             beats=beats, codec="hap", tags=list(tags), thumbnail=p.thumbnail_name if thumb else None,
                             id=cid, palette=["#112233"], provenance={"program": "loopkit.ingest", "source_name": None})
    lk_sc.save(p.sidecar, data)
    return cid


class Rig:
    pass


@pytest.fixture
def rig(tmp_path):
    r = Rig()
    r.tmp = tmp_path
    root = tmp_path / "lib"
    root.mkdir()
    r.ids = dict(neon=make_clip(root, "neon-city", 4, ["neon", "city"]), waves=make_clip(root, "ocean-waves", 8, ["water"]),
                 bare=make_clip(root, "no-thumb", 4, ["neon"], thumb=False))
    r.lib = sl.Library(root)
    r.lib.rescan()
    r.panel = tmp_path / "panel"
    r.panel.mkdir()
    (r.panel / "index.html").write_text("<html><script>const K='__STAGE_TOKEN__';</script></html>", "utf-8")
    (r.panel / "app.js").write_text("export const x = 1;", "utf-8")
    (r.panel / "notes.py").write_text("print('no')", "utf-8")
    (r.panel / "sub").mkdir()
    (r.panel / "sub" / "m.css").write_text("a{}", "utf-8")
    (tmp_path / "secret.json").write_text('{"secret": true}', "utf-8")
    t = [1000.0]

    def now():
        return t[0]
    r.now = t
    r.eng = se.Engine(root, tmp_path / "state", analyzer=Analyzer(), clock=Clock(now=now), now=now, library=r.lib)
    r.srv = ss.StageServer(r.eng, r.lib, r.panel, port=0, token=TOKEN)
    r.srv.start()
    r.port = r.srv.port
    r.base = f"http://127.0.0.1:{r.port}"
    yield r
    r.srv.stop()
    r.eng.close()
    r.lib.close()


def frame(r, n=1):
    for _ in range(n):
        r.now[0] += 1 / 60
        r.eng.frame(1 / 60)


def settle(r):
    """Let the engine's 100 ms structure rate limit pass."""
    r.now[0] += 0.11
    r.eng.frame(0.0)


def req(r, path, method="GET", body=None, token=True, headers=None, raw=False):
    """Returns (status, headers, body bytes or parsed json)."""
    url = r.base + path
    if token is True:
        h = {"X-Token": TOKEN}
    elif token:
        h = {"X-Token": token}
    else:
        h = {}
    h.update(headers or {})
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    rq = urllib.request.Request(url, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(rq, timeout=10) as resp:
            status, hd, payload = resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as e:
        status, hd, payload = e.code, e.headers, e.read()
    if raw:
        return status, hd, payload
    try:
        return status, hd, json.loads(payload)
    except ValueError:
        return status, hd, payload


def rawget(r, path, token=True):
    c = http.client.HTTPConnection("127.0.0.1", r.port, timeout=10)
    c.request("GET", path, headers={"X-Token": TOKEN} if token else {})
    resp = c.getresponse()
    out = resp.status, resp.read()
    c.close()
    return out


# ------------------------------------------------------------------ token

ROUTES = [("GET", "/"), ("GET", "/static/app.js"), ("GET", "/api/meta"), ("GET", "/api/structure"), ("GET", "/api/live"),
          ("POST", "/api/cmd"), ("GET", "/api/library"), ("GET", "/api/tags"), ("POST", "/api/library/rescan"),
          ("GET", "/api/library/status"), ("POST", "/api/library/user"), ("GET", "/thumb/abc"),
          ("GET", "/monitor/output.jpg"), ("GET", "/nope"), ("PUT", "/api/live")]


@pytest.mark.parametrize("method,path", ROUTES)
def test_missing_or_wrong_token_is_403_everywhere(rig, method, path):
    body = b"[]" if method == "POST" else None
    for tok in (False, "wrong", TOKEN + "x", ""):
        status, _, _ = req(rig, path, method, body=body, token=tok)
        assert status == 403, (path, tok)


def test_token_accepted_as_header_everywhere_and_query_or_cookie_only_for_pages(rig):
    assert req(rig, "/api/live")[0] == 200
    assert req(rig, "/api/live?k=" + TOKEN, token=False)[0] == 403
    assert req(rig, "/api/live", token=False, headers={"Cookie": "stage_token=" + TOKEN})[0] == 403
    assert req(rig, "/static/app.js?k=" + TOKEN, token=False, raw=True)[0] == 200
    assert req(rig, "/static/app.js", token=False, headers={"Cookie": "stage_token=" + rig.srv.page_token}, raw=True)[0] == 200
    assert req(rig, "/static/app.js", token=False, headers={"Cookie": "stage_token=" + TOKEN}, raw=True)[0] == 403
    assert req(rig, "/static/app.js?k=bad", token=False, raw=True)[0] == 403
    assert req(rig, "/static/app.js", token=False, headers={"Cookie": "stage_token=bad"}, raw=True)[0] == 403


def test_url_has_token_and_random_token_by_default(rig):
    assert rig.srv.url.endswith("?k=" + TOKEN) and str(rig.port) in rig.srv.url
    s2 = ss.StageServer(rig.eng, rig.lib, rig.panel, port=0)
    assert len(s2.token) >= 20 and s2.token != TOKEN


def test_default_binds_loopback(rig):
    assert rig.srv.host == "127.0.0.1"


# ------------------------------------------------------------------ panel and static

def test_index_has_token_substituted_and_sets_cookie(rig):
    status, hd, body = req(rig, "/", raw=True)
    assert status == 200 and f"const K='{TOKEN}'".encode() in body and b"__STAGE_TOKEN__" not in body
    assert hd["Content-Type"].startswith("text/html") and "charset" in hd["Content-Type"]
    assert "stage_token=" + rig.srv.page_token in hd["Set-Cookie"] and "HttpOnly" in hd["Set-Cookie"]
    assert TOKEN not in hd["Set-Cookie"]
    assert hd["X-Content-Type-Options"] == "nosniff"


def test_index_missing_gives_placeholder_page(rig):
    (rig.panel / "index.html").unlink()
    status, _, body = req(rig, "/", raw=True)
    assert status == 200 and b"not built yet" in body


def test_static_serves_allowed_types_only(rig):
    status, hd, body = req(rig, "/static/app.js", raw=True)
    assert status == 200 and body == b"export const x = 1;" and "javascript" in hd["Content-Type"]
    assert req(rig, "/static/sub/m.css", raw=True)[0] == 200
    assert req(rig, "/static/notes.py", raw=True)[0] == 404
    assert req(rig, "/static/missing.js", raw=True)[0] == 404
    assert req(rig, "/static/sub", raw=True)[0] == 404
    assert req(rig, "/static/", raw=True)[0] == 404


@pytest.mark.parametrize("path", [
    "/static/../secret.json", "/static/%2e%2e/secret.json", "/static/%2E%2E%2Fsecret.json", "/static/..%2fsecret.json",
    "/static/sub/../../secret.json", "/static/..%5csecret.json", "/static/..\\secret.json", "/static//secret.json",
    "/static/C:/Windows/win.ini", "/static/%2fetc/passwd", "/static/%00app.js", "/static/app.js%00.py",
    "/static/....//secret.json", "/static/%252e%252e/secret.json", "/static/sub/..%2f..%2fsecret.json",
])
def test_static_traversal_is_refused(rig, path):
    status, body = rawget(rig, path)
    assert status in (400, 404) and b"secret" not in body


def test_static_symlink_escape_is_refused(rig):
    link = rig.panel / "link.json"
    try:
        link.symlink_to(rig.tmp / "secret.json")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    status, body = rawget(rig, "/static/link.json")
    assert status == 404 and b"secret" not in body


# ------------------------------------------------------------------ api

def test_meta(rig):
    status, hd, m = req(rig, "/api/meta")
    assert status == 200
    assert {"blends", "effects", "selections", "drivers", "transitions", "units", "limits"} <= set(m)
    assert "glow" in m["effects"] and "luma" in m["selections"]
    assert set(m["drivers"]["kinds"]) == {"audio", "eq_band", "sidechain", "trigger", "lfo", "step", "clip", "macro", "transition", "breath"}
    assert m["drivers"]["transition_shapes"] == ["ramp", "peak"] and m["play_modes"][0] == "loop"
    assert m["drivers"]["kinds"]["trigger"]["kind"] == "trigger" and "kick" in m["drivers"]["trigger_sources"]
    assert m["units"] == ["now", "beat", "quarter", "half", "bar", "2bars", "4bars", "8bars", "phrase"] and "iris" in m["transitions"]
    assert m["limits"]["commands_per_post"] == 64 and m["limits"]["body_bytes"] == 256 * 1024


def test_structure_and_rev(rig):
    status, hd, s = req(rig, "/api/structure")
    assert status == 200 and s["comp"]["format"] == "stage-comp" and isinstance(s["revision"], int)
    rev = s["revision"]
    assert req(rig, f"/api/structure?rev={rev}")[2] == {"unchanged": True}
    assert req(rig, f"/api/structure?rev={rev - 1}")[2]["revision"] == rev
    assert req(rig, "/api/structure?rev=abc")[0] == 400
    req(rig, "/api/cmd", "POST", [dict(cmd="layer_set", layer=0, name="Zed")])
    frame(rig)
    settle(rig)
    s2 = req(rig, f"/api/structure?rev={rev}")[2]
    assert s2["revision"] > rev and s2["comp"]["layers"][0]["name"] == "Zed"
    assert req(rig, f"/api/structure?rev={s2['revision']}")[2] == {"unchanged": True}


def test_live_and_headers(rig):
    frame(rig, 3)
    status, hd, live = req(rig, "/api/live")
    assert status == 200 and live["revision"] == rig.eng.live()["revision"] and "clock" in live
    assert hd["Content-Type"] == "application/json; charset=utf-8"
    assert hd["Cache-Control"] == "no-store" and hd["X-Content-Type-Options"] == "nosniff"


def test_post_commands_are_queued_then_applied_by_frame(rig):
    status, _, out = req(rig, "/api/cmd", "POST", [dict(cmd="set", path="layer/0/opacity", value=0.3), dict(cmd="tap")])
    assert status == 200 and out["ok"] is True and len(out["ids"]) == 2 and out["ids"][0] < out["ids"][1]
    assert rig.eng.pending() == 2
    frame(rig)
    assert req(rig, "/api/live")[2]["values"]["layer/0/opacity"] == pytest.approx(0.3)
    req(rig, "/api/cmd", "POST", [dict(cmd="nonsense")])
    frame(rig)
    assert req(rig, "/api/live")[2]["errors"][-1]["cmd"] == "nonsense"


def test_post_limits_and_malformed(rig):
    ok = [dict(cmd="tap")] * 64
    assert req(rig, "/api/cmd", "POST", ok)[0] == 200
    s, _, b = req(rig, "/api/cmd", "POST", ok + [dict(cmd="tap")])
    assert s == 400 and "error" in b
    big = b"[" + b",".join([b'{"cmd":"tap","pad":"' + b"x" * 1000 + b'"}'] * 300) + b"]"
    assert len(big) > 256 * 1024
    assert req(rig, "/api/cmd", "POST", big)[0] == 413
    for bad in (b"{nope", b"", b'{"cmd":"tap"}', b'["tap"]', b"[1]", b'[{"x":1}]', b'[{"cmd":5}]', b"\xff\xfe"):
        s, _, b = req(rig, "/api/cmd", "POST", bad)
        assert s == 400 and isinstance(b, dict) and len(b["error"]) < 120, bad
    n = rig.eng.pending()
    req(rig, "/api/cmd", "POST", [])
    assert rig.eng.pending() == n


def test_post_without_length_is_rejected(rig):
    c = http.client.HTTPConnection("127.0.0.1", rig.port, timeout=10)
    c.putrequest("POST", "/api/cmd")
    c.putheader("X-Token", TOKEN)
    c.endheaders()
    resp = c.getresponse()
    assert resp.status in (400, 411)
    c.close()


def test_methods_and_unknown_routes(rig):
    assert req(rig, "/api/nope")[0] == 404
    assert req(rig, "/other")[0] == 404
    assert req(rig, "/api/cmd")[0] == 405
    assert req(rig, "/api/live", "POST", [])[0] == 405
    assert req(rig, "/api/live", "DELETE")[0] == 405
    assert req(rig, "/api/live", "PUT", b"x")[0] == 405
    s, hd, _ = req(rig, "/api/library/rescan")
    assert s == 405 and "POST" in hd["Allow"]


def test_handler_errors_become_500_without_killing_the_server(rig, monkeypatch):
    def boom():
        raise RuntimeError("secret internals")
    monkeypatch.setattr(rig.eng, "live", boom)
    s, _, b = req(rig, "/api/live")
    assert s == 500 and b == {"error": "internal error"}
    monkeypatch.undo()
    assert req(rig, "/api/live")[0] == 200


# ------------------------------------------------------------------ library

def test_library_search(rig):
    s, _, out = req(rig, "/api/library")
    assert s == 200 and out["total"] == 3 and len(out["clips"]) == 3
    assert {c["slug"] for c in out["clips"]} == {"neon-city", "ocean-waves", "no-thumb"}
    assert out["clips"][0]["id"] and "video" in out["clips"][0]
    assert [c["slug"] for c in req(rig, "/api/library?text=ocean")[2]["clips"]] == ["ocean-waves"]
    assert {c["slug"] for c in req(rig, "/api/library?tags=neon")[2]["clips"]} == {"neon-city", "no-thumb"}
    assert [c["slug"] for c in req(rig, "/api/library?tags=neon,city")[2]["clips"]] == ["neon-city"]
    assert [c["slug"] for c in req(rig, "/api/library?beats=8")[2]["clips"]] == ["ocean-waves"]
    assert req(rig, "/api/library?source=loopkit.ingest")[2]["total"] == 3
    assert req(rig, "/api/library?source=nobody")[2]["total"] == 0
    assert [c["slug"] for c in req(rig, "/api/library?order=name")[2]["clips"]] == ["neon-city", "no-thumb", "ocean-waves"]


def test_library_paging_and_clamps(rig):
    p1 = req(rig, "/api/library?order=name&limit=2")[2]
    assert len(p1["clips"]) == 2 and p1["total"] == 3
    p2 = req(rig, "/api/library?order=name&limit=2&offset=2")[2]
    assert [c["slug"] for c in p2["clips"]] == ["ocean-waves"] and p2["total"] == 3
    assert len(req(rig, "/api/library?limit=0")[2]["clips"]) == 1            # clamped up to 1
    assert len(req(rig, "/api/library?limit=-5")[2]["clips"]) == 1
    assert len(req(rig, "/api/library?limit=999999")[2]["clips"]) == 3       # clamped down to 500
    assert req(rig, "/api/library?offset=-4")[0] == 200


@pytest.mark.parametrize("q", ["limit=abc", "offset=x", "beats=abc", "beats=nan", "order=sideways", "limit=1e999"])
def test_library_bad_params_are_400(rig, q):
    assert req(rig, "/api/library?" + q)[0] == 400


def test_library_clamp_value_reaches_search(rig, monkeypatch):
    seen = {}
    real = rig.lib.search

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)
    monkeypatch.setattr(rig.lib, "search", spy)
    req(rig, "/api/library?limit=100000")
    assert seen["limit"] == 500


def test_tags_and_user_data(rig):
    s, _, tags = req(rig, "/api/tags")
    assert s == 200 and tags["neon"] == 2 and tags["water"] == 1
    cid = rig.ids["waves"]
    s, _, out = req(rig, "/api/library/user", "POST", dict(clip_id=cid, stars=4, add_tags=["Mine"], color="red"))
    assert s == 200 and out["clip"]["stars"] == 4 and "mine" in out["clip"]["tags"] and out["clip"]["color"] == "red"
    assert req(rig, "/api/tags")[2]["mine"] == 1
    assert [c["slug"] for c in req(rig, "/api/library?tags=mine")[2]["clips"]] == ["ocean-waves"]
    s, _, out = req(rig, "/api/library/user", "POST", dict(clip_id=cid, remove_tags=["mine"]))
    assert s == 200 and "mine" not in out["clip"]["tags"]
    assert req(rig, "/api/library/user", "POST", dict(clip_id=cid, stars=99))[0] == 400
    assert req(rig, "/api/library/user", "POST", dict(clip_id=cid, color="plaid"))[0] == 400
    assert req(rig, "/api/library/user", "POST", dict(clip_id=cid, add_tags="notalist"))[0] == 400
    assert req(rig, "/api/library/user", "POST", dict(clip_id="missing", stars=1))[0] == 404
    assert req(rig, "/api/library/user", "POST", dict(stars=1))[0] == 400
    assert req(rig, "/api/library/user", "POST", [1])[0] == 400
    assert req(rig, "/api/library/user", "POST", b"{bad")[0] == 400


def test_rescan_runs_in_background_and_reports_status(rig):
    make_clip(rig.lib.root, "fresh-clip", 2)
    s, _, out = req(rig, "/api/library/rescan", "POST", b"")
    assert s == 200 and out["ok"] is True
    for _ in range(100):
        st = req(rig, "/api/library/status")[2]
        if not st["running"]:
            break
        time.sleep(0.05)
    assert st["running"] is False and st["result"]["added"] == 1 and st["error"] is None
    assert req(rig, "/api/library")[2]["total"] == 4


def test_status_before_any_rescan(rig):
    st = req(rig, "/api/library/status")[2]
    assert st["running"] is False and st["result"] is None


def test_thumb(rig):
    s, hd, body = req(rig, "/thumb/" + rig.ids["neon"], raw=True)
    assert s == 200 and body == THUMB_BYTES and hd["Content-Type"] == "image/jpeg"
    assert "max-age" in hd["Cache-Control"] and hd["X-Content-Type-Options"] == "nosniff"
    assert req(rig, "/thumb/" + rig.ids["bare"])[0] == 404
    assert req(rig, "/thumb/" + str(uuid.uuid4()))[0] == 404
    for bad in ("..", "%2e%2e", "a/b", "a%2fb", "x" * 100, "bad%20id", "%00", ".."):
        assert rawget(rig, "/thumb/" + bad)[0] in (400, 404), bad


def test_monitor(rig):
    assert req(rig, "/monitor/output.jpg")[0] == 404
    frames = {"output": b"\xff\xd8out\xff\xd9", "preview": None}
    rig.eng.monitor_jpeg = lambda name: frames.get(name)
    s, hd, body = req(rig, "/monitor/output.jpg", raw=True)
    assert s == 200 and body == frames["output"] and hd["Content-Type"] == "image/jpeg" and hd["Cache-Control"] == "no-store"
    assert req(rig, "/monitor/preview.jpg")[0] == 404
    assert req(rig, "/monitor/other.jpg")[0] == 404
    assert req(rig, "/monitor/output.png")[0] == 404
    rig.eng.monitor_jpeg = lambda name: (_ for _ in ()).throw(RuntimeError("x"))
    assert req(rig, "/monitor/output.jpg")[0] in (404, 500)


# ------------------------------------------------------------------ concurrency and lifecycle

def test_concurrent_live_requests_while_frames_run(rig):
    stop = time.time() + 1.0
    bad, counts = [], []

    def reader():
        n = 0
        while time.time() < stop:
            s, _, b = req(rig, "/api/live")
            if s != 200 or "clock" not in b:
                bad.append((s, b))
            n += 1
        counts.append(n)

    def renderer():
        while time.time() < stop:
            req(rig, "/api/cmd", "POST", [dict(cmd="set", path="comp/macro0", value=0.5)])
            frame(rig)
            time.sleep(0.003)

    ts = [threading.Thread(target=reader) for _ in range(4)] + [threading.Thread(target=renderer)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert bad == [] and sum(counts) > 20


def test_stop_releases_the_port(rig):
    rig.srv.stop()
    rig.srv.stop()                                               # idempotent
    with pytest.raises(OSError):
        urllib.request.urlopen(rig.base + "/api/live?k=" + TOKEN, timeout=2)


# ------------------------------------------------------------------ cross-origin, cookie, DNS rebinding (finding 5)

def raw(r, method, path, headers=None, body=None, server=None):
    """One request with exactly these headers (no automatic Host or token). Returns (status, body bytes)."""
    port = (server or r.srv).port
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = dict(headers or {})
    if body is not None:
        h.setdefault("Content-Length", str(len(body)))
    c.request(method, path, body=body, headers=h)
    resp = c.getresponse()
    out = resp.status, resp.read()
    c.close()
    return out


def hostport(r):
    return f"127.0.0.1:{r.port}"


def test_cookie_only_post_with_a_foreign_origin_queues_nothing(rig):
    n = rig.eng.pending()
    s, _ = raw(rig, "POST", "/api/cmd", {"Host": hostport(rig), "Origin": "http://evil.example", "Cookie": "stage_token=" + TOKEN},
               b'[{"cmd":"tap"}]')
    assert s == 403 and rig.eng.pending() == n


@pytest.mark.parametrize("how", ["cookie", "query"])
def test_post_needs_the_header_even_with_a_valid_cookie_or_query_token(rig, how):
    n = rig.eng.pending()
    h = {"Host": hostport(rig)}
    path = "/api/cmd"
    if how == "cookie":
        h["Cookie"] = "stage_token=" + TOKEN
    else:
        path += "?k=" + TOKEN
    assert raw(rig, "POST", path, h, b'[{"cmd":"tap"}]')[0] == 403
    assert rig.eng.pending() == n
    assert raw(rig, "POST", path, dict(h, **{"X-Token": TOKEN}), b'[{"cmd":"tap"}]')[0] == 200


@pytest.mark.parametrize("path", ["/api/live", "/api/meta", "/api/structure", "/api/library", "/api/tags", "/api/library/status"])
def test_api_get_routes_need_the_header_not_cookie_or_query(rig, path):
    h = {"Host": hostport(rig)}
    sep = "&" if "?" in path else "?"
    assert raw(rig, "GET", path + sep + "k=" + TOKEN, h)[0] == 403
    assert raw(rig, "GET", path, dict(h, Cookie="stage_token=" + TOKEN))[0] == 403
    assert raw(rig, "GET", path, dict(h, **{"X-Token": TOKEN}))[0] == 200


def test_page_static_thumb_and_monitor_accept_cookie_and_query(rig):
    rig.eng.monitor_jpeg = lambda name: b"\xff\xd8x\xff\xd9"
    h = {"Host": hostport(rig)}
    cookie = "stage_token=" + rig.srv.page_token
    assert raw(rig, "GET", "/?k=" + TOKEN, h)[0] == 302                       # the page moves the link's token out of the address
    for path in ("/", "/static/app.js", "/thumb/" + rig.ids["neon"], "/monitor/output.jpg"):
        if path != "/":
            assert raw(rig, "GET", path + "?k=" + TOKEN, h)[0] == 200, path
        assert raw(rig, "GET", path, dict(h, Cookie=cookie))[0] == 200, path
        assert raw(rig, "GET", path, dict(h, **{"X-Token": TOKEN}))[0] == 200, path
        assert raw(rig, "GET", path + "?k=wrong", h)[0] == 403, path
        assert raw(rig, "GET", path, h)[0] == 403, path


def test_a_foreign_origin_is_refused_even_with_the_right_token(rig):
    good = {"Host": hostport(rig), "X-Token": TOKEN}
    for origin in ("http://evil.example", "http://evil.example:%d" % rig.port, "null", "https://127.0.0.1:%d" % rig.port,
                   "http://127.0.0.1:%d" % (rig.port + 1), "http://127.0.0.1", "http://localhost:%d.evil.example" % rig.port, ""):
        assert raw(rig, "GET", "/api/live", dict(good, Origin=origin))[0] == 403, origin
        assert raw(rig, "POST", "/api/cmd", dict(good, Origin=origin), b"[]")[0] == 403, origin
    assert raw(rig, "GET", "/?k=" + TOKEN, {"Host": hostport(rig), "Origin": "http://evil.example"})[0] == 403


def test_the_servers_own_origin_is_accepted(rig):
    for origin in (f"http://127.0.0.1:{rig.port}", f"http://localhost:{rig.port}"):
        h = {"Host": hostport(rig), "X-Token": TOKEN, "Origin": origin}
        assert raw(rig, "GET", "/api/live", h)[0] == 200, origin
        assert raw(rig, "POST", "/api/cmd", h, b"[]")[0] == 200, origin


def test_a_host_header_that_is_not_ours_is_refused_dns_rebinding(rig):
    for host in ("evil.example", f"evil.example:{rig.port}", "127.0.0.1.evil.example", "169.254.1.1:%d" % rig.port,
                 "192.168.77.77:%d" % rig.port):
        assert raw(rig, "GET", "/api/live", {"Host": host, "X-Token": TOKEN})[0] == 403, host
        assert raw(rig, "GET", "/?k=" + TOKEN, {"Host": host})[0] == 403, host
    for host in (f"127.0.0.1:{rig.port}", f"localhost:{rig.port}", "LOCALHOST", "127.0.0.1"):
        assert raw(rig, "GET", "/api/live", {"Host": host, "X-Token": TOKEN})[0] == 200, host


def test_bound_to_all_interfaces_accepts_this_machines_lan_addresses_only(rig):
    srv = ss.StageServer(rig.eng, rig.lib, rig.panel, host="0.0.0.0", port=0, token=TOKEN, warn=lambda *a: None)
    srv.start()
    try:
        lan = [a for a in srv.allowed_hosts() if a not in ("127.0.0.1", "localhost")]
        for host in ["127.0.0.1", "localhost"] + lan:
            assert raw(rig, "GET", "/api/live", {"Host": f"{host}:{srv.port}", "X-Token": TOKEN}, server=srv)[0] == 200, host
        assert raw(rig, "GET", "/api/live", {"Host": f"evil.example:{srv.port}", "X-Token": TOKEN}, server=srv)[0] == 403
        if lan:
            ok = {"Host": f"{lan[0]}:{srv.port}", "X-Token": TOKEN, "Origin": f"http://{lan[0]}:{srv.port}"}
            assert raw(rig, "GET", "/api/live", ok, server=srv)[0] == 200
    finally:
        srv.stop()


def test_loopback_server_does_not_accept_a_lan_host(rig):
    assert set(rig.srv.allowed_hosts()) == {"127.0.0.1", "localhost"}


def test_non_loopback_binding_prints_a_two_line_warning(rig):
    lines = []
    srv = ss.StageServer(rig.eng, rig.lib, rig.panel, host="0.0.0.0", port=0, token=TOKEN, warn=lines.append)
    srv.start()
    srv.stop()
    assert len(lines) == 2
    assert "anyone on the network" in lines[0] and "unencrypted" in lines[1]
    quiet = []
    s2 = ss.StageServer(rig.eng, rig.lib, rig.panel, host="127.0.0.1", port=0, token=TOKEN, warn=quiet.append)
    s2.start()
    s2.stop()
    assert quiet == []


def test_a_second_server_cannot_take_a_port_that_is_in_use(rig):
    s2 = ss.StageServer(rig.eng, rig.lib, rig.panel, port=rig.port, token=TOKEN)
    with pytest.raises(OSError):
        s2.start()
    assert req(rig, "/api/live")[0] == 200


# ------------------------------------------------------------------ timeouts and the connection cap (finding 4)

def server(rig, **kw):
    srv = ss.StageServer(rig.eng, rig.lib, rig.panel, port=0, token=TOKEN, **kw)
    srv.start()
    return srv


def recv_until_closed(sock, limit=5.0):
    """Bytes until the peer closes (b'' ends it). Raises socket.timeout when it did not close in time."""
    import socket
    sock.settimeout(limit)
    out = b""
    while True:
        try:
            chunk = sock.recv(4096)
        except ConnectionError:
            return out
        if not chunk:
            return out
        out += chunk


def test_the_handler_has_a_10_second_socket_timeout_by_default():
    assert ss._Handler.timeout == 10 and ss.MAX_CONNECTIONS == 32


def test_an_idle_connection_is_dropped_after_the_timeout(rig):
    import socket
    srv = server(rig, request_timeout=0.4)
    try:
        s = socket.create_connection(("127.0.0.1", srv.port))
        t0 = time.time()
        assert recv_until_closed(s) == b"" and 0.3 < time.time() - t0 < 3.0
        s.close()
    finally:
        srv.stop()


def test_a_post_that_promises_a_body_and_never_sends_it_is_dropped(rig):
    import socket
    srv = server(rig, request_timeout=0.4)
    try:
        n = rig.eng.pending()
        s = socket.create_connection(("127.0.0.1", srv.port))
        s.sendall((f"POST /api/cmd HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\nX-Token: {TOKEN}\r\nContent-Length: 500\r\n\r\n"
                   '[{"cmd":"tap"}').encode())
        t0 = time.time()
        recv_until_closed(s)
        assert time.time() - t0 < 3.0 and rig.eng.pending() == n
        s.close()
        assert req(rig, "/api/live")[0] == 200
    finally:
        srv.stop()


def test_connections_beyond_the_cap_are_refused_at_once_and_service_resumes(rig):
    import socket
    srv = server(rig, request_timeout=8.0)
    held = []
    try:
        for _ in range(ss.MAX_CONNECTIONS):
            held.append(socket.create_connection(("127.0.0.1", srv.port)))
        time.sleep(0.3)
        extra = socket.create_connection(("127.0.0.1", srv.port))
        t0 = time.time()
        try:
            extra.sendall(f"GET /api/live HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\nX-Token: {TOKEN}\r\n\r\n".encode())
        except OSError:
            pass
        data = recv_until_closed(extra, limit=3.0)
        assert time.time() - t0 < 2.0 and (data == b"" or data.startswith(b"HTTP/1.1 503") or data.startswith(b"HTTP/1.0 503"))
        extra.close()
        for s in held[:5]:
            s.close()
        time.sleep(0.5)
        ok = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        ok.request("GET", "/api/live", headers={"X-Token": TOKEN})
        assert ok.getresponse().status == 200
        ok.close()
    finally:
        for s in held:
            s.close()
        srv.stop()


# ------------------------------------------------------------------ second review (neon): H6, M1, M2, M3, L2, L3

def test_h6_a_slow_drip_client_is_cut_off_by_a_deadline_for_the_whole_request(rig):
    import socket
    srv = server(rig, request_timeout=1.0)
    try:
        s = socket.create_connection(("127.0.0.1", srv.port))
        t0 = time.time()
        s.settimeout(5)
        closed = False
        try:
            s.sendall(b"GET /api/live HTTP/1.1\r\nX-Slow: ")
            while time.time() - t0 < 6:
                time.sleep(0.3)                                     # a byte every 0.3 s: each read is well inside 1 s
                s.sendall(b"a")
        except OSError:
            closed = True
        assert closed and time.time() - t0 < 3.5, time.time() - t0
        s.close()
    finally:
        srv.stop()


@pytest.mark.parametrize("path, code", [("/api/live", 405), ("/api/nothing", 404), ("/", 405)])
def test_a_refused_post_with_a_body_still_gets_its_answer(rig, path, code):
    """Closing with an unread body resets the connection, and a client that has not read the answer by then never sees it."""
    import socket
    with socket.create_connection(("127.0.0.1", rig.port), timeout=5) as s:
        s.sendall(f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{rig.port}\r\nX-Token: {TOKEN}\r\nContent-Length: 2\r\n\r\n".encode())
        time.sleep(0.03)                                            # the body in a packet of its own, as urllib and browsers send it
        s.sendall(b"{}")
        time.sleep(0.4)
        assert f" {code} ".encode() in s.recv(65536).split(b"\r\n")[0]


def test_h6_an_unauthenticated_post_is_answered_without_draining_megabytes(rig):
    import socket
    s = socket.create_connection(("127.0.0.1", rig.port))
    s.sendall((f"POST /api/cmd HTTP/1.1\r\nHost: 127.0.0.1:{rig.port}\r\nContent-Length: 4000000\r\n\r\n").encode() + b"x" * 100)
    t0 = time.time()
    data = recv_until_closed(s, limit=3.0)
    assert data.startswith(b"HTTP/1.") and b" 403 " in data.split(b"\r\n")[0] and time.time() - t0 < 1.5
    s.close()


def test_h6_the_machines_own_connections_keep_a_reserved_share_of_the_slots(rig):
    import socket
    lan = [a for a in ss._lan_addresses() if not a.startswith("169.254.")]
    if not lan:
        pytest.skip("no LAN address on this machine")
    srv = ss.StageServer(rig.eng, rig.lib, rig.panel, host="0.0.0.0", port=0, token=TOKEN, max_connections=8,
                         request_timeout=8.0, warn=lambda *a: None)
    srv.start()
    held = []
    try:
        for _ in range(6):                                          # 8 slots, 2 reserved for 127.0.0.1
            held.append(socket.create_connection((lan[0], srv.port)))
        time.sleep(0.3)
        extra = socket.create_connection((lan[0], srv.port))
        extra.sendall(f"GET /api/live HTTP/1.1\r\nHost: {lan[0]}:{srv.port}\r\nX-Token: {TOKEN}\r\n\r\n".encode())
        data = recv_until_closed(extra, limit=3.0)
        assert data == b"" or b" 503 " in data.split(b"\r\n")[0]
        extra.close()
        status, _ = raw(rig, "GET", "/api/live", {"Host": f"127.0.0.1:{srv.port}", "X-Token": TOKEN}, server=srv)
        assert status == 200
    finally:
        for h in held:
            h.close()
        srv.stop()


def test_m1_the_cookie_is_not_the_api_token_and_the_page_redirects_off_the_query_token(rig):
    h = {"Host": hostport(rig)}
    c = http.client.HTTPConnection("127.0.0.1", rig.port, timeout=5)
    c.request("GET", "/?k=" + TOKEN, headers=h)
    r = c.getresponse()
    r.read()
    assert r.status == 302 and r.getheader("Location") == "/"
    cookie = r.getheader("Set-Cookie")
    assert "stage_token=" in cookie and "HttpOnly" in cookie and "SameSite=Strict" in cookie
    value = cookie.split("stage_token=")[1].split(";")[0]
    assert value and value != TOKEN
    c.close()
    assert raw(rig, "GET", "/", dict(h, Cookie="stage_token=" + value))[0] == 200
    assert raw(rig, "GET", "/api/live", dict(h, **{"X-Token": value}))[0] == 403          # the cookie never opens the API
    assert raw(rig, "GET", "/api/live", dict(h, Cookie="stage_token=" + value))[0] == 403
    assert raw(rig, "POST", "/api/cmd", dict(h, **{"X-Token": value}), b"[]")[0] == 403
    assert raw(rig, "GET", "/static/app.js", dict(h, Cookie="stage_token=" + value))[0] == 200
    assert raw(rig, "GET", "/static/app.js?k=" + TOKEN, h)[0] == 200                      # the link's token still works for pages
    assert raw(rig, "GET", "/", dict(h, Cookie="stage_token=" + TOKEN))[0] == 403          # and the real token is not a cookie value


def test_m1_security_headers_on_every_kind_of_answer(rig):
    h = {"Host": hostport(rig), "X-Token": TOKEN}
    for path in ("/", "/static/app.js", "/api/live", "/api/nope"):
        c = http.client.HTTPConnection("127.0.0.1", rig.port, timeout=5)
        c.request("GET", path, headers=h)
        r = c.getresponse()
        r.read()
        assert r.getheader("Referrer-Policy") == "no-referrer", path
        assert r.getheader("X-Frame-Options") == "DENY", path
        csp = r.getheader("Content-Security-Policy")
        assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp and "blob:" in csp and "script-src 'self'" in csp
        c.close()
    c = http.client.HTTPConnection("127.0.0.1", rig.port, timeout=5)
    c.request("GET", "/api/live", headers={"Host": hostport(rig)})
    r = c.getresponse()
    r.read()
    assert r.status == 403 and r.getheader("X-Frame-Options") == "DENY"
    c.close()


def test_m2_ipv6_literals_in_host_headers_are_understood(rig):
    s6 = ss.StageServer(rig.eng, rig.lib, rig.panel, host="::1", port=8770, token=TOKEN, warn=lambda *a: None)
    assert s6._split_host("[::1]:8770") == ("::1", 8770)
    assert s6._split_host("[::1]") == ("::1", None)
    assert s6._split_host("[::1]:xx") == (None, None)
    assert s6.host_ok("[::1]:8770") and s6.host_ok("[::1]") and not s6.host_ok("[::2]:8770") and not s6.host_ok("evil:8770")
    assert s6.origin_ok("http://[::1]:8770") and not s6.origin_ok("http://[::2]:8770")


def test_m2_a_new_lan_address_is_accepted_after_a_refresh_on_a_host_miss(rig, monkeypatch):
    addrs = [["10.1.1.5"]]
    monkeypatch.setattr(ss, "_lan_addresses", lambda: list(addrs[0]))
    srv = ss.StageServer(rig.eng, rig.lib, rig.panel, host="0.0.0.0", port=0, token=TOKEN, warn=lambda *a: None)
    srv.start()
    try:
        srv.lan_refresh_every = 0.0
        ok = {"X-Token": TOKEN}
        assert raw(rig, "GET", "/api/live", dict(ok, Host=f"10.9.9.9:{srv.port}"), server=srv)[0] == 403
        addrs[0] = ["10.1.1.5", "10.9.9.9"]                         # joined another network
        assert raw(rig, "GET", "/api/live", dict(ok, Host=f"10.9.9.9:{srv.port}"), server=srv)[0] == 200
        srv.lan_refresh_every = 3600.0
        addrs[0] = ["10.1.1.5", "10.9.9.9", "10.7.7.7"]
        assert raw(rig, "GET", "/api/live", dict(ok, Host=f"10.7.7.7:{srv.port}"), server=srv)[0] == 403   # refresh is rate limited
    finally:
        srv.stop()


def test_m3_a_client_without_the_current_revision_triggers_a_fresh_build(rig):
    req(rig, "/api/cmd", "POST", [dict(cmd="set", path="comp/master", value=0.2)])
    frame(rig)
    settle(rig)
    rev = rig.eng.structure()[0]
    s, _, out = req(rig, "/api/structure")                           # a new panel
    assert out["comp"]["params"]["master"]["base"] == pytest.approx(1.0)       # this answer may be stale ...
    settle(rig)
    s, _, out2 = req(rig, "/api/structure")
    assert out2["revision"] > rev and out2["comp"]["params"]["master"]["base"] == pytest.approx(0.2)   # ... the next one is not
    assert req(rig, f"/api/structure?rev={out2['revision']}")[2] == {"unchanged": True}
    settle(rig)
    assert rig.eng.structure()[0] == out2["revision"]


def test_l2_the_library_total_uses_a_count_not_every_record(rig, monkeypatch):
    def boom(*a, **k):
        if k.get("limit", 0) > 1000:
            raise AssertionError("total must not read every record")
        return real(*a, **k)
    real = rig.lib.search
    monkeypatch.setattr(rig.lib, "search", boom)
    s, _, out = req(rig, "/api/library?limit=1&order=name")
    assert s == 200 and out["total"] == 3 and len(out["clips"]) == 1
    s, _, out = req(rig, "/api/library?limit=1&order=name&tags=neon")
    assert out["total"] == 2


def test_l3_head_is_answered_like_get_without_a_body(rig):
    h = {"Host": hostport(rig), "X-Token": TOKEN}
    c = http.client.HTTPConnection("127.0.0.1", rig.port, timeout=5)
    c.request("HEAD", "/api/live", headers=h)
    r = c.getresponse()
    assert r.status == 200 and r.read() == b"" and int(r.getheader("Content-Length")) > 10
    c.close()
    assert raw(rig, "HEAD", "/api/cmd", h)[0] == 405


def test_a_finished_rescan_asks_the_engine_to_refresh_clip_paths(rig):
    calls = []
    rig.eng.refresh_paths = lambda: calls.append(1)
    req(rig, "/api/library/rescan", "POST", b"")
    for _ in range(100):
        if not req(rig, "/api/library/status")[2]["running"]:
            break
        time.sleep(0.05)
    assert calls == [1]


# ------------------------------------------------------------------ timeline route

def test_timeline_route_full_unchanged_and_bad_rev(rig):
    status, hd, t = req(rig, "/api/timeline")
    assert status == 200 and set(t) == {"revision", "arrangement"} and t["arrangement"]["format"] == "stage-arrangement"
    assert t["arrangement"]["blocks"] == [] and isinstance(t["revision"], int)
    rev = t["revision"]
    assert req(rig, f"/api/timeline?rev={rev}")[2] == {"unchanged": True}
    assert req(rig, f"/api/timeline?rev={rev - 1}")[2]["revision"] == rev
    assert req(rig, "/api/timeline?rev=abc")[0] == 400
    assert req(rig, "/api/timeline?rev=")[2]["revision"] == rev
    req(rig, "/api/cmd", "POST", [dict(cmd="tl_add", kind="marker", beat=8, name="Drop")])
    frame(rig)
    settle(rig)
    t2 = req(rig, f"/api/timeline?rev={rev}")[2]
    assert t2["revision"] > rev and t2["arrangement"]["markers"][0]["name"] == "Drop"
    assert req(rig, f"/api/timeline?rev={t2['revision']}")[2] == {"unchanged": True}
    assert req(rig, "/api/live")[2]["timeline"]["revision"] == t2["revision"]


def test_timeline_route_needs_the_token_header(rig):
    assert req(rig, "/api/timeline", token=False)[0] == 403
    assert req(rig, "/api/timeline", token="wrong")[0] == 403
    assert req(rig, "/api/timeline?k=" + TOKEN, token=False)[0] == 403


# ------------------------------------------------------------------ assistant routes (fake back end, no AI service)

ASSISTANT_ROUTES = [("GET", "/api/assistant"), ("POST", "/api/assistant/ask"), ("POST", "/api/assistant/apply"),
                    ("POST", "/api/assistant/stop"), ("POST", "/api/assistant/settings")]


def _answer(**kw):
    d = dict(mode="suggest", say="Dimmed it.", steps=["lower opacity"], commands=[], highlight=[])
    d.update(kw)
    return json.dumps(d)


class ARig:
    pass


@pytest.fixture
def arig(rig):
    from stage import assistant as sa
    from stage import assistant_backends as sb
    a = ARig()
    a.rig, a.eng, a.now = rig, rig.eng, rig.now
    a.backend = sb.FakeBackend([_answer(commands=[dict(cmd="set", path="layer/0/opacity", value=0.25)])])
    a.assistant = sa.Assistant(rig.eng, rig.lib, a.backend, now=lambda: rig.now[0], poll=False)
    a.srv = ss.StageServer(rig.eng, rig.lib, rig.panel, port=0, token=TOKEN, assistant=a.assistant)
    a.srv.start()
    a.port, a.base = a.srv.port, f"http://127.0.0.1:{a.srv.port}"
    yield a
    a.srv.stop()
    a.assistant.close()


def areq(a, path, method="GET", body=None, **kw):
    return req(a, path, method, body, **kw)


def awaited(a, i, secs=5.0):
    end = time.time() + secs
    while time.time() < end:
        s, _, out = areq(a, "/api/assistant")
        e = next((x for x in out["conversation"] if x["id"] == i), None)
        if e and e["status"] != "thinking":
            return e
        time.sleep(0.02)
    raise AssertionError("the answer never arrived")


def enable(a):
    s, _, out = areq(a, "/api/assistant/settings", "POST", {"enabled": True, "backend": "fake"})
    assert s == 200 and out["ok"] is True and out["state"]["enabled"] is True
    return out


@pytest.mark.parametrize("method,path", ASSISTANT_ROUTES)
def test_assistant_routes_need_the_x_token_header(arig, method, path):
    body = b"{}" if method == "POST" else None
    assert areq(arig, path, method, body, token=False)[0] == 403
    assert areq(arig, path, method, body, token="wrong")[0] == 403
    assert areq(arig, path + "?k=" + TOKEN, method, body, token=False)[0] == 403          # the link's token is for pages only
    s, _ = raw(arig, method, path, {"Host": f"127.0.0.1:{arig.port}", "Cookie": "stage_token=" + arig.srv.page_token}, body)
    assert s == 403                                                                         # the page cookie never opens the API


@pytest.mark.parametrize("method,path", ASSISTANT_ROUTES)
def test_assistant_routes_refuse_a_foreign_origin_even_with_the_token(arig, method, path):
    s, _ = raw(arig, method, path, {"Host": f"127.0.0.1:{arig.port}", "Origin": "http://evil.example", "X-Token": TOKEN},
               b"{}" if method == "POST" else None)
    assert s == 403


@pytest.mark.parametrize("method,path", ASSISTANT_ROUTES)
def test_without_an_assistant_the_routes_say_so(rig, method, path):
    s, _, out = req(rig, path, method, b"{}" if method == "POST" else None)
    assert s == 404 and "assistant" in out["error"]


def test_assistant_methods(arig):
    assert areq(arig, "/api/assistant", "POST", b"{}")[0] == 405
    assert areq(arig, "/api/assistant/ask")[0] == 405
    assert areq(arig, "/api/assistant/apply")[0] == 405
    assert areq(arig, "/api/assistant/stop")[0] == 405
    assert areq(arig, "/api/assistant/settings")[0] == 405


def test_state_when_off(arig):
    s, h, out = areq(arig, "/api/assistant")
    assert s == 200 and out["enabled"] is False and out["conversation"] == [] and out["busy"] is False
    assert "sent" in out["notice"] and out["backend"] == "fake"
    assert {"name", "label", "available"} <= set(out["backends"][0])
    assert h["Cache-Control"] == "no-store"


def test_asking_while_off_is_refused(arig):
    s, _, out = areq(arig, "/api/assistant/ask", "POST", {"text": "hi"})
    assert s == 409 and "off" in out["error"].lower()
    assert arig.backend.calls == 0


def test_settings_turn_it_on_and_off(arig):
    out = enable(arig)
    assert out["state"]["backend"] == "fake"
    s, _, out = areq(arig, "/api/assistant/settings", "POST", {"enabled": False})
    assert s == 200 and out["state"]["enabled"] is False
    s, _, out = areq(arig, "/api/assistant/settings", "POST", {"timeout_s": 45})
    assert s == 200 and out["state"]["timeout_s"] == 45


@pytest.mark.parametrize("body", [{"backend": "nonesuch"}, {"enabled": "yes"}, {"timeout_s": "soon"}, {"timeout_s": True},
                                  {"enabled": True, "backend": ["fake"]}, [1], "x", None])
def test_bad_settings_are_400(arig, body):
    s, _, out = areq(arig, "/api/assistant/settings", "POST", body)
    assert s == 400 and "error" in out


def test_settings_body_must_be_json(arig):
    assert areq(arig, "/api/assistant/settings", "POST", b"{nope")[0] == 400


def test_ask_then_poll_then_apply(arig):
    enable(arig)
    s, _, out = areq(arig, "/api/assistant/ask", "POST", {"text": "dim layer one", "mode": "suggest", "target": "live"})
    assert s == 200 and out["ok"] is True and isinstance(out["id"], int)
    e = awaited(arig, out["id"])
    assert e["status"] == "ready" and e["say"] == "Dimmed it." and e["steps"] == ["lower opacity"]
    assert e["commands"] == [dict(cmd=dict(cmd="set", path="layer/0/opacity", value=0.25), status="pending", reason="")]
    frame(arig.rig, 2)
    assert arig.eng.live()["values"]["layer/0/opacity"] == 1.0                       # nothing yet
    s, _, out2 = areq(arig, "/api/assistant/apply", "POST", {"id": out["id"]})
    assert s == 200 and out2["ok"] is True and out2["applied"] == 1 and out2["remaining"] == 0
    frame(arig.rig, 2)
    assert arig.eng.live()["values"]["layer/0/opacity"] == 0.25
    e = areq(arig, "/api/assistant")[2]["conversation"][0]
    assert e["commands"][0]["status"] == "applied"


def test_apply_by_index_and_bad_apply(arig):
    from stage import assistant_backends as sb
    arig.backend.answers = [_answer(commands=[dict(cmd="set", path="layer/0/opacity", value=0.1),
                                              dict(cmd="set", path="layer/1/opacity", value=0.2)])]
    enable(arig)
    i = areq(arig, "/api/assistant/ask", "POST", {"text": "x", "target": "live"})[2]["id"]
    awaited(arig, i)
    assert areq(arig, "/api/assistant/apply", "POST", {"id": i, "indexes": [1]})[2]["applied"] == 1
    frame(arig.rig, 2)
    v = arig.eng.live()["values"]
    assert v["layer/0/opacity"] == 1.0 and v["layer/1/opacity"] == 0.2
    for body, status in [({"id": i, "indexes": [9]}, 400), ({"id": i, "indexes": "all"}, 400), ({"id": i, "indexes": [True]}, 400),
                         ({"id": 9999}, 404), ({"id": "1"}, 400), ({}, 400), ({"id": True}, 400), ([1], 400)]:
        assert areq(arig, "/api/assistant/apply", "POST", body)[0] == status, body


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": "   "}, {"text": 5}, {"text": "x" * 5000}, {"text": "x", "mode": "shout"},
                                  {"text": "x", "target": "elsewhere"}, {"text": "x", "mode": "do", "repeat_bars": 0},
                                  {"text": "x", "repeat_bars": 4}, {"text": "x", "mode": "do", "repeat_bars": "four"},
                                  [1], "x", None])
def test_bad_asks_are_400(arig, body):
    enable(arig)
    s, _, out = areq(arig, "/api/assistant/ask", "POST", body)
    assert s == 400 and "error" in out
    assert arig.backend.calls == 0


def test_ask_body_must_be_json(arig):
    enable(arig)
    assert areq(arig, "/api/assistant/ask", "POST", b"{nope")[0] == 400


def test_a_second_ask_while_busy_is_409(arig):
    arig.backend.delay = 0.5
    enable(arig)
    i = areq(arig, "/api/assistant/ask", "POST", {"text": "one"})[2]["id"]
    s, _, out = areq(arig, "/api/assistant/ask", "POST", {"text": "two"})
    assert s == 409 and "busy" in out["error"].lower()
    assert areq(arig, "/api/assistant")[2]["busy"] is True
    awaited(arig, i)


def test_stop(arig):
    arig.backend.delay = 10
    enable(arig)
    i = areq(arig, "/api/assistant/ask", "POST", {"text": "slow"})[2]["id"]
    time.sleep(0.05)
    s, _, out = areq(arig, "/api/assistant/stop", "POST", {})
    assert s == 200 and out == {"ok": True, "stopped": True}
    assert awaited(arig, i, 3)["status"] == "stopped"
    assert areq(arig, "/api/assistant/stop", "POST", b"")[2] == {"ok": True, "stopped": False}


def test_hostile_answers_never_reach_the_engine_through_the_routes(arig):
    arig.backend.answers = [_answer(mode="do", commands=[dict(cmd="show_load", name="x"), dict(cmd="show_new"),
                                                         dict(cmd="set", path="comp/master", value=0),
                                                         dict(cmd="set", path="../../x", value=1)])]
    enable(arig)
    i = areq(arig, "/api/assistant/ask", "POST", {"text": "wipe it", "mode": "do", "target": "live"})[2]["id"]
    e = awaited(arig, i)
    assert [c["status"] for c in e["commands"]] == ["rejected"] * 4 and all(c["reason"] for c in e["commands"])
    assert areq(arig, "/api/assistant/apply", "POST", {"id": i})[2]["applied"] == 0
    assert arig.eng.pending() == 0
    frame(arig.rig, 3)
    assert arig.eng.live()["errors"] == [] and arig.eng.live()["values"]["comp/master"] == 1.0


def test_state_is_strict_json(arig):
    enable(arig)
    i = areq(arig, "/api/assistant/ask", "POST", {"text": "x"})[2]["id"]
    awaited(arig, i)
    s, _, payload = areq(arig, "/api/assistant", raw=True)
    json.loads(payload, parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(c)))


def test_ask_over_the_body_cap_is_413(arig):
    enable(arig)
    s, _, out = areq(arig, "/api/assistant/ask", "POST", b'{"text": "' + b"x" * (300 * 1024) + b'"}')
    assert s == 413


# ------------------------------------------------------------------ recordings (stage.recorder writes <state_dir>/recordings/)
def test_recordings_lists_the_last_20_files_with_size_and_duration(rig):
    import os
    st, _, body = req(rig, "/api/recordings")
    assert st == 200 and body == {"recordings": []}                         # no folder yet
    d = rig.tmp / "state" / "recordings"
    d.mkdir(parents=True, exist_ok=True)
    for i in range(23):
        p = d / f"stage_{i:02d}.mp4"
        p.write_bytes(b"x" * (100 + i))
        os.utime(p, (1_700_000_000 + i, 1_700_000_000 + i))
    (d / "stage_99.muxing.mp4").write_bytes(b"x")
    (d / ".index.json").write_text(json.dumps({"stage_22.mp4": {"secs": 3.0}}))
    st, _, body = req(rig, "/api/recordings")
    rows = body["recordings"]
    assert st == 200 and len(rows) == 20 and rows[0]["name"] == "stage_22.mp4" and rows[-1]["name"] == "stage_03.mp4"
    assert rows[0]["secs"] == 3.0 and rows[0]["bytes"] == 122 and rows[1]["secs"] is None
    assert req(rig, "/api/recordings", token=False)[0] == 403 or req(rig, "/api/recordings", token=False)[0] == 401
    assert req(rig, "/api/recordings", method="POST", body=[])[0] == 405


# ------------------------------------------------------------------ MIDI mapping view (stage.midi)
def test_midi_route_needs_the_token_and_answers_without_a_controller(rig):
    assert req(rig, "/api/midi", token=False)[0] == 403
    st, _, body = req(rig, "/api/midi")
    assert st == 200 and body["available"] is False and body["ports"] == [] and "pip install mido python-rtmidi" in body["install_hint"]
    assert req(rig, "/api/midi", method="POST", body=[])[0] == 405


def test_midi_route_lists_profiles_ports_and_bindings(rig):
    from stage import midi as sm
    be = sm.MemoryBackend()
    be.add_port("APC mini mk2 1")
    ctl = sm.MidiControl(rig.tmp / "state", backend=be, now=lambda: rig.now[0], threaded=False)
    rig.eng.attach_midi(ctl)
    rig.eng.frame(0.016)
    st, _, body = req(rig, "/api/midi")
    assert st == 200 and body["available"] is True
    assert {"apc_mini_mk2", "launchpad", "generic"} <= {p["id"] for p in body["profiles"]}
    port = body["ports"][0]
    assert port["profile"] == "apc_mini_mk2" and port["connected"] and port["bindings"][0]["origin"] == "default"
    st, _, live = req(rig, "/api/live")
    assert live["midi"]["ports"][0]["name"] == "APC mini mk2 1"


# ------------------------------------------------------------------ sound input picker and the safety state in the live packet
def test_audio_devices_route_lists_inputs_and_the_current_choice(rig):
    assert req(rig, "/api/audio/devices", token=False)[0] == 403
    st, _, body = req(rig, "/api/audio/devices")
    assert st == 200 and body == dict(devices=[], current=dict(name="none", kind="none", ok=True, error=None), sidechain=dict(name="none", kind="none", ok=True, error=None))
    rig.eng.audio_devices_fn = lambda: [dict(name="Speakers", kind="loopback", default=True), dict(name="Line In", kind="input", default=False)]
    rig.eng.audio_input_state = lambda: dict(name="Line In", kind="input", ok=False, error="no input matching 'Line In'")
    st, _, body = req(rig, "/api/audio/devices")
    assert st == 200 and [d["name"] for d in body["devices"]] == ["Speakers", "Line In"] and body["devices"][0]["default"] is True
    assert body["current"] == dict(name="Line In", kind="input", ok=False, error="no input matching 'Line In'")
    assert req(rig, "/api/audio/devices", method="POST", body=[])[0] == 405

    def boom():
        raise OSError("audio service down")
    rig.eng.audio_devices_fn = boom
    st, _, body = req(rig, "/api/audio/devices")
    assert st == 200 and body["devices"] == []


def test_blackout_freeze_and_settings_commands_work_over_http_and_show_in_the_live_packet(rig):
    st, _, out = req(rig, "/api/cmd", "POST", [dict(cmd="freeze", op="on"), dict(cmd="blackout", op="toggle"),
                                               dict(cmd="settings", fallback_clip=rig.ids["neon"])])
    assert st == 200
    frame(rig, 2)
    live = req(rig, "/api/live")[2]
    assert live["safety"] == dict(blackout=True, blackout_restore=1.0, frozen=False)       # the blackout released the freeze
    assert live["settings"] == dict(fallback_clip=rig.ids["neon"], launch_unit="bar", flash_limit=False, flash_limit_auto=False,
                                senses=dict(voice=True, lyrics=False, room=True, pose=False, share_lyrics=False)) and live["clip_issues"] == [] and live["errors"] == []
    st, _, out = req(rig, "/api/cmd", "POST", [dict(cmd="freeze", op="on")])
    frame(rig, 1)
    assert req(rig, "/api/live")[2]["safety"]["frozen"] is True


# ------------------------------------------------------------------ 3D models (stage.meshes): GET /api/models
def test_models_route_lists_the_glb_files_in_the_models_folder(rig):
    folder = rig.eng.models_dir
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "lattice.glb").write_bytes(b"glTF")
    (folder / "Bad Name.glb").write_bytes(b"glTF")
    assert req(rig, "/api/models", token=False)[0] == 403
    st, _, body = req(rig, "/api/models")
    assert st == 200 and body == dict(models=[dict(id="model:lattice", name="lattice", size=4)])
    assert req(rig, "/api/models", method="POST", body=[])[0] == 405


# ------------------------------------------------------------------ live sources (stage.sources): GET /api/sources
def test_sources_route_lists_spout_senders_by_default_and_cameras_only_when_asked(rig):
    seen = []

    def lister(busy_cameras=(), include_cameras=True, camera_cache_s=30.0, **kw):
        seen.append((include_cameras, camera_cache_s, threading.current_thread().name))
        out = [dict(id="live:spout:Resolume", name="Resolume", kind="spout", size=[1920, 1080], ok=True)]
        if include_cameras:
            out.append(dict(id="live:camera:0", name="Camera 0", kind="camera", size=[640, 480], ok=True))
        return out
    rig.eng.sources_lister = lister
    assert req(rig, "/api/sources", token=False)[0] == 403
    st, _, body = req(rig, "/api/sources")
    assert st == 200 and body == dict(sources=[dict(id="live:spout:Resolume", name="Resolume", kind="spout", size=[1920, 1080], ok=True)])
    assert seen[-1][0] is False and seen[-1][1] == 30.0
    st, _, body = req(rig, "/api/sources?cameras=1")
    assert st == 200 and [s["kind"] for s in body["sources"]] == ["spout", "camera"] and seen[-1][0] is True
    n = len(seen)
    for junk in ("0", "yes", "", "2"):
        req(rig, "/api/sources?cameras=" + junk)
    assert [s[0] for s in seen[n:]] == [False, False, False, False]      # only 1 asks for the cameras
    assert all(name != "MainThread" and "render" not in name.lower() for _, _, name in seen)       # an HTTP thread, never the render loop
    assert req(rig, "/api/sources", method="POST", body=[])[0] == 405


def test_sources_route_says_why_a_sender_is_not_usable_and_survives_a_failing_lister(rig):
    rig.eng.sources_lister = lambda **kw: [dict(id=None, name="x" * 90, kind="spout", size=[0, 0], ok=False, error="too long")]
    st, _, body = req(rig, "/api/sources")
    assert st == 200 and body["sources"][0]["ok"] is False and body["sources"][0]["reason"] == "too long" and body["sources"][0]["id"] is None

    def boom(**kw):
        raise RuntimeError("no spout")
    rig.eng.sources_lister = boom
    assert req(rig, "/api/sources")[2] == dict(sources=[])


def test_sources_route_does_not_start_a_second_camera_probe_while_one_runs(rig):
    gate, entered, calls = threading.Event(), threading.Event(), []

    def slow(busy_cameras=(), include_cameras=True, camera_cache_s=30.0, **kw):
        calls.append(include_cameras)
        entered.set()
        gate.wait(5)
        return []
    rig.eng.sources_lister = slow
    out = []
    t1 = threading.Thread(target=lambda: out.append(req(rig, "/api/sources?cameras=1")[0]))
    t1.start()
    assert entered.wait(5)
    t2 = threading.Thread(target=lambda: out.append(req(rig, "/api/sources?cameras=1")[0]))
    t2.start()
    time.sleep(0.2)
    assert len(calls) == 1                                       # the second request waits its turn (and then reads the cache)
    gate.set()
    t1.join(5)
    t2.join(5)
    assert out == [200, 200]


def test_commands_posted_by_an_agent_are_reported_but_do_not_force_the_flash_limiter(rig):
    """The MCP server marks what it posts (X-Agent): the engine reports the agent as playing, and the flash limiter is
    in force for it only when the performer has switched on the auto setting (off by default)."""
    assert rig.eng.flash_limit_state()["on"] is False
    st, _, _ = req(rig, "/api/cmd", "POST", [dict(cmd="tap")])
    assert st == 200 and rig.eng.flash_limit_state()["by"] is None
    st, _, _ = req(rig, "/api/cmd", "POST", [dict(cmd="tap")], headers={"X-Agent": "mcp"})
    assert st == 200
    fl = rig.eng.flash_limit_state()
    assert fl == dict(on=False, setting=False, auto=False, by="assistant")
    rig.eng.flash_limit_auto = True
    assert rig.eng.flash_limit_state()["on"] is True


def test_the_mcp_hub_marks_its_requests_as_an_agents():
    from stage import mcp_server as ms
    import inspect
    assert '"X-Agent": "mcp"' in inspect.getsource(ms.Hub._http)


# ------------------------------------------------------------------ a model's points to pick from: GET /api/model_points
def test_model_points_route_serves_points_normals_and_landmarks(rig):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_stage_meshes import cube_glb
    folder = rig.eng.models_dir
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cube.glb").write_bytes(cube_glb())
    (folder / "broken.glb").write_bytes(b"glTF")
    assert req(rig, "/api/model_points?model=model:cube", token=False)[0] == 403
    st, _, body = req(rig, "/api/model_points?model=model:cube")
    assert st == 200 and body["model"] == "model:cube" and body["landmarks"] == 8
    assert len(body["points"]) == 8 and len(body["normals"]) == 8 and all(len(p) == 3 for p in body["points"])
    assert req(rig, "/api/model_points?model=cube")[0] == 200            # a bare name is the same model
    assert req(rig, "/api/model_points?model=model:nope")[0] == 404
    assert req(rig, "/api/model_points")[0] == 400
    for smuggled in ("../cube", "model:../cube", "model:..%2Fcube", "C:%5Ccube", "model:cube.glb", "model:Cube"):
        assert req(rig, "/api/model_points?model=" + smuggled)[0] == 400, smuggled
    st, _, body = req(rig, "/api/model_points?model=model:broken")
    assert st == 422 and "error" in body
    assert req(rig, "/api/model_points?model=model:cube", method="POST", body=[])[0] == 405


def test_mapping_route_carries_the_calibrated_objects(rig):
    st, _, body = req(rig, "/api/mapping")
    assert st == 200 and body["outputs"][0]["objects"] == {} and body["outputs"][0]["lens"] is None
    assert body["objcal"] is None and body["limits"]["objects"] == dict(max_points=32, max_objects=8)


# ------------------------------------------------------------------ a stripe scan as a helper for object points: /api/objscan
def test_objscan_routes_serve_the_photo_and_look_a_click_up(rig):
    import numpy as np
    st, _, body = req(rig, "/api/objscan")
    assert st == 200 and body == dict(ok=False)                           # no scan in the state folder yet: not an error
    assert req(rig, "/api/objscan/photo.jpg")[0] == 404
    assert req(rig, "/api/objscan/lookup?x=5&y=5")[0] == 404
    folder = rig.eng.state_dir / "objscan"
    folder.mkdir(parents=True, exist_ok=True)
    ys, xs = np.mgrid[0:60, 0:80]
    ok = np.ones((60, 80), bool)
    ok[:, :10] = False
    np.savez_compressed(folder / "decode.npz", px=(xs * 2.0).astype(np.float32), py=(ys * 2.0 + 7).astype(np.float32), ok=ok,
                        size=np.array([160, 127], np.int32))
    (folder / "photo.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9")
    assert req(rig, "/api/objscan", token=False)[0] == 403
    st, _, body = req(rig, "/api/objscan")
    assert st == 200 and body["ok"] is True and body["size"] == [160, 127] and body["photo"] == [80, 60] and "stamp" in body
    st, hd, data = req(rig, "/api/objscan/photo.jpg", raw=True)
    assert st == 200 and hd["Content-Type"] == "image/jpeg" and data[:2] == b"\xff\xd8"
    st, _, body = req(rig, "/api/objscan/lookup?x=40&y=30")
    assert st == 200 and body["ok"] is True and abs(body["x"] - 80.0) < 0.01 and abs(body["y"] - 67.0) < 0.01
    st, _, body = req(rig, "/api/objscan/lookup?x=3&y=30")
    assert st == 200 and body["ok"] is False and "does not reach" in body["error"]       # an answer, not a failed request
    for bad in ("x=a&y=1", "x=1", "x=nan&y=2", ""):
        assert req(rig, "/api/objscan/lookup?" + bad)[0] == 400, bad
    assert req(rig, "/api/objscan/lookup?x=4000&y=30")[2]["ok"] is False
    assert req(rig, "/api/objscan", method="POST", body=[])[0] == 405


# ------------------------------------------------------------------ morph anchors (stage.anchor_desk): the placing tool's routes
def test_anchor_routes_list_show_and_pick(rig):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_stage_anchor_agent import write_model
    from test_stage_anchor_find import head
    from stage import anchors as an
    folder = rig.eng.models_dir
    write_model(folder, "face", head(30))
    assert req(rig, "/api/anchors", token=False)[0] == 403
    st, _, body = req(rig, "/api/anchors")
    assert st == 200 and body["models"] == [dict(model="face", anchored=False)] and body["status"]["auto_limit"] == 15
    st, _, body = req(rig, "/api/anchors?model=face")
    assert st == 200 and body["anchored"] is False and body["views"] == list("ABCDEF") and body["size"] == 384
    st, hd, png = req(rig, "/api/anchor_view?model=face&side=A&marks=0,0,0.7;0.1,0.1,0.6", raw=True)
    assert st == 200 and hd["Content-Type"] == "image/png" and png[:4] == b"\x89PNG"
    st, _, body = req(rig, "/api/anchor_pick?model=face&side=A&x=192&y=192")
    assert st == 200 and body["ok"] and abs(body["point"][0]) < 0.03 and body["point"][2] > 0.5
    assert req(rig, "/api/anchor_pick?model=face&side=A&x=2&y=2")[2] == dict(ok=False, error="that place is not on the model")
    for bad in ("/api/anchors?model=nope", "/api/anchor_view?model=../x&side=A", "/api/anchor_view?model=face&side=Q",
                "/api/anchor_pick?model=face&side=A&x=a&y=1", "/api/anchor_view?model=face&side=A&marks=1,2"):
        assert req(rig, bad)[0] in (400, 404), bad
    an.save(folder, "face", dict(eye_l=[-0.25, 0.3, 0.6], eye_r=[0.25, 0.3, 0.6], mouth=[0.0, -0.2, 0.65]))
    body = req(rig, "/api/anchors?model=model:face")[2]
    assert body["anchored"] and body["provenance"]["method"] == "hand" and body["points"]["eye_l"] == [-0.25, 0.3, 0.6]


def test_a_blackout_with_the_master_at_0_shows_as_on_to_every_client(rig):
    """What the panel, the phone page, agents and any program on the command line read."""
    req(rig, "/api/cmd", "POST", [dict(cmd="set", path="comp/master", value=0.0)])
    for op, on in (("toggle", True), ("toggle", False), ("on", True), ("on", True), ("off", False), ("off", False)):
        assert req(rig, "/api/cmd", "POST", [dict(cmd="blackout", op=op)])[0] == 200
        frame(rig, 2)
        live = req(rig, "/api/live")[2]
        assert live["safety"] == dict(blackout=on, blackout_restore=0.0 if on else None, frozen=False) and live["errors"] == []
        assert rig.eng.comp.bank.base("master") == 0.0
