"""Tests for LAN URL binding, ?phone=1 redirect preservation, token rotation, pairing API routes,
and guarantee that tokens are never written to logs."""
import http.client
import json
import logging
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import engine as se  # noqa: E402
from stage import library as sl  # noqa: E402
from stage import pairing  # noqa: E402
from stage import server as ss  # noqa: E402
from stage.clock import Clock  # noqa: E402

TOKEN = "initial-secret-token-12345"


class _DummyAnalyzer:
    def features(self):
        return {k: 0.0 for k in ("level", "low", "mid", "high", "flux", "silence", "stale",
                                  "kick", "snare", "hat", "onset", "kick_n", "snare_n", "hat_n", "onset_n")}


@pytest.fixture
def srig(tmp_path):
    root = tmp_path / "lib"
    (root / "clips").mkdir(parents=True)
    lib = sl.Library(root)
    panel = tmp_path / "panel"
    panel.mkdir()
    (panel / "index.html").write_text('<html><meta name="stage-token" content="__STAGE_TOKEN__"></html>', "utf-8")
    (panel / "phone.js").write_text("export const ok = 1;", "utf-8")
    eng = se.Engine(root, tmp_path / "state", analyzer=_DummyAnalyzer(), clock=Clock(), library=lib)
    yield dict(eng=eng, lib=lib, panel=panel, tmp=tmp_path)
    eng.close()
    lib.close()


def _raw(srv, method, path, headers=None, body=None):
    host = "127.0.0.1"
    conn = http.client.HTTPConnection(host, srv.port, timeout=5)
    hdrs = dict(headers or {})
    hdrs.setdefault("Host", f"127.0.0.1:{srv.port}")
    if body is not None:
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        hdrs["Content-Length"] = str(len(body))
    conn.request(method, path, body=body, headers=hdrs)
    r = conn.getresponse()
    data = r.read()
    out_headers = {k.lower(): v for k, v in r.getheaders()}
    status = r.status
    conn.close()
    return status, out_headers, data


# ------------------------------------------------------------------ LAN URL & warning
def test_lan_bound_server_url_uses_lan_ip_not_loopback(srig, monkeypatch):
    monkeypatch.setattr(ss, "_lan_addresses", lambda: ["192.168.43.77", "10.0.0.9"])
    warns = []
    srv = ss.StageServer(srig["eng"], srig["lib"], srig["panel"], host="0.0.0.0", port=0, token=TOKEN, warn=warns.append)
    srv.start()
    try:
        assert srv.lan_host == "192.168.43.77"
        assert srv.url == f"http://192.168.43.77:{srv.port}/?k={TOKEN}"
        assert srv.phone_url == f"http://192.168.43.77:{srv.port}/?phone=1&k={TOKEN}"
        assert srv.local_url == f"http://127.0.0.1:{srv.port}/?k={TOKEN}"
        assert "127.0.0.1" not in srv.url
        assert len(warns) == 2
        assert "anyone on the network" in warns[0] and "unencrypted" in warns[1]
    finally:
        srv.stop()


def test_lan_bound_falls_back_to_loopback_when_no_lan_interface(srig, monkeypatch):
    monkeypatch.setattr(ss, "_lan_addresses", lambda: [])
    srv = ss.StageServer(srig["eng"], srig["lib"], srig["panel"], host="0.0.0.0", port=0, token=TOKEN, warn=lambda *_: None)
    srv.start()
    try:
        assert srv.lan_host is None
        assert srv.url == f"http://127.0.0.1:{srv.port}/?k={TOKEN}"
    finally:
        srv.stop()


def test_loopback_server_keeps_loopback_url_and_no_warning(srig, monkeypatch):
    monkeypatch.setattr(ss, "_lan_addresses", lambda: ["192.168.1.50"])
    warns = []
    srv = ss.StageServer(srig["eng"], srig["lib"], srig["panel"], host="127.0.0.1", port=0, token=TOKEN, warn=warns.append)
    srv.start()
    try:
        assert srv.lan_host is None
        assert srv.url == f"http://127.0.0.1:{srv.port}/?k={TOKEN}"
        assert warns == []
    finally:
        srv.stop()


# ------------------------------------------------------------------ query redirect preserves ?phone=1
def test_query_token_redirect_preserves_phone_param_and_strips_k(srig):
    srv = ss.StageServer(srig["eng"], srig["lib"], srig["panel"], port=0, token=TOKEN)
    srv.start()
    try:
        st, hdrs, _ = _raw(srv, "GET", f"/?phone=1&k={TOKEN}")
        assert st == 302
        loc = hdrs["location"]
        assert "k=" not in loc and TOKEN not in loc
        assert loc == "/?phone=1"
        assert "stage_token=" in hdrs.get("set-cookie", "")

        # Plain /?k=TOKEN still redirects cleanly to /
        st2, hdrs2, _ = _raw(srv, "GET", f"/?k={TOKEN}")
        assert st2 == 302 and hdrs2["location"] == "/"
    finally:
        srv.stop()


# ------------------------------------------------------------------ pairing API routes
def test_pairing_routes_require_x_token_header(srig):
    srv = ss.StageServer(srig["eng"], srig["lib"], srig["panel"], port=0, token=TOKEN)
    srv.start()
    try:
        cookie = {"Cookie": f"stage_token={srv.page_token}"}
        for method, path, body in (
            ("GET", "/api/pairing", None),
            ("POST", "/api/pairing/overlay", {"on": True}),
            ("POST", "/api/pairing/rotate", {}),
        ):
            assert _raw(srv, method, path, body=body)[0] == 403
            assert _raw(srv, method, path, headers=cookie, body=body)[0] == 403
            assert _raw(srv, method, f"{path}?k={TOKEN}", body=body)[0] == 403
    finally:
        srv.stop()


def test_pairing_get_and_overlay_toggle(srig, monkeypatch):
    monkeypatch.setattr(ss, "_lan_addresses", lambda: ["192.168.1.99"])
    srv = ss.StageServer(srig["eng"], srig["lib"], srig["panel"], host="0.0.0.0", port=0, token=TOKEN, warn=lambda *_: None)
    srv.start()
    try:
        auth = {"X-Token": TOKEN}
        st, _, data = _raw(srv, "GET", "/api/pairing", headers=auth)
        assert st == 200
        info = json.loads(data)
        assert info["overlay"] is False
        assert info["lan_enabled"] is True
        assert info["lan_host"] == "192.168.1.99"
        assert info["display_url"] == f"http://192.168.1.99:{srv.port}/"
        assert TOKEN not in data.decode("utf-8")

        # Turn overlay on
        st, _, data = _raw(srv, "POST", "/api/pairing/overlay", headers=auth, body={"on": True})
        assert st == 200 and json.loads(data) == {"ok": True, "overlay": True}
        assert srv.pairing.overlay is True

        # Toggle overlay off
        st, _, data = _raw(srv, "POST", "/api/pairing/overlay", headers=auth, body={"toggle": True})
        assert st == 200 and json.loads(data) == {"ok": True, "overlay": False}
        assert srv.pairing.overlay is False

        # Bad payload rejected with 400
        st, _, _ = _raw(srv, "POST", "/api/pairing/overlay", headers=auth, body={"on": "yes"})
        assert st == 400
    finally:
        srv.stop()


# ------------------------------------------------------------------ token rotation
def test_token_rotation_invalidates_old_token_and_cookie_and_updates_caller(srig):
    rotated = []
    srv = ss.StageServer(srig["eng"], srig["lib"], srig["panel"], port=0, token=TOKEN, on_token_rotated=rotated.append)
    srv.start()
    try:
        old_page = srv.page_token
        st, hdrs, data = _raw(srv, "POST", "/api/pairing/rotate", headers={"X-Token": TOKEN}, body={})
        assert st == 200
        res = json.loads(data)
        new_token = res["token"]
        assert res["ok"] is True and res["token_version"] == 2
        assert new_token != TOKEN and len(new_token) >= 20
        assert srv.token == new_token
        assert srv.page_token != old_page
        assert len(rotated) == 1
        assert f"stage_token={srv.page_token}" in hdrs.get("set-cookie", "")
        assert new_token not in hdrs.get("set-cookie", "")

        # Old token and old cookie are immediately rejected everywhere
        assert _raw(srv, "GET", "/api/live", headers={"X-Token": TOKEN})[0] == 403
        assert _raw(srv, "GET", "/", headers={"Cookie": f"stage_token={old_page}"})[0] == 403

        # New token and new cookie work immediately
        assert _raw(srv, "GET", "/api/live", headers={"X-Token": new_token})[0] == 200
        st_idx, _, html = _raw(srv, "GET", "/", headers={"Cookie": f"stage_token={srv.page_token}"})
        assert st_idx == 200 and new_token.encode() in html and TOKEN.encode() not in html
    finally:
        srv.stop()


# ------------------------------------------------------------------ token never written to logs
def test_token_is_never_logged_on_requests_errors_or_rotation(srig, caplog, monkeypatch):
    srv = ss.StageServer(srig["eng"], srig["lib"], srig["panel"], port=0, token=TOKEN)
    srv.start()
    try:
        with caplog.at_level(logging.DEBUG):
            _raw(srv, "GET", f"/?k={TOKEN}")
            _raw(srv, "GET", "/api/live", headers={"X-Token": TOKEN})
            _raw(srv, "GET", "/api/live", headers={"X-Token": "wrong"})
            # Force a 500 error in a route and ensure token is still not logged
            monkeypatch.setattr(srv, "r_live", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
            assert _raw(srv, "GET", "/api/live", headers={"X-Token": TOKEN})[0] == 500
            st, _, data = _raw(srv, "POST", "/api/pairing/rotate", headers={"X-Token": TOKEN}, body={})
            new_tok = json.loads(data)["token"]
        joined = "\n".join(r.getMessage() for r in caplog.records)
        assert TOKEN not in joined
        assert new_tok not in joined
    finally:
        srv.stop()


def test_rotation_callback_exception_never_logs_api_token(srig, caplog):
    def boom_cb(server):
        raise RuntimeError(f"broken callback for {server.phone_url} / {server.page_token}")

    srv = ss.StageServer(srig["eng"], srig["lib"], srig["panel"], port=0, token=TOKEN, on_token_rotated=boom_cb)
    srv.start()
    try:
        with caplog.at_level(logging.DEBUG):
            new_tok = srv.rotate_token()
        assert new_tok != TOKEN
        assert new_tok not in caplog.text
        assert srv.page_token not in caplog.text
        assert all(r.exc_info is None for r in caplog.records)
    finally:
        srv.stop()


def test_concurrent_rotation_builds_response_from_atomic_snapshot(srig):
    seen = []
    def racing_cb(server):
        if len(seen) == 0:
            seen.append(server.token)
            # Simulate rotation B completing before rotation A builds its HTTP response
            server.rotate_token("token-from-rotation-B")

    srv = ss.StageServer(srig["eng"], srig["lib"], srig["panel"], port=0, token=TOKEN, on_token_rotated=racing_cb)
    srv.start()
    try:
        st, hdrs, data = _raw(srv, "POST", "/api/pairing/rotate", headers={"X-Token": TOKEN}, body={})
        assert st == 200
        res = json.loads(data)
        assert res["token"] == seen[0]
        assert res["token"] != "token-from-rotation-B"
        assert res["token_version"] == 2
        # Rotation A's cookie must be A's snapshot, NOT B's active page_token
        cookie_hdr = hdrs.get("set-cookie", "")
        assert f"stage_token={srv.page_token}" not in cookie_hdr
        cookie_val = cookie_hdr.split(";", 1)[0]
        assert _raw(srv, "GET", "/", headers={"Cookie": cookie_val})[0] == 403
    finally:
        srv.stop()
