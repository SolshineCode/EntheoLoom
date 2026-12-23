"""stage.welcome: the first steps screen opens by itself on a new installation and never for someone who already plays."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage.welcome import Welcome, is_new  # noqa: E402


@pytest.fixture
def places(tmp_path):
    lib, state = tmp_path / "library", tmp_path / "state"
    lib.mkdir()
    state.mkdir()
    (lib / "README.md").write_text("x")
    return lib, state


def test_an_empty_installation_is_new(places, tmp_path):
    assert is_new(*places)
    assert is_new(tmp_path / "nowhere", tmp_path / "nowhere2")


@pytest.mark.parametrize("what", ["library/clips/aurora", "library/models/head.glb", "library/isf/a.fs", "state/settings.json", "state/shows/party.json",
                                  "state/autosave.json", "state/mapping.json"])
def test_anything_a_person_has_made_or_added_means_not_new(places, tmp_path, what):
    p = tmp_path / what
    p.parent.mkdir(parents=True, exist_ok=True)
    p.mkdir() if what.endswith("aurora") else p.write_text("{}")
    assert not is_new(*places)


def test_empty_folders_and_the_programs_own_notes_do_not_count(places):
    lib, state = places
    (lib / "clips").mkdir()
    (state / "entheoloom.run.json").write_text("{}")
    (state / "shows").mkdir()
    assert is_new(lib, state)


def test_pending_until_done():
    w = Welcome(True)
    assert w.pending
    w.done()
    assert not w.pending
    assert not Welcome(False).pending


def test_the_routes(places):
    import http.client
    import json
    import types
    from stage import library as sl
    from stage import server as ss
    lib = sl.Library(places[0], create=True)
    srv = ss.StageServer(types.SimpleNamespace(), lib, places[0], port=0, token="t")
    srv.start()

    def call(method, path, token="t"):
        c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
        c.request(method, path, body=b"{}" if method == "POST" else None, headers={"X-Token": token, "Content-Type": "application/json"})
        r = c.getresponse()
        out = r.status, r.read()
        c.close()
        return out
    try:
        assert json.loads(call("GET", "/api/welcome")[1]) == dict(pending=False)       # a server nobody told
        srv.welcome = Welcome(True)
        assert json.loads(call("GET", "/api/welcome")[1]) == dict(pending=True)
        assert call("POST", "/api/welcome/done", token="no")[0] == 403
        assert call("POST", "/api/welcome/done")[0] == 200
        assert json.loads(call("GET", "/api/welcome")[1]) == dict(pending=False)
    finally:
        srv.stop()
        lib.close()
