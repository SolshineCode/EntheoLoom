"""`entheoloom starter`: download the starter clips (one zip per clip, listed with SHA-256 in a manifest) into the
library. Served here by a local http server, so nothing touches the network."""
import hashlib
import http.server
import io
import json
import threading
import zipfile
from pathlib import Path

import pytest

from entheoloom import cli
from entheoloom import starter as st


def clip_zip(slug, extra=None, payload=b"video-bytes"):
    """A zip holding one library clip folder: <slug>/<slug>.mov + <slug>.loop.json (+ extra members)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{slug}/{slug}.mov", payload)
        z.writestr(f"{slug}/{slug}.loop.json", json.dumps(dict(format="psyloop", video=f"{slug}.mov")))
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return buf.getvalue()


class Site:
    """Files served from memory; `hits` counts requests per path."""

    def __init__(self):
        self.files, self.hits = {}, {}
        site = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                site.hits[self.path] = site.hits.get(self.path, 0) + 1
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

    def add_pack(self, clips, licence="CC BY-SA 4.0", tamper=None):
        items = []
        for slug, data in clips.items():
            self.files[f"/{slug}.zip"] = data if tamper != slug else data + b"x"
            items.append(dict(slug=slug, file=f"{slug}.zip", bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                              tags=["test"], source="loopstudio"))
        self.files["/starter-pack.json"] = json.dumps(dict(format="entheoloom-starter", version=1, licence=licence,
                                                           credits="Made with EntheoLoom", clips=items)).encode()
        return self.base + "/starter-pack.json"

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def site():
    s = Site()
    yield s
    s.close()


def test_installs_every_clip_and_the_licence(site, tmp_path):
    url = site.add_pack({"aurora-8b": clip_zip("aurora-8b"), "kene-8b": clip_zip("kene-8b")})
    lib = tmp_path / "library"
    res = st.install(url, lib)
    assert sorted(res.installed) == ["aurora-8b", "kene-8b"] and res.skipped == [] and res.failed == []
    for slug in ("aurora-8b", "kene-8b"):
        assert (lib / "clips" / slug / f"{slug}.mov").read_bytes() == b"video-bytes"
        assert (lib / "clips" / slug / f"{slug}.loop.json").is_file()
    note = (lib / "STARTER-PACK.txt").read_text("utf-8")
    assert "CC BY-SA 4.0" in note and "Made with EntheoLoom" in note
    assert not list(lib.glob(".starter-*"))                        # no temp folder left behind


def test_a_second_run_skips_what_is_there_and_downloads_nothing(site, tmp_path):
    url = site.add_pack({"aurora-8b": clip_zip("aurora-8b")})
    lib = tmp_path / "library"
    st.install(url, lib)
    res = st.install(url, lib)
    assert res.installed == [] and res.skipped == ["aurora-8b"]
    assert site.hits["/aurora-8b.zip"] == 1


def test_force_replaces_an_existing_clip(site, tmp_path):
    url = site.add_pack({"aurora-8b": clip_zip("aurora-8b", payload=b"new")})
    lib = tmp_path / "library"
    old = lib / "clips" / "aurora-8b"
    old.mkdir(parents=True)
    (old / "aurora-8b.mov").write_bytes(b"old")
    res = st.install(url, lib, force=True)
    assert res.installed == ["aurora-8b"]
    assert (old / "aurora-8b.mov").read_bytes() == b"new"


def test_a_download_with_the_wrong_checksum_is_refused_and_the_rest_still_install(site, tmp_path):
    url = site.add_pack({"good-8b": clip_zip("good-8b"), "bad-8b": clip_zip("bad-8b")}, tamper="bad-8b")
    lib = tmp_path / "library"
    res = st.install(url, lib)
    assert res.installed == ["good-8b"]
    assert [f[0] for f in res.failed] == ["bad-8b"] and "checksum" in res.failed[0][1]
    assert not (lib / "clips" / "bad-8b").exists()


def test_a_missing_file_is_reported_not_fatal(site, tmp_path):
    url = site.add_pack({"gone-8b": clip_zip("gone-8b"), "here-8b": clip_zip("here-8b")})
    del site.files["/gone-8b.zip"]
    res = st.install(url, tmp_path / "library")
    assert res.installed == ["here-8b"] and [f[0] for f in res.failed] == ["gone-8b"]


@pytest.mark.parametrize("evil", ["../escape.txt", "other-clip/x.mov", "/abs.txt", "aurora-8b/../../up.txt", "C:/x.txt"])
def test_a_zip_that_writes_outside_its_clip_folder_is_refused(site, tmp_path, evil):
    url = site.add_pack({"aurora-8b": clip_zip("aurora-8b", extra={evil: b"bad"})})
    lib = tmp_path / "library"
    res = st.install(url, lib)
    assert res.installed == [] and [f[0] for f in res.failed] == ["aurora-8b"]
    assert not (lib / "clips" / "aurora-8b").exists()
    assert not (tmp_path / "escape.txt").exists() and not (tmp_path / "up.txt").exists()


@pytest.mark.parametrize("slug", ["../x", "a/b", "", "CON", ".hidden", "x" * 200])
def test_a_manifest_with_a_bad_slug_is_refused(site, tmp_path, slug):
    items = [dict(slug=slug, file="a.zip", bytes=1, sha256="0" * 64)]
    site.files["/m.json"] = json.dumps(dict(format="entheoloom-starter", version=1, clips=items)).encode()
    with pytest.raises(ValueError):
        st.install(site.base + "/m.json", tmp_path / "library")


def test_a_manifest_that_is_not_a_starter_pack_is_refused(site, tmp_path):
    site.files["/m.json"] = b'{"format": "something-else"}'
    with pytest.raises(ValueError, match="starter pack"):
        st.install(site.base + "/m.json", tmp_path / "library")


def test_clip_files_are_fetched_next_to_the_manifest(site, tmp_path):
    data = clip_zip("aurora-8b")
    site.files["/rel/aurora-8b.zip"] = data
    items = [dict(slug="aurora-8b", file="aurora-8b.zip", bytes=len(data), sha256=hashlib.sha256(data).hexdigest())]
    site.files["/rel/starter-pack.json"] = json.dumps(dict(format="entheoloom-starter", version=1, clips=items)).encode()
    assert st.install(site.base + "/rel/starter-pack.json", tmp_path / "library").installed == ["aurora-8b"]


def test_only_picks_some_clips(site, tmp_path):
    url = site.add_pack({"a-8b": clip_zip("a-8b"), "b-8b": clip_zip("b-8b"), "c-8b": clip_zip("c-8b")})
    res = st.install(url, tmp_path / "library", only=["b-8b", "nope"])
    assert res.installed == ["b-8b"] and res.unknown == ["nope"]


def test_cli_lists_the_pack_without_downloading(site, tmp_path, capsys):
    url = site.add_pack({"aurora-8b": clip_zip("aurora-8b")})
    assert cli.main(["starter", "--list", "--url", url, "--library", str(tmp_path / "library")]) == 0
    out = capsys.readouterr().out
    assert "aurora-8b" in out and "CC BY-SA 4.0" in out
    assert "/aurora-8b.zip" not in site.hits and not (tmp_path / "library" / "clips").exists()


def test_cli_installs_and_says_how_to_see_them(site, tmp_path, capsys):
    url = site.add_pack({"aurora-8b": clip_zip("aurora-8b")})
    assert cli.main(["starter", "--url", url, "--library", str(tmp_path / "library")]) == 0
    out = capsys.readouterr().out
    assert "1 clip" in out and "Rescan" in out
    assert (tmp_path / "library" / "clips" / "aurora-8b").is_dir()


def test_cli_exit_code_is_1_when_something_failed(site, tmp_path, capsys):
    url = site.add_pack({"bad-8b": clip_zip("bad-8b")}, tamper="bad-8b")
    assert cli.main(["starter", "--url", url, "--library", str(tmp_path / "library")]) == 1
    assert "bad-8b" in capsys.readouterr().out


def test_cli_cannot_reach_the_pack(tmp_path, capsys):
    assert cli.main(["starter", "--url", "http://127.0.0.1:9/none.json", "--library", str(tmp_path / "l")]) == 1
    assert "could not" in capsys.readouterr().out.lower()


def test_the_default_url_is_the_public_release():
    assert st.DEFAULT_URL.startswith("https://github.com/SolshineCode/EntheoLoom/releases/download/")
    assert st.DEFAULT_URL.endswith("/starter-pack.json")


def test_starter_is_in_the_help(capsys):
    cli.main(["help"])
    assert "starter" in capsys.readouterr().out
