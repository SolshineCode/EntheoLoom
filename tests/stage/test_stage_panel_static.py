"""stage/panel: static checks on the browser panel, the dev server's JSON shapes, and (when a browser is available)
a headless click-through against the dev server and against the real Stage server."""
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PANEL = ROOT / "stage" / "panel"
TOKEN = "panel-test-token"

# Commands the contract defines: every Composition `_c_` handler in stage/model.py, plus the engine commands in
# DESIGN.md ("Engine, server and panel (contract)") and `select` from the live packet's description.
ENGINE_COMMANDS = ["undo", "redo", "cue_column", "cue_cell", "cue_only", "uncue", "go", "cancel", "launch_cell", "stop_layer", "tap", "resync",
                   "nudge", "bpm", "half", "double", "slot_from_library", "show_save", "show_load", "show_new", "select",
                   "adjust_discard", "adjust_commit"]


def panel_files(*suffixes):
    return sorted(p for p in PANEL.iterdir() if p.suffix in suffixes)


def code_lines(path):
    """Lines of a JS or CSS file with comments removed (good enough for scanning)."""
    out = []
    in_block = False
    for line in path.read_text("utf-8").splitlines():
        s = line.strip()
        if in_block:
            if "*/" in s:
                in_block = False
            continue
        if s.startswith("/*"):
            in_block = "*/" not in s
            continue
        if s.startswith("//") or s.startswith("*"):
            continue
        out.append(re.sub(r"\s//\s.*$", "", line))
    return out


def test_index_references_exist():
    html = (PANEL / "index.html").read_text("utf-8")
    refs = re.findall(r'(?:src|href)="([^"]+)"', html)
    assert refs, "index.html references nothing"
    for r in (r for r in refs if not r.startswith("data:")):
        assert r.startswith("/static/"), f"{r}: files are served from /static/"
        assert (PANEL / r[len("/static/"):]).is_file(), f"missing {r}"


def test_every_module_import_exists():
    for js in panel_files(".js"):
        for line in code_lines(js):
            m = re.search(r"""from\s+['"]\./([^'"]+)['"]|import\s+['"]\./([^'"]+)['"]""", line)
            if m:
                assert (PANEL / (m.group(1) or m.group(2))).is_file(), f"{js.name} imports a missing file"


def test_no_innerhtml_with_data():
    for js in panel_files(".js"):
        text = "\n".join(code_lines(js))
        for bad in ("insertAdjacentHTML", "document.write", "outerHTML", "DOMParser", "createContextualFragment"):
            assert bad not in text, f"{js.name} uses {bad}"
        for m in re.finditer(r"\.innerHTML\s*[+]?=\s*([^;\n]*)", text):
            assert re.fullmatch(r"""(['"])[^'"$+`]*\1""", m.group(1).strip()), f"{js.name}: innerHTML = {m.group(1)}"
        assert "eval(" not in text and "new Function" not in text


def test_no_external_urls():
    for p in panel_files(".js", ".css", ".html"):
        lines = code_lines(p) if p.suffix != ".html" else re.sub(r"<!--.*?-->", "", p.read_text("utf-8"), flags=re.S).splitlines()
        for line in lines:
            line = line.replace("http://www.w3.org/2000/svg", "")      # an XML namespace name, never fetched
            assert not re.search(r"https?://", line), f"{p.name}: external url in {line.strip()!r}"
            assert "//cdn" not in line and "@import" not in line


def test_token_placeholder_once():
    assert (PANEL / "index.html").read_text("utf-8").count("__STAGE_TOKEN__") == 1
    for js in panel_files(".js"):
        assert "__STAGE_TOKEN__" not in js.read_text("utf-8")


def contract_commands():
    model = (ROOT / "stage" / "model.py").read_text("utf-8")
    handlers = set(re.findall(r"def _c_(\w+)\(", model))
    design = (ROOT / "stage" / "DESIGN.md").read_text("utf-8")
    for c in ENGINE_COMMANDS:
        if c not in ("select",):
            assert f"`{c}" in design, f"{c} is not in DESIGN.md"
    from stage.timeline_engine import TL_CMDS
    from stage.looks_engine import LOOK_CMDS
    from stage.midi import MIDI_CMDS
    # the timeline commands are defined by stage/timeline_engine.py, the looks commands by stage/looks_engine.py and the
    # midi_* commands by stage/midi.py (DESIGN.md describes them in prose, not one by one)
    # `rec`, `blackout`, `freeze`, `audio_input` and `settings` are the engine's (DESIGN.md: recording, the show-day safety net)
    # `surf` is the engine's mapping command (DESIGN.md: Projection mapping) and `slot_from_source` its live-source command (Live sources)
    # the engine commands of DESIGN.md "Clip and layer launch options" (autopilot, tempo_pause / tempo_resume), "Renderer additions"
    # (slot_from_generator), "Several output windows" (output_*) and "OSC in and out" (osc_settings)
    later = {"autopilot", "tempo_pause", "tempo_resume", "slot_from_generator", "output_add", "output_remove", "output_set", "output_span", "output_place", "osc_settings",
             "spout_out",                         # "Spout output"
             "link",                              # "Ableton Link"
             "showpilot",                         # "Full show (show pilot)"
             "copilot", "copilot_skip", "copilot_next",   # "Co-pilot (proposals in PREVIEW)"
             "sidechain_input", "slot_randomize_gen", "slot_gen_preset",
             "slot_from_model", "slot_skin", "slot_scene", "slot_morph",  # "3D model clips"
             "slot_text", "text_show", "text_hide",                      # "Text layers"
             "objcal",                            # "A model on its real object: object calibration"
             "automap",                           # "Automatic mapping from a webcam scan"
             "play",                              # "Play along"
             "loopset", "bake",                   # "Captured scenes, sets of loops, harvesting"
             "lights",                            # "Lights"
             "drop",                              # "The living wall": the drop
             "mudra",                             # "Mudras"
             "humanfly",                          # "Hands-on flying"
             "livehands",                         # "Live hands"
             "anchors",                           # "Morph anchors"
             "isf_rescan",                        # "ISF shaders"
             "fairy",                             # "Fairies"
             "room_go",                           # "The living wall"
             "wall_look", "cue_look",             # "The living wall": ready-made wall looks
             "checks",                            # "Checks before a show"
             "check_picture",                     # "Picture check"
             "focus_chart",                       # "The focus chart"
             "figures", "slot_figures",           # "Figures that play with the room"
             "scene_pack",                        # "Room scenes"
             "hands_play",                        # "Hands that play with the room"
             "theme"}                             # "Theme show"
    design = (ROOT / "stage" / "DESIGN.md").read_text("utf-8")
    for c in later:
        assert re.search(r"[`\"]" + c + r"[`\"]", design), f"{c} is not in DESIGN.md"
    return handlers | set(ENGINE_COMMANDS) | set(TL_CMDS) | (set(LOOK_CMDS) - {"look_ready"}) | set(MIDI_CMDS) | {"rec", "blackout", "freeze", "audio_input", "settings"} | {"surf", "slot_from_source"} | later


def test_commands_sent_are_in_the_contract():
    allowed = contract_commands()
    sent = {}
    for js in panel_files(".js"):
        for m in re.finditer(r"""\bcmd:\s*['"]([A-Za-z_0-9]+)['"]""", "\n".join(code_lines(js))):
            sent.setdefault(m.group(1), js.name)
    assert len(sent) > 25, sent
    for name, where in sent.items():
        assert name in allowed, f"{where} sends {name!r}, which the contract does not define"
    # the panel must be able to do the things the brief lists
    for needed in ("set", "cue_column", "cue_cell", "launch_cell", "go", "cancel", "slot_from_library", "driver_add", "driver_update",
                   "driver_remove", "fx_add", "undo", "redo", "show_save", "show_load", "show_new", "nudge", "select",
                   "layer_remove", "layer_move", "layer_add", "column_remove", "column_add", "deck_add", "deck_rename", "slot_set",
                   "slot_clear", "slot_opts", "stop_layer", "layer_set", "fx_remove", "fx_move", "fx_set", "fx_select"):
        assert needed in sent, f"the panel never sends {needed}"


# ---------------------------------------------------------------- dev server


@pytest.fixture(scope="module")
def dev():
    from stage.panel import dev_server
    httpd, mock, stop = dev_server.serve(0, TOKEN, silent=False, monitors=False, quiet=True)
    yield dict(port=httpd.server_address[1], mock=mock)
    stop()


def get(port, path, token=TOKEN):
    rq = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"X-Token": token} if token else {})
    try:
        with urllib.request.urlopen(rq, timeout=10) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def gj(port, path):
    st, body, _ = get(port, path)
    assert st == 200, (path, st)
    return json.loads(body)


def test_dev_server_page_and_auth(dev):
    st, body, hd = get(dev["port"], "/?k=" + TOKEN, token=None)
    assert st == 200 and TOKEN.encode() in body and b"__STAGE_TOKEN__" not in body
    assert "stage_token=" in hd.get("Set-Cookie", "")
    assert get(dev["port"], "/api/live", token=None)[0] == 403
    assert get(dev["port"], "/monitor/output.jpg")[0] == 404
    st, js, _ = get(dev["port"], "/static/main.js")
    assert st == 200 and b"startPolling" in js


def test_dev_server_shapes(dev):
    p = dev["port"]
    meta = gj(p, "/api/meta")
    for k in ("blends", "effects", "selections", "drivers", "transitions", "units", "syncs", "directions", "sides", "action_on",
              "action_do", "orders", "limits"):
        assert k in meta, k
    assert set(meta["drivers"]["kinds"]) >= {"audio", "trigger", "lfo", "step", "clip", "macro"}       # the back end may add kinds (it added "transition")
    for k in ("modes", "curves", "audio_sources", "trigger_sources", "lfo_shapes", "max_per_control"):
        assert k in meta["drivers"]
    for k in ("commands_per_post", "layers", "columns", "effects", "stars"):
        assert k in meta["limits"]
    s = gj(p, "/api/structure")
    assert {"revision", "comp", "meta"} <= set(s) and "shows" in s["meta"]
    assert gj(p, f"/api/structure?rev={s['revision']}") == {"unchanged": True}
    comp = s["comp"]
    assert {"layers", "decks", "params", "deck", "revision"} <= set(comp)
    assert "master" in comp["params"] and "base" in comp["params"]["master"] and "drivers" in comp["params"]["master"]
    assert any(sl.get("uid") for sl in comp["decks"][0]["slots"].values())
    live = gj(p, "/api/live")
    assert {"revision", "clock", "audio", "transport", "meters", "selected", "errors", "show", "fps"} <= set(live)
    assert {"bpm", "beat", "beat_phase", "bar_phase", "phrase_phase", "source"} <= set(live["clock"])
    assert {"level", "low", "mid", "high", "bands", "kick", "snare", "hat", "stale", "silence"} <= set(live["audio"])
    assert {"playing", "pending", "cued", "live_column"} <= set(live["transport"])
    lib = gj(p, "/api/library?limit=3&order=name")
    assert lib["total"] >= 3 and len(lib["clips"]) == 3
    assert {"id", "slug", "beats", "source", "stars", "tags", "fps"} <= set(lib["clips"][0])
    assert "neon" in gj(p, "/api/tags")
    assert get(p, "/thumb/" + lib["clips"][0]["id"])[0] == 200
    assert gj(p, "/api/library/status").keys() >= {"running", "result", "error"}


def post(port, path, body):
    rq = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), method="POST",
                                headers={"X-Token": TOKEN, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(rq, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_dev_server_applies_commands(dev):
    p, mock = dev["port"], dev["mock"]
    st, r = post(p, "/api/cmd", [dict(cmd="set", path="comp/master", value=0.25), dict(cmd="nope")])
    assert st == 200 and r["ok"] and len(r["ids"]) == 2
    for _ in range(100):
        time.sleep(0.03)
        live = gj(p, "/api/live")
        if live["errors"]:
            break
    assert any(e["cmd"] == "nope" for e in live["errors"])
    assert gj(p, "/api/structure")["comp"]["params"]["master"]["base"] == pytest.approx(0.25)
    assert any(c.get("cmd") == "set" for c in mock.log)
    assert post(p, "/api/cmd", [1])[0] == 400
    assert post(p, "/api/cmd", [dict(cmd="tap")] * 65)[0] == 400


def test_dev_server_takes_a_burst_of_connections_without_refusing_any(dev):
    """The cause of the 'panel did not draw its grid' flake: socketserver listens with a backlog of 5, and on Windows a browser
    that opens a burst of connections for the module graph (about 40 files, a new connection each, the server closes them) gets
    ERR_CONNECTION_REFUSED or a 0.5 to 1.5 s retry for the ones past the backlog. One refused module and the page stays empty
    for good. The real server listens with 64 (stage/server.py); the mock must too."""
    import socket
    p = dev["port"]
    from stage.panel import dev_server
    assert dev_server.Httpd.request_queue_size >= 64
    times, errors = [], []

    def one():
        t = time.time()
        try:
            s = socket.create_connection(("127.0.0.1", p), timeout=10)
            times.append(time.time() - t)
            time.sleep(1.0)                        # idle, like a connection a browser opened ahead of need
            s.close()
        except OSError as ex:
            errors.append(repr(ex))
    ths = [threading.Thread(target=one) for _ in range(120)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    assert not errors, errors[:3]
    assert max(times) < 0.45, ("connections past the backlog wait for a SYN retry", sorted(times)[-5:])


# ---------------------------------------------------------------- browser (optional)

try:
    from playwright.sync_api import sync_playwright
    HAVE_PW = True
except Exception:       # pragma: no cover
    HAVE_PW = False


@pytest.fixture(scope="module")
def browser():
    if not HAVE_PW:
        pytest.skip("playwright is not installed")
    with sync_playwright() as pw:
        b, last = None, None
        for kw in (dict(channel="chrome"), dict(channel="msedge"), dict()):
            try:
                b = pw.chromium.launch(**kw)
                break
            except Exception as ex:      # no such browser here
                last = ex
        if b is None:
            pytest.skip(f"no browser could be launched: {str(last)[:80]!r}")
        yield b
        b.close()


SEEN = "try { localStorage.setItem('stage.quickstart.seen', '1'); } catch (e) {}"
OPEN_WAIT_MS = 45000


def open_panel(browser, url, init=None, seen=True, size=(1440, 900)):
    """seen=True: the quick-start overlay is marked as already seen, so it does not cover the page."""
    page = browser.new_page(viewport={"width": size[0], "height": size[1]})
    if seen:
        page.add_init_script(SEEN)
    if init:
        page.add_init_script(init)
    bad = []
    page.on("pageerror", lambda e: bad.append("pageerror: " + str(e)))

    def on_console(m):
        if m.type == "error" and not m.text.startswith("Failed to load resource"):
            bad.append(m.text)

    def on_response(r):                  # a 404 for a monitor frame is the normal "no renderer" answer; anything else is a bug
        if r.status >= 400 and "/monitor/" not in r.url and "/thumb/" not in r.url and not (r.status == 404 and r.url.endswith("/api/assistant")):       # a bare server here has no Assistant
            bad.append(f"{r.status} {r.url}")
    failed = []                          # a refused or reset request: the console line for it is filtered out above, so keep the url
    page.on("requestfailed", lambda r: failed.append(f"{r.url.rsplit('/', 1)[-1]} {r.failure}"))
    page.on("response", on_response)
    page.on("console", on_console)
    page.goto(url)
    try:                                 # generous but bounded: a busy machine can take a while to load some thirty modules
        page.wait_for_selector(".grid .colhead", timeout=OPEN_WAIT_MS)
        page.wait_for_selector(".cell:not(.empty)", timeout=OPEN_WAIT_MS)
    except Exception as ex:
        raise AssertionError(f"the panel did not draw its grid within {OPEN_WAIT_MS // 1000} s: {str(ex)[:120]!r}; page errors {bad[:3]}; failed requests {failed[:4]}; "
                             f"body {page.evaluate('document.body.innerText')[:200]!r}") from None
    return page, bad


def wait_for(cond, secs=8.0):
    end = time.time() + secs
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_browser_against_dev_server(browser, dev):
    mock = dev["mock"]
    page, bad = open_panel(browser, f"http://127.0.0.1:{dev['port']}/?k={TOKEN}")
    n0 = len(mock.log)
    page.locator(".colhead").first.click()
    assert wait_for(lambda: any(c.get("cmd") == "cue_column" and c.get("column") == 0 for c in mock.log[n0:])), mock.log[n0:]
    # the cue shows on the GO button and the column header
    page.wait_for_selector(".go.armed", timeout=5000)
    page.wait_for_selector(".colhead.cued", timeout=5000)
    # tapping a filled cell cues it and selects it for the clip panel
    page.locator(".cell:not(.empty)").nth(1).click()
    assert wait_for(lambda: any(c.get("cmd") == "cue_cell" for c in mock.log[n0:]))
    assert wait_for(lambda: any(c.get("cmd") == "select" for c in mock.log[n0:]))
    page.wait_for_selector(".p-clip .ctl")
    # the sound editor: add a driver on the first control
    page.locator(".p-clip .btn.sound").first.click()
    page.get_by_role("button", name="Sound band").click()
    assert wait_for(lambda: any(c.get("cmd") == "driver_add" for c in mock.log[n0:]))
    page.wait_for_selector(".drv-card", timeout=5000)
    page.get_by_role("button", name="Done").click()
    page.wait_for_selector(".p-clip .ctl.driven", timeout=5000)
    # keyboard: digit cues a column, space sends go
    page.keyboard.press("3")
    assert wait_for(lambda: any(c.get("cmd") == "cue_column" and c.get("column") == 2 for c in mock.log[n0:]))
    page.keyboard.press("Space")
    assert wait_for(lambda: any(c.get("cmd") == "go" for c in mock.log[n0:]))
    time.sleep(0.5)
    assert not bad, bad
    page.close()


@pytest.mark.parametrize("size", [(1440, 900), (1280, 720)])
def test_browser_everything_fits_one_screen(browser, dev, size):
    """4 layers, 8 columns: no page scroll, every region inside the viewport, all four layer rows visible."""
    page, bad = open_panel(browser, f"http://127.0.0.1:{dev['port']}/?k={TOKEN}")
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.wait_for_timeout(300)
    r = page.evaluate("""() => {
        const box = (s) => { const e = document.querySelector(s).getBoundingClientRect(); return [e.left, e.top, e.right, e.bottom]; };
        const gs = document.querySelector('.gridscroll');
        return {scrollH: document.documentElement.scrollHeight, scrollW: document.documentElement.scrollWidth, h: window.innerHeight, w: window.innerWidth,
                layers: document.querySelectorAll('.strip').length, cols: document.querySelectorAll('.colhead').length,
                gridFits: gs.scrollHeight <= gs.clientHeight + 1,
                rowH: document.querySelector('.cell').getBoundingClientRect().height,
                boxes: Object.fromEntries(['#monitors', '#grid', '#midbar', '#layerpanel', '#clippanel', '#browser'].map((s) => [s, box(s)]))};
    }""")
    assert r["layers"] == 4 and r["cols"] == 8
    assert r["scrollH"] <= r["h"] + 1 and r["scrollW"] <= r["w"] + 1, r
    assert 72 <= r["rowH"] <= 84, r
    assert r["gridFits"], r
    for name, (left, top, right, bottom) in r["boxes"].items():
        assert left >= -1 and top >= -1 and right <= r["w"] + 1 and bottom <= r["h"] + 1, (name, r["boxes"][name])
    page.close()


def test_browser_connection_banner(browser):
    from stage.panel import dev_server
    httpd, mock, stop = dev_server.serve(0, TOKEN, quiet=True)
    page, bad = open_panel(browser, f"http://127.0.0.1:{httpd.server_address[1]}/?k={TOKEN}")
    stop()
    page.wait_for_selector("#banner:not([hidden])", timeout=10000)
    page.close()


# ---------------------------------------------------------------- hardening (stalls, keys, values, editor, memory)

COUNT_BLOBS = """(() => { window.__created = 0; window.__revoked = 0;
  const c = URL.createObjectURL, r = URL.revokeObjectURL;
  URL.createObjectURL = function (b) { window.__created++; return c.call(URL, b); };
  URL.revokeObjectURL = function (u) { window.__revoked++; return r.call(URL, u); }; })()"""


@pytest.fixture
def fresh():
    """A mock of its own, so a test may stall it or change its show without touching the others."""
    from stage.panel import dev_server
    made = []

    def make(**kw):
        httpd, mock, stop = dev_server.serve(0, TOKEN, quiet=True, **kw)
        made.append((mock, stop))
        return dict(port=httpd.server_address[1], mock=mock, url=f"http://127.0.0.1:{httpd.server_address[1]}/?k={TOKEN}")
    yield make
    for mock, stop in made:
        mock.stall = False
        stop()


def sent(mock, name, since=0):
    return [c for c in mock.log[since:] if c.get("cmd") == name]


def test_browser_stalled_connection_banner_and_no_late_replay(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.wait_for_timeout(400)
    n0 = len(mock.log)
    mock.stall = True                                   # a half-open connection: requests are never answered
    page.keyboard.press("Space")                       # GO during the outage
    page.locator('[data-ui="midbar.master"] input[type=range]').fill("0.41")
    page.wait_for_selector("#banner:not([hidden])", timeout=14000)       # two timed-out polls in a row
    page.wait_for_function("document.querySelector('#toasts').innerText.includes('Not sent: GO (connection lost)')", timeout=12000)
    page.wait_for_function("document.querySelector('#toasts').innerText.includes('older than 3 s')", timeout=12000)
    mock.stall = False
    page.wait_for_selector("#banner[hidden]", state="attached", timeout=8000)     # the first success clears it
    page.wait_for_timeout(1500)
    assert not sent(mock, "go", n0), "a GO pressed during the outage must never fire later"
    assert not [c for c in sent(mock, "set", n0) if c.get("value") == 0.41], "an old value must not be replayed"
    page.keyboard.press("3")                           # the sender is not stuck: a new command goes through
    assert wait_for(lambda: any(c.get("column") == 2 for c in sent(mock, "cue_column", n0)))
    page.close()


def test_browser_held_keys_do_not_repeat(browser, dev):
    mock = dev["mock"]
    page, bad = open_panel(browser, f"http://127.0.0.1:{dev['port']}/?k={TOKEN}")
    n0 = len(mock.log)
    for key in ("t", "Space"):
        for _ in range(8):
            page.keyboard.down(key)                    # the second and later downs are auto-repeats
        page.keyboard.up(key)
    page.wait_for_timeout(500)
    assert len(sent(mock, "tap", n0)) == 1 and len(sent(mock, "go", n0)) == 1, mock.log[n0:]
    page.close()


def test_browser_escape_closes_sheet_then_menu_then_cancels(browser, dev):
    mock = dev["mock"]
    page, bad = open_panel(browser, f"http://127.0.0.1:{dev['port']}/?k={TOKEN}")
    n0 = len(mock.log)
    page.locator(".midbar .faders .btn.sound").first.click()
    page.wait_for_selector(".drv-sheet")
    page.keyboard.press("Escape")
    page.wait_for_selector(".drv-sheet", state="detached")
    page.get_by_role("button", name="Load").click()
    page.wait_for_selector(".popover")
    page.keyboard.press("Escape")
    page.wait_for_selector(".popover", state="detached")
    page.wait_for_timeout(300)
    assert not sent(mock, "cancel", n0), "Escape closed things; it must not also cancel the cue"
    page.keyboard.press("Escape")
    assert wait_for(lambda: sent(mock, "cancel", n0))
    page.close()


def test_browser_tap_carries_its_time_and_goes_alone(browser, dev):
    mock = dev["mock"]
    page, bad = open_panel(browser, f"http://127.0.0.1:{dev['port']}/?k={TOKEN}")
    bodies = []
    page.on("request", lambda r: bodies.append(json.loads(r.post_data)) if r.method == "POST" and "/api/cmd" in r.url else None)
    n0 = len(mock.log)
    for _ in range(3):
        page.keyboard.press("t")
        page.wait_for_timeout(60)
    assert wait_for(lambda: len(sent(mock, "tap", n0)) == 3)
    taps = sent(mock, "tap", n0)
    assert all(isinstance(c.get("t"), (int, float)) for c in taps), taps
    assert taps[0]["t"] < taps[1]["t"] < taps[2]["t"]
    alone = [b for b in bodies if any(c.get("cmd") == "tap" for c in b)]
    assert len(alone) == 3 and all(len(b) == 1 for b in alone), alone
    page.close()


def test_browser_every_api_request_carries_the_token_header(browser, fresh):
    d = fresh(monitors=True)
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.add_init_script(SEEN)           # the quick start opens by itself on a first run and would catch the click below
    seen = []
    page.on("request", lambda r: seen.append((r.method, r.url, r.headers.get("x-token"))))
    page.goto(d["url"])
    page.wait_for_selector(".cell:not(.empty)")
    page.locator(".cell:not(.empty)").first.click()
    page.keyboard.press("Space")
    page.wait_for_timeout(800)
    api = [x for x in seen if "/api/" in x[1] or x[0] == "POST"]
    assert len(api) > 5
    assert all(tok == TOKEN for _, _, tok in api), [x for x in api if x[2] != TOKEN]
    assert any("/thumb/" in u for _, u, _ in seen)
    page.close()


def test_dev_server_wants_the_header_for_api_and_posts(fresh):
    d = fresh()
    p = d["port"]
    assert get(p, "/api/live", token=None)[0] == 403
    rq = urllib.request.Request(f"http://127.0.0.1:{p}/api/live?k={TOKEN}")
    with pytest.raises(urllib.error.HTTPError) as ex:
        urllib.request.urlopen(rq, timeout=5)
    assert ex.value.code == 403, "?k= is only for the page, /static, /thumb and /monitor"
    rq = urllib.request.Request(f"http://127.0.0.1:{p}/thumb/clip00-neon-city?k={TOKEN}")
    assert urllib.request.urlopen(rq, timeout=5).status == 200
    assert "values" in gj(p, "/api/live")
    rev = gj(p, "/api/live")["revision"]
    post(p, "/api/cmd", [dict(cmd="set", path="comp/master", value=0.3)])
    time.sleep(0.3)
    live = gj(p, "/api/live")
    assert live["revision"] == rev and live["values"]["comp/master"] == pytest.approx(0.3)
    assert {"comp/crossfade", "comp/macro7", "layer/3/opacity"} <= set(live["values"])


def test_browser_values_follow_another_panel_without_refetching_structure(browser, fresh):
    d = fresh()
    mock = d["mock"]
    a, bad_a = open_panel(browser, d["url"])
    b, bad_b = open_panel(browser, d["url"])
    a.wait_for_timeout(600)
    hits = mock.hits["/api/structure"]
    b.locator('[data-ui="midbar.master"] input[type=range]').fill("0.37")
    a.wait_for_function("Math.abs(Number(document.querySelector('[data-ui=\"midbar.master\"] input[type=range]').value) - 0.37) < 0.01", timeout=1500)
    assert mock.hits["/api/structure"] == hits, "a plain set must not cost a structure refetch"
    # the clip panel's controls follow too (selected clip): move one from page b through a command
    a.locator(".cell:not(.empty)").first.click()
    a.wait_for_selector(".p-clip .ctl input[type=range]")
    assert wait_for(lambda: mock.sel_cell is not None)
    path = "clip/" + "/".join(str(x) for x in mock.sel_cell) + "/opacity"
    hits = mock.hits["/api/structure"]
    post(d["port"], "/api/cmd", [dict(cmd="set", path=path, value=0.21)])
    a.wait_for_function("""() => { const el = [...document.querySelectorAll('.p-clip .ctl')].find((c) => c.querySelector('.clabel').textContent === 'Opacity');
        return el && Math.abs(Number(el.querySelector('input').value) - 0.21) < 0.01; }""", timeout=1500)
    assert mock.hits["/api/structure"] == hits
    a.close()
    b.close()


def test_browser_slider_is_not_overwritten_while_dragging_or_just_after(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    page.wait_for_timeout(400)
    sl = page.locator('[data-ui="midbar.master"] input[type=range]')
    box = sl.bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.25, box["y"] + box["height"] / 2, steps=4)
    page.wait_for_timeout(300)                          # let the drag's own values reach the server
    mine = float(sl.input_value())
    post(d["port"], "/api/cmd", [dict(cmd="set", path="comp/master", value=0.95)])    # another panel
    page.wait_for_timeout(500)
    assert float(sl.input_value()) == pytest.approx(mine), "an incoming value overwrote a slider being dragged"
    page.mouse.up()
    page.wait_for_timeout(150)
    assert float(sl.input_value()) == pytest.approx(mine), "the slider snapped back within 400 ms of the release"
    page.wait_for_function("Math.abs(Number(document.querySelector('[data-ui=\"midbar.master\"] input[type=range]').value) - 0.95) < 0.01", timeout=2000)
    page.close()


def two_fx_types(port):
    meta = gj(port, "/api/meta")
    return [k for k, v in meta["effects"].items() if v.get("params")][:2]


def test_browser_sound_editor_closes_when_its_effect_moves(browser, fresh):
    d = fresh()
    p, mock = d["port"], d["mock"]
    t1, t2 = two_fx_types(p)
    post(p, "/api/cmd", [dict(cmd="fx_add", target="layer/0", type=t1), dict(cmd="fx_add", target="layer/0", type=t2)])
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector(".p-layer .fx")
    assert page.locator(".p-layer .fx").count() == 2
    page.locator(".p-layer .fx").nth(0).locator(".btn.sound").first.click()
    page.wait_for_selector(".drv-sheet")
    post(p, "/api/cmd", [dict(cmd="fx_move", target="layer/0", index=0, to=1)])     # the effect at position 0 is now another type
    page.wait_for_selector(".drv-sheet", state="detached", timeout=4000)
    assert "That control changed, editor closed" in page.locator("#toasts").inner_text()
    assert not sent(mock, "driver_update")
    # removing the effect the editor is on closes it as well
    page.locator(".p-layer .fx").nth(0).locator(".btn.sound").first.click()
    page.wait_for_selector(".drv-sheet")
    post(p, "/api/cmd", [dict(cmd="fx_remove", target="layer/0", index=0), dict(cmd="fx_remove", target="layer/0", index=0)])
    page.wait_for_selector(".drv-sheet", state="detached", timeout=4000)
    page.close()


def test_browser_sound_editor_refreshes_and_closes_when_drivers_shrink(browser, fresh):
    d = fresh()
    p, mock = d["port"], d["mock"]
    spec = gj(p, "/api/meta")["drivers"]["kinds"]["lfo"]
    page, bad = open_panel(browser, d["url"])
    page.locator(".midbar .faders .btn.sound").first.click()          # A / B
    page.wait_for_selector(".drv-sheet")
    post(p, "/api/cmd", [dict(cmd="driver_add", path="comp/crossfade", spec=spec)] * 2)     # from "another panel"
    page.wait_for_function("document.querySelectorAll('.drv-card').length === 2", timeout=4000)
    page.locator(".drv-card").nth(1).locator(".drv-card-head .btn.toggle").click()           # edit the driver at index 1
    post(p, "/api/cmd", [dict(cmd="driver_remove", path="comp/crossfade", index=1), dict(cmd="driver_remove", path="comp/crossfade", index=0)])
    page.wait_for_selector(".drv-sheet", state="detached", timeout=4000)
    assert "That control changed, editor closed" in page.locator("#toasts").inner_text()
    page.close()


def test_browser_step_editor_highlights_the_playing_step(browser, fresh):
    d = fresh()
    p = d["port"]
    spec = gj(p, "/api/meta")["drivers"]["kinds"]["step"]
    post(p, "/api/cmd", [dict(cmd="driver_add", path="comp/crossfade", spec=dict(spec, steps=[1, 0, 0.5, 0.25], rate_beats=0.5))])
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector(".midbar .faders .btn.sound")
    page.wait_for_function("document.querySelector('.midbar .faders .btn.sound').textContent.includes('1')", timeout=4000)
    page.locator(".midbar .faders .btn.sound").first.click()
    page.wait_for_selector(".drv-card .stepbar")
    seen = set()
    for _ in range(25):
        now = page.evaluate("[...document.querySelectorAll('.drv-card .steps .stepbar')].map((e, i) => e.classList.contains('now') ? i : -1).filter((i) => i >= 0)")
        assert len(now) <= 1, now
        seen.update(now)
        page.wait_for_timeout(110)
    assert len(seen) >= 3, seen
    page.close()


def test_browser_tempo_can_be_typed(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    n0 = len(mock.log)
    page.locator("button.bpm").click()
    page.locator("input.bpmedit").fill("133.5")
    page.keyboard.press("Enter")
    assert wait_for(lambda: [c for c in sent(mock, "bpm", n0) if c["value"] == 133.5])
    page.wait_for_selector("input.bpmedit", state="hidden")
    page.locator("button.bpm").click()
    page.locator("input.bpmedit").fill("999")
    page.keyboard.press("Enter")
    assert wait_for(lambda: [c for c in sent(mock, "bpm", n0) if c["value"] == 300])
    n1 = len(mock.log)
    page.locator("button.bpm").click()
    page.locator("input.bpmedit").fill("77")
    page.keyboard.press("Escape")
    page.wait_for_selector("input.bpmedit", state="hidden")
    page.wait_for_timeout(300)
    assert not [c for c in sent(mock, "bpm", n1)], "Escape must cancel"
    assert not sent(mock, "cancel", n0), "Escape in the tempo box must not cancel the cue"
    page.close()


def test_browser_monitor_frame_urls_are_revoked(browser, fresh):
    d = fresh(monitors=True)
    page, bad = open_panel(browser, d["url"], init=COUNT_BLOBS)
    page.wait_for_function("window.__created > 24", timeout=15000)
    c, r = page.evaluate("[window.__created, window.__revoked]")
    assert c - r <= 16, (c, r)           # about a dozen thumbnails and two monitor frames stay; every older frame is revoked
    page.close()


def test_browser_thumbnail_urls_are_capped_and_revoked(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"], init=COUNT_BLOBS)
    ids = [c["id"] for c in d["mock"].clips]
    size = page.evaluate("""async (ids) => {
        const m = await import('/static/thumbs.js');
        m.setThumbPinned(() => new Set());
        m.setThumbCap(4);
        for (const id of ids) m.thumbInto(document.createElement('img'), id);
        await new Promise((r) => setTimeout(r, 1500));
        return m.thumbStats().size; }""", ids)
    assert size <= 4
    c, r = page.evaluate("[window.__created, window.__revoked]")
    assert c - r <= 4, (c, r)
    page.close()


def test_browser_error_toasts_are_not_shown_twice_after_many(browser, fresh):
    d = fresh()
    p = d["port"]
    page, bad = open_panel(browser, d["url"])
    page.evaluate("""() => { window.__toasts = 0; new MutationObserver((ms) => { for (const m of ms) window.__toasts += m.addedNodes.length; })
        .observe(document.getElementById('toasts'), { childList: true }); }""")
    total = 0
    for _ in range(70):                                  # 560 distinct rejected commands, eight per poll
        post(p, "/api/cmd", [dict(cmd="nope")] * 8)
        total += 8
        page.wait_for_timeout(95)
    page.wait_for_timeout(500)
    shown = page.evaluate("window.__toasts")
    assert total > 500 and shown <= total, (shown, total)
    assert shown >= total * 0.9, (shown, total)
    page.close()


def test_browser_rebuilding_the_grid_and_library_attaches_no_listeners_to_cells(browser, fresh):
    d = fresh()
    init = """(() => { window.__adds = {}; const add = EventTarget.prototype.addEventListener;
      EventTarget.prototype.addEventListener = function (t, f, o) {
        const c = this && typeof this.className === 'string' ? this.className : '';
        for (const k of ['cell', 'colhead', 'lcard', 'cmenu']) if (c.split(' ').includes(k)) window.__adds[k] = (window.__adds[k] || 0) + 1;
        return add.call(this, t, f, o); }; })()"""
    page, bad = open_panel(browser, d["url"], init=init)
    page.wait_for_selector(".lcard")
    post(d["port"], "/api/cmd", [dict(cmd="column_add", deck=0)])
    page.wait_for_function("document.querySelectorAll('.colhead').length === 9", timeout=4000)
    assert page.evaluate("window.__adds") == {}, "cells, column heads and library cards must use delegated listeners"
    # and the delegated listeners still work
    n0 = len(d["mock"].log)
    page.locator(".colhead").nth(8).click()
    assert wait_for(lambda: [c for c in sent(d["mock"], "cue_column", n0) if c["column"] == 8])
    page.locator(".lcard").first.click()
    page.close()


def test_browser_polling_pauses_when_hidden_and_resumes_at_once(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    reqs = []
    page.on("request", lambda r: reqs.append(r.url) if ("/api/" in r.url or "/monitor/" in r.url) else None)
    page.evaluate("""() => { window.__hid = true; Object.defineProperty(document, 'hidden', { configurable: true, get: () => window.__hid });
        document.dispatchEvent(new Event('visibilitychange')); }""")
    page.wait_for_timeout(700)                           # a request already in flight may finish
    n = len(reqs)
    page.wait_for_timeout(1500)
    assert len(reqs) == n, reqs[n:]
    page.evaluate("() => { window.__hid = false; document.dispatchEvent(new Event('visibilitychange')); }")
    assert wait_for(lambda: len(reqs) > n, 0.5), "polling must resume the moment the tab is shown"
    page.close()


# ---------------------------------------------------------------- second review (neon): B2 B3 H9 M5-M9 L1 L5 L6 L7

def master_base(mock):
    return mock.comp.bank.base("master")


def black_button(page):
    return page.locator("button.black")


def test_browser_drag_released_outside_the_slider_does_not_freeze_it(browser, fresh):
    """B3: a drag ended away from the slider (or never ended: lost pointerup, window blur) must not block later updates."""
    d = fresh()
    port = d["port"]
    page, bad = open_panel(browser, d["url"])
    page.wait_for_timeout(300)
    sl = page.locator('[data-ui="midbar.master"] input[type=range]')
    box = sl.bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.9, box["y"] + box["height"] / 2, steps=3)
    page.mouse.move(box["x"] + box["width"] + 300, box["y"] + 400, steps=5)        # well outside the slider
    page.mouse.up()
    page.wait_for_timeout(700)
    post(port, "/api/cmd", [dict(cmd="set", path="comp/master", value=0.123)])
    page.wait_for_function("Math.abs(Number(document.querySelector('[data-ui=\"midbar.master\"] input[type=range]').value) - 0.123) < 0.01", timeout=2500)
    page.close()


def test_browser_lost_pointerup_is_ended_by_blur_and_by_a_timeout(browser, fresh):
    d = fresh()
    port = d["port"]
    page, bad = open_panel(browser, d["url"])
    page.wait_for_timeout(300)
    # a pointerdown whose pointerup never arrives: window blur ends it
    page.evaluate("() => { const i = document.querySelector('[data-ui=\"midbar.master\"] input[type=range]'); i.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, pointerId: 77 })); }")
    post(port, "/api/cmd", [dict(cmd="set", path="comp/master", value=0.456)])
    page.wait_for_timeout(700)
    page.evaluate("() => window.dispatchEvent(new Event('blur'))")
    page.wait_for_function("Math.abs(Number(document.querySelector('[data-ui=\"midbar.master\"] input[type=range]').value) - 0.456) < 0.01", timeout=2500)
    # and one that is never ended at all is cleared by the 5 s safety timeout
    page.evaluate("() => { const i = document.querySelector('[data-ui=\"midbar.master\"] input[type=range]'); i.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, pointerId: 78 })); }")
    post(port, "/api/cmd", [dict(cmd="set", path="comp/master", value=0.789)])
    page.wait_for_function("Math.abs(Number(document.querySelector('[data-ui=\"midbar.master\"] input[type=range]').value) - 0.789) < 0.01", timeout=8000)
    page.close()


def test_browser_double_tap_launches_on_the_unit_and_leaves_no_cue(browser, fresh):
    """H9: the second tap launches with the middle bar's unit; the first tap has already cued (no 350 ms wait)."""
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator(".midbar select").first.select_option("beat")
    n0 = len(mock.log)
    cell = page.locator(".cell:not(.empty)").first
    cell.dblclick()
    assert wait_for(lambda: sent(mock, "launch_cell", n0))
    assert "unit" not in sent(mock, "launch_cell", n0)[0], "the engine resolves the step: clip, then column, then the setting"
    assert wait_for(lambda: mock.launch_unit == "beat"), "the Launch on selector is the setting the launch falls back to"
    page.wait_for_timeout(900)                         # past the double-tap window
    # the first tap cues at once (no waiting to see whether a second follows); the launch is the second tap's
    order = [c["cmd"] for c in mock.log[n0:] if c.get("cmd") in ("cue_cell", "launch_cell")]
    assert order == ["cue_cell", "launch_cell"], order
    legend = page.locator(".corner").get_attribute("title")
    assert "double-tap launches it on the next beat" in legend, legend
    page.locator(".midbar select").first.select_option("now")
    assert "launches it now" in page.locator(".corner").get_attribute("title")
    # a single tap still cues, after the window
    n1 = len(mock.log)
    page.locator(".cell:not(.empty)").nth(2).click()
    assert wait_for(lambda: sent(mock, "cue_cell", n1))
    page.close()


def test_browser_shortcuts_are_ignored_while_a_sheet_or_menu_is_open(browser, fresh):
    """M8: only Escape does anything while the Sound sheet is open. A menu also keeps the editing keys out, but lets the show
    keys (Space, T, R, Shift+B, N, X) through: see test_browser_show_keys_keep_their_meaning_while_a_menu_is_open."""
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    for opener in ("sheet", "menu"):
        if opener == "sheet":
            page.locator(".midbar .faders .btn.sound").first.click()
            page.wait_for_selector(".drv-sheet")
        else:
            page.get_by_role("button", name="Load").click()
            page.wait_for_selector(".popover")
        n0 = len(mock.log)
        for key in (("t", "r", "1", "Space", "Control+z", "Control+y") if opener == "sheet" else ("1", "Control+z", "Control+y")):
            page.keyboard.press(key)
        page.wait_for_timeout(500)
        shortcut = [c for c in mock.log[n0:] if c.get("cmd") in ("tap", "resync", "cue_column", "go", "undo", "redo")]
        assert not shortcut, (opener, shortcut)
        page.keyboard.press("Escape")
        page.wait_for_selector(".drv-sheet" if opener == "sheet" else ".popover", state="detached")
    page.close()


def test_browser_preview_and_grid_show_every_pending_launch(browser, fresh):
    """M9: during the countdown the preview names the pending clips; the grid marks every launch in pending_all."""
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    mock.bpm, mock.beat = 20.0, 20.2                   # slow clock: next beat is 21, next phrase is 32
    sel = page.locator(".midbar select").first
    sel.select_option("phrase")
    page.locator(".colhead").first.click()
    page.wait_for_selector(".go.armed")
    page.locator("button.go").click()
    assert wait_for(lambda: mock.transport.state()["pending"] is not None)
    page.wait_for_timeout(400)
    prev = page.locator(".monbox.prev .mon-text").inner_text()
    assert "Nothing cued" not in prev and prev.strip(), prev
    # two more launches on other layers with a different unit: both are drawn, not only the earliest
    sel.select_option("beat")
    cells = page.locator(".cell:not(.empty)")
    page.locator(".cell[data-l='3']:not(.empty)").first.dblclick()
    assert wait_for(lambda: len(mock.transport.state()["pending_all"]) >= 2)
    n_pending = sum(1 for p in mock.transport.state()["pending_all"] for c in p["cells"].values() if c is not None)   # a stop is not a cell
    page.wait_for_timeout(300)
    marked = page.locator(".cell.cued, .cell.pending").count()
    assert marked >= n_pending - 0 and marked >= 2, (marked, n_pending, mock.transport.state()["pending_all"])
    page.close()


def test_browser_sound_editor_follows_layer_and_driver_identity(browser, fresh):
    """M5: removing a layer under an open editor, or the driver at an edited index, closes it instead of editing another."""
    d = fresh()
    p = d["port"]
    kinds = gj(p, "/api/meta")["drivers"]["kinds"]
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector(".strip")
    # an open editor on layer 2's opacity (the grid strip lists layer 4 first)
    page.locator(".strip").nth(2).locator(".sound, input[type=range]").first.wait_for()
    page.locator(".strip").nth(0).locator("button.sname").click()           # select layer 4 so its panel shows the Sound button
    page.wait_for_selector(".p-layer .btn.sound")
    page.locator(".p-layer .btn.sound").first.click()
    page.wait_for_selector(".drv-sheet")
    post(p, "/api/cmd", [dict(cmd="layer_remove", layer=0)])
    page.wait_for_selector(".drv-sheet", state="detached", timeout=4000)
    assert "That control changed" in page.locator("#toasts").inner_text()
    # a driver removed from under an edit in progress
    page.locator(".midbar .faders .btn.sound").first.click()
    post(p, "/api/cmd", [dict(cmd="driver_add", path="comp/crossfade", spec=kinds["audio"]), dict(cmd="driver_add", path="comp/crossfade", spec=kinds["lfo"])])
    page.wait_for_function("document.querySelectorAll('.drv-card').length === 2", timeout=4000)
    page.locator(".drv-card").nth(0).locator(".drv-card-head .btn.toggle").click()
    assert wait_for(lambda: sent(d["mock"], "driver_update"))             # the edit has reached the server; now another panel removes the driver
    post(p, "/api/cmd", [dict(cmd="driver_remove", path="comp/crossfade", index=0)])
    page.wait_for_selector(".drv-sheet", state="detached", timeout=4000)
    page.close()


def test_browser_transition_edit_survives_a_stale_structure(browser, fresh):
    """M6: a structure that predates a local slider edit must not put the old value back into the next command."""
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator("details[data-fold=transition] summary").click()           # folded away until wanted
    page.wait_for_selector(".p-layer .ctlgrid input[type=range]")
    n0 = len(mock.log)
    page.evaluate("""async () => {
        const st = await import('/static/state.js');
        const sl = [...document.querySelectorAll('.p-layer .ctlgrid input[type=range]')];       // beats, soft, x, y
        const put = (i, v) => { sl[i].value = v; sl[i].dispatchEvent(new Event('input', { bubbles: true })); };
        put(0, 4);
        st.emit('structure', st.S.comp);              // a structure computed before the beats edit arrives
        put(1, 0.5);
    }""")
    assert wait_for(lambda: [c for c in sent(mock, "layer_set", n0) if "transition" in c])
    last = [c for c in sent(mock, "layer_set", n0) if "transition" in c][-1]["transition"]
    assert last["beats"] == pytest.approx(4, abs=0.05) and last["soft"] == pytest.approx(0.5, abs=0.01), last
    page.close()


def test_browser_two_quick_adjustments_do_not_reset_to_default(browser, fresh):
    """M7: two quick drags or clicks at different spots are not a double-tap; a true double-tap at one spot still resets."""
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.wait_for_timeout(300)
    sl = page.locator('[data-ui="midbar.master"] input[type=range]')
    box = sl.bounding_box()
    y = box["y"] + box["height"] / 2
    page.mouse.click(box["x"] + box["width"] * 0.2, y)
    page.mouse.click(box["x"] + box["width"] * 0.6, y)
    page.wait_for_timeout(600)
    assert 0.45 < master_base(mock) < 0.75, master_base(mock)          # not snapped back to the default 1.0
    page.mouse.click(box["x"] + box["width"] * 0.3, y)
    page.mouse.click(box["x"] + box["width"] * 0.3, y)
    page.wait_for_timeout(600)
    assert master_base(mock) == pytest.approx(1.0), "a double-tap at one spot keeps resetting to the default"
    page.close()


def test_browser_library_retries_after_a_failed_first_load(browser, fresh):
    """L1: a library or tags request that failed on load is tried again by itself."""
    d = fresh()
    mock = d["mock"]
    mock.stall, mock.stall_only = True, ("/api/library", "/api/tags")
    page, bad = open_panel(browser, d["url"])
    page.wait_for_timeout(3200)                        # past the 2.5 s timeout: the first load has failed
    assert page.locator(".lcard").count() == 0
    mock.stall = False
    page.wait_for_selector(".lcard", timeout=12000)
    page.wait_for_selector(".chip", timeout=5000)
    page.close()


def test_browser_missing_thumbnail_is_tried_again_after_a_rescan(browser, fresh):
    """L5: a 404 thumbnail is not cached forever; and a thumbnail on screen is never revoked by the LRU."""
    d = fresh()
    mock = d["mock"]
    victim = mock.clips[0]["id"]
    mock.no_thumbs.add(victim)
    page, bad = open_panel(browser, d["url"], init=COUNT_BLOBS)
    page.wait_for_selector(".lcard")
    page.wait_for_timeout(500)
    card = page.locator(f".lcard[data-id='{victim}'] img")
    assert "nothumb" in (card.get_attribute("class") or "")
    mock.no_thumbs.clear()
    page.get_by_role("button", name="Rescan the library").click()
    page.wait_for_function(f"(() => {{ const i = document.querySelector(\".lcard[data-id='{victim}'] img\"); return i && i.src.startsWith('blob:'); }})()", timeout=8000)
    # a thumbnail in a grid cell survives a tiny cap
    ok = page.evaluate("""async () => {
        const m = await import('/static/thumbs.js');
        m.setThumbCap(1);
        const img = document.querySelector('.cell:not(.empty) img.cthumb');
        const r = await fetch(img.src);
        return r.ok; }""")
    assert ok, "a thumbnail shown in the grid was revoked by the cache limit"
    page.close()


def test_dev_server_second_review_fixes(fresh):
    """L6: no unbounded read of an unauthorised body, comp meters, the source filter, a clean 400 for a bad order."""
    import socket
    d = fresh()
    p = d["port"]
    s = socket.create_connection(("127.0.0.1", p), timeout=3)
    s.sendall(b"POST /api/cmd HTTP/1.1\r\nHost: x\r\nContent-Length: 90000000\r\n\r\n")
    got = s.recv(200)
    s.close()
    assert got.startswith(b"HTTP/1.0 403") or got.startswith(b"HTTP/1.1 403"), got
    assert get(p, "/api/library?order=bogus")[0] == 400
    ingest = gj(p, "/api/library?source=loopkit.from_recording")
    assert ingest["total"] == 2 and all(c["source"] == "loopkit.from_recording" for c in ingest["clips"])
    post(p, "/api/cmd", [dict(cmd="driver_add", path="comp/master", spec=gj(p, "/api/meta")["drivers"]["kinds"]["lfo"])])
    assert wait_for(lambda: "comp/master" in gj(p, "/api/live")["meters"])


def test_browser_command_payloads_have_the_keys_the_contract_needs(browser, fresh):
    """L7 (panel part): the shapes of what the panel sends, not just the names."""
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator(".colhead").first.click()
    page.locator(".cell:not(.empty)").nth(1).click()
    page.wait_for_timeout(500)
    page.keyboard.press("Space")
    page.keyboard.press("t")
    page.keyboard.press("r")
    page.locator('[data-ui="midbar.master"] input[type=range]').fill("0.5")
    page.locator(".p-clip .btn.sound").first.click()
    page.get_by_role("button", name="Sound band").click()
    page.wait_for_timeout(600)
    page.keyboard.press("Escape")
    page.locator("button.black").click()
    page.wait_for_timeout(500)
    num = (int, float)
    shapes = {
        "cue_column": dict(deck=int, column=int), "cue_cell": dict(deck=int, layer=int, column=int), "go": {},
        "tap": dict(t=num), "resync": {}, "set": dict(path=str, value=num), "select": {}, "driver_add": dict(path=str, spec=dict),
    }
    seen = set()
    for c in mock.log:
        want = shapes.get(c.get("cmd"))
        if want is None:
            continue
        seen.add(c["cmd"])
        for key, typ in want.items():
            assert key in c and isinstance(c[key], typ) and not isinstance(c[key], bool), c
        if c["cmd"] == "go" and "unit" in c:        # plain GO names none (the engine resolves it); GO NOW says "now"
            assert c["unit"] == "now", c
    assert seen >= {"cue_column", "cue_cell", "go", "tap", "resync", "set", "select", "driver_add"}, seen
    page.close()


# ---------------------------------------------------------------- add video (library import)

def video(name="clip.mp4", size=300_000):
    return {"name": name, "mimeType": "video/mp4", "buffer": b"v" * size}


def choose(page, *files):
    page.set_input_files("input.filein", list(files))
    page.wait_for_selector(".imp-sheet")


def start(page):
    page.locator(".imp-sheet").get_by_role("button", name="Start").click()
    page.wait_for_selector(".imp-sheet", state="detached")


def test_add_video_takes_still_images_too():
    from loopkit.stills import IMAGE_EXTS
    js = (PANEL / "importer.js").read_text("utf-8")
    accept = re.search(r"accept: '([^']+)'", js).group(1).split(",")
    allowed = re.search(r"const IMAGES = \[([^\]]+)\]", js).group(1)
    assert "...IMAGES" in re.search(r"const ALLOWED = \[([^\]]+)\]", js).group(1)
    for e in IMAGE_EXTS:
        assert e in accept, f"the file chooser does not offer {e}"
        assert f"'{e}'" in allowed, f"a dropped {e} file would be skipped"
    assert "video/*" in accept
    assert "Add video or image" in js
    assert "image" in (PANEL / "help.js").read_text("utf-8").split("'Add video'", 1)[1].split("\n", 1)[0]
    assert "image" in (PANEL / "browser.js").read_text("utf-8").split("No clips in the library yet", 1)[1].split("\n", 1)[0]


def test_browser_add_image_sends_one_length_and_no_closure(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    choose(page, {"name": "Buddha.png", "mimeType": "image/png", "buffer": b"p" * 2000})
    sheet = page.locator(".imp-sheet")
    assert sheet.get_attribute("aria-label") == "Add video or image"
    assert sheet.locator("input[aria-label='Name']").input_value() == "Buddha"
    assert sheet.locator("button.toggle").count() == 0 and sheet.locator("select[aria-label='Loop closure']").count() == 0
    assert "one clip" in sheet.inner_text()
    start(page)
    assert wait_for(lambda: mock.import_log and mock.imports and mock.imports[-1]["state"] == "done")
    log = mock.import_log[-1]
    assert log["filename"] == "Buddha.png" and log["query"]["beats"] == "4" and "closure" not in log["query"], log
    page.wait_for_function("document.querySelector('.imports').innerText.includes('Done')", timeout=6000)
    assert not bad, bad
    page.close()


def test_import_sheet_asks_where_the_file_is_from():
    js = (PANEL / "importer.js").read_text("utf-8")
    assert "Where is this from?" in js and "Credit / source" in js
    for v, label in (("made", "I made it"), ("owned", "I own it or have rights"), ("external", "From somewhere else")):
        assert f"['{v}', '{label}']" in js, v
    assert "q.set('origin'" in js and "q.set('credit'" in js
    assert re.search(r"localStorage\.(get|set)Item\(ORIGIN_KEY", js)          # the last choice is remembered
    assert "DEFAULT_ORIGIN = 'external'" in js                                  # the safe default
    from loopkit.sidecar import MAX_CREDIT
    assert f"const MAX_CREDIT = {MAX_CREDIT};" in js and "maxlength: MAX_CREDIT" in js


def test_browser_import_sends_where_the_file_is_from_and_remembers_it(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    choose(page, {"name": "Buddha.png", "mimeType": "image/png", "buffer": b"p" * 2000})
    sheet = page.locator(".imp-sheet")
    pick = sheet.locator("select[aria-label='Where is this from?']")
    assert pick.input_value() == "external"                                     # the safe default
    pick.select_option("owned")
    sheet.locator("input[aria-label='Credit / source']").fill("  https://example.org/buddha ")
    start(page)
    assert wait_for(lambda: mock.import_log and mock.imports and mock.imports[-1]["state"] == "done")
    q = mock.import_log[-1]["query"]
    assert q["origin"] == "owned" and q["credit"] == "https://example.org/buddha", q
    choose(page, video("next.mp4"))                                              # a video too, and the choice is remembered
    sheet = page.locator(".imp-sheet")
    assert sheet.locator("select[aria-label='Where is this from?']").input_value() == "owned"
    assert sheet.locator("input[aria-label='Credit / source']").input_value() == ""
    start(page)
    assert wait_for(lambda: len(mock.import_log) == 2 and mock.imports[-1]["state"] == "done")
    q = mock.import_log[-1]["query"]
    assert q["origin"] == "owned" and "credit" not in q, q
    assert not bad, bad
    page.close()


def test_browser_add_video_uploads_shows_progress_states_and_new_clips(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.import_chunk_delay, mock.import_steps = 0.01, (1.2, 1.2)
    page, bad = open_panel(browser, d["url"])
    polls = []
    page.on("request", lambda r: polls.append(r.url) if r.url.endswith("/api/library/imports") else None)
    size = 6_000_000
    choose(page, video("veo shot.mp4", size))
    sheet = page.locator(".imp-sheet")
    assert sheet.locator("input[aria-label='Name']").input_value() == "veo shot"
    assert "whole beats at this tempo" in sheet.inner_text()
    assert all(b.get_attribute("aria-pressed") == "true" for b in sheet.locator("button.toggle").all())      # all three lengths
    sheet.locator("input[aria-label='Name']").fill("My Veo")
    sheet.get_by_role("button", name="Add tag veo").click()
    sheet.locator("input[aria-label='Tags']").fill("night")
    sheet.locator("input[aria-label='Tags']").press("Enter")
    sheet.get_by_role("button", name="16 beats").click()
    sheet.locator("input[aria-label='Tempo to cut at']").fill("100")
    sheet.locator("select[aria-label='Loop closure']").select_option("crossfade")
    start(page)
    seen = set()
    end = time.time() + 15
    while time.time() < end:
        v = page.evaluate("(() => { const b = document.querySelector('.imp-bar'); return b ? Number(b.getAttribute('aria-valuenow')) : null; })()")
        if v is not None:
            seen.add(v)
        if mock.imports and mock.imports[-1]["state"] != "uploading":
            break
        page.wait_for_timeout(40)
    assert any(0 < v < 100 for v in seen), seen
    log = mock.import_log[-1]
    assert log["query"] == dict(name="My Veo", tags="veo,night", origin="external", beats="4,8", bpm="100", closure="crossfade"), log   # origin: the safe default
    assert log["filename"] == "veo shot.mp4" and log["token"] == TOKEN and log["content_type"] == "application/octet-stream"
    assert log["length"] == size == log["declared"]
    page.wait_for_function("document.querySelector('.imports').innerText.includes('Waiting')", timeout=6000)
    page.wait_for_function("document.querySelector('.imports').innerText.includes('Cutting loops...')", timeout=6000)
    page.wait_for_function("document.querySelector('.imports').innerText.includes('Done: 2 loops')", timeout=8000)
    page.wait_for_selector(".lcard[aria-label='my-veo-4b'] .newbadge", timeout=5000)
    assert page.locator(".lcard .newbadge").count() == 2
    assert any(c.get("slug") == "my-veo-8b" for c in mock.clips)
    # nothing is polled once everything has finished
    page.wait_for_timeout(300)
    n = len(polls)
    page.wait_for_timeout(2500)
    assert len(polls) == n, "the job list is polled only while a job is unfinished"
    # "Put on grid" arms the first new clip; the next cell tap places it
    page.get_by_role("button", name="Put on grid").click()
    page.wait_for_selector(".armed-note")
    assert "my-veo-4b" in page.locator(".armed-note").inner_text()
    n0 = len(mock.log)
    page.locator(".cell.empty").first.click()
    assert wait_for(lambda: [c for c in sent(mock, "slot_from_library", n0) if c["clip_id"].endswith("my-veo-4b")])
    # the list survives a reload (it comes from the server), without a badge
    page.reload()
    page.wait_for_selector(".imp-row.done", timeout=8000)
    assert "Done: 2 loops" in page.locator(".imports").inner_text()
    assert page.locator(".lcard .newbadge").count() == 0
    page.close()


def test_browser_add_video_friendly_errors_and_no_retry(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    choose(page, video("notes.txt", 1000))
    start(page)
    page.wait_for_function("document.querySelector('.imports').innerText.includes('Stage cannot read that kind of file')", timeout=5000)
    for status, words in ((507, "no room"), (429, "Too many videos")):
        mock.import_error = status
        choose(page, video("a.mp4", 2000))
        start(page)
        page.wait_for_function(f"document.querySelector('.imports').innerText.includes({words!r})", timeout=5000)
    # a lost connection
    mock.import_error = None
    page.route("**/api/library/import?*", lambda r: r.abort())
    choose(page, video("b.mp4", 2000))
    start(page)
    page.wait_for_function("document.querySelector('.imports').innerText.includes('Connection lost')", timeout=5000)
    page.wait_for_timeout(1500)
    assert len(mock.import_log) == 3, "an upload that failed is never retried by itself"
    page.get_by_role("button", name="Dismiss").first.click()
    page.close()


def test_browser_add_video_cancel_during_upload_and_while_running(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.import_chunk_delay, mock.import_steps = 0.05, (30, 30)
    page, bad = open_panel(browser, d["url"])
    choose(page, video("slow.mp4", 6_000_000))
    start(page)
    page.wait_for_selector(".imp-bar")
    page.evaluate("window.wasCancel = document.querySelector('.imp-row [data-act=cancel-up]')")
    now = lambda: int(page.locator(".imp-bar").get_attribute("aria-valuenow"))      # noqa: E731
    at = now()
    assert wait_for(lambda: now() >= at + 3)                                         # it goes on, and the button is the one that was there
    assert page.evaluate("window.wasCancel === document.querySelector('.imp-row [data-act=cancel-up]')") and "%" in page.locator('.imp-row .imp-state').first.inner_text()
    page.get_by_role("button", name="Cancel the upload of slow.mp4").click()
    page.wait_for_selector(".imp-bar", state="detached")
    assert wait_for(lambda: mock.imports and mock.imports[-1]["state"] == "cancelled", 5)
    # a second video goes up quickly, then is cancelled while it waits on the server
    mock.import_chunk_delay = 0
    choose(page, video("quick.mp4", 5000))
    start(page)
    page.wait_for_function("document.querySelector('.imports').innerText.includes('Waiting')", timeout=6000)
    page.get_by_role("button", name="Cancel the import of quick").first.click()
    page.wait_for_function("document.querySelector('.imports').innerText.includes('Cancelled')", timeout=5000)
    assert mock.imports[-1]["state"] == "cancelled"
    page.close()


def test_browser_dropping_files_opens_the_sheet_and_other_drops_do_nothing(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    drop = """(kind) => {
        const root = document.querySelector('#browser');
        const dt = new DataTransfer();
        if (kind === 'file') dt.items.add(new File([new Uint8Array(100)], 'dropped.mov', { type: 'video/quicktime' }));
        else if (kind === 'text') dt.setData('text/plain', 'hello');
        else dt.setData('text/x-stage-clip', 'clip00');
        const fire = (t) => root.dispatchEvent(new DragEvent(t, { bubbles: true, cancelable: true, dataTransfer: dt }));
        fire('dragenter'); fire('dragover');
        const lit = root.classList.contains('dropfiles');
        fire('drop');
        return lit; }"""
    assert page.evaluate(drop, "text") is False and page.evaluate(drop, "clip") is False
    page.wait_for_timeout(200)
    assert page.locator(".imp-sheet").count() == 0 and page.locator(".imp-row").count() == 0
    assert page.evaluate(drop, "file") is True               # a clear highlight while the file is over the tab
    page.wait_for_selector(".imp-sheet")
    assert page.locator(".imp-sheet .imp-file").inner_text() == "dropped.mov"
    assert page.locator("#browser.dropfiles").count() == 0   # and it is gone after the drop
    page.keyboard.press("Escape")
    page.wait_for_selector(".imp-sheet", state="detached")
    page.close()


# ---------------------------------------------------------------- the real server

def make_clip(root, slug, beats):
    from loopkit import library as lk_lib
    from loopkit import sidecar as lk_sc
    p = lk_lib.clip_paths(root, slug)
    p.dir.mkdir(parents=True, exist_ok=True)
    p.video.write_bytes(b"not really a video")
    p.thumbnail.write_bytes(b"\xff\xd8thumb\xff\xd9")
    cid = str(uuid.uuid4())
    lk_sc.save(p.sidecar, lk_sc.new_sidecar(video=p.video_name, width=64, height=48, fps={"num": 24, "den": 1}, frames=int(beats * 12),
                                            beats=beats, codec="hap", tags=["neon"], thumbnail=p.thumbnail_name, id=cid, palette=["#112233"],
                                            provenance={"program": "loopkit.ingest", "source_name": None}))
    return cid


def test_browser_against_real_server(browser, tmp_path):
    pytest.importorskip("numpy")
    try:
        from stage import engine as se
        from stage import library as sl
        from stage import server as ss
    except Exception as ex:
        pytest.skip(f"the real server cannot be imported here: {ex}")
    root = tmp_path / "lib"
    root.mkdir()
    cid = make_clip(root, "neon-city", 4)
    make_clip(root, "ocean-waves", 8)
    lib = sl.Library(root)
    lib.rescan()

    class Quiet:
        def features(self):
            return {k: 0.0 for k in ["level", "low", "mid", "high", "flux", "silence", "stale", "kick", "snare", "hat", "onset",
                                     "kick_n", "snare_n", "hat_n", "onset_n"] + [f"band{i}" for i in range(8)]}
    eng = se.Engine(root, tmp_path / "state", analyzer=Quiet(), library=lib)
    srv = ss.StageServer(eng, lib, PANEL, port=0, token=TOKEN)
    srv.start()
    running = threading.Event()
    running.set()

    def loop():
        while running.is_set():
            eng.frame(1 / 60)
            time.sleep(1 / 60)
    threading.Thread(target=loop, daemon=True).start()
    try:
        eng.submit(dict(cmd="slot_from_library", deck=0, layer=0, column=0, clip_id=cid))
        eng.submit(dict(cmd="slot_from_library", deck=0, layer=1, column=2, clip_id=cid))
        page, bad = open_panel(browser, f"http://127.0.0.1:{srv.port}/?k={TOKEN}")
        posts = []
        page.on("request", lambda r: posts.append(r.post_data) if r.method == "POST" else None)
        page.locator(".colhead").first.click()
        assert wait_for(lambda: json.loads(get(srv.port, "/api/live")[1])["transport"]["cued"])
        page.locator(".cell:not(.empty)").first.click()
        assert wait_for(lambda: json.loads(get(srv.port, "/api/live")[1])["selected"]["cell"] is not None), (posts, json.loads(get(srv.port, "/api/live")[1])["errors"], bad, page.locator("#toasts").inner_text(), page.evaluate("document.querySelectorAll('.cell').length"))
        page.wait_for_selector(".p-clip .ctl")
        # a fader drag reaches the engine's composition
        page.locator('[data-ui="midbar.master"] input[type=range]').fill("0.5")
        def master_is_half():       # a plain set no longer changes the structure revision: the live packet carries the value
            live = json.loads(get(srv.port, "/api/live")[1])
            v = (live.get("values") or {}).get("comp/master")
            if v is None:
                v = json.loads(get(srv.port, "/api/structure")[1])["comp"]["params"]["master"]["base"]
            return abs(v - 0.5) < 0.01
        assert wait_for(master_is_half)
        # the library tab lists the clips
        page.wait_for_selector(".lcard", timeout=5000)
        time.sleep(0.5)
        assert not bad, bad
        page.close()
    finally:
        running.clear()
        srv.stop()
        eng.close()
        lib.close()


# ---------------------------------------------------------------- usability pass: actions, help, grid speed

def no_native_dialogs(page):
    """Collect (and dismiss) any window.alert / confirm / prompt: the panel must use its own in-page dialogs."""
    seen = []
    page.on("dialog", lambda dlg: (seen.append(dlg.message), dlg.dismiss()))
    return seen


def cell_at(page, layer, col):
    return page.locator(f'.cell[data-l="{layer}"][data-c="{col}"]')


def slot_of(mock, layer, col, deck=0):
    return mock.comp.decks[deck].slots.get((layer, col))


def drag_to(source, target, **mods):
    """HTML5 drag and drop through real DragEvents that share one DataTransfer."""
    page = source.page
    dt = page.evaluate_handle("() => new DataTransfer()")
    init = dict(dataTransfer=dt, **mods)
    source.dispatch_event("dragstart", init)
    target.dispatch_event("dragover", init)
    target.dispatch_event("drop", init)
    source.dispatch_event("dragend", init)


def dialog_ok(page):
    page.locator(".dlg [data-ok]").click()
    page.wait_for_selector(".dlg", state="detached")


def test_browser_layer_remove_move_rename_and_drag(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    dialogs = no_native_dialogs(page)
    names = lambda: [l.name for l in mock.comp.layers]
    # move a layer up and down from the Layer panel
    page.locator('.strip[data-l="1"] .sname').click()
    page.wait_for_selector('#layerpanel .ph.layer:has-text("Layer 2")')
    n0 = len(mock.log)
    page.get_by_role("button", name="Move layer up").click()
    assert wait_for(lambda: names()[:3] == ["Layer 1", "Layer 3", "Layer 2"]), names()
    mv = sent(mock, "layer_move", n0)[0]
    assert (mv["layer"], mv["to"]) == (1, 2)
    page.wait_for_selector('#layerpanel .ph.layer:has-text("Layer 2")')          # the selection followed the layer
    page.get_by_role("button", name="Move layer down").click()
    assert wait_for(lambda: names()[:3] == ["Layer 1", "Layer 2", "Layer 3"]), names()
    # removing asks first and says what is lost
    page.locator('.strip[data-l="3"] .sname').click()
    page.wait_for_selector('#layerpanel .ph.layer:has-text("Layer 4")')
    n1 = len(mock.log)
    page.get_by_role("button", name="Remove layer").click()
    dlg = page.locator(".dlg")
    dlg.wait_for()
    text = dlg.inner_text()
    assert "Layer 4" in text and "1 clip" in text and "Ctrl+Z" in text, text
    dlg.locator("[data-cancel]").click()
    page.wait_for_selector(".dlg", state="detached")
    page.wait_for_timeout(300)
    assert not sent(mock, "layer_remove", n1) and len(mock.comp.layers) == 4
    page.get_by_role("button", name="Remove layer").click()
    page.wait_for_selector(".dlg")
    dialog_ok(page)
    assert wait_for(lambda: len(mock.comp.layers) == 3), names()
    assert sent(mock, "layer_remove", n1)[0]["layer"] == 3
    page.wait_for_selector('#layerpanel .ph.layer:has-text("Layer 3")')           # the neighbour is selected, not nothing
    # drag a layer strip onto another to reorder
    n2 = len(mock.log)
    drag_to(page.locator('.strip[data-l="0"] .sname'), page.locator('.strip[data-l="2"]'))
    assert wait_for(lambda: names() == ["Layer 2", "Layer 3", "Layer 1"]), names()
    mv = sent(mock, "layer_move", n2)[0]
    assert (mv["layer"], mv["to"]) == (0, 2)
    page.wait_for_function("document.querySelector('.strip[data-l=\"2\"] .sname').textContent.includes('Layer 1')", timeout=4000)
    # rename in place; a structure change while typing keeps the text and the focus
    page.locator('.strip[data-l="0"] .sname').dblclick()
    inp = page.locator(".strip .inedit")
    inp.wait_for()
    assert wait_for(lambda: inp.evaluate("(e) => document.activeElement === e"))
    inp.fill("Bass")
    post(d["port"], "/api/cmd", [dict(cmd="column_add", deck=0)])
    page.wait_for_function("document.querySelectorAll('.colhead').length === 9", timeout=4000)
    inp = page.locator(".strip .inedit")
    assert inp.input_value() == "Bass" and wait_for(lambda: inp.evaluate("(e) => document.activeElement === e"))
    n3 = len(mock.log)
    inp.press("Enter")
    assert wait_for(lambda: names()[0] == "Bass"), names()
    assert sent(mock, "layer_set", n3)[0]["name"] == "Bass"
    page.wait_for_selector(".strip .inedit", state="detached")
    # Escape cancels
    page.locator('.strip[data-l="1"] .sname').dblclick()
    page.locator(".strip .inedit").fill("Nope")
    page.keyboard.press("Escape")
    page.wait_for_selector(".strip .inedit", state="detached")
    page.wait_for_timeout(300)
    assert "Nope" not in names() and not dialogs
    assert not bad, bad
    page.close()


def test_browser_decks_columns_cells_stop_side_and_show_dialogs(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    dialogs = no_native_dialogs(page)
    n0 = len(mock.log)
    # deck add, and rename in place (no prompt)
    page.get_by_role("button", name="Add a deck").click()
    assert wait_for(lambda: len(mock.comp.decks) == 2)
    page.locator(".decks .tab.on").dblclick()
    inp = page.locator(".decks .inedit")
    inp.wait_for()
    inp.fill("Verse")
    inp.press("Enter")
    assert wait_for(lambda: mock.comp.decks[0].name == "Verse")
    page.get_by_role("button", name="Rename this deck").click()
    page.locator(".decks .inedit").fill("Chorus")
    page.keyboard.press("Escape")
    page.wait_for_selector(".decks .inedit", state="detached")
    assert mock.comp.decks[0].name == "Verse"
    # column add, remove with a confirmation that names what is lost
    page.get_by_role("button", name="Add a column").click()
    page.wait_for_function("document.querySelectorAll('.colhead').length === 9", timeout=4000)
    page.locator('.colhead[data-c="2"]').click(button="right")
    page.get_by_role("button", name="Remove column").click()
    dlg = page.locator(".dlg")
    dlg.wait_for()
    assert "column 3" in dlg.inner_text().lower() and "3 clips" in dlg.inner_text(), dlg.inner_text()
    dlg.locator("[data-cancel]").click()
    page.wait_for_selector(".dlg", state="detached")
    assert not sent(mock, "column_remove", n0)
    page.locator('.colhead[data-c="8"]').click(button="right")
    page.get_by_role("button", name="Remove column").click()
    page.wait_for_selector(".dlg")
    dialog_ok(page)
    assert wait_for(lambda: mock.comp.decks[0].columns == 8)
    rm = sent(mock, "column_remove", n0)[0]
    assert (rm["deck"], rm["column"]) == (0, 8)
    # clear a cell: Delete key, undo, and the cell menu
    cell_at(page, 0, 0).click()
    page.wait_for_selector(".cell.selected")
    page.keyboard.press("Delete")
    assert wait_for(lambda: slot_of(mock, 0, 0) is None)
    page.keyboard.press("Control+z")
    assert wait_for(lambda: slot_of(mock, 0, 0) is not None)
    cell_at(page, 0, 1).click(button="right")
    page.locator(".popover").get_by_role("button", name="Clear", exact=True).click()
    assert wait_for(lambda: slot_of(mock, 0, 1) is None)
    # stop a layer and the layer's crossfader side
    n1 = len(mock.log)
    page.locator('[data-act="stop"][data-l="0"]').click()
    assert wait_for(lambda: sent(mock, "stop_layer", n1))
    st = sent(mock, "stop_layer", n1)[0]
    assert st["layer"] == 0 and st["unit"] == "bar"
    page.locator('.flag.side[data-l="1"]').click()
    assert wait_for(lambda: sent(mock, "layer_set", n1) and sent(mock, "layer_set", n1)[0].get("side") == "a")
    # show files: New and Load ask first, Save is an in-page dialog
    n2 = len(mock.log)
    page.get_by_role("button", name="New", exact=True).click()
    dlg = page.locator(".dlg")
    dlg.wait_for()
    assert "new show" in dlg.inner_text().lower()
    dlg.locator("[data-cancel]").click()
    page.wait_for_selector(".dlg", state="detached")
    assert not sent(mock, "show_new", n2)
    page.get_by_role("button", name="Save", exact=True).click()
    page.locator(".dlg input").fill("My Show")
    dialog_ok(page)
    assert wait_for(lambda: sent(mock, "show_save", n2) and sent(mock, "show_save", n2)[0]["name"] == "My Show")
    page.wait_for_function("document.querySelector('.showname').textContent.startsWith('my-show')", timeout=4000)
    page.get_by_role("button", name="Load", exact=True).click()
    page.locator(".popover").get_by_role("button", name="my-show").click()
    dlg = page.locator(".dlg")
    dlg.wait_for()
    assert "my-show" in dlg.inner_text() and "lost" in dlg.inner_text().lower(), dlg.inner_text()
    dlg.locator("[data-cancel]").click()
    page.wait_for_selector(".dlg", state="detached")
    assert not sent(mock, "show_load", n2)
    page.get_by_role("button", name="Load", exact=True).click()
    page.locator(".popover").get_by_role("button", name="my-show").click()
    page.wait_for_selector(".dlg")
    dialog_ok(page)
    assert wait_for(lambda: sent(mock, "show_load", n2))
    page.get_by_role("button", name="New", exact=True).click()
    page.wait_for_selector(".dlg")
    dialog_ok(page)
    assert wait_for(lambda: sent(mock, "show_new", n2))
    assert not dialogs, f"native dialogs were used: {dialogs}"
    assert not bad, bad
    page.close()


def test_browser_effect_layers_are_explicit_inert_bands_and_a_toggle(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    fx = two_fx_types(d["port"])[0]
    snow = lambda l: page.locator(f'.strip[data-l="{l}"] .snow')
    n0 = len(mock.log)
    page.get_by_role("button", name="Add an effect layer").click()
    assert wait_for(lambda: any(c.get("fx_layer") is True for c in sent(mock, "layer_add", n0)) and len(mock.comp.layers) == 5)
    page.wait_for_selector('#browser .tab.on:has-text("Effects")')               # the Effects tab opens
    page.wait_for_selector('#layerpanel .ph.layer:has-text("Layer 5")')          # and the new layer is selected
    page.wait_for_function("document.querySelector('.strip[data-l=\"4\"] .snow').textContent.includes('FX layer: affects everything below')", timeout=4000)
    assert page.locator('.cell[data-l="4"]').count() == 0                         # its row is one inert band
    assert "apply to everything below it" in page.locator('.fxband[data-l="4"]').inner_text()
    assert page.locator("#layerpanel .fxtoggle input").is_checked()
    page.locator("#layerpanel .fxnote").wait_for()
    # an effect on an ordinary layer does not make it one
    post(d["port"], "/api/cmd", [dict(cmd="fx_add", target="layer/0", type=fx)])
    assert wait_for(lambda: len(mock.comp.layers[0].effects) == 1)
    page.wait_for_timeout(400)
    assert "FX layer" not in snow(0).inner_text() and page.locator('.cell[data-l="0"]').count() == 8
    # the toggle: turning it on for a layer with clips asks first
    page.locator('.strip[data-l="1"] .sname').click()
    page.wait_for_selector('#layerpanel .ph.layer:has-text("Layer 2")')
    page.locator("#layerpanel .fxtoggle input").click()
    page.wait_for_selector(".dlg")
    page.locator(".dlg [data-cancel]").click()
    assert not mock.comp.layers[1].fx_layer
    page.locator("#layerpanel .fxtoggle input").click()
    dialog_ok(page)
    assert wait_for(lambda: mock.comp.layers[1].fx_layer is True)
    page.wait_for_selector('.fxband[data-l="1"]')
    assert any(c.get("fx_layer") is True and c.get("layer") == 1 for c in sent(mock, "layer_set"))
    page.locator("#layerpanel .fxtoggle input").click()
    assert wait_for(lambda: mock.comp.layers[1].fx_layer is False)
    page.wait_for_selector('.cell[data-l="1"]')
    # disabled on NEXT
    page.keyboard.press("Tab")
    page.wait_for_function("document.body.classList.contains('adj-next')", timeout=3000)
    assert page.locator("#layerpanel .fxtoggle input").is_disabled()
    assert not bad, bad
    page.close()


def test_browser_clip_actions_editor_has_plain_wording_and_edits_every_part(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    cell_at(page, 0, 0).click()
    page.wait_for_selector(".p-clip .ctl")
    page.wait_for_selector(".p-clip .actions-empty")
    page.get_by_role("button", name="Add action").click()
    page.wait_for_selector(".p-clip .action-sum")
    assert page.locator(".p-clip .action-sum").first.inner_text() == "On every kick: jump ahead 1 beat"
    assert wait_for(lambda: len(slot_of(mock, 0, 0).actions) == 1)
    row = page.locator(".p-clip .action").first
    row.get_by_label("When").select_option("snare")
    page.wait_for_function("document.querySelector('.p-clip .action-sum').textContent === 'On every snare: jump ahead 1 beat'", timeout=4000)
    row = page.locator(".p-clip .action").first
    row.get_by_label("Beats").fill("-2")
    row.get_by_label("Beats").press("Enter")
    page.wait_for_function("document.querySelector('.p-clip .action-sum').textContent === 'On every snare: jump back 2 beats'", timeout=4000)
    row = page.locator(".p-clip .action").first
    row.get_by_label("Chance").fill("50")
    row.get_by_label("Chance").press("Enter")
    page.wait_for_function("document.querySelector('.p-clip .action-sum').textContent.includes('50% of the time')", timeout=4000)
    row = page.locator(".p-clip .action").first
    row.get_by_label("Do").select_option("restart")
    page.wait_for_function("document.querySelector('.p-clip .action-sum').textContent.startsWith('On every snare: restart the clip')", timeout=4000)
    got = slot_of(mock, 0, 0).actions
    assert got == [dict(on="snare", do="restart", beats=-2.0, chance=0.5)], got
    page.get_by_role("button", name="Add action").click()
    assert wait_for(lambda: len(slot_of(mock, 0, 0).actions) == 2)
    page.locator(".p-clip .action").first.get_by_role("button", name="Remove").click()
    assert wait_for(lambda: len(slot_of(mock, 0, 0).actions) == 1)
    assert slot_of(mock, 0, 0).actions[0]["on"] == "kick"
    assert not bad, bad
    page.close()


def test_browser_every_control_has_a_tooltip_and_the_hint_bar_shows_it(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    cell_at(page, 0, 0).click()
    page.wait_for_selector(".p-clip .ctl")
    fx = two_fx_types(d["port"])[0]
    post(d["port"], "/api/cmd", [dict(cmd="fx_add", target="layer/0", type=fx), dict(cmd="fx_add", target="clip/0/0/0", type=fx)])
    page.wait_for_selector(".p-clip .fx")
    find_bare = """() => [...document.querySelectorAll('button, input, select, textarea, [role=button], section[aria-label]')]
        .filter((e) => !e.hidden && e.type !== 'file' && !e.closest('[hidden]'))
        .filter((e) => !(e.closest('[title]') && e.closest('[title]').getAttribute('title').trim()))
        .map((e) => e.tagName + '.' + e.className + ' ' + (e.getAttribute('aria-label') || e.textContent || '').slice(0, 30))"""
    page.wait_for_timeout(300)
    bare = page.evaluate(find_bare)
    assert not bare, bare
    for tab in ("Effects", "Sources", "Library"):
        page.locator("#browser .tabs3").get_by_role("tab", name=tab).click()
        page.wait_for_timeout(150)
        assert not page.evaluate(find_bare)
    # the Sound sheet too
    page.locator(".p-clip .btn.sound").first.click()
    page.wait_for_selector(".drv-sheet")
    page.get_by_role("button", name="Sound band").click()
    page.wait_for_selector(".drv-card")
    page.wait_for_timeout(200)
    assert not page.evaluate(find_bare)
    page.get_by_role("button", name="Done").click()
    # hint bar: hover shows the tooltip words and the key
    hint = page.locator("#hint")
    assert hint.is_visible()
    page.get_by_role("button", name="TAP", exact=True).hover()
    page.wait_for_function("document.querySelector('#hint').textContent.includes('tempo') && document.querySelector('#hint').textContent.includes('Key: T')", timeout=3000)
    page.locator("button.go").hover()
    page.wait_for_function("document.querySelector('#hint').textContent.includes('Key: Space')", timeout=3000)
    page.locator(".strip[data-l='0'] .sname").hover()
    assert "layer" in hint.inner_text().lower()
    # keyboard focus shows it too
    page.get_by_role("button", name="RESYNC", exact=True).focus()
    page.wait_for_function("document.querySelector('#hint').textContent.toLowerCase().includes('beat 1')", timeout=3000)
    # a filled cell: the full clip name is the tooltip
    c = cell_at(page, 0, 0)
    full = c.get_attribute("title")
    name = c.locator(".cname").inner_text()
    assert name in full and "beats" in full, full
    assert not bad, bad
    page.close()


def test_browser_quick_start_first_run_steps_highlight_and_reopen(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"], seen=False)
    qs = page.locator(".qs")
    qs.wait_for()
    assert page.evaluate("localStorage.getItem('stage.quickstart.seen')") is None, "marked seen only when dismissed"
    titles = []
    for i in range(6):
        assert page.locator(".qs-step").inner_text().startswith(f"{i + 1} of 6"), page.locator(".qs-step").inner_text()
        titles.append(page.locator(".qs h2").inner_text())
        page.wait_for_timeout(120)
        box = page.locator(".qs-hl").bounding_box()
        assert box and box["width"] > 40 and box["height"] > 20, box
        if i < 5:
            page.get_by_role("button", name="Next").click()
    assert len(set(titles)) == 6, titles
    # the keyboard shortcut list lives in the overlay
    page.get_by_role("button", name="Keyboard shortcuts").click()
    text = page.locator(".qs").inner_text()
    for word in ("Space", "Ctrl+Z", "Ctrl+C", "Delete", "Shift"):
        assert word in text, (word, text)
    page.get_by_role("button", name="Close").click()
    page.wait_for_selector(".qs", state="detached")
    assert page.evaluate("localStorage.getItem('stage.quickstart.seen')") == "1"
    page.reload()
    page.wait_for_selector(".grid .colhead")
    page.wait_for_timeout(500)
    assert page.locator(".qs").count() == 0, "seen once, not shown again"
    # re-open with the ? button, close with Escape, re-open with the ? key
    page.get_by_role("button", name="Quick start").click()
    page.wait_for_selector(".qs")
    n0 = len(d["mock"].log)
    page.keyboard.press("t")                                        # shortcuts are off behind the overlay
    page.keyboard.press("Escape")
    page.wait_for_selector(".qs", state="detached")
    page.keyboard.press("?")
    page.wait_for_selector(".qs")
    page.keyboard.press("Escape")
    page.wait_for_selector(".qs", state="detached")
    page.wait_for_timeout(200)
    assert not sent(d["mock"], "tap", n0) and not sent(d["mock"], "cancel", n0)
    assert not bad, bad
    page.close()


def test_browser_empty_states_say_what_to_do(browser, fresh):
    d = fresh()
    d["mock"].clips = []
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector("#browser .empty-note")
    assert "No clips in the library yet: press Get starter loops" in page.locator("#browser").inner_text() and "Add video" in page.locator("#browser").inner_text()
    assert "Tap a clip to see its controls here" in page.locator("#clippanel").inner_text()
    assert "This layer has no effects: pick one in the Effects tab" in page.locator("#layerpanel").inner_text()
    cell_at(page, 0, 0).click()
    page.wait_for_selector(".p-clip .ctl")
    assert "This clip has no effects: pick one in the Effects tab" in page.locator("#clippanel").inner_text()
    cell_at(page, 3, 6).click()
    page.wait_for_function("document.querySelector('#clippanel').textContent.includes('Empty cell')", timeout=3000)
    assert not bad, bad
    page.close()


def customize_first_clip(d):
    """Layer 1, column 1 gets a new name, a speed, an effect with a selection and a Sound driver, an onset action."""
    fx = two_fx_types(d["port"])[0]
    meta = gj(d["port"], "/api/meta")
    pname = meta["effects"][fx]["params"][0]["name"]
    spec = meta["drivers"]["kinds"]["lfo"]
    post(d["port"], "/api/cmd", [
        dict(cmd="slot_opts", deck=0, layer=0, column=0, name="My Clip", sync="half", direction="bounce",
             actions=[dict(on="snare", do="jump", beats=2, chance=0.5)]),
        dict(cmd="set", path="clip/0/0/0/speed", value=2.0),
        dict(cmd="driver_add", path="clip/0/0/0/opacity", spec=spec),
        dict(cmd="fx_add", target="clip/0/0/0", type=fx),
        dict(cmd="fx_select", target="clip/0/0/0", index=0, kind="luma"),
        dict(cmd="driver_add", path=f"clip/0/0/0/fx/0/{pname}", spec=spec),
    ])
    assert wait_for(lambda: slot_of(d["mock"], 0, 0).name == "My Clip" and slot_of(d["mock"], 0, 0).effects
                    and slot_of(d["mock"], 0, 0).effects[0].bank.drivers(pname))
    return fx, pname


def test_browser_copy_paste_move_swap_clear_and_multi_select(browser, fresh):
    d = fresh()
    mock = d["mock"]
    fx, pname = customize_first_clip(d)
    page, bad = open_panel(browser, d["url"])
    src = lambda: slot_of(mock, 0, 0)
    # copy with settings (Ctrl+C) and paste (Ctrl+V) into an empty cell
    cell_at(page, 0, 0).click()
    page.wait_for_selector(".cell.selected")
    page.keyboard.press("Control+c")
    cell_at(page, 3, 5).click()
    page.wait_for_selector('.cell.selected[data-l="3"][data-c="5"]')
    n0 = len(mock.log)
    page.keyboard.press("Control+v")
    assert wait_for(lambda: slot_of(mock, 3, 5) is not None and slot_of(mock, 3, 5).effects and len(slot_of(mock, 3, 5).bank.drivers("opacity")) == 1), "paste did not arrive"
    s = slot_of(mock, 3, 5)
    assert s.clip_id == src().clip_id and s.name == "My Clip" and s.sync == "half" and s.direction == "bounce"
    assert s.actions == src().actions and s.bank.base("speed") == 2.0
    assert s.effects[0].type == fx and s.effects[0].selection.kind == "luma" and len(s.effects[0].bank.drivers(pname)) == 1
    assert s.uid != src().uid
    batch = [c for c in mock.log[n0:] if c["cmd"] != "select"]
    assert batch[0]["cmd"] == "slot_set" and {c["cmd"] for c in batch} >= {"slot_opts", "fx_add", "fx_select", "driver_add"}
    # copy the clip only, from the menu
    cell_at(page, 0, 0).click(button="right")
    page.locator(".popover").get_by_role("button", name="Copy clip only").click()
    cell_at(page, 2, 5).click()
    page.keyboard.press("Control+v")
    assert wait_for(lambda: slot_of(mock, 2, 5) is not None)
    only = slot_of(mock, 2, 5)
    assert only.clip_id == src().clip_id and not only.effects and only.bank.base("speed") == 1.0 and only.actions == []
    # drag a filled cell onto an empty one: move
    drag_to(cell_at(page, 1, 0), cell_at(page, 1, 4))
    assert wait_for(lambda: slot_of(mock, 1, 0) is None and slot_of(mock, 1, 4) is not None)
    # Ctrl held: copy, the source stays, settings come along
    drag_to(cell_at(page, 0, 0), cell_at(page, 3, 7), ctrlKey=True)
    assert wait_for(lambda: slot_of(mock, 3, 7) is not None and slot_of(mock, 3, 7).effects and src() is not None)
    # a move keeps the settings
    page.wait_for_selector('.cell[data-l="3"][data-c="7"]:not(.empty)')
    drag_to(cell_at(page, 3, 7), cell_at(page, 2, 7))
    assert wait_for(lambda: slot_of(mock, 3, 7) is None and slot_of(mock, 2, 7) is not None and slot_of(mock, 2, 7).effects)
    # Alt held: swap two filled cells
    b_id = slot_of(mock, 2, 3).clip_id
    a_id, a_name = src().clip_id, src().name
    drag_to(cell_at(page, 0, 0), cell_at(page, 2, 3), altKey=True)
    assert wait_for(lambda: slot_of(mock, 0, 0) is not None and slot_of(mock, 0, 0).clip_id == b_id and slot_of(mock, 2, 3).clip_id == a_id)
    assert slot_of(mock, 2, 3).name == a_name and slot_of(mock, 2, 3).effects
    # Shift-tap selects several cells; Delete clears them together
    cell_at(page, 3, 5).click()
    cell_at(page, 2, 5).click(modifiers=["Shift"])
    cell_at(page, 2, 7).click(modifiers=["Shift"])
    page.wait_for_function("document.querySelectorAll('.cell.multi').length === 3", timeout=3000)
    n2 = len(mock.log)
    page.keyboard.press("Delete")
    assert wait_for(lambda: all(slot_of(mock, l, c) is None for l, c in [(3, 5), (2, 5), (2, 7)]))
    assert len(sent(mock, "slot_clear", n2)) == 3
    assert page.locator(".cell.multi").count() == 0
    # Paste from the context menu of an empty cell
    cell_at(page, 3, 5).click(button="right")
    page.locator(".popover").get_by_role("button", name="Paste", exact=True).click()
    assert wait_for(lambda: slot_of(mock, 3, 5) is not None)
    assert not bad, bad
    page.close()


def test_browser_copy_paste_an_effect_between_layers_and_clips(browser, fresh):
    d = fresh()
    mock = d["mock"]
    fx, pname = customize_first_clip(d)
    page, bad = open_panel(browser, d["url"])
    cell_at(page, 0, 0).click()
    page.wait_for_selector(".p-clip .fx")
    page.locator(".p-clip .fx").first.get_by_role("button", name="Copy effect").click()
    # onto a layer
    page.locator('.strip[data-l="2"] .sname').click()
    page.wait_for_selector('#layerpanel .ph.layer:has-text("Layer 3")')
    page.locator("#layerpanel").get_by_role("button", name="Paste effect").click()
    assert wait_for(lambda: mock.comp.layers[2].effects and mock.comp.layers[2].effects[0].bank.drivers(pname))
    e = mock.comp.layers[2].effects[0]
    assert e.type == fx and e.selection.kind == "luma"
    # onto another clip
    cell_at(page, 1, 0).click()
    page.wait_for_selector(".p-clip .ctl")
    page.locator("#clippanel").get_by_role("button", name="Paste effect").click()
    assert wait_for(lambda: slot_of(mock, 1, 0).effects)
    assert slot_of(mock, 1, 0).effects[0].type == fx
    assert not bad, bad
    page.close()


def test_browser_cell_extras_playhead_playing_text_and_hover_name(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator(".midbar select").first.select_option("now")
    cell_at(page, 0, 1).dblclick()
    page.wait_for_selector('.cell.playing[data-l="0"][data-c="1"] .phead', state="attached")
    left = page.locator('.cell.playing .phead').first.evaluate("(e) => e.style.left")
    assert left.endswith("%"), left
    name = slot_of(mock, 0, 1).name
    page.wait_for_function("(n) => document.querySelector('.strip[data-l=\"0\"] .snow').textContent.includes(n)", arg=name, timeout=4000)
    # the name grows on hover
    c = cell_at(page, 2, 1)
    before = c.locator(".cname").evaluate("(e) => getComputedStyle(e).whiteSpace")
    c.hover()
    after = c.locator(".cname").evaluate("(e) => getComputedStyle(e).whiteSpace")
    assert before == "nowrap" and after == "normal", (before, after)
    assert not bad, bad
    page.close()


def test_browser_typed_text_survives_structure_refresh(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    page.locator('.strip[data-l="1"] .sname').click()
    name = page.locator("#layerpanel input[aria-label='Layer name']")
    name.wait_for()
    name.click()
    name.fill("Half typed")
    fx = two_fx_types(d["port"])[0]
    post(d["port"], "/api/cmd", [dict(cmd="fx_add", target="layer/1", type=fx)])      # rebuilds the Layer panel
    page.wait_for_selector("#layerpanel .fx")
    name = page.locator("#layerpanel input[aria-label='Layer name']")
    assert name.input_value() == "Half typed" and name.evaluate("(e) => document.activeElement === e")
    page.locator("input[data-ui='browser.search']").fill("neon")
    post(d["port"], "/api/cmd", [dict(cmd="column_add", deck=0)])
    page.wait_for_function("document.querySelectorAll('.colhead').length === 9", timeout=4000)
    assert page.locator("input[data-ui='browser.search']").input_value() == "neon"
    cell_at(page, 0, 0).click()
    page.wait_for_selector(".p-clip input[aria-label='Clip name']")
    cn = page.locator(".p-clip input[aria-label='Clip name']")
    cn.fill("Mid edit")
    post(d["port"], "/api/cmd", [dict(cmd="fx_add", target="clip/0/0/0", type=fx)])
    page.wait_for_selector(".p-clip .fx")
    cn = page.locator(".p-clip input[aria-label='Clip name']")
    assert cn.input_value() == "Mid edit" and cn.evaluate("(e) => document.activeElement === e")
    page.close()


@pytest.mark.parametrize("size", [(1440, 900), (1280, 720)])
def test_browser_hint_bar_and_layer_strips_fit_the_screen(browser, fresh, size):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.wait_for_timeout(300)
    r = page.evaluate("""() => {
        const b = (s) => { const e = document.querySelector(s).getBoundingClientRect(); return [e.left, e.top, e.right, e.bottom]; };
        const strips = [...document.querySelectorAll('.strip')].map((e) => [e.scrollHeight, e.clientHeight]);
        return { h: window.innerHeight, w: window.innerWidth, hint: b('#hint'), mid: b('#midbar'), bottom: b('#clippanel'),
                 scrollH: document.documentElement.scrollHeight, strips };
    }""")
    assert r["hint"][3] <= r["h"] + 1 and r["hint"][2] <= r["w"] + 1 and r["hint"][3] - r["hint"][1] >= 14, r
    assert r["bottom"][3] <= r["hint"][1] + 1, "the hint bar sits below the bottom panels, inside the screen"
    assert r["scrollH"] <= r["h"] + 1, r
    assert all(sh <= ch + 1 for sh, ch in r["strips"]), r["strips"]
    assert r["mid"][3] - r["mid"][1] < 130, r["mid"]
    page.close()


def test_panel_text_has_no_em_dashes():
    for p in panel_files(".js", ".css", ".html", ".py"):
        assert "—" not in p.read_text("utf-8"), f"{p.name} contains an em dash"


# ---------------------------------------------------------------- adjust target (LIVE | NEXT), motion, assistant

def adj(page):
    return page.evaluate("document.body.classList.contains('adj-next') ? 'next' : 'live'")


def clip_ctl(page, label):
    return page.locator(".p-clip .ctl").filter(has=page.locator(f'input[aria-label="{label}"]')).first


def test_adjust_switch_tab_key_and_which_commands_carry_it(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    cell_at(page, 0, 0).click()
    page.wait_for_selector(".p-clip .ctl")
    assert adj(page) == "live"
    assert page.locator("#adjust button[data-adjust=live]").get_attribute("aria-pressed") == "true"
    # LIVE: nothing carries the key
    n0 = len(mock.log)
    clip_ctl(page, "Opacity").locator("input").fill("0.6")
    assert wait_for(lambda: any(c.get("cmd") == "set" and c["path"].startswith("clip/") for c in mock.log[n0:]))
    assert not any("adjust" in c for c in mock.log[n0:] if c.get("cmd") == "set")
    # Tab flips it, not while typing
    page.locator(".p-layer input[aria-label='Layer name']").focus()
    page.keyboard.press("Tab")
    assert adj(page) == "live"
    page.locator("body").click(position={"x": 5, "y": 5})
    page.keyboard.press("Tab")
    page.wait_for_function("document.body.classList.contains('adj-next')", timeout=3000)
    assert page.locator("#adjust button[data-adjust=next]").get_attribute("aria-pressed") == "true"
    assert "NEXT" in page.locator("#clippanel .adjtag").inner_text() and "NEXT" in page.locator("#layerpanel .adjtag").inner_text()
    # edits carry adjust: next, performance controls never do
    n0 = len(mock.log)
    page.wait_for_selector(".p-clip .ctl")
    clip_ctl(page, "Opacity").locator("input").fill("0.3")
    page.locator(".p-layer .fld").filter(has_text="Blend").locator("select").select_option("alpha")
    page.locator('[data-ui="midbar.master"] input[type=range]').fill("0.5")
    page.locator(".colhead").first.click()
    page.keyboard.press("Space")
    page.keyboard.press("t")
    page.get_by_role("button", name="RESYNC", exact=True).click()
    page.wait_for_timeout(700)
    got = mock.log[n0:]
    edit_set = [c for c in got if c.get("cmd") == "set" and c["path"].startswith("clip/")]
    assert edit_set and all(c.get("adjust") == "next" for c in edit_set), edit_set
    ls = [c for c in got if c.get("cmd") == "layer_set"]
    assert ls and all(c.get("adjust") == "next" for c in ls), ls
    for c in got:
        if c.get("cmd") in ("go", "cue_column", "tap", "resync", "cue_cell", "cancel", "nudge", "bpm", "select") or c.get("path", "").startswith("comp/"):
            assert "adjust" not in c and "target" not in c, c
    assert not any(e["cmd"] in ("set", "layer_set") for e in gj(d["port"], "/api/live")["errors"])
    # the badge counts pending changes (the clip is not playing, so only the layer copy is pending), Tab flips back
    page.locator("body").click(position={"x": 5, "y": 5})
    page.keyboard.press("Tab")
    page.wait_for_function("!document.body.classList.contains('adj-next')", timeout=3000)
    assert not bad, bad
    page.close()


def test_adjust_next_follows_cued_clip_pending_values_and_badge_buttons(browser, fresh):
    d = fresh()
    mock = d["mock"]
    port = d["port"]
    page, bad = open_panel(browser, d["url"])
    # layer 0: cell (0,0) playing, cell (0,1) cued (a tap on a cell cues it after 350 ms, so tap first)
    cell_at(page, 0, 0).click()
    page.wait_for_timeout(700)
    post(port, "/api/cmd", [dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), dict(cmd="cue_cell", deck=0, layer=0, column=1)])
    page.wait_for_function("document.querySelector('#clippanel .ph').textContent.includes('Kene Slow')", timeout=5000)
    page.keyboard.press("Tab")
    page.wait_for_function("document.body.classList.contains('adj-next')", timeout=3000)
    # the Clip panel now follows the CUED clip of the layer
    page.wait_for_function("document.querySelector('#clippanel .ph').textContent.includes('Ocean Waves')", timeout=5000)
    n0 = len(mock.log)
    clip_ctl(page, "Opacity").locator("input").fill("0.4")
    assert wait_for(lambda: any(c.get("cmd") == "set" and c["path"] == "clip/0/0/1/opacity" and c.get("adjust") == "next" for c in mock.log[n0:])), mock.log[n0:]
    # the layer copy: blend goes to a pending copy, the Layer panel shows it, LIVE shows the old one
    page.locator(".p-layer .fld").filter(has_text="Blend").locator("select").select_option("multiply")
    page.wait_for_selector("#adjust .adj-badge:not([hidden])", timeout=5000)
    assert page.locator("#adjust .adj-badge").inner_text().strip() == "1"
    assert mock.comp.pending_count() == 1
    assert mock.comp.layers[0].blend != "multiply"
    assert page.locator(".p-layer .fld").filter(has_text="Blend").locator("select").input_value() == "multiply"
    # NEXT sliders show the pending side: set the playing clip's opacity through its copy by selecting it
    page.keyboard.press("Tab")
    page.wait_for_function("!document.body.classList.contains('adj-next')", timeout=3000)
    page.wait_for_function("document.querySelector('.p-layer select').value !== 'multiply'", timeout=5000)
    page.keyboard.press("Tab")
    page.wait_for_selector("#adjust .adj-badge:not([hidden])")
    page.wait_for_function("document.querySelector('.p-layer select').value === 'multiply'", timeout=5000)
    # Discard and Apply now
    n0 = len(mock.log)
    page.locator("#adjust [data-act=discard]").click()
    assert wait_for(lambda: sent(mock, "adjust_discard", n0))
    assert wait_for(lambda: mock.comp.pending_count() == 0)
    page.wait_for_selector("#adjust .adj-badge", state="hidden", timeout=5000)
    page.locator(".p-layer .fld").filter(has_text="Blend").locator("select").select_option("multiply")
    page.wait_for_selector("#adjust [data-act=commit]", timeout=5000)
    n0 = len(mock.log)
    page.locator("#adjust [data-act=commit]").click()
    assert wait_for(lambda: any(c.get("unit") == "now" for c in sent(mock, "adjust_commit", n0)))
    assert wait_for(lambda: mock.comp.layers[0].blend == "multiply")
    assert not bad, bad
    page.close()


def test_adjust_next_disables_what_the_back_end_refuses(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    cell_at(page, 0, 0).click()
    page.wait_for_selector(".p-layer input[aria-label='Layer name']")
    page.keyboard.press("Tab")
    page.wait_for_function("document.body.classList.contains('adj-next')", timeout=3000)
    for sel in (".p-layer input[aria-label='Layer name']", "button[aria-label='Remove layer'], .p-layer button:has-text('Remove layer')",
                "[data-act=layer_add]", "[data-act=fxlayer_add]", "[data-act=column_add]", ".btn.flag[data-key=bypass] >> nth=0",
                ".btn.flag[data-key=solo] >> nth=0", ".btn.flag.side >> nth=0", "button[aria-label='Add a deck']"):
        el = page.locator(sel).first
        assert el.is_disabled(), sel
        assert "LIVE" in (el.get_attribute("title") or ""), (sel, el.get_attribute("title"))
    assert page.locator(".p-layer .fld").filter(has_text="Crossfader side").locator("select").is_disabled()
    # a rename by double-tap does not start in NEXT
    page.locator(".strip[data-l='0'] .sname").dblclick()
    page.wait_for_timeout(300)
    assert page.locator(".strip .inedit").count() == 0
    # CANCEL says it also discards pending changes
    post(d["port"], "/api/cmd", [dict(cmd="cue_cell", deck=0, layer=1, column=0)])
    page.wait_for_selector(".gorow .cancel:not([hidden])", timeout=5000)
    assert "pending" in page.locator(".gorow .cancel").get_attribute("title").lower()
    # back in LIVE they work again
    page.keyboard.press("Tab")
    page.wait_for_function("!document.body.classList.contains('adj-next')", timeout=3000)
    assert page.locator("[data-act=layer_add]").first.is_enabled()
    assert page.locator(".p-layer input[aria-label='Layer name']").is_enabled()
    # a command the back end refuses on NEXT still shows its toast
    post(d["port"], "/api/cmd", [dict(cmd="layer_add", adjust="next")])
    page.wait_for_selector(".toast", timeout=5000)
    assert not bad, bad
    page.close()


@pytest.mark.parametrize("size", [(1440, 900), (1280, 720)])
def test_adjust_next_with_pending_still_fits_one_screen(browser, fresh, size):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    page.set_viewport_size({"width": size[0], "height": size[1]})
    cell_at(page, 0, 0).click()
    page.keyboard.press("Tab")
    page.wait_for_function("document.body.classList.contains('adj-next')", timeout=3000)
    page.locator(".p-layer .fld").filter(has_text="Blend").locator("select").select_option("alpha")
    page.wait_for_selector("#adjust [data-act=commit]", timeout=5000)
    page.wait_for_timeout(300)
    r = page.evaluate("""() => { const b = (s) => { const e = document.querySelector(s).getBoundingClientRect(); return [e.left, e.top, e.right, e.bottom]; };
        return { h: innerHeight, w: innerWidth, scrollH: document.documentElement.scrollHeight, scrollW: document.documentElement.scrollWidth,
                 mid: b('#midbar'), hint: b('#hint'), adj: b('#adjust') }; }""")
    assert r["scrollH"] <= r["h"] + 1 and r["scrollW"] <= r["w"] + 1, r
    assert r["mid"][3] - r["mid"][1] < 130, r["mid"]
    assert r["hint"][3] <= r["h"] + 1, r
    assert r["adj"][2] <= r["w"] + 1, r
    page.close()


def test_motion_section_kinds_controls_presets_and_images(browser, fresh):
    d = fresh()
    mock = d["mock"]
    port = d["port"]
    page, bad = open_panel(browser, d["url"])
    post(port, "/api/cmd", [dict(cmd="slot_set", deck=0, layer=3, column=5, clip=dict(id="img-buddha", name="Buddha", beats=4, frames=1, fps=24))])
    cell_at(page, 0, 0).click()
    page.wait_for_selector(".p-clip .motion")
    meta = gj(port, "/api/meta")["motions"]
    kinds = [b.get_attribute("data-kind") for b in page.locator(".motion-kinds button").all()]
    assert kinds == ["none", "pass", "approach", "recede", "orbit", "drift"], kinds
    assert page.locator(".motion-desc").inner_text().strip()
    assert page.locator(".motion .ctl").count() == 0
    n0 = len(mock.log)
    page.locator(".motion-kinds button[data-kind=approach]").click()
    assert wait_for(lambda: any(c.get("kind") == "approach" and (c["deck"], c["layer"], c["column"]) == (0, 0, 0) for c in sent(mock, "slot_motion", n0))), mock.log[n0:]
    names = [p["name"] for p in meta["approach"]["params"]]
    page.wait_for_function(f"document.querySelectorAll('.p-clip .motion .ctl').length === {len(names)}", timeout=5000)
    assert page.locator(".p-clip .motion .ctl .btn.sound").count() == len(names)
    assert page.locator(".motion-kinds button[data-kind=approach]").get_attribute("aria-pressed") == "true"
    # presets only set ordinary values
    n0 = len(mock.log)
    page.get_by_role("button", name="Straight through you").click()
    assert wait_for(lambda: any(c["path"] == "clip/0/0/0/motion/spread" and c["value"] == 0 for c in sent(mock, "set", n0)))
    page.get_by_role("button", name="Swarm past").click()
    assert wait_for(lambda: any(c["path"] == "clip/0/0/0/motion/count" and c["value"] == 12 for c in sent(mock, "set", n0)))
    assert wait_for(lambda: slot_of(mock, 0, 0).motion.bank.base("count") == 12 and slot_of(mock, 0, 0).motion.bank.base("spread") == pytest.approx(0.6))
    page.wait_for_function("document.querySelector('.p-clip .motion .ctl input[aria-label=\"How many\"]').value === '12'", timeout=5000)
    # a Sound driver works on a motion control (blue ring)
    page.locator(".p-clip .motion .ctl").first.locator(".btn.sound").click()
    page.get_by_role("button", name="Sound band").click()
    page.wait_for_selector(".drv-card")
    page.get_by_role("button", name="Done").click()
    page.wait_for_selector(".p-clip .motion .ctl.driven", timeout=5000)
    assert any(c["path"].startswith("clip/0/0/0/motion/") for c in sent(mock, "driver_add"))
    # the other kinds and their presets
    page.locator(".motion-kinds button[data-kind=pass]").click()
    page.get_by_role("button", name="Rising").click()
    assert wait_for(lambda: slot_of(mock, 0, 0).motion.kind == "pass" and slot_of(mock, 0, 0).motion.bank.base("angle") == pytest.approx(0.25))
    page.locator(".motion-kinds button[data-kind=orbit]").click()
    page.get_by_role("button", name="Halo").click()
    assert wait_for(lambda: slot_of(mock, 0, 0).motion.kind == "orbit")
    page.locator(".motion-kinds button[data-kind=none]").click()
    assert wait_for(lambda: slot_of(mock, 0, 0).motion.kind == "none")
    page.wait_for_function("document.querySelectorAll('.p-clip .motion .ctl').length === 0", timeout=5000)
    # an image clip (one frame): no Sync, Direction or playhead, and it says Image
    cell_at(page, 3, 5).click()
    page.wait_for_function("document.querySelector('#clippanel .ph').textContent.includes('Buddha')", timeout=5000)
    assert "Image" in page.locator(".p-clip .imgnote").inner_text()
    assert page.locator(".p-clip .fld").filter(has_text="Sync").count() == 0
    assert page.locator(".p-clip .fld").filter(has_text="Direction").count() == 0
    assert page.locator('.p-clip input[aria-label="Playhead"]').count() == 0
    assert page.locator(".p-clip .motion").count() == 1
    # and a normal clip keeps them
    cell_at(page, 0, 0).click()
    page.wait_for_selector(".p-clip .fld:has-text('Sync')")
    assert page.locator('.p-clip input[aria-label="Playhead"]').count() == 1
    # motion on NEXT carries the key
    page.keyboard.press("Tab")
    page.wait_for_function("document.body.classList.contains('adj-next')", timeout=3000)
    n0 = len(mock.log)
    page.locator(".motion-kinds button[data-kind=drift]").click()
    assert wait_for(lambda: any(c.get("kind") == "drift" and c.get("adjust") == "next" for c in sent(mock, "slot_motion", n0)))
    assert not bad, bad
    page.close()


def open_assistant(browser, fresh, **mock_attrs):
    d = fresh()
    for k, v in mock_attrs.items():
        setattr(d["mock"].assistant, k, v)
    page, bad = open_panel(browser, d["url"])
    page.locator("#tabs").get_by_role("tab", name="AI").click()
    page.wait_for_selector(".ast")
    return d, page, bad


def test_assistant_off_state_privacy_notice_enable_and_backend_chooser(browser, fresh):
    d, page, bad = open_assistant(browser, fresh)
    mock = d["mock"]
    st = gj(d["port"], "/api/assistant")
    page.wait_for_function("(document.querySelector('.ast-notice') || {}).innerText", timeout=5000)   # filled in after a fetch
    assert page.locator(".ast-notice").inner_text().strip() == st["notice"]
    assert page.locator(".ast-on").count() == 0 or not page.locator(".ast-on").is_visible()
    opts = page.locator("select.ast-backend option")
    labels = [(o.get_attribute("value"), o.is_disabled()) for o in opts.all()]
    assert ("claude", False) in labels
    assert all(not dis for v, dis in labels), "only available back ends can be chosen"
    assert "antigravity" not in [v for v, _ in labels]
    page.get_by_role("button", name="Enable").click()
    assert wait_for(lambda: mock.assistant.enabled and mock.assistant.backend == "claude")
    page.wait_for_selector(".ast-on .ast-text", timeout=5000)
    ta = page.locator(".ast-text")
    assert ta.get_attribute("maxlength") == "1000"
    assert [o.get_attribute("value") for o in page.locator("select.ast-mode option").all()] == ["coach", "suggest", "do"]
    assert page.locator("select.ast-target").input_value() == "next"
    assert not bad, bad
    page.close()


def test_assistant_suggest_flow_steps_commands_apply_and_text_only(browser, fresh):
    d, page, bad = open_assistant(browser, fresh, enabled=True, backend="claude")
    mock = d["mock"]
    page.wait_for_selector(".ast-on .ast-text")
    ta = page.locator(".ast-text")
    ta.focus()
    n0 = len(mock.log)
    page.keyboard.type("make it blue t ")
    page.keyboard.press("Shift+Enter")
    page.keyboard.type("two")
    page.wait_for_timeout(200)
    assert not mock.assistant.asks, "Shift+Enter does not send"
    assert "\n" in ta.input_value()
    assert not [c for c in mock.log[n0:] if c.get("cmd") in ("tap", "go")], "shortcuts are off while the text box has focus"
    page.keyboard.press("Enter")
    assert wait_for(lambda: len(mock.assistant.asks) == 1)
    ask = mock.assistant.asks[0]
    assert ask["mode"] == "suggest" and ask["target"] == "next" and ask["text"].startswith("make it blue t") and "repeat_bars" not in ask
    page.wait_for_selector(".ast-entry .ast-say", timeout=8000)
    assert "<b>" in page.locator(".ast-say").inner_text() and page.locator(".ast-say b").count() == 0
    assert page.locator(".ast-steps li").count() == 2
    items = page.locator(".ast-cmds li")
    assert items.count() == 4
    texts = [i.locator(".ast-cmdtext").inner_text() for i in items.all()]
    assert "{" not in texts[0] and "opacity" in texts[0].lower(), texts
    assert texts[3].startswith("{") and "mystery" in texts[3], texts
    assert [i.locator(".chip-status").inner_text() for i in items.all()] == ["pending", "pending", "pending", "rejected"]
    assert "not allowed" in items.nth(3).inner_text()
    # apply one, then all
    items.nth(1).get_by_role("button", name="Apply").click()
    assert wait_for(lambda: mock.assistant.applied_indexes == [[1]])
    page.wait_for_function("document.querySelectorAll('.ast-cmds li .chip-status')[1].textContent === 'applied'", timeout=5000)
    page.get_by_role("button", name="Apply all").click()
    assert wait_for(lambda: len(mock.assistant.applied_indexes) == 2)
    page.wait_for_function("[...document.querySelectorAll('.ast-cmds li .chip-status')].slice(0, 3).every((e) => e.textContent === 'applied')", timeout=5000)
    page.wait_for_function("document.querySelectorAll('.ast-apply-all').length === 0 || document.querySelector('.ast-apply-all').disabled", timeout=5000)
    assert not bad, bad
    page.close()


def test_assistant_target_live_asks_each_session_do_mode_autopilot_stop(browser, fresh):
    d, page, bad = open_assistant(browser, fresh, enabled=True, backend="claude")
    mock = d["mock"]
    page.wait_for_selector(".ast-on .ast-text")
    # repeat is only for Do it
    assert page.locator("input.ast-repeat").count() == 0 or not page.locator("input.ast-repeat").is_visible()
    page.locator("select.ast-target").select_option("live")
    page.wait_for_selector(".dlg")
    page.locator(".dlg [data-cancel]").click()
    assert page.locator("select.ast-target").input_value() == "next"
    page.locator("select.ast-target").select_option("live")
    dialog_ok(page)
    assert page.locator("select.ast-target").input_value() == "live"
    assert page.locator(".ast-livewarn").is_visible()
    page.locator("select.ast-mode").select_option("do")
    page.wait_for_selector("input.ast-repeat", state="visible")
    page.locator("input.ast-repeat").fill("8")
    page.locator(".ast-text").fill("keep changing scenes")
    page.locator(".ast-text").press("Enter")
    assert wait_for(lambda: len(mock.assistant.asks) == 1)
    ask = mock.assistant.asks[0]
    assert ask["mode"] == "do" and ask["target"] == "live" and ask["repeat_bars"] == 8, ask
    page.wait_for_selector(".ast-stop", state="visible", timeout=8000)
    assert page.locator(".ast-stop").inner_text().strip().upper() == "STOP"
    # no second prompt in the same session
    page.locator("select.ast-target").select_option("next")
    page.locator("select.ast-target").select_option("live")
    assert page.locator(".dlg").count() == 0
    page.locator(".ast-stop").click()
    assert wait_for(lambda: mock.assistant.stops == 1)
    page.wait_for_selector(".ast-stop", state="hidden", timeout=5000)
    assert not bad, bad
    page.close()


def test_assistant_highlights_panel_elements_and_controls(browser, fresh):
    d, page, bad = open_assistant(browser, fresh, enabled=True, backend="claude")
    mock = d["mock"]
    page.wait_for_selector(".ast-on .ast-text")
    page.locator("select.ast-mode").select_option("coach")
    page.locator(".ast-text").fill("where is the tempo?")
    page.locator(".ast-text").press("Enter")
    page.wait_for_selector(".ast-entry .ast-say", timeout=8000)
    page.wait_for_function("document.querySelector('[data-ui=\"midbar.tempo\"]').classList.contains('ui-pulse')", timeout=5000)
    page.wait_for_function("document.querySelector('.ctl[data-path=\"layer/0/opacity\"]').classList.contains('ui-pulse')", timeout=5000)
    page.wait_for_function("!document.querySelector('[data-ui=\"midbar.tempo\"]').classList.contains('ui-pulse')", timeout=9000)
    assert not [c for c in mock.log if c.get("cmd") not in ("select", "set")], "coach sends nothing"
    assert not bad, bad
    page.close()


def test_assistant_polls_only_while_open_or_thinking(browser, fresh):
    d, page, bad = open_assistant(browser, fresh, enabled=True, backend="claude")
    mock = d["mock"]
    page.wait_for_timeout(2600)
    n = mock.hits["/api/assistant"]
    assert 1 <= n <= 5, n
    page.locator("#tabs").get_by_role("tab", name="Library").click()
    page.wait_for_timeout(1500)
    n1 = mock.hits["/api/assistant"]
    page.wait_for_timeout(2500)
    assert mock.hits["/api/assistant"] == n1, "no polling while another tab is open and nothing is thinking"
    # a request that is thinking keeps polling even when the tab is closed
    mock.assistant.think_s = 2.5
    page.locator("#tabs").get_by_role("tab", name="AI").click()
    page.locator("select.ast-mode").select_option("suggest")
    page.locator(".ast-text").fill("another")
    page.locator(".ast-text").press("Enter")
    page.locator("#tabs").get_by_role("tab", name="Library").click()
    base = mock.hits["/api/assistant"]
    assert wait_for(lambda: mock.hits["/api/assistant"] >= base + 2, 5.0), "polls while a request is thinking"
    assert not bad, bad
    page.close()


def test_assistant_command_sentences_cover_every_command_the_assistant_may_send(browser, fresh):
    try:
        from stage import assistant as sa
        table = {k: v for k, v in sa.COMMANDS.items() if v["allow"]}
    except Exception as ex:                      # the assistant module needs the engine's imports
        pytest.skip(f"stage.assistant not importable here: {ex}")
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    sample = {"path": "layer/1/fx/0/amount", "value": 0.5, "spec": {"kind": "audio"}, "index": 0, "deck": 0, "layer": 1, "column": 2,
              "clip_id": "clip01-ocean-waves", "target": "layer/1", "type": "glow", "to": 0, "kind": "approach", "unit": "bar", "enabled": True,
              "name": "Intro", "rate": 0.1, "beat": 8, "marker": "Drop", "id": "b1", "on": True, "cell": [0, 1, 2], "blend": "add", "side": "a",
              "bpm": 120}
    out = page.evaluate("""async ({names, sample}) => {
        const m = await import('/static/assistant_text.js');
        return names.map((n) => [n, m.describeCommand(Object.assign({cmd: n}, sample))]);
    }""", {"names": sorted(table), "sample": sample})
    for name, text in out:
        assert isinstance(text, str) and text and not text.startswith("{"), (name, text)
    odd = page.evaluate("""async () => { const m = await import('/static/assistant_text.js'); return m.describeCommand({cmd: 'mystery', x: 1}); }""")
    assert odd.startswith("{") and "mystery" in odd
    assert not bad, bad
    page.close()


def test_ui_map_ids_have_a_data_ui_element_in_the_panel():
    src = (ROOT / "stage" / "assistant.py").read_text("utf-8")
    ids = re.findall(r'^    "([a-z_]+(?:\.[a-z_]+)?)": dict\(label=', src, flags=re.M)
    assert len(ids) >= 20
    panel = "\n".join(p.read_text("utf-8") for p in panel_files(".js", ".html"))
    for uid in ids:
        assert re.search(r"""data-ui['"]?[^\n]{0,20}['"]""" + re.escape(uid) + r"""['"]""", panel) or f'id="{uid}"' in panel, f"no element for {uid}"
    assert re.search(r"""data-ui['"]?[^\n]{0,60}['"]assistant['"]""", panel)


# ---------------------------------------------------------------- timeline view (arrangements)

TL_PROBE = """() => {
    const box = (s) => { const e = document.querySelector(s); if (!e) return null; const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
    return {scrollH: document.documentElement.scrollHeight, scrollW: document.documentElement.scrollWidth, h: window.innerHeight, w: window.innerWidth,
            boxes: Object.fromEntries(['#monitors', '#grid', '#midbar', '#layerpanel', '#clippanel', '#browser', '#hint'].map((s) => [s, box(s)]))};
}"""


def tl_check_one_screen(page, label):
    r = page.evaluate(TL_PROBE)
    assert r["scrollH"] <= r["h"] + 1 and r["scrollW"] <= r["w"] + 1, (label, r)
    for name, b in r["boxes"].items():
        assert b is not None, (label, name)
        assert b[0] >= -1 and b[1] >= -1 and b[2] <= r["w"] + 1 and b[3] <= r["h"] + 1, (label, name, b)


def tw(cond, secs=20.0):
    """wait_for with room for a busy machine (other test runs share this one)."""
    return wait_for(cond, secs)


def tl_page(browser, d, size=(1440, 900), init=None):
    page, bad = open_panel(browser, d["url"], init=init)
    if size != (1440, 900):
        page.set_viewport_size({"width": size[0], "height": size[1]})
        page.wait_for_timeout(200)
    page.locator('.viewsw [data-view="timeline"]').click()
    page.wait_for_selector("#tlpane:not([hidden]) .tl-lane[data-l='0']")
    page.wait_for_function("Number(document.querySelector('#tlpane').dataset.ppb) > 0")
    return page, bad


def layer_uid(mock, l):
    return mock.comp.layers[l].uid


def slot_uid(mock, l, c, deck=0):
    return mock.comp.decks[deck].slots[(l, c)].uid


def tl_seed(mock, *cmds):
    r0 = mock.arr.revision
    for c in cmds:
        mock.submit(c)
    assert tw(lambda: mock.arr.revision >= r0 + len(cmds)), (list(mock.errors), mock.arr.revision, r0)


def tl_block(mock, layer, col, start, length, **kw):
    return dict(cmd="tl_add", kind="block", layer=layer_uid(mock, layer), slot=slot_uid(mock, layer, col), start=start, length=length, **kw)


def lane_xy(page, beat, layer=0, frac=0.5):
    return page.evaluate("""([beat, l, frac]) => { const root = document.querySelector('#tlpane'); const lane = document.querySelector('.tl-lane[data-l="' + l + '"]');
        const r = lane.getBoundingClientRect(); return [r.left + (beat - Number(root.dataset.start)) * Number(root.dataset.ppb), r.top + r.height * frac]; }""", [beat, layer, frac])


def ruler_xy(page, beat, upper=False):
    return page.evaluate("""([beat, upper]) => { const root = document.querySelector('#tlpane'); const r = document.querySelector('.tl-ruler').getBoundingClientRect();
        return [r.left + (beat - Number(root.dataset.start)) * Number(root.dataset.ppb), r.top + (upper ? 6 : 24)]; }""", [beat, upper])


def alane_xy(page, path, beat, frac=0.5):
    return page.evaluate("""([path, beat, frac]) => { const root = document.querySelector('#tlpane'); const lane = document.querySelector('.alane[data-path="' + path + '"]');
        const r = lane.getBoundingClientRect(); return [r.left + (beat - Number(root.dataset.start)) * Number(root.dataset.ppb), r.top + r.height * frac]; }""", [path, beat, frac])


def box_of(page, selector):
    return page.evaluate("""(s) => { const r = document.querySelector(s).getBoundingClientRect(); return {l: r.left, t: r.top, r: r.right, b: r.bottom, w: r.width, h: r.height, cx: (r.left + r.right) / 2, cy: (r.top + r.bottom) / 2}; }""", selector)


def mouse_drag(page, x0, y0, x1, y1, steps=6):
    page.mouse.move(x0, y0)
    page.mouse.down()
    page.mouse.move(x1, y1, steps=steps)
    page.mouse.up()


def tl_wait_cmd(mock, name, since, **match):
    def found():
        return [c for c in sent(mock, name, since) if all(c.get(k) == v for k, v in match.items())]
    assert tw(found), (name, match, mock.log[since:], list(mock.errors))
    return found()[-1]


@pytest.mark.parametrize("size", [(1440, 900), (1280, 720)])
def test_browser_timeline_toggle_keeps_the_one_screen_layout(browser, fresh, size):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.wait_for_timeout(300)
    tl_check_one_screen(page, "grid")
    assert page.locator("#tlpane").is_hidden() and page.locator(".gridscroll").is_visible()
    grid_names = page.evaluate("() => [...document.querySelectorAll('#gridpane .strip .sname')].map((e) => e.textContent)")
    page.keyboard.press("g")                                        # the key toggles
    page.wait_for_selector("#tlpane:not([hidden]) .tl-lane")
    page.wait_for_timeout(300)
    assert page.locator("#gridpane").is_hidden()
    tl_check_one_screen(page, "timeline")
    for sel in ("#monitors", "#midbar", "#layerpanel", "#clippanel", "#browser", "#hint"):
        assert page.locator(sel).is_visible(), sel
    r = page.evaluate("""() => { const sc = document.querySelector('.tl-scroll'), bar = document.querySelector('.tl-bar'), g = document.querySelector('#grid').getBoundingClientRect();
        const lanes = [...document.querySelectorAll('.tl-lane.tracklane')].map((e) => { const b = e.getBoundingClientRect(); return [Number(e.dataset.l), b.top, b.bottom, b.width]; });
        return {sc: [sc.scrollHeight, sc.clientHeight], bar: [bar.scrollWidth, bar.clientWidth], lanes, grid: [g.top, g.bottom, g.left, g.right],
                names: [...document.querySelectorAll('.tl-strip .sname')].map((e) => e.textContent)}; }""")
    assert r["sc"][0] <= r["sc"][1] + 1, ("every track is visible without scrolling", r["sc"])
    assert r["bar"][0] <= r["bar"][1] + 1, ("the transport row is not cut off", r["bar"])
    assert [l[0] for l in r["lanes"]] == [3, 2, 1, 0], "the top layer is the top track"
    assert all(a[1] < b[1] for a, b in zip(r["lanes"], r["lanes"][1:]))
    assert all(l[2] <= r["grid"][1] + 1 and l[1] >= r["grid"][0] and l[3] > 300 for l in r["lanes"]), r
    assert r["names"] == grid_names and len(grid_names) == 4, (r["names"], grid_names)
    page.locator("#tab-stage").click()   # the switch, with the mouse
    page.wait_for_selector("#tlpane", state="hidden")
    tl_check_one_screen(page, "grid again")
    # G is ignored while typing
    page.locator("input[data-ui='browser.search']").click()
    page.keyboard.type("g")
    assert page.locator("input[data-ui='browser.search']").input_value() == "g" and page.locator("#tlpane").is_hidden()
    assert not bad, bad
    page.close()


def test_browser_timeline_adds_blocks_from_the_library(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = tl_page(browser, d)
    n0 = len(mock.log)
    # 1. a clip that is not in the layer yet: first a grid slot (first empty cell of layer 3), then the block
    x, y = lane_xy(page, 4.3, 3)
    drag_to(page.locator('.lcard[data-id="clip00-neon-city"]'), page.locator('.tl-lane[data-l="3"]'), clientX=x, clientY=y)
    lib = tl_wait_cmd(mock, "slot_from_library", n0, deck=0, layer=3, column=0, clip_id="clip00-neon-city")
    add = tl_wait_cmd(mock, "tl_add", n0, kind="block")
    assert add["layer"] == layer_uid(mock, 3) and add["slot"] == slot_uid(mock, 3, 0) and add["start"] == 4.0 and add["length"] == 4.0, add
    assert add["snap"] == 1.0 and add["g"] == lib["g"], (add, lib)
    assert mock.log.index(lib) < mock.log.index(add)
    page.wait_for_selector('.tl-lane[data-l="3"] .tl-blk[data-id="b1"]')
    blk = page.locator('.tl-blk[data-id="b1"]')
    text = blk.inner_text()
    assert "Neon City" in text and "4 beats" in text, (text, blk.evaluate("(e) => [e.className, e.style.width, e.firstChild.className, e.children[1].textContent]"))
    assert blk.locator("img.tl-thumb").count() == 1
    # 2. a clip that already sits in a slot of that layer: no new slot
    n1 = len(mock.log)
    x, y = lane_xy(page, 12.0, 0)
    drag_to(page.locator('.lcard[data-id="clip01-ocean-waves"]'), page.locator('.tl-lane[data-l="0"]'), clientX=x, clientY=y)
    add2 = tl_wait_cmd(mock, "tl_add", n1, kind="block")
    assert add2["slot"] == slot_uid(mock, 0, 1) and add2["length"] == 8.0 and add2["start"] == 12.0 and add2["layer"] == layer_uid(mock, 0), add2
    assert not sent(mock, "slot_from_library", n1) and not sent(mock, "column_add", n1)
    # 3. tap a library clip, then tap a track position
    n2 = len(mock.log)
    page.locator('.lcard[data-id="clip04-fern-spiral"]').click()
    assert page.locator(".tl-armed").is_visible()
    x, y = lane_xy(page, 20.0, 1)
    page.mouse.click(x, y)
    add3 = tl_wait_cmd(mock, "tl_add", n2, kind="block")
    assert add3["layer"] == layer_uid(mock, 1) and add3["start"] == 20.0 and add3["slot"] == slot_uid(mock, 1, 1), add3
    assert sent(mock, "slot_from_library", n2)[0]["layer"] == 1
    # 4. a layer with no empty cell: a column is added first
    for c in range(8):
        if (2, c) not in mock.comp.decks[0].slots:
            post(d["port"], "/api/cmd", [dict(cmd="slot_set", deck=0, layer=2, column=c, clip=mock.slot_clip(mock.clips[9]))])
    assert tw(lambda: all((2, c) in mock.comp.decks[0].slots for c in range(8)))
    page.wait_for_function("document.querySelectorAll('#gridpane .cell:not(.empty)').length >= 15")
    n3 = len(mock.log)
    x, y = lane_xy(page, 28.0, 2)
    drag_to(page.locator('.lcard[data-id="clip05-star-gate"]'), page.locator('.tl-lane[data-l="2"]'), clientX=x, clientY=y)
    col = tl_wait_cmd(mock, "column_add", n3, deck=0)
    lib3 = tl_wait_cmd(mock, "slot_from_library", n3, layer=2, column=8)
    add4 = tl_wait_cmd(mock, "tl_add", n3, kind="block")
    assert add4["slot"] == slot_uid(mock, 2, 8) and add4["layer"] == layer_uid(mock, 2), add4
    assert col["g"] == lib3["g"] == add4["g"]
    assert mock.log.index(col) < mock.log.index(lib3) < mock.log.index(add4)
    assert mock.comp.decks[0].columns == 9
    assert not bad, bad
    page.close()


SLOW_GRID = """() => { const f = window.fetch; window.fetch = async (u, o) => { const r = await f(u, o);
    if (String(u).includes('/api/structure')) await new Promise((k) => setTimeout(k, 700)); return r; }; }"""      # the panel learns late what the grid holds


def test_browser_timeline_two_quick_adds_take_two_cells(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = tl_page(browser, d)
    page.evaluate(SLOW_GRID)
    n0 = len(mock.log)
    for clip, beat in (("clip00-neon-city", 4.3), ("clip04-fern-spiral", 12.0)):
        x, y = lane_xy(page, beat, 3)
        drag_to(page.locator(f'.lcard[data-id="{clip}"]'), page.locator('.tl-lane[data-l="3"]'), clientX=x, clientY=y)
    assert tw(lambda: len(sent(mock, "tl_add", n0)) == 2)
    a, b = sent(mock, "tl_add", n0)
    slots = mock.comp.decks[0].slots
    assert slots[(3, 0)].clip_id == "clip00-neon-city" and slots[(3, 1)].clip_id == "clip04-fern-spiral"
    assert (a["slot"], b["slot"]) == (slot_uid(mock, 3, 0), slot_uid(mock, 3, 1)) and a["g"] != b["g"]
    assert not bad, bad
    page.close()


def test_browser_timeline_add_never_replaces_a_clip_the_panel_has_not_seen_yet(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = tl_page(browser, d)
    page.evaluate(SLOW_GRID)
    n0 = len(mock.log)
    x, y = lane_xy(page, 28.0, 2)
    for c in range(8):                                                 # another device fills the layer now
        if (2, c) not in mock.comp.decks[0].slots:
            post(d["port"], "/api/cmd", [dict(cmd="slot_set", deck=0, layer=2, column=c, clip=mock.slot_clip(mock.clips[9]))])
    assert tw(lambda: all((2, c) in mock.comp.decks[0].slots for c in range(8)))
    before = {c: mock.comp.decks[0].slots[(2, c)].clip_id for c in range(8)}
    drag_to(page.locator('.lcard[data-id="clip05-star-gate"]'), page.locator('.tl-lane[data-l="2"]'), clientX=x, clientY=y)
    add = tl_wait_cmd(mock, "tl_add", n0, kind="block")
    assert {c: mock.comp.decks[0].slots[(2, c)].clip_id for c in range(8)} == before
    assert mock.comp.decks[0].columns == 9 and add["slot"] == slot_uid(mock, 2, 8)
    page.close()


def test_browser_timeline_move_resize_delete_duplicate(browser, fresh):
    d = fresh()
    mock = d["mock"]
    tl_seed(mock, tl_block(mock, 0, 0, 8, 4))
    page, bad = tl_page(browser, d)
    page.wait_for_selector('.tl-blk[data-id="b1"]')
    n0 = len(mock.log)
    b = box_of(page, '.tl-blk[data-id="b1"]')
    ppb = float(page.locator("#tlpane").get_attribute("data-ppb"))
    mouse_drag(page, b["cx"], b["cy"], b["cx"] + 4 * ppb + 3, b["cy"])         # +4 beats, snapped to the beat
    mv = tl_wait_cmd(mock, "tl_move", n0, id="b1")
    assert mv["beat"] == 12.0 and mv["snap"] == 1.0 and isinstance(mv["g"], str) and "layer" not in mv, mv
    assert tw(lambda: mock.arr.get("b1")["start"] == 12.0)
    assert abs(box_of(page, '.tl-blk[data-id="b1"]')["l"] - b["l"] - 4 * ppb) < 3
    # resize: the right edge, then the left edge
    n1 = len(mock.log)
    h = box_of(page, '.tl-blk[data-id="b1"] .tl-h.r')
    mouse_drag(page, h["cx"], h["cy"], h["cx"] + 2 * ppb, h["cy"])
    rs = tl_wait_cmd(mock, "tl_resize", n1, id="b1")
    assert rs["end"] == 18.0 and rs["snap"] == 1.0 and "start" not in rs, rs
    assert tw(lambda: mock.arr.get("b1")["length"] == 6.0)
    n2 = len(mock.log)
    h = box_of(page, '.tl-blk[data-id="b1"] .tl-h.l')
    mouse_drag(page, h["cx"], h["cy"], h["cx"] + 1 * ppb, h["cy"])
    rs2 = tl_wait_cmd(mock, "tl_resize", n2, id="b1")
    assert rs2["start"] == 13.0 and "end" not in rs2, rs2
    assert tw(lambda: (mock.arr.get("b1")["start"], mock.arr.get("b1")["length"]) == (13.0, 5.0))
    # duplicate right after (Ctrl+D), then delete (Delete)
    page.wait_for_timeout(800)                       # the panel takes the arrangement again 450 ms after an edit; Ctrl+D copies what the panel holds
    n3 = len(mock.log)
    b = box_of(page, '.tl-blk[data-id="b1"]')
    page.mouse.click(b["cx"], b["cy"])
    page.keyboard.press("Control+d")
    dup = tl_wait_cmd(mock, "tl_add", n3, kind="block")
    assert dup["start"] == 18.0 and dup["length"] == 5.0 and dup["layer"] == layer_uid(mock, 0) and dup["slot"] == slot_uid(mock, 0, 0), dup
    assert tw(lambda: mock.arr.get("b2") is not None)
    page.wait_for_selector('.tl-blk[data-id="b2"]')
    n4 = len(mock.log)
    b2 = box_of(page, '.tl-blk[data-id="b2"]')
    page.mouse.click(b2["cx"], b2["cy"])
    page.keyboard.press("Delete")
    rm = tl_wait_cmd(mock, "tl_remove", n4, id="b2")
    assert isinstance(rm["g"], str) and wait_for(lambda: mock.arr.get("b2") is None)
    page.wait_for_selector('.tl-blk[data-id="b2"]', state="detached")
    # a drag to another layer: the clip gets a slot on that layer, and one command moves the block there
    n5 = len(mock.log)
    b = box_of(page, '.tl-blk[data-id="b1"]')
    y2 = lane_xy(page, 0, 2)[1]
    mouse_drag(page, b["cx"], b["cy"], b["cx"], y2)
    mv2 = tl_wait_cmd(mock, "tl_set", n5, id="b1")
    assert mv2["layer"] == layer_uid(mock, 2) and mv2["slot"] == slot_uid(mock, 2, 0) and mv2["start"] == 13.0, mv2
    lib = sent(mock, "slot_from_library", n5)
    assert lib and lib[0]["layer"] == 2 and lib[0]["g"] == mv2["g"]
    assert tw(lambda: mock.arr.get("b1")["layer"] == layer_uid(mock, 2))
    page.wait_for_selector('.tl-lane[data-l="2"] .tl-blk[data-id="b1"]')
    assert not bad, bad
    page.close()


def test_browser_timeline_play_moves_the_playhead_and_lights_the_block(browser, fresh):
    d = fresh()
    mock = d["mock"]
    tl_seed(mock, tl_block(mock, 0, 0, 0, 8), tl_block(mock, 1, 0, 40, 4))
    page, bad = tl_page(browser, d)
    page.wait_for_selector('.tl-blk[data-id="b1"]')
    n0 = len(mock.log)
    assert page.locator('.tl-blk[data-id="b1"].now').count() == 0
    page.locator('.tl-b[data-act="play"]').click()
    tl_wait_cmd(mock, "tl_play", n0)
    page.wait_for_selector('.tl-blk[data-id="b1"].now', timeout=5000)
    assert page.locator('.tl-blk[data-id="b2"].now').count() == 0
    x1 = box_of(page, ".tl-ph")["l"]
    page.wait_for_timeout(600)
    x2 = box_of(page, ".tl-ph")["l"]
    assert x2 > x1 + 5, (x1, x2)
    assert re.fullmatch(r"\d+ \. \d+", page.locator(".tl-pos").inner_text())
    # smooth: the playhead moves on most animation frames, not once per live packet
    xs = page.evaluate("""() => new Promise((res) => { const out = []; let n = 0; const f = () => { out.push(document.querySelector('.tl-ph').getBoundingClientRect().left);
        if (++n < 40) requestAnimationFrame(f); else res(out); }; requestAnimationFrame(f); })""")
    changes = sum(1 for a, b in zip(xs, xs[1:]) if b != a)
    assert changes >= 20, (changes, xs)
    page.locator('.tl-b[data-act="stop"]').click()
    tl_wait_cmd(mock, "tl_stop", n0)
    page.wait_for_selector('.tl-blk[data-id="b1"].now', state="detached", timeout=5000)
    page.keyboard.press("p")                                                    # P is play and stop
    assert tw(lambda: len(sent(mock, "tl_play", n0)) >= 2)
    page.wait_for_selector('.tl-b[data-act="play"].on')
    page.keyboard.press("p")
    assert tw(lambda: len(sent(mock, "tl_stop", n0)) >= 2)
    assert not bad, bad
    page.close()


def test_browser_timeline_hold_section_shows_holding_and_release(browser, fresh):
    d = fresh()
    mock = d["mock"]
    tl_seed(mock, dict(cmd="tl_add", kind="section", start=4, end=8, name="Drop", hold=True), dict(cmd="tl_add", kind="section", start=0, end=4, name="Intro", hold=False))
    page, bad = tl_page(browser, d)
    page.wait_for_selector(".tl-sec.hold")
    r = page.evaluate("""() => { const s = document.querySelector('.tl-sec.hold'), c = getComputedStyle(s);
        return {bg: c.backgroundImage, pause: s.querySelector('.tl-pause').getBoundingClientRect().width, plain: getComputedStyle(document.querySelector('.tl-sec:not(.hold)')).backgroundImage, name: s.textContent}; }""")
    assert "repeating-linear-gradient" in r["bg"] and r["pause"] > 0 and "repeating" not in r["plain"] and "Drop" in r["name"], r
    n0 = len(mock.log)
    x, y = ruler_xy(page, 5.2)
    page.mouse.click(x, y)                                                      # stopped: the ruler moves the playhead
    sk = tl_wait_cmd(mock, "tl_seek", n0)
    assert sk["beat"] == 5.0 and sk["snap"] == 1.0, sk
    page.wait_for_function("document.querySelector('.tl-pos').textContent.trim() === '2 . 2'")
    assert page.locator(".tl-holding").is_hidden()
    page.locator('.tl-b[data-act="play"]').click()
    page.wait_for_selector(".tl-holding", state="visible", timeout=5000)
    assert page.locator(".tl-secname").inner_text() == "Drop"
    n1 = len(mock.log)
    x, y = ruler_xy(page, 2.0)
    page.mouse.click(x, y)                                                      # playing: the ruler does not seek
    page.wait_for_timeout(300)
    assert not sent(mock, "tl_seek", n1)
    page.locator('.tl-holding [data-act="release"]').click()
    tl_wait_cmd(mock, "tl_hold_release", n1)
    page.wait_for_selector(".tl-holding", state="hidden", timeout=5000)
    assert not bad, bad
    page.close()


def test_browser_timeline_markers_jump_and_are_added_inline(browser, fresh):
    d = fresh()
    mock = d["mock"]
    tl_seed(mock, dict(cmd="tl_add", kind="marker", beat=16, name="Chorus"))
    page, bad = tl_page(browser, d)
    page.wait_for_selector(".tl-mk")
    n0 = len(mock.log)
    page.locator(".tl-mk").click()
    jp = tl_wait_cmd(mock, "tl_jump", n0)
    assert jp["marker"] == "m1" and jp["unit"] == "bar", jp
    page.locator("label:has-text('Launch on') select").select_option("beat")
    n1 = len(mock.log)
    page.locator(".tl-mk").click()
    assert tl_wait_cmd(mock, "tl_jump", n1)["unit"] == "beat"
    # double-click the ruler: an inline name, Enter keeps it, Escape drops it
    n2 = len(mock.log)
    x, y = ruler_xy(page, 20.2)
    page.mouse.dblclick(x, y)
    page.wait_for_selector(".tl-mkin")
    page.keyboard.type("Bridge")
    page.keyboard.press("Enter")
    mk = tl_wait_cmd(mock, "tl_add", n2, kind="marker")
    assert mk["beat"] == 20.0 and mk["name"] == "Bridge" and mk["snap"] == 1.0, mk
    page.wait_for_function("document.querySelectorAll('.tl-mk').length === 2")
    page.wait_for_selector(".tl-mkin", state="detached")
    n3 = len(mock.log)
    x, y = ruler_xy(page, 24.0)
    page.mouse.dblclick(x, y)
    page.wait_for_selector(".tl-mkin")
    page.keyboard.type("Nope")
    page.keyboard.press("Escape")
    page.wait_for_selector(".tl-mkin", state="detached")
    page.wait_for_timeout(300)
    assert not [c for c in sent(mock, "tl_add", n3) if c.get("kind") == "marker"]
    assert not bad, bad
    page.close()


def test_timeline_draw_helpers_match_the_back_end(browser, fresh):
    """valueAt must give what Arrangement.values_at gives, for every curve; resolveBlocks the overlap rule."""
    from stage import timeline as tlm
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    arr = tlm.Arrangement()
    spec = [(2, 0.2, "hold"), (4, 0.9, "linear"), (8, 0.1, "smooth"), (12, 0.8, "linear"), (12, 0.3, "hold"), (16, 0.6, "smooth"), (20, 0.0, "linear")]
    for beat, v, curve in spec:
        arr.add("point", path="layer/0/opacity", beat=beat, value=v, curve=curve)
    pts = arr.to_json()["lanes"]["layer/0/opacity"]
    beats = [0, 1, 2, 3, 4, 5.5, 7.9, 8, 9, 10.25, 11.99, 12, 13, 15.5, 16, 17, 19.99, 20, 25]
    got = page.evaluate("""async ([pts, beats]) => { const m = await import('/static/timeline_draw.js'); const s = m.sortPoints(pts); return beats.map((b) => m.valueAt(s, b)); }""", [pts, beats])
    for b, g in zip(beats, got):
        assert g == pytest.approx(arr.values_at(b)["layer/0/opacity"], abs=1e-9), (b, g)
    a2 = tlm.Arrangement()
    for start, length in [(0, 8), (4, 8), (4, 2), (20, 4), (22, 4)]:
        a2.add("block", layer=1, start=start, length=length, slot=1)
    a2.add("block", layer=2, start=0, length=3, slot=2)
    blocks = a2.to_json()["blocks"]
    ends = page.evaluate("""async (blocks) => { const m = await import('/static/timeline_draw.js'); return m.resolveBlocks(blocks); }""", blocks)
    want = {b["id"]: b["end"] for b in a2.resolved_blocks()}
    assert ends == want, (ends, want)
    assert not bad, bad
    page.close()


def test_browser_timeline_automation_lanes_add_drag_menu_remove(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = tl_page(browser, d)
    page.locator('.tl-strip[data-l="0"] [data-act="expand"]').click()
    page.wait_for_selector(".tl-lane-add")
    page.locator(".tl-lane-add").click()
    opts = page.evaluate("() => [...document.querySelectorAll('.popover select option')].map((o) => o.value)")
    assert "layer/0/opacity" in opts and not any(o.startswith("clip/") for o in opts)       # nothing plays on layer 0 yet
    page.locator(".popover select").select_option("layer/0/opacity")
    page.get_by_role("button", name="Add lane").click()
    page.wait_for_selector('.tl-arow[data-path="layer/0/opacity"]')
    path = "layer/0/opacity"
    n0 = len(mock.log)
    x, y = alane_xy(page, path, 4.0, 0.5)
    page.mouse.click(x, y)
    p1 = tl_wait_cmd(mock, "tl_add", n0, kind="point")
    assert p1["path"] == path and p1["beat"] == 4.0 and abs(p1["value"] - 0.5) < 0.08 and p1["curve"] == "linear" and p1["snap"] == 1.0 and isinstance(p1["g"], str), p1
    page.wait_for_function("document.querySelectorAll('.tl-pt').length === 1")
    x, y = alane_xy(page, path, 12.0, 0.8)
    page.mouse.click(x, y)
    page.wait_for_function("document.querySelectorAll('.tl-pt').length === 2")
    # drag the first point: time and value in one command
    n1 = len(mock.log)
    pt = box_of(page, '.tl-pt[data-id="p1"]')
    nx, ny = alane_xy(page, path, 8.0, 0.25)
    mouse_drag(page, pt["cx"], pt["cy"], nx, ny)
    mv = tl_wait_cmd(mock, "tl_move", n1, id="p1")
    assert mv["beat"] == 8.0 and abs(mv["value"] - 0.75) < 0.1 and mv["snap"] == 1.0, mv
    assert tw(lambda: abs(mock.arr.get("p1")["beat"] - 8.0) < 1e-9)
    # the lane draws what the back end plays: every vertex of the drawn path lies on the interpolated curve
    page.wait_for_timeout(400)
    chk = page.evaluate("""(path) => { const root = document.querySelector('#tlpane'); const lane = document.querySelector('.alane[data-path="' + path + '"]');
        const dd = lane.querySelector('path').getAttribute('d');
        const nums = dd.match(/[ML]-?[0-9.]+ -?[0-9.]+/g).map((t) => t.slice(1).split(' ').map(Number));
        const tx = new DOMMatrix(getComputedStyle(lane.querySelector('.tl-content')).transform).m41;
        return {nums, tx, ppb: Number(root.dataset.ppb), H: lane.clientHeight, start: Number(root.dataset.start)}; }""", path)
    stored = sorted(mock.arr.to_json()["lanes"][path], key=lambda p: (p["beat"], int(p["id"][1:])))
    errs = []
    for x, y in chk["nums"]:
        beat = chk["start"] + (x + chk["tx"]) / chk["ppb"]                        # x is from the content's origin, which the view shifts by tx
        v = 1 - (y - 6) / (chk["H"] - 12)
        want = mock.arr.values_at(beat)[path]
        errs.append(abs(v - want))
    assert len(chk["nums"]) >= 3 and max(errs) < 0.03, (max(errs), chk["nums"][:6], stored)
    # a point's menu: curve and remove
    n2 = len(mock.log)
    page.locator('.tl-pt[data-id="p1"]').dblclick()
    page.get_by_role("button", name="Smooth").click()
    cs = tl_wait_cmd(mock, "tl_set", n2, id="p1")
    assert cs["curve"] == "smooth" and isinstance(cs["g"], str), cs
    assert tw(lambda: mock.arr.get("p1")["curve"] == "smooth")
    n3 = len(mock.log)
    page.locator('.tl-pt[data-id="p2"]').dblclick()
    page.get_by_role("button", name="Remove point").click()
    tl_wait_cmd(mock, "tl_remove", n3, id="p2")
    assert tw(lambda: mock.arr.get("p2") is None)
    page.wait_for_function("document.querySelectorAll('.tl-pt').length === 1")
    assert not bad, bad
    page.close()


def test_browser_timeline_lane_taken_over_by_hand_can_be_released(browser, fresh):
    d = fresh()
    mock = d["mock"]
    tl_seed(mock, dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=0, value=0.2, curve="linear"),
            dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=60, value=0.9, curve="linear"))
    page, bad = tl_page(browser, d)
    page.locator('.tl-strip[data-l="0"] [data-act="expand"]').click()          # the lane exists in the arrangement, so it is listed
    page.wait_for_selector('.tl-arow[data-path="layer/0/opacity"]')
    assert page.locator('[data-act="release-lane"]').is_hidden()
    page.locator('.tl-b[data-act="play"]').click()
    page.wait_for_timeout(300)
    post(d["port"], "/api/cmd", [dict(cmd="set", path="layer/0/opacity", value=0.6)])      # a hand on the control
    page.wait_for_selector('[data-act="release-lane"]', state="visible", timeout=5000)
    n0 = len(mock.log)
    page.locator('[data-act="release-lane"]').click()
    r = tl_wait_cmd(mock, "tl_release", n0)
    assert r["path"] == "layer/0/opacity"
    page.wait_for_selector('[data-act="release-lane"]', state="hidden", timeout=5000)
    assert not bad, bad
    page.close()


def test_browser_timeline_undo_redo_keys_go_to_the_arrangement(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    n0 = len(mock.log)
    page.keyboard.press("Control+z")                                            # grid view: the composition's undo
    assert tw(lambda: sent(mock, "undo", n0))
    page.keyboard.press("g")
    page.wait_for_selector("#tlpane:not([hidden])")
    n1 = len(mock.log)
    page.keyboard.press("Control+z")
    assert tw(lambda: sent(mock, "tl_undo", n1))
    page.keyboard.press("Control+Shift+Z")
    page.keyboard.press("Control+y")
    assert tw(lambda: len(sent(mock, "tl_redo", n1)) == 2)
    page.locator('.tl-b[data-act="undo"]').click()
    assert tw(lambda: len(sent(mock, "tl_undo", n1)) == 2)
    page.locator('.tl-b[data-act="redo"]').click()
    assert tw(lambda: len(sent(mock, "tl_redo", n1)) == 3)
    page.wait_for_timeout(200)
    assert not sent(mock, "undo", n1) and not sent(mock, "redo", n1)
    # an edit and its undo: a block comes and goes
    tl_seed(mock, tl_block(mock, 0, 0, 4, 4))
    page.wait_for_selector(".tl-blk")
    page.keyboard.press("Control+z")
    assert tw(lambda: mock.arr.get("b1") is None)
    page.wait_for_selector(".tl-blk", state="detached")
    page.keyboard.press("g")
    n2 = len(mock.log)
    page.keyboard.press("Control+z")
    assert tw(lambda: sent(mock, "undo", n2))
    assert not bad, bad
    page.close()


def test_browser_timeline_transport_loop_range_section_cue_snap_zoom(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = tl_page(browser, d)
    assert page.locator(".tl-empty").is_visible()
    assert "Drag clips from the Library onto a track, or arm REC and play the grid to capture a jam." in page.locator(".tl-empty").inner_text()
    n0 = len(mock.log)
    page.locator('.tl-b[data-act="rec"]').click()
    rc = tl_wait_cmd(mock, "tl_rec", n0, on=True)
    assert rc["snap"] == 1.0
    page.wait_for_selector('.tl-b[data-act="rec"].on')
    page.locator('.tl-b[data-act="rec"]').click()
    tl_wait_cmd(mock, "tl_rec", n0, on=False)
    # drag across the ruler: a range; Loop this
    x0, y0 = ruler_xy(page, 8.2)
    x1, _ = ruler_xy(page, 15.9)
    mouse_drag(page, x0, y0, x1, y0)
    page.wait_for_selector(".tl-rangebar", state="visible")
    n1 = len(mock.log)
    page.get_by_role("button", name="Loop this").click()
    lp = tl_wait_cmd(mock, "tl_loop", n1)
    assert lp["start"] == 8.0 and lp["end"] == 16.0, lp
    page.wait_for_selector('.tl-b[data-act="loop"].on')
    page.wait_for_selector(".tl-loopshade", state="visible")                    # drawn with the next live packet, not with the button
    n2 = len(mock.log)
    page.locator('.tl-b[data-act="loop"]').click()
    off = tl_wait_cmd(mock, "tl_loop", n2)
    assert off.get("start") is None and off.get("end") is None and "start" in off
    page.wait_for_selector('.tl-b[data-act="loop"].on', state="detached")
    # a range becomes a section
    x0, y0 = ruler_xy(page, 4.1)
    x1, _ = ruler_xy(page, 7.9)
    mouse_drag(page, x0, y0, x1, y0)
    page.get_by_role("button", name="Make section").click()
    page.locator(".popover input[aria-label='Section name']").fill("Verse")
    page.get_by_role("button", name="Hold section").click()
    n3 = len(mock.log)
    page.get_by_role("button", name="Save section").click()
    sec = tl_wait_cmd(mock, "tl_add", n3, kind="section")
    assert sec["start"] == 4.0 and sec["end"] == 8.0 and sec["name"] == "Verse" and sec["hold"] is True, sec
    page.wait_for_selector(".tl-sec.hold")
    # the cue track: click, pick a column
    n4 = len(mock.log)
    x, _ = lane_xy(page, 6.1, 0)
    cy = box_of(page, ".tl-lane.cuelane")["cy"]
    page.mouse.click(x, cy)
    page.get_by_role("button", name="Column 3").click()
    cue = tl_wait_cmd(mock, "tl_add", n4, kind="cue")
    assert cue["beat"] == 6.0 and cue["deck"] == 0 and cue["column"] == 2, cue
    page.wait_for_selector(".tl-cue")
    # snap: bar
    page.locator("#tlpane select[aria-label='Snap']").select_option("bar")
    n5 = len(mock.log)
    x, y = ruler_xy(page, 21.2)
    page.mouse.click(x, y)
    sk = tl_wait_cmd(mock, "tl_seek", n5)
    assert sk["beat"] == 20.0 and sk["snap"] == 4.0, sk
    # snap off: exactly where you let go (no snap field)
    page.locator("#tlpane select[aria-label='Snap']").select_option("off")
    n6 = len(mock.log)
    x, y = ruler_xy(page, 21.2)
    page.mouse.click(x, y)
    sk2 = tl_wait_cmd(mock, "tl_seek", n6)
    assert abs(sk2["beat"] - 21.2) < 0.1 and "snap" not in sk2, sk2
    # zoom: + and - buttons, the wheel with Ctrl, the limits
    root = page.locator("#tlpane")
    W = page.evaluate("() => document.querySelector('.tl-ruler').clientWidth")
    p0 = float(root.get_attribute("data-ppb"))
    page.locator('.tl-b[data-act="zin"]').click()
    page.wait_for_function("w => Math.abs(parseFloat(document.querySelector('#tlpane').dataset.ppb) / w - 1) < 0.01", arg=p0 * 2)   # drawn a moment after the click
    assert float(root.get_attribute("data-ppb")) == pytest.approx(p0 * 2, rel=0.01)
    for _ in range(8):
        page.locator('.tl-b[data-act="zin"]').click()
    page.wait_for_function("w => Math.abs(parseFloat(document.querySelector('#tlpane').dataset.ppb) / w - 1) < 0.01", arg=W / 4)   # drawn a moment after the click
    assert float(root.get_attribute("data-ppb")) == pytest.approx(W / 4, rel=0.01), "closest zoom: one bar fills the screen"
    for _ in range(14):
        page.locator('.tl-b[data-act="zout"]').click()
    page.wait_for_function("w => Math.abs(parseFloat(document.querySelector('#tlpane').dataset.ppb) / w - 1) < 0.01", arg=W / (256 * 4))   # drawn a moment after the click
    assert float(root.get_attribute("data-ppb")) == pytest.approx(W / (256 * 4), rel=0.01), "widest zoom: 256 bars"
    page.keyboard.down("Control")
    x, y = lane_xy(page, 0, 0)
    page.mouse.move(x + 100, y)
    page.mouse.wheel(0, -300)
    page.keyboard.up("Control")
    page.wait_for_timeout(100)
    assert float(root.get_attribute("data-ppb")) > W / (256 * 4) * 1.5
    # scrolling: the wheel on the ruler goes sideways
    s0 = float(root.get_attribute("data-start"))
    rx, ry = ruler_xy(page, 3.0)
    page.mouse.move(rx, ry)
    page.mouse.wheel(0, 400)
    page.wait_for_timeout(100)
    assert float(root.get_attribute("data-start")) > s0
    assert not bad, bad
    page.close()


def test_browser_timeline_rec_shows_what_the_back_end_writes(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = tl_page(browser, d)
    page.locator('.tl-b[data-act="rec"]').click()
    page.wait_for_selector('.tl-b[data-act="rec"].on')
    page.locator('.tl-b[data-act="play"]').click()
    page.wait_for_selector('.tl-b[data-act="play"].on')
    page.wait_for_timeout(400)
    post(d["port"], "/api/cmd", [dict(cmd="launch_cell", deck=0, layer=0, column=1, unit="now")])
    page.wait_for_selector(".tl-blk", timeout=6000)                             # fetched because timeline.revision moved
    assert tw(lambda: len(mock.arr.to_json()["blocks"]) >= 1)
    assert page.locator(".tl-empty").is_hidden()
    page.close()


def test_browser_timeline_500_blocks_render_and_scroll(browser, fresh):
    d = fresh()
    mock = d["mock"]
    r0 = mock.arr.revision
    for i in range(500):
        layer = i % 4
        col = {0: 0, 1: 0, 2: 1, 3: 2}[layer]
        mock.submit(tl_block(mock, layer, col, (i // 4) * 2, 2))
    assert tw(lambda: mock.arr.revision >= r0 + 500, 20), mock.arr.revision
    page, bad = tl_page(browser, d)
    page.wait_for_function("document.querySelector('#tlpane').dataset.blocks === '500'", timeout=15000)
    zout = page.locator('.tl-b[data-act="zout"]')
    for _ in range(12):
        zout.click()
    page.wait_for_timeout(300)
    r = page.evaluate("() => ({n: document.querySelectorAll('.tl-blk').length, thumbs: document.querySelectorAll('.tl-blk img').length})")
    assert r["n"] >= 300, r
    assert r["thumbs"] == 0, "blocks too narrow for a thumbnail do not load one"
    stats = page.evaluate("""() => new Promise((res) => { const times = []; let n = 0; const ruler = document.querySelector('.tl-ruler');
        const r = ruler.getBoundingClientRect();
        const step = (t) => { times.push(t); ruler.dispatchEvent(new WheelEvent('wheel', {deltaY: (n % 2 ? 1 : -1) * 90, bubbles: true, cancelable: true, clientX: r.left + 200, clientY: r.top + 10}));
            if (++n < 90) requestAnimationFrame(step); else { const d = times.slice(1).map((x, i) => x - times[i]).sort((a, b) => a - b); res({p50: d[d.length >> 1], p90: d[Math.floor(d.length * 0.9)], max: d[d.length - 1]}); } };
        requestAnimationFrame(step); })""")
    assert stats["p90"] < 150, stats
    # zoomed in again (from the left edge) only the blocks near the view are in the page
    page.keyboard.down("Control")
    page.mouse.move(box_of(page, ".tl-ruler")["l"] + 2, box_of(page, ".tl-ruler")["cy"])
    for _ in range(12):
        page.mouse.wheel(0, -500)
    page.keyboard.up("Control")
    page.wait_for_timeout(300)
    n = page.evaluate("() => document.querySelectorAll('.tl-blk').length")
    assert 0 < n < 200, n
    # still answers: a click on a button reaches the back end at once
    n0 = len(mock.log)
    page.locator('.tl-b[data-act="play"]').click()
    tl_wait_cmd(mock, "tl_play", n0)
    assert not bad, bad
    page.close()


def test_browser_timeline_controls_have_tooltips_and_hint_text(browser, fresh):
    d = fresh()
    mock = d["mock"]
    tl_seed(mock, tl_block(mock, 0, 0, 0, 4), dict(cmd="tl_add", kind="section", start=0, end=4, name="Intro", hold=False))
    page, bad = tl_page(browser, d)
    page.locator('.tl-strip[data-l="0"] [data-act="expand"]').click()
    page.wait_for_selector(".tl-lane-add")
    page.wait_for_timeout(300)
    find_bare = """() => [...document.querySelectorAll('#grid button, #grid input, #grid select, #grid [role=button], #grid canvas, #grid .tl-blk, #grid .tl-sec, #grid .tl-lane, #grid .tl-ruler')]
        .filter((e) => !e.hidden && !e.closest('[hidden]'))
        .filter((e) => !(e.closest('[title]') && e.closest('[title]').getAttribute('title').trim()))
        .map((e) => e.tagName + '.' + e.className + ' ' + (e.getAttribute('aria-label') || e.textContent || '').slice(0, 30))"""
    assert not page.evaluate(find_bare), page.evaluate(find_bare)
    hint = page.locator("#hint")
    for sel, words, key in [('.tl-b[data-act="play"]', "playhead", "Key: P"), ('.tl-b[data-act="rec"]', "launch", ""), ('.tl-b[data-act="follow"]', "playhead in view", ""),
                            ('.tl-b[data-act="undo"]', "arrangement", "Key: Ctrl+Z"), ('.viewsw [data-view="timeline"]', "arrange", "Key: G"),
                            ('.tl-lane-add', "automation", ""), ('.tl-b[data-act="zin"]', "bar", "Key: +")]:
        page.locator(sel).first.hover()
        page.wait_for_function("([w, k]) => { const t = document.querySelector('#hint').textContent; return t.toLowerCase().includes(w) && t.includes(k); }", arg=[words, key], timeout=3000)
    page.locator('.tl-blk[data-id="b1"]').hover()
    assert "drag" in hint.inner_text().lower()
    page.locator('.tl-snapfld select').focus()
    page.wait_for_function("document.querySelector('#hint').textContent.toLowerCase().includes('snap')", timeout=3000)
    assert not bad, bad
    page.close()


def test_panel_sends_the_timeline_commands_the_back_end_defines():
    from stage.timeline_engine import TL_CMDS
    sent_cmds = set()
    for js in panel_files(".js"):
        sent_cmds |= set(re.findall(r"""\bcmd:\s*['"](tl_[a-z_]+)['"]""", "\n".join(code_lines(js))))
    assert sent_cmds <= set(TL_CMDS), sent_cmds - set(TL_CMDS)
    for needed in ("tl_play", "tl_stop", "tl_seek", "tl_jump", "tl_loop", "tl_rec", "tl_release", "tl_hold_release", "tl_add", "tl_move",
                   "tl_resize", "tl_remove", "tl_set", "tl_undo", "tl_redo"):
        assert needed in sent_cmds, f"the panel never sends {needed}"


def test_browser_timeline_markers_cues_sections_move_follow_and_clip_lanes(browser, fresh):
    d = fresh()
    mock = d["mock"]
    tl_seed(mock, dict(cmd="tl_add", kind="marker", beat=8, name="Verse"), dict(cmd="tl_add", kind="cue", beat=4, deck=0, column=1),
            dict(cmd="tl_add", kind="section", start=12, end=16, name="Bridge", hold=False), tl_block(mock, 0, 0, 0, 8), tl_block(mock, 0, 1, 8, 8))
    page, bad = tl_page(browser, d)
    page.wait_for_selector(".tl-mk")
    page.wait_for_selector(".tl-cue")
    ppb = float(page.locator("#tlpane").get_attribute("data-ppb"))
    # a marker and a cue are dragged in time (one command each, snapped)
    n0 = len(mock.log)
    m = box_of(page, ".tl-mk")
    mouse_drag(page, m["l"] + 4, m["cy"], m["l"] + 4 + 3 * ppb, m["cy"])
    mv = tl_wait_cmd(mock, "tl_move", n0, id="m1")
    assert mv["beat"] == 11.0 and mv["snap"] == 1.0, mv
    assert not sent(mock, "tl_jump", n0), "a drag is not a click"
    n1 = len(mock.log)
    c = box_of(page, ".tl-cue")
    mouse_drag(page, c["cx"], c["cy"], c["cx"] + 2 * ppb, c["cy"])
    assert tl_wait_cmd(mock, "tl_move", n1, id="c2")["beat"] == 6.0
    # a section: double-click opens its menu, HOLD and a new name are sent with tl_set
    n2 = len(mock.log)
    page.wait_for_selector('.tl-sec[data-id="s3"]')
    page.locator('.tl-sec[data-id="s3"]').dblclick()
    page.locator(".popover input[aria-label='Section name']").fill("Break")
    page.get_by_role("button", name="Hold section").click()
    page.get_by_role("button", name="Save section").click()
    ss = tl_wait_cmd(mock, "tl_set", n2, id="s3")
    assert ss["name"] == "Break" and ss["hold"] is True, ss
    assert tw(lambda: mock.arr.get("s3")["hold"] is True)
    page.wait_for_selector(".tl-sec.hold")
    # the lane list offers the controls of the clip that plays on the layer
    page.locator('.tl-strip[data-l="0"] [data-act="expand"]').click()
    page.locator(".tl-lane-add").click()
    opts = page.evaluate("() => [...document.querySelectorAll('.popover select option')].map((o) => o.value)")
    assert "layer/0/opacity" in opts and "clip/0/0/0/speed" in opts and "clip/0/0/0/scale" in opts, opts
    page.keyboard.press("Escape")
    # FOLLOW: the view goes along with the playhead; switched off it stays
    n3 = len(mock.log)
    x, y = ruler_xy(page, 30.0)
    page.mouse.click(x, y)
    tl_wait_cmd(mock, "tl_seek", n3)
    page.wait_for_function("document.querySelector('.tl-pos').textContent.trim() === '8 . 3'")
    page.locator('.tl-b[data-act="play"]').click()
    page.wait_for_function("Number(document.querySelector('#tlpane').dataset.start) > 5", timeout=8000)
    page.locator('.tl-b[data-act="stop"]').click()
    assert not bad, bad
    page.close()


def test_browser_timeline_against_real_server(browser, tmp_path):
    """The same panel against the real engine and server: GET /api/timeline, the tl_* commands, the live timeline key."""
    pytest.importorskip("numpy")
    try:
        from stage import engine as se
        from stage import library as sl
        from stage import server as ss
    except Exception as ex:
        pytest.skip(f"the real server cannot be imported here: {ex}")
    root = tmp_path / "lib"
    root.mkdir()
    cid = make_clip(root, "neon-city", 4)
    cid2 = make_clip(root, "ocean-waves", 8)
    lib = sl.Library(root)
    lib.rescan()

    class Quiet:
        def features(self):
            return {k: 0.0 for k in ["level", "low", "mid", "high", "flux", "silence", "stale", "kick", "snare", "hat", "onset",
                                     "kick_n", "snare_n", "hat_n", "onset_n"] + [f"band{i}" for i in range(8)]}
    eng = se.Engine(root, tmp_path / "state", analyzer=Quiet(), library=lib)
    srv = ss.StageServer(eng, lib, PANEL, port=0, token=TOKEN)
    srv.start()
    running = threading.Event()
    running.set()

    def loop():
        while running.is_set():
            eng.frame(1 / 60)
            time.sleep(1 / 60)
    threading.Thread(target=loop, daemon=True).start()

    def arrangement():
        return json.loads(get(srv.port, "/api/timeline")[1])["arrangement"]

    def live_tl():
        return json.loads(get(srv.port, "/api/live")[1])["timeline"]
    try:
        eng.submit(dict(cmd="slot_from_library", deck=0, layer=0, column=0, clip_id=cid))
        eng.submit(dict(cmd="slot_from_library", deck=0, layer=1, column=2, clip_id=cid))
        page, bad = open_panel(browser, f"http://127.0.0.1:{srv.port}/?k={TOKEN}")
        page.locator('.viewsw [data-view="timeline"]').click()
        page.wait_for_selector("#tlpane:not([hidden]) .tl-lane[data-l='0']")
        page.wait_for_function("Number(document.querySelector('#tlpane').dataset.ppb) > 0")
        assert page.locator(".tl-empty").is_visible()
        assert "revision" in json.loads(get(srv.port, "/api/timeline")[1]) and live_tl()["playing"] is False
        # a library clip dropped on a track: a grid slot first (the real engine), then a block
        x, y = lane_xy(page, 4.0, 0)
        drag_to(page.locator(f'.lcard[data-id="{cid2}"]'), page.locator('.tl-lane[data-l="0"]'), clientX=x, clientY=y)
        assert tw(lambda: len(arrangement()["blocks"]) == 1, 10), (arrangement(), live_tl())
        blk = arrangement()["blocks"][0]
        assert blk["start"] == 4.0 and blk["length"] == 8.0 and blk["slot"] is not None and blk["clip"] is None, blk
        page.wait_for_selector(".tl-blk[data-id]", timeout=5000)
        assert "ocean-waves" in page.locator(".tl-blk[data-id]").inner_text().lower().replace(" ", "-")
        # a hold section, a marker and a cue go in through the panel's own commands
        eng.submit(dict(cmd="tl_add", kind="section", start=4, end=8, name="Drop", hold=True))
        eng.submit(dict(cmd="tl_add", kind="marker", beat=2, name="Early"))
        page.wait_for_selector(".tl-sec.hold", timeout=5000)
        page.wait_for_selector(".tl-mk", timeout=5000)
        x, y = ruler_xy(page, 4.6)
        page.mouse.click(x, y)
        assert tw(lambda: abs(live_tl()["beat"] - 5.0) < 0.2, 5), live_tl()
        page.locator('.tl-b[data-act="play"]').click()
        page.wait_for_selector(".tl-holding", state="visible", timeout=8000)
        assert page.locator(".tl-secname").inner_text() == "Drop"
        assert tw(lambda: "0" in json.loads(get(srv.port, "/api/live")[1])["transport"]["playing"], 8), "the block started its slot"
        page.locator('.tl-holding [data-act="release"]').click()
        page.wait_for_selector(".tl-holding", state="hidden", timeout=8000)
        # an edit and its undo go to the arrangement, not to the composition
        page.locator(".tl-blk[data-id]").click()
        page.keyboard.press("Delete")
        assert tw(lambda: len(arrangement()["blocks"]) == 0, 8)
        page.keyboard.press("Control+z")
        assert tw(lambda: len(arrangement()["blocks"]) == 1, 8)
        page.wait_for_selector(".tl-blk[data-id]", timeout=5000)
        errs = json.loads(get(srv.port, "/api/live")[1])["errors"]
        assert not [e for e in errs if str(e["cmd"]).startswith("tl_") or e["cmd"] == "timeline"], errs
        assert not bad, bad
        page.close()
    finally:
        running.clear()
        srv.stop()
        eng.close()
        lib.close()



# ---------------------------------------------------------------- sound presets, looks and the MIDI screen

APC = "APC mini mk2 1"


def lk_open_clip(page):
    cell_at(page, 0, 0).click()
    page.wait_for_selector(".p-clip .lk-bar")


def lk_picker_ids(page):
    return page.evaluate("() => [...document.querySelectorAll('.lk-picker .lk-preset')].map((e) => e.dataset.id)")


def test_browser_presets_picker_lists_for_the_owner_applies_shows_notice_and_undoes(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    lk_open_clip(page)
    # a clip: every starter preset that applies to a clip
    page.locator(".p-clip .lk-bar").get_by_role("button", name="Presets").click()
    page.wait_for_selector(".lk-picker .lk-preset")
    clip_ids = lk_picker_ids(page)
    assert "pulse_kick" in clip_ids and "sway_bar" in clip_ids and "ride_beat" in clip_ids and len(clip_ids) == 10, clip_ids
    row = page.locator('.lk-picker .lk-preset[data-id="pulse_kick"]')
    assert "Pulse on the kick" in row.inner_text() and "swells" in row.inner_text()      # label and one-line description
    assert "uses kick detection" in row.inner_text()
    assert "uses snare detection" in page.locator('.lk-picker .lk-preset[data-id="snare_accent"]').inner_text()
    assert "uses" not in page.locator('.lk-picker .lk-preset[data-id="sway_bar"]').inner_text()
    n0 = len(mock.log)
    row.click()
    assert wait_for(lambda: sent(mock, "preset_apply", n0)), mock.log[n0:]
    c = sent(mock, "preset_apply", n0)[0]
    assert (c["id"], c["to"], c["mode"], c["adjust"]) == ("pulse_kick", "clip/0/0/0", "add", "live"), c
    page.wait_for_selector(".lk-picker .lk-notice:has-text('Pulse on the kick')", timeout=5000)
    page.wait_for_selector(".toast:has-text('Pulse on the kick')", timeout=5000)           # and the same words as a toast
    page.wait_for_selector(".p-clip .ctl.driven", timeout=5000)
    # Replace existing switches the mode, and NEXT is carried
    page.locator(".lk-picker").get_by_label("Replace existing").check()
    page.keyboard.press("Escape")                       # closes the picker
    page.wait_for_selector(".lk-picker", state="detached")
    page.locator(".adj-mode[data-adjust=next]").click()
    page.locator(".p-clip .lk-bar").get_by_role("button", name="Presets").click()
    page.locator('.lk-picker .lk-preset[data-id="sway_bar"]').click()
    assert wait_for(lambda: len(sent(mock, "preset_apply", n0)) == 2), mock.log[n0:]
    c = sent(mock, "preset_apply", n0)[1]
    assert (c["id"], c["mode"], c["adjust"]) == ("sway_bar", "replace", "next"), c
    page.keyboard.press("Escape")
    page.locator(".adj-mode[data-adjust=live]").click()
    # a layer: only the presets that apply to a layer, and the command names the layer
    page.locator(".p-layer .lk-bar").get_by_role("button", name="Presets").click()
    page.wait_for_selector(".lk-picker .lk-preset")
    layer_ids = lk_picker_ids(page)
    assert "breathe_bass" in layer_ids and "pulse_kick" not in layer_ids and "sway_bar" not in layer_ids, layer_ids
    page.locator('.lk-picker .lk-preset[data-id="breathe_bass"]').click()
    assert wait_for(lambda: len(sent(mock, "preset_apply", n0)) == 3), mock.log[n0:]
    c = sent(mock, "preset_apply", n0)[2]
    assert (c["id"], c["to"], c["mode"]) == ("breathe_bass", "layer/0", "replace"), c       # the toggle stays where it was left
    assert wait_for(lambda: mock.comp.layers[0].bank.drivers("opacity"))
    # Undo right in the picker
    u0 = len(sent(mock, "undo"))
    page.locator(".lk-picker").get_by_role("button", name="Undo").click()
    assert wait_for(lambda: len(sent(mock, "undo")) == u0 + 1)
    assert wait_for(lambda: not mock.comp.layers[0].bank.drivers("opacity"))
    # a preset that finds nothing to drive says why in the notice
    page.locator('.lk-picker .lk-preset[data-id="tunnel_bass"]').click()
    page.wait_for_selector(".lk-picker .lk-notice:has-text('Skipped')", timeout=5000)
    time.sleep(0.3)
    assert not bad, bad
    page.close()


def test_browser_sound_sheet_presets_follow_the_control_owner(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    fx = two_fx_types(d["port"])[0]
    lk_open_clip(page)
    post(d["port"], "/api/cmd", [dict(cmd="fx_add", target="layer/0", type=fx)])
    page.wait_for_selector(".p-layer .fx")
    # a clip control: presets for the clip
    page.locator(".p-clip .btn.sound").first.click()
    page.wait_for_selector(".drv-sheet")
    page.locator(".drv-sheet").get_by_role("button", name="Presets").click()
    page.wait_for_selector(".lk-picker .lk-preset")
    assert "pulse_kick" in lk_picker_ids(page)
    n0 = len(mock.log)
    page.locator('.lk-picker .lk-preset[data-id="sway_bar"]').click()
    assert wait_for(lambda: sent(mock, "preset_apply", n0))
    assert sent(mock, "preset_apply", n0)[0]["to"] == "clip/0/0/0"
    page.keyboard.press("Escape")
    page.locator(".drv-sheet").get_by_role("button", name="Done").click()
    # an effect's control: presets for an effect, addressed to that effect
    page.locator(".p-layer .fx .btn.sound").first.click()
    page.wait_for_selector(".drv-sheet")
    page.locator(".drv-sheet").get_by_role("button", name="Presets").click()
    page.wait_for_selector(".lk-picker .lk-preset")
    ids = lk_picker_ids(page)
    assert "shimmer_highs" in ids and "pulse_kick" not in ids, ids
    page.locator('.lk-picker .lk-preset[data-id="shimmer_highs"]').click()
    assert wait_for(lambda: len(sent(mock, "preset_apply", n0)) == 2)
    assert sent(mock, "preset_apply", n0)[1]["to"] == "layer/0/fx/0"
    assert not bad, bad
    page.close()


def test_browser_looks_save_apply_rename_delete(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    dialogs = no_native_dialogs(page)
    fx = two_fx_types(d["port"])[0]
    lk_open_clip(page)
    post(d["port"], "/api/cmd", [dict(cmd="fx_add", target="clip/0/0/0", type=fx), dict(cmd="fx_add", target="layer/0", type=fx)])
    page.wait_for_selector(".p-clip .fx")
    page.wait_for_selector(".p-layer .fx")
    n0 = len(mock.log)
    # save the clip: an in-page name prompt, tags, and the preset option
    page.locator(".p-clip .lk-bar").get_by_role("button", name="Save look").click()
    page.wait_for_selector(".dlg.lk-save")
    page.get_by_label("Look name").fill("Warm pulse")
    page.get_by_label("Tags").fill("warm, kick")
    page.locator(".dlg [data-ok]").click()
    page.wait_for_selector(".dlg", state="detached")
    assert wait_for(lambda: sent(mock, "look_save", n0)), mock.log[n0:]
    c = sent(mock, "look_save", n0)[0]
    assert (c["name"], c["kind"], c["from"], c["tags"]) == ("Warm pulse", "clip", "clip/0/0/0", ["warm", "kick"]), c
    assert "as" not in c
    # the layer and one effect
    page.locator(".p-layer .lk-bar").get_by_role("button", name="Save look").click()
    page.get_by_label("Look name").fill("Layer glow")
    page.locator(".dlg [data-ok]").click()
    assert wait_for(lambda: len(sent(mock, "look_save", n0)) == 2)
    c = sent(mock, "look_save", n0)[1]
    assert (c["name"], c["kind"], c["from"]) == ("Layer glow", "layer", "layer/0"), c
    page.locator(".p-clip .fx .lk-fxsave").first.click()
    page.get_by_label("Look name").fill("Just the effect")
    page.locator(".dlg [data-ok]").click()
    assert wait_for(lambda: len(sent(mock, "look_save", n0)) == 3)
    c = sent(mock, "look_save", n0)[2]
    assert (c["name"], c["kind"], c["from"]) == ("Just the effect", "effect", "clip/0/0/0/fx/0"), c
    # a name is required, and "sound preset" sends as: preset
    page.locator(".p-clip .lk-bar").get_by_role("button", name="Save look").click()
    page.locator(".dlg [data-ok]").click()
    assert page.locator(".dlg .dlg-err").is_visible()
    page.get_by_label("Look name").fill("Drivers only")
    page.get_by_label("Save as a sound preset (drivers only)").check()
    page.locator(".dlg [data-ok]").click()
    assert wait_for(lambda: len(sent(mock, "look_save", n0)) == 4)
    assert sent(mock, "look_save", n0)[3]["as"] == "preset"
    # the Looks tab lists the saved looks (the preset is not a look)
    page.locator("#browser .tabs3").get_by_role("tab", name="Looks").click()
    page.wait_for_selector(".lk-card")
    assert wait_for(lambda: page.locator(".lk-card").count() == 3, 8)
    card = page.locator(".lk-card").filter(has_text="Warm pulse")
    assert "clip" in card.inner_text().lower() and "warm" in card.inner_text() and "kick" in card.inner_text()
    # filter by kind and by text
    page.get_by_label("Show kind").select_option("layer")
    assert wait_for(lambda: page.locator(".lk-card").count() == 1)
    assert "Layer glow" in page.locator(".lk-card").inner_text()
    page.get_by_label("Show kind").select_option("")
    page.get_by_label("Search looks").fill("warm")
    assert wait_for(lambda: page.locator(".lk-card").count() == 1)
    # tap: the plain-words lines and Apply
    page.locator(".lk-card").click()
    page.wait_for_selector(".lk-detail .lk-lines li")
    assert page.locator(".lk-detail .lk-lines li").count() >= 1
    page.get_by_label("How to apply").select_option("add")
    a0 = len(mock.log)
    page.locator(".lk-detail").get_by_role("button", name="Apply to clip").click()
    assert wait_for(lambda: sent(mock, "look_apply", a0))
    c = sent(mock, "look_apply", a0)[0]
    assert (c["to"], c["mode"], c["adjust"]) == ("clip/0/0/0", "add", "live") and c["id"], c
    look_id = c["id"]
    page.wait_for_selector(".toast:has-text('Warm pulse')", timeout=5000)
    # rename
    page.locator(".lk-detail").get_by_role("button", name="Rename").click()
    page.get_by_label("Look name").fill("Warm pulse 2")
    page.locator(".dlg [data-ok]").click()
    assert wait_for(lambda: sent(mock, "look_rename", a0))
    r = sent(mock, "look_rename", a0)[0]
    assert r["id"] == look_id and r["name"] == "Warm pulse 2", r
    page.get_by_label("Search looks").fill("")
    page.wait_for_selector(".lk-card:has-text('Warm pulse 2')", timeout=8000)
    # delete asks first, in the page
    page.locator(".lk-card").filter(has_text="Warm pulse 2").click()
    page.locator(".lk-detail").get_by_role("button", name="Delete").click()
    page.wait_for_selector(".dlg")
    page.locator(".dlg [data-cancel]").click()
    assert not sent(mock, "look_delete", a0)
    page.locator(".lk-detail").get_by_role("button", name="Delete").click()
    page.locator(".dlg [data-ok]").click()
    assert wait_for(lambda: sent(mock, "look_delete", a0))
    assert sent(mock, "look_delete", a0)[0]["id"] == look_id
    assert wait_for(lambda: page.locator(".lk-card").count() == 2, 8)
    assert not dialogs and not bad, (dialogs, bad)
    page.close()


def test_browser_a_look_dragged_onto_a_cell_or_a_layer_strip_is_applied_there(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    lk_open_clip(page)
    post(d["port"], "/api/cmd", [dict(cmd="look_save", name="Clip look", kind="clip", **{"from": "clip/0/0/0"}),
                                 dict(cmd="look_save", name="Layer look", kind="layer", **{"from": "layer/0"})])
    page.locator("#browser .tabs3").get_by_role("tab", name="Looks").click()
    assert wait_for(lambda: page.locator(".lk-card").count() == 2, 8)
    filled = page.evaluate("() => [...document.querySelectorAll('.cell:not(.empty)')].map((e) => [Number(e.dataset.l), Number(e.dataset.c)])")
    l, c = next(x for x in filled if x != [0, 0])
    n0 = len(mock.log)
    drag_to(page.locator(".lk-card").filter(has_text="Clip look"), cell_at(page, l, c))
    assert wait_for(lambda: sent(mock, "look_apply", n0)), mock.log[n0:]
    assert sent(mock, "look_apply", n0)[0]["to"] == f"clip/0/{l}/{c}"
    drag_to(page.locator(".lk-card").filter(has_text="Layer look"), page.locator('.strip[data-l="2"]'))
    assert wait_for(lambda: len(sent(mock, "look_apply", n0)) == 2)
    assert sent(mock, "look_apply", n0)[1]["to"] == "layer/2"
    # a clip look has no place on a layer strip: it says so and sends nothing
    drag_to(page.locator(".lk-card").filter(has_text="Clip look"), page.locator('.strip[data-l="2"]'))
    page.wait_for_selector(".toast:has-text('clip')", timeout=3000)
    time.sleep(0.2)
    assert len(sent(mock, "look_apply", n0)) == 2
    assert not bad, bad
    page.close()


def midi_open(page):
    page.locator(".filebar .midi-btn").click()
    page.wait_for_selector(".midi-sheet")


def test_browser_midi_sheet_ports_setup_by_touching_learn_edit_and_unbind(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.midi_backend.add_port(APC)
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector(".filebar .midi-btn.connected", timeout=8000)           # the dot: a controller is connected
    n0 = len(mock.log)
    midi_open(page)
    port = page.locator(".midi-port").first
    text = port.inner_text()
    assert "Akai APC mini mk2" in text and "Connected" in text and "not verified against the device" in text, text
    # touch to assign: two steps from fake messages
    port.get_by_role("button", name="Set up by touching").click()
    assert wait_for(lambda: sent(mock, "midi_setup", n0)), mock.log[n0:]
    assert sent(mock, "midi_setup", n0)[0]["port"] == APC
    page.wait_for_selector(".midi-want:has-text('Touch the control you want for: MASTER')", timeout=5000)
    page.wait_for_selector(".midi-idle", state="visible", timeout=5000)           # its text is filled by the next live packet: a moment after the line above
    mock.midi_backend.emit(APC, "cc", 0, 21, 64)
    page.wait_for_selector(".midi-want:has-text('CROSSFADER')", timeout=5000)
    page.wait_for_selector(".midi-assigned li:has-text('Master')", timeout=5000)
    mock.midi_backend.emit(APC, "cc", 0, 22, 64)
    page.wait_for_function("document.querySelectorAll('.midi-assigned li').length === 2", timeout=5000)
    page.locator(".midi-setup").get_by_role("button", name="Back").click()
    assert wait_for(lambda: sent(mock, "midi_setup_back", n0))
    page.wait_for_function("document.querySelectorAll('.midi-assigned li').length === 1", timeout=5000)
    page.locator(".midi-setup").get_by_role("button", name="Skip").first.click()
    assert wait_for(lambda: sent(mock, "midi_setup_skip", n0))
    mock.midi_backend.emit(APC, "cc", 0, 23, 64)
    page.locator(".midi-setup").get_by_role("button", name="Done").click()
    assert wait_for(lambda: sent(mock, "midi_setup_done", n0))
    page.wait_for_selector(".midi-setup", state="detached", timeout=5000)
    # the table: plain words for the source and the target
    page.wait_for_selector('.midi-bind:has-text("Knob CC 21, channel 1")', timeout=8000)
    row = page.locator(".midi-bind").filter(has_text="Knob CC 21, channel 1")
    assert "Master" in row.inner_text()
    assert page.locator(".midi-bind").filter(has_text="Pad note 0").count() >= 1                 # a profile default
    assert page.locator(".midi-bind").filter(has_text="any channel").count() >= 1
    # LEARN from anywhere: the context menu of a control, a pulse and a banner
    page.keyboard.press("Escape")
    page.wait_for_selector(".midi-sheet", state="detached")
    ctl = page.locator('.p-layer .ctl[data-path="layer/0/opacity"]')
    ctl.click(button="right")
    page.get_by_role("button", name="Learn MIDI").click()
    assert wait_for(lambda: sent(mock, "midi_learn", n0))
    assert sent(mock, "midi_learn", n0)[0]["target"] == "layer/0/opacity"
    page.wait_for_selector(".midi-banner:has-text('Move a knob or press a pad on your controller')", timeout=5000)
    page.wait_for_selector('.ctl[data-path="layer/0/opacity"].midi-learning', timeout=5000)
    page.locator(".midi-banner").get_by_role("button", name="Cancel").click()
    assert wait_for(lambda: len(sent(mock, "midi_learn", n0)) == 2)
    assert sent(mock, "midi_learn", n0)[1]["target"] is None
    page.wait_for_selector(".midi-banner", state="hidden", timeout=5000)
    ctl.click(button="right")
    page.get_by_role("button", name="Learn MIDI").click()
    page.wait_for_selector(".midi-banner:not([hidden])")
    mock.midi_backend.emit(APC, "cc", 1, 30, 64)
    page.wait_for_selector(".toast:has-text('Bound')", timeout=5000)                  # midi.notice confirms
    page.wait_for_selector(".midi-banner", state="hidden", timeout=5000)
    # the table shows it; the indicator lights when that source sends
    midi_open(page)
    bid = "apc mini mk2|cc|1|30"
    page.wait_for_selector(f'.midi-bind[data-id="{bid}"]', timeout=8000)
    assert "Layer 1 opacity" in page.locator(f'.midi-bind[data-id="{bid}"]').inner_text()
    mock.midi_backend.emit(APC, "cc", 1, 30, 70)
    page.wait_for_selector(f'.midi-bind[data-id="{bid}"] .midi-ind.lit', timeout=5000)
    # edit in place and remove
    e0 = len(mock.log)
    page.locator(f'.midi-bind[data-id="{bid}"]').get_by_label("Curve").select_option("fine")
    assert wait_for(lambda: sent(mock, "midi_edit", e0))
    c = sent(mock, "midi_edit", e0)[0]
    assert c["id"] == bid and c["curve"] == "fine", c
    assert wait_for(lambda: page.locator(f'.midi-bind[data-id="{bid}"]').get_by_label("Curve").input_value() == "fine", 6)
    page.locator(f'.midi-bind[data-id="{bid}"]').get_by_role("button", name="Remove").click()
    assert wait_for(lambda: sent(mock, "midi_unbind", e0))
    assert sent(mock, "midi_unbind", e0)[0]["id"] == bid
    page.wait_for_selector(f'.midi-bind[data-id="{bid}"]', state="detached", timeout=8000)
    # actions are learnable from the sheet's list, and reset / clear / settings send their commands
    page.locator(".midi-actions").get_by_role("button", name="Learn GO").click()
    assert wait_for(lambda: [c for c in sent(mock, "midi_learn", e0) if c["target"] == "go"])
    page.locator(".midi-banner").get_by_role("button", name="Cancel").click()
    page.locator(".midi-actions").get_by_role("button", name="Learn Cue column 2").click()
    assert wait_for(lambda: [c for c in sent(mock, "midi_learn", e0) if c["target"] == "cue_column:1"])
    page.locator(".midi-banner").get_by_role("button", name="Cancel").click()
    page.get_by_label("Follow MIDI clock").select_option("never")
    assert wait_for(lambda: [c for c in sent(mock, "midi_settings", e0) if c.get("follow_clock") == "never"])
    page.get_by_label("Launch unit for pads").select_option("beat")
    assert wait_for(lambda: [c for c in sent(mock, "midi_settings", e0) if c.get("launch_unit") == "beat"])
    page.locator(".midi-port").first.get_by_role("button", name="Reset to defaults").click()
    dialog_ok(page)
    page.locator(".midi-port").first.get_by_role("button", name="Clear").click()
    dialog_ok(page)
    assert wait_for(lambda: sent(mock, "midi_reset", e0) and sent(mock, "midi_clear", e0))
    assert sent(mock, "midi_reset", e0)[0]["port"] == APC and sent(mock, "midi_clear", e0)[0]["port"] == APC
    # the generic default as a readable card
    assert "knobs 1 to 8 are layer opacities" in page.locator(".midi-generic").inner_text()
    time.sleep(0.2)
    assert not bad, bad
    page.close()


def test_browser_midi_screen_keeps_the_show_keys_and_escape_goes_back(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    n0 = len(mock.log)
    midi_open(page)
    page.keyboard.press("t")
    page.keyboard.press("Space")
    page.keyboard.press("3")
    time.sleep(0.4)
    got = [c.get("cmd") for c in mock.log[n0:]]                                       # a page, not a sheet: the show goes on, only what is out of sight is left alone
    assert "tap" in got and "go" in got and "cue_column" not in got, got
    h = page.evaluate("() => { const r = document.querySelector('.midi-sheet').getBoundingClientRect(); return [r.top, r.bottom, window.innerHeight]; }")
    assert h[0] <= 120 and h[1] >= h[2] - 50, h                                      # all the height between the bars
    page.keyboard.press("Escape")
    page.wait_for_selector(".midi-sheet", state="detached")
    assert not [c for c in mock.log[n0:] if c.get("cmd") == "cancel"], "Escape closes the sheet and nothing else"
    assert not bad, bad
    page.close()


def test_browser_midi_unavailable_says_what_is_missing(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.set_midi("unavailable")
    page, bad = open_panel(browser, d["url"])
    midi_open(page)
    page.wait_for_selector(".midi-missing:not([hidden])", timeout=5000)
    t = page.locator(".midi-missing").inner_text()
    assert "pip install mido python-rtmidi" in t and "not available" in t.lower(), t
    assert page.locator(".midi-port").count() == 0
    page.keyboard.press("Escape")
    # no MIDI object at all (the server was started without it)
    mock.set_midi("none")
    midi_open(page)
    page.wait_for_selector(".midi-missing:has-text('pip install mido python-rtmidi')", timeout=5000)
    assert not bad, bad
    page.close()


def test_browser_midi_button_shows_the_last_message_and_the_adjust_warning(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.midi_backend.add_port(APC)
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector(".filebar .midi-btn.connected", timeout=8000)
    mock.midi_backend.emit(APC, "cc", 0, 77, 99)
    page.wait_for_selector(".filebar .midi-last:not([hidden])", timeout=5000)
    assert "77" in page.locator(".filebar .midi-last").inner_text()
    page.wait_for_selector(".filebar .midi-last", state="hidden", timeout=6000)          # only briefly
    # the controller's LIVE / NEXT and the panel's are separate: say so when they differ
    assert page.locator("#adjust .midi-adj-warn").count() == 0 or not page.locator("#adjust .midi-adj-warn").is_visible()
    mock.midi.adjust = "next"
    page.wait_for_selector("#adjust .midi-adj-warn:has-text('Controller edits go to NEXT')", timeout=5000)
    page.locator(".adj-mode[data-adjust=next]").click()
    page.wait_for_selector("#adjust .midi-adj-warn", state="hidden", timeout=5000)
    mock.midi.adjust = "live"
    page.wait_for_selector("#adjust .midi-adj-warn:has-text('Controller edits go to LIVE')", timeout=5000)
    midi_open(page)
    assert "LIVE" in page.locator(".midi-adj").inner_text()
    assert not bad, bad
    page.close()


@pytest.mark.parametrize("size", [(1440, 900), (1280, 720)])
def test_browser_looks_tab_and_midi_button_keep_the_one_screen_layout(browser, fresh, size):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.wait_for_timeout(300)
    assert page.locator("#browser .tabs3").get_by_role("tab").count() == 5
    for tab in ("Looks", "Library"):
        page.locator("#browser .tabs3").get_by_role("tab", name=tab).click()
        page.wait_for_timeout(150)
        r = page.evaluate("""() => {
            const box = (s) => { const e = document.querySelector(s).getBoundingClientRect(); return [e.left, e.top, e.right, e.bottom]; };
            return {scrollH: document.documentElement.scrollHeight, scrollW: document.documentElement.scrollWidth, h: window.innerHeight, w: window.innerWidth,
                    mid: box('#midbar'), midi: box('.filebar .midi-btn'),
                    boxes: Object.fromEntries(['#monitors', '#grid', '#midbar', '#layerpanel', '#clippanel', '#browser', '#hint'].map((s) => [s, box(s)]))};
        }""")
        assert r["scrollH"] <= r["h"] + 1 and r["scrollW"] <= r["w"] + 1, r
        assert r["midi"][2] <= r["w"] + 1 and r["midi"][3] <= r["h"], r["midi"]
        # the MIDI button adds no row to the middle bar: hiding it leaves the bar as tall as it was
        r2 = page.evaluate("""() => { const mb = document.querySelector('#midbar'), b = document.querySelector('.midi-btn');
            const a = mb.getBoundingClientRect().height; b.style.display = 'none'; const z = mb.getBoundingClientRect().height; b.style.display = ''; return [a, z]; }""")
        assert abs(r2[0] - r2[1]) < 1, r2
        for name, (left, top, right, bottom) in r["boxes"].items():
            assert left >= -1 and top >= -1 and right <= r["w"] + 1 and bottom <= r["h"] + 1, (name, r["boxes"][name])
    assert not bad, bad
    page.close()


def test_panel_looks_and_midi_files_follow_the_rules():
    for name in ("looks.js", "midi_view.js", "midi_text.js", "sheet_hooks.js", "looks.css", "midi.css"):
        assert (PANEL / name).is_file(), name
    html = (PANEL / "index.html").read_text("utf-8")
    assert "/static/looks.css" in html and "/static/midi.css" in html


# ---------------------------------------------------------------- panel pass 2026-12-06: REC VIDEO, dials, badges, GO NOW, keys, layout

def toast_text(page):
    return page.locator("#toasts").inner_text()


def test_browser_quick_start_cannot_block_a_click_once_dismissed_or_after_the_person_started(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"], seen=False)                # a first run: it opens by itself
    page.wait_for_selector(".qs")
    page.get_by_role("button", name="Close").click()
    assert page.locator(".qs-overlay").count() == 0, "nothing of it stays in the page"
    covered = page.evaluate("""() => { const r = document.querySelector('.colhead').getBoundingClientRect();
        const e = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2); return !e || !e.closest('.colhead') || !!e.closest('.qs-overlay'); }""")
    assert not covered
    n0 = len(mock.log)
    page.locator(".colhead").first.click()
    assert wait_for(lambda: sent(mock, "cue_column", n0))
    page.close()
    # a person who has already tapped something is not covered by it a moment later
    tapped = """new MutationObserver((m, o) => { if (document.querySelector('.colhead')) { o.disconnect();
        document.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true })); } }).observe(document, { childList: true, subtree: true });"""
    page, bad = open_panel(browser, d["url"], init=tapped, seen=False)
    page.wait_for_timeout(1000)
    assert page.locator(".qs").count() == 0
    page.get_by_role("button", name="Quick start").click()               # still there on request
    page.wait_for_selector(".qs")
    page.close()


def test_browser_rec_video_button_states_toast_settings_and_recordings(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.rec_start_s, mock.rec_save_s = 1.2, 1.2
    page, bad = open_panel(browser, d["url"])
    b = page.locator("button.recvid")
    assert b.inner_text().strip() == "REC VIDEO"
    # it can never be taken for the timeline's REC MOVES: another word and another shape
    page.locator('.viewsw [data-view="timeline"]').click()
    assert page.locator('.tl-b[data-act="rec"]').inner_text().strip() == "REC MOVES"
    radius = page.evaluate("""() => [document.querySelector('button.recvid'), document.querySelector('.tl-b[data-act="rec"]')]
        .map((e) => getComputedStyle(e).borderTopLeftRadius)""")
    assert radius[0] != radius[1], radius
    page.locator('.viewsw [data-view="grid"]').click()
    n0 = len(mock.log)
    b.click()
    assert wait_for(lambda: sent(mock, "rec", n0)) and sent(mock, "rec", n0)[0]["op"] == "toggle"
    page.wait_for_function("document.querySelector('button.recvid').textContent.includes('STARTING')", timeout=3000)
    page.wait_for_function("/^REC \\d+:\\d\\d \\u00b7 \\d+ MB/.test(document.querySelector('button.recvid').textContent.trim())", timeout=8000)
    page.wait_for_function("document.querySelector('#toasts').innerText.includes('recording stage_')", timeout=4000)    # the engine's notice
    mock.rec["dropped"] = 4
    page.wait_for_function("document.querySelector('button.recvid').textContent.includes('4 drops')", timeout=4000)
    b.click()
    page.wait_for_function("document.querySelector('button.recvid').textContent.includes('SAVING')", timeout=3000)
    assert b.is_disabled()
    page.wait_for_function("document.querySelector('button.recvid').textContent.trim() === 'REC VIDEO'", timeout=6000)
    page.wait_for_function("document.querySelector('#toasts').innerText.includes('saved stage_')", timeout=4000)
    # an error stays until it is dismissed
    mock.rec_notice("the encoder stopped", "error")
    page.wait_for_selector(".toast.sticky", timeout=4000)
    assert "the encoder stopped" in page.locator(".toast.sticky").inner_text()
    page.locator(".toast.sticky").get_by_role("button", name="Dismiss").click()
    page.wait_for_selector(".toast.sticky", state="detached")
    # settings: each choice goes out as rec set, and the buttons show what the engine reports
    page.locator("button.recvid-more").click()
    n1 = len(mock.log)
    pop = page.locator(".recmenu")
    pop.locator('.recopt[data-key="fps"][data-v="60"]').click()
    pop.locator('.recopt[data-key="res"][data-v="1080p"]').click()
    pop.locator('.recopt[data-key="quality"][data-v="high"]').click()
    pop.locator('.recopt[data-key="audio"][data-v="off"]').click()
    assert wait_for(lambda: len([c for c in sent(mock, "rec", n1) if c["op"] == "set"]) == 4), mock.log[n1:]
    sets = {k: v for c in sent(mock, "rec", n1) if c["op"] == "set" for k, v in c.items() if k not in ("cmd", "op", "g")}
    assert sets == dict(fps=60, res="1080p", quality="high", audio="off"), sets
    page.wait_for_selector('.recopt[data-key="fps"][data-v="60"][aria-pressed="true"]', timeout=4000)
    # the list of recordings: name, length, size; and the folder button
    assert pop.locator(".recrow").count() == 1
    row = pop.locator(".recrow").first.inner_text()
    assert "stage_" in row and ":" in row and "MB" in row, row
    pop.get_by_role("button", name="Open folder").click()
    assert wait_for(lambda: [c for c in sent(mock, "rec", n1) if c["op"] == "open_folder"])
    assert not bad, bad
    page.close()


def test_browser_rec_video_settings_are_off_when_the_engine_has_no_recorder(browser, fresh):
    d = fresh()
    d["mock"].rec["settings"] = None                  # an engine started without a recorder: `settings` is null
    page, bad = open_panel(browser, d["url"])
    page.locator("button.recvid-more").click()
    assert page.locator(".recnote").is_visible()
    assert page.locator(".recopt").first.is_disabled()
    assert not bad, bad
    page.close()


def test_browser_macro_dials_names_tooltips_and_values(browser, fresh):
    d = fresh()
    mock, port = d["mock"], d["port"]
    page, bad = open_panel(browser, d["url"])
    assert page.locator(".macrobar").is_hidden()                        # a window under 1000 px tall starts with it closed (the grid and timeline need the height)
    page.get_by_role("button", name="Dials").click()
    page.wait_for_selector(".macrobar", state="visible")
    sliders = page.locator(".macrobar input[type=range]")
    assert sliders.count() == 8
    n0 = len(mock.log)
    sliders.nth(1).fill("0.6")
    assert wait_for(lambda: [c for c in sent(mock, "set", n0) if c.get("path") == "comp/macro1" and abs(c["value"] - 0.6) < 0.01])
    # a name you type is kept in this browser
    nm = page.locator(".mname").nth(1)
    assert nm.input_value() == "Dial 2"
    nm.fill("Zoom")
    nm.press("Enter")
    page.reload()
    page.wait_for_selector(".macrobar .mname")
    assert page.locator(".mname").nth(1).input_value() == "Zoom"
    # the tooltip lists what follows the dial
    assert "Nothing follows" in page.locator('.mdial[data-i="1"]').get_attribute("title")
    post(port, "/api/cmd", [dict(cmd="driver_add", path="layer/0/opacity", spec=dict(kind="macro", index=1)),
                            dict(cmd="driver_add", path="comp/master", spec=dict(kind="macro", index=1))])
    page.wait_for_function("document.querySelector('.mdial[data-i=\"1\"]').title.includes('Layer 1 opacity')", timeout=6000)
    tip = page.locator('.mdial[data-i="1"]').get_attribute("title")
    assert tip.startswith("Zoom (dial 2)") and "master" in tip, tip
    assert page.locator('.mdial[data-i="1"].used').count() == 1 and page.locator('.mdial[data-i="0"].used').count() == 0
    # Dials hides and shows the strip, and it is remembered
    page.get_by_role("button", name="Dials").click()
    assert page.locator(".macrobar").is_hidden()
    page.reload()
    page.wait_for_selector(".grid .colhead")
    assert page.locator(".macrobar").is_hidden()
    page.get_by_role("button", name="Dials").click()
    page.reload()
    page.wait_for_selector(".grid .colhead")
    assert page.locator(".macrobar").is_visible(), "the choice is remembered"
    assert not bad, bad
    page.close()


def test_browser_macro_dials_start_closed_in_a_short_window_and_open_within_the_screen(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"], size=(1280, 720))
    assert page.locator(".macrobar").is_hidden()
    page.get_by_role("button", name="Dials").click()
    page.wait_for_selector(".macrobar", state="visible")
    r = page.evaluate("""() => { const b = (s) => document.querySelector(s).getBoundingClientRect();
        return { scrollH: document.documentElement.scrollHeight, h: window.innerHeight, macros: b('#macros').bottom, bottom: b('#clippanel').top, hint: b('#hint').bottom,
                 mh: b('#macros').height, grid: b('#grid').height }; }""")
    assert r["scrollH"] <= r["h"] + 1 and r["macros"] <= r["bottom"] + 1 and r["hint"] <= r["h"] + 1, r
    assert r["mh"] <= 48 and r["grid"] > 200, r                          # slim, and the grid keeps room (it scrolls inside itself)
    assert not bad, bad
    page.close()


def test_browser_status_badges_follow_the_live_packet(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector(".fpsread", state="visible", timeout=4000)
    assert page.locator(".flashbadge").is_hidden() and "late" not in page.locator(".fpsread").get_attribute("class")
    assert "60 fps" in page.locator(".fpsread").inner_text()
    mock.health["flash_limit"] = dict(engaged=True, engaged_s=1.0)
    page.wait_for_selector(".monbox.out .flashbadge", state="visible", timeout=4000)
    assert "flashes" in page.locator(".flashbadge").get_attribute("title")
    mock.health.update(fps=38.0, frame_ms_p95=31.0)
    page.wait_for_selector(".fpsread.late", timeout=4000)
    assert "38 fps" in page.locator(".fpsread").inner_text() and "late" in page.locator(".fpsread").get_attribute("title")
    mock.health.update(fps=60.0, frame_ms_p95=8.0)
    page.wait_for_selector(".fpsread:not(.late)", timeout=4000)
    # a clip that cannot be shown gets a mark with the reason on every cell that holds it
    cid = slot_of(mock, 0, 0).clip_id
    mock.clip_issues = [dict(clip_id=cid, name="kene slow", reason="file missing")]
    page.wait_for_selector(f'.cell[data-clip="{cid}"] .cwarn', timeout=4000)
    assert page.locator(f'.cell[data-clip="{cid}"] .cwarn').count() == len([1 for k, s in mock.comp.decks[0].slots.items() if s.clip_id == cid])
    assert "file missing" in page.locator(f'.cell[data-clip="{cid}"] .cwarn').first.get_attribute("title")
    mock.clip_issues = []
    page.wait_for_selector(".cwarn", state="detached", timeout=4000)
    # an engine without these keys: nothing is shown and nothing fails
    mock.with_safety = False
    page.wait_for_selector(".fpsread", state="hidden", timeout=4000)
    assert page.locator(".flashbadge").is_hidden()
    assert not bad, bad
    page.close()


def test_browser_go_now_shift_space_button_and_hold(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    sel = page.locator(".midbar select").first
    assert sel.input_value() == "bar"
    page.locator(".colhead").first.click()
    n0 = len(mock.log)
    page.keyboard.press("Shift+Space")
    page.get_by_role("button", name="Go now").click()
    box = page.locator("button.go").bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.wait_for_timeout(850)                                        # a long press
    page.mouse.up()
    assert wait_for(lambda: len(sent(mock, "go", n0)) >= 3)
    page.wait_for_timeout(300)
    assert [c["unit"] for c in sent(mock, "go", n0)] == ["now", "now", "now"], sent(mock, "go", n0)
    page.wait_for_timeout(700)                                        # the click that ends a long press is ignored, and so is one right after it
    n1 = len(mock.log)
    page.locator("button.go").click()
    assert wait_for(lambda: sent(mock, "go", n1)) and "unit" not in sent(mock, "go", n1)[0]
    assert sel.input_value() == "bar", "GO NOW leaves the Launch on setting alone"
    page.keyboard.press("Space")
    assert wait_for(lambda: len(sent(mock, "go", n1)) == 2) and "unit" not in sent(mock, "go", n1)[1]
    page.close()


def test_browser_ctrl_s_saves_under_the_open_name_and_backspace_wipes_nothing(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.keyboard.press("Control+s")                                  # an untitled show asks for a name
    page.wait_for_selector(".dlg")
    page.locator(".dlg input").fill("Friday")
    page.locator(".dlg [data-ok]").click()
    assert wait_for(lambda: mock.show == "friday")
    page.wait_for_selector(".dlg", state="detached")
    page.wait_for_timeout(300)
    n0 = len(mock.log)
    page.keyboard.press("Control+s")                                  # a named one is saved at once, and the person is told
    assert wait_for(lambda: sent(mock, "show_save", n0)) and sent(mock, "show_save", n0)[0]["name"] == "friday"
    assert page.locator(".dlg").count() == 0
    page.wait_for_function("document.querySelector('#toasts').innerText.includes('Saved the show')", timeout=6000)
    # Backspace never clears a clip; Delete does
    cell_at(page, 0, 0).click()
    n1 = len(mock.log)
    page.keyboard.press("Backspace")
    page.wait_for_timeout(300)
    assert not sent(mock, "slot_clear", n1) and slot_of(mock, 0, 0) is not None
    page.keyboard.press("Delete")
    assert wait_for(lambda: sent(mock, "slot_clear", n1))
    page.close()


def test_browser_blackout_uses_the_engine_command_and_restore_is_not_a_white_glare(browser, fresh):
    d = fresh()
    mock, port = d["mock"], d["port"]
    post(port, "/api/cmd", [dict(cmd="set", path="comp/master", value=0.7)])
    page, bad = open_panel(browser, d["url"])
    page.wait_for_function("Math.abs(Number(document.querySelector('[data-ui=\"midbar.master\"] input[type=range]').value) - 0.7) < 0.01")
    btn = black_button(page)
    n0 = len(mock.log)
    btn.click()
    assert wait_for(lambda: sent(mock, "blackout", n0)) and sent(mock, "blackout", n0)[0]["op"] == "on"      # what the button shows, never a toggle
    assert not [c for c in sent(mock, "set", n0) if c.get("path") == "comp/master"], "the engine does the darkening, the panel sends no set"
    page.wait_for_function("document.querySelector('button.black').textContent === 'RESTORE'", timeout=3000)
    assert master_base(mock) == 0
    rgb = page.evaluate("getComputedStyle(document.querySelector('button.black')).backgroundColor")
    nums = [int(x) for x in re.findall(r"\d+", rgb)[:3]]
    assert nums[0] < 120 and nums[0] > nums[1] and max(nums) < 200, rgb       # dark red, nothing like white
    btn.click()
    assert wait_for(lambda: abs(master_base(mock) - 0.7) < 1e-6)
    page.wait_for_function("document.querySelector('button.black').textContent === 'BLACKOUT'", timeout=3000)
    page.keyboard.press("Shift+B")                                    # the key, as a capital only
    page.wait_for_function("document.querySelector('button.black').textContent === 'RESTORE'", timeout=3000)
    page.keyboard.press("b")
    page.wait_for_timeout(300)
    assert master_base(mock) == 0, "a plain b does nothing"
    page.keyboard.press("Shift+B")
    assert wait_for(lambda: abs(master_base(mock) - 0.7) < 1e-6)
    assert not bad, bad
    page.close()


@pytest.mark.parametrize("phone", [False, True])
def test_browser_blackout_with_the_master_at_0_reads_restore_and_a_second_press_ends_it(browser, fresh, phone):
    d = fresh()
    mock, port = d["mock"], d["port"]
    post(port, "/api/cmd", [dict(cmd="set", path="comp/master", value=0.0)])
    if phone:                                                          # its own page: no clip grid for open_panel to wait for
        page, bad = browser.new_page(viewport={"width": 390, "height": 844}), []
        page.on("pageerror", lambda e: bad.append(str(e)))
        page.goto(d["url"] + ("&" if "?" in d["url"] else "?") + "phone=1")
    else:
        page, bad = open_panel(browser, d["url"])
    css = ".phone-blackout" if phone else "button.black"
    says = lambda text: page.wait_for_function("([c, t]) => document.querySelector(c)?.textContent === t", arg=[css, text], timeout=6000)
    says("BLACKOUT")
    for text in ("RESTORE", "BLACKOUT") * 2:
        page.locator(css).click()
        says(text)
        assert master_base(mock) == 0
    assert not bad, bad
    page.close()


def test_browser_says_beside_every_aid_that_a_blackout_hides_it(browser, fresh):
    d = fresh()
    mock, port = d["mock"], d["port"]
    page, bad = open_panel(browser, d["url"])
    page.evaluate("document.querySelector('[data-view=mapping], button[title*=apping]')?.click()")
    page.wait_for_selector('[data-aid="grid"]', state="attached")
    seen = lambda: page.evaluate("[...document.querySelectorAll('.dark-note')].map((e) => [e.closest('section')?.getAttribute('aria-label'), !e.hidden])")
    assert {"Calibration aids", "Curve tools"} <= {n for n, _ in seen()} and not any(on for _, on in seen())
    post(port, "/api/cmd", [dict(cmd="blackout", op="on")])
    assert wait_for(lambda: all(on for _, on in seen()))
    page.evaluate("document.querySelector('[data-aid=grid]').click()")             # the switch works in the dark: it appears afterwards
    assert wait_for(lambda: mock.mapping.aids["grid"] is True)
    post(port, "/api/cmd", [dict(cmd="blackout", op="off")])
    assert wait_for(lambda: not any(on for _, on in seen())) and mock.mapping.aids["grid"] is True
    phone = browser.new_page(viewport={"width": 390, "height": 844})
    phone.goto(d["url"] + ("&" if "?" in d["url"] else "?") + "phone=1")
    phone.wait_for_selector(".phone-blackout")
    note = "!document.querySelector('[data-ui=\"phone.qr_overlay\"]').parentElement.nextElementSibling.hidden"
    assert phone.evaluate(note) is False
    post(port, "/api/cmd", [dict(cmd="blackout", op="on")])
    assert wait_for(lambda: phone.evaluate(note) is True)
    assert not bad, bad
    page.close()
    phone.close()


def test_browser_a_single_tap_cues_at_once(browser, fresh):
    d = fresh()
    mock = d["mock"]
    clock = """window.__t = {}; document.addEventListener('pointerdown', () => { if (!window.__t.down) window.__t.down = performance.now(); }, true);
        const f = window.fetch; window.fetch = function (u, o) { if (o && typeof o.body === 'string' && o.body.includes('cue_cell') && !window.__t.cue) window.__t.cue = performance.now();
        return f.apply(this, arguments); };"""
    page, bad = open_panel(browser, d["url"], init=clock)
    n0 = len(mock.log)
    cell_at(page, 0, 1).click()
    assert wait_for(lambda: sent(mock, "cue_cell", n0))
    t = page.evaluate("window.__t")
    assert t["cue"] - t["down"] < 250, t                              # the old wait was 350 ms
    page.wait_for_timeout(500)
    assert not sent(mock, "launch_cell", n0)
    page.close()


def test_browser_cell_states_cued_selected_pending_and_dimmed_rows(browser, fresh):
    d = fresh()
    mock, port = d["mock"], d["port"]
    page, bad = open_panel(browser, d["url"])
    cell = cell_at(page, 0, 1)
    cell.click()                                                      # cued and selected at once
    page.wait_for_selector('.cell.cued.selected[data-l="0"][data-c="1"]', timeout=4000)
    shadow = cell.evaluate("(e) => getComputedStyle(e).boxShadow")
    assert "140, 196, 255" in shadow, shadow                          # the blue of a cue stays visible inside the white border
    post(port, "/api/cmd", [dict(cmd="go", unit="phrase")])           # a launch that is counting down
    page.wait_for_selector('.cell.pending[data-l="0"][data-c="1"]', timeout=4000)
    assert "cued" not in (cell.get_attribute("class") or "").split()
    assert page.locator('.cell.pending .pbadge').first.inner_text().endswith("b")
    post(port, "/api/cmd", [dict(cmd="cancel"), dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now")])
    page.wait_for_selector('.cell.playing[data-l="0"][data-c="0"]', timeout=4000)
    assert float(cell_at(page, 0, 0).evaluate("(e) => getComputedStyle(e).opacity")) == 1.0
    post(port, "/api/cmd", [dict(cmd="layer_set", layer=0, bypass=True)])
    page.wait_for_selector('.strip[data-l="0"].row-muted', timeout=4000)
    assert "BYPASSED" in page.locator('.strip[data-l="0"] .snow').inner_text()
    assert float(cell_at(page, 0, 0).evaluate("(e) => getComputedStyle(e).opacity")) < 0.9
    post(port, "/api/cmd", [dict(cmd="layer_set", layer=0, bypass=False)])
    page.wait_for_selector('.strip[data-l="0"].row-muted', state="detached", timeout=4000)
    assert not bad, bad
    page.close()


def test_browser_sound_driver_on_a_control_at_its_top_pulls_down_and_says_so(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator(".p-layer .btn.sound").first.click()                 # the layer's opacity: the slider is at 1.0
    page.get_by_role("button", name="Hit").click()
    assert wait_for(lambda: sent(mock, "driver_add"))
    spec = sent(mock, "driver_add")[-1]["spec"]
    assert spec["mode"] == "add" and spec["amount"] < 0, spec
    page.wait_for_selector(".drv-note", state="visible")
    assert "top" in page.locator(".drv-note").inner_text()
    page.get_by_role("button", name="Done").click()
    # a control at the bottom keeps the plain default and says nothing
    page.locator(".midbar .faders .btn.sound").first.click()                  # the A / B crossfader sits at 0
    page.get_by_role("button", name="Hit").click()
    assert wait_for(lambda: len(sent(mock, "driver_add")) == 2)
    assert sent(mock, "driver_add")[-1]["spec"]["amount"] > 0
    assert page.locator(".drv-note").is_hidden()
    assert not bad, bad
    page.close()


def test_browser_library_bar_is_one_row_and_a_row_of_loops_shows_at_720(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"], size=(1280, 720))
    page.wait_for_selector(".lcard")
    r = page.evaluate("""() => { const b = (e) => e.getBoundingClientRect(); const bar = document.querySelector('.libbar'), card = document.querySelector('.lcard'), br = document.querySelector('#browser');
        const tops = [...bar.children].filter((c) => b(c).height > 0).map((c) => b(c).top);
        return { barH: b(bar).height, spread: Math.max(...tops) - Math.min(...tops), cardBottom: b(card).bottom, panelBottom: b(br).bottom }; }""")
    assert r["barH"] <= 50 and r["spread"] < 12, r
    assert r["cardBottom"] <= r["panelBottom"] - 2, r                 # a whole row of loops is in view without scrolling
    # length and sort moved into Filters
    page.get_by_role("button", name="Filters").click()
    page.locator(".libfilters select").first.select_option("4")
    page.wait_for_function("document.querySelectorAll('.lcard').length === 4", timeout=4000)
    page.locator(".libbar .filters.on").wait_for()
    assert not bad, bad
    page.close()


def test_browser_layer_transition_and_selection_fold_away_and_keep_their_state(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    folds = page.locator("#layerpanel details.fold")
    assert folds.count() == 2 and page.locator("#layerpanel details.fold[open]").count() == 0
    assert page.locator('details[data-fold="transition"] .foldsum').inner_text().strip() != ""
    assert page.locator('details[data-fold="selection"] .foldsum').inner_text().strip() != ""
    assert page.locator('#layerpanel .btn.sound').first.is_visible(), "the opacity stays in view"
    page.locator('details[data-fold="transition"] summary').click()
    page.wait_for_selector(".p-layer .ctlgrid input[type=range]", state="visible")
    page.locator(".strip .sname").first.click()                       # another layer: the panel is rebuilt
    page.wait_for_selector("#layerpanel details.fold[data-fold=transition][open]")
    assert not bad, bad
    page.close()


def test_browser_layer_strip_touch_targets_are_big_and_the_fader_is_set_apart(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"], size=(1280, 720))
    r = page.evaluate("""() => { const b = (e) => e.getBoundingClientRect(); const s = document.querySelector('.strip');
        const flags = [...s.querySelectorAll('.btn.flag')].map(b), range = b(s.querySelector('input[type=range]')), side = b(s.querySelector('.flag.side'));
        return { minW: Math.min(...flags.map((f) => f.width)), minH: Math.min(...flags.map((f) => f.height)), rangeH: range.height, rangeW: range.width,
                 gap: range.left - side.right, cell: b(document.querySelector('.cell')).width, scrollW: document.querySelector('.gridscroll').scrollWidth, clientW: document.querySelector('.gridscroll').clientWidth }; }""")
    assert r["minW"] >= 34 and r["minH"] >= 34, r
    assert r["rangeH"] >= 36, r                                       # the touch area is taller than the 6 px track
    assert r["gap"] >= 6 and r["rangeW"] >= 70, r
    assert r["scrollW"] <= r["clientW"] + 1, r                         # eight columns still fit without sideways scrolling
    page.close()


def test_browser_freeze_button_band_and_blackout_releases_it(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    fz = page.locator("button.freeze")
    n0 = len(mock.log)
    fz.click()
    assert wait_for(lambda: sent(mock, "freeze", n0)) and sent(mock, "freeze", n0)[0]["op"] == "toggle"
    page.wait_for_selector(".monbox.out .frozenband", state="visible", timeout=4000)
    page.wait_for_selector("button.freeze.on")
    black_button(page).click()                                          # any blackout releases the freeze (the engine's rule)
    page.wait_for_selector(".frozenband", state="hidden", timeout=4000)
    assert mock.frozen is False
    assert not bad, bad
    page.close()


def test_browser_sound_input_picker_groups_ticks_and_errors(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator(".meters").click()
    page.wait_for_selector(".audiomenu .menu-group")
    groups = page.locator(".audiomenu .menu-group")
    assert groups.count() == 4                              # the main input's two groups, then the same two for the sidechain input
    assert "What this laptop is playing" in groups.nth(0).inner_text() and "Microphones and line inputs" in groups.nth(1).inner_text()
    assert "Sidechain" in groups.nth(2).inner_text() and "Sidechain" in groups.nth(3).inner_text()
    on = page.locator(".audiomenu .btn.on")
    assert on.count() == 2                                  # one tick for each input
    assert on.nth(0).inner_text().startswith("✓ Speakers (loopback)") and on.nth(1).inner_text() == "✓ No sidechain input"
    n0 = len(mock.log)
    groups.nth(1).get_by_role("button", name="Line in").click()
    assert wait_for(lambda: sent(mock, "audio_input", n0)) and sent(mock, "audio_input", n0)[0]["device"] == "Line in" and sent(mock, "audio_input", n0)[0]["kind"] == "input"
    assert wait_for(lambda: mock.audio_input["name"] == "Line in")
    assert not sent(mock, "sidechain_input", n0) and mock.sidechain_input["kind"] == "none"
    # the sidechain input is chosen from the same menu, with its own command and its own tick
    page.locator(".meters").click()
    page.wait_for_selector(".audiomenu .menu-group")
    n1 = len(mock.log)
    page.locator(".audiomenu .menu-group").nth(3).get_by_role("button", name="Line in").click()
    assert wait_for(lambda: sent(mock, "sidechain_input", n1)) and sent(mock, "sidechain_input", n1)[0]["device"] == "Line in" and sent(mock, "sidechain_input", n1)[0]["kind"] == "input"
    assert wait_for(lambda: mock.sidechain_input["name"] == "Line in") and not sent(mock, "audio_input", n1)
    page.wait_for_function("document.querySelector('.meters').title.includes('Sidechain: Line in')", timeout=4000)
    page.locator(".meters").click()
    page.wait_for_selector(".audiomenu .menu-group")
    assert page.locator(".audiomenu .menu-group").nth(3).locator(".btn.on").inner_text().startswith("✓ Line in")
    page.keyboard.press("Escape")
    mock.audio_input = dict(name="Line in", kind="input", ok=False, error="device unplugged")
    page.wait_for_selector(".meters.inbad", timeout=4000)
    page.locator(".meters").click()
    page.wait_for_selector(".audiomenu .ast-err")
    assert "device unplugged" in page.locator(".audiomenu .ast-err").inner_text()
    assert not bad, bad
    page.close()


def test_browser_fallback_clip_menu_and_mark(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector(".lcard")
    card = page.locator(".lcard").first
    cid = card.get_attribute("data-id")
    card.locator(".lmenu").click()
    n0 = len(mock.log)
    page.get_by_role("button", name="Use as fallback when a clip fails").click()
    assert wait_for(lambda: [c for c in sent(mock, "settings", n0) if c.get("fallback_clip") == cid])
    page.wait_for_selector(f'.lcard[data-id="{cid}"] .fbmark', timeout=4000)
    assert page.locator(".fbmark").count() == 1
    card.locator(".lmenu").click()
    page.get_by_role("button", name="Stop using as fallback").click()
    page.wait_for_selector(".fbmark", state="detached", timeout=4000)
    assert not bad, bad
    page.close()


def test_browser_health_readout_colours_and_memory_bar(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector(".fpsread", state="visible", timeout=4000)
    assert page.locator(".membar").is_visible()
    mock.health.update(fps=55.0, frame_ms_p95=18.0)
    page.wait_for_selector(".fpsread.late:not(.bad)", timeout=4000)
    mock.health.update(fps=40.0, frame_ms_p95=27.0)
    page.wait_for_selector(".fpsread.late.bad", timeout=4000)
    mock.health["cache"] = dict(clips=10, loading=0, failed=0, vram_mb=1900.0, budget_mb=2048.0)
    page.wait_for_selector(".membar.late", timeout=4000)
    assert "1900 of 2048 MB" in page.locator(".membar").get_attribute("title")
    page.close()


def test_browser_shortcut_list_names_the_output_window_keys_and_the_new_ones(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    page.get_by_role("button", name="Quick start").click()
    page.get_by_role("button", name="Keyboard shortcuts").click()
    text = page.locator(".qs").inner_text()
    for word in ("Keys in the output window (work even if this page is closed)", "freeze", "Ctrl+S", "Shift+Space", "Shift+B"):
        assert word in text, (word, text)
    page.close()


def test_browser_middle_bar_stays_two_rows_at_1280(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"], size=(1280, 720))
    r = page.evaluate("""() => { const m = document.querySelector('#midbar'); const tops = new Set([...m.children].filter((c) => c.getBoundingClientRect().height > 0).map((c) => Math.round(c.getBoundingClientRect().top / 20)));
        return { h: m.getBoundingClientRect().height, rows: tops.size, over: m.scrollWidth - m.clientWidth }; }""")
    assert r["h"] <= 112 and r["over"] <= 1, r
    page.close()


def test_browser_midi_learn_from_the_buttons_right_click_and_the_sound_sheet(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.midi_backend.add_port(APC)
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector(".filebar .midi-btn.connected", timeout=8000)
    n0 = len(mock.log)
    # GO is learnable by right-click, and the right-click does not launch anything
    page.locator("button.go").click(button="right")
    page.get_by_role("button", name="Learn MIDI").click()
    assert wait_for(lambda: [c for c in sent(mock, "midi_learn", n0) if c["target"] == "go"]), mock.log[n0:]
    page.wait_for_selector('button.go.midi-learning', timeout=5000)
    mock.midi_backend.emit(APC, "note_on", 0, 40, 100)
    page.wait_for_selector(".toast:has-text('Bound')", timeout=5000)
    assert not sent(mock, "go", n0)
    # the Sound sheet shows the control's path and a MIDI button next to it
    cell_at(page, 0, 0).click()
    page.wait_for_selector(".p-clip .ctl")
    page.locator(".p-clip .btn.sound").first.click()
    page.wait_for_selector(".drv-sheet")
    assert page.locator(".midi-path").inner_text().startswith("clip/0/0/0/")
    path = page.locator(".midi-path").inner_text()
    page.locator(".drv-overlay").get_by_role("button", name="Learn MIDI for this control").click()
    assert wait_for(lambda: [c for c in sent(mock, "midi_learn", n0) if c["target"] == path])
    assert not bad, bad
    page.close()



# ---------------------------------------------------------------- launch unit: the panel's selector, the engine's setting, MIDI "follow the panel"

def test_browser_launch_on_selector_is_the_engine_setting_and_midi_can_follow_it(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.launch_unit = "phrase"
    page, bad = open_panel(browser, d["url"])
    sel = page.locator('[data-ui="midbar.launch_on"] select')
    assert wait_for(lambda: sel.input_value() == "phrase"), "the selector starts from live.settings.launch_unit"
    n0 = len(mock.log)
    sel.select_option("beat")
    assert wait_for(lambda: [c for c in sent(mock, "settings", n0) if c.get("launch_unit") == "beat"]), mock.log[n0:]
    assert wait_for(lambda: mock.launch_unit == "beat")
    page.wait_for_timeout(600)
    assert sel.input_value() == "beat", "the old packet that is still on its way does not flip the selector back"
    mock.submit(dict(cmd="settings", launch_unit="4bars"))                  # another panel, or a script
    assert wait_for(lambda: sel.input_value() == "4bars"), sel.input_value()
    # GO NOW names its unit; plain GO is left to the setting, so a clip's or a column's own launch step applies
    n1 = len(mock.log)
    page.keyboard.press("Shift+Space")
    assert wait_for(lambda: sent(mock, "go", n1))
    # the MIDI sheet can follow the panel
    midi_open(page)
    pad = page.get_by_label("Launch unit for pads")
    assert "Follow the panel" in pad.locator("option").all_inner_texts()
    n2 = len(mock.log)
    pad.select_option("panel")
    assert wait_for(lambda: [c for c in sent(mock, "midi_settings", n2) if c.get("launch_unit") == "panel"]), mock.log[n2:]
    assert wait_for(lambda: pad.input_value() == "panel")
    assert not [e for e in mock.errors if e["cmd"] in ("settings", "midi_settings")], list(mock.errors)
    assert not bad, bad
    page.close()


# ---------------------------------------------------------------- Sources tab: live inputs in the grid

def sources_open(page):
    page.locator("#browser .tabs3").get_by_role("tab", name="Sources").click()
    page.wait_for_selector("#browser .srow")


def test_browser_sources_tab_lists_senders_looks_for_cameras_only_when_asked_and_fills_cells(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    urls = []
    page.on("request", lambda r: urls.append(r.url) if "/api/sources" in r.url else None)
    thumbs = []
    page.on("request", lambda r: thumbs.append(r.url) if "/thumb/live" in r.url else None)
    sources_open(page)
    rows = page.locator("#browser .srow")
    assert rows.count() == 3
    first = rows.filter(has_text="Generative Engine")
    txt = first.inner_text()
    assert "Spout" in txt and "1280 x 720" in txt and "Ready" in txt, txt
    cold = rows.filter(has_text="Warming Up")
    assert "the sender has not sent a picture yet" in cold.inner_text() and cold.get_attribute("draggable") is None
    assert first.get_attribute("draggable") == "true"
    assert urls and all("cameras" not in u for u in urls), urls                 # the camera light only blinks on request
    # cameras on request, with a note about the light
    assert "light" in page.locator("#browser .src-note").inner_text().lower()
    page.get_by_role("button", name="Look for cameras").click()
    page.wait_for_selector('#browser .srow:has-text("Integrated Camera")')
    assert any("cameras=1" in u for u in urls) and mock.camera_probes == 1
    assert "Camera" in rows.filter(has_text="Integrated Camera").inner_text()
    # tap a source, then a cell
    n0 = len(mock.log)
    first.click()
    assert "Tap a cell" in page.locator("#browser .src-armed").inner_text()
    cell_at(page, 3, 0).click()
    c = tl_wait_cmd(mock, "slot_from_source", n0, source_id="live:spout:Generative Engine")
    assert (c["deck"], c["layer"], c["column"]) == (0, 3, 0)
    page.wait_for_selector('.cell[data-l="3"][data-c="0"] .livetag')
    assert cell_at(page, 3, 0).locator(".livetag").inner_text() == "LIVE"
    assert cell_at(page, 3, 0).locator("img.cthumb").count() == 0, "a live cell shows the LIVE tag, not a thumbnail"
    assert slot_of(mock, 3, 0).clip_id == "live:spout:Generative Engine"
    page.wait_for_timeout(300)
    assert not thumbs, thumbs
    assert page.locator("#browser .src-armed").is_hidden()
    # drag a source onto a cell
    n1 = len(mock.log)
    drag_to(rows.filter(has_text="Resolume Arena"), cell_at(page, 3, 1))
    c = tl_wait_cmd(mock, "slot_from_source", n1, source_id="live:spout:Resolume Arena")
    assert (c["layer"], c["column"]) == (3, 1)
    # a row that is not ready does nothing when tapped
    n2 = len(mock.log)
    cold.click(force=True)
    assert page.locator("#browser .src-armed").is_hidden()
    assert not sent(mock, "slot_from_source", n2)
    assert not [e for e in mock.errors if e["cmd"] == "slot_from_source"], list(mock.errors)
    assert not bad, bad
    page.close()


def test_browser_sources_empty_state_and_a_list_that_follows_the_senders(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.sources = []
    page, bad = open_panel(browser, d["url"])
    page.locator("#browser .tabs3").get_by_role("tab", name="Sources").click()
    page.wait_for_selector("#browser .src-empty")
    assert "--spout" in page.locator("#browser .src-empty").inner_text()
    mock.sources = [dict(id="live:spout:Late Sender", name="Late Sender", kind="spout", size=[640, 360], ok=True)]
    page.wait_for_selector('#browser .srow:has-text("Late Sender")', timeout=9000)         # the list is read again while the tab is open
    assert page.locator("#browser .src-empty").is_hidden()
    assert not bad, bad
    page.close()


# ---------------------------------------------------------------- Mapping view: GRID | TIMELINE | MAPPING

def map_surfaces(mock):
    return mock.mapping.output().set.surfaces


def map_add(mock, n=1):
    for _ in range(n):
        mock.submit(dict(cmd="surf", op="add"))
    assert wait_for(lambda: len(map_surfaces(mock)) >= n, 8), list(mock.errors)


def map_open(page, key=False):
    if key:
        page.keyboard.press("m")
    else:
        page.locator('.viewsw [data-view="mapping"]').click()
    page.wait_for_selector("#mappane:not([hidden]) .map-stage")
    page.wait_for_function("Number(document.querySelector('.map-stage').dataset.scale) > 0", timeout=8000)


def map_scale(page):
    return float(page.locator(".map-stage").get_attribute("data-scale"))


def handle(page, i, m=0):
    return box_of(page, f'.mhandle[data-i="{i}"][data-m="{m}"]')


def surf_cmds(mock, op, since=0, **match):
    return [c for c in sent(mock, "surf", since) if c.get("op") == op and all(c.get(k) == v for k, v in match.items())]


def surf_wait(mock, op, since=0, **match):
    assert tw(lambda: surf_cmds(mock, op, since, **match)), (op, match, mock.log[since:], list(mock.errors))
    return surf_cmds(mock, op, since, **match)


@pytest.mark.parametrize("size", [(1440, 900), (1280, 720)])
def test_browser_mapping_is_the_third_view_of_the_switch_and_fits_one_screen(browser, fresh, size):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.wait_for_timeout(300)
    assert page.locator(".viewsw [data-view]").all_inner_texts() == ["Stage", "Timeline", "Mapping"]
    tl_check_one_screen(page, "grid")
    assert page.locator("#mappane").is_hidden() and page.locator("#clippanel").is_visible()
    assert not [u for u in mock.hits if u in ("/api/mapping",)], "nothing is asked for while the view is not open"
    map_open(page, key=True)                                           # the key M
    assert page.locator("#gridpane").is_hidden() and page.locator("#tlpane").is_hidden()
    assert page.locator('.viewsw [data-view="mapping"]').get_attribute("aria-selected") == "true"
    assert "Mapping belongs to this room, not to the show: it is saved separately" in page.locator(".map-banner").inner_text()
    page.wait_for_timeout(300)
    tl_check_one_screen(page, "mapping")
    r = page.evaluate("""() => { const b = (s) => { const r = document.querySelector(s).getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom, r.width, r.height]; };
        return {grid: b('#grid'), wrap: b('.map-wrap'), side: b('.map-side'), stage: b('.map-stage'), midbar: b('#midbar'), hint: b('#hint'),
                sw: b('.viewsw'), top: b('.map-banner')}; }""")
    g = r["grid"]
    for k in ("wrap", "side", "stage"):
        b = r[k]
        assert b[0] >= g[0] - 1 and b[1] >= g[1] - 1 and b[2] <= g[2] + 1 and b[3] <= g[3] + 1, (k, b, g)
    assert r["wrap"][4] >= 400 and r["wrap"][5] >= 250, ("the picture is large", r["wrap"])
    assert r["sw"][3] <= r["top"][1] + 2, ("the banner does not sit under the switch", r["sw"], r["top"])
    assert page.locator(".vital").is_visible() and page.locator("#hint").is_visible() and page.locator("#monitors").is_visible() and page.locator("#midbar").is_hidden()
    page.keyboard.press("m")                                           # and back
    page.wait_for_selector("#mappane", state="hidden")
    assert page.locator("#gridpane").is_visible() and page.locator("#clippanel").is_visible()
    tl_check_one_screen(page, "grid again")
    page.keyboard.press("m")
    page.wait_for_selector("#mappane:not([hidden])")
    page.keyboard.press("g")                                           # G goes back to the grid from here too
    page.wait_for_selector("#gridpane")
    assert page.locator("#mappane").is_hidden()
    page.locator('.viewsw [data-view="timeline"]').click()
    page.wait_for_selector("#tlpane:not([hidden])")
    page.locator('.viewsw [data-view="mapping"]').click()
    page.wait_for_selector("#mappane:not([hidden])")
    assert page.locator("#tlpane").is_hidden()
    # M is ignored while typing
    page.keyboard.press("m")
    page.wait_for_selector("#mappane", state="hidden")
    page.locator("input[data-ui='browser.search']").click()
    page.keyboard.type("m")
    assert page.locator("input[data-ui='browser.search']").input_value() == "m" and page.locator("#mappane").is_hidden()
    assert not bad, bad
    page.close()


def test_browser_mapping_draws_what_the_back_end_has_and_follows_it(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    page.wait_for_selector(".map-none:not([hidden])")
    assert "No surfaces" in page.locator(".map-none").inner_text()
    assert page.locator(".msurf-poly").count() == 0 and page.locator(".mhandle:visible").count() == 0
    map_add(mock, 2)                                                    # "another panel" adds two
    page.wait_for_selector('.msurf-poly[data-sid="2"]')
    assert page.locator(".msurf-poly").count() == 2 and page.locator(".msurf .msurf-name").all_inner_texts() == ["1 Surface 1", "2 Surface 2"]
    assert page.locator(".map-none").is_hidden()
    assert page.locator('.msurf.on').inner_text().startswith("2 Surface 2"), "the engine's selection is the one shown"
    assert page.locator(".mhandle:visible").count() == 4
    mock.submit(dict(cmd="surf", op="select", id=1))
    page.wait_for_selector('.msurf.on[data-id="1"]')
    # the aids come from the live packet at once; saved state in words
    mock.submit(dict(cmd="surf", op="grid", on=True))
    page.wait_for_selector('button[data-aid="grid"][aria-pressed="true"]')
    mock.submit(dict(cmd="surf", op="pattern", kind="white"))
    page.wait_for_selector('button[data-pattern="white"][aria-pressed="true"]')
    page.wait_for_selector(".map-saved:has-text('Saved')", timeout=9000)
    # while nothing changes the panel does not keep asking for the whole mapping
    page.wait_for_timeout(500)
    n = mock.hits["/api/mapping"]
    page.wait_for_timeout(1500)
    assert mock.hits["/api/mapping"] - n <= 1, ("the panel asks with ?rev= and gets 'unchanged' only when it must", n, mock.hits["/api/mapping"])
    # a closed view asks for nothing, even when the mapping changes behind it; opening it again shows the change
    page.keyboard.press("m")
    page.wait_for_selector("#mappane", state="hidden")
    page.wait_for_timeout(300)
    n = mock.hits["/api/mapping"]
    map_add(mock)
    page.wait_for_timeout(1200)
    assert mock.hits["/api/mapping"] == n
    page.keyboard.press("m")
    page.wait_for_selector('.msurf-poly[data-sid="3"]')
    assert not bad, bad
    page.close()


def test_browser_mapping_dragging_a_corner_is_one_gesture_and_one_undo_step(browser, fresh):
    d = fresh()
    mock = d["mock"]
    map_add(mock)
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    page.wait_for_selector('.mhandle[data-i="2"]:visible')
    b = handle(page, 2)
    assert b["w"] >= 28 and b["h"] >= 28, ("corner handles are at least 28 px", b)
    s0 = [list(p) for p in map_surfaces(mock)[0]["corners"]]
    u0 = len(mock.mapping.output().set._undo)
    n0 = len(mock.log)
    mouse_drag(page, b["cx"], b["cy"], b["cx"] + 60, b["cy"] + 36, steps=9)
    assert tw(lambda: len(surf_cmds(mock, "move_corner", n0)) >= 2), mock.log[n0:]
    time.sleep(0.4)
    moves = surf_cmds(mock, "move_corner", n0)
    assert len({c["g"] for c in moves}) == 1 and all(c["id"] == 1 and c["i"] == 2 and "m" not in c for c in moves), moves
    sc = map_scale(page)
    last = moves[-1]
    assert abs(last["x"] - (s0[2][0] + 60 / sc)) < 3 and abs(last["y"] - (s0[2][1] + 36 / sc)) < 3, (last, s0[2], sc)
    assert wait_for(lambda: abs(map_surfaces(mock)[0]["corners"][2][0] - last["x"]) < 0.2)
    assert len(mock.mapping.output().set._undo) == u0 + 1, "the whole drag is one undo step"
    assert not [e for e in mock.errors if e["cmd"] == "surf"], list(mock.errors)
    # the picture kept the corner where it was dropped (the handle follows the engine's copy)
    page.wait_for_function("(x) => Math.abs(document.querySelector('.mhandle[data-i=\"2\"]').getBoundingClientRect().left + 15 - x) < 3", arg=b["cx"] + 60, timeout=4000)
    # undo and redo with the buttons, and with the keys, go to the mapping and not to the show
    n1 = len(mock.log)
    page.get_by_role("button", name="Undo mapping").click()
    surf_wait(mock, "undo", n1)
    assert wait_for(lambda: abs(map_surfaces(mock)[0]["corners"][2][0] - s0[2][0]) < 0.2)
    page.keyboard.press("Control+y")
    surf_wait(mock, "redo", n1)
    page.keyboard.press("Control+z")
    assert wait_for(lambda: len(surf_cmds(mock, "undo", n1)) >= 2)
    assert not sent(mock, "undo", n1) and not sent(mock, "redo", n1), "Ctrl+Z in this view is the mapping's, not the show's"
    assert not bad, bad
    page.close()


def test_browser_mapping_keeps_its_own_copy_of_a_dragged_corner_until_the_engine_has_caught_up(browser, fresh):
    d = fresh()
    mock = d["mock"]
    map_add(mock)
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    page.wait_for_selector('.mhandle[data-i="2"]:visible')
    b = handle(page, 2)
    mock.stall_only = ("/api/mapping",)
    mock.stall = True                                              # the engine's copy of the mapping is slow to arrive
    n0 = len(mock.log)
    mouse_drag(page, b["cx"], b["cy"], b["cx"] + 70, b["cy"] + 40, steps=8)
    assert tw(lambda: surf_cmds(mock, "move_corner", n0))
    page.wait_for_timeout(2300)                                    # longer than a short hold, and the old copy is still the only one
    h2 = handle(page, 2)
    assert abs(h2["cx"] - (b["cx"] + 70)) < 3 and abs(h2["cy"] - (b["cy"] + 40)) < 3, ("the corner stays where it was dropped", b, h2)
    mock.stall = False
    page.wait_for_timeout(1500)                                    # the engine's copy arrives and agrees
    h3 = handle(page, 2)
    assert abs(h3["cx"] - h2["cx"]) < 3 and abs(h3["cy"] - h2["cy"]) < 3, (h2, h3)
    assert not bad, bad
    page.close()


def test_browser_mapping_dragging_inside_a_surface_moves_it_and_a_tap_only_selects(browser, fresh):
    d = fresh()
    mock = d["mock"]
    map_add(mock, 2)
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    page.wait_for_selector('.msurf-poly[data-sid="2"]')
    s1 = [list(p) for p in map_surfaces(mock)[0]["corners"]]
    sc = map_scale(page)
    # surface 1 lies partly under surface 2: tap a spot only it covers. A tap selects and sends no move
    n0 = len(mock.log)
    bx = page.locator('.msurf-poly[data-sid="1"]').bounding_box()
    tx, ty = bx["x"] + bx["width"] * 0.5, bx["y"] + bx["height"] * 0.07            # in surface 1 only, away from every handle
    page.mouse.click(tx, ty)
    surf_wait(mock, "select", n0, id=1)
    page.wait_for_selector('.msurf.on[data-id="1"]')
    page.wait_for_timeout(300)
    assert not surf_cmds(mock, "shift", n0)
    u0 = len(mock.mapping.output().set._undo)
    n1 = len(mock.log)
    mouse_drag(page, tx, ty, tx + 50, ty + 30, steps=8)
    assert tw(lambda: surf_cmds(mock, "shift", n1)), mock.log[n1:]
    time.sleep(0.4)
    shifts = surf_cmds(mock, "shift", n1)
    assert len({c["g"] for c in shifts}) == 1 and all(c["id"] == 1 for c in shifts)
    assert abs(sum(c["dx"] for c in shifts) - 50 / sc) < 2.5 and abs(sum(c["dy"] for c in shifts) - 30 / sc) < 2.5, (shifts, sc)
    assert wait_for(lambda: abs(map_surfaces(mock)[0]["corners"][0][0] - (s1[0][0] + 50 / sc)) < 2.5)
    assert len(mock.mapping.output().set._undo) == u0 + 1, "moving a surface is one undo step"
    assert not [e for e in mock.errors if e["cmd"] == "surf"], list(mock.errors)
    assert not bad, bad
    page.close()


def test_browser_mapping_arrow_keys_nudge_the_chosen_corner_and_repeat(browser, fresh):
    d = fresh()
    mock = d["mock"]
    map_add(mock)
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    page.wait_for_selector('.mhandle[data-i="1"]:visible')
    c0 = [list(p) for p in map_surfaces(mock)[0]["corners"]]
    b = handle(page, 1)
    page.mouse.click(b["cx"], b["cy"])                                  # choose corner 2 (a click, not a drag)
    page.wait_for_selector('.mhandle[data-i="1"].on')
    n0 = len(mock.log)
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    page.keyboard.press("Shift+ArrowDown")
    page.keyboard.press("ArrowUp")
    assert tw(lambda: len(surf_cmds(mock, "nudge", n0)) >= 4), mock.log[n0:]
    cs = surf_cmds(mock, "nudge", n0)
    assert [(c["i"], c["dx"], c["dy"]) for c in cs[:4]] == [(1, 1, 0), (1, 1, 0), (1, 0, 10), (1, 0, -1)], cs
    assert cs[0]["g"] == cs[1]["g"], "the same key within 0.8 s is one undo step"
    assert cs[2]["g"] != cs[1]["g"] and cs[3]["g"] != cs[2]["g"]
    assert wait_for(lambda: abs(map_surfaces(mock)[0]["corners"][1][0] - (c0[1][0] + 2)) < 0.01 and abs(map_surfaces(mock)[0]["corners"][1][1] - (c0[1][1] + 9)) < 0.01), map_surfaces(mock)[0]["corners"]
    # holding a key repeats
    n1 = len(mock.log)
    for _ in range(4):
        page.keyboard.down("ArrowLeft")
    page.keyboard.up("ArrowLeft")
    assert tw(lambda: len(surf_cmds(mock, "nudge", n1)) >= 4), mock.log[n1:]
    # a slider keeps its own arrow keys
    page.locator('#mappane input[aria-label="Opacity"]').focus()
    n2 = len(mock.log)
    page.keyboard.press("ArrowLeft")
    page.wait_for_timeout(300)
    assert not surf_cmds(mock, "nudge", n2)
    assert not bad, bad
    page.close()


def test_browser_mapping_buttons_add_remove_clear_and_keep_delete_away_from_the_grid(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    n0 = len(mock.log)
    page.get_by_role("button", name="+ Quad").click()
    surf_wait(mock, "add", n0)
    page.wait_for_selector('.msurf-poly[data-sid="1"]')
    # a polygon: the surface is added and then cut to a polygon with its own points
    page.get_by_role("button", name="+ Polygon").click()
    surf_wait(mock, "set", n0, shape="poly")
    page.wait_for_selector('.mhandle.mask:visible')
    assert page.locator(".mhandle.mask:visible").count() == 4
    pb = page.locator('.mhandle.mask[data-i="0"]').bounding_box()
    assert pb["width"] >= 28 and pb["height"] >= 28
    page.get_by_role("button", name="+ Point").click()
    surf_wait(mock, "mask_add", n0)
    page.wait_for_function("document.querySelectorAll('.mhandle.mask:not([hidden])').length === 5")
    page.get_by_role("button", name="Duplicate").click()
    surf_wait(mock, "dup", n0)
    assert wait_for(lambda: len(map_surfaces(mock)) == 3)
    # remove takes two taps
    n1 = len(mock.log)
    page.get_by_role("button", name="Remove", exact=True).click()
    page.wait_for_timeout(300)
    assert not surf_cmds(mock, "remove", n1) and len(map_surfaces(mock)) == 3
    page.get_by_role("button", name="Tap again to remove").click()
    surf_wait(mock, "remove", n1)
    assert wait_for(lambda: len(map_surfaces(mock)) == 2)
    # Delete does not reach the grid's cells behind this view
    n2 = len(mock.log)
    page.keyboard.press("Delete")
    page.wait_for_timeout(300)
    assert not sent(mock, "slot_clear", n2) and slot_of(mock, 0, 0) is not None
    # clear all asks first
    page.get_by_role("button", name="Clear all").click()
    page.wait_for_selector(".dlg")
    page.locator(".dlg [data-cancel]").click()
    page.wait_for_selector(".dlg", state="detached")
    assert len(map_surfaces(mock)) == 2 and not surf_cmds(mock, "clear", n2)
    page.get_by_role("button", name="Clear all").click()
    dialog_ok(page)
    surf_wait(mock, "clear", n2)
    assert wait_for(lambda: len(map_surfaces(mock)) == 0)
    page.wait_for_selector(".map-none:not([hidden])")
    # undo brings the layout back
    page.get_by_role("button", name="Undo mapping").click()
    assert wait_for(lambda: len(map_surfaces(mock)) == 2)
    assert not [e for e in mock.errors if e["cmd"] == "surf"], list(mock.errors)
    assert not bad, bad
    page.close()


def test_browser_mapping_side_list_and_selected_surface_controls(browser, fresh):
    d = fresh()
    mock = d["mock"]
    map_add(mock, 2)
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    page.wait_for_selector('.msurf[data-id="2"].on')
    rows = page.locator(".msurf")
    assert rows.count() == 2
    for sel in (".msurf-pick", ".msurf-eye"):
        assert page.locator(sel).first.bounding_box()["height"] >= 40
    n0 = len(mock.log)
    page.locator('.msurf-pick[data-id="1"]').click()                     # select from the list
    surf_wait(mock, "select", n0, id=1)
    page.wait_for_selector('.msurf[data-id="1"].on')
    assert page.locator('#mappane input[aria-label="Surface name"]').input_value() == "Surface 1"
    # sliders: one `set` per move, one gesture per drag, brightness never above 1
    op = page.locator('#mappane input[aria-label="Opacity"]')
    br = page.locator('#mappane input[aria-label="Brightness"]')
    assert float(br.get_attribute("max")) == 1.0 and float(op.get_attribute("max")) == 1.0
    n1 = len(mock.log)
    op.fill("0.4")
    br.fill("0.35")
    page.locator('#mappane input[aria-label="Soft edge"]').fill("24")
    assert tw(lambda: surf_cmds(mock, "set", n1, id=1, opacity=0.4) and surf_cmds(mock, "set", n1, id=1, brightness=0.35) and surf_cmds(mock, "set", n1, id=1, feather=24))
    assert wait_for(lambda: map_surfaces(mock)[0]["opacity"] == pytest.approx(0.4) and map_surfaces(mock)[0]["brightness"] == pytest.approx(0.35) and map_surfaces(mock)[0]["feather"] == 24)
    assert "drywall" in page.locator(".mcard").nth(1).inner_text(), "the hint about balancing by material"
    # picture part, shows, shape
    page.get_by_label("Picture part").select_option("span")
    surf_wait(mock, "set", n1, id=1, src="span")
    page.get_by_label("Picture part").select_option("rect")
    surf_wait(mock, "set", n1, id=1, src="rect")
    page.wait_for_selector('.mrect:visible')
    page.get_by_label("Part of the picture, width in percent").fill("50")
    page.keyboard.press("Tab")
    assert tw(lambda: [c for c in surf_cmds(mock, "set", n1, id=1) if c.get("rect") and abs(c["rect"][2] - 0.5) < 1e-6]), surf_cmds(mock, "set", n1)
    page.get_by_label("Surface shows").select_option("glow")
    surf_wait(mock, "set", n1, id=1, content="glow")
    # square it up, rotate
    page.get_by_role("button", name="Square it up").click()
    surf_wait(mock, "square", n1, id=1)
    page.locator('#mappane input[aria-label="Rotate"]').fill("12")
    surf_wait(mock, "rotate", n1, id=1, deg=12.0)
    assert wait_for(lambda: abs(mock.mapping.output().set.describe_all()[1]["rotation"] - 12.0) < 0.5)
    page.wait_for_function("document.querySelector('.mread').textContent.includes('Tilt 12')", timeout=4000)
    # the eye, draw order, rename
    page.locator('.msurf-eye[data-id="1"]').click()
    surf_wait(mock, "set", n1, id=1, enabled=False)
    page.wait_for_selector('.msurf[data-id="1"].off')
    page.get_by_role("button", name="Draw later").click()
    surf_wait(mock, "move", n1, id=1, to=1)
    nm = page.locator('#mappane input[aria-label="Surface name"]')
    nm.fill("Back wall")
    nm.press("Enter")
    surf_wait(mock, "rename", n1, id=1, name="Back wall")
    page.wait_for_selector('.msurf-name:has-text("Back wall")')
    # the full frame button asks twice
    n3 = len(mock.log)
    page.get_by_role("button", name="Full frame").click()
    page.wait_for_timeout(200)
    assert not surf_cmds(mock, "reset", n3)
    page.get_by_role("button", name="Tap again: full frame").click()
    surf_wait(mock, "reset", n3, id=1)
    assert not [e for e in mock.errors if e["cmd"] == "surf"], list(mock.errors)
    assert not bad, bad
    page.close()


def test_browser_mapping_slider_is_not_overwritten_while_dragging(browser, fresh):
    d = fresh()
    mock = d["mock"]
    map_add(mock)
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    op = page.locator('#mappane input[aria-label="Opacity"]')
    page.wait_for_selector('.msurf.on')
    b = op.bounding_box()
    n0 = len(mock.log)
    page.mouse.move(b["x"] + b["width"] * 0.9, b["y"] + b["height"] / 2)
    page.mouse.down()
    page.mouse.move(b["x"] + b["width"] * 0.4, b["y"] + b["height"] / 2, steps=6)
    page.wait_for_timeout(500)                                           # the engine's older answers arrive while the thumb is held
    held = float(op.input_value())
    assert 0.3 < held < 0.5, held
    page.mouse.up()
    sets = surf_cmds(mock, "set", n0, id=1)
    assert sets and len({c["g"] for c in sets}) == 1, sets
    page.wait_for_timeout(300)
    assert abs(float(op.input_value()) - held) < 0.02
    assert not bad, bad
    page.close()


def test_browser_mapping_aids_and_edge_blend(browser, fresh):
    d = fresh()
    mock = d["mock"]
    map_add(mock)
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    n0 = len(mock.log)
    page.get_by_role("button", name="Grid", exact=True).click()
    surf_wait(mock, "grid", n0, on=True)
    page.wait_for_selector('button[data-aid="grid"][aria-pressed="true"]')
    page.get_by_role("button", name="Outlines").click()
    surf_wait(mock, "outline", n0, on=True)
    page.wait_for_selector('button[data-aid="outline"][aria-pressed="true"]')
    page.get_by_role("button", name="Surface grid").click()
    surf_wait(mock, "outline", n0, on=True, surface_grid=True)
    page.get_by_role("button", name="Black level").click()
    surf_wait(mock, "pattern", n0, kind="black")
    page.wait_for_selector('button[data-pattern="black"][aria-pressed="true"]')
    page.get_by_role("button", name="Find edges").click()
    surf_wait(mock, "pattern", n0, kind="white")
    page.wait_for_selector('button[data-pattern="white"][aria-pressed="true"]')
    assert mock.mapping.aids["pattern"] == "white" and mock.mapping.aids["grid"]
    page.get_by_role("button", name="Grid", exact=True).click()
    surf_wait(mock, "grid", n0, on=False)
    # edge blend: a number per edge and setting
    n1 = len(mock.log)
    w = page.get_by_label("Left edge width px")
    w.fill("160")
    w.press("Enter")
    surf_wait(mock, "blend", n1, edge="left", width=160)
    assert wait_for(lambda: mock.mapping.output().blend["left"]["width"] == 160)
    g = page.get_by_label("Right edge gamma")
    g.fill("1.8")
    g.press("Tab")
    surf_wait(mock, "blend", n1, edge="right", gamma=1.8)
    page.get_by_label("Top edge black lift").fill("0.05")
    page.keyboard.press("Tab")
    surf_wait(mock, "blend", n1, edge="top", lift=0.05)
    assert "two projectors" in page.locator(".mcard", has_text="Edge blend").inner_text().lower()
    # another panel changes a blend: the number follows (it is not being typed in; Tab left the focus in the next field, so let go of it)
    page.evaluate("() => document.activeElement.blur()")
    mock.submit(dict(cmd="surf", op="blend", edge="bottom", width=90))
    page.wait_for_function("document.querySelector('input[aria-label=\"Bottom edge width px\"]').value === '90'", timeout=5000)
    # a number that is being typed in is left alone
    page.get_by_label("Bottom edge width px").click()
    page.get_by_label("Bottom edge width px").fill("12")
    mock.submit(dict(cmd="surf", op="blend", edge="bottom", width=95))
    page.wait_for_timeout(700)
    assert page.get_by_label("Bottom edge width px").input_value() == "12"
    assert not [e for e in mock.errors if e["cmd"] == "surf"], list(mock.errors)
    assert not bad, bad
    page.close()


def test_browser_mapping_backdrop_is_the_output_monitor_and_object_urls_are_revoked(browser, fresh):
    d = fresh(monitors=True)
    mock = d["mock"]
    map_add(mock)
    page, bad = open_panel(browser, d["url"], init=COUNT_BLOBS)
    map_open(page)
    page.wait_for_selector(".map-back:not([hidden])", timeout=6000)
    assert page.locator(".map-back").get_attribute("src").startswith("blob:")
    page.wait_for_timeout(1800)
    c = page.evaluate("() => [window.__created, window.__revoked]")
    assert c[0] >= 3 and c[0] - c[1] <= 16, ("each frame's address is let go when the next one arrives", c)
    assert not bad, bad
    page.close()


def test_browser_mapping_commands_are_not_replayed_late_and_a_refused_one_is_a_toast(browser, fresh):
    d = fresh()
    mock = d["mock"]
    map_add(mock)
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    page.get_by_role("button", name="Undo mapping").wait_for()
    assert page.get_by_role("button", name="Undo mapping").is_enabled()
    # an undo with nothing left is the engine's refusal, and it shows as the usual toast
    page.get_by_role("button", name="Undo mapping").click()
    assert wait_for(lambda: len(map_surfaces(mock)) == 0)
    page.wait_for_function("document.querySelector('.map-top button').disabled === true", timeout=4000)
    mock.submit(dict(cmd="surf", op="undo"))
    page.wait_for_selector(".toast:has-text('surf')", timeout=5000)
    assert not bad, bad
    page.close()


def test_browser_mapping_against_the_real_server(browser, tmp_path):
    pytest.importorskip("numpy")
    try:
        from stage import engine as se
        from stage import library as sl
        from stage import server as ss
    except Exception as ex:
        pytest.skip(f"the real server cannot be imported here: {ex}")
    root = tmp_path / "lib"
    root.mkdir()
    make_clip(root, "neon-city", 4)
    lib = sl.Library(root)
    lib.rescan()

    class Quiet:
        def features(self):
            return {k: 0.0 for k in ["level", "low", "mid", "high", "flux", "silence", "stale", "kick", "snare", "hat", "onset",
                                     "kick_n", "snare_n", "hat_n", "onset_n"] + [f"band{i}" for i in range(8)]}
    eng = se.Engine(root, tmp_path / "state", analyzer=Quiet(), library=lib)
    eng.mapping.attach_output(None, (1280, 800))
    srv = ss.StageServer(eng, lib, PANEL, port=0, token=TOKEN)
    srv.start()
    running = threading.Event()
    running.set()

    def loop():
        while running.is_set():
            eng.frame(1 / 60)
            time.sleep(1 / 60)
    threading.Thread(target=loop, daemon=True).start()
    try:
        page, bad = open_panel(browser, f"http://127.0.0.1:{srv.port}/?k={TOKEN}") if False else (None, [])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.add_init_script(SEEN)
        page.goto(f"http://127.0.0.1:{srv.port}/?k={TOKEN}")
        page.wait_for_selector(".grid .colhead", timeout=OPEN_WAIT_MS)
        map_open(page)
        page.get_by_role("button", name="+ Quad").click()
        page.wait_for_selector('.msurf-poly[data-sid="1"]', timeout=8000)
        assert len(eng.mapping.output().set.surfaces) == 1
        b = handle(page, 0)
        mouse_drag(page, b["cx"], b["cy"], b["cx"] + 40, b["cy"] + 20, steps=6)
        assert wait_for(lambda: eng.mapping.output().set.surfaces[0]["corners"][0][0] > 384.5, 8), eng.mapping.output().set.surfaces[0]["corners"]
        assert len(eng.mapping.output().set._undo) == 2
        page.get_by_role("button", name="Black level").click()
        assert wait_for(lambda: eng.mapping.aids["pattern"] == "black")
        page.wait_for_selector('button[data-pattern="black"][aria-pressed="true"]')
        page.wait_for_selector(".map-saved:has-text('Saved')", timeout=9000)
        assert (tmp_path / "state" / "mapping.json").is_file(), "mapping is saved in the room's own file, apart from the show"
        assert not bad, bad
        page.close()
    finally:
        running.clear()
        srv.stop()
        eng.close()
        lib.close()


# ---------------------------------------------------------------- panel screens for the launch options, renderer additions, outputs

def select_cell(page, layer=0, column=0):
    """Tap a filled cell (it is cued and selected) and wait for the Clip panel to show it."""
    page.locator(f'.cell[data-l="{layer}"][data-c="{column}"]').click()
    page.wait_for_selector(".p-clip .ctlgrid .ctl")


def open_fold(page, key):
    page.locator(f'details[data-nfold="{key}"] > summary').click()
    page.wait_for_selector(f'details[data-nfold="{key}"][open]')


def last_opts(mock, n0, key):
    hits = [c for c in sent(mock, "slot_opts", n0) if key in c]
    return hits[-1] if hits else None


def test_browser_clip_playback_options_send_slot_opts(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    select_cell(page, 0, 0)                                # Kene Slow, layer 1 column 1 (deck 0, layer 0, column 0)
    open_fold(page, "playback")
    box = page.locator('details[data-nfold="playback"]')
    n0 = len(mock.log)
    box.get_by_label("Play mode").select_option("bounce")
    assert wait_for(lambda: last_opts(mock, n0, "play") and last_opts(mock, n0, "play")["play"] == "bounce")
    box.get_by_label("Trigger").select_option("gate")
    assert wait_for(lambda: last_opts(mock, n0, "trigger") and last_opts(mock, n0, "trigger")["trigger"] == "gate")
    # the launch step: every unit of the engine's list, and "follow" sends null
    opts = box.get_by_label("Launch on, this clip").locator("option").evaluate_all("(o) => o.map((x) => x.value)")
    assert opts[0] == "" and set(opts[1:]) == {"now", "beat", "quarter", "half", "bar", "2bars", "4bars", "8bars", "phrase"}, opts
    box.get_by_label("Launch on, this clip").select_option("beat")
    assert wait_for(lambda: (last_opts(mock, n0, "launch_unit") or {}).get("launch_unit") == "beat")
    box.get_by_label("Launch on, this clip").select_option("")
    assert wait_for(lambda: "launch_unit" in (last_opts(mock, n0, "launch_unit") or {}) and last_opts(mock, n0, "launch_unit")["launch_unit"] is None)
    # transition override: soup is offered, the length unit switches between beats and seconds, "layer's" sends null
    kinds = box.get_by_label("Transition, this clip").locator("option").evaluate_all("(o) => o.map((x) => x.value)")
    assert "soup" in kinds and kinds[0] == "", kinds
    box.get_by_label("Transition, this clip").select_option("soup")
    assert wait_for(lambda: ((last_opts(mock, n0, "transition") or {}).get("transition") or {}).get("kind") == "soup")
    page.wait_for_selector('details[data-nfold="playback"] [data-act="tr-seconds"]')
    box.locator('[data-act="tr-seconds"]').click()
    assert wait_for(lambda: ((last_opts(mock, n0, "transition") or {}).get("transition") or {}).get("unit") == "seconds")
    assert wait_for(lambda: mock.comp.decks[0].slots[(0, 0)].transition and mock.comp.decks[0].slots[(0, 0)].transition["unit"] == "seconds")
    box.get_by_label("Transition, this clip").select_option("")
    assert wait_for(lambda: mock.comp.decks[0].slots[(0, 0)].transition is None)
    # rate
    rate = box.get_by_label("Rate")
    rate.fill(str(1.0))                                   # log2 scale: 1 is 2x
    assert wait_for(lambda: abs(((last_opts(mock, n0, "rate") or {}).get("rate") or 0) - 2.0) < 0.01)
    # autopilot override
    box.get_by_label("Autopilot, this clip").select_option("next")
    assert wait_for(lambda: ((last_opts(mock, n0, "autopilot") or {}).get("autopilot") or {}).get("action") == "next")
    box.get_by_label("Autopilot, this clip").select_option("")
    assert wait_for(lambda: mock.comp.decks[0].slots[(0, 0)].autopilot is None)
    # in and out points: the out handle moves with the keyboard; with Snap to beats it sends out_beats
    out = box.locator('[role=slider][aria-label="Out point"]')
    out.focus()
    page.keyboard.press("ArrowLeft")
    assert wait_for(lambda: last_opts(mock, n0, "out_beats") is not None), mock.log[n0:]
    assert wait_for(lambda: mock.comp.decks[0].slots[(0, 0)].loop_out < 1.0)
    box.locator('[data-act="snap"]').click()              # snapping off: shares of the clip
    page.keyboard.press("Tab")
    box.locator('[role=slider][aria-label="In point"]').focus()
    page.keyboard.press("ArrowRight")
    assert wait_for(lambda: last_opts(mock, n0, "loop_in") is not None)
    assert wait_for(lambda: mock.comp.decks[0].slots[(0, 0)].loop_in > 0)
    # every control in the group explains itself
    for el in box.locator("select, input, button, [role=slider]").all():
        assert (el.get_attribute("title") or "").strip(), el.evaluate("(e) => e.outerHTML.slice(0, 120)")
    assert not bad, bad
    page.close()


def test_browser_hold_to_play_cell_sends_down_and_up(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.submit(dict(cmd="slot_opts", deck=0, layer=0, column=1, trigger="gate"))
    page, bad = open_panel(browser, d["url"])
    cell =page.locator('.cell[data-l="0"][data-c="1"]')
    page.wait_for_selector('.cell[data-l="0"][data-c="1"].gate', timeout=8000)
    b = cell.bounding_box()
    n0 = len(mock.log)
    page.mouse.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
    page.mouse.down()
    assert wait_for(lambda: [c for c in sent(mock, "launch_cell", n0) if c.get("op") == "down"])
    down = [c for c in sent(mock, "launch_cell", n0) if c.get("op") == "down"][0]
    assert "unit" not in down and (down["deck"], down["layer"], down["column"]) == (0, 0, 1), down
    page.wait_for_timeout(800)                              # held past the long press: no menu over a held cell
    assert page.locator(".popover").count() == 0
    page.mouse.up()
    assert wait_for(lambda: [c for c in sent(mock, "launch_cell", n0) if c.get("op") == "up"])
    page.wait_for_timeout(300)
    assert not sent(mock, "cue_cell", n0), "a hold-to-play cell is not cued by the tap that holds it"
    # leaving the cell while held lets go too
    n1 = len(mock.log)
    page.mouse.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
    page.mouse.down()
    assert wait_for(lambda: [c for c in sent(mock, "launch_cell", n1) if c.get("op") == "down"])
    page.mouse.move(b["x"] - 200, b["y"] + b["height"] + 200, steps=4)
    assert wait_for(lambda: [c for c in sent(mock, "launch_cell", n1) if c.get("op") == "up"])
    page.mouse.up()
    # the keyboard: Enter held on the focused cell
    n2 = len(mock.log)
    cell.focus()
    page.keyboard.down("Enter")
    assert wait_for(lambda: [c for c in sent(mock, "launch_cell", n2) if c.get("op") == "down"])
    page.keyboard.up("Enter")
    assert wait_for(lambda: [c for c in sent(mock, "launch_cell", n2) if c.get("op") == "up"])
    # an ordinary cell still cues on a tap
    n3 = len(mock.log)
    page.locator('.cell[data-l="0"][data-c="0"]').click()
    assert wait_for(lambda: sent(mock, "cue_cell", n3))
    assert not [c for c in sent(mock, "launch_cell", n3) if c.get("op")]
    assert not bad, bad
    page.close()


def test_browser_layer_options_autopilot_switch_and_column_launch_step(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    n0 = len(mock.log)
    # layer options, folded under LAUNCH OPTIONS
    open_fold(page, "layeropts")
    box = page.locator('details[data-nfold="layeropts"]')
    box.get_by_role("button", name="Ignore column launches").click()
    assert wait_for(lambda: [c for c in sent(mock, "layer_set", n0) if c.get("ignore_column") is True and c.get("layer") == 0])
    assert wait_for(lambda: mock.comp.layers[0].ignore_column is True)
    page.wait_for_selector('details[data-nfold="layeropts"] button[aria-label="Ignore column launches"][aria-pressed="true"]')
    box.get_by_role("button", name="Fader start").click()
    assert wait_for(lambda: mock.comp.layers[0].fader_start is True)
    box.get_by_label("Autopilot, this layer").select_option("random")
    assert wait_for(lambda: mock.comp.layers[0].autopilot["action"] == "random")
    page.wait_for_selector('details[data-nfold="layeropts"] input[aria-label="Autopilot after, this layer"]', state="visible")
    box.get_by_label("Autopilot after, this layer").fill("8")
    box.get_by_label("Autopilot after, this layer").press("Enter")
    assert wait_for(lambda: mock.comp.layers[0].autopilot["after"] == 8)
    box.get_by_label("Autopilot counts, this layer").select_option("bars")
    assert wait_for(lambda: mock.comp.layers[0].autopilot["unit"] == "bars")
    # the luma key sliders only for the key blends
    assert page.locator('.p-layer [data-path="layer/0/key_threshold"]').is_hidden()
    mock.submit(dict(cmd="layer_set", layer=0, blend="luma_key"))
    page.wait_for_selector('.p-layer [data-path="layer/0/key_threshold"]', state="visible", timeout=8000)
    page.wait_for_selector('.p-layer [data-path="layer/0/key_soft"]', state="visible")
    n1 = len(mock.log)
    page.locator('.p-layer [data-path="layer/0/key_threshold"] input[type=range]').fill("0.4")
    assert wait_for(lambda: [c for c in sent(mock, "set", n1) if c["path"] == "layer/0/key_threshold"])
    mock.submit(dict(cmd="layer_set", layer=0, blend="screen"))
    page.wait_for_selector('.p-layer [data-path="layer/0/key_threshold"]', state="hidden", timeout=8000)
    # the global AUTOPILOT switch: off at the start, lit while on
    ap = page.locator('button[data-ui="midbar.autopilot"]')
    assert ap.get_attribute("aria-pressed") == "false"
    n2 = len(mock.log)
    ap.click()
    assert wait_for(lambda: [c for c in sent(mock, "autopilot", n2) if c.get("on") is True])
    page.wait_for_selector('button[data-ui="midbar.autopilot"].on[aria-pressed="true"]', timeout=5000)
    ap.click()
    assert wait_for(lambda: [c for c in sent(mock, "autopilot", n2) if c.get("on") is False])
    page.wait_for_selector('button[data-ui="midbar.autopilot"][aria-pressed="false"]', timeout=5000)
    # a column's own launch step, from its header menu; LIVE only, so never adjust: next
    n3 = len(mock.log)
    page.locator(".colhead").nth(1).click(button="right")
    pop = page.locator(".popover")
    pop.get_by_role("button", name="Next beat").click()
    assert wait_for(lambda: sent(mock, "column_set", n3))
    c = sent(mock, "column_set", n3)[-1]
    assert c == {"cmd": "column_set", "deck": 0, "column": 1, "launch_unit": "beat"}, c
    page.wait_for_selector(".colhead.has-unit[data-c='1']", timeout=5000)
    assert "Next beat" in page.locator(".colhead[data-c='1']").get_attribute("title")
    page.locator(".colhead").nth(1).click(button="right")
    page.locator(".popover").get_by_role("button", name="Follow the middle bar").click()
    assert wait_for(lambda: len(sent(mock, "column_set", n3)) == 2 and sent(mock, "column_set", n3)[-1]["launch_unit"] is None)
    page.wait_for_selector(".colhead.has-unit", state="detached", timeout=5000)
    assert not bad, bad
    page.close()


def test_browser_blend_picker_groups_all_blends_with_swatches(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    blends = gj(d["port"], "/api/meta")["blends"]
    assert len(blends) == 17
    sel = page.locator(".p-layer .fld").filter(has_text="Blend").locator("select")
    groups = sel.locator("optgroup").evaluate_all("(g) => g.map((x) => x.label)")
    assert groups == ["Normal", "Lighten", "Darken", "Contrast", "Key"], groups
    assert sorted(sel.locator("option").evaluate_all("(o) => o.map((x) => x.value)")) == sorted(blends)
    page.locator('.p-layer button[aria-label="Pick a blend"]').click()
    pop = page.locator(".popover .blendpick")
    pop.wait_for()
    assert pop.locator(".bp-group").count() == 5
    items = pop.locator("button[data-blend]")
    assert items.count() == 17
    for el in items.all():
        assert (el.get_attribute("title") or "").strip() and el.locator(".bswatch").count() == 1
    n0 = len(mock.log)
    pop.locator('button[data-blend="overlay"]').click()
    assert wait_for(lambda: [c for c in sent(mock, "layer_set", n0) if c.get("blend") == "overlay"])
    assert wait_for(lambda: mock.comp.layers[0].blend == "overlay")
    assert page.locator(".popover").count() == 0
    page.wait_for_selector('.p-layer button[aria-label="Pick a blend"] .bswatch[data-blend="overlay"]', timeout=5000)
    # the plain list still works and the picker follows it
    sel.select_option("luma_key")
    assert wait_for(lambda: mock.comp.layers[0].blend == "luma_key")
    page.wait_for_selector('.p-layer button[aria-label="Pick a blend"] .bswatch[data-blend="luma_key"]', timeout=5000)
    assert not bad, bad
    page.close()


def test_browser_add_effect_sheet_is_grouped_searchable_and_mix_comes_first(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    effects = gj(d["port"], "/api/meta")["effects"]
    page.locator(".p-layer .fx-add").get_by_role("button", name="Add effect").click()
    sheet = page.locator(".fxsheet")
    sheet.wait_for()
    heads = sheet.locator(".fxs-group > .clabel").evaluate_all("(g) => g.map((x) => x.textContent)")
    assert heads == ["Colour", "Blur", "Distort", "Geometry", "Flight", "Time", "Keying", "Stylise"], heads
    rows = sheet.locator("button.fxs-row")
    assert rows.count() == len(effects)
    assert sorted(rows.evaluate_all("(r) => r.map((x) => x.dataset.type)")) == sorted(effects)
    for r in rows.all():
        assert r.locator(".fxs-mean").inner_text().strip() and (r.get_attribute("title") or "").strip()
    search = sheet.get_by_role("searchbox", name="Search effects")
    search.fill("kaleid")
    page.wait_for_timeout(100)
    shown = sheet.locator("button.fxs-row:visible").evaluate_all("(r) => r.map((x) => x.dataset.type)")
    assert sorted(shown) == ["kaleido_polar", "kaleidoscope"], shown
    search.fill("zoom blur")
    page.wait_for_timeout(100)
    assert sheet.locator("button.fxs-row:visible").evaluate_all("(r) => r.map((x) => x.dataset.type)") == ["blur_radial"]
    n0 = len(mock.log)
    sheet.locator('button.fxs-row[data-type="blur_radial"]').click()
    assert wait_for(lambda: [c for c in sent(mock, "fx_add", n0) if c == {"cmd": "fx_add", "target": "layer/0", "type": "blur_radial"}]), mock.log[n0:]
    assert page.locator(".fxsheet").count() == 0
    page.wait_for_selector(".p-layer .fx .ctl[data-path]", timeout=8000)
    paths = page.locator(".p-layer .fx").first.locator(".ctl[data-path]").evaluate_all("(c) => c.map((x) => x.dataset.path)")
    assert paths[0] == "layer/0/fx/0/mix" and len(paths) >= 4, paths       # mix first, also for effects that list it in the middle
    # Escape closes the sheet without adding anything
    page.locator(".p-layer .fx-add").get_by_role("button", name="Add effect").click()
    page.locator(".fxsheet").wait_for()
    page.keyboard.press("Escape")
    page.wait_for_selector(".fxsheet", state="detached", timeout=3000)
    assert not bad, bad
    page.close()


def test_browser_output_effects_strip_edits_the_comp_chain(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    tog = page.locator('button[data-ui="outfx.toggle"]')
    assert tog.get_attribute("aria-pressed") == "false" and (tog.get_attribute("title") or "").strip()
    tog.click()
    strip = page.locator(".outfx")
    strip.wait_for()
    assert "OUTPUT EFFECTS" in strip.inner_text().upper()
    strip.get_by_role("button", name="Add effect").click()
    page.locator(".fxsheet").wait_for()
    n0 = len(mock.log)
    page.locator('.fxsheet button.fxs-row[data-type="glow"]').click()
    assert wait_for(lambda: [c for c in sent(mock, "fx_add", n0) if c.get("target") == "comp" and c.get("type") == "glow"])
    assert wait_for(lambda: len(mock.comp.effects) == 1)
    page.wait_for_selector('.outfx .ctl[data-path="comp/fx/0/mix"]', timeout=8000)
    assert page.locator(".outfx .ctl[data-path]").first.get_attribute("data-path") == "comp/fx/0/mix"
    page.wait_for_function("document.querySelector('button[data-ui=\"outfx.toggle\"]').textContent.includes('1')", timeout=5000)
    # a control of the comp chain is set by its comp/fx path and never staged on NEXT
    page.keyboard.press("Tab")
    page.wait_for_function("document.body.classList.contains('adj-next')", timeout=3000)
    n1 = len(mock.log)
    page.locator('.outfx .ctl[data-path="comp/fx/0/amount"] input[type=range]').fill("0.8")
    assert wait_for(lambda: [c for c in sent(mock, "set", n1) if c["path"] == "comp/fx/0/amount"])
    assert all("adjust" not in c for c in sent(mock, "set", n1) if c["path"].startswith("comp/"))
    assert wait_for(lambda: abs(mock.comp.effects[0].bank.base("amount") - 0.8) < 1e-6)
    page.keyboard.press("Tab")
    # its Sound button opens the driver editor on that path, which stays open
    page.locator('.outfx .ctl[data-path="comp/fx/0/amount"] .btn.sound').click()
    page.wait_for_selector(".drv-sheet", timeout=5000)
    page.wait_for_timeout(600)
    assert page.locator(".drv-sheet").count() == 1
    page.get_by_role("button", name="Done").click()
    # switch it off and remove it from the strip
    n2 = len(mock.log)
    page.locator(".outfx .fx-head .btn.toggle").click()
    assert wait_for(lambda: [c for c in sent(mock, "fx_set", n2) if c.get("target") == "comp" and c.get("enabled") is False])
    page.locator(".outfx .fx-head").get_by_role("button", name="Remove").click()
    assert wait_for(lambda: len(mock.comp.effects) == 0)
    tog.click()
    page.wait_for_selector(".outfx", state="hidden", timeout=3000)
    assert not bad, bad
    page.close()


def test_browser_generators_listed_placed_and_their_controls_in_the_clip_panel(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    gens = gj(d["port"], "/api/meta")["generators"]
    page.locator("#browser [role=tab]", has_text="Sources").click()
    rows = page.locator(".genlist .genrow")
    rows.first.wait_for()
    assert rows.count() == len(gens) == 29                  # the 10 simple generators, the 8 procedural scenes , text, scenes of figures and six room looks, ripples, liquid and smoke
    assert sorted(rows.evaluate_all("(r) => r.map((x) => x.dataset.gen)")) == sorted(gens)
    for r in rows.all():
        assert (r.get_attribute("title") or "").strip()
    # an empty cell selected first: tapping a generator fills it
    cell_at(page, 3, 0).click()
    n0 = len(mock.log)
    page.locator('.genrow[data-gen="noise"]').click()
    assert wait_for(lambda: sent(mock, "slot_from_generator", n0))
    assert sent(mock, "slot_from_generator", n0)[0] == {"cmd": "slot_from_generator", "deck": 0, "layer": 3, "column": 0, "generator": "noise", "only_empty": True}
    assert wait_for(lambda: slot_of(mock, 3, 0) is not None and slot_of(mock, 3, 0).clip_id == "gen:noise")
    page.wait_for_selector('.cell[data-l="3"][data-c="0"] .gentag', timeout=8000)
    # the Clip panel: GENERATOR and its own controls, each with a Sound button
    page.wait_for_selector('.p-clip .genbank .ctl[data-path="clip/0/3/0/gen/scale"]', timeout=8000)
    ctls = page.locator(".p-clip .genbank .ctl[data-path]")
    assert ctls.count() == len(gens["noise"]["params"])
    assert page.locator(".p-clip .genbank .btn.sound").count() == ctls.count()
    assert "GENERATOR" in page.locator(".p-clip .genbank").inner_text()
    n1 = len(mock.log)
    page.locator('.p-clip .ctl[data-path="clip/0/3/0/gen/scale"] input[type=range]').fill("8")
    assert wait_for(lambda: [c for c in sent(mock, "set", n1) if c["path"] == "clip/0/3/0/gen/scale"])
    assert wait_for(lambda: abs(slot_of(mock, 3, 0).gen.base("scale") - 8) < 0.05)        # the slider steps in 1/2000 of its range
    # tap a generator with a filled cell selected: it waits, the next tapped cell gets it
    n2 = len(mock.log)
    page.locator('.genrow[data-gen="rings"]').click()
    page.wait_for_selector('.genrow[data-gen="rings"].armed')
    cell_at(page, 3, 1).click()
    assert wait_for(lambda: [c for c in sent(mock, "slot_from_generator", n2) if c["generator"] == "rings" and c["column"] == 1])
    # drag onto a cell
    n3 = len(mock.log)
    drag_to(page.locator('.genrow[data-gen="starfield"]'), cell_at(page, 3, 3))
    assert wait_for(lambda: [c for c in sent(mock, "slot_from_generator", n3) if c["generator"] == "starfield" and c["column"] == 3 and c["layer"] == 3])
    assert not bad, bad
    page.close()


def test_browser_3d_models_listed_placed_and_their_controls_in_the_clip_panel(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator("#browser [role=tab]", has_text="Sources").click()
    rows = page.locator(".modellist .modelrow")
    rows.first.wait_for()
    assert rows.evaluate_all("(r) => r.map((x) => x.dataset.model)") == ["lattice", "temple"]
    assert page.locator(".genlist .genrow").count() == 29                    # the generators are listed apart
    cell_at(page, 3, 0).click()
    n0 = len(mock.log)
    page.locator('.modelrow[data-model="lattice"]').click()
    assert wait_for(lambda: sent(mock, "slot_from_model", n0))
    assert sent(mock, "slot_from_model", n0)[0] == {"cmd": "slot_from_model", "deck": 0, "layer": 3, "column": 0, "model": "lattice", "only_empty": True}
    assert wait_for(lambda: slot_of(mock, 3, 0) is not None and slot_of(mock, 3, 0).clip_id == "model:lattice")
    tag = page.wait_for_selector('.cell[data-l="3"][data-c="0"] .gentag', timeout=8000)
    assert tag.inner_text() == "3D"
    page.wait_for_selector('.p-clip .genbank .ctl[data-path="clip/0/3/0/gen/edges"]', timeout=8000)
    meta = gj(d["port"], "/api/meta")["model"]
    assert page.locator(".p-clip .genbank .ctl[data-path]").count() == len(meta["params"])
    assert "3D MODEL" in page.locator(".p-clip .genbank").inner_text()
    # (2026-12-13: a model now has factory presets, the 3D scene looks: effects.GEN_PRESETS["model"])
    assert page.locator(".p-clip .gen-presets").count() == 1
    assert page.locator(".p-clip .gen-presets .gen-pre").count() == len(meta["presets"]) > 0
    n1 = len(mock.log)
    page.locator('.p-clip .ctl[data-path="clip/0/3/0/gen/speed"] input[type=range]').fill("2")
    assert wait_for(lambda: [c for c in sent(mock, "set", n1) if c["path"] == "clip/0/3/0/gen/speed"])
    # tap with a filled cell selected: it waits for the next tapped cell; and a drag onto a cell
    n2 = len(mock.log)
    page.locator('.modelrow[data-model="temple"]').click()
    page.wait_for_selector('.modelrow[data-model="temple"].armed')
    cell_at(page, 3, 1).click()
    assert wait_for(lambda: [c for c in sent(mock, "slot_from_model", n2) if c["model"] == "temple" and c["column"] == 1])
    n3 = len(mock.log)
    drag_to(page.locator('.modelrow[data-model="lattice"]'), cell_at(page, 3, 3))
    assert wait_for(lambda: [c for c in sent(mock, "slot_from_model", n3) if c["model"] == "lattice" and c["column"] == 3])
    # an empty models folder says where the files go
    mock.models = []
    page.locator(".modelbox .btn", has_text="Refresh").click()
    page.wait_for_function("document.querySelector('.modelbox .hint').textContent.includes('models folder')")
    assert not bad, bad
    page.close()


def test_browser_the_close_flight_controls_and_one_tap_flights_are_in_the_clip_panel(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator("#browser [role=tab]", has_text="Sources").click()
    page.locator(".modellist .modelrow").first.wait_for()
    cell_at(page, 3, 0).click()
    page.locator('.modelrow[data-model="lattice"]').click()
    assert wait_for(lambda: slot_of(mock, 3, 0) is not None and slot_of(mock, 3, 0).clip_id == "model:lattice")
    page.wait_for_selector('.p-clip .genbank .ctl[data-path="clip/0/3/0/gen/edges"]', timeout=8000)
    for n, label, word in (("close", "Close", "surface"), ("aim_x", "Aim x", "across"), ("aim_y", "Aim y", "up the model"),
                           ("graze", "Graze", "along the surface"), ("glide", "Glide", "eases"), ("cruise", "Cruise", "by itself"), ("orbit", "Orbit", "round the spot")):
        ctl = page.locator(f'.p-clip .genbank .ctl[data-path="clip/0/3/0/gen/{n}"]')
        assert ctl.count() == 1 and label in ctl.inner_text(), n
        slider = ctl.locator("input[type=range]")
        assert slider.count() == 1 and word in slider.get_attribute("title"), (n, slider.get_attribute("title"))
        assert ctl.locator("button.sound").count() == 1, n                    # and it can follow the sound like any other
    edges = page.locator('.p-clip .genbank .ctl[data-path="clip/0/3/0/gen/edges"] input[type=range]').get_attribute("title")
    assert edges == "Edges: drag to change it, double-tap to reset it."        # the other controls read as before
    n0 = len(mock.log)
    close = page.locator('.p-clip .genbank .ctl[data-path="clip/0/3/0/gen/close"] input[type=range]')
    close.fill("0.8")
    assert wait_for(lambda: [c for c in sent(mock, "set", n0) if c["path"] == "clip/0/3/0/gen/close" and c["value"] == 0.8])
    for label in ("Fly low over it", "Orbit close", "Skim round and over", "Fly back out"):
        assert page.locator(".p-clip .gen-presets .gen-pre", has_text=label).count() == 1, label
    n1 = len(mock.log)
    page.locator(".p-clip .gen-presets .gen-pre", has_text="Fly low over it").click()
    assert wait_for(lambda: sent(mock, "slot_gen_preset", n1))
    assert sent(mock, "slot_gen_preset", n1)[0]["preset"] == "flight_low_pass"
    g = slot_of(mock, 3, 0).gen
    assert wait_for(lambda: g.base("close") > 0.9 and g.base("cruise") == 0.5 and g.base("graze") == 0.6)
    assert not bad, bad
    page.close()


def test_browser_the_fly_through_controls_appear_with_a_switch_and_a_whole_number_axis(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator("#browser [role=tab]", has_text="Sources").click()
    page.locator(".modellist .modelrow").first.wait_for()
    cell_at(page, 3, 0).click()
    page.locator('.modelrow[data-model="lattice"]').click()
    assert wait_for(lambda: slot_of(mock, 3, 0) is not None and slot_of(mock, 3, 0).clip_id == "model:lattice")
    page.wait_for_selector('.p-clip .genbank .ctl[data-path="clip/0/3/0/gen/edges"]', timeout=8000)
    for n in ("fly", "fly_speed", "axis", "lane_x", "lane_y", "look_x", "look_y", "roll", "fov", "fog", "gap"):
        assert page.locator(f'.p-clip .genbank .ctl[data-path="clip/0/3/0/gen/{n}"]').count() == 1, n
    fly = page.locator('.p-clip .genbank .ctl[data-path="clip/0/3/0/gen/fly"]')
    assert fly.locator("button.toggle").count() == 1 and fly.locator("input[type=range]").count() == 0   # a switch
    assert fly.locator("button.toggle").get_attribute("aria-pressed") == "false"
    n0 = len(mock.log)
    fly.locator("button.toggle").click()
    assert wait_for(lambda: [c for c in sent(mock, "set", n0) if c["path"] == "clip/0/3/0/gen/fly" and c["value"] == 1])
    assert fly.locator("button.toggle").get_attribute("aria-pressed") == "true"
    axis = page.locator('.p-clip .genbank .ctl[data-path="clip/0/3/0/gen/axis"] input[type=range]')
    assert axis.get_attribute("step") == "1" and axis.get_attribute("min") == "0" and axis.get_attribute("max") == "2"
    n1 = len(mock.log)
    axis.fill("2")
    assert wait_for(lambda: [c for c in sent(mock, "set", n1) if c["path"] == "clip/0/3/0/gen/axis" and c["value"] == 2])
    assert not bad, bad
    page.close()


def test_browser_a_3d_model_is_skinned_with_a_library_loop_and_the_skin_taken_off(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator("#browser [role=tab]", has_text="Sources").click()
    page.locator(".modellist .modelrow").first.wait_for()
    cell_at(page, 3, 0).click()
    page.locator('.modelrow[data-model="lattice"]').click()
    assert wait_for(lambda: slot_of(mock, 3, 0) is not None and slot_of(mock, 3, 0).clip_id == "model:lattice")
    row = page.wait_for_selector(".p-clip .skinrow", timeout=8000)
    assert "none" in row.inner_text()
    # tap a loop in the Library (the selected cell is filled, so it waits), then Use the tapped loop
    page.locator("#browser [role=tab]", has_text="Library").click()
    card = page.locator(".lcard").first
    card.wait_for()
    card.click()
    n0 = len(mock.log)
    page.locator(".p-clip .skinrow .btn", has_text="Use the tapped loop").click()
    assert wait_for(lambda: sent(mock, "slot_skin", n0))
    got = sent(mock, "slot_skin", n0)[0]
    assert got["deck"] == 0 and got["layer"] == 3 and got["column"] == 0 and isinstance(got["clip_id"], str)
    assert wait_for(lambda: slot_of(mock, 3, 0).skin is not None)
    page.wait_for_function("!document.querySelector('.p-clip .skinrow').textContent.includes('none')", timeout=8000)
    # Clear takes it off
    n1 = len(mock.log)
    page.locator(".p-clip .skinrow .btn", has_text="Clear").click()
    assert wait_for(lambda: sent(mock, "slot_skin", n1) and sent(mock, "slot_skin", n1)[0]["clip_id"] is None)
    assert wait_for(lambda: slot_of(mock, 3, 0).skin is None)
    # a drag from the Library onto the skin row
    n2 = len(mock.log)
    drag_to(card, page.locator(".p-clip .skinrow"))
    assert wait_for(lambda: sent(mock, "slot_skin", n2))
    assert not bad, bad
    page.close()


def test_browser_a_3d_model_gets_more_models_in_its_scene_and_loses_them(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator("#browser [role=tab]", has_text="Sources").click()
    page.locator(".modellist .modelrow").first.wait_for()
    cell_at(page, 3, 0).click()
    page.locator('.modelrow[data-model="lattice"]').click()
    assert wait_for(lambda: slot_of(mock, 3, 0) is not None and slot_of(mock, 3, 0).clip_id == "model:lattice")
    row = page.wait_for_selector(".p-clip .scenerow", timeout=8000)
    assert "alone" in row.inner_text()
    # the cell is filled, so tapping another model arms it; Add the tapped model puts it into the scene
    page.locator('.modelrow[data-model="temple"]').click()
    n0 = len(mock.log)
    page.locator(".p-clip .scenerow .btn", has_text="Add the tapped model").click()
    assert wait_for(lambda: sent(mock, "slot_scene", n0))
    got = sent(mock, "slot_scene", n0)[0]
    assert (got["deck"], got["layer"], got["column"], got["models"]) == (0, 3, 0, ["temple"])
    assert wait_for(lambda: slot_of(mock, 3, 0).scene == ["model:temple"])
    page.wait_for_function("document.querySelector('.p-clip .scenerow').textContent.includes('temple')", timeout=8000)
    # a drag of a model onto the row adds it too
    n1 = len(mock.log)
    drag_to(page.locator('.modelrow[data-model="lattice"]'), page.locator(".p-clip .scenerow"))
    assert wait_for(lambda: sent(mock, "slot_scene", n1) and sent(mock, "slot_scene", n1)[0]["models"] == ["temple", "lattice"])
    assert wait_for(lambda: slot_of(mock, 3, 0).scene == ["model:temple", "model:lattice"])
    page.wait_for_function("document.querySelectorAll('.p-clip .scenerow .scenechip').length === 2", timeout=8000)
    # the x on a member takes it out
    n2 = len(mock.log)
    page.locator(".p-clip .scenerow .scenechip").first.locator(".btn").click()
    assert wait_for(lambda: sent(mock, "slot_scene", n2) and sent(mock, "slot_scene", n2)[0]["models"] == ["lattice"])
    assert wait_for(lambda: slot_of(mock, 3, 0).scene == ["model:lattice"])
    # Clear takes them all off
    page.wait_for_function("document.querySelectorAll('.p-clip .scenerow .scenechip').length === 1", timeout=8000)
    n3 = len(mock.log)
    page.locator(".p-clip .scenerow .btn", has_text="Clear").click()
    assert wait_for(lambda: sent(mock, "slot_scene", n3) and sent(mock, "slot_scene", n3)[0]["models"] == [])
    assert wait_for(lambda: slot_of(mock, 3, 0).scene is None)
    assert not bad, bad
    page.close()


def test_browser_depth_selection_controls_and_the_no_depth_map_note(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.submit(dict(cmd="fx_add", target="clip/0/0/0", type="blur"))
    mock.submit(dict(cmd="fx_add", target="comp", type="glow"))
    page, bad = open_panel(browser, d["url"])
    select_cell(page, 0, 0)
    fx = page.locator(".p-clip .fx").first
    fx.wait_for()
    applies = fx.locator(".selblock select")
    assert "depth" in applies.locator("option").evaluate_all("(o) => o.map((x) => x.value)")
    n0 = len(mock.log)
    applies.select_option("depth")
    assert wait_for(lambda: [c for c in sent(mock, "fx_select", n0) if c.get("kind") == "depth" and c.get("target") == "clip/0/0/0"])
    for ctl in ("near", "far", "soft", "invert"):
        page.wait_for_selector(f'.p-clip .ctl[data-path="clip/0/0/0/fx/0/sel/{ctl}"]', timeout=8000)
    note = page.locator(".p-clip .depthnote")
    assert "depth map" in note.inner_text()
    assert "warn" not in (note.get_attribute("class") or "")
    # the back end reports that this clip has no map: the note says the whole picture is used
    cid = slot_of(mock, 0, 0).clip_id
    mock.health["depth_issues"] = [dict(clip_id=cid, reason="no depth map")]
    page.wait_for_selector(".p-clip .depthnote.warn", timeout=5000)
    assert "whole picture" in page.locator(".p-clip .depthnote").inner_text()
    mock.health["depth_issues"] = []
    page.wait_for_selector(".p-clip .depthnote:not(.warn)", timeout=5000)
    # the output chain has no clip, so it does not offer a depth slice
    page.locator('button[data-ui="outfx.toggle"]').click()
    page.locator(".outfx .fx").first.wait_for()
    assert "depth" not in page.locator(".outfx .selblock select").first.locator("option").evaluate_all("(o) => o.map((x) => x.value)")
    assert not bad, bad
    page.close()


def test_browser_sound_sheet_offers_transition_as_a_source(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator('.p-layer .ctl[data-path="layer/0/opacity"] .btn.sound').click()
    page.wait_for_selector(".drv-sheet")
    add = page.locator(".drv-add").get_by_role("button", name="Transition", exact=True)
    assert "transition" in (add.get_attribute("title") or "").lower()
    n0 = len(mock.log)
    add.click()
    assert wait_for(lambda: sent(mock, "driver_add", n0))
    spec = sent(mock, "driver_add", n0)[0]["spec"]
    assert spec["kind"] == "transition" and spec["source"] == "layer" and spec["shape"] == "peak", spec
    card = page.locator(".drv-card").first
    card.wait_for()
    src = card.get_by_label("Follows")
    assert src.locator("option").evaluate_all("(o) => o.map((x) => x.value)") == ["layer", "comp"]
    assert (src.get_attribute("title") or "").strip()
    src.select_option("comp")
    assert wait_for(lambda: [c for c in sent(mock, "driver_update", n0) if c["spec"].get("source") == "comp"])
    card.get_by_label("Shape", exact=True).select_option("ramp")
    assert wait_for(lambda: [c for c in sent(mock, "driver_update", n0) if c["spec"].get("shape") == "ramp"])
    assert wait_for(lambda: mock.comp.layers[0].bank.to_json()["opacity"]["drivers"][0].get("shape") == "ramp")
    assert not bad, bad
    page.close()


@pytest.mark.parametrize("size", [(1440, 900), (1280, 720)])
def test_browser_tempo_pause_and_resume_next_to_tap(browser, fresh, size):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"], size=size)
    tap = page.locator('[data-ui="midbar.tap"]')
    pause = page.locator('button[data-ui="midbar.pause"]')
    tb, pb = tap.bounding_box(), pause.bounding_box()
    assert abs(tb["y"] - pb["y"]) < 4 and 0 < pb["x"] - (tb["x"] + tb["width"]) < 12, (tb, pb)       # right after TAP
    assert pb["width"] >= 34 and pb["height"] >= 34
    assert pause.get_attribute("aria-label") == "Pause the beat" and (pause.get_attribute("title") or "").strip()
    n0 = len(mock.log)
    pause.click()
    assert wait_for(lambda: sent(mock, "tempo_pause", n0))
    page.wait_for_selector('button[data-ui="midbar.pause"].on[aria-label="Resume the beat"]', timeout=5000)
    page.wait_for_selector(".vital .tempo.paused", timeout=5000)
    b0 = mock.beat
    page.wait_for_timeout(400)
    assert mock.beat == b0, "the mock's beat holds while paused"
    pause.click()
    assert wait_for(lambda: sent(mock, "tempo_resume", n0))
    page.wait_for_selector('button[data-ui="midbar.pause"]:not(.on)[aria-label="Pause the beat"]', timeout=5000)
    page.wait_for_selector(".vital .tempo:not(.paused)", timeout=5000)
    r = page.evaluate("""() => { const m = document.querySelector('#midbar'); return { h: m.getBoundingClientRect().height, over: m.scrollWidth - m.clientWidth }; }""")
    assert r["h"] <= 112 and r["over"] <= 1, r
    assert not bad, bad
    page.close()


def test_browser_setup_sheet_flash_limiter_is_not_forced_by_a_pilot_unless_the_auto_setting_is_on(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator('button[data-ui="setup.open"]').click()
    sheet = page.locator(".setup-sheet[role=region]")
    sheet.wait_for()
    note = sheet.locator(".flash-forced")
    auto = sheet.locator('button[aria-label="Flash limiter for automatic performers"]')
    assert note.is_hidden() and auto.get_attribute("aria-pressed") == "false"
    assert "automatic performer" in (auto.get_attribute("title") or "")
    mock.submit(dict(cmd="showpilot", on=True))                     # the default: a pilot playing forces nothing
    page.wait_for_timeout(600)
    assert note.is_hidden() and mock._flash_limit_state() == dict(on=False, setting=False, auto=False, by="showpilot")
    mock.submit(dict(cmd="showpilot", on=False))
    n0 = len(mock.log)
    auto.click()                                                    # a settings command (the operator's own)
    assert wait_for(lambda: [c for c in sent(mock, "settings", n0) if c == {"cmd": "settings", "flash_limit_auto": True}])
    assert wait_for(lambda: mock.flash_limit_auto is True)
    page.wait_for_selector('.setup-sheet button[aria-label="Flash limiter for automatic performers"][aria-pressed="true"]', timeout=5000)
    mock.submit(dict(cmd="showpilot", on=True))
    note.wait_for(state="visible", timeout=5000)
    assert "on while the Full show plays" in note.inner_text()
    assert sheet.locator('button[aria-label="Flash limiter"]').get_attribute("aria-pressed") == "false"   # the switch is yours
    assert mock.flash_limit is False
    mock.submit(dict(cmd="showpilot", on=False))
    note.wait_for(state="hidden", timeout=5000)
    auto.click()
    assert wait_for(lambda: mock.flash_limit_auto is False)
    assert not bad, bad


def test_browser_setup_sheet_flash_limiter_switch(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator('button[data-ui="setup.open"]').click()
    sheet = page.locator(".setup-sheet[role=region]")
    sheet.wait_for()
    sw = sheet.locator('button[aria-label="Flash limiter"]')
    assert sw.get_attribute("aria-pressed") == "false"
    tip = (sw.get_attribute("title") or "").lower()
    assert "three" in tip and "off" in tip and "flash" in tip, tip
    n0 = len(mock.log)
    sw.click()
    assert wait_for(lambda: [c for c in sent(mock, "settings", n0) if c == {"cmd": "settings", "flash_limit": True}])
    assert wait_for(lambda: mock.flash_limit is True)
    page.wait_for_selector('.setup-sheet button[aria-label="Flash limiter"][aria-pressed="true"]', timeout=5000)
    sw.click()
    assert wait_for(lambda: mock.flash_limit is False)
    page.wait_for_selector('.setup-sheet button[aria-label="Flash limiter"][aria-pressed="false"]', timeout=5000)
    # another client switches it: the switch follows the live packet
    mock.submit(dict(cmd="settings", flash_limit=True))
    page.wait_for_selector('.setup-sheet button[aria-label="Flash limiter"][aria-pressed="true"]', timeout=5000)
    page.keyboard.press("Escape")
    page.wait_for_selector(".setup-sheet", state="detached", timeout=3000)
    n1 = len(mock.log)
    page.keyboard.press("Escape")                       # with the sheet gone, Escape cancels the cue again
    assert wait_for(lambda: sent(mock, "cancel", n1))
    assert not bad, bad
    page.close()


def test_browser_sound_sheet_breath_driver_fields(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator('.p-layer .ctl[data-path="layer/0/opacity"] .btn.sound').click()
    page.wait_for_selector(".drv-sheet")
    add = page.locator(".drv-add").get_by_role("button", name="Breath", exact=True)
    assert "breath" in (add.get_attribute("title") or "").lower()
    n0 = len(mock.log)
    add.click()
    assert wait_for(lambda: sent(mock, "driver_add", n0))
    assert sent(mock, "driver_add", n0)[0]["spec"]["kind"] == "breath"
    card = page.locator(".drv-card").first
    card.wait_for()
    labels = ["Strength", "Ignore quiet sound", "Weight (seconds)", "Bounce", "Slow exhale", "Wander", "Wander time (seconds)", "Wander pattern"]
    for lab in labels:
        inp = card.locator(f'input[type=range][aria-label="{lab}"]')
        assert inp.count() == 1, lab
        assert (inp.get_attribute("title") or "").strip() and "drag to change" not in inp.get_attribute("title"), lab
    src = card.get_by_label("Listens to")
    assert "low" in src.locator("option").evaluate_all("(o) => o.map((x) => x.value)") and (src.get_attribute("title") or "").strip()
    # the ranges are the back end's (stage/drivers.py validate)
    rng = {lab: card.locator(f'input[type=range][aria-label="{lab}"]').evaluate("(e) => [Number(e.min), Number(e.max)]") for lab in labels}
    assert rng["Weight (seconds)"] == [0.1, 4] and rng["Slow exhale"] == [1, 8] and rng["Wander time (seconds)"] == [4, 120] and rng["Strength"] == [0, 8], rng
    card.locator('input[type=range][aria-label="Slow exhale"]').fill("4")
    assert wait_for(lambda: [c for c in sent(mock, "driver_update", n0) if abs(c["spec"].get("exhale", 0) - 4) < 0.05])
    card.locator('input[type=range][aria-label="Wander time (seconds)"]').fill("60")
    assert wait_for(lambda: [c for c in sent(mock, "driver_update", n0) if abs(c["spec"].get("drift_s", 0) - 60) < 0.5])
    src.select_option("mid")
    assert wait_for(lambda: mock.comp.layers[0].bank.to_json()["opacity"]["drivers"][0]["source"] == "mid")
    drv = mock.comp.layers[0].bank.to_json()["opacity"]["drivers"][0]
    assert abs(drv["exhale"] - 4) < 0.05 and abs(drv["drift_s"] - 60) < 0.5, drv
    assert not bad, bad
    page.close()


def test_browser_soup_is_offered_wherever_a_transition_is_chosen(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    vals = lambda loc: loc.locator("option").evaluate_all("(o) => o.map((x) => x.value)")       # noqa: E731
    assert "soup" in vals(page.locator('#midbar [data-ui="midbar.transition"] select'))
    page.locator("details[data-fold=transition] summary").click()
    assert "soup" in vals(page.locator('details[data-fold=transition] select').first)
    select_cell(page, 0, 0)
    open_fold(page, "playback")
    assert "soup" in vals(page.locator('details[data-nfold="playback"]').get_by_label("Transition, this clip"))
    assert not bad, bad
    page.close()


def test_browser_setup_sheet_outputs_card(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator('button[data-ui="setup.open"]').click()
    card = page.locator('.setup-card[aria-label="Outputs"]')
    card.wait_for()
    rows = card.locator(".out-row")
    assert rows.count() == 1 and rows.first.get_by_role("button", name="Remove").count() == 0     # the main window stays
    n0 = len(mock.log)
    card.get_by_role("button", name="Add output").click()
    assert wait_for(lambda: sent(mock, "output_add", n0))
    page.wait_for_function("document.querySelectorAll('.setup-card[aria-label=\"Outputs\"] .out-row').length === 2", timeout=5000)
    page.wait_for_selector('.setup-card[aria-label="Outputs"] .out-notice.next', timeout=5000)
    assert "next start" in card.locator(".out-notice").inner_text().lower()
    row = rows.nth(1)
    row.get_by_label("Name of output 2").fill("Left wall")
    row.get_by_label("Name of output 2").press("Enter")
    assert wait_for(lambda: [c for c in sent(mock, "output_set", n0) if c == {"cmd": "output_set", "index": 1, "name": "Left wall"}])
    row.get_by_label("Mode of output 2").select_option("fullscreen")
    assert wait_for(lambda: [c for c in sent(mock, "output_set", n0) if c.get("mode") == "fullscreen" and c["index"] == 1])
    row.get_by_label("Display of output 2").fill("1")
    row.get_by_label("Display of output 2").press("Enter")
    assert wait_for(lambda: [c for c in sent(mock, "output_set", n0) if c.get("display") == 1 and c["index"] == 1])
    row.get_by_label("Width of output 2").fill("1280")
    row.get_by_label("Height of output 2").fill("800")
    row.get_by_label("Height of output 2").press("Enter")
    assert wait_for(lambda: [c for c in sent(mock, "output_set", n0) if c.get("size") == [1280, 800] and c["index"] == 1])
    assert wait_for(lambda: mock.outputs.config()[1] == {"name": "Left wall", "display": 1, "mode": "fullscreen", "size": [1280, 800]})
    # two projectors side by side
    span = card.locator(".out-span")
    span.get_by_label("Overlap").fill("10")
    n1 = len(mock.log)
    span.get_by_role("button", name="Span the picture").click()
    assert wait_for(lambda: sent(mock, "output_span", n1))
    c = sent(mock, "output_span", n1)[0]
    assert c["unit"] == "pct" and abs(c["overlap"] - 10) < 0.01 and c["outputs"] == 2, c
    page.wait_for_function("document.querySelector('.setup-card[aria-label=\"Outputs\"] .out-program').textContent.includes('next start')", timeout=5000)
    # removing an output asks first (its mapping goes with it)
    n2 = len(mock.log)
    rows.nth(1).get_by_role("button", name="Remove").click()
    page.wait_for_selector(".dlg")
    assert not sent(mock, "output_remove", n2)
    dialog_ok(page)
    assert wait_for(lambda: [c for c in sent(mock, "output_remove", n2) if c == {"cmd": "output_remove", "index": 1}])
    page.wait_for_function("document.querySelectorAll('.setup-card[aria-label=\"Outputs\"] .out-row').length === 1", timeout=5000)
    for el in card.locator("input, select, button").all():
        assert (el.get_attribute("title") or "").strip(), el.evaluate("(e) => e.outerHTML.slice(0, 120)")
    assert not bad, bad
    page.close()


def test_browser_setup_sheet_spout_output(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator('button[data-ui="setup.open"]').click()
    part = page.locator('.setup-card[aria-label="Outputs"] .out-spout')
    part.wait_for()
    state = "document.querySelector('.out-spout-state').textContent"
    page.wait_for_function(state + " === 'Off.'", timeout=5000)
    n0 = len(mock.log)
    part.get_by_role("button", name="Send over Spout").click()
    assert wait_for(lambda: [c for c in sent(mock, "spout_out", n0) if c == {"cmd": "spout_out", "enabled": True}])
    page.wait_for_selector('.out-spout button[aria-pressed="true"]', timeout=5000)
    mock.spout_out.status = dict(state="sending", sent_as="EntheoLoom Stage", size=[1280, 720], message=None)
    page.wait_for_function(state + ".includes('1280 x 720')", timeout=5000)
    part.get_by_label("Spout name").fill("Wall")
    part.get_by_label("Spout name").press("Enter")
    assert wait_for(lambda: mock.spout_out.config()["name"] == "Wall")
    mock.spout_out.status = dict(state="sending", sent_as="Wall 2", size=[1280, 720], message=None)
    page.wait_for_function(state + ".includes('already uses')", timeout=5000)
    part.get_by_label("Picture to send").select_option("mapped")
    assert wait_for(lambda: mock.spout_out.config()["picture"] == "mapped")
    mock.spout_out.status = dict(state="unavailable", sent_as=None, size=None, message="Spout works on Windows only")
    page.wait_for_function(state + " === 'Not available: Spout works on Windows only.'", timeout=5000)
    n1 = len(mock.log)
    part.get_by_label("Spout name").fill("")
    part.get_by_label("Spout name").press("Enter")
    page.wait_for_timeout(300)
    assert not sent(mock, "spout_out", n1), "an empty name is not sent"
    part.get_by_role("button", name="Send over Spout").click()
    assert wait_for(lambda: mock.spout_out.config()["enabled"] is False)
    assert not bad, bad
    page.close()


@pytest.mark.parametrize("size", [(1440, 900), (390, 844)])
def test_browser_ableton_link_switch_state_and_notice(browser, fresh, size):
    d = fresh()
    mock = d["mock"]
    phone = size[0] < 600
    if phone:                                    # open_panel waits for the grid, which the phone page does not show
        page, bad = browser.new_page(viewport=dict(width=size[0], height=size[1])), []
        page.on("pageerror", lambda e: bad.append(str(e)))
        page.goto(d["url"] + "&phone=1")
    else:
        page, bad = open_panel(browser, d["url"], size=size)
    if phone:
        page.locator("summary", has_text="Tempo & Sound").click()
        part = page.locator(".phone-acc .linkpart")
    else:
        page.locator('button[data-ui="midbar.link"]').click()
        part = page.locator(".popover .linkpart")
    part.wait_for()
    assert "for everybody" in part.inner_text() and "can see that Stage joined" in part.inner_text()
    sw = part.get_by_role("button", name="Ableton Link", exact=True)
    assert sw.inner_text() == "Off" and not part.get_by_text("Bar 1 now").is_visible()
    n0 = len(mock.log)
    sw.click()
    assert wait_for(lambda: [c for c in sent(mock, "link", n0) if c == {"cmd": "link", "enabled": True}])
    page.wait_for_function("[...document.querySelectorAll('.linkpart button.setup-switch.on')].length >= 1", timeout=5000)
    mock.link_shown = dict(state="together", peers=2, tempo=124.0, in_time=True, leads="link", text="In time: 2 others, 124.0 BPM.",
                           notice=dict(n=1, text="Ableton Link: in a session with 2 others at 124.0 BPM."))
    part.locator(".link-state.good", has_text="2 others").wait_for(timeout=5000)
    if not phone:
        page.wait_for_selector('button[data-ui="midbar.link"].good:has-text("LINK 2")', timeout=5000)
        page.get_by_text("in a session with 2 others").first.wait_for(timeout=5000)
    part.get_by_text("Bar 1 now").click()
    page.get_by_role("button", name="Set bar 1 for everybody").click()
    assert wait_for(lambda: [c for c in sent(mock, "link", n0) if c == {"cmd": "link", "op": "bar1"}])
    assert not bad, bad
    page.close()


def test_browser_setup_sheet_lights_card(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator('button[data-ui="setup.open"]').click()
    card = page.locator('.setup-card[aria-label="Lights"]')
    card.wait_for()
    api = lambda: mock.lights.api()                                                 # noqa: E731
    assert card.locator('button[aria-label="Send to the lights"]').get_attribute("aria-pressed") == "false"
    card.get_by_label("How many").fill("3")
    card.get_by_label("Add fixture").click()
    assert wait_for(lambda: [f["address"] for f in api()["fixtures"]] == [1, 4, 7])
    card.locator(".lt-tile").nth(2).wait_for()
    # the preview lives with nothing sent: the lamps take the made-up picture's colours and show their channels
    page.wait_for_function("[...document.querySelectorAll('.lt-dmx')].every((e) => /[1-9]/.test(e.textContent))", timeout=5000)
    assert mock.lights.packet()["sent"] == 0 and not mock.lights.on()
    # the editor changes the selected fixture; an address that is taken is refused with a reason and nothing changes
    card.locator(".lt-tile").nth(1).click()
    card.get_by_label("Colour from").select_option("colour")
    assert wait_for(lambda: api()["fixtures"][1]["follow"] == "colour")
    page.wait_for_selector('.setup-card[aria-label="Lights"] input[type="color"]')
    card.get_by_label("Channel", exact=True).fill("2")
    card.get_by_label("Channel", exact=True).press("Enter")
    assert wait_for(lambda: any("share channel" in e["error"] for e in mock.live["errors"]))
    assert api()["fixtures"][1]["address"] == 4
    card.get_by_label("Brightness moves with").select_option("kick")
    assert wait_for(lambda: (api()["fixtures"][1]["by"] or {}).get("source") == "kick" and api()["fixtures"][1]["by"]["depth"] == 0.5)
    # a strip has pixels and a line, and no strobe is ever set by itself
    card.get_by_label("Fixture type").select_option("strip")
    n0 = len(mock.log)
    page.wait_for_timeout(450)                    # Add ignores a second press within 400 ms (a double tap); a quick machine got here sooner
    card.get_by_label("Add fixture").click()
    assert wait_for(lambda: len(api()["fixtures"]) == 4), (sent(mock, "lights", n0), mock.live["errors"][-2:], page.locator(".toast").all_inner_texts())
    try:
        page.wait_for_selector(".lt-tile canvas.lt-pixels", timeout=15000)
    except Exception:
        raise AssertionError(([f["type"] for f in api()["fixtures"]], card.locator(".lt-list").inner_html()[:1500], bad)) from None
    assert all(f["strobe"] == 0 for f in api()["fixtures"])
    card.locator('button[aria-label="Lights blackout"]').click()
    page.wait_for_function("[...document.querySelectorAll('.lt-dmx')].slice(0, 3).every((e) => /^[0 ]+$/.test(e.textContent))", timeout=5000)
    card.locator('button[aria-label="Lights blackout"]').click()
    # sending to everyone is a choice of its own, with a warning
    assert card.locator(".osc-warn").first.is_hidden()
    card.get_by_label("Protocol").select_option("sacn")
    assert wait_for(lambda: api()["config"]["protocol"] == "sacn" and api()["config"]["mode"] == "unicast")
    page.wait_for_function("[...document.querySelector('select[aria-label=\"Send to\"]').options].some((o) => o.value === 'multicast')", timeout=5000)
    card.get_by_label("Send to", exact=True).select_option("multicast")
    page.wait_for_selector('.setup-card[aria-label="Lights"] .osc-warn', state="visible", timeout=5000)
    card.locator(".lt-input summary").click()
    card.get_by_role("button", name="Add channel").click()
    assert wait_for(lambda: api()["input"]["maps"] == [dict(channel=1, to="comp/master")])
    card.get_by_label("Undo patch change").click()
    assert wait_for(lambda: len(api()["fixtures"]) == 3)
    page.wait_for_timeout(300)
    for el in card.locator("input, select, button").all():
        assert (el.get_attribute("title") or "").strip(), el.evaluate("(e) => e.outerHTML.slice(0, 120)")
    assert not bad, bad
    page.close()


def test_browser_setup_sheet_osc_card(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator('button[data-ui="setup.open"]').click()
    card = page.locator('.setup-card[aria-label="OSC"]')
    card.wait_for()
    n0 = len(mock.log)
    card.locator('button[aria-label="OSC in"]').click()
    assert wait_for(lambda: [c for c in sent(mock, "osc_settings", n0) if c == {"cmd": "osc_settings", "in_enabled": True}])
    page.wait_for_selector('.setup-card[aria-label="OSC"] button[aria-label="OSC in"][aria-pressed="true"]', timeout=5000)
    card.get_by_label("OSC in port").fill("9100")
    card.get_by_label("OSC in port").press("Enter")
    assert wait_for(lambda: (mock.dev_settings.get("osc") or {}).get("in_port") == 9100)
    assert card.locator(".osc-warn").is_hidden()
    card.get_by_label("Listen on").select_option("0.0.0.0")
    assert wait_for(lambda: (mock.dev_settings.get("osc") or {}).get("in_host") == "0.0.0.0")
    page.wait_for_selector('.setup-card[aria-label="OSC"] .osc-warn', state="visible", timeout=5000)
    assert "network" in card.locator(".osc-warn").inner_text().lower()
    mock.osc_in_state.update(listening=True, received=12, dropped=3, last_address="/stage/go")
    page.wait_for_function("document.querySelector('.setup-card[aria-label=\"OSC\"] .osc-in-stats').textContent.includes('12')", timeout=5000)
    stats = card.locator(".osc-in-stats").inner_text()
    assert "3" in stats and "/stage/go" in stats, stats
    card.locator('button[aria-label="OSC out"]').click()
    assert wait_for(lambda: (mock.dev_settings.get("osc") or {}).get("out_enabled") is True)
    card.get_by_label("OSC out host").fill("192.168.1.20")
    card.get_by_label("OSC out host").press("Enter")
    card.get_by_label("OSC out port").fill("9002")
    card.get_by_label("OSC out port").press("Enter")
    card.get_by_label("OSC out rate").fill("20")
    card.get_by_label("OSC out rate").press("Enter")
    assert wait_for(lambda: {k: (mock.dev_settings.get("osc") or {}).get(k) for k in ("out_host", "out_port", "out_rate")} == {"out_host": "192.168.1.20", "out_port": 9002, "out_rate": 20})
    # a bad port is not sent (the field says what is allowed)
    n1 = len(mock.log)
    card.get_by_label("OSC out port").fill("70000")
    card.get_by_label("OSC out port").press("Enter")
    page.wait_for_timeout(300)
    assert not [c for c in sent(mock, "osc_settings", n1) if c.get("out_port") == 70000]
    for el in card.locator("input, select, button").all():
        assert (el.get_attribute("title") or "").strip(), el.evaluate("(e) => e.outerHTML.slice(0, 120)")
    assert not bad, bad
    page.close()


def test_browser_a_clips_own_launch_step_applies_to_double_tap_and_go(browser, fresh):
    """A clip with its own launch step waits for that step when it is double-tapped or sent with GO from the panel,
    whatever the middle bar's Launch on says: the panel names no unit, the engine resolves clip, column, setting."""
    d = fresh()
    mock = d["mock"]
    mock.submit(dict(cmd="settings", launch_unit="beat"))
    mock.submit(dict(cmd="slot_opts", deck=0, layer=0, column=0, launch_unit="4bars"))
    mock.submit(dict(cmd="slot_opts", deck=0, layer=0, column=1, launch_unit="4bars"))   # for GO: a cell that is not playing
    page, bad = open_panel(browser, d["url"])
    cell = page.locator('.cell[data-l="0"][data-c="0"]').first
    if cell.count() == 0:
        cell = page.locator(".cell:not(.empty)").first
    n0 = len(mock.log)
    cell.dblclick()
    assert wait_for(lambda: sent(mock, "launch_cell", n0))
    c = sent(mock, "launch_cell", n0)[0]
    assert (c["layer"], c["column"]) == (0, 0) and "unit" not in c, c
    assert wait_for(lambda: any(p["unit"] == "4bars" for p in mock.transport.state()["pending_all"])), mock.transport.state()["pending_all"]
    mock.submit(dict(cmd="cancel"))
    page.wait_for_timeout(900)
    mock.submit(dict(cmd="cue_cell", deck=0, layer=0, column=1))
    page.wait_for_timeout(300)
    n1 = len(mock.log)
    page.locator("button.go").click()
    assert wait_for(lambda: sent(mock, "go", n1)) and "unit" not in sent(mock, "go", n1)[0]
    assert wait_for(lambda: any(p["unit"] == "4bars" for p in mock.transport.state()["pending_all"])), (mock.transport.state(), mock.log[n1:])
    assert bad == [], bad
    page.close()


def test_grid_can_cue_only_one_clip_and_take_a_layer_out_of_the_cue():
    js = (PANEL / "grid.js").read_text(encoding="utf-8")
    assert "cmd: 'cue_only'" in js and "e.altKey" in js and "'Cue only this clip'" in js
    assert "cmd: 'uncue'" in js and "'Take out of the cue'" in js and "stops on GO" in js
    api = (PANEL / "api.js").read_text(encoding="utf-8")
    assert "'cue_only'" in api and "'uncue'" in api          # performance commands: never refused while adjusting NEXT


def test_browser_add_gif_goes_through_the_image_sheet(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    choose(page, {"name": "Spiral Dance.GIF", "mimeType": "image/gif", "buffer": b"g" * 3000})
    sheet = page.locator(".imp-sheet")
    assert sheet.locator("input[aria-label='Name']").input_value() == "Spiral Dance"
    assert "animated GIF becomes a moving loop" in sheet.inner_text()
    start(page)
    assert wait_for(lambda: mock.import_log and mock.imports and mock.imports[-1]["state"] == "done")
    assert mock.import_log[-1]["filename"] == "Spiral Dance.GIF"
    assert not bad, bad
    page.close()




def test_browser_cue_only_and_uncue_from_the_grid(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    # put something live first: cue column 1 and launch it now
    page.locator(".colhead").first.click()
    page.keyboard.press("Space")                                    # GO
    page.wait_for_selector(".cell.playing", timeout=8000)
    filled = page.locator(".cell:not(.empty)")
    pick = None
    for i in range(filled.count()):
        c = filled.nth(i)
        if c.get_attribute("data-c") != "0":
            pick = c
            break
    assert pick is not None, "the demo show needs a clip outside column 1"
    layer, col = int(pick.get_attribute("data-l")), int(pick.get_attribute("data-c"))
    n0 = len(mock.log)
    pick.click(modifiers=["Alt"])                                   # Alt-tap: only this clip
    assert wait_for(lambda: any(c.get("cmd") == "cue_only" and c.get("layer") == layer and c.get("column") == col
                                for c in mock.log[n0:])), mock.log[n0:]
    assert not any(c.get("cmd") in ("cue_cell", "launch_cell") for c in mock.log[n0:])
    page.wait_for_function(f"document.querySelector(\".cell[data-l='{layer}'][data-c='{col}']\").classList.contains('cued')", timeout=5000)
    # every other layer that is playing says it stops on GO
    page.wait_for_function("[...document.querySelectorAll('.snow')].some((e) => e.textContent.includes('stops on GO'))", timeout=5000)
    # the menu offers both actions on a cued clip
    pick.click(button="right")
    menu = page.locator(".menu")
    assert menu.get_by_role("button", name="Cue only this clip").count() == 1
    assert menu.get_by_role("button", name="Take out of the cue").count() == 1
    page.keyboard.press("Escape")
    # a later tap on the cued clip takes it out of the cue (a quick second tap would launch it instead)
    page.wait_for_timeout(450)
    n1 = len(mock.log)
    pick.click()
    assert wait_for(lambda: any(c.get("cmd") == "uncue" and c.get("layer") == layer for c in mock.log[n1:])), mock.log[n1:]
    assert not any(c.get("cmd") == "launch_cell" for c in mock.log[n1:])
    page.wait_for_function(f"!document.querySelector(\".cell[data-l='{layer}'][data-c='{col}']\").classList.contains('cued')", timeout=5000)
    # and tapping it once more cues it again
    page.wait_for_timeout(450)
    n2 = len(mock.log)
    pick.click()
    assert wait_for(lambda: any(c.get("cmd") == "cue_cell" and c.get("layer") == layer for c in mock.log[n2:]))
    assert not bad, bad
    page.close()


def test_dev_server_applies_cue_only_and_uncue(dev):
    p = dev["port"]
    st, r = post(p, "/api/cmd", [dict(cmd="cue_only", deck=0, layer=0, column=0)])
    assert st == 200 and r["ok"]
    assert wait_for(lambda: gj(p, "/api/live")["transport"]["cued"].get("0") == [0, 0])
    post(p, "/api/cmd", [dict(cmd="uncue", layer=0)])
    assert wait_for(lambda: "0" not in gj(p, "/api/live")["transport"]["cued"])
    assert not [e for e in gj(p, "/api/live")["errors"] if e.get("cmd") in ("cue_only", "uncue")]


# ---------------------------------------------------------------- darkness warnings (darkness.js)

def test_darkness_module_is_the_one_place_that_judges_hidden_layers():
    dk = (PANEL / "darkness.js").read_text("utf-8")
    assert "export function mutedWhy" in dk and "export function outputWarning" in dk and "export function previewWarning" in dk
    grid = (PANEL / "grid.js").read_text("utf-8")
    assert "function mutedWhy" not in grid and "from './darkness.js'" in grid
    assert "from './darkness.js'" in (PANEL / "monitors.js").read_text("utf-8")
    assert "from './darkness.js'" in (PANEL / "midbar.js").read_text("utf-8")


def _out_warn(page):
    return page.evaluate("(() => { const w = document.querySelector('[data-ui=\"monitors.warn_output\"]'); return w && !w.hidden ? w.innerText : ''; })()")


def _prev_warn(page):
    return page.evaluate("(() => { const w = document.querySelector('[data-ui=\"monitors.warn_preview\"]'); return w && !w.hidden ? w.innerText : ''; })()")


def test_browser_master_at_zero_warns_on_output_and_one_tap_raises_it(browser, fresh):
    d = fresh()
    mock, port = d["mock"], d["port"]
    page, bad = open_panel(browser, d["url"])
    assert _out_warn(page) == ""
    post(port, "/api/cmd", [dict(cmd="set", path="comp/master", value=0.0)])
    page.wait_for_function("document.querySelector('[data-ui=\"monitors.warn_output\"]') && !document.querySelector('[data-ui=\"monitors.warn_output\"]').hidden", timeout=5000)
    assert "MASTER is at 0" in _out_warn(page)
    assert page.locator("[data-ui='midbar.master']").evaluate("e => e.classList.contains('master-down')")
    n0 = len(mock.log)
    page.locator("[data-ui='monitors.warn_output'] .mw-fix").click()
    assert wait_for(lambda: abs(master_base(mock) - 1.0) < 1e-6)
    assert [c for c in sent(mock, "set", n0) if c.get("path") == "comp/master" and c.get("value") == 1]
    page.wait_for_function("document.querySelector('[data-ui=\"monitors.warn_output\"]').hidden", timeout=5000)
    assert not page.locator("[data-ui='midbar.master']").evaluate("e => e.classList.contains('master-down')")
# ---------------------------------------------------------------- "Get starter loops" (entheoloom.starter from the panel)



def test_starter_button_is_wired_documented_and_routed():
    js = (PANEL / "browser.js").read_text("utf-8")
    assert "Get starter loops" in js and "/api/library/starter" in js
    assert "entheoloom starter" in js                                       # the offline message names the command line way
    assert "'Get starter loops'" in (PANEL / "help.js").read_text("utf-8")
    design = (ROOT / "stage" / "DESIGN.md").read_text("utf-8")
    assert "`GET /api/library/starter" in design and "`POST /api/library/starter" in design
    from stage import server as ss
    routes = ss.StageServer.routes(ss.StageServer.__new__(ss.StageServer))
    assert routes["/api/library/starter"][0] == "GET" and routes["/api/library/starter/start"][0] == "POST"


def test_dev_server_starter_routes(fresh):
    d = fresh()
    p, mock = d["port"], d["mock"]
    mock.starter_n, mock.starter_step = 3, 0.05
    s = gj(p, "/api/library/starter")
    assert s["state"] == "idle" and s["done"] == 0 and s["current"] is None
    m = gj(p, "/api/library/starter?manifest=1")
    assert m["clips"] == 3 and m["licence"] == "CC BY-SA 4.0" and m["mb"] > 0
    n0 = len(mock.clips)
    assert post(p, "/api/library/starter/start", {})[0] == 200
    assert post(p, "/api/library/starter/start", {})[0] == 409            # one job at a time
    assert wait_for(lambda: gj(p, "/api/library/starter")["state"] == "done", 5)
    s = gj(p, "/api/library/starter")
    assert s["done"] == s["total"] == 3 and len(s["installed"]) == 3 and len(mock.clips) == n0 + 3
    mock.starter_offline = True
    st, body, _ = get(p, "/api/library/starter?manifest=1")
    assert st == 502 and json.loads(body)["offline"] is True


def test_browser_empty_library_get_starter_loops(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.clips.clear()
    mock.starter_n, mock.starter_step = 4, 0.4
    page, bad = open_panel(browser, d["url"])
    note = page.locator("#browser .empty-note")
    page.wait_for_function("document.querySelector('#browser .empty-note') && document.querySelector('#browser .empty-note').innerText.includes('No clips in the library yet')", timeout=8000)
    big = note.get_by_role("button", name="Get starter loops")
    assert big.count() == 1 and big.is_visible()
    big.click()
    dlg = page.locator(".dlg")
    dlg.wait_for(timeout=5000)
    text = dlg.inner_text()
    assert "CC BY-SA 4.0" in text and "4 loops" in text and "Clips you already have are skipped" in text, text
    assert re.search(r"\d+(\.\d+)? (MB|GB)", text), text
    dlg.locator("[data-ok]").click()
    strip = page.locator(".starter")
    page.wait_for_function(r"document.querySelector('.starter') && /Downloading \d+ \/ 4: starter-/.test(document.querySelector('.starter').innerText)", timeout=6000)
    page.wait_for_function("document.querySelector('.starter').innerText.includes('Starter loops: 4 added')", timeout=10000)
    page.wait_for_function("document.querySelectorAll('#browser .lcard').length === 4", timeout=6000)
    assert "Get starter loops" not in page.locator("#browser .lib-grid").inner_text()
    hits = mock.hits["/api/library/starter"]
    page.wait_for_timeout(2500)
    assert mock.hits["/api/library/starter"] == hits, "polls only while a download runs"
    assert strip.is_visible()
    assert not bad, bad
    page.close()


def test_browser_a_quick_dip_of_the_master_does_not_flash_the_warning(browser, fresh):
    d = fresh()
    port = d["port"]
    page, bad = open_panel(browser, d["url"])
    post(port, "/api/cmd", [dict(cmd="set", path="comp/master", value=0.0)])
    page.wait_for_timeout(250)
    post(port, "/api/cmd", [dict(cmd="set", path="comp/master", value=0.8)])
    page.wait_for_timeout(900)
    assert _out_warn(page) == ""
    assert not bad, bad
    page.close()


def test_browser_blackout_warns_and_restore_turns_it_off(browser, fresh):
    d = fresh()
    mock, port = d["mock"], d["port"]
    post(port, "/api/cmd", [dict(cmd="set", path="comp/master", value=0.6)])
    page, bad = open_panel(browser, d["url"])
    black_button(page).click()
    page.wait_for_function("document.querySelector('button.black').textContent === 'RESTORE'", timeout=3000)
    page.wait_for_function("!document.querySelector('[data-ui=\"monitors.warn_output\"]').hidden", timeout=3000)
    assert "BLACKOUT is on" in _out_warn(page)
    n0 = len(mock.log)
    page.locator("[data-ui='monitors.warn_output'] .mw-fix").click()
    assert wait_for(lambda: sent(mock, "blackout", n0)) and sent(mock, "blackout", n0)[0]["op"] == "off"
    assert wait_for(lambda: abs(master_base(mock) - 0.6) < 1e-6)
    page.wait_for_function("document.querySelector('[data-ui=\"monitors.warn_output\"]').hidden", timeout=5000)
    assert not bad, bad
    page.close()


def test_browser_a_playing_clip_on_a_zero_opacity_layer_is_named_on_output(browser, fresh):
    d = fresh()
    port = d["port"]
    page, bad = open_panel(browser, d["url"])
    post(port, "/api/cmd", [dict(cmd="launch_cell", deck=0, layer=1, column=0, unit="now")])
    page.wait_for_selector('.cell[data-l="1"][data-c="0"].playing', timeout=8000)
    post(port, "/api/cmd", [dict(cmd="set", path="layer/1/opacity", value=0.0)])
    page.wait_for_function("!document.querySelector('[data-ui=\"monitors.warn_output\"]').hidden", timeout=5000)
    txt = _out_warn(page)
    assert "Layer 2" in txt and "0% opacity" in txt
    post(port, "/api/cmd", [dict(cmd="set", path="layer/1/opacity", value=1.0)])
    page.wait_for_function("document.querySelector('[data-ui=\"monitors.warn_output\"]').hidden", timeout=5000)
    assert not bad, bad
    page.close()


def test_browser_a_clip_cued_onto_a_hidden_layer_warns_on_preview_and_marks_the_cell(browser, fresh):
    d = fresh()
    port = d["port"]
    page, bad = open_panel(browser, d["url"])
    post(port, "/api/cmd", [dict(cmd="set", path="layer/2/opacity", value=0.0)])
    cell_at(page, 2, 1).click()
    page.wait_for_selector('.cell[data-l="2"][data-c="1"].cued.cue-hidden', timeout=5000)
    page.wait_for_function("!document.querySelector('[data-ui=\"monitors.warn_preview\"]').hidden", timeout=5000)
    assert "will not show after GO" in _prev_warn(page) and "Layer 3" in _prev_warn(page)
    assert "will not show" in cell_at(page, 2, 1).get_attribute("data-warn")
    # a cue on a visible layer brings no warning
    page.keyboard.press("Escape")
    post(port, "/api/cmd", [dict(cmd="set", path="layer/2/opacity", value=1.0)])
    page.wait_for_timeout(450)
    cell_at(page, 2, 1).click()
    page.wait_for_selector('.cell[data-l="2"][data-c="1"].cued', timeout=5000)
    page.wait_for_timeout(300)
    assert _prev_warn(page) == "" and not cell_at(page, 2, 1).evaluate("e => e.classList.contains('cue-hidden')")
    assert not bad, bad
    page.close()


def test_the_logo_is_in_the_panel_corner_and_the_tab_icon():
    html = (PANEL / "index.html").read_text("utf-8")
    assert 'src="/static/logo-96.png"' in html and 'alt="EntheoLoom"' in html
    assert 'rel="icon" type="image/png" href="/static/logo-64.png"' in html
    for n in ("logo-96.png", "logo-64.png"):
        assert (PANEL / n).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    pub = ROOT / "release" / "entheoloom"                           # the published tree has these at its root
    pub = pub if pub.is_dir() else ROOT
    readme = (pub / "README.md").read_text("utf-8")
    assert readme.lstrip().startswith("![EntheoLoom](docs/img/banner.jpg)")       # plain Markdown: the GitHub app drops HTML
    assert (pub / "docs" / "img" / "banner.jpg").is_file()


def test_dev_server_serves_the_logo(dev):
    rq = urllib.request.Request(f"http://127.0.0.1:{dev['port']}/static/logo-96.png?k={TOKEN}")
    with urllib.request.urlopen(rq) as r:
        assert r.headers["Content-Type"] == "image/png" and r.read()[:4] == b"\x89PNG"
def test_browser_starter_offline_says_how_to_get_them_and_filters_offer_the_button(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.starter_offline = True
    page, bad = open_panel(browser, d["url"])
    page.locator("#browser .lcard").first.wait_for(timeout=8000)           # a library with clips: the button is in Filters
    page.get_by_role("button", name="Filters: length and sort order").click()
    small = page.locator(".popover").get_by_role("button", name="Get starter loops")
    assert small.count() == 1
    small.click()
    page.wait_for_function("document.querySelector('.starter') && document.querySelector('.starter').innerText.includes('Could not reach the starter pack')", timeout=6000)
    text = page.locator(".starter").inner_text()
    assert "Check the internet connection" in text and "entheoloom starter" in text
    assert page.locator(".dlg").count() == 0
    assert [b for b in bad if "/api/library/starter" not in b] == [], bad
    page.close()


def test_browser_two_quick_taps_on_autopilot_turn_it_on_then_off(browser, fresh):
    # the button shows the new state at once; the second tap must follow what it shows, not the last live packet
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    ap = page.locator('button[data-ui="midbar.autopilot"]')
    n0 = len(mock.log)
    ap.click()
    ap.click()                                                     # before the live packet that says "on" can arrive
    assert wait_for(lambda: len(sent(mock, "autopilot", n0)) >= 2)
    assert [c.get("on") for c in sent(mock, "autopilot", n0)][:2] == [True, False]
    page.wait_for_selector('button[data-ui="midbar.autopilot"][aria-pressed="false"]', timeout=5000)
# ---------------------------------------------------------------- the Full show (DESIGN.md "Full show (show pilot)")

def test_full_show_panel_static():
    js = (PANEL / "showpilot.js").read_text("utf-8")
    main = (PANEL / "ai_view.js").read_text("utf-8")
    hlp = (PANEL / "help.js").read_text("utf-8")
    assert "from './showpilot.js'" in main and "showpilotButton()" in main
    assert "autopilotButton()" in main                      # the per-layer AUTOPILOT switch stays
    assert "cmd: 'showpilot'" in js and "data-ui': 'midbar.showpilot'" in js
    assert js.count("resume: true") == 1                    # only Hand back hands back: a setting change while paused does not
    for label in ("Full show", "Start or stop the full show", "Change the scene", "Take over again", "Let the AI set direction"):
        assert f"'{label}'" in js and f"'{label}':" in hlp, label
    for words in ("Calm", "Flow", "Peak", "Paused: you took the controls", "next scene in", "energy "):
        assert words in js, words
    assert "innerHTML" not in js


def test_dev_server_runs_the_full_show(fresh):
    d = fresh()
    mock = d["mock"]
    assert gj(d["port"], "/api/live")["showpilot"]["on"] is False
    post(d["port"], "/api/cmd", [dict(cmd="showpilot", on=True, style="peak", scene_bars=4)])
    assert wait_for(lambda: gj(d["port"], "/api/live")["showpilot"]["on"] is True)
    live = gj(d["port"], "/api/live")["showpilot"]
    assert live["style"] == "peak" and live["scene_bars"] == 4 and live["paused_by_operator"] is False
    post(d["port"], "/api/cmd", [dict(cmd="showpilot", on=True, style="loud")])
    assert wait_for(lambda: any(e["cmd"] == "showpilot" for e in gj(d["port"], "/api/live")["errors"]))


def test_browser_full_show_popover_start_style_pause_and_hand_back(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"], size=(1280, 720))
    fs = page.locator('button[data-ui="midbar.showpilot"]')
    ap = page.locator('button[data-ui="midbar.autopilot"]')
    assert fs.is_visible() and ap.is_visible() and fs.get_attribute("aria-pressed") == "false"
    assert "whole set" in (fs.get_attribute("title") or "")
    fs.click()
    pop = page.locator(".sp-pop")
    pop.wait_for()
    assert "off" in pop.locator(".sp-status").inner_text().lower()
    n0 = len(mock.log)
    pop.get_by_role("button", name="Start or stop the full show").click()
    assert wait_for(lambda: [c for c in sent(mock, "showpilot", n0) if c.get("on") is True])
    assert wait_for(lambda: mock.showpilot.on)
    page.wait_for_function("document.querySelector('.sp-status').textContent.startsWith('Full show: flow')", timeout=8000)
    page.wait_for_function("/next scene in \d+ bars?, energy \d\.\d\d/.test(document.querySelector('.sp-status').textContent)", timeout=8000)
    page.wait_for_selector('button[data-ui="midbar.showpilot"].on[aria-pressed="true"]', timeout=5000)
    assert ap.get_attribute("aria-pressed") == "false"              # the per-layer autopilot is a separate switch
    pop.get_by_role("button", name="Peak").click()
    assert wait_for(lambda: mock.showpilot.style == "peak")
    page.wait_for_selector('.sp-pop button[data-style="peak"][aria-pressed="true"]', timeout=5000)
    pop.get_by_label("Change the scene").select_option("4")
    assert wait_for(lambda: mock.showpilot.scene_bars == 4)
    pop.get_by_label("Take over again").select_option("16")
    assert wait_for(lambda: mock.showpilot.resume_after_bars == 16)
    pop.get_by_label("Let the AI set direction").check()
    assert wait_for(lambda: mock.showpilot.ai is True)
    assert mock.showpilot.flight is True and pop.get_by_label("Fly 3D models").is_checked()      # on unless switched off
    pop.get_by_label("Fly 3D models").uncheck()
    assert wait_for(lambda: mock.showpilot.flight is False)
    pop.get_by_label("Fly 3D models").check()
    assert wait_for(lambda: mock.showpilot.flight is True)
    assert wait_for(lambda: mock.transport.state()["playing"], secs=12)       # it launched a scene by itself
    # the operator touches a control: it pauses and says so
    post(d["port"], "/api/cmd", [dict(cmd="set", path="layer/0/opacity", value=0.7)])
    page.wait_for_function("document.querySelector('.sp-status').textContent.startsWith('Paused: you took the controls')", timeout=8000)
    assert "16 bars" in pop.locator(".sp-status").inner_text()
    page.wait_for_selector('button[data-ui="midbar.showpilot"].paused', timeout=5000)
    assert pop.get_by_role("button", name="Start or stop the full show").inner_text() == "Hand back"
    pop.get_by_role("button", name="Calm").click()                  # a setting change while paused does not hand back
    assert wait_for(lambda: mock.showpilot.style == "calm")
    pop.get_by_label("Change the scene").select_option("8")
    assert wait_for(lambda: mock.showpilot.scene_bars == 8)
    assert mock.showpilot.on and mock.showpilot.paused and mock.showpilot.style == "calm"   # and two quick changes both hold
    assert pop.get_by_role("button", name="Start or stop the full show").inner_text() == "Hand back"
    n2 = len(mock.log)
    pop.get_by_role("button", name="Start or stop the full show").click()
    assert wait_for(lambda: mock.showpilot.on and not mock.showpilot.paused)
    assert [c for c in sent(mock, "showpilot", n2) if c.get("resume") is True]
    page.wait_for_function("document.querySelector('.sp-status').textContent.startsWith('Full show: calm')", timeout=8000)
    # Stop
    n1 = len(mock.log)
    pop.get_by_role("button", name="Start or stop the full show").click()
    assert wait_for(lambda: [c for c in sent(mock, "showpilot", n1) if c.get("on") is False])
    assert wait_for(lambda: not mock.showpilot.on)
    page.wait_for_selector('button[data-ui="midbar.showpilot"][aria-pressed="false"]', timeout=5000)
    # every control in the popover has a tooltip
    bare = page.evaluate("""() => [...document.querySelectorAll('.sp-pop button, .sp-pop input, .sp-pop select')]
        .filter((e) => !(e.closest('[title]') && e.closest('[title]').getAttribute('title').trim())).map((e) => e.outerHTML.slice(0, 60))""")
    assert not bare, bare
    assert not bad, bad
    page.close()


# ---------------------------------------------------------------- senses: voice and room sources, the Senses card (stage.senses)

def test_mock_carries_voice_room_and_lyrics_like_the_engine(fresh):
    from stage import drivers as dr
    from stage import senses as sn
    d = fresh()
    mock = d["mock"]
    meta = json.loads(get(d["port"], "/api/meta")[1])
    assert meta["drivers"]["audio_sources"] == list(dr.AUDIO_SOURCES) and "voice" in dr.AUDIO_SOURCES and "room.motion" in dr.AUDIO_SOURCES
    assert "voice_start" in meta["drivers"]["trigger_sources"]
    assert wait_for(lambda: mock.live and "room" in mock.live)
    live = mock.live
    assert live["settings"]["senses"] == sn.DEFAULTS
    assert live["room"]["on"] is False and live["room"]["motion"] == 0.0 and live["lyrics"] == dict(on=False, status="off", detail="", lines=[])
    assert isinstance(live["audio"]["voice_on"], bool) and 0.0 <= live["audio"]["voice"] <= 1.0 and live["audio"]["voice_status"]["state"] == "ready"
    mock.submit(dict(cmd="slot_from_source", deck=0, layer=0, column=7, source_id="live:camera:0"))
    assert wait_for(lambda: mock.live["room"]["on"] is True and mock.live["room"]["motion"] > 0.0)
    n = len(mock.live["errors"])
    mock.submit(dict(cmd="settings", senses=dict(lyrics=True)))
    assert wait_for(lambda: mock.live["lyrics"]["on"] is True and len(mock.live["lyrics"]["lines"]) == 2)
    mock.submit(dict(cmd="settings", senses=dict(room=False)))
    assert wait_for(lambda: mock.live["room"]["on"] is False and mock.live["room"]["enabled"] is False)
    assert mock.live["settings"]["senses"] == dict(voice=True, lyrics=True, room=False, pose=False, share_lyrics=False)
    for bad in (dict(), dict(lyrics=1), dict(nope=True)):
        mock.submit(dict(cmd="settings", senses=bad))
    assert wait_for(lambda: len(mock.live["errors"]) >= min(8, n + 3))
    assert mock.live["settings"]["senses"] == dict(voice=True, lyrics=True, room=False, pose=False, share_lyrics=False)


def test_browser_sound_sheet_offers_voice_and_the_room_group_only_with_a_camera(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator('.p-layer .ctl[data-path="layer/0/opacity"] .btn.sound').click()
    page.wait_for_selector(".drv-sheet")
    n0 = len(mock.log)
    page.locator(".drv-add").get_by_role("button", name="Sound band", exact=True).click()
    assert wait_for(lambda: sent(mock, "driver_add", n0))
    card = page.locator(".drv-card").first
    card.wait_for()
    src = card.get_by_label("Listens to")
    groups = lambda: src.locator("optgroup").evaluate_all("(g) => g.map((x) => [x.label, Array.from(x.children).map((o) => [o.value, o.textContent])])")   # noqa: E731
    g = dict(groups())
    assert list(g) == ["Sound", "Voice"], g                                     # no camera plays: the Room group is not offered
    assert g["Voice"] == [["voice", "Voice (singing or speech)"]] and ["low", "Low"] in g["Sound"]
    hint = card.locator('[data-ui="drv.room_hint"]')
    assert "Room (camera)" in hint.inner_text() and "Look for cameras" in hint.inner_text() and "no frame is kept" in hint.inner_text()
    src.select_option("voice")
    assert wait_for(lambda: mock.comp.layers[0].bank.to_json()["opacity"]["drivers"][0]["source"] == "voice")
    helped = card.locator('[data-ui="drv.source_help"]')
    helped.wait_for()
    assert "sings or speaks" in helped.inner_text()
    page.locator(".drv-sheet").get_by_role("button", name="Done").click()
    page.wait_for_selector(".drv-sheet", state="detached")
    # a camera source goes into the grid: the room has something to see
    mock.submit(dict(cmd="slot_from_source", deck=0, layer=0, column=7, source_id="live:camera:0"))
    assert wait_for(lambda: mock.live["room"]["on"] is True)
    page.wait_for_timeout(400)
    page.locator('.p-layer .ctl[data-path="layer/0/opacity"] .btn.sound').click()
    page.wait_for_selector(".drv-sheet")
    card = page.locator(".drv-card").first
    src = card.get_by_label("Listens to")
    g = dict(groups())
    assert list(g) == ["Sound", "Voice", "Room (camera)"], g
    words = dict(g["Room (camera)"])
    assert words["room.motion"] == "Room: movement" and words["room.crowd"] == "Room: crowd energy" and words["room.x"] == "Room: movement left-right"
    assert set(words) == {"room.motion", "room.crowd", "room.x", "room.y", "room.sway", "room.hands"}
    assert card.locator('[data-ui="drv.room_hint"]').count() == 0
    src.select_option("room.motion")
    assert wait_for(lambda: mock.comp.layers[0].bank.to_json()["opacity"]["drivers"][0]["source"] == "room.motion")
    assert "camera picture" in card.locator('[data-ui="drv.source_help"]').inner_text()
    assert wait_for(lambda: (mock.live["meters"].get("layer/0/opacity") or [0])[0] > 0.05)       # the control follows the room
    # a hit can fire when singing starts
    n1 = len(mock.log)
    page.locator(".drv-add").get_by_role("button", name="Hit", exact=True).click()
    assert wait_for(lambda: sent(mock, "driver_add", n1))
    page.locator(".drv-card").nth(1).wait_for(timeout=8000)
    fires = page.locator(".drv-card").nth(1).get_by_label("Fires on")
    assert ["voice_start", "Singing starts"] in fires.locator("option").evaluate_all("(o) => o.map((x) => [x.value, x.textContent])")
    fires.select_option("voice_start")
    assert wait_for(lambda: mock.comp.layers[0].bank.to_json()["opacity"]["drivers"][1]["source"] == "voice_start")
    assert not bad, bad
    page.close()


@pytest.mark.parametrize("size", [(1440, 900), (1280, 720)])
def test_browser_setup_sheet_senses_card(browser, fresh, size):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"], size=size)
    page.locator('button[data-ui="setup.open"]').click()
    card = page.locator('.setup-card[aria-label="Senses"]')
    card.wait_for()
    sw = lambda name: card.locator(f'button[aria-label="{name}"]')              # noqa: E731
    page.wait_for_selector('.setup-card[aria-label="Senses"] button[aria-label="Voice"][aria-pressed="true"]', timeout=5000)
    assert [sw(n).get_attribute("aria-pressed") for n in ("Voice", "Lyrics (experimental)", "Room", "Raised hands (experimental)")] == ["true", "false", "true", "false"]
    text = card.inner_text()
    assert "never saved or sent" in text and "on this computer" in text
    tip = sw("Lyrics (experimental)").get_attribute("title")
    assert "experimental" in tip and "never leaves this computer" in tip
    assert "no picture is kept" in sw("Room").get_attribute("title")
    assert card.locator('[data-ui="setup.senses_lyrics"]').is_hidden()
    assert "no camera is playing" in card.locator('[data-ui="setup.senses_status"]').inner_text()
    n0 = len(mock.log)
    sw("Lyrics (experimental)").click()
    assert wait_for(lambda: [c for c in sent(mock, "settings", n0) if c == {"cmd": "settings", "senses": {"lyrics": True}}])
    assert wait_for(lambda: mock.senses["lyrics"] is True)
    page.wait_for_selector('.setup-card[aria-label="Senses"] button[aria-label="Lyrics (experimental)"][aria-pressed="true"]', timeout=5000)
    lines = card.locator('[data-ui="setup.senses_lyrics"]')
    lines.wait_for(state="visible", timeout=5000)
    assert "a made-up first line" in lines.inner_text()
    sw("Voice").click()                                                          # lyrics need the voice: both go quiet
    assert wait_for(lambda: mock.senses["voice"] is False)
    lines.wait_for(state="hidden", timeout=5000)
    mock.submit(dict(cmd="settings", senses=dict(voice=True, lyrics=False, pose=True)))      # another client: the switches follow
    page.wait_for_selector('.setup-card[aria-label="Senses"] button[aria-label="Raised hands (experimental)"][aria-pressed="true"]', timeout=5000)
    page.wait_for_selector('.setup-card[aria-label="Senses"] button[aria-label="Lyrics (experimental)"][aria-pressed="false"]', timeout=5000)
    # layout: the card sits inside the sheet, nothing spills sideways, every switch is big enough to hit
    r = page.evaluate("""() => {
        const sheet = document.querySelector('.setup-sheet').getBoundingClientRect();
        const body = document.querySelector('.setup-body');
        const c = document.querySelector('.setup-card[aria-label="Senses"]');
        const cr = c.getBoundingClientRect();
        const btns = Array.from(c.querySelectorAll('button')).map((b) => { const q = b.getBoundingClientRect(); return [q.width, q.height, q.left >= cr.left - 1 && q.right <= cr.right + 1]; });
        return {sheet: [sheet.left, sheet.top, sheet.right, sheet.bottom], card: [cr.left, cr.top, cr.right, cr.bottom], spill: c.scrollWidth - c.clientWidth,
                bodySpill: body.scrollWidth - body.clientWidth, btns, w: window.innerWidth, h: window.innerHeight,
                page: [document.documentElement.scrollWidth, document.documentElement.scrollHeight]};
    }""")
    assert r["card"][0] >= r["sheet"][0] - 1 and r["card"][2] <= r["sheet"][2] + 1, r
    assert r["spill"] <= 1 and r["bodySpill"] <= 1, r
    assert r["sheet"][2] <= r["w"] + 1 and r["sheet"][3] <= r["h"] + 1 and r["page"][0] <= r["w"] and r["page"][1] <= r["h"], r
    assert all(w >= 60 and h >= 28 and inside for w, h, inside in r["btns"]), r["btns"]
    assert not bad, bad
    page.close()


def test_full_show_in_the_mock_hears_the_made_up_vocals_and_the_status_line_can_say_so(fresh):
    d = fresh()
    mock = d["mock"]
    mock.submit(dict(cmd="showpilot", on=True))
    assert wait_for(lambda: mock.live and mock.live["showpilot"]["on"] is True and "vocal" in mock.live["showpilot"])
    assert wait_for(lambda: mock.live["showpilot"]["vocal"] is True, secs=14)   # the mock sings in the second half of every four bars
    assert "p.vocal ? ', vocals' : ''" in (PANEL / "showpilot.js").read_text("utf-8")
# ---------------------------------------------------------------- the co-pilot (DESIGN.md "Co-pilot (proposals in PREVIEW)")

def test_copilot_panel_static():
    js = (PANEL / "copilot.js").read_text("utf-8")
    main = (PANEL / "main.js").read_text("utf-8")
    ai = (PANEL / "ai_view.js").read_text("utf-8")
    hlp = (PANEL / "help.js").read_text("utf-8")
    assert "from './copilot.js'" in main and "copilotButton()" in ai and "showpilotButton()" in ai and "autopilotButton()" in ai
    assert "copilotKey(k)" in main and "copilotBar()" in ai
    assert "cmd: 'copilot'" in js and "cmd: 'copilot_skip'" in js and "cmd: 'copilot_next'" in js and "cmd: 'go'" in js
    assert "data-ui': 'midbar.copilot'" in js and "data-ui': 'monitors.copilot'" in js
    for label in ("Co-pilot", "Switch the co-pilot on or off", "Propose an idea", "Idea expires", "Take the idea", "Skip the idea", "Next idea"):
        assert f"'{label}'" in js and f"'{label}':" in hlp, label
    for words in ("Co-pilot suggests: ", "your cue stays", "Take (GO)", "Skip", "Next idea", "asking the AI"):
        assert words in js, words
    assert "innerHTML" not in js and "textContent" in js
    assert "'N / X'" in hlp


def test_dev_server_runs_the_copilot(fresh):
    d = fresh()
    mock = d["mock"]
    post(d["port"], "/api/cmd", [dict(cmd="cue_column", deck=0, column=0), dict(cmd="cancel")])
    assert gj(d["port"], "/api/live")["copilot"]["on"] is False
    post(d["port"], "/api/cmd", [dict(cmd="copilot", on=True, every_bars=4, source="pilot", expire_bars=8)])
    assert wait_for(lambda: (gj(d["port"], "/api/live")["copilot"]["proposal"] or {}).get("state") == "cued", secs=12)
    assert gj(d["port"], "/api/live")["transport"]["cued"]
    post(d["port"], "/api/cmd", [dict(cmd="copilot", on=True, every_bars=5)])
    assert wait_for(lambda: any(e["cmd"] == "copilot" for e in gj(d["port"], "/api/live")["errors"]))
    assert mock.copilot.on


def test_browser_copilot_proposes_in_preview_skip_next_and_take(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"], size=(1280, 720))
    cpb = page.locator('button[data-ui="midbar.copilot"]')
    assert cpb.is_visible() and cpb.get_attribute("aria-pressed") == "false"
    assert page.locator('button[data-ui="midbar.showpilot"]').is_visible()
    assert "PREVIEW" in (cpb.get_attribute("title") or "")
    cpb.click()
    pop = page.locator(".cp-pop")
    pop.wait_for()
    assert "off" in pop.locator(".cp-status").inner_text().lower()
    pop.get_by_label("Propose an idea").select_option("4")
    pop.get_by_label("Idea expires").select_option("16")
    pop.get_by_role("button", name="Switch the co-pilot on or off").click()
    assert wait_for(lambda: mock.copilot.on and mock.copilot.every_bars == 4 and mock.copilot.expire_bars == 16)
    page.wait_for_selector('button[data-ui="midbar.copilot"].on[aria-pressed="true"]', timeout=5000)
    page.keyboard.press("Escape")
    bar = page.locator('[data-ui="monitors.copilot"]')
    bar.wait_for(state="visible", timeout=12000)
    assert bar.inner_text().startswith("Co-pilot suggests: ")
    first = mock.copilot.proposal["id"]
    bar.get_by_role("button", name="Next idea").click()
    assert wait_for(lambda: mock.copilot.nexts == 1 and mock.copilot.proposal and mock.copilot.proposal["id"] != first)
    bar.get_by_role("button", name="Skip the idea").click()
    assert wait_for(lambda: mock.copilot.skipped == 1)
    page.wait_for_selector('[data-ui="monitors.copilot"]', state="hidden", timeout=5000)
    assert mock.transport.state()["cued"] == {}
    bar.wait_for(state="visible", timeout=15000)              # the next idea comes in the last bar before a phrase line
    assert wait_for(lambda: mock.copilot.proposal and mock.copilot.proposal["state"] == "cued")
    page.keyboard.press("n")                                   # N: next idea from the keyboard
    assert wait_for(lambda: mock.copilot.nexts == 2)
    bar.get_by_role("button", name="Take the idea").click()
    assert wait_for(lambda: mock.copilot.taken == 1)
    assert wait_for(lambda: mock.transport.state()["playing"], secs=8)    # GO launched it
    cpb.click()
    page.wait_for_function("/Taken 1, ignored 1/.test(document.querySelector('.cp-status').textContent)", timeout=5000)
    bare = page.evaluate("""() => [...document.querySelectorAll('.cp-pop button, .cp-pop select, .cp-bar button')]
        .filter((e) => !(e.closest('[title]') && e.closest('[title]').getAttribute('title').trim())).map((e) => e.outerHTML.slice(0, 60))""")
    assert not bare, bare
    assert not bad, bad
    page.close()


# ---------------------------------------------------------------- review of 2026-12-10 (logs/review_20261210/panel.md)

def key_event(page, key, shift=False, code=None):
    """A keydown as the browser sends it, with the key text and the Shift state given apart (Caps Lock cannot be pressed here)."""
    page.evaluate("([k, s, c]) => document.body.dispatchEvent(new KeyboardEvent('keydown', { key: k, code: c || '', shiftKey: s, bubbles: true, cancelable: true }))",
                  [key, shift, code])


def test_browser_show_keys_keep_their_meaning_while_a_menu_is_open(browser, fresh):
    """Review 1: with the co-pilot menu open and its Switch button focused, Space is GO (it does not press the button),
    Shift+B is BLACKOUT, N and X are the co-pilot's keys."""
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator('button[data-ui="midbar.copilot"]').click()
    pop = page.locator(".cp-pop")
    pop.wait_for()
    pop.get_by_label("Propose an idea").select_option("4")
    pop.get_by_role("button", name="Switch the co-pilot on or off").click()      # the button keeps the focus, the menu stays open
    assert wait_for(lambda: mock.copilot.on)
    post(d["port"], "/api/cmd", [dict(cmd="cue_column", deck=0, column=2)])
    page.wait_for_selector("button.go.armed")
    n0 = len(mock.log)
    page.keyboard.press("Space")
    assert wait_for(lambda: sent(mock, "go", n0)), mock.log[n0:]
    page.wait_for_timeout(300)
    assert not sent(mock, "copilot", n0) and mock.copilot.on, "Space pressed the focused menu button"
    assert pop.is_visible()
    page.keyboard.press("t")
    assert wait_for(lambda: sent(mock, "tap", n0))
    page.keyboard.press("1")                                   # the other keys stay the menu's own
    page.wait_for_timeout(300)
    assert not sent(mock, "cue_column", n0)
    page.locator('[data-ui="monitors.copilot"]').wait_for(state="visible", timeout=15000)
    assert wait_for(lambda: mock.copilot.proposal and mock.copilot.proposal["state"] == "cued")
    page.keyboard.press("n")
    assert wait_for(lambda: mock.copilot.nexts == 1)
    page.keyboard.press("x")
    assert wait_for(lambda: mock.copilot.skipped == 1)
    page.keyboard.press("Shift+B")
    assert wait_for(lambda: sent(mock, "blackout", n0))
    # Full show: Start keeps the focus too; Space must not stop it again
    page.keyboard.press("Escape")
    page.locator('button[data-ui="midbar.showpilot"]').click()
    page.locator(".sp-pop").get_by_role("button", name="Start or stop the full show").click()
    assert wait_for(lambda: sent(mock, "showpilot", n0))
    n1 = len(mock.log)
    page.keyboard.press("Space")
    assert wait_for(lambda: sent(mock, "go", n1))
    page.wait_for_timeout(300)
    assert not sent(mock, "showpilot", n1), "Space pressed Start / Stop"
    assert not bad, bad
    page.close()


def test_browser_show_keys_work_after_a_dropdown_was_used(browser, fresh):
    """Review 2: a select does not keep the focus after a choice, and a focused select never swallows Space or Shift+B;
    a letter typed on a focused select is the select's own and is no shortcut."""
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    sel = page.locator("label:has-text('Launch on') select")
    sel.focus()
    sel.select_option("beat")
    assert wait_for(lambda: mock.launch_unit == "beat")
    assert page.evaluate("document.activeElement.tagName") != "SELECT", "the dropdown kept the focus after the choice"
    post(d["port"], "/api/cmd", [dict(cmd="cue_column", deck=0, column=1)])
    page.wait_for_selector("button.go.armed")
    n0 = len(mock.log)
    page.keyboard.press("Space")
    assert wait_for(lambda: sent(mock, "go", n0)), mock.log[n0:]
    page.keyboard.press("b")
    page.wait_for_timeout(400)
    assert mock.launch_unit == "beat" and not sent(mock, "settings", n0) and not sent(mock, "blackout", n0)
    # focus is on a select (opened and closed without a choice, or reached with the keyboard)
    sel.focus()
    post(d["port"], "/api/cmd", [dict(cmd="cue_column", deck=0, column=2)])
    page.wait_for_selector("button.go.armed")
    n1 = len(mock.log)
    page.keyboard.press("Space")
    assert wait_for(lambda: sent(mock, "go", n1)), mock.log[n1:]
    sel.focus()
    page.keyboard.press("Shift+B")
    assert wait_for(lambda: sent(mock, "blackout", n1))
    page.wait_for_timeout(300)
    assert mock.launch_unit == "beat" and sel.input_value() == "beat", "Shift+B also moved the dropdown"
    sel.focus()
    n2 = len(mock.log)
    page.keyboard.press("t")                                   # a letter on a focused select belongs to the select: no TAP
    page.wait_for_timeout(300)
    assert not sent(mock, "tap", n2)
    # Enter in a text field hands the keys back as well
    name = page.locator(".p-layer input[aria-label='Layer name']")
    name.fill("Sky")
    name.press("Enter")
    assert wait_for(lambda: mock.comp.layers[0].name == "Sky")
    assert page.evaluate("document.activeElement.tagName") != "INPUT"
    assert not bad, bad
    page.close()


@pytest.mark.parametrize("size", [(1440, 900), (1280, 720)])
def test_browser_pilot_buttons_are_touch_targets(browser, fresh, size):
    """Review 3: AUTO PILOT, FULL SHOW and CO-PILOT are each at least 40 px tall, do not overlap, and the bar still fits."""
    d = fresh()
    page, bad = open_panel(browser, d["url"], size=size)
    r = page.evaluate("""() => { const b = (s) => { const e = document.querySelector('button[data-ui="midbar.' + s + '"]').getBoundingClientRect(); return [e.left, e.top, e.right, e.bottom]; };
        const m = document.querySelector('#midbar');
        return { ap: b('autopilot'), sp: b('showpilot'), cp: b('copilot'), h: m.getBoundingClientRect().height, over: m.scrollWidth - m.clientWidth,
                 pageW: document.documentElement.scrollWidth, pageH: document.documentElement.scrollHeight, w: window.innerWidth, ht: window.innerHeight,
                 bar: [m.getBoundingClientRect().left, m.getBoundingClientRect().right] }; }""")
    boxes = [r["ap"], r["sp"], r["cp"]]
    for left, top, right, bottom in boxes:
        assert bottom - top >= 40 and right - left >= 40, r
        assert left >= r["bar"][0] and right <= r["bar"][1] + 1, r
    for a in range(3):
        for b in range(a + 1, 3):
            (l1, t1, r1, b1), (l2, t2, r2, b2) = boxes[a], boxes[b]
            assert r1 <= l2 + 0.5 or r2 <= l1 + 0.5 or b1 <= t2 + 0.5 or b2 <= t1 + 0.5, ("overlap", boxes[a], boxes[b])
    assert r["over"] <= 1 and r["pageW"] <= r["w"] + 1 and r["pageH"] <= r["ht"] + 1, r
    if size == (1280, 720):
        assert r["h"] <= 112, r
    page.close()


TOUCH_HOLD = """([sel, ms]) => new Promise((done) => { const el = document.querySelector(sel); const r = el.getBoundingClientRect();
    const o = { bubbles: true, cancelable: true, pointerId: 5, pointerType: 'touch', isPrimary: true, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2 };
    el.dispatchEvent(new PointerEvent('pointerdown', o));
    setTimeout(() => { el.dispatchEvent(new PointerEvent('pointerup', o)); el.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true })); done(true); }, ms); })"""


def test_browser_touch_hold_on_go_is_go_now_only(browser, fresh):
    """Review 4 and 16: a finger held on GO launches now and opens no MIDI menu; a long hold sends no second GO at the release.
    The other buttons keep their long press for MIDI learn, and GO keeps it on the right button."""
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    post(d["port"], "/api/cmd", [dict(cmd="cue_column", deck=0, column=1)])
    page.wait_for_selector("button.go.armed")
    n0 = len(mock.log)
    page.evaluate(TOUCH_HOLD, ["button.go", 1500])
    page.wait_for_timeout(400)
    gos = sent(mock, "go", n0)
    assert len(gos) == 1 and gos[0].get("unit") == "now", gos
    assert page.locator(".popover").count() == 0, "holding GO also opened the MIDI menu"
    page.evaluate(TOUCH_HOLD, ["[data-ui='midbar.tap']", 800])      # TAP has no hold of its own: MIDI learn stays
    page.wait_for_selector(".midi-menu")
    page.keyboard.press("Escape")
    page.locator("button.go").click(button="right")
    page.wait_for_selector(".midi-menu:has-text('MIDI for')")
    assert len(sent(mock, "go", n0)) == 1
    page.close()


def test_browser_copilot_idea_never_moves_the_clip_panel(browser, fresh):
    """Review 5: on ADJUST NEXT the Clip panel follows the operator's own cue, never the co-pilot's; text half typed for one
    clip is never carried into another clip's field."""
    d = fresh()
    mock, port = d["mock"], d["port"]
    page, bad = open_panel(browser, d["url"])
    cell_at(page, 0, 0).click()
    page.wait_for_timeout(700)
    post(port, "/api/cmd", [dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now")])
    page.wait_for_function("document.querySelector('#clippanel .ph').textContent.includes('Kene Slow')", timeout=5000)
    page.keyboard.press("Tab")
    page.wait_for_function("document.body.classList.contains('adj-next')", timeout=3000)
    post(port, "/api/cmd", [dict(cmd="copilot", on=True, every_bars=4, source="pilot", expire_bars=16)])

    def idea_on_layer_0():
        p = mock.copilot.proposal
        return bool(p and p["state"] == "cued" and any(l == 0 and c != 0 for l, c in p["cells"]) and "0" in {str(k) for k in mock.transport.state()["cued"]})
    for _ in range(12):
        assert wait_for(lambda: mock.copilot.proposal and mock.copilot.proposal["state"] == "cued", secs=20)
        if idea_on_layer_0():
            break
        post(port, "/api/cmd", [dict(cmd="copilot_next")])
        time.sleep(0.4)
    assert idea_on_layer_0(), mock.copilot.proposal
    name = page.locator("#clippanel input[aria-label='Clip name']")
    name.click()
    name.press("End")
    page.keyboard.type(" X")
    page.wait_for_timeout(1900)                                # longer than the 1.5 s the selection is held
    assert "Kene Slow" in page.locator("#clippanel .ph").inner_text(), "the co-pilot's cue moved the Clip panel"
    assert name.input_value() == "Kene Slow X"
    assert page.evaluate("document.activeElement.getAttribute('aria-label')") == "Clip name"
    n0 = len(mock.log)
    # the operator's own cue on the layer does move the panel (as before); the typed text does not travel with it
    post(port, "/api/cmd", [dict(cmd="copilot", on=False), dict(cmd="cue_cell", deck=0, layer=0, column=1)])
    page.wait_for_function("document.querySelector('#clippanel .ph').textContent.includes('Ocean Waves')", timeout=6000)
    assert page.locator("#clippanel input[aria-label='Clip name']").input_value() == "Ocean Waves"
    page.keyboard.type("Z")
    page.keyboard.press("Tab")
    page.wait_for_timeout(500)
    assert not [c for c in sent(mock, "slot_opts", n0) if c.get("column") == 1 and "name" in c], sent(mock, "slot_opts", n0)
    assert slot_of(mock, 0, 1).name == "Ocean Waves"
    page.close()


def test_browser_sound_driven_master_at_zero_gives_no_false_warning(browser, fresh):
    """Review 6: master fader at 0 with a Sound source on it is a normal sound-reactive set-up, not a dark show."""
    d = fresh()
    mock, port = d["mock"], d["port"]
    spec = gj(port, "/api/meta")["drivers"]["kinds"]["audio"]
    post(port, "/api/cmd", [dict(cmd="driver_add", path="comp/master", spec=spec), dict(cmd="set", path="comp/master", value=0)])
    page, bad = open_panel(browser, d["url"])
    page.wait_for_function("Number(document.querySelector('[data-ui=\"midbar.master\"] input[type=range]').value) < 0.01")
    page.wait_for_timeout(1200)                                # longer than the warning's hold time
    assert page.locator('[data-ui="monitors.warn_output"]').is_hidden(), page.locator('[data-ui="monitors.warn_output"]').inner_text()
    assert page.locator(".master-down").count() == 0
    # the Sound source switched off: now the master really is at 0
    post(port, "/api/cmd", [dict(cmd="driver_update", path="comp/master", index=0, spec=dict(spec, enabled=False))])
    page.wait_for_selector('[data-ui="monitors.warn_output"]:not([hidden])', timeout=5000)
    assert "MASTER is at 0" in page.locator('[data-ui="monitors.warn_output"]').inner_text()
    page.wait_for_selector(".master-down")
    page.close()


def test_browser_double_tap_on_remove_removes_one(browser, fresh):
    """Review 7: two quick taps on Remove (an effect, a Sound source, an action) remove one item."""
    d = fresh()
    mock, port = d["mock"], d["port"]
    t1, t2 = two_fx_types(port)
    spec = gj(port, "/api/meta")["drivers"]["kinds"]["lfo"]
    post(port, "/api/cmd", [dict(cmd="fx_add", target="layer/0", type=t1), dict(cmd="fx_add", target="layer/0", type=t2), dict(cmd="fx_add", target="layer/0", type=t1)]
         + [dict(cmd="driver_add", path="comp/crossfade", spec=spec)] * 3)
    page, bad = open_panel(browser, d["url"])
    page.wait_for_function("document.querySelectorAll('.p-layer .fx').length === 3")
    n0 = len(mock.log)
    page.evaluate("() => { const b = [...document.querySelectorAll('.p-layer .fx')[0].querySelectorAll('button')].find((x) => x.textContent === 'Remove'); b.click(); b.click(); }")
    page.wait_for_function("document.querySelectorAll('.p-layer .fx').length === 2", timeout=5000)
    page.wait_for_timeout(500)
    assert len(sent(mock, "fx_remove", n0)) == 1 and len(mock.comp.layers[0].effects) == 2, sent(mock, "fx_remove", n0)
    page.locator(".p-layer .fx").nth(0).get_by_role("button", name="Remove", exact=True).click()      # the next one is a new button: no wait needed
    page.wait_for_function("document.querySelectorAll('.p-layer .fx').length === 1", timeout=5000)
    # Sound sources
    page.locator(".midbar .faders .btn.sound").first.click()
    page.wait_for_function("document.querySelectorAll('.drv-card').length === 3", timeout=5000)
    n1 = len(mock.log)
    page.evaluate("() => { const b = [...document.querySelectorAll('.drv-card')[0].querySelectorAll('button')].find((x) => x.textContent === 'Remove'); b.click(); b.click(); }")
    page.wait_for_function("document.querySelectorAll('.drv-card').length === 2", timeout=5000)
    page.wait_for_timeout(500)
    assert len(sent(mock, "driver_remove", n1)) == 1, sent(mock, "driver_remove", n1)
    page.keyboard.press("Escape")
    # actions of a clip
    cell_at(page, 0, 0).click()
    page.wait_for_selector("#clippanel input[aria-label='Clip name']")
    post(port, "/api/cmd", [dict(cmd="slot_opts", deck=0, layer=0, column=0, actions=[dict(on="kick", do="jump", beats=1, chance=1), dict(on="snare", do="restart", beats=1, chance=1),
                                                                                    dict(on="hat", do="reverse", beats=1, chance=1)])])
    page.wait_for_function("document.querySelectorAll('#clippanel .action').length === 3", timeout=5000)
    page.evaluate("() => { const b = document.querySelector('#clippanel .action button[aria-label=\"Remove action 1\"]'); b.click(); b.click(); }")
    page.wait_for_function("document.querySelectorAll('#clippanel .action').length === 2", timeout=5000)
    page.wait_for_timeout(500)
    assert len(slot_of(mock, 0, 0).actions) == 2
    page.close()


def test_browser_engine_restart_reloads_the_show_or_says_what_to_do(browser):
    """Review 8: Stage restarted on the same address. With the same link the panel reconnects and loads the new state; with a
    new link (the usual case) the banner stops promising a retry and says what to do, with a button."""
    import socket
    from stage.panel import dev_server
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    httpd, mock, stop = dev_server.serve(port, TOKEN, quiet=True)
    stops = [stop]
    try:
        page, bad = open_panel(browser, f"http://127.0.0.1:{port}/?k={TOKEN}")
        assert page.locator("#banner").is_hidden()
        stop()
        page.wait_for_selector("#banner:not([hidden])", timeout=10000)
        assert "Trying again" in page.locator("#banner").inner_text()
        httpd, mock2, stop2 = dev_server.serve(port, TOKEN, quiet=True)          # the same link: a fresh engine with another show
        stops.append(stop2)
        post(port, "/api/cmd", [dict(cmd="layer_set", layer=0, name="After restart")])
        page.wait_for_selector("#banner[hidden]", state="attached", timeout=10000)
        page.wait_for_function("document.querySelector('.strip') && document.body.innerText.includes('After restart')", timeout=6000)
        stop2()
        page.wait_for_selector("#banner:not([hidden])", timeout=10000)
        httpd, mock3, stop3 = dev_server.serve(port, "another-token", quiet=True)   # a new link: the page's token is dead
        stops.append(stop3)
        page.wait_for_function("document.querySelector('#banner').innerText.includes('Stage was restarted')", timeout=10000)
        text = page.locator("#banner").inner_text()
        assert "Trying again" not in text and "new link" in text, text
        page.locator("#banner").get_by_role("button", name="Reload").click()      # reloading cannot work here: it says so, and leaves the page up
        page.wait_for_function("document.querySelector('#banner').innerText.includes('Reloading did not work')", timeout=6000)
        assert page.locator(".grid .colhead").count() > 0
        page.close()
    finally:
        for st in stops:
            try:
                st()
            except Exception:
                pass


def test_browser_blackout_is_sent_as_on_or_off_and_caps_lock_is_no_shift(browser, fresh):
    """Review 9: the button sends what it shows (BLACKOUT -> on, RESTORE -> off), so two quick taps stay dark; the keyboard
    shortcut is Shift+B by the Shift key itself, whatever Caps Lock makes of the letter."""
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    n0 = len(mock.log)
    page.evaluate("() => { const b = document.querySelector('button.black'); b.click(); b.click(); }")
    assert wait_for(lambda: len(sent(mock, "blackout", n0)) == 2)
    assert [c["op"] for c in sent(mock, "blackout", n0)] == ["on", "on"]
    page.wait_for_function("document.querySelector('button.black').textContent === 'RESTORE'", timeout=3000)
    assert master_base(mock) == 0
    n1 = len(mock.log)
    black_button(page).click()
    assert wait_for(lambda: sent(mock, "blackout", n1)) and sent(mock, "blackout", n1)[0]["op"] == "off"
    page.wait_for_function("document.querySelector('button.black').textContent === 'BLACKOUT'", timeout=3000)
    n2 = len(mock.log)
    key_event(page, "B", shift=False, code="KeyB")             # Caps Lock on, no Shift: a plain b
    page.wait_for_timeout(400)
    assert not sent(mock, "blackout", n2), "Caps Lock made a plain B a blackout"
    key_event(page, "b", shift=True, code="KeyB")              # Caps Lock on, with Shift
    assert wait_for(lambda: sent(mock, "blackout", n2)) and sent(mock, "blackout", n2)[0]["op"] == "on"
    page.close()


def test_browser_review_minor_fixes_darkness_and_full_show_fields(browser, fresh):
    """Review 11 and 15: a switched-off Sound source does not hide the "0% opacity" warning; the Full show menu sends only the
    field that changed."""
    d = fresh()
    mock, port = d["mock"], d["port"]
    spec = gj(port, "/api/meta")["drivers"]["kinds"]["lfo"]
    post(port, "/api/cmd", [dict(cmd="driver_add", path="layer/0/opacity", spec=dict(spec, enabled=False)), dict(cmd="set", path="layer/0/opacity", value=0),
                            dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now")])
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector('[data-ui="monitors.warn_output"]:not([hidden])', timeout=6000)
    assert "0% opacity" in page.locator('[data-ui="monitors.warn_output"]').inner_text()
    page.locator('button[data-ui="midbar.showpilot"]').click()
    n0 = len(mock.log)
    page.locator(".sp-pop .sp-style[data-style='peak']").click()
    assert wait_for(lambda: sent(mock, "showpilot", n0))
    assert set(sent(mock, "showpilot", n0)[0]) == {"cmd", "on", "style"}, sent(mock, "showpilot", n0)
    page.close()


def test_a_skin_change_follows_adjust_next_like_any_clip_option():
    # slot_skin becomes a slot_opts in the engine, so under ADJUST: NEXT the panel must stamp it like slot_opts
    api = (ROOT / "stage" / "panel" / "api.js").read_text("utf-8")
    edits = re.search(r"const EDITS = new Set\(\[(.*?)\]\)", api, re.S).group(1)
    names = set(re.findall(r"'(\w+)'", edits))
    assert "slot_opts" in names and "slot_skin" in names


# ---------------------------------------------------------------- the session log: the badge and the Setup card
def test_browser_session_log_badge_and_setup_card(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    badge = page.locator('[data-ui="status.session_log"]')
    page.wait_for_function("document.querySelector('[data-ui=\"status.session_log\"]').textContent === 'LOG'", timeout=5000)
    assert "Nothing is sent anywhere" in badge.get_attribute("title")
    page.locator('button[data-ui="setup.open"]').click()
    card = page.locator('.setup-card[aria-label="Session log"]')
    card.wait_for()
    on, thumbs = card.locator('button[data-ui="setup.session_log"]'), card.locator('button[data-ui="setup.session_thumbs"]')
    page.wait_for_selector('button[data-ui="setup.session_log"][aria-pressed="true"]:not([disabled])', timeout=5000)
    assert thumbs.get_attribute("aria-pressed") == "false" and on.get_attribute("title") and thumbs.get_attribute("title")
    page.wait_for_function("document.querySelector('[data-ui=\"setup.session_status\"]').textContent.includes('session_mock.jsonl')", timeout=5000)
    on.click()                                                          # the human switches it off: a route, not a command
    page.wait_for_selector('button[data-ui="setup.session_log"][aria-pressed="false"]', timeout=5000)
    page.wait_for_function("document.querySelector('[data-ui=\"status.session_log\"]').textContent === 'LOG OFF'", timeout=5000)
    assert mock.obs["on"] is False and not [s for s in mock.senders if s["path"].startswith("/api/obs")]   # the panel does not call itself an agent
    page.wait_for_function("document.querySelector('[data-ui=\"setup.session_status\"]').textContent.includes('nothing is written')", timeout=5000)
    thumbs.click()
    page.wait_for_selector('button[data-ui="setup.session_thumbs"][aria-pressed="true"]', timeout=5000)
    assert mock.obs["thumbs"] is True
    on.click()
    page.wait_for_function("document.querySelector('[data-ui=\"status.session_log\"]').textContent === 'LOG'", timeout=5000)
    card.locator('button[data-ui="setup.session_copy"]').click()
    page.wait_for_timeout(200)
    assert mock.hits.get("/api/obs/open", 0) == 0
    assert not bad, bad
    page.close()


def test_the_panel_says_it_is_the_panel_and_never_sends_a_log_command():
    api = (ROOT / "stage" / "panel" / "api.js").read_text("utf-8")
    assert "'X-Stage-Client': 'panel'" in api
    for js in panel_files(".js"):                                       # the switch is a route: no command can reach it
        text = "\n".join(code_lines(js))
        assert not re.search(r"""cmd:\s*['"](obs|session_log|log)['"]""", text), js.name
        assert "session_log:" not in text and "session_thumbs:" not in text, js.name


def test_copilot_local_model_panel_static():
    from stage import localmodel as lm
    js = (PANEL / "copilot.js").read_text("utf-8")
    assert "['local', 'Local model']" in js and "local: 'local model'" in js and "run: entheoloom model" in js
    assert "midbar.copilot_local" in js and "send({ look: lookBox.checked })" in js
    assert "cannot press GO" in js and "Nothing leaves the computer" in js and "never a camera picture" in js
    dev = (PANEL / "dev_server.py").read_text("utf-8")
    assert f'model = "{lm.DEFAULT_MODEL}"' in dev and lm.SETUP_HINT in dev


def test_browser_copilot_local_model_says_what_to_run_when_the_model_is_missing(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"], size=(1280, 720))
    page.locator('button[data-ui="midbar.copilot"]').click()
    pop = page.locator(".cp-pop")
    pop.wait_for()
    note = pop.locator('[data-ui="midbar.copilot_local"]')
    assert note.is_hidden() and pop.get_by_label("Let the local model look at the output").is_hidden()
    pop.get_by_role("button", name="Local model").click()
    assert wait_for(lambda: mock.copilot.source == "local")
    note.wait_for(state="visible", timeout=5000)
    pop.get_by_role("button", name="Switch the co-pilot on or off").click()
    assert wait_for(lambda: mock.copilot.on)
    page.wait_for_function("document.querySelector('[data-ui=\"midbar.copilot_local\"]').textContent.includes('run: entheoloom model')", timeout=5000)
    look = pop.get_by_label("Let the local model look at the output")
    assert look.is_visible() and not look.is_checked()                  # off unless switched on
    look.check()
    assert wait_for(lambda: mock.copilot.look is True)
    pop.get_by_role("button", name="Pilot", exact=True).click()
    assert wait_for(lambda: mock.copilot.source == "pilot")
    note.wait_for(state="hidden", timeout=5000)
    assert not bad
