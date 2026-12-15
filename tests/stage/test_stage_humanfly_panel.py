"""Hands-on flying in the panel (stage/panel/fly.js): the FLY button, its keys, its pads, and the mock server's side."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_stage_panel_static import TOKEN, browser, fresh, gj, open_panel, post, sent  # noqa: E402,F401  (fixtures)

from stage import humanfly as hf  # noqa: E402

ZERO = dict.fromkeys(hf.AXES, 0)


def test_the_panel_s_fly_keys_are_the_engine_s():
    js = (ROOT / "stage" / "panel" / "fly.js").read_text("utf-8")
    table = js.split("export const FLY_KEYS = {", 1)[1].split("};", 1)[0]
    import re
    got = {k: (a, int(s)) for k, a, s in re.findall(r"(\w+): \['(\w+)', (-?1)\]", table)}
    want = {{"left": "arrowleft", "right": "arrowright", "up": "arrowup", "down": "arrowdown"}.get(k, k): v for k, v in hf.KEYS.items()}
    assert got == want
    assert "KEEP_MS = 500" in js and 0.5 < hf.HOLD_S / 2                  # said again well inside the engine's let-go time


def test_the_mock_server_takes_the_command_and_publishes_the_mode(fresh):
    d = fresh()
    assert gj(d["port"], "/api/live")["humanfly"]["on"] is False
    post(d["port"], "/api/cmd", [dict(cmd="humanfly", on=True, mode="model", idle_s=15, on_output=True)])
    for _ in range(40):
        h = gj(d["port"], "/api/live")["humanfly"]
        if h["on"]:
            break
        import time
        time.sleep(0.05)
    assert h["on"] and h["mode"] == "model" and h["label"] == "FLY: MODEL" and h["idle_s"] == 15 and h["on_output"] is True
    assert set(h) == set(hf.HumanFly().packet(0.0))                       # the same fields as the engine's


def last_axes(mock, n0):
    ax = [c for c in sent(mock, "humanfly", n0) if "axes" in c]
    return ax[-1] if ax else None


def test_browser_fly_keys_fly_only_while_fly_is_on_and_never_while_typing(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    b = page.locator("[data-ui='monitors.fly']")
    assert b.inner_text() == "FLY OFF" and b.get_attribute("aria-pressed") == "false"
    n0 = len(mock.log)
    page.keyboard.press("w")
    page.keyboard.press("Space")
    page.wait_for_timeout(300)
    assert not sent(mock, "humanfly", n0) and len(sent(mock, "go", n0)) == 1          # off: W is nothing, Space is GO
    n0 = len(mock.log)
    page.keyboard.press("v")
    page.wait_for_function("document.querySelector(\"[data-ui='monitors.fly']\").textContent === 'FLY: CAMERA'", timeout=3000)
    page.wait_for_timeout(300)
    assert b.get_attribute("aria-pressed") == "true" and sent(mock, "humanfly", n0)[0] == dict(cmd="humanfly", on=True)
    n0 = len(mock.log)
    for _ in range(6):
        page.keyboard.down("w")                                           # held: the later downs are auto-repeats
    page.wait_for_timeout(150)
    assert last_axes(mock, n0)["axes"] == dict(ZERO, z=1) and len(sent(mock, "humanfly", n0)) == 1
    page.keyboard.down("ArrowLeft")
    page.wait_for_timeout(150)
    assert last_axes(mock, n0)["axes"] == dict(ZERO, z=1, lx=-1) and last_axes(mock, n0)["fast"] is False
    page.wait_for_timeout(700)                                            # still held: said again (the engine lets go otherwise)
    assert len([c for c in sent(mock, "humanfly", n0) if "axes" in c]) >= 3
    page.keyboard.up("w")
    page.keyboard.up("ArrowLeft")
    page.wait_for_timeout(200)
    assert last_axes(mock, n0)["axes"] == ZERO
    n1 = len(mock.log)
    page.wait_for_timeout(700)
    assert not sent(mock, "humanfly", n1)                                 # nothing held: nothing is said
    page.keyboard.down("Shift")
    page.keyboard.down("D")
    page.wait_for_timeout(150)
    assert last_axes(mock, n1)["axes"] == dict(ZERO, x=1) and last_axes(mock, n1)["fast"] is True
    page.keyboard.up("D")
    page.keyboard.up("Shift")
    n2 = len(mock.log)
    page.keyboard.press("Space")
    page.keyboard.press("r")
    page.keyboard.press("c")
    page.wait_for_function("document.querySelector(\"[data-ui='monitors.fly']\").textContent === 'FLY: MODEL'", timeout=3000)
    got = sent(mock, "humanfly", n2)
    assert dict(cmd="humanfly", stop=True) in got and dict(cmd="humanfly", reset=True) in got and dict(cmd="humanfly", toggle="mode") in got
    assert not sent(mock, "go", n2) and not sent(mock, "resync", n2)      # on: Space and R are Stop and Put back
    page.keyboard.press("t")
    page.wait_for_timeout(200)
    assert len(sent(mock, "tap", n2)) == 1                                # the other show keys keep their meaning
    # typing in a field never flies
    n3 = len(mock.log)
    page.get_by_role("button", name="Fly by hand").click()
    page.wait_for_selector(".fly-pop")
    page.evaluate("""() => { const i = document.createElement('input'); i.type = 'text'; i.id = 'flytype'; i.title = 'x'; document.body.appendChild(i); i.focus(); }""")
    page.keyboard.type("wasd qe")
    page.wait_for_timeout(300)
    assert page.locator("#flytype").input_value() == "wasd qe" and not sent(mock, "humanfly", n3)
    page.evaluate("document.querySelector('#flytype').remove()")
    page.keyboard.press("v")
    page.wait_for_function("document.querySelector(\"[data-ui='monitors.fly']\").textContent === 'FLY OFF'", timeout=3000)
    assert not bad, bad
    page.close()


def test_browser_fly_pads_and_buttons_do_what_the_keys_do(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.get_by_role("button", name="Fly by hand").click()
    page.wait_for_selector(".fly-pop")
    assert "Off." in page.locator(".fly-pop .sp-status").inner_text()
    n0 = len(mock.log)
    page.get_by_role("button", name="Start or stop flying by hand").click()
    page.wait_for_function("document.querySelector('.fly-pop .sp-start').textContent === 'Stop'", timeout=3000)
    page.get_by_role("button", name="Fly the model").click()
    page.wait_for_function("document.querySelector(\"[data-ui='monitors.fly']\").textContent === 'FLY: MODEL'", timeout=3000)
    assert dict(cmd="humanfly", mode="model") in sent(mock, "humanfly", n0)
    box = page.get_by_role("button", name="Move pad", exact=True).bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    n1 = len(mock.log)
    page.mouse.move(cx, cy)
    page.mouse.down()
    page.mouse.move(cx + box["width"] * 0.45, cy - box["height"] * 0.45, steps=4)
    page.wait_for_timeout(200)
    a = last_axes(mock, n1)["axes"]
    assert a["x"] == 1 and a["z"] == 1 and a["lx"] == 0                   # right and up on the pad: right and forward
    page.mouse.up()
    page.wait_for_timeout(200)
    assert last_axes(mock, n1)["axes"] == ZERO                            # let go: at rest
    n2 = len(mock.log)
    up = page.get_by_role("button", name="Fly up").bounding_box()
    page.mouse.move(up["x"] + 5, up["y"] + 5)
    page.mouse.down()
    page.wait_for_timeout(200)
    assert last_axes(mock, n2)["axes"] == dict(ZERO, y=1)
    page.mouse.up()
    page.wait_for_timeout(200)
    assert last_axes(mock, n2)["axes"] == ZERO
    page.get_by_role("button", name="Fly speed fast").click()
    page.get_by_role("button", name="Stop flying where it is").click()
    page.get_by_role("button", name="Put back what you moved").click()
    page.get_by_label("Full show camera waits").select_option("30")
    page.get_by_label("Show the FLY sign on the output").check()
    page.wait_for_timeout(400)
    got = sent(mock, "humanfly", n2)
    assert got and any(c.get("fast") is True for c in got) and dict(cmd="humanfly", stop=True) in got and dict(cmd="humanfly", reset=True) in got
    assert dict(cmd="humanfly", idle_s=30) in got and dict(cmd="humanfly", on_output=True) in got
    live = gj(d["port"], "/api/live")["humanfly"]
    assert live["idle_s"] == 30 and live["on_output"] is True and live["mode"] == "model"
    assert not bad, bad
    page.close()


@pytest.mark.parametrize("size", [(1280, 720), (1440, 900)])
def test_browser_the_fly_button_sits_on_the_output_monitor_and_its_panel_stays_on_screen(browser, fresh, size):
    d = fresh()
    page, bad = open_panel(browser, d["url"], size=size)
    r = page.evaluate("""() => { const m = document.querySelector('#midbar'); return { h: m.getBoundingClientRect().height, over: m.scrollWidth - m.clientWidth,
        page: document.documentElement.scrollWidth - window.innerWidth }; }""")
    assert r["h"] <= 112 and r["over"] <= 1 and r["page"] <= 0, r
    fit = page.evaluate("""() => { const b = document.querySelector("[data-ui='monitors.fly']").getBoundingClientRect(), m = document.querySelector('.monbox.out').getBoundingClientRect();
        return { inside: b.left >= m.left && b.right <= m.right && b.top >= m.top && b.bottom <= m.bottom, h: b.height, w: b.width, share: b.width * b.height / (m.width * m.height) }; }""")
    assert fit["inside"] and fit["h"] >= 24 and fit["w"] >= 48 and fit["share"] < 0.12, fit      # on the picture it flies, hiding little of it
    page.get_by_role("button", name="Fly by hand").click()
    page.wait_for_selector(".fly-pop")
    box = page.locator(".popover").bounding_box()
    assert box["x"] >= 0 and box["y"] >= 0 and box["x"] + box["width"] <= size[0] and box["y"] + box["height"] <= size[1], box
    pads = page.evaluate("[...document.querySelectorAll('.fly-pad')].map((p) => p.getBoundingClientRect().width)")
    assert len(pads) == 2 and min(pads) >= 96                             # big enough for a finger
    assert not bad, bad
    page.close()


def test_browser_another_menu_keeps_its_keys_while_fly_is_on(browser, fresh):
    """Review 2026-12-14: the fly keys ran before the open-menu check, so W A S D flew behind any menu."""
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.keyboard.press("v")
    page.wait_for_function("document.querySelector(\"[data-ui='monitors.fly']\").textContent === 'FLY: CAMERA'", timeout=3000)
    page.wait_for_timeout(300)
    page.get_by_role("button", name="Load").click()
    page.wait_for_selector(".popover")
    n0 = len(mock.log)
    for key in ("w", "ArrowLeft", "c", "z", "v"):
        page.keyboard.press(key)
    page.wait_for_timeout(300)
    assert not sent(mock, "humanfly", n0), sent(mock, "humanfly", n0)     # the menu is open: the letters and arrows are its own
    assert page.locator(".popover").count() == 1
    page.keyboard.press("Space")                                          # the show keys keep their meaning behind a menu: in FLY, Stop
    page.keyboard.press("r")
    page.wait_for_timeout(300)
    assert sent(mock, "humanfly", n0) == [dict(cmd="humanfly", stop=True), dict(cmd="humanfly", reset=True)]
    assert not sent(mock, "go", n0) and not sent(mock, "resync", n0)
    page.keyboard.press("Escape")
    page.wait_for_selector(".popover", state="detached")
    # the FLY panel is a menu too, and there the keys fly
    page.get_by_role("button", name="Fly by hand").click()
    page.wait_for_selector(".fly-pop")
    n1 = len(mock.log)
    page.keyboard.down("w")
    page.wait_for_timeout(150)
    assert last_axes(mock, n1)["axes"] == dict(ZERO, z=1)
    page.keyboard.up("w")
    assert not bad, bad
    page.close()


def test_browser_making_the_fly_button_again_adds_no_second_set_of_listeners(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    n = page.evaluate("""async () => {
        const fly = await import('/static/fly.js');
        let n = 0;
        const d0 = document.addEventListener.bind(document), w0 = window.addEventListener.bind(window);
        document.addEventListener = (...a) => { n += 1; return d0(...a); };
        window.addEventListener = (...a) => { n += 1; return w0(...a); };
        fly.flyButton(); fly.flyButton();
        document.addEventListener = d0; window.addEventListener = w0;
        return n; }""")
    assert n == 0                                                         # the page made it once already: that set is the only one
    assert not bad, bad
    page.close()
