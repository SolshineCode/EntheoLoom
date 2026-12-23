"""The touch mapping page (stage/panel/touchmap.js, touchscan.js) in a real browser with real touches, against the practice server
(the engine's own mapping store, a simulated room for the camera). TOUCH_SHOTS names a folder for pictures."""
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage_panel_static import browser, fresh, sent, wait_for  # noqa: E402,F401

SHOTS = os.environ.get("TOUCH_SHOTS")
# css pixels, Windows scaling: the tablet at 1366 x 768, at 1920 x 1080 with 150 %, with 200 %, and a phone
SIZES = {"tablet-768": ((1366, 768), 1), "tablet-1080-150": ((1280, 720), 1.5), "tablet-1080-200": ((960, 540), 2), "phone": ((390, 844), 3)}
LEAN = dict(active=True, preset="venue11", mapping=dict(on=True, size="auto", ladder=True, level=0, words="30 pictures a second, in time."))


class Touch:
    """One finger."""

    def __init__(self, page):
        self.page, self.cdp = page, page.context.new_cdp_session(page)

    def send(self, kind, x=None, y=None):
        self.cdp.send("Input.dispatchTouchEvent", dict(type=kind, touchPoints=[] if x is None else [dict(x=x, y=y)]))

    def drag(self, a, b, steps=8, hold=None):
        self.send("touchStart", *a)
        for k in range(1, steps + 1):
            self.send("touchMove", a[0] + (b[0] - a[0]) * k / steps, a[1] + (b[1] - a[1]) * k / steps)
            time.sleep(0.03)
        if hold:
            hold()
        self.send("touchEnd")

    def tap(self, x, y):
        self.send("touchStart", x, y)
        self.send("touchEnd")


@pytest.fixture
def tablet(browser, fresh):  # noqa: F811
    made = []

    def make(size="tablet-768", lean=True, displays=2, path="map=1", permit=True):
        d = fresh()
        m = d["mock"]
        if displays == 1:
            m.dev_window.infos = m.dev_window.infos[:1]
            m.dev_window.changed()
        if lean:
            m.lean = dict(LEAN)
            if permit:
                from stage.lean.cammap import LeanAutoMap
                m.automap = LeanAutoMap(m.mapping, Path(m._map_dir.name) / "lean_scan", devices=m.wall_devices, names=lambda: ["Front", "Rear"])
        (w, h), scale = SIZES[size]
        ctx = browser.new_context(viewport=dict(width=w, height=h), device_scale_factor=scale, has_touch=True)
        page = ctx.new_page()
        bad = []
        page.on("pageerror", lambda e: bad.append(str(e)))
        page.on('console', lambda c: bad.append(c.text) if c.type == 'error' and 'Failed to load' not in c.text else None)
        page.goto(d["url"] + "&phone=1&" + path)
        if "map=1" in path:
            page.wait_for_selector(".tm-frame", state="attached")
        made.append(ctx)
        return page, m, Touch(page), bad
    yield make
    for c in made:
        c.close()


def shot(page, name):
    if SHOTS:
        Path(SHOTS).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(SHOTS) / f"{name}.png"))


def surfaces(m):
    return m.mapping.output().set.surfaces


def dot(page, i):
    b = page.locator(f".tm-dot[data-i='{i}']").bounding_box()
    return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2


def button(page, name, exact=True):
    return page.locator(".tm").get_by_role("button", name=name, exact=exact)


def add(page, m):
    n = len(surfaces(m))
    button(page, "+ Four corners").tap()
    assert wait_for(lambda: len(surfaces(m)) == n + 1)
    page.wait_for_selector(".tm-dot[data-i='3']")


@pytest.mark.parametrize("size", list(SIZES))
def test_one_finger_fits_a_surface_on_every_size(tablet, size):
    page, m, touch, bad = tablet(size)
    assert wait_for(lambda: m.mapping.packet()["outline"]), "the wall shows the outlines meanwhile"
    add(page, m)
    for i in range(4):                                          # corners: easy to hit, and never off the page
        b = page.locator(f".tm-dot[data-i='{i}']").bounding_box()
        assert b["width"] >= 28 and b["x"] >= 0 and b["y"] >= 0
    small = page.evaluate("[...document.querySelectorAll('.tm button')].filter(b => b.offsetParent && (b.offsetHeight < 48 || b.offsetWidth < 48)).map(b => b.textContent)")
    assert not small, small
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth && document.querySelector('.tm').scrollWidth <= innerWidth")
    before = [list(p) for p in surfaces(m)[0]["corners"]]
    x, y = dot(page, 0)
    lens = []
    touch.drag((x + 14, y + 10), (x - 26, y - 20), hold=lambda: (page.wait_for_timeout(120), lens.append(page.locator(".tm-lens").is_visible()), shot(page, f"{size}-drag")))
    assert lens == [True], "the magnifier is there while a corner moves"
    assert wait_for(lambda: surfaces(m)[0]["corners"][0] != before[0])
    page.wait_for_timeout(700)
    now = surfaces(m)[0]["corners"]
    assert now[0][0] < before[0][0] and now[0][1] < before[0][1] and now[1:] == before[1:]
    x2, y2 = dot(page, 0)
    assert abs(x2 - (x - 40)) < 9 and abs(y2 - (y - 30)) < 9, "it moves as far as the finger, not to the finger"
    button(page, "Undo").tap()
    assert wait_for(lambda: surfaces(m)[0]["corners"] == before), "a whole drag is one step back"
    assert not page.locator(".tm-lens").is_visible() and not bad, bad
    shot(page, size)


def test_arrows_move_the_chosen_corner_or_everything(tablet):
    page, m, touch, bad = tablet()
    add(page, m)
    a = [list(p) for p in surfaces(m)[0]["corners"]]
    page.wait_for_timeout(300)
    touch.tap(*dot(page, 1))
    page.wait_for_function("document.querySelector('.tm-side').innerText.includes('top right corner')")
    button(page, "Fine").tap()
    button(page, "Move right").tap()
    assert wait_for(lambda: surfaces(m)[0]["corners"][1][0] == a[1][0] + 1) and surfaces(m)[0]["corners"][0] == a[0]
    button(page, "Whole surface").tap()
    button(page, "Coarse").tap()
    button(page, "Move down").tap()
    assert wait_for(lambda: surfaces(m)[0]["corners"][0][1] == a[0][1] + 20 and surfaces(m)[0]["corners"][2][1] == a[2][1] + 20)
    assert not bad


def test_dragging_inside_moves_the_whole_surface_and_taps_choose(tablet):
    page, m, touch, bad = tablet()
    add(page, m)
    a = [list(p) for p in surfaces(m)[0]["corners"]]
    page.wait_for_timeout(300)
    (x0, y0), (x2, y2) = dot(page, 0), dot(page, 2)
    mid = ((x0 + x2) / 2, (y0 + y2) / 2)
    touch.drag(mid, (mid[0] - 60, mid[1] - 45))
    page.wait_for_timeout(700)
    b = surfaces(m)[0]["corners"]
    d = [(q[0] - p[0], q[1] - p[1]) for p, q in zip(a, b)]
    assert d[0][0] < -30 and all(abs(v[0] - d[0][0]) < 0.1 and abs(v[1] - d[0][1]) < 0.1 for v in d), d
    add(page, m)
    assert wait_for(lambda: m.mapping.output().set.sel == 2)
    page.locator(".tm-chip").first.tap()
    assert wait_for(lambda: m.mapping.output().set.sel == 1) and not bad


def test_an_outline_is_drawn_by_tapping_its_corners(tablet):
    page, m, touch, bad = tablet()
    button(page, "+ Draw an outline").tap()
    box = page.locator(".tm-stage").bounding_box()
    at = lambda u, v: (box["x"] + u * box["width"], box["y"] + v * box["height"])     # noqa: E731
    for p in ((0.3, 0.3), (0.5, 0.22), (0.7, 0.35), (0.66, 0.7), (0.35, 0.68)):
        touch.tap(*at(*p))
        page.wait_for_timeout(60)
    shot(page, "drawing")
    button(page, "Close the outline").tap()
    assert wait_for(lambda: len(surfaces(m)) == 1)
    s = surfaces(m)[0]
    assert s["shape"] == "poly" and len(s["mask"]) == 5
    page.wait_for_selector(".tm-dot[data-i='4']")
    button(page, "+ Point").tap()
    assert wait_for(lambda: len(surfaces(m)[0]["mask"]) == 6)
    button(page, "- Point").tap()
    assert wait_for(lambda: len(surfaces(m)[0]["mask"]) == 5)
    button(page, "Undo").tap(), button(page, "Undo").tap(), button(page, "Undo").tap()
    assert wait_for(lambda: surfaces(m) == []) and not bad


def test_what_a_surface_shows_its_curve_and_taking_it_away(tablet):
    from stage.mapping import warp
    page, m, touch, bad = tablet()
    add(page, m)
    for name, want in (("Lines", "glow"), ("Black", "black"), ("Film", "main")):
        button(page, name).tap()
        assert wait_for(lambda w=want: surfaces(m)[0]["content"] == w)
    button(page, "Column").tap()
    assert wait_for(lambda: warp.active(surfaces(m)[0]))
    page.wait_for_timeout(300)
    shot(page, "curved")
    button(page, "Flat").tap()
    assert wait_for(lambda: not warp.active(surfaces(m)[0]) or abs(warp.at_points(surfaces(m)[0]["warp"], [[0.5, 0.5]])[0][0] - 0.5) < 1e-6)
    button(page, "Remove it").tap()
    assert wait_for(lambda: surfaces(m) == [])
    button(page, "Undo").tap()
    assert wait_for(lambda: len(surfaces(m)) == 1) and not bad


def test_it_says_what_to_do_about_the_projector(tablet):
    page, m, _, bad = tablet(displays=1)
    page.wait_for_function("document.querySelector('.tm-side').innerText.includes('Only one screen is connected')")
    assert "Extend, not Duplicate" in page.locator(".tm-side").inner_text()
    shot(page, "one-screen")
    page, m, _, bad2 = tablet()
    button(page, "Show it on screen 2", exact=False).tap()
    page.wait_for_function("document.querySelector('.tm-side').innerText.includes('Do you see the picture on the projector')")
    button(page, "Yes, keep it").tap()
    page.wait_for_function("!document.querySelector('.tm-screens').offsetParent")
    assert m.dev_window.at is not None and not bad and not bad2


def test_speed_words_and_the_size_are_there_in_lean_mode_only(tablet):
    page, m, _, bad = tablet()
    page.wait_for_function("document.querySelector('.tm-side').innerText.includes('30 pictures a second, in time.')")
    page.locator(".tm-select[aria-label='Size the mapped picture is drawn at']").select_option("854x480")
    assert wait_for(lambda: any(c.get("lean_map") == dict(size="854x480") for c in sent(m, "settings")))
    page, m, _, bad2 = tablet(lean=False)
    page.wait_for_timeout(500)
    assert "Does this computer keep up?" not in page.locator(".tm-side").inner_text() and not bad and not bad2


def test_done_puts_the_wall_back_and_blackout_is_always_there(tablet):
    page, m, _, bad = tablet(path="x=1")
    page.get_by_role("button", name="MAP THE WALL").tap()
    page.wait_for_selector(".tm-frame", state="attached")
    assert wait_for(lambda: m.mapping.packet()["outline"])
    button(page, "BLACKOUT").tap()
    assert wait_for(lambda: m.black_stored is not None)
    page.wait_for_function("document.querySelector('.tm-words').innerText.includes('BLACKOUT is on')")
    button(page, "BLACKOUT").tap()
    assert wait_for(lambda: m.black_stored is None)
    button(page, "Done").tap()
    assert wait_for(lambda: not m.mapping.packet()["outline"]) and page.locator(".tm").count() == 0 and not bad


def test_the_camera_is_asked_for_warned_about_visible_and_locked_again(tablet):
    pytest.importorskip("cv2")
    page, m, _, bad = tablet()
    scan = page.locator("[data-ui='tm.scan']")
    page.wait_for_function("document.querySelector('[data-ui=\"tm.scan\"]').innerText.includes('locked in Lean Mode')")
    words = scan.inner_text()
    assert "at most twice a second" in words and "stay on this computer" in words and "never stays allowed after a restart" in words
    allow = button(page, "Allow camera for mapping")
    assert allow.is_disabled() and page.locator("[data-ui='camera-notice']").count() == 0
    scan.scroll_into_view_if_needed()
    shot(page, "camera-locked")
    page.locator("#tm-agree").check()
    allow.tap()
    page.wait_for_selector("[data-ui='camera-notice']")
    assert m.automap.permit.on
    button(page, "Scan the wall").tap()
    page.wait_for_function("document.querySelector('[data-ui=\"tm.scan\"]').innerText.includes('Let go of the tablet')")
    page.wait_for_function("document.querySelector('[data-ui=\"tm.scan\"]').innerText.includes('Use these')", timeout=120000)
    page.wait_for_selector("[data-ui='camera-notice']", state="detached")
    assert not m.automap.permit.on and surfaces(m) == []
    page.wait_for_timeout(400)
    scan.scroll_into_view_if_needed()
    shot(page, "camera-found")
    button(page, "Use these").tap()
    assert wait_for(lambda: len(surfaces(m)) >= 1)
    page.wait_for_selector(".tm-dot")
    shot(page, "camera-used")
    assert not bad, bad


def test_leaving_the_page_locks_the_camera(tablet):
    page, m, _, bad = tablet()
    page.locator("#tm-agree").check()
    button(page, "Allow camera for mapping").tap()
    page.wait_for_selector("[data-ui='camera-notice']")
    button(page, "Done").tap()
    assert wait_for(lambda: not m.automap.permit.on) and not bad
    page.wait_for_selector("[data-ui='camera-notice']", state="detached")


def test_one_tap_plays_a_show_and_a_scan_stops_it(tablet):
    pytest.importorskip("cv2")
    page, m, _, bad = tablet(path="x=1")
    page.get_by_role("button", name="PLAY A SHOW").tap()
    assert wait_for(lambda: m.showpilot.on)
    page.get_by_role("button", name="STOP THE SHOW").wait_for()
    shot(page, "first-page")
    page.get_by_role("button", name="MAP THE WALL").tap()
    page.locator("#tm-agree").check()
    button(page, "Allow camera for mapping").tap()
    button(page, "Scan the wall").tap()
    assert wait_for(lambda: m.automap.working() or m.automap.phase == "review", 25) and not m.showpilot.on and not bad, bad


def test_a_browser_that_goes_away_leaves_nothing_on_the_wall(tablet):
    page, m, _, bad = tablet()
    page.locator("#tm-agree").check()
    button(page, "Allow camera for mapping").tap()
    assert wait_for(lambda: m.automap.permit.on and m.mapping.packet()["outline"])
    page.goto("about:blank")
    assert wait_for(lambda: not m.mapping.packet()["outline"] and not m.automap.permit.on) and not bad


def test_the_scan_card_does_not_hammer_the_server(tablet):
    page, m, _, bad = tablet()
    page.wait_for_timeout(1000)
    asked = []
    page.on("request", lambda r: asked.append(r.url) if "/api/automap" in r.url else None)
    end = time.time() + 3
    while time.time() < end:                                    # the revision moves with every camera picture
        with m.automap.lock:
            m.automap._changed()
        page.wait_for_timeout(20)
    assert 3 <= len(asked) <= 40, len(asked)
