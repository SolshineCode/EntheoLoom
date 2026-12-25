"""The first steps screen (stage/panel/welcome.js) in a real browser against the practice server: the real stage.placement
over a made-up window, a fake download. WELCOME_SHOTS names a folder for pictures of every state."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_stage_panel_static import browser, fresh, open_panel, sent, wait_for  # noqa: E402,F401

SHOTS = os.environ.get("WELCOME_SHOTS")


def shot(page, name):
    if SHOTS:
        Path(SHOTS).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(SHOTS) / f"{name}.png"))


def text(page):
    return page.locator(".wl").inner_text()


def has(page, words, ms=8000):
    page.wait_for_function("(w) => { const e = document.querySelector('.wl'); return e && e.innerText.includes(w); }", arg=words, timeout=ms)


def click(page, name):
    page.locator(".wl").get_by_role("button", name=name, exact=True).click()


@pytest.fixture
def new(browser, fresh):  # noqa: F811
    """A new installation: nothing in the library, the first steps not seen."""
    pages = []

    def make(size=(1440, 900), seen=False, **kw):
        d = fresh()
        m = d["mock"]
        m.welcome_pending = True
        m.clips.clear()
        m.starter_n, m.starter_step = 6, 0.25
        for k, v in kw.items():
            setattr(m, k, v)
        page, bad = open_panel(browser, d["url"], seen=seen, size=size)
        page.wait_for_selector(".wl")
        has(page, "screens" if len(m.dev_window.infos) > 1 else "one screen")
        pages.append(page)
        return page, m, bad
    yield make
    for p in pages:
        p.close()


def test_nobody_who_already_plays_sees_it(browser, fresh):  # noqa: F811
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    page.wait_for_timeout(800)
    assert page.locator(".wl").count() == 0 and page.locator(".qs").count() == 0
    # it is one press away
    page.keyboard.press("?")
    page.locator(".qs").get_by_role("button", name="First steps").click()
    page.wait_for_selector(".wl")
    assert page.locator(".qs").count() == 0
    page.keyboard.press("Escape")
    page.wait_for_selector(".wl", state="detached")
    assert not bad, bad
    page.close()


def test_the_whole_way_through(new):
    page, m, bad = new()
    page.wait_for_timeout(500)
    assert page.locator(".qs").count() == 0                                    # not the quick start on top of it
    t = text(page)
    assert "1 of 3" in t and "2 screens" in t and "Screen 2 (1280 x 800, EPSON EB-W06)" in t and "Generic" not in t
    # the screen of this page is named and not suggested, but never taken away: the guess can be wrong, and a try goes back
    assert "this page" in t and page.locator(".wl").get_by_role("button", name="Show the picture on Screen 1").inner_text() == "Use it anyway"
    shot(page, "1-screens")
    click(page, "Show the numbers")
    assert wait_for(lambda: m.dev_window.shown == 1)
    click(page, "Show the picture on Screen 2")
    has(page, "The picture is now on Screen 2")
    assert m.dev_window.at[0] == "EPSON EB-W06"
    assert "goes back by itself in" in text(page) and page.locator(".wl").get_by_role("button", name="Next").is_disabled()
    assert page.evaluate("document.activeElement.textContent") == "No, put it back"
    shot(page, "1-trying")
    click(page, "Yes, keep it")
    has(page, "remembers this")
    assert m.dev_settings.get("monitor")["name"] == "EPSON EB-W06"
    shot(page, "1-kept")
    click(page, "Next")
    has(page, "6 free loops")
    assert "MB to download" in text(page) and "87.9 GB of free space" in text(page) and "CC BY-SA 4.0" in text(page)
    shot(page, "2-offer")
    click(page, "Download the loops")
    has(page, "Getting the loops")
    assert page.locator(".wl").get_by_role("button", name="Next").is_disabled()
    has(page, "enough to start")
    assert page.locator(".wl").get_by_role("button", name="Next").is_enabled()
    shot(page, "2-running")
    has(page, "The loops are here", 12000)
    shot(page, "2-done")
    click(page, "Next")
    has(page, "Play some music")
    shot(page, "3-play")
    click(page, "Play a show")
    assert wait_for(lambda: m.showpilot.on)
    has(page, "Playing. Look at the picture on Screen 2")
    shot(page, "3-playing")
    click(page, "Done")
    page.wait_for_selector(".wl", state="detached")
    assert not m.welcome_pending and m.showpilot.on and not m.showpilot.paused  # closing it does not pause the show
    page.reload()
    page.wait_for_selector(".grid .colhead")
    page.wait_for_timeout(700)
    assert page.locator(".wl").count() == 0 and page.locator(".qs").count() == 0
    assert not bad, bad


def test_a_picture_nobody_keeps_comes_back(new):
    page, m, bad = new()
    click(page, "Show the picture on Screen 2")
    has(page, "The picture is now on Screen 2")
    m.outputs.placer._trial["until"] = 0
    has(page, "went back to where it was")
    assert m.dev_window.at is None and page.evaluate("document.querySelector('.wl').contains(document.activeElement)")
    shot(page, "1-went-back")
    # Escape during a trial puts it back and stays here; the second Escape leaves
    click(page, "Show the picture on Screen 2")
    has(page, "The picture is now on Screen 2")
    page.keyboard.press("Escape")
    assert wait_for(lambda: m.dev_window.at is None)
    has(page, "2 screens")
    page.keyboard.press("Escape")
    page.wait_for_selector(".wl", state="detached")
    assert not m.welcome_pending
    assert not bad, bad


def test_one_screen_says_how_to_add_a_projector_and_notices_it(new):
    page, m, bad = new()
    m.dev_window.infos = m.dev_window.infos[:1]
    m.dev_window.changed()
    has(page, "one screen")
    assert "Windows key" in text(page) and "Extend" in text(page)
    assert page.locator(".wl").get_by_role("button", name="Show the numbers").count() == 0
    shot(page, "1-one-screen")
    m.dev_window.infos = m.dev_window.infos + [("EPSON EB-W06", 1280, 800, 1920, 0)]
    m.dev_window.changed()
    has(page, "2 screens")
    assert not bad, bad


def to_loops(page):
    click(page, "Next")
    has(page, "2 of 3")


def test_no_internet_then_try_again(new):
    page, m, bad = new(starter_offline=True)
    to_loops(page)
    has(page, "No internet connection")
    assert "terminal" not in text(page)
    shot(page, "2-offline")
    m.starter_offline = False
    click(page, "Try again")
    has(page, "The loops are here", 12000)
    assert [b for b in bad if "/api/library/starter" not in b] == [], bad


def test_a_full_disk(new):
    page, m, bad = new(starter_free_mb=100.0)
    to_loops(page)
    has(page, "Not enough space")
    assert "100 MB is left" in text(page) and page.locator(".wl").get_by_role("button", name="Download the loops").count() == 0
    shot(page, "2-disk")
    m.starter_free_mb = 90000.0
    click(page, "Try again")
    has(page, "The loops are here", 12000)
    assert not bad, bad


def test_cancel_and_go_on(new):
    page, m, bad = new(starter_step=0.6)
    to_loops(page)
    click(page, "Download the loops")
    has(page, "Getting the loops")
    click(page, "Cancel the download")
    has(page, "Download stopped")
    shot(page, "2-cancelled")
    m.starter_step = 0.05
    click(page, "Go on with the download")
    has(page, "The loops are here", 12000)
    assert not bad, bad


def test_play_with_nothing_to_play_says_what_to_do(new):
    page, m, bad = new()
    to_loops(page)
    has(page, "free loops")
    click(page, "Next")
    has(page, "3 of 3")
    m.comp.decks[0].slots.clear()
    click(page, "Play a show")
    assert wait_for(lambda: m.showpilot.on)
    assert not bad, bad


def test_by_keyboard_alone(new):
    page, m, bad = new()
    inside = "document.querySelector('.wl').contains(document.activeElement)"
    n0 = len(m.log)
    page.locator(".wl").get_by_role("button", name="Show the numbers").focus()     # the list is drawn anew under the focus
    m.dev_window.infos = m.dev_window.infos + [("Sony", 1280, 720, 3200, 0)]
    m.dev_window.changed()
    has(page, "3 screens")
    assert page.evaluate("document.activeElement.textContent") == "Show the numbers"
    for _ in range(12):                                                          # Tab goes round inside the card
        page.keyboard.press("Tab")
        assert page.evaluate(inside)
    page.keyboard.press("t")                                                     # the panel's own keys are off behind it
    page.locator(".wl").get_by_role("button", name="Next").focus()
    page.keyboard.press("Enter")
    has(page, "2 of 3")
    has(page, "free loops")
    page.locator(".wl").get_by_role("button", name="Next").focus()
    page.keyboard.press("Space")
    has(page, "3 of 3")
    assert not sent(m, "tap", n0) and not sent(m, "go", n0)
    page.keyboard.press("Escape")
    page.wait_for_selector(".wl", state="detached")
    assert not bad, bad


@pytest.mark.parametrize("size", [(800, 600), (1000, 480)])
def test_in_a_low_window_the_words_never_run_into_the_buttons(new, size):
    """The bar with BLACKOUT stays above it, so little height is left: then the page scrolls, and the last button can still be reached."""
    page, m, bad = new(size=size)
    for part in range(3):
        over = page.evaluate("""() => { const w = document.querySelector('.wl'), k = [...w.children].filter((e) => e.getClientRects().length).map((e) => {
            const deep = Math.max(e.getBoundingClientRect().bottom, ...[...e.querySelectorAll('*')].map((c) => c.getBoundingClientRect().bottom)); return [e.getBoundingClientRect().top, deep]; });
            return k.slice(1).map((b, i) => k[i][1] - b[0]); }""")
        assert max(over) <= 1, (part, over)
        assert page.evaluate("document.querySelector('.wl').getBoundingClientRect().top >= document.querySelector('#topbar').getBoundingClientRect().bottom - 1"), "never over the bar with BLACKOUT"
        page.evaluate("() => { const w = document.querySelector('.wl'); w.scrollTop = w.scrollHeight; }")
        assert page.evaluate("(() => { const r = document.querySelector('.wl-foot').lastElementChild.getBoundingClientRect(), e = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2); return !!e && !!e.closest('.wl-foot'); })()")
        shot(page, f"low-{size[1]}-{part}")
        if part < 2:
            click(page, "Next")
            has(page, f"{part + 2} of 3")
    assert not bad, bad


@pytest.mark.parametrize("size", [(360, 640), (800, 600)])
def test_narrow_windows(new, size):
    page, m, bad = new(size=size, starter_step=0.6)
    fits = "(() => { const w = document.querySelector('.wl'); return w.scrollWidth <= w.clientWidth && w.getBoundingClientRect().right <= innerWidth; })()"
    assert page.evaluate(fits)
    assert page.evaluate("document.querySelector('.wl-slot').lastElementChild.getBoundingClientRect().bottom <= document.querySelector('.wl-foot').getBoundingClientRect().top")
    shot(page, f"narrow-{size[0]}-1")
    to_loops(page)
    has(page, "free loops")
    assert page.evaluate(fits)
    click(page, "Download the loops")
    has(page, "Getting the loops")
    assert page.evaluate(fits)
    shot(page, f"narrow-{size[0]}-2")
    assert not bad, bad


GROUPS = [dict(id="depth", title="Depth and figures", words="moving blocks, a jaguar, neon hands", lean=False, clips=10, mb=700.0),
          dict(id="depth-small", title="Depth and figures, small", words="for Lean Mode", lean=True, clips=10, mb=300.0)]


def test_further_groups_are_ticked_one_by_one_and_never_by_themselves(new):
    page, m, bad = new()
    m.starter_groups = [dict(g) for g in GROUPS]
    click(page, "Skip this step") if page.locator(".wl").get_by_role("button", name="Skip this step").count() else page.locator(".wl").get_by_role("button", name="Next").click()
    has(page, "Depth and figures, 10 loops")
    t = text(page)
    assert "Together 124 MB" in t and "for Lean Mode" not in t, "only the pack itself is ticked, and the small versions are not offered here"
    shot(page, "2-groups")
    page.locator(".wl-pick", has_text="Depth and figures").click()
    has(page, "Together 824 MB")
    page.locator(".wl-pick", has_text="free loops").click()
    has(page, "Together 700 MB")
    click(page, "Download the loops")
    assert wait_for(lambda: m.starter_asked == dict(groups=["depth"], base=False)) and not bad
