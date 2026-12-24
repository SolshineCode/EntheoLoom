"""BLACKOUT, FREEZE and who plays can be reached at every moment: on every page and size, and while anything lies over the page (the quick
start, the first steps, a question, the Sound sheet, the import sheet, the theme sheet, a menu). "Reached" is what a finger at that place hits."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_stage_panel_static import SEEN, browser, fresh, sent, wait_for  # noqa: E402,F401

SIZES = {"desktop": (1920, 1080, ""), "laptop": (1280, 720, ""), "tablet": (1024, 768, ""), "portrait": (800, 1280, ""), "small": (390, 844, "&phone=0"),
         "phone": (390, 844, "&phone=1"), "phone-on-its-side": (844, 390, "&phone=1"), "small-phone": (320, 568, "&phone=1")}
HIT = """(ui) => { const e = [...document.querySelectorAll('[data-ui="' + ui + '"]')].find((x) => x.getClientRects().length);
    if (!e) return 'not on the page'; const r = e.getBoundingClientRect();
    if (r.top < 0 || r.left < 0 || r.right > innerWidth + 1 || r.bottom > innerHeight + 1) return 'outside the window ' + [r.left, r.top, r.right, r.bottom].map(Math.round);
    for (const [x, y] of [[.5, .5], [.1, .2], [.9, .8]]) { const t = document.elementFromPoint(r.left + r.width * x, r.top + r.height * y);
        if (!t || !(e === t || e.contains(t))) return 'covered by ' + (t ? t.className || t.tagName : 'nothing'); }
    return 'ok'; }"""


def open_at(browser, url, size, seen=True):  # noqa: F811
    w, h, q = SIZES[size]
    page = browser.new_page(viewport={"width": w, "height": h})
    if seen:
        page.add_init_script(SEEN)
    page.goto(url + q)
    page.wait_for_selector(".phone-root .phone-go" if "phone=1" in q else ".cell[data-clip]", timeout=45000)
    return page, "phone=1" in q


def check(page, phone, what):
    page.wait_for_timeout(120)
    pre = "phone" if phone else "midbar"
    for ui in (f"{pre}.blackout", f"{pre}.freeze", "topbar.who"):
        got = page.evaluate(HIT, ui)
        assert got == "ok", (what, ui, got)


@pytest.mark.parametrize("size", SIZES)
def test_on_the_very_first_visit_and_scrolled_to_the_end(browser, fresh, size):  # noqa: F811
    """A browser that has not seen the panel: the quick start opens by itself."""
    d = fresh()
    page, phone = open_at(browser, d["url"], size, seen=False)
    page.wait_for_timeout(900)
    check(page, phone, "first visit")
    if phone:
        assert page.locator(".qs").count() == 0, "its cards are about the desktop panel"
    else:
        assert page.locator(".qs").count() == 1
        for _ in range(5):
            page.locator(".qs").get_by_role("button", name="Next").click()
            check(page, phone, "quick start")
        page.keyboard.press("Escape")
    page.evaluate("() => { for (const e of [document.body, document.documentElement]) e.scrollTop = 1e6; }")
    if phone or size in ("tablet", "portrait", "small"):
        assert page.evaluate("Math.max(document.body.scrollTop, document.documentElement.scrollTop)") > 100, "it did scroll"
    check(page, phone, "scrolled to the end")
    page.locator(f'[data-ui="{"phone" if phone else "midbar"}.blackout"]').click()
    assert wait_for(lambda: d["mock"].black_stored is not None)
    page.close()


@pytest.mark.parametrize("size", [s for s in SIZES if "phone" not in s])
def test_under_every_sheet_dialog_and_menu(browser, fresh, size):  # noqa: F811
    d = fresh()
    page, phone = open_at(browser, d["url"], size)
    page.locator(".cell[data-clip]").first.click()

    def tab(name):
        page.evaluate("(n) => document.getElementById('tab-' + n).click()", name)

    def usable(sel, what):
        """What lies over the page starts below the bar: its first button can still be hit."""
        page.wait_for_selector(sel)
        check(page, phone, what)
        r = page.evaluate("(s) => { const b = document.querySelector(s).getBoundingClientRect(), t = document.querySelector('#topbar').getBoundingClientRect(); return [b.top, t.bottom, b.bottom, innerHeight]; }", sel)
        assert r[0] >= r[1] - 1, (what, "under the bar", r)
    steps = [("a question", lambda: page.locator(".filebar").get_by_role("button", name="New", exact=True).click(), ".dlg"),
             ("a text question", lambda: page.locator(".filebar").get_by_role("button", name="Save", exact=True).click(), ".dlg"),
             ("Sound sheet", lambda: page.locator(".p-clip .btn.sound").first.click(), ".drv-sheet"),
             ("full show menu", lambda: page.locator('[data-ui="midbar.showpilot"]').click(), ".popover"),
             ("sound inputs", lambda: page.locator("#midbar .meters").click(), ".popover"),
             ("first steps", lambda: (page.keyboard.press("?"), page.locator(".qs").get_by_role("button", name="First steps").click()), ".wl")]
    for what, go, sel in steps:
        go()
        usable(sel, what)
        page.keyboard.press("Escape")
        page.wait_for_selector(sel, state="detached")
    page.locator('[data-ui="midbar.showpilot"]').click()
    page.locator('[data-ui="midbar.showpilot_theme"]').click()
    usable(".setup-overlay .setup-sheet", "theme sheet")
    n = len(d["mock"].log)
    page.locator('[data-ui="midbar.blackout"]').click()                    # the press works, and the sheet stays where it was
    assert wait_for(lambda: sent(d["mock"], "blackout", n)) and page.locator(".setup-overlay .setup-sheet").count() == 1
    page.close()


def test_the_blackout_key_works_under_a_sheet_and_not_while_typing(browser, fresh):  # noqa: F811
    d = fresh()
    mock = d["mock"]
    page, _ = open_at(browser, d["url"], "laptop")
    page.locator(".cell[data-clip]").first.click()
    for go in (lambda: page.locator(".p-clip .btn.sound").first.click(), lambda: page.keyboard.press("?"), lambda: page.locator(".filebar").get_by_role("button", name="New", exact=True).click()):
        go()
        page.wait_for_selector(".drv-sheet, .qs, .dlg")
        n = len(mock.log)
        page.keyboard.press("Shift+B")
        assert wait_for(lambda: len(sent(mock, "blackout", n)) == 1)
        page.keyboard.press("Escape")
        page.wait_for_selector(".drv-sheet, .qs, .dlg", state="detached")
    page.locator(".filebar").get_by_role("button", name="Save", exact=True).click()
    n = len(mock.log)
    page.keyboard.press("Shift+B")
    page.wait_for_timeout(300)
    assert not sent(mock, "blackout", n) and page.locator(".dlg input").input_value() == "B"
    page.close()


def test_phone_shows_who_plays_and_takes_over_under_a_question(browser, fresh):  # noqa: F811
    d = fresh()
    mock = d["mock"]
    page, _ = open_at(browser, d["url"], "phone")
    page.wait_for_function("document.querySelector('.phone-root .whochip').textContent.includes('YOU PLAY')")
    mock.submit(dict(cmd="showpilot", on=True))
    page.wait_for_selector('.phone-root .whochip[data-mode="ai"]')
    page.locator(".phone-acc", has=page.locator(".phone-acc-body")).last.locator("summary").click()
    page.locator(".phone-root").get_by_role("button", name="Rotate").first.click()
    page.wait_for_selector(".dlg")
    check(page, True, "a question on the phone")
    page.locator('.phone-root [data-ui="topbar.take_over"]').click()
    assert wait_for(lambda: mock.showpilot.paused)
    page.close()
