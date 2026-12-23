"""The panel's tabs (stage/panel/tabs.js, ai_view.js, ai_state.js): no control of the panel before the tabs is lost, the tab is in the
address, what an emergency needs is on every tab, and it is always visible who plays and who changed what.

panel_controls_before_tabs.json was recorded from the panel as it was before the tabs, screen by screen. docs/PANEL_MAP.md says in words
where each of them is now. A control that is taken away or renamed on purpose must be written into MOVED here, with the reason."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_stage_panel_static import PANEL, ROOT, browser, fresh, open_panel, sent, wait_for  # noqa: E402,F401

HERE = Path(__file__).resolve().parent
BEFORE = json.loads((HERE / "panel_controls_before_tabs.json").read_text("utf-8"))
TABS = ["stage", "timeline", "mapping", "figures", "library", "ai", "sound", "setup"]
# controls that became something else: old -> what does the same now
MOVED = {
    "button: Setup": "button: Setup",                              # the button under GO is the tab
    "button: Show the clip grid": "button: Stage",
    "button: Show the timeline": "button: Timeline",
    "button: Show projection mapping": "button: Mapping",
    "button: Assistant": "button: AI",                             # a tab of the browser became a tab of the page
    "button: Dials0": "button: Dials0",
}
COLLECT = r"""() => { const out = [];
 for (const e of document.querySelectorAll('button, input, select, textarea, summary, [role=button], [role=tab]')) {
  if (e.type === 'file' || !e.getClientRects().length || e.closest('.lcard, .cell, .srow, .modelrow, .genrow, .toasts')) continue;
  const w = e.closest('label'); const cl = w && (w.querySelector('.clabel') || w.querySelector('span'));
  const lab = (e.getAttribute('aria-label') || (cl && cl.textContent) || (e.tagName !== 'SELECT' && e.textContent) || e.getAttribute('placeholder') || e.title || '').trim().replace(/\s+/g, ' ').replace('✓ ', '');
  out.push(e.tagName.toLowerCase() + ': ' + lab); }
 return out; }"""


def go(page, name):
    page.locator(f'#tabs [data-tab="{name}"]').click()
    page.wait_for_function("(n) => document.body.dataset.tab === n", arg=name)


def test_no_control_of_the_panel_before_the_tabs_is_lost(browser, fresh):  # noqa: F811
    d = fresh()
    page, bad = open_panel(browser, d["url"], size=(1920, 1080))
    found = set()

    def take():
        page.wait_for_timeout(450)
        found.update(page.evaluate(COLLECT))

    def popover(sel):
        page.locator(sel).first.click()
        take()
        page.keyboard.press("Escape")
        page.wait_for_timeout(150)
    go(page, "stage")
    page.locator('.cell[data-l="3"][data-clip], .cell[data-clip]').first.click()
    page.get_by_role("button", name="Dials").click()
    take()
    for t in ("Effects", "Sources", "Looks", "Library"):
        page.locator("#browser [role=tab]", has_text=t).click()
        take()
    for sel in ('[aria-label^="Filters"]', ".meters", '[data-ui="midbar.showpilot"]', '[data-ui="midbar.copilot"]', '[data-ui="text.open"]', '[data-ui="monitors.fly"]', ".recvid-more"):
        popover(sel)
    page.locator('[data-ui="outfx.toggle"]').click()
    take()
    page.locator('[data-ui="outfx.toggle"]').click()
    page.locator('[data-ui="midbar.showpilot"]').click()
    page.locator('[data-ui="midbar.showpilot_theme"]').click()
    take()
    page.keyboard.press("Escape")
    for name in TABS[1:]:
        go(page, name)
        take()
    old = [c for group in BEFORE.values() for c in group]
    assert len(old) > 400
    lost = sorted(c for c in old if MOVED.get(c, c) not in found)
    assert not lost, lost
    assert not bad, bad
    page.close()


def test_the_map_of_the_panel_names_every_screen_of_the_old_one():
    text = (ROOT / "docs" / "PANEL_MAP.md").read_text("utf-8").lower()
    for screen in BEFORE:
        assert screen.lower().replace("browser ", "") in text, screen


@pytest.mark.parametrize("size", [(1920, 1080), (1440, 900), (1366, 768), (1280, 720), (1200, 800), (1110, 700), (1024, 768), (800, 1280)])
def test_what_an_emergency_needs_is_in_the_same_place_on_every_tab(browser, fresh, size):  # noqa: F811
    d = fresh()
    page, bad = open_panel(browser, d["url"], size=size)
    where = {}
    d["mock"].submit(dict(cmd="cue_column", deck=0, column=2))                       # so that CANCEL is there too
    page.wait_for_selector(".gorow .cancel", state="attached")
    page.wait_for_function("!document.querySelector('.gorow .cancel').hidden")
    for name in TABS:
        go(page, name)
        page.wait_for_timeout(120)
        for ui in ("midbar.blackout", "midbar.freeze", "midbar.master", "midbar.tap", "midbar.tempo", "topbar.who"):
            b = page.locator(f'[data-ui="{ui}"]')
            assert b.count() == 1, ui
            box = b.bounding_box()
            assert box and box["x"] >= 0 and box["x"] + box["width"] <= size[0] + 1 and box["y"] >= 0 and box["y"] + box["height"] <= size[1], (name, ui, box)
            assert where.setdefault(ui, box) == box, (name, ui, where[ui], box)
        r = page.evaluate("""() => { const all = [...document.querySelectorAll('#topbar button, #topbar input, #ailane button, #midbar button, #midbar select, #filebar button, .gorow button, .showrow button')]
              .filter((e) => e.getClientRects().length).map((e) => [e, e.getBoundingClientRect()]);
            const over = [];
            for (let i = 0; i < all.length; i++) for (let j = i + 1; j < all.length; j++) {
              const [a, ra] = all[i], [b, rb] = all[j];
              if (a.closest('#topbar, #footbar') !== b.closest('#topbar, #footbar') && innerWidth <= 1100) continue;      // those two stay in sight while the page scrolls under them
              if (ra.left < rb.right - 1 && rb.left < ra.right - 1 && ra.top < rb.bottom - 1 && rb.top < ra.bottom - 1) over.push((a.ariaLabel || a.textContent) + ' / ' + (b.ariaLabel || b.textContent)); }
            const m = document.querySelector('#monitors').getBoundingClientRect();
            const out = all.filter(([e, r]) => e.closest('#monitors') && (r.right > m.right + 1 || r.bottom > m.bottom + 1)).map(([e]) => e.textContent);
            return { over, out, wide: document.documentElement.scrollWidth - innerWidth, cut: all.filter(([e]) => e.tagName === 'BUTTON' && !e.matches('.go, .lane-last, .whochip, .decks .tab') && e.scrollWidth > e.clientWidth + 2).map(([e]) => e.textContent) }; }""")
        assert not r["over"] and not r["out"] and r["wide"] <= 1 and not r["cut"], (name, size, r)
    page.locator('[data-ui="midbar.blackout"]').click()                              # and it works from the last one
    assert wait_for(lambda: sent(d["mock"], "blackout"))
    assert not bad, bad
    page.close()


def test_the_tab_is_in_the_address_survives_a_reload_and_goes_back(browser, fresh):  # noqa: F811
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    assert page.evaluate("document.body.dataset.tab") == "stage"
    go(page, "mapping")                                                              # Back from the very first step
    page.go_back()
    page.wait_for_function("document.body.dataset.tab === 'stage'")
    go(page, "library")
    assert page.evaluate("location.hash") == "#library"
    page.reload()
    page.wait_for_function("document.body.dataset.tab === 'library'")
    go(page, "mapping")
    page.wait_for_selector("#mappane:not([hidden])")
    page.go_back()
    page.wait_for_function("document.body.dataset.tab === 'library'")
    assert page.locator("#mappane").is_hidden()
    page.evaluate("history.replaceState(null, '', location.pathname)")               # no tab in the address: the last one of this browser
    page.reload()
    page.wait_for_function("document.body.dataset.tab === 'library'")
    page.goto(d["url"] + "#setup")                                                   # a link with the key and a tab
    page.wait_for_selector(".setup-sheet")
    page.goto("about:blank")
    page.goto(d["url"] + "#no-such-tab")
    page.wait_for_function("document.body.dataset.tab === 'setup'")                  # an unknown name is ignored
    assert not bad, bad
    page.close()


def test_tabs_from_the_keyboard_and_for_a_screen_reader(browser, fresh):  # noqa: F811
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    tabs = page.locator("#tabs[role=tablist] [role=tab]")
    assert tabs.all_inner_texts() == ["Stage", "Timeline", "Mapping", "Figures", "Library", "AI", "Sound & MIDI", "Setup"]
    state = "() => [...document.querySelectorAll('#tabs [role=tab]')].map((b) => [b.getAttribute('aria-selected'), b.tabIndex, !!document.getElementById(b.getAttribute('aria-controls'))])"
    assert page.evaluate(state) == [["true", 0, True]] + [["false", -1, True]] * 7
    page.locator("#tab-stage").focus()
    page.keyboard.press("ArrowRight")
    page.wait_for_function("document.body.dataset.tab === 'timeline' && document.activeElement.id === 'tab-timeline'")
    page.keyboard.press("End")
    page.wait_for_function("document.body.dataset.tab === 'setup' && document.activeElement.id === 'tab-setup'")
    page.keyboard.press("Home")
    page.wait_for_function("document.body.dataset.tab === 'stage'")
    for i, name in enumerate(TABS):
        page.keyboard.press(f"Alt+Digit{i + 1}")
        page.wait_for_function("(n) => document.body.dataset.tab === n", arg=name)
    page.keyboard.press("m")                                                         # the old keys go on: M and G
    page.wait_for_function("document.body.dataset.tab === 'mapping'")
    page.keyboard.press("g")
    page.wait_for_function("document.body.dataset.tab === 'stage'")
    page.keyboard.press("g")
    page.wait_for_function("document.body.dataset.tab === 'timeline'")
    assert not bad, bad
    page.close()


def test_the_show_keys_work_on_every_tab_and_editing_keys_only_where_the_grid_is(browser, fresh):  # noqa: F811
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator(".cell[data-clip]").first.click()
    for name in ("ai", "sound", "setup"):
        go(page, name)
        n = len(mock.log)
        for k in ("t", "Space", "3", "Delete", "Tab"):
            page.keyboard.press(k)
        page.keyboard.press("Shift+B")
        assert wait_for(lambda: sent(mock, "blackout", n))
        got = [c["cmd"] for c in mock.log[n:]]
        assert "tap" in got and "go" in got, (name, got)
        assert not {"cue_column", "slot_clear", "batch"} & set(got), (name, got)
        assert page.evaluate("document.body.classList.contains('adj-live')"), name
    assert not bad, bad
    page.close()


def test_who_plays_take_over_and_hand_back(browser, fresh):  # noqa: F811
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"], size=(1366, 768))
    chip, act = page.locator('[data-ui="topbar.who"]'), page.locator('[data-ui="topbar.take_over"]')
    assert "YOU PLAY" in chip.inner_text() and act.is_hidden()
    mock.submit(dict(cmd="showpilot", on=True))
    page.wait_for_selector('.whochip[data-mode="ai"]')
    assert "AI PLAYS" in chip.inner_text() and "Full show" in chip.inner_text()
    page.wait_for_function("/Full show plays/.test(document.querySelector('.lane-now').textContent) && /scene/i.test(document.querySelector('.lane-next').textContent)")
    go(page, "mapping")                                                              # on another tab too
    n = len(mock.log)
    act.click()
    page.wait_for_selector('.whochip[data-mode="paused"]')
    assert mock.showpilot.on and mock.showpilot.paused
    assert [c for c in mock.log[n:]] == [dict(cmd="showpilot", on=True, pause=True)], "nothing else is touched"
    assert act.inner_text() == "HAND BACK"
    act.click()                                                                      # a hasty second press does not give it back
    page.wait_for_timeout(1100)
    assert mock.showpilot.paused
    act.click()
    page.wait_for_selector('.whochip[data-mode="ai"]')
    assert not mock.showpilot.paused
    go(page, "stage")                                                                # a touch of any control takes over as well
    page.locator(".cell[data-clip]").first.click()
    page.wait_for_selector('.whochip[data-mode="paused"]')
    assert not bad, bad
    page.close()


def test_take_over_stops_the_playlist_and_hand_back_starts_it_again(browser, fresh):  # noqa: F811
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    mock.submit(dict(cmd="autopilot", on=True))
    page.wait_for_selector('.whochip[data-mode="playlist"]')
    page.locator('[data-ui="topbar.take_over"]').click()
    assert wait_for(lambda: not mock.transport.autopilot_on)
    page.wait_for_function("document.querySelector('[data-ui=\"topbar.take_over\"]').textContent === 'HAND BACK'")
    page.wait_for_timeout(1100)
    page.locator('[data-ui="topbar.take_over"]').click()
    assert wait_for(lambda: mock.transport.autopilot_on)
    assert not bad, bad
    page.close()


def test_a_playlist_is_not_hidden_behind_a_waiting_full_show_and_take_over_stops_it(browser, fresh):  # noqa: F811
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    mock.submit(dict(cmd="autopilot", on=True))
    mock.submit(dict(cmd="showpilot", on=True))
    page.wait_for_selector('.whochip[data-mode="ai"]')
    page.locator(".cell[data-clip]").first.click()                                   # only the Full show waits
    page.wait_for_selector('.whochip[data-mode="playlist"]')
    page.locator('[data-ui="topbar.take_over"]').click()
    page.wait_for_selector('.whochip[data-mode="paused"]')
    page.wait_for_timeout(1700)
    page.locator('[data-ui="topbar.take_over"]').click()                             # hands back both
    assert wait_for(lambda: mock.transport.autopilot_on and not mock.showpilot.paused)
    assert not bad, bad
    page.close()


def test_an_assistant_that_repeats_is_seen_by_a_page_that_did_not_start_it(browser, fresh):  # noqa: F811
    d = fresh()
    a = d["mock"].assistant
    a.enabled = True
    a.ap = dict(text="more colour", repeat_bars=4, runs=1)
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector('.whochip[data-mode="ai"]')
    assert "Assistant" in page.locator('[data-ui="topbar.who"]').inner_text()
    page.locator('[data-ui="topbar.take_over"]').click()
    page.wait_for_selector('.whochip[data-mode="you"]', timeout=8000)
    assert a.ap is None
    assert not bad, bad
    page.close()


def test_a_clicked_tab_leaves_the_arrow_keys_to_the_page(browser, fresh):  # noqa: F811
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    go(page, "mapping")
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(200)
    assert page.evaluate("document.body.dataset.tab") == "mapping"
    assert not bad, bad
    page.close()


def test_who_changed_what_is_shown_for_a_person_and_for_an_ai(browser, fresh):  # noqa: F811
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator(".colhead").nth(1).click()
    last = page.locator('[data-ui="ailane.last"]')
    page.wait_for_function("/^You/.test(document.querySelector('.lane-last').textContent) && /column 2/.test(document.querySelector('.lane-last').textContent)")
    mock.submit(dict(cmd="set", path="layer/1/opacity", value=0.4), "agent")
    page.wait_for_selector('.lane-last[data-by="ai"]')
    assert "an agent" in last.inner_text() and "opacity" in last.inner_text()
    last.click()
    page.wait_for_function("document.body.dataset.tab === 'ai'")
    rows = page.locator(".hist li")
    assert rows.count() == 2 and rows.nth(0).get_attribute("data-by") == "ai" and rows.nth(1).get_attribute("data-by") == "you"
    page.get_by_role("button", name="Show changes by: You").click()
    assert page.locator(".hist li").count() == 1
    assert not bad, bad
    page.close()


def test_the_co_pilots_idea_has_buttons_a_finger_can_hit_and_marks_the_preview(browser, fresh):  # noqa: F811
    d = fresh()
    page, bad = open_panel(browser, d["url"], size=(1280, 720))
    d["mock"].submit(dict(cmd="copilot", on=True, every_bars=4, expire_bars=16))
    bar = page.locator('.ailane [data-ui="monitors.copilot"]')
    bar.wait_for(state="visible", timeout=15000)
    assert page.locator(".monbox.prev .ideatag").is_visible()
    for name in ("Take the idea", "Skip the idea", "Next idea"):
        b = bar.get_by_role("button", name=name)
        box = b.bounding_box()
        assert box["height"] >= 32 and box["width"] >= 40 and b.is_enabled(), (name, box)
    bar.get_by_role("button", name="Skip the idea").click()
    page.wait_for_selector(".monbox.prev .ideatag", state="hidden")
    assert not bad, bad
    page.close()


@pytest.mark.parametrize("size", [(1600, 1000), (1366, 768), (1280, 720)])
def test_no_sound_does_not_push_the_bar_into_a_second_row_and_no_page_says_null(browser, fresh, size):  # noqa: F811
    d = fresh()
    page, bad = open_panel(browser, d["url"], size=size)
    high = "document.querySelector('#midbar').getBoundingClientRect().height"
    before = page.evaluate(high)
    d["mock"].silent = True
    page.wait_for_selector(".nosound", state="visible")
    assert page.evaluate(high) == before <= 60
    for name in TABS:
        go(page, name)
        page.wait_for_timeout(300)
        assert page.evaluate("""() => { const w = document.createTreeWalker(document.body, 4), out = [];
            while (w.nextNode()) if (/^(null|undefined|NaN)$/.test(w.currentNode.data.trim())) out.push(w.currentNode.parentElement.className); return out; }""") == [], name
    assert not bad, bad
    page.close()


def test_done_and_escape_on_a_page_go_back_to_where_you_were(browser, fresh):  # noqa: F811
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    go(page, "library")
    page.locator(".midi-btn").click()
    page.wait_for_selector(".midi-sheet")
    assert page.evaluate("document.body.dataset.tab") == "sound"
    page.locator(".midi-sheet").get_by_role("button", name="Done").first.click()
    page.wait_for_function("document.body.dataset.tab === 'library'")
    go(page, "setup")
    page.keyboard.press("Escape")
    page.wait_for_function("document.body.dataset.tab === 'library'")
    assert page.locator(".setup-sheet").count() == 0
    go(page, "setup")                                                                # from page to page: not back and forth between the two
    page.locator(".midi-btn").click()
    page.wait_for_selector(".midi-sheet")
    page.keyboard.press("Escape")
    page.wait_for_function("document.body.dataset.tab === 'library'")
    assert not bad, bad
    page.close()


def test_the_place_for_the_ai_control_fader_is_kept_and_empty():
    js = (PANEL / "ai_view.js").read_text("utf-8")
    assert "id: 'ai-control-slot', hidden: true" in js and "id: 'ai-control-card', hidden: true" in js


def test_the_panel_stays_light():
    new = sum((PANEL / f).stat().st_size for f in ("tabs.js", "ai_state.js", "ai_view.js", "sound_page.js", "tabs.css"))
    assert new < 64_000, new
