"""The Hands view in the panel (stage/panel/hands_view.js) against the mock server, whose desk is the real one with made-up hands."""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage_panel_static import TOKEN, browser, fresh, gj, open_panel, post, sent  # noqa: E402,F401  (fixtures)


def wait_for(fn, s=6.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < s:
        if fn():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def view(browser, fresh):  # noqa: F811
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    page.locator('[data-ui="setup.open"]').click()
    page.wait_for_selector('[data-ui="hands.view"]')
    yield page, d["mock"], bad, d
    assert not bad, bad
    page.close()


def test_the_camera_is_off_until_the_person_presses_and_a_sign_stands_on_every_page(view):
    page, mock, _, d = view
    assert page.locator(".hands-sign").is_hidden() and "Off" in page.locator('[data-ui="hands.status"]').inner_text()
    page.wait_for_function("document.querySelector('[aria-label=\"Camera for the hands\"]').options.length === 2")
    page.get_by_label("Camera for the hands").select_option("1")
    assert not sent(mock, "livehands")                                 # choosing does not open it
    page.locator('[data-ui="hands.on"]').click()
    page.wait_for_selector(".hands-sign:not([hidden])")
    assert sent(mock, "livehands") == [dict(cmd="livehands", on=True, camera=1)] and mock.livehands.on
    page.wait_for_function("document.querySelector('[data-ui=\"hands.status\"]').textContent.includes('Both hands seen')")
    page.wait_for_function("document.querySelector('.hands-seen[data-hand=right]').textContent.length > 14")
    page.wait_for_function("(() => { const c = document.querySelector('.hands-canvas'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] > 200) n++; return n > 300; })()")      # the points are drawn
    page.get_by_role("button", name="Done").click()
    assert page.locator(".hands-sign").is_visible()                    # also where the card is not
    page.locator(".hands-sign button", has_text="Switch off").click()
    page.wait_for_selector(".hands-sign", state="hidden")
    assert not mock.livehands.on


def test_a_plain_sentence_says_which_program_reads_the_hands(view):
    page, mock, _, _ = view
    line = page.locator('[data-ui="hands.engine"]')
    assert line.is_hidden()
    page.locator('[data-ui="hands.on"]').click()
    for engine, word in (("mediapipe", "quicker"), ("opencv", "slower")):
        mock.livehands._tracker = type("T", (), dict(engine=engine))()
        page.wait_for_function("(w) => { const e = document.querySelector('[data-ui=\"hands.engine\"]'); return !e.hidden && e.textContent.includes(w); }", arg=word)
    page.locator('[data-ui="hands.on"]').click()
    line.wait_for(state="hidden")


def test_the_forecast_has_a_switch_with_a_sentence_for_each(view):
    page, mock, _, _ = view
    says = page.locator('[data-ui="hands.forecast_says"]')
    page.wait_for_function("document.querySelector('[data-ui=\"hands.forecast_says\"]').textContent.startsWith('Forecast on:')")
    for on, word in ((False, "off"), (True, "on")):
        page.locator('[data-ui="hands.forecast"]').click()
        assert wait_for(lambda: mock.livehands.c["forecast"] is on)
        page.wait_for_function("(w) => document.querySelector('[data-ui=\"hands.forecast_says\"]').textContent.startsWith('Forecast ' + w)", arg=word)
    assert says.is_visible()


def test_mode_mirror_and_a_gesture_can_be_set_and_taken_away(view):
    page, mock, _, _ = view
    page.locator('[data-mode="mudra"]').click()
    page.wait_for_selector('[data-mode="mudra"].on')
    page.get_by_role("button", name="Like a mirror").click()
    assert wait_for(lambda: mock.livehands.c["mirror"] is False and mock.livehands.c["mode"] == "mudra")
    page.get_by_label("Gesture", exact=True).select_option("gyan")
    page.get_by_label("What it does").select_option("column")
    page.get_by_role("spinbutton", name="Column").fill("3")
    page.get_by_label("How it comes on").select_option("dive")
    page.get_by_role("button", name="Set", exact=True).click()
    page.wait_for_function("document.querySelector('[data-ui=\"hands.gestures\"]').textContent.includes('column 3 with dive')")
    assert mock.livehands.c["triggers"] == [dict(gesture="gyan", hand="any", do="column", column=2, transition="dive")]
    page.get_by_role("button", name="Take away Gyan mudra").click()
    assert wait_for(lambda: mock.livehands.c["triggers"] == [])


def test_an_agents_question_waits_for_the_person(view):
    page, mock, _, _ = view
    page.get_by_role("button", name="Done").click()
    mock.submit(dict(cmd="livehands", ask=True), who="agent")
    page.wait_for_selector(".hands-sign.asks:not([hidden])")
    assert "asks to see your hands" in page.locator(".hands-sign").inner_text() and not mock.livehands.on
    page.locator(".hands-sign button", has_text="No").click()
    page.wait_for_selector(".hands-sign", state="hidden")
    assert not mock.livehands.on
    mock.livehands._no = -1e9                                          # ten minutes later
    mock.submit(dict(cmd="livehands", ask=True), who="agent")
    page.locator(".hands-sign button", has_text="Switch the camera on").click()
    assert wait_for(lambda: mock.livehands.on)


def test_a_movement_is_recorded_and_played(view):
    page, mock, _, _ = view
    rec = page.locator('[data-ui="hands.record"]')
    assert rec.is_disabled()
    page.locator('[data-ui="hands.on"]').click()
    page.wait_for_function("!document.querySelector('[data-ui=\"hands.record\"]').disabled")
    page.get_by_label("Name of the movement").fill("Slow wave")
    rec.click()
    page.wait_for_function("document.querySelector('[data-ui=\"hands.record\"]').textContent.includes('Stop (2')", timeout=9000)
    rec.click()
    page.get_by_role("button", name="Play slow wave").click()
    assert wait_for(lambda: mock.livehands.playing == "slow wave")
    page.get_by_role("button", name="Delete slow wave").click()
    assert wait_for(lambda: mock.livehands.names == [])


def test_without_live_hands_one_line_says_why(view):
    from stage.livehands import desk
    page, mock, _, _ = view
    mock._hands_packet = lambda: desk.without(desk.LEAN)
    page.wait_for_function("(() => { const e = document.querySelector('[data-ui=\"hands.not_here\"]'); return !e.hidden && e.textContent.includes('needs the full program'); })()")
    assert page.locator('[data-ui="hands.on"]').is_hidden()


def test_it_becomes_the_tab_where_the_page_has_one(browser, fresh):  # noqa: F811
    """The panel with tabs gives it a region of its own (#page-hands)."""
    d = fresh()
    page = browser.new_page(viewport=dict(width=1440, height=900))
    page.route("**/?k=*", lambda r: r.fulfill(response=(x := r.fetch()), body=x.text().replace("</main>", '<section id="page-hands" class="page"></section></main>')))
    page.goto(d["url"])
    page.wait_for_selector("#page-hands .hands-view", state="attached")
    assert page.locator(".hands-view").count() == 1
    page.close()


def test_the_view_fits_a_narrow_window(browser, fresh):  # noqa: F811
    d = fresh()
    page, bad = open_panel(browser, d["url"], size=(760, 900))
    page.locator('[data-ui="setup.open"]').click()
    page.wait_for_selector('[data-ui="hands.view"]')
    assert page.evaluate("(() => { const e = document.querySelector('.hands-view'); return e.scrollWidth <= e.clientWidth + 1; })()")
    assert not bad
    page.close()


def test_the_guided_check_says_what_to_show_and_shows_its_numbers(view, monkeypatch):
    from stage.livehands import check
    page, mock, _, _ = view
    for k, v in (("READY", 0.5), ("SHOW", 0.6), ("FIRST", 0.2)):
        monkeypatch.setattr(check, k, v)
    assert page.locator('[data-ui="hands.check"]').is_disabled()
    page.locator('[data-ui="hands.on"]').click()
    page.wait_for_function("!document.querySelector('[data-ui=\"hands.check\"]').disabled")
    page.get_by_role("button", name="Only my reference").click()
    page.wait_for_selector('[data-ui="hands.guide"]:not([hidden])')
    page.wait_for_function("document.querySelector('[data-ui=\"hands.guide\"]').textContent.includes('Right hand: open')")
    page.wait_for_selector('[data-ui="hands.sums"]:not([hidden])', timeout=60000)
    text = page.locator('[data-ui="hands.sums"]').inner_text()
    assert "Fist" in text and "Thumb and fingertip touch" in text and "%" in text
    assert page.locator('[data-ui="hands.use"]').is_visible() and mock.livehands.check is None
