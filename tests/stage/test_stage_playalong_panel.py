"""The Play along card (stage/panel/play_along.js) in a real browser with real touches, against the practice server: the real PlayAlong object on
made-up MIDI and a sound input that opens nothing. TOUCH_SHOTS names a folder for pictures."""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage_panel_static import browser, fresh, open_panel, wait_for  # noqa: E402,F401
from test_stage_playalong import Input  # noqa: E402
from test_stage_touchmap import shot, tablet  # noqa: E402,F401

CARD = "[data-ui='play.card']"


@pytest.fixture
def card(tablet):  # noqa: F811
    def make(size="tablet-768", sound=True):
        page, m, touch, bad = tablet(size, path="x=1", permit=False)
        m.inputs = []
        if sound:
            m.play.open_sound = lambda f: m.inputs.append(Input(f)) or m.inputs[-1]
        page.locator("[data-ui='phone.playalong'] summary").tap()
        page.wait_for_selector(CARD + " .pa-scene")
        return page, m, touch, bad
    return make


def words(page):
    return page.locator("[data-ui='play.words']").inner_text()


@pytest.mark.parametrize("size", ["tablet-768", "tablet-1080-200", "phone"])
def test_an_orba_is_chosen_its_hits_are_seen_and_a_scene_starts_with_one_tap(card, size):
    page, m, _, bad = card(size)
    assert page.locator(".pa-meter").is_hidden()
    m.midi_backend.add_port("Orba 2 0")
    page.locator("[data-source='orba']").tap()
    page.wait_for_function("document.querySelector('[data-ui=\"play.words\"]').textContent.includes('Orba 2')")
    before = [v["name"] for v in m.live["transport"]["playing"].values()]
    for n in (60, 64, 67):
        m.midi_backend.emit("Orba 2 0", "note_on", 0, n, 110)
        time.sleep(0.12)
    page.wait_for_function("document.querySelector('[data-ui=\"play.hits\"]').textContent === '3'")
    page.wait_for_function("document.querySelector('[data-ui=\"play.lamp\"]').classList.contains('lit')")
    assert "I hear you" in words(page) and [v["name"] for v in m.live["transport"]["playing"].values()] == before
    for b in page.locator(CARD + " button:visible").all():
        box = b.bounding_box()
        assert box["height"] >= 44 and box["x"] >= 0 and box["x"] + box["width"] <= page.viewport_size["width"] + 1, b.inner_text()
    ripples = page.locator("[data-scene='ripples']")
    ripples.scroll_into_view_if_needed()
    ripples.tap()
    assert wait_for(lambda: m.play.scene and m.play.scene[0] == "ripples")
    page.wait_for_selector("[data-scene='ripples'].on")
    shot(page, f"play-{size}")
    assert page.locator("[data-scene='smoke']").is_disabled() == (not next(s for s in m.play.api()["scenes"] if s["id"] == "smoke")["ready"])
    page.locator("[data-ui='play.stop']").tap()
    assert wait_for(lambda: m.play.scene is None)
    page.locator("[data-ui='play.none']").tap()
    page.wait_for_function("document.querySelector('.pa-meter').hidden")
    assert not bad, bad


def test_the_microphone_is_asked_for_shown_on_every_page_and_switched_off(card):
    page, m, _, bad = card()
    page.locator("[data-source='sound']").tap()
    allow = page.locator("[data-ui='play.allow']")
    assert allow.is_disabled() and m.inputs == [] and "Nothing is recorded" in page.locator(CARD).inner_text()
    shot(page, "play-mic-asks")
    page.locator(CARD + " input[type=checkbox]").check()
    allow.tap()
    page.wait_for_selector("[data-ui='mic-notice']")
    assert wait_for(lambda: m.inputs and m.inputs[0].opened == "Tablet microphone")
    m.play.follower._hits.append((time.monotonic(), 0.9))
    page.wait_for_function("document.querySelector('[data-ui=\"play.hits\"]').textContent === '1'")
    page.locator("[data-ui='phone.map']").tap()                                    # another page: the notice is there too
    page.wait_for_selector(".tm-frame", state="attached")
    box = page.locator("[data-ui='mic-notice']").bounding_box()
    assert box["height"] < 100 and box["y"] + box["height"] <= page.viewport_size["height"]
    shot(page, "play-mic-notice")
    page.locator("[data-ui='mic-notice'] button").tap()
    page.wait_for_selector("[data-ui='mic-notice']", state="detached")
    assert wait_for(lambda: m.inputs[0].opened is None) and not m.play.permit.on and m.play.player.source == "none"
    assert not bad, bad


def test_a_wall_scene_can_be_tapped_as_soon_as_a_wall_is_mapped(card):
    page, m, _, bad = card()
    assert "Map the wall first" in page.locator("[data-scene='wall_eye']").inner_text() and page.locator("[data-scene='wall_eye']").is_disabled()
    m.submit(dict(cmd="surf", op="add"))                                          # on another page, or on a phone, while this card is open
    page.wait_for_selector("[data-scene='wall_eye']:not([disabled])", timeout=9000)
    page.locator("[data-scene='wall_eye']").tap()
    page.wait_for_selector("[data-scene='wall_eye'].on")
    assert not bad, bad


def test_the_faster_meter_ends_with_the_card(card):
    page, m, _, _ = card()
    rate = lambda: page.evaluate("import('/static/state.js').then((s) => s.S.telemetry.rateHz)")      # noqa: E731
    assert rate() == 4
    page.locator("[data-source='orba']").tap()
    assert wait_for(lambda: rate() == 12)
    page.locator("[data-ui='phone.playalong'] summary").tap()
    assert wait_for(lambda: rate() == 4)


def test_the_full_panel_has_the_same_card_in_setup(browser, fresh):  # noqa: F811
    d = fresh()
    page = open_panel(browser, d["url"])
    page = page[0] if isinstance(page, tuple) else page
    page.locator("[data-ui='setup.open']").click()
    page.wait_for_selector(CARD + " .pa-scene")
    d["mock"].midi_backend.add_port("My keys 0")
    page.locator("[data-source='midi']").click()
    page.wait_for_function("document.querySelector('[data-ui=\"play.words\"]').textContent.includes('My keys')")
    page.locator("[data-scene='mandala']").click()
    page.wait_for_selector("[data-scene='mandala'].on")
    shot(page, "play-setup")
    page.close()
