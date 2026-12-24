"""The picture check in the panel, in a real browser against the panel's dev server with its simulated room."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest  # noqa: E402

pytest.importorskip("cv2")
from stage.rig import indicators as I  # noqa: E402
from test_stage_automap_panel import page_of  # noqa: E402
from test_stage_panel_static import browser, fresh, tw  # noqa: E402,F401


def shot(page, name):
    if os.environ.get("PICTURE_SHOTS"):
        page.screenshot(path=str(Path(os.environ["PICTURE_SHOTS"]) / name))


def result(pc, **bad):
    words = {n: "It is as it should be." for n in I.NAMES}
    pc.lights = [I.light(n, bad.get(n, ("good",))[0], bad[n][1] if n in bad else words[n]) for n in I.NAMES]
    pc.at, pc.words = pc._now(), next((w for _, w in bad.values()), "All is well.")


def test_browser_the_lights_the_buttons_and_the_small_light_on_every_tab(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    pc, sent = mock.picture, []
    real = pc.command
    pc.command = lambda c, who=None: (sent.append(c["do"]), None if c["do"] in ("run", "aim", "fix") else real(c, who))
    card = page.get_by_role("region", name="Picture check", exact=True)
    picture = page.locator(".map-wrap").bounding_box()["height"]
    assert card.bounding_box()["height"] < 45 and "Not checked yet" in card.inner_text(), "one line until it is opened"
    card.locator("summary").click()
    assert picture > 250
    assert "No AI and no internet are needed" in card.inner_text() and not card.locator("#pc-auto").is_checked()
    result(pc, fits=("stop", "The picture lies 26 projector pixels too far right. \"Fix it\" puts it back."), way=("look", "Something in the lower left of the picture is not as it was."))
    pc._turn = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    fits = card.locator('[data-light="fits"]')
    assert tw(lambda: fits.count() == 1 and "Stop" in fits.inner_text() and "\u2715" in fits.inner_text() and "26 projector pixels" in fits.inner_text())
    assert card.locator("li").count() == 7
    shot(page, "picture_check_red.png")
    card.get_by_role("button", name="Fix it").click()
    card.get_by_role("button", name="Play anyway").click()
    card.get_by_role("button", name="Check now").click()
    assert tw(lambda: sent[-3:] == ["fix", "anyway", "run"])
    small = page.locator(".pc-mini")
    page.get_by_role("tab", name="Sound & MIDI").click()
    assert tw(lambda: small.is_visible() and "Picture: stop" in small.inner_text())
    shot(page, "picture_light_elsewhere.png")
    small.click()
    assert tw(lambda: card.is_visible())
    real(dict(do="ask"), "mcp")
    assert tw(lambda: card.get_by_text("An AI helper asks").is_visible())
    card.get_by_role("button", name="No", exact=True).click()
    assert tw(lambda: pc.asked is None and sent[-1] == "allow")
    card.locator("#pc-auto").check()
    assert tw(lambda: pc.kept["auto"] is True)
    assert not bad, bad
    page.close()
