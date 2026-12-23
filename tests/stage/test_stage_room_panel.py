"""The room look's controls in the panel, in a real browser against the panel's dev server."""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.mapping import room as R  # noqa: E402
from stage import midi  # noqa: E402
from test_stage_panel_static import browser, fresh, map_surfaces, tw  # noqa: E402,F401
from test_stage_automap_panel import page_of  # noqa: E402

PANEL = ROOT / "stage" / "panel"


def test_the_panel_knows_every_control_with_its_range_and_words():
    words, state = (PANEL / "room_words.js").read_text("utf-8"), (PANEL / "state.js").read_text("utf-8")
    for name, lo, hi, default, label, meaning in R.CONTROLS:
        assert f"['{name}', {lo:g}, {hi:g}, {default:g}]" in state, name
        assert re.search(rf"{name}: \['{re.escape(label)}'", words), name
        assert midi.target_label(f"comp/{name}") == (label if name == "room_on" else f"Room look: {label.lower()}")
    assert set(re.findall(r"^  (\w+): \[", words, re.M)) == set(R.NAMES)
    assert set(re.findall(r"(\w+): '", words.split("LOOK_WORDS = {")[1].split("}")[0])) == set(R.LOOKS)


def slide(page, label, value):
    page.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); }", str(value))


def test_browser_one_switch_the_sliders_and_the_choice_of_a_surface(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    page.get_by_role("button", name="+ Quad").click()
    assert tw(lambda: len(map_surfaces(mock)) == 1)
    base = lambda n: mock.comp.bank.base(n)
    card = page.get_by_role("region", name="Room look", exact=True)
    sw = card.get_by_role("button", name="Flowing lines on the mapping")
    assert sw.get_attribute("aria-pressed") == "false" and base("room_on") == 0
    sw.click()
    assert tw(lambda: base("room_on") == 1) and tw(lambda: sw.get_attribute("aria-pressed") == "true")
    slide(page, "Room look: spacing", 120)
    card.locator("summary").click()
    slide(page, "Room look: waviness", 0.9)
    assert tw(lambda: abs(base("room_size") - 120) < 1 and abs(base("room_wave") - 0.9) < 0.02)
    page.get_by_label("Look of this surface").select_option("both")
    assert tw(lambda: map_surfaces(mock)[0].get("look") == "both")
    assert tw(lambda: "film + lines" in page.locator(".msurf.on .msurf-tags").inner_text())
    folder = os.environ.get("ROOM_SHOTS")
    if folder:
        card.scroll_into_view_if_needed()
        page.screenshot(path=str(Path(folder) / "room_look_panel.png"))
        card.screenshot(path=str(Path(folder) / "room_look_card.png"))
    sw.click()
    assert tw(lambda: base("room_on") == 0)
    assert not bad, bad
    page.close()
