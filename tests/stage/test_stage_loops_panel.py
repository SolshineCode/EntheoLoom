"""The Setup sheet's card for sets of loops and harvesting (stage/panel/setup_loops.js) in a real browser against the practice server."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage_panel_static import browser, fresh, open_panel, sent, wait_for  # noqa: E402,F401

SHOTS = os.environ.get("LOOPS_SHOTS")


def test_one_tap_loads_a_set_and_a_scene_can_be_harvested(browser, fresh):  # noqa: F811
    d = fresh()
    m = d["mock"]
    one = dict(id="blocks-corner-120", name="Moving Blocks, Room Corner", bpm=120.0, beats=8.0, layers=[{}, {}], missing=0)
    m.loopsets = [one, dict(one, id="gone", name="Something Lost", missing=1)]
    page, bad = open_panel(browser, d["url"])
    page.get_by_role("button", name="Setup").first.click()
    card = page.locator(".setup-card[aria-label='Sets of loops']")
    card.get_by_text("120 BPM, 8 beats, 2 layers").first.wait_for()
    assert card.get_by_role("button", name="Something Lost").is_disabled() and "clips are missing" in card.inner_text()
    card.scroll_into_view_if_needed()
    if SHOTS:
        Path(SHOTS).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(SHOTS) / "sets.png"))
    card.get_by_label("Scene").select_option("jaguar-pixel-corner")
    card.get_by_label("Tempo in beats a minute").fill("140")
    card.get_by_role("button", name="Harvest it").click()
    assert wait_for(lambda: sent(m, "bake")) and {k: sent(m, "bake")[0][k] for k in ("op", "scene", "size", "bpm")} == dict(op="harvest", scene="jaguar-pixel-corner", size="small", bpm=140)
    stop = card.get_by_role("button", name="Stop")
    stop.wait_for()
    assert card.get_by_role("button", name="Harvest it").is_disabled()
    stop.click()
    assert wait_for(lambda: sent(m, "bake")[-1]["op"] == "cancel")
    card.get_by_role("button", name="Moving Blocks, Room Corner").click()
    assert wait_for(lambda: [c["id"] for c in sent(m, "loopset")] == ["blocks-corner-120"]) and not bad, bad
    page.close()
