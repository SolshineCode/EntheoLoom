"""The panel's vision-events surfaces: the import sheet choice, the library's per-clip "Key moments..." menu, the consent line
and the status line. Static wiring tests, then the same in a real browser against the dev server."""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from test_stage_panel_static import browser, choose, dev, fresh, open_panel, start, video, wait_for  # noqa: E402,F401

PANEL = Path(__file__).resolve().parents[2] / "stage" / "panel"


def js(name):
    return (PANEL / name).read_text("utf-8")


def test_the_choices_are_off_local_agy_both_with_a_consent_line():
    v = js("vision.js")
    vals = re.findall(r"\['(off|local|agy|both)', '", v.split("export const CHOICES")[1].split("];")[0])
    assert vals == ["off", "local", "agy", "both"]
    assert "leave this computer" in v and "external service" in v and "one time" in v
    assert "localStorage" not in v and "sessionStorage" not in v                  # never remembered


def test_import_sheet_and_library_menu_use_the_shared_picker():
    imp, br = js("importer.js"), js("browser.js")
    assert "visionPicker" in imp and "confirm_external" in imp and "vision_events" in imp
    assert "vision.ready()" in imp                                              # an external choice needs the box ticked
    assert "openClipVision" in br and "Key moments..." in br and "createVisionStatus" in br
    assert "confirm_external" in js("vision.js") and "/api/library/vision/analyse" in js("vision.js")
    assert "localStorage" not in imp.split("vision_events")[1][:400]


def test_status_polls_without_blocking_and_stops():
    v = js("vision.js")
    assert "setTimeout(poll, 2000)" in v and "/api/library/vision'" in v


# ---------------------------------------------------------------- in a real browser

def test_browser_import_sheet_offers_four_choices_and_gates_agy_on_consent(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    choose(page, video("a.mp4"))
    sheet = page.locator(".imp-sheet")
    pick = sheet.locator("select[aria-label='Label key moments with a vision model']")
    assert [o.get_attribute("value") for o in pick.locator("option").all()] == ["off", "local", "agy", "both"]
    assert pick.input_value() == "off"
    assert sheet.locator(".vision-consent").is_hidden()
    pick.select_option("agy")
    consent = sheet.locator(".vision-consent")
    assert consent.is_visible() and "leave" not in consent.inner_text() and "sent to Google" in consent.inner_text()
    sheet.get_by_role("button", name="Start").click()                           # not ticked: refused, the sheet stays
    page.wait_for_selector(".imp-err:not([hidden])")
    assert page.locator(".imp-sheet").count() == 1 and not mock.import_log
    sheet.locator("input[data-ui='vision.consent']").check()
    start(page)
    assert wait_for(lambda: mock.import_log)
    q = mock.import_log[-1]["query"]
    assert q["vision_events"] == "agy" and q["confirm_external"] == "1", q
    choose(page, video("b.mp4"))                                                # never remembered: back to off, unticked
    sheet = page.locator(".imp-sheet")
    assert sheet.locator("select[aria-label='Label key moments with a vision model']").input_value() == "off"
    sheet.locator("select[aria-label='Label key moments with a vision model']").select_option("local")
    assert sheet.locator(".vision-consent").is_hidden()
    start(page)
    assert wait_for(lambda: len(mock.import_log) == 2)
    q = mock.import_log[-1]["query"]
    assert q["vision_events"] == "local" and "confirm_external" not in q, q
    assert not bad, bad
    page.close()


def test_browser_default_import_sends_no_vision_option(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    choose(page, video("plain.mp4"))
    start(page)
    assert wait_for(lambda: mock.import_log)
    q = mock.import_log[-1]["query"]
    assert "vision_events" not in q and "confirm_external" not in q
    page.close()


def test_browser_clip_menu_analyses_with_status_polling_and_consent(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector(".lcard")
    card = page.locator(".lcard").first
    card.locator(".lmenu").click()
    page.locator("[data-ui='browser.keymoments']").click()
    menu = page.locator(".vision-menu")
    pick = menu.locator("select")
    assert [o.get_attribute("value") for o in pick.locator("option").all()] == ["local", "agy", "both"]
    go = menu.get_by_role("button", name="Analyse key moments")
    pick.select_option("both")
    assert go.is_disabled()                                                    # needs the consent box
    menu.locator("input[data-ui='vision.consent']").check()
    assert go.is_enabled()
    go.click()
    assert wait_for(lambda: mock.vision_jobs)
    j = mock.vision_jobs[-1]
    assert j["backend"] == "both" and j["confirm_external"] is True
    status = page.locator("[data-ui='vision.status']")
    page.wait_for_function("document.querySelector(\"[data-ui='vision.status']\") && !document.querySelector(\"[data-ui='vision.status']\").hidden")
    assert "Key moments" in status.inner_text()
    page.wait_for_function("document.querySelector(\"[data-ui='vision.status']\").textContent.includes('done')", timeout=8000)
    assert not bad, bad
    page.close()


# ---------------------------------------------------------------- tempo from key points: keep-my-BPM, the beat map editor

def test_static_editor_wiring():
    v, imp = js("vision.js"), js("importer.js")
    assert "openBeatmapEditor" in v and "/api/library/vision/beatmap/edit" in v and "/api/library/vision/restore" in v and "/api/library/vision/strip" in v
    assert "from key points" in v and "Restore my BPM" in v and "Keep my BPM" in v and "keep_bpm" in v
    assert "keep_bpm" in imp and "keypoints" in imp and "localStorage" not in v


def test_browser_keep_my_bpm_is_default_off_and_sent_only_when_ticked(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    choose(page, video("k.mp4"))
    sheet = page.locator(".imp-sheet")
    keep = sheet.locator("input[data-ui='vision.keepbpm']")
    assert keep.is_hidden()                                                      # off: nothing to keep
    sheet.locator("select[aria-label='Label key moments with a vision model']").select_option("local")
    assert keep.is_visible() and not keep.is_checked()
    start(page)
    assert wait_for(lambda: mock.import_log)
    assert mock.import_log[-1]["query"]["vision_events"] == "local" and "keep_bpm" not in mock.import_log[-1]["query"]
    choose(page, video("k2.mp4"))
    sheet = page.locator(".imp-sheet")
    sheet.locator("select[aria-label='Label key moments with a vision model']").select_option("local")
    sheet.locator("input[data-ui='vision.keepbpm']").check()
    start(page)
    assert wait_for(lambda: len(mock.import_log) == 2)
    assert mock.import_log[-1]["query"]["keep_bpm"] == "1"
    assert not bad, bad
    page.close()


def test_browser_beatmap_editor_resnaps_live_edits_and_saves(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector(".lcard")
    page.locator(".lcard").first.locator(".lmenu").click()
    page.locator("[data-ui='browser.keymoments']").click()
    page.locator("[data-ui='vision.beatmap']").click()
    sheet = page.locator(".bm-sheet")
    sheet.wait_for()
    bpm = sheet.locator("input[data-ui='beatmap.bpm']")
    assert float(bpm.input_value()) == pytest.approx(140.2, abs=0.01)
    assert "from key points" in sheet.locator("[data-ui='beatmap.source']").inner_text()
    assert sheet.locator("polygon[data-ui='beatmap.marker']").count() == 4
    assert sheet.locator("[data-ui='beatmap.restore']").is_visible()               # the entered BPM can be put back in one click
    before = sheet.locator(".bm-row").first.inner_text()
    bpm.fill("120")                                                                 # live re-snap, nothing stored
    assert "preview" in sheet.locator("[data-ui='beatmap.source']").inner_text()
    assert sheet.locator(".bm-row").first.inner_text() != before
    assert not any(c[0] == "edit" for c in mock.vision_calls)
    sheet.locator("[data-ui='beatmap.delete']").first.click()
    assert sheet.locator("polygon[data-ui='beatmap.marker']").count() == 3
    svg = sheet.locator("svg[data-ui='beatmap.timeline']")
    box = svg.bounding_box()
    svg.click(position={"x": box["width"] * 0.9, "y": 10})                          # click the strip: a key point is added
    assert sheet.locator("polygon[data-ui='beatmap.marker']").count() == 4
    m0 = sheet.locator("polygon[data-ui='beatmap.marker']").first.bounding_box()
    page.mouse.move(m0["x"] + 6, m0["y"] + 15)
    page.mouse.down()
    page.mouse.move(m0["x"] + 46, m0["y"] + 15)                                     # drag: the point moves in time
    page.mouse.up()
    assert sheet.locator(".bm-row").first.inner_text() != sheet.locator(".bm-row").nth(1).inner_text()
    sheet.locator("[data-ui='beatmap.save']").click()
    assert wait_for(lambda: any(c[0] == "edit" for c in mock.vision_calls))
    sent = [c for c in mock.vision_calls if c[0] == "edit"][-1][1]
    assert sent["confirm"] is True and len(sent["points"]) == 4 and sent["bpm"] == 120
    assert not bad, bad
    page.close()
