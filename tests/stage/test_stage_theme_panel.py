"""The Theme show sheet in the panel (stage/panel/theme.js) against the mock server."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_stage_panel_static import TOKEN, browser, fresh, gj, open_panel, post, sent  # noqa: E402,F401  (fixtures)

PANEL = ROOT / "stage" / "panel"


def wait_for(fn, s=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < s:
        if fn():
            return True
        time.sleep(0.05)
    return False


def test_theme_sheet_static():
    js = (PANEL / "theme.js").read_text("utf-8")
    for op in ("plan", "set", "start", "stop", "skip", "hold", "reorder", "record"):
        assert f"op: '{op}'" in js, op                               # everything the command can do is in the sheet
    assert "themeOpen()" in (PANEL / "main.js").read_text("utf-8")   # the show keys are held while it is open
    assert "openTheme" in (PANEL / "showpilot.js").read_text("utf-8")
    assert "innerHTML" not in js                                     # titles and themes are text, never markup


def open_sheet(page):
    page.locator("[data-ui='midbar.showpilot']").click()
    page.locator("[data-ui='midbar.showpilot_theme']").click()
    page.wait_for_selector("[data-ui='theme.sheet']", timeout=3000)
    return page.locator("[data-ui='theme.sheet']")


def test_browser_a_theme_is_planned_changed_started_steered_and_stopped(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    sheet = open_sheet(page)
    make, start = sheet.locator("[data-ui='theme.make']"), sheet.locator("[data-ui='theme.start']")
    assert make.is_disabled() and start.is_disabled() and "Say a theme" in sheet.locator(".theme-status").inner_text()
    n0 = len(mock.log)
    sheet.locator("[data-ui='theme.name']").fill("Temple of the ocean")
    sheet.get_by_label("How many chapters").select_option("3")
    make.click()
    assert wait_for(lambda: sent(mock, "theme", n0))
    assert sent(mock, "theme", n0)[-1] == dict(cmd="theme", op="plan", theme="Temple of the ocean", chapters=3, chapter_bars=16, advance="bars", planner="rules")
    page.wait_for_function("document.querySelectorAll('.theme-list .theme-row').length === 3", timeout=5000)
    assert 'Storyboard for "Temple of the ocean": 3 chapters' in sheet.locator(".theme-status").inner_text()
    assert not sent(mock, "showpilot", n0) and mock.live["showpilot"]["on"] is False         # a plan changes nothing on the output
    # change it by hand: a title, the order; Start waits for Save changes
    first = sheet.locator(".theme-row").nth(0)
    first.locator("[data-ui='theme.chapter_title']").fill("The gate")
    sheet.get_by_role("button", name="Move chapter 1 down").click()
    assert start.is_disabled()
    # ... and what a chapter shows, whatever the tags say: any 3D model, any clip; a chapter that shows nothing cannot be saved
    page.wait_for_function("document.querySelectorAll(\"[data-ui='theme.chapter_model'] option\").length >= 9", timeout=5000)
    last = sheet.locator(".theme-row").nth(2)
    last.locator("[data-ui='theme.chapter_model']").select_option("model:lattice")
    sheet.locator("[data-ui='theme.add']").click()
    page.wait_for_function("document.querySelectorAll('.theme-list .theme-row').length === 4", timeout=3000)
    assert sheet.locator("[data-ui='theme.save']").is_disabled()
    sheet.get_by_role("button", name="Remove chapter 4").click()
    page.wait_for_function("document.querySelectorAll('.theme-list .theme-row').length === 3", timeout=3000)
    sheet.locator("[data-ui='theme.save']").click()
    assert wait_for(lambda: (mock.live["theme"]["plan"] or {}).get("planner") == "hand")
    assert mock.live["theme"]["plan"]["chapters"][1]["title"] == "The gate"
    assert [i["id"] for i in mock.live["theme"]["plan"]["chapters"][2]["items"] if i["kind"] == "model"] == ["model:lattice"]
    page.wait_for_function("!document.querySelector(\"[data-ui='theme.start']\").disabled", timeout=3000)
    page.keyboard.press("Space")                                         # a sheet is open: the show keys are held
    assert not sent(mock, "go", n0)
    start.click()
    assert wait_for(lambda: mock.live["theme"]["run"] is not None and mock.live["showpilot"]["on"] is True)
    page.wait_for_function("document.querySelector('.theme-status').textContent.startsWith('Playing \"Temple of the ocean\": chapter 1 of 3')", timeout=5000)
    page.wait_for_function("document.querySelectorAll('.theme-row.on').length === 1", timeout=3000)
    sheet.locator("[data-ui='theme.hold']").click()
    assert wait_for(lambda: mock.live["theme"]["run"]["hold"] is True)
    page.wait_for_function("document.querySelector(\"[data-ui='theme.hold']\").textContent === 'Release'", timeout=3000)
    sheet.locator("[data-ui='theme.hold']").click()
    sheet.locator("[data-ui='theme.next']").click()
    assert wait_for(lambda: mock.live["theme"]["run"]["chapter"] == 1 and mock.live["theme"]["run"]["hold"] is False)
    sheet.get_by_role("button", name="Play chapter 1 later").click()
    assert wait_for(lambda: mock.live["theme"]["run"]["order"] == [1, 0, 2])
    sheet.locator("[data-ui='theme.stop']").click()
    assert wait_for(lambda: mock.live["theme"]["run"] is None)
    page.keyboard.press("Escape")
    page.wait_for_selector("[data-ui='theme.sheet']", state="detached", timeout=3000)
    assert bad == [], bad


def test_browser_record_a_themed_video_sends_the_length_and_the_music_credit(browser, fresh):
    d = fresh()
    mock = d["mock"]
    post(d["port"], "/api/cmd", [dict(cmd="theme", op="plan", theme="Temple of the ocean", chapters=3)])
    assert wait_for(lambda: mock.live["theme"]["plan"] is not None)
    page, bad = open_panel(browser, d["url"])
    sheet = open_sheet(page)
    page.wait_for_function("document.querySelectorAll('.theme-list .theme-row').length === 3", timeout=5000)
    rec = sheet.locator("[data-ui='theme.record']")
    sheet.locator("[data-ui='theme.seconds']").fill("5")
    assert rec.is_disabled()
    sheet.locator("[data-ui='theme.seconds']").fill("64")
    sheet.locator("[data-ui='theme.music']").fill("Test tone, CC0")
    n0 = len(mock.log)
    rec.click()
    assert wait_for(lambda: sent(mock, "theme", n0))
    assert sent(mock, "theme", n0)[-1] == dict(cmd="theme", op="record", seconds=64, music="Test tone, CC0")
    assert wait_for(lambda: mock.live["rec"]["active"] is True and (mock.live["theme"]["run"] or {}).get("recording") is True)
    page.wait_for_function("document.querySelector('.theme-status').textContent.startsWith('Recording \"Temple of the ocean\"')", timeout=5000)
    assert bad == [], bad


def test_browser_an_error_of_the_plan_is_said_in_the_sheet(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.clips.clear()
    mock.models.clear()
    page, bad = open_panel(browser, d["url"])
    sheet = open_sheet(page)
    sheet.locator("[data-ui='theme.name']").fill("Ocean")
    sheet.locator("[data-ui='theme.name']").press("Enter")
    page.wait_for_function("document.querySelector('.theme-status').textContent.includes('nothing to show')", timeout=5000)
    assert sheet.locator("[data-ui='theme.start']").is_disabled()
