"""The Anchors sheet in the panel (stage/panel/anchors.js) against the mock server."""
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_stage_panel_static import TOKEN, browser, fresh, gj, open_panel, post, sent  # noqa: E402,F401  (fixtures)


def wait_for(fn, s=4.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < s:
        if fn():
            return True
        time.sleep(0.05)
    return False


def test_the_mock_server_keeps_anchors_like_the_real_desk(fresh):
    d = fresh()
    port = d["port"]
    assert gj(port, "/api/anchors")["models"][0] == dict(model="lattice", anchored=False)
    face = dict(eye_l=[-0.25, 0.3, 0.6], eye_r=[0.25, 0.3, 0.6], mouth=[0.0, -0.2, 0.65])
    post(port, "/api/cmd", [dict(cmd="anchors", model="lattice", op="set", points=face)])
    assert wait_for(lambda: gj(port, "/api/anchors?model=lattice")["anchored"])
    got = gj(port, "/api/anchors?model=lattice")
    assert got["points"] == face and got["provenance"]["method"] == "hand" and got["views"] == list("ABCDEF")
    assert gj(port, "/api/live")["anchors"]["recent"][-1] == dict(model="lattice", status="placed", method="hand")
    assert gj(port, "/api/anchor_pick?model=lattice&side=A&x=192&y=192") == dict(ok=True, point=[0.0, 0.0, 0.5])
    assert gj(port, "/api/anchor_pick?model=lattice&side=A&x=3&y=3")["ok"] is False


def test_browser_three_clicks_place_and_save_anchors_and_find_for_me_asks_the_stage(browser, fresh):
    d = fresh()
    mock, port = d["mock"], d["port"]
    post(port, "/api/cmd", [dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="lattice"),
                            dict(cmd="slot_morph", deck=0, layer=0, column=0, models=["temple"]),
                            dict(cmd="select", layer=0, cell=[0, 0, 0])])
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector("[data-ui='clippanel.anchors']", timeout=5000)
    page.locator("[data-ui='clippanel.anchors']").click()
    page.wait_for_selector("[data-ui='anchors.sheet']", timeout=3000)
    sheet = page.locator("[data-ui='anchors.sheet']")
    assert sheet.locator("select option").all_inner_texts() == ["lattice", "temple"]
    page.wait_for_function("document.querySelector('.anchor-img').naturalWidth === 384", timeout=5000)
    assert "no anchors yet" in sheet.locator(".anchor-status").inner_text()
    save = sheet.get_by_role("button", name="Save", exact=True)
    assert save.is_disabled()
    n0 = len(mock.log)
    page.keyboard.press("Space")                                         # a sheet is open: the show keys are held
    box = page.locator(".anchor-img").bounding_box()
    for fx, fy in ((0.35, 0.4), (0.65, 0.4), (0.5, 0.7)):
        page.mouse.click(box["x"] + fx * box["width"], box["y"] + fy * box["height"])
        page.wait_for_timeout(250)
    assert not save.is_disabled() and not sent(mock, "go", n0)
    rows = sheet.locator(".anchor-row").all_inner_texts()
    assert all("(placed)" in r for r in rows) and "Eye on the picture's left" in rows[0]
    save.click()
    assert wait_for(lambda: sent(mock, "anchors", n0))
    c = sent(mock, "anchors", n0)[0]
    assert c["op"] == "set" and c["model"] == "lattice" and set(c["points"]) == {"eye_l", "eye_r", "mouth"}
    assert c["points"]["eye_l"][0] < 0 < c["points"]["eye_r"][0] and c["points"]["mouth"][1] < c["points"]["eye_l"][1]
    page.wait_for_function("document.querySelector('.anchor-status').textContent.includes('placed by hand')", timeout=4000)
    # the other model of the chain: Place anchors with an agent asks the Stage, and what it finds is shown
    sheet.locator("select").select_option("temple")
    page.wait_for_function("document.querySelector('.anchor-status').textContent.includes('no anchors yet')", timeout=4000)
    n1 = len(mock.log)
    sheet.get_by_role("button", name="Place anchors with an agent").click()
    assert wait_for(lambda: sent(mock, "anchors", n1) == [dict(cmd="anchors", model="temple", op="place")])
    page.wait_for_function("document.querySelector('.anchor-status').textContent.includes('the shape alone')", timeout=5000)
    assert "Check them by eye" in sheet.locator(".anchor-status").inner_text()
    sheet.get_by_role("button", name="Remove anchors").click()
    page.wait_for_function("document.querySelector('.anchor-status').textContent.includes('no anchors yet')", timeout=4000)
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    assert page.locator("[data-ui='anchors.sheet']").count() == 0
    assert bad == [], bad


def test_the_mock_counts_agent_placings_and_more_needs_the_confirming_yes(fresh):
    d = fresh()
    mock, port = d["mock"], d["port"]
    mock.anchor_agent, mock.anchor_used = "mock agent", 15
    assert wait_for(lambda: gj(port, "/api/live")["anchors"]["agent"] == "mock agent")     # (the packet is made on the mock's tick)
    st = gj(port, "/api/live")["anchors"]
    assert st["auto_used"] == 15 and st["auto_limit"] == 15
    post(port, "/api/cmd", [dict(cmd="anchors", model="lattice", op="place")])
    post(port, "/api/cmd", [dict(cmd="anchors", op="more")])
    time.sleep(0.4)
    assert gj(port, "/api/anchors?model=lattice")["anchored"] is False and gj(port, "/api/live")["anchors"]["auto_limit"] == 15
    post(port, "/api/cmd", [dict(cmd="anchors", op="more", confirm=True)])
    assert wait_for(lambda: gj(port, "/api/live")["anchors"]["auto_limit"] == 30)
    post(port, "/api/cmd", [dict(cmd="anchors", model="lattice", op="place")])
    assert wait_for(lambda: gj(port, "/api/anchors?model=lattice")["anchored"])
    assert gj(port, "/api/anchors?model=lattice")["provenance"]["method"] == "agent" and gj(port, "/api/live")["anchors"]["auto_used"] == 16


def test_browser_past_the_run_s_limit_the_agent_button_waits_for_two_presses_that_allow_more(browser, fresh):
    d = fresh()
    mock, port = d["mock"], d["port"]
    mock.anchor_agent, mock.anchor_used = "mock agent", 15
    post(port, "/api/cmd", [dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="lattice"),
                            dict(cmd="select", layer=0, cell=[0, 0, 0])])
    page, bad = open_panel(browser, d["url"])
    page.wait_for_selector("[data-ui='clippanel.anchors']", timeout=5000)
    page.locator("[data-ui='clippanel.anchors']").click()
    sheet = page.locator("[data-ui='anchors.sheet']")
    sheet.wait_for(timeout=3000)
    place = sheet.get_by_role("button", name="Place anchors with an agent")
    more = sheet.get_by_role("button", name="Allow 15 more agent placings")
    yes = sheet.get_by_role("button", name="Yes, spend the credits: allow 15 more")
    page.wait_for_function("document.body.textContent.includes('15 of 15')", timeout=5000)
    assert place.is_disabled() and more.is_visible() and not yes.is_visible()
    n0 = len(mock.log)
    more.click()                                                         # the first press sends nothing
    yes.wait_for(state="visible", timeout=2000)
    page.wait_for_timeout(300)
    assert not sent(mock, "anchors", n0) and not more.is_visible()
    yes.click()
    assert wait_for(lambda: sent(mock, "anchors", n0) == [dict(cmd="anchors", op="more", confirm=True)])
    page.wait_for_function("document.body.textContent.includes('15 of 30')", timeout=5000)
    assert not place.is_disabled() and not more.is_visible() and not yes.is_visible()
    place.click()
    assert wait_for(lambda: sent(mock, "anchors", n0)[-1] == dict(cmd="anchors", model="lattice", op="place"))
    page.wait_for_function("document.querySelector('.anchor-status').textContent.includes('the vision agent')", timeout=5000)
    assert bad == [], bad

