"""The guided page for automatic mapping, in a real browser against the panel's dev server: the job behind it is the engine's own,
in a simulated room with a box and a round plate on the wall. No projector, no webcam."""
import json
import sys
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage_panel_static import TOKEN, browser, fresh, map_add, map_open, map_surfaces, mouse_drag, open_panel, sent, tw  # noqa: E402,F401


def page_of(browser, fresh, **kw):
    d = fresh()
    for k, v in kw.items():
        setattr(d["mock"], k, v)
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    return d["mock"], page, bad


def auto(page):
    return page.locator('.auto[aria-label^="Automatic mapping"]')


def scan(page, mock):
    page.get_by_role("button", name="Automatic...").click()
    page.get_by_text("Nobody here is sensitive").click()
    page.get_by_role("button", name="Scan the wall").click()
    page.wait_for_selector(".auto-review", timeout=120000)


def test_browser_nothing_starts_until_the_warning_is_agreed_to(browser, fresh):
    mock, page, bad = page_of(browser, fresh)
    assert auto(page).is_hidden() and page.get_by_role("button", name="Automatic...").is_visible()
    page.get_by_role("button", name="Automatic...").click()
    text = auto(page).inner_text()
    for words in ("sensitive to flashing light", "takes pictures", "stay on this computer", "No sound"):
        assert words in text
    assert page.get_by_role("button", name="Scan the wall").is_disabled() and page.get_by_role("button", name="Check the room").is_disabled()
    page.get_by_text("Nobody here is sensitive").click()
    assert page.get_by_role("button", name="Scan the wall").is_enabled()
    page.get_by_role("button", name="Back to mapping by hand").click()
    page.get_by_role("button", name="Automatic...").click()
    assert page.get_by_role("button", name="Scan the wall").is_disabled(), "it asks again each time the page is opened"
    assert not [c for c in sent(mock, "automap") if c["op"] != "cameras"]
    page.get_by_role("button", name="Back to mapping by hand").click()
    page.get_by_role("button", name="+ Quad").click()
    assert tw(lambda: len(map_surfaces(mock)) == 1), "mapping by hand is as it was"
    assert not bad, bad
    page.close()


def test_browser_scan_choose_edit_accept_and_undo(browser, fresh):
    mock, page, bad = page_of(browser, fresh)
    scan(page, mock)
    rows = page.locator(".auto-row")
    assert rows.count() == 3 and map_surfaces(mock) == []
    assert "corrected" in auto(page).inner_text()
    page.wait_for_function("!!document.querySelector('.auto-svg image')")
    # pick the round plate in the photo, leave it out; rename the box and give it a grid
    c = [p for p in json.loads(mock.automap.api()[1])["proposals"]]
    plate = next(i for i, p in enumerate(c) if p["fill"] == "shape")
    box = next(i for i, p in enumerate(c) if p["fill"] == "face")
    page.locator(f'.auto-pick[data-i="{plate}"]').click()
    page.get_by_role("button", name=f"Use {c[plate]['name']}").click()
    page.wait_for_function("document.querySelectorAll('.auto-row.off').length === 1")
    page.locator(f'.auto-pick[data-i="{box}"]').click()
    name = page.get_by_label(f"Name of {c[box]['name']}")
    name.fill("Speaker")
    name.press("Enter")
    assert tw(lambda: mock.automap.proposals[box]["name"] == "Speaker")
    page.wait_for_selector("text=Speaker")
    page.get_by_label("Grid", exact=True).select_option("4x4")
    assert tw(lambda: mock.automap.proposals[box]["cols"] == 4 and not mock.automap.running)
    # drag a corner of its outline in the photo: it is fitted again
    page.wait_for_timeout(300)
    before = mock.automap.proposals[box]["outline"][2]
    b = page.locator('.auto-dot[data-k="2"]').bounding_box()
    mouse_drag(page, b["x"] + b["width"] / 2, b["y"] + b["height"] / 2, b["x"] - 14, b["y"] - 12)
    assert tw(lambda: abs(mock.automap.proposals[box]["outline"][2][0] - before[0]) > 8 and not mock.automap.running), mock.automap.words
    page.get_by_role("button", name="Put 2 into the mapping").click()
    page.wait_for_selector("text=ordinary surfaces now")
    assert [s["name"] for s in map_surfaces(mock)] == ["Wall", "Speaker"]
    page.get_by_role("button", name="Show the mapping").click()
    page.wait_for_selector(".msurf-name >> text=Speaker")
    page.get_by_role("button", name="Undo mapping").click()
    assert tw(lambda: map_surfaces(mock) == [])
    assert not bad and not [e for e in mock.errors if e["cmd"] == "automap"], (bad, list(mock.errors))
    page.close()


def test_browser_show_on_the_wall_then_scan_again_keeps_a_hand_edit(browser, fresh):
    mock, page, bad = page_of(browser, fresh)
    scan(page, mock)
    page.get_by_role("button", name="Show them on the wall").click()
    assert tw(lambda: mock.mapping.wall.up and mock.mapping.wall._b.max() > 50)
    page.wait_for_selector("text=Stop showing them")
    page.get_by_role("button", name="Put 3 into the mapping").click()
    page.wait_for_selector("text=ordinary surfaces now")
    assert not mock.mapping.wall.up, "the show is back"
    box = next(s for s in map_surfaces(mock) if s["name"] == "Flat thing 1")
    mock.submit(dict(cmd="surf", op="nudge", id=box["id"], i=0, dx=-9, dy=6))
    page.get_by_role("button", name="Show the mapping").click()
    scan(page, mock)
    page.wait_for_selector("text=changed by hand")
    sel = page.locator('.auto-row:has-text("Flat thing 1") select[aria-label^="You have this one already"]')
    assert sel.input_value() == "keep"
    sel.select_option("both")
    assert tw(lambda: next(p for p in mock.automap.proposals if p["name"] == "Flat thing 1")["choice"] == "both")
    page.get_by_role("button", name="Put 3 into the mapping").click()
    page.wait_for_selector("text=ordinary surfaces now")
    assert len(map_surfaces(mock)) == 3
    assert not bad, bad
    page.close()


def test_browser_room_check_failure_words_and_drift(browser, fresh):
    mock, page, bad = page_of(browser, fresh, wall_kw=dict(blur=4.0))
    page.get_by_role("button", name="Automatic...").click()
    page.get_by_text("Nobody here is sensitive").click()
    page.get_by_role("button", name="Check the room").click()
    page.wait_for_selector(".auto-findings .fail", timeout=120000)
    assert "focus" in page.locator(".auto-findings .fail").inner_text() and "turn its focus ring" in auto(page).inner_text()
    mock.wall_kw = dict(events=[{"kind": "camera_gone", "from": 8.0}])
    page.get_by_role("button", name="Scan the wall").click()
    page.wait_for_selector(".auto-bad >> text=map by hand", timeout=120000)
    mock.wall_kw = dict(texture=0.25, ambient=0.05)
    page.get_by_role("button", name="Scan the wall").click()
    page.wait_for_selector(".auto-review", timeout=120000)
    page.get_by_role("button", name="Put 3 into the mapping").click()
    page.wait_for_selector("text=ordinary surfaces now")
    old = json.loads(json.dumps(map_surfaces(mock)))
    page.get_by_role("button", name="Show the mapping").click()
    mock.wall_kw["events"] = [{"kind": "shove", "from": 0.0}]
    page.get_by_role("button", name="Automatic...").click()
    page.get_by_text("Nobody here is sensitive").click()
    page.get_by_role("button", name="Has anything moved?").click()
    page.get_by_role("button", name="Put the picture back").click(timeout=120000)
    assert tw(lambda: abs(map_surfaces(mock)[1]["corners"][0][0] - old[1]["corners"][0][0]) > 2)
    assert not bad, bad
    page.close()


def test_the_routes_need_the_token(fresh):
    d = fresh()
    for path in ("/api/automap", "/api/automap/photo.jpg"):
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"http://127.0.0.1:{d['port']}{path}", timeout=5)
    r = urllib.request.Request(f"http://127.0.0.1:{d['port']}/api/automap", headers={"X-Token": TOKEN})
    assert json.loads(urllib.request.urlopen(r, timeout=5).read())["phase"] == "idle"


def test_browser_the_whole_room_from_kept_scans_with_its_unseen_part(browser, fresh, tmp_path):
    """The page for several webcam positions: how many scans there are, putting them together, and the room as the projector sees it."""
    import os
    from test_stage_automap_room import shelve
    mock, page, bad = page_of(browser, fresh)
    shelve(mock.automap.folder)
    mock.mapping.attach_output(None, (1280, 800))
    mock.automap.scans = mock.automap._stored()
    mock.automap._changed()
    page.get_by_role("button", name="Automatic...").click()
    block = page.locator("details.auto-more", has_text="The whole room (2 scans)")
    block.wait_for()
    assert block.get_by_role("button", name="Scan from here too").is_disabled(), "it asks again before it shows stripes"
    block.get_by_role("button", name="Put the room together").click()
    page.wait_for_selector(".auto-review", timeout=120000)
    assert page.get_by_role("button", name="The room, from the projector").get_attribute("aria-pressed") == "true"
    page.wait_for_selector('.auto-svg image[href^="blob:"]')
    assert "no scan has seen" in page.locator(".auto-fix").inner_text() and page.locator(".auto-row").count() == 2
    if os.environ.get("ROOM_SHOTS"):
        page.screenshot(path=str(Path(os.environ["ROOM_SHOTS"]) / "room_from_scans.png"))
    page.get_by_role("button", name="Put 2 into the mapping").click()
    assert tw(lambda: [s.get("role") for s in map_surfaces(mock)] == ["wall", "object"])
    assert not bad, bad
    page.close()
