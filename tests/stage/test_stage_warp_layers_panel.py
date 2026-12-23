"""The Curve tools of the Mapping view in a real browser, against the engine's own mapping store behind the panel's dev server."""
import json
import shutil
import subprocess

import numpy as np
import pytest
from stage.mapping import warp as W, warp_layers as L
from test_stage_panel_static import browser, fresh, map_scale, map_surfaces, mouse_drag, tw  # noqa: F401
from test_stage_warp_panel import PANEL, at, chosen, opened


def tool(page, name):
    page.get_by_label("What you drag").select_option(name)


def warp(mock):
    return map_surfaces(mock)[0]["warp"]


def box(page, name):
    page.wait_for_selector(f'[data-at="{name}"]')
    b = page.locator(f'[data-at="{name}"]').bounding_box()
    return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2


def fine(mock, bad):
    assert not bad and not [e for e in mock.errors if e["cmd"] == "surf"], (bad, list(mock.errors))


def test_soft_pull_in_the_panel_is_the_engines(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("no node")
    here = [[100 + 90 * i + 7 * j, 80 + 70 * j + 5 * i] for j in range(5) for i in range(7)]
    goals = [[2, 1, 300, 120], [4, 3, 480, 330], [0, 0, 10, 10]]
    for f, text in (("ui.js", "export const h=0,btn=0,clamp=0;"), ("api.js", "export const cmd=0,sender=0,newGesture=0;"), ("mapping_warp.js", "export const curved=0,chosenPoint=0;"), ("dark_note.js", "export const darkNote=0;"),
                    ("mapping_state.js", "export const M={},out=0,selected=0,selId=0,surf=0,gestureFor=0,limits=0,round=0;"), ("package.json", '{"type": "module"}'),
                    ("mapping_layers.js", (PANEL / "mapping_layers.js").read_text("utf-8")),
                    ("t.js", f"import {{softened}} from './mapping_layers.js';console.log(JSON.stringify(softened({json.dumps(goals)},{json.dumps(here)},6,4,210)));")):
        (tmp_path / f).write_text(text, "utf-8")
    got = json.loads(subprocess.run([node, "t.js"], cwd=tmp_path, capture_output=True, text=True, check=True).stdout)
    want = W._softened([tuple(g) for g in goals], here, 6, 4, 210)
    assert len(got) == len(want) > 6 and np.abs(np.array(sorted(got)) - np.array(sorted(want))).max() < 1e-9


def test_browser_a_column_is_put_where_one_taps_and_removed_again(browser, fresh):
    mock, page, bad = opened(browser, fresh, op="warp", mode="grid")
    b, c = at(page, 1, 1), at(page, 2, 1)
    page.get_by_role("button", name="+ Column here").click()
    page.mouse.click(b["cx"] + 0.3 * (c["cx"] - b["cx"]), b["cy"] + 12)
    assert tw(lambda: warp(mock)["cols"] == 5) and abs(warp(mock)["us"][2] - 0.325) < 0.01
    page.wait_for_selector('.mwarp-pt[data-at="5,1"]')
    d = at(page, 2, 1)
    page.mouse.click(d["cx"], d["cy"])
    chosen(page, 1)
    page.get_by_role("button", name="- Column").click()
    assert tw(lambda: warp(mock)["cols"] == 4 and "us" not in warp(mock))
    fine(mock, bad)
    page.close()


def test_browser_handles_are_dragged_and_removed(browser, fresh):
    mock, page, bad = opened(browser, fresh, op="warp", mode="grid")
    tool(page, "handles")
    b = at(page, 2, 2)
    page.mouse.click(b["cx"], b["cy"])
    x, y = box(page, "handle:hout")
    u0 = len(mock.mapping.output().set._undo)
    mouse_drag(page, x, y, x + 10, y - 40, steps=6)
    assert tw(lambda: warp(mock).get("handles")) and warp(mock)["handles"][0][:3] == (2, 2, "h")
    assert tw(lambda: abs(warp(mock)["handles"][0][6] * 1 - (-40 / map_scale(page) / 600)) < 0.2) and len(mock.mapping.output().set._undo) == u0 + 1
    assert warp(mock)["handles"][0][4] > 0, "the opposite one turned along"
    page.get_by_role("button", name="Remove handles").click()
    assert tw(lambda: "handles" not in warp(mock))
    fine(mock, bad)
    page.close()


def test_browser_fine_points_and_pins(browser, fresh):
    mock, page, bad = opened(browser, fresh, op="warp_shape", shape="column", amount=0.5)
    tool(page, "fine")
    page.get_by_role("button", name="Add fine grid").click()
    x, y = box(page, "fine:5,5")
    before = np.array(W.points_px(map_surfaces(mock)[0], "fine"))
    mouse_drag(page, x, y, x + 15, y + 10, steps=5)
    sc = map_scale(page)
    assert tw(lambda: np.abs(np.array(W.points_px(map_surfaces(mock)[0], "fine"))[5 * 13 + 5] - before[5 * 13 + 5] - (15 / sc, 10 / sc)).max() < 2.5)
    page.keyboard.press("ArrowLeft")
    tool(page, "pins")
    page.mouse.click(x + 60, y + 30)
    px, py = box(page, "pin:0")
    assert abs(px - x - 60) < 2.5 and abs(py - y - 30) < 2.5
    page.wait_for_timeout(200)
    mouse_drag(page, px, py, px + 25, py - 20, steps=5)
    assert tw(lambda: np.hypot(*warp(mock)["pins"][0][2:]) > 0.01)
    page.keyboard.press("Delete")
    assert tw(lambda: "pins" not in warp(mock)) and "fine" in warp(mock)
    fine(mock, bad)
    page.close()


def test_browser_draw_an_outline_and_bend_the_picture_part(browser, fresh):
    mock, page, bad = opened(browser, fresh, op="warp", mode="grid")
    a, c = at(page, 1, 1), at(page, 3, 3)
    tool(page, "cut")
    page.get_by_role("button", name="Draw", exact=True).click()
    for x, y in ((a["cx"], a["cy"]), (c["cx"], a["cy"]), (c["cx"], c["cy"]), (a["cx"] + 20, c["cy"] - 20)):
        page.mouse.click(x, y)
    page.get_by_role("button", name="Finish").click()
    assert tw(lambda: len(warp(mock).get("cut", ())) == 4) and abs(warp(mock)["cut"][0][0] - 0.25) < 0.01
    x, y = box(page, "cut:2")
    mouse_drag(page, x, y, x + 30, y + 30, steps=4)
    assert tw(lambda: warp(mock)["cut"][2][0] > 0.77)
    tool(page, "input")
    page.get_by_role("button", name="Bend picture part").click()
    page.wait_for_selector('.mwarp-input [data-in="4"]')
    b = page.locator('.mwarp-input [data-in="4"]')
    b.scroll_into_view_if_needed()
    b = b.bounding_box()
    mouse_drag(page, b["x"] + b["width"] / 2, b["y"] + b["height"] / 2, b["x"] + b["width"] / 2 + 40, b["y"] + b["height"] / 2, steps=4)
    assert tw(lambda: warp(mock)["input"]["pts"][4][0] > 0.6)
    fine(mock, bad)
    page.close()


def test_browser_keep_use_paste_compare_and_the_stretch_map(browser, fresh):
    mock, page, bad = opened(browser, fresh, op="warp_shape", shape="dome", amount=0.6)
    page.get_by_label("Name for this warp").fill("Pillar")
    page.get_by_role("button", name="Keep", exact=True).click()
    assert tw(lambda: list(mock.mapping.warps) == ["Pillar"])
    page.get_by_role("button", name="Keep as B").click()
    assert tw(lambda: "warp_b" in map_surfaces(mock)[0])
    dome = warp(mock)
    page.get_by_role("button", name="Reset all").click()
    assert tw(lambda: warp(mock)["pts"] != dome["pts"])
    page.get_by_role("button", name="Swap A and B").click()
    assert tw(lambda: warp(mock) == dome)
    mock.submit(dict(cmd="surf", op="add"))
    page.wait_for_function("document.querySelectorAll('.msurf').length === 2")
    page.locator(".msurf-pick").nth(1).click()
    page.wait_for_function("document.querySelectorAll('.msurf')[1].classList.contains('on')")
    page.get_by_role("button", name="Use", exact=True).click()
    assert tw(lambda: map_surfaces(mock)[1].get("warp") == dome)
    page.get_by_role("button", name="Stretch map").click()
    page.wait_for_selector(".mheat polygon", state="attached")
    assert page.locator(".mheat polygon").count() == 2 * 144 and L.EXTRAS
    fine(mock, bad)
    page.close()
