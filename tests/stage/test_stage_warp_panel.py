"""The Curve card and the grid on the picture of the Mapping view, in a real browser against the panel's dev server (the
mapping store behind it is the engine's own). The panel's copy of the maths is checked against the engine's."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.mapping import surfaces as S  # noqa: E402
from stage.mapping import warp as W  # noqa: E402
from test_stage_panel_static import (SEEN, box_of, browser, fresh, map_add, map_open, map_scale, map_surfaces, mouse_drag,  # noqa: E402,F401
                                     open_panel, surf_cmds, tw)

PANEL = ROOT / "stage" / "panel"


def test_the_panels_maths_is_the_engines(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("no node")
    quad = [[200.0, 120.0], [900.0, 60.0], [1000.0, 700.0], [150.0, 640.0]]
    st = S.SurfaceSet((1280, 800), [S.new_surface(1, (1280, 800), corners=quad)])
    st.apply(S.validate_cmd(dict(cmd="surf", op="warp_shape", id=1, shape="dome", amount=0.7)))
    s = json.loads(json.dumps(st.get(1)))
    goals = [[0, 0, 210, 100], [1, 1, 400, 260], [2, 1, 560, 240]]
    ui = "export const h=()=>({}),btn=h,dragState=h,clamp=(v,a,b)=>Math.min(b,Math.max(a,v));"
    (tmp_path / "ui.js").write_text(ui)
    (tmp_path / "api.js").write_text("export const cmd=0,sender=0,newGesture=0;")
    (tmp_path / "mapping_state.js").write_text("export const M={},out=()=>null,selected=0,selId=0,shown=0,surf=0,gestureFor=0,limits=0,round=0;")
    (tmp_path / "mapping_warp.js").write_text((PANEL / "mapping_warp.js").read_text("utf-8"), "utf-8")
    (tmp_path / "mapping_layers.js").write_text((PANEL / "mapping_layers.js").read_text("utf-8"), "utf-8")
    (tmp_path / "dark_note.js").write_text("export const darkNote=()=>({});")
    (tmp_path / "package.json").write_text('{"type": "module"}')
    (tmp_path / "t.js").write_text("import * as w from './mapping_warp.js';\n"
                                   f"const s={json.dumps(s)}, g={json.dumps(goals)};\n"
                                   "console.log(JSON.stringify({line: w.outline(s), sym: w.place(s, g, 'lr'), straight: w.outline({...s, warp: {...s.warp, curve: 'straight'}})}));")
    got = json.loads(subprocess.run([node, "t.js"], cwd=tmp_path, capture_output=True, text=True, check=True).stdout)
    H = W.to_px_matrix(st.get(1))
    for key, curve in (("line", "smooth"), ("straight", "straight")):
        w = dict(st.get(1)["warp"], curve=curve)
        top = [S.apply_h(H, p) for p in W.surface_at(w, np.arange(8 * w["cols"] + 1) / (8 * w["cols"]), [0.0])[0]]
        assert np.abs(np.array(got[key][:len(top)]) - top).max() < 1e-6
    assert st.apply(S.validate_cmd(dict(cmd="surf", op="warp_points", id=1, pts=goals, sym="lr")))
    assert np.abs(np.array(got["sym"]["warp"]["pts"]) - np.array(st.get(1)["warp"]["pts"])).max() < 1e-6
    assert np.abs(np.array(got["sym"]["corners"]) - np.array(st.get(1)["corners"])).max() < 1e-9


def opened(browser, fresh, **warp):
    d = fresh()
    map_add(d["mock"])
    if warp:
        d["mock"].submit(dict(warp, cmd="surf", id=1))
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    return d["mock"], page, bad


def pts(mock):
    s = map_surfaces(mock)[0]
    return np.array(W.points_px(s))


def chosen(page, n):
    """That many points are marked (the picture is drawn on the next animation frame)."""
    page.wait_for_function("(n) => document.querySelectorAll('.mwarp-pt.on').length === n", arg=n, timeout=8000)


def at(page, i, j):
    return box_of(page, f'.mwarp-pt[data-at="{i},{j}"]')


def test_browser_no_surface_no_curve_card(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    assert page.locator(".mwarp-card").is_hidden()
    map_add(d["mock"])
    page.locator(".mwarp-card").wait_for(state="visible")
    assert not bad, bad
    page.close()


def test_browser_a_surface_is_flat_until_curved_is_chosen(browser, fresh):
    mock, page, bad = opened(browser, fresh)
    assert page.locator(".mwarp-pt").count() == 0
    page.get_by_label("Surface is").select_option("grid")
    page.wait_for_selector('.mwarp-pt[data-at="2,2"]')
    assert page.locator(".mwarp-pt").count() == 25 - 4 and "curved" in page.locator(".msurf-tags").first.inner_text()
    page.get_by_label("Cells across").fill("6")
    page.get_by_label("Cells across").press("Enter")
    assert tw(lambda: map_surfaces(mock)[0]["warp"]["cols"] == 6)
    page.get_by_label("Surface is").select_option("corners")
    page.wait_for_function("!document.querySelector('.mwarp-pt')")
    assert map_surfaces(mock)[0]["warp"]["cols"] == 6, "the grid is kept"
    assert not bad, bad
    page.close()


def test_browser_dragging_a_point_with_symmetry_is_one_undo_step(browser, fresh):
    mock, page, bad = opened(browser, fresh, op="warp", mode="grid")
    page.wait_for_selector('.mwarp-pt[data-at="1,1"]')
    page.get_by_label("Symmetry").select_option("lr")
    before, sc = pts(mock), map_scale(page)
    u0 = len(mock.mapping.output().set._undo)
    b = at(page, 1, 1)
    mouse_drag(page, b["cx"], b["cy"], b["cx"] + 12, b["cy"] - 18, steps=8)
    assert tw(lambda: np.abs(pts(mock)[6] - before[6] - (12 / sc, -18 / sc)).max() < 2.5), pts(mock)[6] - before[6]
    assert np.abs(pts(mock)[8] - before[8] - (-12 / sc, -18 / sc)).max() < 2.5, "the mirror image follows"
    assert len(mock.mapping.output().set._undo) == u0 + 1
    page.keyboard.press("Control+z")
    assert tw(lambda: np.abs(pts(mock) - before).max() < 1e-6)
    assert not bad and not [e for e in mock.errors if e["cmd"] == "surf"], (bad, list(mock.errors))
    page.close()


def test_browser_choose_several_nudge_reset_and_a_corner_that_carries_the_curve(browser, fresh):
    mock, page, bad = opened(browser, fresh, op="warp_shape", shape="arch", amount=0.6)
    page.wait_for_selector('.mwarp-pt[data-at="1,1"]')
    home = pts(mock)
    cols = map_surfaces(mock)[0]["warp"]["cols"]
    page.get_by_role("button", name="Select several").click()
    for i in (1, 2):
        b = at(page, i, 1)
        page.mouse.click(b["cx"], b["cy"])
    chosen(page, 2)
    page.keyboard.press("Shift+ArrowDown")
    n = cols + 1
    assert tw(lambda: abs(pts(mock)[n + 1][1] - home[n + 1][1] - 10) < 0.01 and abs(pts(mock)[n + 2][1] - home[n + 2][1] - 10) < 0.01)
    page.get_by_role("button", name="Whole row").click()
    chosen(page, n)
    page.get_by_role("button", name="Reset chosen").click()
    assert tw(lambda: all(abs(p[1] - 1 / map_surfaces(mock)[0]["warp"]["rows"]) < 1e-8 for p in map_surfaces(mock)[0]["warp"]["pts"][n:2 * n]))
    page.keyboard.press("Escape")
    chosen(page, 0)
    # a box round points: drag from outside the surface
    a, z = at(page, 1, 0), at(page, 3, 1)
    mouse_drag(page, a["cx"] - 26, a["cy"] - 34, z["cx"] + 26, z["cy"] + 26, steps=5)
    page.wait_for_function("document.querySelectorAll('.mwarp-pt.on').length >= 4", timeout=8000)
    page.keyboard.press("Escape")
    page.get_by_role("button", name="Select several").click()
    warp = map_surfaces(mock)[0]["warp"]["pts"]
    b = box_of(page, '.mhandle[data-i="2"][data-m="0"]')
    mouse_drag(page, b["cx"], b["cy"], b["cx"] + 40, b["cy"] + 20)
    assert tw(lambda: surf_cmds(mock, "move_corner"))
    assert map_surfaces(mock)[0]["warp"]["pts"] == warp
    assert not bad, bad
    page.close()


def test_browser_shapes_have_an_amount_and_a_fold_is_marked(browser, fresh):
    mock, page, bad = opened(browser, fresh, op="warp", mode="grid")
    page.wait_for_selector('.mwarp-pt[data-at="1,1"]')
    page.get_by_label("Starting shape").select_option("dome")
    assert tw(lambda: (map_surfaces(mock)[0]["warp"]["shape"] or {}).get("kind") == "dome")
    page.wait_for_function("!document.querySelector('[aria-label=\"Shape amount\"]').disabled")
    page.get_by_label("Shape amount").fill("-0.8")
    assert tw(lambda: abs(map_surfaces(mock)[0]["warp"]["shape"]["amount"] + 0.8) < 1e-6)
    assert page.locator(".mwarp-warn").is_hidden()
    p = pts(mock)[6]
    mock.submit(dict(cmd="surf", op="warp_points", id=1, pts=[[1, 1, p[0] + 260, p[1]]]))
    page.wait_for_selector(".mwarp-fold", state="attached")
    assert page.locator(".mwarp-warn").is_visible()
    page.get_by_role("button", name="Reset all").click()
    page.wait_for_function("!document.querySelector('.mwarp-fold')")
    assert not bad, bad
    page.close()


def test_browser_touch_drags_a_point(browser, fresh):
    d = fresh()
    mock = d["mock"]
    map_add(mock)
    mock.submit(dict(cmd="surf", op="warp", id=1, mode="grid"))
    ctx = browser.new_context(viewport=dict(width=1440, height=900), has_touch=True)
    page = ctx.new_page()
    page.add_init_script(SEEN)
    page.goto(d["url"])
    page.wait_for_selector('.cell:not(.empty)', timeout=45000)
    page.locator('.viewsw [data-view="mapping"]').click()
    page.wait_for_selector('.mwarp-pt[data-at="2,2"]')
    time.sleep(0.5)
    before, b, cdp = pts(mock), at(page, 2, 2), ctx.new_cdp_session(page)
    # 12 px beside the point: a finger is not exact
    x, y = b["cx"] + 9, b["cy"] + 8
    cdp.send("Input.dispatchTouchEvent", dict(type="touchStart", touchPoints=[dict(x=x, y=y)]))
    for k in range(1, 7):
        cdp.send("Input.dispatchTouchEvent", dict(type="touchMove", touchPoints=[dict(x=x + 5 * k, y=y)]))
        time.sleep(0.03)
    cdp.send("Input.dispatchTouchEvent", dict(type="touchEnd", touchPoints=[]))
    sc = map_scale(page)
    assert tw(lambda: np.abs(pts(mock)[12] - before[12] - (30 / sc, 0)).max() < 3), pts(mock)[12] - before[12]
    ctx.close()
