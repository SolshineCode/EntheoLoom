"""Shapes, faces and edges in the Object card, in a real browser against the engine's own mapping store."""
import numpy as np
from stage.mapping import pose as P
from test_stage_panel_object import BOX, objcal, px_of, session, start
from test_stage_panel_static import browser, fresh, map_open, map_scale, mouse_drag, open_panel, tw, wait_for  # noqa: F401


def test_browser_make_a_shape_and_say_what_its_faces_show(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    map_open(page)
    card = page.locator('#mappane section[aria-label="Object"]')
    card.get_by_text("Make a shape from measurements").click()
    page.get_by_label("Ready-made shape").select_option("stairs")
    page.get_by_label("Shape steps").fill("2")
    page.get_by_label("Shape width").fill("500")
    card.get_by_role("button", name="Make this shape").click()
    assert tw(lambda: (mock.mapping.objcal.made or {}).get("model") == "model:stairs_500x600x900x2")
    page.wait_for_function("document.querySelector('#mappane select[aria-label=\"Object model\"]').value === 'model:stairs_500x600x900x2'")
    page.wait_for_function("document.querySelector('.obj-faces select').options.length === 9")
    card.get_by_text("What each face shows").click()
    page.get_by_label("Face", exact=True).select_option(label="tread 2")
    page.get_by_label("What the face shows").select_option("colour")
    wraps = lambda: mock.mapping.output().set.extra.get("wraps", {}).get("model:stairs_500x600x900x2", {})      # noqa: E731
    assert tw(lambda: wraps() == {"3": {"show": "colour"}})
    page.get_by_label("Face", exact=True).select_option("all")
    page.get_by_label("Which part of the clip").select_option("left")
    assert tw(lambda: len(wraps()) == 8 and wraps()["3"]["show"] == "colour" and wraps()["0"]["rect"] == [0, 0, 0.5, 1])
    card.get_by_role("button", name="Turn").click()
    assert tw(lambda: wraps()["5"].get("turn") == 1)
    page.keyboard.press("Control+z")
    assert tw(lambda: "turn" not in wraps()["5"]), "one undo step"
    assert not bad and not [e for e in mock.errors if e["cmd"] == "objcal"], (bad, list(mock.errors))
    page.close()


def test_browser_an_edge_is_dragged_onto_the_real_one(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    card = start(page, mock)
    served = mock.model_points(BOX)
    for p in served["points"][:7]:
        x, y = px_of(p)
        mock.submit(dict(cmd="objcal", op="point_add", p=p, x=x + 6, y=y + 4))       # all of it a little off
    assert wait_for(lambda: session(mock).fit is not None and session(mock).solved == session(mock).gen, 12)
    page.wait_for_selector(".obj-line", state="attached")
    page.locator(".obj-match").scroll_into_view_if_needed()
    card.get_by_role("button", name="Drag edges").click()
    lines = [r for r in mock.mapping.objcal._lines(session(mock)) if r[5]]
    r = max(lines, key=lambda q: np.hypot(q[1] - q[3], q[2] - q[4]))
    b, sc = page.locator(".map-stage").bounding_box(), map_scale(page)
    m = page.evaluate("(() => { const v = document.querySelector('.map-svg').getAttribute('viewBox').split(' ').map(Number); return [-v[0], -v[1]]; })()")
    x, y = b["x"] + ((r[1] + r[3]) / 2 + m[0]) * sc, b["y"] + ((r[2] + r[4]) / 2 + m[1]) * sc
    n = len(mock.log)
    mouse_drag(page, x, y, x - 12, y - 10, steps=5)
    assert tw(lambda: len(objcal(mock, "edge_add", n)) == 1 and objcal(mock, "edge_move", n))
    want = np.array(r[1:5]) - np.array([12, 10, 12, 10]) / sc
    assert tw(lambda: np.abs(np.array(session(mock).edges[0][6:]) - want).max() < 3 / sc), (session(mock).edges, want)
    assert not objcal(mock, "point_move", n), "the tap did not take a crosshair along"
    page.keyboard.press("ArrowLeft")
    assert tw(lambda: objcal(mock, "edge_nudge", n) and abs(session(mock).edges[0][6] - (want[0] - 1)) < 3 / sc)
    assert wait_for(lambda: session(mock).solved == session(mock).gen and session(mock).fit and session(mock).fit.get("edge_off"), 15), session(mock).note
    assert np.isfinite(P.project(session(mock).fit["p"], served["points"][:3])).all()
    page.keyboard.press("Delete")
    assert tw(lambda: not session(mock).edges)
    assert not bad and not [e for e in mock.errors if e["cmd"] == "objcal"], (bad, list(mock.errors))
    page.close()


def test_browser_finding_it_without_a_scan_says_what_to_do(browser, fresh):
    d = fresh()
    mock = d["mock"]

    def none():
        raise ValueError("there is no wall scan yet: make one with Automatic... above the picture")
    mock.mapping.objcal.scan_of, mock.mapping.objcal.mesh_of = none, lambda m: None
    page, bad = open_panel(browser, d["url"])
    card = start(page, mock)
    card.get_by_role("button", name="Find it in the scan").click()
    page.wait_for_function("document.querySelector('.obj-match .hint').textContent.includes('no wall scan yet')")
    assert not session(mock).points and not bad
    page.close()
