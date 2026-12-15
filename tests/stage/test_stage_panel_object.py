"""The Mapping view's Object card (stage/panel/mapping_object.js): calibrating a real object for a 3D model from the
panel, against the panel mock (which runs the real mapping store). Headless browser tests, and the texts."""
import json
import sys
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage_panel_static import (TOKEN, browser, cell_at, fresh, map_open, open_panel, sent, slot_of, tw,  # noqa: E402,F401
                                     wait_for)

PANEL = ROOT / "stage" / "panel"
BOX = "model:lattice"


def gj(port, path):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"X-Token": TOKEN})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def objcal(mock, op, since=0, **match):
    return [c for c in sent(mock, "objcal", since) if c.get("op") == op and all(c.get(k) == v for k, v in match.items())]


def session(mock):
    return mock.mapping.objcal.session


def px_of(p):
    """The mock room's projector: where a model point lands (a plain pinhole 3 model radii away)."""
    return [640 + 900 * p[0] / (p[2] + 3), 400 + 900 * p[1] / (p[2] + 3)]


def start(page, mock, model="lattice"):
    map_open(page)
    card = page.locator('#mappane section[aria-label="Object"]')
    card.wait_for()
    page.wait_for_function("document.querySelector('#mappane select[aria-label=\"Object model\"]').options.length >= 2")
    page.locator('#mappane select[aria-label="Object model"]').select_option("model:" + model)
    card.get_by_role("button", name="Start").click()
    assert wait_for(lambda: session(mock) is not None), list(mock.errors)
    page.wait_for_function("(document.querySelector('.obj-cloud')._dots || []).length > 0", timeout=8000)
    return card


def dots(page):
    return page.evaluate("document.querySelector('.obj-cloud')._dots.map((d) => ({i: d.i, x: d.x, y: d.y, front: d.front, mark: d.mark}))")


def click_dot(page, d):
    b = page.locator(".obj-cloud").bounding_box()
    page.mouse.click(b["x"] + d["x"], b["y"] + d["y"])


# ------------------------------------------------------------------ the mock serves a model's points

def test_the_mock_serves_model_points_as_the_engine_does(fresh):
    d = fresh()
    r = gj(d["port"], "/api/model_points?model=model:lattice")
    assert r["model"] == "model:lattice" and r["landmarks"] == 14 and len(r["points"]) == len(r["normals"]) >= 14
    for bad, code in (("model:nope", 404), ("../x", 400)):
        with pytest.raises(urllib.error.HTTPError) as e:
            gj(d["port"], "/api/model_points?model=" + bad)
        assert e.value.code == code


# ------------------------------------------------------------------ the card

def test_browser_object_card_from_start_to_accept(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    n0 = len(mock.log)
    card = start(page, mock)
    assert objcal(mock, "begin", n0) == [dict(cmd="objcal", op="begin", model=BOX)]
    assert "add 6 more points" in card.locator(".obj-read").inner_text().lower()
    served = gj(d["port"], "/api/model_points?model=" + BOX)
    seen = dots(page)
    assert len(seen) == len(served["points"]) and sum(1 for q in seen if q["mark"]) == 14
    front = [q for q in seen if q["mark"] and q["front"]]
    assert len(front) >= 3, "a box seen from a corner shows landmarks"
    n1 = len(mock.log)
    click_dot(page, front[0])                                   # a tap on a dot takes that point of the model
    assert tw(lambda: objcal(mock, "point_add", n1)), mock.log[n1:]
    c = objcal(mock, "point_add", n1)[0]
    assert c["p"] == pytest.approx(served["points"][front[0]["i"]], abs=1e-4) and "vertex" not in c
    assert wait_for(lambda: len(session(mock).points) == 1)
    page.wait_for_selector(".obj-point")
    # dragging the cloud turns it and takes no point
    b = page.locator(".obj-cloud").bounding_box()
    page.mouse.move(b["x"] + 40, b["y"] + 40)
    page.mouse.down()
    page.mouse.move(b["x"] + 140, b["y"] + 70, steps=6)
    page.mouse.up()
    page.wait_for_timeout(150)
    assert len(objcal(mock, "point_add", n1)) == 1
    turned = dots(page)
    assert any(abs(a["x"] - q["x"]) > 3 for a, q in zip(seen, turned)), "the cloud turned"
    # the operator's hands, here the test's: six more landmarks, each crosshair on its real place
    used = {front[0]["i"]}
    for i in [m for m in range(8) if m not in used][:6]:           # corners: never all on one face
        mock.submit(dict(cmd="objcal", op="point_add", p=served["points"][i]))
        used.add(i)
    assert wait_for(lambda: len(session(mock).points) == 7)
    for k, q in enumerate(list(session(mock).points)):
        x, y = px_of(q[:3])
        mock.submit(dict(cmd="objcal", op="point_move", i=k, x=x, y=y))
    assert wait_for(lambda: session(mock).fit is not None and session(mock).solved == session(mock).gen, 12), session(mock).note
    read = card.locator(".obj-read")
    page.wait_for_function("document.querySelector('.obj-read').textContent.includes('px')", timeout=8000)
    text = read.inner_text()
    assert "fit" in text.lower() and "px" in text and "from the lens" in text
    assert page.locator(".obj-point").count() == 7
    assert page.locator(".map-svg .obj-cross").count() == 7          # the crosshairs are drawn on the projector's picture
    n2 = len(mock.log)
    card.get_by_role("button", name="Accept").click()
    assert tw(lambda: objcal(mock, "accept", n2))
    assert wait_for(lambda: session(mock) is None and BOX in mock.mapping.output().set.extra["objects"])
    page.wait_for_function("document.querySelector('.obj-saved').textContent.includes('lattice')", timeout=8000)
    page.wait_for_function("document.querySelectorAll('.map-svg .obj-cross').length === 0", timeout=8000)
    # forgetting asks twice
    n3 = len(mock.log)
    forget = card.get_by_role("button", name="Forget this object")
    forget.click()
    page.wait_for_timeout(200)
    assert not objcal(mock, "remove", n3)
    card.get_by_role("button", name="Tap again: forget it").click()
    assert tw(lambda: objcal(mock, "remove", n3, model=BOX))
    assert wait_for(lambda: BOX not in mock.mapping.output().set.extra["objects"])
    assert mock.mapping.output().set.extra["lens"] is not None
    lens = card.get_by_role("button", name="Forget the lens")
    lens.click()
    card.get_by_role("button", name="Tap again: forget the lens").click()
    assert wait_for(lambda: mock.mapping.output().set.extra["lens"] is None)
    assert not bad, bad
    page.close()


def test_browser_object_keys_nudge_the_chosen_crosshair_and_a_tap_on_the_picture_moves_it(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    card = start(page, mock)
    for p in ([0.1, 0.2, 0.3], [-0.2, 0.1, 0.0], [0.3, -0.3, 0.1]):
        mock.submit(dict(cmd="objcal", op="point_add", p=p))
    assert wait_for(lambda: len(session(mock).points) == 3 and session(mock).selected == 2)
    page.wait_for_function("document.querySelectorAll('.obj-point').length === 3")
    page.locator(".map-hint").click()                           # the keys go to the view, not to a field
    n0 = len(mock.log)
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    page.keyboard.press("Shift+ArrowDown")
    page.keyboard.press("Control+ArrowLeft")
    assert tw(lambda: len(objcal(mock, "point_nudge", n0)) >= 4), mock.log[n0:]
    cs = objcal(mock, "point_nudge", n0)
    assert [(c["i"], c["dx"], c["dy"]) for c in cs[:4]] == [(2, 1, 0), (2, 1, 0), (2, 0, 10), (2, -0.1, 0)], cs
    assert cs[0]["g"] == cs[1]["g"] and cs[2]["g"] != cs[1]["g"]
    assert not sent(mock, "surf", n0), "with a calibration running the arrow keys are the crosshair's"
    n1 = len(mock.log)
    page.keyboard.press("Tab")                                  # the next point (round to the first)
    assert tw(lambda: objcal(mock, "point_select", n1, i=0)), mock.log[n1:]
    page.keyboard.press("Shift+Tab")
    assert tw(lambda: objcal(mock, "point_select", n1, i=2)), mock.log[n1:]
    assert wait_for(lambda: session(mock).selected == 2)
    # a tap on the projector's picture puts the chosen crosshair there (coarse; the keys do the rest)
    page.locator('.obj-point[data-i="1"] .obj-pick').click()
    assert wait_for(lambda: session(mock).selected == 1)
    box = page.locator(".map-svg").bounding_box()
    scale = float(page.locator(".map-stage").get_attribute("data-scale"))
    m = round(max(1280, 800) * 0.1)
    want = (300.0, 200.0)
    n2 = len(mock.log)
    page.mouse.click(box["x"] + (want[0] + m) * scale, box["y"] + (want[1] + m) * scale)
    assert tw(lambda: objcal(mock, "point_move", n2, i=1)), mock.log[n2:]
    c = objcal(mock, "point_move", n2, i=1)[-1]
    assert abs(c["x"] - want[0]) < 3 and abs(c["y"] - want[1]) < 3, c
    # a row's own button deletes its point; Cancel ends it all
    n3 = len(mock.log)
    page.locator('.obj-point[data-i="0"] .obj-del').click()
    assert tw(lambda: objcal(mock, "point_del", n3, i=0))
    card.get_by_role("button", name="Cancel").click()
    assert wait_for(lambda: session(mock) is None)
    page.wait_for_function("document.querySelectorAll('.obj-point').length === 0")
    n4 = len(mock.log)
    page.keyboard.press("ArrowRight")                           # no session: the arrow keys are the surfaces' again
    page.wait_for_timeout(250)
    assert not objcal(mock, "point_nudge", n4)
    assert not bad, bad
    page.close()


def test_browser_clip_panel_says_stand_at_the_projector_and_what_it_needs(browser, fresh):
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator("#browser [role=tab]", has_text="Sources").click()
    page.locator(".modellist .modelrow").first.wait_for()
    cell_at(page, 3, 0).click()
    page.locator('.modelrow[data-model="lattice"]').click()
    assert wait_for(lambda: slot_of(mock, 3, 0) is not None and slot_of(mock, 3, 0).clip_id == BOX)
    ctl = page.locator('.p-clip .genbank .ctl[data-path="clip/0/3/0/gen/projector"]')
    ctl.wait_for(timeout=8000)
    assert "Stand at the projector" in ctl.inner_text()
    note = page.locator(".p-clip .genbank .projnote")
    assert "needs a calibrated object" in note.inner_text() and "Mapping" in note.inner_text()
    st = mock.mapping
    st.object_command(dict(cmd="objcal", op="begin", model=BOX))
    for q in [[x, y, z] for x in (-0.5, 0.5) for y in (-0.4, 0.4) for z in (-0.3, 0.3)][:7]:
        x, y = px_of(q)
        st.object_command(dict(cmd="objcal", op="point_add", p=q, x=x, y=y))
    assert wait_for(lambda: session(mock) is not None and session(mock).fit is not None, 12)
    st.object_command(dict(cmd="objcal", op="accept"))
    page.wait_for_function("document.querySelector('.p-clip .genbank .projnote').textContent.includes('calibrated')"
                           " && !document.querySelector('.p-clip .genbank .projnote').textContent.includes('needs')", timeout=8000)
    mock.submit(dict(cmd="surf", op="add"))                      # a surface that moves the picture: no longer exact
    mock.submit(dict(cmd="surf", op="nudge", id=1, i=0, dx=40, dy=30))
    page.wait_for_function("document.querySelector('.p-clip .genbank .projnote').textContent.includes('mapping surfaces')", timeout=8000)
    assert "warn" in note.get_attribute("class")
    assert not bad, bad
    page.close()


def test_browser_object_points_from_a_scan_photo(browser, fresh):
    d = fresh()
    mock = d["mock"]
    mock.objscan = dict(size=[1280, 800], photo=[640, 400])
    page, bad = open_panel(browser, d["url"])
    card = start(page, mock)
    use = card.get_by_role("button", name="Use a scan")
    use.wait_for()
    assert not page.locator(".obj-photo").is_visible()
    use.click()
    page.wait_for_function("(() => { const i = document.querySelector('.obj-photo'); return i && !i.hidden && i.naturalWidth > 0; })()", timeout=8000)
    front = [q for q in dots(page) if q["mark"] and q["front"]]
    n0 = len(mock.log)
    click_dot(page, front[0])
    page.wait_for_function("document.querySelector('.obj-scannote').textContent.includes('same spot in the photo')")
    page.wait_for_timeout(200)
    assert not objcal(mock, "point_add", n0), "with the scan in use a tap on the model only chooses the point"
    b = page.locator(".obj-photo").bounding_box()
    page.mouse.click(b["x"] + b["width"] * 0.5, b["y"] + b["height"] * 0.25)          # camera pixel (320, 100)
    assert tw(lambda: objcal(mock, "point_add", n0)), mock.log[n0:]
    c = objcal(mock, "point_add", n0)[0]
    assert abs(c["x"] - 640) < 6 and abs(c["y"] - 200) < 6 and len(c["p"]) == 3, c    # the mock's scan doubles the coordinates
    assert wait_for(lambda: len(session(mock).points) == 1 and abs(session(mock).points[0][3] - 640) < 6)
    assert "arrow keys" in page.locator(".obj-scannote").inner_text()
    n1 = len(mock.log)
    click_dot(page, front[1])
    page.wait_for_function("document.querySelector('.obj-scannote').textContent.includes('same spot in the photo')")
    page.mouse.click(b["x"] + 3, b["y"] + b["height"] * 0.5)                           # the mock calls this an edge
    page.wait_for_function("document.querySelector('.obj-scannote').textContent.includes('edge')")
    assert not objcal(mock, "point_add", n1)
    use.click()                                                                        # without the scan a tap adds at once again
    click_dot(page, front[1])
    assert tw(lambda: objcal(mock, "point_add", n1)) and "x" not in objcal(mock, "point_add", n1)[0]
    assert not bad, bad
    page.close()


def test_browser_no_scan_no_button(browser, fresh):
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    card = start(page, d["mock"])
    page.wait_for_timeout(400)
    assert not card.get_by_role("button", name="Use a scan").is_visible()
    assert not bad, bad
    page.close()


# ------------------------------------------------------------------ the words

def test_the_card_carries_the_lessons():
    js = (PANEL / "mapping_object.js").read_text(encoding="utf-8")
    flat = " ".join(js.split())
    for word in ("keystone", "matte", "face centre", "ten points", "do not touch", "Stand at the projector".split()[0],
                 "one face", "two ways"):
        assert word.lower() in flat.lower(), word
    for banned in ("window.prompt", "alert(", "innerHTML"):
        assert banned not in js, banned
    side = (PANEL / "mapping_side.js").read_text(encoding="utf-8")
    assert "objectCard" in side and "paintObject" in side
    assert "Stand at the projector" in (PANEL / "gen_list.js").read_text(encoding="utf-8")


def test_the_scan_warns_about_flashing_stripes_where_it_is_started():
    doc = " ".join((ROOT / "docs" / "MAPPING_AN_OBJECT.md").read_text(encoding="utf-8").split())
    tool = " ".join((ROOT / "tools" / "room_scan.py").read_text(encoding="utf-8").split())
    for text in (doc, tool):
        assert "photosensitive" in text and "stripes" in text and "flash" in text
    import subprocess
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "room_scan.py"), "--help"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "photosensitive" in " ".join(r.stdout.split())
