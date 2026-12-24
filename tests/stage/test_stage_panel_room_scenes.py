"""The Library's "Room scenes" section (stage/panel/room_scenes.js) in a real browser, with the real engine and server behind it. No graphics card: the program picture is a made-up one."""
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
cv2 = pytest.importorskip("cv2")
from stage.play import testroom  # noqa: E402
from test_stage_panel_static import PANEL, TOKEN, browser  # noqa: E402,F401
from test_stage_scenes_pack import box, surf  # noqa: E402

STUDIO = [surf(1, "Wall", "wall", box(0, 0, 1280, 800), content="glow"), surf(2, "Cloth", "cloth", box(300, 60, 560, 700))]


def made_up():
    """A program picture where one sees which part of it is shown: a sun over bands of colour."""
    a = np.zeros((540, 960, 3), np.uint8)
    y, x = np.mgrid[0:540, 0:960]
    a[..., 0], a[..., 1], a[..., 2] = 40 + 160 * x / 960, 30 + 70 * (np.sin(y / 14 + np.sin(x / 90) * 3) > 0), 120 + 110 * y / 540
    cv2.circle(a, (480, 270), 150, (255, 214, 96), -1, cv2.LINE_AA)
    return cv2.imencode(".jpg", a[..., ::-1])[1].tobytes()


@pytest.fixture()
def show(tmp_path):
    from stage.engine import Engine
    from stage.library import Library
    from stage.server import StageServer
    (tmp_path / "lib").mkdir()
    lib = Library(tmp_path / "lib")
    e = Engine(tmp_path / "lib", tmp_path / "state")
    jpg, stop = made_up(), threading.Event()
    e.monitor_jpeg_at = lambda name: (jpg, 0.1)
    e.monitor_jpeg = lambda name: jpg

    def run():
        while not stop.is_set():
            e.frame(1 / 60)
            time.sleep(1 / 60)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    s = StageServer(e, lib, PANEL, port=0, token=TOKEN)
    s.start()
    for c in (dict(cmd="surf", op="replace", surfaces=STUDIO), dict(cmd="slot_from_generator", deck=0, layer=0, column=0, generator="rings"), dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now")):
        e.submit(c, source="panel")
    yield dict(engine=e, port=s.port)
    s.stop()
    stop.set()
    t.join(5)
    e.close()


@pytest.fixture()
def open_section(browser, show):  # noqa: F811
    pages = []

    def go(size=(1440, 900), touch=False):
        page = browser.new_context(viewport=dict(width=size[0], height=size[1]), has_touch=touch).new_page()
        page.bad = []
        page.on("pageerror", lambda x: page.bad.append(str(x)))
        page.add_init_script("try{localStorage.setItem('stage.quickstart.seen','1')}catch{}")
        page.goto(f"http://127.0.0.1:{show['port']}/?k={TOKEN}&phone=0#library")
        page.wait_for_selector(".tabs3 .btn", timeout=30000)
        page.wait_for_timeout(500)
        if page.locator(".wl-overlay").count():
            page.locator(".wl-overlay").get_by_text("Skip").click()
        page.get_by_role("tab", name="Room scenes").click()
        pages.append(page)
        return page
    yield go
    for p in pages:
        assert not p.bad, p.bad
        p.context.close()


def until(page, js, timeout=30000):
    """wait_for_function would need eval, which the real server's Content Security Policy forbids."""
    end = time.time() + timeout / 1000
    while not page.evaluate("() => !!(" + js + ")"):
        assert time.time() < end, js
        page.wait_for_timeout(60)


def save(page, name):
    page.get_by_role("button", name="Save what is on the wall").click()
    page.locator('[role=dialog] input, [role=alertdialog] input, dialog input').first.fill(name)
    page.get_by_role("button", name="Save", exact=True).last.click()
    page.wait_for_selector(f'.rs-card:has-text("{name}")', timeout=20000)


def test_the_whole_way_by_tapping(open_section, show):
    e, page = show["engine"], open_section()
    assert page.get_by_role("button", name="Back to before").is_disabled()
    save(page, "First evening")
    assert "private" in page.locator(".rs-card").inner_text()
    e.submit(dict(cmd="surf", op="replace", surfaces=testroom.surfaces((1280, 800))), source="panel")             # another room
    page.locator(".rs-pick").click()
    until(page, "document.querySelector('.rs-pic img') && document.querySelector('.rs-pic img').naturalWidth === 720", timeout=30000)
    assert "shows the main picture" in page.locator(".rs-look .rs-says").inner_text()
    before = [s["source"] for s in e.mapping.outputs[0].set.surfaces]
    page.locator(".rs-main .btn", has_text="Cloth").click()
    until(page, "[...document.querySelectorAll('.rs-main .btn')].some((b) => b.textContent.startsWith('Cloth') && b.classList.contains('on'))", timeout=30000)
    assert [s["source"] for s in e.mapping.outputs[0].set.surfaces] == before                                    # so far nothing has changed on the wall
    page.get_by_role("button", name="Put it on this room").click()
    until(page, "!document.querySelector('.rs-pane .libbar .btn:not(.primary)').disabled", timeout=30000)
    assert next(s for s in e.mapping.outputs[0].set.surfaces if s["name"] == "Cloth")["source"]["mode"] == "rect" and "on this wall" in page.locator(".rs-card").inner_text()
    page.get_by_role("button", name="Back to before").click()
    until(page, "document.querySelector('.rs-pane > .rs-says').textContent.startsWith('Back to before: the mapping with 14 shapes')", timeout=30000)
    assert [s["source"] for s in e.mapping.outputs[0].set.surfaces] == before


def test_rename_and_delete_ask_first(open_section, show):
    page = open_section()
    save(page, "One")
    page.get_by_role("button", name="Rename One").click()
    page.locator('[role=dialog] input, [role=alertdialog] input, dialog input').first.fill("Two")
    page.get_by_role("button", name="Rename", exact=True).last.click()
    page.wait_for_selector('.rs-card:has-text("Two")')
    page.get_by_role("button", name="Delete Two").click()
    assert show["engine"].scenes.packs
    page.get_by_role("button", name="Delete", exact=True).last.click()
    page.wait_for_selector(".rs-pane .empty-note")
    assert not show["engine"].scenes.packs


@pytest.mark.parametrize("size", [(1440, 900), (1024, 768), (390, 844)])
def test_everything_is_reached_on_every_screen(open_section, show, size, tmp_path):
    page = open_section(size, touch=size[0] < 1100)
    save(page, "First evening")
    show["engine"].submit(dict(cmd="surf", op="replace", surfaces=testroom.surfaces((1280, 800))), source="panel")
    page.locator(".rs-pick").click()
    until(page, "document.querySelector('.rs-pic img') && document.querySelector('.rs-pic img').naturalWidth === 720", timeout=30000)
    page.wait_for_timeout(700)
    at = page.evaluate("""async () => { const seen = []; for (let i = 0; i < 12; i++) { await new Promise((r) => requestAnimationFrame(r)); const b = document.querySelector('.rs-put').getBoundingClientRect(); seen.push([Math.round(b.x), Math.round(b.y), Math.round(b.width)].join()); } return [...new Set(seen)]; }""")
    assert len(at) == 1, at                                                               # nothing dances
    for name in ("Put it on this room", "Back to before", "Save what is on the wall", "Rename First evening"):
        b = page.get_by_role("button", name=name)
        b.evaluate("(e) => e.scrollIntoView({ block: 'center' })")                       # (Playwright's own wants two frames without a move, which it does not always get on a busy computer; what moves is measured above)
        r = b.bounding_box()
        assert r["x"] >= 0 and r["x"] + r["width"] <= size[0] + 1 and r["height"] >= 30, (name, r)
    assert page.evaluate("document.querySelector('.rs-pane').scrollWidth <= document.querySelector('.rs-pane').clientWidth + 1")
    page.locator(".rs-look").evaluate("(e) => e.scrollIntoView()")
    import os
    if os.environ.get("ROOM_SCENES_SHOTS"):
        page.screenshot(path=str(Path(os.environ["ROOM_SCENES_SHOTS"]) / f"rs_{size[0]}.png"))


def test_a_scene_is_given_away_only_after_two_answers_and_comes_back_as_a_file(open_section, show, tmp_path):
    page = open_section()
    save(page, "First evening")
    page.get_by_role("button", name="Give away First evening").click()
    page.wait_for_selector(".rs-files .rs-no")
    assert page.get_by_role("button", name="Make one file").is_disabled()
    page.locator(".rs-share input").click()
    page.get_by_role("button", name="Yes, it may").click()
    until(page, "!document.querySelector('.rs-files .rs-no')")
    page.get_by_role("button", name="Make one file").click()
    page.wait_for_selector("text=Save the file")
    with page.expect_download() as got:
        page.get_by_role("button", name="Save the file").click()
    f = tmp_path / "mine.roomscene"
    got.value.save_as(f)
    page.locator(".rs-pane input[type=file]").set_input_files(str(f))
    until(page, "document.querySelectorAll('.rs-card').length === 2")
    (tmp_path / "bad.roomscene").write_bytes(b"hello")
    page.locator(".rs-pane input[type=file]").set_input_files(str(tmp_path / "bad.roomscene"))
    until(page, "document.querySelector('.rs-pane > .rs-says').textContent.includes('no room scene')")


def test_pictures_and_files_are_not_for_agents(show):
    import urllib.error
    import urllib.request
    base = f"http://127.0.0.1:{show['port']}/api/scenes"
    for path, head in (("/picture.jpg", {}), ("/picture.jpg", {"X-Agent": "x", "X-Stage-Client": "panel"}), ("/file?id=one", {"X-Agent": "x"})):
        with pytest.raises(urllib.error.HTTPError) as x:
            urllib.request.urlopen(urllib.request.Request(base + path, headers={"X-Token": TOKEN, **head}))
        assert x.value.code == 403


def test_an_agent_puts_one_on_when_asked_and_gets_names_only(show):
    from stage import mcp_server as ms
    from stage.scenes.desk import AI_OPS
    from test_stage_mcp import call, err, text_of
    e = show["engine"]

    def hub(live):
        return ms.Hub([ms.Stage("main", f"http://127.0.0.1:{show['port']}", TOKEN, allow_live=live)], {})
    end = time.time() + 20
    while not e.transport.state()["playing"] and time.time() < end:
        time.sleep(0.05)
    say = lambda h, **k: call(h, "stage_room_scenes", dict(k, stage="main"))
    careful, live = hub(False), hub(True)
    assert "no room scenes yet" in text_of(say(careful, action="state"))
    for k in (dict(action="save", name="One"), dict(action="back")):
        assert err(say(careful, **k))                                                     # not without leave
    r = say(live, action="save", name="One")
    assert not err(r) and "One [one], on this wall, made for a cloth" in text_of(r) and "private" in text_of(r)
    e.submit(dict(cmd="surf", op="replace", surfaces=testroom.surfaces((1280, 800))), source="panel")
    time.sleep(0.5)
    before = [s["source"] for s in e.mapping.outputs[0].set.surfaces]
    r = say(careful, action="look", scene="One", main=3)
    assert not err(r) and "3 Cloth (8 %, chosen)" in text_of(r), text_of(r)
    assert [s["source"] for s in e.mapping.outputs[0].set.surfaces] == before and err(say(careful, action="put", scene="One"))
    r = say(live, action="put", scene="one", main=3)
    assert not err(r) and "back to before: 1 time" in text_of(r) and [s["source"] for s in e.mapping.outputs[0].set.surfaces] != before
    assert "Back to before: the mapping with 14 shapes" in text_of(say(live, action="back"))
    assert err(say(live, action="put", scene="nobody")) and err(say(live, action="save"))
    assert not {"share", "mark", "export", "files", "remove", "rename"} & set(AI_OPS)
    n = len(e.scenes.packs)
    for c in (dict(op="share", id="one", private=False), dict(op="remove", id="one"), dict(op="export", id="one")):
        assert err(call(live, "stage_command", dict(stage="main", commands=[dict(c, cmd="scene_pack")], target="live")))
    assert len(e.scenes.packs) == n and e.scenes.packs["one"]["private"] is True


def test_the_figures_tab_leads_here(open_section, show):
    page = open_section()
    page.locator("#tab-figures").click()
    page.locator("[data-act=room-scenes]").click()
    until(page, "document.body.dataset.tab === 'library' && !document.querySelector('.rs-pane').hidden")
