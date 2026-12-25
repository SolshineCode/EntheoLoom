"""The room look's controls in the panel, in a real browser against the panel's dev server."""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from stage.mapping import room as R  # noqa: E402
from stage import midi  # noqa: E402
from test_stage_panel_static import SEEN, browser, fresh, map_surfaces, open_panel, tw  # noqa: E402,F401
from test_stage_automap_panel import page_of  # noqa: E402

PANEL = ROOT / "stage" / "panel"


def test_the_panel_knows_every_control_with_its_range_and_words():
    words, state = (PANEL / "room_words.js").read_text("utf-8"), (PANEL / "state.js").read_text("utf-8")
    for name, lo, hi, default, label, meaning in R.CONTROLS:
        assert f"['{name}', {lo:g}, {hi:g}, {default:g}]" in state, name
        assert re.search(rf"{name}: \['{re.escape(label)}'", words), name
        assert midi.target_label(f"comp/{name}") == (label if name == "room_on" else f"Room look: {label.lower()}")
    assert set(re.findall(r"^  (\w+): \[", words, re.M)) == set(R.NAMES)
    assert set(re.findall(r"(\w+): '", words.split("LOOK_WORDS = {")[1].split("}")[0])) == set(R.LOOKS)


def test_browser_a_room_look_that_the_map_does_not_show_says_so_and_one_button_dresses_everything(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    for _ in range(3):
        mock.submit(dict(cmd="surf", op="add"))
    looks = lambda: [s.get("look", "auto") for s in map_surfaces(mock)]
    assert tw(lambda: len(map_surfaces(mock)) == 3)
    row = page.locator('[data-ui="mapping.room_dress"]')
    for s in map_surfaces(mock)[1:]:
        mock.submit(dict(cmd="surf", op="set", id=s["id"], look="film"))
    assert tw(lambda: looks() == ["auto", "film", "film"])
    page.wait_for_timeout(700)
    assert row.is_hidden(), "nothing to say while the room look is off"
    page.get_by_role("button", name="Flowing lines on the mapping").click()
    page.get_by_role("button", name="Room shows neon in depth").click()
    row.wait_for(state="visible")
    assert "2 surfaces of 3 have a look of their own" in row.inner_text() and "film" in row.inner_text()
    assert looks() == ["auto", "film", "film"], "nothing is changed unasked"
    row.get_by_role("button", name="Let the room look dress everything").click()
    assert tw(lambda: looks() == ["auto"] * 3)
    row.get_by_role("button", name="Back to their own looks").click()
    assert tw(lambda: looks() == ["auto", "film", "film"])
    assert tw(lambda: "2 surfaces of 3" in row.inner_text())
    for s in map_surfaces(mock)[1:]:
        mock.submit(dict(cmd="surf", op="set", id=s["id"], look="auto"))
    row.wait_for(state="hidden")
    assert not bad, bad


def test_browser_the_panel_says_what_neon_in_depth_is_doing(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    says = page.locator('[data-ui="mapping.room_depth_says"]')
    page.wait_for_timeout(500)
    assert says.is_hidden()
    mock.mapping.room.depth_says = "working"
    says.wait_for(state="visible")
    assert "being worked out" in says.inner_text()
    mock.mapping.room.depth_says = "there is no scan of the room yet"
    assert tw(lambda: "cannot be shown: there is no scan of the room yet." in says.inner_text())
    mock.mapping.room.depth_says = ""
    says.wait_for(state="hidden")
    assert not bad, bad


def test_browser_the_panel_says_that_the_room_is_being_worked_out(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    says = page.locator('[data-ui="mapping.room_space_says"]')
    page.wait_for_timeout(500)
    assert says.is_hidden()
    mock.mapping.room.space_says = "working"
    says.wait_for(state="visible")
    assert "being worked out" in says.inner_text()
    mock.mapping.room.space_says = "nothing in the map is a cloth"
    assert tw(lambda: "cannot be shown: nothing in the map is a cloth." in says.inner_text())
    mock.mapping.room.space_says = ""
    says.wait_for(state="hidden")
    assert not bad, bad


def test_browser_ready_looks_are_one_press_and_say_which_is_on_and_which_is_cued(browser, fresh):  # noqa: F811
    from stage.mapping import wall_looks as W
    mock, page, bad = page_of(browser, fresh)
    row = page.locator('[data-ui="mapping.wall_looks"]')
    assert [b.inner_text() for b in row.locator("button").all()] == [W.LOOKS[n].label for n in W.NAMES]
    base = lambda: {k: mock.comp.bank.base(k) for k in R.NAMES}
    for n in ("mandala_hands", "eye"):
        row.get_by_role("button", name="Wall look " + W.LOOKS[n].label.lower(), exact=True).click()
        assert tw(lambda: W.which(base().__getitem__) == n), n
        assert mock.log[-1] == dict(cmd="wall_look", name=n)
        mock.mapping.room.ready = n
        assert tw(lambda: row.locator("button.on").all_inner_texts() == [W.LOOKS[n].label])
        assert row.locator("button.on").get_attribute("data-midi") == "wall_look:" + n
    mock.transport.cue_look("sanctuary")
    assert tw(lambda: "Cued: Sanctuary" in row.inner_text())
    assert not bad, bad


def test_browser_neon_in_depth_says_which_controls_do_nothing_there(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    notes = page.locator('[data-ui="mapping.room_only_neon"]')
    hidden = lambda: [n.get_attribute("hidden") is not None for n in notes.all()]
    assert notes.count() == 2 and hidden() == [True, True]
    for kind, want in ((7, [False, False]), (6, [True, True])):
        mock.submit(dict(cmd="set", path="comp/room_on", value=1))
        mock.submit(dict(cmd="set", path="comp/room_kind", value=kind))
        assert tw(lambda: hidden() == want), kind
    assert "Pattern" in notes.nth(0).text_content() and "hands" in notes.nth(1).text_content()
    page.get_by_role("button", name="Room shows neon in depth").click()
    slider = page.get_by_label("Room look: pattern", exact=True)
    assert slider.is_enabled(), "nothing is taken away"
    assert not bad, bad


def slide(page, label, value):
    page.get_by_label(label, exact=True).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); }", str(value))


def test_browser_one_switch_the_sliders_and_the_choice_of_a_surface(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    page.get_by_role("button", name="+ Quad").click()
    assert tw(lambda: len(map_surfaces(mock)) == 1)
    base = lambda n: mock.comp.bank.base(n)
    card = page.get_by_role("region", name="Room look", exact=True)
    sw = card.get_by_role("button", name="Flowing lines on the mapping")
    assert sw.get_attribute("aria-pressed") == "false" and base("room_on") == 0
    sw.click()
    assert tw(lambda: base("room_on") == 1) and tw(lambda: sw.get_attribute("aria-pressed") == "true")
    slide(page, "Room look: spacing", 120)
    card.locator("summary").first.click()
    slide(page, "Room look: waviness", 0.9)
    assert tw(lambda: abs(base("room_size") - 120) < 1 and abs(base("room_wave") - 0.9) < 0.02)
    card.get_by_role("button", name="Room shows eyes").click()
    card.locator("summary").nth(1).click()
    slide(page, "Room look: how many eyes", 4)
    assert tw(lambda: base("room_kind") == 1 and abs(base("room_count") - 4) < 0.1)
    card.get_by_role("button", name="Leaves and objects get looks too").click()
    assert tw(lambda: base("room_things") == 1)
    page.get_by_label("Look of this surface").select_option("veins")
    assert tw(lambda: map_surfaces(mock)[0].get("look") == "veins") and tw(lambda: "veins" in page.locator(".msurf.on .msurf-tags").inner_text())
    page.get_by_label("Look of this surface").select_option("eyes")
    assert tw(lambda: map_surfaces(mock)[0].get("look") == "eyes")
    page.get_by_label("Look of this surface").select_option("both")
    assert tw(lambda: map_surfaces(mock)[0].get("look") == "both")
    assert tw(lambda: "film + lines" in page.locator(".msurf.on .msurf-tags").inner_text())
    folder = os.environ.get("ROOM_SHOTS")
    if folder:
        card.scroll_into_view_if_needed()
        page.screenshot(path=str(Path(folder) / "room_look_panel.png"))
        card.screenshot(path=str(Path(folder) / "room_look_card.png"))
    sw.click()
    assert tw(lambda: base("room_on") == 0)
    assert not bad, bad
    page.close()


def test_browser_a_phone_photographs_the_pattern(browser, fresh, tmp_path):  # noqa: F811
    """The phone page: the card is there only while the pattern is on the wall, and a photo taken with it is read."""
    pytest.importorskip("cv2")
    from PIL import Image
    from stage.rig import markers as MK
    d = fresh()
    mock = d["mock"]
    ctx = browser.new_context(viewport=dict(width=412, height=915), device_scale_factor=2, is_mobile=True, has_touch=True)
    page = ctx.new_page()
    page.add_init_script(SEEN)                                    # the welcome sheet of a first visit was closed
    bad = []
    page.on("pageerror", lambda e: bad.append(str(e)))
    page.goto(d["url"] + ("&" if "?" in d["url"] else "?") + "phone=1")
    card = page.get_by_role("region", name="Photo of the wall", exact=True)
    page.get_by_role("region", name="Master", exact=True).wait_for()
    assert card.is_hidden()
    mock.automap.command(dict(cmd="automap", op="still", on=True))
    card.wait_for(state="visible", timeout=8000)
    size = tuple(mock.mapping.output().size)
    Image.fromarray(np.repeat(MK.pattern(size)[..., None], 3, 2)).save(tmp_path / "wall.jpg", quality=92)
    if os.environ.get("ROOM_SHOTS"):
        page.screenshot(path=str(Path(os.environ["ROOM_SHOTS"]) / "phone_photo_card.png"))
    with page.expect_file_chooser() as fc:
        card.get_by_role("button", name="Photograph the wall").tap()
    fc.value.set_files(str(tmp_path / "wall.jpg"))
    assert tw(lambda: "Sent." in card.inner_text())
    assert tw(lambda: len(mock.automap.photos) == 1, 60) and mock.automap.photos[0]["markers"] > 100, mock.automap.photo_words
    assert not bad, bad
    ctx.close()


def test_browser_what_a_surface_is_and_what_lies_round_it(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    page.get_by_role("button", name="+ Quad").click()
    assert tw(lambda: len(map_surfaces(mock)) == 1)
    s = lambda: map_surfaces(mock)[0]
    page.get_by_label("Role in the room").select_option("object")
    assert tw(lambda: s().get("role") == "object")
    width = page.get_by_label("Width around it", exact=True)
    assert width.is_hidden()
    page.get_by_label("Around this surface").select_option("border")
    assert tw(lambda: s().get("surround") == "border") and tw(lambda: width.is_visible() and page.get_by_label("Border brightness").is_visible())
    slide(page, "Width around it", 40)
    slide(page, "Inset", 2.5)
    assert tw(lambda: s().get("surround_width") == 40 and s().get("inset") == 2.5)
    page.get_by_label("Around this surface").select_option("isolated")
    assert tw(lambda: page.get_by_label("Border brightness").is_hidden()) and "isolated" in page.locator(".msurf.on .msurf-tags").inner_text()
    assert not bad, bad
    page.close()


def test_browser_ready_looks_the_rise_and_the_brick_wall_as_a_transition(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    base = lambda n: mock.comp.bank.base(n)
    card = page.get_by_role("region", name="Room look", exact=True)
    card.get_by_text("BLOCKS", exact=True).click()
    page.get_by_role("button", name="Wall look pixel art", exact=True).click()
    assert tw(lambda: base("room_colours") == 1 and base("room_kind") == 2 and base("room_block") == 0.018 and base("room_music") == 0.3)
    page.get_by_role("button", name="Wall look one stone", exact=True).click()
    assert tw(lambda: base("room_colours") == 0 and base("room_stand") == 0.85)
    n = len(mock.log)
    page.get_by_role("button", name="Rise now", exact=True).click()
    page.get_by_role("button", name="Stand out", exact=True).click()
    assert tw(lambda: [c.get("rise") for c in mock.log[n:] if c["cmd"] == "surf"] == ["go", "stop"])
    page.evaluate("document.querySelector('[data-ui=\"layerpanel.transition\"]').scrollIntoView()") if page.locator('[data-ui="layerpanel.transition"]').count() else None
    assert not bad, bad
    page.close()


def test_browser_the_drop_is_one_button_that_counts_and_takes_it_back(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    drop = page.locator('[data-ui="mapping.drop"] .btn')
    assert drop.inner_text() == "Drop" and drop.get_attribute("aria-pressed") == "false" and "two beats" in drop.get_attribute("title")
    n = len(mock.log)
    drop.click()
    assert tw(lambda: drop.inner_text() == "DROP in 4 beats" and drop.get_attribute("aria-pressed") == "true")
    if os.environ.get("STAGE_SEEN"):
        page.locator('section[aria-label="Room look"]').screenshot(path=os.path.join(os.environ["STAGE_SEEN"], "drop_button.png"))
    drop.click()
    assert tw(lambda: drop.inner_text() == "Drop" and drop.get_attribute("aria-pressed") == "false")
    assert [c["cmd"] for c in mock.log[n:] if c["cmd"] == "drop"] == ["drop", "drop"]
    assert tw(lambda: drop.get_attribute("data-midi") == "drop"), "it can be learned to a pad like GO"
    assert not bad, bad
    page.close()


def test_browser_another_look_behind_the_wall_and_one_that_a_column_brings(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    n = len(mock.log)
    page.get_by_label("Look behind the wall", exact=True).select_option("1")
    page.get_by_role("button", name="Change behind the wall", exact=True).click()
    assert tw(lambda: [c["look"] for c in mock.log[n:] if c["cmd"] == "room_go"] == [dict(room_on=1, room_kind=1)])
    assert tw(lambda: mock.comp.bank.base("room_kind") == 1)
    page.locator('.viewsw [data-view="grid"]').click()
    head = page.locator('#grid .colhead[data-c="1"]')
    choose = lambda name: (head.click(button="right"), page.get_by_role("button", name=name, exact=True).click())
    room = lambda: (mock.comp.decks[0].cols.get(1) or {}).get("room")
    page.wait_for_timeout(400)
    choose("Bring the look of now")
    assert tw(lambda: room() and room()["room_kind"] == 1 and room()["room_on"] == 1 and "room_vx" not in room())
    page.wait_for_timeout(400)
    choose("Take it off")
    assert tw(lambda: room() == dict(room_on=0.0))
    page.wait_for_timeout(400)
    choose("Leave it as it is")
    assert tw(lambda: room() is None)
    assert not bad, bad
    page.close()


def test_browser_a_layer_chooses_the_brick_wall(browser, fresh):  # noqa: F811
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    mock.submit(dict(cmd="select", layer=0, cell=None))
    fold = page.locator('[data-ui="layerpanel.transition"]')
    fold.click()
    box = page.locator('details[data-fold="transition"]')
    box.locator("select").first.select_option("blocks")
    tr = lambda: mock.comp.layers[0].transition
    assert tw(lambda: tr()["kind"] == "blocks" and tr()["beats"] == 8 and tr()["back"] is False)
    wall = page.locator('[data-ui="layerpanel.brick_wall"]')
    wall.get_by_role("button", name="Backwards", exact=True).click()
    assert tw(lambda: tr()["back"] is True)
    wall.get_by_role("button", name="In seconds", exact=True).click()
    assert tw(lambda: tr()["unit"] == "seconds")
    page.wait_for_function("!document.querySelector('[data-ui=\"layerpanel.brick_wall\"] input').closest('[hidden]')")
    box.locator("select").first.select_option("fade")
    page.wait_for_function("document.querySelector('[data-ui=\"layerpanel.brick_wall\"]').hidden")
    page.close()


def test_browser_hands_that_play_the_switch_one_action_and_the_things(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    for _ in range(2):
        page.get_by_role("button", name="+ Quad").click()
    assert tw(lambda: len(map_surfaces(mock)) == 2)
    a, b = (s["id"] for s in map_surfaces(mock))
    card = page.get_by_role("region", name="Room look", exact=True)
    card.get_by_text("HANDS PLAY (TRIAL)", exact=True).click()
    sw = card.get_by_role("button", name="Hands play with the room", exact=True)
    sent = lambda: [{k: v for k, v in c.items() if k in ("on", "things", "do", "at", "when")} for c in mock.log if c["cmd"] == "hands_play"]
    sw.click()
    assert tw(lambda: mock.comp.bank.base("room_play") == 1) and tw(lambda: sw.get_attribute("aria-pressed") == "true")
    card.get_by_label("Where the hands do it", exact=True).select_option(str(b))
    card.get_by_role("button", name="Hands now: knock", exact=True).click()
    assert tw(lambda: sent()[-1] == dict(do="knock", at=b, when="bar"))
    name = map_surfaces(mock)[1]["name"]
    pick = card.get_by_role("button", name=f"Hands play with {name}", exact=True)
    pick.click()
    assert tw(lambda: sent()[-1] == dict(things=[b])) and tw(lambda: pick.get_attribute("aria-pressed") == "true")
    pick.click()
    assert tw(lambda: sent()[-1] == dict(things=[])) and tw(lambda: pick.get_attribute("aria-pressed") == "false")
    slide(page, "Room look: how lively", 0.9)
    assert tw(lambda: abs(mock.comp.bank.base("room_play_life") - 0.9) < 0.02)
    if os.environ.get("ROOM_SHOTS"):
        card.screenshot(path=str(Path(os.environ["ROOM_SHOTS"]) / "hands_play_card.png"))
    assert a and not bad, bad
    page.close()


def test_browser_the_look_that_is_set_can_be_harvested_as_a_loop(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    card = page.get_by_role("region", name="Room look", exact=True)
    card.get_by_label("Tempo of the loop").fill("174")
    card.get_by_label("Length of the loop").select_option("32")
    card.get_by_role("button", name="Harvest this look as a loop").click()
    assert tw(lambda: mock.bake["scene"] == "look" and mock.bake["active"]) and tw(lambda: "Harvesting" in card.inner_text()) and not bad, bad
