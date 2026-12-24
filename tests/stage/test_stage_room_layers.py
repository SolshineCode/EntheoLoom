"""stage.mapping.room_layers: what of the grid is drawn over the mapped picture, in which order, and where the order cannot be kept."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.mapping import room_layers as L  # noqa: E402
from test_stage_panel_static import browser, fresh, open_panel, post  # noqa: E402,F401


def draw(clip="clip-1", opacity=1.0, uid=None, **more):
    return dict(dict(clip_id=clip, uid=clip if uid is None else uid, opacity=opacity, reveal=None, gen={}), **more)


def layer(i, *draws, blend="alpha", opacity=1.0, fx=False):
    return dict(layer=i, uid=100 + i, fx_layer=fx, blend=blend, opacity=opacity, effects=[], draws=list(draws))


def figures(show="show", mapped=True, **more):
    return draw("gen:room_scene", figures=dict(show=show, mapped=mapped), **more)


def test_a_grid_of_films_has_nothing_over_the_mapped_picture():
    got = L.items([layer(0, draw()), layer(1, draw("gen:plasma"), blend="add")])
    assert got.items == () and got.left_out == ()


def test_the_owners_picture_film_neon_bricks_hands():
    """Film through the joints, neon behind the brick wall, hands over all: the order from below is the grid's."""
    got = L.items([layer(0, draw()), layer(1, draw("gen:room_neon")), layer(2, draw("gen:room_blocks")), layer(3, draw("gen:room_hands"))])
    assert [i.kind for i in got.items] == ["neon", "blocks", "hands"] and [i.layer for i in got.items] == [1, 2, 3]
    assert got.left_out == (), "all three find room"


def test_looks_and_figures_share_one_order():
    got = L.items([layer(0, draw("gen:room_neon")), layer(1, figures()), layer(2, draw("gen:room_hands"))])
    assert [i.kind for i in got.items] == ["neon", "figures", "hands"]
    assert got.items[1].source["show"] == "show"
    assert L.items([layer(0, figures(mapped=False))]).items == (), "without a mapping they are in the film's picture"


def test_how_much_is_every_guard_once_and_master_is_not_among_them():
    d = draw("gen:room_neon", opacity=0.5, reveal=dict(kind="fade", progress=0.5))
    assert L.items([layer(0, d, opacity=0.8)]).items[0].much == pytest.approx(0.2)
    assert L.items([layer(0, figures(gen=dict(light=0.5)), opacity=0.8)]).items[0].much == pytest.approx(0.4)
    for gone in (layer(0, draw("gen:room_neon"), opacity=0.0), layer(0, draw("gen:room_neon", opacity=0.0)), layer(0, draw("gen:room_neon", reveal=dict(progress=0.0)))):
        assert L.items([gone]).items == ()


def test_both_sides_of_a_transition_are_there():
    out, in_ = draw("gen:room_neon", uid=1, reveal=dict(progress=0.3)), draw("gen:room_blocks", uid=2, reveal=dict(progress=0.7))
    got = L.items([layer(0, out, in_)]).items
    assert [(i.kind, i.uid, round(i.much, 2)) for i in got] == [("neon", 1, 0.3), ("blocks", 2, 0.7)]


def test_blends_that_a_wall_cannot_do_cover_instead():
    kinds = [L.items([layer(0, draw("gen:room_neon"), blend=b)]).items[0].blend for b in ("alpha", "add", "screen", "multiply", "difference", "luma_key")]
    assert kinds == ["alpha", "add", "screen", "multiply", "alpha", "alpha"]


def test_too_many_looks_the_upper_ones_stay_and_it_is_said():
    got = L.items([layer(k, draw("gen:room_neon", uid=k)) for k in range(L.MOST + 2)] + [layer(9, figures())])
    looks = [i.uid for i in got.items if i.kind != "figures"]
    assert looks == list(range(2, L.MOST + 2)) and got.left_out == (0, 1) and got.items[-1].kind == "figures"


def test_in_lean_mode_looks_are_gone_and_figures_stay():
    assert [i.kind for i in L.items([layer(0, draw("gen:room_neon")), layer(1, figures())], lean=True).items] == ["figures"]


@pytest.mark.parametrize("bad", [None, 5, [None], [dict()], [dict(draws=[None, {}])], [layer(0, dict(clip_id="gen:room_neon"))], [layer(0, draw("gen:room_neon", opacity=float("nan")))]])
def test_a_broken_plan_draws_nothing_and_does_not_throw(bad):
    assert L.items(bad).items == ()
    assert L.below(bad) == {}


def test_a_film_above_a_look_is_named_because_it_lies_below():
    grid = [layer(0, draw()), layer(1, draw("gen:room_blocks")), layer(2, draw("clip-2")), layer(3, draw("clip-3"), blend="add"), layer(4, draw(), fx=True)]
    assert L.below(grid) == {2: 1, 3: 1, 4: 1}, "which layer, and the lowest look it cannot get over; an effect layer does not reach the look either"
    assert L.below(grid[:2]) == {}
    assert L.below([layer(0, figures()), layer(1, draw())]) == {1: 0}, "with figures it is the same"


def test_only_light_upon_light_has_no_order():
    film, look = lambda b: layer(1, draw(), blend=b), lambda b: layer(0, draw("gen:room_neon"), blend=b)
    assert L.below([look("add"), film("add")]) == {}
    for a, b in (("alpha", "add"), ("multiply", "add"), ("add", "alpha"), ("add", "screen"), ("screen", "add"), ("alpha", "screen")):
        assert L.below([look(a), film(b)]) == {1: 0}, (a, b)
    assert L.below([look("add"), layer(1, draw(), blend="add"), layer(2, draw("gen:room_blocks")), layer(3, draw(), blend="add")]) == {3: 2}


def test_what_is_not_seen_troubles_nobody():
    assert L.below([layer(0, draw("gen:room_neon"), opacity=0.0), layer(1, draw())]) == {}
    assert L.below([layer(0, draw("gen:room_neon")), layer(1, draw(), opacity=0.0)]) == {}


def test_one_look_answers_a_touch():
    items = L.items([layer(0, draw("gen:room_neon", uid=1)), layer(1, draw("gen:room_blocks", uid=2)), layer(2, draw("gen:room_hands", uid=3)), layer(3, figures())]).items
    assert L.answers(items, None) == 2, "the uppermost that has a light of its own to answer with"
    assert L.answers(items[:1], "blocks") == 1 and L.answers((), "neon") == L.UNDERNEATH
    assert L.answers(items[2:], "lines") is None and L.answers((), None) is None, "then the figures keep their own marks"


def test_the_panel_says_it_in_one_plain_sentence(tmp_path):
    import json
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not here")
    (tmp_path / "package.json").write_text('{"type": "module"}')
    shutil.copy(ROOT / "stage" / "panel" / "below.js", tmp_path / "below.js")
    (tmp_path / "t.js").write_text("import { belowWords } from './below.js'; console.log(JSON.stringify([belowWords({ below: [[2, 1, 'blocks'], [3, 0, 'figures']] }), belowWords({}), belowWords(undefined)]));")
    got = json.loads(subprocess.run([node, "t.js"], cwd=tmp_path, capture_output=True, text=True, check=True).stdout)
    assert got == [{"2": "Lies under the room look in layer 2: films go onto the walls first.", "3": "Lies under the figures in layer 1: films go onto the walls first."}, {}, {}]


def test_browser_the_cell_and_its_strip_say_that_a_film_lies_under_a_look(browser, fresh):  # noqa: F811
    import os
    d = fresh()
    page, bad = open_panel(browser, d["url"])
    mark = '.cell[data-l="1"][data-c="0"].playing'
    post(d["port"], "/api/cmd", [dict(cmd="launch_cell", deck=0, layer=1, column=0, unit="now")])
    page.wait_for_selector(mark, timeout=8000)
    assert page.locator(".lies-below").count() == 0
    d["mock"].mapping.room.below = ((1, 0, "blocks"),)
    page.wait_for_selector(mark + ".lies-below", timeout=8000)
    said = "Lies under the room look in layer 1: films go onto the walls first."
    assert page.locator(mark).get_attribute("data-warn") == said
    assert page.locator('.strip[data-l="1"] .snow').inner_text().startswith(said)
    assert page.locator('.strip[data-l="1"] .snow').get_attribute("title") == said
    if os.environ.get("ROOM_SHOTS"):
        page.locator("#grid").screenshot(path=str(Path(os.environ["ROOM_SHOTS"]) / "lies_below.png"))
    d["mock"].mapping.room.below = ()
    page.wait_for_function("!document.querySelector('.lies-below')", timeout=8000)
    assert page.locator(mark).get_attribute("data-warn") is None and not bad, bad
    page.close()


def test_in_lean_mode_nothing_lies_under_a_look_that_is_not_drawn():
    layers = [layer(0, draw("gen:room_neon", uid=1)), layer(1, draw())]
    assert L.below(layers) == {1: 0} and L.below(layers, {x.layer for x in L.items(layers, lean=True).items}) == {}


def test_a_clip_without_a_number_goes_by_its_place():
    a = L.items([layer(0, dict(draw("gen:room_neon"), uid=None)), layer(1, dict(draw("gen:room_neon"), uid=None))]).items
    assert a[0].uid != a[1].uid and None not in (a[0].uid, a[1].uid)
