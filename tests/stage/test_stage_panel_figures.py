"""The Figures tab (stage/panel/figures.js) in a real browser, against the panel's stand-in server, which runs the real desk (stage/play/desk.py)."""
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
pytest.importorskip("cv2")
from stage.play import acts, figures, scene as Sc  # noqa: E402
from test_stage_panel_static import PANEL, TOKEN, browser  # noqa: E402,F401


@pytest.fixture()
def server():
    from stage.panel import dev_server
    httpd, mock, stop = dev_server.serve(0, TOKEN, silent=False, monitors=False, quiet=True)
    yield dict(port=httpd.server_address[1], mock=mock)
    stop()


@pytest.fixture()
def open_tab(browser, server):  # noqa: F811
    pages = []

    def go(size=(1440, 900), touch=False):
        ctx = browser.new_context(viewport=dict(width=size[0], height=size[1]), has_touch=touch)
        page = ctx.new_page()
        page.bad = []
        page.on("pageerror", lambda e: page.bad.append(str(e)))
        page.add_init_script("try{localStorage.setItem('stage.quickstart.seen','1')}catch{}")
        page.goto(f"http://127.0.0.1:{server['port']}/?k={TOKEN}&phone=0#figures")
        page.wait_for_selector(".rt", state="attached", timeout=30000)
        pages.append(page)
        return page
    yield go
    for p in pages:
        assert not p.bad, p.bad
        p.context.close()


def tap(page, name):
    """A tap on a thing in the picture, at a place where it is on top."""
    at = page.evaluate("""(name) => { const g = [...document.querySelectorAll('.rt')].find((x) => x.querySelector('text').textContent === name);
      const b = g.querySelector('path').getBoundingClientRect();
      for (let i = 1; i < 40; i++) for (let k = 1; k < 40; k++) { const x = b.left + b.width * i / 40, y = b.top + b.height * k / 40, e = document.elementFromPoint(x, y); if (e && e.closest('.rt') === g) return [x, y]; }
      return null; }""", name)
    assert at, name
    page.mouse.click(*at)


def scene(server):
    return server["mock"].figures.scene


def until(page, server, what):
    for _ in range(100):
        if what(scene(server)):
            return
        page.wait_for_timeout(50)
    raise AssertionError(scene(server))


def test_five_taps_from_nothing_to_the_wall(open_tab, server):
    page = open_tab()
    page.click("text=Empty scene")
    until(page, server, lambda s: not s["figures"])
    page.click(".gal .figcard[data-kind=wisp]")                                   # 1 the figure
    page.wait_for_selector(".gal .figcard.used")
    tap(page, "Leaf 2")                                                          # 2 the thing
    page.click(".actb[data-act=peek]")                                           # 3 what it does
    until(page, server, lambda s: len(s["rules"]) == 1)
    page.click(".actmenu .when .word:has-text('When the bass drops')")           # 4 when
    until(page, server, lambda s: s["rules"][0]["when"] == dict(on="drop"))
    page.click(".go2")                                                           # 5 the wall
    page.wait_for_selector(".go2.live")
    page.wait_for_function("document.querySelector('.rule .say').textContent.startsWith('When the bass drops the wisp peeks out from behind Leaf 2')")
    r = scene(server)["rules"][0]
    assert r["to"] == dict(kind="leaf", pick="any", name="Leaf 2")
    d, l, c = server["mock"].figures._slot()[0]
    assert server["mock"].comp.slot(d, l, c).figures == scene(server) and server["mock"].comp.layers[l].name == "Figures"


def test_every_word_of_a_sentence_can_be_changed_and_undone(open_tab, server):
    page = open_tab()
    was = scene(server)
    row = ".rule[data-rule=r1] "
    for field, choice, check in (("when", "On each kick", lambda r: r["when"]["on"] == "kick"), ("act", "Fly round", lambda r: r["act"] == "circle"), ("act", "Peek out from behind", lambda r: r["act"] == "peek"),
                                 ("beats", "4 bars", lambda r: r["beats"] == 16), ("answer", "Sparks", lambda r: r["answer"] == "sparks"), ("to", "Any pot", lambda r: r["to"] == dict(kind="pot", pick="any"))):
        page.click(row + f"[data-field={field}]")
        page.locator(row + ".picker .word", has_text=re.compile(f"^{choice}$")).click()
        until(page, server, lambda s: check(s["rules"][0]))
    page.click(row + "[data-field=to]")
    tap(page, "Table")                                                           # or by tapping the thing itself
    until(page, server, lambda s: s["rules"][0]["to"].get("name") == "Table")
    for _ in range(7):
        page.click(".picbar >> text=Undo")
        page.wait_for_timeout(120)
    until(page, server, lambda s: s == was)
    page.keyboard.press("Control+y")
    until(page, server, lambda s: s != was)


def test_rules_are_switched_off_copied_removed_and_a_figure_goes_with_its_rules(open_tab, server):
    page = open_tab()
    many = len(scene(server)["rules"])
    more = ".rule[data-rule=r1] [aria-label='More for this rule']"
    page.click(more)
    page.click(".popover >> text=Switch off")
    until(page, server, lambda s: s["rules"][0].get("off"))
    page.click(more)
    page.click(".popover >> text=Copy")
    until(page, server, lambda s: len(s["rules"]) == many + 1)
    page.click(more)
    page.click(".popover >> text=Remove")
    until(page, server, lambda s: len(s["rules"]) == many)
    page.click(".moreb")
    page.locator(".morebox input[aria-label=Size]").fill("2")
    until(page, server, lambda s: s["figures"][0]["size"] == 2)
    page.click(".morebox .danger")
    until(page, server, lambda s: not s["figures"] and not s["rules"])
    page.wait_for_function("document.querySelector('.figrules').textContent.includes('Choose a figure')")


def test_an_ai_s_suggestion_reads_as_the_same_sentences(open_tab, server):
    page = open_tab()
    d = server["mock"].figures
    new = Sc.clean(dict(name="From the AI", figures=[dict(kind="wisp")], rules=[dict(when=dict(on="drop"), act="hide", to=dict(kind="plant", pick="largest"))]))
    with server["mock"].lock:
        d.command(dict(op="set", scene=new, why="it suits the drop"), ("mcp", None))
    page.wait_for_selector(".idea")
    assert "When the bass drops the wisp hides behind the biggest plant" in page.inner_text(".idea") and scene(server)["name"] != "From the AI"
    page.click(".idea >> text=Take it")
    until(page, server, lambda s: s["name"] == "From the AI")
    page.wait_for_selector(".idea", state="detached")


@pytest.mark.parametrize("size", [(1440, 900), (1920, 1080), (1280, 720), (1024, 768), (768, 1024), (390, 844)])
def test_it_fits_and_the_picture_is_large(open_tab, size):
    page = open_tab(size)
    tap(page, "Leaf 2")
    page.wait_for_selector(".actb")
    m = page.evaluate("""() => { const r = (s) => document.querySelector(s).getBoundingClientRect(); const p = r('.roompic'), w = r('.picwrap');
      return { wide: document.documentElement.scrollWidth, pic: [p.width, p.height], wrap: [w.width, w.height], small: [...document.querySelectorAll('#page-figures button')].filter((b) => { const q = b.getBoundingClientRect(); return q.width && (q.width < 30 || q.height < 30); }).map((b) => b.textContent) }; }""")
    assert m["wide"] <= size[0] + 1, m
    assert m["small"] == []
    assert m["pic"][0] > 0.54 * min(size[0], 1600), m
    assert size[0] <= 1100 or abs(m["pic"][0] - m["wrap"][0]) < 3 or abs(m["pic"][1] - m["wrap"][1]) < 3, m      # it touches its frame on two sides


def test_moving_previews_exist_for_every_choice():
    have = {p.stem for p in (PANEL / "figures").glob("*.webp")}
    need = {"figure_" + k for k in figures.ALL} | {"act_" + k for k, a in acts.ALL.items() if a.target} | {"ready_" + k for k in Sc.READY}
    assert need <= have, need - have
    assert sum(p.stat().st_size for p in (PANEL / "figures").glob("*.webp")) < 900_000


# ---------------------------------------------------------------- what an independent review found
def test_two_quick_changes_both_stay_though_the_program_answers_late(open_tab, server):
    page = open_tab()
    page.route("**/api/figures*", lambda r: (page.wait_for_timeout(0), r.continue_())[1])
    page.evaluate("""() => { const f = window.fetch; window.fetch = async (u, o) => { const r = await f(u, o); if (String(u).includes('/api/figures')) await new Promise((k) => setTimeout(k, 350)); return r; }; }""")
    row = ".rule[data-rule=r1] "
    page.click(row + "[data-field=beats]")
    page.locator(row + ".picker .word", has_text=re.compile("^4 bars$")).click()
    page.click(row + "[data-field=answer]")
    page.locator(row + ".picker .word", has_text=re.compile("^Sparks$")).click()
    until(page, server, lambda s: s["rules"][0]["beats"] == 16 and s["rules"][0]["answer"] == "sparks")
    page.wait_for_timeout(900)
    assert scene(server)["rules"][0]["beats"] == 16 and "4 bars" in page.inner_text(row) and "sparks fly" in page.inner_text(row)


def test_a_slider_can_be_dragged_all_the_way(open_tab, server):
    page = open_tab()
    page.click(".moreb")
    i = page.locator(".morebox input[data-of=hue]")
    i.scroll_into_view_if_needed()
    b = i.bounding_box()
    page.mouse.move(b["x"] + b["width"] * 0.9, b["y"] + b["height"] / 2)
    page.mouse.down()
    for k in range(20):
        page.mouse.move(b["x"] + b["width"] * (0.9 - 0.03 * k), b["y"] + b["height"] / 2)
        page.wait_for_timeout(30)
    page.mouse.up()
    until(page, server, lambda s: abs(s["figures"][0]["hue"] - 0.33) < 0.05)
    page.click(".picbar >> text=Undo here")
    until(page, server, lambda s: s["figures"][0]["hue"] > 0.85)                          # one drag, one step


def test_what_is_on_the_wall_stays_said_when_another_scene_is_opened(open_tab, server):
    page = open_tab()
    page.click(".go2")
    page.wait_for_selector(".go2.live")
    page.click(".readys >> text=Three lights")
    page.wait_for_selector(".onwall:not([hidden])")
    assert "Somebody in the leaves" in page.inner_text(".onwall") and page.is_visible("text=Take it off")
    page.click("text=Take it off")
    page.wait_for_selector(".onwall", state="hidden")


def test_a_sentence_that_is_not_understood_is_answered_in_its_place_only(open_tab):
    page = open_tab()
    page.fill(".saybox input", "a dragon hides behind a leaf")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('.said').textContent.includes('dragon')")
    assert page.locator(".toast").count() == 0


def test_the_keyboard_keeps_its_place(open_tab, server):
    page = open_tab()
    page.focus(".rule[data-rule=r1] [data-field=when]")
    page.keyboard.press("Enter")
    page.wait_for_selector(".picker")
    page.wait_for_timeout(500)
    assert page.evaluate("document.activeElement.dataset.field") == "when"
    page.keyboard.press("Escape")
    page.keyboard.press("Escape")
    assert page.evaluate("document.body.dataset.tab") == "figures"


@pytest.mark.parametrize("slow", [1, 6])
@pytest.mark.parametrize("size", [(1024, 768), (390, 844)])
def test_on_small_screens_what_was_opened_comes_into_sight(open_tab, size, slow):
    page = open_tab(size, touch=True)
    page.context.new_cdp_session(page).send("Emulation.setCPUThrottlingRate", dict(rate=slow))      # a tablet, or a computer that is busy
    page.locator(".roompic").scroll_into_view_if_needed()
    tap(page, "Leaf 2")
    see = "(s) => { const q = document.querySelector(s); if (!q) return false; const b = q.getBoundingClientRect(); const e = document.elementFromPoint(b.left + b.width / 2, b.top + Math.min(20, b.height / 2)); return !!e && !!e.closest(s); }"


    def in_sight(what, words):
        """It comes there, however long the page takes, and stays."""
        for _ in range(100):
            if page.evaluate(see, what):
                break
            page.wait_for_timeout(100)
        page.wait_for_timeout(500)
        assert page.evaluate(see, what), (words, page.evaluate("""(s) => { const q = document.querySelector(s), b = q && q.getBoundingClientRect(), e = b && document.elementFromPoint(b.left + b.width / 2, b.top + Math.min(20, b.height / 2));
            return { there: !!q, box: b && [b.left, b.top, b.width, b.height].map(Math.round), over: e && e.outerHTML.slice(0, 120), pane: document.querySelector('.actmenu').hidden, rules: [...document.querySelectorAll('.rule')].map((r) => r.dataset.rule + ' ' + r.className) }; }""", what))
    in_sight(".actb", "the first thing it can do")
    page.click(".actb[data-act=peek]")
    page.wait_for_selector(".actmenu .when")
    page.click(".actmenu >> text=More...")
    in_sight(".rule.open .picker", "the choices")
