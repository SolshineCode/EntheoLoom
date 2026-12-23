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
    assert abs(m["pic"][0] - m["wrap"][0]) < 3 or abs(m["pic"][1] - m["wrap"][1]) < 3, m      # it touches its frame on two sides


def test_moving_previews_exist_for_every_choice():
    have = {p.stem for p in (PANEL / "figures").glob("*.webp")}
    need = {"figure_" + k for k in figures.ALL} | {"act_" + k for k, a in acts.ALL.items() if a.target} | {"ready_" + k for k in Sc.READY}
    assert need <= have, need - have
    assert sum(p.stat().st_size for p in (PANEL / "figures").glob("*.webp")) < 900_000
