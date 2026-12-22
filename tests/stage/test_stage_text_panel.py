"""Text layers in the panel, in a real browser against the practice server (stage/panel/text_panel.js)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_stage_panel_static import browser, cell_at, fresh, open_panel, sent, slot_of, wait_for  # noqa: E402,F401


def test_the_text_button_puts_a_text_on_and_takes_it_off(browser, fresh):  # noqa: F811
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator('[data-ui="text.open"]').click()
    box = page.locator(".textquick")
    box.wait_for()
    assert box.locator('[data-ui="text.go"]').is_disabled()                       # nothing typed: nothing to put on
    n0, layers = len(mock.log), len(mock.comp.layers)
    box.locator("textarea").fill("ENTHEO\nLOOM")
    box.locator('select[aria-label="Style"]').select_option("text_glow")
    page.keyboard.press("Escape")                                                  # Escape closes it, whatever has the focus
    assert page.locator(".textquick").count() == 0 and not sent(mock, "text_show", n0)
    page.locator('[data-ui="text.open"]').click()
    page.locator(".textquick textarea").fill("ENTHEO\nLOOM")
    page.locator(".textquick textarea").press("Control+Enter")
    assert wait_for(lambda: sent(mock, "text_show", n0))
    assert sent(mock, "text_show", n0)[0] == {"cmd": "text_show", "text": "ENTHEO\nLOOM", "preset": "text_glow"}
    assert wait_for(lambda: len(mock.comp.layers) == layers + 1 and mock.comp.layers[-1].name == "Text")
    page.wait_for_selector(".btn.text-btn.lit", timeout=8000)
    page.wait_for_selector(f'.cell[data-l="{layers}"][data-c="0"] .cname:has-text("ENTHEO")', timeout=8000)
    page.locator('[data-ui="text.open"]').click()
    page.locator('[data-ui="text.off"]').click()
    assert wait_for(lambda: sent(mock, "text_hide", n0))
    page.wait_for_selector(".btn.text-btn:not(.lit)", timeout=8000)
    assert not bad, bad
    page.close()


def test_a_text_cell_is_written_and_styled_in_the_clip_panel(browser, fresh):  # noqa: F811
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"])
    page.locator("#browser [role=tab]", has_text="Sources").click()
    cell_at(page, 3, 0).click()
    page.locator('.genrow[data-gen="text"]').click()
    area = page.locator('[data-ui="clippanel.text"]')
    area.wait_for(timeout=8000)
    slot = lambda: slot_of(mock, 3, 0)                                             # noqa: E731
    assert slot().text is None
    n0 = len(mock.log)
    area.press_sequentially("BÉLA t 1", delay=20)                                   # letters and keys that are shortcuts elsewhere
    assert wait_for(lambda: slot().text and slot().text["text"] == "BÉLA t 1")
    assert not sent(mock, "tap", n0) and not sent(mock, "cue_column", n0)
    page.wait_for_timeout(1500)
    assert area.input_value() == "BÉLA t 1"                                         # the server's echo does not disturb it
    sec = page.locator(".textsec")
    sec.locator('select[aria-label="Font"]').select_option("Bebas Neue")
    assert wait_for(lambda: slot().text["font"] == "Bebas Neue" and slot().text["text"] == "BÉLA t 1")
    sec.locator('select[aria-label="Animation"]').select_option("4")
    assert wait_for(lambda: slot().gen.base("anim") == 4)
    sec.locator('input[aria-label="Letters"]').fill("#ff8000")
    assert wait_for(lambda: abs(slot().gen.base("g") - 0.502) < 0.01 and slot().gen.base("b") == 0 and slot().gen.base("r") == 1)
    assert page.locator('.genbank .ctl[data-path="clip/0/3/0/gen/size"] .btn.sound').count() == 1
    assert page.locator('.genbank .ctl[data-path="clip/0/3/0/gen/anim"]').count() == 0        # it is the menu above, not a slider
    # copy and paste carries the words and the look
    cell_at(page, 3, 0).click()
    page.keyboard.press("Control+c")
    page.wait_for_timeout(400)
    cell_at(page, 3, 2).click()
    page.keyboard.press("Control+v")
    assert wait_for(lambda: slot_of(mock, 3, 2) is not None and (slot_of(mock, 3, 2).text or {}).get("text") == "BÉLA t 1")
    assert wait_for(lambda: slot_of(mock, 3, 2).gen.base("anim") == 4)
    assert not bad, bad
    page.close()


def test_a_font_this_computer_lacks_is_said(browser, fresh):  # noqa: F811
    d = fresh()
    mock = d["mock"]
    from stage import effects as fx
    with mock.lock:
        mock.comp.apply(dict(cmd="slot_set", deck=0, layer=3, column=0, clip=fx.gen_clip("text")))
        mock.comp.apply(dict(cmd="slot_opts", deck=0, layer=3, column=0, text=dict(text="X", font="Somebody's Font")))
    page, bad = open_panel(browser, d["url"])
    cell_at(page, 3, 0).click()
    page.wait_for_selector('.textsec .hint:has-text("not on this computer")', timeout=8000)
    assert not bad, bad
    page.close()
