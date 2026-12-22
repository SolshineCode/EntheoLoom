"""The panel's ISF surfaces, in a real browser against the dev server: the effect list, the generators, the note, Refresh."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import isf  # noqa: E402
from test_stage_panel_static import browser, dev, fresh, open_panel, sent, wait_for  # noqa: E402,F401


@pytest.fixture
def shaders(tmp_path):
    def put(name, **h):
        (tmp_path / (name + ".fs")).write_text("/*" + json.dumps(dict(ISFVSN="2", CREDIT="by <b>someone</b>", **h)) + "*/\nvoid main() { gl_FragColor = vec4(1.0); }")
    put("Warm Up", DESCRIPTION="Makes it <img src=x> warmer", INPUTS=[dict(NAME="inputImage", TYPE="image"), dict(NAME="howWarm", TYPE="float")])
    put("Dots", INPUTS=[dict(NAME="dotSize", TYPE="float")])
    (tmp_path / "Broken.fs").write_text("nothing")
    yield isf.load(tmp_path)
    isf.load(tmp_path / "none")


def test_browser_isf_shaders_are_listed_added_and_explained(browser, fresh, shaders):
    d = fresh()
    mock = d["mock"]
    mock.isf = isf.listing({"isf_dots": dict(state="failed", reason="too slow: 90 ms a frame")})
    page, bad = open_panel(browser, d["url"])
    page.locator(".tabs3 .tab", has_text="Sources").click()
    box = page.locator("[data-ui='sources.isf']")
    page.wait_for_function("document.querySelector(\"[data-ui='sources.isf']\").innerText.includes('1 in the Effects list, 0 among the generators')")
    text = box.inner_text()
    assert "Broken.fs is left out: not an ISF file" in text and "Dots is left out: too slow: 90 ms a frame." in text
    row = page.locator(".genrow[data-gen='isf_dots']")
    assert row.count() == 1 and "by <b>someone</b>" in row.get_attribute("title")
    n = len(mock.log) if hasattr(mock, "log") else 0
    box.get_by_role("button", name="Refresh").click()
    assert wait_for(lambda: sent(mock, "isf_rescan", n))
    page.locator(".grid .cell").first.click()
    page.locator("#layerpanel").get_by_role("button", name="Add effect").click()
    sheet = page.locator(".fxsheet")
    grp = sheet.locator(".fxs-group[data-group='ISF shaders']")
    assert "Makes it <img src=x> warmer. ISF shader by <b>someone</b>." in grp.inner_text() and grp.locator("img").count() == 0       # a file's words are only text
    grp.locator("[data-type='isf_warm_up']").click()
    page.wait_for_selector("#layerpanel .fx .ctl[data-path$='/how_warm']")
    assert page.locator("#layerpanel .fx .ctl[data-path$='/clock_speed']").count() == 1
    assert not [b for b in bad if "isf_rescan" not in str(b)], bad
