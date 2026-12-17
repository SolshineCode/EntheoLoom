"""The Full show under a theme's direction (ShowPilot.set_theme; stage/themeshow.py gives the directions)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage import showpilot as sp  # noqa: E402
from stage import themeshow as ts  # noqa: E402
from test_stage_showpilot import Sim, loud, state  # noqa: E402

# four chapter columns (a clip on layer 0, a 3D model on layer 1) and two columns of the operator's own
CELLS = [(0, 0, "c:own0"), (0, 1, "c:own1"),
         (0, 2, "c:bones"), (1, 2, "model:gibbon_skull"), (0, 3, "c:bones"), (1, 3, "model:orangutan_skull"),
         (0, 4, "c:cave"), (1, 4, "model:lincoln"), (1, 5, "model:hayes")]


def columns_launched(sim):
    out = []
    for _, cmds in sim.log:
        for c in cmds:
            if c["cmd"] == "cue_column":
                out.append(c["column"])
            elif c["cmd"] == "cue_only":
                out.append(c["column"])
    return out


def pilot(**theme):
    p = sp.ShowPilot(seed=3)
    p.configure(dict(on=True, scene_bars=4))
    if theme:
        p.set_theme(theme)
    return p


def test_a_theme_s_direction_is_cleaned_and_bad_ones_are_no_direction():
    p = sp.ShowPilot()
    p.set_theme(dict(style="peak", tags=["Skull!", "ape", 7], columns=[2, "x", True, 3, -1, 2], title="1. Skulls", chapter=0, of=4, cmd="rec"))
    assert p.theme == dict(style="peak", tags=["skull", "ape"], columns=[2, 3], title="1. Skulls", chapter=0, of=4)
    p.set_theme(dict(style="strobe", columns="all"))
    assert p.theme is None
    p.set_theme(dict(tags=["x"]))
    assert p.theme == dict(tags=["x"])
    p.set_theme(None)
    assert p.theme is None
    for junk in (7, "skull", [1]):
        p.set_theme(junk)
        assert p.theme is None


def test_only_the_chapter_s_columns_are_launched_and_whole():
    p = pilot(style="calm", tags=["skull"], columns=[2, 3])
    sim = Sim(p, state(CELLS)).run(40, loud)
    got = columns_launched(sim)
    assert got and set(got) == {2, 3} and len(got) >= 6            # it alternates inside the chapter, and never leaves it
    cues = [c for _, cmds in sim.log for c in cmds if c["cmd"] in ("cue_column", "cue_only", "cue_cell")]
    assert all(c["cmd"] == "cue_column" for c in cues)              # the whole column (clip and model), not one layer of it
    assert p.effective_style() == "calm"


def test_a_chapter_of_one_column_is_brought_on_once_and_then_held():
    p = pilot(style="flow", tags=["face"], columns=[4], title="3. Lincoln", chapter=2, of=4)
    sim = Sim(p, state(CELLS)).run(24, loud)
    assert columns_launched(sim) == [4]
    assert "holding column 5" in p.reason and "3. Lincoln" in p.reason
    p.set_theme(dict(style="peak", tags=["portrait"], columns=[5]))  # the next chapter: on the next line, as a 3D morph
    sim.run(8, loud)
    assert columns_launched(sim) == [4, 5]
    go = [c for _, cmds in sim.log for c in cmds if c["cmd"] == "go"][-1]
    assert go["unit"] == "bar" and go["transition"]["kind"] in sp.MORPH_TRANSITION["peak"][0]      # a model follows a model


def test_the_theme_s_style_and_words_count_without_the_ai_switch():
    p = pilot(style="peak", tags=["own1"])
    assert p.ai is False and p.effective_style() == "peak"
    lib = [dict(id="c:own0", tags=["zero"]), dict(id="c:own1", tags=["own1"])]
    choices, _ = p.candidates(state(CELLS[:2] + [(0, 6, "c:own1")], library=lib))
    best = choices[0]
    assert best["favoured"] == ["own1"]                              # no columns named: the whole grid, the theme's words favoured
    p.set_theme(None)
    assert p.effective_style() == "flow"


def test_a_chapter_whose_column_is_empty_plays_the_grid_and_says_so():
    p = pilot(style="flow", tags=["x"], columns=[7])
    sim = Sim(p, state(CELLS)).run(12, loud)
    assert columns_launched(sim) and "the chapter's column is empty" in p.reason


def test_under_a_theme_nothing_is_placed_from_the_library():
    p = pilot(style="flow", tags=["x"], columns=[0])
    lib = [dict(id=f"c:lib{i}", tags=["x"]) for i in range(5)]
    sim = Sim(p, state([(0, 0, "c:own0")], library=lib)).run(24, loud)
    assert not any(c["cmd"] == "slot_from_library" for _, cmds in sim.log for c in cmds)
    q = pilot()
    sim = Sim(q, state([(0, 0, "c:own0")], library=lib)).run(24, loud)
    assert any(c["cmd"] == "slot_from_library" for _, cmds in sim.log for c in cmds)      # (without a theme it does: unchanged)


def test_a_theme_show_end_to_end_through_the_chapter_clock():
    idx = ts.index([dict(id="c:bones", name="bones", tags=["bones"]), dict(id="c:cave", name="cave", tags=["cave", "origin"])],
                   [dict(name="gibbon_skull", tags=["skull", "ape"]), dict(name="orangutan_skull", tags=["skull", "ape"]),
                    dict(name="lincoln", tags=["face", "human"]), dict(name="hayes", tags=["bust", "human"])])
    plan = ts.plan_rules(dict(theme="Human Evolution", chapters=4, chapter_bars=8), idx)
    grid = dict(deck=0, columns=8, layers=[0, 1], cells={(0, 0): "c:own0", (0, 1): "c:own1"})
    cmds, cols, notes = ts.build(plan, grid)
    assert notes == [] and cols == [2, 3, 4, 5]
    cells = [(0, 0, "c:own0"), (0, 1, "c:own1")] + [(c["layer"], c["column"], "model:" + c["model"] if "model" in c else c["clip_id"]) for c in cmds]
    p = pilot()
    run = ts.ThemeRun(plan, cols)
    sim = Sim(p, state(cells))
    for bar in range(40):
        d = run.tick(bar)
        if d:
            p.set_theme(d)
        sim.run(1, loud)
    got = columns_launched(sim)
    assert got == [2, 3, 4, 5]                                       # each chapter once, in the story's order, none of the operator's own
    lines = [round(b / 4) for b, cmds in sim.log if any(c["cmd"] == "go" for c in cmds)]
    assert lines[1:] == [7, 15, 23]                                  # cued in the last bar of a chapter: it lands on the chapter's line
