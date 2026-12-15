"""The theme show's storyboard (stage/themeshow.py): pure, no engine, no model."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import showpilot  # noqa: E402
from stage import themeshow as ts  # noqa: E402

LIB = [dict(id="c:ocean1", name="deep blue", tags=["ocean", "waves", "calm"]),
       dict(id="c:reef", name="reef", tags=["coral", "fish", "water"]),
       dict(id="c:fire", name="embers", tags=["fire", "sparks"]),
       dict(id="c:cave", name="cave wall", tags=["cave", "fire", "origin"]),
       dict(id="c:bones", name="bone field", tags=["bones", "fossil"]),
       dict(id="c:city", name="night drive", tags=["city", "neon"]),
       dict(id="c:gone", name="lost", tags=["skull"], missing=True)]
MODELS = [dict(name="orangutan_skull", title="Orangutan skull", tags=["skull", "ape", "primate"], source="NMNH Mammals", license="CC0"),
          dict(name="gibbon_skull", title="Gibbon skull", tags=["skull", "ape", "gibbon"], source="NMNH Mammals", license="CC0"),
          dict(name="lincoln", title="Abraham Lincoln life mask", tags=["face", "mask", "human"], source="National Portrait Gallery", license="CC0"),
          dict(name="hayes", title="Rutherford B. Hayes bust", tags=["bust", "portrait", "human"], license="CC0"),
          dict(name="gwaneum", title="Gwaneum", tags=["figure", "bodhisattva", "temple"], license="CC BY-NC-SA 4.0"),
          dict(name="lattice")]


@pytest.fixture
def idx():
    return ts.index(LIB, MODELS)


def test_the_data_file_is_plain_lower_case_words_and_every_arc_fits_its_length():
    d = ts.data()
    for table in (d["related"], d["sequence"]):
        for k, words in table.items():
            assert ts.words_of(k) == [k] and all(ts.words_of(w) == [w] for w in words), k
            assert len(set(words)) == len(words), k
    assert set(d["arcs"]) == {str(n) for n in range(ts.CHAPTERS[0], ts.CHAPTERS[1] + 1)}
    assert all(len(v) == int(k) and set(v) <= set(ts.STYLES) for k, v in d["arcs"].items())
    assert ts.STYLES == showpilot.STYLES and set(ts.CHAPTER_BARS) >= {16, 32}
    assert all(b % max(showpilot.SCENE_BARS[0], 4) == 0 for b in ts.CHAPTER_BARS)      # chapters end on the Full show's lines


def test_words_are_split_not_judged():
    assert ts.words_of("Human Evolution!", ["deep-sea", "Deep"], None, 7) == ["human", "evolution", "deep", "sea"]
    assert ts.words_of("x" * 40) == ["x" * 24]


@pytest.mark.parametrize("bad", [None, 7, "", "  !! ", dict(theme="x", chapters=2), dict(theme="x", chapters=9), dict(theme="x", chapters=True),
                                 dict(theme="x", chapter_bars=12), dict(theme="x", advance="whim"), dict(theme="x", seed=-1), dict(chapters=4)])
def test_a_brief_that_is_not_one_is_refused(bad):
    with pytest.raises(ValueError, match="theme"):
        ts.clean_brief(bad)


def test_a_brief_is_cleaned_and_has_defaults():
    assert ts.clean_brief("  Human\n Evolution ") == dict(theme="Human Evolution", chapters=5, chapter_bars=16, advance="bars", seed=0)
    b = ts.clean_brief(dict(theme="x" * 200, chapters=3, chapter_bars=32, advance="energy", seed=9))
    assert len(b["theme"]) == ts.THEME_MAX and (b["chapters"], b["chapter_bars"], b["advance"], b["seed"]) == (3, 32, "energy", 9)


def test_the_index_lists_clips_and_models_with_their_words_and_where_they_come_from(idx):
    assert "c:gone" not in idx and len(idx) == 6 + 6
    o = idx["model:orangutan_skull"]
    assert o["kind"] == "model" and {"skull", "ape", "orangutan"} <= set(o["words"]) and o["title"] == "Orangutan skull"
    assert o["source"] == "NMNH Mammals" and o["licence"] == "CC0" and o["commercial"] is True
    assert idx["model:gwaneum"]["commercial"] is False and idx["model:lattice"]["commercial"] is None
    assert idx["model:lattice"]["title"] == "lattice" and idx["c:reef"]["kind"] == "clip"
    assert ts.vocabulary(idx)[0] == ("skull", 2) or ts.vocabulary(idx)[0][1] >= 2
    assert ts.commercial_ok("CC BY 4.0") is True and ts.commercial_ok("CC BY-NC 3.0") is False
    assert ts.commercial_ok("all rights reserved") is None and ts.commercial_ok("CC0", False) is False


def test_human_evolution_by_rule_goes_from_skulls_to_faces_and_shows_only_what_fits(idx):
    plan = ts.plan_rules(dict(theme="Human Evolution", chapters=4), idx)
    assert plan["planner"] == "rules" and plan["theme"] == "Human Evolution" and len(plan["chapters"]) == 4
    fronts = [next(i["id"] for i in ch["items"] if i["kind"] == "model") for ch in plan["chapters"]]
    assert fronts == ["model:gibbon_skull", "model:orangutan_skull", "model:lincoln", "model:hayes"] or \
        fronts == ["model:orangutan_skull", "model:gibbon_skull", "model:lincoln", "model:hayes"]      # apes, then the human face, then the portrait
    used = {i["id"] for ch in plan["chapters"] for i in ch["items"]}
    assert not used & {"c:ocean1", "c:reef", "c:city", "model:gwaneum", "model:lattice"}             # nothing off the theme, and of
    #                                  five models that fit (Gwaneum is a "figure") the four that fit best are the ones shown
    assert used & {"c:bones", "c:cave", "c:fire"} and plan["fillers"] == 0 and plan["matched"] == sum(len(c["items"]) for c in plan["chapters"])
    backs = [next((i["id"] for i in ch["items"] if i["kind"] == "clip"), None) for ch in plan["chapters"]]
    assert backs[0] in ("c:cave", "c:bones") and backs.index("c:bones") <= backs.index("c:cave") if "c:cave" in backs and "c:bones" in backs else True
    assert [c["style"] for c in plan["chapters"]] == ["calm", "flow", "peak", "flow"]
    assert all(c["bars"] == 16 and c["tags"] and len(c["tags"]) <= ts.TAGS_MAX for c in plan["chapters"])
    assert "skull" in plan["chapters"][0]["tags"] and "skull" not in plan["chapters"][-1]["tags"]
    assert plan["chapters"][2]["title"] == "3. Abraham Lincoln life mask"
    assert plan == ts.plan_rules(dict(theme="Human Evolution", chapters=4), idx)                    # the same every time
    assert json.loads(json.dumps(plan)) == plan                                                       # plain data


def test_a_theme_nothing_fits_is_played_with_fillers_and_says_so(idx):
    plan = ts.plan_rules("Quantum Bureaucracy", idx)
    assert plan["matched"] == 0 and plan["fillers"] == sum(len(c["items"]) for c in plan["chapters"]) > 0
    assert any("not on the theme" in n for n in plan["notes"]) and all(i.get("filler") for c in plan["chapters"] for i in c["items"])
    with pytest.raises(ValueError, match="nothing to show"):
        ts.plan_rules("Ocean", {})


def test_a_theme_with_no_story_order_still_fills_its_chapters_and_another_seed_may_turn_ties(idx):
    plan = ts.plan_rules(dict(theme="the ocean", chapters=3), idx)
    used = [i["id"] for ch in plan["chapters"] for i in ch["items"]]
    assert set(used) == {"c:ocean1", "c:reef"} and plan["fillers"] == 0
    assert used[0] == "c:ocean1"                                    # "ocean" is the theme's own word: it leads
    a = ts.plan_rules(dict(theme="Human Evolution", chapters=4, seed=1), idx)
    assert {i["id"] for ch in a["chapters"] for i in ch["items"]} <= set(idx)


class Picker:
    """A stub model: picks the listed words (in that order, one a question), says yes to those in `yes` (all of them when
    None) and orders them as told. With `junk`: answers that to everything."""
    def __init__(self, words, order=None, junk=None, yes=None):
        self.words, self.order, self.junk, self.yes, self.asked = list(words), list(order or words), junk, yes, []

    def __call__(self, question, options):
        self.asked.append((question, list(options)))
        if self.junk is not None:
            return self.junk
        if "fits the theme" in question:
            for w in self.words:
                if w in options:
                    self.words.remove(w)
                    return options.index(w)
            return len(options) - 1
        if "belong" in question:
            return 0 if self.yes is None or any(f'"{w}"' in question for w in self.yes) else 1
        for w in self.order:
            if w in options:
                return options.index(w)
        return None


def test_a_model_only_ever_picks_from_lists_and_fills_in_a_theme_the_data_does_not_know(idx):
    rules = ts.plan_rules(dict(theme="Midnight ride", chapters=3), idx)
    assert rules["matched"] == 0                                      # the data knows neither word, and no tag is "night" or "drive"
    p = Picker(["neon", "sparks"], order=["sparks", "neon"])
    plan, asked = ts.plan_with(p, dict(theme="Midnight ride", chapters=3), idx)
    assert plan["planner"] == "model" and plan["notes"][0] == "words added by the model: neon, sparks"
    backs = [next(i["id"] for i in ch["items"] if i["kind"] == "clip") for ch in plan["chapters"]]
    assert backs[0] == "c:fire" and backs[-1] == "c:city" and plan["matched"] > 0       # its story order: sparks first, then neon
    for q, opts in p.asked:                                           # what it was shown: the theme and short lists of words, no more
        assert "Midnight ride" in q and all(isinstance(o, str) and len(o) <= 24 for o in opts) and 2 <= len(opts) <= ts.VOCAB_MAX + 1
    assert len(p.asked) == len(asked) <= ts.MODEL_ASKS
    assert ts.clean_plan(plan, idx) == plan


def test_where_the_data_knows_the_theme_the_data_leads_and_a_model_s_words_only_add(idx):
    rules = ts.plan_rules(dict(theme="Human Evolution", chapters=4), idx)
    p = Picker(["ocean", "neon"], order=["neon", "ocean"])            # two words that have nothing to do with it
    plan, asked = ts.plan_with(p, dict(theme="Human Evolution", chapters=4), idx)
    fronts = lambda pl: [next(i["id"] for i in ch["items"] if i["kind"] == "model") for ch in pl["chapters"]]
    assert plan["planner"] == "model" and fronts(plan) == fronts(rules)                  # the same models in the same story order
    assert not any("comes" in q for q, _ in p.asked)                  # the data has the story's order: the model is not asked for one
    assert not any(w in opts for q, opts in p.asked if "fits the theme" in q for w in ("skull", "human", "face", "ape"))    # nor about words the theme has


def test_a_word_the_model_does_not_confirm_is_dropped(idx):
    p = Picker(["neon", "ocean"], yes=["neon"])
    plan, _ = ts.plan_with(p, dict(theme="Midnight ride", chapters=3), idx)
    assert plan["notes"][0] == "words added by the model: neon"
    assert {i["id"] for ch in plan["chapters"] for i in ch["items"] if not i.get("filler")} == {"c:city"}
    none, asked = ts.plan_with(Picker(["neon", "ocean"], yes=[]), dict(theme="Midnight ride", chapters=3), idx)
    assert none["planner"] == "rules" and "the model picked nothing usable" in none["notes"][0] and len(asked) >= 4


def test_a_big_library_s_words_are_asked_about_in_pages_and_the_questions_are_counted():
    lib = [dict(id=f"c:{k}", name=f"word{k:03d}", tags=[f"word{k:03d}"]) for k in range(100)] + [dict(id="c:z", name="zebra", tags=["zebra"])]
    idx = ts.index(lib, [])
    p = Picker(["zebra"])
    plan, asked = ts.plan_with(p, dict(theme="Stripes", chapters=3), idx)
    first = [opts for q, opts in p.asked if "fits the theme" in q]
    assert len(first) >= 4 and all(len(o) <= ts.VOCAB_MAX + 1 for o in first)
    assert any("zebra" in o for o in first) and plan["notes"][0] == "words added by the model: zebra"     # a word late in the alphabet is reached
    always = lambda q, o: 0
    plan, asked = ts.plan_with(always, dict(theme="Stripes", chapters=3), idx)
    assert len(asked) <= ts.MODEL_ASKS


@pytest.mark.parametrize("junk", ["skull", 999, -1, 2.5, True, None, {"cmd": "blackout"}, "{\"cmd\": \"rec\"}"])
def test_a_model_that_answers_anything_else_gives_the_rule_planner_s_storyboard(idx, junk):
    plan, asked = ts.plan_with(lambda question, options: junk, "Human Evolution", idx)
    rules = ts.plan_rules("Human Evolution", idx)
    assert plan["planner"] == "rules" and plan["chapters"] == rules["chapters"]
    assert "the model picked nothing usable" in plan["notes"][0] and asked and not any(a["used"] for a in asked)


def test_a_model_that_fails_is_a_model_that_gave_nothing(idx):
    def boom(q, o):
        raise TimeoutError("slow")
    plan, asked = ts.plan_with(boom, "Human Evolution", idx)
    assert plan["planner"] == "rules" and asked[0]["answer"] == "TimeoutError"


def test_a_whole_plan_from_anyone_is_checked(idx):
    good = dict(theme="Apes", chapters=[dict(title="  Old\nbones ", style="calm", bars=8, tags=["Skull!", "x"], items=["model:gibbon_skull", {"id": "c:bones"}]),
                                         dict(items=[dict(id="model:lincoln", cmd="blackout", path="C:/x")])], planner="agent",
                cmds=[dict(cmd="rec")], notes=["n" * 500, 7])
    plan = ts.clean_plan(good, idx)
    assert plan["planner"] == "agent" and "cmds" not in plan and len(plan["notes"]) == 1 and len(plan["notes"][0]) == 200
    assert plan["chapters"][0] == dict(title="Old bones", style="calm", tags=["skull", "x"], bars=8,
                                       items=[dict(id="model:gibbon_skull", kind="model", role="front"), dict(id="c:bones", kind="clip", role="back")])
    assert plan["chapters"][1] == dict(title="2. Abraham Lincoln life mask", style="flow", tags=[], bars=16,
                                       items=[dict(id="model:lincoln", kind="model", role="front")])
    for bad, word in ((dict(good, chapters=[]), "1 to 8 chapters"), (dict(good, chapters=[dict(items=["c:nope"])]), "not in the library"),
                      (dict(good, chapters=[dict(items=["c:gone"])]), "not in the library"),
                      (dict(good, chapters=[dict(items=["../x.glb"])]), "not in the library"),
                      (dict(good, chapters=[dict(items=["c:fire"], style="strobe")]), "style"),
                      (dict(good, chapters=[dict(items=["c:fire"], bars=3)]), "bars"),
                      (dict(good, chapters=[dict(items=[])]), "shows nothing"),
                      (dict(good, chapters=[dict(items=["model:lincoln", "model:hayes"])]), "more than one 3D model"),
                      (dict(good, chapters=[dict(items=["c:fire", "c:cave", "c:bones", "c:city"])]), "more than 3"),
                      (dict(good, theme=""), "say the theme"), ("plan", "object"), (dict(good, chapters=[7]), "not an object")):
        with pytest.raises(ValueError, match=word):
            ts.clean_plan(bad, idx)


def test_a_plan_is_fitted_to_a_recording_s_length(idx):
    plan = ts.plan_rules(dict(theme="Human Evolution", chapters=4), idx)
    fit, bars, secs = ts.fit_length(plan, 120, 120)                  # 2 s a bar: 4 x 8 bars = 64 s, 4 x 16 = 128 s (too long)
    assert [c["bars"] for c in fit["chapters"]] == [8] * 4 and bars == 32 and secs == 64.0
    fit, bars, secs = ts.fit_length(plan, 128, 120)
    assert bars == 64 and secs == 128.0 and plan["chapters"][0]["bars"] == 16      # (the plan itself is not changed)
    with pytest.raises(ValueError, match="record longer"):
        ts.fit_length(plan, 30, 120)
    with pytest.raises(ValueError, match="length"):
        ts.fit_length(plan, 0, 120)


def grid(cells=None, layers=(0, 1), columns=6):
    return dict(deck=0, columns=columns, layers=list(layers), cells=dict(cells or {}))


def test_building_places_into_empty_cells_only_a_clip_behind_and_the_model_in_front(idx):
    plan = ts.plan_rules(dict(theme="Human Evolution", chapters=4), idx)
    mine = {(0, 0): "c:city", (1, 2): "model:lattice"}               # the operator's own: columns 0 and 2 are not empty
    cmds, cols, notes = ts.build(plan, grid(mine))
    assert cols == [1, 3, 4, 5] and notes == []
    assert all(c["cmd"] in ("slot_from_model", "slot_from_library") for c in cmds)
    assert not any((c["layer"], c["column"]) in mine for c in cmds)
    for ch, col in zip(plan["chapters"], cols):
        for it in ch["items"]:
            want = dict(cmd="slot_from_model", deck=0, layer=1, column=col, model=it["id"][6:]) if it["kind"] == "model" else \
                dict(cmd="slot_from_library", deck=0, layer=0, column=col, clip_id=it["id"])
            assert want in cmds
    assert len({(c["layer"], c["column"]) for c in cmds}) == len(cmds)
    # built once, it lies there: building again places nothing and finds the same columns
    cells = dict(mine)
    for c in cmds:
        cells[(c["layer"], c["column"])] = "model:" + c["model"] if c["cmd"] == "slot_from_model" else c["clip_id"]
    assert ts.build(plan, grid(cells)) == ([], cols, [])


def test_building_says_when_the_grid_has_no_room_or_one_layer(idx):
    plan = ts.plan_rules(dict(theme="Human Evolution", chapters=4), idx)
    cmds, cols, notes = ts.build(plan, grid(columns=2))
    assert cols == [0, 1, None, None] and "room for 2 of 4 chapters" in notes[0]
    cmds, cols, notes = ts.build(plan, grid(layers=(3,)))
    assert all(c["layer"] == 3 and c["cmd"] == "slot_from_model" for c in cmds) and "one layer" in notes[0]
    assert ts.build(plan, grid(layers=())) == ([], [None] * 4, ["no layer the show may use: nothing was placed"])


def plan3(idx, **k):
    return ts.plan_rules(dict(theme="Human Evolution", chapters=3, chapter_bars=8, **k), idx)


def test_the_chapter_clock_gives_each_direction_one_bar_before_its_line(idx):
    run = ts.ThemeRun(plan3(idx), [2, 4, 5])
    d = run.tick(100)
    assert d["chapter"] == 0 and d["of"] == 3 and d["columns"] == [2] and d["style"] == "calm" and d["tags"]
    assert [run.tick(b) for b in range(101, 107)] == [None] * 6 and run.packet()["bars_left"] == 2
    d = run.tick(107)                                                # the last bar of chapter 1: the Full show cues during it
    assert d["chapter"] == 1 and d["columns"] == [4]
    assert run.tick(108) is None and run.packet()["bars_left"] == 8
    assert run.tick(115)["chapter"] == 2
    assert [run.tick(b) for b in range(116, 140)] == [None] * 24 and run.done and run.packet()["chapter"] == 2     # the last stays on
    loop = ts.ThemeRun(plan3(idx), [2, 4, 5], loop=True)
    seen = [d["chapter"] for b in range(0, 39) if (d := loop.tick(b))]
    assert seen == [0, 1, 2, 0, 1] and not loop.done


def test_chapters_can_follow_the_music_s_drops_instead(idx):
    run = ts.ThemeRun(plan3(idx, advance="energy"), [0, 1, 2])
    run.tick(0)
    assert run.tick(2, drop=True) is None                            # too early: half of the chapter has not played
    assert run.tick(4, drop=True)["chapter"] == 1
    assert [run.tick(b) for b in range(5, 5 + 15)] == [None] * 15    # no drop: it waits up to twice its length
    assert run.tick(20)["chapter"] == 2


def test_skip_hold_and_reorder(idx):
    run = ts.ThemeRun(plan3(idx), [0, 1, 2])
    run.tick(0)
    run.skip()
    assert run.tick(1)["chapter"] == 1
    run.skip(-1)
    assert run.tick(2)["chapter"] == 0
    run.set_hold(True)
    assert [run.tick(b) for b in range(3, 40)] == [None] * 37 and run.packet()["hold"] and run.packet()["bars_left"] is None
    run.set_hold(False)
    assert run.tick(40) is None and run.tick(47)["chapter"] == 1     # its time counts from the release
    run.reorder([2, 1])
    assert run.packet()["order"] == [2, 1] and run.tick(48) is None  # the chapter that is on stays on
    assert run.tick(55) is None and run.done                         # ... and it was the last of the new order
    for bad in ([], [0, 0], [7], ["1"], [True]):
        with pytest.raises(ValueError):
            run.reorder(bad)
    gone = ts.ThemeRun(plan3(idx), [0, None, 2])                     # a chapter that found no room is not played
    assert gone.order == [0, 2] and gone.tick(0)["chapter"] == 0 and gone.tick(7)["chapter"] == 2
    with pytest.raises(ValueError, match="none of these"):
        gone.reorder([1])
    none = ts.ThemeRun(plan3(idx), [None, None, None])
    assert none.done and none.tick(0) is None and none.packet()["chapter"] is None
    none.skip()


def test_bars_spent_waiting_do_not_count(idx):
    run = ts.ThemeRun(plan3(idx), [0, 1, 2])
    run.tick(0)
    run.tick(3)
    for bar in range(4, 50):
        run.idle(bar)                                                # the Full show is paused: the story waits
    assert run.packet()["bars_left"] == 5
    assert run.tick(50) is None and run.tick(52) is None and run.tick(53)["chapter"] == 1


def test_the_beat_going_back_counts_the_chapter_anew(idx):
    run = ts.ThemeRun(plan3(idx), [0, 1, 2])
    run.tick(64)
    run.tick(68)
    assert run.tick(0) is None and run.tick(6) is None and run.tick(7)["chapter"] == 1


def test_only_a_licence_that_is_plainly_a_free_one_counts_as_free():
    for free in ("CC0", "cc0 1.0", "CC0 1.0 Universal", "Public Domain", "CC BY 4.0", "CC-BY-SA 3.0", "CC BY"):
        assert ts.commercial_ok(free) is True, free
    for nc in ("CC BY-NC 4.0", "CC BY-NC-SA 3.0", "non-commercial use only", "noncommercial",
               "record marked CC0; download page allows non-commercial, educational and personal use only"):
        assert ts.commercial_ok(nc) is False, nc
    for unclear in ("not CC0: keep private", "CC0?", "see the museum", "all rights reserved", "CC BY-ND 4.0", "", None, 7, "not public domain"):
        assert ts.commercial_ok(unclear) is None, unclear


def test_credits_count_what_has_no_clear_licence():
    idx = ts.index([], [dict(name="a", title="A", license="not CC0: keep private"), dict(name="b", title="B"), dict(name="c", title="C", license="CC0")])
    plan = ts.clean_plan(dict(theme="x", chapters=[dict(items=["model:a"]), dict(items=["model:b"]), dict(items=["model:c"])]), idx)
    lines = ts.credits(plan, idx)
    assert lines[0] == "A. not CC0: keep private" and lines[1] == "B" and lines[2] == "C. CC0"
    assert lines[-1] == "2 of the things shown have no licence that is plainly a free one: check before you publish."


def test_credits_name_what_is_shown_with_its_licence_and_say_non_commercial_plainly(idx):
    plan = ts.clean_plan(dict(theme="Faces", chapters=[dict(items=["model:lincoln", "c:fire"]), dict(items=["model:gwaneum"]),
                                                        dict(items=["model:lincoln"])]), idx)
    lines = ts.credits(plan, idx, music='"Devoid Of Gravity" by Cybernetika, CC BY-NC-SA 3.0')
    assert lines[0] == "Abraham Lincoln life mask (National Portrait Gallery). CC0"
    assert lines[1] == "embers" and lines[2] == "Gwaneum. CC BY-NC-SA 4.0, non-commercial use only"
    assert lines[3].startswith("Music: ") and lines[4] == "Made with EntheoLoom."
    assert lines[5] == "Parts of this are licensed for non-commercial use only: so is this video."
    assert lines[6] == "1 of the things shown have no licence that is plainly a free one: check before you publish." and len(lines) == 7
    free = ts.credits(ts.clean_plan(dict(theme="x", chapters=[dict(items=["model:lincoln"])]), idx), idx)
    assert free == ["Abraham Lincoln life mask (National Portrait Gallery). CC0", "Made with EntheoLoom."]


def test_the_benchmark_s_rule_numbers_are_what_the_design_says(capsys):
    """tools/eval/themebench.py --rules-only: the "rules alone" column of DESIGN.md "Theme show" (no model is asked)."""
    sys.path.insert(0, str(ROOT / "tools" / "eval"))
    import themebench
    out = themebench.run([], rules_only=True)
    capsys.readouterr()
    got = {t: (r["on_theme"], r["shown"], r["order"]) for t, r in out["rules"].items()}
    assert got == {"Human Evolution": (9, 9, 1.0), "Deep Ocean": (6, 7, None), "Desert caravan at dusk": (1, 1, None)}
    assert out["models"] == {} and out["library"] == dict(clips=30, models=15)
    design = (ROOT / "stage" / "DESIGN.md").read_text("utf-8")
    assert "| Human Evolution (the data has it, with a story order) | 9 of 9, story order right |" in design
    assert "| Deep Ocean (the data has it) | 6 of 7 |" in design and "| 1 of 1 (one clip for all five chapters) |" in design
