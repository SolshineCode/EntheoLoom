"""Text layers without a GPU: what a cell keeps, layout, animations, fonts, commands, privacy (stage/text.py, glyphs.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage import effects as fx, glyphs as gl, model as md, obs, text as tx  # noqa: E402
from stage.transport import Transport  # noqa: E402

PATH = "clip/0/0/0/gen/"


def comp_with_text(text="HELLO WORLD", **gen):
    c = md.Composition.new(layers=2, columns=4)
    c.apply(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=fx.gen_clip("text")))
    if text is not None:
        c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, text=dict(text=text)))
    for k, v in gen.items():
        c.apply(dict(cmd="set", path=PATH + k, value=v))
    return c


# ---------------------------------------------------------------- the slot
def test_a_new_text_cell_is_empty_and_static():
    s = comp_with_text(None).slot(0, 0, 0)
    assert s.text is None and tx.shown_text(s.text) == ""
    assert s.gen.base("anim") == tx.A_NONE and s.gen.base("glow") == s.gen.base("outline") == s.gen.base("shadow") == 0
    assert all(not s.gen.drivers(n) for n in s.gen.params)


def test_text_is_kept_in_the_show_file_and_partial_edits_keep_the_rest():
    c = comp_with_text("Été\nデモ")
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, text=dict(font="Bebas Neue")))
    s = md.Composition.from_json(json.loads(json.dumps(c.to_json()))).slot(0, 0, 0)
    assert s.text == dict(text="Été\nデモ", font="Bebas Neue", lyrics=False)
    assert c.undo() and c.slot(0, 0, 0).text["font"] == ""
    assert c.redo() and c.slot(0, 0, 0).text["font"] == "Bebas Neue"


def test_a_show_without_text_loads_as_before_and_a_broken_text_is_dropped():
    c = comp_with_text("x")
    raw = c.to_json()
    slot = raw["decks"][0]["slots"]["0:0"]
    slot["text"] = dict(text=7)
    assert md.Composition.from_json(raw).slot(0, 0, 0).text is None
    del slot["text"]
    assert md.Composition.from_json(raw).slot(0, 0, 0).text is None


@pytest.mark.parametrize("bad", ["x", dict(text=3), dict(text="a" * 501), dict(text="\n" * 12), dict(font="C:\\a.ttf"), dict(lyrics=1), dict(size=2)])
def test_bad_text_is_refused_and_changes_nothing(bad):
    c = comp_with_text("ok")
    with pytest.raises(ValueError):
        c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, text=bad))
    assert c.slot(0, 0, 0).text["text"] == "ok"


def test_only_a_text_cell_takes_text():
    c = md.Composition.new(layers=1, columns=2)
    c.apply(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=fx.gen_clip("solid")))
    with pytest.raises(ValueError, match="only a text cell"):
        c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, text=dict(text="x")))


def test_clean_text_drops_controls_and_composes_accents():
    assert tx.clean_text("e\u0301\x07\tb\r\nc\u202e") == "\u00e9    b\nc"


def test_next_stages_a_text_edit_and_go_commits_it():
    c = comp_with_text("old")
    uid = c.slot(0, 0, 0).uid
    c.live_probe = lambda: {uid}
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, text=dict(text="new"), adjust="next"))
    assert c.slot(0, 0, 0).text["text"] == "old" and c.pending_slot(uid).text["text"] == "new"


# ---------------------------------------------------------------- layout and animation
def lay(text):
    return tx.Layout(text, lambda c: 0.5)


def test_layout_aligns_lines_and_applies_spacing():
    a = lay("ab\nabcd")
    for align, first in ((0, -1.0), (1, -0.5), (2, 0.0)):
        x, y, w, h = a.place(align, 0.0, 1.0, 0.7)
        assert x[0] == pytest.approx(first) and x[2] == pytest.approx(-1.0) and w == pytest.approx(2.0)
    x, y, w, h = a.place(1, 0.1, 1.5, 0.7)
    assert w == pytest.approx(2.3) and y[0] - y[2] == pytest.approx(1.5) and h == pytest.approx(2.2)
    assert y[0] + 0.7 == pytest.approx(h / 2) and y[2] == pytest.approx(-h / 2)


def test_letters_keep_their_marks_and_words_are_counted():
    a = lay("ya\u0308 b\n c")
    assert a.glyphs == ["y", "a\u0308", "b", "c"] and list(a.word) == [0, 0, 1, 2] and a.words == 3


def run(anim, beats, speed=1.0, dt=0.1, start=0.0):
    b = start
    anim.step(b, 0.0, speed, "s")
    while b < start + beats - 1e-9:
        b += dt
        anim.step(b, dt, speed, "s")
    return anim.state()


def test_words_come_on_the_beat_lines_even_when_launched_between_them():
    a = lay("one two three")
    shown = lambda st, rep=False: sorted(set(a.word[tx.reveal(tx.A_WORDS, a, st, rep)[0] > 0.9]))        # noqa: E731
    assert shown(run(tx.Anim(), 0.35, start=2.5)) == [0]
    assert shown(run(tx.Anim(), 0.8, start=2.5)) == [0, 1]
    assert shown(run(tx.Anim(), 30.0)) == [0, 1, 2]                                   # it stays
    assert shown(run(tx.Anim(), 8.4), True) == [0]                                    # repeat: after two bars again


def test_one_word_shows_one_word_and_speed_doubles_the_rate():
    a = lay("one two three")
    for beats, word in ((0.4, 0), (1.4, 1), (2.4, 2), (3.4, 0)):
        al = tx.reveal(tx.A_ONE, a, run(tx.Anim(), beats), False)[0]
        assert set(a.word[al > 0]) == {word}
    al = tx.reveal(tx.A_ONE, a, run(tx.Anim(), 0.7, speed=2.0), False)[0]
    assert set(a.word[al > 0]) == {1}


def test_typewriter_fade_and_ticker():
    a = lay("abcdefgh")
    st = lambda r: dict(run=r, ticks=0, since=0.0)                                    # noqa: E731
    assert int(tx.reveal(tx.A_TYPE, a, st(0.0), False)[0].sum()) == 1
    assert int(tx.reveal(tx.A_TYPE, a, st(1.0), False)[0].sum()) == 5
    assert int(tx.reveal(tx.A_TYPE, a, st(99.0), False)[0].sum()) == 8
    assert tx.reveal(tx.A_FADE, a, st(0.0), False)[1] == 0.0 and tx.reveal(tx.A_FADE, a, st(4.0), False)[1] == 1.0
    assert tx.reveal(tx.A_FADE, a, st(15.0), True)[1] == 0.0
    x0, x1 = tx.travel(tx.A_TICKER, 0.0, 2.0, 0.2, 1.5)[0], tx.travel(tx.A_TICKER, 16.0, 2.0, 0.2, 1.5)[0]
    assert x0 == pytest.approx(2.5) and x1 == pytest.approx(-0.5)                       # from the right edge, one frame in 16 beats
    assert tx.travel(tx.A_TICKER, -0.001, 2.0, 0.2, 1.5)[0] == pytest.approx(-2.5, abs=0.01)     # backwards: from the left


def test_a_driven_speed_never_jumps_and_new_words_start_again():
    a = tx.Anim()
    r0 = run(a, 4.0)["run"]
    a.step(4.1, 0.1, -3.0, "s")
    assert a.state()["run"] == pytest.approx(r0 - 0.3)
    a.step(4.2, 0.1, 1.0, "other")
    assert a.state()["run"] == pytest.approx(0.1) and a.state()["ticks"] == 0


# ---------------------------------------------------------------- the plan
CLK = dict(beat=0.0, bpm=120.0, epoch=1, beats_per_bar=4.0, phrase_beats=16)


def tick(t, beat):
    return t.tick(1 / 60, dict(CLK, beat=beat), {})


def test_the_plan_carries_the_text_only_while_it_plays_and_names_the_deck_s_texts_to_warm():
    c = comp_with_text("HELLO", anim=tx.A_WORDS)
    t = Transport(c)
    p = tick(t, 0.0)
    assert p["text_warm"] == [("HELLO", "")] and all(not l["draws"] for l in p["layers"])
    t.launch_cell(0, 0, 0, "now")
    d = [d for l in tick(t, 0.02)["layers"] for d in l["draws"]][0]
    assert d["text"]["text"] == "HELLO" and d["text"]["ticks"] == 0
    d = [d for l in tick(t, 1.02)["layers"] for d in l["draws"]][0]
    assert d["text"]["ticks"] == 1


def test_lyrics_show_the_last_line_only_when_the_cell_asks():
    c = comp_with_text("typed")
    t = Transport(c)
    t.lyric_line = "la la " * 12
    t.launch_cell(0, 0, 0, "now")
    text = lambda b: [d for l in tick(t, b)["layers"] for d in l["draws"]][0]["text"]["text"]          # noqa: E731
    assert text(0.1) == "typed"
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, text=dict(lyrics=True)))
    assert text(0.2).startswith("la la") and max(map(len, text(0.3).split("\n"))) <= tx.LYRIC_WRAP and text(0.4).count("\n") <= 2


# ---------------------------------------------------------------- the quick action
def test_text_show_makes_one_layer_on_top_as_one_undo_step():
    c = md.Composition.new(layers=2, columns=3)
    d, l, col = c.apply(dict(cmd="text_show", text="ONE", preset="text_glow"))
    assert (d, l, col) == (0, 2, 0) and c.layers[2].name == "Text" and c.layers[2].blend == "alpha"
    assert c.layers[2].ignore_column is True                                            # scene changes leave the title on
    assert c.slot(0, 2, 0).gen.base("glow") > 0.5
    assert c.apply(dict(cmd="text_show", text="TWO")) == (0, 2, 1) and len(c.layers) == 3
    c.apply(dict(cmd="set", path="clip/0/2/0/gen/x", value=0.5))
    assert c.apply(dict(cmd="text_show", text="ONE")) == (0, 2, 0)                      # said before: the same cell, as it was left
    assert c.slot(0, 2, 0).gen.base("x") == 0.5
    for _ in range(4):
        c.undo()
    assert len(c.layers) == 2


def test_text_show_never_overwrites_the_playing_text_and_uses_old_cells_when_full():
    c = md.Composition.new(layers=1, columns=2)
    c.apply(dict(cmd="text_show", text="A"))
    c.apply(dict(cmd="text_show", text="B"))
    playing = c.slot(0, 1, 0).uid
    c.live_probe = lambda: {playing}
    assert c.apply(dict(cmd="text_show", text="C")) == (0, 1, 1)
    c.live_probe = lambda: {c.slot(0, 1, 0).uid, c.slot(0, 1, 1).uid}
    with pytest.raises(ValueError, match="no free cell"):
        c.apply(dict(cmd="text_show", text="D"))


@pytest.mark.parametrize("bad", [dict(text=""), dict(text=" \n"), dict(text="x", preset="nope"), dict(text="x", size=9), dict()])
def test_a_refused_text_show_changes_nothing(bad):
    c = md.Composition.new(layers=1, columns=2)
    with pytest.raises(ValueError):
        c.apply(dict(cmd="text_show", **bad))
    assert len(c.layers) == 1 and not c.decks[0].slots


def test_fit_size_keeps_long_and_tall_texts_inside():
    assert tx.fit_size("HI") == 0.16
    assert tx.fit_size("W" * 60) < 0.05 and tx.fit_size("a\n" * 9 + "a") <= 0.08


def test_presets_leave_place_and_size_alone_and_name_real_controls():
    names = {p.name for p in fx.GENERATORS["text"]["params"]}
    for p in fx.GEN_PRESETS["text"]:
        assert set(p["values"]) <= names and not {"size", "x", "y", "align"} & set(p["values"])


# ---------------------------------------------------------------- the engine
@pytest.fixture()
def eng(tmp_path):
    from stage.engine import Engine
    from stage.clock import Clock
    t = [100.0]
    e = Engine(tmp_path / "lib", tmp_path / "state", clock=Clock(now=lambda: t[0]), now=lambda: t[0])

    def go(*cmds, frames=3, source=None):
        for c in cmds:
            e.submit(c, source=source)
        for _ in range(frames):
            t[0] += 1 / 60
            e.frame(1 / 60)
        return e
    e.go = go
    yield e
    e.close()


def playing_text(e):
    return [d["text"]["text"] for l in e._plan["layers"] for d in l["draws"] if "text" in d and l["opacity"] > 0]


def errors(e):
    return [x["error"] for x in e.live()["errors"]]


def test_engine_show_and_hide(eng):
    eng.go(dict(cmd="text_show", text="ENTHEOLOOM", unit="now"))
    assert errors(eng) == [] and playing_text(eng) == ["ENTHEOLOOM"]
    eng.go(dict(cmd="text_hide"), frames=120)
    assert errors(eng) == [] and playing_text(eng) == []
    eng.go(dict(cmd="text_hide"))
    assert "no text is playing" in errors(eng)[-1]


def test_engine_slot_text_edits_a_cell(eng):
    eng.go(dict(cmd="slot_from_generator", deck=0, layer=0, column=0, generator="text"),
           dict(cmd="slot_text", deck=0, layer=0, column=0, text="hi", font="Bebas Neue"),
           dict(cmd="slot_text", deck=0, layer=0, column=0, text="hi there"))
    assert errors(eng) == [] and eng.comp.slot(0, 0, 0).text == dict(text="hi there", font="Bebas Neue", lyrics=False)
    eng.go(dict(cmd="slot_text", deck=0, layer=0, column=1, text="x"))
    assert "empty" in errors(eng)[-1]


def test_the_quick_action_waits_for_the_beat(eng):
    eng.go(dict(cmd="text_show", text="LATER", unit="bar"))
    assert playing_text(eng) == [] and eng.transport.state()["pending"] is not None


# ---------------------------------------------------------------- the words stay here
SECRET = "Xyzzy secret words"


def test_the_ai_s_picture_of_the_show_and_the_live_packet_do_not_hold_the_words(eng):
    from stage.assistant import summarise
    eng.go(dict(cmd="text_show", text=SECRET, unit="now"), frames=30)
    eng.go(dict(cmd="select", layer=4, cell=[0, 4, 0]), frames=30)
    assert "Xyzzy" in eng.structure()[1]                                                # the panel needs them
    assert "Xyzzy" not in summarise(eng.structure()[1], eng.live(), [])
    assert "Xyzzy" not in json.dumps(eng.live(), default=str)


def test_the_session_log_leaves_the_words_out():
    for c in (dict(cmd="slot_text", text=SECRET, font="Arial"), dict(cmd="text_show", text=SECRET), dict(cmd="slot_opts", text=dict(text=SECRET)),
              dict(cmd="batch", cmds=[dict(cmd="slot_opts", text=dict(text=SECRET))])):
        keep = json.dumps(c)
        assert "Xyzzy" not in json.dumps(obs.without_text(c)) and json.dumps(c) == keep
    assert obs.without_text(dict(cmd="slot_opts", rate=2)) == dict(cmd="slot_opts", rate=2)


def test_a_real_session_log_has_no_words(eng, tmp_path):
    log = obs.SessionLog(tmp_path / "logs")
    eng.attach_obs(log)
    eng.go(dict(cmd="text_show", text=SECRET, unit="now"), dict(cmd="slot_text", deck=0, layer=4, column=0, text=SECRET + "!"), frames=90)
    log.close()
    files = [p for p in (tmp_path / "logs").rglob("*") if p.is_file()]
    raw = b"".join(p.read_bytes() for p in files)
    assert b"text_show" in raw and b"Xyzzy" not in raw


# ---------------------------------------------------------------- fonts
def test_the_bundled_fonts_are_there_with_their_licences():
    for name, (file, _) in gl.BUNDLED.items():
        assert (gl.BUNDLED_DIR / file).is_file(), name
        assert "SIL Open Font License" in (gl.BUNDLED_DIR / (file.split("-")[0] + "-OFL.txt")).read_text(encoding="utf-8")


def test_a_bundled_font_is_found_without_reading_the_system(tmp_path):
    b = gl.FontBook([tmp_path])
    assert b.find("")[0] == tx.DEFAULT_FONT and b.find("bebas neue")[0] == "Bebas Neue" and b._map is None
    assert b.find("No Such Font") is None and b.names() == list(gl.BUNDLED)


def test_missing_and_broken_fonts_fall_back_to_the_bundled_one(tmp_path):
    (tmp_path / "bad.ttf").write_bytes(b"\0\1\0\0junk")
    good = (gl.BUNDLED_DIR / "BebasNeue-Regular.ttf").read_bytes()
    (tmp_path / "cut.ttf").write_bytes(good[:3000])
    f = gl.Faces(gl.FontBook([tmp_path]))
    face, missing = f.main("Somebody Else's Font")
    assert face.name == tx.DEFAULT_FONT and missing
    for n in f.book.names():
        assert f.main(n)[0] is not None


def test_a_letter_the_font_lacks_comes_from_another_or_is_a_box(tmp_path):
    f = gl.Faces(gl.FontBook([tmp_path]))
    face, _ = f.main("Bebas Neue")
    assert f.resolve(face, "\u00e9")[2] and f.resolve(face, "\u0416") != () and f.resolve(face, "\u0416")[0].name == "Montserrat Bold"
    assert f.resolve(face, "\U000f1234")[2] is False


def test_a_word_is_drawn_in_one_font_when_one_has_all_of_it(tmp_path):
    f = gl.Faces(gl.FontBook([tmp_path]))
    face, _ = f.main("Bebas Neue")
    assert not face.has("\u0416")
    got = f.word(face, ["\u0416", "A"])                                                  # a Cyrillic letter Bebas lacks, and an A it has
    assert {x[0].name for x in got} == {"Montserrat Bold"} and all(x[2] for x in got)
    assert {x[0].name for x in f.word(face, ["A", "B"])} == {"Bebas Neue"}
    a = tx.Layout("ab \u0416A", lambda k: 0.5, lambda w: [(c, "x") for c in w])
    assert a.glyphs == [("a", "x"), ("b", "x"), ("\u0416", "x"), ("A", "x")] and list(a.word) == [0, 0, 1, 1]


def test_distances_are_right_at_the_outline_and_far_away():
    yy, xx = np.mgrid[0:160, 0:160]
    d = 40 - np.hypot(xx - 79.5, yy - 79.5)
    got = gl.distances(np.clip(d + 0.5, 0, 1), 36)
    want = np.clip(d, -36, 36)
    assert np.abs(got - want)[np.abs(d) < 0.5].max() < 0.02 and np.abs(got - want)[np.abs(d) < 30].max() < 1.5
    flat = np.zeros((40, 40))
    flat[10:30, 10:30] = 1.0                                                             # edges exactly between pixels
    got = gl.distances(flat, 8)
    assert got[20, 10] == pytest.approx(0.5) and got[20, 9] == pytest.approx(-0.5) and got[20, 6] == pytest.approx(-3.5)
