"""Plain sentences to rules and back (stage/play/words.py). No graphics, no AI."""
import copy
import random

import pytest

pytest.importorskip("cv2")
from stage.play import acts, figures, moments, scene as Sc
from stage.play.words import NotUnderstood, manual, say

NAMES = ["Cloth", "Table", "Pot", "Leaf 1", "Leaf 2", "Big fern", "Left wall"]
NEW = Sc.clean(dict(name="Test"))


def rule(text, scene=NEW, **k):
    s = say(text, scene, NAMES, k.get("models", ()))
    return s["rules"][-1], s


def test_the_owner_s_sentence():
    r, s = rule("make a fairy hide behind the big plant whenever the bass drops")
    assert [f["kind"] for f in s["figures"]] == ["fairy"]
    assert (r["act"], r["when"], r["to"]) == ("hide", dict(on="drop"), dict(kind="plant", pick="largest"))
    assert Sc.text(s, r) == "When the bass drops the fairy hides behind the biggest plant for 1 bar."


@pytest.mark.parametrize("text, act, when, to", [
    ("a fairy peeks out from behind a leaf every 4 bars", "peek", dict(on="bars", every=4), dict(kind="leaf", pick="any")),
    ("Every two bars a small light knocks on the wall", "knock", dict(on="bars", every=2), dict(kind="wall", pick="any")),
    ("on each kick let the wisp fly to the next leaf", "fly", dict(on="kick", every=1), dict(kind="leaf", pick="next")),
    ("sometimes a fairy sits down on the table", "land", dict(on="sometimes", every=4), dict(kind="ledge", pick="any", name="Table")),
    ("when it gets quiet a fairy falls asleep on the shelf", "sleep", dict(on="quiet"), dict(kind="ledge", pick="any")),
    ("When I open my left hand the wisp comes out of the largest wall", "push", dict(on="gesture", gesture="open", hand="left"), dict(kind="wall", pick="largest")),
    ("a fairy whirls up from Big Fern when I press 3", "whirl", dict(on="key", key="3"), dict(kind="plant", pick="any", name="Big fern")),
    ("a wisp circles around leaf 2 every other bar", "circle", dict(on="bars", every=2), dict(kind="leaf", pick="any", name="Leaf 2")),
    ("a fairy hides behind the curtain", "hide", dict(on="bars", every=4), dict(kind="cloth", pick="any")),
])
def test_many_ways_to_say_it(text, act, when, to):
    r, _ = rule(text)
    assert (r["act"], r["when"], r["to"]) == (act, when, to)


def test_several_sentences_then_another_and_no_target():
    s = say("A fairy peeks out from behind a leaf every 4 bars, then she waves at us. Another fairy sits on the pot for 3 bars and it glows.", NEW, NAMES)
    assert [f["id"] for f in s["figures"]] == ["fairy", "fairy2"] and [r["act"] for r in s["rules"]] == ["peek", "wave", "land"]
    assert s["rules"][1]["when"] == dict(on="after", rule="r1") and s["rules"][1]["who"] == "fairy"
    assert (s["rules"][2]["who"], s["rules"][2]["beats"], s["rules"][2]["answer"]) == ("fairy2", 12, "glow")


def test_colour_and_size_and_after_the_knocking():
    s = say("A big blue fairy waves", NEW, NAMES)
    assert (s["figures"][0]["hue"], s["figures"][0]["size"]) == (0.6, 1.6)
    s = say("The fairy is smaller and pink", s, NAMES)
    assert s["figures"][0]["hue"] == 0.9 and 1.0 < s["figures"][0]["size"] < 1.2 and len(s["rules"]) == 1
    s = say("a pair of hands knocks on a wall every 2 bars and the wall glows", s, NAMES)
    assert s["rules"][-1]["answer"] == "glow"
    s = say("After the knocking, the fairy sits down on the table", s, NAMES)
    assert s["rules"][-1]["when"] == dict(on="after", rule="r2") and s["rules"][-1]["to"]["name"] == "Table"


@pytest.mark.parametrize("text, strange", [("a sleepy fairy waves", "sleepy"), ("a fairy waves on Tuesday", "tuesday"), ("a fairy hides behind the leaf of Uncle Bob", "uncle bob")])
def test_no_word_is_dropped_in_silence(text, strange):
    with pytest.raises(NotUnderstood, match=strange):
        say(text, NEW, NAMES)


def test_a_model_by_its_name():
    r, s = rule("When the bass drops the jaguar pushes out of the biggest wall", models=["jaguar", "gibbon_skull"])
    assert s["figures"][0]["model"] == "jaguar" and r["act"] == "push"


@pytest.mark.parametrize("text, says", [("a fairy juggles with the pot", "What shall it do"), ("a dragon hides behind a leaf", "dragon"), ("a fairy hides behind the piano lid stand", "lid stand"), ("a wisp falls asleep on the table", "cannot"),
                                        ("a fairy sits on the volcano", "volcano"), ("", "letters"), ("...", "say who"), ("after rule 7 a fairy waves", "no rule 7"), ("hide behind a leaf", "Who")])
def test_what_is_not_understood_is_said(text, says):
    with pytest.raises(NotUnderstood, match=says):
        say(text, NEW, NAMES)


def test_what_the_panel_says_is_read_back_as_the_same_rule():
    rng = random.Random(4)
    whens = [dict(on=o) for o in ("drop", "loud", "quiet", "start", "told")] + [dict(on=o, every=n) for o in ("beats", "bars", "phrases", "kick", "snare", "sometimes") for n in (1, 2, 4, 6)] + \
            [dict(on="key", key="7"), dict(on="gesture", gesture="open", hand="any"), dict(on="gesture", gesture="any", hand="right"), dict(on="gesture", gesture="gyan", hand="left")]
    n = 0
    for kind in [k for k, f in figures.ALL.items() if not f.model]:
        for act, a in acts.of(kind).items():
            for w in whens:
                to = rng.choice([dict(kind=k, pick=p) for k in Sc.KINDS for p in Sc.PICKS] + [dict(kind="leaf", name="Leaf 2"), dict(kind="ledge", name="Table")])
                s = Sc.clean(dict(figures=[dict(kind=kind)], rules=[dict(when=w, act=act, beats=rng.choice([1, 2, 4, 6, 8, 16]), answer=rng.choice(Sc.ANSWERS), **(dict(to=to) if a.target else {}))]))
                r = s["rules"][0]
                got = say(Sc.text(s, r), dict(s, rules=[]), NAMES)["rules"][0]
                if not a.touches:
                    got["answer"] = r["answer"]                       # the sentence does not say it: nothing is touched
                assert got == r, Sc.text(s, r)
                n += 1
    assert n > 500


def test_the_manual_is_short_and_knows_everything():
    m = manual()
    assert len(m) < 4500 and all(a.label.lower().split()[-1] in m for a in acts.ALL.values()) and all(f.label.lower() in m for f in figures.ALL.values())
    assert set(moments.ALL) and "after rule" in m


def test_the_scene_given_is_not_changed():
    s = copy.deepcopy(NEW)
    say("a fairy waves", s, NAMES)
    assert s == NEW
