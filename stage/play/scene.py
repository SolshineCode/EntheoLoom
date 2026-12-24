"""A scene: figures, and rules that say when who does what with which thing. Plain data; this file knows what is allowed, and says it in words.

    {"v": 1, "name": "Fairies in the leaves", "seed": 1,
     "figures": [{"id": "fairy", "kind": "fairy", "name"?, "model"?, "size": 1.0, "hue": 0.12, "look": "glow", "home"?: target}],
     "rules": [{"id": "r1", "when": {"on": "bars", "every": 4}, "who": "fairy", "act": "peek", "to": target, "beats": 6, "answer": "own", "off"?: true, "now"?: true}]}
    target = {"kind": "leaf", "pick": "any"|"largest"|"next"|"nearest"|"same", "name"?: "Big leaf"}

    clean(raw)            a whole, checked scene; ValueError says in plain words what is wrong
    sentence(scene, r)    [(which word: "when"|"who"|"act"|"to"|"beats"|"answer"|"", text), ...]: what the panel shows and an AI reads. The one place where rules become language
    text(scene, r)        the same as one string
    READY                 the ready-made scenes"""
import json
import math
import re

from . import acts, figures, moments

VERSION = 1
MOST_FIGURES, MOST_RULES, MOST_BYTES = 6, 24, 24000
KINDS = ("any", "leaf", "plant", "ledge", "pot", "thing", "cloth", "ceiling", "wall")
PICKS = ("any", "largest", "next", "nearest", "same")
ANSWERS = ("own", "ripple", "tremble", "glow", "sparks", "none")
ANSWER_WORDS = dict(own="it answers in its own way", ripple="ripples run over it", tremble="it trembles", glow="it glows", sparks="sparks fly", none="nothing else happens")
KIND_WORDS = dict(any="thing", leaf="leaf", plant="plant", ledge="table", pot="pot", thing="object", cloth="cloth", ceiling="ceiling", wall="wall")
_ID = re.compile(r"[a-z0-9_-]{1,24}\Z")


def words_of_name(v, what, most=40):
    if not isinstance(v, str):
        raise ValueError(f"{what} is a text")
    v = " ".join("".join(c for c in v if c.isprintable()).split())
    if not 0 < len(v) <= most:
        raise ValueError(f"{what} has 1 to {most} letters")
    return v


def _num(v, lo, hi, what, default):
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{what} is a number from {lo} to {hi}")
    return min(max(float(v), lo), hi)


def _known(d, allowed, what):
    if not isinstance(d, dict):
        raise ValueError(f"{what} is an object with {', '.join(allowed)}")
    bad = [k for k in d if k not in allowed]
    if bad:
        raise ValueError(f"{what}: {str(bad[0])[:32]!r} is not known; known: {', '.join(allowed)}")


def _choice(v, among, what):
    if not isinstance(v, str) or v not in among:
        raise ValueError(f"{what} is one of {', '.join(among)}")
    return v


def clean_target(v, what="to"):
    _known(v, ("kind", "pick", "name"), what)
    out = dict(kind=_choice(v.get("kind", "any"), KINDS, f"{what}.kind"), pick=_choice(v.get("pick", "any"), PICKS, f"{what}.pick"))
    if v.get("name"):
        out["name"] = words_of_name(v["name"], f"{what}.name")
    return out


def clean_figure(v, taken=()):
    _known(v, ("id", "kind", "name", "model", "size", "hue", "look", "home"), "a figure")
    kind = _choice(v.get("kind"), tuple(figures.ALL), "a figure's kind")
    spec, fid = figures.ALL[kind], v.get("id")
    if fid is None:
        fid = next(i for i in [kind] + [f"{kind}{n}" for n in range(2, 99)] if i not in taken)
    if not isinstance(fid, str) or not _ID.match(fid):
        raise ValueError("a figure's id is made of small letters, digits, - and _ (24 at most)")
    made = v.get("id") is None and fid != kind
    out = dict(id=fid, kind=kind, size=_num(v.get("size"), 0.3, 4.0, "size", 1.0), hue=_num(v.get("hue"), 0.0, 1.0, "hue", spec.hue),
               look=_choice(v.get("look", spec.looks[0]), spec.looks, "look"))
    if v.get("name"):
        out["name"] = words_of_name(v["name"], "a figure's name", 24)
    elif made and not spec.model:                                      # the second of a kind is told from the first
        out["name"] = f"{spec.label} {fid[len(kind):]}"
    if spec.model:
        m = v.get("model") or ""
        if m:
            from ..meshes import model_name
            given, m = m, model_name(m if isinstance(m, str) and m.startswith("model:") else f"model:{m}")
            if m is None:
                raise ValueError(f"{str(given)[:40]!r} is not a model's name")
        out["model"] = m
    if v.get("home") is not None:
        out["home"] = clean_target(v["home"], "home")
    return out


def clean_rule(v, figs, taken=()):
    _known(v, ("id", "when", "who", "act", "to", "beats", "answer", "off", "now"), "a rule")
    rid = v.get("id")
    if rid is None:
        rid = next(f"r{n}" for n in range(1, 999) if f"r{n}" not in taken)
    if not isinstance(rid, str) or not _ID.match(rid):
        raise ValueError("a rule's id is made of small letters, digits, - and _ (24 at most)")
    who = v.get("who", next(iter(figs), None))
    if not isinstance(who, str) or who not in figs:
        raise ValueError(f"who: there is no figure {str(who)[:24]!r} in this scene; there are: {', '.join(figs) or 'none'}")
    can = acts.of(figs[who]["kind"])
    act = _choice(v.get("act"), tuple(can), f"what the {figs[who]['kind']} can do")
    a = acts.ALL[act]
    out = dict(id=rid, when=moments.clean(v.get("when", dict(on="bars", every=4))), who=who, act=act, beats=_num(v.get("beats"), 0.5, 64.0, "beats", a.beats),
               answer=_choice(v.get("answer", "own"), ANSWERS, "answer"))
    if a.target:
        out["to"] = clean_target(v.get("to", dict(kind=a.likes[0])))
    for k in ("off", "now"):
        if v.get(k) is not None:
            if not isinstance(v[k], bool):
                raise ValueError(f"{k} is true or false")
            if v[k]:
                out[k] = True
    return out


def clean(raw):
    _known(raw, ("v", "name", "seed", "figures", "rules"), "a scene")
    if len(json.dumps(raw, default=str)) > MOST_BYTES:
        raise ValueError("this scene is too large")
    if raw.get("v", VERSION) != VERSION:
        raise ValueError("this scene was made by a newer EntheoLoom")
    F, R = raw.get("figures", []), raw.get("rules", [])
    if not isinstance(F, list) or not isinstance(R, list):
        raise ValueError("figures and rules are lists")
    if len(F) > MOST_FIGURES or len(R) > MOST_RULES:
        raise ValueError(f"a scene has at most {MOST_FIGURES} figures and {MOST_RULES} rules")
    seed = raw.get("seed", 1)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 1 << 31:
        raise ValueError("seed is a whole number from 0")
    figs, rules = {}, {}
    for f in F:
        f = clean_figure(f, figs)
        if f["id"] in figs:
            raise ValueError(f"two figures have the id {f['id']!r}")
        figs[f["id"]] = f
    for r in R:
        r = clean_rule(r, figs, rules)
        if r["id"] in rules:
            raise ValueError(f"two rules have the id {r['id']!r}")
        rules[r["id"]] = r
    for r in rules.values():
        after = r["when"].get("rule")
        if after is not None and (after not in rules or after == r["id"]):
            raise ValueError(f"rule {r['id']} waits for a rule that is not there: {after!r}")
    return dict(v=VERSION, name=words_of_name(raw.get("name", "New scene"), "a scene's name"), seed=seed, figures=list(figs.values()), rules=list(rules.values()))


def figure_name(f):
    return f.get("name") or (f["model"].replace("_", " ") if f.get("model") else figures.ALL[f["kind"]].label.lower())


def target_words(t):
    if t.get("name"):
        return t["name"]
    w = KIND_WORDS[t["kind"]]
    return dict(any=("an " if w[0] in "aeiou" else "a ") + w, largest=f"the biggest {w}", next=f"the next {w}", nearest=f"the nearest {w}", same=f"the same {w}")[t["pick"]]


def beats_words(b):
    n = b / 4
    if n >= 1 and n == int(n):
        return "1 bar" if n == 1 else f"{n:g} bars"
    return "1 beat" if b == 1 else f"{b:g} beats"


def sentence(scene, r):
    f = next(f for f in scene["figures"] if f["id"] == r["who"])
    a = acts.ALL[r["act"]]
    does = a.words
    if figures.ALL[f["kind"]].many:                                    # "two hands knock on", not "knocks on"
        verb, _, rest = does.partition(" ")
        does = (verb[:-2] if verb.endswith("sses") else verb[:-1]) + (" " + rest if rest else "")
    out = [("when", moments.words(r["when"], scene)), ("", " "), ("who", ("" if f.get("name") else "the ") + figure_name(f)), ("", " "), ("act", does)]
    if a.target:
        out += [("", " "), ("to", target_words(r["to"]))]
    out += [("", " for "), ("beats", beats_words(r["beats"]))]
    if a.touches:
        said = ANSWER_WORDS[r["answer"]]
        out += [("", ", and "), ("answer", said if a.target else said.replace("over it", "over the wall").replace("it ", "the wall "))]
    return out + [("", ".")]


def text(scene, r):
    return "".join(w for _, w in sentence(scene, r))


def _scene(name, figs, *rules):
    keys = ("when", "who", "act", "to", "beats", "answer")
    return dict(name=name, figures=figs, rules=[{k: v for k, v in zip(keys, r) if v is not None} for r in rules])


_leaf, _any = dict(kind="leaf"), dict(kind="any")
READY = dict(
    peekaboo=_scene("Somebody in the leaves", [dict(kind="fairy")], (dict(on="bars", every=2), "fairy", "peek", _leaf, 6, "tremble"), (dict(on="drop"), "fairy", "whirl", dict(kind="plant", pick="largest"), 6, "sparks"),
                    (dict(on="sometimes", every=6), "fairy", "wave", None, 4, "none")),
    knock=_scene("Who knocks?", [dict(kind="wisp", hue=0.55)], (dict(on="bars", every=4), "wisp", "knock", dict(kind="wall", pick="largest"), 4, "ripple"),
                 (dict(on="after", rule="r1"), "wisp", "hide", _any, 4, "none")),
    visit=_scene("A visit", [dict(kind="fairy", id="fairy"), dict(kind="wisp", id="wisp")], (dict(on="bars", every=8), "fairy", "land", dict(kind="ledge"), 12, "glow"),
                 (dict(on="after", rule="r1"), "fairy", "peek", _leaf, 6, "tremble"), (dict(on="bars", every=4), "wisp", "circle", dict(kind="any"), 8, "none"), (dict(on="quiet"), "fairy", "sleep", dict(kind="ledge"), 24, "glow")),
    hands=_scene("Curious hands (trial)", [dict(kind="hands")], (dict(on="bars", every=4), "hands", "knock", dict(kind="wall"), 8, "ripple"), (dict(on="after", rule="r1"), "hands", "stroke", _leaf, 8, "tremble"),
                 (dict(on="sometimes", every=6), "hands", "drum", dict(kind="ledge"), 8, "glow"), (dict(on="drop"), "hands", "cast", None, 4, "ripple")),
    greeting=_scene("Good evening (trial)", [dict(kind="hand"), dict(kind="fairy")], (dict(on="start"), "hand", "wave", None, 6, None), (dict(on="bars", every=8), "hand", "wave", None, 6, None), (dict(on="bars", every=4), "fairy", "peek", _leaf, 6, "tremble")),
    lanterns=_scene("Three lights", [dict(kind="wisp", id="one", hue=0.08), dict(kind="wisp", id="two", hue=0.45, size=0.8), dict(kind="wisp", id="three", hue=0.78, size=0.65)], (dict(on="bars", every=2), "one", "fly", _any, 4, "none"),
                    (dict(on="after", rule="r1"), "two", "fly", _any, 4, "none"), (dict(on="after", rule="r2"), "three", "fly", _any, 4, "none"), (dict(on="loud"), "one", "circle", dict(kind="any", pick="largest"), 8, "none")),
)
