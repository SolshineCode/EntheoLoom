"""Plain sentences become rules: "make a fairy hide behind the big plant whenever the bass drops". The other way round is scene.sentence, and what it writes is read back as the same rule.

    say(text, scene, names, models) -> a new, checked scene: a rule for each sentence, and the figures they need       names: the things of the room; models: the 3D models there are
    NotUnderstood (a ValueError) says which words were not understood and what can be said

No model is asked, so it is the same every time and works without a network. An AI helper writes sentences like these too: then it need not know the form of a scene."""
import copy
import re

from ..mapping.things import _WORDS as THING_WORDS
from . import acts, figures, moments, scene as Sc

NUMBERS = dict(a=1, one=1, two=2, other=2, second=2, three=3, third=3, four=4, fourth=4, five=5, six=6, seven=7, eight=8, eighth=8, twelve=12, sixteen=16)
_N = r"(\d+|" + "|".join(NUMBERS) + r")"
# more ways to say an act than its own words. The longest that fits counts
MORE = dict(
    peek=("peek out from behind", "peek from behind", "peeks from behind", "peek behind", "peep out from behind", "look out from behind", "looks out from behind", "peek over", "peek", "peeks"),
    hide=("hide behind", "hide in", "hides in", "hide", "hides", "disappear behind", "disappears behind"),
    fly=("fly to", "flies to", "fly over to", "flies over to", "go to", "goes to", "move to", "moves to", "visit", "visits"),
    land=("sit down on", "sit on", "sits on", "land on", "lands on", "perch on", "perches on", "sit", "sits"),
    circle=("fly round", "fly around", "flies around", "circle round", "circle around", "circles around", "circle", "circles", "dance around", "dances around", "dance round", "dances round"),
    knock=("knock on", "knock at", "knocks at", "knock", "knocks", "tap on", "taps on", "bump against", "bumps against"),
    push=("push out of", "come out of", "comes out of", "break out of", "breaks out of", "emerge from", "emerges from", "appear from", "appears from"),
    through=("break through onto the next scene from", "break through", "breaks through", "breaks through onto the next scene", "bring the next scene", "brings the next scene"),
    look=("look at us", "looks at us", "look at the audience", "look at me", "looks at me", "look at people", "looks at people", "look at the crowd", "looks at the crowd"),
    gone=("vanish", "vanishes", "go away", "goes away", "disappear", "disappears"),
    wave=("wave at us", "waves at us", "wave at the audience", "waves at the audience", "wave", "waves", "greet the audience", "greets the audience"),
    sleep=("fall asleep on", "sleep on", "sleeps on", "go to sleep on", "goes to sleep on", "fall asleep", "falls asleep", "sleep", "sleeps"),
    stroke=("stroke", "caress", "caresses", "pluck", "plucks"), press=("press a palm on", "press on", "presses on", "presses against", "press against", "lays itself on", "lay a hand on", "lays a hand on"), drum=("drum on", "drum", "drums"),
    pinch=("pull a line out of", "pull a line of light out of", "pulls a line of light out of", "pinch", "pinches"), draw=("draw light on", "draw a line on", "draws a line on", "draw on", "draws on", "paint on", "paints on"),
    hold=("hold", "holds", "takes hold of", "take hold of"), throw=("throw a ball of light past", "throw a ball past", "throws a ball past", "throw a ball at", "throws a ball at", "throw light at", "throws light at"),
    cast=("cast light", "cast a spell", "casts a spell", "casts", "cast"),
    whirl=("whirl up from", "whirl round", "whirls round", "whirl", "whirls", "spiral up from", "spirals up from"),
)
FIGURES = dict(fairy=("fairies",), wisp=("light", "little light", "small light", "glow", "firefly", "wisps", "lights"), model=("model",), hands=("hands", "a pair of hands", "both hands", "pair of hands"), hand=("neon hand",))
ANSWERS = ((r"(?:the )?(?:ripples?|rings?|waves?)(?: run(?:s)?(?: over it| over the \w+| out)?| spread)?|it ripples", "ripple"), (r"(?:it |the \w+ )?(?:trembles?|shakes?|shivers?|quivers?)", "tremble"), (r"(?:it |the \w+ )?(?:glows?|lights? up|shines?)", "glow"),
           (r"(?:sparks?|sparkles?)(?: fly| flies| jump)?|it (?:sparks|sparkles)", "sparks"), (r"nothing(?: else)?(?: happens)?|no answer", "none"), (r"(?:it|the \w+) answers(?: in its own way)?", "own"))
PICK = dict(big="largest", bigger="largest", biggest="largest", large="largest", largest="largest", next="next", nearest="nearest", closest="nearest", same="same", every="next", each="next")
SMALL = frozenset("the a an any some another its their this that of to let make have please little and should shall may will then it she he they her him them".split())


class NotUnderstood(ValueError):
    pass


def _num(w):
    return int(w) if w.isdigit() else NUMBERS[w]


def _when(s, scene):
    """(when or None, what is left of the sentence)."""
    q = "[“\"']"
    found = (
        (rf"only when i (?:tell it(?: to)?|say so)", lambda m: dict(on="told")),
        (rf"after rule (\d+)", lambda m: dict(on="after", rule=_nth(scene, int(m[1])))),
        (rf"(?:when(?:ever)? |each time |if )?i press (?:the )?(?:key )?(\d)|on key (\d)", lambda m: dict(on="key", key=m[1] or m[2])),
        (rf"(?:when(?:ever)? )?my (?:(left|right) )?hand shows (?:{q}([a-z_ ]+)[”\"']|(any gesture))", lambda m: dict(on="gesture", gesture=(m[2] or "any").replace(" ", "_"), hand=m[1] or "any")),
        (rf"(?:when(?:ever)? |if )?i (?:open my (?:(left|right) )?hand|show my (?:(left|right) )?palm)", lambda m: dict(on="gesture", gesture="open", hand=m[1] or m[2] or "any")),
        (rf"(?:when(?:ever)? |if )?i (?:make a|close my) fist", lambda m: dict(on="gesture", gesture="fist", hand="any")),
        (rf"(?:when(?:ever)? |if )?i (point|pinch)(?: at it| my fingers)?", lambda m: dict(on="gesture", gesture=m[1], hand="any")),
        (rf"now and then(?:,? about every {_N} bars?)?|sometimes|from time to time|once in a while|occasionally", lambda m: dict(on="sometimes", every=_num(m[1]) if m[1] else 4)),
        (rf"nearly every bar", lambda m: dict(on="sometimes", every=1)),
        (rf"(?:when(?:ever)? |every time |each time |on |at )?(?:the )?(?:bass|beat|music|it) drops?|(?:on|at|with) (?:the |each |every )?(?:bass )?drop|(?:when(?:ever)? )?the drop comes", lambda m: dict(on="drop")),
        (rf"(?:when(?:ever)? |if )?(?:it|the music) (?:gets|is|becomes) (?:loud|louder|strong|wild)", lambda m: dict(on="loud")),
        (rf"(?:when(?:ever)? |if )?(?:it|the music) (?:gets|is|becomes) (?:quiet|quieter|calm|calmer|soft|softer)|in (?:the )?(?:quiet|calm) (?:parts|places)", lambda m: dict(on="quiet")),
        (rf"on one (kick|snare) in (\d+)", lambda m: dict(on=m[1], every=int(m[2]))),
        (rf"(?:on|with|at) (?:each|every|the) (?:{_N} )?(kick|snare)(?: drum)?s?|(?:each|every) (?:{_N} )?(kick|snare)s?", lambda m: dict(on=m[2] or m[4], every=_num(m[1] or m[3] or "1"))),
        (rf"(?:on |at )?(?:each|every) (?:{_N} )?(beat|bar|phrase)s?", lambda m: dict(on=m[2] + "s", every=_num(m[1]) if m[1] else 1)),
        (rf"(?:on|with) the (beat|bar|phrase)", lambda m: dict(on=m[1] + "s", every=1)),
        (rf"at the (?:start|beginning)|first(?: of all)?|when it (?:starts|begins)", lambda m: dict(on="start")),
    )
    for pattern, make in found:
        m = re.search(r"\b(?:" + pattern + r")(?!\w)", s)
        if m:
            return make(m), (s[:m.start()] + " " + s[m.end():])
    return None, s


def _nth(scene, n):
    if not 1 <= n <= len(scene["rules"]):
        raise NotUnderstood(f"there is no rule {n} yet")
    return scene["rules"][n - 1]["id"]


def _words(s):
    return re.findall(r"[\w'-]+", s)


def _find(s, phrases):
    """(place, end, what) of the longest phrase in s, as whole words; None."""
    best = None
    for p, what in phrases:
        m = re.search(r"(?<![\w-])" + re.escape(p) + r"(?![\w-])", s)
        if m and (best is None or (m.end() - m.start(), -m.start()) > (best[1] - best[0], -best[0])):
            best = (m.start(), m.end(), what)
    return best


def _target(s, names):
    """A target from the words after the act, and the words nobody used."""
    exact = _find(s, [(n.lower(), n) for n in names])
    words = [w for w in _words(s) if w not in SMALL]
    pick = next((PICK[w] for w in words if w in PICK), None)
    kinds = []
    for k, w in Sc.KIND_WORDS.items():
        kinds += [(x, k) for x in {w, w + "s", w + "es", k, *THING_WORDS.get(k, ()), *(y + "s" for y in THING_WORDS.get(k, ()))}]
    kinds += [("things", "any"), ("something", "any"), ("anything", "any"), ("walls", "wall"), ("objects", "thing")]
    kind = _find(s, kinds)
    used = set()
    long_ = lambda f: f[1] - f[0]
    plain = exact is not None and re.search(r"\b(?:an?|any|another|some)\s+$", s[:exact[0]]) is not None      # "a pot" is any pot, also where one thing is called Pot
    if exact is not None and (kind is None or long_(exact) > long_(kind) or long_(exact) == long_(kind) and not pick and not plain):
        used |= set(_words(exact[2].lower()))
        out = dict(kind=kind[2] if kind else "any", pick="any", name=exact[2])
    elif kind is not None:
        used |= set(_words(s[kind[0]:kind[1]]))
        out = dict(kind=kind[2], pick=pick or "any")
    else:
        out = dict(kind="any", pick=pick) if pick else None
    return out, [w for w in words if w not in used and w not in PICK and w not in SMALL]


def _who(s, scene, models):
    """(the figure's id, the words that named it) from the words before the act; adds the figure when it is a new one."""
    F = scene["figures"]
    mine = _find(s, [(Sc.figure_name(f).lower(), f["id"]) for f in F] + [(f["id"], f["id"]) for f in F])
    more = re.search(r"\b(another|a second|a third|one more|a new)\b", s)
    kinds = [(w, (k, "")) for k, f in figures.ALL.items() if not f.model for w in (k, k + "s", f.label.lower(), *FIGURES.get(k, ()))] + [(m.replace("_", " "), ("model", m)) for m in models] + [(m, ("model", m)) for m in models]
    kind = _find(s, kinds)
    if mine is not None and not more:
        return mine[2], s[mine[0]:mine[1]]
    if kind is not None:
        k, m = kind[2]
        old = next((f["id"] for f in F if f["kind"] == k and (not m or f.get("model") == m)), None)
        if old is not None and not more:
            return old, s[kind[0]:kind[1]]
        f = Sc.clean_figure(dict(kind=k, **(dict(model=m) if m else {})), [x["id"] for x in F])
        F.append(f)
        return f["id"], s[kind[0]:kind[1]]
    if F and not [w for w in _words(s) if w not in SMALL]:
        return F[-1]["id"], ""                                         # "peek out from behind a leaf": whoever is there
    return None, ""


def _beats(s):
    m = re.search(rf"\bfor (?:about )?{_N} (beat|bar|phrase)s?\b", s)
    return (None, s) if m is None else (_num(m[1]) * dict(beat=1, bar=4, phrase=16)[m[2]], s[:m.start()] + " " + s[m.end():])


def _answer(s):
    for pattern, a in ANSWERS:
        m = re.search(rf"(?:,\s*)?(?:\b(?:and|so that|while|with)\s+)(?:{pattern})\s*$", s)
        if m:
            return a, s[:m.start()]
    return None, s


HUES = dict(red=0.0, orange=0.08, yellow=0.14, green=0.35, turquoise=0.48, cyan=0.5, blue=0.6, violet=0.75, purple=0.77, pink=0.9)
SIZES = dict(tiny=0.5, smaller=0.7, larger=1.6, bigger=1.6, large=1.6, big=1.6, huge=2.4)
_FILL = frozenset("is are be becomes become turns turn more very bit little there comes appears after when".split())


def _like(words, f):
    """Colours and sizes said of a figure: takes them, gives the words that are left."""
    left = []
    for w in words:
        if w in HUES:
            f["hue"] = HUES[w]
        elif w in SIZES:
            f["size"] = min(max(f["size"] * SIZES[w] if w.endswith("er") else SIZES[w], 0.3), 4.0)
        else:
            left.append(w)
    return left


def _after(s, scene):
    """"after the knocking", "after that": the last rule that does it."""
    m = re.search(r"\b(?:after (?:that|this)|afterwards)\b|\bafter (?:the |her |his |its |their )?([a-z]+)ing\b(?: (?:is |has )?(?:over|finished|done|ended))?", s)
    if not m or not scene["rules"]:
        return None, s
    stem = m[1]
    for r in reversed(scene["rules"]):
        verbs = {p.split()[0] for p in (acts.ALL[r["act"]].label.lower(), *MORE.get(r["act"], ()))}
        if stem is None or any(v.startswith(stem) or stem.startswith(v.rstrip("e")) for v in verbs):
            return dict(on="after", rule=r["id"]), s[:m.start()] + " " + s[m.end():]
    return None, s


def _unknown(words):
    if words:
        raise NotUnderstood(f"I do not understand \u201c{' '.join(words)}\u201d here. Say who does what with which thing, and when")


def _one(text, scene, names, models):
    s = " " + " ".join(text.lower().replace("’", "'").split()) + " "
    then = re.match(r"\s*(?:and )?then\b", s) is not None and bool(scene["rules"])
    when, s = _after(s, scene)
    if when is None:
        when, s = _when(s, scene)
    beats, s = _beats(s)
    answer, s = _answer(s.strip(" ,."))
    known = [(p, k) for k, a in acts.ALL.items() for p in {a.words, a.label.lower(), *MORE.get(k, ())}]
    hit = _find(s, known)
    if hit is None:
        who, said = _who(s, scene, models)
        f = next((f for f in scene["figures"] if f["id"] == who), None)
        rest = [w for w in _words(s.replace(said, " ", 1)) if w not in SMALL and w not in _FILL]
        if f is not None and when is None and any(w in HUES or w in SIZES for w in rest):       # "the fairy is larger and blue"
            return _unknown(_like(rest, f))
        some = acts.of(f["kind"]).values() if f is not None else [acts.ALL[k] for k in ("peek", "hide", "fly", "land", "knock")]
        raise NotUnderstood("What shall it do? For example: " + ", ".join([a.label.lower() for a in some if not a.group][:8]))
    who, said = _who(s[:hit[0]], scene, models)
    if who is None:
        strange = " ".join(w for w in _words(s[:hit[0]]) if w not in SMALL)
        raise NotUnderstood((f"“{strange}” is no figure I know. " if strange else "Who shall do it? ") + "There are: " + ", ".join([f.label.lower() for f in figures.ALL.values() if not f.model] + [m.replace("_", " ") for m in models[:6]]))
    _unknown(_like([w for w in _words(s[:hit[0]].replace(said, " ", 1)) if w not in SMALL and w not in _FILL], next(f for f in scene["figures"] if f["id"] == who)))
    act, kind = hit[2], next(f["kind"] for f in scene["figures"] if f["id"] == who)
    can = acts.of(kind)
    if act not in can:
        raise NotUnderstood(f"the {figures.ALL[kind].label.lower()} cannot {acts.ALL[act].label.lower()}; it can: " + _list(can.values()))
    rule = dict(when=when or (dict(on="after", rule=scene["rules"][-1]["id"]) if then else dict(on="bars", every=4)), who=who, act=act)
    if acts.ALL[act].target:
        to, left = _target(s[hit[1]:], names)
        if to is None:
            if left:
                raise NotUnderstood(f"“{' '.join(left)}” is no thing I know. There are: " + ", ".join(list(names)[:8] or sorted(set(Sc.KIND_WORDS.values()))))
            to = dict(kind=acts.ALL[act].likes[0])
        _unknown([w for w in left if w not in _FILL])
        rule["to"] = to
    else:
        _unknown([w for w in _words(s[hit[1]:]) if w not in SMALL and w not in _FILL and w not in ("us", "me", "audience")])
    if beats is not None:
        rule["beats"] = beats
    if answer is not None:
        rule["answer"] = answer
    scene["rules"].append(Sc.clean_rule(rule, {f["id"]: f for f in scene["figures"]}, [r["id"] for r in scene["rules"]]))


def say(text, scene, names=(), models=()):
    if not isinstance(text, str) or not 0 < len(text) <= 1000:
        raise NotUnderstood("say it in 1 to 1000 letters")
    out = copy.deepcopy(scene)
    parts = [p for p in re.split(r"[.;!\n]+|,?\s+(?=(?:and )?then\s)", text) if re.search(r"\w", p)]
    if not parts:
        raise NotUnderstood("say who shall do what, and when")
    for p in parts:
        _one(p, out, list(names), list(models))
    return Sc.clean(out)


def _list(some):
    """Labels in a row; of a group that begins alike the beginning only once: hold the mudra gyan / prana / ..."""
    out = [a.label.lower() for a in some if not a.group]
    for g in dict.fromkeys(a.group for a in some if a.group):
        mine = [a.label.lower() for a in some if a.group == g]
        out.append(" / ".join([mine[0]] + [x.rsplit(" ", 1)[1] for x in mine[1:]]))
    return ", ".join(out)


def manual():
    """What can be said, in one page: for the tools of AI helpers, made from the program itself."""
    fig = "; ".join(f"{f.label.lower()} ({f.says}; can: {_list(acts.of(k).values())})" for k, f in figures.ALL.items())
    return ("A scene is some figures and rules. A rule is one sentence: WHEN the WHO DOES WHAT to WHICH THING for HOW LONG, and the ANSWER of the thing. Example: \"When the bass drops the fairy hides behind the biggest plant for 2 bars, and it trembles.\"\n"
            f"FIGURES: {fig}. A 3D model is named by its name.\n"
            "WHEN: every beat | every 4 bars | every phrase | on each kick | on each snare | when the bass drops | when it gets loud | when it gets quiet | now and then | at the start | when I press 3 | when I open my hand / make a fist / point / pinch | after rule 2 | only when I tell it to | "
            "a sentence that begins with \"then\" follows the one before. Without it: every 4 bars.\n"
            "WHICH THING: a leaf | the biggest plant | the next pot | the nearest wall | the same leaf | a thing's own name from the room. A kind works in every room, a name only where it is.\n"
            "SIZE AND COLOUR: a big blue fairy waves | the fairy is smaller and pink.\n"
            "HOW LONG: for 6 beats | for 2 bars. ANSWER: and it trembles | and ripples run over it | and it glows | and sparks fly | and nothing else happens. Both can be left out.")
