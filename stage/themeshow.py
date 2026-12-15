"""Theme show: a stated theme ("Human Evolution") becomes a storyboard of chapters that steers the Full show
(DESIGN.md "Theme show").

Pure Python: no GL, no threads, no model calls of its own. Nothing here sends a command to the Stage by itself:

- `clean_brief` checks what was asked for (the theme's words, how many chapters, how long).
- `index` lists what there is to show: the library's clips and the 3D models, each with the words that describe it
  (tags, name, a model's sidecar) and where it comes from (title, source, licence).
- `plan_rules` makes the storyboard by rule from data (stage/themes.json: the words that belong to a theme word, the
  order they come in when the theme tells a story, the styles of a show's chapters). The same brief, library and seed
  always give the same plan.
- `plan_with` lets a small model help where it can be trusted: it is only ever asked to pick ONE entry from a short
  numbered list (which of these words fits the theme, which comes next). What it picks is checked; anything else is
  ignored, and with nothing usable the rule planner's plan is used and the plan says so.
- `clean_plan` checks a whole plan, whoever wrote it (the planners above, an agent, a hand in the panel): every item
  must be in the index, every style and length one of the allowed ones. A plan holds no commands.
- `build` turns a checked plan into the ordinary placing commands for EMPTY cells of the grid (a chapter gets a
  column: a clip behind, a 3D model in front, so that model following model becomes a 3D morph).
- `ThemeRun` is the chapter clock while the Full show plays it: which chapter is on, when the next comes (by bars, or
  with the music's drops), skip, hold, reorder. What it gives the Full show is a direction (style, favoured words,
  the chapter's columns): the Full show still chooses, cues and launches every scene itself.
- `credits` writes the credit lines of what a plan shows, with the licence of each and a plain note when something
  may not be used commercially.
"""
import json
import math
from pathlib import Path

STYLES = ("calm", "flow", "peak")              # (stage.showpilot.STYLES)
CHAPTERS = (3, 8)                              # a storyboard has this many chapters
CHAPTER_BARS = (8, 16, 32, 64)                 # a chapter lasts one of these (whole phrases)
ADVANCE = ("bars", "energy")
PLANNERS = ("rules", "model", "agent", "hand", "unknown")
THEME_MAX = 80                                 # characters of a theme
TITLE_MAX = 48
TAGS_MAX = 6                                   # favoured words per chapter
ITEMS_MAX = 3                                  # things a chapter shows: one 3D model at most, the rest clips
MODEL_PICKS = 6                                # words a model may pick for a theme
VOCAB_MAX = 30                                 # words a model is shown at once (a page of the library's words)
VOCAB_ALL = 120                                # words of the library a model is asked about in all (the most used)
MODEL_ROUNDS = 2                               # times each page is shown (one pick a page each time)
MODEL_ASKS = 20                                # questions to a model for one storyboard, at most
PICK_WEIGHT = 0.5                              # a word a model picked counts this much (the theme's own 2, the data's 1)
ENERGY_MIN_SHARE = 0.5                         # advance "energy": a drop moves on once this share of the chapter has played
ENERGY_MAX_SHARE = 2.0                         # ... and without a drop the chapter ends after this many times its length
NEUTRAL = frozenset("a an and are as at be by for from in into is it of on or our the their to with your my we me new old "
                    "one two three show story journey video music".split())

_DATA = None


def data():
    """stage/themes.json, read once."""
    global _DATA
    if _DATA is None:
        _DATA = json.loads((Path(__file__).with_name("themes.json")).read_text("utf-8"))
    return _DATA


def words_of(*texts):
    """The words of some texts: lower case, letters and digits only, in order, each once. (Splitting, not judging.)"""
    out, seen = [], set()
    for t in texts:
        for part in (t if isinstance(t, (list, tuple, set, frozenset)) else [t]):
            if not isinstance(part, str):
                continue
            word = []
            for ch in part.lower() + " ":
                if ch.isalnum():
                    word.append(ch)
                elif word:
                    w = "".join(word)[:24]
                    word = []
                    if w not in seen:
                        seen.add(w)
                        out.append(w)
    return out


# ---------------------------------------------------------------- what was asked for
def clean_brief(b):
    """A theme brief, checked: {theme, chapters, chapter_bars, advance, seed}. `theme` is required (a short text);
    the rest have defaults. Raises ValueError naming what is wrong."""
    if isinstance(b, str):
        b = dict(theme=b)
    if not isinstance(b, dict):
        raise ValueError("theme: a brief is a text or {theme, chapters?, chapter_bars?, advance?}")
    theme = b.get("theme")
    if not isinstance(theme, str) or not words_of(theme):
        raise ValueError("theme: say the theme in a few words")
    theme = " ".join("".join(ch if ch.isprintable() else " " for ch in theme).split())[:THEME_MAX]
    n = b.get("chapters", 5)
    if isinstance(n, bool) or not isinstance(n, int) or not CHAPTERS[0] <= n <= CHAPTERS[1]:
        raise ValueError(f"theme: chapters must be a whole number from {CHAPTERS[0]} to {CHAPTERS[1]}")
    bars = b.get("chapter_bars", 16)
    if isinstance(bars, bool) or bars not in CHAPTER_BARS:
        raise ValueError("theme: chapter_bars must be one of " + ", ".join(str(x) for x in CHAPTER_BARS))
    adv = b.get("advance", "bars")
    if adv not in ADVANCE:
        raise ValueError("theme: advance must be bars or energy")
    seed = b.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 31:
        raise ValueError("theme: seed must be a whole number")
    return dict(theme=theme, chapters=n, chapter_bars=int(bars), advance=adv, seed=seed)


# ---------------------------------------------------------------- what there is to show
FREE_LICENCES = frozenset(("cc0", "cc0 universal", "public domain", "cc by", "cc by sa", "ccby", "cc pdm", "pdm"))


def commercial_ok(licence, flag=None):
    """May something with this licence be used commercially? `flag` (a sidecar's own `commercial: true/false`) wins.
    False when the text says non-commercial (NC) anywhere. True ONLY when the whole text, without version numbers, is
    one of a few plainly free licence names (FREE_LICENCES): "CC0", "CC BY 4.0", "Public Domain". None for everything
    else: a sentence about a licence ("not CC0: keep private") is not a licence name, and is never read as free."""
    if isinstance(flag, bool):
        return flag
    if not isinstance(licence, str) or not licence.strip():
        return None
    if "?" in licence:
        return None
    w = words_of(licence)
    if "nc" in w or "noncommercial" in w or ("non" in w and "commercial" in w):
        return False
    parts = "".join(ch if ch.isalpha() or ch.isdigit() else " " for ch in licence.lower()).split()
    name = " ".join(x for x in parts if not x.isdigit())
    return True if name in FREE_LICENCES else None


def index(library=(), models=()):
    """Everything a storyboard may use, by id: {id: {id, kind: "clip" | "model", name, words, title, source, licence,
    commercial}}. `library`: the library's rows ({id, name, tags, missing?}); `models`: [{name, title?, tags?,
    themes?, source?, license?, commercial?, credit?}] (a model's file name without .glb, and what its sidecar says).
    Missing clips are left out."""
    out = {}
    for r in library or ():
        if not isinstance(r, dict) or not isinstance(r.get("id"), str) or r.get("missing"):
            continue
        cid = r["id"]
        if cid.startswith("model:"):
            continue
        name = r.get("name") if isinstance(r.get("name"), str) else cid
        out[cid] = dict(id=cid, kind="clip", name=name[:80], words=words_of(r.get("tags") or (), name),
                        title=name[:80], source=_text(r.get("source")), licence=_text(r.get("license") or r.get("licence")),
                        commercial=commercial_ok(r.get("license") or r.get("licence"), r.get("commercial")))
    for m in models or ():
        if not isinstance(m, dict) or not isinstance(m.get("name"), str) or not m["name"]:
            continue
        cid = "model:" + m["name"]
        title = _text(m.get("title")) or m["name"].replace("_", " ")
        lic = m.get("license") or m.get("licence")
        out[cid] = dict(id=cid, kind="model", name=m["name"][:80],
                        words=words_of(m.get("tags") or (), m.get("themes") or (), m["name"], title),
                        title=title[:120], source=_text(m.get("source") or m.get("credit")), licence=_text(lic),
                        commercial=commercial_ok(lic, m.get("commercial")))
    return out


def _text(v):
    return " ".join(v.split())[:160] if isinstance(v, str) and v.strip() else None


def vocabulary(idx, limit=VOCAB_MAX):
    """The words of the index, the most used first (then by alphabet), without the neutral ones: [(word, how many
    things carry it)]."""
    count = {}
    for it in idx.values():
        for w in it["words"]:
            if w not in NEUTRAL and len(w) > 1 and not w.isdigit():
                count[w] = count.get(w, 0) + 1
    return sorted(count.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]


# ---------------------------------------------------------------- the storyboard, by rule
def theme_words(theme):
    """(the theme's own words, the words related to them by stage/themes.json, the story order or None)."""
    own = [w for w in words_of(theme) if w not in NEUTRAL]
    rel, seq = [], None
    d = data()
    for w in own:
        for r in d["related"].get(w, ()):
            if r not in rel and r not in own:
                rel.append(r)
        if seq is None and w in d["sequence"]:
            seq = list(d["sequence"][w])
    return own, rel, seq


def _arc(n):
    arcs = data()["arcs"]
    return list(arcs.get(str(n)) or (["calm"] + ["flow"] * (n - 2) + ["calm"]))


def _score(it, own, rel, extra=()):
    w = set(it["words"])
    return 2 * len(w & set(own)) + len(w & set(rel)) + PICK_WEIGHT * len(w & set(extra))


def _rank(seq, it):
    """Where a thing stands in the story's order: the latest of its words that the order knows (a skull that is also
    an "animal" belongs with the skulls)."""
    if not seq:
        return None
    at = [seq.index(w) for w in it["words"] if w in seq]
    return max(at) if at else None


def _plan(brief, idx, own, rel, seq, planner, notes, extra=()):
    n, seed = brief["chapters"], brief["seed"]
    scored = sorted(((_score(it, own, rel, extra), it) for it in idx.values()), key=lambda si: (-si[0], si[1]["id"]))
    on = [it for s, it in scored if s > 0]
    off = [it for s, it in scored if s == 0]
    models = [it for it in on if it["kind"] == "model"]
    clips = [it for it in on if it["kind"] == "clip"]
    fillers = 0
    if not on:
        notes.append("nothing in the library or the models carries a word of this theme: the chapters are made of "
                     "what there is, and are not on the theme")
    # the story's order: by the data's sequence where it knows the words, else as scored (best first), a seed turning ties
    def story(items):
        keyed = []
        for i, it in enumerate(items):
            r = _rank(seq, it)
            keyed.append(((0, r) if r is not None else (1, i), _tie(seed, it["id"]), it))
        return [it for _, _, it in sorted(keyed, key=lambda k: (k[0], k[1]))]
    # more than the chapters can show: the ones that fit the theme best are kept (they are in that order already)
    models, clips = story(models[:n]), story(clips[:n])
    spare_m = [it for it in off if it["kind"] == "model"]
    spare_c = [it for it in off if it["kind"] == "clip"]
    spare_m.sort(key=lambda it: _tie(seed, it["id"]))
    spare_c.sort(key=lambda it: _tie(seed, it["id"]))
    arc = _arc(n)
    chapters = []
    for k in range(n):
        items = []
        m = _take(models, k, n)
        if m is not None:
            items.append(dict(id=m["id"], kind="model", role="front"))
        c = _take(clips, k, n)
        if c is None and m is None and spare_c:
            c = spare_c[k % len(spare_c)]                      # a filler, only where the chapter would be empty (a model
            #                                                    alone on black is more on the theme than a stray clip)
            fillers += 1
            filler_c = True
        else:
            filler_c = False
        if c is not None:
            items.append(dict(id=c["id"], kind="clip", role="back", **({"filler": True} if filler_c else {})))
        if not items and spare_m:
            m = spare_m[k % len(spare_m)]
            items.append(dict(id=m["id"], kind="model", role="front", filler=True))
            fillers += 1
        if not items:
            continue
        shown = [idx[i["id"]] for i in items if not i.get("filler")] or [idx[i["id"]] for i in items]
        tags = [w for w in own + rel + list(extra) if any(w in it["words"] for it in shown)][:TAGS_MAX]
        lead = shown[0]
        chapters.append(dict(title=_title(k, lead, tags), style=arc[k], tags=tags or lead["words"][:TAGS_MAX],
                             bars=brief["chapter_bars"], items=items))
    if not chapters:
        raise ValueError("theme: there is nothing to show: put clips in the library or 3D models in the models folder")
    if len(chapters) < n:
        notes.append(f"{len(chapters)} chapters, not {n}: there is not more to show")
    if on and len(on) < n:
        notes.append(f"only {len(on)} of the things in the library and the models carry a word of this theme: chapters repeat them")
    if fillers:
        notes.append(f"{fillers} of the things shown do not carry a word of the theme (marked filler)")
    matched = sum(1 for ch in chapters for i in ch["items"] if not i.get("filler"))
    return dict(version=1, theme=brief["theme"], planner=planner, seed=seed, advance=brief["advance"],
                words=dict(own=own, related=[w for w in rel + list(extra) if any(w in it["words"] for it in on)][:24]),
                chapters=chapters, matched=matched if on else 0, fillers=fillers, notes=notes)


def _tie(seed, text):
    """A steady number for a text and a seed (no random module: the same everywhere, every run)."""
    h = 2166136261 ^ (seed * 16777619 & 0xFFFFFFFF)
    for ch in text:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h


def _take(items, k, n):
    """The item of chapter k of n when `items` (in story order) are spread over the chapters: with fewer items than
    chapters each is held for a stretch of chapters, with more the story steps through them evenly."""
    if not items:
        return None
    if len(items) >= n:
        return items[(k * (len(items) - 1)) // max(n - 1, 1)] if n > 1 else items[0]
    return items[min(k * len(items) // n, len(items) - 1)]


def _title(k, lead, tags):
    name = lead["title"] if lead["kind"] == "model" else (tags[0] if tags else lead["title"])
    return f"{k + 1}. {name}"[:TITLE_MAX]


def plan_rules(brief, idx):
    """The storyboard by rule (see the module's text). Returns a plan (see clean_plan). Raises ValueError when there is
    nothing at all to show."""
    brief = clean_brief(brief)
    own, rel, seq = theme_words(brief["theme"])
    return clean_plan(_plan(brief, idx, own, rel, seq, "rules", []), idx)


# ---------------------------------------------------------------- the storyboard, with a model that picks from lists
def plan_with(chooser, brief, idx, picks=MODEL_PICKS):
    """The storyboard with a model's help. `chooser(question, options) -> int | None` is asked to pick ONE of a short
    list (`options`: texts; the answer is the index of one, anything else counts as "none"). Three kinds of question:

    1. which ONE of these words of the library fits the theme (a page of at most VOCAB_MAX words and "none of these";
       every page MODEL_ROUNDS times, without what it has picked, up to `picks` words). Words the theme already has
       (its own, and those stage/themes.json relates to it) are not asked about;
    2. for each word it picked: does it belong to the theme, yes or no (a word it does not confirm is dropped);
    3. only when the data has no story order for the theme: which of its words comes first, and next.

    Its words are ADDED to the data's, at less weight (PICK_WEIGHT): where the data knows a theme, the data leads, and
    a model fills in what the data does not know. With no usable word the rule planner's plan is returned and its
    notes say that the model gave nothing. At most MODEL_ASKS questions.
    Returns (plan, asked): `asked` is the list of {question, options, answer, used} for the record."""
    brief = clean_brief(brief)
    own, rel, seq = theme_words(brief["theme"])
    known = set(own) | set(rel)
    vocab = [w for w, _ in vocabulary(idx, VOCAB_ALL) if w not in known]
    pages = [vocab[i:i + VOCAB_MAX] for i in range(0, len(vocab), VOCAB_MAX)]
    asked, chosen = [], []

    def ask(question, options):
        if len(asked) >= MODEL_ASKS:
            return None
        try:
            a = chooser(question, list(options))
        except Exception as ex:                       # a model that fails is a model that gave nothing
            asked.append(dict(question=question, options=list(options), answer=f"{type(ex).__name__}", used=False))
            return None
        ok = isinstance(a, int) and not isinstance(a, bool) and 0 <= a < len(options)
        asked.append(dict(question=question, options=list(options), answer=a if isinstance(a, (int, str, type(None))) else str(a)[:40], used=ok))
        return a if ok else None

    for _ in range(MODEL_ROUNDS):
        for page in pages:
            left = [w for w in page if w not in chosen]
            if not left or len(chosen) >= max(0, int(picks)):
                continue
            opts = left + ["none of these"]
            a = ask(f"A light show has the theme \"{brief['theme']}\". Which ONE of these words fits the theme best?", opts)
            if a is not None and a != len(opts) - 1:
                chosen.append(left[a])
    kept = [w for w in chosen
            if ask(f"Does the word \"{w}\" belong in a light show with the theme \"{brief['theme']}\"?", ["yes, it belongs", "no, it does not"]) == 0]
    if not kept:
        plan = plan_rules(brief, idx)
        plan["notes"] = ["the model picked nothing usable: this is the rule planner's storyboard"] + plan["notes"]
        return plan, asked
    notes = ["words added by the model: " + ", ".join(kept)]
    if seq is None and len(kept) > 1:
        order, rest = [], list(kept)
        while len(rest) > 1:
            a = ask(f"The show \"{brief['theme']}\" tells a story from its beginning to its end. Which of these comes "
                    f"{'FIRST' if not order else 'NEXT'}?", rest)
            if a is None:
                break
            order.append(rest.pop(a))
        seq = order + rest
    plan = clean_plan(_plan(brief, idx, own, rel, seq, "model", notes, extra=kept), idx)
    return plan, asked


# ---------------------------------------------------------------- a plan, checked
def clean_plan(plan, idx):
    """A storyboard, checked against the index. Returns the clean plan: {version, theme, planner, seed, advance,
    words, chapters: [{title, style, tags, bars, items: [{id, kind, role, filler?}]}], matched, fillers, notes}.
    Raises ValueError naming what is wrong: a thing that is not in the library or the models, a style or a length that
    is not allowed, more than one 3D model in a chapter. A plan holds no commands and no file paths."""
    if not isinstance(plan, dict):
        raise ValueError("theme: a plan is an object with a theme and chapters")
    brief = clean_brief(dict(theme=plan.get("theme"), advance=plan.get("advance", "bars"), seed=plan.get("seed", 0)))
    chs = plan.get("chapters")
    if not isinstance(chs, list) or not 1 <= len(chs) <= CHAPTERS[1]:
        raise ValueError(f"theme: a plan has 1 to {CHAPTERS[1]} chapters")
    out = []
    for k, ch in enumerate(chs):
        if not isinstance(ch, dict):
            raise ValueError(f"theme: chapter {k + 1} is not an object")
        style = ch.get("style", "flow")
        if style not in STYLES:
            raise ValueError(f"theme: chapter {k + 1}: style must be one of " + ", ".join(STYLES))
        bars = ch.get("bars", 16)
        if isinstance(bars, bool) or bars not in CHAPTER_BARS:
            raise ValueError(f"theme: chapter {k + 1}: bars must be one of " + ", ".join(str(x) for x in CHAPTER_BARS))
        items, seen, n_models = [], set(), 0
        raw = ch.get("items")
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"theme: chapter {k + 1} shows nothing")
        for it in raw[:ITEMS_MAX + 2]:
            cid = it.get("id") if isinstance(it, dict) else it
            if not isinstance(cid, str) or cid not in idx:
                raise ValueError(f"theme: chapter {k + 1}: {str(cid)[:60]!r} is not in the library or the models")
            if cid in seen:
                continue
            seen.add(cid)
            kind = idx[cid]["kind"]
            n_models += kind == "model"
            row = dict(id=cid, kind=kind, role="front" if kind == "model" else "back")
            if isinstance(it, dict) and it.get("filler") is True:
                row["filler"] = True
            items.append(row)
        if n_models > 1:
            raise ValueError(f"theme: chapter {k + 1} has more than one 3D model (one chapter, one model: the next "
                             "chapter's model is what it morphs into)")
        if len(items) > ITEMS_MAX:
            raise ValueError(f"theme: chapter {k + 1} shows more than {ITEMS_MAX} things")
        title = ch.get("title")
        title = " ".join("".join(c if c.isprintable() else " " for c in title).split())[:TITLE_MAX] if isinstance(title, str) and title.strip() \
            else f"{k + 1}. {idx[items[0]['id']]['title']}"[:TITLE_MAX]
        tags = words_of(ch.get("tags") or ())[:TAGS_MAX]
        out.append(dict(title=title, style=style, tags=tags, bars=int(bars), items=items))
    planner = plan.get("planner") if plan.get("planner") in PLANNERS else "hand"
    words = plan.get("words") if isinstance(plan.get("words"), dict) else {}
    notes = [" ".join(str(x).split())[:200] for x in (plan.get("notes") or ()) if isinstance(x, str)][:8]
    fillers = sum(1 for ch in out for i in ch["items"] if i.get("filler"))
    return dict(version=1, theme=brief["theme"], planner=planner, seed=brief["seed"], advance=brief["advance"],
                words=dict(own=words_of(words.get("own") or ())[:12], related=words_of(words.get("related") or ())[:24]),
                chapters=out, matched=sum(len(ch["items"]) for ch in out) - fillers, fillers=fillers, notes=notes)


def fit_length(plan, seconds, bpm, bar_beats=4):
    """The plan with every chapter's length set so the whole lasts about `seconds` at `bpm` (for a recording of a fixed
    length): the largest allowed length that still fits, the same for every chapter. Returns (plan, bars in all,
    seconds they take). Raises ValueError when even the shortest chapters do not fit."""
    n = len(plan["chapters"])
    bar_s = 60.0 / float(bpm) * float(bar_beats)
    if not (math.isfinite(bar_s) and bar_s > 0 and isinstance(seconds, (int, float)) and seconds > 0):
        raise ValueError("theme: a recording needs a length in seconds and a tempo")
    fits = [b for b in CHAPTER_BARS if n * b * bar_s <= float(seconds) + 0.5 * bar_s]
    if not fits:
        raise ValueError(f"theme: {n} chapters of {CHAPTER_BARS[0]} bars take {n * CHAPTER_BARS[0] * bar_s:.0f} s at "
                         f"{float(bpm):.0f} bpm: record longer, or plan fewer chapters")
    bars = max(fits)
    out = dict(plan, chapters=[dict(ch, bars=bars) for ch in plan["chapters"]])
    return out, n * bars, n * bars * bar_s


# ---------------------------------------------------------------- into the grid
def build(plan, grid):
    """The placing commands that put a plan's chapters into the grid, and where each chapter then lies.
    `grid`: {deck, columns, layers: [layer numbers the show may use, lowest first], cells: {(layer, column): clip id}}.
    Only EMPTY cells are written: a chapter whose things already lie in one column uses that column; otherwise it
    takes the first column that is empty on the layers it needs. The clip goes on the lowest layer, the 3D model on the
    next one up (so a model follows a model on the same layer and the Full show morphs it). Returns (commands,
    columns: one column number or None per chapter, notes)."""
    deck = int(grid.get("deck") or 0)
    ncols = int(grid.get("columns") or 0)
    layers = [int(l) for l in (grid.get("layers") or ())]
    cells = {(int(l), int(c)): v for (l, c), v in (grid.get("cells") or {}).items()}
    cmds, cols, notes = [], [], []
    if not layers:
        return [], [None] * len(plan["chapters"]), ["no layer the show may use: nothing was placed"]
    back = layers[0]
    front = layers[1] if len(layers) > 1 else layers[0]
    one_layer = len(layers) < 2
    used = set()
    for k, ch in enumerate(plan["chapters"]):
        want = {}
        for it in ch["items"]:
            lay = front if it["kind"] == "model" else back
            if lay not in want:                                  # (one layer only: the model wins, the clip is left out)
                want[lay] = it
            elif it["kind"] == "model":
                want[lay] = it
        if one_layer and len(ch["items"]) > 1 and not any("one layer" in n for n in notes):
            notes.append("the show may use one layer only: a chapter shows its 3D model, or its clip, not both")
        col = next((c for c in range(ncols) if c not in used and all(cells.get((l, c)) == it["id"] for l, it in want.items())), None)
        if col is None:
            col = next((c for c in range(ncols) if c not in used and all((l, c) not in cells for l in want)), None)
            if col is None:
                cols.append(None)
                continue
            for l, it in sorted(want.items()):
                if it["kind"] == "model":
                    cmds.append(dict(cmd="slot_from_model", deck=deck, layer=l, column=col, model=it["id"][len("model:"):]))
                else:
                    cmds.append(dict(cmd="slot_from_library", deck=deck, layer=l, column=col, clip_id=it["id"]))
                cells[(l, col)] = it["id"]
        used.add(col)
        cols.append(col)
    missing = sum(1 for c in cols if c is None)
    if missing:
        notes.append(f"the grid has room for {len(cols) - missing} of {len(cols)} chapters: empty some columns on the "
                     "show's layers, and plan again")
    return cmds, cols, notes


# ---------------------------------------------------------------- the chapter clock
class ThemeRun:
    """Which chapter is on while the Full show plays a plan. `tick(bar, drop)` once per frame returns the direction
    for the Full show when it changed (else None): {chapter, of, title, style, tags, columns}. A chapter's direction is
    given one bar BEFORE its line, because the Full show cues a scene during the last bar before it launches it."""

    def __init__(self, plan, columns, loop=False):
        self.plan, self.loop = plan, bool(loop)
        self.columns = list(columns)
        self.order = [k for k, c in enumerate(self.columns) if c is not None]
        self.at = 0                    # position in `order`
        self.hold = False
        self.done = not self.order
        self._start = None             # the bar this chapter's time counts from
        self._told = None
        self._bar = 0

    def direction(self):
        if not self.order:
            return None
        k = self.order[min(self.at, len(self.order) - 1)]
        ch = self.plan["chapters"][k]
        return dict(chapter=k, of=len(self.plan["chapters"]), title=ch["title"], style=ch["style"], tags=list(ch["tags"]),
                    columns=[self.columns[k]])

    def tick(self, bar, drop=False):
        bar = int(bar)
        if self._start is None or bar < self._bar - 1:          # the first frame, or the beat went back: count anew
            self._start = bar
        self._bar = bar
        if self.order and not self.done and not self.hold:
            ch = self.plan["chapters"][self.order[self.at]]
            played = bar - self._start
            if self.plan["advance"] == "energy":
                due = (drop and played >= ch["bars"] * ENERGY_MIN_SHARE) or played >= ch["bars"] * ENERGY_MAX_SHARE - 1
            else:
                due = played >= ch["bars"] - 1
            if due:
                self._step(+1, bar + 1)
        d = self.direction()
        key = (d["chapter"], tuple(d["columns"])) if d else None
        if key != self._told:
            self._told = key
            return d
        return None

    def idle(self, bar):
        """A bar in which the show does not play (the Full show is off or paused): the chapter's time does not run."""
        bar = int(bar)
        if self._start is not None and bar > self._bar:
            self._start += bar - self._bar
        self._bar = bar

    def _step(self, by, start):
        nxt = self.at + by
        if nxt >= len(self.order):
            if self.loop:
                nxt = 0
            else:
                self.done = True                               # the last chapter stays on
                return
        self.at = max(0, nxt)
        self._start = start

    def skip(self, by=1):
        """To the next (or with -1 the previous) chapter now: the Full show brings it on its next line."""
        if not self.order:
            return
        self.done = False
        self._step(1 if by >= 0 else -1, self._bar)

    def set_hold(self, on):
        """Stay on this chapter until released (its time then counts from the release)."""
        on = bool(on)
        if self.hold and not on:
            self._start = self._bar
        self.hold = on

    def reorder(self, order):
        """Play the chapters in this order (chapter numbers from 0; each once; those left out are not played). The
        chapter that is on stays on."""
        ok = [k for k in order if isinstance(k, int) and not isinstance(k, bool) and 0 <= k < len(self.columns)]
        if len(set(ok)) != len(ok) or len(ok) != len(order) or not ok:
            raise ValueError("theme: order must name chapters by number, each once")
        ok = [k for k in ok if self.columns[k] is not None]
        if not ok:
            raise ValueError("theme: none of these chapters is in the grid")
        now = self.order[min(self.at, len(self.order) - 1)] if self.order else None
        self.order = ok
        self.at = ok.index(now) if now in ok else 0
        self.done = False

    def packet(self):
        d = self.direction()
        left = None
        if d is not None and self._start is not None and not self.done and not self.hold:
            left = max(0, self.plan["chapters"][d["chapter"]]["bars"] - (self._bar - self._start))
        return dict(chapter=d["chapter"] if d else None, of=len(self.plan["chapters"]), title=d["title"] if d else None,
                    order=list(self.order), hold=self.hold, done=self.done, bars_left=left)


# ---------------------------------------------------------------- credits
def credits(plan, idx, music=None):
    """The credit lines of what a plan shows, in the order it is shown, each thing once: [text]. A thing whose licence
    forbids commercial use is said so, and then the last line says it of the whole: a video made with it is
    non-commercial too. `music`: a credit line for the sound, or None."""
    lines, seen, nc, unknown = [], set(), False, 0
    for ch in plan["chapters"]:
        for it in ch["items"]:
            if it["id"] in seen or it["id"] not in idx:
                continue
            seen.add(it["id"])
            e = idx[it["id"]]
            line = e["title"]
            if e["source"]:
                line += f" ({e['source']})"
            if e["licence"]:
                line += f". {e['licence']}"
            if e["commercial"] is False:
                if not (commercial_ok(e["licence"]) is False and len(e["licence"]) > 24):    # (a sentence that says so itself)
                    line += ", non-commercial use only"
                nc = True
            elif e["commercial"] is None:
                unknown += 1
            lines.append(line)
    if music:
        m = " ".join(str(music).split())[:200]
        lines.append("Music: " + m)
        if commercial_ok(m) is False:
            nc = True
    lines.append("Made with EntheoLoom.")
    if nc:
        lines.append("Parts of this are licensed for non-commercial use only: so is this video.")
    if unknown:
        lines.append(f"{unknown} of the things shown have no licence that is plainly a free one: check before you publish.")
    return lines
