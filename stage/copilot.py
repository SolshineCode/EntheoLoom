"""Co-pilot: proposals in PREVIEW (DESIGN.md "Co-pilot (proposals in PREVIEW)").

Pure Python, no GL, no threads. While it is on, once per phrase (every `every_bars` bars, in the last bar before the line)
the co-pilot proposes the next look and cues it, so it shows in PREVIEW exactly like a cue the operator made. The operator
takes it with the ordinary GO, or keeps playing and lets it expire: after `expire_bars` bars its cue is taken back.

Rules (each has a test):
- It only ever cues: `cue_column`, `cue_cell`, `cue_only` and `uncue`. Never GO, never LIVE, never master or BLACKOUT, and
  never a library clip placed into the grid.
- It never overwrites a cue it did not make. When the operator (or anything else) has something cued, the proposal is a
  "ghost": shown on the PREVIEW monitor's bar as text only; it is cued for real only once the operator's cue is gone and no
  launch is waiting, and then it is chosen afresh for what plays by then.
- It never proposes what already plays, and never cues an idea with no clip in it (that cue would stop every layer).
- A late AI pick is checked against the grid and what plays at the moment it arrives, and waits while a launch is pending.
- A beat that jumps backwards (resync, MIDI Start, Link join) moves the phrase grid, the expiry and the AI time-out with it.
- It takes back only its own cue: when the transport's cue is still exactly what it cued (`fingerprint`). Once the operator
  changes that cue in any way, the cue is theirs (`edited`) and the co-pilot lets go of it.
- Scene choice is the Full show's (`ShowPilot.candidates` on a pilot of its own that is never switched on, so the energy
  model, the history and the seeded choice are the same), or the AI's pick among the pilot's best few (`source: "ai"`), or
  the pilot steered by an AI direction (`source: "both"`), or a small model on this computer picking among the pilot's
  best few (`source: "local"`, stage.localmodel). The local model is only ever shown ideas that are cues to PREVIEW (each
  option carries `kinds`, the commands it would send), and when it is asked is decided here, never by the model. `look`
  lets it glance at a small still of the output now and then (off unless switched on); `describe` adds a few words on
  each idea's clips to its line, made once from the clip's thumbnail and cached beside it (stage.clipdesc; off unless
  switched on).
- Adapting: three ignored proposals in a row (skipped or expired) double the interval (up to 32 bars); one taken puts it back.

The engine owns the transport: it calls `tick` once per frame with the transport's state, applies the commands it returns
at once, then calls `placed(cue)` so the co-pilot can remember the cue it made; and it calls `went(cue)` just before a GO.
"""
import math

from . import showpilot as _sp

EVERY_BARS = (4, 8, 16, 32)
EXPIRE_BARS = (2, 4, 8, 16)
SOURCES = ("pilot", "ai", "both", "local")
CONFIG_KEYS = ("on", "every_bars", "source", "expire_bars", "look", "describe")
_SKIP_KEYS = ("cmd", "g", "adjust", "target")
EMITS = frozenset(("cue_column", "cue_cell", "cue_only", "uncue"))
ADAPT_AFTER = 3                  # ignored proposals in a row before the interval doubles
EVERY_MAX = 32
AI_OPTIONS = 4                   # choices the AI picks from
DIRECTION_EVERY = 4              # "both": a new direction on the first proposal and every this many after it
AVOID = 4                        # skipped / expired ideas the next choices stay away from
LABEL_MAX, WHY_MAX = 80, 140


def _num(v, default=0.0):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else default


def clean_config(c):
    """The fields of a `copilot` command, checked. `on` is required; the rest keep their value when left out."""
    if not isinstance(c, dict):
        raise ValueError("copilot: not a command")
    for k in c:
        if k not in CONFIG_KEYS and k not in _SKIP_KEYS:
            raise ValueError(f"copilot: unknown field {str(k)[:32]!r}")
    if not isinstance(c.get("on"), bool):
        raise ValueError("copilot: on must be true or false")
    out = dict(on=c["on"])
    for k in CONFIG_KEYS[1:]:
        if k in c:
            out[k] = clean_field(k, c[k])
    return out


def clean_field(key, v):
    if key == "on":
        if not isinstance(v, bool):
            raise ValueError("copilot: on must be true or false")
        return v
    if key == "source":
        if v not in SOURCES:
            raise ValueError("copilot: source must be one of " + ", ".join(SOURCES))
        return v
    if key in ("look", "describe"):
        if not isinstance(v, bool):
            raise ValueError(f"copilot: {key} must be true or false")
        return v
    if key in ("every_bars", "expire_bars"):
        allowed = EVERY_BARS if key == "every_bars" else EXPIRE_BARS
        if isinstance(v, bool) or not isinstance(v, int) or v not in allowed:
            raise ValueError(f"copilot: {key} must be one of " + ", ".join(str(a) for a in allowed))
        return v
    raise ValueError(f"copilot: unknown field {str(key)[:32]!r}")


def fingerprint(cue):
    """What is cued, from a transport state (`{cued: {"<layer>": [deck, column]}, cued_stops: [layer]}`), as a hashable
    value. ((), ()) when nothing is cued."""
    cue = cue if isinstance(cue, dict) else {}
    cued = []
    for k, v in (cue.get("cued") or {}).items():
        try:
            cued.append((int(k), tuple(int(x) for x in v)))
        except (TypeError, ValueError):
            continue
    stops = []
    for x in cue.get("cued_stops") or ():
        try:
            stops.append(int(x))
        except (TypeError, ValueError):
            continue
    return tuple(sorted(cued)), tuple(sorted(stops))


EMPTY = ((), ())


def withdraw_cmds(fp):
    """`uncue` for every layer in a fingerprint (never `cancel`, which would also drop launches and NEXT edits)."""
    layers = sorted({l for l, _ in fp[0]} | set(fp[1]))
    return [dict(cmd="uncue", layer=l) for l in layers]


def clean_pick(answer, n):
    """The AI's pick `{pick: 1..n, why}` -> (index 0..n-1, why text) or None."""
    if not isinstance(answer, dict):
        return None
    p = answer.get("pick")
    if isinstance(p, str) and p.strip().isdigit():
        p = int(p.strip())
    if isinstance(p, bool) or not isinstance(p, int) or not 1 <= p <= n:
        return None
    why = answer.get("why")
    why = " ".join(why.split())[:WHY_MAX] if isinstance(why, str) else ""
    why = "".join(ch for ch in why if ch.isprintable())
    return p - 1, why


def _names(s):
    out = {}
    for row in s.get("cells") or ():
        try:
            out[(int(row[0]), int(row[1]))] = row[3] if len(row) > 3 and isinstance(row[3], str) and row[3] else None
        except (TypeError, ValueError, IndexError):
            continue
    return out


def clip_ids_for(choice, s):
    """The library ids of the clips in a choice's cells (for their descriptions), in its order; unknown cells left out."""
    ids = {}
    for row in s.get("cells") or ():
        try:
            ids[(int(row[0]), int(row[1]))] = row[2]
        except (TypeError, ValueError, IndexError):
            continue
    return [str(ids[(int(l), int(c))]) for l, c in choice.get("cells") or () if ids.get((int(l), int(c))) is not None]


def label_for(choice, s):
    """Short words for a choice: "Column 3: Fire, Neon" or "Fire + Waves"."""
    names = _names(s)
    picked = [names.get((l, c)) or f"layer {l + 1} clip {c + 1}" for l, c in choice["cells"]]
    shown = ", ".join(picked[:2]) + (f" +{len(picked) - 2}" if len(picked) > 2 else "")
    if choice["key"][0] == "col":
        text = f"Column {choice['key'][1] + 1}: {shown}" if shown else f"Column {choice['key'][1] + 1}"
    else:
        text = " + ".join(picked[:2]) + (f" +{len(picked) - 2}" if len(picked) > 2 else "")
    return text[:LABEL_MAX]


def why_for(choice, phase, energy, drop=False):
    """Plain words for why the pilot chose it."""
    bits = []
    if drop:
        bits.append("a drop: something that contrasts")
    elif phase in ("build", "break", "calm", "groove"):
        bits.append({"build": "the music is building", "break": "a break in the music", "calm": "quiet music",
                     "groove": "the groove is steady"}[phase])
    if choice.get("fit", 0) >= 0.8:
        bits.append(f"matches the energy ({energy:.2f})")
    elif choice.get("energy", 0.5) > energy:
        bits.append("lifts the energy")
    else:
        bits.append("brings the energy down")
    if choice.get("coherence") is not None and choice["coherence"] >= 0.4 and not drop:
        bits.append("sits well with what plays")
    if choice.get("favoured"):
        bits.append("the AI's mood: " + ", ".join(choice["favoured"][:3]))
    return "; ".join(bits)[:WHY_MAX]


class CoPilot:
    """See the module docstring. Proposal states: "cued" (in PREVIEW: GO takes it), "ghost" (the operator's cue stays; text
    only), and "placing" for the moment between `tick` and `placed`."""

    def __init__(self, seed=0):
        self.brain = _sp.ShowPilot(seed=seed)            # never switched on: its energy model and scene choice only
        self.on, self.every_bars, self.source, self.expire_bars = False, 8, "pilot", 4
        self.look = False                                # source "local": the model may look at a still of the output
        self.describe = False                            # source "local": its menu lines carry the clips' descriptions
        self.taken = self.skipped = self.expired = self.edited = self.nexts = 0
        self.streak = 0
        self.proposal = None
        self.note = "off"
        self._ids = 0
        self._reset_run()

    def _reset_run(self):
        self.proposal, self._due, self._drop, self._next_bar = None, False, False, None
        self._avoid = []
        self._beat, self._bb, self._bar = 0.0, 4.0, 0
        self._ai_wait, self._ai_answer, self._want_ai = None, None, None
        self._dir_out, self._made = False, 0
        self.streak = 0
        self.brain._reset_run()

    # ---------------------------------------------------------------- settings
    def configure(self, c, cue=None):
        """A `copilot` command (ValueError, nothing changed, for a bad field). Returns the commands to apply: switching it
        off takes back its own cue, if it is still exactly what it cued."""
        clean = clean_config(c)
        for k in CONFIG_KEYS[1:]:
            if k in clean:
                if k == "every_bars" and clean[k] != self.every_bars:
                    self._next_bar = None                    # re-plan on the new grid
                setattr(self, k, clean[k])
        if self.source != "both":
            self.brain.steer(None)
        out = []
        if clean["on"] and not self.on:
            self._reset_run()
            self.on, self.note = True, "the first idea comes on the next bar line"
        elif not clean["on"] and self.on:
            out = self._withdraw(cue)
            self.on, self.proposal, self.note = False, None, "off"
            self._ai_wait = self._want_ai = None
        return out

    def drop(self, why="dropped"):
        """Forget the proposal without touching anything (a show was loaded: the cue is gone with it)."""
        self.proposal, self._ai_wait = None, None
        if self.on:
            self.note = why

    def effective_every(self):
        return min(EVERY_MAX, self.every_bars * 2 ** (self.streak // ADAPT_AFTER))

    # ---------------------------------------------------------------- the AI hook
    def wants_ai(self):
        """A context when the co-pilot would like the AI: {ask: "pick", options: [...], ...} or {ask: "direction", ...}."""
        w, self._want_ai = self._want_ai, None
        return w

    def set_ai(self, answer):
        """The AI's answer (from any request), or None when there is none (no hook, the Assistant is off, it failed)."""
        self._ai_answer = (answer,)

    # ---------------------------------------------------------------- live packet
    def packet(self):
        p = self.proposal
        prop = None
        if self.on and p is not None and p["state"] in ("cued", "ghost"):
            prop = dict(id=p["id"], label=p["label"], why=p["why"], column=p["key"][1] if p["key"][0] == "col" else None,
                        cells=[list(x) for x in p["cells"]], made_by=p["made_by"], state=p["state"],
                        expires_in_bars=round(max(0.0, (p["expires"] - self._beat) / self._bb), 2))
        nxt = None
        if self.on and self._next_bar is not None:
            nxt = round(max(0.0, (self._next_bar * self._bb - self._beat) / self._bb), 2)
        return dict(on=self.on, every_bars=self.every_bars, source=self.source, expire_bars=self.expire_bars, look=self.look,
                    describe=self.describe,
                    effective_every_bars=self.effective_every(), proposal=prop, thinking=bool(self.on and self._ai_wait),
                    next_in_bars=nxt, taken=self.taken, skipped=self.skipped, expired=self.expired, edited=self.edited,
                    nexts=self.nexts, ignored=self.skipped + self.expired, note=self.note)

    # ---------------------------------------------------------------- per frame
    def tick(self, beat, bar_beats, audio, state, cue, full_show=False):
        """One frame. `state` as for the Full show (a dict, or a function returning one, called only when needed), `cue`
        the transport's state (cued, cued_stops, pending). `full_show`: the Full show is playing (not paused): the
        co-pilot waits. Returns the commands to apply now; call `placed(cue)` after applying them."""
        if not self.on:
            return []
        f = self.brain.feed(beat, bar_beats, audio)
        gone = self._beat - _num(beat)                       # beats the clock went back, when it did
        self._beat, self._bb, self._bar = _num(beat), self.brain._bar_beats, f["bar"]
        bar, ev = f["bar"], f["ev"]
        if f["back"]:                                        # a new time line: the grid, the expiry and the AI time-out move with it
            self._next_bar = None
            if self.proposal is not None:
                self.proposal["expires"] -= gone
            if self._ai_wait is not None:
                self._ai_wait["bar"] = bar
        fp = fingerprint(cue)
        pending = bool(isinstance(cue, dict) and cue.get("pending"))
        st = None

        def get_state():
            nonlocal st
            if st is None:
                st = state() if callable(state) else state
                st = st if isinstance(st, dict) else {}
            return st

        out = []
        p = self.proposal
        if full_show:
            if p is not None:
                out += self._withdraw(cue)
                self.proposal = None
            self._ai_wait, self._next_bar, self._due = None, None, False
            self.note = "waiting: the Full show is playing"
            return out
        # 1. is the cued proposal still the co-pilot's own?
        if p is not None and p["state"] == "cued" and fp != p["fp"]:
            self.proposal = p = None
            if fp == EMPTY:
                self.skipped += 1
                self.streak += 1
                self.note = "you cleared the idea"
            else:
                self.edited += 1
                self.note = "you changed the cue: it is yours now"
        # 2. expiry
        if p is not None and self._beat >= p["expires"]:
            out += self._withdraw(cue)
            self._ignored(p, "expired")
            p = None
        # 3. a ghost waits for the operator's cue to go
        if p is not None and p["state"] == "ghost" and fp == EMPTY and not pending:
            self.proposal = p = None
            self._due = True
        # 4. the grid: the last bar before every phrase line (the first idea comes on the next bar line)
        every = self.effective_every()
        if self._next_bar is None:
            self._next_bar = bar + 1 if self._made == 0 else self._line_after(bar, every)
        if bar >= self._next_bar:
            self._due = True
            self._next_bar = self._line_after(bar, every)
        if ev is not None and ev.get("drop") and p is None and not self._ai_wait:
            self._due, self._drop = True, True
        # 5. an AI answer (a pick is held while a launch waits: it is checked against what plays once that has landed)
        held = pending and self._ai_wait is not None
        if self._ai_answer is not None and not held:
            ans, self._ai_answer = self._ai_answer[0], None
            out += self._answer(ans, get_state(), fp, pending)
        if self._ai_wait is not None and not held and bar - self._ai_wait["bar"] >= max(2, every):
            self._ai_wait = None
            out += self._make(get_state(), fp, ai_failed="the AI did not answer in time: the pilot's idea")
        # 6. a new idea when one is due
        if self._due and self._ai_wait is None:
            if pending:
                self.note = "waiting for the launch to land"
            else:
                if p is not None:                                # the old idea was not taken: replaced by the new one
                    out += self._withdraw(cue)
                    self._ignored(p, "expired")
                    fp = EMPTY if p["state"] == "cued" else fp
                out += self._make(get_state(), fp)
        return [c for c in out if c.get("cmd") in EMITS]

    def _line_after(self, bar, every):
        return ((bar + 1) // every + 1) * every - 1

    def _ignored(self, p, how):
        if how == "expired":
            self.expired += 1
        else:
            self.skipped += 1
        self.streak += 1
        self._avoid = (self._avoid + [p["key"]])[-AVOID:]
        self.proposal = None
        self.note = "not taken: " + ("it expired" if how == "expired" else "skipped")
        if self.streak and self.streak % ADAPT_AFTER == 0 and self.effective_every() > self.every_bars:
            self.note += f"; ideas now every {self.effective_every()} bars"

    def _withdraw(self, cue):
        """Take back the proposal's cue, only when the transport's cue is still exactly the one it made."""
        p = self.proposal
        if p is None or p["state"] != "cued" or cue is None or fingerprint(cue) != p["fp"]:
            return []
        return withdraw_cmds(p["fp"])

    # ---------------------------------------------------------------- making a proposal
    def _choices(self, s, drop=False, extra_avoid=()):
        """The pilot's choices for the grid as it is now, best first, without what already plays (never an idea)."""
        choices, _ = self.brain.candidates(s, drop, place=False, avoid=list(self._avoid) + list(extra_avoid))
        fresh = [c for c in choices if not c["playing"]]
        if choices and not fresh:
            self.brain.reason = "nothing new to suggest: the only choice already plays"
        return fresh

    def _make(self, s, fp, ai_failed=False, extra_avoid=()):
        """`ai_failed`: true, or the note that says why the pilot's own idea comes in place of the AI's."""
        drop, self._drop, self._due = self._drop, False, False
        if self.source in ("ai", "local") and not ai_failed:
            choices = self._choices(s, drop, extra_avoid)
            if not choices:
                self.note = self.brain.reason
                return []
            opts = choices[:AI_OPTIONS]
            local = self.source == "local"
            self._ai_wait = dict(bar=self._bar, options=opts, drop=drop, via="local" if local else "ai")
            self._want_ai = dict(ask="pick", via="local" if local else "ai", energy=round(self.brain.energy.energy, 3), phase=self.brain.energy.phase,
                                 options=[dict(n=i + 1, label=label_for(o, s), where=o["where"], energy=round(o["energy"], 2),
                                               kinds=sorted({str(c.get("cmd")) for c in o["cmds"]}), clip_ids=clip_ids_for(o, s))
                                          for i, o in enumerate(opts)],
                                 **{k: v for k, v in self.brain.direction_context().items() if k in ("playing_tags",)})
            self.note = "asking the local model for an idea" if local else "asking the AI for an idea"
            return []
        if self.source == "both" and not self._dir_out and self._made % DIRECTION_EVERY == 0:
            self._dir_out = True
            self._want_ai = dict(self.brain.direction_context(), ask="direction")
        choices = self._choices(s, drop, extra_avoid)
        if not choices:
            self.note = self.brain.reason
            return []
        made_by = "pilot+ai" if (self.source == "both" and self.brain._direction) else "pilot"
        note = ""
        if ai_failed:
            note = ai_failed if isinstance(ai_failed, str) else "the AI had no idea (is the Assistant switched on?): the pilot's idea"
        return self._propose(choices[0], s, fp, made_by, why_for(choices[0], self.brain.energy.phase, self.brain.energy.energy, drop), note)

    def _answer(self, ans, s, fp, pending):
        w = self._ai_wait
        if w is None:                                        # a direction ("both"), or a late pick
            self._dir_out = False
            if self.source == "both" and isinstance(ans, dict) and "pick" not in ans:
                self.brain.ai = True
                self.brain.steer(ans)
            return []
        self._ai_wait = None
        pick = clean_pick(ans, len(w["options"]))
        local = w.get("via") == "local"
        if pick is None:
            note = ans.get("note") if isinstance(ans, dict) else None
            if local:
                note = (" ".join(str(note).split())[:WHY_MAX] if isinstance(note, str) and note else "the local model gave no answer") + ": the pilot's idea"
            return self._make(s, fp, ai_failed=note if local else True)
        i, why = pick
        key = w["options"][i]["key"]                         # the answer may be bars late: the grid and what plays as they are now
        choice = next((c for c in self._choices(s, w["drop"]) if c["key"] == key), None)
        if choice is None:
            return self._make(s, fp, ai_failed=("the local model's" if local else "the AI's") + " pick is no longer there to take: the pilot's idea")
        return self._propose(choice, s, fp, "local" if local else "ai", why or why_for(choice, self.brain.energy.phase, self.brain.energy.energy, w["drop"]), "")

    def _propose(self, choice, s, fp, made_by, why, note):
        self._ids += 1
        self._made += 1
        p = dict(id=self._ids, key=choice["key"], cells=[tuple(x) for x in choice["cells"]], cmds=choice["cmds"],
                 label=label_for(choice, s), why=why, made_by=made_by, fp=None,
                 expires=self._beat + self.expire_bars * self._bb)
        self._due = False
        if fp != EMPTY:
            p["state"] = "ghost"                             # the operator's cue stays: shown as words only
            self.proposal = p
            self.note = note or "your cue stays: the idea waits"
            return []
        p["state"] = "placing"
        self.proposal = p
        self.note = note or "idea in PREVIEW: GO takes it"
        return [dict(c) for c in choice["cmds"]]

    def placed(self, cue):
        """Right after the commands of `tick` / `next_idea` were applied: remember the cue the proposal made. Returns
        commands to apply: a cue with no clip in it (its clips went meanwhile) would stop every layer on GO, so it is
        taken back (it is all the co-pilot's: an idea is only ever cued into an empty cue)."""
        p = self.proposal
        if p is None or p["state"] != "placing":
            return []
        fp = fingerprint(cue)
        if not fp[0]:
            self.proposal = None
            self.note = "the idea could not be cued" + (": its clips are gone" if fp[1] else "")
            return withdraw_cmds(fp)
        p["fp"], p["state"] = fp, "cued"
        return []

    # ---------------------------------------------------------------- the operator's answers
    def went(self, cue):
        """Just before a GO is applied: the proposal is taken when the cue is still exactly the one it made."""
        p = self.proposal
        if not self.on or p is None or p["state"] != "cued" or fingerprint(cue) != p["fp"]:
            return False
        self.taken += 1
        self.streak = 0
        self._avoid = []
        self.brain.shown(p["key"])
        self.proposal = None
        self.note = "taken: " + p["label"]
        return True

    def skip(self, cue):
        """Skip the idea: its cue is taken back (if it is still its own) and the next ones stay away from it."""
        p = self.proposal
        if not self.on or p is None:
            return []
        out = self._withdraw(cue)
        self._ignored(p, "skipped")
        self.note = "skipped" + (f"; ideas now every {self.effective_every()} bars" if self.effective_every() > self.every_bars else "")
        return out

    def next_idea(self, cue, state):
        """Another idea now, in place of the current one (from the pilot, also with the AI as source: an answer takes too
        long). Counted in `nexts`, not as ignored."""
        if not self.on:
            return []
        p = self.proposal
        out, fp = [], fingerprint(cue)
        extra = []
        if p is not None:
            out = self._withdraw(cue)
            if out:
                fp = EMPTY
            extra = [p["key"]]
            self._avoid = (self._avoid + [p["key"]])[-AVOID:]
            self.proposal = None
        self.nexts += 1
        self._ai_wait = None
        s = state() if callable(state) else state
        src, self.source = self.source, ("pilot" if self.source == "ai" else self.source)
        try:
            out += self._make(s if isinstance(s, dict) else {}, fp, extra_avoid=extra)
        finally:
            self.source = src
        return [c for c in out if c.get("cmd") in EMITS]
