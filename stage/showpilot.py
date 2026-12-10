"""Full show: an autopilot that plays the whole set by itself (DESIGN.md "Full show (show pilot)").

Pure Python, no GL, no threads. The engine calls `ShowPilot.tick(...)` once per frame while it is on and submits the
commands it returns through the ordinary command path (`Engine.submit(cmd, source="showpilot")`), so every command is
validated, undoable and safe exactly like the panel's. The pilot never touches the composition itself.

What it does, every frame:
- `EnergyModel` turns the sound (level and kick onsets, summed per beat) into a smoothed energy 0..1 and spots a
  build (energy rising for several bars), a break (kicks gone) and a drop (a sharp rise after a build, or the kicks
  coming back after a break).
- On the bar grid, every `scene_bars` bars, it changes the scene: it cues the next scene during the last bar of the
  current one and sends `go {unit: "bar"}`, so the launch lands exactly on the phrase line. A drop brings the change
  forward to the next bar line, with a bigger change.
- Scene choice: the performer's own columns when the deck has at least two filled ones; otherwise it composes a scene
  from single cells (`cue_only` + `cue_cell`), and when the deck is sparse it first places a library clip into an empty
  cell (`slot_from_library`). Candidates are scored by energy fit (tags and palette), coherence with what plays, the
  AI's favoured tags, and a history window that avoids repeats. A seeded generator breaks ties, so a run is repeatable.
- Between scenes the show breathes: one small `set` at most per beat on a playing layer's opacity (never below 0.6)
  or an effect's mix (never strobe, invert, threshold, solarize), never master, crossfade, macros or blackout.
- Any operator command pauses it (`paused_by_operator`); with `resume_after_bars` > 0 it resumes after that many bars
  without one.
"""
import collections
import colorsys
import math
import random
import re

STYLES = ("calm", "flow", "peak")
SCENE_BARS = (4, 8, 16, 32)
RESUME_BARS = (0, 8, 16, 32)
CONFIG_KEYS = ("on", "style", "scene_bars", "layers", "resume_after_bars", "ai")
_SKIP_KEYS = ("cmd", "g", "adjust", "target")
MAX_LAYER_INDEX = 63
HISTORY = 4                    # scenes remembered to avoid repeats
SPARSE_CELLS = 4               # fewer filled cells than this (on the layers it may use): place a library clip
MAX_PLACED = 16                # library clips placed into the grid per run, at most
AI_EVERY = 4                   # ask the AI for a direction every this many scenes (the first scene asks too)
EMITS = frozenset(("cue_column", "cue_cell", "cue_only", "uncue", "go", "set", "slot_from_library"))
FLASHY_FX = frozenset(("strobe", "invert", "threshold", "solarize"))
OPACITY_FLOOR = 0.6            # a breathing layer never fades below this
MIX_FLOOR = 0.3
STEP = {"calm": 0.02, "flow": 0.035, "peak": 0.05}          # largest move of one breathing step
BREATHE_EVERY = {"calm": 2, "flow": 1, "peak": 1}             # beats between breathing steps
TRANSITION = {"calm": dict(kind="fade", beats=4), "flow": dict(kind="fade", beats=2), "peak": dict(kind="fade", beats=1)}
DROP_TRANSITION = dict(kind="cut", beats=0)

_HIGH = frozenset("""fast strobe fire neon glitch intense tunnel laser lasers energy hard party bright vortex explosion speed
pulse rave techno drop lightning chaos spin storm electric beat rush flames sparks warp""".split())
_LOW = frozenset("""calm slow ambient soft water ocean waves wave plants fern kene gentle dream dreamy clouds cloud sky mist fog
still meditation nature breath breathing float floating night drift haze smoke garden forest""".split())


def _clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


def _num(v, default=0.0):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else default


# ---------------------------------------------------------------- config

def clean_config(c):
    """The fields of a `showpilot` command, checked. `on` is required; the rest are optional and keep their value when
    left out. Raises ValueError naming the first bad field."""
    if not isinstance(c, dict):
        raise ValueError("showpilot: not a command")
    for k in c:
        if k not in CONFIG_KEYS and k not in _SKIP_KEYS:
            raise ValueError(f"showpilot: unknown field {str(k)[:32]!r}")
    if not isinstance(c.get("on"), bool):
        raise ValueError("showpilot: on must be true or false")
    out = dict(on=c["on"])
    for k in CONFIG_KEYS[1:]:
        if k in c:
            out[k] = clean_field(k, c[k])
    return out


def clean_field(key, v):
    if key == "on" or key == "ai":
        if not isinstance(v, bool):
            raise ValueError(f"showpilot: {key} must be true or false")
        return v
    if key == "style":
        if v not in STYLES:
            raise ValueError("showpilot: style must be one of " + ", ".join(STYLES))
        return v
    if key in ("scene_bars", "resume_after_bars"):
        allowed = SCENE_BARS if key == "scene_bars" else RESUME_BARS
        if isinstance(v, bool) or not isinstance(v, int) or v not in allowed:
            raise ValueError(f"showpilot: {key} must be one of " + ", ".join(str(a) for a in allowed))
        return v
    if key == "layers":
        if v is None:
            return None
        if not isinstance(v, list) or not v or len(v) > MAX_LAYER_INDEX + 1:
            raise ValueError("showpilot: layers must be a list of layer numbers, or null for every layer")
        for i in v:
            if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i <= MAX_LAYER_INDEX:
                raise ValueError("showpilot: layers must be whole numbers from 0 to 63")
        return sorted(set(v))
    raise ValueError(f"showpilot: unknown field {str(key)[:32]!r}")


def clean_direction(d):
    """An AI direction, `{style?, mood?: [words], tags?: [words]}`, cleaned; None when nothing usable is in it."""
    if not isinstance(d, dict):
        return None
    out = {}
    if d.get("style") in STYLES:
        out["style"] = d["style"]
    for k in ("mood", "tags"):
        v = d.get(k)
        if isinstance(v, str):
            v = re.split(r"[,\s]+", v)
        if isinstance(v, (list, tuple)):
            words = []
            for w in v:
                if isinstance(w, str):
                    w = re.sub(r"[^a-z0-9_-]", "", w.lower())[:24]
                    if w and w not in words:
                        words.append(w)
            if words:
                out[k] = words[:8]
    return out or None


# ---------------------------------------------------------------- clips: energy and coherence from tags and palette

def _words(tags):
    out = set()
    for t in tags or ():
        if isinstance(t, str):
            out.update(w for w in re.split(r"[\s_\-/]+", t.lower()) if w)
    return out


def _hsv(palette):
    """Mean (hue, saturation, value) of a palette of '#rrggbb' strings, or None. The hue is the circular mean."""
    xs = ys = s_sum = v_sum = 0.0
    n = 0
    for c in palette or ():
        if not isinstance(c, str) or not re.fullmatch(r"#?[0-9a-fA-F]{6}", c.strip()):
            continue
        c = c.strip().lstrip("#")
        r, g, b = (int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        xs += math.cos(2 * math.pi * h) * s
        ys += math.sin(2 * math.pi * h) * s
        s_sum += s
        v_sum += v
        n += 1
    if not n:
        return None
    hue = (math.atan2(ys, xs) / (2 * math.pi)) % 1.0 if (xs or ys) else None
    return hue, s_sum / n, v_sum / n


def clip_energy(tags, palette=()):
    """How lively a clip looks, 0..1, from its tags (fire, strobe, neon ... against calm, water, slow ...) and its
    palette (bright, saturated colours read as livelier). 0.5 when nothing is known."""
    w = _words(tags)
    e = 0.5 + 0.13 * (len(w & _HIGH) - len(w & _LOW))
    hsv = _hsv(palette)
    if hsv is not None:
        _, s, v = hsv
        e += 0.25 * (v - 0.45) + 0.15 * (s - 0.4)
    return _clamp(e, 0.05, 0.95)


def clip_info(clip_id, tags=(), palette=(), name=None):
    words = _words(tags) | (_words([name]) if isinstance(name, str) else set())
    hsv = _hsv(palette)
    return dict(id=clip_id, words=words, hue=hsv[0] if hsv else None, energy=clip_energy(list(tags or ()) + ([name] if name else []), palette))


def coherence(a, b):
    """0..1: how well two clips sit together (shared tag words, close palette hues)."""
    wa, wb = a["words"], b["words"]
    j = len(wa & wb) / len(wa | wb) if (wa or wb) else 0.0
    if a["hue"] is not None and b["hue"] is not None:
        d = abs(a["hue"] - b["hue"]) % 1.0
        hs = 1.0 - 2.0 * min(d, 1.0 - d)
    else:
        hs = 0.5
    return 0.6 * j + 0.4 * hs


def target_energy(style, energy):
    """The clip energy a scene should have for this style at this sound energy."""
    e = _clamp(energy)
    if style == "calm":
        return 0.15 + 0.35 * e
    if style == "peak":
        return 0.55 + 0.4 * e
    return 0.2 + 0.6 * e


def layer_count(style, energy, drop=False):
    n = {"calm": 1, "flow": 1 + (energy > 0.5), "peak": 2 + (energy > 0.7)}[style]
    return n + (1 if drop else 0)


# ---------------------------------------------------------------- the energy model

class EnergyModel:
    """Sound -> energy, fed once per beat with the beat's mean level and its kick count. Deterministic.

    raw = 0.65 * level + 0.35 * kick density (kicks per beat over the last bar, capped at 1); energy follows raw with a
    per-beat smoothing of 0.3. A build is energy rising over the last BUILD_BARS bars by at least BUILD_RISE; a break is
    a whole bar without a kick after kicks were there; a drop is either raw jumping DROP_JUMP above the energy within
    two bars of a build, or the first kick after a break of at least two bars. Drops are at least COOLDOWN beats apart."""
    SMOOTH, BUILD_BARS, BUILD_RISE, DROP_JUMP, COOLDOWN, BREAK_BEATS = 0.3, 3, 0.08, 0.18, 16, 8

    def __init__(self, bar_beats=4):
        self.bar_beats = bar_beats
        self.reset()

    def reset(self):
        self.energy, self.raw, self.beats = 0.0, 0.0, 0
        self._kicks = collections.deque(maxlen=self.bar_beats)
        self._bars = collections.deque(maxlen=16)
        self.building, self.drop = False, False
        self._since_build, self._since_drop = 10 ** 6, 10 ** 6
        self._no_kick, self._had_kicks = 0, False
        self.phase = "waiting"

    @property
    def in_break(self):
        return self._had_kicks and self._no_kick >= self.bar_beats

    def feed_beat(self, level, kicks):
        """One beat of sound. Returns {energy, raw, building, drop, in_break, phase}."""
        level = _clamp(_num(level))
        kicks = max(0, min(8, int(_num(kicks))))
        self._kicks.append(kicks)
        density = min(1.0, sum(self._kicks) / float(self.bar_beats))
        raw = _clamp(0.65 * level + 0.35 * density)
        prev = self.energy
        self.energy = raw if self.beats == 0 else prev + self.SMOOTH * (raw - prev)
        self.raw = raw
        self.beats += 1
        self._since_build += 1
        self._since_drop += 1
        broke_for = self._no_kick if self._had_kicks else 0
        if kicks:
            self._no_kick = 0
        else:
            self._no_kick += 1
        drop = False
        if self._since_drop >= self.COOLDOWN and self.beats > self.bar_beats:
            if self._since_build <= 2 * self.bar_beats and raw - prev >= self.DROP_JUMP:
                drop = True
            elif kicks and broke_for >= self.BREAK_BEATS:
                drop = True
        if kicks:
            self._had_kicks = True
        if self.beats % self.bar_beats == 0 and self.beats > 2 * self.bar_beats:    # the first two bars only warm up
            self._bars.append(self.energy)
            b = list(self._bars)
            n = self.BUILD_BARS
            self.building = (len(b) > n and all(b[i + 1] >= b[i] - 0.005 for i in range(len(b) - n - 1, len(b) - 1))
                             and b[-1] - b[-1 - n] >= self.BUILD_RISE)
            if self.building:
                self._since_build = 0
        if drop:
            self._since_drop, self.building, self._since_build = 0, False, 10 ** 6
            self._bars.clear()
            self._bars.append(self.energy)
        self.drop = drop
        if self._since_drop < 2 * self.bar_beats:
            self.phase = "drop"
        elif self.in_break:
            self.phase = "break"
        elif self.building:
            self.phase = "build"
        elif self.energy < 0.35:
            self.phase = "calm"
        else:
            self.phase = "groove"
        return dict(energy=self.energy, raw=raw, building=self.building, drop=drop, in_break=self.in_break, phase=self.phase)


# ---------------------------------------------------------------- the pilot

class ShowPilot:
    """See the module docstring. `configure(cmd)` takes a `showpilot` command (raises ValueError, changes nothing then)
    and returns commands to submit (restoring what it varied when it is switched off). `tick(...)` returns the commands
    of this frame. `packet()` is the live packet's `showpilot`. `wants_direction()` / `set_direction(d)` are the AI hook."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.on, self.style, self.scene_bars, self.layers, self.resume_after_bars, self.ai = False, "flow", 8, None, 0, False
        self.energy = EnergyModel()
        self.reason = "off"
        self._reset_run()

    def _reset_run(self):
        self.paused = False
        self._op, self._touch_bar = None, None
        self._bar, self._beat_i, self._beat_f = None, None, 0.0
        self._next_change, self._emitted_for, self._drop_pending = None, None, False
        self._history = collections.deque(maxlen=HISTORY)
        self._current = None
        self._homes, self._mine, self._target, self._path = {}, {}, {}, None
        self._last_breathe = None
        self._scenes, self._placed = 0, 0
        self._direction, self._dir_pending, self._want_dir = None, False, None
        self._kick_seen, self._lvl_sum, self._lvl_n = None, 0.0, 0
        self._bar_beats = 4.0
        self.energy.reset()

    # ---------------------------------------------------------------- settings
    def configure(self, c):
        clean = clean_config(c)
        out = []
        for k in CONFIG_KEYS[1:]:
            if k in clean:
                if k == "scene_bars" and clean[k] != self.scene_bars and self._emitted_for != self._next_change:
                    self._next_change = None                       # re-plan on the new grid (a cued change stays)
                setattr(self, k, clean[k])
        if not self.ai:
            self._direction, self._dir_pending, self._want_dir = None, False, None
        if clean["on"]:
            if not self.on:
                self._reset_run()
                self.on = True
                self.reason = "starting"
            elif self.paused:
                self.paused, self._op, self._next_change = False, None, None
                self.reason = "running again"
        elif self.on:
            out = [] if self.paused else self._restore()
            self.on, self.paused = False, False
            self.reason = "off"
        return out

    def off(self, why="off"):
        """Switch off without restoring anything (a show load replaced what it was playing)."""
        self.on, self.paused, self.reason = False, False, why

    def effective_style(self):
        d = self._direction
        return d["style"] if (self.ai and d and d.get("style") in STYLES) else self.style

    # ---------------------------------------------------------------- AI hook
    def wants_direction(self):
        """A context dict when the pilot would like a direction from the AI (once per request), else None."""
        w, self._want_dir = self._want_dir, None
        return w

    def set_direction(self, d):
        self._dir_pending = False
        if not self.on or not self.ai:
            return
        d = clean_direction(d)
        if d:
            self._direction = d

    # ---------------------------------------------------------------- live packet
    def packet(self):
        nxt = None
        if self.on and not self.paused and self._next_change is not None:
            nxt = round(max(0.0, (self._next_change * self._bar_beats - self._beat_f) / self._bar_beats), 2)
        return dict(on=self.on, style=self.style, scene_bars=self.scene_bars, resume_after_bars=self.resume_after_bars,
                    layers=list(self.layers) if self.layers is not None else None, ai=self.ai, phase=self.energy.phase if self.on else "off",
                    next_change_in_bars=nxt, energy=round(self.energy.energy, 3) if self.on else 0.0,
                    paused_by_operator=bool(self.on and self.paused), reason=self.reason, scenes=self._scenes,
                    direction=dict(self._direction) if (self.on and self.ai and self._direction) else None)

    # ---------------------------------------------------------------- per frame
    def tick(self, beat, bar_beats, audio, state, operator_commands=None):
        """One frame. `beat` the clock's beat, `bar_beats` beats per bar, `audio` the sound features (level, kick_n, ...),
        `state` a dict (or a function returning one, called only when needed; see `Engine._showpilot_state`),
        `operator_commands` the engine's counter of commands that did not come from the pilot or the assistant."""
        if not self.on:
            return []
        beat = _num(beat)
        bb = _num(bar_beats, 4.0)
        bb = bb if bb >= 1 else 4.0
        self._bar_beats, self._beat_f = bb, beat
        bar = int(math.floor((beat + 1e-9) / bb))
        bi = int(math.floor(beat + 1e-9))
        audio = audio if isinstance(audio, dict) else {}
        level, kick_n = _clamp(_num(audio.get("level"))), audio.get("kick_n")
        kick_n = _num(kick_n, None) if kick_n is not None else None
        ev = None
        if self._beat_i is None:
            self._beat_i, self._kick_seen = bi, kick_n
        elif bi != self._beat_i:
            kicks = max(0.0, kick_n - self._kick_seen) if (kick_n is not None and self._kick_seen is not None) else 0
            self._kick_seen = kick_n
            lvl = self._lvl_sum / self._lvl_n if self._lvl_n else level
            ev = self.energy.feed_beat(lvl, kicks)
            self._beat_i, self._lvl_sum, self._lvl_n = bi, 0.0, 0
        self._lvl_sum += level
        self._lvl_n += 1
        # the operator's hand
        if operator_commands is not None:
            if self._op is None:
                self._op = operator_commands
            elif operator_commands != self._op:
                self._op = operator_commands
                self._touch_bar = bar
                if not self.paused:
                    self.paused = True
                    self._homes, self._mine, self._target, self._path = {}, {}, {}, None    # the operator owns those values now
                    self.reason = "Paused: you took the controls"
        if self.paused:
            if self.resume_after_bars and self._touch_bar is not None and bar - self._touch_bar >= self.resume_after_bars:
                self.paused, self._next_change = False, None
                self.reason = f"running again after {self.resume_after_bars} bars without a touch"
            else:
                return []
        st = None

        def get_state():
            nonlocal st
            if st is None:
                st = state() if callable(state) else state
                st = st if isinstance(st, dict) else {}
            return st

        out = []
        if self._next_change is None:
            s = get_state()
            playing = s.get("playing") or {}
            busy = any(int(k) in self._allowed(s) for k in playing)
            self._next_change = self._grid_after(bar) if busy else bar + 1
            self._emitted_for = None
            if self.reason in ("starting", "off") or not busy:
                self.reason = "waiting for the next phrase line" if busy else "the first scene comes on the next bar line"
        if self._emitted_for == self._next_change and bar >= self._next_change:
            after = self._next_change
            nxt = self._grid_after(after)
            if nxt - after < max(2, self.scene_bars // 2):
                nxt += self.scene_bars
            self._next_change = nxt
        if ev and ev["drop"] and self._next_change - bar > 1 and self._emitted_for != self._next_change:
            self._next_change, self._drop_pending = bar + 1, True
        if bar >= self._next_change - 1 and self._emitted_for != self._next_change:
            out += self._scene(get_state(), self._drop_pending)
            self._emitted_for, self._drop_pending = self._next_change, False
        elif ev is not None:
            every = BREATHE_EVERY[self.effective_style()]
            if self._last_breathe is None or bi - self._last_breathe >= every:
                self._last_breathe = bi
                out += self._breathe(get_state())
        return [c for c in out if c.get("cmd") in EMITS]

    def _grid_after(self, bar):
        n = self.scene_bars
        return (bar // n + 1) * n

    def _allowed(self, s):
        out = []
        for i, l in enumerate(s.get("layers") or ()):
            if not isinstance(l, dict) or l.get("fx") or l.get("ignore"):
                continue
            if self.layers is None or i in self.layers:
                out.append(i)
        return out

    # ---------------------------------------------------------------- scenes
    def _infos(self, s):
        lib = {}
        for r in s.get("library") or ():
            if isinstance(r, dict) and isinstance(r.get("id"), str):
                lib[r["id"]] = r
        cells = {}
        for row in s.get("cells") or ():
            try:
                l, c, cid = int(row[0]), int(row[1]), row[2]
            except (TypeError, ValueError, IndexError):
                continue
            name = row[3] if len(row) > 3 else None
            r = lib.get(cid, {})
            cells[(l, c)] = clip_info(cid, r.get("tags") or (), r.get("palette") or (), name)
        return lib, cells

    def _scene(self, s, drop):
        allowed = self._allowed(s)
        if not allowed:
            self.reason = "no layer it may use (effect layers and ignore-column layers are left alone)"
            return []
        deck = int(_num(s.get("deck"), 0))
        lib, all_cells = self._infos(s)
        cells = {k: v for k, v in all_cells.items() if k[0] in allowed}
        style = self.effective_style()
        e = self.energy.energy
        target = _clamp(target_energy(style, e) + (0.25 if drop else 0.0))
        fav = set(self._direction.get("tags", []) + self._direction.get("mood", [])) if (self.ai and self._direction) else set()
        playing = {}
        for k, col in (s.get("playing") or {}).items():
            try:
                playing[int(k)] = int(col) if col is not None else None
            except (TypeError, ValueError):
                continue
        current = [all_cells[(l, c)] for l, c in playing.items() if c is not None and (l, c) in all_cells]
        out, placed = [], None
        prepared = sorted({c for (_, c) in cells})
        if len(prepared) < 2 and len(cells) < SPARSE_CELLS and self._placed < MAX_PLACED and lib:
            placed = self._place(s, deck, allowed, all_cells, lib, target, current, fav, drop)
            if placed is not None:
                cmd, cell, info = placed
                out.append(cmd)
                cells[cell] = info
                self._placed += 1
        if not cells:
            self.reason = "nothing to play: put clips in the grid, or in the library"
            return out
        cands = []
        if len(prepared) >= 2:
            for c in prepared:
                sc = [(l, c) for l in allowed if (l, c) in cells]
                cands.append((("col", c), sc))
        else:
            rows = {}
            for (l, c) in sorted(cells):
                rows.setdefault(l, []).append(c)
            n = max(1, min(layer_count(style, e, drop), len(rows)))
            seen = set()
            for _ in range(24):
                if placed is not None:
                    first = [placed[1]]
                    others = [l for l in sorted(rows) if l != placed[1][0]]
                    pick = first + [(l, self.rng.choice(rows[l])) for l in self.rng.sample(others, min(n - 1, len(others)))]
                else:
                    pick = [(l, self.rng.choice(rows[l])) for l in self.rng.sample(sorted(rows), n)]
                key = ("cells", tuple(sorted(pick)))
                if key not in seen:
                    seen.add(key)
                    cands.append((key, pick))
        recent = list(self._history)[-min(HISTORY, len(cands) - 1):] if len(cands) > 1 else []
        now_on = {(l, c) for l, c in playing.items() if c is not None and l in allowed}
        best, best_s = None, -1e9
        for key, sc in cands:
            infos = [cells[x] for x in sc]
            ce = sum(i["energy"] for i in infos) / len(infos)
            score = 1.0 - abs(ce - target)
            if current:
                coh = sum(coherence(i, c) for i in infos for c in current) / (len(infos) * len(current))
                score += (-0.3 if drop else 0.45) * coh
            if fav:
                score += 0.4 * sum(1 for i in infos if i["words"] & fav) / len(infos)
            if key == self._current or (now_on and set(sc) == now_on):
                score -= 3.0                                     # never "change" to what already plays
            elif key in recent:
                score -= 1.5
            score += self.rng.random() * 0.2
            if score > best_s:
                best, best_s = (key, sc), score
        key, sc = best
        if key[0] == "col" and self.layers is None:
            out.append(dict(cmd="cue_column", deck=deck, column=key[1]))
        else:
            sc = sorted(sc)
            out.append(dict(cmd="cue_only", deck=deck, layer=sc[0][0], column=sc[0][1]))
            for l, c in sc[1:]:
                out.append(dict(cmd="cue_cell", deck=deck, layer=l, column=c))
            for i, l in enumerate(s.get("layers") or ()):
                if i not in allowed and isinstance(l, dict) and not l.get("fx") and not l.get("ignore"):
                    out.append(dict(cmd="uncue", layer=i))
        out.append(dict(cmd="go", unit="bar", transition=dict(DROP_TRANSITION if drop else TRANSITION[style])))
        self._history.append(key)
        self._current = key
        self._scenes += 1
        where = f"column {key[1] + 1}" if key[0] == "col" else ", ".join(f"layer {l + 1} clip {c + 1}" for l, c in sc)
        self.reason = ("drop: " if drop else "") + f"scene {self._scenes} ({style}): {where}"
        if self.ai and not self._dir_pending and (self._scenes - 1) % AI_EVERY == 0:
            self._dir_pending = True
            self._want_dir = dict(style=self.style, energy=round(e, 3), phase=self.energy.phase,
                                  playing_tags=sorted({w for i in current for w in i["words"]})[:16],
                                  library_tags=sorted({w for r in list(lib.values())[:200] for w in _words(r.get("tags"))})[:40])
        return out

    def _place(self, s, deck, allowed, all_cells, lib, target, current, fav, drop):
        in_deck = {i["id"] for i in all_cells.values()}
        recs = [r for r in lib.values() if r["id"] not in in_deck and not r.get("missing")]
        if not recs:
            return None
        ncols = int(_num(s.get("columns"), 0))
        count = {l: sum(1 for (ll, _) in all_cells if ll == l) for l in allowed}
        cell = None
        for l in sorted(allowed, key=lambda x: (count[x], x)):
            col = next((c for c in range(ncols) if (l, c) not in all_cells), None)
            if col is not None:
                cell = (l, col)
                break
        if cell is None:
            return None
        best, best_s = None, -1e9
        for r in sorted(recs, key=lambda x: x["id"]):
            info = clip_info(r["id"], r.get("tags") or (), r.get("palette") or (), r.get("name"))
            score = 1.0 - abs(info["energy"] - target)
            if current:
                score += (-0.3 if drop else 0.45) * sum(coherence(info, c) for c in current) / len(current)
            if fav and info["words"] & fav:
                score += 0.4
            score += self.rng.random() * 0.2
            if score > best_s:
                best, best_s = info, score
        return dict(cmd="slot_from_library", deck=deck, layer=cell[0], column=cell[1], clip_id=best["id"]), cell, best

    # ---------------------------------------------------------------- breathing
    def _breathe(self, s):
        style = self.effective_style()
        layers = s.get("layers") or []
        playing = set()
        for k, col in (s.get("playing") or {}).items():
            try:
                playing.add(int(k))
            except (TypeError, ValueError):
                pass
        paths = {}
        for i in self._allowed(s):
            if i not in playing:
                continue
            l = layers[i]
            op = _num(l.get("opacity"), None)
            if op is not None and op >= OPACITY_FLOOR:
                paths[f"layer/{i}/opacity"] = (op, OPACITY_FLOOR, 0.25)
            for j, fx in enumerate(l.get("effects") or ()):
                if isinstance(fx, dict) and fx.get("kind") not in FLASHY_FX and fx.get("enabled", True):
                    mix = _num(fx.get("mix"), None)
                    if mix is not None and mix >= MIX_FLOOR:
                        paths[f"layer/{i}/fx/{j}/mix"] = (mix, MIX_FLOOR, 0.3)
        if not paths:
            return []
        if self._path not in paths:
            self._path = self.rng.choice(sorted(paths))
        path = self._path
        val, floor_, depth = paths[path]
        home = self._homes.setdefault(path, val)
        cur = self._mine.get(path, val)
        if path not in self._target:
            lo = max(floor_, home - depth)
            self._target[path] = round(lo + (home - lo) * self.rng.random(), 4)
        tgt = self._target[path]
        step = STEP[style]
        nv = cur + max(-step, min(step, tgt - cur))
        nv = round(_clamp(nv, max(floor_, home - depth), max(home, floor_)), 4)
        if abs(nv - tgt) < 1e-6:
            del self._target[path]
            self._path = None                                       # the next step picks another control
        if abs(nv - cur) < 1e-9:
            return []
        self._mine[path] = nv
        return [dict(cmd="set", path=path, value=nv, g="showpilot")]

    def _restore(self):
        out = [dict(cmd="set", path=p, value=self._homes[p], g="showpilot") for p, v in sorted(self._mine.items())
               if p in self._homes and abs(v - self._homes[p]) > 1e-9]
        self._mine, self._target, self._path = {}, {}, None
        return out
