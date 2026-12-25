"""Full show: an autopilot that plays the whole set by itself (DESIGN.md "Full show (show pilot)").

Pure Python, no GL, no threads. The engine calls `ShowPilot.tick(...)` once per frame while it is on and submits the
commands it returns through the ordinary command path (`Engine.submit(cmd, source="showpilot")`), so every command is
validated, undoable and safe exactly like the panel's. The pilot never touches the composition itself.

What it does, every frame:
- `EnergyModel` turns the sound (level and kick onsets, summed per beat) into a smoothed energy 0..1 and spots a
  build (energy rising for several bars), a break (kicks gone) and a drop (a sharp rise after a build, or the kicks
  coming back after a break: a jump in the sound or a second kick within the bar, never one stray kick).
- On the bar grid, every `scene_bars` bars, it changes the scene: it cues the next scene during the last bar of the
  current one and sends `go {unit: "bar"}`, so the launch lands exactly on the phrase line. A drop brings the change
  forward to the next bar line, with a bigger change.
- Scene choice: the performer's own columns when the deck has at least two filled ones; otherwise it composes a scene
  from single cells (`cue_only` + `cue_cell`), and when the deck is sparse it first places a library clip into an empty
  cell (`slot_from_library`). Candidates are scored by energy fit (tags and palette), coherence with what plays, the
  AI's favoured tags, and a history window that avoids repeats. A seeded generator breaks ties, so a run is repeatable.
- Between scenes the show breathes: one small `set` at most per beat on a playing layer's opacity (never below 0.6)
  or an effect's mix (never strobe, invert, threshold, solarize), never master, crossfade, macros or blackout.
- It only launches what can be seen. A layer that is bypassed, soloed out, on the far side of the crossfader, or whose
  opacity can never rise above 0 is "hidden": its clips are not counted. A layer whose fader is at 0 but which a
  sound-driven control opens is an "accent" layer: a scene with clips on accent layers only is chosen only when the
  music is quiet or in a break (never on a drop, never in silence) and that sound has been there lately, and then it
  is welcome. When nothing would show it launches nothing and says so.
- No sound for QUIET_BARS bars: scenes come QUIET_SLOW times slower and the packet says `quiet`. When the sound is
  back the next scene comes on the next bar line.
- Vocals and the room are hints, never commands. When the sound features carry `voice_on` (stage.voice) the pilot
  keeps a `vocal` flag (the voice gate was open for at least half of two of the last four beats); while it is set a
  scene change that is not a drop aims VOCAL_CALM lower in clip energy and uses one layer fewer, so the picture
  leaves room for the singer. When a camera feeds the room sensing (`room_on` and `room.crowd`, stage.roomsense)
  the crowd's movement replaces CROWD_WEIGHT of the level that goes into the energy; with no camera nothing changes.
- Any operator command pauses it (`paused_by_operator`); with `resume_after_bars` > 0 it resumes after that many bars
  without one. A change of its settings while paused does not hand back: `resume: true` (or a bare `on: true`) does.
- What it varies it remembers by identity (layer uid, effect key) with the value it found there (the home). A control
  whose value is no longer the one it wrote belongs to whoever moved it. Homes survive a pause, so nothing drifts.
- A beat that jumps backwards (resync, MIDI Start, Link join) starts the plan again on the new time line.
- `flight` (on unless switched off) lets the engine's stage.flightpilot make slow camera moves on a playing 3D model.
  While a model is held (`keep`, the first flightpilot.HOLD_BARS bars it plays) scenes are composed cell by cell on
  the other layers, so the scenes change behind the model and the model is not cut away.
"""
import collections
import colorsys
import math
import random
import re

STYLES = ("calm", "flow", "peak")
SCENE_BARS = (4, 8, 16, 32)
RESUME_BARS = (0, 8, 16, 32)
CONFIG_KEYS = ("on", "style", "scene_bars", "layers", "resume_after_bars", "ai", "flight", "morph")
_SKIP_KEYS = ("cmd", "g", "adjust", "target")
MAX_LAYER_INDEX = 63
HISTORY = 4                    # scenes remembered to avoid repeats
SPARSE_CELLS = 4               # fewer filled cells than this (on the layers it may use): place a library clip
MAX_PLACED = 16                # library clips placed into the grid per run, at most
AI_EVERY = 4                   # ask the AI for a direction every this many scenes (the first scene asks too)
DARK = 0.001                   # as stage.safety.DARK: an opacity at or below this shows nothing
ACCENT_ENERGY = 0.4            # a scene on sound-opened layers alone is for music quieter than this (or a break)
ACCENT_ALIVE = 0.12            # ... and only while the sound that opens the layer has been at least this strong lately
ACCENT_BONUS = 0.3             # ... then it is welcome: a sparse picture suits a sparse moment
SIGNAL_KEEP = 0.84             # per beat: how much of a sound's remembered peak is kept (half in about four beats)
QUIET_LEVEL = 0.01             # a beat whose mean level is below this is silent
QUIET_BARS = 2                 # bars of silence before the pilot calls it "no sound"
QUIET_SLOW = 4                 # with no sound, scenes come this many times slower
MIN_SCENE_BARS = 4                                           # a drop does not cut a scene younger than this
NOTHING_TO_PLAY = "nothing to play: put clips in the grid, or in the library"
NOTHING_SHOWS = ("no clip would show: every clip it may use is on a layer that is dark (opacity 0, bypassed, soloed out, "
                 "or on the far side of the crossfader)")
EMITS = frozenset(("cue_column", "cue_cell", "cue_only", "uncue", "go", "set", "slot_from_library"))
FLASHY_FX = frozenset(("strobe", "invert", "threshold", "solarize"))
OPACITY_FLOOR = 0.6            # a breathing layer never fades below this
MIX_FLOOR = 0.3
STEP = {"calm": 0.02, "flow": 0.035, "peak": 0.05}          # largest move of one breathing step
BREATHE_EVERY = {"calm": 2, "flow": 1, "peak": 1}             # beats between breathing steps
TRANSITION = {"calm": dict(kind="fade", beats=4), "flow": dict(kind="fade", beats=2), "peak": dict(kind="fade", beats=1)}
DROP_TRANSITION = dict(kind="cut", beats=0)                  # calm keeps its fade, also on a drop
# A 3D model following a 3D model on a layer re-forms into it (`morph` on, stage.morph.KINDS): the kinds each style
# takes in turn, and how long. Longer than the fades: the change is the picture. A drop still cuts.
MORPH_TRANSITION = {"calm": (("flat3d", "smoke3d", "melt3d", "hollow3d", "mercury3d", "morph3d"), 8), "flow": (("mercury3d", "hollow3d", "smoke3d", "morph3d", "pivot3d", "unfold3d", "nest3d"), 4),
                    "peak": (("mercury3d", "evert3d", "nest3d", "morph3d", "pivot3d"), 2)}
MORPH_SLOW = ("pivot3d", "nest3d")   # these move a fine pattern or a turning solid: under MORPH_MIN_BEATS they come near the
MORPH_MIN_BEATS = 8                  # flash rule (measured: DESIGN.md "Perception morphs"), so they never get fewer


def morph_transition(style, n):
    """The 3D morph the Full show uses for its `n`-th scene in `style`: the style's kinds in turn at the style's
    length, but never under MORPH_MIN_BEATS for the kinds in MORPH_SLOW."""
    kinds, beats = MORPH_TRANSITION[style]
    kind = kinds[n % len(kinds)]
    return dict(kind=kind, beats=max(beats, MORPH_MIN_BEATS) if kind in MORPH_SLOW else beats)


WAIT_BONUS = 0.04              # a prepared column gains this much per scene since it was last shown (none is starved)
REWIND_BEATS = 1.0             # the beat going back by at least this much is a new time line, not jitter
SAME = 1e-6                    # a value this close to the one it wrote is still the pilot's
VOCAL_SHARE = 0.5              # share of a beat the voice gate must be open for the beat to count as vocal
VOCAL_BEATS = (2, 4)           # vocal flag: at least this many vocal beats among the last this many
VOCAL_CALM = 0.12              # while vocals are present a scene aims this much lower in clip energy
CROWD_WEIGHT = 0.15            # share of the level replaced by the room's crowd energy while a camera runs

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
    left out (`resume` and `pause` are not settings: they hand back a paused show, and take over a playing one).
    Raises ValueError naming the first bad field."""
    if not isinstance(c, dict):
        raise ValueError("showpilot: not a command")
    for k in c:
        if k not in CONFIG_KEYS and k not in _SKIP_KEYS and k not in ("resume", "pause"):
            raise ValueError(f"showpilot: unknown field {str(k)[:32]!r}")
    if not isinstance(c.get("on"), bool):
        raise ValueError("showpilot: on must be true or false")
    out = dict(on=c["on"])
    for k in CONFIG_KEYS[1:] + ("resume", "pause"):
        if k in c:
            out[k] = clean_field(k, c[k])
    return out


def clean_field(key, v):
    if key == "on" or key == "ai" or key == "resume" or key == "pause" or key == "flight" or key == "morph":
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


THEME_COLUMNS = 8              # columns one chapter of a theme may name


def clean_theme(d):
    """A theme chapter's direction (stage.themeshow.ThemeRun), `{style?, tags?: [words], columns?: [column numbers],
    title?, chapter?, of?}`, cleaned; None when it has no style, no words and no columns."""
    if not isinstance(d, dict):
        return None
    out = clean_direction(dict(style=d.get("style"), tags=d.get("tags"))) or {}
    cols = []
    for c in (d.get("columns") if isinstance(d.get("columns"), (list, tuple)) else ()):
        if isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= MAX_LAYER_INDEX and c not in cols:
            cols.append(c)
    if cols:
        out["columns"] = cols[:THEME_COLUMNS]
    if not out:
        return None
    if isinstance(d.get("title"), str) and d["title"].strip():
        out["title"] = " ".join("".join(ch if ch.isprintable() else " " for ch in d["title"]).split())[:48]
    for k in ("chapter", "of"):
        if isinstance(d.get(k), int) and not isinstance(d.get(k), bool) and 0 <= d[k] <= 64:
            out[k] = d[k]
    return out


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
    two bars of a build, or the kicks coming back after a break of at least two bars: the first kick with raw DROP_JUMP
    above the energy, or the second kick within a bar of the first (one stray kick in quiet music is no drop). Drops are
    at least COOLDOWN beats (eight bars) apart: fills and short kick gaps in a busy track are not drops."""
    SMOOTH, BUILD_BARS, BUILD_RISE, DROP_JUMP, COOLDOWN, BREAK_BEATS = 0.3, 3, 0.08, 0.18, 32, 8

    def __init__(self, bar_beats=4):
        self.bar_beats = bar_beats
        self.reset()

    def reset(self):
        self.energy, self.raw, self.beats = 0.0, 0.0, 0
        self._kicks = collections.deque(maxlen=self.bar_beats)
        self._bars = collections.deque(maxlen=16)
        self.building, self.drop = False, False
        self._since_build, self._since_drop = 10 ** 6, 10 ** 6
        self._no_kick, self._had_kicks, self._back = 0, False, 0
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
            elif kicks and (broke_for >= self.BREAK_BEATS or self._back > 0):
                if raw - prev >= self.DROP_JUMP or sum(self._kicks) >= 2:
                    drop = True                          # the come-back is real: the sound jumped, or a second kick
                elif self._back <= 0:
                    self._back = self.bar_beats + 1      # one kick: wait a bar for the next before calling it a drop
        self._back = 0 if drop else max(0, self._back - 1)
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


def layer_kind(l):
    """How a layer of the pilot's state shows: "shown", "accent" (dark until a sound-driven control opens it) or
    "hidden" (bypassed, soloed out, far crossfader side, or an opacity that can never rise above 0). Keys the state may
    carry: `hidden`, `opacity` (the fader), `opacity_max` (the most its drivers can make of it; the fader when absent)."""
    if not isinstance(l, dict) or l.get("hidden"):
        return "hidden"
    op = _num(l.get("opacity"), 1.0)
    top = _num(l.get("opacity_max"), op)
    if top <= DARK:
        return "hidden"
    return "accent" if op <= DARK else "shown"


# ---------------------------------------------------------------- the pilot

class ShowPilot:
    """See the module docstring. `configure(cmd, state)` takes a `showpilot` command (raises ValueError, changes nothing
    then) and returns commands to submit (putting back what it varied when it is switched off). `tick(...)` returns the commands
    of this frame. `packet()` is the live packet's `showpilot`. `wants_direction()` / `set_direction(d)` are the AI hook."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.on, self.style, self.scene_bars, self.layers, self.resume_after_bars, self.ai = False, "flow", 8, None, 0, False
        self.keep = frozenset()        # layers the engine asks it to leave alone for now (a 3D model in flight)
        self.protect = frozenset()     # layers whose clip plays to its end first (a protected clip, the stable layer)
        self.flight = True                         # may it fly playing 3D models (stage.flightpilot)? The panel's switch
        self.morph = True                          # may a 3D model re-form into the next one (a 3D morph, not a fade)?
        self.theme = None                          # a theme show's chapter (set_theme): its columns, style and words
        self._theme_due, self._theme_note = False, ""
        self._grid_now = ({}, {})                  # (layer -> playing column, (layer, column) -> clip info) of the last look
        self.energy = EnergyModel()
        self.reason = "off"
        self._reset_run()

    def _reset_run(self):
        self.paused = False
        self._op, self._touch_bar = None, None
        self._bar, self._beat_i, self._beat_f = None, None, 0.0
        self._next_change, self._emitted_for, self._drop_pending = None, None, False
        self._scene_bar, self._was_drop = None, False      # the bar the last scene landed on, and whether a drop brought it
        self._history = collections.deque(maxlen=HISTORY)
        self._current = None
        self._homes, self._mine, self._target, self._path = {}, {}, {}, None    # breathing, by control identity (see _controls)
        self._was, self._where = {}, {}                              # the value before its last step; the control's last path
        self._last_breathe = None
        self._scenes, self._placed = 0, 0
        self._turn, self._shown = 0, {}                              # scenes shown, and when each prepared column last was
        self._direction, self._dir_pending, self._want_dir = None, False, None
        self._kick_seen, self._lvl_sum, self._lvl_n = None, 0.0, 0
        self._voc_sum, self._crowd_sum, self._room_n = 0, 0.0, 0
        self._voc_beats = collections.deque(maxlen=VOCAL_BEATS[1])
        self.vocal = False
        self._quiet_beats, self.quiet = 0, False
        self._watch, self._sig_max, self._sig_peak = set(), {}, {}
        self._bar_beats = 4.0
        self.energy.reset()

    # ---------------------------------------------------------------- settings
    def configure(self, c, state=None):
        """`state` (as for `tick`) lets a switch-off put back only what is still the pilot's own, where it is now."""
        clean = clean_config(c)
        out = []
        bare = "pause" not in clean
        if clean.get("pause") and not self.on:
            return out                                             # nothing plays: taking over never starts it
        for k in CONFIG_KEYS[1:]:
            if k in clean:
                bare = False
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
            elif self.paused and (clean.get("resume") or bare):    # a setting change while paused is not a hand-back
                self.paused, self._op, self._next_change = False, None, None
                self.reason = "running again"
            if clean.get("pause") and not self.paused:             # TAKE OVER: as if a control had been touched, with nothing moved
                self.paused, self._op, self._touch_bar = True, None, int(self._beat_f // self._bar_beats)
                self.reason = "Paused: you took the controls"
        elif self.on:
            s = state() if callable(state) else state
            out = self._restore(s if isinstance(s, dict) else None)  # also when paused: what the operator moved is skipped
            self.on, self.paused = False, False
            self.reason = "off"
        return out

    def off(self, why="off"):
        """Switch off without restoring anything (a show load replaced what it was playing)."""
        self.on, self.paused, self.reason = False, False, why

    def effective_style(self):
        if self.theme and self.theme.get("style"):
            return self.theme["style"]                              # a theme's chapter says its own style
        d = self._direction
        return d["style"] if (self.ai and d and d.get("style") in STYLES) else self.style

    def set_theme(self, d):
        """A theme show's chapter (see `clean_theme`), or None for no theme. While one is set the pilot chooses its
        scenes among the chapter's columns only (whole columns), in the chapter's style, favouring its words, and puts
        nothing from the library into the grid. A chapter with other columns than the last is brought on the next bar
        line. It does not need the `ai` switch: the theme is the operator's own direction."""
        d = clean_theme(d)
        if (d or {}).get("columns") != (self.theme or {}).get("columns"):
            self._theme_due = d is not None
        self.theme = d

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
                    layers=list(self.layers) if self.layers is not None else None, ai=self.ai, flight=self.flight, morph=self.morph, phase=self.energy.phase if self.on else "off",
                    next_change_in_bars=nxt, energy=round(self.energy.energy, 3) if self.on else 0.0,
                    paused_by_operator=bool(self.on and self.paused), reason=self.reason, scenes=self._scenes,
                    vocal=bool(self.on and self.vocal), quiet=bool(self.on and self.quiet),
                    direction=dict(self._direction) if (self.on and self.ai and self._direction) else None)

    # ---------------------------------------------------------------- per frame
    def tick(self, beat, bar_beats, audio, state, operator_commands=None):
        """One frame. `beat` the clock's beat, `bar_beats` beats per bar, `audio` the sound features (level, kick_n, ...),
        `state` a dict (or a function returning one, called only when needed; see `Engine._showpilot_state`),
        `operator_commands` the engine's counter of commands that did not come from the pilot or the assistant."""
        if not self.on:
            return []
        was_quiet = self.quiet
        f = self.feed(beat, bar_beats, audio)
        bar, bi, ev = f["bar"], f["beat_i"], f["ev"]
        if self.quiet != was_quiet and not self.paused:
            if self.quiet:
                self.reason = "No sound: scenes change slowly until the music is back"
            elif self._next_change is not None and self._emitted_for != self._next_change and self._next_change - bar > 1:
                self._next_change = bar + 1                           # the music is back: a scene on the next bar line
        # the operator's hand
        if operator_commands is not None:
            if self._op is None:
                self._op = operator_commands
            elif operator_commands != self._op:
                self._op = operator_commands
                self._touch_bar = bar
                if not self.paused:
                    self.paused = True                               # homes are kept: what the operator moves is theirs (_own)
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
            if nxt - after < (self.scene_bars if self._was_drop else max(2, self.scene_bars // 2)):
                nxt += self.scene_bars                         # after a drop the new scene gets a whole interval
            if self.quiet:
                nxt += (QUIET_SLOW - 1) * self.scene_bars
            self._next_change = nxt
        if self._theme_due and self._emitted_for != self._next_change:
            self._theme_due = False                                 # a theme's next chapter: on the next bar line
            if self._next_change - bar > 1:
                self._next_change = bar + 1
        young = self._scene_bar is not None and bar + 1 - self._scene_bar < MIN_SCENE_BARS
        if ev and ev["drop"] and self._next_change - bar > 1 and self._emitted_for != self._next_change and not young:
            self._next_change, self._drop_pending = bar + 1, True   # (a scene that has only just come is not cut)
        if bar >= self._next_change - 1 and self._emitted_for != self._next_change:
            out += self._scene(get_state(), self._drop_pending)
            self._scene_bar, self._was_drop = self._next_change, self._drop_pending
            self._emitted_for, self._drop_pending = self._next_change, False
            if self.reason == NOTHING_TO_PLAY:                       # the library may be read, or a clip added, any moment:
                self._next_change, self._emitted_for = bar + 2, None      # look again on the next bar, not a whole scene later
        elif ev is not None:
            every = BREATHE_EVERY[self.effective_style()]
            if self._last_breathe is None or bi - self._last_breathe >= every:
                self._last_breathe = bi
                out += self._breathe(get_state())
        return [c for c in out if c.get("cmd") in EMITS]

    def feed(self, beat, bar_beats, audio):
        """Feed one frame of sound to the energy model (a beat's worth is summed, then fed once per beat). Returns
        {bar, beat_i, ev, back}: `ev` is the energy model's answer on the frame a new beat starts, else None; `back` is
        true on the frame the beat jumped backwards. The Full show's tick calls it; the co-pilot (stage.copilot) calls it on its own pilot, which it never switches on."""
        beat = _num(beat)
        bb = _num(bar_beats, 4.0)
        bb = bb if bb >= 1 else 4.0
        back = self._beat_i is not None and beat <= self._beat_f - REWIND_BEATS
        self._bar_beats, self._beat_f = bb, beat
        bar = int(math.floor((beat + 1e-9) / bb))
        bi = int(math.floor(beat + 1e-9))
        if back:                                                   # resync, MIDI Start, Link join: plan again on the new time line
            self._next_change, self._emitted_for, self._drop_pending, self._last_breathe = None, None, False, None
            self._scene_bar, self._was_drop = None, False
            if self._touch_bar is not None:
                self._touch_bar = bar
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
            n = max(self._lvl_n, 1)
            if self._room_n * 2 >= n:                              # a camera fed the room sensing for most of the beat
                lvl = (1.0 - CROWD_WEIGHT) * lvl + CROWD_WEIGHT * _clamp(self._crowd_sum / self._room_n)
            self._voc_beats.append(self._voc_sum >= VOCAL_SHARE * n and self._lvl_n > 0)
            self.vocal = sum(self._voc_beats) >= VOCAL_BEATS[0]
            ev = self.energy.feed_beat(lvl, kicks)
            if self._lvl_n and lvl < QUIET_LEVEL:
                self._quiet_beats += 1
            else:
                self._quiet_beats = 0
            self.quiet = self._quiet_beats >= QUIET_BARS * bb
            for k in self._watch:
                self._sig_peak[k] = max(self._sig_max.get(k, 0.0), self._sig_peak.get(k, 0.0) * SIGNAL_KEEP)
            self._sig_max = {}
            self._beat_i, self._lvl_sum, self._lvl_n = bi, 0.0, 0
            self._voc_sum, self._crowd_sum, self._room_n = 0, 0.0, 0
        self._lvl_sum += level
        self._lvl_n += 1
        for k in self._watch:
            v = _clamp(_num(audio.get(k)))
            if v > self._sig_max.get(k, 0.0):
                self._sig_max[k] = v
        if _num(audio.get("voice_on")) > 0.5:
            self._voc_sum += 1
        if _num(audio.get("room_on")) > 0.5:
            self._crowd_sum += _clamp(_num(audio.get("room.crowd")))
            self._room_n += 1
        return dict(bar=bar, beat_i=bi, ev=ev, back=back)

    def _grid_after(self, bar):
        n = self.scene_bars
        return (bar // n + 1) * n

    def _allowed(self, s):
        out = []
        for i, l in enumerate(s.get("layers") or ()):
            if not isinstance(l, dict) or l.get("fx") or l.get("ignore"):
                continue
            if i in self.keep or i in self.protect:             # a 3D model in flight, or a clip that plays to its end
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

    def candidates(self, s, drop=False, place=True, avoid=()):
        """Scene choice without launching anything. Returns (choices best first, placement command or None); each choice is
        {key, cells: [[layer, column]], cmds (the cue commands, no GO), score, fit, coherence, favoured, where, playing
        (it is exactly what plays now)}. With
        `place=False` no library clip is ever put into the grid (the co-pilot); keys in `avoid` are scored like what already
        plays. Sets `reason` when there is nothing to choose. The Full show's own scenes come from here too."""
        self._ctx = ([], {})
        allowed = self._allowed(s)
        if not allowed:
            self.reason = "no layer it may use (effect layers and ignore-column layers are left alone)"
            return [], None
        deck = int(_num(s.get("deck"), 0))
        lib, all_cells = self._infos(s)
        lays = s.get("layers") or ()
        kind = {i: layer_kind(lays[i]) for i in allowed}
        self._watch = {w for i in allowed if kind[i] == "accent" for w in (lays[i].get("opens_with") or ()) if isinstance(w, str) and w != "*"}
        cells = {k: v for k, v in all_cells.items() if k[0] in allowed and kind[k[0]] != "hidden"}
        if not cells and any(k[0] in allowed for k in all_cells):
            self.reason = NOTHING_SHOWS
            return [], None
        can_show = [i for i in allowed if kind[i] == "shown"]
        style = self.effective_style()
        e = self.energy.energy
        target = _clamp(target_energy(style, e) + (0.25 if drop else 0.0))
        calm = self.vocal and not drop                             # someone is singing: a calmer, less busy change
        if calm:
            target = _clamp(target - VOCAL_CALM)
        fav = set(self._direction.get("tags", []) + self._direction.get("mood", [])) if (self.ai and self._direction) else set()
        theme, chapter, self._theme_note = self.theme, None, ""
        if theme:
            fav |= set(theme.get("tags", ()))
            place = False                                            # a theme show's grid is built from its plan
            if theme.get("columns"):
                chapter = sorted({c for (_, c) in cells} & set(theme["columns"]))
                name = f'"{theme["title"]}"' if theme.get("title") else "this chapter"
                if chapter:
                    cells = {k: v for k, v in cells.items() if k[1] in chapter}
                    self._theme_note = f". Theme: {name}"
                else:
                    self._theme_note = f". Theme: {name}: the chapter's column is empty, so it plays the whole grid"
        playing = {}
        for k, col in (s.get("playing") or {}).items():
            try:
                playing[int(k)] = int(col) if col is not None else None
            except (TypeError, ValueError):
                continue
        current = [all_cells[(l, c)] for l, c in playing.items() if c is not None and (l, c) in all_cells]
        self._ctx = (current, lib)
        self._grid_now = (playing, all_cells)
        placed_cmd, placed = None, None
        prepared = sorted({c for (_, c) in cells})
        if place and len(prepared) < 2 and len(cells) < SPARSE_CELLS and self._placed < MAX_PLACED and lib:
            placed = self._place(s, deck, can_show or allowed, all_cells, lib, target, current, fav, drop)
            if placed is not None:
                placed_cmd, cell, info = placed
                cells[cell] = info
                self._placed += 1
        if not cells:
            self.reason = NOTHING_TO_PLAY
            return [], placed_cmd
        cands = []
        if len(prepared) >= 2 or chapter:
            for c in prepared:
                sc = [(l, c) for l in allowed if (l, c) in cells]
                cands.append((("col", c), sc))
        else:
            rows = {}
            for (l, c) in sorted(cells):
                rows.setdefault(l, []).append(c)
            n = max(1, min(layer_count(style, e, drop) - (1 if calm else 0), len(rows)))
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
        # a scene on sound-opened layers alone shows nothing unless that sound is there: it is for quiet moments only
        e_ok = not drop and not self.quiet and (e < ACCENT_ENERGY or self.energy.phase in ("calm", "break"))
        sparse, kept = set(), []
        for key, sc in cands:
            if any(kind[l] == "shown" for l, _ in sc):
                kept.append((key, sc))
            elif e_ok and all(self._opens(lays[l]) for l, _ in sc):
                kept.append((key, sc))
                sparse.add(key)
        if cands and not kept:
            self.reason = NOTHING_SHOWS if not e_ok or not self._watch else "nothing that would show right now"
            return [], placed_cmd
        cands = kept
        recent = list(self._history)[-min(HISTORY, len(cands) - 1):] if len(cands) > 1 else []
        now_on = {(l, c) for l, c in playing.items() if c is not None and l in allowed}
        avoid = set(avoid or ())
        out = []
        for key, sc in cands:
            infos = [cells[x] for x in sc]
            ce = sum(i["energy"] for i in infos) / len(infos)
            fit = 1.0 - abs(ce - target)
            score = fit
            coh = None
            if current:
                coh = sum(coherence(i, c) for i in infos for c in current) / (len(infos) * len(current))
                score += (-0.3 if drop else 0.45) * coh
            hits = 0
            if fav:
                hits = sum(1 for i in infos if i["words"] & fav)
                score += 0.4 * hits / len(infos)
            if key in sparse:
                score += ACCENT_BONUS
            if key[0] == "col":
                score += WAIT_BONUS * (self._turn - self._shown.get(key, 0))    # the longer unseen, the more welcome
            plays = bool(now_on) and set(sc) == now_on
            if key == self._current or plays or key in avoid:
                score -= 3.0                                     # never "change" to what already plays
            elif key in recent:
                score -= 1.5
            score += self.rng.random() * 0.2
            sc = sorted(sc)
            where = f"column {key[1] + 1}" if key[0] == "col" else ", ".join(f"layer {l + 1} clip {c + 1}" for l, c in sc)
            out.append(dict(key=key, cells=[list(x) for x in sc], cmds=self._cue_cmds(s, deck, allowed, key, sc), score=score,
                            fit=fit, coherence=coh, favoured=sorted({w for i in infos for w in i["words"] & fav})[:4] if hits else [],
                            energy=ce, where=where, playing=plays))
        out.sort(key=lambda d: -d["score"])                     # stable: equal scores keep their order (the first wins)
        return out, placed_cmd

    def _opens(self, l):
        """Has the sound that opens this accent layer been there lately? ("*": something other than sound opens it.)"""
        w = [x for x in (l.get("opens_with") or ()) if isinstance(x, str)]
        return "*" in w or any(self._sig_peak.get(x, 0.0) >= ACCENT_ALIVE for x in w)

    def _cue_cmds(self, s, deck, allowed, key, sc):
        if key[0] == "col" and self.layers is None and not self.keep and not self.protect:
            return [dict(cmd="cue_column", deck=deck, column=key[1])]
        out = [dict(cmd="cue_only", deck=deck, layer=sc[0][0], column=sc[0][1])]
        for l, c in sc[1:]:
            out.append(dict(cmd="cue_cell", deck=deck, layer=l, column=c))
        for i, l in enumerate(s.get("layers") or ()):
            if i not in allowed and isinstance(l, dict) and not l.get("fx") and not l.get("ignore"):
                out.append(dict(cmd="uncue", layer=i))
        return out

    def _morphs_into(self, cells):
        """Does this change put a 3D model where another 3D model plays (same layer)? Then the GO is a 3D morph; the
        layers that change anything else fade for the same length (stage.transport)."""
        if not self.morph:
            return False
        playing, all_cells = self._grid_now
        for l, c in cells:
            old, new = all_cells.get((l, playing.get(l))), all_cells.get((l, c))
            if (old and new and str(old.get("id", "")).startswith("model:") and str(new.get("id", "")).startswith("model:")
                    and old["id"] != new["id"]):
                return True
        return False

    def steer(self, d):
        """Set the AI direction directly (the co-pilot's own pilot, which is never switched on). None clears it."""
        self._direction = clean_direction(d) if d else None

    def _scene(self, s, drop):
        choices, placed_cmd = self.candidates(s, drop)
        out = [placed_cmd] if placed_cmd else []
        if not choices:
            return out
        best = choices[0]
        key = best["key"]
        if best["playing"]:                                         # the one usable choice: never restart what already plays
            self.reason = f"holding {best['where']}: it is the only choice and it already plays" + self._theme_note
            return out
        style = self.effective_style()
        current, lib = self._ctx
        out += best["cmds"]
        tr = dict(DROP_TRANSITION if (drop and style != "calm") else TRANSITION[style])
        if tr["kind"] != "cut" and self._morphs_into(best["cells"]):   # a 3D model follows a 3D model: it re-forms into it
            tr = morph_transition(style, self._scenes)
        out.append(dict(cmd="go", unit="bar", transition=tr))
        self.shown(key)
        self._scenes += 1
        self.reason = ("drop: " if drop else "") + f"scene {self._scenes} ({style}{', vocals' if (self.vocal and not drop) else ''}): {best['where']}"
        self.reason += self._theme_note
        if self.quiet:
            self.reason += f". No sound: slow changes (every {self.scene_bars * QUIET_SLOW} bars)"
        if self.ai and not self._dir_pending and (self._scenes - 1) % AI_EVERY == 0:
            self._dir_pending = True
            self._want_dir = self.direction_context(current, lib)
        return out

    def shown(self, key):
        """This scene goes on screen (the Full show launched it, or the operator took the co-pilot's idea)."""
        self._history.append(key)
        self._current = key
        self._turn += 1
        self._shown[key] = self._turn

    def direction_context(self, current=None, lib=None):
        if current is None:
            current, lib = getattr(self, "_ctx", ([], {}))
        return dict(style=self.style, energy=round(self.energy.energy, 3), phase=self.energy.phase,
                    playing_tags=sorted({w for i in current for w in i["words"]})[:16],
                    library_tags=sorted({w for r in list((lib or {}).values())[:200] for w in _words(r.get("tags"))})[:40])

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
        stable = [i for i, l in enumerate(s.get("layers") or ()) if isinstance(l, dict) and l.get("stable")
                  and not l.get("fx")]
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
        if stable and (lib.get(best["id"], {}).get("clip") or {}).get("kind") == "long":
            for l in stable:                                          # a long clip goes to the stable layer when it has room
                col = next((c for c in range(ncols) if (l, c) not in all_cells), None)
                if col is not None:
                    cell = (l, col)
                    break
        return dict(cmd="slot_from_library", deck=deck, layer=cell[0], column=cell[1], clip_id=best["id"]), cell, best

    # ---------------------------------------------------------------- breathing
    def _controls(self, s):
        """Every layer opacity and effect mix in the state: {identity: (path, value, layer index, effect or None)}. The
        identity is the layer's `uid` and the effect's `key` when the state carries them (the engine's does), else their
        indexes: an edit that removes or inserts a layer or an effect never moves the pilot's memory onto a neighbour."""
        out = {}
        for i, l in enumerate(s.get("layers") or ()):
            if not isinstance(l, dict):
                continue
            lk = l.get("uid", i)
            out[("o", lk)] = (f"layer/{i}/opacity", _num(l.get("opacity"), None), i, None)
            for j, fx in enumerate(l.get("effects") or ()):
                if isinstance(fx, dict):
                    out[("m", lk, fx.get("key", j))] = (f"layer/{i}/fx/{j}/mix", _num(fx.get("mix"), None), i, fx)
        return out

    def _own(self, key, val):
        """Is the control still where the pilot put it? (Its last value, or the one before: a step may be on its way.)"""
        if val is None or key not in self._mine:
            return False
        return abs(val - self._mine[key]) < SAME or abs(val - self._was.get(key, self._mine[key])) < SAME

    def _forget(self, key):
        for d in (self._homes, self._mine, self._target, self._was, self._where):
            d.pop(key, None)
        if self._path == key:
            self._path = None

    def _breathe(self, s):
        style = self.effective_style()
        playing = set()
        for k, col in (s.get("playing") or {}).items():
            try:
                playing.add(int(k))
            except (TypeError, ValueError):
                pass
        ctl = self._controls(s)
        for key in [k for k in self._mine if k not in ctl or not self._own(k, ctl[k][1])]:
            self._forget(key)                                       # gone, or someone else moved it: theirs, a new home next time
        allowed = set(self._allowed(s))
        paths = {}
        for key, (path, val, i, fx) in ctl.items():
            if i not in allowed or i not in playing or val is None:
                continue
            if fx is None:
                if val >= OPACITY_FLOOR:
                    paths[key] = (path, val, OPACITY_FLOOR, 0.25)
            elif fx.get("kind") not in FLASHY_FX and fx.get("enabled", True) and val >= MIX_FLOOR:
                paths[key] = (path, val, MIX_FLOOR, 0.3)
        if not paths:
            return []
        if self._path not in paths:
            self._path = self.rng.choice(sorted(paths, key=lambda k: paths[k][0]))
        key = self._path
        path, val, floor_, depth = paths[key]
        home = self._homes.setdefault(key, val)
        cur = self._mine.get(key, val)
        if key not in self._target:
            lo = max(floor_, home - depth)
            self._target[key] = round(lo + (home - lo) * self.rng.random(), 4)
        tgt = self._target[key]
        step = STEP[style]
        nv = cur + max(-step, min(step, tgt - cur))
        nv = round(_clamp(nv, max(floor_, home - depth), max(home, floor_)), 4)
        if abs(nv - tgt) < 1e-6:
            del self._target[key]
            self._path = None                                       # the next step picks another control
        if abs(nv - cur) < 1e-9:
            return []
        self._was[key], self._mine[key], self._where[key] = cur, nv, path
        return [dict(cmd="set", path=path, value=nv, g="showpilot")]

    def held(self, s=None):
        """[(path, home)] of the controls that are away from their home and still the pilot's own: what a switch-off puts
        back, and what a saved show holds in place of the pilot's small moves. With a state, a control someone else moved
        or removed is left out and the path is where the control is now; without one, the path it was last moved at."""
        ctl = self._controls(s) if isinstance(s, dict) else None
        out = []
        for key, v in self._mine.items():
            home = self._homes.get(key)
            if home is None or abs(v - home) <= 1e-9:
                continue
            if ctl is None:
                out.append((self._where[key], home))
            elif key in ctl and self._own(key, ctl[key][1]):
                out.append((ctl[key][0], home))
        return sorted(out)

    def _restore(self, s=None):
        out = [dict(cmd="set", path=p, value=h, g="showpilot") for p, h in self.held(s)]
        self._homes, self._mine, self._target, self._path, self._was, self._where = {}, {}, {}, None, {}, {}
        return out
