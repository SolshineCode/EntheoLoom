"""Multi-band, section-aware reactivity: the `rx.*` signals and the "rich" reactive preset. Pure Python, no GL.

Shared by live Stage and the offline music-video renderer: the engine owns one `Reactor`, feeds it the frame's
analyser features and clock, and adds the `rx.*` signals to the frame's signals. Drivers (kind audio) read them like
any other sound source; `preset()` is the list of effect and driver commands that turns them into a picture.

What the signals are (all 0..1, every one already scaled by --reactivity and the section):

  rx.kick     bass: jumps on a kick, decays in beats (0.35). Drives the scale punch and the warp depth.
  rx.snare    snare / clap: jumps on a snare, decays fast (0.2 beat). Drives the RGB split, the zoom blur and a brief
              zoom-out kick.
  rx.hat      hats / highs: jumps on a hat, decays very fast (0.1 beat). Drives edge sparkle.
  rx.bass     the low band, followed with a fast attack and half a beat of release. Drives the warp depth.
  rx.mid      the mid band, followed slowly. Drives colour saturation.
  rx.centroid the spectral centroid of the eight bands (0 = dark, 1 = bright), smoothed. Drives the hue shift.
  rx.energy   overall loudness, followed over about two beats. Drives the feedback trails and their tunnel zoom.
  rx.density  onsets per beat over the last two bars. Drives the kaleidoscope's segments.
  rx.beat     a pulse locked to the CLOCK's beat, not to a detected onset: 1 on the beat, 0 a beat later. It slow-ins the
              camera on every beat, so a clip with no motion peaks still visibly hits the beat.
  rx.roll     0.5 +- 0.5 sine over one bar (0.5 at reactivity 0): the camera's slow roll, once per bar.
  rx.accent   the downbeat: 1 on a phrase start (every 4th bar), 0.55 on the other bars, decaying over about a beat.
  rx.flash    the full-frame luminance pulse, the only signal that changes the picture's overall brightness. See below.
  rx.drop     1 while the music is in a "drop", decaying. Drives the kaleidoscope's mix.
  rx.build    how far a build has risen (0..1). Informational.
  rx.gain     the section's scale on everything above (0..1, breakdown low, drop high). Informational.

Sections (causal: only what has been heard so far). Once a beat the loudness of the last bar is compared with the
twelve beats before it and with the loudest recent bar: a clear jump up (about 3 dB) is a DROP (held for eight bars, relaxing
after four); a steady rise over two bars is a BUILD; a fall below 82 % of the recent peak is a BREAKDOWN until it comes
back over 90 %; otherwise the music is in its groove. The scale is 0.45 in a breakdown, 0.8 to 1.2 across a build, 1.35
at the start of a drop and 1.0 in the groove, eased over about a beat on the way up and two on the way down. Every
bar line gives an accent (phrase starts are larger).

Reactivity (0 to 2, default 1) multiplies all of it: the signals are scaled by reactivity / 2 and the preset's
amounts are set for 2, so 1 is the intended look, 0 leaves the picture alone and 2 doubles every move.

Safety. The flash limiter (stage.safety / the compositor's output limiter) is a separate, opt-in switch; this module
never turns it on and has no say over it. Independently of it, the preset's brightness pulse is bounded by
construction, at any reactivity: `rx.flash` is at most 1 and the preset adds FLASH_MAX_DELTA (a quarter of full
brightness) at 1, so no frame is brightened by more than that, and the Reactor lets one flash start at most every
1 / FLASH_MAX_HZ seconds, so full-frame flashing never exceeds FLASH_MAX_HZ (3 Hz). At the default reactivity 1 a
flash is half of that. This does not make a strobing clip safe: the opt-in limiter exists for that."""
import math
from collections import deque

SIGNALS = ("rx.kick", "rx.snare", "rx.hat", "rx.bass", "rx.mid", "rx.centroid", "rx.energy", "rx.density", "rx.beat",
           "rx.roll", "rx.accent", "rx.flash", "rx.drop", "rx.build", "rx.gain")
LEVEL_MIN, LEVEL_MAX, LEVEL_DEFAULT = 0.0, 2.0, 1.0
PRESETS = ("rich", "off")

# Flash safety (documented in the module text, in --help and in README "Reactivity").
FLASH_MAX_DELTA = 0.25        # the most a frame's brightness is raised by the reactive flash, as a share of full brightness
FLASH_MAX_HZ = 3.0            # full-frame flashes start at most this often
FLASH_DECAY_BEATS = 0.3

DECAY_BEATS = dict(kick=0.35, snare=0.2, hat=0.1)
SECTION_GAIN = dict(breakdown=0.45, groove=1.0, drop=1.35)
DROP_HOLD_BEATS, DROP_RELAX_BEATS = 32, 16
BEATS_PER_BAR_DEFAULT = 4.0


def parse_level(v):
    """The reactivity as a float in 0..2 (None is the default 1.0). ValueError for anything else."""
    if v is None:
        return LEVEL_DEFAULT
    if isinstance(v, bool):
        raise ValueError("reactivity must be a number from 0 to 2")
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError("reactivity must be a number from 0 to 2") from None
    if not math.isfinite(f) or not LEVEL_MIN <= f <= LEVEL_MAX:
        raise ValueError("reactivity must be a number from 0 to 2")
    return f


def _clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def _num(sig, key, default=0.0):
    v = sig.get(key)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else default


class Reactor:
    """Turns one frame of analyser features and clock into the rx.* signals. Causal and cheap (a few dozen float
    operations a frame). `step(sig, dt)` returns {name: 0..1}."""

    def __init__(self, level=LEVEL_DEFAULT):
        self.level = parse_level(level)
        self.t = 0.0                                     # seconds run (the flash's 3 Hz rule)
        self.section = "groove"                          # groove | build | drop | breakdown
        self.reset()

    def reset(self):
        self._beat = None
        self._cnt = {}
        self._env = dict(kick=0.0, snare=0.0, hat=0.0, accent=0.0, flash=0.0)
        self._bass = self._mid = self._energy = 0.0
        self._cent = 0.5
        self._density = 0.0
        self._bar = None
        self._beat_i = None
        self._acc_e, self._acc_n, self._acc_on = 0.0, 0, 0
        self._E, self._D = deque(maxlen=48), deque(maxlen=48)
        self._ref = 0.0
        self._gain = 1.0
        self._drop_at = None
        self._rise2 = 0.0
        self._last_flash = -1.0e9
        self.section = "groove"

    def set_level(self, level):
        self.level = parse_level(level)

    # ---------------------------------------------------------------------------- sections
    def _beat_done(self, beat_no):
        """A beat is complete: file its loudness and onset count, then judge the section."""
        n = max(self._acc_n, 1)
        self._E.append(self._acc_e / n)
        self._D.append(float(self._acc_on))
        self._acc_e, self._acc_n, self._acc_on = 0.0, 0, 0
        E = list(self._E)
        if len(E) < 8:
            return
        short = sum(E[-4:]) / 4.0
        before = sum(E[-8:-4]) / 4.0
        older = sum(E[-12:-8]) / 4.0 if len(E) >= 12 else before
        self._ref = max(self._ref * 0.996, short)
        ref = max(self._ref, 1e-6)
        jump = short - before                                # this bar against the one before
        self._rise2 = max(0.0, short - older)                # and against the one before that: a build keeps rising
        sec = self.section
        if sec == "drop":
            held = beat_no - (self._drop_at or beat_no)
            if held > DROP_HOLD_BEATS or short < 0.85 * ref:
                sec = "groove"
        if sec != "drop":
            if jump > 0.06 and short >= 0.9 * ref:
                sec, self._drop_at = "drop", beat_no
            elif sec == "breakdown":
                if short > 0.9 * ref:
                    sec = "groove"
            elif short < 0.82 * ref:
                sec = "breakdown"
            elif self._rise2 > 0.05 and jump > 0.01:
                sec = "build"
            elif sec == "build" and self._rise2 < 0.02:
                sec = "groove"
        self.section = sec

    def _section_gain(self, beat_no):
        sec = self.section
        if sec == "drop":
            held = max(0.0, beat_no - (self._drop_at or beat_no))
            relax = _clamp((held - DROP_RELAX_BEATS) / DROP_RELAX_BEATS)
            return SECTION_GAIN["drop"] + (1.1 - SECTION_GAIN["drop"]) * relax
        if sec == "build":
            return 0.8 + 0.4 * _clamp(self._rise2 / 0.12)
        return SECTION_GAIN.get(sec, 1.0)

    # ---------------------------------------------------------------------------- the frame
    def step(self, sig, dt):
        dt = float(dt) if isinstance(dt, (int, float)) and math.isfinite(dt) and dt > 0 else 0.0
        self.t += dt
        bpm = _num(sig, "bpm", 120.0)
        bpm = bpm if 20.0 <= bpm <= 400.0 else 120.0
        bpb = _num(sig, "beats_per_bar", BEATS_PER_BAR_DEFAULT)
        bpb = bpb if bpb >= 1.0 else BEATS_PER_BAR_DEFAULT
        beat = _num(sig, "beat", 0.0)
        db = beat - self._beat if self._beat is not None else None
        if db is None or db < 0.0 or db > 2.0:               # the first frame, a reset or a jump: step by the frame
            db = dt * bpm / 60.0
        self._beat = beat
        s = self.level / LEVEL_MAX

        # ---- hits: the analyser's counters
        hits = {}
        for name in ("kick", "snare", "hat", "onset"):
            n = _num(sig, f"{name}_n", 0.0)
            old = self._cnt.get(name)
            hits[name] = old is not None and n > old
            self._cnt[name] = n
        low, mid, high = (_clamp(_num(sig, k)) for k in ("low", "mid", "high"))
        level = _clamp(_num(sig, "level"))
        if hits["onset"]:
            self._acc_on += 1

        # ---- decays in beats
        for name, tau in DECAY_BEATS.items():
            self._env[name] *= math.exp(-db / tau)
        self._env["accent"] *= math.exp(-db / 0.6)
        self._env["flash"] *= math.exp(-db / FLASH_DECAY_BEATS)
        if hits["kick"]:
            self._env["kick"] = max(self._env["kick"], 0.7 + 0.3 * _clamp(low * 1.3))
        if hits["snare"]:
            self._env["snare"] = max(self._env["snare"], 0.7 + 0.3 * _clamp(mid * 1.3))
        if hits["hat"]:
            self._env["hat"] = max(self._env["hat"], 0.6 + 0.4 * _clamp(high * 1.3))

        # ---- bar line accent
        bar = math.floor((beat + 1e-6) / bpb)
        accent_new = 0.0
        if self._bar is not None and bar != self._bar:
            accent_new = 1.0 if bar % 4 == 0 else 0.55
            self._env["accent"] = max(self._env["accent"], accent_new)
        self._bar = bar

        # ---- followers
        def follow(old, target, att, rel):
            tau = att if target > old else rel
            return target if tau <= 0 else old + (target - old) * (1.0 - math.exp(-db / tau))
        self._bass = follow(self._bass, low, 0.05, 0.5)
        self._mid = follow(self._mid, mid, 0.25, 1.0)
        self._energy = follow(self._energy, level, 0.5, 2.0)
        bands = [_clamp(_num(sig, f"band{i}")) for i in range(8)]
        tot = sum(bands)
        if tot > 1e-3:
            self._cent = follow(self._cent, sum(i * b for i, b in enumerate(bands)) / tot / 7.0, 0.5, 0.5)

        # ---- sections: loudness per beat
        self._acc_e += 0.85 * level + 0.15 * low
        self._acc_n += 1
        bi = math.floor(beat + 1e-6)
        if self._beat_i is None:
            self._beat_i = bi
        elif bi != self._beat_i:
            if bi == self._beat_i + 1:
                self._beat_done(bi)
            else:                                             # a jump: start the bar over
                self._acc_e, self._acc_n, self._acc_on = 0.0, 0, 0
            self._beat_i = bi
        target = self._section_gain(bi)
        self._gain = follow(self._gain, target, 0.5, 2.0)
        dens_target = _clamp(sum(list(self._D)[-8:]) / 8.0 / 2.0)
        self._density = follow(self._density, dens_target, 1.0, 2.0)

        amp = min(1.0, s * self._gain)                       # the scale on every event
        ph = beat - math.floor(beat + 1e-6)
        bar_ph = ((beat + 1e-6) / bpb) % 1.0

        # ---- the flash: luminance. Capped, and never more often than FLASH_MAX_HZ.
        trig = hits["kick"] or accent_new > 0.0
        if trig and self.t - self._last_flash >= 1.0 / FLASH_MAX_HZ - 1e-9:
            self._last_flash = self.t
            self._env["flash"] = max(self._env["flash"], 1.0 if accent_new >= 1.0 else 0.75)
        accent = self._env["accent"]
        boost = 1.0 + 0.4 * accent
        drop = 0.0
        if self.section == "drop":
            drop = _clamp(1.0 - max(0.0, beat_no_held(self, bi)) / (2.0 * DROP_HOLD_BEATS))
        build = _clamp(self._rise2 / 0.12) if self.section == "build" else 0.0
        out = {
            "rx.kick": min(1.0, self._env["kick"] * amp * boost),
            "rx.snare": min(1.0, self._env["snare"] * amp),
            "rx.hat": min(1.0, self._env["hat"] * amp),
            "rx.bass": min(1.0, self._bass * amp),
            "rx.mid": min(1.0, self._mid * amp),
            "rx.centroid": min(1.0, self._cent * s),
            "rx.energy": min(1.0, self._energy * amp),
            "rx.density": min(1.0, self._density * s * 2.0 * min(1.0, self._gain)),
            "rx.beat": min(1.0, (1.0 - ph) ** 3 * amp),
            "rx.roll": 0.5 + 0.5 * math.sin(2.0 * math.pi * bar_ph) * min(1.0, s * 1.5),
            "rx.accent": min(1.0, accent * amp),
            "rx.flash": min(1.0, self._env["flash"] * min(1.0, s * self._gain)),
            "rx.drop": min(1.0, drop * s * 2.0),
            "rx.build": min(1.0, build * s * 2.0),
            "rx.gain": min(1.0, self._gain / 1.5) * (1.0 if s > 0 else 0.0),
        }
        return {k: float(_clamp(v)) for k, v in out.items()}


def beat_no_held(r, bi):
    return bi - (r._drop_at if r._drop_at is not None else bi)


# ------------------------------------------------------------------------------------------------ the preset
def preset(name="rich"):
    """Commands (existing and `camera` effects, existing drivers) for the rich reactive chain on the composition. The
    amounts are set for reactivity 2: the Reactor scales its signals by reactivity / 2."""
    if name in (None, "off"):
        return []
    if name != "rich":
        raise ValueError(f"unknown reactive preset {name!r} (rich or off)")
    chain = ("camera", "displace", "kaleidoscope", "trails", "rgb_split", "blur_radial", "edges", "color")
    idx = {t: i for i, t in enumerate(chain)}
    cmds = [dict(cmd="fx_add", target="comp", type=t) for t in chain]

    def path(t, p):
        return f"comp/fx/{idx[t]}/{p}"

    def setv(t, p, v):
        cmds.append(dict(cmd="set", path=path(t, p), value=v))

    def drive(t, p, source, amount=None, mode="add", lo=None, hi=None, curve="lin"):
        spec = dict(kind="audio", source=source, mode=mode, attack_ms=0.0, release_ms=0.0, curve=curve)
        if mode == "range":
            spec.update(lo=lo, hi=hi)
        else:
            spec["amount"] = amount
        cmds.append(dict(cmd="driver_add", path=path(t, p), spec=spec))

    # resting values: effects that would change the picture on their own start neutral
    setv("kaleidoscope", "mix", 0.0)
    setv("kaleidoscope", "folds", 6)
    setv("trails", "amount", 0.0)
    setv("rgb_split", "amount", 0.0)
    setv("blur_radial", "amount", 0.0)
    setv("edges", "mix", 0.0)
    setv("edges", "width", 1.5)
    setv("displace", "amount", 0.0)
    setv("displace", "scale", 3.0)
    setv("displace", "speed", 0.8)
    # bass / kick: scale punch and warp depth; the clock's beat: a slow-in on every beat; the bar: roll and a phrase hit
    drive("camera", "amount", "rx.kick", 0.18)
    drive("camera", "amount", "rx.beat", 0.07)
    drive("camera", "amount", "rx.accent", 0.08)
    drive("camera", "amount", "rx.snare", -0.1)                       # snare: a brief zoom-out kick
    drive("camera", "rotate", "rx.roll", mode="range", lo=0.485, hi=0.515)
    drive("camera", "rotate", "rx.accent", 0.012)
    drive("displace", "amount", "rx.kick", 0.4)
    drive("displace", "amount", "rx.bass", 0.3)
    # snare / clap: chromatic split and a radial blur
    drive("rgb_split", "amount", "rx.snare", 1.0)
    drive("rgb_split", "angle", "rx.roll", mode="range", lo=0.0, hi=0.5)
    drive("blur_radial", "amount", "rx.snare", 0.8)
    # hats / highs: edge sparkle
    drive("edges", "mix", "rx.hat", 0.6)
    # mids and the spectral centroid: hue and saturation
    drive("color", "hue", "rx.centroid", 0.3)
    drive("color", "saturation", "rx.mid", 0.3)
    # loudness and onset density: feedback trails with a tunnel zoom, and the kaleidoscope's segments (open in a drop)
    drive("trails", "amount", "rx.energy", 0.45)
    drive("trails", "zoom", "rx.density", 0.12)
    drive("kaleidoscope", "folds", "rx.density", mode="range", lo=0.08, hi=0.4)
    drive("kaleidoscope", "mix", "rx.drop", 0.5)
    # luminance: the only brightness pulse, bounded (see the module text)
    drive("color", "brightness", "rx.flash", FLASH_MAX_DELTA / 2.0)      # brightness is an offset, -1..1: half the range
    return cmds
