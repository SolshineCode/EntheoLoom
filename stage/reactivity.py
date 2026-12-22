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
  rx.phrase   the phrase start only (every 4th bar) and the start of a drop: 1, easing out over about two beats. Drives the
              kaleidoscope, so it opens once a phrase instead of every bar.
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

Hits come from one of two places. Live, from the analyser's counters (causal: a hit is heard a block late, and a compressed
mix can hide kicks). Offline, from a whole-file schedule (`set_schedule`, built by stage.lookahead): the render can see the
whole song, so a hit is placed on the frame that holds it (zero latency), is as large as it is against its own passage, and
a kick off the beat grid is weighted down. Either way an envelope rises over about 12 ms (never a one-frame square) and
decays in beats, hat hits below HAT_MIN_STRENGTH are dropped, and the full-frame flash is for strong hits and the bar line
only (a flash per kick reads as strobing).

Reactivity (0 to 2, default 1) multiplies all of it: the signals are scaled by reactivity / 2 and the preset's
amounts are set for 2, so 1 is the intended look, 0 leaves the picture alone and 2 doubles every move.

Safety. Flash safety is OPT-IN ONLY: by default the chain is not capped, so a kick can punch the brightness, contrast and
colour as hard as the preset says. The Reactor takes the engine's own flash-limiter state (`safe`, True only when the user
has switched the output flash limiter on: `--flash-limit`, or ctl settings flash_limit). While it is on, `rx.flash` is
bounded to SAFE_FLASH_CEILING (the preset then adds at most FLASH_MAX_DELTA, a quarter of full brightness) and a flash may
start at most every 1 / FLASH_MAX_HZ seconds, so full-frame flashing stays at or under FLASH_MAX_HZ (3 Hz), beside the
limiter itself. This module never turns the limiter on and neither does the reactivity setting; with safe=False (the
default) nothing is capped."""
import bisect
import math
from collections import deque

SIGNALS = ("rx.kick", "rx.snare", "rx.hat", "rx.bass", "rx.mid", "rx.centroid", "rx.energy", "rx.density", "rx.beat",
           "rx.roll", "rx.accent", "rx.phrase", "rx.flash", "rx.drop", "rx.build", "rx.gain")
LEVEL_MIN, LEVEL_MAX, LEVEL_DEFAULT = 0.0, 2.0, 1.0
PRESETS = ("rich", "off")
PULSE_SIGNAL = "rx.pulse"                                # -1..1, so not one of SIGNALS (drivers read 0..1); the transport reads it
FOOTAGE_PULSE = dict(off=0.0, subtle=0.08, strong=0.45)   # --footage-pulse: the footage's speed swell on a kick, as a share of its speed
PULSE_BEATS = 1.0                                        # the swell lasts one beat: cos(pi * t / beat), ahead then behind, net zero
PULSE_MIN_PEAK = 0.3                                     # a kick smaller than this (of its passage) does not move the footage

# Flash safety (documented in the module text, in --help and in README "Reactivity").
BRIGHT_AMOUNT = 0.45          # the preset's brightness share of its range (-1..1): +0.9 at rx.flash = 1
BRIGHT_PRESET_SHARE = 0.5     # the preset uses this share of BRIGHT_AMOUNT (a +0.2 lift at the default level, never a white-out); the limiter maths below stays on the full amount, so it is only ever safer
FLASH_MAX_DELTA = 0.25        # WITH THE OPT-IN FLASH LIMITER ON: the most a frame's brightness is raised by the flash (of full)
SAFE_FLASH_CEILING = FLASH_MAX_DELTA / (2.0 * BRIGHT_AMOUNT)
FLASH_MAX_HZ = 3.0            # WITH THE LIMITER ON: full-frame flashes start at most this often
FLASH_DECAY_BEATS = 0.12

DECAY_BEATS = dict(kick=0.35, snare=0.2, hat=0.1)
ATTACK_S = dict(kick=0.014, snare=0.014, hat=0.01)         # the envelope rises over about this long: one to two frames at 60 fps
DECAY_MIN_S = dict(kick=0.15, snare=0.11, hat=0.06)       # a tail is never shorter than this in seconds, whatever the tempo
KICK_WEIGHT = (1.0, 0.45, 0.7, 0.45)                      # the bar line is the big punch, beat 3 the medium one, beats 2 and 4 small
KICK_WEIGHT_STEADY = (1.0, 0.8, 0.9, 0.8)                 # in a steady four-on-the-floor passage (stage.kickgrid) every kick reads
MOMENT_TOL_S = 0.06                                       # an effect this close to a footage moment belongs to it
MOMENT_OTHER = 0.25                                       # with footage moments set, a hit away from one is this share of itself
MOMENT_SHARES = (("rx.flash", 0.3), ("rx.beat", 0.2), ("rx.snare", 0.3), ("rx.phrase", 0.15), ("rx.drop", 0.15))
# ... and the flash, the every-beat nod, the snare's blur and the phrase's kaleidoscope step back: the footage is the event
SNARE_WEIGHT_BACKBEAT = 0.5                                # a backbeat snare is texture ...
SNARE_WEIGHT_PHRASE = 1.0                                  # ... except the end of every second bar (a fill / turnaround)
SNARE_WEIGHT_OTHER = 0.3
REFRACTORY_BEATS = dict(kick=0.4, snare=0.4, hat=0.2)         # live hearing: a band cannot re-fire sooner than this (rolling bass, flams)
HAT_MIN_STRENGTH = 0.3                                    # scheduled hats smaller than this (of their passage) are ignored
KICK_FLASH_MIN = 0.8                                      # a kick flashes the frame only when its envelope peak is this high
SECTION_GAIN = dict(breakdown=0.35, groove=1.0, drop=1.35)
PRESENCE_LO_DB, PRESENCE_SPAN_DB, PRESENCE_MIN = -14.0, 10.0, 0.15   # quiet passages: from -14 dB (the minimum) to -4 dB (full)
BEAT_HEARD_BEATS = 2.0
BAR_FLASH_KICK_BEATS, BAR_FLASH_UNHEARD = 0.35, 0.25               # a bar-line flash with no kick on it is a quarter size
CAMERA_SUM_MAX = 0.55                                     # the most the preset's camera scale drivers add up to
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
        self._loud = None
        self._kick_beat = -1e9
        self._pulse_beat, self._pulse_k, self._pulse_amt = -1e9, 0.0, 0.0
        self._chroma, self._roll = 1.0, 1.0              # what the picture on screen can take (set_content)
        self._steady = []                                # times of the kicks in steady four-on-the-floor passages
        self._moments = None                             # [(s from the downbeat, strength)]: the footage's own moments, offline only
        self._sched = None                               # {band: (times in s from the downbeat, strengths)}, offline only
        self._sp = {}
        self._hit_at = {}
        self.section = "groove"                          # groove | build | drop | breakdown
        self.reset()

    def reset(self):
        self._beat = None
        self._cnt = {}
        self._env = dict(kick=0.0, snare=0.0, hat=0.0, accent=0.0, flash=0.0, phrase=0.0)   # targets (decay in beats)
        self._out = dict(kick=0.0, snare=0.0, hat=0.0)                                     # what the picture gets (attack eased)
        self._sp = {}
        self._hit_at = {}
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
        self._prev_bi = None
        self._sec_prev = "groove"
        self._phr = 0.0
        self.section = "groove"

    def set_footage_pulse(self, mode):
        """`rx.pulse`: a speed swell of the footage on each kick that has enough weight: +amount at the kick, crossing zero half
        a beat later and ending at -amount a beat on (cos over one beat, so the beat's net displacement is zero and the
        clips' phase stays on the grid). Read by stage.transport as a multiplier on the clips' playback speed. `mode`:
        off (default), subtle (8 %), strong (45 %). The pulse follows the same kicks as everything else, so on a whole-file
        schedule it starts on the frame that holds the kick."""
        key = "off" if mode in (None, False, "") else str(mode).strip().lower()
        if key not in FOOTAGE_PULSE:
            raise ValueError(f"footage pulse must be one of {', '.join(FOOTAGE_PULSE)}, not {mode!r}")
        self._pulse_amt = FOOTAGE_PULSE[key]

    def set_schedule(self, sched):
        """Use a whole-file hit schedule instead of the analyser's kick/snare/hat counters: `{band: dict(t=seconds from
        the downbeat, strength=0..1)}` for kick, snare and hat (stage.lookahead.schedule). None goes back to live hearing."""
        if sched is None:
            self._sched = None
            return
        kick = sched.get("kick") or {}
        self._steady = sorted(float(t) for t, f in zip(kick.get("t", ()), kick.get("steady", ())) if f)
        self._sched = {}
        for band in ("kick", "snare", "hat"):
            d = sched.get(band) or dict(t=[], strength=[])
            ts = [float(v) for v in d["t"]]
            st = [float(v) for v in d["strength"]]
            order = sorted(range(len(ts)), key=lambda i: ts[i])
            self._sched[band] = ([ts[i] for i in order], [st[i] for i in order])
        self._sp = {}

    def add_moments(self, moments):
        """The instants at which the FOOTAGE does something (stage.footagesync: [(seconds from the downbeat, strength)]). Once any
        are given the hits serve them: one on a moment keeps its size (at least the moment's), any other shrinks to MOMENT_OTHER,
        and a bar line that is no moment does not flash. Offline only; without moments nothing changes."""
        self._moments = sorted((self._moments or []) + [(float(t), float(s)) for t, s in moments])

    def _near(self, times, tau, tol):
        i = bisect.bisect_left(times, tau - tol)
        return i if i < len(times) and times[i] <= tau + tol else None

    def _moment(self, tau):
        """The strength of the footage moment at tau, 0.0 for none, None when no moments were given."""
        if self._moments is None:
            return None
        i = self._near([t for t, _ in self._moments], tau, MOMENT_TOL_S)
        return 0.0 if i is None else self._moments[i][1]

    @staticmethod
    def _metrical_weight(band, beat, bpb):
        """Where in the bar a scheduled hit falls decides how big it is (a hierarchy: bar line > beat 3 > beats 2 and 4)."""
        if band == "hat":
            return 1.0
        pos = int(math.floor(beat + 0.5))                    # the nearest beat: a hit a little early or late is still that beat
        in_bar, bar_i = pos % int(bpb), (pos // int(bpb))
        if band == "kick":
            return KICK_WEIGHT[in_bar % len(KICK_WEIGHT)]
        if in_bar == int(bpb) - 1:                           # beat 4: the fill / turnaround of every second bar
            return SNARE_WEIGHT_PHRASE if bar_i % 2 == 1 else SNARE_WEIGHT_BACKBEAT
        return SNARE_WEIGHT_BACKBEAT if in_bar == 1 else SNARE_WEIGHT_OTHER

    def _scheduled_hits(self, beat, bpm, db, dt):
        """{band: strength or None} for the hits whose time falls in this frame (or the half frame after it)."""
        tau = beat * 60.0 / bpm
        half = 0.5 * dt
        res = {}
        for band, (ts, st) in self._sched.items():
            p = self._sp.get(band)
            if p is None or db is None or db < 0.0 or db > 2.0 or (p > 0 and ts[p - 1] > tau + half + 1e-9):
                p = bisect.bisect_right(ts, tau - 0.5 * dt - 1e-9)        # first frame, a jump or a reset: hits behind are history
            best = None
            while p < len(ts) and ts[p] <= tau + half + 1e-9:
                best = st[p] if best is None else max(best, st[p])
                p += 1
            self._sp[band] = p
            res[band] = best
        return res

    def set_loudness(self, times, db):
        """The whole file's loudness (stage.lookahead.loudness: seconds from the downbeat, dB against the file's loud passages).
        Everything the reactor does is scaled by PRESENCE: a quiet passage (a drumless intro, a pad) gets a fraction of the
        reaction, whatever the auto-gained analyser says. None turns it off."""
        self._loud = None if times is None else ([float(v) for v in times], [float(v) for v in db])

    def _presence(self, tau):
        if not self._loud or not self._loud[0]:
            return 1.0
        ts, db = self._loud
        i = bisect.bisect_left(ts, tau)
        if i <= 0:
            v = db[0]
        elif i >= len(ts):
            v = db[-1]
        else:
            f = (tau - ts[i - 1]) / max(ts[i] - ts[i - 1], 1e-9)
            v = db[i - 1] + f * (db[i] - db[i - 1])
        return _clamp((v - PRESENCE_LO_DB) / PRESENCE_SPAN_DB, PRESENCE_MIN, 1.0)

    def _beat_heard(self, beat):
        """With a whole-file schedule the clock's nod only follows the music: full where a kick was heard in the last
        BEAT_HEARD_BEATS, a fifth of that otherwise (a drumless pad is not nodded at). Live hearing: always 1."""
        if self._sched is None:
            return 1.0
        return 1.0 if beat - self._kick_beat <= BEAT_HEARD_BEATS else 0.2

    def set_content(self, chroma=1.0, roll=1.0):
        """What the picture on screen can take (stage.clipcontent), 0..1 each: `chroma` scales the chromatic reactions (the
        snare's split and blur, the kaleidoscope's phrase opening), `roll` the camera's slow roll. Offline only; 1.0 each
        (the default) holds nothing back."""
        self._chroma = _clamp(float(chroma))
        self._roll = _clamp(float(roll))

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
    def step(self, sig, dt, safe=False):
        dt = float(dt) if isinstance(dt, (int, float)) and math.isfinite(dt) and dt > 0 else 0.0
        self.t += dt
        bpm = _num(sig, "bpm", 120.0)
        bpm = bpm if 20.0 <= bpm <= 400.0 else 120.0
        bpb = _num(sig, "beats_per_bar", BEATS_PER_BAR_DEFAULT)
        bpb = bpb if bpb >= 1.0 else BEATS_PER_BAR_DEFAULT
        beat = _num(sig, "beat", 0.0)
        db = beat - self._beat if self._beat is not None else None
        self._beat_prev_ok = db is not None and 0.0 <= db <= 2.0
        if not self._beat_prev_ok:                           # the first frame, a reset or a jump: step by the frame
            db = dt * bpm / 60.0
        self._beat = beat
        s = self.level / LEVEL_MAX

        # ---- hits: the whole-file schedule (offline) or the analyser's counters (live)
        hits, peaks = {}, {}
        if self._sched is not None:
            tau = beat * 60.0 / bpm
            moment = self._moment(tau)
            for name, strength in self._scheduled_hits(beat, bpm, db if self._beat_prev_ok else None, dt).items():
                hits[name] = strength is not None and (name != "hat" or strength >= HAT_MIN_STRENGTH)
                if hits[name]:
                    k = _clamp(strength) * self._metrical_weight(name, beat, bpb)
                    if name == "kick" and self._steady and self._near(self._steady, tau, MOMENT_TOL_S) is not None:
                        k = _clamp(strength) * KICK_WEIGHT_STEADY[int(math.floor(beat + 0.5)) % int(bpb) % 4]
                    if moment is not None:
                        k = max(k, moment) if moment > 0.0 and name == "kick" else k if moment > 0.0 else k * MOMENT_OTHER
                    peaks[name] = (0.1 + 0.9 * k) if name != "hat" else (0.15 + 0.85 * k)
            hits["onset"] = any(hits.values())
        else:
            for name in ("kick", "snare", "hat", "onset"):
                n = _num(sig, f"{name}_n", 0.0)
                old = self._cnt.get(name)
                hits[name] = old is not None and n > old
                self._cnt[name] = n
                if hits[name] and name != "onset":              # refractory: a band re-fires at most every REFRACTORY_BEATS
                    if beat - self._hit_at.get(name, -1e9) < REFRACTORY_BEATS[name]:
                        hits[name] = False
                    else:
                        self._hit_at[name] = beat
        low, mid, high = (_clamp(_num(sig, k)) for k in ("low", "mid", "high"))
        level = _clamp(_num(sig, "level"))
        if hits["onset"]:
            self._acc_on += 1

        # ---- decays in beats
        for name, tau in DECAY_BEATS.items():
            self._env[name] *= math.exp(-db / max(tau, DECAY_MIN_S[name] * bpm / 60.0))
        self._env["accent"] *= math.exp(-db / 0.6)
        self._env["phrase"] *= math.exp(-db / 1.2)
        self._env["flash"] *= math.exp(-db / FLASH_DECAY_BEATS)
        if hits["kick"]:
            self._env["kick"] = max(self._env["kick"], peaks.get("kick", 0.7 + 0.3 * _clamp(low * 1.3)))
        if hits["snare"]:
            self._env["snare"] = max(self._env["snare"], peaks.get("snare", 0.7 + 0.3 * _clamp(mid * 1.3)))
        if hits["hat"]:
            self._env["hat"] = max(self._env["hat"], peaks.get("hat", 0.6 + 0.4 * _clamp(high * 1.3)))
        for name, att in ATTACK_S.items():                    # the picture's envelope rises over ~two frames, falls with the target
            tgt, cur = self._env[name], self._out[name]
            self._out[name] = tgt if (tgt <= cur or dt <= 0) else cur + (tgt - cur) * (1.0 - math.exp(-dt / att))

        # ---- bar line accent
        bar = math.floor((beat + 1e-6) / bpb)
        accent_new = 0.0
        if self._bar is not None and bar != self._bar:
            accent_new = 1.0 if bar % 4 == 0 else 0.55
            m = self._moment(beat * 60.0 / bpm)
            if m is not None and m <= 0.0:                    # the footage does nothing here: the bar line stays quiet
                accent_new = 0.0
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

        self._pres = follow(getattr(self, "_pres", 1.0), self._presence(beat * 60.0 / bpm), 0.5, 1.0)    # eased over a beat or two
        amp = min(1.0, s * self._gain * self._pres)          # the scale on every event
        ph = beat - math.floor(beat + 1e-6)
        bar_ph = ((beat + 1e-6) / bpb) % 1.0

        # ---- the flash: luminance. Capped, and never more often than FLASH_MAX_HZ.
        on_beat = self._prev_bi is not None and bi != self._prev_bi
        self._prev_bi = bi
        strong_kick = hits["kick"] and peaks.get("kick", 0.7 + 0.3 * _clamp(low * 1.3)) >= KICK_FLASH_MIN
        if hits["kick"]:
            self._kick_beat = beat
        trig = strong_kick or accent_new > 0.0
        if trig and (not safe or self.t - self._last_flash >= 1.0 / FLASH_MAX_HZ - 1e-9):
            self._last_flash = self.t
            heard = beat - self._kick_beat <= BAR_FLASH_KICK_BEATS        # a bar line flashes in full only where a kick is heard on it
            bar_flash = (1.0 if accent_new >= 1.0 else 0.35) * (1.0 if heard else BAR_FLASH_UNHEARD)
            self._env["flash"] = max(self._env["flash"], 0.5 if strong_kick and accent_new == 0.0 else bar_flash if accent_new > 0.0 else 0.5)
        if (accent_new >= 1.0) or (self.section == "drop" and self._sec_prev != "drop"):
            self._env["phrase"] = max(self._env["phrase"], 1.0)
        self._sec_prev = self.section
        if hits["kick"]:
            pk = peaks.get("kick", 0.7)
            if pk >= PULSE_MIN_PEAK:
                self._pulse_beat, self._pulse_k = beat, _clamp(pk)
        tau = beat - self._pulse_beat
        pulse = (self._pulse_amt * self._pulse_k * math.cos(math.pi * tau / PULSE_BEATS)
                 if self._pulse_amt > 0.0 and s > 0.0 and 0.0 <= tau <= PULSE_BEATS else 0.0)
        self._phr = follow(self._phr, self._env["phrase"], 0.2, 0.0)         # a ramp up over about a fifth of a beat, then the decay
        accent = self._env["accent"]
        boost = 1.0 + 0.4 * accent
        drop = 0.0
        if self.section == "drop":
            drop = _clamp(1.0 - max(0.0, beat_no_held(self, bi)) / 16.0)
        build = _clamp(self._rise2 / 0.12) if self.section == "build" else 0.0
        out = {
            "rx.kick": min(1.0, self._out["kick"] * amp * boost),
            "rx.snare": min(1.0, self._out["snare"] * amp * self._chroma),
            "rx.hat": min(1.0, self._out["hat"] * amp),
            "rx.bass": min(1.0, self._bass * amp),
            "rx.mid": min(1.0, self._mid * amp),
            "rx.centroid": min(1.0, self._cent * s),
            "rx.energy": min(1.0, self._energy * amp),
            "rx.density": min(1.0, self._density * s * 2.0 * min(1.0, self._gain)),
            "rx.beat": min(1.0, (1.0 - ph) ** 3 * amp * self._beat_heard(beat)),
            "rx.roll": 0.5 + 0.5 * math.sin(2.0 * math.pi * bar_ph) * min(1.0, s * 1.5) * self._roll,
            "rx.accent": min(1.0, accent * amp),
            "rx.phrase": min(1.0, self._phr * amp * (0.5 + 0.5 * self._chroma)),
            "rx.flash": min(SAFE_FLASH_CEILING if safe else 1.0, self._env["flash"] * min(1.0, s * self._gain)),
            "rx.drop": min(1.0, drop * s * 2.0),
            "rx.build": min(1.0, build * s * 2.0),
            "rx.gain": min(1.0, self._gain / 1.5) * (1.0 if s > 0 else 0.0),
        }
        if self._moments is not None:
            for k, share in MOMENT_SHARES:
                out[k] *= share
        if self._pulse_amt > 0.0:                             # only when asked for, so the signal set stays 0..1 by default
            out[PULSE_SIGNAL] = pulse
        return {k: float(_clamp(v, -1.0, 1.0) if k == PULSE_SIGNAL else _clamp(v)) for k, v in out.items()}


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

    def drive(t, p, source, amount=None, mode="add", lo=None, hi=None, curve="lin", floor=0.0):
        spec = dict(kind="audio", source=source, mode=mode, attack_ms=0.0, release_ms=0.0, curve=curve, floor=floor)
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
    # bass / kick: a big scale punch and warp; the clock's beat: a slow-in every beat; the bar: roll and a phrase hit.
    # (Amounts are for reactivity 2, where the signals peak at 1; the default 1 is half of that.)
    drive("camera", "amount", "rx.kick", 0.12)                       # about 5-7 % scale at a full kick, default level
    drive("camera", "amount", "rx.beat", 0.02)                        # the clock's beat: a small nod even where no kick is heard
    drive("camera", "amount", "rx.accent", 0.05)
    drive("camera", "amount", "rx.snare", -0.03)                      # snare: a brief give
    drive("camera", "rotate", "rx.roll", mode="range", lo=0.492, hi=0.508)
    drive("camera", "rotate", "rx.accent", 0.01)
    drive("displace", "amount", "rx.kick", 0.2)
    drive("displace", "amount", "rx.bass", 0.12)
    # snare / clap: a chromatic split and a radial blur
    drive("rgb_split", "amount", "rx.snare", 0.3)
    drive("rgb_split", "amount", "rx.kick", 0.04)
    drive("rgb_split", "angle", "rx.roll", mode="range", lo=0.0, hi=0.5)
    drive("blur_radial", "amount", "rx.snare", 0.22)
    # hats / highs: edge sparkle
    drive("edges", "mix", "rx.hat", 0.35)
    # mids, the spectral centroid and the kick: hue and saturation swings
    drive("color", "hue", "rx.centroid", 0.25, floor=0.2)
    drive("color", "hue", "rx.accent", 0.1)
    drive("color", "saturation", "rx.mid", 0.45, floor=0.35)
    drive("color", "saturation", "rx.kick", 0.1)
    drive("color", "contrast", "rx.kick", 0.15)
    # loudness and onset density: feedback trails with a tunnel zoom; a kaleidoscope whose segment count steps every bar
    # and that opens once a phrase (and in a drop)
    drive("trails", "amount", "rx.energy", 0.5, floor=0.45)
    drive("trails", "zoom", "rx.energy", 0.3, floor=0.45)
    drive("trails", "zoom", "rx.density", 0.1)
    cmds.append(dict(cmd="driver_add", path=path("kaleidoscope", "folds"),
                     spec=dict(kind="step", steps=[0.2, 0.35, 0.28, 0.5], rate_beats=4.0, glide=0.0, mode="range", lo=0.0, hi=1.0)))
    drive("kaleidoscope", "mix", "rx.phrase", 0.5)
    drive("kaleidoscope", "mix", "rx.accent", 0.06)
    drive("kaleidoscope", "mix", "rx.drop", 0.2)
    # luminance: a flash on the bar line and on strong kicks (see the module text for what the opt-in limiter changes)
    drive("color", "brightness", "rx.flash", BRIGHT_AMOUNT * BRIGHT_PRESET_SHARE)
    return cmds
