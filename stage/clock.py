"""Beat clock for Stage.

This module turns elapsed time into a musical position: a tempo, a running beat count and three phases
(beat, bar and phrase, each 0 to 1). It offers the three live gestures a VJ needs, kept separate on purpose:
TAP sets the tempo, RESYNC fixes the phase so that "now" is the start of a phrase, and NUDGE slides the
phase for a moment without ever changing the reported tempo. It can also follow an external MIDI clock
(24 ppqn) or an Ableton Link session, and hands back to the internal clock, from the same beat at the last
tempo, when that source stops.

It is not an audio analyser and it does no beat detection. It has no GL and it imports nothing from the
engine. The Clock class starts no threads and never reads the wall clock on its own: time comes in through an
injectable monotonic `now` function (default time.monotonic), so tests can drive it deterministically.
The internal beat is anchored to `now()`, so a long frame (shader compile, window drag) cannot lose beat time. The only
threaded piece is `LinkBridge`, which owns the optional Link session on its own thread, as the engine's
bridge does.

Pieces copied from the engine and adapted (see the header comments on each class): `MidiClock` and
`LinkBridge` from control.py, 2026-12-06; the tap, resync and clock-step logic follows `Controller.tap`,
`Controller.resync` and `Controller._step_clock` in the same file.
"""
import importlib.util
import math
import numbers
import queue
import threading
import time
from collections import deque
from typing import NamedTuple, Optional

BPM_MIN, BPM_MAX = 20.0, 500.0   # Arena's tempo range is 20..500
TAP_MIN_GAP = 0.2             # seconds: a tap closer than this to the last one is a double trigger (and tap tempo tops out at 300)
NUDGE_MAX = 0.5               # nudge rate is clamped to +-50 %
TAP_WINDOW = 8                # taps averaged
TAP_GAP = 2.0                 # seconds of silence that start a new tap run
BOUNDARY_EPS = 1e-9           # beats: a boundary counts as passed only when beat >= boundary - this
LINK_FORCE_WAIT = 2.0          # seconds to wait for a forced Link beat to show up in Link's reading
SNAP_BEATS = 0.5              # an external phase error larger than this snaps instead of gliding
MIDI_STALL = 0.25             # seconds without a tick before we free-run instead of chasing the last tick
UNITS = ("beat", "quarter", "half", "bar", "2bars", "4bars", "8bars", "phrase")
# Every launch unit in Stage (the engine's setting, MIDI, the panel's selector, the transport): "now" plus the grid
# units above. All grids share ONE origin (beat 0), so a finer grid's lines include every coarser grid's lines, as
# measured in Resolume Arena. quarter and half are a quarter and a half of a bar (one and two beats in 4/4).
LAUNCH_UNITS = ("now",) + UNITS


def unit_beats(unit, beats_per_bar=4.0, phrase_beats=16.0):
    """Length of one grid unit in beats. Raises ValueError for anything that is not a grid unit (including "now")."""
    bpb = float(beats_per_bar)
    table = {"beat": 1.0, "quarter": bpb / 4.0, "half": bpb / 2.0, "bar": bpb, "2bars": 2.0 * bpb,
             "4bars": 4.0 * bpb, "8bars": 8.0 * bpb, "phrase": float(phrase_beats)}
    if not isinstance(unit, str) or unit not in table:
        raise ValueError(f"unknown unit {unit!r}, expected one of {UNITS}")
    return table[unit]


def _num(x) -> Optional[float]:
    """A finite float from a real number, else None. Strings, None, bools and non-finite values are rejected."""
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def _clamp_bpm(v: float) -> float:
    return min(BPM_MAX, max(BPM_MIN, v))


class ClockState(NamedTuple):
    """One frame of the clock. `beat` only runs backwards at a resync or an external snap; `epoch` counts
    those discontinuities so a consumer holding a beat number can tell. A tap never moves `beat` backwards
    and never bumps `epoch`. `beats_per_bar` and `phrase_beats` say how the phases were computed."""
    bpm: float
    beat: float
    beat_phase: float
    bar_phase: float
    phrase_phase: float
    source: str                # "internal" | "midi" | "link"
    epoch: int = 0
    beats_per_bar: int = 4
    phrase_beats: int = 16
    paused: bool = False       # tempo_pause: the internal beat holds until tempo_resume

    def as_dict(self) -> dict:
        return dict(self._asdict())

    def signals(self) -> dict:
        """Only the numeric values a driver needs (no `source` string)."""
        return {"beat": self.beat, "beat_phase": self.beat_phase, "bar_phase": self.bar_phase,
                "phrase_phase": self.phrase_phase, "bpm": self.bpm, "epoch": self.epoch,
                "beats_per_bar": self.beats_per_bar, "phrase_beats": self.phrase_beats}


# ------------------------------------------------------------------ MIDI clock (24 ppqn)
# Adapted from control.py `MidiClock`, 2026-12-06. The message-kind `feed` is split into methods
# (tick / start / cont / stop / songpos) and `tempo()` and `position()` were added.


class MidiClock:
    """24 ppqn clock follower. Tempo = ticks per second over a sliding window (least-squares slope of
    tick number against arrival time), so ticks that arrive bunched together (USB / driver batching)
    do not disturb it the way per-tick intervals would. Not thread-safe by itself: feed it from the thread
    that also calls Clock.update, or put a lock around both."""
    WINDOW = 48                          # ticks (two beats)

    def __init__(self):
        self.ticks, self.last_t, self.bpm = 0, None, None
        self.running, self.jump, self._armed = True, False, False
        self._ts = deque(maxlen=self.WINDOW + 1)

    def tick(self, t):
        """One clock message (0xF8) that arrived at time `t` (seconds, same time base as Clock.now)."""
        t = _num(t)
        if t is None:
            return
        if self.last_t is not None and t - self.last_t >= 0.25:
            self._ts.clear()             # transport gap: relearn the tempo
        self._ts.append(t)
        n = len(self._ts)
        if n >= 7 and self._ts[-1] - self._ts[0] > 1e-3:
            tm, im = sum(self._ts) / n, (n - 1) / 2.0
            var = sum((x - tm) ** 2 for x in self._ts)
            if var > 1e-9:
                rate = sum((x - tm) * (k - im) for k, x in enumerate(self._ts)) / var     # ticks per second
                bpm = 60.0 * rate / 24.0
                if math.isfinite(bpm) and bpm > 0:
                    self.bpm = _clamp_bpm(bpm)
        self.last_t = t
        if self._armed:                  # the first tick after Start is the downbeat itself
            self._armed = False
        elif self.running:
            self.ticks += 1

    def start(self, t=None):
        self.ticks, self.running, self.jump, self._armed = 0, True, True, True

    def cont(self):
        self.running = True

    def stop(self):
        self.running = False

    def songpos(self, sixteenths):
        v = _num(sixteenths)
        if v is not None and v >= 0:
            self.ticks, self.jump = int(v) * 6, True     # song position counts sixteenths = 6 ticks

    def tempo(self):
        """Learned tempo in BPM, or None until enough ticks were seen."""
        return self.bpm

    def active(self, now):
        return self.bpm is not None and self.last_t is not None and now - self.last_t < 1.0

    def position(self, now):
        """Song position in beats at time `now`: whole ticks plus a short interpolation (max 50 ms)."""
        if self.bpm is None or self.last_t is None:
            return self.ticks / 24.0
        return self.ticks / 24.0 + min(max(now - self.last_t, 0.0), 0.05) * self.bpm / 60.0

    def reset(self):
        self.__init__()


# ------------------------------------------------------------------ Ableton Link (optional, `aalink`)
# Adapted from control.py `_make_link` and `LinkBridge`, 2026-12-06. Added `available` (aalink importable
# and no error yet); when it is False `request` does nothing and no error is recorded.


def _make_link(bpm):
    import warnings
    from aalink import Link
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            link = Link(bpm)
        except Exception:
            import asyncio
            link = Link(bpm, asyncio.new_event_loop())
    link.quantum = 4
    return link


class LinkBridge:
    """Owns the one Link session. It is created once, lazily, on a background thread; after that the
    session is only switched on / off (never rebuilt), and every write goes through that same thread.
    The render thread only reads tempo / beat, and non-finite readings are discarded."""

    def __init__(self, bpm=124.0, factory=_make_link):
        self.link, self.error, self.want, self.enabled = None, "", False, False
        self._bpm, self._factory = bpm, factory
        self._cmds = queue.Queue()
        self._wake, self._stop = threading.Event(), threading.Event()
        self._thread = None

    @property
    def available(self) -> bool:
        if self.error:
            return False
        if self._factory is _make_link:
            try:
                return importlib.util.find_spec("aalink") is not None
            except (ImportError, ValueError):
                return False
        return True

    def request(self, on, bpm=None):
        if not self.available:
            return
        if bpm is not None and self.link is None:
            self._bpm = bpm
        if on == self.want and (not on or self._thread is not None):
            return
        self.want = bool(on)
        if on and self._thread is None and not self.error:
            self._thread = threading.Thread(target=self._run, name="stage-link", daemon=True)
            self._thread.start()
        self._wake.set()

    def set_tempo(self, bpm):
        self._cmds.put(("tempo", float(bpm)))
        self._wake.set()

    def force_beat(self, beat):
        self._cmds.put(("beat", float(beat)))
        self._wake.set()

    def read(self):
        """(bpm, beat) while the session is live and sane, else None. Never raises."""
        link = self.link
        if link is None or not self.enabled:
            return None
        try:
            bpm, beat = float(link.tempo), float(link.beat)
        except Exception:
            return None
        if not (math.isfinite(bpm) and math.isfinite(beat)) or bpm <= 0:
            return None
        return _clamp_bpm(bpm), beat

    def _run(self):
        try:
            self.link = self._factory(self._bpm)
        except Exception as ex:
            self.error = f"{type(ex).__name__}: {ex}"[:120]
            return
        while True:
            try:
                want = self.want and not self._stop.is_set()
                if want != self.enabled:
                    self.link.enabled = want
                    self.enabled = want
                while True:
                    kind, v = self._cmds.get_nowait()
                    if self.enabled and math.isfinite(v):
                        if kind == "tempo":
                            self.link.tempo = v
                        else:
                            self.link.force_beat(v)
            except queue.Empty:
                pass
            except Exception as ex:
                self.error = f"{type(ex).__name__}: {ex}"[:120]
            if self._stop.is_set():
                return
            self._wake.wait(0.5)
            self._wake.clear()

    def close(self):
        self._stop.set()
        self._wake.set()
        t, self._thread = self._thread, None
        if t is not None:
            t.join(timeout=2)


# ------------------------------------------------------------------ the clock

_BELOW_ONE = math.nextafter(1.0, 0.0)
_NEVER = -math.inf


class Clock:
    """Beat clock anchored to the injected monotonic `now()`.

    Threading: `update()` belongs to one thread (the render thread). The gesture methods (`tap`, `nudge`,
    `resync`, `set_bpm`, `half`, `double`) may be called from any thread: each only appends
    (name, args, now()) to a thread-safe queue, and `update()` applies the queue in order at the start of the
    frame, placing every gesture at its own timestamp (clamped into the span since the last frame). Properties
    and the boundary helpers read the last published ClockState, so another thread sees a consistent frame.
    Setup calls (`attach_midi`, `attach_link`) are for the render thread before or between frames.

    Decisions worth knowing:
    - The internal beat is an anchor (t0, beat0, bpm, nudge): beat = beat0 + (now - t0) * bpm / 60 * (1 + nudge).
      Every tempo change, nudge change, tap, resync and source hand-over re-anchors, so precision does not
      degrade over a long show and a long frame (shader compile, window drag, 30 s stall) loses no beat time.
    - `update(dt)` keeps its signature but `dt` is ignored: a value that is not a finite number, is negative or
      is huge changes nothing and raises nothing. Only `now()` advances the beat. If `now()` goes backwards or
      fails, the beat holds and resumes from the new reading.
    - `resync()` sets `beat` to exactly 0.0 (so `beat` may jump backwards) and bumps `epoch`.
    - `epoch` increments only on a real discontinuity: a resync, an external source engaging, and an
      external snap (error over half a beat, or a MIDI Start / song position jump).
    - `tap`: the first tap of a run is only recorded. Tempo and phase correction start with the second. A tap
      never moves `beat` backwards: if the nearest whole beat is ahead the beat snaps forward, if it is behind
      the gap is closed by a temporary slower rate over the next beat. Neither bumps `epoch`.
    - Any failure of an external source (exception, None, non-finite numbers) means the internal clock runs.
    """

    def __init__(self, bpm=120.0, now=time.monotonic, beats_per_bar=4, bars_per_phrase=4):
        for name, v in (("beats_per_bar", beats_per_bar), ("bars_per_phrase", bars_per_phrase)):
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {v!r}")
        self.beats_per_bar, self.bars_per_phrase = beats_per_bar, bars_per_phrase
        self._phrase_beats = beats_per_bar * bars_per_phrase
        self._now = now
        v = _num(bpm)
        self._bpm = _clamp_bpm(v) if v is not None else 120.0
        t = self._time()
        t = 0.0 if t is None else t
        self._t0, self._beat0, self._beat, self._t_last = t, 0.0, 0.0, t
        self._glide, self._glide_end = 0.0, _NEVER   # beats per second removed until glide_end (absolute time)
        self._epoch = 0
        self._nudge = 0.0
        self._taps = []
        self._midi = None
        self._link = None
        self._source = "internal"
        self._offset = 0.0            # local beat minus external beat (tap, nudge, resync under a source)
        self._last_ext = 0.0
        self._link_wait = None        # time until which a forced Link beat 0 is still expected to land (see _do_resync)
        self._q = deque(maxlen=4096)
        self._paused = False          # tempo_pause: the internal beat holds (tempo kept) until resume
        self._pub = (self._make_state(), 0.0)

    # ---------------------------------------------------------------- read-only views (last published frame)

    @property
    def bpm(self) -> float:
        return self._pub[0].bpm

    @property
    def beat(self) -> float:
        return self._pub[0].beat

    @property
    def epoch(self) -> int:
        return self._pub[0].epoch

    @property
    def source(self) -> str:
        return self._pub[0].source

    @property
    def nudge_rate(self) -> float:
        return self._pub[1]

    @property
    def paused(self) -> bool:
        return self._pub[0].paused

    def state(self) -> ClockState:
        return self._pub[0]

    def _make_state(self) -> ClockState:
        b, bpb, P = self._beat, self.beats_per_bar, self._phrase_beats
        return ClockState(self._bpm, b,
                          min(b % 1.0, _BELOW_ONE),
                          min((b % bpb) / bpb, _BELOW_ONE),
                          min((b % P) / P, _BELOW_ONE),
                          self._source, self._epoch, bpb, P, self._paused)

    # ---------------------------------------------------------------- anchor helpers (render thread only)

    def _beat_at(self, t) -> float:
        dt = t - self._t0
        if dt <= 0.0 or self._paused:
            return self._beat0
        rate = self._bpm / 60.0 * (1.0 + self._nudge)
        if self._glide_end > self._t0:
            tg = min(t, self._glide_end) - self._t0
            return self._beat0 + tg * max(0.0, rate - self._glide) + (dt - tg) * rate
        return self._beat0 + dt * rate

    def _reanchor(self, t, beat):
        self._t0, self._beat0, self._beat = t, beat, beat

    def _beat_now(self, g) -> float:
        return self._beat_at(g) if self._source == "internal" else self._beat

    # ---------------------------------------------------------------- source attachment

    def attach_midi(self, midi_clock):
        """Follow `midi_clock` (a MidiClock) while it is running and ticking. None detaches."""
        self._midi = midi_clock

    def attach_link(self, bridge):
        """Follow a LinkBridge while its session is live. None detaches (and switches the session off)."""
        old, self._link = self._link, bridge
        try:
            if old is not None and old is not bridge:
                old.request(False)
            if bridge is not None:
                bridge.request(True, self._bpm)
        except Exception:
            pass

    def _time(self):
        try:
            return _num(self._now())
        except Exception:
            return None

    def _read_external(self, t):
        """One read of the external sources for this frame: (source, bpm, pos, stalled, jump) or None.
        Never raises: any failure of a MIDI object or the Link bridge means None (internal clock)."""
        mc = self._midi
        if mc is not None:
            try:
                if mc.running and mc.active(t):
                    bpm, pos, last = _num(mc.tempo()), _num(mc.position(t)), _num(mc.last_t)
                    if bpm is not None and bpm > 0 and pos is not None and last is not None:
                        jump = bool(mc.jump)
                        mc.jump = False
                        return "midi", _clamp_bpm(bpm), pos, t - last > MIDI_STALL, jump
            except Exception:
                pass
        ln = self._link
        if ln is not None:
            try:
                r = ln.read()
                if r is not None:
                    bpm, pos = _num(r[0]), _num(r[1])
                    if bpm is not None and bpm > 0 and pos is not None:
                        return "link", _clamp_bpm(bpm), pos, False, False
            except Exception:
                pass
        return None

    # ---------------------------------------------------------------- the step

    def update(self, dt) -> ClockState:
        """Render-thread frame step. `dt` is accepted for compatibility and ignored: the beat follows now()."""
        t = self._time()
        if t is None:
            t = self._t_last
        if t < self._t_last:                          # time went backwards: advance nothing, resume from here
            self._reanchor(t, self._beat)
            self._t_last = t
        self._drain(t)
        ext = self._read_external(t)                  # exactly one read per frame
        if ext is None:
            if self._source != "internal":            # hand over from the same beat at the last tempo
                self._source = "internal"
                self._offset = 0.0
                self._glide_end = _NEVER
                self._reanchor(self._t_last, self._beat)
            self._beat = self._beat_at(t)
        else:
            self._follow(ext, t)
        self._t_last = t
        self._pub = (self._make_state(), self._nudge)
        return self._pub[0]

    def _follow(self, ext, t):
        src, bpm, pos, stalled, jump = ext
        d = max(0.0, t - self._t_last)
        self._bpm = bpm
        prev_ext, self._last_ext = self._last_ext, pos
        if self._link_wait is not None:
            if src != "link" or t > self._link_wait:
                self._link_wait = None
            elif abs(pos - prev_ext - d * bpm / 60.0) > SNAP_BEATS:
                self._offset, self._link_wait = 0.0, None     # the forced beat landed: Link counts from 0 itself now
        if self._source != src or jump:
            self._link_wait = None
            self._source = src
            self._offset = 0.0
            self._glide_end = _NEVER
            self._beat = pos
            self._epoch += 1
            return
        adv = d * bpm / 60.0
        self._offset += adv * self._nudge             # nudge slides the target, so the clock glides after it
        if stalled:
            self._beat += adv                         # ticks stopped arriving: free-run until the source times out
            return
        err = pos + self._offset - self._beat
        if abs(err) > SNAP_BEATS:
            self._beat = pos + self._offset
            self._epoch += 1
        else:
            self._beat += adv + max(err * min(1.0, d * 8.0), -adv)   # glide onto the source, never backwards

    # ---------------------------------------------------------------- gestures (queued, any thread)

    def _post(self, name, args=()):
        ts = self._time()
        self._q.append((name, args, self._t_last if ts is None else ts))

    def set_bpm(self, bpm):
        self._post("set_bpm", (bpm,))

    def half(self):
        self._post("half")

    def double(self):
        self._post("double")

    def tap(self, now=None):
        """Tap tempo. Tempo is the mean interval of the last 8 taps, a gap over 2 s starts a new run, and at
        least 2 taps are needed. A tap closer than 0.2 s to the previous one is a double trigger and is
        ignored. From the second tap of a run on, the beat is pulled onto the nearest whole beat (the tap
        marks a beat): forward by a snap, backward only by a one-beat glide, so `beat` never runs backwards.
        Tempo changes only while no MIDI clock is driving it. `now` (clock time base) defaults to the moment
        of the call."""
        self._post("tap", (now,))

    def resync(self):
        """Make now beat 0 of a phrase without touching the tempo. `beat` goes back to exactly 0.0, which may
        be a backwards jump, so `epoch` is incremented for consumers to notice."""
        self._post("resync")

    def nudge(self, rate):
        """While non-zero the clock runs `rate` faster (+) or slower (-) to slide the phase. Clamped to
        +-0.5. The reported tempo never changes. Anything that is not a finite number restores 0."""
        self._post("nudge", (rate,))

    def pause(self):
        """Hold the internal beat where it is (Arena's tempo Pause). Tempo, phase gestures and boundaries keep working
        on the held beat; nothing advances until `resume`, which carries on from the same beat with no jump (the epoch
        does not change). An external source (MIDI clock, Link) keeps driving the beat while it is active."""
        self._post("pause")

    def resume(self):
        self._post("resume")

    def _do_pause(self, g, t, ts):
        if not self._paused:
            self._reanchor(g, self._beat_now(g))
            self._paused = True

    def _do_resume(self, g, t, ts):
        if self._paused:
            b = self._beat_now(g)          # the held beat (internal) or the beat an external source has moved to (H7)
            self._paused = False
            self._reanchor(g, b)

    def _drain(self, t):
        q = self._q
        while q:
            try:
                name, args, ts = q.popleft()
            except IndexError:
                break
            try:
                getattr(self, "_do_" + name)(self._place(ts, t), t, ts, *args)
            except Exception:
                pass

    def _place(self, ts, t) -> float:
        """Where in time a gesture lands: its own timestamp, kept inside [last frame, this frame]."""
        ts = _num(ts)
        lo = max(self._t0, self._t_last)
        return lo if ts is None else min(max(ts, lo), max(t, lo))

    def _do_set_bpm(self, g, t, ts, bpm):
        v = _num(bpm)
        if v is None:
            return
        b = self._beat_now(g)
        self._bpm = _clamp_bpm(v)
        if self._source == "internal":
            self._reanchor(g, b)
        elif self._source == "link" and self._link is not None:
            try:
                self._link.set_tempo(self._bpm)
            except Exception:
                pass

    def _do_half(self, g, t, ts):
        self._do_set_bpm(g, t, ts, self._bpm / 2.0)

    def _do_double(self, g, t, ts):
        self._do_set_bpm(g, t, ts, self._bpm * 2.0)

    def _do_nudge(self, g, t, ts, rate):
        b = self._beat_now(g)
        v = _num(rate)
        self._nudge = 0.0 if v is None else min(NUDGE_MAX, max(-NUDGE_MAX, v))
        if self._source == "internal":
            self._reanchor(g, b)

    def _do_resync(self, g, t, ts):
        self._glide_end = _NEVER
        self._reanchor(g, 0.0)
        self._epoch += 1
        self._offset = -self._last_ext if self._source != "internal" else 0.0
        if self._source == "link" and self._link is not None:
            try:
                self._link.force_beat(0.0)
                # Link applies this on its own thread, a frame or more from now. Until its beat visibly jumps the
                # offset above maps the old Link beat onto 0; once it jumps the offset must go back to 0, or it
                # would be applied twice and snap the beat to minus the old Link beat.
                self._link_wait = t + LINK_FORCE_WAIT
            except Exception:
                pass

    def _do_tap(self, g, t, ts, now):
        if now is not None:
            ts = _num(now)                            # explicit tap time, in the clock's time base
            if ts is None:
                return
            g = self._place(ts, t)
        if self._taps and (ts - self._taps[-1] > TAP_GAP or ts < self._taps[-1]):
            self._taps = []
        if self._taps and ts - self._taps[-1] < TAP_MIN_GAP:
            return
        self._taps = (self._taps + [ts])[-TAP_WINDOW:]
        if len(self._taps) < 2:
            return
        iv = (self._taps[-1] - self._taps[0]) / (len(self._taps) - 1)
        bpm = 60.0 / iv
        if BPM_MIN <= bpm <= BPM_MAX and self._source != "midi":
            self._do_set_bpm(g, t, ts, bpm)
        b = self._beat_now(g)
        delta = round(b) - b
        if abs(delta) < 1e-12:
            return
        if self._source == "internal":
            self._glide_end = _NEVER
            if delta > 0:
                self._reanchor(g, b + delta)          # nearest whole beat is ahead: snap forward
            else:
                self._reanchor(g, b)                  # behind: close the gap over the next beat, never go back
                period = 60.0 / self._bpm
                self._glide, self._glide_end = -delta / period, g + period
        else:
            if delta > 0:
                self._beat += delta
            self._offset += delta                     # a backward error is glided out by the follower

    # ---------------------------------------------------------------- boundaries

    def _unit_len(self, unit) -> float:
        return unit_beats(unit, self.beats_per_bar, self._phrase_beats)

    def _boundary(self, unit):
        L = self._unit_len(unit)
        b = self._pub[0].beat
        nxt = (math.floor((b + BOUNDARY_EPS) / L) + 1) * L   # passed only when b >= boundary - 1e-9
        return nxt, nxt - b

    def next_boundary(self, unit) -> float:
        """Beat number of the next boundary, from the last frame. A boundary counts as passed only when
        beat >= boundary - 1e-9, so a launch armed a hair before a bar still fires on that bar."""
        return self._boundary(unit)[0]

    def beats_until(self, unit) -> float:
        """Beats from the last frame to that boundary; the full unit length when exactly on one."""
        return self._boundary(unit)[1]

    def seconds_until(self, unit) -> float:
        pub = self._pub
        return self.beats_until(unit) * 60.0 / (pub[0].bpm * (1.0 + pub[1]))
