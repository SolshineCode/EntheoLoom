"""Tempo match: play a clip whose own tempo is known against music of another tempo, so the clip's beats land on the
music's beats. Pure functions, no state of their own; the transport holds each clip's choice.

A synced clip normally takes its `beats` in clock beats, so its picture runs at music_bpm / clip_bpm times its native
speed. Far from 1 that is slow motion, a blur of repeated frames, or a fast-forward. Tempo match folds the ratio by
powers of two: a clip beat is made to last 2**j music beats (j = -1 is two clip beats a music beat, +1 is half
time), choosing the j that puts the playback rate

    rate = music_bpm / (clip_bpm * 2**j)

into RATE_LO .. RATE_HI (0.7 to 1.4, exactly one octave wide so one j always fits). The clip's beats still land on
the music's beats (every beat, every other beat, or every half beat), and a loop of N clip beats lasts N * 2**j
music beats.

Phase: `motion.phase_offset_beats` (loopkit.tempo: where inside a beat the clip's motion peaks) says the first peak is
that far into the clip. The clip is started that far in, so a peak lands on the launch beat and then on every
(2**j)th beat after it. Everything is counted in beats, so a tempo change, a tap or an epoch change keeps the phase;
only a speed modulation (a driver on the clip's speed control) can pull the clip off its grid, and `relock` walks it
back, at most 8 % of a frame's beats per frame, never a jump.

`+beatwarp` (auto+beatwarp, half-double+beatwarp) goes further: a clip with a stored beat map (loopkit.beatmap: its key points on
the grid of its own tempo) is played through a smooth time remap that puts EVERY key point exactly on its beat (the picture
stretches or squashes by at most 25 % between key points, never repeats or reverses), then the usual fold and phase lock
to the music apply. `+vision` locks one anchor's phase; `+beatwarp` moves all the key points. A clip without a beat map plays
as plain auto / half-double.

Modes: off (default: nothing changes), auto (fold by any number of octaves, up to MAX_EXP), half-double (one octave
either way at most). Either of the last two with `+vision` (auto+vision, half-double+vision) also lets a clip with no confident motion
peak lock its phase to its strongest vision event (loopkit.vision: the sidecar's `vision.anchor`), if it has a trusted one:
motion peaks first, else the vision anchor, else no phase lock. Plain auto and half-double never read `vision`. It only acts when the music's tempo is known (a tap, a ctl tempo, MIDI, Link, an offline
soundtrack or a locked audio reading) and only on a clip that plays forward, in the loop mode, on the clip beat
(sync tempo, rate 1, the whole clip): any other choice is the performer's own and is left alone."""
import math

MODES = ("off", "auto", "half-double", "auto+vision", "half-double+vision", "auto+beatwarp", "half-double+beatwarp")
RATE_LO, RATE_HI = 0.7, 1.4          # the playback rates a fold aims for (one octave wide)
HYSTERESIS = 1.1                     # a clip keeps its j until the rate is this far (a factor) outside the range
MAX_EXP = 4                          # auto folds by at most 4 octaves (16x)
SLEW = 0.08                          # relock moves at most this share of the frame's beats
LOCK_CONF = 0.4                      # motion confidence (loopkit.tempo.TRUST) from which the clip's phase is used
LOCK_STRENGTH = 0.25                 # and how sharply its motion must peak on the beat


def parse_mode(text) -> str:
    """The mode named by `text` (None or "" is off). ValueError for anything else."""
    if text is None or text is False:
        return "off"
    t = str(text).strip().lower().replace("_", "-")
    if t == "":
        return "off"
    if t not in MODES:
        raise ValueError(f"tempo match must be one of {', '.join(MODES)}, not {text!r}")
    return t


def base_mode(mode: str) -> str:
    """The mode without the `+vision` / `+beatwarp` suffix: off, auto or half-double."""
    return str(mode).split("+", 1)[0]


def uses_vision(mode: str) -> bool:
    """Whether the mode may lock the phase to a clip's vision anchor when its motion has no confident peak."""
    return str(mode).endswith("+vision")


def uses_beatwarp(mode: str) -> bool:
    """Whether the mode plays a clip through its beat map's time remap (every key point on its beat), not just one anchor."""
    return str(mode).endswith("+beatwarp")


def _limit(mode: str) -> int:
    mode = base_mode(mode)
    return 0 if mode == "off" else (1 if mode == "half-double" else MAX_EXP)


def fold_exponent(ratio: float, mode: str = "auto", current=None) -> int:
    """The j that puts ratio / 2**j in RATE_LO..RATE_HI. `current` (a j in use) is kept while its rate is within
    HYSTERESIS of the range, so a tempo wobbling at a boundary never flips the clip between folds."""
    lim = _limit(mode)
    if lim == 0 or not (isinstance(ratio, (int, float)) and math.isfinite(ratio) and ratio > 0):
        return 0
    if current is not None and abs(current) <= lim:
        r = ratio / 2.0 ** current
        if RATE_LO / HYSTERESIS <= r <= RATE_HI * HYSTERESIS:
            return int(current)
    j = int(math.ceil(math.log2(ratio / RATE_HI) - 1e-12))      # the smallest j with ratio / 2**j <= RATE_HI
    return max(-lim, min(lim, j))


def matched_rate(music_bpm: float, clip_bpm: float, mode: str = "auto", current=None) -> float:
    """The playback rate (1 = native speed) the clip runs at once folded; 1.0 when off or a tempo is unusable."""
    ok = all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (music_bpm, clip_bpm))
    if not ok or _limit(mode) == 0:
        return 1.0
    ratio = music_bpm / clip_bpm
    return ratio / 2.0 ** fold_exponent(ratio, mode, current)


def relock(drift: float, grid: float, dbeat: float) -> float:
    """The playhead step (beats) that walks `drift` (beats off its grid; the grid spacing is `grid` beats) back toward
    the nearest grid line: proportional, at most SLEW of this frame's beats. Zero when on the grid."""
    if not (math.isfinite(drift) and grid > 0 and dbeat > 0):
        return 0.0
    e = drift - grid * round(drift / grid)                      # the short way round, in -grid/2 .. grid/2
    if abs(e) < 1e-9:
        return 0.0
    lim = SLEW * dbeat
    return max(-lim, min(lim, -e * min(1.0, 4.0 * dbeat)))


def _motion_phase(motion):
    """The motion block's phase (0..1), or None when it is missing or too weak to trust."""
    if not isinstance(motion, dict):
        return None
    try:
        conf, strength = float(motion.get("confidence", 0.0)), float(motion.get("phase_strength", 0.0))
        ph = float(motion.get("phase_offset_beats", 0.0))
    except (TypeError, ValueError):
        return None
    if conf < LOCK_CONF or strength < LOCK_STRENGTH or not math.isfinite(ph):
        return None
    return ph % 1.0


VISION_TRUST = 0.5                   # an anchor's confidence (loopkit.vision.ANCHOR_TRUST) from which its phase is used


def _vision_phase(vision):
    """The phase (0..1) of a clip's vision anchor (the sidecar's `vision` block), or None when there is no trusted one."""
    if not isinstance(vision, dict) or vision.get("status") != "ok":
        return None
    a = vision.get("anchor")
    if not isinstance(a, dict):
        return None
    try:
        conf, ph = float(a.get("confidence", 0.0)), float(a.get("phase_beats"))
    except (TypeError, ValueError):
        return None
    if conf < VISION_TRUST or not math.isfinite(ph) or not 0.0 <= ph < 1.0:
        return None
    return ph


def phase_beats(motion, vision=None) -> float:
    """The clip beat (0..1) a peak falls on. From the sidecar's `motion` block when its reading is confident, else from
    the strongest event of its `vision` block (the caller passes it only in a `+vision` mode), else 0: no lock."""
    ph = _motion_phase(motion)
    if ph is None:
        ph = _vision_phase(vision)
    return 0.0 if ph is None else ph
