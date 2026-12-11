"""Loop planning and closure for ingest. Pure numpy: no ffmpeg, no files.

plan_loops looks at low-resolution frames and, for every beat length that is a whole number of frames at this rate
and tempo, finds the start frame whose window closes best (loopkit.seam). Each candidate records the seam metrics of
the raw window, before any closure, and a recommended closure: "exact" if the raw window already loops, else
"crossfade". Closure functions work on full-resolution uint8 RGB frames of shape (N, H, W, 3):

  close_exact      the window as it is.
  close_crossfade  `length` frames. The first `overlap` output frames blend from the frames that FOLLOW the window
                   into the window's own start (cosine ramp), so the last output frame (source frame start+length-1)
                   is followed by a natural next frame. If the clip has no room after the window, the frames BEFORE
                   the start are blended into the tail instead, ending on source frame start-1.
  close_pingpong   forward then backward without repeating the two end frames; length must be even.

Blending is done in linear light (sRGB decoded, mixed, encoded again). Mixing sRGB values directly darkens the
middle of a dissolve; the linear mix keeps mid-fade brightness, which matters on a projector. This treats the
decoded frames as sRGB, which is close to right for bt709 video. Inputs are never modified. Frames may also be
(N, H, W, 4) straight RGBA: alpha then mixes linearly and colour is mixed weighted by alpha (see blend).
"""
from fractions import Fraction
from typing import Callable, Iterator, List, NamedTuple, Optional, Sequence

import numpy as np

from . import beats as _beats
from . import seam

MIN_NEAREST_FRAMES = 4  # with frame_rounding="nearest", shorter windows are not offered
ROUNDINGS = ("exact", "nearest", "auto")
NEAREST_TOLERANCE = Fraction(1, 100)  # "auto": a rounded length may differ from the exact beat length by at most 1 %
EXACT_SCORE_MAX = 1.5  # a seam score up to this is already a clean loop (about 1 is perfect; the Veo clip scores 3+)
_cost = seam._cost


class Candidate(NamedTuple):
    start: int
    frames: int
    beats: int
    score: Optional[float]
    accel: Optional[float]
    stall: bool
    closure: str


def overlap_frames(overlap_beats: float, bpm: float, fps) -> int:
    """Crossfade length in whole frames (rounded), 0 for no overlap. This is the wish; see clamp_overlap."""
    ob = _beats.finite(overlap_beats, "overlap_beats", minimum=0.0)
    if ob <= 0:
        return 0
    return max(1, int(round(ob * _beats.frames_per_beat(bpm, fps))))


def clamp_overlap(overlap: int, length: int) -> int:
    """The crossfade that is actually used for a loop of `length` frames: always shorter than the loop, at most
    half of it (but 2 frames for a tiny loop), 0 stays 0. A 1-beat loop with a 1-beat overlap would otherwise be
    asked for an overlap as long as the loop itself."""
    if overlap <= 0 or length < 2:
        return 0
    return min(overlap, max(2, length // 2), length - 1)


def is_exact(score: Optional[float], stall: bool) -> bool:
    return (score is None or score <= EXACT_SCORE_MAX) and not stall


def window_frames(beats: float, bpm: float, fps, rounding: str = "exact") -> int:
    """Frames in `beats` beats. "exact" raises ValueError unless whole. "nearest" rounds half up: floor(x + 1/2).

    Half up (not half to even) so the result never depends on the parity of the neighbour: 8 beats at 128 BPM and
    30 fps is exactly 112.5 frames and gives 113 (derived tempo 127.43), not 112.
    "auto" is the exact count when it is whole, else the nearest count when that is within NEAREST_TOLERANCE (1 %)
    of the exact length (so the tempo is off by at most about 1 %), else ValueError.
    """
    if rounding == "exact":
        return _beats.beats_to_frames(beats, bpm, fps)
    if rounding not in ROUNDINGS:
        raise ValueError(f"frame_rounding must be one of {ROUNDINGS}, got {rounding!r}")
    x = _beats._frac(beats, "beats") * _beats.fps_fraction(fps) * 60 / _beats._frac(bpm, "bpm")
    n = int((x + Fraction(1, 2)).__floor__())
    if rounding == "auto" and abs(n - x) > NEAREST_TOLERANCE * x:
        raise ValueError(f"{beats} beats at {bpm} BPM and {fps} fps is {float(x):.4f} frames, more than "
                         f"{float(NEAREST_TOLERANCE):.0%} from a whole number")
    return n


def rounding_used(cands, bpm: float, fps) -> str:
    """"nearest" if any planned window is not the exact beat length (an "auto" plan that had to round), else "exact"."""
    for c in cands:
        try:
            _beats.beats_to_frames(c.beats, bpm, fps)
        except ValueError:
            return "nearest"
    return "exact"


def plan_loops(analysis_frames, fps, bpm: float = 120, beat_lengths: Sequence[int] = (4, 8, 16), max_results: int = 3,
               overlap_beats: float = 1, frame_rounding: str = "exact", start_s: Optional[float] = None,
               search_s: float = 0.0, closure: str = "auto") -> List[Candidate]:
    """Best window per usable beat length, best first, at most `max_results`.

    A length is used only if its frame count is whole (frame_rounding "exact") or at least MIN_NEAREST_FRAMES after
    rounding ("nearest"), and length + crossfade overlap fits in the clip. Starts are searched over frames[: n - ov]
    so a head crossfade always has its extra frames. With `start_s` the window starts at that time (rounded to a
    frame) when search_s is 0, or at the best seam within +/- search_s of it; the rest of the clip is not searched.
    The crossfade overlap is clamped per length (clamp_overlap). With closure "pingpong" no overlap is needed and
    only even lengths of at least 4 frames are offered.
    frame_rounding "auto" plans with "exact" and, only when that gives nothing, again with every length rounded to
    the nearest frame where the error is at most NEAREST_TOLERANCE (1 %): 29.97, 59.94 and 23.976 fps video has no
    whole-frame beat length at ordinary tempos.
    """
    if frame_rounding == "auto":
        found = plan_loops(analysis_frames, fps, bpm, beat_lengths, max_results, overlap_beats, "exact", start_s,
                           search_s, closure)
        if found:
            return found
    frames = np.asarray(analysis_frames)
    n = len(frames)
    rate = _beats.fps_fraction(fps)
    ov_wish = overlap_frames(overlap_beats, bpm, fps)
    found: List[Candidate] = []
    for b in sorted(set(beat_lengths)):
        try:
            length = window_frames(b, bpm, fps, frame_rounding)
        except ValueError:
            continue
        if length < (3 if frame_rounding == "exact" else MIN_NEAREST_FRAMES):
            continue
        if closure == "pingpong":
            if length < 4 or length % 2:
                continue
            ov = 0
        else:
            ov = clamp_overlap(ov_wish, length)
        if length + ov > n:
            continue
        last = n - ov - length  # last start that leaves room for the crossfade
        if start_s is None:
            start, _ = seam.best_loop_windows(frames[:n - ov], [length])[length]
        else:
            s0 = int(round(start_s * float(rate)))
            sf = int(round(max(0.0, search_s) * float(rate)))
            lo, hi = max(0, s0 - sf), min(s0 + sf, last)
            if lo > hi:
                continue
            if lo == hi:
                start = lo
            else:
                start = lo + seam.best_loop_windows(frames[lo:hi + length], [length])[length][0]
        m = seam.seam_metrics(frames[start:start + length])
        beats_out = int(b) if float(b).is_integer() else b
        found.append(Candidate(start, length, beats_out, m["score"], m["accel"], m["stall"],
                               "exact" if is_exact(m["score"], m["stall"]) else "crossfade"))
    found.sort(key=lambda c: (round(_cost(c.score), 6), -c.beats))
    return found[:max(0, max_results)]


# ---------------------------------------------------------------- blending

def cosine_ramp(n: int) -> np.ndarray:
    """Weights 0.5 - 0.5 cos(pi i / n) for i = 0 .. n-1: starts at 0, eases in, never quite reaches 1."""
    return 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)


_S = np.arange(256, dtype=np.float32) / 255.0
_TO_LIN = np.where(_S <= 0.04045, _S / 12.92, ((_S + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _to_srgb8(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    s = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return np.clip(np.rint(s * 255.0), 0, 255).astype(np.uint8)


def _blend_rgba(a: np.ndarray, b: np.ndarray, wi: float) -> np.ndarray:
    """One straight-alpha RGBA frame mix: alpha mixes linearly, colour is mixed premultiplied (in linear light) and
    divided back out, so the colour hiding under a transparent pixel never shows. Where both are fully transparent
    the colour is the plain mix."""
    aa = a[..., 3:4].astype(np.float32) / 255.0 * (1.0 - wi)
    ab = b[..., 3:4].astype(np.float32) / 255.0 * wi
    al = aa + ab
    la, lb = _TO_LIN[a[..., :3]], _TO_LIN[b[..., :3]]
    with np.errstate(invalid="ignore", divide="ignore"):
        col = np.where(al > 0, (la * aa + lb * ab) / np.where(al > 0, al, 1.0), la * (1.0 - wi) + lb * wi)
    out = np.empty(a.shape, np.uint8)
    out[..., :3] = _to_srgb8(col)
    out[..., 3] = np.clip(np.rint(al[..., 0] * 255.0), 0, 255).astype(np.uint8)
    return out


def blend(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(1 - w) * a + w * b per frame in linear light. a, b are (N, H, W, 3) uint8 RGB or (N, H, W, 4) straight
    RGBA (see _blend_rgba), w is (N,)."""
    out = np.empty(a.shape, np.uint8)
    rgba = a.shape[-1] == 4
    for i in range(len(a)):
        wi = float(w[i])
        if wi <= 0.0:
            out[i] = a[i]
        elif wi >= 1.0:
            out[i] = b[i]
        elif rgba:
            out[i] = _blend_rgba(a[i], b[i], wi)
        else:
            out[i] = _to_srgb8(_TO_LIN[a[i]] * (1.0 - wi) + _TO_LIN[b[i]] * wi)
    return out


# ---------------------------------------------------------------- closure

def _check_window(n: int, start: int, length: int) -> None:
    if not (length >= 1 and start >= 0 and start + length <= n):
        raise ValueError(f"window {start}..{start + length} does not fit in {n} frames")


def close_exact(frames: np.ndarray, start: int, length: int) -> np.ndarray:
    """The window start .. start+length-1 unchanged (a view, not a copy)."""
    _check_window(len(frames), start, length)
    return frames[start:start + length]


def crossfade_mode(n: int, start: int, length: int, overlap: int) -> str:
    """"head" if `overlap` frames follow the window, else "tail" if that many precede it, else ValueError."""
    _check_window(n, start, length)
    if start + length + overlap <= n:
        return "head"
    if start >= overlap:
        return "tail"
    raise ValueError(f"no room for a {overlap}-frame crossfade around frames {start}..{start + length} of {n}")


def close_crossfade(frames: np.ndarray, start: int, length: int, overlap: int) -> np.ndarray:
    """Exactly `length` frames that wrap smoothly. See the module docstring for the head and tail modes."""
    n = len(frames)
    if not (0 <= overlap < length):
        raise ValueError(f"overlap must be from 0 to length-1, got {overlap} for length {length}")
    if overlap == 0:
        _check_window(n, start, length)
        return frames[start:start + length].copy()
    mode = crossfade_mode(n, start, length, overlap)
    out = frames[start:start + length].copy()
    if mode == "head":
        out[:overlap] = blend(frames[start + length:start + length + overlap], frames[start:start + overlap],
                              cosine_ramp(overlap))
    else:
        w = 0.5 - 0.5 * np.cos(np.pi * (np.arange(overlap) + 1) / overlap)  # reaches 1 on the last frame
        out[length - overlap:] = blend(frames[start + length - overlap:start + length],
                                       frames[start - overlap:start], w)
    return out


def close_pingpong(frames: np.ndarray, start: int, length: int) -> np.ndarray:
    """Forward, then backward without repeating either end frame. `length` must be even and at least 4."""
    if length < 4 or length % 2:
        raise ValueError(f"ping-pong needs an even length of at least 4 frames, got {length}")
    k = length // 2 + 1
    _check_window(len(frames), start, k)
    return np.concatenate([frames[start:start + k], frames[start + 1:start + k - 1][::-1]])


def stream_crossfade(source: Callable[[int, int], Iterator[np.ndarray]], n: int, start: int, length: int,
                     overlap: int) -> Iterator[np.ndarray]:
    """close_crossfade as a generator of full-resolution frames, holding about `overlap` frames at a time.

    `source(first, count)` yields source frames first .. first+count-1 (for example a decode pipe). The overlap's
    partner frames (the frames after the window in head mode, before it in tail mode) are read first and kept; the
    window itself then streams through, one frame in flight, and each partner is released as soon as it is blended.
    Output is identical to close_crossfade. n is the number of frames in the source.
    """
    if not (0 <= overlap < length):
        raise ValueError(f"overlap must be from 0 to length-1, got {overlap} for length {length}")
    if overlap == 0:
        _check_window(n, start, length)
        yield from source(start, length)
        return
    mode = crossfade_mode(n, start, length, overlap)
    if mode == "head":
        partner = list(source(start + length, overlap))
        ramp = cosine_ramp(overlap)
    else:
        partner = list(source(start - overlap, overlap))
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(overlap) + 1) / overlap)
    if len(partner) != overlap:
        raise RuntimeError(f"decoded {len(partner)} crossfade frames, expected {overlap}")
    count = 0
    for i, cur in enumerate(source(start, length)):
        count += 1
        if mode == "head" and i < overlap:
            out = blend(partner[i][None], cur[None], ramp[i:i + 1])[0]
            partner[i] = None
        elif mode == "tail" and i >= length - overlap:
            j = i - (length - overlap)
            out = blend(cur[None], partner[j][None], ramp[j:j + 1])[0]
            partner[j] = None
        else:
            out = cur
        yield out
    if count != length:
        raise RuntimeError(f"decoded {count} frames, expected {length}")
