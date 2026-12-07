"""Turn N beats of a recording (for example the engine's own MP4 capture) into one library loop, at any tempo.

    python -m loopkit.from_recording RECORDING --library library --bpm 128 --beats 8 [--start 0] [--search 0]
                                     [--name X] [--tag T]

A recording is already at the live tempo, so the loop is the whole number of frames nearest to
beats * 60 * fps / bpm (round half up: 8 beats at 128 BPM and 30 fps is 112.5, so 113). The sidecar records the real
frame and beat counts and the derived tempo; the requested tempo and the rounding go in provenance.closure_detail.
The window starts at start_s (or the best seam within +/- search_s of it), closes by crossfade unless the raw seam is
already exact, and is encoded through loopkit.ingest. A recording too short for start + loop + overlap is refused
before anything is written. Optional extra_provenance (scene name, engine parameters) is stored as provenance.extra.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import beats as _beats
from . import encode as _enc
from . import ingest as _ing
from . import ingest_loops as il
from . import ingest_media as im

PROGRAM = "loopkit.from_recording"
MAX_EXTRA_BYTES = 32 * 1024


def clean_extra(extra: Optional[dict]):
    """(JSON-safe copy of extra or None, note). Unserialisable keys are dropped. Over 32 KB the whole thing is dropped."""
    if not extra:
        return None, ""
    keep, dropped = {}, []
    for k, v in extra.items():
        try:
            json.dumps({str(k): v}, allow_nan=False)
            keep[str(k)] = v
        except (TypeError, ValueError):
            dropped.append(str(k))
    note = f"extra_provenance keys dropped (not JSON-safe): {','.join(dropped)}" if dropped else ""
    size = len(json.dumps(keep, ensure_ascii=False).encode("utf-8"))
    if size > MAX_EXTRA_BYTES:
        return None, f"extra_provenance dropped ({size} bytes, over {MAX_EXTRA_BYTES})"
    return (json.loads(json.dumps(keep)) or None), note


def loop_from_recording(recording, library_root, bpm: float, beats: float, start_s: float = 0.0, search_s: float = 0.0,
                        overlap_beats: float = 1.0, name: Optional[str] = None, tags: Sequence[str] = ("engine",),
                        extra_provenance: Optional[dict] = None, codec: str = "auto", ffmpeg: Optional[str] = None):
    """One loop clip (an ingest.IngestedClip) from `beats` beats of the recording. Raises ValueError before writing
    anything if the recording is too short or the arguments are unusable."""
    bpm, overlap_beats, start_s, search_s = _ing.check_args(bpm, overlap_beats, start_s, search_s)
    beats = _beats.finite(beats, "beats", positive=True)
    finfo = _enc.find_ffmpeg([ffmpeg] if ffmpeg else None)
    if not finfo.path:
        raise RuntimeError("no working ffmpeg found")
    info = im.probe(recording, finfo.path)
    length = il.window_frames(beats, bpm, info.fps, "nearest")
    ov = il.clamp_overlap(il.overlap_frames(overlap_beats, bpm, info.fps), length)
    rate = float(info.fps)
    first = max(0, int(round(start_s * rate)) - int(round(search_s * rate)))   # the earliest start the search may take
    need = first + length + ov
    if info.frames is not None and need > info.frames:
        miss = (need - info.frames) / rate
        where = f"start {start_s:g} s" + (f" (searching {search_s:g} s earlier)" if search_s else "")
        raise ValueError(f"recording has {info.frames} frames ({info.frames / rate:.2f} s) but {where} + "
                         f"{beats:g} beats ({length} frames) + overlap ({ov} frames) needs {need}: "
                         f"{miss:.2f} s missing")
    extra, note = clean_extra(extra_provenance)
    out = _ing.ingest(recording, library_root, name=name, bpm=bpm, beat_lengths=(beats,), closure="auto",
                      overlap_beats=overlap_beats, codec=codec, max_clips=1, tags=tuple(tags), ffmpeg=finfo.path,
                      frame_rounding="nearest", start_s=start_s, search_s=search_s, program=PROGRAM,
                      extra_provenance=extra, detail_note=note)
    return out[0]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m loopkit.from_recording",
                                 description="Make a library loop from N beats of a recording.")
    ap.add_argument("recording")
    ap.add_argument("--library", default="library")
    ap.add_argument("--bpm", type=float, required=True)
    ap.add_argument("--beats", type=float, required=True)
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the recording")
    ap.add_argument("--search", type=float, default=0.0, help="look this many seconds either side for the best seam")
    ap.add_argument("--overlap-beats", type=float, default=1.0)
    ap.add_argument("--name")
    ap.add_argument("--codec", default="auto", choices=("auto",) + _enc.CODECS)
    ap.add_argument("--tag", action="append", default=None)
    a = ap.parse_args(argv)
    try:
        c = loop_from_recording(a.recording, a.library, a.bpm, a.beats, a.start, a.search, a.overlap_beats, a.name,
                                tuple(a.tag) if a.tag else ("engine",), codec=a.codec)
    except Exception as e:  # one line and exit 1 whatever went wrong
        print(_ing.error_line(e), file=sys.stderr)
        return 1
    d = c.sidecar
    from .beats import fps_fraction
    print(f"{c.slug} beats={d['beats']} frames={d['frames']} fps={_ing._fps_text(fps_fraction(d['fps']))} "
          f"closure={d['loop_closure']} seam_before={_ing._score_text(c.before)} seam_after={_ing._score_text(c.after)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
