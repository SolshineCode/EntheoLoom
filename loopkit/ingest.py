"""Turn an outside video (for example a Google Veo clip) into seamless loop clips in a loop library.

    python -m loopkit.ingest SOURCE --library library [--name X] [--bpm 120] [--beats 4,8,16] [--closure auto]
                             [--max-clips 3] [--tag veo]

Pipeline: probe, decode a low-resolution copy, plan the best whole-beat windows (ingest_loops.plan_loops), then for
each window decode full resolution, close the loop (exact, crossfade or ping-pong), encode through LoopWriter,
write a thumbnail (frame at 25 percent, 320 px wide), a dominant palette, and a sidecar whose provenance records the
source hash, the source file's base name (never a path) and the closure detail. The sidecar `seam` is measured on the
final output at full resolution. Control maps (luma matte) are not written: the format has no matte definition yet.

The source is only ever an argument to ffmpeg/ffprobe and a file to hash. If anything fails, every clip folder this
call reserved is removed, so a failed ingest leaves the library as it was. Memory: the exact and crossfade paths
stream. A crossfade holds only the overlap's partner frames (default one beat) plus a few frames in flight, and the
seam check reads the output as it goes to the encoder, keeping only 1/8-scale luma of three frames. Ping-pong holds
half the loop. Window search runs on 160 px wide decodes, written straight into one preallocated array that is
kept under im.ANALYSIS_BUDGET (256 MiB): a very long source gets a narrower analysis width, and one too long even
for that is refused with a clear message. Beat lengths are whole numbers of frames when one fits; when none does
(29.97, 59.94, 23.976 fps video) the nearest frame count is used where it is within 1 % of the exact length (see
ingest, frame_rounding "auto"). With a pinned start (start_s) only the frames around it are analysed. The
crossfade overlap is clamped to at most half the loop (ingest_loops.clamp_overlap), so a 1-beat loop works.
A still image (PNG, WebP, JPEG, TIFF, BMP with one frame) is routed to ingest_image, which writes ONE clip, a
single-frame Hap Alpha video (see FORMAT.md, "Still images"). An animated WebP stays on the video path.
A video with real transparency (an animated GIF with a see-through background, ProRes 4444, WebM with alpha; see
ingest_media.has_alpha) is decoded as RGBA and written as Hap Alpha (FORMAT.md, "Videos with transparency") unless
another codec is asked for. Sources without transparency take exactly the old path.
With --cutout (and optionally --cutout-at X,Y) a still image first has its background removed by the local model
in loopkit/cutout.py (FORMAT.md, "Cut-outs"); video cut-outs are loopkit/cutout_video.py.
Every failure from bad input is a ValueError (a decode failure is a DecodeError, both RuntimeError and ValueError);
the command line prints one "error: ..." line and exits 1.
"""
import argparse
import math
import shutil
import sys
from fractions import Fraction
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from . import beats as _beats
from . import encode as _enc
from . import ingest_loops as il
from . import ingest_media as im
from . import library, seam, sidecar, stills
from . import neon as _neon
from . import tempo as _tempo
from . import vision as _vision
from .encode import LoopWriter

CLOSURES = ("auto", "exact", "crossfade", "pingpong")
WHOLE = ("auto", "never")      # loop import: keep a source whose ends already meet as one whole-length loop
WHOLE_MAX_BEATS = 64           # longer natural loops are not beat loops (whole-clip VRAM): import them with --full
PROGRAM = "loopkit.ingest"
KMEANS_SEED = 0
DEFAULT_BPM = 120.0                    # the tempo kept when none is given and the picture's own reading is too weak


class IngestedClip(NamedTuple):
    slug: str
    dir: Path
    sidecar: dict
    before: dict  # seam metrics of the raw window (low-resolution analysis)
    after: dict   # seam metrics of the written loop (full resolution)


# ---------------------------------------------------------------- helpers

def parse_beats(text: str) -> Tuple[int, ...]:
    try:
        out = tuple(int(p) for p in str(text).replace(" ", "").split(",") if p)
    except ValueError:
        raise ValueError(f"beats must be whole numbers like 4,8,16, got {text!r}") from None
    if not out or any(b <= 0 for b in out):
        raise ValueError(f"beats must be positive whole numbers, got {text!r}")
    return out


def choose_codec(requested: str, hap_available: bool, width: int, height: int) -> str:
    """"auto" is hap when a HAP-capable ffmpeg exists and both sides divide by 4, else h264_intra."""
    if requested == "auto":
        return "hap" if hap_available and width % 4 == 0 and height % 4 == 0 else "h264_intra"
    if requested not in _enc.CODECS:
        raise ValueError(f"unknown codec {requested!r}")
    return requested


def fit_size(codec: str, width: int, height: int) -> Tuple[int, int]:
    """Largest size not above (width, height) that the codec accepts: multiples of 4 for HAP, of 2 for H.264."""
    m = 2 if codec == "h264_intra" else 4
    return width - width % m, height - height % m


def dominant_palette(frames: np.ndarray, k: int = 5, iters: int = 20, max_pixels: int = 20000) -> List[str]:
    """Up to k colours (#rrggbb), biggest share first, by k-means with k-means++ seeding and a fixed seed."""
    px = np.asarray(frames).reshape(-1, 3)
    if len(px) > max_pixels:
        px = px[np.linspace(0, len(px) - 1, max_pixels).astype(np.int64)]
    px = px.astype(np.float32)
    rng = np.random.default_rng(KMEANS_SEED)
    cent = [px[rng.integers(len(px))]]
    for _ in range(1, k):
        d = np.min([((px - c) ** 2).sum(1) for c in cent], axis=0)
        if d.sum() <= 0:
            break
        cent.append(px[rng.choice(len(px), p=d / d.sum())])
    cent = np.array(cent, np.float32)
    for _ in range(iters):
        lab = np.argmin(((px[:, None, :] - cent[None]) ** 2).sum(2), axis=1)
        new = np.array([px[lab == i].mean(0) if np.any(lab == i) else cent[i] for i in range(len(cent))], np.float32)
        if np.allclose(new, cent):
            break
        cent = new
    lab = np.argmin(((px[:, None, :] - cent[None]) ** 2).sum(2), axis=1)
    counts = np.bincount(lab, minlength=len(cent))
    out: List[str] = []
    for i in np.argsort(-counts, kind="stable"):
        if counts[i] == 0:
            continue
        r, g, b = (int(np.clip(round(v), 0, 255)) for v in cent[i])
        hx = f"#{r:02x}{g:02x}{b:02x}"
        if hx not in out:
            out.append(hx)
    return out[:k]


def _fps_text(fps) -> str:
    if not isinstance(fps, Fraction):
        return str(fps)
    return str(fps.numerator) if fps.denominator == 1 else f"{fps.numerator}/{fps.denominator}"


def no_loop_message(beat_lengths, fps, bpm, n: int, frame_rounding: str) -> str:
    if frame_rounding == "nearest":
        return (f"no usable loop: none of {tuple(beat_lengths)} beats is at least {il.MIN_NEAREST_FRAMES} frames at "
                f"{_fps_text(fps)} fps and {bpm} BPM and fits (with its crossfade) in {n} frames")
    near = f" (or within {100 * float(il.NEAREST_TOLERANCE):g} % of one)" if frame_rounding == "auto" else ""
    return (f"no usable loop: none of {tuple(beat_lengths)} beats is a whole number of frames{near} at "
            f"{_fps_text(fps)} fps and {bpm} BPM and fits in {n} frames")


def check_args(bpm, overlap_beats, start_s, search_s):
    """Finite, sane numbers or ValueError. Returns them as floats (start_s may stay None)."""
    bpm = _beats.finite(bpm, "bpm", positive=True)
    overlap_beats = _beats.finite(overlap_beats, "overlap_beats", minimum=0.0)
    if start_s is not None:
        start_s = _beats.finite(start_s, "start_s", minimum=0.0)
    search_s = _beats.finite(search_s, "search_s", minimum=0.0)
    return bpm, overlap_beats, start_s, search_s


def _score_text(m: dict) -> str:
    return "none" if m["score"] is None else f"{m['score']:.2f}"


def whole_loop(analysis, fps, bpm: float):
    """(Candidate, natural_loop record) when the whole analysed source already loops (loopkit.natural "match") and
    is at most WHOLE_MAX_BEATS long at `bpm`, else None. The loop keeps every frame (a repeated closing frame is
    dropped) and its beats are the nearest whole number (at least 1), so it stays on the bar at about `bpm`."""
    from . import natural as _nat
    if len(analysis) < 8:
        return None
    rate = float(fps)
    res = _nat.check(analysis, rate)
    if res["verdict"] != "match":
        return None
    length = len(analysis) - (1 if res["drop_last"] else 0)
    beats = max(1, int(round(length / rate * bpm / 60.0)))
    if beats > WHOLE_MAX_BEATS:
        return None
    return (il.Candidate(0, length, beats, res["score"], res["accel"], res["stall"], "exact"),
            _nat.sidecar_record(res))


# ---------------------------------------------------------------- ingest

def ingest(source, library_root, name: Optional[str] = None, bpm: Optional[float] = 120, beat_lengths: Sequence[int] = (4, 8, 16),
           closure: str = "auto", overlap_beats: float = 1, codec: str = "auto", max_clips: int = 3,
           tags: Sequence[str] = (), ffmpeg: Optional[str] = None, frame_rounding: str = "auto",
           start_s: Optional[float] = None, search_s: float = 0.0, program: str = PROGRAM,
           extra_provenance: Optional[dict] = None, detail_note: str = "",
           max_side: int = stills.DEFAULT_MAX_SIDE, cutout=False, matting=None,
           cutout_points=None, origin: Optional[str] = None, credit: Optional[str] = None,
           read_motion: bool = False, vision_events: str = "off", keep_bpm: bool = False, whole: str = "auto", neon=None) -> List[IngestedClip]:
    """Write up to `max_clips` loop clips from `source` into the library and return them. See the module docstring.

    frame_rounding "auto" (the default) uses whole-frame beat lengths when one fits; when none does (29.97, 59.94
    and 23.976 fps video at ordinary tempos) it takes the nearest frame count for every length whose rounding error
    is at most 1 % of the loop (il.NEAREST_TOLERANCE; the tempo is then off by at most about 1 %). "exact" never
    rounds. "nearest" accepts any tempo (window = round-half-up of beats * 60 * fps / bpm frames). start_s
    pins the window start (or, with search_s, the search range) instead of searching the whole clip.

    bpm=None asks for the tempo to be read from the picture (loopkit.tempo: periodicity of frame-difference energy;
    the clip has no audio). A reading with confidence of tempo.TRUST (0.4) or more is used for the windows; a weaker
    one keeps DEFAULT_BPM. A number the caller gives always wins, and so does the beats list. Either way the sidecar
    gets the additive `motion` block (FORMAT.md, "Motion tempo"): the reading, its confidence and the frames where the
    motion peaks, which Stage uses to lock the clip's beat to the music. With a bpm given as a number nothing is read
    unless `read_motion` is true (the CLI and the importer set it); a plain call writes no `motion`.

    `vision_events` (off, local or agy; off by default) asks a vision model to label each new clip's key moments and tie
    them to its beat grid (loopkit.vision; additive `vision` field). local is the local Ollama model; agy sends the
    clip's frames to Gemini through the Antigravity CLI and so must be named for the run. It never fails an ingest: a
    problem is recorded in the clip's `vision` field (status failed, with the reason).

    A still image is routed to ingest_image (one clip; beats is the first of beat_lengths, max_side applies).
    `cutout` (True or "force") removes the background of a still image (see apply_cutout); it is refused for a
    video, whose cut-outs are made by loopkit.cutout_video.
    `neon` ("still" or "run") draws a still image as neon (loopkit.neon); it is refused for a video.
    `origin` (made, owned or external; None = unknown) and `credit` go in provenance, and the origin is also a tag
    (FORMAT.md, "Where a clip came from").
    `whole` "auto" (default): when the whole source already loops (loopkit.natural verdict "match", no pinned start,
    at most WHOLE_MAX_BEATS long) it becomes ONE loop of the whole length, its beat count rounded to a whole number
    at `bpm`, tagged natural-loop and protected (FORMAT.md "Long clips"), instead of being cut into short windows.
    """
    who = sidecar.origin_fields(origin, credit)     # a bad origin is refused before anything is read or written
    vision_mode = _vision.parse_backend(vision_events)
    neon = _neon.parse_mode(neon)
    if whole not in WHOLE:
        raise ValueError(f"whole must be one of {WHOLE}, got {whole!r}")
    if frame_rounding not in il.ROUNDINGS:
        raise ValueError(f"frame_rounding must be one of {il.ROUNDINGS}, got {frame_rounding!r}")
    if closure not in CLOSURES:
        raise ValueError(f"closure must be one of {CLOSURES}, got {closure!r}")
    auto_tempo = bpm is None
    bpm, overlap_beats, start_s, search_s = check_args(DEFAULT_BPM if auto_tempo else bpm, overlap_beats, start_s, search_s)
    finfo = _enc.find_ffmpeg([ffmpeg] if ffmpeg else None)
    if not finfo.path:
        raise RuntimeError("no working ffmpeg found")
    ff = finfo.path
    source = Path(source)
    if stills.has_image_extension(source) and stills.still_info(source, ff) is not None:
        return [ingest_image(source, library_root, name=name, tags=tags, max_side=max_side,
                             beats=float(beat_lengths[0]) if beat_lengths else 4.0, bpm=bpm, ffmpeg=ff,
                             program=program, extra_provenance=extra_provenance, cutout=cutout,
                             matting=matting, cutout_points=cutout_points, origin=origin, credit=credit, neon=neon)]
    if neon:
        raise ValueError("neon is made from a still image, not from a video")
    if cutout:
        raise ValueError("--cutout works on still images here; for a video use python -m loopkit.cutout_video")
    info = im.probe(source, ff)
    a0, count = 0, None
    if start_s is not None and info.frames is not None:
        # a pinned start needs only the frames around it, not a decode of the whole (maybe hours long) source
        rate = float(info.fps)
        s0, sf = int(round(start_s * rate)), int(round(search_s * rate))
        ov_w = il.overlap_frames(overlap_beats, bpm, info.fps)
        longest = 0
        for b in set(beat_lengths):
            try:
                longest = max(longest, il.window_frames(b, bpm, info.fps, frame_rounding))
            except ValueError:
                pass
        a0 = min(max(0, s0 - sf), info.frames)
        count = max(0, min(info.frames, s0 + sf + longest + ov_w) - a0)
    analysis = im.read_analysis(source, ff, info=info, start=a0, count=count)
    if count is None:                                   # n = frames in the whole source
        n = len(analysis)
    elif len(analysis) < count:
        n = a0 + len(analysis)
    else:
        n = info.frames
    est, tempo_source = None, "supplied"
    gray = None
    if (auto_tempo or read_motion) and len(analysis) >= _tempo.MIN_FRAMES:
        gray = _tempo.gray_small(analysis)
        est = _tempo.analyze(gray, float(info.fps), circular=False)
    if auto_tempo:
        if start_s is None and est and est["bpm"] and est["confidence"] >= _tempo.TRUST:
            bpm, tempo_source = round(float(est["bpm"]), 2), "estimated"
        else:
            tempo_source = "default"
    natural = whole_loop(analysis, info.fps, bpm) if (whole == "auto" and start_s is None and count is None
                                                       and closure in ("auto", "exact")) else None
    if natural is not None:
        cands, frame_rounding = [natural[0]], "nearest"
    else:
        cands = il.plan_loops(analysis, info.fps, bpm=bpm, beat_lengths=beat_lengths, max_results=max_clips,
                              overlap_beats=overlap_beats, frame_rounding=frame_rounding,
                              start_s=None if start_s is None else start_s - a0 / float(info.fps),
                              search_s=search_s, closure=closure)
    cands = [c._replace(start=c.start + a0) for c in cands]
    if frame_rounding == "auto" and cands and natural is None:              # what the plan really did, for the sidecar and the messages
        frame_rounding = il.rounding_used(cands, bpm, info.fps)
    if not cands and source.suffix.lower() == ".gif" and start_s is None:
        # An animated GIF is usually a short, already-looping clip: when none of the asked lengths fits, keep ONE loop
        # of the longest length that does (nearest-frame rounding, shorter lengths down to 1 beat).
        tries = sorted({b for b in (1, 2, 4, 8, 16, 32) if b <= max(beat_lengths, default=4)} | set(beat_lengths), reverse=True)
        for b in tries:
            cands = il.plan_loops(analysis, info.fps, bpm=bpm, beat_lengths=(b,), max_results=1,
                                  overlap_beats=min(overlap_beats, b / 4), frame_rounding="nearest", closure=closure)
            if cands:
                frame_rounding, overlap_beats = "nearest", min(overlap_beats, b / 4)
                break
    if not cands:
        raise ValueError(no_loop_message(beat_lengths, info.fps, bpm, n, frame_rounding))
    # Real transparency (an animated GIF with a see-through background, ProRes 4444, WebM with alpha) is kept as
    # Hap Alpha, padded (not cropped) to a multiple of 4 with transparent pixels. Asking for another codec drops it.
    alpha = codec in ("auto", "hap_alpha") and finfo.hap and (codec == "hap_alpha" or im.has_alpha(source, ff, info))
    if alpha:
        codec = "hap_alpha"
        w2, h2 = info.width + (-info.width) % 4, info.height + (-info.height) % 4
    else:
        codec = choose_codec(codec, finfo.hap, info.width, info.height)
        w2, h2 = fit_size(codec, info.width, info.height)
    ov = il.overlap_frames(overlap_beats, bpm, info.fps)
    base = name if name else source.stem
    all_tags = sidecar.with_origin_tag(["ingest"] + (["alpha"] if alpha else []) + [t for t in tags], who.get("origin"))
    src_hash = sidecar.fingerprint(source)[0]
    made: List[IngestedClip] = []
    reserved: List[Path] = []
    try:
        for c in cands:
            made.append(_ingest_one(c, source, ff, info, n, w2, h2, codec, closure, ov, overlap_beats, bpm, base,
                                    library_root, all_tags, src_hash, analysis, reserved, frame_rounding, start_s,
                                    search_s, program, extra_provenance, detail_note, a0, alpha, who,
                                    motion=None if gray is None else (tempo_source, est, gray),
                                    natural=natural[1] if natural else None))
    except BaseException:
        for d in reserved:
            shutil.rmtree(d, ignore_errors=True)
        raise
    if vision_mode != "off":                         # after the clips are safely written; a failure only fills in `vision`
        for i, c in enumerate(made):
            sp = c.dir / f"{c.slug}.loop.json"
            try:
                _vision.annotate_clip(sp, vision_mode, ffmpeg=ff, keep_bpm=keep_bpm)
                made[i] = c._replace(sidecar=sidecar.load(sp))
            except Exception as ex:                  # the clip is already written: report, never fail
                print(f"note: vision events skipped for {c.slug}: {' '.join(str(ex).split())[:160]}", file=sys.stderr)
    return made


def _ingest_one(c, source, ff, info, n, w2, h2, codec, closure, ov, overlap_beats, bpm, base, library_root, tags,
                src_hash, analysis, reserved, frame_rounding="exact", start_s=None, search_s=0.0, program=PROGRAM,
                extra=None, note="", a0=0, alpha=False, who=None, motion=None, natural=None) -> IngestedClip:
    use = c.closure if closure == "auto" else closure
    L = c.frames
    ov_wish, ov = ov, il.clamp_overlap(ov, L)
    if use == "crossfade" and ov == 0:
        use = "exact"                                   # nothing to blend: the clip is the plain window
    x0, y0 = (info.width - w2) // 2, (info.height - h2) // 2
    cropped = (w2, h2) != (info.width, info.height)
    pad = ((-y0, h2 - info.height + y0), (-x0, w2 - info.width + x0), (0, 0))  # alpha: transparent, centred

    def src(first, count):  # full-resolution frames, centre-cropped (or for alpha padded) to a size the codec accepts
        got = 0
        frames = (im.iter_frames(source, ff, start=first, count=count, info=info, pix_fmt="rgba") if alpha else
                  im.iter_frames(source, ff, start=first, count=count, info=info))
        for f in frames:
            got += 1
            if not cropped:
                yield f
            elif alpha:
                yield np.pad(f, pad)
            else:
                yield f[y0:y0 + h2, x0:x0 + w2]
        if got != count:
            raise im.DecodeError(f"decoded {got} of {count} frames from the source")

    mode = ""
    if use == "crossfade":
        mode = il.crossfade_mode(n, c.start, L, ov) if ov else "none"
        frames_out = il.stream_crossfade(src, n, c.start, L, ov)
    elif use == "pingpong":
        if L % 2:
            raise ValueError(f"ping-pong needs an even frame count, {c.beats} beats is {L} frames")
        k = L // 2 + 1  # ping-pong holds half the loop in memory; it is not the streaming path
        half = np.stack(list(src(c.start, k)))
        if len(half) != k:
            raise RuntimeError(f"decoded {len(half)} frames, expected {k}")
        frames_out = iter(il.close_pingpong(half, 0, L))
    else:
        frames_out = src(c.start, L)

    slug = library.unique_slug(library_root, f"{base}-{c.beats}b" if natural is None else f"{base}-whole")
    paths = library.clip_paths(library_root, slug, _enc.codec_ext(codec))
    reserved.append(paths.dir)
    thumb = {}

    def tee():  # each output frame goes to the encoder as the seam check reads it, so no full loop is ever held
        for i, f in enumerate(frames_out):
            if alpha:  # spread colour under transparent pixels (no block-compression fringe); seam sees the composite
                f = stills.dilate_transparent(f)
            wr.write(f)
            if i == L // 4:
                thumb["frame"] = np.array(f)
            yield stills.composite_on_backdrop(f) if alpha else f

    with LoopWriter(ff, paths.video, (w2, h2), info.fps, codec, L) as wr:
        after = seam.seam_metrics(tee())  # measured on the full-resolution output (it keeps only 1/8-scale luma)
    before = {"metric": seam.METRIC, "score": c.score, "accel": c.accel, "stall": c.stall}
    recorded = use if use != "exact" or il.is_exact(after["score"], after["stall"]) else "none"
    if alpha:
        im.write_thumbnail(stills.composite_on_backdrop(thumb["frame"]), ff, paths.thumbnail, width=320)
        px = stills.opaque_pixels(thumb["frame"])
        palette = dominant_palette(px) if px.size else []
    else:
        im.write_thumbnail(thumb["frame"], ff, paths.thumbnail, width=320)
        palette = dominant_palette(analysis[c.start - a0:c.start - a0 + L])
    sha, nbytes = sidecar.fingerprint(paths.video)
    detail = f"{use}"
    if use == "crossfade":
        detail += f" overlap={ov} frames ({overlap_beats} beats) cosine ramp, linear light, mode={mode}"
        if ov != ov_wish:
            detail += f" (clamped from {ov_wish}: at most half the loop)"
    elif use == "pingpong":
        detail += " forward then backward, end frames not repeated"
    detail += (f"; source frames {c.start}..{c.start + L - 1}; seam before {_score_text(before)} after "
               f"{_score_text(after)}")
    if natural is not None:
        detail += (f"; whole source kept as one loop: its ends already meet (natural loop, score {natural['score']}, "
                   f"wrap {natural['wrap']}), {c.beats} beats at about {bpm:g} BPM")
    elif frame_rounding == "nearest":
        x = c.beats * 60 * float(info.fps) / bpm
        detail += f"; requested bpm={bpm:g}, frame_rounding=nearest ({x:.4f} -> {L} frames, half up)"
    if start_s is not None:
        detail += f"; start_s={start_s:g} search_s={search_s:g} -> start frame {c.start}"
    if alpha:
        detail += (f"; transparency kept (source {info.pix_fmt or info.alpha_decoder}, straight alpha, transparent "
                   f"colour dilated {stills.DILATE_PIXELS} px)")
        if cropped:
            detail += f"; padded {info.width}x{info.height}->{w2}x{h2} with transparent pixels"
    elif cropped:
        detail += f"; cropped {info.width}x{info.height}->{w2}x{h2}"
    if note:
        detail += f"; {note}"
    prov = {"program": program, "source_hash": src_hash, "source_name": source.name, "closure_detail": detail[:500],
            **(who or {})}
    if extra:
        prov["extra"] = extra
    block = None
    if motion is not None:                    # what the picture's own motion says, beside the tempo that was used
        src_kind, est0, gray = motion
        lo = c.start - a0
        clip_bpm = c.beats * 60.0 * float(info.fps) / L
        peaks, off, strength = _tempo.phase_of(gray[lo:lo + L], float(info.fps), clip_bpm, circular=recorded != "none")
        block = _tempo.motion_block(dict(est0 or {}, beats=c.beats, phase_frames=peaks, phase_offset_beats=off,
                                         phase_strength=strength), source=src_kind)
    data = sidecar.new_sidecar(
        video=paths.video_name, width=w2, height=h2, fps=info.fps, frames=L, beats=c.beats, codec=codec,
        loop_closure=recorded, seam=after, alpha="channel" if alpha else "none", alpha_premultiplied=False, motion=block,
        video_sha256=sha, video_bytes=nbytes, tags=list(tags), palette=palette,
        thumbnail=paths.thumbnail_name, provenance=prov,
        playback=None if natural is None else {"mode": "loop", "protect": True, "natural_loop": natural})
    if natural is not None:
        data["tags"] = sidecar.clean_tags(data["tags"] + ["natural-loop"])
    saved = sidecar.save(paths.sidecar, data)
    return IngestedClip(slug, paths.dir, saved, before, after)


# ---------------------------------------------------------------- still images

def parse_cutout(text) -> object:
    """The --cutout option: absent -> False, bare flag -> True, "force" -> "force" (even over real transparency)."""
    if text is None or text is False:
        return False
    if text is True or text == "" or str(text).lower() in ("1", "true", "yes", "on"):
        return True
    if str(text).lower() == "force":
        return "force"
    raise ValueError(f"--cutout takes no value or 'force', got {text!r}")


def apply_cutout(rgba: np.ndarray, mode, matting=None, points=None) -> Tuple[np.ndarray, Optional[dict]]:
    """Background removal for ingest_image. Returns (picture, provenance.cutout record or None when not asked).

    A picture that already has real transparency is left alone (with a printed note) unless mode is "force".
    The model is loaded here (and freed after) unless a Matting is passed in, which a batch can reuse. `points`
    ((x, y) fractions of the picture) say where the subject is instead of letting the model choose."""
    if not mode:
        return rgba, None
    from . import cutout as _co
    if mode != "force" and _co.has_real_alpha(rgba):
        note = "the image already has real transparency, so the cut-out was skipped (use --cutout=force)"
        print(f"note: {note}", flush=True)
        return rgba, {"applied": False, "note": note}
    own = matting is None
    m = matting if matting is not None else _co.Matting(points=points)
    if matting is not None and points:
        m.points = [tuple(float(v) for v in p) for p in points]
    try:
        out = m.cut_out(rgba)
        rec = {"applied": True, "forced": mode == "force", **m.settings()}
        st = m.last_stats
        rec.update({k: st.get(k) for k in ("seconds", "device", "precision", "peak_vram_mb", "opaque_fraction")})
        rec["subjects"] = len(st["subjects"]) if st.get("subjects") else None
    finally:
        if own:
            m.close()
    print(f"cut-out: {rec['seconds']:.2f} s on {rec['device']} ({rec['precision'] or 'n/a'}), "
          f"{100 * rec['opaque_fraction']:.1f}% of pixels opaque", flush=True)
    return out, rec


def ingest_image(source, library_root, name: Optional[str] = None, tags: Sequence[str] = (),
                 max_side: int = stills.DEFAULT_MAX_SIDE, beats: float = 4.0, bpm: float = 120.0,
                 ffmpeg: Optional[str] = None, program: str = PROGRAM,
                 extra_provenance: Optional[dict] = None, cutout=False, matting=None,
                 cutout_points=None, origin: Optional[str] = None, credit: Optional[str] = None, neon=None) -> IngestedClip:
    """Write one library clip from a still image: a single-frame Hap Alpha video with a normal sidecar.

    `neon` ("still" or "run"): the picture is drawn as neon first (loopkit.neon). "run" makes a loop of `beats` beats at 60 frames a
    second in which light runs along the tubes.

    The picture is decoded to straight RGBA, scaled down (never up) so its longer side is at most `max_side`, and
    padded with transparent pixels, centred, to a multiple of 4 on each side. The colour of transparent pixels is
    spread outward from the opaque ones (stills.dilate_transparent) so block compression leaves no fringe.
    Sidecar: frames 1, `beats` as given, fps chosen so the derived tempo is `bpm` (bpm / (60 * beats), 1/2 for the
    defaults), alpha "channel" (straight), loop_closure "exact", no seam, tags image + ingest + yours. Any failure
    from bad input is a ValueError and leaves the library as it was.
    """
    who = sidecar.origin_fields(origin, credit)
    neon = _neon.parse_mode(neon)
    max_side = stills.check_max_side(max_side)
    if neon == "run":
        max_side = min(max_side, _neon.RUN_SIDE)
    beats = _beats.finite(beats, "beats", positive=True)
    bpm = _beats.finite(bpm, "bpm", positive=True)
    loops = Fraction(bpm).limit_denominator(10 ** 4) / (60 * Fraction(beats).limit_denominator(10 ** 4))      # a second
    count = max(int(round(60 / loops)), 2) if neon == "run" else 1
    fps = _beats.fps_fraction(loops * count)
    finfo = _enc.find_ffmpeg([ffmpeg] if ffmpeg else None)
    if not finfo.path:
        raise RuntimeError("no working ffmpeg found")
    if not finfo.hap:
        raise RuntimeError("this ffmpeg has no HAP encoder, which still images need (Hap Alpha)")
    ff = finfo.path
    source = Path(source)
    try:
        info = im.probe(source, ff)
    except ValueError as e:
        raise ValueError(f"cannot read {source.name} as an image: {e}") from None
    if info.frames != 1:
        raise ValueError(f"{source.name} has {info.frames if info.frames is not None else 'an unknown number of'} "
                         f"frames, so it is not a still image: ingest it as a video")
    rgba = stills.decode_still(source, ff, max_side, info)
    rgba, cut_rec = apply_cutout(rgba, cutout, matting, cutout_points)   # before the slug is reserved: a failure leaves no folder
    moving = None
    if neon:
        moving = _neon.frames(rgba, count, max_side) if neon == "run" else None
        rgba = next(moving) if moving is not None else _neon.neonize(rgba, side=max_side)
    sh, sw = rgba.shape[:2]
    ow, oh = stills.oriented_source_size(info, sw, sh)
    canvas = stills.fit_canvas(sw, sh, max_side)._replace(src_w=ow, src_h=oh)
    canvas = canvas._replace(scaled_w=sw, scaled_h=sh)
    frame = stills.dilate_transparent(stills.pad_to_canvas(rgba, canvas))
    px = stills.opaque_pixels(rgba)
    palette = dominant_palette(px) if px.size else []
    src_hash = sidecar.fingerprint(source)[0]
    slug = library.unique_slug(library_root, name if name else source.stem)
    try:
        paths = library.clip_paths(library_root, slug, _enc.codec_ext("hap_alpha"))
        with LoopWriter(ff, paths.video, (canvas.width, canvas.height), fps, "hap_alpha", count) as wr:
            wr.write(frame)
            for more in moving or ():
                wr.write(stills.pad_to_canvas(more, canvas))
        im.write_thumbnail(stills.composite_on_backdrop(frame), ff, paths.thumbnail, width=320)
        sha, nbytes = sidecar.fingerprint(paths.video)
        detail = (f"still image, {'neon, ' + str(count) + ' frames' if moving is not None else 'single frame'}; source {canvas.src_w}x{canvas.src_h}; scaled "
                  f"{canvas.scaled_w}x{canvas.scaled_h} (max_side {max_side}); padded with transparent pixels to "
                  f"{canvas.width}x{canvas.height} (left {canvas.pad_left}, right {canvas.pad_right}, top "
                  f"{canvas.pad_top}, bottom {canvas.pad_bottom}); transparent colour dilated "
                  f"{stills.DILATE_PIXELS} px")
        cut_applied = bool(cut_rec and cut_rec.get("applied"))
        if cut_applied:
            detail += f"; background removed ({cut_rec['model']})"
        if neon:
            detail += "; drawn as neon" + (", light runs along the tubes" if moving is not None else "")
        prov = {"program": program, "source_hash": src_hash, "source_name": source.name, "closure_detail": detail,
                **who}
        if extra_provenance:
            prov["extra"] = extra_provenance
        if cut_rec is not None:
            prov["cutout"] = cut_rec
        data = sidecar.new_sidecar(
            video=paths.video_name, width=canvas.width, height=canvas.height, fps=fps, frames=count, beats=beats,
            codec="hap_alpha", loop_closure="exact", alpha="channel", alpha_premultiplied=False, seam=None,
            video_sha256=sha, video_bytes=nbytes,
            tags=sidecar.with_origin_tag(["image", "ingest"] + (["cutout"] if cut_applied else []) + (["neon"] if neon else []) + [t for t in tags],
                                         who.get("origin")), palette=palette,
            thumbnail=paths.thumbnail_name, provenance=prov)
        saved = sidecar.save(paths.sidecar, data)
    except BaseException:
        shutil.rmtree(Path(library_root) / library.CLIPS_DIR / slug, ignore_errors=True)
        raise
    none = {"metric": seam.METRIC, "score": None, "accel": None, "stall": False}
    return IngestedClip(slug, paths.dir, saved, none, none)


# ---------------------------------------------------------------- long clips (--full)

DEFAULT_MAX_SECONDS = 600.0      # a --full import longer than this is refused unless asked (--max-seconds)
THEN_MODES = {"hold": "once_hold", "next": "once_next"}
SEAMS = ("auto", "none")
PALETTE_FRAMES = 48              # low resolution frames kept (evenly spread) for the palette of a long clip


def _check_long_args(bpm, max_seconds, then, seam_fix):
    bpm = _beats.finite(bpm, "bpm", positive=True)
    max_seconds = _beats.finite(max_seconds, "max_seconds", positive=True)
    if then not in THEN_MODES:
        raise ValueError(f"then must be one of {', '.join(THEN_MODES)}, got {then!r}")
    if seam_fix not in SEAMS:
        raise ValueError(f"seam must be one of {', '.join(SEAMS)}, got {seam_fix!r}")
    return bpm, max_seconds


def ingest_full(source, library_root, name: Optional[str] = None, bpm: float = 120, codec: str = "auto",
                tags: Sequence[str] = (), ffmpeg: Optional[str] = None, max_seconds: float = DEFAULT_MAX_SECONDS,
                then: str = "hold", seam_fix: str = "auto", program: str = PROGRAM,
                extra_provenance: Optional[dict] = None, origin: Optional[str] = None,
                credit: Optional[str] = None) -> IngestedClip:
    """Keep a whole video as ONE long clip (FORMAT.md "Long clips"): no beat windows, silent, same codec and size
    rule as a loop import (Hap when possible, centre-cropped to the codec's multiple).

    Two streaming passes, so memory does not grow with the length: a low resolution pass runs the natural-loop
    check (loopkit.natural) and keeps PALETTE_FRAMES frames for the palette; the full resolution pass encodes.
    match: the whole clip loops as it is (a duplicated closing frame is dropped). close: with seam_fix "auto" the
    last `crossfade_frames` frames blend into the first ones and the clip starts just after them, so the seam is
    seamless and only the very end changes (seam_fix "none" plays it once instead). different: it plays once, then
    holds the last frame (`then` "hold") or goes on to the next clip ("next"). Longer than `max_seconds`: ValueError
    before anything is written. A failure leaves the library as it was."""
    from . import natural as _nat
    who = sidecar.origin_fields(origin, credit)
    bpm, max_seconds = _check_long_args(bpm, max_seconds, then, seam_fix)
    finfo = _enc.find_ffmpeg([ffmpeg] if ffmpeg else None)
    if not finfo.path:
        raise RuntimeError("no working ffmpeg found")
    ff = finfo.path
    source = Path(source)
    if stills.has_image_extension(source) and stills.still_info(source, ff) is not None:
        raise ValueError(f"{source.name} is a still image: --full keeps whole videos (import the image without --full)")
    info = im.probe(source, ff)
    rate = float(info.fps)
    limit = int(math.floor(max_seconds * rate + 1e-9))
    if info.frames is not None and info.frames > limit:
        raise ValueError(f"{source.name} lasts {info.frames / rate:.1f} s, longer than the {max_seconds:g} s limit "
                         f"for a long clip (use --max-seconds to allow more)")
    # pass 1: low resolution, streamed: natural-loop check, palette frames, the true frame count
    chk = _nat.NaturalLoop()
    every = max(1, (info.frames or PALETTE_FRAMES) // PALETTE_FRAMES)
    pal_frames = []
    for i, f in enumerate(im.iter_frames(source, ff, size=im.analysis_size(info.width, info.height), info=info)):
        if i >= limit:
            raise ValueError(f"{source.name} is longer than the {max_seconds:g} s limit for a long clip "
                             f"(use --max-seconds to allow more)")
        chk.add(f)
        if i % every == 0 and len(pal_frames) < PALETTE_FRAMES:
            pal_frames.append(f)
    if chk.n < 3:
        raise ValueError(f"{source.name} has {chk.n} frame(s); a long clip needs at least 3")
    n = chk.n
    nat = chk.result(rate)
    verdict = nat["verdict"]
    ov = nat["crossfade_frames"] if (verdict == "close" and seam_fix == "auto") else 0
    if verdict == "match":
        mode, closure_use, first, L = "loop", "exact", 0, n - (1 if nat["drop_last"] else 0)
    elif ov:
        mode, closure_use, first, L = "loop", "crossfade", ov, n - ov
    else:
        mode, closure_use, first, L = THEN_MODES[then], "none", 0, n
    codec = choose_codec(codec if codec != "hap_alpha" else "hap", finfo.hap, info.width, info.height)
    w2, h2 = fit_size(codec, info.width, info.height)
    x0, y0 = (info.width - w2) // 2, (info.height - h2) // 2
    cropped = (w2, h2) != (info.width, info.height)

    def src(start, count):
        got = 0
        for f in im.iter_frames(source, ff, start=start, count=count, info=info):
            got += 1
            yield f[y0:y0 + h2, x0:x0 + w2] if cropped else f
        if got != count:
            raise im.DecodeError(f"decoded {got} of {count} frames from the source")

    frames_out = il.stream_crossfade(src, n, first, L, ov) if ov else src(first, L)
    base = name if name else source.stem
    slug = library.unique_slug(library_root, base)
    paths = library.clip_paths(library_root, slug, _enc.codec_ext(codec))
    thumb = {}
    try:
        def tee():
            for i, f in enumerate(frames_out):
                wr.write(f)
                if i == L // 4:
                    thumb["frame"] = np.array(f)
                yield f

        with LoopWriter(ff, paths.video, (w2, h2), info.fps, codec, L) as wr:
            after = seam.seam_metrics(tee())
        im.write_thumbnail(thumb["frame"], ff, paths.thumbnail, width=320)
        palette = dominant_palette(np.stack(pal_frames))
        sha, nbytes = sidecar.fingerprint(paths.video)
        detail = (f"long clip, whole video ({n} source frames, {n / rate:.2f} s); natural loop {verdict} "
                  f"(score {nat['score']}, wrap {nat['wrap']})")
        if verdict == "match" and nat["drop_last"]:
            detail += "; repeated closing frame dropped"
        if ov:
            detail += f"; end crossfade {ov} frames (source frames 0..{ov - 1} blended into the end, cosine ramp, linear light)"
        detail += f"; play {mode}; seam after {_score_text(after)}; no audio"
        if cropped:
            detail += f"; cropped {info.width}x{info.height}->{w2}x{h2}"
        prov = {"program": program, "source_hash": sidecar.fingerprint(source)[0], "source_name": source.name,
                "closure_detail": detail[:500], **who}
        if extra_provenance:
            prov["extra"] = extra_provenance
        beats = round(L / rate * bpm / 60.0, 4) or 0.0001
        all_tags = sidecar.with_origin_tag(["ingest", "long"] + (["natural-loop"] if verdict == "match" else [])
                                           + [t for t in tags], who.get("origin"))
        data = sidecar.new_sidecar(
            video=paths.video_name, width=w2, height=h2, fps=info.fps, frames=L, beats=beats, codec=codec,
            loop_closure=closure_use, seam=after, video_sha256=sha, video_bytes=nbytes, tags=all_tags,
            palette=palette, thumbnail=paths.thumbnail_name, provenance=prov, kind="long",
            playback={"mode": mode, "protect": True, "natural_loop": _nat.sidecar_record(nat)})
        saved = sidecar.save(paths.sidecar, data)
    except BaseException:
        shutil.rmtree(paths.dir, ignore_errors=True)
        raise
    before = {"metric": seam.METRIC, "score": nat["score"], "accel": nat["accel"], "stall": nat["stall"]}
    return IngestedClip(slug, paths.dir, saved, before, after)


# ---------------------------------------------------------------- command line

def _parse_point(text):
    from .cutout import parse_point
    return parse_point(text)


def error_line(e: BaseException) -> str:
    """One line for the console: the message, whitespace collapsed, with the type only for unexpected kinds."""
    text = " ".join(str(e).split()) or type(e).__name__
    known = (ValueError, RuntimeError, OSError)
    return f"error: {text}" if isinstance(e, known) else f"error: {type(e).__name__}: {text}"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m loopkit.ingest",
                                 description="Turn a video file into seamless loop clips in a loop library.")
    ap.add_argument("source")
    ap.add_argument("--library", default="library")
    ap.add_argument("--name")
    ap.add_argument("--bpm", type=float, default=None,
                    help="tempo of the loops. Left out, it is estimated from the picture's own motion (the clip has no "
                         "audio); a weak reading keeps 120. A number you give always wins. When no beat length is a "
                         "whole number of frames (29.97 fps video) the nearest frame count is used if it is within 1 %% "
                         "of the exact length")
    ap.add_argument("--beats", type=parse_beats, default=(4, 8, 16), help="comma-separated beat lengths")
    ap.add_argument("--closure", choices=CLOSURES, default="auto")
    ap.add_argument("--overlap-beats", type=float, default=1.0)
    ap.add_argument("--codec", default="auto", choices=("auto",) + _enc.CODECS)
    ap.add_argument("--max-clips", type=int, default=3)
    ap.add_argument("--tag", action="append", default=[])
    ap.add_argument("--max-side", type=int, default=stills.DEFAULT_MAX_SIDE,
                    help="still images only: longest side in pixels (scaled down, never up)")
    ap.add_argument("--cutout", nargs="?", const="", default=None, metavar="force",
                    help="still images only: remove the background with the local AI model (--cutout=force also "
                         "over an image that already has transparency)")
    ap.add_argument("--cutout-at", action="append", default=[], metavar="X,Y",
                    help="with --cutout: where the subject is, as fractions of width and height from the top left "
                         "(repeat for several subjects); without it the model chooses")
    ap.add_argument("--neon", nargs="?", const="still", default=None, choices=_neon.MODES,
                    help="still images only: draw the picture as neon tubes on black (black strokes become lines, large black areas "
                         "outlines, the colour comes from beside them). --neon=run also lets light run along the tubes, as a loop of "
                         "the first --beats length")
    ap.add_argument("--vision-events", choices=_vision.BACKENDS, default="off", metavar="local|agy|both|off",
                    help="OPT-IN, off by default: a vision model labels each new clip's key moments (impact, reveal, "
                         "transition, peak...) and ties them to the clip's beat grid, stored in the sidecar's additive "
                         "`vision` field (tempo match can lock to the strongest one: --tempo-match auto+vision). local: the "
                         "local Ollama vision model, nothing leaves this computer. agy: Gemini through the Antigravity CLI, "
                         "which SENDS THE CLIP'S FRAMES TO AN EXTERNAL SERVICE and only runs when you name it. both: run local and agy "
                         "and record the two results side by side (includes agy). A failure never fails the import: it is "
                         "recorded in the sidecar")
    ap.add_argument("--keep-bpm", action="store_true",
                    help="with --vision-events: keep the BPM you entered. By default the clip's key points, when they fix a tempo "
                         "clearly, REPLACE it (the entered one is kept as bpm_entered; restore it with python -m loopkit.vision --restore-bpm)")
    ap.add_argument("--confirm-external", action="store_true",
                    help="say that the clip's frames may leave this computer (--vision-events agy or both). Needed when no person "
                         "is at the terminal, for example a script, the panel's importer or an AI agent")
    ap.add_argument("--origin", choices=sidecar.ORIGINS, default=None,
                    help="where the source is from: made (you made it), owned (you own it or have the rights) or "
                         "external (from somewhere else); left out it is unknown")
    ap.add_argument("--credit", default=None, metavar="TEXT",
                    help=f"credit or source, for example an artist name or a URL (at most {sidecar.MAX_CREDIT} characters)")
    ap.add_argument("--full", action="store_true",
                    help="keep the whole video as one long clip (no beat loops), silent; see FORMAT.md 'Long clips'")
    ap.add_argument("--max-seconds", type=float, default=DEFAULT_MAX_SECONDS,
                    help="with --full: refuse a video longer than this (default %(default)g s)")
    ap.add_argument("--then", choices=tuple(THEN_MODES), default="hold",
                    help="with --full, when the ends do not meet: after playing once, hold the last frame or go to "
                         "the next clip")
    ap.add_argument("--seam", choices=SEAMS, default="auto",
                    help="with --full, when the ends nearly meet: auto makes a short crossfade at the very end, none "
                         "plays it once instead")
    ap.add_argument("--whole", choices=WHOLE, default="auto",
                    help="loop import: auto keeps a source whose ends already meet as one whole-length loop instead "
                         "of cutting it into short loops; never always cuts")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    if a.full:
        try:
            c = ingest_full(a.source, a.library, name=a.name, bpm=DEFAULT_BPM if a.bpm is None else a.bpm, codec=a.codec, tags=a.tag,
                            max_seconds=a.max_seconds, then=a.then, seam_fix=a.seam, origin=a.origin, credit=a.credit)
        except Exception as e:
            print(error_line(e), file=sys.stderr)
            return 1
        d = c.sidecar
        nat = d["playback"]["natural_loop"] or {}
        print(f"{c.slug} long frames={d['frames']} duration={d['duration_s']:g}s fps={_fps_text(_beats.fps_fraction(d['fps']))} "
              f"play={d['playback']['mode']} natural_loop={nat.get('verdict')} seam_score={nat.get('score')} "
              f"wrap={nat.get('wrap')} closure={d['loop_closure']}")
        return 0
    try:
        _vision.check_consent(a.vision_events, a.confirm_external, interactive=sys.stdin.isatty())
    except _vision.ConsentError as e:
        print(error_line(e), file=sys.stderr)
        return 2
    try:
        clips = ingest(a.source, a.library, name=a.name, bpm=a.bpm, read_motion=True, beat_lengths=a.beats, closure=a.closure,
                       overlap_beats=a.overlap_beats, codec=a.codec, max_clips=a.max_clips, tags=a.tag,
                       max_side=a.max_side, cutout=parse_cutout(a.cutout) or bool(a.cutout_at),
                       cutout_points=[_parse_point(t) for t in a.cutout_at] or None, origin=a.origin,
                       credit=a.credit, vision_events=a.vision_events, keep_bpm=a.keep_bpm, whole=a.whole, neon=a.neon)
    except Exception as e:  # one line and exit 1 whatever went wrong; expected kinds print just the message
        print(error_line(e), file=sys.stderr)
        return 1
    if _vision.sends_frames_out(a.vision_events):
        print(_vision.AGY_NOTICE, file=sys.stderr)
    for c in clips:
        d = c.sidecar
        fps = _beats.fps_fraction(d["fps"])
        print(f"{c.slug} beats={d['beats']} frames={d['frames']} fps={_fps_text(fps)} closure={d['loop_closure']} "
              f"seam_before={_score_text(c.before)} seam_after={_score_text(c.after)}")
        if a.vision_events != "off" and d.get("vision"):
            print("  " + _vision.summary_line(c.slug, d["vision"]))
            if d["vision"].get("status") == "ok":
                print("  " + _vision.tempo_line(d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
