# Loop library format (psyloop, version 1)

The loop library is a folder of clips. Each clip is one video plus one JSON sidecar. Stage and Loop Studio read
the sidecar and never need to know which program made the clip. The code is in `loopkit/` and the rules below are
checked by `tests/loopkit/test_loopkit_format_doc.py`, which loads the example at the bottom.

## Folder layout

```
library/
  clips/<slug>/
    <slug>.mov            HAP family (hap, hap_q, hap_alpha), or <slug>.mp4 for the h264_intra fallback
    <slug>.loop.json      the sidecar
    <slug>.jpg            thumbnail (optional)
    <name>.json           control maps (optional, named in the sidecar)
    <slug>.depth.mov      depth map control video (optional, named in the sidecar as control_maps.depth)
```

- `<slug>` is lowercase letters, digits and single hyphens, at most 48 characters, and not a Windows device name
  (con, prn, aux, nul, com1-9, lpt1-9). The folder name, the video stem and the sidecar stem are all the slug.
- Every file name stored in a sidecar is a bare name relative to the sidecar's own folder. No slashes, no drive
  letters, no `..`. Characters are `[A-Za-z0-9._-]`, at most 128, not ending in a dot, no Windows reserved stem.
  The whole library folder can be moved or copied.
- A finished video appears only by a rename from `<stem>.<pid>.partial<ext>`. Partial files are ignored by scans.
- `loopkit.library.scan` reports folders with a bad name, case-insensitive duplicates, videos with no sidecar,
  and anything that resolves outside the library root. Missing thumbnail or control map files are warnings.

## Sidecar fields

Authoritative fields are the truth. Derived fields are written for readers and recomputed on every load. Unknown
top-level fields are kept as they are when a sidecar is loaded and saved again. A sidecar over 256 KB is refused.
Readers reject only a higher `version` than they know.

| Field | Type and units | Status | Notes |
|---|---|---|---|
| `format` | string, always `"psyloop"` | authoritative | |
| `version` | whole number, 1 | authoritative | |
| `id` | UUID string | authoritative | UUID4 made by `new_sidecar`, kept for the life of the clip |
| `video` | bare file name | authoritative | extension must match `codec` (.mov for hap*, .mp4 for h264_intra); stem equals the slug |
| `width` | pixels, 4 to 16384 | authoritative | HAP needs a multiple of 4, h264_intra needs an even number |
| `height` | pixels, 4 to 16384 | authoritative | same rule as width |
| `fps` | `{"num": n, "den": d}`, frames per second | authoritative | read from an int, a float such as 29.97 (becomes 30000/1001), or "n/d"; always written as the object |
| `frames` | whole number, 1 to 1000000 | authoritative | |
| `beats` | number of beats the loop lasts | authoritative | the frame count need not be a whole number of frames per beat |
| `bpm` | beats per minute | derived | `beats * 60 * fps / frames` |
| `duration_s` | seconds | derived | `frames / fps` |
| `downbeat_frame` | frame index, 0 to frames-1 | authoritative | the frame that sits on beat 1; default 0 |
| `loop_closure` | `exact`, `crossfade`, `pingpong` or `none` | authoritative | how the loop was made to close |
| `seam` | object or null | measured | `{"metric": "mad_lowres_v1", "score", "accel", "stall"}`, see below |
| `alpha` | `none`, `luma` or `channel` | authoritative | |
| `alpha_premultiplied` | true or false | authoritative | default false |
| `color` | `{"space": "bt709", "range": "full" or "limited", "transfer": "srgb"}` | authoritative | default range is full for HAP, limited for h264_intra |
| `codec` | `hap`, `hap_q`, `hap_alpha` or `h264_intra` | authoritative | |
| `video_sha256` | 64 hex characters or null | measured | from `sidecar.fingerprint(path)` |
| `video_bytes` | bytes or null | measured | from `sidecar.fingerprint(path)` |
| `tags` | up to 32 lowercase strings, each up to 24 characters | authoritative | deduplicated |
| `palette` | up to 8 strings like `#ff2a6d` | authoritative | |
| `cue_points` | list of `{"name", "beat"}` | authoritative | beat is from 0 up to (not including) `beats`; sorted by beat |
| `control_maps` | map of name to bare file name | authoritative | files live in the clip folder; a map must not name the clip's own video or sidecar; `depth` is defined below |
| `motion` | object, optional | measured | what was read from the picture (no audio): `source`, `method`, `bpm`, `raw_bpm`, `beats`, `confidence`, `phase_offset_beats`, `phase_strength`, `peak_frames`; see "Motion tempo" below. Older readers and files without it are unaffected |
| `beatmap` | object, optional | measured | the clip's key points laid on its tempo grid, for beat-warp playback (see "Beat map" below): `method`, `source`, `backend`, `bpm`, `beats`, `offset_beats`, `confirmed`, `points`, `median_abs_residual_ms`, `max_abs_residual_ms`, `grid_ok`, `tempo` |
| `bpm_entered` | number, optional | measured | the tempo entered at upload, kept when the key points replaced it, so it can be restored (`python -m loopkit.vision CLIP --restore-bpm`) |
| `beats_entered` | number, optional | measured | the beat count entered at upload (the pair of `bpm_entered`), kept the same way |
| `bpm_source` | text, optional | measured | where `bpm` came from: `entered` (the user's), `estimated` (read from the picture) or `key-points` (derived from the vision key points) |
| `vision` | object, optional | measured | what a vision model said about the picture (opt-in, see "Vision events" below): `status`, `method`, `backend`, `model`, `title`, `description`, `tags`, `events`, `bpm`, `beat_events`, `anchor`, `latency_s`, `note`, and for a `both` run `other`, `agreement`. Older readers and files without it are unaffected |
| `thumbnail` | bare file name or null | authoritative | |
| `provenance` | object | informational | `program`, `preset`, `seed`, `code_version`, `source_hash`, `source_name` (base name only, never a path), `closure_detail`, `created` (ISO time), `extra` (optional free-form object of plain JSON, for example a scene name and engine parameters), `cutout` (optional object: how the background was removed, see "Cut-outs"), `control_maps` (optional object: per map name, the model and settings that made it), `origin` (optional: `made`, `owned` or `external`, see "Where a clip came from"), `credit` (optional text up to 200 characters) |

### Motion tempo

`motion` is written by `python -m loopkit.ingest` (and `python -m loopkit.tempo FILE --write`) and is additive: a
file without it is complete, a reader that does not know it keeps it as it is, and `beats`, `bpm` and `frames` are
never derived from it. It records the tempo of the *picture's own motion*, read from the clip's frames (a clip has
no audio): the periodicity of frame-difference energy, whole picture and 3 x 3 regions, by autocorrelation.

| Key | Meaning |
|---|---|
| `source` | who chose the clip's tempo: `estimated` (this reading), `supplied` (the user's `--bpm`, the reading is only recorded), `default` (the reading was too weak to act on, 120 BPM was kept) or `measured` (read later from a clip that already had its tempo: `python -m loopkit.tempo FILE --write`; the clip's tempo is not changed) |
| `method` | the reader, `autocorr-v1` |
| `bpm` | the reading, folded by powers of two into 80 to 165 (a pulse every other beat reads as half time); null when nothing was read |
| `raw_bpm` | the reading before folding |
| `beats` | the loop's length in beats at `bpm` (whole for a loop) |
| `confidence` | 0 to 1; 0.4 and up is believed (ingest then uses `bpm`) |
| `phase_offset_beats` | 0 up to 1: where, inside a beat, the first motion peak falls after frame 0 |
| `phase_strength` | 0 to 1: how sharply the motion peaks on that beat grid |
| `peak_frames` | up to 64 frame numbers where the motion peaks, one per beat; a player starts the clip so one of them lands on a music beat |

A reading is a measurement of the picture, not a fact about it: smooth motion with no beat-like events gives a low
confidence, and the usual miss is half or double time.

### Vision events

`vision` is written only when asked for: `python -m loopkit.ingest SOURCE --vision-events local|agy|both` or, for clips already in
a library, `python -m loopkit.vision CLIP --backend local|agy|both --write`. It never changes `frames`; it changes `beats` (and so `bpm`) only when
the key points fix a tempo clearly (see "Beat map"), and keeps the entered one as `bpm_entered`. A vision model looks at timestamped contact sheets of the clip, labels it and names its key moments; cheap
frame-difference candidates (cuts, motion peaks, the steepest rise, the calmest point, the loop seam) are computed first so
the model ranks and labels instead of guessing times.

| Key | Meaning |
|---|---|
| `status` | `ok`, `failed` (the reason is in `note`; ingest never fails because of it) or `skipped` |
| `method`, `backend`, `model` | the reader (`vision-v1`), `local` (the Ollama vision model on this computer) or `agy` (Gemini through the Antigravity CLI: the frames were sent to an external service), and the model name |
| `title`, `description`, `tags` | a few words, one sentence and up to 8 lowercase words |
| `events` | up to 24 key moments, in time order: `t` (seconds), `frame`, `label`, `kind` (`impact`, `reveal`, `transition`, `peak`, `loop-seam`, `calm`), `strength` (0 to 1), `refined` (true when moved to a motion candidate within a quarter second) and `t_model` (the time the model gave before refining) |
| `bpm` | the tempo of the beat grid the events were put on (the clip's own, or the one given) |
| `beat_events` | each event again with `beat_pos` (beats from `downbeat_frame`), `snap` (the nearest whole beat), `offset_beats` (-0.5 to 0.5) and `offset_ms` (how far the event is from that beat) |
| `other`, `agreement` | only for a `both` run: `other` is the second backend's whole result (same fields, no further `other`) and `agreement` is `compared`, `within_0_25s`, `within_0_5s`, `median_dt_s`, `same_anchor`, how the two lists of events line up (they saw the same candidates, so not independent). The top-level result is agy's, or local's when agy failed |
| `anchor` | the strongest non-calm event of at least 0.4: its `frame`, `t`, `label`, `kind`, `strength`, `beat_pos`, `phase_beats` (0 up to 1, where inside a beat it falls, like `motion.phase_offset_beats`) and `confidence`; null when there is none. Stage's `--tempo-match auto+vision` locks the music's beat to it when the clip's motion has no confident peak |
| `latency_s`, `note` | seconds the analysis took, and anything worth knowing (a time budget reached, no events named) |

It is a model's reading of a picture, not a fact about it: a small local model mostly confirms the motion candidates it is
shown, so check the events (see docs/vision_events.md).

### The seam object

`mad_lowres_v1` turns each frame into luma and box-averages it by 8, then measures mean absolute differences.
`score` is the last-to-first difference over the median of the first 4 and last 4 neighbouring steps (about 1 is
a clean loop, large is a visible jump, null is a still clip). `accel` is the same idea for the second difference
(direction change at the seam). `stall` is true when the closing frame duplicates the opening one. Scores are
capped at 1e6.

## Still images

`python -m loopkit.ingest picture.png --library library --name buddha --tag image` writes one clip that is a single
Hap Alpha frame, so the player treats an image like any other clip. A single-frame clip is always legal: nothing in
the format needs more than one frame, and `frames` and `beats` stay authoritative while `bpm` and `duration_s` are
derived from them (a 1-frame clip of 4 beats at 0.5 fps is 120 BPM and lasts 2 s).

- `frames` is 1, `beats` is 4 unless asked otherwise, and `fps` is `bpm / (60 * beats)` (1/2 for the defaults) so the
  derived `bpm` is the tempo asked for. The playhead position of such a clip is meaningless: every position shows the
  same picture.
- `codec` is `hap_alpha`, `alpha` is `channel`, `alpha_premultiplied` is false (HAP stores straight alpha),
  `loop_closure` is `exact` and `seam` is null (there is nothing to measure). `tags` always hold `image` and `ingest`.
- Sizing: the picture is scaled down (never up) so its longer side is at most `--max-side` (default 2048, at most
  8192), keeping its aspect ratio, then padded with transparent pixels, centred, to the next multiple of 4 on each
  side. The original size, the scaled size and the padding are written in `provenance.closure_detail`. `width` and
  `height` are the padded size.
- The colour of fully transparent pixels is spread outward from the nearest visible pixels (8 pixels) before
  encoding, because block compression would otherwise pull the (usually black) colour of the transparent areas into
  the edges as a dark fringe. `palette` is taken from the mostly opaque pixels only. The thumbnail shows the picture
  over flat `#202020`.
- Sources: `.png .webp .jpg .jpeg .tif .tiff .bmp` (any letter case) with exactly one frame. EXIF orientation is
  applied. An animated WebP is not an image and goes down the video path; a file that cannot be read is a
  ValueError and leaves the library as it was.

### Neon

`--neon` draws a still image as neon tubes on black before the encode above (`loopkit/neon.py`): one frame, tag `neon`, and
`closure_detail` says so. The tubes are drawn from curves, so a small picture is drawn with a longer side of 1440 px (or `--max-side`,
when that is less). Alpha is the brightness of the light: over black the clip is exactly that light, over a picture it lies on it.
`--neon=run` writes a loop of the first `--beats` length at 60 frames a second, in which light runs along the tubes; its first frame
follows its last without a seam, so `loop_closure` is `exact`.

### Cut-outs

`python -m loopkit.ingest picture.jpg --library library --name buddha --cutout` removes the background with a
local AI model before the sizing, dilation and Hap Alpha encode above (see `loopkit/cutout.py` and
`loopkit/MODELS.md`). The alpha is soft (no threshold) and the colour of semi-transparent edge pixels is
re-estimated as foreground only, so no halo of the old background shows. The sidecar gets the tag `cutout` and
`provenance.cutout` = `{applied, forced, model, version, margin, feather_px, decontaminate, largest_only,
refine_edges, max_subjects, seconds, device, precision, peak_vram_mb, opaque_fraction, subjects}`. A picture that
already has real transparency (at least 0.1 percent of pixels below alpha 251) is left alone with
`provenance.cutout = {applied: false, note}` and no `cutout` tag, unless `--cutout=force`.

## Where a clip came from

`provenance.origin` records who may share a clip, so public packs can be built safely: `made` (the user made it),
`owned` (the user owns it or has the rights) or `external` (from somewhere else). It is optional: a clip without it
(every clip made before the field existed) has an unknown origin and is treated like `external` when sharing.
`provenance.credit` is an optional credit or source line (an artist name or a URL): control characters become
spaces, whitespace is collapsed and it is cut to 200 characters. An unknown origin value or an empty credit is
dropped on validation (never fatal). The clip also carries the origin as a tag (`made`, `owned` or `external`, one
of them at most). `python -m loopkit.ingest ... --origin owned --credit "my camera"` writes both (the Stage panel's
"Where is this from?" choice ends up here), a video cut-out keeps its source clip's origin and credit, and
`entheoloom library --set-origin SLUG owned [--credit TEXT]` changes them later (`sidecar.set_origin`).

## Videos with transparency

`python -m loopkit.ingest spark.gif --library library` keeps real transparency in a moving source: an animated GIF
with a see-through background, ProRes 4444 (`yuva444p10le`) or a VP8/VP9 WebM with an alpha plane. A source counts
when its pixel format can carry alpha and some of up to 32 evenly spread frames have at least 0.1 percent of pixels
below alpha 251 (an opaque GIF also decodes as `bgra`, so the frames are looked at). Such a clip is written as
`codec` `hap_alpha`, `alpha` `channel`, `alpha_premultiplied` false, with the tag `alpha`. The size is padded (not
cropped) with transparent pixels, centred, to a multiple of 4. The crossfade mixes alpha linearly and colour weighted
by alpha, so the colour hidden under transparent pixels never shows in a dissolve. The colour of fully transparent
pixels is dilated 8 px before encoding, the thumbnail shows the clip over `#202020`, the palette counts only mostly
opaque pixels, and the seam is measured on that composite. `--codec hap` or `h264_intra` drops the transparency.
Without a HAP encoder the clip is made the old way, opaque. `provenance.closure_detail` says "transparency kept".

## Control maps: depth

`python -m loopkit.depth <slug> --library library` (or `--all`) writes `<slug>.depth.mov` beside the clip and sets
`control_maps.depth` to that name (see `loopkit/depth.py`).

- Same frame count and frame rate as the clip, so frame i of the depth video belongs to frame i of the clip.
- Hap (DXT1, codec `hap`) holding grey: R = G = B = depth. 255 (white) is near, 0 (black) is far. Values are
  relative within the clip (one range for the whole clip, robust 1st to 99th percentile), not metres, and
  comparable between frames of the same clip but not between clips.
- Size: 480 pixels wide by default (never wider than the clip), height keeping the aspect, both rounded to a
  multiple of 4, so the map's aspect can differ from the clip's by under 1 percent. Sample it with the clip's own
  0..1 texture coordinates, not pixel coordinates.
- DXT1 keeps the colour end points at 5 bits (red, blue) and 6 bits (green) and interpolates inside each 4x4
  block, so read the green channel for the finest steps and treat values as accurate to about 1/64 near edges.
- On an image clip with transparency, the depth of fully transparent pixels means nothing.
- `provenance.control_maps.depth` records the model, its version, the map size, the smoothing used and timings.

## Long clips

`python -m loopkit.ingest video.mp4 --library library --full` (or `entheoloom import video.mp4 --full`) keeps a
whole video as one clip instead of cutting beat loops out of it. Two optional top-level fields describe it. They were
added after version 1 shipped, so `version` stays 1: an older reader keeps them as unknown fields, and a sidecar
without them (every clip made before) reads as `kind` `loop` with the default `playback` below.

| Field | Type and units | Status | Notes |
|---|---|---|---|
| `kind` | `loop` or `long` | authoritative, optional | absent means `loop` (a beat loop); `long` is a whole video that plays at its own frame rate, not stretched to a beat length; an unknown value is dropped |
| `playback` | object | authoritative, optional | `{"mode", "protect", "natural_loop"}`, see below; a bad part falls back to its default |

- `playback.mode`: `loop` (play the whole clip again and again), `once_hold` (play it once, then hold the last
  frame) or `once_next` (play it once, then go on to the next clip of its row). Default `loop` for a beat loop and
  `once_hold` for a long clip.
- `playback.protect`: true asks players to let the clip play to its end (or its out point) before an automatic
  driver replaces it; a person can always replace it by hand. Default true for a long clip, false otherwise.
- `playback.natural_loop`: null, or `{"verdict", "score", "accel", "stall", "wrap", "crossfade_frames"}` from
  `loopkit/natural.py`, measured from the last frame back to the first with the seam metric above (`wrap` is the
  plain mean luma difference, 0 to 255). `verdict` is `match` (the ends already meet: played end to end as a loop,
  no crossfade, nothing cut), `close` (a short crossfade of `crossfade_frames` frames was made at the very end only)
  or `different` (the ends differ: played once).
- `beats` of a long clip is its nominal length at the tempo given on import (`frames / fps * bpm / 60`); players run
  a long clip on time, not on beats. `loop_closure` is `exact` for a match, `crossfade` for a close one and `none`
  otherwise, and `seam` is measured on the clip as written. The tags hold `long`, and `natural-loop` for a match.
- The video never has an audio track. A source longer than `--max-seconds` (default 600) is refused.

## Example

```json
{
  "format": "psyloop",
  "version": 1,
  "id": "3f2b8c1e-5a4d-4e6f-9b7a-1c2d3e4f5a6b",
  "video": "kaleido-beads.mov",
  "width": 1280,
  "height": 720,
  "fps": {
    "num": 30,
    "den": 1
  },
  "frames": 120,
  "beats": 8,
  "bpm": 120.0,
  "duration_s": 4.0,
  "downbeat_frame": 0,
  "loop_closure": "exact",
  "seam": {
    "metric": "mad_lowres_v1",
    "score": 1.04,
    "accel": 0.97,
    "stall": false
  },
  "alpha": "none",
  "alpha_premultiplied": false,
  "color": {
    "space": "bt709",
    "range": "full",
    "transfer": "srgb"
  },
  "codec": "hap_q",
  "video_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
  "video_bytes": 18350080,
  "tags": [
    "kaleidoscope",
    "beadwork",
    "neon"
  ],
  "palette": [
    "#ff2a6d",
    "#05d9e8",
    "#d1f7ff"
  ],
  "cue_points": [
    {
      "name": "drop",
      "beat": 0
    },
    {
      "name": "half",
      "beat": 4
    }
  ],
  "control_maps": {
    "energy": "kaleido-beads.energy.json"
  },
  "motion": {
    "source": "estimated",
    "method": "autocorr-v1",
    "bpm": 120.0,
    "raw_bpm": 240.0,
    "beats": 8.0,
    "confidence": 0.82,
    "phase_strength": 0.7,
    "phase_offset_beats": 0.25,
    "peak_frames": [
      3,
      18,
      33,
      48,
      63,
      78,
      93,
      108
    ]
  },
  "vision": {
    "status": "ok",
    "backend": "local",
    "method": "vision-v1",
    "model": "hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M",
    "title": "Kaleidoscope of beads",
    "description": "Glass beads spin, then burst open on the second bar.",
    "note": "",
    "tags": [
      "beads",
      "kaleidoscope"
    ],
    "events": [
      {
        "t": 1.7,
        "frame": 51,
        "label": "beads burst open",
        "kind": "reveal",
        "strength": 0.9,
        "refined": true,
        "t_model": 1.6667
      },
      {
        "t": 3.2,
        "frame": 96,
        "label": "calm settles",
        "kind": "calm",
        "strength": 0.4,
        "refined": false,
        "t_model": 3.2
      }
    ],
    "beat_events": [
      {
        "t": 1.7,
        "frame": 51,
        "label": "beads burst open",
        "kind": "reveal",
        "strength": 0.9,
        "refined": true,
        "t_model": 1.6667,
        "beat_pos": 3.4,
        "offset_beats": 0.4,
        "offset_ms": 200.0,
        "snap": 3
      },
      {
        "t": 3.2,
        "frame": 96,
        "label": "calm settles",
        "kind": "calm",
        "strength": 0.4,
        "refined": false,
        "t_model": 3.2,
        "beat_pos": 6.4,
        "offset_beats": 0.4,
        "offset_ms": 200.0,
        "snap": 6
      }
    ],
    "bpm": 120.0,
    "latency_s": 41.5,
    "anchor": {
      "t": 1.7,
      "frame": 51,
      "label": "beads burst open",
      "kind": "reveal",
      "strength": 0.9,
      "beat_pos": 3.4,
      "phase_beats": 0.4,
      "confidence": 0.9
    }
  },
  "beatmap": {
    "method": "beatmap-v1",
    "source": "vision",
    "backend": "local",
    "bpm": 120.0,
    "beats": 8,
    "offset_beats": 0.0,
    "confirmed": false,
    "points": [
      {
        "frame": 51,
        "t": 2.125,
        "beat_pos": 4.25,
        "snap_beat": 4.0,
        "residual_ms": 125.0,
        "label": "beads burst open",
        "kind": "reveal",
        "strength": 0.9,
        "snap_half": 4.0,
        "snap_bar": 4.0,
        "residual_half_ms": 125.0,
        "residual_bar_ms": 125.0
      },
      {
        "frame": 84,
        "t": 3.5,
        "beat_pos": 7.0,
        "snap_beat": 7.0,
        "residual_ms": 0.0,
        "label": "petals snap shut",
        "kind": "impact",
        "strength": 0.8,
        "snap_half": 7.0,
        "snap_bar": 8.0,
        "residual_half_ms": 0.0,
        "residual_bar_ms": -500.0
      }
    ],
    "median_abs_residual_ms": 125.0,
    "max_abs_residual_ms": 125.0,
    "grid_ok": false,
    "tempo": {
      "beats": 8,
      "bpm": 120.0,
      "confidence": 0.0,
      "points": 2,
      "usable": false,
      "reason": "only 2 usable key points (at least 4 are needed to read a tempo)"
    }
  },
  "bpm_entered": 120.0,
  "beats_entered": 8,
  "bpm_source": "entered",
  "thumbnail": "kaleido-beads.jpg",
  "provenance": {
    "program": "loopstudio",
    "preset": "beads_07",
    "code_version": "abcd123",
    "source_hash": null,
    "source_name": null,
    "closure_detail": "periodic time",
    "seed": 42,
    "created": "2026-12-06T12:00:00+00:00"
  }
}
```


### Beat map

When a vision analysis finds at least 4 usable key points (not calm, not the loop seam, strength 0.4 or more), `python -m
loopkit.vision` / `loopkit.ingest --vision-events` read the clip's tempo from them (`loopkit/beatmap.py`): the loop is a whole
number of beats long, so its tempo is `beats * 60 / duration` for some whole `beats`, and each candidate count is scored by how
tightly the key points sit on its grid (with the best phase offset), chance-corrected so a finer grid cannot win by fitting
anything. A candidate with confidence of at least 0.7 REPLACES the entered tempo (`beats`, so `bpm`); the entered one is kept as
`bpm_entered` / `beats_entered` and `bpm_source` becomes `key-points`. With fewer points or a lower confidence the entered
tempo stays and `beatmap.tempo.reason` says why; `--keep-bpm` always keeps it. `beatmap.points` are the key points on the
grid whose lines fall at `offset_beats + k`: `beat_pos` (the point's time in beats), `snap_beat` (its grid line),
`residual_ms` (the distance to it), the nearest half-beat and bar lines (`snap_half`, `snap_bar`, `residual_half_ms`,
`residual_bar_ms`). Stage's `--tempo-match auto+beatwarp` plays the clip so each point lands exactly on its line.
