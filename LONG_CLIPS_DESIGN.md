# Long clips: design notes

Goal: let the library hold and play whole videos (minutes, not beats), above all on the steady base layer, and stop
automatic drivers from cutting a clip before its end, with special care for uploads whose first and last scenes
already match (a natural loop).

## What the code does today (studied before changing anything)

### Import (loopkit)
- `loopkit/ingest.py` probes the source, decodes a 160 px wide analysis copy (kept under `ANALYSIS_BUDGET`,
  256 MiB) and asks `ingest_loops.plan_loops` for the best whole-beat windows (default 4, 8, 16 beats, at most 3
  clips). Each window is closed by exact match, crossfade or ping-pong and encoded through `LoopWriter`, which pipes
  raw frames into ffmpeg (so the output never has audio).
- Nothing keeps a whole video. A source whose ends already match is still cut into short windows.
- Sidecar `psyloop` v1 (`FORMAT.md`). Readers keep unknown top-level keys, so new optional fields are safe for old
  readers. `beats` is required and positive; `bpm` and `duration_s` are derived.

### Decode and cache (stage/decode)
- `LoopLoader` decodes Hap packets into raw DXT frames on worker threads, from frame 0 to the end, with
  backpressure (64 MB pending per job, 192 MB across jobs).
- `ClipCache` keeps every clip **whole** in VRAM as one compressed texture array, one layer per frame, uploaded a
  few frames per render frame. A clip bigger than the budget (`--vram`, default 1200 MB; Lean venue11 224 MB) fails
  with "needs more than the whole budget". There is no streaming path. A 10 minute 1080p Hap clip is about 18 GB
  of DXT, so long clips cannot use this path at all.
- The compositor clamps the drawn frame to `frames_ready - 1` and samples the array layer equal to the frame index.

### Playback position (stage/transport.py)
- A slot has `sync`: `tempo`, `half`, `double` (playhead in clock beats, the clip's `beats` loop on the bar) or
  `free` (playhead in seconds at the clip's own fps). Long clips must be `free`: their position runs on time.
- Play modes: `loop`, `bounce`, `random`, `once_clear`, `once_hold`. In and out points (`loop_in`, `loop_out`) set
  the window. Launches are quantized by `launch_unit` (now, beat, bar, 4 bars, phrase), resolved clip, column,
  then global, so a free-running clip can still start on the beat.
- Launches are scheduled entries in `Transport._pending`; a later launch on a layer replaces an earlier one.

### Who replaces clips automatically
- **Full show** (`stage/showpilot.py`): composes scenes with `cue_column` / `cue_only` / `cue_cell` + `go` on the
  bar, and places library clips into empty cells (`slot_from_library`). It already has `keep`: layers it must leave
  alone (used for a 3D model in flight). The engine fills `keep` once a beat.
- **Co-pilot** (`stage/copilot.py`): only cues ideas (the human presses GO). It uses its own never-switched-on
  `ShowPilot` (`brain.candidates`), so the same `keep` rule applies.
- **Flight pilot** (`stage/flightpilot.py`): only writes camera values on playing 3D models; it never launches or
  replaces a clip.
- **Clip autopilot** (`Transport._autopilot`): schedules the next cell of a row after N loops or bars.
- **Assistant / MCP agents** (`source` in `AGENT_SOURCES`): send ordinary commands (`launch_cell`, `go`,
  `stop_layer`, `slot_set` ...).
- **Demo pilot**: not on main at the time of writing, so nothing to change.

### Lean Mode (stage/lean)
- `CapabilityGate.classify_clip` marks a clip `baked_only` when its whole-clip VRAM estimate is over
  `max_clip_vram_mb` (45 % of the profile's VRAM budget; about 100 MB for venue11) or its size is over the live
  resolution limit.

### "Stable layer"
- There is no base / background / bed layer concept, no layer-0 convention and no hold or pin flag on layers. The
  only related rule is the Full show's `keep` set. So this work adds a per-layer `stable` setting and feeds it into
  the existing `keep` rule.

## Design

### 1. `--full` import
`entheoloom import FILE --full [--max-seconds 600] [--then hold|next] [--seam auto|none]`

- Keeps the whole video: no beat windows. Refused (one clear line) when longer than `--max-seconds` (default 600).
- Same codec choice and size rule as loop import (Hap when available and the size divides by 4, centre crop to the
  codec's multiple). Audio is never written (frames are piped as raw video).
- Two streaming passes: a small analysis pass (natural-loop check and palette, a fixed number of low resolution
  frames kept) and the full resolution encode. Memory does not grow with the length of the video.
- Sidecar additions (add-only, version stays 1): `kind: "long"` and a `playback` object:
  `{mode: loop|once_hold|once_next, protect: true, natural_loop: {verdict, score, accel, stall, wrap, crossfade_frames}}`.
  `sync` is free (the clip plays at its own frame rate); `beats` is the nominal length at the given tempo.
- Tags `long` (and `natural-loop` when it is one) so the browser can find them without a new filter.

### 2. Natural-loop detection (`loopkit/natural.py`)
Streams frames once and measures the seam from the last frame back to the first with the existing seam metric
(`mad_lowres_v1`: score, accel, stall) plus the plain wrap difference in luma levels.

- **match**: score up to `EXACT_SCORE_MAX` (1.5) without a stall, or the wrap is under 1.5 luma levels. Plays end to
  end as one loop: no crossfade, nothing cut. A duplicated closing frame (stall) is dropped so the loop does not
  hold for a frame.
- **close**: score up to 6, or wrap under 6 levels. A short crossfade (at most half a second) is made at the very
  end only: the last frames blend into the first ones and the clip then starts just after them, so the wrap is
  seamless and the rest of the video is untouched.
- **different**: default play mode once, then hold the last frame (`--then next` advances to the next cell).

Loop import uses the same check on its analysis copy: a source whose ends already match is offered as **one
whole-length loop** (its beat count rounded to a whole number at the given tempo, so it stays on the bar) instead
of being chopped into short windows. `--whole never` keeps the old behaviour.

### 3. Playback and streaming
- Model: a clip description may carry `kind: "long"`. Library long clips arrive in a slot with `sync: free`, the
  sidecar play mode and protection on.
- New play mode `once_next`: plays once, then launches the next filled cell of the row at the clip's end.
- Streaming (`stage/decode/stream.py`): a clip whose whole-clip VRAM need is over the stream threshold (or any long
  clip) gets a **ring** texture array of a bounded number of frames instead of one layer per frame. The loader
  decodes forward from a start frame (and wraps for a loop); the cache uploads only frames inside the read-ahead
  window and the compositor asks the handle which ring layer holds the frame it wants. A seek (restart, jump,
  scrub) restarts the decode at the new frame. Memory held: the ring (VRAM) plus the loader's per-job pending cap
  (RAM); never the whole clip.

### 4. Play-to-end protection and the stable layer
- Slot option `protect`: `null` (auto: on for long clips), `true` or `false`. Layer option `stable` (default off).
- The transport knows whether a launch comes from an automatic driver (`auto`). An automatic launch, stop or GO on a
  layer whose playing clip is protected (or on a stable layer that is playing anything) waits for the end of the
  clip's current pass (its out point, or its last frame), re-predicted every frame so a tempo change cannot make it
  early. A hand launch is never held, and it replaces a waiting automatic one.
- The engine marks the Full show's, the clip autopilot's and AI senders' commands as automatic. An automatic
  `slot_set` / `slot_clear` / `slot_move` that would remove the slot a protected clip is playing from waits in the
  engine until that clip ends.
- The Full show and the co-pilot leave protected and stable layers out of their scenes (`ShowPilot.protect`, the
  same rule as `keep`), so they compose around a long clip instead of cutting it. The Full show places library
  long clips on the stable layer when there is one.

### 5. Lean Mode
A long clip is judged on its streaming window, not its whole length: live when the ring for at least
`MIN_STREAM_SECONDS` of read-ahead fits the single-clip limit and the size is within the live resolution limit;
otherwise `baked_only` with a one-line reason. Lean defaults are unchanged.

### 6. Panel
The Clip panel shows a long clip's length and time left, its play mode (the new "Play once, then next") and a
"Play to end" switch; the layer panel gets a "Stable layer" switch.

## Limits and things not done
- Streaming is wired into the compositor's main clip draw and 3D model skins. Depth maps, the mapping test sheet and
  the bake runner still expect a whole clip: a long clip with a depth map, or baked into a Lean pack, is not supported.
- Disk size: Hap at 1080p is about 1 MB a frame, so 10 minutes at 30 fps is about 18 GB. Lean venue11 marks long
  clips over its live resolution limit (1280 px) baked-only; re-encode them smaller.
- `--full` writes opaque clips (no transparency path) and needs the source to fit `--max-seconds`.
- A waiting automatic change fires on the frame the clip's pass ends and then uses the layer's transition, so with a
  fade a looping clip shows its first frames again under the fade.
- Automatic structural edits (removing a layer or column, switching deck) are not held for a protected clip; only
  launches, stops, GOs and slot edits of the playing cell are.
- Seeking a Hap file relies on its packet time stamps (ffmpeg-written Hap .mov files have them).
- The demo pilot is an automatic driver (source `demopilot`: over HTTP it sends `X-Stage-Client: demo-pilot`,
  offline it submits directly), so its launches on a protected clip wait for that clip's end. It is not an AI agent
  to the flash limiter, which stays opt-in. It also reads `/api/live`: a layer whose
  protected clip plays once and has not ended is left out of its menus (a required clip it must force there is sent
  anyway and logged `held`, counted when it starts), a natural loop's layer stays on the menu (the engine holds the
  launch for the loop's seam), and its hero focus never dims a protected layer.
