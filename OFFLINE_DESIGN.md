# Offline render for recorded demos (never live)

Goal: a recorded demo that is perfectly smooth on any machine, because nothing in it depends on how fast the
machine is. This is for recordings only. A live show never uses it, cannot select it, and behaves exactly as before.

## What was studied

### Where time comes from today

| Part | How it gets time | Injectable? |
|---|---|---|
| `stage.engine.Engine` | `now=time.monotonic` constructor argument, used for every engine timestamp; `frame(dt)` takes the step | yes (`now=`) |
| Beat clock `stage.clock.Clock` | `now()` only; `update(dt)` ignores `dt`, the beat is anchored to `now()` | yes (Engine builds `Clock(now=now)`) |
| Sound analyser `stage.audio.Analyzer` | `now()`; no capture opened unless the app starts one | yes (Engine builds `Analyzer(now=now)`) |
| Transport (playheads, launches on the beat, transitions) | `tick(dt, clock_state, signals)`: the frame step and the beat | follows the two above |
| Effects, generators, trails, transitions in `stage.render.compositor` | the `dt` handed to `render(plan, target, dt)`; per-pass seconds are summed from it | yes (`dt`) |
| Output flash limiter (`compositor._limit`, `render.flashlimit`) | the same `dt`; its measurements come back through an async PBO ring (`render.readback`) | `dt` yes; readback latency is in GPU time |
| Clip decode (`decode.cache.ClipCache`) | no playhead of its own: the caller picks the frame index; the compositor clamps it to `frames_ready - 1` while a clip still loads; its clock is only for retry back-off | n/a |
| 3D model camera glide (`render.models.Models._clock`) | `time.monotonic` by default (constructor argument `clock=`); the compositor builds it without one | yes, attribute `_clock` |
| App loop `stage.app._loop` | `time.perf_counter()` per frame, `dt = min(raw, 0.25)`, then `engine.frame(dt)` and `pipeline.render(..., dt)` | not meant to be: it is the live loop |
| Recorder `stage.recorder` | wall clock: it keeps real time and repeats its last picture when a frame is late. This is where repeated frames in a real-time demo come from | not used offline |
| Demo pilot `stage.demo_pilot.Pilot` | `clock=` and `sleep=` constructor arguments; talks to Stage through `post` / `live` functions | yes |

Other wall-clock reads (path lookup back-off in the engine, depth path retry and preview refresh in the compositor,
the camera and Spout sources) change no picture in a clip-only demo.

### What already exists

`stage.bake.runner.StageCompositorRenderer` already renders offline: a standalone moderngl context (no window), a
`ClipCache` + `LoopLoader`, Stage's own `Compositor` with no preview and the flash limiter off unless `--flash-limit` asks for it (opt-in, never forced), a fixed `dt = 1/fps`,
`fbo.read()` per frame, and frames piped to ffmpeg. It renders a fixed recipe (precomputed plans), not an engine.
Loop Studio `make` renders looks offline the same way. The offline demo reuses that renderer set-up and replaces the
recipe with a live `Engine` driven by a fixed-step clock.

## Verdict: a fixed-step clock is not invasive

Every time-based part of the picture already takes its time from an injected `now` or from `dt`. A fixed-step
clock can be injected without changing any live code. The only gap is the 3D model camera glide, whose clock the
compositor does not pass through; the offline renderer sets `Models._clock` on its own compositor instance (no
live code change).

## Design

New module `stage/offline.py`. New entry: `entheoloom demo-pilot --offline` (the flag is read in
`demo_pilot.main` before anything else and hands over to `offline.main`; without it the real-time path is unchanged).

- `FixedStepClock(fps)`: `now()` is `t0 + frame / fps` (computed from the frame count, so it never drifts); `step()`
  moves one frame. It is the engine's `now`, the beat clock's, the analyser's, the 3D models' and the pilot's.
- `OfflineRender(engine, renderer, sink, clock)`: one frame is `engine.frame(1/fps)`, render that plan with the same
  `dt`, hand the picture to the sink, then `clock.step()`. `advance(seconds)` renders exactly the frames that cover
  that much frame time (it keeps an exact frame target, so many short advances add up with no rounding drift).
- The pilot gets `sleep=OfflineRender.advance`, `clock=FixedStepClock`, `post=engine.submit` (as `/api/cmd` does) and
  `live=engine.live`. Its model calls happen inside `tick()`, between frames: no frame is rendered and the clock does
  not move while it waits, so model latency cannot become a stutter.
- `GLRenderer`: the bake runner's set-up (standalone context, `ClipCache`, `Compositor`, no preview). Before
  each frame every clip the plan draws is loaded completely (`frames_ready == frames`), waited for in wall time and
  never in frame time, so the frame index the transport chose for that time is the one drawn. A clip that fails or
  never loads stops the render with an error instead of drawing a clamped frame. Before every frame the
  flash limiter is set from the engine's rule (`engine.flash_limit_in_force()`): it is opt-in, as in a live show, and
  `--flash-limit` turns it on for the render. `fbo.read()` is synchronous, so the limiter's async measurements are complete one frame later on every
  machine: its lag is fixed in frames.
- `FfmpegSink`: raw RGB frames on ffmpeg's stdin, `-an` (no audio input at all), libx264, yuv420p, faststart. Every
  rendered frame is written once; nothing is repeated or dropped to keep wall time.
- The engine's state folder is a fresh temporary one (as the real-time demo does), so no live setting, show or
  autosave is touched.

### Safety rules (each one has a test)

1. Separate entry only: `--offline` on `demo-pilot`. `stage.app` (`entheoloom play`) has no offline or fixed-step
   option, never imports `stage.offline`, and still builds its Engine with the default `now=time.monotonic`.
2. Refuses to start (exit 2, nothing started) when a live Stage is running in the state folder (`--state`, default
   the project's), and when given any live output option (`--headless`, `--monitor`, `--fullscreen`, `--host`,
   `--port`, `--windowed`, `--hidden`).
3. Opens no window, no panel and no server: there is no network listener at all.
4. Flash limiter opt-in (`--flash-limit`), as in a live show; when it is on it steps in frame time.
5. No sound capture is ever opened. Without `--audio` the file has no audio stream; with `--audio FILE` the only
   sound is that file (see below).

## Soundtrack: audio-driven music videos (`--audio FILE`)

`stage/offline_audio.py`. The soundtrack is decoded at 48 kHz and handed to Stage's own `stage.audio.Analyzer` (the
class the live sound input feeds) in the live input's 512-sample blocks, each when frame time passes the moment its
last sample would have been captured. The Analyzer's clock reads that moment while it takes the block and frame time
while the engine reads it, so each frame's features are exactly what a live show would have seen (tested against
`LoopbackSource` fed the same samples). Options:

| option | what it does |
|---|---|
| `--audio FILE` | the soundtrack: analysed in frame time, muxed into the MP4 (AAC, video copied) with sample 0 on frame 0 |
| `--bpm N` | the tempo (default: the Analyzer's most confident estimate over the file; above about 160 BPM it may read half) |
| `--downbeat S` | seconds of the first downbeat, beat 0 (default: the beat phase that fits the file's onsets best) |
| `--loop-audio-beats N` | loop the file's first N beats to `--seconds`; 5 ms equal-power crossfades at the seams, where the old copy's own continuation fades out under the new copy's head |
| `--cut-bars N` | a cut every N bars from the downbeat (default 4, a phrase); launches are sent a beat early with unit `bar` |
| `--hero CLIP`, `--hero-every N` | the hero opens the take, relaunches on the downbeat, returns every N bars (a whole number of cuts; default 8) and takes the last cut |
| `--reactive mv\|off` | the music-video preset (default with `--audio`): kick to a zoom pulse (about 9 %) and brightness (+12 %), the hat to a small zoom tick and an RGB split, the mid band to a hue shift, the low band to trails; existing effects and drivers only |

The flash limiter is the same opt-in `--flash-limit` as above; nothing in the music-video path turns it on.
The beat clock is reset one bar before the downbeat and again exactly on it, each reset placed at its exact time
inside the frame, so the engine's beat is 0.0 on the downbeat. The other cuts are the demo pilot's picks (the local
model, constrained to the menu); a "do nothing" still cuts, to the next required clip. Clips share one layer with a
cut transition. Play-to-end protection for long clips is not on main yet, so the hero restarts at each return.

Afterwards `stage.avsync` measures the file itself (also `python -m stage.avsync VIDEO --bpm N --downbeat S`):
reactivity is the correlation between per-frame onset strength and per-frame visual change at lag 0, against 1000
shuffles (it passes above the shuffles' 99th percentile and at least 0.15); sync is the median offset, in frames,
between beat-grid onsets and the nearest start of a cut or pulse (it passes within one frame with at least half
matched). The numbers and every frame's analysis go to `OUT.av.json`; the exact WAV that was analysed is kept as
`OUT.soundtrack.wav`.

## Risks and limits

- Offline renders as fast as the machine can (often slower than real time); a 20 s demo can take longer than 20 s.
- Live camera / Spout sources are real-time inputs and are not opened. Sound-reactive drivers react only to a
  soundtrack given with `--audio`; without one they read silence.
- MIDI clock / Ableton Link are not attached offline (the temporary state has them off, and only the app starts Link): the beat is internal.
- Genuinely static content (a still clip, a paused layer) still shows as repeated frames in the check; that is the
  content, not a stutter.
- A 24 fps clip shown at 30 fps repeats some source pictures by nature; the output frames still differ when
  anything else moves. The repeat check is on the output.

## Measured (one real run, same 20 s plan and seed, 3 clips, 1280x720 at 30 fps)

| | repeated frames | longest freeze | wall time |
|---|---|---|---|
| real time (`demo-pilot`, Stage at about 60 fps) | 0.4 % | 2 frames | 32 s |
| offline (`demo-pilot --offline`) | 0.0 % | 0 frames | 36 s (33 s rendering) |

The pilot made the same picks in both runs. On this fast machine real time is already close to smooth; the offline
result does not depend on the machine, so a slow laptop gets the same 0.0 %. The offline file starts with more
black (107 frames against 70): the first launch waits for the bar, and in the offline run no frames are spent before
the take starts.
