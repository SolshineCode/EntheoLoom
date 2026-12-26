# Stage: design and module contracts

Stage is the live performance program: pick loops from the library, layer them, attach effects, make any
control follow the sound, cue columns ahead and fire them on the beat, send the result to the projectors.
Screen layout: tabs along the top; the first, Stage, is laid out like a clip launcher (grid, AI lane, bar, then monitors, Layer panel, Clip
panel and browser). See "Tabs, the AI lane and who changed what", and `docs/PANEL_MAP.md` for every place.

Stage is a new program. It imports `loopkit` (the loop library contract) and nothing from the existing engine.
Pieces copied from the engine carry a header line naming the source file and date.

## Rule that shapes everything: every control is a parameter, and every parameter can be driven

A layer's opacity, a clip's speed or playhead, a transform, an effect amount, a colour shift: each is a `Param`
with a base value and a list of `Driver`s (audio band, kick / snare / hat onset, beat-synced LFO, step
sequencer, envelope over the clip position, random, macro dial). Nothing in the renderer reads a raw slider; it
reads the evaluated value. That is how "any video can be audio reactive": the reaction is attached to a control,
and controls exist per clip, per layer, per effect and for the whole composition.

Beyond Resolume: several drivers per control, a response curve and attack / release per driver, onset-fired
actions on the playhead (jump, restart, reverse), and (later) per-pixel control maps (depth, motion, matte)
so a driver can act on part of a picture.

## Modules

| Module | What | GL | Owner |
|---|---|---|---|
| `stage/params.py` | `Param` definitions, validation, value evaluation | no | lead |
| `stage/drivers.py` | driver specs, per-driver runtime (followers, LFO, steps, triggers) | no | lead |
| `stage/model.py` | composition, decks, layers, columns, clip slots, effects, undo | no | lead |
| `stage/cue.py` | cueing: armed column, quantised launch, countdown, crossfader | no | lead |
| `stage/audio.py` | sound analysis: bands, followers, onsets | no | agent |
| `stage/clock.py` | beat clock: tap, resync, nudge, MIDI clock, Link | no | agent |
| `stage/library.py` | SQLite index over loopkit sidecars, search, tags | no | agent |
| `stage/decode/` | loop playback backends (chosen after the playback benchmark) | yes | later |
| `stage/render/` | compositor, blend modes, effects, transitions, outputs | yes | lead |
| `stage/server.py`, `stage/panel/` | control surface in the browser | no | lead |
| `stage/app.py` | the main loop | yes | lead |
| `stage/obs.py` | the session log: who did what, what they could see | no | agent |

Tests: `tests/stage/test_stage_<module>.py` (unique file names; add the repo root to `sys.path` as the loopkit
tests do; no `__init__.py` in the tests folder).

## Contracts between modules

All signal values are floats in 0..1 unless stated. All beat positions are floats in beats; a bar is 4 beats;
a phrase is 16 beats (configurable later).

### `stage.audio`

```python
an = Analyzer(sample_rate=48000, block=1024)       # pure numpy; no device access in this class
an.feed(samples)                                    # mono or (n, channels) float32 in -1..1, any length
f = an.features()                                   # dict[str, float], safe to call every frame
```

`features()` is read-only and may be called by any number of readers at any rate; it never waits on analysis
(results are published as an atomic snapshot) and never consumes anything. Keys (always present): `level`,
`low`, `mid`, `high` (smoothed band energies after automatic gain), `band0`..`band7` (eight log-spaced bands,
40 Hz to 16 kHz; a band above Nyquist reads 0), `flux`, `silence`, `stale`, onset counters `kick_n`, `snare_n`,
`hat_n`, `onset_n`, and onset pulses `kick`, `snare`, `hat`, `onset`. The counters are floats holding whole
numbers that never decrease; a consumer compares each with the value it saw last time to detect onsets.
`onset_count(name)` returns the same numbers as ints. The pulses are for meters only: 1.0 at the onset,
falling to 0 over about 120 ms of wall time. Everything else is a float in 0..1. After 150 ms without samples
`stale` is 1.0 and bands, level, flux and pulses decay toward 0; after 2 s without samples, or 2 s of input
below the noise floor, `silence` is 1.0 and all band values are 0. One `feed` analyses at most about 100 ms of
the newest audio; older backlog is dropped and counted in `an.dropped`. `an.spectrum()` returns 64 log-spaced
values in 0..1 for the UI meter. Device capture is `LoopbackSource` in the same file: it feeds the analyzer
from its own thread and restarts a failed capture with a backoff, including when the default output device
changes.

Tempo assist (added 2026-12-06): `tempo` (BPM, 0.0 while there is no estimate; the one key not in 0..1),
`tempo_confidence` (0..1) and `beat_phase_est` (0..1, 0 on the estimated beat) come from the autocorrelation of
the onset classifier's output over the last 8 s, updated about once a second. They are a suggestion to show next
to the tapped tempo, never a driver of `stage.clock`. `Analyzer(tempo=False)` turns it off.

Onset detector (reworked 2026-12-06): every 5.3 ms a 1024-point FFT gives log-compressed spectral flux, band
contrast and adaptively normalised flux in 14 bands; a small trained classifier decides kick / snare / hat from
the joint shape of the last four frames, and each class fires on a threshold crossing with hysteresis and
`min_gap`. Constructor knobs: `kick_threshold`, `snare_threshold`, `hat_threshold`, `min_gap`. It is measured
against annotated recordings (MDB Drums full mixes, IDMT-SMT-Drums loops under synthesised backings) with
`python -m stage.tools.drumeval eval`, and retrained with `drumeval train --write`; datasets and licences are in
`datasets/README.md`; club music is measured on a synthetic house / techno / trance proxy
(`stage/tools/edm_proxy.py`: long 909 / 808 kicks, claps on kicks, rolling sidechained bass, supersaw pads, a
loud limiter, drum-free breakdowns and snare-roll builds). Once the tempo estimate is confident and kicks are
coming, `beat_prior` lowers the kick threshold near expected beats when the low end shows an onset; it never
creates a kick and switches off in a breakdown. Known limits: see the measured table in the drumeval docstring
(hats in dense mixes are the weakest class; jazz brushes and rides are mostly missed or called hats; abrupt pad
chord changes in a breakdown can fire a kick).

Voice: `features()` also carries `voice` (0..1), `voice_on` (0 or 1), `voice_start` (a meter pulse) and
`voice_start_n` (a counter, like `kick_n`). They come from an optional `stage.voice.VoiceDetector` attached as
`Analyzer(voice=...)` / `analyzer.voice`; `feed` hands it each mono block with one queue append and the model
runs on the detector's own thread. With no detector, or without its packages, the four keys are 0. See
"Senses: voice, lyrics and the room" below.

### `stage.clock`

```python
ck = Clock(bpm=120.0, now=time.monotonic)
state = ck.update(dt)        # ClockState(bpm, beat, beat_phase, bar_phase, phrase_phase, source, epoch,
                             #            beats_per_bar, phrase_beats); state.signals() -> the numeric keys
                             # the beat follows the monotonic clock, not dt, so a stalled frame loses nothing
ck.tap(); ck.resync(); ck.nudge(+0.02); ck.set_bpm(128.0); ck.half(); ck.double()
ck.next_boundary(unit)       # unit in clock.UNITS (beat, quarter, half, bar, 2bars, 4bars, 8bars, phrase) -> next boundary
ck.pause(); ck.resume()      # tempo_pause / tempo_resume: the internal beat holds, then carries on (no epoch change)
ck.beats_until(unit)         # float beats from now to that boundary (for the GO countdown)
```

TAP sets tempo (average of the last taps, reset after 2 s), RESYNC sets the phase so "now" is beat 1 of a
phrase without changing tempo, NUDGE shifts the phase temporarily while held and never changes tempo.
External sources (MIDI clock, Ableton Link) are optional and override the internal clock when present, in this order: MIDI clock,
Link, internal. What the gestures do in a Link session: "Ableton Link" below.

### `stage.library`

```python
lib = Library(library_root, db_path=None)      # db_path None -> <library_root>/.stage/index.sqlite
lib.rescan()                                    # uses loopkit.library.scan; returns counts and problems
lib.search(text="", tags=(), any_tags=(), beats=None, source=None, limit=200, offset=0) -> list[ClipRecord]
lib.get(clip_id) -> ClipRecord | None           # clip_id = the sidecar's `id` (UUID), stable across renames
lib.set_user(clip_id, stars=None, add_tags=(), remove_tags=(), color=None)   # user data lives in the DB only
```

`ClipRecord`: id, slug, video path, thumbnail path, width, height, fps (num, den), frames, beats, bpm,
duration_s, loop_closure, alpha, codec, tags (sidecar tags + user tags), palette, source (the provenance
program: "loopkit.ingest", "loopkit.from_recording", ...), stars, color, missing (True when the video file is
gone), mtime. The sidecars are the source of truth; the DB is a cache plus user data and can be rebuilt.

### `stage.params` / `stage.drivers` (lead)

```python
value = evaluate(param, base, driver_values)    # clamped to the param's range
rt = DriverRuntime(spec)                         # spec = validated dict
x = rt.step(dt, signals)                         # 0..1 (or -1..1 for bipolar drivers)
```

`signals`: the audio features above, plus `beat`, `beat_phase`, `bar_phase`, `phrase_phase`, `bpm`,
`clip_pos` (0..1 position inside the clip the param belongs to), `macro0`..`macro7`, and the room signals
`room.motion`, `room.crowd`, `room.x`, `room.y`, `room.sway`, `room.hands` (all 0..1, all 0 with no camera) and
`room_on` (1 while a camera feeds the room sensing).

Sources: `AUDIO_SOURCES` = the sound bands (`SOUND_SOURCES`) + `voice` + the six room sources (`ROOM_SOURCES`), for the
`audio` and `breath` kinds. `TRIGGER_SOURCES` has `voice_start` (fires on the `voice_start_n` counter).

## Selections: making part of a picture react

Resolume has no idea which pixels of a flat video are "the sky" or "the neon lines". Its users isolate the
pixels first (a luma or chroma key on a duplicate layer, a mask image, a depth slice, or separately rendered
alpha layers) and then bind sound to controls on that isolated piece only. (Source: notes supplied by the user
on 2026-12-06 describing five Resolume techniques; the built-in AI segmentation and depth effects it attributes
to Resolume 7.28 / 7.29 have not been checked against Resolume's own documentation.)

Stage makes that a first-class part of every effect instead of a layer-stacking trick:

- Every effect has an optional **selection**: a 0..1 mask computed per pixel in the same shader pass, and the
  effect's result is mixed in by that mask. No duplicate layer is needed.
- Selection kinds: `all` (default), `luma` (a brightness band with soft edges), `hue` (a colour band, with a
  saturation floor), `radial` (a ring or disc around a centre), `band` (a horizontal / vertical / angled
  stripe), `matte` (a control map from the clip's sidecar or any other clip / layer used as a mask), and `depth`
  (a slice of the clip's precomputed depth map; built 2026-12-06, see "Renderer additions").
- A selection's own numbers (the brightness threshold, the hue centre, the ring radius, the depth plane) are
  ordinary params, so they can be driven too: a depth plane that sweeps on the bar, a ring that opens on the
  kick.
- A layer also has a selection, used as its transparency (this is the luma key / chroma key case).
- Pre-split multi-layer clips need nothing special: they are several clips launched together in one column.

So "only the bright lines pulse on the kick" is: effect = glow, selection = luma above 0.6, driver on the glow
amount = trigger on kick.

## Recording a performance

Stage records what it shows together with the sound it is reacting to: the composed output (before or after
projector mapping) and the same audio stream the analyser hears, in one video file with the two in sync.
(Requested 2026-12-06.) The existing engine's `recorder.py` already does exactly this for the engine (async GPU
readback, constant frame rate, NVENC with CPU fallback, laptop-audio loopback or microphone, A/V sync tested
over ten minutes, crash recovery, a replay buffer); Stage gets a copy of it with its tests rather than a new
recorder. One audio capture feeds both the analyser and the recorder, so what is heard in the file is what the
picture reacted to.

As built (`stage/recorder.py`, a copy of the root `recorder.py` dated 2026-12-06; tests in
`tests/stage/test_stage_recorder.py`):

- What is recorded: the compositor's final pass (after the master fader and the output flash limiter), drawn once
  more into the recorder's own RGBA8 target at the recording size (`res native`: the output's size, rounded down to
  even numbers; `res 1080p`: 1920 x 1080, letterboxed and scaled on the GPU) and read back through the fenced ring
  (`stage.render.readback`). The compositor exposes the pass as `Compositor.final_output = (draw(fbo, size), (w, h))`,
  valid until the next `render` or `render_preview`, so the app captures right after the screen render and before
  the preview. A copy the GPU has not finished stays in the ring; a full ring skips the frame (counted in `dropped`).
- Sound: `LoopbackSource.taps` (in `stage.audio`) is a list of `fn(block, t)` called on the capture thread with every
  captured block and its `time.perf_counter()` arrival time; the recorder subscribes there (`audio input`), so there is
  one capture for both. With `--no-audio` the track is silence; the recorder never opens a device of its own.
- Start: the starter thread writes one black frame and waits (at most 5 s) for the MP4 header, which ffmpeg writes
  once the encoder is open, so the encoder's start-up (about a second for NVENC) drops nothing; the black frame is
  slot 0. An encoder that fails to open falls back to the next working one (NVENC, libx264, Media Foundation).
- Files: `<state_dir>/recordings/stage_YYYYmmdd_HHMMSS.mp4`; parts of an interrupted take are finished at the next
  start; on exit a detached `python -m stage.recorder --finalize <parts>` finishes the MP4.
- Finishing a take (review 2026-12-10): the video is copied, the whole audio track is encoded to AAC at stop
  (`-aac_coder fast`; that encode is nearly all of the finish time, roughly 80 s for an hour), and `rec.saving` is true
  until the file is written. The mux writes `<name>.<pid>.muxing.mp4` (one temp file per process), the result is
  checked (`check_output`: not empty; with ffprobe beside ffmpeg also readable and within 1 s or 2 % of the take's
  length) and only then renamed and the parts deleted. One process per take: `finalizing.lock` is created exclusively
  and kept fresh by a heartbeat, and a temp file for the take that was written to in the last 30 s counts as held too
  (an ffmpeg that outlived its Stage). Recovery looks once more, 36 s later, at a take that was held.
- Exit: a stop-time mux that is running gets 1.5 s (`MUX_WAIT`) to end; if it does not, it is killed, a detached
  process muxes the parts again from the start, and the console names the file and says that a separate process is
  writing it. Recovery and replay muxes are killed at exit (parts kept, finished at the next start). Finished takes
  leave `Recorder.finishing` on the next frame and give up their last raw frame.
- Command `{"cmd": "rec", "op": "toggle" | "start" | "stop" | "set" | "save_replay" | "open_folder", ...}`; `set` takes
  any of `fps` 30 | 60, `res` native | 1080p, `quality` draft | standard | high, `audio` off | input, `source` output,
  `replay` bool, `replay_s` 5..120 (settings persist in `recordings/.settings.json`). Toggles closer than 0.5 s are
  one bounce. The engine hands the command to `engine.recorder_command` (set by the app); with no recorder, or a
  malformed command, it is a rejected command in `errors`. Ctrl+R in the output window sends `toggle`.
- Live packet key `rec`: `{active, starting, saving, elapsed, mb, file, dropped, encoder, cpu_encode, settings,
  notice: {msg, level: info | warn | error, t} | null, replay: {on, ready, secs}}` (no recorder: `active` false and
  `settings` null).
- `GET /api/recordings` -> `{"recordings": [{name, bytes, mb, secs, mtime}]}`, the last 20 files, newest first (`secs`
  null for a file the index does not know).

Loops are the opposite case: they are recorded with no sound and no sound reactions (the engine's Record loop
feeds its sound input as zeros during a take), because reactions are added live in Stage.

## Not in the first version

Multiple physical outputs, edge blending, MIDI learn with LED feedback, timeline / cue list, Spout input,
control maps. They are in the plan (Phase 7).

(2026-12-06: projection mapping, the output list and edge blending are built: see "Projection mapping: the Mapping tab".
A second and third output window (two or three projectors) are built too: see "Several output windows".)

## Engine, server and panel (contract)

### `stage.engine` (pure Python, no GL)

(Also: the selection is kept by layer uid and slot uid and translated to indexes for each packet, so it follows its
layer and clip through moves and removals; `selected.layer` and `selected.cell` are `null` when the target is gone.
An unreadable or newer-version `autosave.json` is moved aside as `autosave.json.bak-<time>` with a line in the errors
list; a failed autosave is retried at the next interval and on close; a show is listed only once its file is
written; a `show_load` that is overtaken by a later `show_load` or `show_new` is dropped; `meters` also covers
`comp/*` controls with drivers.)

One object owns the composition, the transport, the clock and the analyser. Only the render thread touches
them; every other thread talks to the engine through a queue.

```python
eng = Engine(library_root, state_dir, analyzer=None, clock=None, now=time.monotonic)
cid = eng.submit(cmd)        # any thread. Queues one command dict, returns an id (int). Never raises.
plan = eng.frame(dt)         # render thread, once per frame: apply up to 64 queued commands, update the clock,
                             # read the sound features, tick the transport. Returns the transport's plan.
eng.structure()              # any thread: (revision, json_text) of the composition + meta, the last published pair
eng.clip_paths               # dict, clip id -> video path, filled off the render thread (the compositor reads only this)
eng.request_path(clip_id)    # any thread: ask the worker to look a clip's path up (retried at most every 2 s)
eng.live()                   # any thread: the small per-frame packet below (a dict, safe to json.dumps)
eng.close()
```

Commands (`{"cmd": name, ...}`):

- every `stage.model.Composition.apply` command, unchanged (`set`, `driver_add`, `slot_set`, `layer_set`,
  `fx_add`, ... see model.py), plus `undo`, `redo`;
- transport: `cue_column {deck, column}`, `cue_cell {deck, layer, column}`, `cue_only {deck, layer, column}` (this cell is
  the whole next scene: every other layer, except effect and ignore-column layers, is cued to stop), `uncue {layer}` (take one
  layer out of the cue, clip or stop), `go {unit, transition?}`,
  `cancel`, `launch_cell {deck, layer, column, unit, transition?, op?}`, `stop_layer {layer, unit}`
  (`unit` in `stage.clock.LAUNCH_UNITS`: `now | beat | quarter | half | bar | 2bars | 4bars | 8bars | phrase`; see "Clip and
  layer launch options"), `autopilot {on}`, `showpilot {on, ...}` (see "Full show (show pilot)");
- clock: `tap`, `resync`, `nudge {rate}`, `bpm {value}` (20..500), `half`, `double`, `tempo_pause`, `tempo_resume`;
- `slot_from_library {deck, layer, column, clip_id}`: `submit` (the HTTP thread) looks the clip up in the library,
  rewrites the command into a `slot_set` with the clip dict and remembers the video path in `clip_paths`; a clip that
  is not found stays a `slot_from_library` and is rejected on the render thread. The render thread never reads SQLite.
  With `only_empty: true` (also on `slot_from_source`, `slot_from_generator`, `slot_from_model`) a cell that holds
  another clip by now is left alone and the command is refused; the panel sends it where it picked a cell it saw empty;
- show files: `show_save {name}`, `show_load {name}`, `show_new` (files in `<state_dir>/shows/<slug>.json`, at most
  4 MB, atomic writes; the composition also autosaves to `<state_dir>/autosave.json` at most every 5 s after a
  change and is restored at start). `show_load` is read, parsed and validated on the worker thread, which also fills
  `clip_paths` for every slot; the render thread only swaps the finished composition in;
- `tap` may carry `t`, the client's `performance.now()` in milliseconds. The engine keeps, per tap run (a gap over
  2 s on the client clock starts a new one), the smallest `arrival - t/1000` as the clock offset and places each tap
  at `t/1000 + offset`; without `t`, or with a `t` that is not a finite number, the tap is placed at its arrival.
  The clock keeps a tap inside the frame it arrived in, so the correction is at most about one frame.

A rejected command never raises on the render thread: its error goes into the live packet.

Two counters. The **structure revision** moves on every structural change (everything except a plain `set`: slots,
layers, effects, drivers, undo, show load, ...). A plain `set` (fader, macro, master) does not move it; it only
changes the **values** in the live packet. The structure text is rebuilt on the render thread at most once every
100 ms (a dirty flag checked at the end of `frame`, never twice in a frame, the first change after a quiet spell goes
out at once), so `structure()` can trail a structural edit by up to 100 ms and its base values are only as fresh as
its last build: for a base value the panel reads `values`, not the structure.

Live packet (`eng.live()`), kept small because the panel polls it many times a second:

```
{"revision": int,                       # of the published structure; the panel refetches it when it changes
 "clock": {bpm, beat, beat_phase, bar_phase, phrase_phase, source},
 "audio": {level, low, mid, high, bands: [8], kick, snare, hat, stale, silence},
 "transport": Transport.state(),        # playing, pending (with beats_left), cued, live_column
 "meters": {path: [driver outputs]},    # only for controls that have drivers, on the selected layer and clip
 "values": {path: base_value},          # see below
 "selected": {"layer": int, "cell": [deck, layer, column] | null},   # set with cmd `select {...}`
 "errors": [{"id": int, "cmd": str, "error": str}],                  # the last 8 rejected commands
 "show": {"name": str | null, "dirty": bool},
 "fps": float}
```

`values` holds the base value (what a fader shows, not the driven output) of `comp/master`, `comp/crossfade`,
`comp/macro0` to `comp/macro7`, `layer/<i>/opacity` for every layer, and every control of the selected layer and the
selected clip, with the same path scheme as `meters`: `layer/<i>/<control>`, `layer/<i>/sel/<control>`,
`layer/<i>/fx/<j>/<control>`, `layer/<i>/fx/<j>/sel/<control>` and `clip/<d>/<l>/<c>/...` likewise. Numbers are
rounded to 6 places. The dict is rebuilt only when a value, the selection or the structure changed since the last
packet, otherwise the previous dict is reused (so it is the same object between packets). The whole packet stays
under 16 KB, also with a selected layer that has 4 effects.

### `stage.server` (standard library HTTP, no GL)

Binds to 127.0.0.1 by default (any other address prints a two-line warning: the panel is reachable by anyone on the
network who has the link, and the link travels unencrypted). Auth, in this order:

1. `Host` must be an address this server answers on (`127.0.0.1`, `localhost`, plus this machine's own addresses
   when bound to `0.0.0.0`; the port, when given, must be ours), else 403 (DNS rebinding);
2. a request that carries an `Origin` header is refused with 403 unless it is `http://<such a host>:<our port>`
   (so `Origin: null` and every other site are refused, with or without a token);
3. the token, compared in constant time. The `X-Token` header is required for every `/api/*` route and for every
   POST; the cookie and `?k=` are accepted only for `GET /`, `/static/*`, `/thumb/*` and `/monitor/*`. The cookie
   holds a different random value from the API token (it can never open `/api/*`), and `GET /?k=<token>` answers
   `302 Location: /` with the cookie set, so the token leaves the address bar.

Every answer carries `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY` and a Content-Security-Policy that
allows only the server's own scripts, styles, images, `blob:` and `data:` images, and no framing. `HEAD` is answered
like `GET`. A `Host` may be an IPv6 literal in brackets; when bound to all interfaces the machine's addresses are
read again on a `Host` miss (at most every 10 s).

The timeout (10 s) is a deadline for the WHOLE request (request line, headers, body, answer), not for each read, so
a client that trickles bytes is cut off; an idle socket is dropped the same way. At most 32 connections are open at
once, a quarter of them reserved for connections from 127.0.0.1; the rest get an immediate 503. A request refused
for its token is answered after discarding only what the client has already sent. A port that is already in use
is an error at start (on Windows the server does not share it); the program then falls back to a free port and says
which. JSON bodies are capped at 256 KB; a POST carries at most 64 commands.

| Route | What |
|---|---|
| `GET /` | the panel (`stage/panel/index.html`), with the token already in the page |
| `GET /static/<file>` | files from `stage/panel/` (no path traversal; a fixed list of extensions) |
| `GET /api/meta` | effect, selection and blend registries (`effects.meta()`), driver kinds with `default_spec`, the driver source lists, transition kinds, launch units, limits |
| `GET /api/structure?rev=N` | `{"unchanged": true}` when N is current, else `{"revision", "comp"}`. A full answer also tells the engine a client is catching up: if plain `set` commands changed values since the text was built, the structure is rebuilt (rate limited) under a new revision, so a newly opened panel is never left with stale fader positions |
| `GET /api/live` | the live packet (including `values`) |
| `POST /api/cmd` | a JSON array of commands -> `{"ok": true, "ids": [...]}` (queued, not yet applied) |
| `GET /api/library?text=&tags=a,b&beats=8&source=&order=&limit=&offset=` | `{"clips": [ClipRecord.as_dict()], "total": int}` |
| `GET /api/tags` | `{tag: count}` |
| `POST /api/library/import?name=&tags=&beats=&bpm=&closure=` | upload a video, see "Importing videos" below |
| `GET /api/library/imports` | the import jobs, newest first, the last 20 |
| `POST /api/library/imports/cancel` | `{"job": id}` |
| `POST /api/library/rescan` | start a rescan on a worker thread; its result appears in `GET /api/library/status` |
| `POST /api/library/user` | `{clip_id, stars?, add_tags?, remove_tags?, color?}` |
| `GET /api/library/starter[?manifest=1]` | the starter-pack download's state; with `manifest=1`, the pack's summary for the confirm sheet (see "Starter loops" below) |
| `POST /api/library/starter/start` | start downloading the starter pack (409 while one runs) |
| `POST /api/library/starter/cancel` | stop that download between two pieces of a file; whole clips stay |
| `GET /api/welcome`, `POST /api/welcome/done` | `{"pending"}`: whether the panel opens its first steps by itself (see "First steps") / they were finished or skipped |
| `GET /thumb/<clip_id>` | the clip's thumbnail JPEG (404 when it has none) |
| `GET /monitor/<output|preview>.jpg` | the latest monitor frame when a renderer is attached, else 404 |
| `GET /api/recordings` | `{"recordings": [{name, bytes, mb, secs, mtime}]}`: the last 20 recordings, newest first (see "Recording a performance") |
| `GET /api/isf` | `{"folder": "isf", "shaders": [{name, label, kind, credit, controls, state, reason?, ms?}], "issues": [{name, file, reason}]}`: the ISF shaders of the library (see "ISF shaders"); `state` is ready, checking, failed or unchecked |
| `GET /api/models` | `{"models": [{id, name, size}]}`: the 3D model clips, `.glb` files in `<library>/models` (see "3D model clips") |
| `GET /api/loopsets` | `{"sets": [stage.loopsets, each with missing], "scenes": [{id, title, beats, tags}]}`: sets of loops, and the scenes that can be harvested |
| `GET /api/sources[?cameras=1]` | `{"sources": [{id, name, kind, size: [w, h], ok, reason?}]}`: live video inputs (see "Live sources") |

### `stage/panel/` (browser, no build step)

Plain HTML, CSS and JavaScript modules served as static files. Layout: the tabs of the next section. The panel
polls `/api/live` about 15 times a second, takes fader positions from `values`, refetches `/api/structure` when the revision changes, and sends
commands in small batches (a fader drag sends at most 30 commands a second, the latest value winning, all
with one gesture id `g` so the drag is one undo step).

### Tabs, the AI lane and who changed what (`tabs.js`, `tabs.css`, `ai_view.js`, `ai_state.js`, `sound_page.js`)

- **One page, seven layouts.** The regions (`#monitors`, `#grid`, `#midbar`, `#layerpanel`, `#clippanel`, `#browser`, ...) are built once. `tabs.js` puts the
  tab's name on the body (`data-tab`), and `tabs.css` says per tab which regions show and where (named grid areas). A region is never built twice,
  so there is one BLACKOUT button, one master, one set of MIDI targets. A new tab is a line in `TABS` and a block in `tabs.css`.
- `setTab(name)` is the only way to change it. The address (`#mapping`) wins over the last tab of this browser (`localStorage` `stage.tab`); a tab
  the person chose is a new history entry. `setView` (the keys G and M) and the tabs follow each other. `onTab(name, fn)` tells a page when it opens and closes:
  Setup and the MIDI screen are built when their tab opens and taken away when it is left, as their sheets were.
- **`#topbar`** (`.vital`: tempo, TAP, pause, master, FREEZE, BLACKOUT; `#who`) is the same on every tab, at the same pixels. `#footbar` holds the hint bar, undo, files, recording.
- **Nothing covers the emergency bar** (`safe_top.js`). `#topbar`, and `.phone-panic` on the phone, lie above every overlay (z-index 110), and an overlay that is a child of
  the body starts at `--safe-top`. A new full-window layer must do the same: stay under 110 and begin at `--safe-top` (`test_stage_panel_reach.py`).
- **Keys.** The keys of the show work on every tab. Editing keys do nothing on AI, Sound & MIDI and Setup: what they change is out of sight.
- **Who plays** (`ai_state.js`, pure): `whoPlays(live)` -> `you | proposes | playlist | ai | paused`. **TAKE OVER** sends `{"cmd": "showpilot", "on": true, "pause": true}`: the Full
  show pauses as if a control had been touched, with nothing moved (a scene already scheduled still lands); `resume: true` hands back; `pause` never starts it. It also switches the clip autopilot
  off (HAND BACK in the same browser switches it on again) and stops a repeating Assistant.
- **Who changed what** (`stage/changes.py`): the live packet's `changes` is the last six, oldest first: `{n, by, name, cmd, ok, ago}`; `by` is `you | ai | playlist | other`, from
  the same source words as the session log, never a guess. `cmd` holds addresses, switches and numbers, no free text. A drag is one entry. The panel keeps the last 60 it has seen.
- **`#ai-control-slot`** in the lane and **`#ai-control-card`** on the AI tab are empty: the place for the AI CONTROL fader (`docs/AGENTS.md`). `whoPlays` is where its level would come in.
- Colours: orange is live, blue is preview / next, violet (`--ai`) is an AI.

### Checks before a show (`stage/checks.py`, `setup_checks.js`)

`{"cmd": "checks", "do": "run", "what": "picture" | "flicker" | "speed" | "sound" | "all", "file"?}`, `{"cmd": "checks", "do": "record" | "stop"}`: persons only, never while something performs.
Flicker (`stage/filecheck.py`, measured by `stage/bake/flashes.py`) looks at every library clip of the show; speed (`stage/speedcheck.py`) starts a second Stage without a window on a copy
of the map and measures four parts of 20 s; sound looks for holes in the newest recording, `record` makes one of a minute first. Live packet: `checks: {running, doing, items: [{name, title,
state, words, ago, more?}]}`. From the command line: `entheoloom check picture | flicker FILE | speed | sound FILE | all`. No network, no model, no account.

### Picture check (`stage/picturecheck.py`, `stage/rig/picture.py`, `picture_check.js`)

`{"cmd": "check_picture", "do": "run" | "aim" | "rescan" | "stop" | "fix" | "undo" | "ask" | "allow" | "auto" | "anyway" | "later", "camera"?, "on"?, "during_show"?, "agree"?}`: three
still, dim pictures and the webcam say whether the projection is visible and still fits the room, as seven lights. The parts of the picture vote: a moved projector takes all of them
along, a cloth only its own. The answer carries its doubt for each part of the picture, and nothing is put back by itself where that is more than 5 px. `rescan` (about 70 s, stripes,
`agree: true`) settles what three stills cannot. Only a person starts the webcam, or allows an AI to `run` it; nobody but a person fixes. Ordinary arithmetic on this computer: no
network, no model, no account. Pictures stay in memory. Live packet: `picture`.

### The focus chart (`stage/focuschart.py`, `focus_chart.js`)

`{"cmd": "focus_chart", "on": bool, "output"?: 0.., "kind"?: "bright" | "dim" | "inverted" | "grid"}`: a still picture to turn a projector's lens by, on one output
or (without `output`) on all. Letters from 120 to 24 px, rings, a border, and groups of lines 1, 2 and 3 real pixels thick; `grid` has square cells and
circles to see keystone. It is made for the window's framebuffer size and drawn with `texelFetch`, one chart pixel on one projector pixel, after the mapping, the
key list and the pairing code, and after the recorder and the monitors have their picture. Only BLACKOUT is above it. Pillow draws it on a thread of its own with the
bundled Montserrat; the render thread uploads it once per size and kind. Never saved, off at every start, not an edit (no undo), does not pause the
Full show, and never on an AI's allowlist. Live packet: `focus_chart: {on, outputs, kind, kinds, error}`. The panel has one row (Setup, Mapping > Calibration aids,
the phone's Status section) and a note on every tab while it is on.

### Importing videos (`stage/importer.py`, the two library import routes)

`POST /api/library/import?name=<optional>&tags=<comma list>&beats=<comma list, default 4,8,16>&bpm=<default 120>&closure=<auto|crossfade|pingpong|exact, default auto>`
with the raw file bytes as the body (`Content-Type: application/octet-stream`) and the header
`X-Filename: <original name, percent-encoded UTF-8>`. `X-Token` is required. The 256 KB JSON cap does not apply: the
route has its own 2 GB cap and needs a `Content-Length` (411 without, 413 over the cap, 400 for an empty body, all
before a body byte is read). The body is streamed in 1 MB chunks to `<state_dir>/imports/<random>.<ext>`; the
upload is dropped after 30 s without progress (not a total deadline). Answers: `200 {"ok": true, "job": <int>}`,
`400` (bad file name: a path separator or control character, bad parameter), `415` (extension not one of .mp4 .mov
.m4v .mkv .webm .avi), `429` (8 jobs already waiting), `507` (free space under three times the file plus 1 GB).
Beats may only be 1, 2, 4, 8, 16, 32 (else 400); bpm is clamped to 20..400; the name defaults to the file's stem,
cleaned (letters, digits, space, - and _, 48 characters); tags are cleaned and every import gets `imported`.

`GET /api/library/imports` -> `{"jobs": [{"id", "filename", "name", "state", "clips", "lines", "error", "seconds"}]}`;
`state` is `uploading | queued | running | done | failed | cancelled`, `clips` the slugs written, `lines` the tool's
output lines (`<slug> beats=... frames=...`), `error` text or null.
`POST /api/library/imports/cancel` with `{"job": id}` -> `{"ok": true, "state": ...}` (404 unknown id): a queued job is
dropped, a running one is killed.

Jobs run one at a time, each as `python -m loopkit.ingest <temp file> --library <root> --name=<name> --tag=<tag>... --beats
<list> --bpm <n> --closure <c>` with no console window and a 30 minute limit; the temporary file is deleted when the job
ends either way (and leftovers are deleted at start-up). When a job succeeds the server rescans the library and then
calls the app's callback, which refreshes the engine's clip paths and the clip cache's failed list.

### Starter loops (`stage/starter_job.py`, the panel's "Get starter loops")

The library browser offers "Get starter loops" in its empty state and, smaller, in the Filters popover. It runs
`entheoloom.starter.install` (the same as `entheoloom starter`) on one worker thread in the server.
`GET /api/library/starter?manifest=1` reads only the manifest and answers `{"clips", "mb", "licence", "licence_url",
"missing", "missing_mb", "need_mb", "free_mb"}` (what is not in the library yet, and the disk space for it),
or `502 {"error", "offline"}` (`offline` true when the pack could not be reached at all, false when it answered with
something that is not a starter pack); the panel shows these in a confirm sheet before anything is downloaded.
`POST /api/library/starter/start` -> `{"ok": true}` starts the one job (`409` while it runs).
`GET /api/library/starter` -> `{"state": "idle|running|done|failed|cancelled", "done", "total", "current", "installed",
"skipped", "failed": [[slug, why]], "licence", "licence_url", "mb", "error", "offline",
"reason": null | "offline" | "disk" | "cancelled", "got_mb", "ready"}`: `mb` is what this run has to fetch and `got_mb` what
has arrived, `ready` how many new loops the library lists already (it is scanned after the first four, so a show can
start before the rest is there). A run is refused when the disk has too little room, and ends when three clips in a
row cannot be reached or the disk fills up. `current` is the slug being
downloaded. Clips already in the library are skipped. When clips were installed the server rescans the library (as
after an import, callback included) and reports `done` only once that scan has finished, so the panel lists them
straight away. The manifest address is `StageServer(starter_url=...)` (default `entheoloom.starter.DEFAULT_URL`).
The panel polls the state once a second only while a download runs; when the pack cannot be reached it says so and
names `entheoloom starter` as the other way.

### First steps (`stage/welcome.py`, `stage/panel/welcome.js`)

Three steps for someone new: the screen, the starter loops, Play a show. `stage.welcome.is_new` is asked before the app
writes anything: no clips, models or ISF files in the library and no settings, show, autosave or mapping in the state
folder. Then `GET /api/welcome` answers `pending: true` until the panel posts `/api/welcome/done` (finished or skipped),
and the panel opens the first steps in place of the quick start. The next start is never new, because a running Stage
has written its settings. The `?` card opens them at any time. They only use what exists: `output_place`, the starter
job, `showpilot`.

### `stage.app` (the program)

`run(args, backend)` wires everything on a stack of cleanup steps released in reverse order (server, renderer,
engine, sound, library, window); any start-up failure releases what exists, prints one `[stage] could not start ...`
line and returns 1. Ctrl+C (and Ctrl+Break on Windows) is a normal exit. Close steps that can block (server, engine,
sound, library, decoder) run on daemon threads with a 1 s limit so the program is gone within about 3 s. A
minimised output window (framebuffer size 0) draws nothing and waits for window events 50 ms at a time instead of
spinning. A busy `--port` falls back to a free port. The clip path the compositor needs comes from
`engine.clip_paths` only (a miss returns `None` and asks the worker to look it up; nothing caches a miss). Clip
paths are looked up again, on the worker, when a library scan finishes, when a show is loaded or restored, and when a
video import finishes; when new paths appear the clip cache's `forget_failed()` is called.

The output window is either full screen (`--monitor N`: borderless, floating, sized to that display) or an ordinary
decorated window whose close button shuts the program down; no key (not Esc) closes it. In full screen, when that
display disappears the window drops its floating attribute and iconifies (the engine and the panel keep running,
one log line), and when a display with the same name and size returns it is restored, moved and resized to it
(`monitor_action(before, after, remembered)` is the pure decision).

## Floaters: images and objects that travel through the scene

Requested 2026-12-06: float a specific image or object (a Buddha, a symbol) through the picture, from any
direction, or from the centre as if it comes toward the viewer and passes through.

Two parts, both built on what exists:

1. **Images become clips.** `loopkit.ingest` accepts a still image (PNG, WebP, JPEG, TIFF) and writes a
   one-frame Hap Alpha clip with a normal sidecar (`alpha: "channel"`, tag `image`). A PNG with transparency
   keeps it; an image without transparency can be keyed in Stage with a layer selection (brightness or colour).
   A one-frame clip costs almost no graphics memory. The panel's Add video or image button takes them (a still sends one length, no tempo or closure).
2. **Any clip can have a motion.** A slot gains `motion`: a kind plus a bank of drivable controls, addressed as
   `clip/<deck>/<layer>/<column>/motion/<control>`, set with the command `slot_motion {deck, layer, column, kind}`.
   The transport advances the motion's phase with the beat clock (so speed can be driven by sound) and the plan's
   draw carries `motion: {kind, values, phase}`. The compositor draws the clip as `count` instances, far to near.

Motion kinds (registry `effects.MOTIONS`):

| Kind | What it does | Controls |
|---|---|---|
| `none` | the clip fills the frame as today | |
| `pass` | crosses the picture in a straight line from any direction | `angle` (direction of travel), `speed` (crossings per 4 beats), `count`, `spread` (how far apart the lanes are), `size`, `spin`, `bob` (gentle sideways drift), `seed` |
| `approach` | starts as a point at the vanishing point, grows as it comes toward the viewer, and passes through or beside the camera | `speed`, `count`, `x`, `y` (the vanishing point), `spread` (how far off-axis instances travel; 0 = straight through the viewer), `size`, `spin`, `far_fade` (fade in from the distance), `near_fade` (fade out as it fills the view), `seed` |
| `recede` | the reverse of approach: from around the viewer into the distance | as approach |
| `orbit` | circles a centre, passing in front and behind (size and brightness follow depth) | `speed`, `count`, `x`, `y`, `radius`, `tilt`, `size`, `spin`, `seed` |
| `drift` | wanders slowly with no fixed path | `speed`, `count`, `range`, `size`, `spin`, `seed` |

`approach` uses true perspective: each instance has a fixed lane (a seeded offset from the axis) and a depth z
that runs from far to behind the camera; its screen position is the vanishing point plus lane / z and its size is
`size / z`, so objects accelerate toward the edges as they near, the way things do when you fly through them.
Instances are spread evenly in depth and wrap, so the stream never pops. Each instance keeps the clip's own
effects and selection; the layer's blend applies to the group. `count` is capped (32) and the cap is per layer.

Contract (implemented in `model.py`, `effects.py`, `transport.py`):

- `ClipSlot.motion` is a kind plus a `ParamBank`, saved in the show file as `motion: {kind, params}` (a file without it,
  or with a broken one, loads as `none`). `slot_motion {deck, layer, column, kind}` sets the kind and resets every
  control to its default; the undo scope is the slot. Controls are `clip/<d>/<l>/<c>/motion/<control>` and work with
  `set` and the driver commands. `effects.meta()["motions"]` lists kinds and controls like `effects` and `selections`.
- Each playing clip keeps a **phase** in cycles: `phase += speed * dbeat / 4` (so speed 1 is one cycle per 4 beats, a
  negative speed runs backwards), on the beat clock in every sync mode. It is frozen on the launch frame except for the
  time since the launch line (like a playhead), realigned to `beat * speed / 4` when the clock jumps (a resync), and
  restarts at 0 when a cell is launched again. It is kept modulo `transport.MOTION_PERIOD` = 1024 cycles, a power of
  two, so the wrap is exact and precision holds for hours (1024 cycles is over an hour at 120 bpm and speed 1). The
  phase is an ordinary position inside the period: a renderer places instance `i` of `n` at `fract(phase + i / n)` and
  seeds each lap from `floor(phase + i / n)` taken modulo 1024, and then nothing shows at the wrap.
- Every draw in the plan, live and preview, carries `motion: {kind, values, phase}`: `values` is the evaluated bank
  (drivers applied; the preview reads it with `peek()`), `kind` is `"none"` with `values: {}` and `phase: 0.0` when the
  clip has no motion. The preview's phase counts from the moment the clip was cued.
- The live packet's `values` and `meters` also cover `clip/<d>/<l>/<c>/motion/<control>` for the selected clip.

A floater layer is normally blended with `alpha` so the object covers what is behind it; `add` makes it a ghost.

## Adjust target: LIVE or NEXT

Requested 2026-12-06: every adjuster can be switched, all together, between controlling what is live and
controlling what is cued in the preview.

One switch in the middle bar, `ADJUST: LIVE | NEXT`, and the panel's control areas are tinted orange (live) or
blue (next) so the state cannot be mistaken. Keyboard: `Tab` flips it.

- **LIVE** (default): adjusters change the output at once, as they did before the switch existed. The Clip panel
  follows the clip that is playing on the selected layer.
- **NEXT**: adjusters change only what the PREVIEW shows. Nothing on the output moves until GO.
  - The Clip panel follows the cued clip of the selected layer. A cued clip is its own slot, so its controls,
    effects, motion and drivers are already separate from the playing clip's. If the cued slot is the very slot
    that is playing (re-launching the same cell), edits go to a pending copy of it.
  - Layer adjusters (opacity, blend, selection, layer effects, transition) go to a pending copy of that layer's
    settings, made on the first edit. The preview draws layers with their pending copies.
  - At GO, when a layer launches, its pending copy becomes the live settings in the same instant as its clip
    (through the layer's transition); pending copies of layers that are not part of the launch are applied at the
    same boundary too, so "set up the next look, then GO" changes everything together.
  - CANCEL discards the cue and all pending copies. A small badge on the switch counts pending changes, with a
    Discard button.
- **Always live, whatever the switch says**: master, BLACKOUT, the crossfader, tempo and tap, GO and CANCEL.
  Panic controls must never be redirected.

Engine side: commands carry `"target": "next"` (default `"live"`). The model keeps pending copies outside the
show file and outside undo; the transport's preview plan reads them; a launch commits them. The live packet
gains `adjust: {pending: int}` and `values_next` (the same keys as `values`, for the pending side).

Contract (implemented in `model.py`, `transport.py`, `engine.py`):

- **The key.** `target` is `"live"` or `"next"`. Effect commands (`fx_add`, `fx_remove`, `fx_move`, `fx_set`,
  `fx_select`) already use `target` for the effect's owner path (`"layer/2"`, `"clip/0/1/3"`), so they carry the choice
  as `adjust` instead; `adjust` is accepted on every command and wins over `target`. Anything else is an error.
- **Routing, in `Composition.apply`.** A control path or slot command on a slot that is not on the output (not playing
  and not fading out) simply applies to that slot, as an ordinary undoable edit: a cued slot is already separate. On a
  slot that is on the output it applies to a pending copy of the slot (made on first use, same uid). The model learns
  which slots are on the output through `comp.live_probe`, a callable the transport installs in its constructor, so the
  answer is always current (a launch earlier in the same frame is seen). A command for a layer (`layer/<i>/...`,
  `layer_set`, `layer_select`, `fx_*` on a layer) applies to a pending copy of that layer's settings: blend,
  transition, selection, effects and the opacity bank. `comp/...` paths, `deck_select`, `deck_rename`, cueing, launching
  and tempo ignore the target. `layer_set` with `name`, `bypass`, `solo` or `side` is refused on NEXT (those are never
  staged). Structural commands (`layer_add/remove/move`, `column_add/remove`, `deck_add`) are refused on NEXT, and so
  are `slot_set` / `slot_clear` / `slot_from_library` on a slot that is on the output; filling any other cell is
  allowed and goes straight to the grid. A refused or failing command changes nothing and leaves no stray copy.
- **Copies.** `Composition.pending_layer(uid)`, `pending_slot(uid)`, `pending_count()`, `adjust_discard()`,
  `adjust_commit()`, `adjust_json()`. They are not in `to_json()` or `state()`, not undo steps and do not move
  `revision` (a separate `adjust_rev` counts their changes, `adjust_shape` the ones that change which copies exist). A
  copy is dropped when its layer or slot is removed, or when its slot is replaced by another clip. Undo and unrelated
  live edits leave them alone. A live edit of a control on a layer that has a pending copy is overwritten at commit
  (the copy is the whole next look of that layer).
- **Commit.** `adjust_commit()` writes every copy into the live layer or slot in place: it keeps uid, name and place, and
  every effect, selection and control that did not change keeps its object and its driver runtimes (matched by the
  effect each copy was made from), so unchanged controls are continuous. It is not an undo step. Undo and redo steps
  address controls by path, so after a commit each control step follows its bank to the path it has now (an effect the
  commit moved) or is dropped (an effect, selection or motion the commit removed or replaced); steps below a whole
  snapshot of the same layer or slot are left as they are. Undo skips a step whose target no longer exists. The transport commits
  when any launch fires (`go`, `launch_cell`, `stop_layer`), before the launch itself, for every layer and slot with a
  copy, and on the `adjust_commit {unit}` command (`now` or the next beat, bar, 4bars, phrase; `cancel` drops a
  scheduled one). `cancel` discards the cue, the scheduled launches and commits, and every copy;
  `adjust_discard` drops only the copies.
- **Preview.** A cued cell is previewed with its pending slot copy if it has one (the same slot relaunched) and its
  layer's pending copy. A layer that has a pending copy (or whose playing slot has one) and nothing cued is previewed
  with the clip it is playing, so the preview is the next look. Layers with no pending change and no cue are not in
  the preview. Pending copies show the live drivers' last outputs for every control whose drivers are unchanged.
- **Engine.** `adjust_discard` and `adjust_commit {unit}` are engine commands. The live packet has
  `adjust: {pending: <number of copies>}` and `values_next`: the same paths as `values`, read from the copies where they
  exist (so a copy with an added effect has extra `layer/<i>/fx/<j>/...` paths), and the very same dict as `values` when
  nothing is pending. `structure()` stays LIVE and gains a top-level `next` section:
  `{layers: [{layer, uid, blend, transition, selection, effects, params}], slots: [{cell: [d, l, c], uid, slot}]}`
  (`slot` is the copy's file shape), empty lists when nothing is pending. It is rebuilt when a copy is made, dropped,
  committed or edited by anything but a plain `set`; the base values inside it follow `values_next`. NEXT edits never mark
  the show dirty or trigger an autosave.

## Effect layers and launching a clip that is not in the grid

Layers: `fx_layer` (boolean, default false, saved in the show file, carried by `Composition.state()` and by every layer
entry of the transport's plan, live and preview). Set by `layer_set {layer, fx_layer: true|false}` (a real boolean only) and
by `layer_add {fx_layer: true}`. LIVE only: refused on the NEXT adjust target. An effect layer never plays clips: `launch_cell`,
`cue_cell`, `cue_column` and the grid's column launches skip its cells without an error (its row is inert), `slot_set` on it is
refused, and turning the flag on for a layer that is playing stops the clip through the layer's transition.

Transport: `launch_clip(layer, clip, unit="bar", transition=None, at=None)` plays a clip dict (as `model.clean_clip` takes it)
through a transient slot owned by the transport (uids -1, -2, ...; default controls, no effects). It follows its layer by uid
and ends on the next launch or stop of that layer. `state()["playing"][layer]` reports it with `cell: null` and its name; a
pending one shows `cells[layer] = [null, null]`. `launch_cell`, `launch_clip` and `stop_layer` take `at=<beat>`: the launch is
scheduled for exactly that beat (`unit` is then only validated); an `at` not after the current beat fires on the next tick with
the playhead offset by the time since `at`, as a late boundary launch does. The timeline uses `at=` for every event and
`launch_clip` for blocks that carry their own clip.

Live packet: `operator_commands` (int, never decreases) counts commands applied or rejected that did not come from the assistant
(`Engine.submit(cmd, source="assistant")` marks the assistant's own; the worker's show swap and the timeline's own launches are
not counted).

## Timeline view (arrangements)

Requested 2026-12-06. The grid is for playing by hand; the timeline is for arranging: the same layers shown as
horizontal tracks against bars, with things placed on them. The Stage and Timeline tabs are the same page
with one or the other in the big region; everything else (monitors, middle bar, panels, browser) stays.

What can be placed (`stage/timeline.py`, pure Python):

- **Clip blocks** on a layer's track: a library clip from a start bar for a length in beats, with its own
  transition in, and optionally a reference to a grid slot (so the block plays that slot with all its controls,
  effects, motion and drivers) or a clip of its own.
- **Column cues** on a cue track at the top: "launch column N of deck D here" (with an optional transition),
  so an arrangement can be nothing more than a list of scene changes on the bar.
- **Automation lanes** under a track: for any control path, a curve of points over time (the same control paths
  the model uses). While the timeline plays, an automated control's base value follows the curve; touching the
  control by hand takes over until the next block or until RELEASE is pressed.
- **Markers and sections**: named regions (Intro, Build, Drop). A section can be set to HOLD: the playhead loops
  inside it until GO, then carries on. That is how a prepared arrangement follows a DJ who is not following you.

Transport: PLAY / STOP, the playhead in bars and beats driven by the beat clock (so tap, resync and nudge move
it), jump to a marker (quantised like any launch), loop a region, and FOLLOW (the view scrolls with the
playhead). The timeline drives the SAME transport as the grid: a block or cue becomes an ordinary launch on its
bar line, so transitions, the LIVE / NEXT switch and the flash limiter all apply. Playing by hand over a running
timeline is allowed: a hand launch on a layer wins until that layer's next block.

Recording an arrangement: with REC armed while the timeline plays, hand launches and control moves are written
as blocks, cues and automation points (quantised to the grid setting), so a jam can be captured and edited.

Commands (through the engine queue): `tl_play`, `tl_stop`, `tl_seek {beat}`, `tl_jump {marker}`,
`tl_loop {start, end} | null`, `tl_rec {on}`, `tl_release {path?}`, and edits `tl_add`, `tl_move`, `tl_resize`,
`tl_remove`, `tl_set` for blocks, cues, automation points and markers, each addressed by a stable id. The
arrangement is part of the show file. Live packet: `timeline: {playing, beat, bar, section, holding, rec,
upcoming: [next few events]}`. `GET /api/timeline?rev=N` returns the arrangement (its own revision).

## Assistant (AI that knows every control)

Requested 2026-12-06: type what you want; an AI that knows the whole program does it, proposes it, or shows you
where the control is.

`stage/assistant.py` (pure, with the AI call injected) and three modes:

- **Coach**: answers "how do I...?" and "where is...?" with steps that name real panel regions and controls, and
  can make the panel highlight the control it is talking about (`highlight: [control path or UI id]`).
- **Suggest**: returns a short plan plus the exact commands; the panel shows them as a list with Apply (all or
  one by one). Nothing changes until Apply.
- **Do it**: the commands are applied. By default they are applied to NEXT (the preview), so the result can be
  seen before GO; an explicit "act on LIVE" switch allows live changes. A running "autopilot" request
  ("keep changing scenes every 8 bars in this style") is a job that can be stopped with one button and stops by
  itself when the operator touches a control.

What the model is given on every request: a generated manual (every command with its fields, every control
path with its range and meaning, every effect / selection / motion / blend / transition / driver kind, and a
map of the panel: which region holds what), the current state in compact form (layers, what is playing and
cued, the selected layer and clip and their controls, tempo, sound levels, library clips with tags), the last
few exchanges, and the request. It must answer with JSON matching a schema: `{mode, say, steps[], commands[],
highlight[]}`. The manual is generated from the registries and the model's command handlers, never written by
hand, so it cannot go stale.

Back ends, chosen in settings, all running as local command-line tools under the user's own accounts (no API
keys in Stage): Antigravity CLI (`agy`, through a pseudo-console) and Claude Code (`claude -p`). Calls run in a
worker process with a time limit; the show never waits on them.

Safety rules, enforced in code, not asked of the model:
- Every command goes through the same validators as the panel's. Unknown or malformed commands are dropped and
  reported.
- The assistant may never: load, save, delete or replace shows; change the adjust target to LIVE by itself;
  touch master, BLACKOUT, the flash limiter, files or settings; send more than a set number of commands per
  request or per minute. Text it returns is shown as text only.
- Clip names, tags and the state summary are sent to the chosen AI service; the Assistant tab says so, and it is
  off until the user turns it on.

Routes: `POST /api/assistant/ask {text, mode, target}` -> `{id}`; `GET /api/assistant` -> state (enabled, back
end, busy, the conversation with each answer's steps, commands and their applied / pending status);
`POST /api/assistant/apply {id, indexes?}`; `POST /api/assistant/stop`; `POST /api/assistant/settings`.

### Assistant: contract as built (`stage/assistant.py`, `stage/assistant_backends.py`)

```python
a = Assistant(engine, library, backend, now=time.monotonic, backends=None, poll=True)   # OFF until set_settings(enabled=True, backend=name)
a.set_settings(enabled=None, backend=None, timeout_s=None) -> state      # backend: "claude" | "antigravity" (| "fake" in tests)
a.ask(text, mode="suggest", target="next", repeat_bars=None) -> id       # returns at once; raises Refused(kind: off | busy | bad)
a.state() -> dict                  # JSON-safe, see below
a.apply(id, indexes=None) -> {ok, applied, rejected, remaining}          # raises Refused(kind: off | missing | bad)
a.stop() -> bool                   # cancels the running request (kills the tool) and any autopilot
a.tick()                           # autopilot poll (a thread calls it 4 times a second when poll=True)
build_manual() -> str              # generated, about 30 KB (limit 31 KB since 2026-12-09, tested)
summarise(structure_text, live_packet, library_sample, request) -> str     # under 6000 characters
parse_answer(text) -> {ok, error, mode, say, steps, commands, rejected: [{command, reason}], highlight, notes}
valid_path(path) -> (bool, reason)
```

State (`GET /api/assistant`): `enabled`, `backend` (name or null), `backends: [{name, label, available}]`, `busy`, `notice` (the
plain-language "what is sent where" text, always present), `timeout_s`, `target_supported` (the engine's live packet has
`adjust`), `limits: {commands_per_answer: 40, commands_per_minute: 120, request_chars: 1000, repeat_bars_max: 64, history: 6}`,
`modes`, `targets`, `autopilot: null | {text, repeat_bars, runs, target}`, `autopilot_stopped` (why the last autopilot ended, or ""),
`conversation` (the last 20): `{id, text, mode, target, status: thinking | ready | failed | stopped, say, steps, highlight,
notes, seconds, commands: [{cmd: {...}, status: pending | applied | rejected, reason}]}`. Accepted commands come first, rejected
ones after them; `apply` indexes count positions in that list. A command the engine itself rejects later (it shows in the live
packet's `errors` under the id `submit` returned) flips from `applied` to `rejected` with the engine's message. `say`, `steps` and
`reason` are plain text: the panel must show them with `textContent`, never as HTML.

Routes (all need the `X-Token` header, refuse a foreign `Origin` like every `/api` route; 404 `{"error"}` when the server has no
assistant): `POST /api/assistant/ask {text, mode?: coach|suggest|do, target?: next|live, repeat_bars?: 1..64 (do only)}` ->
`{ok: true, id}`; `POST /api/assistant/apply {id, indexes?: [int]}` -> `{ok, applied, rejected, remaining}`;
`POST /api/assistant/stop {}` -> `{ok: true, stopped: bool}`; `POST /api/assistant/settings {enabled?, backend?, timeout_s?}` ->
`{ok: true, state}`. Errors: 400 bad input, 404 unknown answer, 409 off or busy; the body is `{"error": text for the operator}`.

Safety rules in code (each has tests): the allowlist is the table `COMMANDS` (default deny: a handler with no entry is refused and
`test_every_command_handler_has_a_table_entry` fails); show files, `slot_set` (use `slot_from_library`), `tl_rec` and
settings are never allowed; `comp/master` and anything containing "blackout" or "flash" in a command name, field name, path or
target is refused; control paths must match the grammar (ASCII digits, no leading zeros, known control names, index ranges);
every field is typed and range checked, numbers must be finite and below 1e9, unknown fields refuse the command; at most 40
commands are looked at per answer and 120 are sent per minute; `adjust`, `target` (as a LIVE/NEXT word) and `g` from the model
are dropped, and the assistant adds `adjust: "next"|"live"` itself to edits (not to `comp/` paths, cueing, clock, select,
undo) when the live packet has `adjust`; the answer's mode never decides anything, the request's does (coach drops commands,
suggest applies nothing until `apply`); each command is dry-run against a copy of the composition built from the structure text
(so a later command sees an earlier one's effect, and a clip id must exist in the library) before it can be `pending`.

Back ends (`run(prompt, timeout_s, cancel_event) -> text`, run as child processes with no console window from
`<state_dir>/assistant/work/<name>/`, killed with their whole process tree on timeout or cancel):

- `claude -p --output-format json --tools "" --no-session-persistence --disable-slash-commands --strict-mcp-config
  --setting-sources project --system-prompt <one fixed sentence>`, prompt on stdin, no permission flag. (Without the slimming
  flags a one word question loaded about 96,000 input tokens of the user's CLAUDE.md, memory and skills; with them about 4,000.)
- `agy --print "<fixed sentence naming prompt-xxxx.txt>" --output-format json --json-schema answer.schema.json --sandbox` through
  pywinpty (ConPTY, 50 x 4000). `agy --print` cannot read its prompt from stdin (it insists on an argument), so the prompt is a
  file in the working folder and the argument names it. `--dangerously-skip-permissions` is not needed (the file read works without
  it) and is not passed. `--json-schema` works only together with `--output-format json`; the result object carries
  `structured_output`.
- `FakeBackend` for tests. `available()` reports whether the tool is installed.

Autopilot (`ask(..., mode="do", repeat_bars=N)`): after each answer is applied the assistant waits 0.5 s for its own commands to
land, takes a fingerprint, and from then on any change of it ends the autopilot ("you touched a control"). The fingerprint is the
live packet's `operator_commands` counter when the packet has it (every command that did not come from the assistant, launches,
cues, GO and selection included; the assistant submits with `source="assistant"`, which the engine does not count). Without the
counter the fallback is the structure revision, every base value in `values` and the tempo, which cannot see a hand launch or cue.
The next run starts when the live clock's beat has advanced N bars (4 beats each) past the end of the last run. A failed run,
`stop()`, disabling the assistant or a new request also end it. An operator command made in the 0.5 s settling window is taken
as part of the baseline.

## MIDI controllers (`stage/midi.py`)

Requested 2026-12-06: a universal MIDI interface that most controllers can plug into and play. Needs `pip install mido
python-rtmidi` (both optional: without them Stage runs and `GET /api/midi` and the live packet say how to install them).

- **Ports.** A background reader opens every MIDI input port and rescans every 3 s, so a controller plugged in mid-show
  works and an unplugged one is dropped quietly. DAW ports, the system synth and "MIDI Through" are never opened. Nothing
  raises into the caller. Port names are matched without the trailing index (`APC mini mk2 0` = `... 1`).
- **Inbox.** Continuous controls (cc, pitch bend) are coalesced to the latest value per control (plus the 32 most recent
  values, for endless encoders); buttons, program changes and clock bytes are kept in order (at most 2048 waiting). A frame
  looks at at most 8192 messages and sends at most 512 commands.
- **Bindings** (`<state_dir>/midi.json`, version 1, atomic, tolerant): source (port, type note / cc / pitchbend / program,
  channel or any, number) -> target + mode. One source has one binding; the binding id is `port|type|ch|num`. Modes: abs
  (with PICKUP, on by default) or rel (two's complement or offset 64, auto-detected from the first values) for continuous
  controls; momentary, toggle, trigger for buttons (a note on a continuous control sets its range top, or flips it). A curve
  (linear / fine) and a lo..hi range apply to abs. Targets: any control path, `selected_layer/...` and `selected_clip/...`
  (they follow the selection), `macro:<0-7>`, and the actions go cancel tap resync nudge+ nudge- blackout undo redo rec
  adjust_toggle deck_next deck_prev cue_column:<n> launch_cell:<layer>:<column> stop_layer:<n> select_layer:<n> deck:<n>
  grid_pad:<n>. Everything runs through the engine's own command path (validation, undo, LIVE / NEXT, adjust rules); a fader
  sweep is one undo step (one gesture id per control, a new one after 0.75 s without a move). BLACKOUT follows the panel's
  rules: a press never raises a dark master, only a dark master is restored. `rec` sends `{"cmd": "rec", "op": "toggle"}`.
- **Profiles**, chosen by port name: APC mini mk2, APC40 mk2, Launchpad (Mini mk3 / X / Pro mk3, programmer layout), Launch
  Control XL, MIDI Fighter Twister, nanoKONTROL2, LPD8 (mk1), a keyboard, and the generic default. A profile only maps and
  lights: no profile sends SysEx. Every profile is marked `unverified` (numbers from memory and community references, no
  maker document is in `research/`) except `generic` (Stage's own convention). Launchpads must be put in Programmer mode by
  hand. Anything unknown gets the generic default: cc 1-8 on any channel = layer 1-8 opacity (cc 7 = master), notes 36-99 =
  the clip grid of the current deck row by row.
- **Touch to assign** (`midi_setup {port}`): controls are assigned in order of first touch, continuous (cc, pitch bend):
  master, crossfader, opacity of layers 1..N, macros 1..8, then the selected clip's speed, scrub, opacity, scale, x, y,
  rotate; buttons (notes): GO, CANCEL, TAP, BLACKOUT, then the cells of the current deck row by row. Nothing fires while it
  runs. It ends by itself after 30 s idle or when the plan is used up, and is saved per port.
- **LEDs** for profiles with a map (APC mini mk2, Launchpad, Twister rings): pads show empty / filled / cued (blue) /
  pending (blinking on the beat) / playing (orange); only changes are sent, at most 30 passes a second.
- **MIDI clock**: ticks from the first port that sends them feed `stage.clock.MidiClock`, attached with `Clock.attach_midi`
  (setting `follow_clock`: auto / never). Live packet key `midi` and commands `midi_*`: see the module text and `GET /api/midi`.

## Looks and sound presets (`stage/looks.py`, `stage/looks_engine.py`)

Requested 2026-12-06. A LOOK is a named bundle the performer saves from a clip, a layer or one effect and applies later to
another. A SOUND PRESET is a one-tap recipe that attaches ordinary drivers. Nothing is applied by itself and nothing is
locked afterwards: a look or preset only emits the same commands the panel would (`set`, `driver_add`, `fx_add`, ...),
so everything it makes is editable and undoable like anything else.

- **Kinds.** `clip`: the slot's controls and drivers, its effects (controls, drivers, selections, on/off), motion (kind, controls,
  drivers), sync, direction, onset actions; not the clip, its name or uid. `layer`: blend, opacity with drivers, transition,
  the layer's selection (with drivers), effects; not the name, bypass, solo, side or `fx_layer`. `effect`: one effect with
  controls, drivers and selection.
- **Modes.** `replace`: the target is made to read like the look (a control already right gets no command; drivers that start
  with the look's are kept running; matching effects are updated in place, the rest removed or added). `add`: the look's
  effects are appended (as many as fit; a note says what was left out); a control the look drives gets the look's drivers
  (added where it had none, replaced where it had some, with the look's base value); a clip with no motion takes the look's
  motion, onset actions are appended; nothing else is touched. An effect look is appended in both modes, unless the target is
  an effect of the same type (`.../fx/<j>`): then its controls are set.
- **One undo step.** The commands run as one model `batch`: `{"cmd": "batch", "owner": "layer/<i>" | "clip/<d>/<l>/<c>",
  "cmds": [...], "adjust": "live" | "next"}`. Compound undo is a model feature added for this: every command must be one of
  `model.BATCH_CMDS` (`set`, `driver_*`, `fx_*`, `slot_opts`, `slot_motion`, `layer_set`, `layer_select`) and touch only the
  owner (at most 200), the batch is all or nothing (a failure restores the owner and any pending copies), and the owner's
  state before the batch is ONE undo entry. With `adjust: "next"` the edits go to the pending copies as any NEXT edit does
  (not undo steps); a slot that is not on the output is edited live, as for any command, and that part is the undo step.
- **Presets.** A recipe is `{id, label, description, applies_to: [clip|layer|effect], effects: [types it may add], steps}`; a step is
  `{find: [candidates], drivers: [specs]}` and a candidate names a control relative to the target: `owner` (a clip's or layer's own
  control), `motion`, `owner_sel` (the layer's selection, of a `kind`), `effect` (first effect of a `type`), `effect_sel` (first
  effect whose selection is of a `kind`); `ensure: true` adds the effect when it is missing (`base_on_add` sets its control
  then), otherwise the step is skipped with a note ("Skipped Fly: tunnel travel: there is no Fly: tunnel effect here.") and the
  command fails only when nothing at all could be done. Existing effects are used before candidates that would add one. Mode `add`
  (default) appends the drivers: an identical driver is not added twice, a control already at 4 drivers is skipped with a note,
  an existing driver is never changed. Mode `replace` first removes the drivers of the controls the preset drives.
- **Starter set** (`looks.STARTER_PRESETS`): `pulse_kick`, `breathe_bass`, `shimmer_highs`, `sway_bar`, `snare_accent` (labelled
  "Flash on the snare": amount at most 0.25, decay at least 0.25 beat, a test holds every starter preset to that), `ride_beat`,
  `zoom_drop`, `tunnel_bass`, `hue_steps`, `open_phrase`.
- **Look or preset?** A look (role `look`) carries values and drivers and is applied `replace` by default; a user preset (role
  `preset`, saved with `look_save ... as: "preset"`) carries only the drivers of the owner and the effects they need, as recipe
  steps (`ensure` on), and is applied additively like a starter preset. Both live in the same folder; `GET /api/looks` lists
  them apart.
- **Files.** `<state_dir>/looks/<slug>.json`: `{format: "stage-look", version: 1, id, name, kind, role, tags, created, summary,
  data}` (at most 256 KB, 500 looks, atomic writes, a newer version or a damaged file is skipped and never crashes a listing),
  plus `index.json` (`{format: "stage-look-index", looks: [entries]}`, rebuilt from the files when missing, damaged or out of
  step). Slugs are lowercase letters, digits and single hyphens (never an underscore, so they cannot equal a starter id). Every
  file is read through the model's own loaders, so unknown pieces drop and numbers clamp.
- **Engine commands** (queue, render thread; file work on the engine worker; errors go to the live packet's `errors`):
  `look_save {name, kind, from, tags?, as?: "look"|"preset"}` (`from`: an owner path, `clip/<d>/<l>/<c>`, `layer/<i>` or
  `.../fx/<j>`, read LIVE), `look_apply {id, to, mode?: "replace"|"add", adjust?: "live"|"next"}`,
  `preset_apply {id, to, mode?, adjust?}` (default mode `add`; the id must be a preset), `look_delete {id}`,
  `look_rename {id, name}` (starter presets cannot be deleted or renamed). A look is read on the worker and then planned and
  applied on the render thread against the composition as it is then.
- **Live packet** `looks: {notice: null | {seq, what: "saved"|"applied"|"nothing"|"deleted"|"renamed", id, name, level: "info"|"warn",
  notes: [plain-words lines, at most 8], t}}`: what the last look or preset did, including what it skipped.
- **Routes.** `GET /api/looks` -> `{"looks": [{id, name, kind, role: "look", tags, created, summary}], "presets": [{id, label,
  description, applies_to, builtin}]}` (starter presets first, then the user's); `GET /api/looks/<id>` -> the whole look plus
  `summary_lines` (["Adds Glow on bright parts", "Scale follows the kick"]); 404 `{"error"}` for an unknown, damaged or bad id.
- **Assistant.** `look_apply` and `preset_apply` are allowed (fields `id`, `to`, `mode`; they get `adjust` like any edit); the
  commands each would emit are run through `check_command` and a copy of the composition first, so a refused or failing one is
  shown as rejected. `look_save`, `look_delete`, `look_rename` (and the internal `look_ready`) are never allowed.

## Show-day safety net (keys, freeze, sound input, fallback clip, health)

Built 2026-12-06 so a dead browser tab, a missing clip or the wrong sound source cannot end a show. Pure logic is in
`stage/safety.py` (blackout rule, fallback substitution, health), `stage/keys.py` (key table), `stage/settings.py`
(`<state_dir>/settings.json`), `stage/audio_input.py` (sound input), `stage/overlay.py` (help panel).

- **Keys in the output window** (glfw key callback in `app.py`, no browser needed). Each key submits the engine command the
  panel would, so every engine rule applies: `B` blackout toggle, `F` freeze toggle, `Space` GO (no unit of its own: the engine's `launch_unit` setting, "bar" until changed), `Backspace`
  CANCEL, `Enter` GO now, `1`..`9` and `0` cue column 1..10 of the current deck (`cue_column`), `[` / `]` previous / next deck
  (`deck_select`, wrapping), `T` tap, `R` resync, `H` the key list (held, or toggled by a quick tap). `Ctrl+R` is still
  record. Only a plain press counts (no repeat, release, Ctrl, Alt or Super); `Esc` and everything else do nothing.
- **Blackout** is one state in the engine: `{"cmd": "blackout", "op": "toggle" | "on" | "off"}`. A press on a lit master stores it and
  sets master to 0; the next press restores the stored value; a master moved by other means during a blackout (a fader,
  MIDI, a script, an undo) becomes the stored value and the wall stays dark: only the blackout command ends a blackout; a press on a master that is at 0 already is a blackout as well
  (so that the calibration aids go dark too): the next press ends it and leaves the master at 0, so a
  press never raises a dark master that has nothing stored. A picture held by FREEZE is not shown in a blackout, nor is
  anything else: what is switched on for the operator comes back with the end of it. MIDI's blackout action, the keys
  and the panel's button all send this command (MIDI toggle sends `toggle`, momentary sends `on` then `off`). Any blackout
  command also releases a freeze. The assistant may never send it.
  **Dark stays dark until the operator restores it** (2026-12-10): a `show_new` or `show_load` that lands while blacked out
  arrives dark, and the new show's own master level becomes what Restore brings back; while blacked out no timeline lane
  writes `comp/master`, and the blackout's own master moves are never recorded into the arrangement. The engine forces
  master 0 on the plan as the last step of the frame, after the Full show and the co-pilot, also when one of them raises.
  **A blackout is never saved**: show files and the autosave hold the level Restore would bring back, not 0. A file saved
  dark by an older version loads with master 0 and nothing stored; the panel's "MASTER is at 0" warning and its Raise
  master button cover it.
- **`Engine.frame` never raises**: a malformed command (any `cmd` that is not text) is one error line and the rest of the
  batch still applies; the Full show, the co-pilot and each publishing step (structure, timeline, autosave, live packet)
  are guarded one by one, so a failure there costs a packet and an error line, never the plan.
- **Flash limiter and automatic performers** (2026-12-10, made opt-in 2026-12-18): `settings.flash_limit` is the
  performer's saved switch and starts off. The limiter is never in force unless the performer switches it on: with
  `flash_limit` off and the optional `settings.flash_limit_auto` ("Also limit while an automatic performer plays",
  `--flash-limit-auto on|off`, also off by default) off, it is off whoever plays. With `flash_limit_auto` on, it is in
  force while the Full show is on and not paused, while the co-pilot is on, while a hand flies a 3D model, and from a command with `submit(source=...)` "assistant", "agent" or "mcp" until `AGENT_FLASH_HOLD` (120 s) after
  the last one. The rule is `Engine.flash_limit_state()` and nowhere else; the app's loop follows
  `Engine.flash_limit_in_force()`: `on = setting or (auto and by)`. Neither switch is changed by it. Live packet:
  `flash_limit: {on, setting, auto, by}` (`by`, reported for display whatever the settings: "showpilot" | "copilot" |
  "assistant" | "humanfly" | null); Setup shows "Flash limiter: on while ... plays (your auto setting)" when the auto
  setting is what puts it in force. Commands that reach the engine over HTTP carry no
  source, so an MCP agent counts only once the server passes one.
- **Freeze**: `{"cmd": "freeze", "op": "toggle" | "on" | "off"}`. The engine, clock, panel and preview keep running. The app
  loop copies the window's back buffer into a texture on the first frozen frame (after the compositor's render), then skips the
  compositor and blits that texture into the back buffer and swaps each frame. A window resize while frozen re-takes the
  picture from one live frame. The recorder keeps time with no new picture (it repeats its last one).
- **Help overlay**: rendered once with Pillow into a texture and drawn last (after the recorder and the monitor frame are
  taken), so it is in neither. The recorder draws the compositor's final pass into its own target; the overlay is never part of it.
- **Sound input**: `{"cmd": "audio_input", "device": <name> | "loopback" | "none", "kind"?: "loopback" | "input"}`;
  `GET /api/audio/devices` -> `{"devices": [{name, kind: "loopback" | "input", default}], "current": {name, kind, ok, error}}`;
  live packet `audio.input = {name, kind, ok, error, discontinuities}` (`discontinuities`: how often the device has dropped a few
  milliseconds of sound since this input was chosen. The sound library reports each one as a "data discontinuity" warning; they are
  counted through `warnings.showwarning`, set up right AFTER the library is imported, and never printed. The capture still asks for a
  512-frame device buffer; a larger one would lose less but was not tried, because its effect on latency could not be measured without
  a device). `AudioInput` owns one `LoopbackSource` at a time and swaps it on a worker
  thread (a later switch wins). `taps` is one list shared with every source, so the recorder's tap survives a switch. A name
  that is on both lists is the input unless `kind` says loopback. The choice is saved in `settings.json` (`audio_input`).
- **Fallback loop**: `{"cmd": "settings", "fallback_clip": <library clip id> | null}` (saved). In the app loop, before the compositor
  sees the plan, a live draw whose file is missing, whose path is unknown, or whose cache entry failed is rewritten to the fallback
  clip (`clip_id`, `frames`, `frame` from the draw's position; layer, opacity, reveal, effects kept). The engine's plan is never
  changed. `clip_issues: [{clip_id, name, reason}]` (at most 8) is listed with or without a fallback. A broken clip is asked of
  the cache again (`want`) so its retry timer still runs. The preview is not substituted. (Review round 3: the fallback clip is pinned
  in the cache whenever it is set, so it is loaded before it is needed; a clip that failed keeps its fallback while the cache retries
  it, until it delivers a frame, instead of blinking to black on each retry; the file check runs on a worker thread.)
- **Health** (live packet `health`, built at most twice a second from the compositor's and cache's `stats()`): `{fps, frame_ms_p95,
  late_frames, cache: {clips, loading, failed, vram_mb, budget_mb}, flash_limit: {engaged, engaged_s}, uptime_s}`. Frame time is the
  time between two frames over the last 300 drawn frames; `late_frames` counts frames over 25 ms since start. The watchdog prints one
  `[stage]` line when the p95 stays above 20 ms for 5 s (again only after a recovery). It is off for `--hidden` and `--no-vsync` runs.
- **Remembered window**: the windowed output's position and size, and the display a `--monitor` run used, are saved in
  `settings.json` (every 2 s while it changes, and at exit) and restored at the next start. `--size` overrides the size, `--monitor`
  the display, `--windowed` ignores and forgets the display. A remembered display that is not connected (matched by name and size, as
  for hot-plug) gives a windowed output on the primary display and one log line; a remembered position that is off every display is
  dropped. A hidden run reads and writes none of it.
- Live packet additions: `safety: {blackout, blackout_restore, frozen}`, `audio.input`, `clip_issues`, `health`, `settings: {fallback_clip}`,
  `flash_limit: {on, setting, by}`.
- `settings.json` is read tolerantly (a damaged file gives the defaults and is kept as `settings.json.bad`, a bad value drops only its
  key, unknown keys survive a rewrite) and written atomically on the engine's file worker.

## Projection mapping: the Mapping tab (contract)

Requested 2026-12-06: the root program's tested mapping, ported "as an additional tab", for several projectors. Built:
`stage/mapping/` (model, store, GL passes; tests in `tests/stage/test_stage_mapping.py` and `test_stage_mapping_gl.py`),
the engine command `surf`, the live key `mapping`, the route `GET /api/mapping`. Not built: the panel tab (this section is
its contract), the camera-assisted AUTO MAP (`stage/mapping/AUTOMAP_PORT.md` says what a port needs). Several output
windows: see "Several output windows" below.

### What mapping does to the picture

- The compositor renders the PROGRAM picture: the plan, the master fader and the output flash limiter, as always.
- **No surfaces and no edge blend on the window's output**: the program picture goes to the window exactly as without mapping
  (the same calls, bit for bit; tested), at the window's size.
- **Surfaces (or an edge blend)**: the program picture is rendered into an offscreen target at `--program-size` (default
  1280x720, independent of the projector), and the surface pass draws each surface onto the window at the window's size.
  Everything outside the surfaces is black. With a blend set, a blend pass multiplies the edge bands and lifts the black level;
  a blend with no surfaces shows the program picture filling the window.
- BLACKOUT (`store.dark`, set by the engine each frame) is black in every output window, with no exception: no surface, no lifted black, no
  calibration aid, no key help, no sign, no pairing QR code. The last thing before each window's swap is a clear to black, so nothing drawn over
  the picture later on can break the rule. Aids switched on meanwhile appear when it ends; the panel says so beside their switches
  (`dark_note.js`), and the terminal once when the QR code is asked for in the dark.
- Master: the program picture has it already. A plain colour and the edge glow are drawn by the surface pass, which multiplies them by it (`level`);
  the lifted black of an edge blend stays as it is, or the overlap would show, and goes out at master 0 (`safety.DARK`). A freeze holds the
  level of the picture it holds. Calibration aids do not follow the master.
- **Calibration aids** are drawn last, over everything, in the window only: never in the program target, so the preview monitor
  and the recorder (which take the compositor's final pass) keep showing the unmapped program picture, without aids.
- A mapping pass that fails five frames running falls back to the unmapped picture and is retried every 2 s (`path: "fallback"`).
- **The flash limiter stays on the program picture, before mapping.** It sees the full picture, and the mapped path gives it
  per-cell weights (the share of the projector each limiter cell covers, `stage.mapping.coverage`), so a small flashing area that
  a surface magnifies onto the whole wall makes it engage. Mapping cannot reintroduce flashing because every mapped pixel is a
  fixed weighted average of program pixels times a gain of at most 1 (brightness is capped at 1.0) plus a constant, and what
  mapping draws by itself is steady or fades at a limited rate. The full argument is in `stage/mapping/output_pass.py`; tests run
  the limiter's flash checks on the mapped output. Not covered: the operator's own edits (undo / redo hammered faster than three
  times a second between two very different layouts).

### Model

Mapping belongs to the venue, not the show: `<state_dir>/mapping.json`, written atomically 1.5 s after the last edit (a failed
write is retried 1.5, 3, 6 ... 30 s apart; anything unsaved is written at exit), loaded at start. A corrupt file is moved aside as
`mapping.json.<time>.bad` and mapping starts empty; a locked one gives no mapping with saving off (`saved: "off"`); a file that held
more than could be used is copied to `mapping.json.<time>.bak` before the first save.

```
{"version": 1, "outputs": [{"name": "main", "display": null | <index> | "<display name>", "size": [w, h], "sel": <id> | null,
                            "surfaces": [<surface>], "blend": {"left" | "right" | "top" | "bottom": {"width", "gamma", "lift"}}}]}
<surface> = {"id", "name", "order", "enabled", "shape": "quad" | "poly", "corners": [[x, y] x 4],      TL, TR, BR, BL
             "mask": [[x, y] x 0 or 3..8], "source": {"mode": "full" | "rect" | "span", "rect": [x, y, w, h]},
             "content": "main" | "solid" | "glow" | "black", "color": [r, g, b], "opacity", "brightness", "glow", "feather",
             "warp"?: {"on", "cols", "rows", "curve", "shape", "pts"}}      only on a surface given a grid: "Curved surfaces" below
```

An OUTPUT is one projector. Positions are projector pixels of the output's `size`, origin top left, y down; corners may sit up to
half a frame outside it. The window shows the output whose `display` names its display, else the first; an output with no surfaces
takes the window's size, one with surfaces keeps its own pixel space and is scaled to the window. Surfaces are drawn in list order
(later = on top). A `poly` surface is its quad's picture cut by the mask polygon (the picture still follows the 4 corners).
Sources: `full` = the whole program picture stretched to the quad; `rect` = that part of the program picture (0..1, y down);
`span` = every span-mode surface is a window onto ONE picture laid over the box around all of them at the program's aspect
ratio, so it runs on from face to face without stretching. Contents: `main` (the picture), `solid` (the colour), `glow` (a steady
neon frame just inside the edge in the colour, black face), `black`.

Edge blend, per edge: inside the `width` band the picture is multiplied by `curve(d / width) ** (1 / gamma)` (`d` = distance from
the edge; `curve` the symmetric S-curve, so two overlapping projectors add up in light), and `lift` raises the black OUTSIDE the
band to match the overlap's doubled black. The lift is applied in LINEAR light (`y' = l + (1 - l) y`, black lands at `lift` encoded as
before), so it shrinks every luminance step and cannot make a flash out of a dark flicker the limiter let through, and it is zero
inside ANY edge's band (with lift on two edges it used to leak into the other edge's band). Test it on one projector by setting one edge and looking at
the ramp.

### Commands

Every command is `{"cmd": "surf", "op": ..., "output"?: 0..7}` (default: the window's output) through `POST /api/cmd`, validated by
`stage.mapping.surfaces.validate_cmd` (unknown fields dropped). `id` is a surface id, `i` a corner (0 TL, 1 TR, 2 BR, 3 BL) or, with
`m: true`, a mask point (0..7). `g` (a short gesture id, text or int, at most 24 characters) makes a run of edits one undo step:
send one per drag. A malformed command, an unknown id or output, a refused edit (it would fold the quad, cross the mask or push a
point past the overscan), a 65th surface and an empty undo / redo are rejected into the live packet's `errors` (`cmd: "surf"`);
an edit that changes nothing is not an error and is not an undo step.

| op | fields (ranges) | what |
|---|---|---|
| `add` | `name?` (1..40 printable) | a new surface (34 % of the output, cascaded), selected. At most 64 |
| `dup` | `id` | a copy 24 px down right, its own colour, selected |
| `remove` | `id` | the last one may go too (no surfaces = unmapped picture) |
| `clear` | | remove every surface (one undo step) |
| `dress` | `on` | true: every surface shows the room look (`look` auto) and its own choice is kept beside it as `look_own`; false: each has its own again. One undo step; the choice is saved with the mapping. Never done unasked |
| `rename` | `id`, `name` (1..40) | |
| `move` | `id`, `to` (0..63) | draw order |
| `select` | `id` | not an undo step |
| `set` | `id` and at least one of: `enabled` (bool), `opacity` 0..1, `brightness` 0..1, `glow` 0..1, `feather` 0..200 px, `content`, `look` (auto, film, lines, both: what it shows of the room look, below), `shape` (quad, poly), `src` (full, rect, span), `rect` [x, y, w, h] (x, y 0..0.98; w, h 0.02..1, cut to the frame), `color` [r, g, b] 0..1 | numbers are clamped, not refused. `content: "glow"` with glow 0 sets glow 1; `shape: "poly"` with no mask uses the corners |
| `move_corner` | `id`, `i`, `x`, `y`, `m?` | absolute position (px) |
| `nudge` | `id`, `i`, `dx`, `dy`, `m?` | relative (px, fractions allowed) |
| `corners` | `id`, `pts` (4 x [x, y]) | all four at once |
| `shift` | `id`, `dx`, `dy` | the whole surface, rigidly (refused if any point would pass the overscan) |
| `mask` | `id`, `pts` (3..8 x [x, y]) | sets the mask, shape becomes poly |
| `mask_add` | `id`, `i?` | splits edge `i` of the mask (default: the longest); starts from the corners |
| `mask_del` | `id`, `i` | a mask keeps at least 3 points |
| `cut` | `id`, `do`: `move` (`r`, `i`, `x`, `y`), `add` (`r`, `i`), `del` (`r`, `i`), `ring_del` (`r`), `on` (`on` bool) | edits a surface's free cut-out (`stage/mapping/cutout.py`): closed curves `r` of projector pixels, a curve inside another is a hole; at most 48 curves and 1500 points. It comes with `replace`, e.g. from `rig merge` |
| `square` | `id`, `level?` (bool) | the nearest rectangle (same centre, area, aspect, tilt; `level` also removes the tilt) |
| `angle` | `id`, `i` (0..3), `deg` (1..179) | corner `i` slides until its interior angle is `deg` |
| `edge` | `id`, `i` (0..3), `len` (>= 4 px) | edge `i` (0 top, 1 right, 2 bottom, 3 left) keeps its start corner |
| `rotate` | `id`, `deg` (-360..360) | absolute tilt, clockwise positive |
| `reset` | `id` | back to the full frame, plain quad |
| `replace` | `surfaces` (1..64 surface objects) | paste a whole layout (one undo step) |
| `warp` | `id` and at least one of: `mode` (corners, grid), `cols` 1..16, `rows` 1..16, `curve` (smooth, straight) | makes the surface curved, or changes its grid; the shape is kept. `corners` keeps the grid for later |
| `warp_points` | `id`, `pts` ([column, row, x, y], ...), `sym?` (none, lr, tb, both), `soft?` 0..4000 px, `layer?` (big, fine, input; input takes places 0..1 of the picture) | grid points to projector positions; a grid corner moves the surface's corner |
| `warp_nudge` | `id`, `sel` ([column, row], ...), `dx`, `dy`, `sym?`, `soft?`, `layer?` | relative (px) |
| `warp_reset` | `id`, any of `sel`, `row`, `col`, `layer?` | those points back on the flat grid; none named: all |
| `warp_shape` | `id`, `shape` (flat, column, dome, arch, wave), `amount?` -1..1 (0.5) | replaces the points with a starting shape |
| `warp_line` | `id`, `do` (add, remove, move), `axis` (col, row), `i` (remove, move), `at` 0..1 (move; add takes `at`, or `x`, `y`, or neither: the widest gap) | a grid line anywhere; the shape stays |
| `warp_handle` | `id`, `i`, `j` and `axis` (h, v), `side` (in, out), `x`, `y`, `free?`; or `clear` | a Bezier handle to a projector place |
| `warp_fine` | `id` and `cols`, `rows` (1..16), or `clear`, or `merge` | a grid of offsets on top; `merge` works it into the big grid |
| `warp_pin` | `id`, `do` (add `x` `y`, move `i` `x` `y`, nudge `i` `dx` `dy`, remove `i`, clear) | at most 64 pins |
| `warp_cut` | `id`, `pts` (3..24 x [x, y]) or `clear` | a free outline, kept in the picture's own places |
| `warp_input` | `id` and `cols`, `rows` (1..16), or `clear` | bends which part of the picture is shown; not for a spanned surface |
| `warp_even` | `id` | equal parts of the picture get equal lengths along the lines; handles go |
| `warp_put` | `id`, `warp` | a whole warp at once |
| `warp_ab` | `id`, `do` (keep, swap, drop) | a second warp of the same surface, to compare |
| `warp_save`, `warp_load` | `id`, `name` | at most 64 warps kept by name in `mapping.json` (`warps`); loading is an undo step |
| `warp_forget` | `name` | not an undo step |
| `warp_copy`, `warp_paste` | `id` | one clipboard, not saved |
| `heat` | `on` (bool) | the stretch map over curved surfaces: an aid like `grid` |
| `undo`, `redo` | | per output, 20 steps |
| `grid` | `on` (bool) | test grid over the whole output: border, centre cross, circle, lines every tenth of the height |
| `outline` | `on` (bool), `surface_grid?` (bool) | every surface's outline in its colour, its number and name on a plate, corner dots, a big white dot on corner 1; the selected one tinted with a thicker, lighter outline; `surface_grid` adds an 8 x 8 grid inside each surface |
| `pattern` | `kind`: none, black, white | `black`: 16 bars, top half 0..15 of 255 (set the black level, see the lift), bottom half 0..255 in steps of 17; `white`: a full-white frame to find the projector's edges |
| `blend` | `edge` (left, right, top, bottom) and at least one of `width` 0..4096 px (cut to half the output), `gamma` 0.5..4 (default 2.2), `lift` 0..0.25 | edge blend of that edge; not an undo step |

The aids (`grid`, `outline`, `pattern`, `heat`) are runtime switches: never saved, never recorded, not undo steps. Each fades (grid and
outline 0.25 s, black bars 0.5 s, white frame 1 s) and can turn round only after resting 0.2 s at full or off, so however fast they
are switched they cannot flash more than about once a second. The assistant may not send `surf` (its command table says so).

### Curved surfaces

`stage/mapping/warp.py` (the model, no GL), `warp_render.py` (its lookup pictures), `stage/panel/mapping_warp.js` (the Curve card
and the points). The plan for everything that builds on it: `docs/MESH_WARPING_DESIGN.md`. Points live in the surface's own
square; the corners' homography places them, so a moved corner carries the curve and a flat grid equals the quad. Points
keep to the overscan; a move that would leave it, or reach behind the quad's horizon, is refused. Folds are allowed, drawn
without holes, and listed per surface in `geometry` (`folded`: [[column, row], ...], `crossing`: the outline runs over
itself). `reset` (Full frame) removes the grid. A mask stays in projector pixels and cuts the curved picture. In `span`
mode the grid bends the shared picture, and the span box still follows the corners. At most 16 curved surfaces per output.
The `grid` aid is redrawn, bent, over each curved surface; elsewhere it stays the projector's own straight grid.

`warp_layers.py` holds what goes beyond an even grid (lines anywhere, handles, fine offsets, pins, cut, input side: optional keys of
`warp`), `warp_edit.py` its commands, `stage/panel/mapping_layers.js` the Curve tools card. For such surfaces `geometry` also sends
where things lie on the projector (`lines`, `points`, `fine`, `pins`, `cut`, `cut_points`; `handles` for the selected surface;
`stretch` and `stretch_at` while `heat` is on), so the panel needs no second copy of that maths.

### The room look (`stage/mapping/room.py`, `nearfield.py`)

Light Stage draws by itself on the surfaces, made from the mapping's shapes: first of all lines that flow round the outlines. Its controls are
composition parameters, `comp/room_on` (0, the default: nothing is computed, compiled or drawn), `room_kind` (0 lines, 1 eyes: what `auto` walls show), `room_strength`, `room_speed`, `room_size`,
`room_width`, `room_fine`, `room_wave`, `room_hue`, `room_range`, `room_film`, `room_edge`, `room_music`, `room_from`, `room_count`, `room_blink`,
`room_watch`, `room_x`, `room_y`, `room_things`, `room_tint`, `room_walls`, `room_mix`: ranges and meanings
in `room.CONTROLS`, the one list the model, the panel (`room_words.js`), MIDI and the Assistant use. Unlike master and the macros a `set` of
them is an undo step. Which surface shows it is the surface's `look`; `auto` gives it to walls (a surface most of whose area does not lie on
others) and leaves the film on things.

It is a variant of the surface shader (`ROOM`), fed with one picture of distances to the outlines (half size, two channels: things, walls'
borders), worked out in a worker thread when a shape changes; until it is ready the surfaces show the film. It comes after the show's
picture, so `engine._room_frame` hands it what guards that picture: master, blackout (level 0), freeze (its clock stops, in every window) and,
while the flash limiter is in force, at most 2 bands a second past any spot and slow following of the music. The limiter itself does not see
it. The preview, recordings and Spout show the program picture without it. **Eyes**: the worker also packs whole eyes into each surface's own upright square, clear of what lies on it (`nearfield.places`, up to 12, the
biggest first; needs cv2), and the surface gets them as uniforms with the watched point (`State.watch`, one for the output) in the same square.
**Looks for things** (`room_things`, or a surface's `look`: `run`, `veins`, `scales`, `stripes`, `contours`, `fill`, `each`): `stage/mapping/ways.py` works out,
in the same worker and only when asked for, a half-size picture of each thing's inside (float32: the way from its lowest point through the thing, along and
across the leaf, the leaf's number); `thing_look` draws from it. Leaves are the wide parts left by a morphological opening, stems the rest. While
`room_things` is on, `room_walls` dims what walls show. Without cv2, or until the picture is ready, things show the film.
Another look joins with a value in `room.LOOKS` and a branch in
`room.GLSL`, and shares these controls. Lean Mode draws it without waves and fine lines, or not at all where post effects are off (`room_look` in `stage/lean/gate.py`).

### Hands that play with the room (`stage/mapping/handplay.py`, `touches.py`, `things.py`)

`comp/room_play` lets the drawn hands turn to the real things and touch them on the beat; the light there answers. With neon and with the block wall; it brings a pair of hands along.
Three parts that know little of each other:

- `things.py`: what lies in the picture, from the mapping alone: place, outline, nearest edge, the way along a leaf, upper edge, draw order, leaves of a plant, lookup by words. One
  `Finder` for all, `mapping.room.things`; it works beside the show. Kind (leaf, pot, table) and how dark a thing is are guesses from its name and form.
- `touches.py`: `Touch` (where, how, how hard, by whom) and `Answers` (`mapping.room.touches`): ripple, tremble, glow, sparks, print, pull, trail. It does not care who touched. Its GLSL
  displaces where neon looks its pattern up, so real lines bend and tremble, and moves the blocks. Nothing touched: one comparison a pixel.
- `handplay.py`: `ACTS`, each a function of the seconds since its first contact (knock, stroke, drum, press, pinch, draw, hold, throw), and `Player`, which chooses who, what, where and
  when. A reach begins early enough for the contact to fall on the beat; the hands take turns; phrases of 3 to 5 acts end in a rest.

**An arm, not a hand that is put somewhere** (`arm.py`). For every act the arm comes out of the wall at one place, reaches the thing with its fingertip in one curve, and goes back in. The arm is
built from the wall outwards: that place, a straight forearm that slides and swings, a wrist (50 degrees at most, 15 sideways), the hand. `solve` finds the posture that brings the fingertip to the
target exactly; there is one or there is none. `Player._root_for` looks for a place in a bare wall from which the act can be done as a person would, seen whole and in front of everything, and
`_rehearsed` tries the whole act in thought: posture, picture, other walls, haste. If nothing fits, another target, the other hand, or nothing. Hands that moved freely go into the wall first.
`tests/stage/anatomy.py` watches the drawn hands from outside in five rooms and says in how many frames they did what no person could.

**The print of a palm** is the drawn hand itself, taken at the moment it touches (`Touch.shape`, `Neon.stamped`), as soft light that fades.

**A person's own hands** (`Hands.live`) touch too: index and middle fingertip that come onto a thing, and a quick tap towards the wall. Hand play leaves a hand alone that `live` moves.

**Command** `hands_play`: `{on?: bool, things?: [names or ids; [] all], do?: action, at?: thing, when?: now|beat|bar|phrase, hand?: left|right}`. `do` asks for one act, soon. The chosen
things are kept in the mapping's file (`play_with`). `stage_hands_play` is the same for agents. Hand play is on trial: no pilot switches it on or asks for an act, and the assistant only when the operator does.

### The room in 3D (`stage/rig/roomfit.py`, `roomout.py`)

`roomfit.solve` takes scans from several webcam places. Every projector pixel is a ray, and all webcams that see its light must agree how far along it lands: a
bundle adjustment over two focal lengths, the projector's principal row, one bend per webcam, the webcams' poses and one depth per 24 px cell (eliminated in
each step; plain numpy). It starts from the lenses that make each view's epipolar geometry that of a real camera. `_doubt` leaves out parts of the picture in turn, which also
shows what the model cannot explain. It raises `TooLittle` for one view, one flat wall, or webcams under `APART` degrees apart. `measure` adds flat parts, square walls, points
and the words; `save` and `load` keep them as `room.json` and `points.npz`. `roomout` writes the GLB and the Blender script. A surface's source mode `place` shows the program
picture at the projector pixel's own place.

### Illusions on a measured room (`stage/mapping/illusions.py`, `sanctuary.py`, `illusion_room.py`; `stage/rig/space.py`)

Three Room looks, `room_kind` 8, 9 and 10 (the shader's looks 19 to 21), also sources of the grid (`gen:room_shadows`, `gen:room_sanctuary`, `gen:room_lamps`).

**Shadows of light** (`illusions.turned`). What the eye believes: the shadows of the real plants are alive and shine. Two lamps that nobody sees begin at the lens, where every shadow hides behind its own thing, and part slowly. Each has its own shadow map of the measured surface, with how much each spot belongs to
a plant beside the distance; what a lamp cannot reach because a plant stands before it is lit, all else is dark. Which spot of which leaf that is, is known, so the leaf's veins are in its shadow, and light climbs through them from the foot. The dark room is the point: the projector's own shadows cannot be seen
where there is no light for them to stop.

**Two lamps** (`illusions.settings`). What the eye believes: somebody carries two small lamps past the plant and the wall, a warm and a cool one. They go round on one oval, always on opposite sides, and are never together. Each lights a pool that falls off to black (`FALL`, beyond what distance does), as bright
over a far wall as over a near one; where the pools meet it is dark and not a mixture; its bulb hangs in the air as a white spot; what stands in a pool throws a crisp shadow that sweeps. The first version let both lamps start at the lens and mixed their light: on a real wall, by day, that was an even lilac wash
without a shadow. So the tests hold at every moment of the round: two pools far apart, almost nothing that is neither warm nor cool, at least 45 % dark, light that daylight on the wall does not drown, a shadow that moves.

**Sanctuary.** What the eye believes: the cloth is a door, and behind it lies a hall. For each pixel the ray from the viewer's seat through the real spot on the cloth is followed into nine arches. It is right from ONE place: with `room_seen` 0 the place the scan was made from, up to 1 the place set with `room_vx`, `room_vy`,
`room_vz`. It opens in the surface whose `role` is `cloth`. `room_sway` moves the view a little by itself, so that near and far part. Things whose outline is mapped, that are green and that the picture does not cut off are plants (`illusions.plants`, two at most): light runs up in their stems and veins (`room_plants`).
A leaf before the door stays dark, with a thin line of light on the cloth round it.

**The room.** `<state>/space.npz`, from `entheoloom rig space SCAN SCAN ... --use`: a form file (`forms.load` reads it) with, beside it, how each spot gives light back, the flat walls and the seat. Private, like the scans; it is never saved with a show. `illusion_room.Source` joins it with the map in a thread; until it is
ready, in Lean Mode, on other windows and without the file the film is shown, and the log says what is missing.

**What counts as good** is measured (`looking.py`, the tests): the share of dark, nothing burnt out, detail in three sizes, how much moves from one frame to the next. With the flash limiter on, the music moves both looks less.

### Room looks as layers (2026-12-23; built so far: steps 1 and 2)

**What a person gets.** Lines, eyes, the block wall, neon and the hands are also sources in the grid, beside films, models and scenes of figures: `gen:room_lines`, `gen:room_eyes`, `gen:room_blocks`, `gen:room_neon`, `gen:room_hands`. A cell holds one look with its own controls
(`clip/.../gen/<name>`, the names of the Room look without `room_`), so launching, columns, NEXT, drivers, MIDI, undo and saving work as for any clip, and several looks can be on at once. The hands are a source of their own, or they could never stand before a wall of blocks that hides the neon. The Room look
(`comp/room_...`) stays as it is and lies underneath.

**The picture it has to pass** (step 2): a film, over it neon, over that the brick wall, over that the hands. The film and the neon lines shine through the joints between the blocks and nowhere else, the hands stand before everything. As a test (pixels in a joint, on a block, on a hand) and as a picture of the real layout.

**Where they are drawn.** A film goes into the program picture and is then bent onto the surfaces. A room look belongs to the projector's own pixels, or its lines would miss the real edges. So it is drawn after the surfaces, over the finished picture, as scenes of figures are. Both are in ONE list, in the
grid's order from the bottom up: `room.over`, `Item(kind, source, much, blend, uid, layer)`, made by `room_layers.items` from the plan. `much` is layer, clip and transition; **master comes in once, in the output pass**, because every output has its owner. Blackout is held there as well. An error costs one item, not
the list. In Lean Mode looks are not drawn, figures are.

**The order that cannot be kept.** A film in a layer above a look lies below it, and an effect layer above a look works on the film alone. That is only without consequence when both layers are `add`: light upon light has no order. As soon as the look covers (blocks, the dark behind the hands), darkens or screens, or
the film does anything but add, the picture is another one than the grid shows. `room_layers.below` names these layers. The panel says it where it happens: a small mark on the cell, and in the strip of its layer "Lies under the room look in layer 2: films go onto the walls first." The live packet carries it (`mapping.below`).

**Transitions, freeze, flash limiter, edge blend.** A look has no edge to wipe along, so in every transition the old one goes as the new one comes (`_seen`). A freeze holds the list itself. The flash limiter works on the films and does not see what is laid over them; while it is on, a look comes, goes and changes its
strength by at most its whole range a second (`room_cells.CALM`). Looks are laid on before the edge blend. All block walls of a window share their programs (`blocks.programs`).

**Touches.** When a figure touches a real thing, one look answers with its light: the uppermost block wall or neon in the grid, else the Room look underneath, else none, and then the figures keep their own marks (`room_layers.answers`).

**Film and blocks.** The Room look's own wall hides everything. In a cell it is drawn with open joints (`joints` in `blocks.py`): they end at the wall, let through what lies below with a little shade (and about one block in seven is not there at all), and the blocks are cut to the walls, so that things before them keep their picture. With `multiply` what lies below lights the blocks. **Target** `on`: 0 everything, 1 the walls, 2 the things, 3 and more one surface.

**In steps, each a commit of its own:**

1. The list, figures move into it with nothing changed for them, the mark in the panel.
2. `gen:room_neon`, `gen:room_blocks`, `gen:room_hands` (`room_cells.py`: every playing cell has a state of its own: clock, sweeps, hands; the room, the viewer's place, the 3D model and the held gesture are the show's), each drawn into one texture and laid over (`laying.py`) with opacity and the blends alpha, add, screen, multiply. Master dims the light of a look and not what it hides. The picture above: `test_the_owners_picture...`.
3. `gen:room_lines`, `gen:room_eyes`, and `on`.
4. One depth: everything solid says how far it stands out from the wall on the way to the viewer (`facing.Space.nearness`: 1 the wall, 0 the viewer), so that a hand passes before one block and behind another. Figures are drawn into a target of several samples whose depth nobody can read afterwards; they would need
   it resolved. To be measured first.
5. Effects and masks of the layer on a room look, through the compositor's own chain.
6. **Films above a look, as the grid shows them.** What it takes: the grid is cut where films and looks alternate; every group of films above a look is rendered by itself, on black with its alpha kept (today the program picture has none that means anything after the last layer), carried onto the surfaces with that alpha, and
   laid over the looks below it. So for each such group one more pass of the compositor and one more surface pass, two more pictures in the program's size, a surface shader that hands alpha on (soft edges, cut-outs, borders), and the show's effects, soft highlights and the flash limiter moved behind the last group, or they would see
   only the lowest. Effect layers then work on their group and what lies below. One extra group a frame is probably what a small card can carry. The mark in the panel goes away where the order is kept.

**The drop** (`drop.py`, command `drop`, `{unit?, on?}`): the wall goes dark for the last two beats and bursts open on the next line. It draws nothing: it takes hold of how far the phrase is open (`Sweeps.act`), which neon and the blocks of a cell follow anyway; looks without a phrase follow with their brightness (`Drop.light`). It lets go
where the phrase is wide open by itself, so the change-over is not seen. Its time stands in a freeze, and a bar line that passed meanwhile is not made up for off the beat. Hands follow `Drop.come` (in, then out so that the fingers break through on the line). Hands that are only chosen get a cell in the dark, unseen, so that they have found
their place (`Hands.ready`), and are launched on the line: before that there is nothing to take back.

**Limits.** At most 4 room looks a frame; the upper ones stay (`room.left_out` knows the others; the panel does not say it yet). Looks and figures are on the main output only; preview and recordings do not have them. Without such a cell nothing of this is computed, compiled or
drawn. **Cost** on the graphics card at 1920 x 1080 (GTX 1650 Ti Max-Q, off screen, a measured room): film alone 0.9 ms, with neon 2.2, with the wall of blocks 3.9, with the hands 5.1. The frame time in the running program is not measured yet.

### Neon contours (`stage/mapping/neon.py`, `facing.py`, built 2026-12-23)

`room_kind` 6, the shader's look 17 (a surface's `look`: `neon`). Only the real outlines light up, in the dark. `Fields` works out, beside the show and once for a mapping, one picture at the
projector's size: for every pixel the distance to its part's outline (exact, not by whole pixels, so lines are even), the way along that outline counted both ways from its top (so patterns are
mirrored), the place along and across the part, and the part's number. `NEON_FS` draws nested lines, dashes, hexagon rosettes, rings or strands from it. `Sweeps` holds the choreography: a front runs
out on strong beats and switches each part to its next state (colour, dark, filled). With a measured form (`form.npz`; `stage/mapping/forms.py` comes with the organic-forms branch, without it `room_true` changes nothing) `room_true` says whether the drawn shapes or the form
win; `round_pieces` finds where a form is truly not flat. Cloths and things get more light (`room_lift`).

**Solid things** (a 3D model, the hands) are drawn into the real room: `facing.Space` holds the walls, the lens and the viewer's place; `Space.matrix(wall)` carries a point to the projector's pixel
that somebody at the viewer's place sees there, `nearness` says how far it stands out from the wall. They hide what lies behind them. **Which way things face** is one rule, in `facing.py`: at the
viewer's place, swinging `SWING` = 25 degrees at most to either side so that a face stays readable. A record beside a model (`<name>.json`: front, up, pose, swing) counts wherever that model
is drawn (`meshes.load_glb` asks for it). The live packet's `mapping.facing` says it in words; the Assistant and MCP pass it on.

**Hands** (`hands.py`): one sculpted skin (`hand.npz`, tools/sculpt_hand.py) that the graphics card bends with 17 matrices. The top of the file says how anything else tells a hand what to do
(`Hands.live`). No finger leaves the projected picture. `Hands.prepare` works out the next frame's places in a thread while the render thread waits for the card.

**Mudras** (`mudras.py`, docs/MUDRAS.md with the sources): the command `mudra` `{names, every}` makes the hands hold gestures, one after the other every so many bars; `[]` lets go.
`{save, pose}` keeps a pose of one's own (19 numbers), `{forget}` drops it; both are kept in `mapping.json`. Fingertips that should touch do: tools/solve_mudras.py works the joints out.

### The living wall (`stage/mapping/blocks.py`, `seen.py`)

A third `room_kind`. `blocks.Geometry` holds the walls as planes and the projector's lens, from `<state>/room3d.json` (`rig room --use`: no points, no webcam places). Two passes: `HEIGHT_FS` writes one texel a block, eased towards the shape (0.10 s up, 0.38 s
down, 1.2 s with the flash limiter); `PICTURE_FS` finds for each projector pixel the spot it lights and follows the ray from the VIEWER through that spot, cell by cell, then walks towards each lamp for the shadow. `Beat` turns kick, bass, snare and level into slow followers and
rings. The result is a texture that the surface pass shows for look 13, so cut-outs, margins, BLACKOUT, Master and FREEZE are the Room look's. Main output only; not in Lean Mode. `surf` op `wall`: `model` names the 3D model (kept in `mapping.json`), `hold` keeps the picture on the wall for `seen`.

`stage.rig.viewpoint.find` compares a photo with that picture (SIFT, a pose with unknown lens by RANSAC, then an even raster of small pieces) and gives the place, or `NoPlace`. `GET /api/room/seen`, `POST /api/room/seen/photo`. Source mode `seen` takes the program picture as a film from that
place: for a flat wall this is one exact 3 x 3 matrix (`blocks.film_matrix`), with the same camera that `roomout` gives to Blender.

### Looks on the true form (`stage/rig/form.py`, `quick.py`, `stage/mapping/forms.py`)

`room_kind` 3, 4, 5 and the surface looks `lamp`, `waves`, `crystals` (shader numbers 14 to 16). `form.lenses` takes `roomfit.solve`, or, with known lenses, five-point poses refined with `roomfit._Fit` (lenses held), so that one scan is enough.
`form.build` triangulates every photo pixel, takes medians per cell of 2 to 6 projector px, drops crumbs and large flat walls, numbers the pieces, fills gaps where nothing else was seen, and smooths 1 / depth by small planes that stop at steps. `<state>/form.npz`; its
layout, the texture and the meaning of missing cells are at the top of `forms.py` and are the interface for other looks. `forms.Source` reads it in a thread, again when it changes; without one it blows up the drawn outlines (a sheet pushed up evenly; its root is round).

Drawing: `shape` (this frame's form, at the form's size), then the look for the whole window, handed to `room_form` in the surface pass. `lamp` marches towards the lamp in the projector's own depth picture. `crystals` writes one texel a crystal (place, axis, height) and draws
them as instanced triangles with 4 samples; for the lamp each pixel asks the eight neighbours. Heights follow the slow loudness and not the kick: with the kick, the edges of tall crystals passed over the same spots 3.5 times a second. Measured at 1920 x 1080 on a GTX 1650 Ti, form over the whole picture: lamp 3.2 ms, waves 0.9, crystals 4.9.

**Neon in depth** (`room_kind` 7, the surface look `depth`, shader number 18; `relief.py`, `strokes.py`, `depthneon.py`, `depthsource.py`). `relief` makes height, facing, flow (the direction in which the facing changes least), steps and thickness from a form and
the room's walls, on the form's cells. `strokes` turns them and the mapping's outlines into one table of short pieces: rims, leaves (lines at constant shares of a long leaf's width; in a leaf with lobes the shortest ways from the stem to the rim), folds in three scales, height lines, and
threads whose own distance is the wall's and which are hidden where something is nearer. `depthneon` draws them as instanced capsules with MAX blending (tubes that cross do not add up), over nearly dark bodies, with three widths of glow. All clocks are phases from outside: `State.passed`
counts waves by the music's bars and does not jump when the clock does. The working out takes a minute of a core, so `depthsource.Source` starts a program of its own below normal priority and keeps the result in `<state>/depth_lines.npz` under a key of scan, outlines and version. It reads
`<state>/space.npz` first (with the walls), else `form.npz`, else it guesses.

`quick.careful` is `scan.scan` with a time limit; `quick.scan` is the one for a wind: `Steady` is a `Shooter` that never throws a photo away. 42 pictures: stripes with their inverse, white and black three times. `evened` finds each row's gain in the four waves from opposite waves adding up alike and
divides the bands out. `moved` is judged row by row against what the rest of the row does. `judge` gives the reasons for a NO; `rig form` then keeps the former `form.npz`. `sim_yard.Yard` is the simulated trunk, bush and rock.

**The `blocks` transition** (`stage/walltrans.py`, `blocks._Trans`, `render/wallover.py`). One `Run` for all layers, owned by the transport; its `phase` runs 0..1: every block has landed at `SWEEP` 0.30, the scenes change between `SWAP` 0.38 and 0.48,
the first block leaves at `BREAK` 0.50. Layers launched with it cross over behind the whole wall only (`_wall_mix`). A launch after the change turns the run round until the wall is whole again; the old clip again before it takes the wall off. The plan carries
`wall {phase, shows, soft, x, y, dir, room}`. `room` true: the output pass lays the wall over the mapped walls (`room_wall` in the surface shader; look 13's margin, `store.dark` and the master hold). Else the compositor lays it over the finished mix, before the
flash limiter. `Flights` gives each block its landing and leaving phase; those that sit in the wall are drawn by the ray walk (missing ones are marked -9 in the heights), those on their way are instanced boxes with the same `stone()`, so nothing changes at the
hand-over. Their shadows come from a depth picture of the first lamp. The texture is premultiplied: its alpha says how much of the scene is hidden or in shadow.

**A Room look as the next scene.** A look is a value, `{room_...: number, "model"?: name}` (`room.clean_look`; the place people sit at, `room_seen` and `room_v*`, is not part of it). A column carries one as its option `room` (`column_set`), so whatever launches the
column brings it along; the command `room_go` (`{look, unit?, transition?}`) launches one alone, behind the wall of blocks (8 beats) unless another transition is named. The transport decides when (`_apply_look`): behind the wall it goes on as `SWAP` begins, else within the length of
the transition. `State.change` dims the old look, the engine sets the controls at the darkest moment (no undo step, like the launch) and the new one comes up. Meanwhile the wall keeps what the controls said when it began (`State.wall`); it has a drawer and a
sampler of its own (`wallover`), so it lies over any look, and what it hides completely is not drawn.

**Ready-made wall looks** (`stage/mapping/wall_looks.py`; no graphics). One word sets the whole Room look: `eye`, `mandala`, `mandala_hands`, `sanctuary`, `off`. Each names EVERY control of the Room look, those it does not care about with their default, and lets go of a gesture the hands held; so the
result never depends on what was there before (hands, shape, pattern, looks on things, hands that play). Only the place people sit at is left alone. `wall_look {name, unit?, transition?}` is `room_go` with the look `{ready: name}`: it waits for its beat, the old look dims, the controls are set at the darkest moment
and the new one rises, over 4 beats (`walltrans.LOOK`). It dims, and does not come behind the wall of blocks like `room_go`, because that wall stops the picture for more than a second when it is first made; `transition` can still name it. Like every launch it is no undo step: a command of the model is one step for each
control, so an undo would bring back one of sixty. `{ready: name, room_...: number}` is a Room look like any other, so a column can carry it (`column_set`, `room`). `packet()["wall_look"]` says which one is on, by the numbers: "" once a person has moved a slider.

*Extra light.* A dark cloth needs more light than a white wall, and how much depends on the look. It is therefore part of the look: `room_cloth_light` and `room_rest_light`, 1 to 4, below 1 every surface as it was set. The renderer uses them instead of a surface's own `boost` as long as the look is seen on that
surface, in proportion to how far it is faded in (`SurfaceRenderer.light_of`), so it changes with the look and never jumps. A surface's own `boost` is not written to, by nobody: there is nothing to put back, nothing to lose in an undo, a crash or a saved map. While a ready look is on, the slider of the surface has
no effect; the two controls do. A surface that keeps the film keeps its light. With the flash limiter on there is no extra light at all, as before.

*Which surface is the cloth* (`is_cloth`): the one whose role is Cloth, said by a person or a scan. Where nobody has said anything (`auto`), the name decides, with the words the figures go by: cloth, curtain, blanket, tapestry, sheet. Any other role counts more than a name. No such surface: all get `room_rest_light`.
Sanctuary opens in the same surface. (The great eye and the cloth's thicker neon lines still go by the role alone.)

*Cueing.* `cue_look {name}` puts a look into the cue: nothing on the output changes, and it goes on with the next GO, alone or with the clips that are cued. `null` takes it out, CANCEL too, and so does cueing a whole scene afterwards; a column's own look gives way to one that was cued by itself. It is one of
`assistant.CUE_CMDS`, like `cue_column`. `wall_look` is not: `next_refusal` holds it back from whoever may only prepare. That is how the small local model reaches a look: when a surface is mapped, its text has one line a look, each a whole `cue_look` command, and the operator presses GO. While the picture check is red,
pilots and agents may neither start nor cue a look, except `off`.

*How well the small model does it* (`tools/eval/lookbench.py`; LFM3-VL 2B on the processor, Stage's own text, back end and check, the looks in three orders): 31 of 45 right on requests that were written down before the words were worked on, 34 of 36 on those they were worked on with. "Leave it" 9 of 9, ordinary
requests about a layer 6 of 6, hands 5 of 6, Sanctuary 5 of 6, Eye and Mandala 3 of 6 each. Weak: "take the look away" 0 of 6, it does nothing instead. About half a minute for an answer on a busy laptop. A wrong answer is a wrong cue, or an edit in NEXT: nothing is seen before GO.

*Their numbers.* Eye and Sanctuary are as they were found by eye on a real wall by day, a dark cloth with sun behind it. The mandala is not: there it was tried with strength 2, `room_lift` 1 and four times the light, and its lines were white. In drawings `room_lift` turned out to be what whitens; with 0, strength 1
and 2.5 the lines keep their colour. Not yet judged on a wall.

*Flashing*, measured off screen on a mapped real room: 30 s at 60 pictures a second, 120 bpm with a kick on every beat, the flash limiter off. A swing is a quarter of the picture going up or down by a tenth of full light within 0.2 s; more than 6 in any second is too much. The second number takes the same rule to
every window a third of the picture wide and high, where a single patch shows that the whole picture hides.

| Look | most in a second, whole picture | most in a second, worst window |
|---|---|---|
| Eye | 0 | 8: one blink of the great eye, down and up once in half a second |
| Mandala | 0 | 2 |
| Mandala with hands | 4 | 6 |
| Sanctuary | 0 | 0 |
| the same at strength 2, `room_lift` 1 and four times the light, and the hands play (`room_play` 1): no ready look | 1 (was 10) | 8 (was 14): the hand itself, passing over the bright cloth |

*Hands that play do not flash* (`touches.py`, `tests/stage/flash_rig.py`). It was the drumming: every tap on a wall, four a second, sent a train of rings through all its lines, so fast that each spot went light and dark seven times a second. What a large surface answers (`LARGE`, 4 % of the picture and more) is therefore calm
by design, whatever the flash limiter does: one answer at a time (`REST`), rings that pass a spot about once a second (`CRESTS`) and come up softly, the weaker the larger the surface is and the more extra light it has; a plucked line glides back instead of swinging; in the wall of blocks the wave runs slower. What touches
it in between lights up under the finger. A leaf or a pot answers every time and as fast as before. On a made-up room, everything at its brightest, 60 s at 120 and 174 bpm: 1 and 1 (were 7 and 9), in the worst third 6 and 5 (were 16 and 18); a drum roll 0 (was 10 and 12), on the blocks 0 (was 10). Hands that do not play
reach 6 in the worst third by themselves.
`State.raise_` (`surf` op `wall`, `rise`: `go` | `stop`; or `room_rise_again` alone) scales `room_depth` smoothly. Cost at 1920 x 1080 on a GTX 1650 Ti Max-Q with nothing else on the card: the wall 7 ms, the transition 9 ms at most. The second sample of a pixel is
taken only where the first ones differ from their neighbours.

### Fairies (`stage/mapping/fairies.py`, `fairy_draw.py`, `hiding.py`)

Small glowing figures that live behind the mapped things. They lie over whatever the surfaces show (`output_pass._fairies`, after the surface pass and before the edge blend), on the main window's output; preview, recordings and other windows do not have them. The controls are
`comp/fairy_...`; the command `fairy` (`{act, at?, to?, when?}`: peek, caught, cross, wave, land, sleep, whirl, hide, and for two chase, hands, whisper; things by name, number or words; now, beat, bar, 4bars, phrase) asks for one act, also while they are off: then one comes, does it, hides and is gone.

`hiding.py` is the trick and serves any drawing. `Cover`: for every output pixel the signed distance to the nearest edge of what hides (exact to a part of a pixel within 7 px of the drawn outline, nothing smoothed) and the number of that thing; worked out beside the show from `things.Things` when the mapping
changes. A shader includes `hiding.GLSL` and multiplies by `veil(front)`: nothing on a thing that hides, `fairy_edge` px (2) dark beside it, `front` the one thing the figure stands before. Beyond the surfaces nothing is drawn. `surface["fairy"]`: auto, behind, front, off.

`fairies.py`: `spots` are places along the edges with enough behind them to crouch and enough before them to fly out. The acts are functions of (u, where it was, where to, seed) without a clock, in half widths of the picture; `Life` strings them together, times them and lets the body follow on springs. `before`
changes only while the figure does not touch that thing, and a figure appears and goes only while it is covered. `Upright` turns each figure so that the viewer's place sees it upright (`facing.Space`). A new mapping: the hidden ones move unseen, the others make for a new place.

`fairy_draw.py`: a figure is 20 round limbs, 14 petals and 4 wings. The processor sends its joints; one small pass (`BONES`) bends them, the figure's shader draws them into the rectangle that holds it. Wings are drawn at five moments of a beat at once, so that they blur and do not flicker.
Where the viewer's place is known, they avoid looking out on the side on which a thing's shadow shows. Shadows are not measured.

### `GET /api/mapping?rev=N`

`{"unchanged": true}` when N is the current revision, else the whole mapping (rebuilt at most 10 times a second, so it can trail
the live key's `revision` by up to 0.1 s: refetch until they match):

```
{"revision": 41, "program": [1280, 720], "active": 0, "window": [1280, 800], "saved": "saved", "status": "loaded",
 "aids": {"grid": false, "outline": true, "surface_grid": false, "pattern": "none"},
 "outputs": [{"index": 0, "name": "main", "display": "BenQ MW632ST", "size": [1280, 800], "sel": 2, "undo": 3, "redo": 0,
              "surfaces": [<surface>, ...],
              "geometry": {"2": {"px", "pct", "angles", "edges", "rotation", "skew", "aspect", "keystone", "width", "height",
                                 "area", "center"}},                      readouts per surface id (degrees, px, %)
              "span_box": [x0, y0, w, h],
              "blend": {"left": {"width": 0.0, "gamma": 2.2, "lift": 0.0}, "right": {...}, "top": {...}, "bottom": {...}}}],
 "limits": {"max_surfaces": 64, "max_mask": 8, "max_feather": 200.0, "brightness": [0, 1], "opacity": [0, 1], "glow": [0, 1],
            "overscan": 0.5, "undo_depth": 20, "max_name": 40, "contents": [...], "sources": [...], "shapes": [...],
            "patterns": ["none", "black", "white"], "edges": ["left", "right", "top", "bottom"],
            "blend": {"width": [0, 4096], "gamma": [0.5, 4.0], "lift": [0, 0.25], "default": {...}},
            "aid_fade_s": {...}, "aid_hold_s": 0.2}}
```

`saved`: `saved`, `pending` (an edit is waiting for the autosave), `failed` (retrying: show it in warning colour), `off` (the
file could not be read at start: saving is off). `status`: `empty`, `loaded`, `quarantined`, `unreadable`.

### Live packet key `mapping`

`{revision, active, selected, grid, outline, surface_grid, pattern, outputs: [{name, size, surfaces: <count>, blend: <bool>}],
undo, redo, saved, path: "direct" | "mapped" | "fallback"}`, a few hundred bytes whatever the number of surfaces. When `revision`
differs from the last `GET /api/mapping`, fetch it again.

### Recommended tab layout (from the root panel's MAPPING tab, and what the real-wall tests taught)

Four cards, as in the root panel (`panel.html`, "MAPPING"), where they worked:

1. **Surfaces.** + ADD, DUPLICATE, DELETE (tap twice within 2.5 s), CLEAR ALL (tap twice; the root's FULL SCREEN), up / down
   (draw order). One row per surface: colour swatch, number and name, small tags (glow, part, span, mask), an ON / OFF eye; click
   selects, double-click renames. UNDO (with its count) / REDO, and the saved state as text. A calibration row: GRID, OUTLINES
   (+ SURFACE GRID), PATTERN: OFF / BLACK LEVEL / FIND EDGES. Hint text: "Each surface has its own colour and number. Later in the
   list = drawn on top. Everything outside the surfaces is black. No surfaces: the picture goes to the projector unmapped."
2. **Projector.** A canvas of the output at its aspect: surfaces as colour-tinted outlines, the selected quad with angle arcs and
   degrees (green at exactly 90.0), edge lengths, corner handles labelled TL TR BR BL, mask points as diamonds, the span box dashed.
   Drag a corner (a magnifier 8 x with the projector's pixel grid while dragging; Shift = 1/8 speed; SNAP to other corners, the frame
   corners, edges and centre lines and whole pixels, Alt switches it off for one drag); drag inside a surface to move it (`shift`).
   A readout line: tilt, skew, aspect, keystone, size, share of the frame. Arrow keys nudge the selected point by the step (1 / 4 /
   16 px), Shift + arrow 0.1 px, Ctrl+Z / Ctrl+Y.
3. **Selected surface.** Name; a table of corners (x, y px, % of the frame, typed angle), edge lengths (typed), tilt (typed), the
   selected mask point; SQUARE IT UP, LEVEL, FULL FRAME (tap twice); a d-pad that repeats while held (first repeat after 380 ms, then
   every 90 ms) with the step; Shows: PICTURE / EDGE GLOW / COLOUR / BLACK; Picture source: WHOLE FRAME / SPANNED / OWN PART (+ x y w
   h in %); sliders Opacity, Brightness (0..1), Edge glow, Soft edge (px); 12 colour swatches; Shape: MASK, + POINT, - POINT.
4. **Edge blend** (new in Stage): per edge a width (px), gamma and lift, with the hint "two projectors: set the overlap width on the
   facing edges of both; test on one projector by setting one edge; use BLACK LEVEL to match the lift".

Carry these over from the root panel: edits are applied on the canvas at once and sent as commands (the panel keeps its own copy
while a drag or a typed field is in progress and takes the engine's state again afterwards); one gesture id per drag and per
key-repeat run (the same key within 0.8 s keeps it); commands at most 30 a second during a drag; destructive buttons arm on the
first tap.

Leave out (they belong to the root program): per-surface layers (LayerHub, GIVE EVERY SURFACE A DIFFERENT LOOK), MOUSE ON
PROJECTOR, NEXT TEXTURE / NEXT CLIP, SAVE (Stage autosaves), and the AUTO MAP card (not ported).

Lessons from the real-wall tests (`docs/IMPROVEMENTS.md`, 2026-11-26), to put in hints and defaults:

- **Balance surfaces by material.** Under locked camera exposure the root needed drywall about 0.65 to 0.75, wood 0.8 to 2.0, dark
  cloth and foliage 1.0 to 2.0. Stage caps brightness at 1.0 (a gain above 1 would let mapping amplify flicker past the limiter); a surface's
  `boost` (1 to 4, default 1: `1 - (1 - c) ** boost`) lifts a dark one instead and is not used while the flash limiter is in force. Else
  keep the ratios instead: the darkest material at 1.0, white drywall around 0.35. Say so next to the slider. Never judge
  brightness under auto exposure.
- **The edge glow reads as a hard white wireframe even at 0.05 to 0.1 and doubles up on shared seams** (backlog E4): keep it at 0
  by default and out of the way.
- **Start each surface with one clean, high-contrast picture**, get placement and brightness right first, and match each surface's
  OWN PART crop to the real surface's shape.
- Asked for and not built: per-surface contrast / gamma and a brightness gradient for unevenly lit angled surfaces.

## Several output windows (two or three projectors; built 2026-12-06)

`stage/mapping/multiout.py` (pure: the setting, the commands, the span geometry, display assignment and parking),
`stage/mapping/output_pass.py` (`OutputView`: one window's share of the output stage), `stage/extra_outputs.py` (the extra
windows on the render thread), wired in `stage/app.py`. Tests: `tests/stage/test_stage_multiout.py`, `test_stage_multiout_gl.py`
(two and three hidden windows sharing objects, read back), `test_stage_outputs_app.py` (the manager with fakes, and the whole
program in this process with two hidden windows).

### How it draws

- Each extra window is `glfw.create_window(..., share=<main window>)` with its own moderngl context. Textures, buffers and programs
  are shared; framebuffers and vertex arrays are per context, so each window has its own `OutputView` (surface pass, blend and aids
  programs and VAOs) over the main window's program texture (wrapped with `ctx.external_texture`, never deleted by the view).
- With at least one extra window open the compositor renders the program picture ONCE per frame into the program target (whether
  or not the main window is visible), drops a GPU fence (`glFenceSync` + `glFlush`), and the main window draws its output. The
  recorder and the monitors take the compositor's final pass as before, so they still get the unmapped program once. Then each
  extra window: make its context current, `glWaitSync` on the fence (a GPU wait, the CPU never stalls), draw its output, its help
  overlay, swap with `swap_interval(0)`. The main window is made current again and swaps last, the only one that waits for vsync.
- Window k shows mapping output k (created in `mapping.json` on first use, named from the setting). With one window the old rule
  stays (the output whose `display` names the window's display, else the first) and the main window's picture is exactly as
  before (the direct path, bit for bit). With several windows every window samples the program texture, also an output with no
  surfaces and no blend (it shows the whole picture stretched: path `stretch`).
- The flash limiter gets one weights row per output (`coverage.output_weights`, shape (outputs, 576)) and engages when the
  weighted share of ANY row reaches 25 %: each projector is a region of its own, so a flash that fills a quarter of one projector
  engages it even when it is a small part of the whole wall (tested: 16 % of a spanned program is 31 % of the left projector).
  With one window nothing changes (1-D weights or none).
- Freeze: the compositor is skipped and every window keeps drawing from the program texture as it is, so all outputs hold the same
  picture. Blackout darkens the program, so it covers every window. Keys (B F Space ... Ctrl+R) work in every window through the
  same handlers; H shows the key list in the window where it was pressed. An extra window ignores its close button (only the main
  window's ends the program).
- Hot-plug: a full screen extra window parks (not floating, iconified) when its display goes and comes back, moved and resized,
  when it returns. Displays are assigned to windows jointly (`multiout.parking_actions`): the very same display (name, size,
  place) first, then the same name and size nearest its old place, never one display for two windows, never the main window's.
  So two projectors of the same model each keep their own window, and unplugging one parks only its window. A full screen extra
  output whose display is not connected at start opens parked and comes up when it is plugged in.
- Cost per extra output at 1280 x 800 (GTX 1650 Ti, hidden windows, one cropped full-frame surface with an edge blend, context
  switch and fence wait included, swap not included): about 0.35 to 0.7 ms a frame (`test_cost_of_an_extra_output_at_1280x800`).

### Setting, commands, live packet

`settings.json` key `outputs` (absent = one output, as before): a list of 1..3 `{name, display, mode, size}`; entry 0 is the main
window, entries 1 and 2 the extra windows. `name` 1..40 characters (default "main", "output 2", "output 3"); `display` a display
index (0..15), a display name, or null; `mode` `fullscreen` (borderless and floating on that display) or `windowed` (default);
`size` [w, h] (160..7680 x 90..4320) or null (1280 x 720 for a window). Entry 0's `display` and `mode` apply when set and neither
`--monitor` nor `--windowed` is given; null keeps the old behaviour (the remembered window and display). An extra full screen output
with no display goes to the display with its own number (output 2 on display 1, output 3 on display 2). `program_size` [w, h] is
used when `--program-size` is not given on the command line. A hidden (`--hidden`) run opens every window hidden and unfocused,
never full screen.

Commands (engine queue; a bad one is rejected into `errors`, nothing changes):

| cmd | fields | effect |
|---|---|---|
| `output_add` | `name?`, `display?`, `mode?`, `size?` | adds an output (at most 3); a window opens at once |
| `output_remove` | `index` (1..2) | closes that window at once and removes that output's mapping too (the outputs after it move down with their surfaces); output 0 (the main window) cannot be removed |
| `output_set` | `index` and at least one of `name`, `display`, `mode`, `size` | an extra window is closed and reopened at once; for output 0 only `name` is live, the rest waits for the next start |
| `output_span` | `overlap` (number), `unit?` `px` (default) or `pct` (of a projector's width, 0..50), `outputs?` 2..3 (default the number configured, at least 2), `program_size?` `"auto"` (default) or [w, h] or null (leave it) | the span helper, below |
| `output_place` | `op`: `look`, `identify`, `try` (with `display`: a number, or null for a window), `keep`, `back` | moves the main window while Stage runs, as a trial (`stage/placement.py`), below |

`output_place` `try` puts the main window full screen on a display (or back in a window) at once, and it goes back by itself after
20 s unless `keep` comes; `back` does so at once. Only `keep` is remembered, in the `monitor` setting and, when there is an `outputs`
setting, in its entry 0. `identify` starts `python -m stage.identify`, a process of its own that shows a number in the middle of
every screen for 4 s without taking the focus; it is refused in BLACKOUT, and a BLACKOUT ends it at once. `look` notes which screen the panel's browser window is on, when that window is in front (Windows only). A display
an extra output uses is refused. The live key `outputs` gains `place`: null, or `{displays: [{index, name, w, h, x, y}], on: index or
null (a window), panel: index or null, trying: null or {display, left_s}, went_back: null or the display of a trial that ran out
(-1: the window), identifying}`.

Every accepted command sets the live notice `{seq, msg, effect: "live" | "next_start", index}`; `effect` says whether it took
effect now. Without a running app that can open windows (tests, a failed mapping start) every change says `next_start`.

The span helper: N projectors side by side showing one wide picture, each pair overlapping by `overlap` pixels of each projector.
Wall width W = sum of the widths - (N - 1) * overlap. Output i gets ONE full-frame surface ("Span i") whose source is `rect`
[x_i / W, 0, w_i / W, 1] with x_i = sum of (w_j - overlap) for j < i, and an edge blend of `overlap` px on its shared edges (gamma
2.2, lift 0; the other edges' bands cleared): the overlap strip shows the same part of the picture on both projectors and the two
ramps add up to one. Missing outputs are added (full screen). One mapping undo step per output. `program_size: "auto"` saves a
program size with the wall's aspect at 720 lines (two 1280 x 800 with 10 % overlap: 2188 x 720; two 1280 x 720 with none:
2560 x 720). The program size takes effect at the next start (the notice says so and names both sizes); everything else is live.

Live packet `outputs`:

```
{"config": [{name, display, mode, size}],             the outputs in use (the setting, or the one default)
 "windows": [{index, name, open, parked, size: [w, h], display, mode, path}],   path: direct | mapped | stretch | fallback | skip | null
 "max": 3,
 "program": {"current": [w, h], "saved": [w, h] | null, "restart": bool},       restart: a saved size waits for the next start
 "notice": null | {seq, msg, effect: "live" | "next_start", index}}
```

The live key `mapping` gains `windows: [{window, output, size}]` (window k shows output k). `windows` is empty with one window.
The assistant may not send any output command.

### Not verified on real hardware (one display here)

Everything above ran with hidden windows on one display. Not verified: full screen placement of an extra window on a real second
and third display; that only the main window waits for vsync with two real displays (tearing or judder on the extra projector if
the two displays run at different refresh rates: the loop runs at the main display's rate); parking and return of an extra window
on a real unplug; two projectors of the same model telling their windows apart after Windows renumbers the displays; the edge blend
across a real overlap (gamma, lift and the overlap width against the real throw); keys and the help overlay in an extra window that
really has the focus; the cost of real swaps on two displays. A five-minute checklist for the owner is in the final report of the
change and here:

1. Connect both projectors, set Windows to "Extend". Start `python -m stage --monitor 1`; in the panel send
   `{"cmd": "output_span", "overlap": 10, "unit": "pct"}`. Restart Stage (the notice asks for it, for the wide program size).
2. Projector 2 shows a borderless window; both show one picture. Turn on GRID (`surf grid on`): the grid's lines must run straight
   from one projector into the other. Adjust the projectors (or `output_span` with another overlap) until the overlap strip
   lines up.
3. Pattern WHITE: the overlap strip must not be brighter than the rest; if it is, raise `gamma` on both shared edges
   (`surf blend edge=right output=0 gamma=...`, `edge=left output=1`); pattern BLACK: match the black with `lift`.
4. Play a clip: no tear line or stutter on projector 2. Press B, F and H with the mouse on each projector's window: blackout and
   freeze cover both; H shows the list only on the window you pressed it in.
5. Unplug projector 2's cable: only its window parks (the console says so); plug it back: it returns on its own display. Do the
   same with projector 1's.

## OSC in and out (`stage/osc.py`, built 2026-12-06)

Standard library only; OSC 1.0 messages and bundles are encoded and decoded in the module (tested against the specification's
example byte strings). Bundles are flattened in order and applied as they arrive (time tags are ignored). Indexes (deck, layer,
column) count from 0, as everywhere in the engine. A trigger address fires on a message with no argument or a non-zero first
argument; 0 is a button release (TouchOSC and most surfaces send 1 on press and 0 on release) and is ignored.

**OSC in** (off by default; `--osc-in PORT` for one run, not saved; or the setting). It binds 127.0.0.1 unless `in_host` says
otherwise (0.0.0.0 = every interface: anyone on the network can drive the show, and a line says so). A thread owns the socket,
decodes, maps addresses to the engine's own commands and hands them to `engine.submit`, so every engine rule applies and nothing
runs on the render thread. Malformed packets and unknown addresses are counted (`dropped`) and dropped. `/stage/set/...` values are
coalesced per path (the latest wins, flushed at most 60 times a second) and every command passes a token bucket (500 a second, 200
at once; the rest is counted in `limited`).

| address | arguments | engine command |
|---|---|---|
| `/stage/set/<control path>` | one number, or T / F | `set {path, value}`, e.g. `/stage/set/layer/2/opacity 0.5` |
| `/stage/go` | none, a unit word, or 1 / 0 | `go` (`unit` when given: now, beat, bar, 4bars, phrase) |
| `/stage/cancel` | trigger | `cancel` |
| `/stage/cue/column` | `n` [`deck`] | `cue_column {deck: deck or the current deck, column: n}` |
| `/stage/cue/column/<n>` | trigger | the same, for buttons |
| `/stage/launch/<deck>/<layer>/<column>` | trigger, or a unit word | `launch_cell` |
| `/stage/tap` | trigger | `tap` |
| `/stage/resync` | trigger | `resync` |
| `/stage/blackout` | 1 / 0, T / F, or none (toggle) | `blackout {op: on | off | toggle}` |
| `/stage/freeze` | 1 / 0, T / F, or none (toggle) | `freeze {op: on | off | toggle}` |
| `/stage/bpm` | one number | `bpm {value}` |

**OSC out** (off by default; `out_host`, `out_port`, `out_rate` 1..60 bundles a second, default 30). A thread reads the live packet
and sends one bundle per tick:

| address | when | value |
|---|---|---|
| `/stage/beat` | once per new beat | int, the beat number from 0 |
| `/stage/bar` | once per new bar (4 beats) | int, the bar number from 0 |
| `/stage/clock/beat`, `/stage/clock/beat_phase`, `/stage/clock/bar_phase`, `/stage/clock/bpm` | every bundle | float |
| `/stage/audio/level`, `low`, `mid`, `high`, `kick`, `snare`, `hat` | every bundle | float 0..1 |
| `/stage/audio/bands` | every bundle | 8 floats, 40 Hz to 16 kHz |
| `/stage/layer/<i>/opacity` | every bundle | float, each layer's opacity fader |
| `/stage/master` | every bundle | float, the master fader |

Setting `osc` in `settings.json`: `{in_enabled: false, in_host: "127.0.0.1", in_port: 9000, out_enabled: false, out_host:
"127.0.0.1", out_port: 9001, out_rate: 30}` (a bad value falls back to its default). Command `{"cmd": "osc_settings", <any of those
keys>}`: validated all together (a bad or unknown key changes nothing and is rejected into `errors`), saved, and applied at once
(sockets and threads restarted as needed). The assistant may not send it.

Live packet `osc`:

```
{"enabled": bool,                                         in or out is on
 "in":  {enabled, host, port, listening, received, dropped, limited, last_address, error},
 "out": {enabled, host, port, rate, sending, sent, error}}
```

`received` counts messages (a bundle counts each message in it, a packet that does not decode counts once), `dropped` the
malformed and unknown ones, `error` is text (a busy port) or null.

## Lights (`stage/lights/`, built 2026-12-21)

DMX fixtures over Art-Net 4 (ArtDmx) or sACN (ANSI E1.31). Own implementation, standard library and numpy: both packets are a
fixed header before 512 bytes, so a dependency would cost more than it saves. Off by default; not attached at all in offline
renders.

| module | what |
|---|---|
| `protocol.py` | the two packets, built and strictly parsed |
| `patch.py` | fixtures and settings from untrusted input, footprints, overlap and range checks, the next free channels |
| `look.py` | colours and levels in linear light, smoothing, the light limiter, channel bytes |
| `sender.py` | sockets, sequence numbers, keep-alive (three repeats, then every 0.9 s), blackout frames, stream termination |
| `inlet.py` | a desk's Art-Net input to engine commands |
| `__init__.py` | `LightsControl`: the command, the packet, undo, saving, the thread |
| `render/lightsample.py` | the picture's 80 x 45 colour grid |

**Threads.** The render thread stores references (signals, master, dark, frozen, limiter) and, at most `rate` times a second,
runs the final pass into 640 x 360, averages 8 x 8 blocks in linear light into 80 x 45 and starts a fenced readback; it never waits.
One `stage-lights` thread works everything out and sends. It runs only while the output is on or the preview was asked for in the
last 3 s; otherwise there is no thread, no socket and no GPU object.

**Order.** colour (average, strongest hue, pixels along a line or area, made `vivid`, or a fixed colour) -> smoothing -> level and its driver ->
Stage master; held by a freeze; -> lights master -> limiter -> blackout. The picture is sampled before the master, so the master
and blackout act at once and not through the smoothing. (While the output limiter holds AND the master is below full, the lights
come out a little darker than the picture: the held picture already has the master in it.) Faders are perceptual: x ** 2.2 of the
light. `response` `curved` undoes that for fixtures with their own dimming curve.

**The light limiter** acts only while the flash limiter is in force. It uses the same counters (`flashlimit.FlashCounter`), one per
light; a light that flashes too fast is held near its average, moving at most `HOLD_RATE`, until calm for `RELEASE_S`. Strobe
channels are 0 meanwhile.

**Where packets go.** `unicast` to one IPv4 address (names are not looked up), without the broadcast right on the socket.
`broadcast` (Art-Net only) and `multicast` (sACN only, 239.255.hi.lo, TTL 1) must be chosen; changing the protocol goes back to
`unicast`. Differences from the specifications, on purpose: the source port is whatever the system gives (Art-Net asks for 6454,
which would stop another Art-Net program on this computer), there is no ArtPoll and no sACN universe discovery (nothing is sent
that was not asked for), and no ArtSync.

Command `lights`:

| op | fields |
|---|---|
| `set` | `enabled`, `protocol` artnet / sacn, `mode`, `host`, `broadcast`, `port` (0 = the standard one), `bind`, `rate` 1..40, `response` linear / curved, `priority` 0..200, `master` 0..1 |
| `blackout` | `on` (none: toggle); never saved |
| `add` | `type` dimmer, rgb, rgbw, par, strip, matrix, custom; `count`; any fixture field |
| `edit`, `remove` | `id`; for `edit` any fixture field (`stage/lights/patch.py`). `by` takes any driver but `clip` and `transition` |
| `undo`, `redo` | the patch |
| `input` | `enabled`, `host`, `port`, `universe`, `maps` [{`channel`, `to`}] |

Refusals change nothing and go to `errors`. The assistant and agents may not send it. Setting `lights` in `settings.json`.
`--lights on|off` for one run, not saved.

Live packet `lights`: `{on, protocol, mode, host, master, blackout, fixtures, rev, sent, error, input: {enabled, listening,
received, dropped, source, error}}`, null when not attached. `GET /api/lights`: the patch, settings and this computer's addresses;
`GET /api/lights/preview`: per fixture `rgb` (hex, screen colours) and `dmx` (its channel values); asking keeps the preview alive.


## Ableton Link

`stage/ableton_link.py` (`LinkControl`: switch, setting, words) and `stage/clock.py` (`LinkBridge`: the thread that owns the library;
`Clock._follow_link`: what the beat does). Off by default: joining is visible to other people and the tempo is everybody's.

- **Library**: `LinkPython-extern` 1.3.0 (Ableton Link, GPL-2.0-or-later). Before that the code was written for `aalink` 0.2.3. Both have
  Windows wheels for Python 3.11 and are maintained. LinkPython-extern gives tempo, beat, peers and start / stop from ONE capture at a
  time the caller names, runs no thread of its own beside Link's and needs no asyncio loop; aalink polls every millisecond on an extra
  thread, and the asyncio loop we would have to pass it is a deprecated argument.
- Setting `link`: `{enabled: false, start_stop: false}`. Command `{"cmd": "link", enabled?, start_stop?}` or `{"cmd": "link", "op": "toggle" | "bar1"}`;
  MIDI action `link` (toggle). `--link on|off` is for one run. Nothing is imported and no socket is open while it is off; switching off
  closes the sockets and keeps the idle library object (taking it down holds Python for 5 to 40 ms, so that happens only at exit).
  `Engine.link.start()` is called by the app only: offline renders, tests and the dev server never join.
- Live packet `link`: `{enabled, start_stop, state: off | missing | starting | error | alone | together, peers, tempo, in_time, nudge_ms, leads: link | midi | stage,
  text, notice: {n, text}}`. `text` is the sentence every page shows.
- **The show never jumps.** `beat` always runs forward and `epoch` stays, on joining, leaving, a tempo change and a bar moved by somebody
  else. With others there, Stage takes the tempo at once and slides (at most 25 % faster or slower) to the nearest place where the bars
  meet: half a bar takes 8 beats at most. The step between two frames is Link's own time, not `now` (15.6 ms steps on Windows).
- **Alone, Stage leads**: its beat runs on as ever and the session's bar is moved to it, so whoever joins finds it. In the first 3 seconds
  nothing is written: the library finds others within milliseconds, and a write already on its way then put Stage's tempo on a session
  that was there first (seen in about one of five joins before this rule, in none of 24 after).
- **Gestures with others there.** Shared: `bpm`, `half`, `double`, and TAP from the 4th tap on (no rough first guesses for everybody).
  Local: TAP does not move the beat; `resync` starts the phrase at the session's nearest bar line and takes a nudge back (epoch + 1);
  `nudge` keeps Stage beside the others; `tempo_pause` holds Stage's beat, `tempo_resume` slides back in. Only `op: bar1` moves everybody's bar
  (Link's `forceBeatAtTime`); the panel asks first. Everything Stage does otherwise uses `requestBeatAtTime`, which moves nobody.
- **Start and stop** (`start_stop`): only a CHANGE counts, so joining a session that stands still stops nothing. Stage only follows. A hold that
  came from the session ends when the others are gone; one by hand stays.
- **Who may**: `link` is refused from every AI and automatic source. The Full show and the demo pilot may not change a shared tempo. For the
  Assistant and MCP agents a tempo command needs live control, as before (`assistant.next_refusal`).
- A tempo change is shown at once and kept until Link's reading has it (at most 0.5 s), so the number does not flicker.
- **Measured** with `tools/link_check.py` (the engine at 60 frames a second and a second process, one computer, compared at the same moment of
  Link's clock): over 130 s the beats were 0.003 ms apart (median), 0.004 ms at worst. After a tempo change from either side both had it within
  50 ms, and single frames were up to 11 ms apart in that moment. No leap of Stage's beat. This says nothing about a real network, where Link itself measures
  the delay between computers, nor about the delay of projectors and loudspeakers.

## Spout output

`stage/spout_out.py`: Stage's own picture as a Spout sender for other programs on the same Windows PC. Off by default.

- Setting `spout_out` in `settings.json`: `{enabled: false, name: "EntheoLoom Stage", picture: "program"}` (a bad value falls back
  to its default). Command `{"cmd": "spout_out", enabled?, name?, picture?}`: checked as a whole, saved, applied at the next frame, and
  also "try again now" after a failure. The assistant and MCP agents may not send it. `--spout-out on|off` and `--spout-name NAME` are for one run.
- Live packet `spout_out`: `{enabled, name, picture, state: off | starting | sending | error | unavailable, sent_as, size, message}`.
  `error` is retried by itself (2 s); `unavailable` (no library, not Windows, a card that cannot share, Lean Mode) waits for a command.
- `picture: "program"`: the compositor's `final_output` drawn once more at the program size, or, when the mapped or several-windows path
  ran, the program texture itself. In the direct path a window of another shape is fitted whole on black; a window smaller than
  the program picture (same shape) makes `MappingOutput.want_program` true, so the program is drawn at its full size and scaled to the window.
  `picture: "mapped"`: a copy of the main window's back buffer, before the key list and the QR code; its size is the window's.
- Taken after the output stage, so master, BLACKOUT and the flash limiter are in it. FREEZE: the last picture is sent again. A minimised
  window: the loop goes on drawing, into a target of its own.
- GPU only: `setAutoShare(False)` rules out Spout's copy through system memory. The library is imported on its own thread. A receiver
  that keeps the shared texture locked costs up to 67 ms a send: after three such sends the output pauses for 2 s, doubling to 30 s.
- Feedback: `is_own_sender(name)` keeps this Stage's sender out of `list_sources`, and a cell that names it is a failed source.
- A name already in use gets a number (`sent_as`).

## Live sources, GO and the launch unit (wired 2026-12-06)

**Live sources** (`stage/sources/`, wired in `stage/app.py`). A Spout sender or a camera sits in a grid cell like a clip, with the
id `live:spout:<sender name>` or `live:camera:<index or name>` (at most 64 characters in all).

- The compositor and the rest of the pipeline get `SourceCache(ClipCache(...), ctx)`; ids that start with `live:` go to a source, the
  rest to the clip cache. `resolve_path` returns a live id itself (never a library lookup). A live id is never added to
  `engine.clip_paths` and never looked up in the library (`request_path`, `refresh_paths`, show load and `slot_set` all skip it).
- Command `{"cmd": "slot_from_source", deck, layer, column, source_id}`: `submit` (the HTTP thread) parses the id with
  `stage.sources.parse` and rewrites the command into a `slot_set` whose clip is `clip_dict(source_id)`; `g`, `target` and `adjust` carry
  over. An id that does not parse stays a `slot_from_source` and is rejected on the render thread with the parser's reason (the errors
  list names it `slot_from_source`). The assistant may use it only for an id `engine.list_sources()` reports now (Spout senders; it never
  probes cameras) and only when that row is `ok`.
- `GET /api/sources` -> `{"sources": [{id, name, kind: "spout" | "camera", size: [w, h], ok, reason?}]}`. The default lists Spout
  senders only (a shared-memory read, no device is opened). `?cameras=1` adds the cameras: probing opens each device (seconds, and it
  lights the camera LED), so it runs at most once every 30 s (the package's cache) and one listing at a time; a camera a running source
  already holds is listed as ok with size [0, 0]. `id` is null and `reason` says why for a sender whose name cannot be an id (too long,
  control characters); `reason` is also given for a sender that has no picture yet. Computed on the HTTP thread, never the render thread.
- Health (`live.health`) gains `live_sources`: one `info()` dict per open source, `{id, kind, size, mode, frames_received, service_ms,
  state: loading | ready | failed, error, warning, detail, frames_ready, retries, retry_in}`, at most 8.
- Fallback loop: a live draw with no frame yet (state loading, or never asked) is skipped like a loading clip: not replaced, not an
  issue. A camera that never opened counts as failed after two tries (`camera not found, retrying`; it keeps retrying), so the fallback
  takes over. A source refused only because 8 are open is asked again once there is room. A failed source is listed in `clip_issues` with a reason (`sender not found`, `camera lost`, else `live source failed: ...`) and
  is replaced by the fallback clip when one is set, like a clip whose file is gone.

**GO and a held timeline section.** `go` launches what is cued (if anything) and also releases a held section when the timeline is
playing and holding. `tl_hold_release` stays. A GO sent when nothing is holding does nothing to the timeline, and nothing is remembered
for a hold met later.

**Launch unit.** Persisted engine setting `launch_unit` (any of `stage.clock.LAUNCH_UNITS`, default `bar`, in `settings.json`;
clip and column overrides: see "Clip and layer launch options"). Set with
`{"cmd": "settings", "launch_unit": "phrase"}` (`fallback_clip` may be in the same command; everything is validated before anything is
applied), read in the live packet as `settings: {fallback_clip, launch_unit}`. A `go`, `launch_cell` or `stop_layer` that carries no `unit`
uses it; one that carries a `unit` keeps its own. The output window's Space key now sends `go` with no unit (Enter still sends
`unit: "now"`). MIDI: the `launch_unit` setting of `midi_settings` also accepts `"panel"` ("follow panel"): the launch actions then send no
unit and the engine's setting decides; the default stays `"bar"`. The panel should send the settings command when its selector changes.

## Clip and layer launch options (built 2026-12-06)

Measured against Resolume Arena 7.29 (`research/resolume_blackbox_study_2026-12-06.md` sections 2 to 6,
`research/resolume_7_29_vs_stage_2026-12-06.md`). Stage copies Arena where the behaviour is useful and keeps its own design
where it is better (beat-locked transitions by default, cue then GO, every control drivable, LIVE / NEXT, scoped undo).
Tests: `tests/stage/test_stage_launch_options.py`. Every new field is validated in `model.py` (an unknown value is refused
with a message naming it), saved in the show file (a file without it loads the default, so old shows load unchanged),
undoable with its owner (slot, layer or column), staged by NEXT like the other options of its owner, and present in
`/api/structure` (it is part of `Composition.to_json()`).

### 1. Play modes (`slot_opts {deck, layer, column, play}`)

`play`: `loop` (default) | `bounce` | `random` | `once_clear` | `once_hold`. The slot's `direction` still says which way the
playhead starts (`backward` starts at the last frame); the old `direction: "bounce"` still means bounce when `play` is `loop`.
For a beat-synced clip the loop length is the clip's beats times the sync factor (half 2, double 0.5) divided by the rate
(section 5), counted on the beat clock, so:

- `loop`: as before; the loop restarts exactly on its beat.
- `bounce`: a triangle; each leg is one loop length (a 4 beat clip goes forward over 4 beats, back over the next 4), so the
  turnarounds land on the beat. (Arena: 2 s per leg for a 2 s clip.)
- `random`: plays normally until a loop boundary; at each boundary the playhead jumps by a whole number of clip beats (one
  of `round(beats)` places, at least one), chosen by a hash of the transport's seed, the slot uid and the loop number, so the
  jumps are repeatable for a seed and the picture stays on the beat grid. Arena jumps more often (about every half loop);
  Stage jumps only on loop boundaries so a jump is always a downbeat.
- `once_hold`: plays one loop and holds the frame it ended on (the last frame forward, the first backward); the layer keeps
  playing it. A `restart` onset action, or relaunching the cell, plays it again.
- `once_clear`: plays one loop, then the layer clears through the layer's transition (never the clip's own one), on the frame
  the loop ends (a synced clip ends on its beat).

Composition: speed and onset actions move the playhead as before (a once clip is finished when one loop length has been played
in either direction); a resync realigns `loop`, `bounce` and `random` clips to the clock, and leaves a once clip where it is (what
it has played does not change). Free clips do the same in seconds. The preview shows once clips holding their last frame.

### 2. Launch units and overrides

One list for the whole program, `stage.clock.LAUNCH_UNITS` = `now, beat, quarter, half, bar, 2bars, 4bars, 8bars, phrase`
(`quarter` and `half` are a quarter and half of the clock's bar, so one and two beats in 4/4). Every grid shares one origin
(beat 0), as measured in Arena: a launch fires on the next line of its grid, never the nearest. `clock.unit_beats(unit,
beats_per_bar, phrase_beats)` gives a unit's length; `Clock.next_boundary` / `beats_until` take every grid unit. The engine's
`settings.launch_unit`, MIDI's `midi_settings.launch_unit` (plus `panel`), `GET /api/meta` `units` and the assistant all read
this list.

Overrides: `slot_opts {..., launch_unit: <unit> | null}` on a clip and `column_set {deck, column, launch_unit: <unit> | null}`
on a column (new model command, LIVE only, undo scope the column; `null` follows the next level). A `launch_cell` or `go` that
carries no `unit` resolves each cell: the clip's unit, else its column's, else the global setting (`Transport.launch_unit`,
which the engine keeps equal to `settings.launch_unit`; `Transport.resolve_unit(deck, layer, column, unit)`). A command that
carries a `unit` keeps it (so Enter and timeline events are unchanged). For the overrides to apply, the panel must send
launches without `unit` (the global selector is the `settings` command). `go` with no unit schedules each cued cell on its
own resolved line, so one clip of a column can wait for a longer line than the rest. `stop_layer` with no unit uses the
global setting. Structure: a deck has `column_opts: {"<column>": {"launch_unit": ...}}` (only columns with a non-default
option), a slot has `launch_unit`. `column_remove` shifts the options of the columns after it.

### 3. Transition length in seconds, per-clip transition

A transition is `{kind, beats, unit: "beats" | "seconds", seconds, soft, x, y}`; `unit` defaults to `beats` (Stage's
default, the length follows the tempo) and `seconds` (0..60, default 1) makes it tempo independent, as Arena's is (0..10 s
there). Both lengths are kept, so the panel can switch the unit without losing either. A seconds transition counts frame time
`dt`; the time since a late launch line is converted at the current tempo. Progress is linear, as in Arena.

Per clip: `slot_opts {..., transition: {...} | null}`. A launch uses the launch command's transition, else the clip's, else
the layer's. A stop and a `once_clear` end use the layer's.

### 4. Transition progress as a driver source

Driver kind `transition` (`drivers.KINDS`): `{kind: "transition", source: "layer" | "comp", shape: "ramp" | "peak", mode, ...}`
(default spec: layer, peak). `layer` reads the transition running on the layer that owns the control (layer, clip, effect
and selection controls of that layer); `comp` reads the most recent column launch: the least advanced of the running
transitions of the layers that launch started, so it reaches 1 when the last of them ends. A column launch is a `go` whose
cued cells are all from one column (a single-cell launch, a timeline cue and `launch_cell` are not). Both read 0 while nothing
runs. `ramp` is the progress, `peak` is `1 - |2p - 1|` (strongest half way, 0 at both ends). The transport publishes the
signals `transition` (per layer) and `comp_transition` before any control is evaluated, so comp controls (master, crossfade,
macros) can follow a column launch. `GET /api/meta` `drivers.transition_sources` and `drivers.transition_shapes`.
Example, a blur that peaks mid-transition: `driver_add {path: "layer/0/fx/0/amount", spec: {kind: "transition", shape:
"peak", mode: "range", lo: 0, hi: 1}}`. Not added: the crossfader position as a source (the crossfader is already a control
and can be driven, not read).

### 5. In / out points and rate

`slot_opts {..., loop_in, loop_out}` (shares of the clip, 0..1, in before out with at least one frame between them) or
`in_beats`, `out_beats` (clip beats, converted to shares; giving both spellings of one point is refused). The loop runs
between them and starts at `loop_in` (at `loop_out` backward). Beats per loop scale with the window and the picture keeps
its speed: a window of 2 of a 4 beat clip's beats loops every 2 clock beats (times the sync factor, divided by the rate), so a
window that is a whole number of beats stays on the beat; `in_beats` / `out_beats` are the easy way to get one. Bounce
turns at the window's ends, random jumps land on whole beats inside the window, once modes end at the window's end.
`rate` (0.1..8, default 1) multiplies the clip's speed: a free clip plays at exactly that rate (0.1x to 8x); a synced clip
uses the nearest power of two from 1/8 to 8 (`transport.effective_rate`), so its loop still divides the bar (sync half and
double are the 0.5 and 2 cases). The drivable `speed` control (-4..4) multiplies on top. A broken window in a file loads as
the whole clip.

### 6. Trigger style

`slot_opts {..., trigger: "normal" | "toggle" | "gate"}` and `launch_cell {..., op: "down" | "up"}` (no `op` = down).
`normal`: a launch replaces what plays (as before); `up` does nothing. `toggle`: launching the clip that is playing stops the
layer on the launch's unit; pressing again while that stop (or a launch of this cell) waits takes it back. `gate` (Arena's
Piano): `down` launches on the unit, `up` stops the layer at once through its transition, or takes back a launch that has not
fired yet; an `up` for a gate clip that is not playing changes nothing. MIDI: a pad bound to `launch_cell:<l>:<c>` or
`grid_pad:<n>` in `momentary` mode sends `op: "down"` on press and `op: "up"` on release (trigger mode, the default, sends a
plain launch on the press only). The output-window number keys cue columns, not cells, so they have no gate role.

**What the panel must send for a grid cell:** on pointer down `{"cmd": "launch_cell", deck, layer, column, "op": "down"}`
(no `unit`, so clip and column overrides apply), and on pointer up, pointer cancel, or the pointer leaving the cell
`{"cmd": "launch_cell", deck, layer, column, "op": "up"}`, for every cell (normal and toggle clips ignore the up, so the panel
does not need to know the style). Keyboard on a focused cell: keydown (not repeat) = down, keyup = up.

### 7. Layer options and tempo

`layer_set {layer, ignore_column: bool, fader_start: bool}`: `ignore_column` makes a column launch skip the layer (`cue_column`
leaves it out, so `go` does not touch it, and a timeline column cue skips it); a single-cell launch still works.
`fader_start`: when the layer's opacity base value (the fader, not a driven value) rises from 0, its clip restarts from its
start on that frame (Arena: Fader Start). Both are staged by NEXT with the rest of the layer.

Tempo: `BPM_MAX` is 500 (Arena's range); tap tempo still ignores taps closer than 0.2 s (so taps top out at 300 bpm, a
higher tempo is typed or set). Engine commands `tempo_pause` and `tempo_resume` (`Clock.pause()` / `resume()`): the internal
beat holds, so synced clips, beat drivers, motions and pending launches wait; free clips keep running on frame time; resume
carries on from the same beat with no epoch change (no jump for the transport). An active MIDI clock or Link session keeps
driving the beat. Live packet `clock.paused`; `ClockState.paused`.

### 8. Autopilot (deterministic, per layer)

`layer_set {layer, autopilot: {action: "off" | "next" | "prev" | "random" | "first", after: 1..256, unit: "loops" | "bars"}}`
(default off, 4, loops; a partial object changes only the keys it names) and per clip `slot_opts {..., autopilot: {...} |
null}` (null follows the layer; `action: "off"` holds that clip). Global switch: engine command `autopilot {on: bool}`, live
packet `autopilot: {on}`; it is off at every start and after a show load, and is never saved, so it never runs unless switched
on. When the playing clip is within one launch unit of having played `after` loops (counted on its playhead, so speed and rate
count) or `after` bars since its launch line, the transport schedules the next / previous (wrapping) / random other / first
filled cell of that layer's row in the same deck, on the first line of that cell's resolved launch unit at or after the end.
It shows as a pending launch with a countdown. A layer that already has a launch waiting is left alone (a hand launch wins),
each play schedules once, random uses the transport's seeded generator. A scheduled launch that does not happen (CANCEL,
a toggle's second press, a gate release, a hand launch in its place, a target slot cleared before the line) lets the
play be planned again, so the autopilot never stalls. Switching the autopilot off takes back the
launches it scheduled (never a hand launch), and a resync keeps the bars a clip has played and plans its launch again on
the new grid. Effect layers and transient clips are never advanced.
The assistant may send `autopilot {on: true}` only when the operator's own request asks for the autopilot (its command table
says so, and the code rejects it otherwise: `assistant.asks_for_autopilot`).

### Where Stage deliberately differs from Arena

- Transition length stays in beats by default (Arena: seconds only, default 0 s); seconds are an option.
- Random play jumps only on loop boundaries and only by whole beats (Arena jumps about every half loop).
- A synced clip's rate snaps to powers of two (Arena's BPM-sync speed is free 0..16, which drifts off the bar).
- `once_clear` uses the layer's transition; Arena's "away" modes (restart / continue / relative) are not copied: the API study
  saw no difference between them.
- Clip target (active / own / free layer) and the composition and column autopilots are not built; the layer autopilot covers
  the one-performer case.
- An explicit `unit` on a launch command wins over the clip and column overrides (Arena has no per-launch unit).
- A cued stop (a column's empty cell, `cue_only`'s other layers) waits for its column's launch unit, then the global one, so
  a column with its own unit changes the whole scene on one line. `cue_cell` on an empty cell is a cued stop, as
  `launch_cell` on it clears the layer (2026-12-10).

### Panel contract (for `stage/panel/`, not built here)

- `GET /api/meta`: `units` (the nine launch units), `play_modes`, `transition_units`, `triggers`, `trigger_ops`, `rate`
  [min, max], `drivers.kinds.transition` (default spec), `drivers.transition_sources`, `drivers.transition_shapes`.
- `GET /api/structure`: each slot has `play`, `launch_unit`, `transition`, `loop_in`, `loop_out`, `rate`, `trigger`, `autopilot`;
  each layer has `ignore_column`, `fader_start`, `autopilot`, and its `transition` has `unit` and `seconds`; each deck has
  `column_opts`. The `next` section's layers carry the layer options too.
- Live packet: `clock.paused`, `autopilot.on`, `settings.launch_unit` (any of the nine units).
- Clip panel: a play mode selector; a launch unit selector with "follow column / global" (null); a transition override
  ("layer's" = null, else kind, length and a beats / seconds switch); an in / out range (send `in_beats` / `out_beats` when
  snapping to beats); rate (0.1..8, show the snapped value for synced clips from `transport.effective_rate`'s rule); trigger
  style; autopilot override. All through `slot_opts`, one gesture id per drag.
- Layer panel: Ignore column and Fader start switches, the autopilot (action, after, loops / bars) via `layer_set`.
- Column header: a launch unit menu via `column_set` (LIVE only: do not send `adjust: "next"`).
- Middle bar: the Launch on selector lists the nine units (send `settings`); an AUTOPILOT on / off switch (`autopilot`);
  PAUSE / RESUME next to TAP (`tempo_pause` / `tempo_resume`); a BPM field up to 500.
- Grid cells: `op` down / up as in section 6, and send launches without `unit`.

Plan fields added for the renderer (all optional to a reader): each live layer entry has `values` (the layer's evaluated
controls, including `key_threshold` / `key_soft`), each preview layer `values` (peeked); every draw has `gen` (a generator
slot's evaluated controls, `{}` for a clip; peeked in the preview); the plan has `comp_fx` (the composition's effect chain,
evaluated like a layer's) and `audio: {level, bands: [8]}`. The live packet's `values` also covers `comp/fx/<i>/...` always and
`clip/<d>/<l>/<c>/gen/<ctl>` for the selected generator clip.

**Moving a timeline block to another layer.** `tl_move {id, layer: <layer uid>, beat?, slot?}`: a block that references a grid slot and
moves to a different layer becomes an own-clip block carrying that slot's clip (the transport plays it through `launch_clip`), unless the
command also gives a `slot` uid that sits on the target layer, which the block then uses. A `slot` that is not on the target layer, or no
longer exists, is an error and nothing changes. One undo step.

**Encoder probe.** Each start of the recorder used to launch ffmpeg three times in a row (NVENC, x264, Media Foundation), at below-normal
priority, and keep the answer only in memory. Each launch is a whole process start of a 100 MB full build (2 to 7 s on this machine, more
under load), so a start could take 14 to 26 s. The probes now run together, at normal priority, a probe that outlives its limit is killed,
and an answer that includes NVENC is kept in `<state_dir>/recordings/.encoders.json` keyed by the ffmpeg path, size and modification time
(an answer without NVENC is never kept: a transient failure must not pin the show to the CPU). `loopkit.encode.find_ffmpeg` probes with a
60 s limit, retries a timeout once and keeps its answer for the process.

## Full show (show pilot) (built 2026-12-09)

Plug in sound, press one button, and Stage plays the whole set by itself. `stage/showpilot.py` (pure Python: no GL, no
threads, no file or library access); tests: `tests/stage/test_stage_showpilot.py`. The per-layer autopilot (section 8 above) is
unchanged; the Full show is the second mode of the same middle-bar control.

**Contract.**

```python
p = ShowPilot(seed=0)
p.configure(cmd, state=None) -> [commands]   # a `showpilot` command; ValueError (nothing changed) for a bad field. Returns
                                   # the `set`s that put back what it varied when it is switched off (also when paused;
                                   # with `state`, only the controls that are still exactly where the pilot put them).
p.held(state=None) -> [(path, home)]   # the controls away from their home that are still the pilot's own
p.tick(beat, bar_beats, audio, state, operator_commands=None) -> [commands]   # once per frame while on
p.packet() -> dict                 # the live packet's `showpilot`
p.wants_direction() -> dict | None # the AI hook: a context when it would like a direction (at most one outstanding)
p.set_direction(d | None)          # {style?, mood?: [words], tags?: [words]}, applied from the next scene on
```

`state` is a dict or a function returning one (called only on the frames that need it): `{deck, columns, layers: [{uid, fx,
ignore, opacity, effects: [{key, kind, enabled, mix}]}], cells: [[layer, column, clip_id, name]], playing: {"<layer>": column | null},
library: [{id, tags, palette, name}]}` (`Engine._showpilot_state`). The pilot never touches the composition: it only returns
ordinary commands, and every one of them is one of `cue_column`, `cue_cell`, `cue_only`, `uncue`, `go`, `set` (a `layer/<i>/opacity`
or `layer/<i>/fx/<j>/mix` path only) and `slot_from_library`.

**Engine.** Command `showpilot {on: bool, style?: "calm" | "flow" | "peak", scene_bars?: 4 | 8 | 16 | 32, layers?: [layer
indexes] | null, resume_after_bars?: 0 | 8 | 16 | 32, ai?: bool, resume?: bool}` (`on` required; the other fields keep their value
when left out, and may be sent while it is off; `resume` is not a setting, see "Operator hand-back"). Off at every start and after a show load or `show_new`; never saved. Live packet
`showpilot: {on, style, scene_bars, resume_after_bars, layers, ai, phase: off | waiting | calm | groove | build | break | drop,
next_change_in_bars (float, null while off or paused), energy (0..1), paused_by_operator, reason (plain text), scenes,
direction (null, or the AI's cleaned direction)}`. Each frame, after the transport's tick, the engine runs the pilot and submits
what it returns with `submit(cmd, source="showpilot")`: applied on the next frame through the normal path (validation, undo,
NEXT routing, errors in the packet), and never counted as the operator. A `slot_from_library` from the pilot is resolved from the
pilot's copy of the library (refreshed on the worker thread at most every 30 s while it is on, at most 400 clips), so the render
thread never reads SQLite. `operator_commands` in the live packet is unchanged; the pilot reads its own counter, which also leaves
out `select` and `showpilot` (choosing what the panels show, or changing the Full show's own settings, is not taking over). MIDI
counts, with the same exceptions (`PILOT_NOT_OPERATOR`: a pad on `copilot_skip`, `copilot_next`, `rec` or `select` does not pause
it). Assistant commands do not count (the assistant acts for the operator).

The pilot's own commands go through `Engine._pilot_dispatch`. Its `set`s are not undo steps and **not edits of the show**: they
move the values the panel sees but not the edit counter, so breathing never makes the show dirty and never starts an autosave.
And they are never what a file holds: `Engine._show_json` (Save and the autosave) writes every control the pilot holds away from
its home (`ShowPilot.held`) at that home, so a Save in the middle of a breath (which also pauses the pilot) and a quit with the
Full show on both store the real values. The pilot's commands are also not a hand on the timeline: `_tl_after_set` and
`_tl_hand_go` are skipped for them (no lane is taken from the automation, nothing is recorded). Open: a pilot GO still releases a
held timeline section (`_cmd_go`), see "Open points" below.

**Energy.** Per beat: `raw = 0.65 * mean level + 0.35 * kick density` (kick onsets from the `kick_n` counter, per beat over the
last bar, capped at 1); `energy` follows `raw` with a per-beat smoothing of 0.3. Build: the bar energies rose over the last 3
bars by at least 0.08 (the first two bars only warm up). Break: a whole bar without a kick after kicks were there. Drop: `raw`
jumping 0.18 above the smoothed energy within two bars of a build, or the kicks coming back after a break of at least two bars.
The come-back has to be real: the first kick counts only when `raw` is 0.18 above the smoothed energy, otherwise the drop is
called on a second kick within a bar of the first (one stray kick in quiet, kick-free music is no drop). Drops are at least 16
beats apart.

**Timing.** Scenes change on the bar grid every `scene_bars` bars (bar 0 of the clock is a line): the pilot cues the next scene
during the last bar of the current one and sends `go {unit: "bar", transition}`, so the launch lands on the line. When it starts
with nothing playing, the first scene comes on the next bar. A drop brings the change forward to the next bar (transition
`cut`; calm keeps its fade), and the change after it goes back to the grid (at least half a scene later). Transitions: calm fade
4 beats, flow fade 2, peak fade 1. The pilot keeps absolute bar numbers, so a beat that jumps backwards by a beat or more (RESYNC
from anyone, MIDI Start, a Link join: `feed` sees it, the clock's epoch is not needed) starts the plan again on the new time line:
the next scene, the breathing and the quiet count of a pause are all taken from the new bar. The co-pilot does the same.

**Scene choice.** Layers it may use: the `layers` list (all when null), never effect layers or ignore-column layers. If the
current deck has at least two columns with clips on those layers, it picks one of the performer's columns (`cue_column`, or
`cue_only` + `cue_cell` + `uncue` of the other layers when `layers` is set). Otherwise it composes a scene from single cells
(`cue_only` for the first, `cue_cell` for the rest), 1 layer for calm, 1 or 2 for flow, 2 or 3 for peak (one more on a drop);
and when fewer than 4 cells are filled it first places a library clip into the first empty cell of the emptiest allowed row
(`slot_from_library`, at most 16 per run, never a clip already in the deck) and builds the scene around it. Scoring: closeness of
the clips' energy (from tags such as calm, water, slow against fire, strobe, neon, and the palette's brightness and saturation;
no brightness or motion fields exist in the sidecars, so these two are the only metadata) to the style's target (calm
`0.15 + 0.35 e`, flow `0.2 + 0.6 e`, peak `0.55 + 0.4 e`, plus 0.25 on a drop), coherence with what plays (shared tag words and
palette hue; on a drop contrast is preferred instead), a bonus for the AI's favoured words, a penalty for the last scenes (a
window of up to 4, never more than the number of choices less one) and a larger one for what already plays, and a little seeded
noise. A prepared column also gains 0.04 for every scene since it was last shown (`WAIT_BONUS`, no upper limit), so no column
the performer prepared is starved for a whole set, however badly its tags fit. When the best choice is exactly what plays now
(one usable clip), nothing is sent: the clip is not restarted every phrase, and the reason says "holding ...: it is the only
choice and it already plays". A run is repeatable for a seed.

**Breathing.** Between scenes, at most one `set` per beat (every 2 beats for calm), on one control at a time until it reaches its
target: a playing layer's opacity within 0.25 below where it was (never below 0.6; a layer the operator has faded below 0.6 is
left alone), or the mix of one of that layer's effects within 0.3 below (never below 0.3, never strobe, invert, threshold or
solarize). Steps of at most 0.02 / 0.035 / 0.05 (calm / flow / peak), with the gesture id `"showpilot"`; they are applied with
`undo=False`. Never master, crossfade, macros, the composition's effects, BLACKOUT, the flash limiter or settings.

What it varies it remembers by identity, not by index: the layer's `uid` and the effect's `key` (the engine sends `id(effect)`),
with the home (the value it found), the value it last wrote and the one before. Before every step it checks each remembered
control against the state: one that is gone, or whose value is neither of those two (the operator, the assistant, a look or an
undo moved it), is forgotten and gets a new home from its real value the next time. So an assistant edit that removes a layer or
inserts an effect never moves a remembered value onto a neighbour, and the home never drifts. (The one before the last is
accepted because a step is applied a frame after it is decided.)

**Operator hand-back.** Any operator command (panel, MIDI, keys, OSC) pauses it: `paused_by_operator: true`, reason "Paused: you
took the controls", and nothing is sent (the picture does not jump on a touch). The homes are kept through the pause: a control
the operator moves meanwhile is theirs (see Breathing), the others carry on from where they are when it resumes, towards the
same home, so pause and resume never ratchet a value down. With `resume_after_bars` > 0 it takes over again after that many bars
without an operator command (each touch restarts the count); with 0 it stays paused until it is handed back. Handing back is
explicit: `showpilot {on: true, resume: true}` (the panel's Hand back), or a bare `showpilot {on: true}` with no setting in it
(the assistant, MCP). A `showpilot` command that carries a setting changes that setting and leaves it paused. Switching it off,
paused or not, puts back every control that is still exactly where the pilot left it, and no other.

**AI direction (`ai: true`).** On the first scene and every 4th after it the pilot asks for a direction through
`Engine.showpilot_ai(context, done)` (non-blocking; `done(direction | None)` from any thread; the answer is handed to the pilot on
the next frame). `context = {style, energy, phase, playing_tags, library_tags}`. Without a hook, or when it fails, the request is
answered with nothing and the Full show carries on alone. A `stage.assistant.Assistant` sets itself as the hook when it is
created for an engine (`Assistant.direction`): only when the assistant is switched on and not already asking, with a short
prompt of its own (no manual, no commands; `direction_prompt`, `parse_direction`), on a thread of its own with the assistant's
time limit. The direction changes only the effective style and the favoured words; the operator's own style stays in `style`.
(The app does not create an Assistant yet, so in the program today the box has no effect beyond the status line.)

**Assistant rule.** `showpilot` is on the assistant's allowlist with `on`, `style`, `scene_bars`, `resume_after_bars` and `layers`
(never `ai`); an answer that switches it on is rejected unless the operator's own request asks for the full show or the show pilot
(`assistant.asks_for_showpilot`), as for the autopilot.

**Panel.** A FULL SHOW button beside AUTO PILOT in the AI lane (the two share the room of one button,
so the bar keeps two rows at 1280 x 720; `data-ui="midbar.showpilot"`, `showpilot.js`): lit orange while it plays, outlined orange
while paused. It opens a popover: Start / Stop (Hand back while paused), Style (Calm, Flow, Peak), Change
(every 4, 8, 16, 32 bars), After you touch (never, 8, 16, 32 quiet bars), "Let the AI set direction", and a status line ("Full show:
flow, next scene in 3 bars, energy 0.62" / "Paused: you took the controls. ..."). Every change sends `on` as it is and only the
field that changed (two quick changes never undo each other before the packet catches up); Hand back sends `{on: true, resume:
true}`. The dev server runs the same `ShowPilot` over its mock grid.

**Open points (review 2026-12-10, written down, not built).**
- A pilot GO still releases a held timeline section: the release is inside `Engine._cmd_go`. Skipping it for the pilot is one
  condition there (`and not self._pilot_now`). Whether the Full show should run at all while the timeline plays is undecided.
- An automatic resume replaces a cue the operator left in PREVIEW (`cue_column` / `cue_only` replace the whole cue).
- A clip the pilot places (`slot_set`) is an undo step, clears the redo list and stays in the show; the panel does not say so.
- If a placement is dropped (the library copy was replaced between the state read and the submit) the scene's `cue_only` + GO
  still go out for the empty cell.
- A change of beats per bar moves the bar number (an off-grid scene); the energy model always counts 4 beats to the bar.

### The Full show flies 3D models (`stage/flightpilot.py`, built 2026-12-14)

Tests: `tests/stage/test_stage_flightpilot.py`. Pure Python, no GL, no threads; the engine calls it after the Full show
each frame and submits what it returns with `source="showpilot"` and `who={"part": "flight"}`, so its sets are
validated like any command, are not undo steps, do not make the show dirty and are not the operator's hand.

- **Controls.** `clip/<d>/<l>/<c>/gen/` `close`, `aim_x`, `aim_y`, `orbit`, `graze`, and `glide`. Never `fly`, `cruise`
  or anything else; a model whose `fly` is on is left alone.
- **Moves.** `approach`, `orbit`, `drift`, `pull_back`, chosen on a phrase line (`PHRASE_BARS`: 8 bars, 16 in calm)
  from the energy and the phase the Full show already tracks (loud and drops: closer; breaks and quiet: back out),
  with a seeded generator, so a run is repeatable. Each move sets targets; every beat each control goes at most `STEP`
  toward its target (close 0.03, aim 0.025, orbit 0.02, graze 0.03). `glide` is raised to 0.8 first. `orbit` wraps in
  the renderer, so a move never crosses the wrap. Nothing ever jumps.
- **Ownership.** As the Full show: it remembers the clip's own value of each control (the home) and what it last
  wrote. A control whose value is no longer what it wrote was moved by somebody else: a `hands_off` event, that clip
  is left alone for `HANDS_OFF_BARS` (16) and nothing is put back. Homes are what a saved show holds.
  Since the second review (2026-12-14): only the control that was touched is given up (its home, its written value).
  The other controls keep their homes, so a Save still writes the clip's own camera for them and stopping still puts
  them back; before, the hand-off forgot every home of the clip and a Save wrote the flown values. Each step is taken
  from the control's value as it is, not from what was last sent, so a lost command is not followed by a double step.
  A paused Full show counts its models as playing (`_flight_models`), which is what makes "a pause freezes it" below
  true. Loading or starting a show calls `FlightPilot.reset()` and clears `_flight_ok`, the hold and
  `ShowPilot.keep`: clip keys can repeat between shows, and none of it belongs to the new one.
- **Stopping.** Full show off, `flight: false`, the clip no longer playing, or `fly` switched on: the homes are put
  back step by step and `glide` last, `LAND_BEATS` (8) later. A pause (the operator took the controls) freezes it and
  restores nothing.
- **Scenes behind it.** `ShowPilot.keep` is the set of layers the engine asks the Full show to leave alone: the layer
  of a playing model for its first `HOLD_BARS` (32) bars. `_allowed` skips those layers and `_cue_cmds` then never
  sends `cue_column`, so scenes are composed cell by cell on the other layers and the kept layer is `uncue`d. After
  the hold the layer is the Full show's again. A model on a layer the Full show may not use (`layers`, ignore-column)
  is flown too and never replaced. Checked on the real output (2026-12-14, one take: 15 scene changes and 7 camera
  moves at about 60 fps, no error lines).
- **With the co-pilot alone** a model is flown only once the human pressed GO on a co-pilot idea that brought it on
  (`Engine._flight_ok`); a clip the human launched by hand is never flown.
- **Setting and packet.** `showpilot {flight: bool}` (default true, in `ShowPilot.packet()`); live key `flight:
  {on, flying, move, reason, holding}`. Panel: a checkbox in the Full show popover and a `Camera: ...` line.
- **Not done.** It flies one model at a time (the first playing one). It does not use `cruise` or fly-through. The
  step sizes were judged on one model in one take.

## Senses: voice, lyrics and the room (built 2026-12-10)

Three optional senses, each a small module with its own worker thread, each simply off (with a sentence that says what
to install) when its package or model is missing. None of them opens a device: the voice rides on the audio the Analyzer
already has, the room on the frames of a camera source that is already playing. Tests: `tests/stage/test_stage_voice.py`
(voice and lyrics), `tests/stage/test_stage_roomsense.py` (room, senses, engine), and the vocal / crowd tests in
`tests/stage/test_stage_showpilot.py`.

**Privacy (the rule for all three).** Everything runs on this computer, on the CPU. No audio and no camera frame is
written to disk or sent anywhere. The voice detector keeps under a second of audio in its queue; the room sensing
keeps one 96-pixel-wide grayscale picture until the next replaces it; lyrics keep the phrase being sung until it is
transcribed, then only the last four lines of text, in memory. Only numbers (and those lines) leave the workers.

**Setting.** `settings.json` `senses: {voice: true, lyrics: false, room: true, pose: false}` (`stage.senses.clean`).
Command `{"cmd": "settings", "senses": {<any of the four>: bool}}` changes the ones named, saves, and applies at once
(`Engine.attach_senses(Senses)` in the app; lyrics need voice, pose needs room). Refused for the assistant like every
`settings` field. Live packet: `settings.senses`.

### Voice (`stage/voice.py`)

```python
det = VoiceDetector(model_factory=None, queue_blocks=48, threaded=True, now=time.monotonic,
                    attack=0.06, release=0.30, on=0.5, off=0.35, hold=0.25, start_gap=2.0)
det.push(mono, sample_rate)      # capture thread: one append to a bounded queue; the oldest block is dropped when behind
det.features()                   # {voice, voice_on, voice_start, voice_start_n}; read-only, never waits
det.status()                     # {state: off | loading | ready | unavailable | disabled, detail}
det.listeners                    # [fn(chunk16k float32[512], voice_on)] called on the worker (lyrics subscribes)
```

- Model: Silero VAD (MIT) as ONNX through `onnxruntime`, CPU provider, one thread, loaded on the worker the first time
  audio arrives. The file comes from the installed `silero-vad` package (found without importing it, so torch is never
  loaded). Missing package or file: `unavailable`, features 0, nothing raised. A model error at run time does the same.
- Worker: resample to 16 kHz (windowed-sinc low-pass, linear interpolation, chunking-independent), 512-sample chunks
  (32 ms), digital silence skips the model. `VoiceSmoother`: attack / release smoothing, a gate with hysteresis and a
  short hold, and a start when the gate opens after at least `start_gap` seconds closed.
- Cost: `push` is a queue append (median well under 0.5 ms, asserted with a model that hangs); the worker's own
  arithmetic is about 0.05 ms per 512-sample block (asserted under 1 ms); Silero adds about 1 ms per 32 ms chunk on
  one core. After 0.5 s without results the values fall to 0. The worker shares the interpreter lock with the capture
  thread: on a busy laptop (another show running) the median `Analyzer.feed` rose from about 3.2 ms to about 4.3 ms per
  512-sample block with the detector running, inside the 10.7 ms the block lasts. Switching Voice off in Setup
  removes that.
- Wiring: `Analyzer.feed` -> `push`; `Analyzer.features()` carries the four keys (0 while `silence`); live packet
  `audio.voice`, `audio.voice_on` (bool), `audio.voice_status`; driver sources `voice` (audio, breath) and
  `voice_start` (trigger, by counter). Panel: "Voice (singing or speech)" in the Sound sheet with a help line.
- Measured on synthetic sound with the real model (in the tests): silence, white and pink noise, a sine and a drum
  pattern stay under 0.3 and never open the gate; a synthetic sung vowel (formant synthesis, nothing recorded) opens
  it for over 80 % of the phrase through the 48 kHz path. Not measured: real mixes with buried or heavily processed
  vocals, vocoders, or MC speech over loud drums; expect misses there and treat `voice` as a hint.

### Lyrics (`stage/lyrics.py`, experimental, off by default)

`LyricsListener.feed(chunk16k, voice_on)` (a voice listener) buffers audio only while the gate is open, plus 0.3 s of
lead-in, and hands a finished phrase (gate closed for 0.6 s, or 15 s long; under 0.5 s of voice is thrown away) to its
own worker. With `faster-whisper` installed the default transcriber is the `tiny` model on the CPU, int8, loaded on
first use (the package downloads that model once, and only when lyrics were switched on). At most two phrases wait;
an older one is replaced. Live packet `lyrics: {on, status, detail, lines: [up to 4 strings, oldest first]}`; the
assistant's state summary gets a `LYRICS heard` line marked as data. Tests inject a fake transcriber and assert that
`faster_whisper` is never imported. Not built: showing the words as a text layer, or using them as cues.

### Room (`stage/roomsense.py`)

```python
room = RoomSense(rate_hz=10.0, width=96, stale_after=1.0, pose_factory=None, pose_model=None, now=time.monotonic)
room.submit(frame, owner)        # camera worker: analysed about ten times a second, else returns at once; never raises
room.features()                  # {on, motion, motion_x, motion_y, crowd, beat_sway, hands_up}
room.signals()                   # the driver signals: room.motion, room.crowd, room.x, room.y, room.sway, room.hands, room_on
room.set_tempo(bpm)              # engine, every frame: beat_sway needs a tempo
```

- Hook: `CameraSource._put` calls `room.submit(img, owner=id(self))` after the frame was handed to the render thread
  (`CameraSource.room`, set once by the app; `release` calls `room.forget`). One camera owns the sensing at a time.
- `motion`: the share of the small picture whose brightness changed by more than five times the picture's own noise
  (at least 4 of 255), after a robust straight-line fit took out an overall brightness change and clipped pixels were
  left out; under 0.4 % of the picture is nothing. Divided by a running peak (20 s, floor 3 % of the picture), then
  attack 0.08 s / release 0.4 s. `motion_x` / `motion_y`: the weighted centre of what moved, -1..1 (left to right,
  bottom to top), drifting back to 0 when nothing moves. `crowd`: `motion` averaged over about 8 s. `beat_sway`: the
  autocorrelation of the last 8 s of movement at one and two beats (position at two beats), 0 without a tempo.
- Cost: about 1 ms for a 1280 x 720 frame, ten times a second, on the camera worker (asserted under 8 ms); a
  rate-limited call returns in microseconds.
- No camera (or `room` switched off, or frames stopped for a second): every value 0, `on` false, no errors.
- Pose (experimental, off by default): `set_pose(True)` starts a second worker that runs a pose function on a small
  copy of the frame about three times a second; `hands_up` is the mean over all wrists of how far each is above its
  shoulder (1 at head height). The default is MediaPipe's pose landmarker on the CPU and needs the `mediapipe` package
  and a model file at `<state>/models/pose_landmarker.task` (or the project's `models/camera/pose_landmarker_lite.task`);
  Stage downloads nothing. Tests inject a fake pose function. The MediaPipe path has not been run with a real model
  file here. Jump detection is not built.
- Known limits: a light that changes only part of the picture (the projection itself in view of the camera, a moving
  head) reads as movement, so point the camera away from the screen; the left / right sense is the camera picture's,
  not mirrored; dark rooms give little to see.
- Live packet `room: {on, enabled, motion, motion_x, motion_y, crowd, beat_sway, hands_up, pose: {on, status, detail}}`.
  Panel: the Sound sheet lists a "Room (camera)" group (Room: movement, crowd energy, movement left-right, up-down,
  sway with the beat, hands up) while `room.on`, and otherwise a line that says how to add a camera.

### Full show

`ShowPilot.tick` reads `voice_on`, `room_on` and `room.crowd` from the same signals. `vocal` (in its packet): the voice
gate was open for at least half of two of the last four beats. While it is set, a scene change that is not a drop aims
`VOCAL_CALM` (0.12) lower in clip energy and composes with one layer fewer; the status line says ", vocals". While a
camera feeds the room, the crowd value replaces `CROWD_WEIGHT` (0.15) of the level that goes into the energy model; with
no camera the energy is exactly what it was. Both are deterministic and tested.

### Panel and mock

Setup has a **Senses** card (`setup.js`): four switches, a status line (voice state, room movement, what is missing)
and, with lyrics on, the last lines. The dev server fakes a voice in the second half of every four bars, a room once a
camera source is put in a cell (or `mock.room_on = True`), and two made-up lyric lines.
## Co-pilot (proposals in PREVIEW) (built 2026-12-10)

The first co-pilot gesture: once per phrase the co-pilot proposes the next look into PREVIEW, clearly labelled. The operator
takes it with the ordinary GO, or keeps playing and it goes away by itself. `stage/copilot.py` (pure Python: no GL, no threads);
tests: `tests/stage/test_stage_copilot.py`; panel `stage/panel/copilot.js`.

**Contract.**

```python
c = CoPilot(seed=0)
c.configure(cmd, cue=None) -> [commands]   # a `copilot` command; ValueError (nothing changed). Off: `uncue`s its own cue.
c.tick(beat, bar_beats, audio, state, cue, full_show=False) -> [commands]   # once per frame while on
c.placed(cue) -> [commands]   # right after applying what tick / next_idea returned: remembers the cue it made (or takes back an empty one)
c.went(cue) -> bool      # just before a GO is applied: the idea is taken when the cue is still exactly its own
c.skip(cue) -> [commands];  c.next_idea(cue, state) -> [commands]
c.wants_ai() -> dict | None;  c.set_ai(answer | None)     # the AI hook (below)
c.packet() -> dict       # the live packet's `copilot`
```

`state` is the Full show's (`Engine._showpilot_state`); `cue` is `transport.state()` (`cued`, `cued_stops`, `pending`). Every
command it returns is one of `cue_column`, `cue_cell`, `cue_only`, `uncue` (`copilot.EMITS`, tested): never GO, never a launch,
never LIVE, master, BLACKOUT, `set`, or a library clip placed into the grid.

**Engine.** Command `copilot {on: bool, every_bars?: 4 | 8 | 16 | 32 (default 8), source?: "pilot" | "ai" | "both" (default
"pilot"), expire_bars?: 2 | 4 | 8 | 16 (default 4)}` (`on` required; the other fields keep their value when left out); `copilot_skip
{}` and `copilot_next {}` (also MIDI actions `copilot_skip` / `copilot_next`, and on the assistant's allowlist). Off at every start,
never saved; a show load drops the idea. Each frame, after the Full show, `Engine._copilot_frame` runs it and applies its cues at
once through `_dispatch` (not the queue, so the cue it remembers is exactly the one it made; never counted as the operator, never
an undo step), then calls `placed`. `_cmd_go` calls `went` before the transport's GO, so GO from the panel, keys, MIDI or OSC all
take it. `copilot`, `copilot_skip`, `copilot_next` (and `rec`) are in `PILOT_NOT_OPERATOR`: they never pause the Full show.

Live packet `copilot: {on, every_bars, source, expire_bars, effective_every_bars, proposal: null | {id, label, why, column (or null),
cells: [[layer, column]], made_by: "pilot" | "ai" | "pilot+ai", state: "cued" | "ghost", expires_in_bars}, thinking, next_in_bars,
taken, skipped, expired, edited, nexts, ignored (skipped + expired), note}`. `label`, `why` and `note` are plain text.

**Timing.** The first idea comes on the next bar line after switching on; then one in the last bar before every phrase line
(bars `b` with `(b + 1) % every == 0`), so a GO with the launch unit `bar` lands on the line. A drop (the Full show's energy model)
brings an idea forward when none is shown. While a launch is pending it waits for it to land (it would score against what is
about to stop). An idea not taken after `expire_bars` is withdrawn; an idea still shown when the next one is due is replaced.
A beat that jumps backwards (see the Full show's Timing) moves the phrase grid, the idea's expiry and the AI time-out onto the
new time line: ideas keep coming and a cued idea still expires after the bars it had left.

**Never clobbering the operator (decided and tested).** A proposal is cued only when nothing is cued. When the operator (or the
Full show) has a cue, the idea is a **ghost**: shown on the PREVIEW bar as words only, with Skip and Next idea but no Take; once
that cue is gone and no launch is pending, a fresh idea is chosen for what plays by then and cued. The co-pilot remembers the
fingerprint of the cue it made (`fingerprint`: cued cells and cued stops); it withdraws (with `uncue` per layer, never `cancel`,
which would also drop pending launches and NEXT edits) only while the transport's cue is still exactly that. If the operator
changes the cue in any way it is theirs (`edited`), and the co-pilot lets go; if they clear it, that counts as a skip. While the
Full show plays (not paused) the co-pilot only waits (it takes back its own cue and proposes nothing).

**Scene choice.** A private `ShowPilot` that is never switched on: `ShowPilot.candidates(state, drop, place=False, avoid)` (the
Full show's own scoring, split out of its scene step without changing it; the Full show's `_scene` now calls it) with the
`feed` energy model, the seeded tie-break and the history (an idea taken goes into the history). Skipped and expired ideas
(the last 4) are avoided like what already plays. What plays now is never an idea: a choice whose cells are exactly the playing
ones is left out (`playing` on the choice), and with nothing else to offer the note says "nothing new to suggest: the only choice
already plays". `label` names the clips ("Column 3: Fire, Neon"), `why` says the phase and the
energy fit in words ("the music is building; lifts the energy; sits well with what plays").

**Sources.** `pilot`: the choice above, at once. `ai`: the co-pilot asks the AI to pick among the pilot's best 4
(`wants_ai() -> {ask: "pick", energy, phase, options: [{n, label, where, energy}], playing_tags}`); the answer `{pick, why}` cues
that option with `made_by: "ai"` and the AI's why (at most 140 printable characters). No hook, the Assistant off or busy, a bad
answer, or no answer within the interval: the pilot's idea, with the note "the AI had no idea (is the Assistant switched on?)".
The answer may be bars late, so the pick is only a key: the choices are made again for the grid and what plays at that moment,
and the pick is cued from them (its cells as they are now). A pick that is no longer offered (its clips are gone, or it is what
plays, for example because the operator launched it meanwhile) gives the pilot's idea with the note "the AI's pick is no longer
there to take". While a launch is pending the answer (and the time-out) wait for it to land. Last line of defence: `placed`
returns `uncue`s when the cue it made holds no clip (only stops: GO would stop every layer) and drops the idea; the engine
applies them. Answers carry no request id yet (an answer to an older request is read as the answer to the newest).
Next idea always uses the pilot (an AI answer takes too long). `both`: the pilot proposes at once, steered by an AI direction
(`{ask: "direction", ...}`, the Full show's context and answer) asked on the first idea and every 4th; `made_by: "pilot+ai"` while
a direction is in force. The hook is `Engine.copilot_ai(context, done)` (non-blocking, `done` from any thread; answers reach the
co-pilot on the next frame); `Assistant.copilot_ai` sets itself as the hook: a pick uses `copilot_prompt` / `parse_pick` (no
manual, no commands), a direction goes to `Assistant.direction`. Only while the operator has switched the Assistant on.

**Adapting.** Three ignored ideas in a row (skipped, cleared or expired) double the interval (`effective_every_bars`, at most 32);
taking one puts it back to `every_bars`. Next idea counts in `nexts`, not as ignored.

**Assistant rule.** `copilot` is on the allowlist with `on`, `every_bars`, `source`, `expire_bars`; an answer that switches it on is
rejected unless the operator's own request asks for the co-pilot (`assistant.asks_for_copilot`, the word "co-pilot" / "copilot").
The manual grew to about 30.7 KB: the second size test now uses the same 31,000 limit as the first.

**Panel.** A CO-PILOT button beside AUTO PILOT / FULL SHOW in the AI lane (`data-ui="midbar.copilot"`; the three share the room
of about one and a half buttons, the layout tests at 1280 x 720 and 1440 x 900 still pass), lit blue while on, with a white
underline while an idea is shown. Its popover: Switch on / off, Propose (every 4, 8, 16, 32 bars), From (Pilot, AI, Both), Expires
(after 2, 4, 8, 16 bars), the keys, and a status line ("Co-pilot: idea in PREVIEW: GO takes it. Taken 2, ignored 1."). A change sends
`copilot` with `on` and the changed field only. The PREVIEW monitor shows the idea in a blue bar at the bottom of the picture (the
darkness warning stays at the top; both can show, `data-ui="monitors.copilot"`): "Co-pilot suggests: <label>", then "<why> · by the
pilot · goes in 3 bars", with Take (GO) (the normal GO), Skip, Next idea; a ghost reads "Co-pilot idea (your cue stays): ..." on a
grey dashed bar without Take; "asking the AI for an idea..." while it waits. Keys: Space takes it (GO), N next idea, X skip (only
while an idea is shown). The dev server runs the same `CoPilot` over its mock grid (no AI there: source `ai` falls back).

## Session log (observability) (`stage/obs.py`, built 2026-12-14)

What happened in a set, written so that it can be analysed and so that (state, actor, action) examples can be cut
from it to train small models. Tests: `tests/stage/test_stage_obs.py`. Reader: `tools/showlog.py`.

**File.** `<state>/sessions/session_<YYYYmmdd_HHMMSS>_<pid>[_pNNN].jsonl`, append only, one JSON object per line,
UTF-8. The folder has a `.gitignore` of `*`. A part is closed at 16 MB (`FILE_MAX`) and the next one opened; the
folder is kept under 512 MB (`TOTAL_MAX`) by deleting the oldest sessions first.

**Every line:** `v` (schema, 1), `seq` (counts up by one per line in a session), `t` (seconds on the monotonic clock
since the session began), `wall` (Unix time), `bpm`, `bar`, `beat` (in the bar, from 0), `abeat` (beats since the
clock's start), `kind`, and while a recording runs `vt` (seconds into the video). Lines that somebody caused have
`actor`.

**Actor.** `{"kind": ...}` with `human` (`via`: `panel`, `keyboard`, `midi`, `osc`), `assistant` (`request`, `run`,
`mode`), `mcp` (`server`, `version`, `tool`, `stage`, `client`: `{name, version}` or null), `copilot`, `showpilot`,
`autopilot`, `system`, `unknown` (`via`: `http` or the word the sender gave). Never a guess: the engine labels a
command from the `source` and `who` given to `Engine.submit(cmd, source=None, who=None)`; a command with no source is
`unknown`. The server labels `/api/cmd` from what the sender says: `X-Stage-Client: panel` (the panel's pages),
`X-Agent` with `X-Agent-Info` (the MCP server), otherwise `unknown, via http`. These are statements, not proof.

**Kinds.**

| kind | what | fields |
| --- | --- | --- |
| `session`, `session_end` | first line of each part; last line | `session`, `part`, `started`; `events`, `dropped` |
| `cmd` | one command as the engine applied or refused it | `id`, `ok`, `cmd`, `error`, `wait_ms`; quick runs of `set` on one path by one actor are merged: `n`, `t0` |
| `state` | what a decision maker could see | `state`: `layers` (`l`, `clip`, `cell`, `cued`, `op`), `vals` (the composition's values), `audio` (level, low, mid, high, hits, `bands`, `voice`), `pilot`, `safety`, `rec`, `next`, `sel`, `fps`, `pending` |
| `grid` | which clip is in which cell, when the structure changed | `rev`, `layers`, `decks[].cells["layer:column"] = {id, name}` |
| `assistant` | `what`: `request`, `reply`, `apply`, `stop`, `settings`, `direction`, `pick`, `autopilot_end` | `request`, `text`, `mode`, `target`, `backend`, `model` (null when Stage did not choose one), `latency_s`, `status`, `say`, `steps`, `commands[] = {cmd, status, reason}`, `applied`, `refused`, `ids` |
| `refused` | a command an MCP server refused by itself | `by`, `tool`, `reason`, `target`, `commands` |
| `copilot` | `what`: `offered`, `taken`, `skipped`, `let_go`, `edited` | `idea`, `label`, `why`, `made_by`, `cells`, `energy`, `phase`, `by` |
| `showpilot` | a Full show decision, or it starting, pausing, stopping | `on`, `paused`, `reason`, `scenes`, `style`, `energy`, `phase`, `vocal`, `quiet`, `direction` |
| `autopilot` | the clip autopilot launched the next clip | `layer`, `deck`, `from`, `to`, `rule`, `unit`, `at_beat` |
| `rec` | `what`: `start`, `stop` | `file`, `t0` (session time of video time 0), `fps`, `source`; `seconds` |
| `thumb` | a small picture of the output was kept (only when switched on) | `file`, `bytes`, or `skipped` |
| `logging` | the log or its pictures were switched | `on`, `thumbs` |
| `error` | an engine error that belongs to no command | `error` |

**State pictures** are taken by the writer thread from `engine.live()` (the published snapshot), so they cost the
render thread nothing: at most one a second when something changed, one every 10 seconds when nothing did, and one
0.15 s after a command. `compact_state` picks its fields one by one; lyric lines, the room's numbers, device names
and the spectrum are not among them.

**Recording.** The recorder's video time 0 is `Session.t0` on its clock (frame k of the file shows the output at
`t0 + k / fps`; frame 0 is the black primer). `Recorder.timing()` gives `{file, ago, fps, source}`; the engine turns
it into the `rec` start line with `t0 = now - ago`, and from then on every line has `vt = t - t0`.

**Cost.** `emit` appends one tuple to a deque and returns: no lock, no formatting, no file. A writer thread wakes 20
times a second, formats and writes. The queue holds 4096 events; when it is full the event is dropped and counted
(`dropped` on a later line and in the status). A disk that fails is retried every 10 seconds, the show goes on, and
the lines that could not be written are counted. Measured with `tools/showlog.py bench --engine` on the test laptop
(2026-12-14): `emit` about 2 microseconds; the engine's frame step about 3 microseconds longer with the log on and
nothing happening; the writer spends about 45 microseconds per line on its own thread. With one control change on
every frame and frames run back to back (the writer then shares the interpreter with the frame loop) a frame took
50 to 115 microseconds longer, under 1% of a 60 fps frame. The musical position on a `cmd` line is the one the
engine had at the end of the frame before (commands are applied before the clock moves), so it is at most one
frame old. Checked against a real recording (hidden window, 30 fps, six master changes): the picture changed 0 to 1
frame after the line's `vt` (0 to 34 ms).

**The switch belongs to the human.** `GET /api/obs` (status), `POST /api/obs` `{on}` / `{thumbs}`, `POST
/api/obs/open` (open the folder). They are routes, not engine commands, so the Assistant's allowlist and the MCP
server's validators cannot reach them, and they answer 403 to a request with `X-Agent`. `POST /api/obs/event` is the
other way round: only for an agent's server, only `kind: refused`. `--session-log on|off` decides for one run;
`--session-thumbs` switches the pictures on. The settings `session_log` and `session_thumbs` remember the panel's
switch. Default: on (text, local, capped; a set that was not logged cannot be recovered), pictures off. The live
packet has `obs: {on, dropped}` for the panel's LOG badge.

**Never written:** audio, lyric lines, camera pictures, tokens, panel keys (`clean` removes any key named like a
secret), folders of file paths. The Assistant's words are left out while `share_lyrics` is on, because lyric lines
are then part of what it reads and it may repeat them.

**Not yet:** moves made by the timeline while it plays are not labelled as their own actor; replay saves are not
logged; the output pictures are not linked to single commands.

**Changed after review (2026-12-14).** There is no route and no button that opens the folder any more (`POST
/api/obs/open` is gone): the panel shows the folder as text with a Copy button, and `tests/conftest.py` stops any test
from opening a window. Added line kinds: `grid_more` (a grid of more than 150 cells continues on these lines),
`flight` (the Full show's camera moves on a 3D model: `what` move | hands_off | restore, `move`, `why`, `clip`,
`targets`, `energy`, actor `{kind: showpilot, part: flight}`; its sets are `cmd` lines with the same actor) and
`local` (the co-pilot's local model: `what` pick | look | aside, `model`, `latency_s`, `pick`, `options`, `ok`,
`error`, actor `{kind: copilot, part: local}`). `refused` lines carry a `category` (invalid, permission, safety,
rate_limit, other); `tools/showlog.py export` counts only invalid and permission as negative examples. A line over
32 KB is replaced by a stub (`cut: true, bytes`). Repeated `error` lines are written once a minute with `repeats`.
A `cmd` line holds the command as it was sent and, for commands the engine fills in, `resolved`. Thumbnails are taken
in two steps so that no picture older than the ask is ever kept (`Monitor.jpeg_at`). `POST /api/obs/event` takes at
most 30 events a minute. A co-pilot line made by the local model keeps its label while lyric lines are shared: that
model is never given lyric lines.

## Renderer additions (2026-12-06): blends, mix, the comp chain, new effects, generators, depth

What exists is after the Resolume study in `research/` (lists and parameter ranges only); every shader is written from
published maths (W3C Compositing and Blending Level 1, separable gaussian, Rec. 709 luma, Rodrigues rotation, Gustavson's
simplex noise). Tests: `tests/stage/test_stage_effects.py` (pixels on a hidden GL context), plus rows in
`test_stage_render.py`, `test_stage_model.py`, `test_stage_engine.py`, `test_stage_assistant.py`. Sheets:
`test_frames/stage/blends.png`, `effects.png`, `effect_layers.png` (comp chain rows), `generators.png`, `depth.png`. Cost:
`python -m stage.render.bench_fx`.

**Blends** (`effects.BLENDS`, 17): the six before, then `darken`, `subtract`, `overlay`, `soft_light`, `hard_light`,
`color_dodge`, `color_burn`, `exclusion`, `linear_burn` (W3C separable formulas; the layer's own colour is un-premultiplied,
composited source-over with its coverage, then mixed in by opacity; the layer key is coverage, so it applies), and
`luma_key` / `luma_key_inv` (the layer's dark / bright parts turn see-through: coverage times a smoothstep of the layer's
encoded Rec. 709 luma). The luma keys read two layer controls, `layer/<i>/key_threshold` (0..1, 0.15) and
`layer/<i>/key_soft` (0..1, 0.1), from the plan's optional layer `values` (defaults when absent).
`effects.KEY_BLENDS` names the blends that use them (`meta()["key_blends"]`): the panel shows the two sliders only then.

**Mix and bypass.** Every effect has `mix` (0..1, default 1, drivable): the result is mixed into the input by mix times
the selection. Effects that had their own `mix` (kaleidoscope, flights) keep it in place; the rest got it last. mix 0 runs
no pass. Bypass is the existing `fx_set {target, index, enabled}`: a disabled effect is not in the plan and runs no pass.

**Composition effect chain.** `Composition.effects`, saved in the show file as `effects` (an older file has none). Target
`comp` in `fx_add`, `fx_remove`, `fx_move`, `fx_set`, `fx_select` (`{"cmd": "fx_add", "target": "comp", "type": "glow"}`);
control paths `comp/fx/<i>/<ctl>` and `comp/fx/<i>/sel/<ctl>` work with `set` and the driver commands, are undo steps
(unlike `comp/master`), and ignore the NEXT adjust target (the comp chain is always LIVE). Up to `model.MAX_EFFECTS` (8).
The plan carries it as an optional top-level `comp_fx` (the same list shape as a layer's `effects`); the compositor runs
it on the finished mix, before the output stage (master, soft highlights, dither) and before the flash limiter, on the
output and the preview alike. A depth selection on it acts as the whole picture (no clip).

**New effects** (37 effects in all; controls in `effects.EFFECTS`): `blur` (separable gaussian; sigma = radius x 6 % of the
height; at most 3 px it runs at full size, above that at 1/2, 1/4 or 1/8 size), `blur_dir`, `blur_radial` (zoom blur,
streaks away from its centre), `posterize`, `threshold`, `solarize`, `color` (hue, saturation, brightness, contrast),
`wave` (sine displacement on both axes; drive `phase` with a beat LFO to ride the beat), `tile` (repeat, optionally
mirrored), `infinite_zoom` (feedback through the trails pool: the last output shrunk toward a centre and lightened under
the picture), `kaleido_polar` (rings and mirrored slices), `vignette`, `duotone` (two colours as r, g, b controls),
`chroma_key` (a hue band becomes transparent, with spill), `palette` (luma through up to five colours, `shift` cycles).
Already present and kept: edge detect (`edges`), pixelate, RGB shift (`rgb_split`), the angular kaleidoscope. Threshold,
solarize and invert flashing stays behind the output flash limiter (tested at 5 and 12 Hz, also on the comp chain).

**Generators** (`effects.GENERATORS`, 10): `solid`, `gradient`, `radial`, `noise` (value or simplex fbm), `tunnel_lines`,
`rings`, `grid`, `stripes` (stripes or checker), `starfield`, `spectrum` (bars or a line from the sound packet). A slot holds
one with the clip id `gen:<name>`; the compositor draws it with its own shader (no clip cache, no file, never in
`clip_paths`, never a clip issue, never pinned), with the clip's transform, transitions, effects and blend; motions are
ignored. Controls: `clip/<d>/<l>/<c>/gen/<ctl>` (`ClipSlot.gen`, saved as `gen` in the slot), drivable; `speed` is cycles
per 4 beats, integrated by the compositor. Plan: each draw may carry `gen: {controls}` (defaults when absent) and the plan
an optional `audio: {level, bands: [8]}` (zeros when absent). Engine command `slot_from_generator {deck, layer, column,
generator}` is rewritten on the submitting thread into `slot_set` with `effects.gen_clip(name)` (as `slot_from_source` is);
an unknown name is rejected under its own name.

**Depth selection.** Selection kind `depth` (`near` 1, `far` 0.5, `soft` 0.05, `invert`): selects depths from far to near
(1 = near). The compositor finds the map through `resolve_depth(clip_id)` (default `render.compositor.SidecarDepth`: the
sidecar beside the clip's video, read once, through `loopkit.library.control_map_paths`), loads it with the clip cache as
`<clip_id>#depth`, samples its green channel frame-locked with the clip, placed by the draw's own transform. `app.clip_ids`
pins the maps a plan uses (`render.compositor.depth_ids`). No map, a failed map, a generator, a clip with a motion (layer
level), an effect layer or the comp chain: the selection acts as `all` and the reason is in `Compositor.stats()
["depth_issues"]` (`[{clip_id, reason}]`, at most 8); a map still loading acts as `all` quietly.

**Cost** (GTX 1650 Ti, 1080p, flash limiter on, `stage.render.bench_fx`): 8 layers with typical effects 9.0 ms mean,
10.6 ms p95; with a comp chain of blur and palette 10.3 / 11.8 ms. Single effects on a 1080p layer: blur 0.6 (small) to
1.7 ms, directional blur 1.9, zoom blur 3.1, polar kaleidoscope 2.0, tile 1.8, wave 1.1, infinite zoom 0.9, the rest under
0.7 ms.

**Visual review (2026-12-06, contact sheets on six clip sets: line art, dense video, tunnels, stills, cut-outs, the
default set; `sheet.py` now also draws every effect on an alpha layer over a checker, every generator on and under an
alpha layer, and the chroma key on a green screen made from the main clip).** Changes, each with a pixel test:
- An opaque clip (or a generator) on an alpha layer is keyed by its brightness AFTER its own effects (pass `lumakey`;
  before, the key was taken at the draw, so threshold, solarize, posterize, vignette and strobe left the old key behind).
- `strobe` is an opacity strobe (its dark phase fades alpha too); `vignette` darkens colour only (alpha kept).
- `mirror` mode 3 is a true reflection across the 45 degree line (aspect-corrected; it was stretched 16:9).
- `solarize` folds at the level (`2 level - x`, held at black): continuous, no hue flip; level 1 is the picture.
- `pixelate` averages its block (one tap per pixel up to 8 px blocks) mixed toward the block's brightest colour by the
  new control `peak` (default 0.5); it read one texel per block and lost thin lines.
- `glow`: its bright pyramid is a power mean (exponent 6) of each 2 x 2, not an average, so thin lines keep their peak
  (a 1 px line's halo is about 3 x brighter); a uniform area glows exactly as before.
- `fly_tunnel` mirrors its tiles (new control `mirror`, default 1; phase wraps at 2): no seam spokes or rings.
- `blur_dir`, `blur_radial`: past 64 taps each tap reads a mip level as wide as the gap (no comb of copies); a large
  `blur` halves the picture step by step before its reduced-size gaussian (thin lines no longer vanish or double).
- `tile`, `kaleido_polar` get mipmaps (no moire) and every mirrored lookup passes a correctly signed footprint.
- Generators: periodic lines take their pixel footprint from the continuous coordinate (no ghost line mid-gap in
  `rings`, `grid`, `tunnel_lines`); wide tunnel lines have soft edges; `noise` drifts round a closed path whose period
  is the phase wrap (no cut); a generator's dive_out fades its alpha.
- The output flash limiter also counts flashes per PIXEL (pass `flash_px`; a fine checker or stripes that invert keep
  every cell mean still, so the cell counter alone missed them); the share of hot pixels joins the area rule. It is a
  runtime switch, `Compositor.set_flash_limit(on)` (clean state on each switch-on, weights kept, nothing released).
- Limiter onset (review 2026-12-10): a hold is at full strength on the frame it engages (no ramp) and starts at the mean of the
  cell's last full flash, not at the slow average that still remembers what was shown before. What can still pass is what was
  shown before the measurement came back: 4 + lag transitions for a strobe that flips on every frame (lag: frames of readback
  after the two-frame batch), plus the one step into the hold. Measured on the development GPU (lag 0): 4 transitions at 5 to
  30 Hz, was 7. In the model: 5, 6, 7, 8 for lag 0..3 (was 9, 9, 11, 11); the rule's 6 is kept up to lag 1. Open: for later
  readbacks the hold must be decided on the GPU (the limit pass holding a pixel from its own third transition, or the output
  delayed by the measuring lag), which is a change to `compositor.py`.
- Black stays black in a hold: the held state's alpha records per pixel whether it has shown light in this hold. A pixel that
  is black while its cell is lit is ground and keeps its own black (it was lifted to the cell's envelope, 0.26 linear in the
  test); once it shows light it is held like any other pixel for the rest of the hold. Known limit: when a hold begins in a
  strobe's dark phase, black pixels are still lifted until the cell is next lit (at most half a period of the strobe).

### Panel contract for the additions

- `GET /api/meta` (`effects.meta()`): `blends` (17, in order), `key_blends` (show `key_threshold` / `key_soft` sliders, paths
  `layer/<i>/key_threshold`, `layer/<i>/key_soft`, only for these), `effects` (every one now lists `mix`), `selections`
  (now with `depth`; offer it on clips, and say "needs a clip with a depth map" when `live.health`/the compositor reports a
  depth issue), `generators` (`{name: {label, id: "gen:<name>", params}}`: list them in the Sources tab; dropping one on a
  cell sends `{"cmd": "slot_from_generator", "deck", "layer", "column", "generator": name}`), `effect_targets`
  (`["comp", "layer/<i>", "clip/<deck>/<layer>/<column>"]`).
- Comp chain: a COMPOSITION EFFECTS strip (for example next to the master) using the same effect editor with target
  `comp`; values at `comp/fx/<i>/...`; the structure's top level has `effects` (the comp chain, same shape as a layer's).
- Generator slots: the Clip panel shows the `gen` bank (structure `slots[...].gen`) under a GENERATOR heading, paths
  `clip/<d>/<l>/<c>/gen/<ctl>`; the cell has no thumbnail (draw the generator's label).
- The engine's live `values` packet does not yet include `comp/fx/...`, `layer/<i>/key_*` or `.../gen/...` paths (engine
  work, not done here); until then the panel reads their base values from the structure.

### Transport lines this needs (`stage/transport.py`, owned elsewhere; every field is optional and today's plan works)

- Layer values for the luma keys, in `tick` `layers.append(dict(...))`: add `values=lv` (and in `_preview_layer`:
  `values=layer_now.bank.peek()`).
- Comp chain, in the `tick` return: `comp_fx=self._effects(self.comp.effects, dt, sig)`.
- Generators, in `_layer_draws` `out.append(dict(...))`: `gen=slot.gen_values(dt, dict(sig, clip_pos=play.position))`; in
  `_preview_draw`: `gen=slot.gen_peek()`.
- Sound for `spectrum`, in the `tick` return: `audio=dict(level=sig.get("level", 0.0), bands=[sig.get(f"band{i}", 0.0) for i in range(8)])`.


## Procedural scenes, EQ band & Sidechain modulation
- `slot_randomize_gen`: musically randomize a generator clip's parameter bank (undoable, supports NEXT adjust).
- `slot_gen_preset`: apply a named factory preset to a generator clip (undoable, supports NEXT adjust).
- `sidechain_input`: choose an optional external/secondary audio input device for `sidechain` drivers (saved in `settings.json`).


## 3D model clips (2026-12-12)

A `.glb` file (binary glTF 2.0) in `<library>/models/` is a clip with the id `model:<name>`, where `<name>` is the
file name without `.glb`: lower case letters, digits, `-` and `_`, at most 58 characters (`stage/meshes.py`). The models
are made somewhere else (an agent using a CAD tool such as Sculta, or any 3D program) and only played here.

- **Reading** (`stage/meshes.load_glb`, plain numpy, on a worker thread). Every triangle primitive in the default
  scene, through the node tree's transforms, with each material's base colour and the file's own normals where it
  has them (else the face normal). Centred on its bounding box and scaled to fit a sphere of radius 1. Lines, points,
  textures other than the base colour picture (below), glTF skins and animations are ignored. Compressed meshes (Draco, meshopt), external buffers, more than
  `MAX_TRIANGLES` (2 million) and files over 256 MB are refused with the reason. Every read is bounds-checked.
- **Own photo texture** (2026-12-13, for museum scans). A material's `baseColorTexture` whose image is embedded in
  the `.glb` (a `bufferView`, PNG or JPEG, texCoord 0, no texture extension) is decoded with Pillow, scaled so its
  longest side is at most 2048, multiplied by `baseColorFactor`, and carried on the `Mesh` as `texture` with the
  file's `uvs` (glTF and OpenGL both start the picture at the top left, so the rows go up as they are and v is not
  flipped). External URIs, KTX2/basisu, WebP, a second UV set, `KHR_texture_transform` and unreadable or oversized
  pictures fall back to the flat colour, with the reason listed in `stats()["models"]["issues"]`. Only one picture is
  used: the one covering the most triangle corners (chosen after every part is read, because the order of the
  parts says nothing about which is the main surface; a tie keeps the first listed; one that will not decode gives
  way to the next). Parts with another picture (or another factor) keep their flat colour (the per-corner
  `in_tx` attribute, `Mesh.tex_on`). Normal, occlusion and the other textures are ignored.
- **Drawing** (`stage/render/models.py`, `shaders.MODEL_*`). With `own_colors` on and a picture, the surface colour
  is the picture sampled at `v_uv` (mipmapped, texture unit `TEX_UNIT` = 8; 0-5 are the compositor's, 6 the skin, 7 the
  bloom), lit like the flat colour; a skin still replaces it. The GL texture is released with the model (eviction,
  reload, `release`) and its bytes with mip levels are in `stats()["models"]["texture_bytes"]` and the compositor's
  `vram_bytes`. The triangles are drawn with a depth buffer into two
  pictures the size of the target: the lit surface, and the view-space normal and distance per pixel. The `gen_model`
  pass (a generator-style pass, so the draw's x, y, scale, rotate, a dive's zoom and a dive-out's dimming apply) makes
  the clip from those: the surface times `fill`, outlines where the normal or distance jumps (silhouette and creases)
  times `edges` (`width` in pixels), and a rim glow. Around the model the clip is transparent (premultiplied), so it
  is never brightness-keyed on an alpha layer. About 0.25 ms a frame for a few thousand triangles at 480 x 270.
- **Facing by hand** (2026-12-13, object mode): `turn` (appended last in the bank, -1..1 = -180..180 degrees, wraps)
  is added to the integrated spin inside `Models.draw`, so moving it never disturbs the spin's phase and with `speed` 0
  it holds a heading. `roll` (already in the bank for the fly camera, same scale) banks the object about the view
  axis, positive clockwise. `model_view(turn, tilt, size, roll)` composes heading (about the upright axis), then tilt
  (towards the viewer), then roll (about the view axis): `Rz @ Rx @ Ry`, so tilt and roll are screen-relative at any
  heading. In fly mode `turn` is ignored (and `roll` is the camera's barrel roll). Randomize gives `turn` any heading
  and leaves `roll` as set. Like any clip control both can be driven (LFO, audio, MIDI). Changed with this: `roll` used
  to act only in fly mode, so a saved show that set or drives `roll` now also banks the object when `fly` is off.
- **Controls**: the bank `stage.effects.MODEL`, at the generator paths `clip/<d>/<l>/<c>/gen/<ctl>`, so drivers,
  the timeline, looks, Randomize and undo work as for a generator. `speed` is turns per 4 beats (integrated, so a
  driven speed never jumps), `wobble` rocks it once every two beats.
- **The file changing**: checked at most every 2 s; a new modification time reads it again on the worker. A file that
  cannot be read draws nothing; the reason is in the compositor's `stats()["models"]["issues"]`. The safety probe calls
  a model whose file is gone broken (the fallback clip can stand in).
- **Commands**: `slot_from_model` `{deck, layer, column, model}` (a name or a `model:` id) becomes a `slot_set` on the
  HTTP thread when the file exists, else the render thread refuses it with the reason. NEXT and the preview-only rule
  for agents treat it like `slot_from_generator`. The MCP `stage_library_search` lists the models after the clips, and
  `stage_cue clip_id=model:<name>` fills and cues in one move. The assistant sees a `MODELS` line in its state.
- **Panel**: a 3D models list under the generators in the Sources tab, read again when the tab opens; a `3D` tag in
  the grid; the controls under `3D MODEL` in the Clip panel.

### Looks only the 3D pass can make (2026-12-12)

Eleven more controls after the first twelve in `stage.effects.MODEL`, all off by default, so a model that does not use
them draws exactly what it did (checked pixel for pixel) and costs what it did. They are not the effects any clip can
have (trails, kaleidoscope, glow, mirror): each needs the triangles or the depth.

- **Shape** (`MODEL_VERTEX`; each vertex also carries the middle of its triangle, worked out at upload):
  `explode` throws every face out along its own direction, tumbling, and brings it back as the control falls (drive it
  with the bass); `shrink` pulls each face towards its middle, leaving gaps; `twist` (-1..1) turns the top against the
  bottom; `ripple` sends a bulge up the model, one wave every two beats; `copies` (1..12) stands that many round the
  upright axis as instances of the one buffer, `spread` (0..2) their distance from it (0: turned into each other, a
  star; the ring is scaled to stay in the frame).
- **See-through shells** (`MODEL_AURA_FRAGMENT`, a second draw with no depth test, added up in a half-float picture):
  `xray` is the model itself, brightest where a surface turns away; `echo` is four shells of it travelling outwards,
  one leaving each beat and fading as it goes. `MODEL_LOOK.soft_light` levels the sum off below 1 without changing its
  colour, so a pile of shells never burns out to white.
- **Light** (`MODEL_LOOK`, shared by the clip pass `MODEL_MAIN` and the bloom's source `MODEL_NEON`): `iridescence`
  colours the surface by the angle and distance it is seen at; `scan` draws five bands of equal distance that travel
  towards the viewer, one band spacing every two beats; `glow` is a bloom of the lines, rim, shells and bands only
  (the glow effect blooms the whole picture by brightness): that light at half size, halved four more times and added
  back up (`Models._bloom`), levelled off the same way, and part of the clip's alpha.
- **Cost**, GPU time of a whole 1280 x 720 frame on a GTX 1650 Ti, less a black frame: the default look 0.4 ms; one
  look about the same to 0.9 ms; everything at once on an 80,000 triangle model under 5 ms. A pass draws at most
  `models.DRAW_TRIANGLES` triangles: a heavy model gets fewer copies and shells. Nothing here flashes: every control
  is continuous and the shells fade in and out.

### Skins (2026-12-12)

Engine command `slot_skin` `{deck, layer, column, clip_id}`: wrap a library loop onto the 3D model in that cell (no
`clip_id`, or null, takes it off). It is looked up on the HTTP thread like `slot_from_library` and becomes a
`slot_opts` with the clip option `skin` (the library's clip dict, or null), so NEXT, undo and saving work as for any
clip option; only a model slot takes one. The engine keeps a show's skins in its known clips (their paths are looked
up) and the app keeps them loaded. The transport times the skin in its own length: frame = (beat / its beats mod 1) x
its frames. The Clip panel's Skin row takes a loop dragged from the Library, or the loop tapped in the Library with
Use the tapped loop; Clear takes it off. Agents may send it (MCP: a cell command, not a fill).

A model's draw may carry `skin = {clip_id, frame}`: a library clip wrapped onto the surface, the frame already timed
by the transport. The compositor (`_skin`) finds the clip's handle and format as a clip draw does, holds the frame to
the frames that are ready, and hands them to `Models.draw`, which binds the clip on texture unit 6 and samples it in
`MODEL_FRAGMENT` with the cache's own `stage_sample`. No skin, `skin` at 0, a malformed one, or a clip with no frame
ready yet draws the plain model.

- `skin` (0..1, default 1): how much the clip replaces the hue colour (a clip with alpha shows the colour through).
  The lighting still applies.
- `mapping`: 0 box (three flat projections, each face taking the one it faces most), 1 sphere, 2 cylinder about the
  upright axis, 3 the file's own texture coordinates (`Mesh.uvs`, read from TEXCOORD_0; box when the file has none).
  All in the model's own space at rest, so the skin turns with the model and stays on a face that flies off.
- `skin_scale` (0.25..8): repeats. Mappings 0 to 2 mirror every other copy, so the clip's edges always meet themselves
  (a video is not a tile); round the axis the count is a whole even number, so there is no seam.
- `skin_scroll` (-4..4): slides it along the mapping, cycles per 4 beats, integrated in the compositor state.
- `skin_gain` (0..4, 1) multiplies the skin's colour before it is mixed and lit; `skin_floor` (0..1, 0) then keeps the
  result at least that share of the colour the surface had without the skin (`max`, so it only lifts). Both were added
  on 2026-12-14 (appended to the bank) after the fly-through worlds were tried under a dark loop, a bright busy one and
  a high-contrast one: a loop of lines on black left the walls black with only their emissive details showing, and no
  gain can brighten black, hence the floor. Emissive parts ignore the skin altogether, so a world keeps its lights.


### Fly-through (2026-12-13)

With `fly` on, a model is not seen from outside: the camera is inside it and flies along it, the model repeated end to end
without end, for streets between buildings, tunnels and shafts. Eleven controls after `skin_scroll` in
`stage.effects.MODEL` (append-only), all neutral when `fly` is off, so every existing look is pixel-identical (tested).

- **Controls**: `fly` (switch); `fly_speed` (-8..8, default 1) model lengths per 4 beats, negative flies backwards,
  integrated in the compositor state as `st["fly_pos"]` and wrapped mod 1; `axis` 0 Z (glTF forward), 1 X, 2 Y (up a
  shaft); `lane_x`, `lane_y` (-1..1) the camera across the open corridor (below) as a fraction of its half width, clamped
  to 0.9 of it; `look_x`, `look_y` (-1..1) yaw and pitch, 60 degrees at 1; `roll` (-1..1) bank, 180 degrees at 1; `fov`
  (0..1, 0.5) 35 to 110 degrees vertical; `fog` (0..1, 0.5); `gap` (0..1) space between repeats as a fraction of the
  segment. `wobble` sways the lane with the beat (0.4 half widths at 1). Ignored: `speed` (there is no default barrel roll: the
  roll is `roll` alone, +-180 degrees, so a saw LFO on it is a seamless barrel roll), `tilt`, `size`, `rim` (inside a
  street nearly every wall grazes, so rim would wash everything), and the shells (`xray`, `echo`, no second pass).
  Fog is by distance along the way and the far plane and repeats cover it (and enough repeats behind the camera for
  sideways looks). The near plane is computed from the camera's clearance to the corridor wall. Heavy models: copies
  are cut before repeats go below 3 (with fewer than 3, none is kept behind the camera); the cut is listed in
  `Models.stats()['issues']`.
- **Exploring (2026-12-14)**: three controls appended after `orbit`, neutral by default. `fly_glide` (0..1, 0): per cell
  `models.fly_glide_step` eases lane, look, roll, fov, `along` and `reach` with the close flight's critically damped
  spring (roll and along wrap, short way round) and adds a bank from the lane's sideways speed; the compositor eases
  the integrated speed with `fly_speed_step`. `reach` (1..4, 1) multiplies the lane's travel past the corridor's
  edge; `meshes.occupancy` (a 96 x 96 x 128 map of the cells holding surface, grown by one cell, made in the background
  when first needed) and `models.fly_room` hold the camera to the open space on the line from the corridor's middle:
  an exact limit at the slice it is in, and an eased one over the next 0.75 s of flight so a wall coming up moves it
  aside. While the map is being made the camera stays in the corridor. The near plane drops to its floor outside
  the corridor. `along` (0..1, wraps) is added
  to `fly_pos`. `Models.stats()['flying']` lists `at`, the place in the segment, for cells drawn in the last second.
- **Open corridor and emissive**: on the loader thread each model gets `meshes.find_corridor` per axis (cached per
  entry, recomputed on hot reload): the largest clear axis-aligned rectangle through the clear cell nearest the
  centre. Lane 0,0 is its centre, +-1 its edges x 0.9. Nothing clear: the box middle is used and an issue is noted.
  glTF `emissiveFactor` becomes per-vertex `glows`; with own colours on those parts are drawn unlit at full brightness
  and feed the bloom.
  Randomize and the Assistant's manual treat the fly controls like the skin: the operator's choice.
- **Camera and repeats** (`models.fly_plan`, `fly_basis`, `fly_view`, `Models._fly`). The segment length is the model's
  extent along the travel axis (box taken at upload) times (1 + gap). The mesh is drawn instanced at offsets
  (k - frac(fly_pos)) x length for k from -1, so `fly_pos` 0 and 1 draw the same picture: the loop is seamless (tested:
  a whole length later is pixel-equal, with gap, twist too). Repeat count: far plane / length + 3.5, at most 64,
  and copies x repeats x triangles stays within `DRAW_TRIANGLES`. Far plane = `length` x (1.5 + 54 (1 - fog)^2),
  never past what was drawn. Near plane 0.01 x length. The model is first turned into a travel frame (`fly_basis`, a
  rotation, +Y is the way it flies), so twist, ripple and `copies` act about the travel axis: `twist` turns by distance
  from the camera (a swirl that stays put while the walls stream by), `ripple` is a wave once per length that travels
  with the beat, `copies` stands that many round the flight line (a kaleidoscopic tunnel; `spread` moves them off it).
  The model's up is screen up for axes 0 and 1; for axis 2 the model's +Z is.
- **Fog** is in the look pass (`fog_vis` in `MODEL_LOOK`, from the distance in the geo picture): colour and alpha both
  fade to 0 at the far plane, so the layer below shows through; lines, rim, scan bands and bloom fade with it. Inside a
  hollow mesh the faces seen are back faces: the surface shader already flips the normal, so they are lit like fronts.
- **Depth edges**: the old test (relative jump of distance) floods slanted walls when distances run from 0.03 to 60. In
  fly mode each pixel's own plane predicts its neighbour's distance (`z0 (n.r0) / (n.rn)`, r the view ray) and only a
  step off that prediction is an edge; creases come from the normals as before. Orbit mode keeps its test.
  `iridescence` and `scan` measure distance against the far plane in fly mode.
- **Skins** are sampled in the model's own space at rest, so each repeat carries the same skin. In fly mode mappings 1
  and 2 (sphere, cylinder) wrap about the travel axis, and the cylinder's length coordinate runs back and forth over
  exactly one repeat (even whole `skin_scale`), so the walls of a tunnel meet themselves at the joints. The box mapping
  is unchanged: it is seamless only when the skin's period divides the segment.
- **Demo models**: `tools/make_demo_models.py <library>/models` writes `city_street.glb` (axis 0), `tunnel_ribs.glb`
  (axis 0), `shaft.glb` (axis 2), pure numpy, one flat material colour per part. Each segment's two ends have the same
  section and nothing pokes past them (tested), so the extent along the travel axis is the period. It is in the
  export's file list (`tools/export_entheoloom.py`) so the release walkthrough can name it.


### 3D scenes (2026-12-13)

Several 3D models in one 3D space: they drift, bounce off the frame's edges and off each other, are pushed by kicks, or
pass through each other. Measurements for it were taken on the test laptop (GTX 1650 Ti) with the gate below.

- **The clip**: a model cell keeps its own model as member 0 and takes the slot option `scene`, a list of up to 3 more
  model ids (`model.SCENE_MAX`; the same model may come twice). Set with the engine command `slot_scene`
  `{deck, layer, column, models}` (names or ids; `[]` or null takes them off). The engine checks each file on the HTTP
  thread, as `slot_skin` does, and turns it into a `slot_opts` with `scene`, so NEXT, undo, saving and loading work as for
  any clip option. A missing file, a bad name or more than 3 is refused with the reason. Only a model cell takes one.
  Agents may send it (MCP: a cell command, not a fill). The assistant checks the names against MODELS.
- **Controls**: appended to `stage.effects.MODEL` after `turn`: `scene_bounce` (0..1, now 0: see below) how hard they bounce off each
  other, 0 = they pass through each other; `scene_kick` (0..1, 0.5) the push each kick gives; `scene_drift` (0..1, 0.3)
  their wandering speed, up to a frame half height per beat. They do nothing without a scene. `size` is each member's
  radius (x 0.45). Randomize leaves them to the operator. In a scene `fly`, `copies` and `spread` do nothing; the rest of
  the look (colours, edges, explode, `xray`, `echo`, glow, skin...) applies to every member. Each member faces the scene's
  heading (spin, `turn`) turned on by the golden angle per member.
- **Physics** (`stage/scene_physics.py`, pure Python): spheres in a box ASPECT (16/9) wide either way, 1 high, 0.6 deep
  (frame half heights). Walls always bounce. Pairs: equal masses, restitution `scene_bounce`, pushed apart; at 0 no
  response at all. A kick (a step of the audio's `kick_n` counter, at most 4 a tick) adds a push of `scene_kick` x 1.5 half
  heights per beat to every member in a direction drawn from the scene's seed and the kick's number; speed relaxes back to
  the drift speed at 2 per beat. Steps are a fixed grid of 1/120 beat from the first tick, so the motion depends on the beat
  and the kicks, not on how frames slice it (tested bit for bit); a jump forward simulates at most a quarter beat, the beat going
  back holds.
- **Where it runs, and determinism**: one simulation per playing clip (`_Play.scene`, made on the first draw, seeded by the
  slot's uid), stepped once per tick in `Transport._layer_draws`; the draw carries `scene = {models, at: [[x, y, z,
  radius], ...]}`. So every output, the recording and the monitors show the same places. Not in the compositor: its state
  is per pass and the preview pass would simulate differently. A relaunch starts again from the same layout. The motion is
  chaotic: a kick one frame later ends up elsewhere within seconds, so a show with kicks is not the same twice, and a
  recorded or captured loop of a bouncing scene does not loop seamlessly (spin and fly do). A cued scene in the preview
  shows its starting layout, not stepped (`scene_physics.layout`).
- **Drawing** (`Models.draw(..., scene=)`, `Models._draw_scene`): every member that is ready into the one surface and
  geometry picture with one depth clear, so members hide and cut through each other where they meet; the `gen_model`
  look pass, the bloom and the compositor are unchanged. x = +-16/9 maps to the frame's sides whatever the output's
  shape. A member still loading is skipped; a broken one is skipped and listed in `stats()["models"]["issues"]`; members
  past `SCENE_TRIANGLES` (700,000) are left out with a note. The shells (`xray`, `echo`) are drawn for every member. A
  scene of one member at the middle is pixel-identical to the plain model (tested). A malformed `scene` draws the plain
  model.
- **Cost** (`stage/render/bench_scene.py`, the gate; 1280 x 720, GTX 1650 Ti, 4 clip layers with effects as background,
  4 museum scans = 478k triangles): the scene adds 1.5 ms GPU and 0.6 ms CPU submit, wall p95 6.4 ms; with `xray` 2.8 ms
  GPU; the same models as 4 layers cost more (3.0 ms GPU). A simulation tick of 4 members: 0.06 ms at p95 in normal play (about 1 ms at most after a stall).
  Kicks that arrive while the beat stands still are ignored. The gate
  exits 1 past: 2.0 ms GPU, 1.0 ms CPU, 10 ms p95, 3.5 ms GPU with xray, 0.3 ms a tick.
- **Panel**: a Scene row in the Clip panel under Skin: the members as chips with an x each, "Add the tapped model" (tap a
  model in the 3D models list first) or drag a model onto the row, Clear. The scene controls are in the 3D MODEL grid.
- **Crossing glow** (`scene_glow`, 0..1, default 0, appended after `scene_drift`): a line of light where two members'
  surfaces meet. When it is up, each member's view distance is drawn again (MODEL_VERTEX with
  `MODEL_SEAM_DEPTH_FRAGMENT`, so explode, twist and the rest move the seam with the surface) into its own half-size
  picture with one depth buffer, then `MODEL_SEAM_FRAGMENT` lights the pixels where two members' nearest distances are
  within 0.006 + 0.014 x `scene_glow` view units (a falloff, so it fades in as they meet: tested, no frame-to-frame jump)
  and adds it into the shells picture, which the look pass levels off and adds, tinted by `hue` and `saturation`, and
  which the bloom takes. Members that do not touch get nothing (tested). Its programs compile with the other model
  programs, so switching it on mid-show compiles nothing; its pictures are made on first use and kept. Off, it costs
  nothing. The gate checks it at 4 scans (`GATE_GPU_GLOW`).
- **Phasing through is the default (later 2026-12-13)**: the user prefers members phasing in and out of each other to
  bumping. This supersedes the defaults above (the text above is kept as the history):
  - `scene_bounce` now defaults to 0 and is the share of meetings that bounce: a meeting (a pair starting to overlap)
    bounces when a number drawn from the scene's seed and the meeting's count is under it, and the choice holds until the
    pair is apart again. 0 always passes through, 1 always bounces (elastic), 0.3 bumps about one meeting in three. The
    same beats and kicks give the same choices (tested). The pair response is elastic now (restitution no longer scales).
  - Wander: each member's course turns slowly (`scene_physics.WANDER`, rates spread evenly up to 0.5 rad per beat, each
    member its own, from the seed), so members that pass through each other drift apart again. A pass-through that lasts
    more than `LINGER` (2) beats is steered apart gently (`PART`). Tested: no meeting lasts 6 beats (it is about 4 at
    most at the defaults).
  - `scene_phase` (0..1, default 0, appended after `scene_glow`): the members dissolve and come back in turn, one pulse
    per member every `PHASE_BEATS` (8) beats, staggered so at most one is past half at a time; the control is how far.
    `scene_physics.fades(beat, n, amount)` is a function of the beat only, so it loops in 8 beats, the preview shows it,
    and it is drivable like any control (sound, LFO, MIDI). Drawn as a noise cut fixed to the model (`m_fade` in
    MODEL_FRAGMENT, MODEL_AURA_FRAGMENT and the seam depth pass: `discard`, not see-through), so the depth buffer still
    decides what is in front and nothing depends on drawing order or blending. A plain model has `m_fade` 0 (pixel
    identical). The draw's `at` entries take a fifth number, the fade (4 numbers still parse, as fade 0).
  - Ready-made looks: `effects.GEN_PRESETS["model"]` (the generator presets row, `slot_gen_preset`): Drift through, Phase
    in turn, Crossing light, Ghosts, Kick scatter, Sometimes bump, Bumper cars. Most keep `scene_bounce` 0.
  - Randomize now also leaves `scene_glow` and `scene_phase` to the operator.
  - Cost: `scene_phase` 1 adds no measurable GPU over the plain scene (3.25 ms both, two gate runs); the gate checks it (`GATE_GPU_PHASE`, 2.0 ms added).

### 3D shapes and their faces (2026-12-22)

- **Shapes** (`stage/shapes.py`): `objcal` `make` writes a `.glb` of measured sides into the models folder; from then on it is a model
  like any other. One part a face, texture coordinates 0..1 across it (upright, seen from outside); "extras" `stage_shape`,
  `stage_radius_mm`, `stage_faces`, `stage_landmarks`. The loader does not turn such a file inside out.
- **Faces** (`stage/faces.py`): named by the file, else split where the surface turns by more than 30 degrees (at most 64; over
  300,000 triangles: six by direction). `GET /api/model_points` also answers `faces`, `edges`, `edge_sides` and for a shape `radius_mm`.
  What faces show is `wraps` per output in `mapping.json` (`objcal` `face`); a draw with `mapping` 4 carries it as `wrap`. The
  renderer reads a model's faces on its worker the first time they are needed and applies them in the vertex shader.
- **Controls** appended to the model bank, all 0: `unlit`, `even_light`, `edge_glow`, `sweep`, `face_beat`. `face_beat` lights one face
  every two beats and `sweep` crosses in eight; both ease. The flash limiter sees them like any picture.
- **`inset`** (appended after them, default 2, 0 to 8 projector pixels) acts only on a draw with a pose. The look pass finds the nearest
  pixel where the model ends against nothing and fades surface, lines and glow in from `inset` to `inset` + 2; a part of the model in front
  of another is no outline. Shells and bloom are left alone.
- **Edges** (`pose.solve_edges`): `[ax, ay, az, bx, by, bz, x1, y1, x2, y2]`, "this line of the model lies along that line". Only the
  distance across counts. Points give the start when they can, else the pose the session began with. Ops `edge_add`, `edge_move`,
  `edge_nudge`, `edge_del`.
- **Finding it** (`stage/mapping/objmatch.py`, op `auto`, on the worker, refused while performing): what stands off the wall in the last
  scan; ways of standing by outline; then camera and projector solved together so that each photo pixel, seen on the model, is lit by
  its projector pixel, with the flat wall and the outline (to part of a pixel) taking part. The answer becomes ordinary points.
- **Measuring** (`stage/rig/edges.py`): an inset rectangle lit on one face, against the face's own edges under even light.
  `stage/rig/object_room.py` is the simulated room with an object in it, `tools/object_sim.py` runs all of it and draws pictures.
- **Agents**: `make`, `face` and `auto` are refused over MCP with every grant; the edge ops belong to calibrating.
- **Not done.** Lens distortion of the projector, more than one projector on one object, one viewpoint across faces, a clip of its
  own for each face (all share the clip's skin).

### A model on its real object: object calibration (2026-12-14)

**Verified how.** Everything below is tested against a synthetic projector (pure numpy), GL read-backs and the panel
mock. Nothing has been run on a real projector yet: the lens model, the accuracy numbers and the stripe scan are
untested there.

- **The maths, `stage/mapping/pose.py` (pure numpy).** A calibration is a 3 x 4 matrix P from the model's normalised
  space to projector pixels of the output's size (origin top left, y down), `P = K [R | t]`. Three fits: *free*
  (DLT, 11 unknowns, 6 or more points off one plane), *lens* (9 unknowns: one focal length, cx, cy, rotation,
  translation; Levenberg-Marquardt with a numeric Jacobian), *pose* (6 unknowns with a saved lens, 4 or more points,
  may be coplanar). `solve` picks: the saved lens while its fit is within 1.5 x a fresh lens fit plus 0.25 px, else a
  new lens, else the free fit when its leave-one-out error is under half the lens fit's (keystone is on). The gating
  number is the leave-one-out error, never the RMS.
- **What a fit says about itself.** `lens_sure` (the lens is kept for later objects only when the points' depth
  share is at least 0.2, the focal length's standard error at most 15 %, and more than one point is off the face the
  others share); "this face can be read two ways" (a
  flat point set is refined from its mirrored reading too; the lower error wins and a near tie warns);
  "keystone seems to be on"; "the lens seems to have changed"; a point behind the projector is refused.
- **The camera, `stage/render/models.py`.** `pose_view(p, size, points)` turns P into `mv` (GL axes) and `proj`
  (off-centre, from K), near and far from the model's probe points. `Models.draw(..., pose=)` draws with it and
  ignores speed, tilt, wobble, size, turn, roll, the flights and scenes for that draw; the compositor ignores the
  clip's x, y, scale, rotate and dive zoom. Read back: a rendered vertex lands within 0.25 px of P's pixel.
- **The venue data, `stage/mapping/objects.py`.** Per output in `mapping.json`: `objects` (model id -> points, p,
  lens, fit, loo, rms, size, when, stamp) and `lens`. Version stays 1; old files load. They live in the surface
  set's `extra`, so `accept`, `remove` and `lens_clear` are each one step of the Mapping view's undo.
- **The command `objcal`:** `begin`, `point_add`, `point_move`, `point_nudge`, `point_select`, `point_del`, `solve`,
  `accept`, `cancel`, `remove`, `lens_clear`. A session is runtime state. Solving runs on the engine's worker;
  `accept` finishes when the answer arrives. A session ends when its output is removed.
- **The crosshair aid** (`output_pass`): window only, never in the program picture, preview or a recording; at most
  190 / 255 bright over an 85 % black backdrop; hollow dots where the fit puts the unused landmarks.
- **The control.** `projector` is the last control of the `effects.MODEL` bank (append-only). `Transport` adds the
  pose to the draw when it is on and a pose exists; otherwise the model is drawn as usual with a note.
- **Exactness.** The pose is exact on the unmapped path or with one full-frame surface, one output window, and the
  calibration's aspect. Otherwise the live packet says `exact: false` with the reason.
- **Routes.** `GET /api/model_points?model=` (up to 4,000 points with normals, landmarks first: sharp corners, the
  box extremes, and any a file names in `extras.stage_landmarks`); `GET /api/objscan`, `/api/objscan/photo.jpg`,
  `/api/objscan/lookup?x=&y=` (a stripe scan made by `tools/room_scan.py points`, read from `<state>/objscan`).
  `GET /api/mapping` carries the session in full (`objcal`); the live packet `mapping.objects` a small copy and
  the saved poses.
- **Agents.** The assistant sees an `OBJECTS` line and may set `projector`; `objcal` is refused for it. Over MCP
  `objcal` needs the per-stage `mapping` grant; `surf` stays refused with every grant.
- **Not done.** Lens distortion, more than one projector on one object, a pose together with mapping surfaces,
  running the stripe scan inside a live Stage, and the silhouette check after a bump (phase 13 of the plan).

## Assistant: a compact context for a local back end (`stage/assistant_context.py`, built 2026-12-14)

Tests: `tests/stage/test_stage_assistant_context.py`. Measurements: this section; the scripts are in `tools/eval/`
and every raw result in `docs/research/local_model_eval/` (its README says which file backs which number).

**Why.** The manual the Assistant sends (`build_manual`, about 33,000 characters) lists every command with
placeholders. Small local models cannot write commands from that, nor from a short placeholder manual (LFM3 1.7B: 1
right in 10 with the short one and 0 in 10 with the full one; LFM2.5 2.6B 3 in 10; LFM3-VL 2B was not run on it). They can when the text holds only what applies to the show as it is, written out
whole, with three worked examples of which one changes nothing (9 in 11 for both, with a hand-written text).

**What.** `assistant_context.build(structure_json, live, mode, target)` makes that text from the live show: the layers
and what plays or is ready on each, the tempo, then one line per thing that can be done now. Each line is a whole
command with the show's real numbers: opacity and blend of each playing layer, tempo, launch (LIVE) or cue (NEXT) of
each ready clip, a column cue, stop, add an effect, strength and removal of each effect that is there, a 3D model's
close / orbit / size / glide if a model plays, two controls of a playing generator, a loop's speed, a kick pulse and a
slow sweep. Then three examples built from the same lines. No placeholders. Names from the show are reduced to
letters, digits and a few signs, so a clip name cannot pose as an instruction. About 4,500 characters for a four-layer
show.

**Rules kept.** Every line is passed through `check_command` before it is written, and the whole context is applied
to a copy of the show in a test without one error. Nothing the Assistant may not do is ever offered (GO, the pilots,
blackout, master, show files, recording). Aimed at NEXT it offers cues, not launches, and no tempo or stop: every
offered line has `next_refusal(...) == ""`. The answer then goes through `parse_answer` and the same screening, budget
and PREVIEW rule as any other back end's. The context is only what the model reads; it grants nothing.

**Back end.** `assistant_backends.OllamaBackend` (`name` local, `compact = True`): loopback only, processor only
(`num_gpu` 0), `localmodel.plan` threads, JSON format, 4,096-token window, refuses to run when memory is short, lowers
the runner's priority, never downloads. `available()` never waits (it asks Ollama on its own thread, at most every 15
seconds). A back end with `compact` true gets `build(...)` plus the request; the others get the manual as before.

**Measured (2026-12-14, this laptop, 4 threads, temperature 0, one run each).** The requests were written by the same
person who wrote the builder, after the builder, without looking at its examples; the scorer is Stage's own
`parse_answer` plus a check that the commands do what was asked. Set A: 18 requests on a show with a loop, a 3D model,
a generator and an effect. Set B: 16 requests on a second show, written after set A had been used to adjust the
header. Both include two requests to change nothing.

| | set A, first wording | set A, second wording | set B (fresh) |
|---|---|---|---|
| LFM3-VL 2B, compact | 11 / 18 | 12 / 18 | 12 / 16 |
| LFM3 1.7B, compact | 8 / 18 | 12 / 18 | 12 / 16 |
| Claude Haiku, compact | | 18 / 18 | 16 / 16 |
| Claude Haiku, full manual | | 10 / 18 | 10 / 16 |
| Claude Haiku, full manual + the show's lines | | 16 / 18 | 15 / 16 |

Honest reading. (1) The generated context does worse for the small models than the hand-written one did (about 2 in 3
against 9 in 11): these requests use other words than the context ("the statue" for the 3D model, "kill", "swap"),
and there are more lines to choose from. (2) Changing the header to say "do what is asked; only then is commands
empty" moved set A by one request for LFM3-VL 2B (noise) and by four for LFM3 1.7B. Set A was the set used to make
that change, so only set B counts as untouched. (3) Almost every answer parsed and almost nothing was
rejected by the validator: the misses are an empty answer or the wrong line, not an invalid command. (4) The median answer took 7 to 15 s;
other tests were running beside some of the runs, so read that as rough. (5) The scorer accepts fewer equivalent answers
for the full manual than a person would: it counted an effect put on the clip in place of the layer, and a column
counted from 1 as the manual teaches, as wrong (3 of the full manual's misses). Counting those as right the full
manual has 23 of 34 on sets A and B.

**Larger back ends.** A third set, C: 8 requests the manual covers and the compact context does not list (halve the
tempo, add a layer, rename a layer, undo, put a generator in a cell, a layer transition, bypass, a spin). Haiku:
compact 1 / 8, full manual 6 / 8, full manual + the show's lines 6 / 8 (the two misses are a layer counted from 1).
So the compact context is **not** offered in place of the manual for the larger back ends: it loses everything it
does not list. What the measurement does support is giving them the show's own lines beside the manual
(`Assistant.written_out`, on): 37 of 42 over the three sets against 26 of 42 without, and no set got worse. The full
manual alone left most 3D camera requests unanswered (`commands: []`). One run, one model, 42 requests: enough to
switch it on, not to call the size of the gain. Set `written_out = False` to get the prompt as it was.

**After the second review (2026-12-14): a local back end only prepares NEXT.** Everything measured above was done
with the context aimed at LIVE, where it offers launch, stop and tempo, which contradicted what the docs promise for
a small model. Now a `compact` back end's entry is made with target `next` whatever was asked (`Assistant._new_entry`,
`next_only`), so its context holds cues in place of launches and no tempo or stop, and `next_refusal` is applied to
its answer in Suggest mode as well as Do (Apply would send it). A request that was aimed at LIVE gets a note. Measured
again that way (`ctxbench_local_next.log`): LFM3-VL 2B 9 of 18 on set A and 9 of 16 on set B by the unchanged scorer.
Two requests in each set (a tempo change, a stop) cannot be done in NEXT; on set B two more answers were the cue for
the clip asked for, which the scorer counts as wrong (it expects a launch), so 11 of 16 by a fair reading. On set A
"Start the wormhole loop" got no command at all. The local model is the less able and the more restricted tool; it is
there for a show with no connection.

The back end also asks the co-pilot's governor (`LocalPicker.aside`, fed by the engine whenever a picker is attached)
before and while it works, and ends the request when the show is struggling. Stop and a timeout close its own
connection (`http.client`, no proxy), which ends the generation in Ollama: on the real server the runner used 7.9 s of
processor time in 2 s while working and 0.0 s in the 2 s after Stop.

**Not done.** No test with a person's real requests during a set. No test of the compact context with other small
models. The examples are always about opacity and glow, so the model has seen no worked launch or 3D example. A
larger show (more than six layers, more than four ready clips) is cut to the first ones and the model is not told.

## Assistant: a manual in pages (planned 2026-12-23, not built)

The manual is at its limit: 37,234 of 37,300 bytes. The limit was 37,000 until commit 42adb3f (figures) raised it, when live hands, hand play, fairies and figures came together. That bought days, not room. So three parts become pages of their own: **3d** (looks and flying of
models, morphs, the model commands, 3.4 KB), **timeline** (1.8 KB), **motions and selections** (2.9 KB). One line for each stays: what it is for, and its name. The first page is then about 29.5 KB.

- The program adds a page by itself when the state or the request calls for it. In doubt it adds it: a few KB cost less than a second round. The guess has to work for other languages and loose wording.
- Otherwise the assistant answers `{"need": ["timeline"]}` and is asked again with that page. One extra round for a request at most.
- No rule of consent or care, and no name of a feature, may stand only on a page that may not have been fetched. A test checks it. Commands of a page that was not fetched stay valid.
- Measured before and after with the same requests: was the right command chosen, and how long did it take. The sets A and B and the scripts above (`tools/eval/`) are the start. The small local models do not read this manual but the compact context, so they have to stay as good as they were; whether pages help a local model that gets the manual is measured too.
- A branch of its own, after the open branches are merged, since they all touch `stage/assistant.py`.

## Local model

A small model may run on this computer (`stage/localmodel.py`). The picture and the sound come first: processor only,
at most 4 threads (a quarter of the machine), below normal priority, at least 4 GB left free, half as often on battery,
and it stands aside when the frame rate or the audio falls behind. It picks one move from a list Stage makes, so an
answer is a valid move or nothing. Only a server on this computer is asked. Not yet wired into Stage.

Chosen 2026-12-14 (Ollama, this laptop, 4 threads): LFM3-VL-2B picked the right move 30 of 30 times (10 requests, three
orderings, 23 moves), LFM3-1.7B 27, LFM2.5-2.6B 22. None could write commands itself. Brightness of a still is measured
(`exposure`); the vision model is asked only what counting cannot tell.

**Wired into Stage (2026-12-14).** Tests: `tests/stage/test_stage_localmodel.py`, `test_stage_copilot_local.py`,
`tests/entheoloom/test_model_setup.py`.

- **One name.** `localmodel.DEFAULT_MODEL = "hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M"`; `MODEL_INFO` holds its source,
  size, licence and the licence's main condition; `SETUP_HINT = "run: entheoloom model"`. `--local-model NAME` picks
  another for one run. The repository ships no weights (a test lists the tracked files).
- **Co-pilot source `local`** (`copilot {source: "local", look?: bool}`). As `ai`, the co-pilot makes its own best
  `AI_OPTIONS` (4) ideas and asks for a pick, through `Engine.copilot_local` (set by `attach_local_model`). Each
  option carries `kinds`, the commands the idea would send. `localmodel.menu` lists only options whose every kind is
  in `CUE_ONLY` (`cue_column`, `cue_cell`, `cue_only`, `uncue`), so GO, launches, stops, the pilots' switches, tempo and
  safety controls cannot be on the list whatever a caller passes. This rule comes from a measurement: asked "that's
  perfect, don't touch anything" with a 31-move menu, LFM3-VL 2B chose "press GO on what is cued" both times. So
  the model never decides whether to act: the co-pilot's cadence, the operator's own cue, the Full show and the
  governor do. No pick (missing model, standing aside, busy, a bad answer, on battery every other time) falls back to
  the pilot's own idea with a note that says why.
- **`LocalPicker`.** `ask(context, done)` returns at once; the model answers on one worker thread, one question at a
  time. `sample(fps, audio_behind)` feeds the `Governor` about once a second from `Engine._local_frame`: the smoothed
  frame rate against the best this run has held (or `Engine.target_fps`; changed after the second review to the
  median of the last minute, see the end of this section), and whether the sound input reported a
  dropped block since the last sample. `status()` is the live key `copilot.local: {state, reason, model, hint,
  latency_s, wait_s, picks}` with state off | ready | thinking | aside | missing | no_ollama | memory | error.
  `probe()` runs when the source is chosen, so the panel can say `run: entheoloom model` before the first idea.
- **Looking** (`look`, off by default): one question in `LOOK_EVERY` (4) the engine hands it a still of the OUTPUT
  monitor (`Engine._local_still`): never while a live source that is not a Spout sender is open, never a picture older
  than two seconds, never more than `STILL_MAX` bytes. The model answers `busyness` and `clear_subject`; `exposure` is
  counted from the pixels. All three go into the text of the next questions.
- **`entheoloom model`** (`entheoloom/model_setup.py`): Ollama found and answering, disk (size + 1 GB) and memory
  (`plan`) checked, the model, source, size and licence said, then `ollama pull`. It never installs Ollama. `--check`,
  `--model`, `--force`. Every outside call is injected (`Env`), so the tests download nothing.
- **Request wording.** "Choose the idea whose energy is closest to the energy of the music." picked the closest of
  four 11 times in 16 on this laptop; "fits the music best" 7 in 16. Sixteen cases of my own: a hint, not a result.
  (`tools/eval/wording.py`; run twice, the same counts both times.)

**Wider test (2026-12-14).** LFM3-VL 2B, 31 requests from a 31-move menu in two orders, 4 threads: 56 of 62 right,
median 5.2 s. Layers 8/8, effects 8/8, sound reactions 6/6, 3D looks 6/6, tempo 4/4, generators, selections and
transitions 2/2 each, launch 7/8, 3D flight 7/8, pilot 3/4, sweep 1/2. Restraint 0/2: asked to change nothing it chose
"press GO on what is cued" both times, and twice confused GO with starting the auto-pilot. Hence the rule above that
its menu can hold cues only. None of this measures taste: whether its pick is a better look than the pilot's own was
not tested.

**After the second review (2026-12-14).** Scripts and raw results for every number in this section:
`tools/eval/` and `docs/research/local_model_eval/`. Changes:
- Requests go through an opener with `ProxyHandler({})`: a proxy in the environment or the system settings never
  sees a request to 127.0.0.1.
- The runner is found in the system's process list (`processes()`: Toolhelp on Windows, `/proc` on Linux; no
  `tasklist`, so no console window can appear over the output). A runner is `llama-server` / `ollama_llama_server`
  by name, or a child of an `ollama` process that is itself named `ollama` (the "ollama runner" form). On this laptop
  (Ollama 0.40.21) the runner is `llama-server.exe` under `ollama.exe`, and it was found and set to below normal;
  the "ollama runner" form is covered by a test only. The lookup runs once for each load of the model: on the first
  answer and on any reply whose `load_duration` is over half a second (3.2 s for a load here, 0.02 s when loaded).
- "The frame rate dropped" is measured against `Engine.target_fps` (the app sets 60 when its loop is paced: hidden
  or `--no-vsync`) or else against the median of the last 60 one-second samples, not against the best rate ever seen.
  One fast moment cannot raise a median, and a show that settles at another rate becomes the measure within a minute.
- The governor is fed whenever a picker is attached, also with the co-pilot off, because the Assistant's local back
  end asks it too.
- Looking: while **look** is on, the engine asks the monitor for the output picture once a second, since asking is
  what keeps the monitor making them (before, a picture was only there if the panel happened to be showing it). The
  JPEG is decoded on the model's thread. A picture is not used if a camera was open within two seconds before it was
  made, and none is asked for while a camera is open.
- Labels, the part of the track and tags are put into the model's text as one printable line each.

## 3D morphs (2026-12-14)

One 3D model re-forms into another: not a cross-fade of two pictures but one surface that bends from the first form to
the second, opening and closing holes on the way. Asked for as "objects morphing into each other" the way people
describe visions. Plan and test list: `docs/MORPH_PLAN.md`.

- **Why distance fields.** Two triangle meshes have no common vertices to move between, and museum scans have
  different topology, holes and open backs. A signed distance field (the distance to the surface at every point,
  negative inside) of each model can be blended point by point, and the blend's zero level is a new closed surface at
  every moment: topology changes for free.
- **Making a field** (`stage/sdf.py`, pure numpy, no new dependency). `RES` 96 voxels each way over -1.15..1.15 (the
  model is fitted to radius 1), one voxel 0.024. Points are scattered over every triangle (one per quarter voxel area,
  at most 3 million); each voxel beside the surface keeps its nearest point (so the distance there is better than a
  voxel); the distance then spreads to the whole cube with a separable min-plus transform (exact for the seeds, short
  by up to a voxel far away, never long: a safe marching step). **Sign**: the outside is flooded from the cube's faces
  through voxels at least 2 voxels from any surface (so cracks up to about 4 voxels do not let it in), then brought up
  to the surface; what is not reached is inside. Beside the surface each triangle's facing decides the side, after it
  has been checked against the flood (so inward-facing files work, and where the facing agrees with nothing the
  neighbours decide). **Open surfaces**: surface with no inside within five voxels gets a skin one voxel thick each
  way, so a relief, a bowl or a sheet is a thin shell instead of nothing; a model that is nearly all like that is
  reported in `stats()["models"]["issues"]` ("open or leaky surface: drawn as a thin shell in a morph"). A light blur
  takes the sampling noise out. The **colour volume** (same size, RGB8) holds the nearest surface colour (the
  material's, or the embedded photo texture sampled at the point), filled outwards through a pyramid.
  Stored as float16 + uint8, 4.4 MB a model on the graphics card. Measured on the test laptop's CPU (i7, one thread,
  while another program was rendering): 0.9 s for a 100-triangle Sculta model, 1.3 to 4.8 s for 100k to 166k triangle
  scans. Kept on disk in `<models>/.morph-cache/<name>@v<VERSION>-<res>-<mtime>-<size>.npz`, so the next start reads it
  in milliseconds; a model written again gets a new field and the old file is removed; a cache that cannot be read or
  written is ignored.
- **Drawing** (`stage/render/morphs.py`, `shaders.MORPH_FIELD`, `MORPH_COARSE`, `MORPH_FRAGMENT`). Two 3D textures a
  model (R16F distances, RGB8 colours, linear filtering). `field()` blends two of them; a ray is marched through it per
  pixel inside the ball that holds the form. Two passes: a **coarse** pass at a third of the size each way (a ninth of
  the pixels, 56 steps at most) stops as soon as the surface is inside the pixel's cone and writes the distance; the
  **full** pass starts just before the nearest of the four coarse distances round it, takes at most 24 steps, finds
  the normal with four more field reads and shades. Pixels with nothing near them cost four texel reads. This is where
  the build differs from the first suggestion (march everything at reduced size and scale up): silhouettes and edge
  lines stay at full sharpness and the cost is about the same.
  It writes exactly what the triangle pass writes (`surf`: the lit colour; `geo`: view normal and distance) plus the
  guide lines into a third picture that is read as the see-through shells are. So `gen_model`, the outline and crease
  detection, rim, iridescence, scan, the bloom, the transform, the alpha and every clip effect are unchanged code.
  Texture units 9 to 13 (0-5 the compositor's, 6 skin, 7 bloom, 8 the model's picture).
- **The four modes** (`morph_mode`, or forced by the transition kind). All are exactly the first model at 0 and the
  second at 1 (tested against mode 0's ends).
  0 **reform**: `mix(a, b, t)` where t leads or lags from place to place by a smooth pattern (scaled by `morph_flow`
  and by how far into the change it is), so contours bend across at different moments and reconnect.
  1 **melt**: a front comes down the form; above it the new form has set, at the front the surface bulges and the
  field is read from higher up so matter sags and drips.
  2 **unfold**: the same with a front that opens round the upright axis from one side, the surface pushed out at the
  seam.
  3 **evert**: a ball centred a third of a radius towards the camera grows and is cut out of the old form (smooth
  maximum), while the new form grows from an eighth of its size inside it (smooth minimum): the middle opens toward
  the viewer and shows what is inside.
- **The rest of the look.** Guide lines (`morph_lines`): level lines of a - b (how far apart the two forms are at this
  point of the surface), which is where the change is going; they flow with the beat and exist only during a change.
  Colour drift (`morph_color`): thin-film colours by view angle, height and a - b, moving 0.1 cycle a beat.
  `morph_dive`: the view comes up to 30 % closer at the middle of a change (never into the form). `copies`: a mirror
  fold round the upright axis (each copy the mirror of its neighbour), so all copies are one field and change
  together at the cost of one; this differs from the triangle pass, whose copies are not mirrored. `morph_wave`: a
  low-frequency warp of space whose size follows the bass (`bands[0..1]`, followed with a 0.3 s time constant so the
  waves are slow); `morph_shiver`: a 0.01 ripple of the distance at high spatial frequency whose size follows the
  highs (`bands[5..7]`, 0.07 s). In a transition both are scaled by how far into the change it is, so the ends meet
  the triangles; a chain keeps 35 % of them on its forms.
- **Timing** (`stage/morph.py`, pure). `ease(u, snap)`: at snap 1 the old form is held for 30 % of the time, the change
  rushes (it arrives before 60 % of the time), runs at most 10 % past the new form and settles on it, held again.
  Stateless, so scrubbing by hand shows the same thing. `chain` places the `morph` control (0..1 is once round, it
  wraps) plus the forms travelled by `morph_speed` (integrated in the compositor state like the spin) on the chain.
- **Three ways in.**
  1. Transition kinds `morph3d`, `melt3d`, `unfold3d`, `evert3d` (appended to `model.TRANSITIONS`; the first uses
     the incoming clip's `morph_mode`). In `Transport._layer_draws`, when both the leaving and the arriving clip are
     3D models, the layer gets **one** draw: the arriving clip's, with `morph = {models: [old, new], pos: progress,
     mode, back: {clip_id}}`, opacity, place and model controls blended from the old clip's to the new one's
     (`morph.blend_values`: numbers glide, wrapping ones the short way, switches halfway; the morph controls are the
     new clip's), the skin changing over halfway, effects the new clip's. The compositor carries the old clip's spin
     into the new one's. Anything else (a loop on either side, a stop) is a fade of the same length.
  2. The slot option `morph` (engine command `slot_morph` `{deck, layer, column, models}`, checked and turned into
     `slot_opts` as `slot_scene` is; up to `MORPH_MAX` 4 more models). Its draw carries `morph = {models}` and the
     compositor places it. A transition out of a chain starts from the form the `morph` control is nearest to.
  3. The Full show (`showpilot.MORPH_TRANSITION`, switch `morph`, on by default): a GO that puts a different 3D model
     where a 3D model plays takes a morph kind in turn per style, twice the fade's length or more. A drop still cuts.
- **Never a blank frame.** A draw lists the models whose fields should be ready (`morph_warm`: the clip's own chain;
  every model of the layer's row when the layer or clip transition is a morph kind; a cued model in the preview).
  While a field is being made the nearer of the two models is drawn as triangles. A transition keeps the arriving
  model's triangles loaded so the hand-back at the end is immediate.
- **No freeze in the middle.** The models in `morph_warm` are loaded as triangles as well as fields. Before this the
  arriving model's triangles were asked for when the morph began and arrived about 1.5 s later: uploading a 150k
  triangle scan then held the frame for about half a second (render 190 to 250 ms, then the wait for the card 330 to
  390 ms), in the middle of the change. Measured in a 77 s recording of 7 morphs: 48 repeated frames of 2320 in five
  clusters before, 5 of 2318 after (the uploads now happen when the cells are filled). A model's first plain launch
  still has this upload, as before this feature.
- **Known limits.** (1) A transition swaps triangles for the field picture at its start and back at its end; at 96
  voxels fine detail and photo textures are softer, so there is a small visible softening at those two moments
  (the timing's hold makes it brief, the motion hides most of it). A chain is always drawn from fields. (2) `explode`,
  `shrink`, `twist`, `ripple`, `xray`, `echo`, the fly-through and a scene do not act during a morph. (3) Thin parts
  under about two voxels (0.05 of the model's radius) thicken or vanish. (4) The skin's mapping 3 (own texture
  coordinates) falls back to the box mapping.
- **Safety.** The protection is the existing output flash limiter, which runs after a morph as after everything else;
  a morph has no rate or gain caps of its own. What the design does is avoid making flashes: every term is continuous
  in time and smooth over the surface, the guide lines and colour drift are scaled by `bump` (0 on a form), and the
  lines go through `soft_light` like the shells. A hard-driven fast morph is still as busy as a fast-spinning model,
  not calmer: contours and colour bands cross the picture. Measured at 640 x 360 on the limiter's own grid (32 x 18)
  and by its rule (a flash is two opposing luminance steps of 0.10; the limit is more than 3 a second over a quarter
  of the picture), two museum scans, 60 frames a second, full-scale sound:
  - a 2 beat change at 174 BPM (0.69 s, the shortest the Full show makes at a fast tempo): cells with more than 3
    flashes in the second around it are 0 to 0.9 % with the controls at their defaults and 1.0 to 2.1 % with every
    morph control at 1 (the rule's threshold is 25 %);
  - a 2 s change with everything at 1: cells with 4 or more flashes in the 2 s are 3 to 7 % (up to 12 % with
    `morph_snap` 0, because the change then fills the whole time), 0.3 to 1 % with the morph controls at 0; the worst
    frame-to-frame step of mean luminance is 0.015. The same model as triangles gives 6 % at `speed` 1 and 0 % at the
    default look.
  `test_a_fast_morph_with_everything_up_stays_far_inside_the_flash_rule` (small test fields, 6 pixel cells) is a
  regression guard on this, not the protection.
- **Measured** (GTX 1650 Ti Max-Q 4 GB, 1280 x 720, `python -m stage.render.bench_morph`, over a background of 4 clip
  layers with effects; GPU time added to the background alone): the model as triangles 0.8 ms; a morph at its middle
  0.8 to 0.9 ms in every mode; everything up (lines, colour, waves, tremble, glow, 4 copies) 1.2 ms; filling the
  frame 1.1 ms; wall p95 7.5 ms a frame. So the picture is shaded at full size; the only
  reduced-size part is the coarse search pass (a third of the size each way), which is part of the design above, and
  no further reduction was needed. Two fields
  are 8.8 MB of graphics memory (4.4 MB a model, at most 10 kept). The recorded demo (8 models, 3 layers, recording
  on) ran at 37 to 62 frames a second while another program was using the card. The gates in the script: 2 ms a
  morph, 3 ms everything up or filling the frame, 12 ms wall p95.
- **Old shows.** The ten controls are appended to `effects.MODEL` and do nothing without a morph (tested pixel for
  pixel); `morph` is one more slot option that defaults to none; the transition kinds are appended. No field is made
  and no shader compiled until a morph is first drawn or asked for.

## Perception morphs (2026-12-14)

A second family of 3D morphs, kept beside the first (`morph3d` and its three modes are unchanged). The first blends
two shapes. These change how one picture is *read*: its depth, its figure and ground, the side it is seen from, what it
is made of. Modes 4 to 7 of `morph_mode`, kinds `hollow3d`, `flat3d`, `pivot3d`, `nest3d`.

- **Why not the distance fields.** A first sketch drew these from the 96 cubed fields and was soft. Here both models
  are drawn as triangles, with the clip's look and skin, from the clip's camera, and the picture is made from those
  two renders: colour (already lit) and the geometry buffer (view normal and depth). So detail is the model's own, a
  video skin needs nothing special, and no field has to be built (a perception morph can start at once).
  `stage/render/percepts.py`: `grab` copies each model's two textures and builds a height map (r: height towards the
  camera, g: covered, b: distance to the outline, by a jump flood at a quarter size); `render` draws one full-frame
  pass for the mode. At the two ends nothing of this runs: the plain model is drawn, so the hand-over is exact.
- **Hollow** (4). The picture is a relief of the height map, ray-marched from a camera that sways a little
  (`morph_flow`). The height goes through zero and negative: the form is pushed in like the inside of a mask, while its
  colours stay the lit picture, so the light gives no hint (the hollow-mask illusion); only the sway tells. Then the
  second model's relief rises through it.
- **Flat** (5). The relief sinks to a sheet; contour lines of the height (`morph_lines`) stay as ink. Outside the
  outline the height continues (nearest point of the outline, minus the distance), so every line is a closed curve
  that runs on round the form: none is broken at the outline or at the change. On the sheet the heights go from the
  first model's to the second's (the lines move across, they never fade out and in), the space round the form lights
  while the form dims (figure and ground change over), and the second rises. No line is drawn on a level face.
- **Pivot** (6). One solid: the cone through the first model's outline cut by the cone through the second's, set a
  quarter turn apart, inside a ball. The camera goes a quarter turn. Each wall carries the other model's picture, the
  ball's face the picture of the end the view is at. The hit is refined by bisection on the full-size mask, so
  outlines have no steps.
- **Nest** (7). The first model's picture is printed with small copies of the second: three sizes, each 2.6 times
  finer and turned against the last, jittered and leaning (not a grid), the finest coming in as the view goes in. The
  view goes into the middle copy (6 times) until it is the frame, then the rest fades.
- **Copies** make a mirrored ring of the picture (the kaleidoscope fold on the screen place), so 4 or 6 copies change
  as one.
- **Time.** `morph.percept_plan(mode, t)` is pure and holds each recognisable form; the outer time is
  `morph.percept_ease` (even, with a short hold), not the elastic rush of the first family, which crammed the change
  into a third of its length. Bass moves slow waves through the relief (`morph_wave`), highs tremble the lines
  (`morph_shiver`).
- **Safety.** The output flash limiter is the protection, as for everything. Measured before it (640 x 360, the
  limiter's 32 x 18 cells, share of cells with more than 3 flashes in any second; the rule allows 25 %), Lincoln into
  the Cosmic Buddha: a 4 second change with a show look: hollow 0.9 %, flat 0.0 %, pivot 1.2 %, nest 7.5 %. Every
  morph control at 1 with full-scale sound, 4 s: 0.3 %, 0.2 %, 4.9 %, 12.7 %; 2 s: 0.7 %, 0.0 %, 17.9 %, 19.1 %. Worst
  frame-to-frame step of mean brightness 0.08 (pivot, 2 s). So pivot and nest need 8 beats or more; shorter and
  everything up they come near the rule and the limiter, when switched on, may dim them. What was done to get there: copies are a gentle
  print on the first model (not bright on dark), the enlarged ground dims to a third on the way in, lines dim while
  they move, no lines on the pivot's walls. The test boxes with every line control up reach 14 % in the flat mode
  (flat faces at a small size); the guard test allows 20 %.
- **Measured** (GTX 1650 Ti Max-Q 4 GB, 1280 x 720, `bench_morph`, over a background of 4 clip layers at 1.58 ms GPU;
  Lincoln 99k triangles into the Buddha 150k): added GPU time hollow 2.5 ms, flat 3.0, pivot 2.4, nest 3.9; everything
  up with 4 copies: hollow 4.4, pivot 2.8, nest 4.0 (the first family: 0.8). Wall p95 6.6 to 8.9 ms of the 16.7 a
  frame has. Gates: 5 ms, 6 ms everything up. Memory: about 66 bytes a pixel of the model picture (61 MB at 1280 x 720).
- **Known limits.** (1) The cost is two triangle draws, so two very large scans cost more than one. (2) The relief
  and the pivot know only what the camera sees: the pivot's "side" is the second model's front picture, not its true
  side. (3) In a close flight (`fly`) or a scene the perception modes draw the plain object view. (4) A model still
  loading shows the other one meanwhile (never a blank frame).

## Fluid morph styles: smoke and mercury (2026-12-14)

Two more ways one model becomes the next, asked for after the perception family: "more like mercury moves, more like
how smoke drafts reassemble into form". `morph_mode` 8 and 9, kinds `smoke3d` and `mercury3d`, and two controls
appended to the bank: `morph_fluid` (how fluid, both) and `morph_chrome` (a mirror finish, any field mode).

- **Mercury** (9) is a field mode (`MORPH_FRAGMENT`, field 4). One liquid: the old form draws in (thin parts first)
  while the new swells out, joined by a wide smooth union, so necks stretch between them and pinch off; five drops
  leave the old form, fly an arc and are taken up by the new. The new form is nearly whole before the old lets go (a
  first version eroded both at once and a thin scan vanished in the middle: liquid keeps its amount). Overshoot and
  settle are `morph.ease` (`morph_snap`). `morph_fluid` widens the join and grows the drops.
- **The mirror finish** (`morph_chrome`) reflects a made-up room (bright above, dark below, two soft strip lights)
  in the surface, tinted by the colour or the skin under it, so it works beside a video skin. In a transition it
  comes and goes with the change (the two ends are the plain triangles).
- **Smoke** (8) is made from the two models' pictures like the perception family (`percepts.py`). The matter is
  points: one for every third pixel of each model's picture, placed in depth by the geometry buffer. A point of the
  first model ends on the second at the nearest covered place a part-turn round the middle; a point of the second
  starts on the first the same way. The same points make the first form, the air between and the second form:
  nothing fades. On the way they ride a divergence-free flow (the curl of a slow potential, three sizes), a draft
  round the upright axis and one upwards; they leave and arrive by height, layer by layer. They are added up and
  resolved to a picture; the solid model is shown for the first and last sixth of the time, over the points that
  already stand on it (the condensing).
- **Safety and cost** (640 x 360, share of cells over 3 flashes in any second; the rule allows 25 %; Lincoln into the
  winged guardian): show look, 4 s: smoke 0.2 %, mercury with the finish 0.9 %; everything at 1: 4 s 1.2 % and 6.8 %,
  2 s 3.1 % and 2.8 %. Added GPU time at 1280 x 720 on the GTX 1650 Ti: smoke 2.3 ms (about 204,000 points), mercury
  1.4 ms; wall p95 under 8 ms.
- **Known limits.** (1) Smoke is a soft, dense haze with the form's shading still in it rather than hair-fine wisps:
  the model picture has no half-covered places (coverage is on or off), so thin haze under a tenth is left out.
  (2) Smoke points come from what the camera sees of each model. (3) Mercury's drops fly fixed arcs, they are not a
  simulation. (4) With `morph_snap` high the liquid moves in a third of the time; 0.3 to 0.5 reads better.

### After review (2026-12-14): lengths, graphics memory, the projector pose

- **The Full show never gives the pivot or the nest under 8 beats** (`showpilot.morph_transition`, `MORPH_SLOW`,
  `MORPH_MIN_BEATS`). The flow and peak styles use 4 and 2 beats for the other kinds; at those lengths these two came
  near the flash rule (the numbers above), so the pilot was contradicting this document.
- **Render targets are let go.** A perception or fluid morph holds about 66 bytes a pixel of render targets (137 MB
  at 1920 x 1080, 547 MB at 3840 x 2160), a field morph about 21. They were kept until the program ended. Now each
  target set not drawn into for 4 seconds (`IDLE_S`) is released, and made again by the next morph (`Models.tidy`,
  called once a frame by the compositor, so it also happens when no model is on screen). The fields stay: they take
  seconds to build. The field morphs' targets are now counted in the video memory figure too.
- **Triangles loaded ahead have a byte budget.** `morph_warm` can list a whole row of scans. They are loaded in the
  list's order (the clip's own chain first), one at a time, until those kept ready take `WARM_BUDGET` (300 MB) of
  video memory; the rest load when a morph draws them (which costs the short freeze the pre-loading was added to
  avoid, but only past the budget). The models a morph is drawing are always loaded. The older limit on all models
  (`GPU_BUDGET`, 1.2 GB, least recently used first) still applies on top.
- **Smoke at large sizes.** The points are laid out on at most 1280 x 720 (`percepts.smoke_grid`): 204,000 of them
  at any larger size, each covering its share of the picture.
- **A morph ignores the projector pose.** A cell with `projector` on and a calibrated pose is drawn as the plain
  object view while it is a morph (any mode): the morph's camera is the clip's own. So a morph on a mapped object
  does not sit on the object; use a fade there.

## Hands-on flying (`stage/humanfly.py`, built 2026-12-14)

A human flies the playing 3D model by hand: its camera, or the model itself, with held keys or the panel's pads. It is
not a second camera system. `HumanFly` (pure Python, no clock of its own) turns five axes into `set` commands on the
controls the clip already has, so the renderer's own smoothing (`fly_glide`, `glide`), the flight pilot, the panel's
sliders, MIDI and a saved show all see ordinary values.

**Axes.** `x` left / right, `z` back / forward, `y` down / up, `lx` and `ly` look or turn; each -1..1. What they move
depends on the mode (`camera` or `model`) and on the clip (`fly` on or off):

| | x | y | z | lx | ly |
|---|---|---|---|---|---|
| camera, fly-through (`fly` on) | `lane_x` | `lane_y` | `along` | `look_x` | `look_y` |
| camera, round an object | `orbit` | `aim_y` | `close` | `aim_x` | `graze` |
| model | `turn` | `roll` | `size` | `turn` | `tilt` |

**Motion.** An axis sets a target speed (`MAP`: units of the control a second); the speed runs to it exponentially with
`ACCEL_S` 0.18 s when it grows or reverses and `DAMP_S` 0.30 s when the key is let go, and is rest below `STILL` (3 %
of the full speed, about a second after letting go). The step is `speed * dt` with the exponential taken over `dt`, so
the path is the same at any frame rate (tests: one second of flight at 24, 30 and 144 fps ends within 0.016 of the 60
fps result); `dt` is capped at `MAX_DT` 0.1 s, so a stalled frame cannot throw the camera. Shift is `FAST` (2x), Ctrl
or Z `SLOW` (0.3x). A control stops at the end of its range (and the speed is dropped, so it comes straight back off
it); `turn`, `orbit` and `along` wrap. Close up the same keys turn slower (`near_scale`): with the camera on the
surface (`close` 1) orbit, aim and graze run at a quarter speed, and a model larger than its usual size turns slower
in proportion. The fastest turn is a model with Shift held: 72 degrees a second.

**The command.** `{"cmd": "humanfly", on?, mode?: "camera"|"model", toggle?: "on"|"mode", idle_s?: 1..120,
on_output?, axes?: {x y z lx ly}, for_s?: 0.1..30, fast?, slow?, stop?, reset?}`. Checked whole before anything
changes. Off at every start, never saved. `stop` zeroes the axes and the speeds; `reset` puts the controls the hand
moved on this clip back to what they were before it first moved them (the clip's values, or wherever the pilot had
them). Held axes let go by themselves after `HOLD_S` 1.5 s unless the sender repeats them (the panel and the output
window repeat every 0.5 s while something is held) or gave `for_s`: a lost connection or a lost focus never leaves the
camera flying. The moves themselves are applied on the render thread each frame (`Engine._humanfly_frame`, not
queued: a held key is 60 small steps a second) on the playing model of the highest layer of the current deck. With
no model playing nothing moves. Measured: an engine frame with three axes held costs 80 microseconds more than one
with flying off (323 against 243, `Engine.frame` on the test show).

**Who has the controls.** The hand "holds" from its first move until `idle_s` (8 s unless changed) after the last
one. While it holds:
- the flight pilot (`_flight_frame`) writes nothing and puts nothing back; when the hand lets go, the pilot is reset
  and starts its next move from where the hand left the camera;
- the Full show does not replace that layer's clip (the layer joins `ShowPilot.keep`, shown as `flight.holding`); its
  scenes on the other layers go on, and `humanfly` is in `PILOT_NOT_OPERATOR`, so flying does not pause the Full show
  the way touching a slider does;
- a `set` from an AI (`source` assistant, agent or mcp) on one of the flown model's camera or pose controls
  (`humanfly.CONTROLS`) is refused with an error line; the human's own slider or MIDI is not.
Switching `on` without touching anything holds nothing: the pilot flies until the first key.

**Live packet.** `humanfly: {on, mode, active, moving, idle_s, on_output, target, path, view, fast, slow, label}`.
`active` is "the hand holds"; `label` is `FLY: CAMERA` or `FLY: MODEL` (null when off).

**Where it shows.** The panel always: the **FLY** button on the OUTPUT monitor carries the label
(`data-ui="monitors.fly"`, `fly.js`). The output window only when `on_output` is true: the label is then drawn in the
corner with the key list's painter, after the recorder and the monitor have their frame, so it is never in a
recording; the extra output windows never draw it.

**Keys.** V switches it in the panel and in the output window. While it is on: W A S D, Q E, the arrows or J L K I,
Shift fast, Z slow (also Ctrl in the output window; in a browser Ctrl+W closes the tab, so the panel does not use
Ctrl), Space stop, R put back, C camera / model. While it is off every key keeps its meaning (Space GO, R resync); B,
F, T, H, the number keys and Enter keep theirs in both states. The panel ignores them while typing in a field, in a
sheet or dialog (`stage/keys.FlyKeys`, `panel/fly.js`; the panel's key table is checked against the engine's). Only
the main output window takes the fly keys; the extra output windows (a second and third projector) do not.

**Pads.** The FLY button opens the same controls for a finger or mouse: a Move pad (x, z), a Look pad (lx, ly), Up and
Down, Slow / Normal / Fast, Stop, Put back, Camera / Model, the idle time and the output sign.

**No gamepad.** Stage has no gamepad or joystick input anywhere, so there is no stick mapping; a stick would send the
same five axes.

**Agents.** `stage_state` has `fly_by_hand: {on, mode, human_has_controls, target, idle_s}`; `stage_fly` reads it,
flies for some seconds (`move`, as `axes` with `for_s`), stops, puts back, changes mode. `state`, `off` and `stop` are
always allowed; the rest needs a live-allowed stage, because it moves the output at once and changes what the
operator's keys do. The assistant may send `humanfly` only when asked.

**Session log.** Every `humanfly` command is a `cmd` line with its sender. A `humanfly` line marks `took` and
`released` (who, mode, target, view, and on release the controls the hand moved with their final values). The 60
steps a second are not logged one by one.

**Flash and motion.** Hand flight goes through the compositor like everything else, so the output flash limiter
applies as set (and is in force for 120 s after an agent's move, as for any agent command). Measured without the
limiter on the Lincoln life mask, 640 x 360, 4 s of held keys, share of the 32 x 18 cells with more than 3 flashes in
any second (the rule allows 25 %): model turn and tilt at normal speed 0.0 %; model turn, tilt and size with Shift
12.0 %; camera orbit and close 3.5 %, with Shift 11.6 %; each single camera axis with Shift 0.7 to 13.2 %; fly-through
forward, lanes or look with Shift 2.6 to 10.8 %. Two things go over it: every camera axis held at once with Shift
until close, both aims and graze are all at their ends (over 50 %: the lens then scrapes the surface at a corner, as
it does when the same four sliders are pushed to their ends by hand), and reversing every half second with Shift in a
fly-through (29 %). With the limiter on those two measure 26 % and 3 % by the same count. So: switch the flash limiter on (it is off by default), and the first
of the two stays a picture to avoid.

### After review (2026-12-14)

The first build's notes above stand except where this section says otherwise.

- **An AI cannot move what the hand flies, by any door.** The first check compared the path as text and looked only
  at `set`. `Engine._hand_has` now compares the cell as numbers (`clip/0/00/0/...` is `clip/0/0/0/...`), looks inside
  every `batch`, and also refuses `driver_add`, `driver_update` and `driver_remove` on a flown control,
  `slot_gen_preset` and `slot_randomize_gen` on the flown cell, and `undo` / `redo` (which would take the flight
  back), from `source` assistant, agent or mcp, while the hand holds. A NEXT edit of a flown control is refused too:
  it would land on the clip at the next GO. The human's own commands and other cells are untouched (tests:
  `test_an_ai_cannot_move_what_the_hand_is_flying_by_any_door`, 27 cases).
- **Shift near the ends.** Round an object, Shift gives less from 0.5 and nothing from 0.9 of `close`, either aim or
  `graze` (`fast_scale`). With `close`, `graze` and an aim all at their ends the camera creeps: orbit, aim and graze
  run at a fifth of the close-up speed again (`CORNER`), under 2 degrees in the first second.
- **The flash limiter and the hand** (`flash_limit_state` gives `by: "humanfly"` while the hand holds). Since
  2026-12-18 this only puts the limiter in force with `flash_limit_auto` on, as for the pilots; the Setup sheet then
  says so. It goes back to the switch `idle_s` after the last move. With both switches off (the default) flying
  never switches it on.
- **Flash, measured again** (same scan, size and count as above; 4 s unless said). Without the limiter: model turn
  and tilt 0.0 %, model turn, tilt and size with Shift 12.0 %, camera orbit and close 2.3 %, every camera axis with
  Shift 15.5 % (9.7 % over 12 s; it was over 50 %), camera reversing every half second with Shift 9.0 %, fly-through
  every axis with Shift 14.9 %, fly-through reversing every half second with Shift 28.8 %. With the limiter, which is
  what a flight now always has: 0.0, 12.0, 3.3, 11.1 (9.2 over 12 s), 9.9, 0.5 and 2.6 %. Every case is under the
  25 % rule; the sentence above about a picture to avoid no longer applies.
- **The assistant** may send `humanfly` (other than `on: false` and a bare `stop`) only when the operator's words
  ask for flying by hand (`asks_for_fly`, `fly_needs_ask`: "by hand", "hands-on", "WASD", "manual", "steer", "FLY" in
  capitals; the plain word "fly" is about the clip and is not enough).
- **Session log.** A `humanfly` command that carries only key state (`axes`, `for_s`, `fast`, `slow`) is not written
  as a `cmd` line: `took` and `released` say it. Commands that switch, stop, put back or change a setting are
  written, and so is any that was refused.
- **Behind another menu** the panel leaves letters and arrows to the menu; Space and R, which keep their meaning
  behind every menu, keep their FLY meaning (Stop, Put back) while FLY is on. In the FLY panel itself every fly key
  works. `flyButton()` adds its document listeners once.
- **Put back forgets when the model changes.** What R puts back is kept per clip: when another model becomes the
  one being flown (a scene change, a model launched on a higher layer), the list is dropped, and R afterwards puts
  back only what was moved on the new one. The first model keeps the values it was left with (undo still takes that
  flight back).

### After the second review (2026-12-14)

- **Looks and the timeline are doors too.** While the hand holds, from an AI (`source` assistant, agent, mcp):
  `look_apply` and `preset_apply` whose `to` is the flown cell (parsed with `looks.parse_owner`, so `clip/0/00/0` is
  the same cell; a look for one of the cell's effects, `.../fx/<j>`, is not refused) are refused at the door, because
  the look comes back from the worker as an internal `look_ready` that is nobody's. On the timeline: `tl_add` of a
  point on a flown control, any `tl_*` that names such a point by `id` (`tl_set`, `tl_move`, `tl_resize`,
  `tl_remove`), `tl_undo` and `tl_redo` always, and `tl_play`, `tl_seek`, `tl_jump`, `tl_loop`, `tl_rec`,
  `tl_release`, `tl_hold_release` when the arrangement has a lane on a flown control. `tl_stop` is always allowed, and
  so is playing a timeline with no such lane.
- **What "by any door" covers, exactly.** The commands named here and in the section above: `set`, `batch`, the three
  driver commands, `slot_gen_preset`, `slot_randomize_gen`, `look_apply`, `preset_apply`, the `tl_*` commands as
  listed, `undo`, `redo`. Not covered: commands that replace or clear the cell itself (`slot_set`, `slot_clear`,
  `slot_from_*`), launching another clip on that layer, and `show_load`; those change which clip plays, not the
  flown clip's camera, and the MCP hub already keeps them to live-allowed stages.
- **AI undo and redo are refused for every cell while the hand holds**, not only for the flown one, until `idle_s`
  after the human's last move: undo is one stack for the whole show, so there is no undoing "something else" without
  risking the flight. The human's own undo works as always.
- **`asks_for_fly` is narrower.** "steer" counts only as "steer it / the model / the camera", and "manual" only as
  "fly ... manually" or "manual flight / flying" ("steer the full show toward calm" and "set the tempo manually" do
  not ask for it). A `stop` that also carries a gesture id `g` is still a bare stop for `fly_needs_ask`.

## Morph anchors (`stage/anchors.py`, built 2026-12-15)

The user watched the face demo (Lincoln into a skull into a jaguar) and said: the transitions and effects are great,
but the faces did not line up. Their idea: anchor each model by three key points that correspond between the things
being changed, "so the size and distance can be triangulated", and for faces and skulls use the two eyes and the mouth.
This section is that.

**The data.** A model may carry three named points in a small file beside it, `<name>.anchors.json` in the models
folder (data, never code):

    {"version": 1, "space": "stage",
     "points": {"eye_l": [x, y, z], "eye_r": [x, y, z], "mouth": [x, y, z]},
     "provenance": {"method": "agent", "agent": "claude -p", "confidence": 0.89, "date": "2026-12-15", "notes": [...]}}

The points are in the model's normalised space (what Stage draws: the bounding box centred, the furthest vertex at
radius 1). Two name sets: `eye_l`, `eye_r`, `mouth` for a face or a skull, and `a`, `b`, `c` for anything else (wing
tips and feet, the ends of a temple). Two models line up when their name sets are the same. **The naming rule:**
`eye_l` is the eye on the LEFT OF THE PICTURE when the face looks at you. `anchors.clean` refuses a set that is not
three finite points on the model (no further out than 1.08), two points nearer than 0.02, or three in a line (the
smallest angle under about 7 degrees: they would fix no turn). `load` gives None for a missing or broken file: a bad
file lines nothing up and never stops a show.

**Lining up.** `anchors.align(incoming, outgoing)` solves the similarity (one scale, a rotation, a move; least
squares, Umeyama 1991) that puts the incoming model's three points on the outgoing model's. It is always a proper
rotation, never a mirror image. The scale is held to 0.4..2.5 (`clamped`): between a whole seated figure and a head the
solved scale is 5 and more; held, the faces meet in place and angle but not in size. Three points cannot tell a face
from the same face seen from behind, so nothing is guessed: the tools that place anchors name the eyes from the
picture (`anchor_agent.upright`, the Anchors sheet), and `anchors.front` is the way the face then looks. (A first
version guessed "named the other way round" from which side of the triangle the model's middle lies on. On the ten
real models, all named by the one rule, it called 42 of 90 ordered pairs mirrored, so it was taken out.)

**The glide.** `anchors.Glide(al, incoming).at(t)` gives the two matrices the models are drawn with: at every moment
of the change the two sets of anchors lie on each other; at t 0 the outgoing model is in its own pose (its matrix is
the identity), at t 1 the incoming one is, so the change starts and ends on the plain models exactly and the final
form is unchanged. Between, the pair glides from the one pose to the other: the turn about one axis at an even rate,
the scale by even ratios, the anchors' middle in a straight line, all eased (`glide`, at rest at both ends). One call
takes 32 microseconds (measured, this machine); the solve is done once per pair and kept.

**Where it is drawn.** `Models._align` (stage/render/models.py) does it when the clip's `morph_anchor` control is on
(the default; 0 gives each model its own pose, as before), both models have anchors and the name sets agree.
- The field morphs (re-form, melt, unfold, evert, mercury) march both distance fields in the outgoing model's space;
  the new form is read through `m_bi` (that space to its own) with its distances scaled by `m_bs`
  (`MORPH_FIELD`: `tob`, `volb`), and the glide is in the view (`anchored_view`). What is painted by direction or
  place (the rainbow, the skin, the colour drift) goes over to the new form's own space with the change, so the end
  is the plain model. The marched ball is widened to hold the new form where the alignment puts it
  (`anchor_reach`: the new form's ball scaled, plus how far it is moved). The first build capped that at 2.5 times the
  ball, which cut a form that was both made large and moved far, without a word (review, 2026-12-15). Now nothing a
  real alignment asks for is cut: the scale is at most 2.5 and anchors lie inside the model's bounds, so the need is
  at most 2.5 rad + 3.78, and the guard `REACH_MAX` (8 times) is only met by a broken alignment
  (`test_the_alignment_s_numbers_for_the_march`; drawn: `test_a_form_the_alignment_moves_far_and_makes_large_is_not_cut_off`,
  where the old cap darkens a corner of the form).
- The perception morphs and smoke draw both models as triangles from one camera: each is drawn with its own matrix
  of the glide (`Models.draw(xform=)`), so the two pictures they are made from already lie on each other. Smoke's
  particles go from where a place of the old model is in the picture to the nearest covered place of the new one:
  with the pictures lined up that is eye to eye and mouth to mouth. Mercury's drops are in the shared space too.
- The camera: at the middle of the change the anchors' middle is drawn 0.7 of the way to the picture's middle
  (`ANCHOR_CENTRE` times `morph.bump`), sideways and up only, and not at all at the two ends.
- A morph on a mapped object still ignores the projector pose (as before).

Tested: `test_stage_anchors.py` (the file, the validity check, the solve, the clamp, the glide starting and ending on
the identity with the anchors together all the way), `test_stage_anchor_gl.py` (two bars a quarter turn apart with
matching anchors: lined up they stay ONE bar that turns, the picture's lit area within 20 % of the bar's, where
without anchors it is a cross melting; the ends have the same outline as without anchors; modes 4, 6, 8 and 9 take
the alignment; anchors on one model only, or with other names, change nothing).

**Placing them: an agent first.** The user asked for the points to be placed automatically by an agent. So the main
way of placing is `stage/anchor_agent.py` (it runs only when asked for: see "Opt-in" below):
1. the model is drawn from six sides without a window or the GPU (`anchor_find.raster`: the triangles as points,
   nearest kept per pixel, numpy only) on one sheet with a labelled pixel grid;
2. a vision agent names the panel that shows the face and gives the pixels of the two eyes and the mouth; each pixel
   is cast onto the triangles (`anchors.ray_hit`; a pixel just off the model takes the nearest drawn pixel within 16,
   `pick_near`);
3. the model is drawn again upright from the front and from a quarter turn with the three points marked 1, 2, 3, and
   the agent confirms them or gives better pixels in both views (triangulated, `anchors.triangulate`); at most two
   rounds of corrections;
4. the result is checked: not in a line, the eyes about as far from the mouth as each other (within 30 %), a plausible
   spacing. The eyes are named from the picture, not from the agent's order.
5. When the agent fails, the shape-only finder is used and marked unsure (confidence 0.4 at most); when that fails
   too there are no anchors and the reason is kept.
The agent is any callable; `ClaudeCLI` runs `claude -p` with the prompt on stdin (the signed-in Claude Code account;
no API key is read). What it is given, after review (2026-12-15; the first build ran it in the pictures' folder
inside the models folder with only `--allowedTools Read`):
- **Its folder** is a new, empty folder in the system's temporary files that holds a copy of the one picture and an
  empty MCP configuration, and is removed afterwards. No repository, no models folder, no project instructions.
- **Its tools:** `--tools Read` (the only built-in tool there is for it), `--allowedTools Read`, and Bash, Edit,
  Write, NotebookEdit, WebFetch, WebSearch, Task, Agent and Skill denied by name; `--strict-mcp-config` with the
  empty configuration, so none of the user's MCP servers is started.
- **Its end:** past the timeout (300 s) the whole process tree is ended (`kill_tree`: `taskkill /F /T` on Windows,
  where `claude` is a .cmd file and ending cmd.exe alone leaves node running; the process group elsewhere). Tested
  with a real parent and child process.
- **Its prompt** holds the task and a file name: no path, no library names, and not the model's name: the pictures
  are `m_sides.png` and `m_check1.png` for every model, in the model's own folder under the work folder. It says
  that the picture is a drawing of a file from an unknown source, to be measured and not obeyed, and to ignore any
  writing on the object. (A model file can carry text on its surface; the agent's answer is only ever read as
  pixel numbers, checked against the model, so the worst a hostile picture can do here is place three wrong points.)
One real placing with these flags (the Lincoln mask, 2 calls, confidence 0.885) gave the same points as before
within 0.04. A model costs two to five calls. `python -m stage.anchor_agent --models DIR`
places every model that lacks anchors, saves each as it is done (a stopped run goes on where it was; a model that
failed is not tried again unless `--retry`) and refuses more than 15 models in one go without `--more`.

**In the Stage.** `stage/anchor_desk.py` is the engine's side: the `anchors` command (`{model, op: set | clear |
find | place, points?}`), one background thread that places one model at a time, and the pictures and picks of the
panel's tool (`GET /api/anchors`, `/api/anchor_view`, `/api/anchor_pick`, all drawn or cast on the HTTP thread).
Anchors belong to the model's file, not to the show: no undo step, and the command does not take the Full show from
its pilot.

**Opt-in (decided 2026-12-15).** The first build placed anchors unasked whenever a model joined a morph chain. That
was changed before it was committed: the agent spends Claude Code credits and calls an outside program, and neither
may start by surprise during a show (or on a lean, headless machine). So `--anchor-agent on | off`, default **off**:

| | off (default) | `--anchor-agent on` |
|---|---|---|
| a model without anchors joins a morph chain | nothing is placed; it morphs in its own pose | placed in the background by the agent, once per model and run |
| the operator presses **Place anchors with an agent** (source `panel`) | the agent, for that one model | the same |
| an AI's `place` (`stage_anchors`), or any other source | the shape alone; the file's notes say why | the agent |
| placings with the agent per run, whoever asked | 15, then the operator allows 15 more | the same |

A model without anchors gets a plain morph, not the shape-only finder: on the ten models below the finder alone was
wrong more often than right, and a wrong alignment looks worse than none. With `on` and no `claude` command line
found, a warning is printed and nothing is placed unasked. A run with `--frames` never has an agent. The engine looks
at the current deck's chains once a second on the render thread only when the opt-in is on, and hands new names to
the file worker. The batch command still refuses more than 15 models without `--more`. Tests:
`test_the_vision_agent_is_opt_in_an_ai_gets_the_shape_alone_until_stage_is_started_with_it_on`,
`test_by_default_nothing_is_placed_unasked_and_no_agent_is_called`,
`test_the_anchor_agent_is_off_unless_asked_for_and_test_runs_never_have_an_agent`.

**Who may spend, and what an AI may not touch (review, 2026-12-15).** The first build let the operator's clicks
through uncounted, told the operator from an AI by the `X-Stage-Client: panel` header, and let an AI overwrite or
remove anchors a person had placed. Now:
- **Every placing with the agent counts** towards 15 per run: the operator's clicks, an AI's `place`, the automatic
  way's. The header is what the sender says it is (any holder of the Stage's token can send it), so it is not what
  bounds the spending: the count is. Past it nothing is placed with the agent until `anchors {op: "more", confirm:
  true}` allows 15 more: in the sheet a button ("Allow 15 more agent placings") and then a second one that says what
  it does ("Yes, spend the credits: allow 15 more"). The op is refused from an AI's sources and without the
  confirming yes; the MCP tool has no such action and `stage_command` refuses `anchors` altogether.
- **An AI may not change anchors placed by hand.** `stage_anchors` set, clear, find and place are refused by the MCP
  server over a file whose provenance says `hand`, and by the Stage itself for a command from an AI's source. What
  an AI sets is marked `method: agent` with its source, never `hand`, so it can correct its own work.
- **Writing needs the live grant.** Anchors change how the model morphs on LIVE at the next change, so every
  `stage_anchors` action but `state` needs a live-allowed stage (the first build said "never needs live").
- **One step back is kept.** `anchors.save` copies the file that was there to `<name>.anchors.json.bak` before
  writing or removing.
- The engine keeps the sender of an `anchors` command with or without a session log (before, the sender was only
  known while the log was on: found by `test_allowing_more_agent_placings_is_a_panel_command_with_a_confirming_yes`).

**Swapped eyes.** By the naming rule `front(points)` must point out of the surface. `anchor_find.eyes_swapped`
tells: from far out along the front each anchor should be the first thing a ray meets, from behind there is the
rest of the head or the mask's thickness in the way; when both sides see them equally (one open sheet) the facing
of the triangles at the anchors decides. Points somebody sets are saved as given with a warning in the file's notes
and the result when it says swapped (a person's marks are not changed for them; the sheet shows the warning). What
the shape-only finder finds is renamed by it (a mask is found as well from behind). On the ten final anchor sets
it says "not swapped" for all ten as saved and "swapped" for all ten with the eyes exchanged
(`docs/research/anchors_2026-12-15/eyes_swapped_check.txt`).

**The placing tool's pictures.** Drawn in pieces of 250,000 points in 32-bit numbers, the triangles kept as the
32-bit numbers of the file, a ray cast 100,000 triangles at a time, and each side's picture and depth kept (two
models, six sides, about a megabyte each) so marks and clicks draw nothing anew. Measured on the gibbon skull
(726,301 triangles): the picture's own peak 314 MB before, 45 MB now; the same side again 1.9 s before, 0.008 s
now; a click 0.17 s. The first request of a model still peaks at 540 MB, all of it in reading the file
(`meshes.load_glb`, the loader the renderer uses too), which this change does not touch: open
(`docs/research/anchors_2026-12-15/memory.json`).

The live packet's `anchors` says who the agent is, whether the opt-in is on (`auto`), how many placings with the agent were made and are allowed (`auto_used`, `auto_limit`), what is being placed and the last results; the session log
gets an `anchors` line per result. Agents use the MCP tool `stage_anchors` (state, place, find, set, clear); the
in-app assistant may not send the command.

**The Anchors sheet** (stage/panel/anchors.js; the Anchors button on a model clip's Morph row): the model from six
sides, three points to press and click, Save, Remove anchors, **Place anchors with an agent** (the agent, in the
background, for this one model; it also says whether anything is placed unasked) and **From the shape**. A click asks the Stage for the surface point under it, so the depth is the model's own.

**How well placing did on the ten models of the face set** (2026-12-15, `claude -p` with its default model; every
result checked by eye on the marked pictures; records in the scratch folder, not in the repo):

| Model | Agent, first run | Calls | Verdict by eye |
|---|---|---|---|
| Lincoln life mask | confirmed, 0.89 | 2 | right |
| Hayes bust | confirmed, 0.88 | 2 | right |
| Jaguar face (sculpted) | confirmed, 0.82 | 2 | right |
| Gwaneum (a seated figure, small face) | confirmed, 0.88 | 2 | right |
| Winged guardian (a relief figure) | confirmed, 0.90 | 2 | right |
| Shrub-ox skull | confirmed, 0.83 | 2 | right (orbits on the sides, the snout's tip) |
| Gibbon skull | confirmed after two corrections, 0.80 | 4 | right (low in the orbits) |
| Orangutan skull | its pixels were just off the model: fell to the shape | 2 | fixed by `pick_near`; second run right, 0.90, 2 calls |
| Owl face (sculpted) | no usable points | 4 | second run CONFIRMED WRONG points (the ear tufts as eyes, 0.77): placed by hand |
| Serpent head (sculpted) | eyes right, mouth never confirmed, 0.38 | 4 | mouth placed by hand (its pick went through the open mouth) |

So: 7 of 10 right on the first run, 8 of 10 after the fix, 2 needed a hand, and one of those two was a confident
wrong answer: the confidence is the agent's own agreement with itself, not a measurement. The owl's and the
serpent's files say `method: hand` with the note "placed by hand after the agent's placing was checked by eye and
found wrong". An eleventh model, a robed
figure with a worn head, got "no face" from the agent, which is fair. The shape-only finder alone, on the same
models, measured against the final anchors (`shape_only.json`): something found on six, nothing on four (Gwaneum,
jaguar, owl, shrub-ox), and of the six only Lincoln within 0.15 of all three final anchors (and that only since the
finder names the eyes for the outside of the surface: before, it found the mask from its hollow back). Hayes, the
serpent and the guardian are 0.6 to 0.8 off, and on the two ape skulls the "mouth" is on the far side of the skull
(1.3 and 1.7 off; the model's radius is 1). The first write-up of this section said "roughly right on the two ape
skulls": that was a look at a picture, and it was wrong. Its own confidence on those two is 0.95 and 0.97. That is
why the finder is only the fallback, why its confidence is capped at 0.4 when used, why nothing is placed from the
shape unasked, and why the sheet says "check them by eye".

The records behind this section's numbers are in `docs/research/anchors_2026-12-15/` (`about.json` says what each
file is): the agent's answers per model on both runs, the verdicts, the shape-only finder's distances, the swapped
check, the memory measurements and the test video's stutter check. No model, picture, anchor point or video is in
the repository.

**Test video** (2026-12-15, silent feed, 41 s, not in the repo): the same six changes (mask, skulls, bust, sculpted
faces) recorded with `morph_anchor` 0 and 1 and set side by side with credits. Every model and morph kind is shown
once before recording starts; without that, the first use of each froze the picture for up to 14 frames. Stutter
check: anchors off 13 sound timing jumps in 161 quarter-seconds and 13 repeated frames of 1234; anchors on 19 jumps
and 1 repeated frame of 1233; 60 fps, no dropped frames in both. 13 jumps is what earlier accepted recordings on
this machine show; one take recorded while the machine was busy had 134 and was thrown away.

Open: anchors for whole figures (the scale clamp); more than three points; the automatic way looks at morph chains
only, not at models that merely follow each other on a layer (place those with the batch command or the sheet).


## Theme show (`stage/themeshow.py`, `stage/themedesk.py`, built 2026-12-15)

The user asked: can I tell the local agent that runs the show to produce a show on a stated theme, such as "Human
Evolution", and have it produce the show to that theme, or a recorded music video with that theme and story?

**The answer before this section: no.** The Full show took a style and a few favoured words from an AI's direction,
and only while its `ai` switch was on; nothing made a show *to* a theme, nothing told a story in an order, and a 3D
model had no words at all (the models folder was listed by file name; a model's `<name>.json` was never read). This
section adds it. The command is `"theme"`.

**The pieces** (`stage/themeshow.py`, pure Python: no GL, no thread, no model call of its own):

| piece | what it does |
|---|---|
| `clean_brief` | what was asked for: `{theme (up to 80 characters), chapters 3..8 (5), chapter_bars 8, 16, 32 or 64 (16), advance "bars" or "energy", seed}` |
| `index(library, models)` | what there is to show, by id: the library's clips (tags and name) and the 3D models (file name, and from `<name>.json` beside the `.glb`: `title`, `tags`, `themes`, `source`, `license`, `commercial`). Missing clips are left out |
| `plan_rules` | the storyboard by rule, from data. The same brief, library and seed give the same plan |
| `plan_with(chooser, ...)` | the storyboard with a small model's help. The model is only ever asked to pick ONE entry of a short numbered list |
| `clean_plan` | checks a whole plan, whoever wrote it (a planner, an agent, a hand in the panel) |
| `build(plan, grid)` | the placing commands that put the chapters into EMPTY cells |
| `ThemeRun` | the chapter clock while the Full show plays the plan: skip, hold, reorder |
| `credits(plan, index)` | the credit lines of what is shown, with each licence |

**The data** is `stage/themes.json` (plain lower-case words, hand-editable, nothing in it is code): `related` maps a
theme word to the tag words that belong to it (`evolution` to `fossil`, `skull`, `ape`, `human`, `face`, ...);
`sequence` gives, for a theme word that tells a story, the order its words come in (for `evolution`: fossils and
bones, animals and apes, skulls, ancestors, then the human face and the portrait); `arcs` gives the style of each
chapter for a show of 3 to 8 chapters (`calm, flow, peak, flow, calm` for five). A theme's words are looked up as they
are: there is no pattern matching and no classifier in this feature. Words come from splitting text at anything that
is not a letter or a digit.

**The rule planner.** The theme's own words count double, related words once; everything with a score above zero is
"on the theme". Of the models and of the clips that are on the theme, the best-scoring ones (as many as there are
chapters) are put in the story's order: by the `sequence` where it knows a word (a thing stands where the LATEST of
its words stands, so a skull that is also tagged `animal` goes with the skulls), else best first. They are spread
over the chapters: one 3D model in front and one clip behind per chapter; with fewer things than chapters a thing is
held for a stretch of chapters. A chapter that would be empty takes a clip that is not on the theme, marked `filler`,
and the plan's `notes` and counts (`matched`, `fillers`) say so; a model alone on black is preferred to a stray clip
behind it. When nothing at all carries a word of the theme the plan is made of what there is and its first note says
that the chapters are not on the theme. With an empty library and no models, planning fails with "nothing to show".

**A small model only picks from lists.** `plan_with` asks three kinds of question, each with a short numbered list
to pick ONE entry from: (1) which of these words of the library fits the theme (the library's 120 most used words in
pages of 30, plus "none of these"; every page twice, up to 6 words; words the theme already has, its own and the
data's, are not asked about); (2) for each word it picked, does it belong to the theme, yes or no; (3) only when the
data has no story order for the theme, which of its words comes first, and next. At most 20 questions. Its words are
ADDED to the data's at half the weight of a data word: where the data knows a theme the data leads (its things and
its story order stay), and the model fills in what the data does not know. An answer that is not the index of an
entry (text, a number out of range, a command, nothing) is ignored; with no usable word the rule planner's plan is
returned and its first note says "the model picked nothing usable". The model never writes a plan, an id or a
command. In the engine the chooser is the co-pilot's local model
(`LocalPicker.pick_one`, blocking, on a thread of its own, the processor only, standing aside while the show
struggles, 90 s in all, then the rules finish).

**A plan** is `{version, theme, planner: rules | model | agent | hand, seed, advance, words, chapters: [{title,
style, tags, bars, items: [{id, kind: clip | model, role, filler?}]}], matched, fillers, notes}`. `clean_plan` refuses
an id that is not in the index (so not a path either), a style or a length that is not allowed, a chapter that shows
nothing, more than one 3D model in a chapter (the next chapter's model is what it morphs into) and more than 3
things in a chapter. Keys it does not know are dropped: a plan holds no commands.

**Into the grid.** `build` writes only empty cells of the current deck: the clip on the lowest layer the Full show
may use and that shows, the 3D model on the next one up, one column per chapter (the first column that is empty on
the layers the chapter needs). A chapter whose things already lie in a column uses that column, so starting twice
places nothing twice. With one usable layer a chapter shows its model or its clip, not both; with too few empty
columns the chapters that fit are played and a note says how many. No column at all: the command fails ("no room in
the grid").

**The Full show plays it** (`ShowPilot.set_theme({style, tags, columns, title})`). While a chapter is set, the pilot
chooses its scenes among the chapter's columns only and launches them whole, in the chapter's style, favouring its
words; it puts nothing from the library into the grid; a chapter with other columns than the last is brought on the
next bar line. This does not need the `ai` switch: the theme is the operator's own direction. Because a 3D model then
follows a 3D model on the same layer, the change is a 3D morph (the Full show's existing rule), and models with
anchors meet eye to eye. `ThemeRun` gives a chapter's direction one bar BEFORE its line, because the Full show cues
during the last bar before it launches. With `advance: "energy"` a drop moves on once half the chapter has played,
and without a drop the chapter ends after twice its length. The story waits while the Full show is off or paused
(bars spent waiting do not count). After the last chapter it stays on (or begins again with `loop`).

In the engine (`Engine._cmd_theme`, `_theme_frame`): the Full show is switched on only once the chapters lie in the
grid, with the first chapter already set, so it never plays something else first. The 32-bar hold of a newly playing
model (`flightpilot.HOLD_BARS`) gives way while a theme show runs: a model is held for its chapter. A hand that is
flying keeps its layer exactly as before (`_flight_frame`), so the hand-flown model stays on through a chapter
change, and the flight pilot flies each chapter's model as it does any other. A show load ends the run and keeps the
plan. `theme` is in `PILOT_NOT_OPERATOR`: it is not the operator taking the controls.

**The command** `theme` (one `op` each):

| op | fields | what happens |
|---|---|---|
| `plan` | `theme`, `chapters?`, `chapter_bars?`, `advance?`, `seed?`, `planner?: rules \| model` | makes the storyboard off the render thread (the library is read on the file worker). Nothing on the output changes |
| `set` | `plan` | a whole storyboard, checked by `clean_plan`; marked `agent` when an AI sent it, else `hand` |
| `start` | `loop?` | places the chapters, switches the Full show on |
| `stop` | | ends the theme show; the Full show goes on with the whole grid, the cells stay |
| `skip` | `by?: 1 \| -1` | the next (or the previous) chapter, on the next bar line |
| `hold` | `on` | stay on this chapter until released |
| `reorder` | `order` | the chapters' numbers in the order to play them; the one that is on stays on |
| `record` | `seconds` (10..1800), `music?` | see below |

The live packet's `theme` is `{busy, error, plan, run, notes, model, rev}`; `run` is `{theme, chapter, of, title,
order, hold, done, bars_left, columns, bars, titles, loop, recording}`; `model` says whether a local model is
attached. A plan is not part of the show file. The session log gets `theme` lines (`planned`, `started`, `chapter`,
`skip`, `hold`, `reorder`, `record`, `stopped`, `failed`) from the actor `{kind: showpilot, part: theme}`, and
`tools/showlog.py --summary` counts them.

**A themed video.** `record` fits the story to the length (every chapter gets the same number of bars, the largest
of 8, 16, 32, 64 that still fits at the current tempo; too short for the shortest chapters is refused with "record
longer, or plan fewer chapters"), starts the show from its first chapter, and sends the recorder `rec {op: start,
seconds, credits}`. Both fields are new for every `rec start`: with `seconds` the take stops by itself, and
`credits` (text lines) are written beside the video as `<name>.credits.txt`. The lines are the theme, each thing
shown once with its source and licence, the music line when one was given, "Made with EntheoLoom.", and, when
anything shown (or the music) is non-commercial, "Parts of this are licensed for non-commercial use only: so is this
video."; things with no licence that is plainly a free one are counted ("check before you publish"). A licence is
read conservatively (`commercial_ok`): non-commercial when the text says NC or non-commercial anywhere; free only
when the whole text is a plain licence name (CC0, CC BY, CC BY-SA, Public Domain, with or without a version); a
sentence such as "not CC0: keep private" is neither, is printed as it is, and is counted as unclear. A sidecar's
own `"commercial": false` wins over the text. The recorder records what it records
for any take (the output, with the sound setting it has): a themed recording opens no device of its own.

**Who may do what.** The panel: everything (the Theme show sheet, opened from the Full show's popover: theme box,
Make storyboard, the chapter list with title, style, length, Up, Down, Remove and Save changes, then Start, Loop,
Stop, Previous, Next, Hold, and Record a video with its length and music credit). The Assistant may send `theme`
with every op but `set`; a back end that only prepares NEXT (the local model) gets `plan` only, since every other op
changes the output (`assistant.next_refusal`). An MCP agent has `stage_theme`: `state`, `plan` and `set` need no
grant; `start`, `stop`, `skip`, `back`, `hold`, `release`, `reorder` and `record` need the stage's live flag. This is
the one way an AI can start a recording (plain `rec` stays forbidden to the Assistant): the length is fixed and at
most 30 minutes, it stops by itself, and it writes only into the recordings folder.

**After review (2026-12-15): what the Assistant may not do.** The paragraph above is how it was first built; these
rules replace it for the Assistant (the panel's own AI helper), and are what the code does now:

- The Assistant can NOT record. `theme` op `record` is refused by `assistant.check_command` like `set` is (and like
  plain `rec`): "a video is recorded in the Theme sheet (Record a video), not by the Assistant". Its manual line no
  longer names `record` or `seconds`.
- The Assistant starts a theme show only when the operator's own words ask for one: `assistant.asks_for_theme` (the
  word "theme" in the request) guards `theme` op `start` in the answer loop (`theme_needs_ask`), as
  `asks_for_showpilot` guards the Full show. (Second review, same day: the word alone let "change the colour theme"
  and "make the theme darker" through. The request must now name the show itself: "theme show", "themed show" or "a
  show on / about the theme ...". "start a theme show about oceans" passes; "what theme is this clip" does not, and
  neither does "start a story show about oceans": say "theme show".) Planning is free (it shows nothing); stop, skip, hold and reorder only
  steer a show that already runs.
- An MCP agent's `stage_theme` is unchanged: `record` needs the stage's live grant, has a fixed length of 10 to 1800
  s, and is now the ONLY way an AI can start a recording.
- `theme record` is refused before the show is started when a take cannot begin (`Recorder.ready`): "a recording is
  already running: stop it first", or "less than 500 MB free on the recordings drive".
- Who sent a plan: a sender that named no source over HTTP (a script that holds the token) is logged as `by: "http"`
  and a storyboard it sets is labelled `planner: "unknown"` ("by another program" in the sheet), not "panel" or
  "hand". "hand" is only the panel, the keyboard or MIDI; with no sender at all the log says `by: "unknown"`.
- `stage_theme` looks at the stage's theme state every 0.25 s (`THEME_POLL_S`) while it waits for a plan or a start.

Tests: `test_stage_theme_agents.py` (the record refusal, `asks_for_theme`, the answer loop's guard, the unknown
sender in the mock, the poll interval), `test_stage_theme_engine.py` (record refused while a take runs or the disk is
low; `by: "http"`), `test_stage_themedesk.py` (the labels), `test_stage_recorder.py` (`ready`).

**The chapter camera (2026-12-15).** In the first test take the models were seen from wherever their spin had them:
backs of heads, skulls from above. Now a model that a theme start places is put still and turned to the camera,
where its anchors say which way it faces: `anchors.facing(points, offset)` gives the model clip's own `turn`, `tilt`
and `roll` that show the anchors' triangle face-on and upright (front as `anchors.front`, up from the mouth to the
eyes), and `theme start` sets them and `speed` 0 on the cells it places (`ThemeDesk` returns them as `face`; the
engine sends them after the placing commands, as the Full show's own). Chapters alternate face-on, 25 degrees to one
side and 25 to the other (`FACE_OFFSETS` 0, 0.14, -0.14 half turns). While a theme show runs the flight pilot's orbit
stays within 36 degrees of that (`FlightPilot.orbit_reach` = `THEME_ORBIT_REACH` 0.2; 1.0 again when the theme
stops), so the camera's moves never show the back. A model WITHOUT anchors is left as it was (it spins): Stage does
not know its front, and the start's notes say how many such models there are and where to place anchors. Cells that
were already in the grid (the operator's, or an earlier start's) are not touched. Only as good as the anchors: in
the take below the gibbon skull, whose anchors came from the geometry finder, sits visibly turned down and to the
side. Tests: `test_stage_anchors.py` (facing, through the renderer's own `model_view`), `test_stage_themedesk.py`
(the `face` commands and the note), `test_stage_theme_engine.py` (the real cells, the orbit reach),
`test_stage_flightpilot.py` (`orbit_reach`).

**Evidence for the takes** is in `docs/research/theme_show_take/` (no video, no scans): for each of the three takes
the theme, recorder, Full show and flight lines of the session log, the recorder's own console lines, the driving
script and its output, the credits file, and the two sound and picture checks with the scripts that made them. Take
3 (after the camera change): 68 s, 2041 frames, 4 repeated frames, 0 dropped by the recorder, all 68 seconds of
sound at one offset to the track, chapters at 14.5, 31.1 and 47.8 s.

**Measured with the local model (LFM3-VL 2B, Q4_K_M, on the processor, 4 threads; 2026-12-15).**
`tools/eval/themebench.py` plans three themes over one made-up library (30 clips, 15 models; what is on each theme
was decided by hand before the first run and is in the script) in three ways. "On theme" is the share of the
different things a 5-chapter plan shows that are on the theme; a plan can show 10 things.

| theme | rules alone | the model picks words (as Stage uses it) | the model writes the whole plan, unaided |
|---|---|---|---|
| Human Evolution (the data has it, with a story order) | 9 of 9, story order right | 9 of 10, story order right | 5 of 8, no 3D model used |
| Deep Ocean (the data has it) | 6 of 7 | 7 of 8 | 5 of 7, no 3D model used |
| Desert caravan at dusk (not in the data; one tag matches) | 1 of 1 (one clip for all five chapters) | 3 of 6 | 5 of 9, no 3D model used |

What this says, plainly. The rules are the better planner wherever the data knows the theme, and the model did not
improve on them there (it added one thing that is off the theme to Human Evolution). For the theme the data does not
know, the model found more (3 things on the theme against 1) but half of what its plan shows is off the theme: the
six words it picked were "camel", "dunes", "light", "savanna", "field" and "forest". For Human Evolution, where the
fitting words were already the data's and so not offered, it still picked six ("geometry", "dawn", "light", "robot",
"deep", "dark"): it never answered "none of these". And it said yes to all 18 words when asked to confirm them, so
the confirmation step filtered nothing with this model. Unaided, it wrote a
storyboard that passed the plan check 3 times of 3, but never used a 3D model and showed between 56% and 71% on the
theme. A planning call took 40 to 50 s for 12 to 17 questions (median 2.2 to 2.8 s a question); the unaided plan 27
to 31 s. So: "by rule" is the default, "ask the local model" is worth trying only for a theme Stage has no words
for, and its storyboard should be read (the sheet marks nothing as wrong: a human or a larger agent has to look).

The first design let the model's picks REPLACE the data's words and showed it only the first 40 words of the library
by alphabet. Measured the same way it gave 5 of 7 (story order half right), 3 of 6 and 3 of 6: worse than the rules
on both themes the data knows. That is why the picks now add at half weight and the words are asked about in pages.
Both runs are kept: `docs/research/local_model_eval/themebench_first_design.log` and `themebench.log` (with the
`.json` beside each). One run each, one model, one library, labels by one person: small numbers, read them as such.

**By hand.** The sheet's chapter rows carry two pickers (`theme.chapter_model`, `theme.chapter_clip`) filled from
`/api/models` and `/api/library?limit=200&order=name`, and "Add a chapter": a person can put any model and any clip
into a chapter whatever the tags say, and the plan goes through `clean_plan` like any other (`theme set`). A chapter
with nothing in it cannot be saved (the button is disabled; `clean_plan` would drop it).

**A test take (2026-12-15, GTX 1650 Ti, 1280x720, 30 fps, silent feed).** Theme "Human Evolution", 4 chapters of 8
bars, a scratch library of 8 clips and 6 Smithsonian Open Access scans (CC0) whose `.json` files were given `tags`
for the test (as downloaded they have a title and a licence but no tags: "Abraham Lincoln" and "Pongo pygmaeus"
carry no word of the theme, so without tags the rule planner finds neither). The rule planner put orangutan skull,
gibbon skull, bust, life mask in that order with 8 of 8 things on the theme; the show was played through once by
hand (Start, Next, Next, Next), then "Record a video" for 68 s. Result: 68.03 s, 2041 frames, 5 repeated frames, 0
frames dropped by the recorder, every second of the sound at the same offset to the track (no dropout), chapters
changed at 14.6, 31.3 and 47.4 s (8 bars at 116.65 BPM are 16.5 s), credits file written with the music line and the
non-commercial sentence (the music was CC BY-NC-SA). A first take showed one chapter for all 68 s: the driving
script sent a tempo resync after the take began, which is a hand on the controls, so the Full show paused and the
story waited. That is the handover rule working, and it is why the walkthrough says hands off during a take. The
video and the scans are not in the repository.

**What it does not do (open).** A themed recording does not load the chapters' models ahead: the first time a model
is shown it is loaded then (play it through once first). A hand on the controls during a take pauses the story for
the rest of the take unless the Full show is resumed. It knows words only: tags, names and what a model's `<name>.json` says. A model with
no sidecar tags is found by its file name and title alone, and no picture is looked at. `themes.json` knows 23
theme words; any other theme works only through its own words matching tags (or through a model's picks). Library
clips carry no licence field, so every clip in a credits file counts as having no clear licence. The credits are a text
file beside the video, not burned into the picture. Chapters go into the current deck only and each needs an empty
column. The live packet carries the whole plan (up to 8 chapters). A new plan replaces the one in the sheet, also a
hand-made one (the show that runs keeps its own). Model planning and the co-pilot's local model share one model:
while one asks, the other gets no answer.

Tests: `tests/stage/test_stage_themeshow.py` (the planners, the checks, build, the clock, credits),
`test_stage_showpilot_theme.py` (the Full show under a chapter's direction, end to end through the clock),
`test_stage_themedesk.py` (the command's state), `test_stage_theme_engine.py` (the real engine: sidecars, the grid,
chapters in order as 3D morphs, the hold giving way, record, the session log), `test_stage_theme_agents.py` (the
Assistant, the mock, `stage_theme` and its grants), `test_stage_theme_panel.py` (the sheet in a browser),
`test_stage_recorder.py` (a take of a fixed length and its credits file), `test_stage_localmodel.py` (`pick_one`),
`test_stage_themeshow.py::test_the_benchmark_s_rule_numbers_are_what_the_design_says` (the "rules alone" column).


### Lean Mode (profiles, headless phone panel, offline baking & Lean Pack)

Lean Mode runs Stage on constrained/weak-iGPU hardware with a headless projector output and smartphone control panel
over LAN, while leaving standard mode unchanged when Lean Mode is OFF:

- `stage/lean/` (`profile.py`, `bench.py`, `budgets.py`, `gate.py`, `gl_audit.py`): presets (`off`, `venue11`,
  `lean-generic`), startup hardware probe, canonical pure-NumPy mesh decimation & resource budgets, `MemoryWatchdog`,
  `CapabilityGate` (`live-ok` / `baked-only` / `unavailable`, `ON` / `DEGRADED` / `OFF`), and OpenGL 4.3 fallbacks
  (preserving the output flash limiter untouched). See [`docs/LEAN_CORE.md`](../docs/LEAN_CORE.md).
- `stage/pairing.py`, `stage/panel/phone*.js`, `stage/panel/fly.js`: headless flags (`--headless`, `--qr-overlay`),
  pure-Python QR pairing, LAN URL & token rotation (`/api/pairing*`), and mobile-first phone panel displaying the
  `lean` block and capability gate from `/api/live` and `/api/lean`. See [`docs/LEAN_PHONE.md`](../docs/LEAN_PHONE.md).
- `stage/bake/` (`recipe.py`, `runner.py`, `queue.py`, `library_entry.py`, `decimate.py`, `pack.py`, `cli.py`):
  offline scene baking through `stage.render.Compositor` + `loopkit.encode.LoopWriter`, restart-safe budgeted queue,
  `.glb` decimation delegating to `stage.lean.budgets`, and checksummed Lean Pack bundler (`entheoloom bake`,
  `entheoloom lean-pack` / `entheoloom pack`). See [`docs/LEAN_BAKE.md`](../docs/LEAN_BAKE.md).
- Unified user guide & target verification status: [`docs/LEAN_MODE.md`](../docs/LEAN_MODE.md).

## Captured scenes, sets of loops, harvesting (2026-12-23)

What it is for: [docs/CAPTURED_SCENES.md](../docs/CAPTURED_SCENES.md).

| Part | What it does |
|---|---|
| `stage/mapping/looptime.py` | the closing clock: `State.loop` seconds, 0 in a show, where nothing changes; speeds snap to whole turns, drifts become circles |
| `stage/bake/scene.py`, `beatgrid.py` | draws a look full screen, supersampled, from an exact made-up beat; no surface, no measured room |
| `stage/bake/harvest.py` | the list of scenes, their sizes and parts, and the set made of the small ones |
| `stage/bake/flashes.py` | measures flashing while the pictures go by |
| `stage/bake/runner.py` `render_scene(keep, seconds)` | draws a long scene in pieces; `Unfinished` means call again |
| `stage/loopsets.py` | `<library>/sets/<id>.json`: clips, blend, opacity and what each layer listens to |
| `stage/bake/job.py` | a harvest from inside Stage: another process at low priority, one at a time |
| `tools/starter_group.py` | the starter pack's further groups: checks, zips, checksums, manifest; uploads nothing |

Commands: `"loopset"` `{id, column?, launch?}` becomes ordinary commands on the sender's thread (`engine._submit_loopset`), so each is checked, logged and undone like one
sent by hand; `column` left out means the first one empty on the layers it needs. `"bake"` `{op: "harvest", scene, size?, bpm?, beats?, anyway?}` and `op: cancel`; the live
packet's `bake` says how it goes. A harvest is refused in Lean Mode, and while a show performs unless `anyway` is true.

Starter pack: the manifest's `groups` are fetched only when asked for (`POST /api/library/starter/start {groups, base}`). `clips` is unchanged, so older versions work on.

Tests: `test_stage_loop_time.py`, `test_stage_loopsets.py`, `test_stage_bake_pieces.py`, `test_stage_bake_scene_gl.py`, `test_stage_harvest_job.py`, `test_stage_loops_panel.py`,
`tests/entheoloom/test_starter.py`, `test_starter_group.py`.

## Measuring a wall: `stage/rig` (2026-12-22)

A program of its own (`python -m stage.rig`, `entheoloom rig`). Stage imports it only when a person starts a wall scan (next
section). The owner's guide is `docs/RIG.md`.
`room.py` is the interface (display, camera, clock, `Stop`), with two implementations: `devices.py` (a borderless GL window, an
OpenCV camera read on its own thread) and `sim.py` (a short-throw projector, a distorting webcam and an uneven wall whose
exact answer is known). Everything above works on either.

- **Light** (`light.py`): the only way to put a picture up is a cross-fade of at least 0.4 s, and changes begin at least 0.55 s
  apart. Tests read this back from the simulated display's history for a whole scan and a whole check.
- **Scan** (`scan.py`): Gray code to 16 px with inverses, then a 32 px wave in four steps, drawn through the measured
  brightness curve so the camera sees a true sine. Output in the format of `stage.mapping.objscan`, plus `sigma`.
- **Capture** (`capture.py`): averaged frames taken after the measured delay. Movement (block averages) or changed light on
  the unlit surroundings throws a photo away; work resumes after 3 s of stillness. A light that stays changed for a minute
  starts the measurement again; the last picture of a scan is compared with the first.
- **Fit** (`fit.py`): robust least squares for the grid's points over the scanned pixels, giving an ordinary surface with a
  `warp`. The report uses pixels the fit did not see.
- **Night** (`night.py`, `session.py`): a supervisor restarts a crashed or hung worker; a black window under it outlives both.
  A run is complete once `metrics.json` is there; nothing is overwritten. The best is recomputed from the runs and is called
  unseen until a review says keep. A second dot pattern is reported but never used to choose.
- **Real devices open only** after a typed yes or `--yes`. The only connected screen is never used as the projector unless it is named.
  The session folder may not lie inside a git checkout.

## Automatic mapping from a webcam scan (2026-12-22)

The command `"automap"` (`stage/mapping/automap.py` lists its ops), `GET /api/automap?rev=N` (phase, words, progress, findings,
proposals, drift), `GET /api/automap/photo.jpg` (the last scan's photo) and the live key `mapping.auto` `{phase, running, rev,
progress, preview}`. The page is `stage/panel/mapping_auto.js`. `check`, `scan` and `drift` need `agree: true`; the Assistant and
MCP may not send any of it, with any grant. Mapping by hand imports none of it (tested).

- **On the wall:** `stage/mapping/wallscreen.py`. A worker hands pictures to `WallScreen`; the output pass draws them last, one
  picture pixel per projector pixel, faded. They never reach the program picture, so preview and recordings do not show them.
  Other output windows are black meanwhile. BLACKOUT stops a scan.
- **Finding things** (`stage/rig/find.py`): the scan is cut where the projector place jumps between neighbouring photo pixels; a
  piece is flat when one perspective explains it, is split into faces when a few do, and otherwise gets the coarsest grid that
  leaves 0.6 px. A proposal is an ordinary surface plus its outline in the photo.
- **The lens** (`stage/rig/lens.py`): one bend, found where a flat wall gives one perspective, or on an uneven wall where every
  projector pixel lies on its epipolar line. Without a clear answer nothing is corrected and the page says so.
- **Memory** (`stage/mapping/measured.py`): `"auto": {"scan", "found"}` on a surface. A copy, and a surface put back to the full
  frame, lose it. A new scan matches by overlap with `found` (at least 0.4).
- **Drift** (`stage/rig/drift.py`): dark, white-dotted and black pictures; the old scan tells which projector pixel used to light
  each dot's spot; one perspective puts every surface back. The room's own details tell a moved webcam from a moved projector.

## Text layers (2026-12-21)

A text cell is the generator `text` (clip id `gen:text`, controls `effects.GENERATORS["text"]`, styles in
`GEN_PRESETS["text"]`) plus the slot option `text`: `{text, font, lyrics}` (`stage/text.py` `clean_slot`; at most 500 characters and 12
lines). With no text it draws nothing and no font is read.

- **Commands.** `slot_text` `{deck, layer, column, text?, font?, lyrics?}` becomes a `slot_opts` with a partial `text` in `submit`
  (NEXT, undo, saving as for any clip option). `text_show` `{text, font?, preset?, size?, unit?, transition?}`: the model's
  `_c_text_show` puts the text into the layer called "Text" (made on top, blend alpha, `ignore_column` on; one undo step), then the engine
  launches the cell. `text_hide` `{unit?}` stops every layer that plays a text cell. `GET /api/fonts`:
  `{fonts, bundled, default}`.
- **Plan.** The draw carries `text = {text, font, id, run, ticks, since}`: the animation's clock (`text.Anim`), stepped once a tick by the
  transport, starts at the launch line. `run` is beats times speed, integrated; `ticks` counts beat lines, so words land on
  the beat. The preview shows the whole text at rest. `plan["text_warm"]` names the deck's texts, made ready
  before their launch.
- **Letters** (`stage/glyphs.py`, worker thread). Pillow draws a letter, `distances` turns its coverage into signed distances (exact near
  the outline, half size further out) kept 0.42 em around it. Font names and character maps are read from the files (`name`,
  `cmap` 4 and 12). A letter the font lacks: the bundled font, then `FALLBACKS`, then a box. A missing font: the bundled default.
- **Drawing** (`stage/render/textlayer.py`). Atlases of 48, then 128 or 256 texels per em as the size on screen asks (Lean: at
  most 128), 16-bit float, uploaded at most 1 MB a frame. One instanced draw writes four masks (fill, fill with outline, glow, shadow)
  joined with MAX; the pass `gen_text` colours them, premultiplied with alpha. Letter and line spacing, size and place are
  applied per frame, so driving them makes no new letters. While a new text is made the cell keeps its old one. Limits: 48 texts and
  96 MB of atlases. An offline render sets `wait`, and the letters are made on the spot.
- **Privacy.** `obs.without_text` keeps the words out of the session log; `assistant.summarise` never reads the option; warnings name
  the kind of failure only.

Tests: `tests/stage/test_stage_text.py`, `test_stage_text_gl.py`, `test_stage_text_panel.py`.

## ISF shaders (2026-12-21)

`<library>/isf/**/*.fs` (Interactive Shader Format v2, and v1 where it differs little). Modules: `stage.isf` (files to
`Shader`s: header, controls, size expressions, imported pictures, GLSL 330 source; no GL), `stage.render.isf_gl` (`Isf`,
owned by the compositor: programs, pass buffers, one `Instance` per use), `stage.isf_check` (the trial process and its
queue), `stage.isf_live` (hooks the app calls), `stage.isf_cli`.

- **Registry.** `isf.load(folder)` calls `effects.set_isf`, which replaces `EFFECTS`, `GENERATORS` and `GEN_SPECS` whole
  (never in place: other threads iterate). Names are `isf_<slug>`; a generator's clip id is `gen:isf_<slug>`. Always read them
  as `effects.EFFECTS`, never `from effects import EFFECTS` at module level. The engine loads the folder before it
  restores a show; the command `isf_rescan` loads it again on the engine's worker.
- **Controls.** Names are lower case and at most 32 characters (what MIDI can learn). A colour is four controls, a point two,
  an event a switch whose rising edge is true for one frame. Stage adds `clock_speed` and, for a filter, `mix`.
- **A missing file.** `Effect` and `ClipSlot` keep an `isf_` entry they do not know, draw nothing and save it as it was.
- **Drawing.** Straight alpha, encoded values. A filter: `isf_in` (un-premultiply into X0), the shader's passes, `isf_mix` (its
  result over the source by mix times selection). A generator: its passes, then `gen_isf` places the picture. A pass
  buffer has two textures, so a pass can read what it drew last time. A use that was not drawn in the previous frame
  starts afresh (time 0, empty buffers).
- **Loops.** `guard_loops` makes every `for` and `while` also ask `isf_go()`, which says no after 16384 turns for a pixel. A
  graphics card cannot be interrupted: before this, killing the trial of an endless shader left the card busy and the show's
  picture frozen for half a minute. A loop it cannot read, or a macro that hides one, is refused.
- **Safety.** Live, no shader is compiled on the render thread before the trial process (`python -m stage.isf_check`) has
  compiled and drawn it at 16x16, 128x72, 480x270 and 1280x720 under 30 ms (a size expected to take over 80 ms is not
  tried); then at most one a frame. No answer in 10 s: the
  process is killed, the shader named, the next one tried. The trial shares the graphics card with the show, so a very slow file
  can cost frames while it is tried. The show's own compile of a passed shader is on the render thread (median 15 ms, 95 %
  under 85 ms on a GTX 1650 Ti, over 259 files); cueing does it in the preview, before GO. While live, a shader whose median over 60 frames is over 30 ms
  is switched off until the next rescan. All pass buffers together stay under 512 MB. Failures are in `stats()["isf"]["issues"]`,
  the health packet's `isf_issues`, a grid cell's warning mark and one log line each.
- **Untrusted text.** Header text is shown in the panel as text only, and never put into a prompt.

## Figures that play with the room (`stage/play/`, tab **Figures**; design 2026-12-23, in work)

Figures (hands, a fairy, a jaguar, any 3D model) live in the really mapped scene: they hide behind a leaf, knock on the wall, sit down on the table. A person makes this by tapping, an AI by
writing the same rules. Six words are enough for all of it:

| Word | What it is | Where |
|---|---|---|
| **Thing** | what is mapped: wall, cloth, leaf, plant, pot, table; with a name, an outline, a place in the order from back to front | `stage/mapping/things.py`, from the surfaces |
| **Figure** | who acts: kind, size, look, colour, and where it is when nothing happens | `stage/play/figures/<kind>.py`, one small file each |
| **Act** | a move towards a thing for some beats: peek out from behind, hide behind, fly to, land on, knock on, push out of, look at the audience ... | `stage/play/acts.py` and `register()`: a function of progress 0..1, no clock of its own |
| **Answer** | the light a thing gives when touched: its own way (cloth ripples, a leaf trembles, rings run over a wall), glow, sparks, nothing | `stage/mapping/touches.py` |
| **Moment** | when: every n beats, bars or phrases; kick, snare, the bass drops, it gets loud or quiet; a gesture of one's own hand; a key or MIDI; now and then; after another rule; only when told to | `stage/play/moments.py` |
| **Rule** | one sentence of these five: *Every 4 bars the fairy peeks out from behind a leaf, and it trembles.* | the scene |

**A scene** is a name, its figures and its rules, as JSON:

```
{"v": 1, "name": "Fairies in the leaves",
 "figures": [{"id": "fairy", "kind": "fairy", "size": 1.0, "hue": 0.12, "home": {"kind": "leaf"}}],
 "rules":   [{"id": "r1", "when": {"on": "bars", "every": 4}, "who": "fairy", "act": "peek", "to": {"kind": "leaf", "pick": "any"}, "beats": 6, "answer": "own"}]}
```

- **Targets by kind first.** `{"kind": "leaf", "pick": "any" | "largest" | "nearest" | "next"}` finds its thing in any room. `{"name": "Big leaf", "kind": "leaf"}` means that one, and where no thing has the name, another of the same kind. A room without leaves
  gives the act the nearest useful thing and the panel says so; nothing stops.
- **It sits in a clip cell** as a generator, `gen:room_scene`, with the scene in the cell's option `figures` (as a text cell keeps its `text`). So cueing, GO, columns, layers, blends, transitions, NEXT, undo, saving, the timeline, autopilot and baking are those that exist.
- **One engine**, `stage/play/engine.py`, no graphics: `Player(scene).frame(beat, dt, signals, things, events)` gives where every figure is (`At`), and which things were touched (`Touch`). Everything random comes from the scene's seed and the beat, so a baked loop repeats
  itself and PREVIEW shows what the wall will show. Under 1 ms.
- **One figure does one act at a time.** A new act takes over from where the figure is, so nothing jumps. A rule that would interrupt waits for the end of the act, or is dropped after a bar; `now: true` interrupts. A person's own hands (Live hands) are above every rule.
- **Drawing** is the figures' matter: hands by the neon look, fairies by theirs, any model by `stage/play/draw.py`. Things in front hide a figure exactly to their outline. Nothing mapped: the made-up room (`stage/play/testroom.py`) in PREVIEW and the panel, and on the wall one
  plain wall, so what was built at home plays anywhere.
- **Commands.** `slot_figures` `{deck, layer, column, scene}` puts a scene into a cell or changes it, in NEXT where a clip plays. `figures` `{op, ...}` is the tab's own: the scene somebody works on, its undo, the way to the wall (`stage/play/desk.py` lists the ops).
  `GET /api/figures?rev=` gives all the tab shows, sentences included; `/monitor/figures.jpg` its picture, made only while somebody looks. What an AI writes (`set`, `suggest`) comes as a suggestion in violet with the same sentences; accepted, it is an ordinary
  scene. Only when a person has allowed it does an AI change the scene directly, never within 8 s of the person's own change and never on top of a scene it has not read (`base`).
- **On a mapped wall** the output pass draws the scene last, at the projector's own places (`output_pass._scenes`), with the layer's opacity, master, BLACKOUT and FREEZE. The program picture (preview of the output, recording, Spout) does not contain it then, as with the Room look. Where nothing is
  mapped it is part of the program picture like any generator.
- **Time for a frame.** All figures of a scene are drawn in one pass into one target with 4 samples, and the light of what is touched in one more, so a second figure costs its triangles and not another full picture. The things' picture is uploaded once for a mapping. A scene has at most 6 figures and
  8 answers at a time. Where a figure needs a look that is dear by itself (the neon hands), only that figure pays for it, one look for all hands. A figure says what it costs (`Figure.cost`); its card in the gallery says "heavy here" when this computer is in Lean Mode or already below 80 % of its
  frame rate. Nothing is computed while no scene plays and nobody has the tab open.
- **Lean Mode** plays a baked loop, or the scene without glow and shadows.

**The tab.** The room as large as it can be, where one taps a thing and chooses what a figure shall do with it and when; under it the figures and ready-made scenes, moving; right the rules as sentences, every underlined word a choice. A thing shows its name when it is pointed at, all of them with
**Names**; one that is mapped but not named is dashed and is named there with one tap. **PREVIEW** (blue) plays at once; **Put it on the wall** uses the
normal launch. The first rule takes five taps: figure, thing, act, moment, wall. The rest (size, look, own keys) is under **More**.

![The Figures tab: a leaf was tapped, the fairy looks out from behind it](../docs/img/figures_choose.jpg)
![On a tablet](../docs/img/figures_tablet.jpg)

*Real pictures of the tab, in the made-up room (`tools/figures_tab.py`).*
## Room scenes (`stage/scenes/`, 2026-12-23, steps a to c of four)

What is on the wall now, kept by ROLE instead of by place, and put onto any other mapping. "Scene" alone also means a scene of figures, so the panel says **Room scene**. No AI in it.

- **Kept** (`pack.capture`): the main picture (what of the program picture was `seen`, what of it is `safe` and has to be seen anywhere, how `wide` a square of it was), the styles of the other surfaces by kind
  (`things.KINDS`: wall, cloth, ceiling, leaf, plant, pot, ledge, thing), the layers and clips that play with all their controls, effects and drivers, the Room look and the fairies, the tempo. Never corners, cuts, masks, grids or
  measurements, and nothing that belongs to a room's material (role, inset, border, extra light, feather).
- **Fitted** (`pack.fit`, no engine, no graphics card): the main surface is the largest one that is really seen, less what lies in front of it; one of the kind the scene was made for counts four times. The safe part of the picture
  is seen whole wherever the surface allows it, in its own proportions if they fit; how far it was stretched is said, and controls named in a layer's `proportion` (such as `gen/wide`) make up for it. A surface never shows more than the
  whole picture (`source.rect`). Other surfaces take their kind's styles in turn, or those of the nearest kind; what is missing on either side is said in plain sentences.
- **Put on** (`desk.py`): command `scene_pack` `{op, ...}`: `save {name, private?, proportion?}`, `put {id, main?, unit?}`, `back`, `rename {id, name}`, `remove {id}`. The clips go into a column of the deck "Room scenes", on layers of
  its own on top (`model.scene_put`, one undo step), so nothing in the grid is replaced. Fitting runs beside the show; if the mapping changed meanwhile, nothing happens. The tempo is set only while nothing else sets it. Master and
  BLACKOUT are never touched. Not while the Full show plays.
- **Back to before**: mapping, grid, Room look, what played (from its beginning) and the tempo, in one step, and one sentence says what came back. Kept in `<state>/scenes/before/`, the newest ten; the oldest of them is never dropped,
  so whoever tries twenty scenes still comes back to where the evening began.
- `GET /api/scenes?rev=` lists them; the live packet's `scenes` says which is on, how many ways back there are, and the sentences.
- **A look before** (`look {id, main?}`, `picture.py`): the program picture of the evening the scene was saved, on the shapes of this room, worked out beside the show without the graphics card and never on the projector. The Room look and
  figures are not in it. It follows the mapping while somebody looks. The Library's section **Room scenes** (`room_scenes.js`) shows it with the sentences and up to six surfaces to choose as the main one.
- **As one file** (`files.py`, `.roomscene`, a zip): scene.json, still.jpg, files.json, CREDITS.txt and the loops, 3D models and shaders with their pictures that the scene needs, each with its checksum and credit. `take()` reads one with care:
  names, kinds, counts, sizes and checksums; nothing in it is run, a shader goes through `stage.isf` like any other. Files go into folders of their own, and where a name is taken the scene asks for the new one, so nobody's file is replaced.
- **Private** is what nobody has said anything else about: a scene when it is saved or taken in, and a file without a known licence. `files.export` is the ONE place where a scene leaves the program, and it refuses while the scene or one file is
  private. A person lifts the mark of the scene (`share`) and of each file (`mark`), each after a question. The mark of a file goes by its contents (`<state>/scenes/marks.json`), so it holds in any scene and under any name, and a file that was
  changed afterwards is private again. Agents get the names and the marks, never pictures or files (`GET /api/scenes/picture.jpg`, `/api/scenes/file`, `POST /api/scenes/import` want the panel).
- Recording a private scene is allowed; `<video>.private.txt` beside the video says what it is. A clip in the deck "Room scenes" that nobody remembers putting there counts as private.

Still to come: (d) agents, the Figures tab, a guide. Only the main output. A saved scene does not carry its files until it is exported: on another computer what is missing stays dark, and is named.

## Live hands (`stage/livehands/`, 2026-12-23)

A person's two hands, seen by a camera, move the hands that `stage/mapping/hands.py` draws. User's guide: `docs/LIVE_HANDS.md`. Package map: the docstring of
`stage/livehands/__init__.py`. Not made in Lean Mode; the engine, the settings and the server work without the folder.

**The way of a picture.** `camera.Camera` (its own thread) or a `CameraSource` that plays the same camera gives a picture to `desk.LiveHands`, which keeps only the newest one. The hands'
thread takes it: `track.Tracker` finds up to two hands (21 points each, in space and in the picture), `signs.Judge` says for each finger how closed it is and whether it touches the thumb,
`retarget.fit` finds the drawn hand's pose, one-euro filters calm it. It publishes a finished `desk.Seen` for each hand; there is no lock between that thread and the
render thread. The render thread calls `LiveHands.frame(dt)` once a frame, which eases between readings, and `Hands.live` asks
`LiveHands.live(n)`. `drive.py` is the only file that knows the 25 numbers, `arm` and `whole` of "THE ONE WAY IN" in `stage/mapping/hands.py`.

**A process of its own.** `apart.Apart` starts `python -m stage.livehands.apart` when the camera goes on and ends it when it goes off; it does all the work on a picture (`desk.look`) and sends
back finished numbers. The picture lies in shared memory. Inside Stage the same work halved the frame rate (58 to 26). If the process dies it is started again, once; it ends with Stage.

**The networks.** `hand_landmarker.task` holds two TFLite networks. Over there `track.Quick` runs them with the package `mediapipe` where it is installed (39 ms for two hands on one core), else
`track.Tracker` with OpenCV's `dnn` (about 110 ms on two, both hands at once, one thread each). The setup file brings only OpenCV. With OpenCV the palm network runs while fewer than two hands are
followed, at most every 0.35 s when one is; a followed hand's square comes from its points in the picture before. Where hands are not looked at in pairs (two
over 40 ms) the hands are taken in turns, one a picture, so that every reading is fresh. The file is pinned by size and SHA-256 in `model.py` and `installer/windows/pins.json` (a test keeps them equal).

**Retargeting.** Directions of bones, not places: Gauss-Newton over 17 numbers (15 joints, spread, opposition) with a warm start from the last picture; a touching pair of tips adds the
condition that the drawn tips meet. Everything is clamped to what the drawn hand can do. A left hand is mirrored first. The palm's direction goes into `whole`; `arm()` finds
a forearm for which the wrist bends little.

**Gestures.** `gesture.fits` gives each shape the value of its worst part; a shape needs 0.64 and 0.15 more than the next one, else it is `unsure`, which never starts anything.
`check.Check` is the guided series; `signs.References.learn` takes a person's own open hand, fist and touches from it, and refuses what makes no sense.

**The command** `livehands`: {on, camera, mode: free|follow|mudra, mirror, follow: both|left|right, smoothing, reach, push_casts, forecast, mudra, trigger: {gesture, hand, do:
column|next|look|cast|none, column, transition, look, to}, record: name|false, play: name|"", delete, ask, check: start|short|stop, reference: use|forget}. Checked whole before anything changes.
`on: true` and `camera` only from the panel or the keyboard. Anybody else (an agent, the Assistant, a script that does not say who it is) gets only on: false, mode, mudra, trigger, record, play and
ask (`desk._may`): nothing that takes the hands away while a person's hands hold them, no camera off while a hand is in the picture, nothing a person has set, recorded or is recording. Settings keep everything but `on`. The live packet's `livehands` is words and numbers. A trigger's commands are submitted with
source `hands`, which counts as a human (`obs.HUMAN_VIA`) and pauses the Full show like any other hand on the grid.

**Routes.** `/api/livehands/cameras`, `/view` (points), `/picture` (JPEG, kept only while somebody looks): only for the panel (`X-Stage-Client: panel`) on this computer, never for a request with `X-Agent`.

**Signals.** `hand.<left|right>_<x|y|open|pinch|speed|near>` and `hand.seen`, 0..1, among the audio sources of the drivers.

**In the panel** `hands_view.js` builds one view: into `#page-hands` where the page has that region (the panel with tabs: one row in `TABS`, one `<section id="page-hands" class="page">`),
else as a card in Setup. The sign on every page is its own.

## Play along (2026-12-25)

One person plays an instrument, by MIDI or heard through a sound input, and the picture follows. For people: docs/PLAY_ALONG.md.

- `stage/player.py` `Player`: messages or hits in, the `play.*` signals out (drivers.AUDIO_SOURCES and TRIGGER_SOURCES hold them). With no source
  `step` returns the shared dict IDLE. `play.light` is the only signal a scene may use for brightness (at most 2.5 rises a second).
- `stage/midi.py`: aftertouch arrives as the kinds `chanpress` and `polypress`, read by the player only. `MidiControl.tap` / `.played`: the ports
  that are played along lose their default bindings and keep the person's own. `.quiet`: started for this alone, so no port has default bindings.
- `stage/playsound.py` `SoundFollower`: stands in for the Analyzer behind an AudioInput of its own, so the main sound input and its block in
  Lean Mode are untouched. `Permit`: off at every start, a person's yes, off ten minutes after the last hit.
- Command `play {op: allow {on, agree} | source {source: none | orba | midi | sound, port?, device?} | scene {id} | stop}`. Refused for every AI and
  automatic sender. `submit` lets `PlayAlong.resolve` look up or make the clip on the caller's thread. The model command `play_show` is internal.
- Live packet `play`: {source, hits, ago, hard, held, pitch, bright, level, busy, pad, pads, moves, bends, presses, permit, listening, device,
  port, scene, words}, or without the numbers while the source is none. `GET /api/play`: {scenes, problems, inputs, ports, midi, sound}.
- Lean Mode: MIDI and the sound input start when they are chosen and end when they are not. The layer limit counts layers that draw: before, four
  empty layers of a new show kept the fifth from being drawn.
- A wall look as a scene (`clip: "wall:<look>"`): `wall_look` puts it on, `PlayAlong.on_wall` then moves the values of `plan["room"]` in place, before `mapping.room.frame`, while
  `room.ready` is that look. The composition's controls and drivers are never touched, so the look keeps its name and a person's change ends the playing.
- `stage/player.py` is a person who plays an instrument; `stage/play/` are figures; `mapping.room.play` are the drawn hands that play with the room. Three things with nearly one name.
