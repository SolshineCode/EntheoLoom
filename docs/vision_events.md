# Vision events: a vision model finds the key moments of a clip

Library clips have no audio, and many have no beat-like motion either (a slow unfolding, a drifting tunnel), so
[tempo match](../stage/tempomatch.py) has nothing to put on the music's beat. Vision events fill that gap: when a clip is
imported, a vision model looks at it, labels it and names the moments that matter. Those moments are put on the clip's beat
grid, and the strongest one becomes an *anchor* that Stage can lock to the music.

It is **opt-in** and off by default. Nothing here runs unless you name a backend for that run.

## Use it

Every surface offers the same four choices: **off** (the default), **local** (the local LFM vision model), **agy** (Gemini)
and **both** (local and Gemini, recorded side by side). Anything that sends frames to Gemini (agy, both) asks for an explicit
yes for that one run.

```
# command line
entheoloom import clip.mp4 --vision-events local                   # while importing (also: python -m loopkit.ingest ...)
entheoloom vision library/clips/my-clip --write                    # a clip already in the library; run again to re-analyse
entheoloom vision library/clips/my-clip --backend both --write --confirm-external
entheoloom vision library/clips/my-clip --show                     # what is stored (asks no model)
entheoloom vision library/clips/my-clip --clear                    # remove it
entheoloom play --tempo-match auto+vision                          # lock the key moment to the beat where motion has no peak
```

* **Panel, import sheet:** each video has a "Label key moments (optional)" choice (Off, Local, Gemini, Both). Gemini and Both
  show a consent line (the frames are sent to Google, this one time) and a box that must be ticked. It applies to that import
  only and is never remembered (nothing is stored in the browser).
* **Panel, library:** a clip's menu has "Key moments...": choose a backend (same consent box), Analyse (also re-analyses),
  Show, Clear. Analysis runs in the background (Gemini takes 40-100 s a clip); a status line under the search bar polls the
  queue every 2 s and the panel stays usable.
* **Agents, over the control channel** (`POST /api/cmd`, so over ssh with the token as for every command):
  `{"cmd":"vision","op":"analyse","clip":"my-clip","backend":"local"}`, ops `analyse`, `show`, `clear`, `status`. Progress and the
  shown result are in the live packet's `vision` (`jobs`, `shown`). For `agy` or `both` the command must carry
  `"confirm_external": true` (exactly true) or it is refused: an agent that has not been told the frames leave the computer cannot
  start it by accident. Local needs nothing.
* **HTTP:** `GET /api/library/vision` (queue; `?clip=NAME` adds the stored result as `shown`), `POST /api/library/vision/analyse`
  `{clip, backend, confirm_external?}` (403 without it for agy and both, 429 when too many wait), `POST /api/library/vision/clear`.
  The import route takes `vision_events=local|agy|both` and `confirm_external=1`; the importer refuses agy and both without it.
* `{"cmd":"settings","tempo_match":"auto+vision"}` and `entheoloom demo-pilot --offline --audio SONG --tempo-match auto+vision`
  use the stored events.

### Both backends side by side

`both` runs local, then agy. The `vision` field holds agy's result (local's if agy failed) and the other one under `other`,
plus `agreement`: how many of the primary's events have an event of the other within 0.25 s / 0.5 s, the median distance and
whether both picked the same anchor. The two see the same motion candidates, so agreement is not two independent observers.

## The two backends

| | `local` (default when you turn it on) | `agy` (`both` runs the two) |
|---|---|---|
| Model | the local Ollama vision model of Stage's pilot (`hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M`) | Gemini through the Antigravity CLI |
| Where the frames go | nowhere: Ollama on this computer, loopback only | **to an external service** (Google), as contact sheets |
| How it answers | JSON-schema constrained: the frame it names must be one of the frames on the sheet it was shown | free text, parsed for one JSON object |
| Bounds | 90 s per call, 300 s per clip; what was answered by then is kept; asked on the CPU (`num_gpu` 0), like the pilot | `--print-timeout` 900 s and an idle cut-off of at least 600 s (agy shows its answer as a TTY animation and is slow to start); needs `pywinpty` |

**agy sends the clip's frames to an external service.** It is never automatic and has no saved setting: it runs only when
you pass `agy` or `both` for that run (`--vision-events agy`, `--backend both`, the panel's ticked box, `confirm_external`), the
command line prints a notice, and a script or agent must say `--confirm-external` / `confirm_external` itself. Use it only on footage you own or may share.

**A failure never fails an import.** No Ollama, no agy, a timeout, an answer that is not JSON: the clip is written as
usual and its `vision` field says `status: failed` and why (`note`).

## The key points set the tempo, and play on the beat

The vision step does more than label a clip: its key points are used to **read the clip's tempo**, and Stage can then play the
clip so **every key point lands on a beat**.

1. **Tempo from the key points** (`loopkit/beatmap.py`, `derive_tempo`). A loop is a whole number of beats long, so its tempo
   is `beats * 60 / duration` for some whole `beats`. Every count that gives 60 to 240 BPM is scored by how tightly the key
   points sit on that grid (with the best phase offset), chance-corrected so a fine grid cannot win by fitting anything,
   with a small penalty per doubling of the count; ties between octaves go to the tempo nearest the entered one. The
   confidence combines the score and the margin over the best rival tempo.
   * With at least **4 usable key points** (not calm, not the loop seam, strength 0.4 or more) and confidence of at least
     **0.7**, the derived tempo **replaces** the BPM entered at upload: the sidecar's `beats` (so `bpm`) changes,
     `bpm_entered` / `beats_entered` keep what the person entered, `bpm_source` is `key-points`.
   * With fewer points or a lower confidence the entered BPM stays and `beatmap.tempo.reason` says why.
   * `--keep-bpm` (CLI), `keep_bpm: true` (control command / HTTP) and the panel's **Keep my BPM** box always keep it.
     `--restore-bpm`, the control op `restore_bpm`, `POST /api/library/vision/restore` and the editor's **Restore my BPM**
     button put the entered one back. Replacing is the default because the owner asked for it; it is a loud, reversible default.
   * A clip already in a grid keeps the beat count it was loaded with until the library is read again (a finished analysis
     rescans it).
2. **The beat map** (`beatmap` in the sidecar): the key points as `{frame, t, beat_pos, snap_beat, residual_ms, label, kind,
   strength}` on the tempo grid (lines at `offset_beats + k`), plus the nearest half-beat and bar and the residual to each. It
   also holds the consistency of the grid and, in `tempo`, the derivation's confidence and reason.
3. **Beat warp** (`--tempo-match auto+beatwarp`, also `half-double+beatwarp`; off by default). Plays the clip through a smooth,
   monotone time remap (Fritsch-Carlson, with a piecewise-linear fallback) with a knot at every key point: the picture's speed
   stays within -20 % / +25 % of the declared tempo, it never stalls or runs backwards, and the loop keeps its length. A key
   point the bound cannot reach (it would need more than +-25 %) is left out, strongest points first. The usual rate fold to
   the music's tempo and the phase lock to the music's downbeat then apply, so the key points land on the music's beats.
   `+vision` locks one anchor's phase; `+beatwarp` moves all of them. A clip without a beat map plays as plain auto.

## Demo recipe: showing the sync with the clip's own motion

A demo of beat warp must show the CLIP landing on the beat, so every audio-reactive effect has to be off: with the offline
renderer's default `--reactive mv` preset (kick pulse, zoom, shake, bands to colour) the whole screen moves on every beat and
hides whether the clip itself is in time. Render with **`--reactive off`**, which leaves the composition's effect chain empty, so
the two videos differ only in the playback time remap:

```
python -m entheoloom demo-pilot --offline --audio SONG.wav --bpm 122 --downbeat 0.0 --fps 60 --size 854x480 --seconds 30 \
    --library LIB --clips CLIP --hero CLIP --hero-every 64 --cut-bars 64 --reactive off --tempo-match off            # before
python -m entheoloom demo-pilot ...same... --reactive off --tempo-match auto+beatwarp                                      # after
```

Before: the clip at its own speed (its sidecar's `beats` set to `tempo * duration / 60`, rate 1.0, so loops drift against the
music). After: the clip with a whole number of beats per loop (for example 16), a beat map whose strongest point is the moment to
sync, and `auto+beatwarp`. Pick a track whose kick falls on that beat (check the low band of the audio, not just the beat grid),
and measure from the render's plan log: the on-screen time of the key frame in each loop against the bass onsets of the audio.
A clip's calm tail shows up as repeated frames (the renderer fails a render above 5 %), so trim a tail that is only a still
picture, and note that `--reactive off` makes the renderer's own audio-reactivity check fail by design.

## Editing the beat map

* **Panel:** the import sheet's job list gets **Key points** when key moments were on; a clip's **Key moments... > Beat map...**
  opens the editor: the clip's frames as a strip, the beat grid of its tempo over it, each key point with its snapped beat and
  residual in ms. Change the **Tempo** field and everything re-snaps live (a preview; the field says "from key points" when the
  tempo came from them, "preview, not saved yet" when you are trying another). Drag a marker to move a point, click the strip to add
  one, **x** deletes. **Save and confirm** stores the points (and a typed tempo, as the nearest whole beat count).
  **Restore my BPM** puts the entered tempo back. The sheet that picks the file runs before there are any frames to look at, so
  the editor opens on the finished clip, not inside that sheet.
* **CLI:** `entheoloom vision CLIP --beatmap` shows it; `--bpm N` re-snaps on that tempo; `--drop FRAME`, `--add FRAME[:BEAT]`,
  `--confirm` with `--write` edit and store it; `--restore-bpm`.
* **Control command:** `{"cmd":"vision","op":"beatmap","clip":C}` (result in the live packet's `vision.beatmap`), with `bpm`
  (a preview unless `"apply":true`), `points`, `confirm`, `offset` to edit; `{"op":"restore_bpm"}`; `analyse` takes `keep_bpm`.
* **HTTP:** `GET /api/library/vision/beatmap?clip=C[&bpm=N]`, `POST /api/library/vision/beatmap/edit {clip, points?, confirm?, bpm?,
  offset?}`, `POST /api/library/vision/restore {clip}`, `GET /api/library/vision/strip?clip=C` (the frame strip, JPEG);
  `keep_bpm` on `/api/library/vision/analyse` and the import route.

## How it works

1. **Candidates (no model).** A frame-difference series gives candidate times: hard cuts, motion peaks, the steepest rise, the
   calmest point and, for a loop, the seam. The model ranks and labels candidates instead of guessing times from nothing, and
   an event it names within a quarter second of a candidate is moved to that candidate's exact frame (`refined`; the model's
   own time stays in `t_model`).
2. **Frames.** 16 to 48 frames (uniform, plus extra frames around the biggest candidates) go on timestamped contact sheets
   of 12 frames, each cell labelled with its frame number and time, candidates starred.
3. **Backend.** An overview question (title, description, tags) and one question per sheet for up to 3 events (frame, label,
   kind, strength 0 to 1).
4. **Beat grid.** Each event time becomes `beat_pos`, a position in beats of the clip's own tempo (stored or given with
   `--bpm`) counted from its downbeat frame, snapped to the nearest beat with the residual in beats and milliseconds.
5. **Anchor.** The strongest event that is not a calm or the loop seam (at least 0.4 strong). Its `phase_beats` is where inside
   a beat it falls, the same meaning as `motion.phase_offset_beats`.

The result is the sidecar's additive `vision` field (see [loopkit/FORMAT.md](../loopkit/FORMAT.md), "Vision events").

## Locking to the music (tempo match)

`--tempo-match auto+vision` (or `half-double+vision`) chooses the phase source clip by clip: the motion peaks when their
confidence is high enough (as before), else the vision anchor if its confidence is at least 0.5, else none (the clip is
folded to the music's tempo but not phase locked). Plain `auto` and `half-double` never read `vision`. The clip is then
started so its anchor lands on a music beat, and the existing slew walks it back after a speed modulation.

## What was checked (honest numbers)

Seven library clips (2 to 7 s, 24 fps), both backends, one run each, frames and events looked at by eye (the contact sheets and
a strip of frames around every returned event time). Spot-check means: is what the label says visibly happening in the frame
at the returned time (and a few frames either side)? It does not mean the event starts on exactly that frame: a person cannot
see a one frame error, and the time is a motion candidate's frame within a quarter second of the model's.

| Clip | Gemini (agy): events, s | LFM3-VL 2B (local, CPU): events, s | Gemini spot-check (excl. loop seam) | LFM spot-check | LFM time within 0.25 s of a Gemini event |
|---|---|---|---|---|---|
| crystals-hypercube-unfolding-19b (173 frames) | 8, 89 | 9, 152 | 7 of 8 | 1 of 9 | 7 of 8 |
| crystals-hypercube-tunnel-4b | 4, 44 | 3, 116 | 3 of 3 | 2 of 3 | 2 of 3 |
| hypercube-returning-back-to-its-frame-4b | 5, 101 | 5, 102 | 3 of 4 | 1 of 5 | 4 of 4 |
| people-dancing-and-jumping-9daadf0c-4b | 6, 51 | 6, 127 | 5 of 5 | 4 of 6 (from labels) | 5 of 5 |
| deer-woman-s-haunting-justice-scene-4b | 4, 57 | 3, 116 | 4 of 4 | 1 of 3 | 2 of 4 |
| veo-0f23-4b | 5, 40 | 4, 120 | 4 of 4 | 0 of 4 | 3 of 4 |
| cockpit-flight-4b | 4, 80 | 3, 119 | 3 of 3 | 0 of 3 | 3 of 3 |
| **Total** | 36 events, 40 to 101 s (median 57) | 33 events, 102 to 152 s (median 119) | **29 of 31 (94 %)** | **9 of 33 (27 %)** | 26 of 31 (84 %), 28 of 31 within 0.5 s |

* **Gemini (agy)** gave specific, correct labels ("outer ring swings wide", "stag dissolves into mist", "entering first
  glowing gate"); the two misses were vague ("gimbal rotation begins", "motion rises as the chamber expands"). On the
  hypercube unfolding clip two separate runs named different event sets but the same strongest event (frame 69, the core
  glowing at the centre of the cube), so the anchor was stable.
* **LFM3-VL 2B (local)** mostly confirms the starred candidates it is shown: its labels are often the kind word again
  ("flash", "peak", "reveal") or an echo of the prompt ("starred frame"), and "flash" was given to frames where nothing flashes.
  It is right on obvious content ("deer jumps", "color shift", "green laser appears") and wrong or empty otherwise. Its times are
  good only because they are snapped to the motion candidates. Use it as a free, private first pass, not as the final word.
  Two of its events on the unfolding clip were `calm` at frames that are in fact motion peaks.
* **Agreement** is not independent: both backends are shown the same starred candidates and both snap to them, so 84 % says they
  pick the same candidate frames, not that two observers found the same moments. They agree much less on kind and label.
* **Latency** was measured on a busy machine with the local model on the CPU (as Stage's pilot runs it); Gemini's time is mostly
  waiting for agy to start and drip its answer.
* The strongest-event anchor of the unfolding clip (frame 69, 7.58 beats at its stored 158.15 BPM, phase 0.58) is what the demo uses.

### Demo: the anchor on the beat

`crystals-hypercube-unfolding-19b` played against a 142 BPM soundtrack (downbeat 0.428 s) in an offline render, 854x480 at 60 fps, 7 s,
the clip folded to the music's tempo by tempo match in both videos; only the phase lock differs. The time the anchor frame (69)
is first on screen, against the nearest beat of the music: with `--tempo-match auto` (no lock, the clip starts at its frame 0 on
the downbeat) **-175 ms** (3.633 s); with `--tempo-match auto+vision` **+14 ms** (3.400 s, within one 16.7 ms frame). Events
that were not the anchor stay where they were (frame 93: +97 ms before, -153 ms after), as they should: one anchor fixes one
phase.

## Not done yet

* Hit points: events are not yet offered to the offline renderer or the pilot as accent triggers (a strong event could
  fire an accent). It touches the render and effects code, so it is left for a follow-up.
* The anchor is put on a beat, not on a bar or phrase line.
* Candidates come from frame differences, not optical flow, and are as good as that: a clip whose big moments are slow
  changes in light or colour is found poorly.
