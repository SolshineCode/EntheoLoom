# Theme show: the test takes of 2026-12-15

What stands behind the numbers in `stage/DESIGN.md` "Theme show" ("A test take", "The chapter camera"). No video and
no 3D scan is in the repository: the takes used Smithsonian Open Access scans and a CC BY-NC-SA track that stay on
the machine that made them.

Setup, the same for all three: Stage hidden, 1280x720, the recorder at 30 fps, quality high, h264_nvenc, on a GTX 1650
Ti laptop; the sound came from a file fed in place of the sound input (no device opened, nothing played); theme
"Human Evolution", 4 chapters of 8 bars, tempo set to 116.65 BPM; a library of 8 clips and 6 scans whose `.json`
files had `tags` added for the test. The driver (`make_take.py`, as it was run from a scratch folder; its paths
point there) plans the theme, plays it through once (Start, Next, Next, Next), then sends `theme record` for 68 s.

| take | file (not kept here) | what happened |
|---|---|---|
| 1 | `stage_20261215_033517.mp4` | STALLED: one chapter for all 68 s. The driver sent `resync` 0.3 s after the take began. That is a hand on the controls, so the Full show paused ("Paused: you took the controls", `take1_session_events.jsonl`, the `showpilot` line after the `resync` command) and the story waited. The handover rule worked; the driver was wrong. |
| 2 | `stage_20261215_033748.mp4` | The driver sends `resync` before `theme record`. Chapters changed at 14.6, 31.3 and 47.4 s. Models seen from wherever their spin had them (backs of heads, skulls from above). |
| 3 | `stage_20261215_042144.mp4` | After the chapter camera change: models with anchors placed still and turned to the camera (the `set` lines for `turn`, `tilt`, `roll`, `speed` in `take3_session_events.jsonl`). Chapters at 14.5, 31.1 and 47.8 s. |

## Files

- `takeN_session_events.jsonl`: the session log's `theme`, `rec`, `showpilot` and `flight` lines and the `theme`,
  `rec`, `showpilot`, `resync`, `go`, `bpm` and facing `set` commands, as Stage wrote them (fields `v`, `wall` and
  `resolved` left out). The `rec` lines carry the take's start and its length (`"what": "stop", "seconds": 68.03`).
- `take2_recorder_lines.txt`, `take3_recorder_lines.txt`: the recorder's own console lines. Take 1's console was
  overwritten by take 2; its two lines were `[rec] recording stage_20261215_033517.mp4 (output, 30 fps, native,
  h264_nvenc, audio input)` and `[rec] saved stage_20261215_033517.mp4 (68 s, 85 MB)`, and its session log is here.
- `take2_driver_output.txt`, `take3_driver_output.txt`: what the driver printed (the plan, the chapter changes as
  seen in the live packet twice a second, "dropped 0" from the recorder's state, the engine's error list: empty).
- `take2_credits.txt`, `take3_credits.txt`: the credits file Stage wrote beside each video.
- `checks.txt`: for each take, one line of `stutter.py` and one of `sound1s.py`.
- `stutter.py`, `sound1s.py`: the two checks, as run (they read the track from a scratch folder).

## Reading `checks.txt`

- Picture: 2041 frames each; repeated frames (two frames that are the same picture): 12, 5 and 4.
- Sound, `stutter.py`: it places every quarter second of the recording in the track and counts jumps. It reports 23,
  20 and 17 "timing jumps". They are not dropouts: the track repeats bars, and a quarter second of it matches in
  several places (the reported "drift" of over 100 s is such a mismatch). An older take that was listened to and is
  clean gives 17 the same way.
- Sound, `sound1s.py`: the same with whole seconds, which a repeated bar does not fool. Takes 2 and 3: all 68
  seconds at one offset (0.217 s and 0.267 s: the track began that long before the recording), none more than 15 ms
  away. Take 1: one second off (the first, where the driver's resync fell).
- "1 with a silent gap" is the same quarter second in every take, also in the older clean one: a quiet spot of the
  track itself.

## Limits

One machine, one theme, one library, 68 s each. Nobody has yet watched take 3 from start to end at full size: the
camera was checked on twelve stills taken from it. On those, the orangutan skull, the bust and the life mask face the
camera or stand three-quarter; the gibbon skull is turned down and to the side (its anchors came from the geometry
finder and were not corrected by hand).
