# Porting AUTO MAP (camera-assisted mapping) to Stage

Status 2026-12-06: not ported. This note says what a port needs. Sources read: `automap.py` (2,269 lines),
`camera_worker.py` (635 lines), their coupling in `live_visuals.py`, the AUTO MAP card in `panel.html`, and
`tests/test_automap.py` + `tests/test_automap_thin.py` (1,037 lines).

## What it does

A webcam looks at the wall. The engine projects calibration patterns over its own output, the camera takes stills,
classical computer vision turns them into a camera-to-projector map, and the results become ordinary surfaces (so the
Mapping tab's undo covers them). Three stages:

1. **Calibrate.** An ArUco marker grid (6 x 4 markers, a planar homography, fast) and Gray-code structured light (a
   dense camera-to-projector map for non-planar sculptures). A lens fit (k1, k2), the reprojection error, a coverage
   figure, and a refusal with a reason when the result is poor (fewer than 8 markers, RMS over 4 projector px, too
   little contrast). Two camera poses can be merged when one view sees only part of the projection. Per-camera
   profiles (built-in webcam: 3 averaged stills, longer settle, mirrored image detection; USB webcam).
2. **Detect.** A lit-difference image (grey frame minus black frame), faces split by camera edges, a click on the
   camera picture picks a face, then quad or polygon fitting, a candidate list with confidence, CREATE. A "thin
   parts" path (grass blades, leaves) builds label images and creates MASK surfaces, one per part, in a group.
3. **Verify.** Thin outlines of each surface are projected, found in the camera, and the corners are moved until the
   projected outline sits on the physical edge (a few closed-loop iterations).

An optional AI assist (only while the root program's ONLINE plugin is on) can propose polygons and verify nudges; every
answer goes through validators, and a person mask redacts people from stills before anything is sent.

Safety rules in the code: patterns are static, at most 170 to 190 of 255 bright, each held at least 0.5 s (2 changes a
second at most); BLACKOUT, a master below 5 % and PANIC cancel a running sequence and hide the pattern; while a session
is active the wall shows only the pattern or black.

## Dependencies

- `opencv-contrib-python` (cv2 with `cv2.aruco`). Never together with `opencv-python` (both unpack into `cv2/`).
  Stage does not use OpenCV today.
- `numpy` (already used).
- The webcam worker `camera_worker.py` (its own process, see below). Its person segmentation and pose use `mediapipe`
  and two model files in `models/camera/`; AUTO MAP needs only `/still` and the person mask (the mask is optional: it
  is used to redact people before an AI request).
- Optional: `psutil` (the worker exits when its parent is gone), the ONLINE plugin's vision client (AI assist).

## The worker process

`camera_worker.py` is a standalone HTTP server on 127.0.0.1 (header `X-Token`), started and stopped by the root
program's `camera_layer.CameraLayer` (1,079 lines) when the performer switches CAMERA on. Why a process: a webcam
driver hang or a MediaPipe crash cannot take the show down, and it runs at below-normal priority on the CPU. AUTO MAP
uses `GET /still?skip=N` (the N-th frame grabbed after the request, grey 640 x 360, so the still is taken after the
pattern is on the wall) and the exposure lock (`POST /config {lock_exposure}`). The worker writes nothing to disk;
stills live in memory only.

For Stage the worker can be copied unchanged (it imports nothing from the root program). What must be written is the
Stage side of `CameraLayer`: start / stop the process, the token, health, the `still()` and `lock_exposure()` calls,
device listing. That is a small slice of `camera_layer.py` (the rest of it is the crowd-camera visual layer, which Stage
does not have).

## The wizard's commands (`{"cmd": "automap", "op": ...}`, validated by `automap.validate_command`)

`check` (camera ready, mirror detection), `profile {name: builtin|usb}`, `pose {n: 1|2}`, `framing {on}` (a live
framing check with advice), `watch {on}` (a live camera view, 15 minutes at most), `calibrate {gray}`, `detect`,
`pick {x, y}` (0..1 on the camera picture), `drop {i}`, `create {keep?, names?}`, `verify {ids?}`, `detect_thin
{use_found}`, `create_thin {name}`, `ai_polys {polys}`, `ai_prepare {kind: detect|verify, instruction}`, `ai_send
{confirm_person}`, `ai_discard`, `cancel`, `undo`, `reset`. State for the panel: `AutoMap.state()` (step, busy,
progress, message, error, candidates, report, calibration summary, AI state); the camera picture is
`GET /automap-image` (JPEG from memory, dropped after 10 idle minutes or when the camera goes off).

## What is tied to the root program

- **The overlay** (`AutoMapOverlay`): draws the pattern full frame over the projector output, bypassing mapping, and
  counts drawn patterns so a capture waits for its pattern. In Stage it belongs in `stage.mapping.output_pass`, after
  the aids, with the same rules (static, at most 190 / 255, held 0.5 s). It also has to blank the program picture while
  a session is active (the root clears the target), and it must respect Stage's BLACKOUT / freeze / safety state
  (`engine.safety_state()`) instead of the root controller's `panics` counter and `vals["blackout"]`.
- **The engine bridge** (`EngineBridge`): on the GL thread it applies the wizard's queued surface commands through
  the root `surfaces.validate_cmd` and `Mapper.command`, and refreshes a surface snapshot the wizard thread reads. In
  Stage this becomes `engine.mapping.command(...)` on the render thread plus a snapshot of the active output's set.
  The op names differ: the wizard emits `replace` and `corners` (kept in Stage) and, for thin parts, mask surfaces.
- **Mask surfaces** (shape `"mask"` with a label image in `masks/`, `group`, per-group settings): dropped from the
  Stage copy of `surfaces.py`, and the Stage surface shader has no label-image path. Porting DETECT THIN PARTS means
  putting both back (the root `surface_render.py` code for `useMask` / `lbits` / `mtex` and the merged-draw logic) and
  storing the label images next to `mapping.json`. Without thin parts the rest of the wizard works on quads and
  polygons only.
- **Coordinates**: the wizard works in projector pixels of the output size, as Stage does; it reads the size from the
  surface snapshot, so it follows the active output.
- **Calibration files**: `calibration/<profile>/pose<n>/` next to the root program. In Stage: `<state_dir>/calibration/`
  (venue data, like `mapping.json`).
- **AI assist**: `plugins.online.vision` from the root program. Stage has its own assistant back ends (agy, claude -p)
  with no image input today; port the assist last, or leave it out.
- **Panel**: the AUTO MAP card (camera picture, step buttons, candidate list, verify report, the "nobody should be
  looking at the projector" warning). It would go at the end of the Mapping tab, as in the root panel.

## Size estimate (honest)

| Part | Work |
|---|---|
| Copy `automap.py` maths and wizard (calibration, detection, verify), adapt the bridge and paths | 1 day |
| Copy `camera_worker.py`; write a Stage camera link (start / stop, token, still, exposure lock, devices) | 1 day |
| Overlay in `output_pass` with BLACKOUT / freeze / safety hooks, pattern-drawn counter, session blanking | 0.5 day |
| Engine command, live key, `GET /api/automap` + `/api/automap/image` routes, assistant table entry | 0.5 day |
| Port the 1,037 lines of tests (most are pure maths and run as they are; the bridge tests need rewriting) | 1 day |
| Thin parts: mask surfaces back in the model, the shader and the store (label images next to mapping.json) | 1 to 1.5 days |
| Panel card (by the panel author) | 1 day |
| A real-wall session to confirm it still works (the root's own notes: 3 of 5 AI labels were wrong in one session, and the camera saw only 72 % of the projection from the laptop) | 0.5 day plus fixes |

About 5 to 6 days without thin parts and the AI assist, 7 to 8 with them. The maths ports almost unchanged; the
risk is in the camera process and in real-wall behaviour, which only a session in front of the wall can check.
