# Dell Venue 11 Pro 7130 — Lean Mode & Projection Mapping Verification (2026-12-25)

**Issue:** #117 · **Commit tested:** `6ea1dd8` (`main`) · **Power:** Mains (AC, battery `80% -> 84%`)  
**Hardware:** Dell Venue 11 Pro 7130 MS · Intel Core i5-4210Y (2c/4t) · Intel HD Graphics 4200 (OpenGL 3.3.0 - Build `20.19.15.4835`) · 4,016 MB RAM · Windows 10 Pro `19045` · Python `3.11.18`  
**Displays:** Built-in `1280x720` (`DISPLAY1`) + external `1280x720` Mini-HDMI projector (`DISPLAY2`, Windows *Extend*)

---

## 1. Automated Lean & Touchmap Suite (`.\lean_tablet_check.cmd --no-speed`)

- **Command:** `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/stage -k "lean or touchmap"`
- **Result:** **`196 passed, 3 skipped, 6678 deselected, 1 warning in 546.57s (0:09:06)`** (`0` failures)
- **Warning observed:** `tests/stage/test_stage_panel_static.py:6128: DeprecationWarning: invalid escape sequence '\d'`

---

## 2. Projector Speed Test (`.\entheoloom.cmd speed-test --no-questions`)

- **Loading time:** `11.1 s` (three `1280x720` loops in memory throughout)
- **Summary:**
  - `854x480`: held **29.2–29.4 fps** across all 22 stages, up to **3 loops + 4 flat surfaces with simple room look** (`34%` spare frame time).
  - `1280x720` (surfaces drawn at `960x540` — Lean Mode default): held **29.4 fps** across all stages up to **3 loops + 4 flat surfaces with simple room look** (`23%` spare frame time).
  - `1280x720` (full-size surfaces): held **29.3–29.4 fps** up to **3 loops + 4 flat surfaces with simple room look** (`11%` spare frame time).
  - `1920x1080`: not measured (`the screen is smaller than this`; connected projector is native `1280x720`).
  - `Part 2 (Camera)`: not asked for (`--no-questions`).

### Full Measurements

| Size | Loops | Mapping | FPS | Late% | Frame (ms) | f95 | Work (ms) | w95 | GPU (ms) | g95 | RAM (MB) | Clip VRAM (MB) | CPU% | All% | Clock% | Min% |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 854x480 | 1 | none | 29.2 | 0.0 | 34.2 | 35.1 | 10.8 | 15.1 | 1.5 | 1.8 | 340 | 190 | 11 | 20 | 59 | 44 |
| 854x480 | 1 | flat1 | 29.3 | 0.0 | 34.1 | 35.2 | 11.1 | 15.1 | 2.4 | 2.7 | 337 | 190 | 9 | 16 | 57 | 48 |
| 854x480 | 1 | flat4 | 29.3 | 0.0 | 34.1 | 34.9 | 11.4 | 15.5 | 2.4 | 2.7 | 338 | 190 | 9 | 17 | 57 | 47 |
| 854x480 | 1 | cutout | 29.3 | 0.0 | 34.1 | 35.0 | 11.6 | 15.5 | 3.0 | 3.3 | 341 | 190 | 8 | 16 | 61 | 45 |
| 854x480 | 1 | flat12 | 29.4 | 0.0 | 34.0 | 34.9 | 12.0 | 16.7 | 2.7 | 3.0 | 341 | 190 | 10 | 17 | 57 | 52 |
| 854x480 | 1 | curved1 | 29.3 | 0.0 | 34.1 | 34.9 | 11.9 | 15.9 | 2.1 | 2.4 | 354 | 190 | 10 | 20 | 55 | 44 |
| 854x480 | 1 | curved4 | 29.3 | 0.0 | 34.1 | 35.1 | 12.3 | 16.1 | 2.3 | 2.6 | 366 | 190 | 11 | 19 | 51 | 44 |
| 854x480 | 2 | none | 29.3 | 0.0 | 34.1 | 34.8 | 11.8 | 15.5 | 2.1 | 2.5 | 354 | 190 | 11 | 19 | 51 | 44 |
| 854x480 | 2 | flat1 | 29.3 | 0.0 | 34.1 | 34.9 | 12.1 | 16.2 | 3.0 | 3.4 | 354 | 190 | 10 | 17 | 57 | 47 |
| 854x480 | 2 | flat4 | 29.4 | 0.0 | 34.0 | 34.8 | 11.7 | 16.4 | 3.1 | 3.5 | 347 | 190 | 9 | 16 | 62 | 49 |
| 854x480 | 2 | cutout | 29.4 | 0.0 | 34.1 | 35.1 | 13.7 | 18.9 | 4.9 | 6.0 | 344 | 190 | 9 | 16 | 57 | 42 |
| 854x480 | 2 | flat12 | 29.4 | 0.0 | 34.0 | 34.9 | 14.6 | 19.6 | 5.0 | 5.2 | 344 | 190 | 10 | 16 | 61 | 48 |
| 854x480 | 2 | curved1 | 29.3 | 0.0 | 34.1 | 34.9 | 12.7 | 17.5 | 4.0 | 4.1 | 354 | 190 | 9 | 16 | 59 | 49 |
| 854x480 | 2 | curved4 | 29.3 | 0.0 | 34.1 | 34.9 | 13.8 | 18.3 | 4.2 | 4.3 | 366 | 190 | 10 | 19 | 55 | 45 |
| 854x480 | 3 | none | 29.3 | 0.0 | 34.1 | 35.1 | 13.4 | 18.2 | 4.4 | 4.5 | 354 | 190 | 8 | 16 | 59 | 50 |
| 854x480 | 3 | flat1 | 29.4 | 0.0 | 34.0 | 35.1 | 15.1 | 19.9 | 5.9 | 6.0 | 354 | 190 | 10 | 22 | 62 | 48 |
| 854x480 | 3 | flat4 | 29.4 | 0.0 | 34.1 | 35.1 | 15.1 | 20.5 | 5.9 | 6.1 | 344 | 190 | 10 | 17 | 59 | 51 |
| 854x480 | 3 | cutout | 29.3 | 0.4 | 34.1 | 35.3 | 16.0 | 21.2 | 7.0 | 7.2 | 345 | 190 | 10 | 18 | 60 | 47 |
| 854x480 | 3 | flat12 | 29.4 | 0.0 | 34.0 | 34.9 | 15.7 | 21.2 | 6.1 | 6.3 | 345 | 190 | 10 | 17 | 62 | 52 |
| 854x480 | 3 | curved1 | 29.4 | 0.0 | 34.0 | 35.0 | 14.5 | 19.2 | 5.0 | 5.2 | 354 | 190 | 10 | 19 | 60 | 49 |
| 854x480 | 3 | curved4 | 29.3 | 0.0 | 34.1 | 34.9 | 14.8 | 20.0 | 5.3 | 5.4 | 366 | 190 | 10 | 17 | 61 | 48 |
| 854x480 | 3 | room | 29.4 | 0.0 | 34.1 | 35.1 | 16.8 | 22.1 | 7.4 | 8.7 | 360 | 190 | 10 | 19 | 69 | 50 |
| 1280x720 | 3 | none | 29.4 | 0.0 | 34.0 | 35.0 | 15.2 | 19.9 | 5.5 | 5.6 | 356 | 190 | 9 | 18 | 61 | 49 |
| 1280x720 | 3 | flat4 small | 29.4 | 0.0 | 34.0 | 34.7 | 17.6 | 22.7 | 7.5 | 7.7 | 362 | 190 | 10 | 18 | 57 | 47 |
| 1280x720 | 3 | cutout small | 29.4 | 0.0 | 34.0 | 35.0 | 18.5 | 23.2 | 8.6 | 8.7 | 361 | 190 | 9 | 16 | 60 | 51 |
| 1280x720 | 3 | flat12 small | 29.4 | 0.0 | 34.1 | 34.8 | 18.4 | 23.8 | 7.7 | 7.8 | 361 | 190 | 10 | 18 | 59 | 46 |
| 1280x720 | 3 | curved4 small | 29.4 | 0.0 | 34.1 | 35.0 | 17.0 | 21.6 | 6.6 | 6.8 | 377 | 190 | 10 | 18 | 58 | 46 |
| 1280x720 | 3 | room small | 29.4 | 0.0 | 34.0 | 34.8 | 20.9 | 25.7 | 10.9 | 11.0 | 382 | 190 | 10 | 17 | 59 | 50 |
| 1280x720 | 3 | flat4 | 29.4 | 0.0 | 34.0 | 34.7 | 18.9 | 23.0 | 7.8 | 7.9 | 368 | 190 | 11 | 19 | 53 | 45 |
| 1280x720 | 3 | cutout | 29.3 | 0.0 | 34.1 | 35.0 | 21.0 | 25.0 | 10.1 | 10.3 | 373 | 190 | 11 | 19 | 53 | 42 |
| 1280x720 | 3 | flat12 | 29.4 | 0.0 | 34.0 | 34.9 | 17.4 | 23.6 | 7.8 | 7.9 | 370 | 190 | 8 | 28 | 77 | 59 |
| 1280x720 | 3 | curved4 | 29.4 | 0.0 | 34.0 | 35.0 | 15.8 | 21.2 | 5.9 | 6.1 | 396 | 190 | 9 | 16 | 64 | 51 |
| 1280x720 | 3 | room | 29.3 | 0.0 | 34.1 | 35.0 | 24.9 | 29.6 | 13.6 | 13.7 | 394 | 190 | 11 | 18 | 54 | 45 |

### Notes
- `960x540` surface scaling (`small`) in Lean Mode saved ~4 ms/frame work (`20.9 ms` vs `24.9 ms`, `10.9 ms` vs `13.6 ms` GPU) on the `1280x720` `room` stage while keeping 0.0% late frames.
- **Still pending with the owner at the tablet:** interactive `.\entheoloom tablet` session — dragging corners by finger on the 10.8" touchscreen, phone pairing over hotspot, and (if approved) tablet camera scan.
