# Lean Mode on a small tablet: get it, test it, improve it

Made for a Dell Venue 11 Pro 7130 with a projector on its Mini-HDMI port. The mapping, the touch page and the speed test have **not run on the
tablet yet**: this page is how to find out. How the mapping works is in [LEAN_MAPPING.md](LEAN_MAPPING.md).

## Only use it: the zip

Unpack `EntheoLoom-Tablet-*.zip` and open `START HERE.html`. Nothing is installed, and an EntheoLoom that is already there is not touched. It
holds three files to double-tap: **1 Start EntheoLoom**, **2 Start with a phone**, **3 Speed test**.

A newer zip goes into a new folder. To keep your loops and mapping, copy the folder `my files` over from the old one.

## Test and improve it: the source

You need [Python 3.11, 64 bit](https://www.python.org/downloads/) (tick "Add python.exe to PATH") and [git](https://git-scm.com/download/win).

```powershell
git clone https://github.com/SolshineCode/EntheoLoom
cd EntheoLoom
.\lean_tablet_check.cmd
```

`lean_tablet_check.cmd` does everything in one go and can be started again at any time:

1. makes the Python environment and fetches the packages
2. runs the Lean Mode tests (about 200) and writes `lean_results\tests.txt`
3. runs the speed test, about ten minutes, and puts a text file on the desktop

| Option | |
|---|---|
| `--update` | fetch the newest version first |
| `--no-tests` | the speed test alone |
| `--no-speed` | the tests alone |

Then start it with `.\entheoloom tablet`, or `.\entheoloom tablet --phone` to control it from a phone.

## What nobody knows yet

Tested on 2026-12-25 (`6ea1dd8`, AC power, `1280x720` Mini-HDMI projector on *Extend*; full table in [docs/research/venue11_speed_test_2026_12_25.md](research/venue11_speed_test_2026_12_25.md)):

1. **Holds 30 fps with 1, 4, 12 mapped surfaces, curved surfaces, and simple room look:** **Yes.** `entheoloom speed-test --no-questions` held `29.2–29.4 fps` (`0.0%` late across 33/34 stages; `0.4%` on `854x480` 3-loop cutout) up to **3 loops + 4 flat surfaces + simple room look** at both `854x480` (`16.8 ms` work, 34% spare) and `1280x720` (`20.9 ms` work with `960x540` surfaces, 23% spare). `1920x1080` was not measured (projector is `1280x720`).
2. **Picture reaches the projector over Mini-HDMI on *Extend*:** **Yes.** (`DISPLAY1` `1280x720` + `DISPLAY2` `1280x720` Mini-HDMI).
3. Can the corners be dragged well with a finger on the 10.8 inch screen? Is anything too small? *(Still needs hands-on check with `entheoloom tablet`.)*
4. Does a phone connect by the code, over the phone's own hotspot? *(Still needs hands-on check.)*
5. Does Windows find the tablet's camera, and is the scan (experimental) any good in a dark room? *(Not run yet; awaiting owner approval.)*
6. Playing along with an Orba 2 or the microphone: [PLAY_ALONG.md](PLAY_ALONG.md) has its own list.

## For whoever improves it, a person or an AI agent

- Read [CONTRIBUTING.md](../CONTRIBUTING.md) and [LEAN_CORE.md](LEAN_CORE.md) first. Work on a branch and open a pull request; nothing goes straight to `main`.
- Measure before and after with `.\entheoloom speed-test` and put both results into the pull request. A change that makes the picture late does not go in.
- The places to look: `stage/lean/budgets.py` (the limits), `stage/lean/mapping_out.py` (what is turned down, and in which order), `stage/lean/gate.py` (what
  runs live), `stage/panel/touchmap.js` (the touch page).
- One group of tests at a time is quicker: `.\.venv\Scripts\python -m pytest tests/stage/test_stage_lean_mapping_out.py`.
- The flash limiter stays the performer's own switch, a blackout stays black, and the camera opens only after a person allowed it.
- Results hold no names or places, and must not: read a file before you attach it.
