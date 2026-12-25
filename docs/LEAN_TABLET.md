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

Please try these on the tablet and write down what you saw. The speed test answers the first; the others need a person.

1. Does it hold 30 pictures a second with 1, 4 and 12 mapped surfaces, and does it still after a minute, when it is warm?
2. Does the picture reach the projector over Mini-HDMI, with Windows set to *Extend* (Windows key + P)?
3. Can the corners be dragged well with a finger on the 10.8 inch screen? Is anything too small?
4. Does a phone connect by the code, over the phone's own hotspot?
5. Does Windows find the tablet's camera, and is the scan (experimental) any good in a dark room?
6. Playing along with an Orba 2 or the microphone: [PLAY_ALONG.md](PLAY_ALONG.md) has its own list.

## For whoever improves it, a person or an AI agent

- Read [CONTRIBUTING.md](../CONTRIBUTING.md) and [LEAN_CORE.md](LEAN_CORE.md) first. Work on a branch and open a pull request; nothing goes straight to `main`.
- Measure before and after with `.\entheoloom speed-test` and put both results into the pull request. A change that makes the picture late does not go in.
- The places to look: `stage/lean/budgets.py` (the limits), `stage/lean/mapping_out.py` (what is turned down, and in which order), `stage/lean/gate.py` (what
  runs live), `stage/panel/touchmap.js` (the touch page).
- One group of tests at a time is quicker: `.\.venv\Scripts\python -m pytest tests/stage/test_stage_lean_mapping_out.py`.
- The flash limiter stays the performer's own switch, a blackout stays black, and the camera opens only after a person allowed it.
- Results hold no names or places, and must not: read a file before you attach it.
