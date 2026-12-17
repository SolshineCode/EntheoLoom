# Local model: the measurements behind the numbers in the docs

Every number about the local model in `README.md`, `docs/WALKTHROUGH.md`, `docs/AGENTS.md`, `docs/TROUBLESHOOTING.md`
and `stage/DESIGN.md` comes from a file in this folder. The scripts that made them are in `tools/eval/`.

All of it was run on 2026-12-14 on one laptop (16 processor threads, the model on 4 of them, no graphics card for the
model), Ollama 0.40.21, models pulled from Hugging Face as `hf.co/LiquidAI/<name>-GGUF:Q4_K_M`. One run each. These are
small tests on made-up shows, written by the same people who wrote the code under test. They say whether a model does
what it is asked. They do not measure taste.

## What each file is

| file | made with | what it shows |
|---|---|---|
| `bench1.log` | `djbench.py haiku <LFM2.5>@short <qwen>@short` | writing commands, 10 requests: Claude Haiku with the full manual 9 of 10; LFM2.5 2.6B with a short placeholder manual 3 of 10; Qwen 3.5 0.8B 0 of 10 |
| `bench2.log` | `djmenu.py <model> ...` | picking from a list of 23 moves, 10 requests in 3 orders: LFM2.5 2.6B 22 of 30 (median 5.6 s), Qwen 3.5 0.8B 15 of 30 |
| `bench3.log` | `djmenu.py`, `djbench.py`, `vlbench.py` | LFM3 1.7B picks 27 of 30 (median 8.0 s) and writes commands 1 of 10 (short manual), 0 of 10 (full manual); LFM3-VL 2B picks 30 of 30 (median 6.7 s); LFM3-VL 2B judging 17 stills: brightness 9 of 17, clear subject 12 of 14 |
| `bench4.log` | `djwide.py` | LFM3-VL 2B, 31 requests from a list of 31 moves in 2 orders: 56 of 62, median 5.2 s, slowest 7.9 s, by kind of control; restraint 0 of 2 |
| `bench5.log` | `djctx.py <model> ...` | writing commands from a hand-written text with the show's real commands: LFM3-VL 2B and LFM3 1.7B 9 of 11 each; "change nothing" from a list with a one-line hint 3 of 4 and 4 of 4 |
| `ctxbench_local.log` | `ctxbench.py a local <models>` | the generated context (`stage/assistant_context.py`), set A, with the first wording of its header (below): LFM3-VL 2B 11 of 18, LFM3 1.7B 8 of 18 |
| `ctxbench_local_v2.log` | `ctxbench.py b local ...`, `ctxbench.py a local ...` | the same with the header as committed: set B 12 of 16 and 12 of 16, set A 12 of 18 and 12 of 18 |
| `ctxbench_haiku.log` | `ctxbench.py b haiku`, `ctxbench.py a haiku` | Claude Haiku: compact context 16 of 16 and 18 of 18; full manual 10 of 16 and 10 of 18 |
| `ctxbench_haiku_set_c.log` | `ctxbench.py c haiku` | set C (8 requests the compact context does not list): compact 1 of 8, full manual 6 of 8 |
| `ctxbench_haiku_hybrid.log` | `ctxbench.py <a, b, c> haiku hybrid` | full manual plus the show's own lines: 16 of 18, 15 of 16, 6 of 8 |
| `wording_first_run.log` | `wording.py "<fits best>" "<closest energy>"` | the co-pilot's question, 16 cases: 7 of 16 and 11 of 16 closest-energy picks, medians 2.4 s and 2.2 s among four ideas |
| `wording.log` | the same, run again later that day | 7 of 16 and 11 of 16 again (slower: a test suite was running beside it) |
| `ctxbench_local_next.log` | `ctxbench.py a local next <LFM3-VL>`, `ctxbench.py b local next <LFM3-VL>` | LFM3-VL 2B with the context aimed at NEXT, which is all the Assistant gives a local model since the second review: 9 of 18 and 9 of 16 by the same scorer |

## Things to know before you quote these

- `ctxbench_haiku_set_c.log`, `ctxbench_haiku_hybrid.log` and `wording_first_run.log` were printed in the working
  session and not written to a file at the time. They were copied afterwards from the session's record of that output,
  unchanged. The other logs were written by the runs themselves.
- The first wording of the context's header, used for `ctxbench_local.log`, was never committed. It read:
  `Answer with ONE JSON object and nothing else: {...}` / `If the request asks for no change, or says the show is
  good, commands is [].` / `Use only the commands listed below, copied exactly, changing only the numbers and the
  words in the lists.` Set A was used to change it, so only set B is untouched by that change.
- Every `ctxbench` run except `ctxbench_local_next.log` was made with the context aimed at LIVE, where it offers
  launch, stop and tempo. The Assistant no longer gives a local model that context. In `ctxbench_local_next.log` two
  requests in each set (a tempo change and a stop) cannot be done in NEXT at all and count as wrong, and in set B two
  answers cue the very clip that was asked for, which the scorer also counts as wrong because it expects a launch.
  Counting those two as right, set B is 11 of 16.
- The scorer is strict in other ways too: for the full manual it counted an effect put on the clip in place of the
  layer, and a column counted from 1 as the manual teaches, as wrong.
- Times depend on what else the computer was doing, and other tests were often running beside these (for certain
  beside `ctxbench_local_next.log` and `wording.log`, which is why the same 16 picks took 3.6 s there and 2.2 s the
  first time). Read every time as rough.
- `djbench.py` asks at temperature 0.2; everything else at 0.
- The Claude Haiku runs go through Claude Code (`claude -p --model haiku`) in an empty folder, so they need a login
  and use its allowance. The model behind the name "haiku" is whatever Claude Code served that day.
- The 17 stills `vlbench.py` looked at are not in the repository. The labels are in the script (by file name).
- The scripts are as they were run, except that they find the repository from their own place (they were run from a
  scratch folder beside two checkouts), `ctxbench.py` got the `next` argument for the last row, and `vlbench.py`
  takes the folder of stills as an argument.

## Planning a theme show (`themebench.py`, 2026-12-15)

`tools/eval/themebench.py` asks for a storyboard on three themes over one made-up library (30 clips and 15 3D models
that exist only as names and tags in the script; what is on each theme was decided by hand before the first run).
Three planners: the rules alone, the model picking the theme's words from lists (the way Stage uses it), and the
model writing a whole storyboard as JSON unaided (Stage never does that). Model: LFM3-VL 2B Q4_K_M, processor only,
4 threads.

| log | planner design | Human Evolution | Deep Ocean | Desert caravan at dusk |
|---|---|---|---|---|
| both | rules alone | 9 of 9 on theme, story order right | 6 of 7 | 1 of 1 |
| `themebench_first_design.log` | picks replace the data's words; the first 40 words by alphabet | 5 of 7, order half right | 3 of 6 | 3 of 6 |
| `themebench.log` | picks add to the data's words at half weight; 120 words in pages of 30; a yes/no question for each pick | 9 of 10, order right | 7 of 8 | 3 of 6 |
| both | unaided JSON storyboard | 5 of 8 | 5 of 7 | 5 of 9 |

- The unaided storyboards passed Stage's plan check 3 times of 3 in both runs and used no 3D model in any chapter.
- In `themebench.log` the model picked 6 words for every theme (they are in the log), never answered "none of
  these", and confirmed all 18 when asked yes or no.
- One run for each design. A test suite ran beside part of the second run, so its times are rough.
- `stage/DESIGN.md` "Theme show" has the reading of these numbers.

## Running them again

From the repository folder, with Ollama running and the models pulled (the repository ships no model, and these
scripts do not download one):

```
python tools/eval/djmenu.py hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M
python tools/eval/djwide.py hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M
python tools/eval/ctxbench.py b local hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M
python tools/eval/ctxbench.py b local next hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M
python tools/eval/wording.py "Choose the idea whose energy is closest to the energy of the music."
python tools/eval/themebench.py hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M
python tools/eval/themebench.py --rules-only
```

They open no window, no microphone and no camera, and ask only the Ollama server on this computer (and Claude Code,
for the `haiku` runs).
