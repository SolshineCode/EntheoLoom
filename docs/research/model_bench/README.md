# Local model benchmark for the pilot (`entheoloom model-bench`)

Which local model should pick the demo pilot's clips, and is there one small enough for Lean Mode on a weak tablet
(Intel i5-4310Y, 2 cores / 4 threads, 4 GB shared memory)? `stage/model_bench.py` asks every model the pilot's own
question over the same 40 seeded scenes (a shuffled list of up to 5 clips and "do nothing", at least one required clip
not yet seen), on the processor only, with 2 threads, temperature 0, and no retry.

- **valid**: the answer names an option on the list.
- **first option (chance)**: how often option 1 is picked, against 1 / options. **first bias** is the ratio; 1.0x is no bias.
- **required (chance)**: how often a required unseen clip is picked, against chance. The pilot's prompt does not say
  which clips are required (the pilot forces those itself), so a rate near chance is what to expect.
- **p50 / p95 s**: seconds per pick with the model loaded (the first load is not timed). **mem GB**: the loaded model's
  size from Ollama's `/api/ps` (weights plus a 2048-token context).
- **constrained**: Ollama `format` with a JSON schema whose one field is an enum of the options' own text.
  **free text**: the pilot's plain prompt, read by `demo_pilot.parse_answer`.

## Run on this laptop, 2026-12-18 (not the tablet)

Intel Core i9-10885H (16 threads, model limited to 2), 32 GB, Ollama 0.40.21, one run, seed 2026, 40 scenes per row.
Raw answers and every pick: `laptop_2026-12-18.json`. Models are `hf.co/LiquidAI/<name>-GGUF:Q4_K_M` unless named
otherwise.

| model | mode | valid | first option (chance) | first bias | required (chance) | p50 s | p95 s | mem GB | error |
|---|---|---|---|---|---|---|---|---|---|
| LFM3-VL-2B | constrained | 100% | 32% (22%) | 1.5x | 52% (53%) | 4.48 | 5.82 | 1.56 |  |
| LFM3-1.7B | constrained | 100% | 28% (22%) | 1.2x | 45% (53%) | 3.23 | 4.65 | 1.17 |  |
| LFM2.5-2.6B | constrained | 100% | 70% (22%) | 3.2x | 60% (53%) | 5.49 | 6.97 | 1.79 |  |
| LFM2.5-1.2B-Instruct | constrained | 100% | 15% (22%) | 0.7x | 60% (53%) | 1.82 | 2.05 | 0.83 |  |
| LFM2-700M | constrained | 100% | 20% (22%) | 0.9x | 62% (53%) | 1.20 | 1.39 | 0.55 |  |
| LFM2.5-350M | constrained | 100% | 40% (22%) | 1.8x | 62% (53%) | 0.63 | 0.74 | 0.29 |  |
| gemma3:270m | constrained | 100% | 55% (22%) | 2.5x | 50% (53%) | 0.71 | 0.90 | 0.32 |  |
| qwen3.5:0.8b | constrained | 100% | 35% (22%) | 1.6x | 57% (53%) | 1.99 | 2.17 | 1.06 |  |
| LFM3-VL-2B | free text | 62% | 16% (20%) | 0.8x | 32% (43%) | 2.06 | 2.82 | 1.56 |  |
| LFM3-1.7B | free text | 30% | 100% (25%) | 4.0x | 67% (71%) | 1.74 | 1.98 | 1.17 |  |
| LFM2.5-2.6B | free text | 0% | - (-) | - | - (-) | 4.28 | 4.80 | 1.79 |  |
| LFM2.5-1.2B-Instruct | free text | 100% | 2% (22%) | 0.1x | 55% (53%) | 1.27 | 1.38 | 0.83 |  |
| LFM2-700M | free text | 100% | 57% (22%) | 2.6x | 50% (53%) | 0.80 | 0.91 | 0.55 |  |
| LFM2.5-350M | free text | 100% | 0% (22%) | 0.0x | 50% (53%) | 0.41 | 0.49 | 0.29 |  |
| gemma3:270m | free text | 100% | 0% (22%) | 0.0x | 68% (53%) | 0.37 | 0.42 | 0.32 |  |
| qwen3.5:0.8b | free text | 100% | 48% (22%) | 2.2x | 60% (53%) | 1.38 | 1.67 | 1.06 |  |

What the free-text failures were: LFM2.5 2.6B starts reasoning out loud ("The user wants me to ...") and runs out of
its 16 tokens; LFM3 1.7B returned empty text 28 times in 40; LFM3-VL 2B said it lacked information 14 times and gave no pick once. The pilot
retries once with a stricter prompt, which this first-try measure leaves out. In constrained mode every model gave a
valid answer every time.

Position rates (share of valid picks at positions 1 to 5) are in the JSON. Two free-text patterns hide behind the first
bias number: gemma3 270M picks option 2 in 88% of its answers, LFM2.5 350M option 3 in 62%.

## Recommendation for Lean Mode (to confirm on the tablet)

The bar was: constrained valid rate at least 95% and a required-clip rate at or above chance.

- **LFM2-700M** (`hf.co/LiquidAI/LFM2-700M-GGUF:Q4_K_M`, 0.47 GB file, 0.55 GB loaded): 100% valid, no first-option
  bias (0.9x), required 62% against 53% chance, 1.2 s a pick here. The recommended Lean candidate, constrained mode only
  (its free-text answers lean on option 1, 2.6x).
- **LFM2.5-1.2B-Instruct** (0.73 GB file, 0.83 GB loaded): the runner-up. 100% valid in both modes, no first-option
  bias, 1.8 s a pick here. The safer choice if constrained output is not available.
- LFM2.5-350M and gemma3 270M are fastest but lean on one list position. LFM2.5 2.6B in constrained mode picks option 1
  70% of the time.

The Lean default is not changed in code: that decision belongs to the Lean workflow. The candidates are listed in
`stage/model_bench.py` (`LEAN_CANDIDATES`), and the pilot's model is already selectable (`entheoloom demo-pilot --model
NAME`, `entheoloom play --local-model NAME`).

## Rerun it on the tablet

This laptop is much faster than the tablet, so the latency column will not carry over. On the tablet, with Stage
closed:

```
ollama pull hf.co/LiquidAI/LFM2-700M-GGUF:Q4_K_M
ollama pull hf.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF:Q4_K_M
entheoloom model-bench --models hf.co/LiquidAI/LFM2-700M-GGUF:Q4_K_M,hf.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF:Q4_K_M,hf.co/LiquidAI/LFM2.5-350M-GGUF:Q4_K_M --scenes 40 --constrained both --threads 2 --out tablet_model_bench.json
```

## Licences of the candidates

| model | licence |
|---|---|
| LFM3-VL 2B, LFM3 1.7B, LFM2.5 2.6B, LFM2.5-1.2B-Instruct, LFM2-700M, LFM2.5-350M | LFM Open License v1.0 (free, also commercially, below 10 million US dollars yearly revenue) |
| gemma3:270m | Gemma Terms of Use |
| qwen3.5:0.8b | Apache 2.0 |
