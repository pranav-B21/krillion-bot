# krillion-bot

Experiments in getting a language model to give **One in a Krillion** answers in
Krillion, the daily game where rarer valid answers score more
(Plankton 10 · Schooler 30 · Rare 60 · Deep Cut 85 · One in a Krillion 100).

## Status (2026-12-01)

No model here names Krillion-tier answers yet: 2 genuine hits in 8,192 sampled guesses across all runs.
Each prompt has only 1-2 Krillion answers among ~13,000 accepted, so the practical target for now is a
valid Deep Cut (85) on the first guess.

LoRA fine-tuning Qwen2.5-1.5B-Instruct on past answer sheets made its valid answers rarer, but most of its
guesses became invented, so the game score did not improve over simply prompting the base model to be obscure.

| run (128 held-out prompts) | valid guesses | pts per valid guess | game pts (first valid of 5) |
|---|---|---|---|
| base, plain prompt | 51% | 24 | 22.3 |
| base, "be obscure" prompt | 46% | 33 | 27.1 |
| LoRA on all sheet answers | 18% | 56 | 27.8 |
| LoRA on Deep Cut + Krillion answers | 13% | 69 | 22.5 |

Game-score differences are within the 95% bootstrap intervals. Details: [`LOGBOOK.md`](LOGBOOK.md).
Plan: [`NEXT_STEPS.md`](NEXT_STEPS.md) (rejection-sampling fine-tune).

## How it works

1. `scripts/download.py` fetches the community answer dataset
   ([Microhx/krillion-answers](https://github.com/Microhx/krillion-answers); see its DATA-NOTICE.md).
2. `scripts/prepare.py` splits prompts by date (test = Nov 11-30, 2026) and writes LoRA training sets.
3. `mlx_lm.lora -c configs/lora.yaml ...` trains an adapter (Apple Silicon, MLX).
4. `scripts/evaluate.py` samples guesses for test prompts and scores them against the real sheets with
   `SheetMatcher`, which emulates the game's autocorrect.
5. `scripts/compare.py` prints all runs side by side; `scripts/audit_sample.py` dumps misses for hand-labeling.

## Reproduce

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate && uv pip install -e . pytest
python scripts/download.py && python scripts/prepare.py
python scripts/evaluate.py --name base_plain
mlx_lm.lora -c configs/lora.yaml --data data/sft/sft_high --adapter-path adapters/sft_high
python scripts/evaluate.py --name sft_high --adapter adapters/sft_high
python scripts/compare.py
```
