# Next steps

## Where things stand (Nov 30, 2026)

LoRA fine-tuning Qwen2.5-1.5B-Instruct on Krillion answer sheets teaches it to invent answers.
Held-out test: 128 prompts from Nov 11-30, 16 samples + 1 greedy answer per prompt.

| | base | base, "be obscure" | SFT all answers | SFT Deep Cut + 100 only |
|---|---|---|---|---|
| guesses on the sheet | 51% | 46% | 18% | 13% |
| points per valid guess | 24 | 33 | 56 | 69 |
| game points per prompt (first valid of 5) | 22 | 27 | 28 | 22.5 |

Hand audit of 30 misses each: ~11% of base guesses are invented vs ~61% for the high-tier fine-tune.
None of the game-score differences are statistically clear at 128 prompts.

## Next: rejection-sampling fine-tune (~50 min)

Train only on rare answers the model already knows, instead of long-tail answers it doesn't.

1. For each train prompt, sample ~64 answers from the base model (temp 1.0, plain style).
2. Keep samples that match the prompt's sheet (`SheetMatcher`); drop misses.
3. Weight toward high tiers (e.g. keep all Deep Cut/Rare, downsample Plankton/Schooler).
4. LoRA with `configs/lora.yaml`, ~300 iters (val loss plateaued by step 200 last time).
5. Evaluate with `scripts/evaluate.py --name sft_rft --adapter adapters/sft_rft`, compare with `scripts/compare.py`.
6. Audit misses with `scripts/audit_sample.py sft_rft` and hand-label.

Success: game points above the "be obscure" baseline (27) without the valid rate falling below base (~51%).

## After RFT: list-reward GRPO

Full design: [`RL_PLAN.md`](RL_PLAN.md). Offline sheet points as reward, held-out recent prompts, list submission, invalidity penalty, optional Krillion-in-list bonus, then thinking/tools once single-turn GRPO works. Do not init GRPO from raw `sft_high`.

## Later

- Steering vector toward rare answers (mean activation difference, rare vs common answers to the same prompts), scored with the same harness.
- Repeat with Qwen 3B-7B to see whether more knowledge reduces invention.
- Fairer baseline: few-shot prompting so the base model answers tersely (30% of its misses were real answers wrapped in sentences).
- Hot/cold typing assistant using base-model log P(answer | prompt) (Spearman 0.82 with tier in an early probe).

## Reproduce

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate && uv pip install -e . pytest
python scripts/download.py && python scripts/prepare.py
python scripts/evaluate.py --name base_plain
mlx_lm.lora -c configs/lora.yaml --data data/sft/sft_high --adapter-path adapters/sft_high
python scripts/evaluate.py --name sft_high --adapter adapters/sft_high
```

Note: Krillion's free `/api/reveal?date=` endpoint returned 404 as of Nov 30; the dataset comes from
github.com/Microhx/krillion-answers (see its DATA-NOTICE.md).
