# Agent logbook

One entry per working session, newest last. Format: date, agent, goal, what was done, results, conclusions, next.

---

## 001 · 2026-11-30 · Cursor agent · First fine-tuning experiment

*Written up after the fact (entry 002) from commit `d464b01`, the logs in `adapters/` and `results/`, and `NEXT_STEPS.md`.*

**Goal:** see whether LoRA fine-tuning a small model on Krillion answer sheets makes it name rarer valid answers.

**Done**
- Data: community dataset (github.com/Microhx/krillion-answers, generated 2026-11-30): 993 prompts,
  2.75M answers, 142 daily games. Krillion's own `/api/reveal?date=` returned 404.
- Splits by date: train 755 prompts (Jul 16-Oct 31), val 61 (Nov 1-10), test 128 (Nov 11-30).
  21 held-out prompts dropped because ≥50% of their sheet repeats a training sheet.
- `SheetMatcher` emulating the game's autocorrect (normalization, plurals, short forms, 1-2 edits); 6 tests.
- Two SFT sets, 48 answers per train prompt: `sft_all` (sampled from the whole sheet) and
  `sft_high` (Deep Cut and Krillion tiers only).
- LoRA on Qwen2.5-1.5B-Instruct via MLX (`configs/lora.yaml`), 1000 iters each, ~40 min per run.
  Val loss dropped from 8.3 to ~3.0 by step 200 and stayed there (sft_high crept up to 3.10 at 1000).
- Eval: 128 test prompts × (16 samples at temp 1.0 + 1 greedy). Game score = points of the first valid
  answer among the first 5 unique samples.
- Hand audit of 30 misses for `base_plain` and `sft_high`.

**Results** (test, 95% bootstrap CI)

| run | valid rate | pts / valid guess | Deep Cut+ share of valid | game pts (5 guesses) | greedy pts |
|---|---|---|---|---|---|
| base_plain | 51% [46, 57] | 24 | 4% | 22.3 [18.6, 26.1] | 12.8 |
| base_obscure (prompted) | 46% [41, 51] | 33 | 8% | 27.1 [22.5, 31.8] | 14.6 |
| sft_all | 18% [15, 21] | 56 | 34% | 27.8 [22.2, 33.7] | 18.5 |
| sft_high | 13% [11, 16] | 69 | 54% | 22.5 [17, 28.6] | 21.5 |

Audit of misses: base_plain I 7 / W 11 / F 9 / A 3; sft_high I 21 / W 7 / A 2. Scaled by miss rate,
about 11% of base guesses are invented vs ~61% for sft_high.

**Conclusions (Cursor's):** fine-tuning on the sheets teaches the 1.5B model the *style* of rare answers
but not the knowledge, so it invents. No game-score gain over the prompted baseline.

**Next (Cursor's):** rejection-sampling fine-tune: train only on rare answers the base model already
produces and that match the sheet. Details in `NEXT_STEPS.md`.

---

## 002 · 2026-12-01 · Claude Code · Review of experiment 001, docs

**Goal:** assess how the model performs against the actual target (One in a Krillion answers) and set up
docs (`CLAUDE.md`, `README.md`, this logbook).

**Done**
- Read all code, configs, logs, summaries and audits; re-ran `scripts/compare.py` and `pytest` (6 pass).
- Measured Krillion-tier hits directly from `results/*.jsonl` and tier composition of the test sheets.

**Findings**
- **Krillion-tier hit rate is effectively zero for every model.** Across 4 runs × 2,048 samples:
  3 Krillion matches total, and one of those is a matcher false positive. No greedy answer from any run
  scored 100.
  - base_plain: "Bubu Chicken" matched "Hulu chicken" (2 edits allowed at 12 chars). False positive.
  - base_obscure: "Miley Cyrus" for MCU actors. Real.
  - sft_high: "Mausoleum of Halicarnassus" for Seven Wonders. Real.
- **Why:** each test prompt has 1-2 Krillion answers out of ~13,350 accepted (0.01%); 96.5% are Deep Cut.
  So 85 points is the practical ceiling for "any obscure valid answer", and 100 requires naming the
  specific answer only one player gave that day. The sheets record past Krillions, which by definition
  other players avoided, so training on them can't teach what will be unique next time.
- The fine-tunes do shift toward Deep Cut (prompts where the first valid guess scored ≥85:
  base_plain 6, base_obscure 14, sft_all 22, sft_high 21 of 128), but they pay for it with a 13-18%
  valid rate, so the game score stays flat.
- Training ran 5× longer than needed: val loss plateaued by step 200 of 1000.
- `sft_high` eval took 739 s vs 63-84 s for the others with the same settings. Not explained; likely
  machine load. Worth watching on the next run.
- `SheetMatcher` allows 2 edits at ≥12 chars, which can accept a different two-word answer
  ("Bubu" → "Hulu"). Likely rare, but it inflates high-tier hits exactly where we look hardest.

**Conclusions**
- No model in this repo one-shots a Krillion. Best realistic target for now: maximize the chance the
  first guess is a *valid* Deep Cut (85 pts). Track that as a metric alongside Krillion hits.
- Cursor's rejection-sampling plan is the right next step: it keeps validity while pushing rarity.

**Next**
1. Add metrics to `evaluate.py`: first-guess Deep-Cut-or-better rate and Krillion hit rate (greedy and any-of-16).
2. Tighten fuzzy matching for multi-word answers (e.g. require the edits to fall in one token) and add a test for "Bubu Chicken".
3. Run the rejection-sampling fine-tune (`NEXT_STEPS.md`) with ~300 iters.
4. Try a larger model (Qwen 7B), since invention looks like a knowledge limit of the 1.5B model.

---

## 003 · 2026-12-01 · Codex · Offline list GRPO implementation

**Goal:** implement phases 0–3 of `RL_PLAN.md` using local answer sheets and MLX.

**Done**

- Added rejection-sampled RFT data generation, strict list reward, list parsing, eval metrics,
  log-probability ranking, a sheet-assisted baseline, and an MLX GRPO LoRA trainer.
- Kept the historical fuzzy matcher for the legacy game metrics. List evaluation and training share
  normalized exact matching, invalid and duplicate penalties, and the optional Krillion bonus.
- Added test coverage for parsing, reward, ranking, and group advantages.

**Results**

- 15 unit tests passed. An Apple GPU smoke run retained 6 train and 19 validation examples,
  completed 2 RFT steps, and made 4 optimizer updates across 6 GRPO groups.
- The saved GRPO adapter reloaded. On 4 validation prompts, `rl_plan_smoke_grpo_val` had mean
  list max 8.75 and strict list validity 37.5%. `rl_plan_smoke_logp_val` scored 30.0 and 16.25%,
  respectively. Both had zero Krillion hits and used different sampling modes and sample counts.

**Conclusions and next steps**

- The smoke run verified data generation, training, checkpoint reload, and scoring. The GRPO
  completion often contained only one guess. Run full RFT and compare the list policies on
  validation before deciding whether to advance to thinking or tools.
