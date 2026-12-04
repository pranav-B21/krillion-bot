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

---

## 004 · 2026-12-01 to 2026-12-03 · Codex · Full RFT, GRPO, and list-format warm start

**Goal:** measure the RFT and GRPO policies on held-out prompts and address the observed single-answer behavior.

**Training**

- RFT retained 1,598 train and 191 validation examples after 64 draws per prompt. Training retained
  225 Deep Cuts and 8 Krillions. The train and validation rows passed split and exact-match checks.
- The original RFT run failed with a Metal out-of-memory error while native-list evaluation ran
  concurrently. The retry ran alone with batch 8 and four-way accumulation for 300 microbatches
  (75 updates). Validation loss was 0.828 at microbatch 200 and 0.833 at 300. Selected the
  200-microbatch checkpoint, `adapters/sft_rft_valbest`, before downstream evaluation.
- GRPO ran 300 groups of eight on train sheets capped at 500 answers, using the default reward
  and zero Krillion bonus. It completed 258 updates. The other 42 groups had tied rewards.
- The list-format ablation started from the same RFT checkpoint and reused its accepted answers.
  It trained on 364 multi-answer lists with 33 validation lists for 50 optimizer updates.
  It kept up to five distinct answers per prompt, ordered by sheet score.
- Added `--generation-batch-size` and ran the native-list evaluations with a cap of 64 to reduce
  Metal memory use. The final comparisons ran sequentially.

**Validation (61 prompts)**

- `rft_plain_val` reached 56.9% legacy validity and 21.9 first-valid game points. Plain base scored
  52.5% and 19.0. Obscure base scored 44.9% and 29.4.
- Native-list GRPO increased mean list max by 5.19 points vs native-list RFT (paired 95% bootstrap
  interval [3.08, 7.44]), but produced one guess in all 976 completions. Its Deep Cut-or-better
  rate fell from the native base's 2.25% to 1.13%. All three had zero Krillion hits.
- `rft_list_format_val` yielded multiple answers in 974 of 976 completions. With an 80-token
  output cap per submission, list-format RFT scored 55.5 list sum and 32.2 list max. Five obscure
  single-answer calls capped at 16 tokens each scored 40.7 and 29.6, respectively. Paired
  differences were +14.77 [4.28, 25.12] for sum and +2.59 [-3.78, 8.87] for max. The token cap
  holds generation allowance constant. The methods have different prompt-prefill costs.
- On identical obscure samples, ranking by low mean token log probability reduced list sum by
  12.46 points [-24.34, -0.25] and valid answers per list by 0.56 [-0.80, -0.31] vs sample order.
  The sheet-assisted run is a diagnostic that uses revealed answers.
- Sheets with at most 500 answers account for 568/755 train prompts, 11/61 validation prompts,
  and 13/128 test prompts. Size-matched estimates have wide uncertainty.

**Held-out test (128 prompts, configurations fixed using validation)**

| Run | Mean strict list max | Mean strict list sum | Valid unique guesses per list | Deep Cut or better |
| --- | ---: | ---: | ---: | ---: |
| Base, native list | 13.23 | 14.83 | 0.50 | 2.15% |
| RFT, native list | 12.98 | 13.30 | 0.39 | 2.10% |
| GRPO from single-answer RFT | 14.99 | 14.99 | 0.60 | 1.51% |
| Base, obscure, five 16-token calls | 27.34 | 43.67 | 1.44 | 4.69% |
| List-format RFT, one 80-token call | 32.93 | 56.72 | 1.80 | 6.98% |

- Plain RFT achieved 57.5% legacy validity and 26.48 first-valid game points. Against plain
  base, the score difference was +5.82 [1.33, 10.43]. Against obscure base, it was +1.91
  [-3.01, 6.72]. This keeps the validity gain but leaves the obscure game-score comparison open.
- GRPO improved list max vs its native-list RFT start by +2.01 [0.52, 3.61]. It produced exactly
  one guess in 2,047 of 2,048 completions.
- List-format RFT produced multiple answers in 2,039 of 2,048 completions, including one strict
  Krillion hit. Its paired differences vs the 80-token obscure baseline were +5.59 [1.36, 9.79]
  for list max, +13.05 [5.01, 21.02] for list sum, and +0.36 [0.18, 0.53] valid guesses per list.
  Its Deep Cut-or-better difference was +2.29 percentage points [-1.96, 5.91].
- Intervals are paired prompt-level 95% bootstrap intervals. A single 100-point hit gives little
  evidence about the change in Krillion hit rate.

**Conclusions and next steps**

- Use list-format RFT as the warm start for the next GRPO validation experiment. Evaluate it
  against the warm start with the same prompt and token budget. Track multi-answer rate, valid
  guesses per list, and Deep Cut-or-better rate together so a shift toward one common answer is
  visible. Consider reward changes only against validation. Defer thinking and tools until the
  list-trained policy shows a repeatable rarity gain.

---

## 004 · 2026-12-04 · Claude Code · Review of the RL runs; first 7B baseline

**Goal:** review Codex's RL pipeline and its full runs (not logged in 003), then test whether a larger model knows more rare answers.

**Done**
- Read the RFT, list-SFT (`scripts/prepare_list_rft.py`, uncommitted), reward and GRPO code, and every val/test summary.
- Downloaded `mlx-community/Qwen2.5-7B-Instruct-4bit` and ran base evals on val:
  `q7b4_native_list_val`, `q7b4_plain_list_val`, `q7b4_obscure_list_val` (same settings as the 1.5B `base_*_list_val` runs).

**Results: earlier runs (val, 61 prompts)**
- `grpo_native_list_val` (init `sft_rft_valbest`, 300 steps): collapsed to exactly one guess per completion, 0% `<answer>` tags,
  diversity 0.49. List valid 59% (init 33%) by naming common answers (Kim Kardashian, Christmas, shovel); Deep Cut+ 1.1% vs base 2.3%.
  Training reward peaked ~step 150 (0.17) and fell back to 0.06. Causes: init adapter never writes lists; the 0.2 invalid penalty
  makes extra guesses roughly break-even; one prompt per update; no KL. Clipping never triggers (one update per rollout).
- `rft_list_format_val` (`sft_rft_list`) is the best native-list run: list max 32.2 [28.5, 35.8] vs base 13.4; game pts 36.2 vs 29.8 (CIs overlap).
- `rft_plain_test`: valid 57.5% vs base plain 51%; game pts 26.5 vs obscure 24.6 (the same obscure config scored 27.1 in run 001, so ~2.5 pts of run-to-run noise).
- Krillion hits: 0 in every run.

**Results: 7B 4-bit vs 1.5B (val)**

| | 1.5B plain | 7B plain | 1.5B obscure | 7B obscure |
|---|---|---|---|---|
| valid rate | 52% | 72% | 45% | 33% |
| pts / valid guess | 24 | 22 | 37 | 49 |
| Deep Cut share of valid | 1% | 3% | 8% | 20% |
| game pts (5 guesses) | 19.0 | 20.7 | 29.4 | 32.2 [24.8, 40.1] |
| pooled list max | 26.9 | 24.8 | 36.7 | 30.0 |

- 7B knows more (plain valid +20 pts) and, asked to be obscure, gives much rarer valid answers, but invents and drifts more.
  Eyeballed 25 obscure misses: ~5 switch into Chinese mid-answer, several are invented (Vallbudhinyans, Temtemisu), some are
  real but wrong (Manta ray as non-fish) or wrapped in parentheticals/sentences. Not hand-labeled.
- **Bug:** `q7b4_native_list_val` is not interpretable. 7B writes each guess in its own `<answer>…</answer>` block, and
  `parse_final_list` keeps only the last block, so 96% of lists parse to one guess. Native-list eval took 347 s (vs 57 s at 1.5B).

**Conclusions**
- The GRPO result is a failed first run with visible causes, not evidence against RL.
- Model size helps rarity at a validity cost; the 7B obscure-prompt game score is the highest base result so far but within noise.

**Next**
1. Fix `parse_final_list` to collect all `<answer>` blocks; rerun 7B native list.
2. Hand-audit 7B obscure misses; try a terse few-shot prompt or lower temperature to cut language drift.
3. RFT / list SFT on 7B, then GRPO from the list SFT with lower invalid penalty, multi-prompt batches and KL.

---

## 005 · 2026-12-04 · Cursor agent · RL pipeline audit, web research, and `RL_PLAN_Optimized.md`

**Goal:** audit the existing RL pipeline, research multi-turn retrieval RL and GRPO fixes, and draft an optimized end-to-end plan on a new branch.

**Done**
- Audited `krillion/rl.py`, `krillion/reward.py`, `krillion/match.py`, `scripts/grpo_train.py`, `scripts/prepare_rft.py`, `scripts/prepare_list_rft.py`, `adapters/grpo_list/training.jsonl`, and dataset sheet statistics across splits.
- Conducted web research on Krillion scoring mechanics, GRPO failure modes (Dr. GRPO, DAPO, phantom advantages, mode collapse / PCMD, uniqueness-aware RL), search/retrieval RL (Search-R1, R1-Searcher, ZeroSearch), and agentic RL harnesses (`verifiers` + `renderers`, Tinker, VerlTool, SkyRL-Agent, OpenPipe ART).
- Created branch `rl-plan-optimized` and wrote [`RL_PLAN_Optimized.md`](RL_PLAN_Optimized.md).

**Key findings**
- **Premise correction:** Krillion tiers are editorially/publisher-assigned, not live player percentages; `One in a Krillion` (100 pts) is a designated satisfying/quirky gem rather than a random 1-player needle, making it learnable via retrieval + editorial-taste reranking.
- **Six bugs in current GRPO:** phantom advantages from `/ std` on all-fail penalty groups; per-sequence `1/|y|` length bias; dead clipping (`ratio ≈ 1`) with batch=1 prompt, no KL, and no grad clip; negative-EV reward math for extra obscure guesses; single-answer warm start + `strict=True` false negatives; and `--sheet-cap 500` discarding large train sheets despite `val` median 2,443 and `test` median 3,870.

**Next**
- Execute `RL_PLAN_Optimized.md` starting with Phase 0–1 (matcher/eval cleanup + fixed Dr. GRPO on `sft_rft_list`) and Phase 2 (local Wikipedia + pageviews/`wordfreq` tool harness ceiling test on `val`).

---

## 006 · 2026-12-04 · Cursor agent · Implemented Phase 0, Phase 1 (Dr. GRPO), and Phase 2 (WikiToolBox + KrillionToolEnv)

**Goal:** implement the matcher/eval fixes (Phase 0), upgraded Dr. GRPO trainer + convex rarity reward (Phase 1), and local Wikipedia + familiarity agent environment (Phase 2) on `rl-plan-optimized`.

**Done**
- **Phase 0 (`krillion/match.py`, `krillion/reward.py`, `scripts/evaluate.py`, `scripts/compare.py`):**
  - Tightened 2-edit multi-word fuzzy matching (`_valid_fuzzy_hit`) so short-word substitutions like `"Bubu Chicken" → "Hulu chicken"` are rejected.
  - Added `mode="semi_strict"` (exact + plural + short forms, no Levenshtein).
  - Added `pairwise_correct_mode_diversity` (`PCMD`), `multi_answer_rate`, `first_guess_deepcut_or_better`, `first_guess_krillion`, and `any_sample_krillion` to `scripts/evaluate.py` and `scripts/compare.py`.
- **Phase 1 (`krillion/rl.py`, `krillion/reward.py`, `scripts/grpo_train.py`):**
  - Added Dr. GRPO (`normalize_std=False`, fixed token denominator `max_tokens`), outcome-based group filtering (`should_update_group`), uniqueness-aware positive advantage reweighting (`1 / f^α`), multi-prompt gradient accumulation (`--prompts-per-step`), global grad norm clipping, and LoRA-weight-swap reference KL (`--kl-coef`, Schulman k3 estimator).
  - Added convex rarity list reward (`reward_mode="convex"`, all `K` slots scored so missing slots pay `invalid_penalty`) and removed default `--sheet-cap` (`0 = no cap`).
- **Phase 2 (`krillion/tools.py`, `krillion/agent_env.py`, `scripts/eval_agent.py`):**
  - Built disk-cached `WikiToolBox` (`wiki_search`, `wiki_list`, `wiki_read`, `check_familiarity` backed by SQLite + Wikipedia API + `wordfreq`).
  - Built trainer-agnostic `KrillionToolEnv` with multi-turn `<tool_call>` parsing, grounded-vs-ungrounded miss tracking, and step cost; plus `scripts/eval_agent.py` (supports both MLX and OpenAI-compatible endpoints).
- **Tests:** 26 unit tests pass (`pytest -q`) + live Wikipedia smoke test verified `Coruro` (85) and `Olinguito` (100) / `Night of the Radishes` (100) fall in the 500–4,000 monthly pageviews "gem sweet spot" while Latin genera (<300 views, Zipf 0) miss common-name sheets.
- **Note:** Did not launch an MLX GPU training job yet because `mlx_lm.lora` is currently running `adapters/q7b4_rft_list` (iter 200/400 as of 12:26; note val loss peaked best at iter 100 `1.046` vs iter 200 `1.281`).

**Next**
1. Once `q7b4_rft_list` finishes (freeing Metal GPU), run Phase 1 Dr. GRPO from `adapters/sft_rft_list` (or `adapters/q7b4_rft_list` iter 100) and evaluate on `val` against `rft_list_format_val`.
2. Run Phase 2 ceiling eval on `val` (`scripts/eval_agent.py`) with a strong model / local Qwen3-4B or Qwen2.5-7B-4bit to measure retrieval headroom before Stage 3 trajectory SFT.
