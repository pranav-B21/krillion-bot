# RL plan: rare answers on fresh prompts

Branch: `finetune-rarity-experiment`
Status: phases 0–3 evaluated on the full chronological holdout. The single-answer RFT warm start led to one-answer GRPO outputs. A list-format warm start restored multi-answer output.
Related: [`NEXT_STEPS.md`](NEXT_STEPS.md) (RFT first), [`LOGBOOK.md`](LOGBOOK.md) (SFT results)

## Goal

Get a small open model to name **One in a Krillion** answers on prompts it has never seen.

Past answer sheets give an automatic reward (points 10-100 if the guess is on the sheet, penalty if not). That is the same shape as RL for math: checkable answers, no human preference model. Training uses older dives. Evaluation uses held-out recent dives, so the model cannot memorize yesterday's sheet. It has to learn a strategy that transfers: skip the obvious picks, go to subtypes and technical names, stay real.

Near-term proxy (same as the rest of the repo): raise game score over the "be obscure" baseline without inventing answers. Krillion-tier hits stay the north-star metric.

## Why not stop at SFT

| run (128 test prompts, 16 samples) | valid | pts / valid | game pts (first valid of 5) | krillion hits |
|---|---|---|---|---|
| base, plain | 51% | 24 | 22.3 | ~1 |
| base, obscure prompt | 46% | 33 | 27.1 | ~1 |
| SFT all sheet answers | 18% | 56 | 27.8 | 0 |
| SFT Deep Cut + Krillion | 13% | 69 | 22.5 | 1 |

SFT on high scorers makes valid answers rarer and teaches the *style* of rarity. Hand audit: ~61% of `sft_high` misses look invented vs ~11% for base. Fine-tuning never shows a wrong answer, so there is no pressure to stay on the sheet. RL can penalize made-up answers explicitly. Comparing SFT, RFT, and GRPO on the same held-out split is the clean experiment.

Even `sft_high` is ~98% Deep Cut and &lt;2% Krillion rows. Pure "reward only 100-pointers" is too sparse to train from scratch (about 1 Krillion answer per sheet among hundreds or thousands of accepted answers).

## What already exists

| Piece | Where | Notes |
|---|---|---|
| Offline sheet labels | `data/raw/`, `krillion/data.py` | Daily mode only; tier ↔ score |
| Chronological splits | `data/splits.json` | train 755 / val 61 / test 128; 21 near-dupes dropped |
| Autocorrect-ish matcher | `krillion/match.py` | Undercounts (no hidden game aliases) |
| Sample-and-score eval | `scripts/evaluate.py` | 16 samples/prompt; groups look like GRPO rollouts, but only for measurement |
| LoRA SFT adapters | `adapters/sft_*` | Warm starts; do **not** init RL from raw `sft_high` (13% valid) |
| Log-P rarity probe | research session / `NEXT_STEPS.md` | Spearman ~0.82 with tier; unused in code. `wordfreq` is in deps, unused |

List submission, reward, and the single-turn GRPO loop now exist. Thinking and tools remain later phases.

## Reward design

Absolute sheet score is already a rarity ranking (10 → 100). Normalizing by sheet max does almost nothing (948/965 sheets already top out at 100). Useful relative signal comes from **within-group GRPO** (8 rollouts on the same prompt; nudge toward above-average ones) and optionally from model log P as a rarity feature.

Proposed list reward (training and eval share this code):

```text
guesses = dedupe(parse_final_list(completion))[:K]   # K = 3..5
scores  = [sheet_match(g).points or 0 for g in guesses]
n_bad   = count of guesses with no sheet match

reward  = sum(scores) / 100
        - λ * n_bad
        - μ * n_duplicates
        + β * (1 if any tier == krillion else 0)
```

Start with small β (or β = 0) until Deep Cut hits are reliable. Raise β once validity holds. Keep matching **strict** during training so the policy cannot game fuzzy aliases (loose match taught the game its own sea donkey / sea monkey slip).

Curriculum:

1. Credit Deep Cut / Rare as intermediate signal.
2. Add a Krillion-in-list bonus.
3. Optionally down-weight giant sheets (`score / log(1 + sheet_size)`) so open-ended Spotify/album dives do not flood the gradient with easy 85s.

Train preferentially on sheets with ≤500 answers early (~568 train prompts, most still have a Krillion). Test stays the full chronological holdout; report a size-matched ablation so sheet-size shift (train median ~120 vs test ~3.9k) is visible.

## Policy format (later phases)

Single answer only (today's prompts) is phase 0. Target format for RL:

```text
<think>
Obvious: ... Avoid those. Subcategories: ...
</think>
<search>optional query</search>
<extract>optional facts from tool result</extract>
<answer>
- candidate 1
- candidate 2
- candidate 3
</answer>
```

The policy learns **when to stop searching and emit `<answer>`** if each tool step costs a small penalty and a better list raises reward.

Tool backend is not in the dump (prompts + sheets only). Options when we get there: Wikipedia/Wikidata with a disk cache, or frozen category doc packs. "Ask a human for clarification" is out of scope; prompts are fixed.

## Experiment ladder

Reuse the same matcher, splits, and (once written) reward helper every step.

| # | Step | Success criteria | Depends on |
|---|---|---|---|
| 0 | **RFT** (rejection sampling), as in `NEXT_STEPS.md` | Game pts &gt; obscure (~27) and valid ≥ ~51% | Existing eval |
| 1 | **List metrics** in eval (`list_max`, `list_sum`, `hit_krillion`, `n_valid_unique`) | Re-baseline base / obscure / SFT / RFT under the same objective | `krillion/reward.py` |
| 2 | **Answer-time loop** (no training): sample N → drop high log-P commons → keep rarest sheet-valids | Beats obscure on list metrics without a trainer | Log-P scoring helper |
| 3 | **List-reward GRPO** on Qwen 0.5B-1.5B + LoRA, init from RFT (not `sft_high`), sheets ≤500 | Improves `list_max` / Deep Cut rate vs RFT; invent rate does not spike | Reward + generate groups |
| 4 | **`<think>`** with longer `max_tokens`, same reward | Better exploration without validity collapse | Phase 3 |
| 5 | **Search / extract** + step penalty | Policy asks when stuck, finalizes when ready; krillion-in-list rate up | Phase 4 + tool env |

Phase 0 is already specified in `NEXT_STEPS.md`. Phases 1-3 are the first RL code surface.

## Minimal code to add

1. `krillion/reward.py`  
   Score a list of guesses against a `SheetMatcher`. Return scalar reward + diagnostics (tiers, invalid count, krillion flag).

2. `krillion/prompts.py`  
   New `list` style (and later `think`). Parser that extracts a final answer list; tolerate optional `<think>` blocks. Today's `clean_output` keeps the first line only and will not work for lists.

3. `scripts/evaluate.py`  
   Factor generation; add `score_list_prompt` using `reward.py`. Report list metrics next to the old "first valid of 5" game score so old runs stay comparable.

4. `scripts/grpo_train.py` (or `krillion/rl.py` + thin CLI)  
   For each train prompt: sample G completions → offline reward → within-group advantages → LoRA update (MLX loop or HF/TRL). Offline sheets only; no judge model.

5. Tests  
   Matcher-backed reward cases (all invalid, mixed list, krillion bonus, dedupe). Parser cases (plain list, fenced list, think+answer).

Do not build tools or multi-turn until list-GRPO beats the obscure baseline on list metrics without a validity collapse.

## Risks

| Risk | Mitigation |
|---|---|
| Krillion sparsity (~1 per sheet) | Shape with Deep Cut; small β; report `hit_krillion` separately |
| Invention (SFT-high failure mode) | Invalidity penalty; init from RFT; audit misses |
| Matcher gaming | Strict match in training; hand-audit samples |
| Sheet-size train/test shift | Cap train sheets; size-matched test ablation |
| Compute (think × G samples × hundreds of prompts) | Short CoT first; sheet subset; MLX LoRA. TRL on Apple GPU is slow; Tinker is an option for bigger runs later |
| One-trick strategies (always emit one technical subtype) | Check held-out answer diversity |

## Non-goals (this plan)

- Live play against today's unpublished sheet (that would leak the reveal).
- Training on test dates.
- Replacing RFT; RFT is the validity-preserving warm start before GRPO.
- Shipping the hot/cold typing assistant (log-P probe supports it; tracked under `NEXT_STEPS.md` "Later").

## Decision log

- **Offline sheet reward** over preference models: labels already exist and match the game.
- **List objective** over single first-valid: closer to "get a Krillion in the bag" and to how we would actually use the bot.
- **RFT before GRPO**: evidence from `sft_high` that rarity-only imitation invents.
- **Tools after single-turn list GRPO**: smallest experiment that can still fail usefully.

## Run phases 0–3

Use the committed chronological splits and the prepared local answer sheets. Run from
the repository root with the MLX environment active.

```bash
python -m scripts.prepare_rft
mlx_lm.lora -c configs/lora.yaml --data data/sft/sft_rft --adapter-path adapters/sft_rft --iters 300
python -m scripts.evaluate --name rft_plain_val --adapter adapters/sft_rft --split val

python -m scripts.evaluate --name base_plain_list_val --style plain --split val
python -m scripts.evaluate --name base_obscure_list_val --style obscure --split val
python -m scripts.evaluate --name base_native_list_val --style list --split val
python -m scripts.evaluate --name sft_all_list_val --style list --adapter adapters/sft_all --split val
python -m scripts.evaluate --name sft_high_list_val --style list --adapter adapters/sft_high --split val
python -m scripts.evaluate --name rft_native_list_val --style list --adapter adapters/sft_rft --split val
python -m scripts.evaluate --name obscure_logp_val --style obscure --list-ranking logp --split val
python -m scripts.evaluate --name obscure_sheet_oracle_val --style obscure --list-ranking sheet-oracle --split val

python -m scripts.grpo_train --rft-adapter adapters/sft_rft --output adapters/grpo_list
python -m scripts.evaluate --name grpo_native_list_val --style list --adapter adapters/grpo_list --split val
python -m scripts.compare base_obscure_list_val base_native_list_val sft_all_list_val sft_high_list_val rft_native_list_val grpo_native_list_val
python -m scripts.audit_sample --list grpo_native_list_val
```

Native list mode scores each completion independently. Single-answer modes pool one
list per prompt from the sampled completions, and report the original first-valid
game score alongside it. For a prompt-only comparison, compare the base, SFT, RFT,
and GRPO adapters with `--style list` and identical sampling settings. For a
sample-and-rank comparison, keep the single-answer prompt and sample count
constant. `logp` ranks candidates by ascending mean generated-token log probability.
`sheet-oracle` also filters candidates against the revealed sheet, giving an offline
upper bound for this ranking strategy on the sampled candidates.

List validity uses normalized exact matches. The reward charges one invalid-answer
penalty for an empty submission and defaults to a zero Krillion bonus. Both trainer
and evaluator accept `--krillion-bonus` and `--scale-by-sheet-size`. The trainer takes
one on-policy update per group with differing rewards and samples only train
sheets of at most 500 answers by default. Eval reports bootstrap intervals for the
full chosen split and the subset meeting the same size cap. Use validation to
choose settings, then rerun the selected comparisons with `--split test` and
fresh run names.

### List-format warm start

Build tagged lists from accepted RFT samples and continue LoRA from the selected
single-answer RFT checkpoint. This uses the existing train and validation
partitions and skips prompts with fewer than two distinct verified answers.

```bash
python -m scripts.prepare_list_rft
mlx_lm.lora -c configs/lora.yaml --data data/sft/sft_rft_list \
  --resume-adapter-file adapters/sft_rft_valbest/adapters.safetensors \
  --adapter-path adapters/sft_rft_list --batch-size 4 --grad-accumulation-steps 2 \
  --iters 100 --val-batches 8 --steps-per-eval 50 --save-every 50
python -m scripts.evaluate --name rft_list_format_val --style list \
  --adapter adapters/sft_rft_list --split val --generation-batch-size 64
python -m scripts.evaluate --name base_obscure_80token_val --style obscure \
  --samples 5 --max-tokens 16 --split val --generation-batch-size 64
```

The initial RFT checkpoint used for this ablation was selected at microbatch 200
of the run with batch size 8 and four-way gradient accumulation. See the
[logbook](LOGBOOK.md) for training details and paired comparisons.
