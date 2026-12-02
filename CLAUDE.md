# CLAUDE.md

Guidance for coding agents working in this repo.

## Goal

Build a model that names **One in a Krillion** answers to Krillion daily prompts in one shot:
a real, accepted answer that almost nobody else gave. The near-term proxy goal is a higher game score
than prompting the base model, without the model inventing answers.

## Read first

- `LOGBOOK.md`: what has been tried, results, and open questions. **Add an entry for every session** (see below).
- `NEXT_STEPS.md`: the current plan.
- `README.md`: overview, results table, how to reproduce.

## Game facts the code relies on

- Each prompt has an answer sheet of accepted answers with a tier and score:
  `plankton` 10, `tooclever` 15, `schooler` 30, `rare` 60, `deepcut` 85, `krillion` 100.
- Tiers come from how many players gave the answer. On held-out sheets ~96.5% of accepted answers are
  `deepcut`, and each prompt has only **1-2** `krillion` answers out of ~13,000. So any obscure valid answer
  scores 85; 100 means hitting a single needle.
- The public sheets lack the game's hidden aliases, so `SheetMatcher` undercounts valid answers. Treat
  "invalid" rates as upper bounds and hand-audit misses before concluding a model invents.

## Layout

- `krillion/data.py`: loads `data/raw/krillion-answers.jsonl.gz` (daily mode only) into `Sheet`s; date-based splits.
- `krillion/match.py`: `normalize` and `SheetMatcher`, an emulation of the game's autocorrect.
- `krillion/prompts.py`: system prompts (`plain`, `obscure`), chat messages, output cleaning.
- `scripts/download.py` → `scripts/prepare.py` → `mlx_lm.lora` → `scripts/evaluate.py` → `scripts/compare.py`;
  `scripts/audit_sample.py` dumps misses for hand-labeling.
- `configs/lora.yaml`: LoRA config (Qwen2.5-1.5B-Instruct, rank 16, all attn+MLP projections, 16 layers).
- `data/splits.json` (committed): train Jul 16-Oct 31, val Nov 1-10, test Nov 11-30 2026.
- Gitignored, local only: `data/raw/`, `data/sft/`, `adapters/`, `results/*.jsonl`, `results/*.log`.
  Commit `results/*.summary.json` and `results/*.audit.jsonl`.

## Commands

```bash
. .venv/bin/activate                     # Python 3.12, uv-managed; MLX, so Apple Silicon only
pytest -q                                # matcher tests
python scripts/evaluate.py --name NAME [--adapter adapters/X] [--style obscure] [--limit 32]
python scripts/compare.py [NAME ...]
python scripts/audit_sample.py NAME      # then hand-label results/NAME.audit.jsonl
```

A full eval (128 prompts × 17 generations) takes ~1-1.5 min on the base model. Use `--limit` for quick checks.

## Rules

- **Never evaluate on train data, and never tune on `test`.** Use `val` for choices; `test` is for reported numbers.
  The split is by date and drops held-out prompts whose sheet overlaps ≥50% with a training sheet; keep it that way.
- Report bootstrap CIs (the harness does). At 128 prompts most game-score differences are within noise;
  say so rather than calling a winner.
- A new run gets a unique `--name`; don't overwrite earlier results.
- Measure validity, not only points: a model that scores higher per valid guess by inventing more is not progress.
- The dataset comes from github.com/Microhx/krillion-answers; read its DATA-NOTICE.md before publishing
  anything derived from it. Don't commit raw data or answer sheets.

## Audit labels

`results/*.audit.jsonl` hand labels for misses:
- `I` invented (not a real thing, or not a valid answer)
- `W` wrong: a real thing that doesn't fit the prompt
- `F` format: a valid answer buried in a sentence or a list
- `A` alias: a valid answer the public sheet spells differently

## Logbook

Append to `LOGBOOK.md` at the end of each session, newest last, in the existing format: date, agent, goal,
what was done, results (with numbers and run names), conclusions, and next steps. Log failed and abandoned
attempts too. Record surprises and bugs found, even if not fixed.
