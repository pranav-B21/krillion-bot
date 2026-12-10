# RL Plan (Optimized): Reasoning + Retrieval + Editorial-Gem RL for Krillion

Branch: `rl-plan-optimized`  
Date: 2026-12-04  
Related: [`RL_PLAN.md`](RL_PLAN.md), [`LOGBOOK.md`](LOGBOOK.md), [`NEXT_STEPS.md`](NEXT_STEPS.md), [`CLAUDE.md`](CLAUDE.md)

## Goal

Train a **local model (4B–8B, e.g. Qwen3-4B / Qwen3-8B)** that uses **structured reasoning + local retrieval** to consistently land valid **Deep Cut (85 pts)** answers on held-out Krillion prompts and meaningfully chase **One in a Krillion (100 pts)** gems — without inventing fake answers or collapsing to obvious Plankton picks.

---

## 1. Key Premise Correction: What "One in a Krillion" Actually Is

Earlier docs (`CLAUDE.md`, `LOGBOOK.md`) assumed tiers come from live player response percentages and concluded that 100-point Krillion answers are unlearnable random needles ("whatever single player happened to guess that day").

Web research against Krillion's published scoring guides ([Krillion Scoring](https://krillion.games/krillion-scoring), [DailyPlay](https://dailyplay.org/krillion/scoring/), [KrillionTools](https://krilliontools.com/tiers), [Krillion Guide](https://krillion.game/guide)) plus inspection of the dataset shows a very different reality:

- **Tiers are publisher/editor-assigned**, built by merging encyclopedias, dictionaries, familiarity databases, LLM passes, and manual curation — *not* live player frequencies.
- **`Too Clever` (15 pts)** is an editorial penalty for famous "I think I'm being obscure" clichés (e.g., *Coccyx*, *Bosphorus*, *Troy McClure*, *Bulgarian split squat*, *Injera*, *Bindle*, *Gambeson*, *Sabaton*).
- **`One in a Krillion` (100 pts)** is a **designated editorial gem** (almost always 1–2 per prompt: 943 across 755 train prompts, 62 across 61 val prompts, 137 across 128 test prompts) chosen for being a *satisfying, quirky, memorable* obscure fact — not merely the lowest-frequency string on the sheet.
- Confirmed directly in the `train` and `val` sheets:
  - *"Holiday in Oct–Dec"* → **`Night of the Radishes`** (Oaxaca, Dec 23)
  - *"Music release format"* → **`Bone music`** (Soviet X-ray vinyl records)
  - *"Branded fast-food menu item"* → **`Hula Burger`** (McDonald's 1962 pineapple burger)
  - *"Piece of armor"* → **`Codpiece`** (`Too Clever`: *Gambeson*, *Sabaton*)
  - *"Simpsons character"* → **`Gabbo`** (`Too Clever`: *Troy McClure*)
  - *"Animal native to South America"* → **`Olinguito`**
  - *"Chips or crisps brand"* → **`The Whole Shabang`**
  - *"News organization"* → **`The Tombstone Epitaph`**
  - *"Substance the human body produces"* → **`Lubricin`**

**Implication:** A random 1-player lottery is unlearnable, whereas an **editorially curated, Wikipedia-notable quirky gem** *is* learnable if we separate the problem into:
1. **Retrieval + reasoning** (get factual, constraint-verified long-tail candidates into context — eliminates small-model hallucination).
2. **Rarity + editorial-taste ranking** (reject `Plankton` & `Too Clever`, guarantee `Deep Cut`, and surface `One in a Krillion` gems).

---

## 2. Audit of the Current RL Pipeline (`scripts/grpo_train.py`, `krillion/rl.py`, `krillion/reward.py`)

The first GRPO run (`grpo_native_list_val`, 300 groups) collapsed to 100% single-guess common answers (*Kim Kardashian*, *Christmas*, *shovel*), with Deep Cut+ rate dropping from 2.25% to 1.13% and training reward peaking around step 150 (`0.17`) before collapsing (`0.06`). Six concrete flaws explain this:

| # | Bug / Flaw | Where | Why It Broke Training |
|---|---|---|---|
| 1 | **Phantom advantages from `/ std` on all-fail groups** | `krillion/rl.py:group_advantages` | When all 8 rollouts get 0 valid answers (e.g., step 7: `list_max=0, n_valid_unique=0`), minor penalty differences (`-0.2` vs `-0.4`) have non-zero variance. Dividing by `rewards.std()` blows them up to full `±1.4` advantages, actively teaching the model to emit fewer guesses even when nothing was correct ([Phantom Advantages, arXiv:2609.13866](https://arxiv.org/html/2609.13866); Dr. GRPO). |
| 2 | **Per-response length normalization bias** | `scripts/grpo_train.py:grpo_loss` | Dividing each sequence's objective by `mx.sum(mask, axis=1)` amplifies per-token gradients for short 1-word Plankton answers and dilutes gradients for multi-item lists and `<think>` traces ([Dr. GRPO / Beyond GRPO](https://yiqiao-yin.github.io/deepspeed-course/docs/tutorials/llms/beyond-grpo)). |
| 3 | **Dead clipping, batch=1 prompt, no KL, no grad clip** | `scripts/grpo_train.py` | Only 1 on-policy step is taken per rollout group (`ratio ≈ 1.0`, so `mx.clip(ratio, 0.8, 1.2)` never activates). Single-prompt Adam updates with no KL anchor to `π_ref` and no gradient norm clipping cause noisy policy drift. |
| 4 | **Reward EV favors 1 Plankton over 5 rare guesses** | `krillion/reward.py:score_list` | With `invalid_penalty=0.2`, adding a risky obscure guess (`p=0.30` of `35 pts`) has negative EV (`0.30*0.35 - 0.70*0.20 = -0.035`). A single Plankton guess (`p=0.80` of `10 pts`) has positive EV (`+0.04`). The rational optimum under this reward *is* one common guess. |
| 5 | **Single-answer warm start + overly strict training match** | `grpo_train.py`, `match.py` | `grpo_list` started from `sft_rft_valbest` (never trained on `<answer>` lists). Separately, `strict=True` penalizes benign singular/plural and colon/parenthetical variants with `-0.20`, biasing against longer obscure names. |
| 6 | **Sheet-size distribution shift exacerbated by `--sheet-cap 500`** | `scripts/grpo_train.py`, `data/splits.json` | Actual sheet sizes: `train` median **120** (`568/755 ≤ 500`), `val` median **2,443** (`11/61 ≤ 500`), `test` median **3,870** (`13/128 ≤ 500`). Capping training at `≤ 500` discards the 187 largest train sheets that best resemble `val`/`test`. |

### Additional Gaps Identified
- **Parametric knowledge ceiling:** 1.5B invents ~61% of misses under `sft_high`; 7B-4bit under `obscure` still hallucinates (*Vallbudhinyans*, *Temtemisu*) and code-switches to Chinese. RLVR cannot create long-tail facts absent from weights — retrieval is required.
- **Mode collapse under standard RLVR:** [Measuring and Mitigating Solution Mode Collapse in RLVR (arXiv:2610.11064)](https://arxiv.org/html/2610.11064v2) shows GRPO/Dr.GRPO/MaxRL shrinks pairwise correct-mode diversity (`PCMD`) in 14/15 benchmarks. Krillion explicitly rewards avoiding dominant modes.
- **Unused familiarity signals:** `wordfreq` is already in dependencies and unused; base-model `log P(answer | prompt)` showed Spearman `~0.82` with tier but is never exposed to the policy.
- **Base model mismatch:** `Qwen2.5-1.5B-Instruct` lacks native `<think>` and tool-calling post-training. **Qwen3-4B** or **Qwen3-8B** (MLX 4-bit/8-bit) natively supports thinking + structured tool calls.

---

## 3. Target Architecture: Thinking + Local Retrieval + Reranking

### 3.1 Offline, Zero-Cost Local Tool Environment
Krillion categories (`Country / Geography / Places`, `People & Entertainment`, `Food & Drink`, `Animals & Nature`, `Sports & Games`, `Objects, Tools & Materials`, `Brands / Companies / Apps`, `Science, Space & Tech`, `Body, Health & Medicine`) map strongly onto Wikipedia articles, `List of ...` pages, categories, and Wikidata classes.

Build a local, deterministic, read-only tool server (static snapshot, zero API cost, <15 ms/call on Apple Silicon, zero test-date leakage):

1. **`wiki_search(query: str, k: int = 8)`**
   - Local BM25 (`bm25s` / SQLite FTS5) or hybrid dense (`e5` / `bge` + FAISS/HNSW) over Wikipedia titles, lead summaries, and category tags (following [Search-R1](https://github.com/PeterGriffinJin/Search-R1)).
   - Returns each result annotated with **rarity metadata**: monthly Wikipedia pageviews bucket (`very_high`, `high`, `medium`, `low`, `very_low`) + number of language sitelinks (e.g., `views=low, sitelinks=4`).
2. **`wiki_list(title: str, sort_by: str = "obscure", limit: int = 20)`**
   - Extracts linked items from a Wikipedia `List of ...` or `Category:...` page.
   - Supports sorting/filtering toward the **low-pageviews / low-sitelinks tail** so the model immediately sees real obscure candidates rather than only top-of-page Plankton items.
3. **`wiki_read(title: str, max_chars: int = 1200)`**
   - Reads the lead + key infobox/facts of a candidate page so the model can verify exact prompt constraints (dates, geography, taxonomy, follower counts, etc.).
4. **`check_familiarity(candidates: list[str])`**
   - Returns `wordfreq` Zipf score + Wikipedia pageviews + sitelink count (+ optional base-model `log P(candidate | prompt)`).
   - Lets the agent explicitly filter out `Plankton` (ultra-high familiarity) and spot `Too Clever` traps (high pageviews / meme familiarity despite seeming quirky).
5. **`wikidata_query(class_or_entity: str, constraint: str)`** *(Phase 4 optional extension)*
   - Structured `P31` (instance of), `P279` (subclass), `P17` (country), `P183` (endemic to) lookup for crisp constraint satisfaction.

### 3.2 Multi-Turn Policy Format
```text
<think>
Prompt asks for an Oct–Dec holiday worldwide.
Plankton to avoid: Christmas, Halloween, Thanksgiving, Diwali.
Too Clever traps: Boxing Day, Kwanzaa, St. Lucia's Day.
Let's pull obscure regional festivals in Oct/Nov/Dec from Wikipedia list pages.
</think>
<tool_call>{"name": "wiki_list", "arguments": {"title": "List of observances set by the Gregorian calendar", "sort_by": "obscure"}}</tool_call>
<tool_response>
... (MASKED OUT FROM RL LOSS) ...
</tool_response>
<think>
"Night of the Radishes" (Dec 23, Oaxaca, Mexico) — verified Dec holiday, low wordfreq, quirky/notable Wikipedia entry.
Let's double-check familiarity against other candidates.
</think>
<tool_call>{"name": "check_familiarity", "arguments": {"candidates": ["Night of the Radishes", "Krampusnacht", "Tió de Nadal", "Gävle goat", "Zozobra"]}}</tool_call>
<tool_response>
... (MASKED OUT FROM RL LOSS) ...
</tool_response>
<think>
"Night of the Radishes" is real, exact date Dec 23, culturally specific, very memorable gem.
</think>
<answer>
- Night of the Radishes
- Tió de Nadal
...
</answer>
```

---

## 4. Upgraded RL Algorithm & Reward Design

### 4.1 Algorithmic Upgrades (Fixing `scripts/grpo_train.py` & `krillion/rl.py`)
1. **Dr. GRPO Advantage Estimator:**
   - Replace `(r - mean) / (std + 1e-4)` with `A_i = r_i - mean(r)` (no division by group `std`).
   - Prevents low-variance penalty groups from getting full-strength gradient updates.
2. **Outcome-Based Dynamic Sampling (DAPO):**
   - Filter rollout groups on the **task outcome** (e.g., skip groups where `max(n_valid_unique) == 0` or all completions achieve identical task validity/tier scores) — *not* on shaped reward variance ([arXiv:2609.13866](https://arxiv.org/html/2609.13866)).
   - Optionally allow decoupled clip-higher `[1 - 0.2, 1 + 0.28]` when taking >1 micro-epoch per rollout batch.
3. **Unbiased Token-Level Loss Normalization:**
   - Normalize loss by a **fixed constant** (e.g., `max_tokens` or total trainable assistant tokens across the mini-batch) instead of per-sequence `1 / |y_i|`.
4. **Assistant-Only Loss Masking (Multi-Turn):**
   - Strictly mask out prompt tokens AND all `<tool_response>` observation tokens so RL updates apply exclusively to model-generated `<think>`, `<tool_call>`, and `<answer>` tokens (per [Search-R1](https://github.com/PeterGriffinJin/Search-R1) and Prime Intellect [`renderers`](https://www.primeintellect.ai/blog/renderers)).
5. **Multi-Prompt Mini-Batches + KL Regularization + Grad Clipping:**
   - Accumulate gradients over `8–16` prompts × `G=8` rollouts before each AdamW step.
   - Add explicit KL penalty `β * KL(π_θ || π_ref)` (`β ≈ 0.01–0.03`, computed against the frozen warm-start adapter) and global gradient norm clipping (`max_norm = 1.0`).
6. **Uniqueness-Aware Advantage Reweighting (Anti-Mode-Collapse):**
   - Following [Rewarding the Rare (ACL 2026, arXiv:2601.08763)](https://arxiv.org/html/2601.08763v2): within each rollout group, count frequency `f_k` of each submitted answer across the `G` rollouts and multiply positive advantages by `1 / f_k^α` (`α ∈ [0.3, 0.5]`).
   - Track **PCMD** (Pairwise Correct-Mode Diversity, `1 - Σ q_c²`, [arXiv:2610.11064](https://arxiv.org/html/2610.11064v2)) on `val` alongside `list_answer_diversity` so mode collapse is detected immediately.

### 4.2 Matcher & Reward Function Upgrades (`krillion/match.py`, `krillion/reward.py`)
1. **Semi-Strict Training Matcher (`match_mode="semi_strict"`):**
   - Use normalized exact match + singular/plural variants + colon/parenthetical short forms.
   - Keep the 1–2 edit Levenshtein fuzzy step **disabled** during training (prevents `"Bubu Chicken" → "Hulu chicken"` reward hacking) and tighten fuzzy matching in legacy eval so multi-word edits must stay within one token.
2. **Convex Rarity Reward (Stops Plankton Collapse):**
   - For **single-shot target** (ultimate game objective):
     - Invalid & **ungrounded** (not found in any retrieved tool output): `-0.30`
     - Invalid & **grounded** (appeared in tool output — likely missing sheet alias): `-0.10`
     - `Plankton` (10) / `Too Clever` (15): `+0.10`
     - `Schooler` (30): `+0.30`
     - `Rare` (60): `+0.65`
     - `Deep Cut` (85): `+1.00`
     - `One in a Krillion` (100): `+1.60` (enable after valid Deep Cut rate > 50%)
     - Tool step cost: `-0.03` per tool call beyond 2 turns (max 4–5 turns).
   - For **list mode** (`K = 5`):
     - Score `0.7 * max_slot_reward + 0.3 * mean_slot_reward` across all `K` slots, where **missing/unfilled slots pay the same penalty as invalid slots** (eliminates the incentive to output only 1 safe guess).
     - Keep `duplicate_penalty = 0.15`.
3. **Remove `--sheet-cap 500`:**
   - Train on **all 755 training sheets** (stratified by sheet-size bucket if needed) so training matches the `val` (median 2,443) and `test` (median 3,870) distributions.

---

## 5. Two-Stage Training + Editorial Gem Reranker

### 5.1 Stage 1 — Cold-Start Agent Trajectory SFT (Train Split Only)
Pure RL from a cold model on multi-turn tool use wastes compute learning syntax and query strategy (confirmed by R1-Searcher and Tinker puzzle-RL studies). Instead:
1. Run a strong teacher model (frontier model or Best-of-N Qwen3-8B/32B) inside the exact local tool harness on the **755 `train` prompts**.
2. **Rejection-sample** multi-turn trajectories that:
   - Use valid tool syntax and grounded verification.
   - Land a `Deep Cut` (85) or `One in a Krillion` (100) on the train sheet.
3. **Hindsight gem trajectories (train split only):** For train prompts where normal sampling missed the Krillion gem, synthesize *non-cheating, generalizable* search trajectories whose tool queries plausibly discover the Wikipedia page containing the gem (reject any trajectory that mentions the gem before retrieving it).
4. Fine-tune local **Qwen3-4B** or **Qwen3-8B** (LoRA) for 1–2 epochs on ~1,500–3,000 verified trajectories (masking `<tool_response>` tokens in SFT loss too).

### 5.2 Stage 2 — Multi-Turn Online RL (Dr. GRPO + Uniqueness Weighting)
Initialize from the Stage 1 LoRA checkpoint and train online in the retrieval environment so the model learns:
- *When* to search vs answer from confident knowledge.
- *How* to reformulate queries when retrieved candidates are too common (`Plankton`/`Too Clever`) or violate a subtle prompt constraint.
- *When* to stop searching and emit `<answer>`.

### 5.3 Stage 3 — Lightweight "Krillion Editorial Gem" Reranker (100-Point Multiplier)
Once retrieval puts 10–30 valid Deep Cuts in context, finding the 100-point gem becomes a **reranking problem** rather than a recall problem:
- Dataset: **755 train sheets** with exact `krillion` (100) vs `deepcut` (85) vs `tooclever` (15) vs `plankton` (10) labels.
- Features / input per `(prompt, candidate)`: prompt text, candidate title, Wikipedia lead paragraph, monthly pageviews, sitelink count, `wordfreq` Zipf score.
- Model: Lightweight local pairwise/listwise Bradley-Terry reranker (e.g., LoRA head on Qwen3-1.7B/4B or cross-encoder) trained to rank `krillion > deepcut > rare > schooler > tooclever/plankton`.
- Integration: Expose as `rank_gems(prompt, candidates)` tool or post-retrieval reranker.
- Validation metric: **Krillion `Recall@1` / `Recall@5`** among retrieved candidates on the 61 `val` prompts.

---

## 6. Agent & Training Harness Options

Using a clean environment harness decouples tools + verifier logic from the RL trainer so the same environment powers **eval, teacher data harvesting, and RL training**:

| Harness / Stack | Best For | Pros / Notes |
|---|---|---|
| **Prime Intellect [`verifiers`](https://pypi.org/project/verifiers/) (`ToolEnv` / `MultiTurnEnv`) + [`renderers`](https://www.primeintellect.ai/blog/renderers)** | **Recommended primary abstraction** | Write the Krillion + local Wikipedia environment once. Directly supports offline evals, teacher rollout collection, and RL via **Thinking Machines [Tinker](https://tinker-docs.thinkingmachines.ai/cookbook/recipes/verifiers-rl/)**, **`SkyRL-Agent`**, or **`prime-rl`**. `renderers` handles token-in/token-out multi-turn templating and assistant-only loss masking cleanly. |
| **[Search-R1](https://github.com/PeterGriffinJin/Search-R1) / [VerlTool](https://arxiv.org/html/2509.01055)** | Cloud GPU multi-turn search RL (1–4 GPUs) | Built on `veRL` specifically for local `/retrieve` Wikipedia servers + GRPO + observation token masking + async tool rollouts (~2× throughput vs sync). |
| **[OpenPipe ART](https://github.com/openpipe/art/)** | Local Python agent + remote cloud GPU RL | Keeps the local tool harness on your Mac while sending rollouts & GRPO updates to a remote vLLM + Unsloth/TRL backend over OpenAI-compatible APIs. |
| **Upgraded Local MLX Trainer (`scripts/grpo_train.py`)** | 100% local Apple Silicon iteration ($0 cost) | Best for Phase 1–2 single-turn & short multi-turn LoRA runs on Qwen2.5-7B-4bit / Qwen3-4B once Dr. GRPO, multi-prompt grad accum, KL, and observation masking are added. |

---

## 7. Phased Execution Ladder (Highest ROI First)

All choices, ablations, and reward tuning happen strictly on **`val` (61 prompts)**; **`test` (128 prompts)** is touched only for final reported numbers with 95% paired bootstrap CIs and hand audits of misses (`I`/`W`/`F`/`A`).

| Phase | Deliverable | Gate / Success Criteria (on `val`, 61 prompts) |
|---|---|---|
| **0. Quick Cleanup** | Fix `match.py` multi-word fuzzy bug (`"Bubu Chicken"` test); add `semi_strict` mode; add `PCMD`, first-guess Deep Cut+ rate, and Krillion hit rate to `evaluate.py`. | `pytest -q` passes; `q7b4_native_list_val` re-run cleanly with fixed `parse_final_list`. |
| **1. Fix Single-Turn RL** | Upgrade `krillion/rl.py`, `krillion/reward.py`, `scripts/grpo_train.py` with Dr. GRPO, outcome filtering, fixed token norm, multi-prompt grad accum, KL, grad clip, convex rarity reward, and remove `--sheet-cap 500`. Run from `adapters/sft_rft_list`. | Beats `rft_list_format_val` (`list_max > 32.2`, Deep Cut+ up) **without** single-guess collapse (>95% multi-guess) and **without** PCMD/validity collapse. |
| **2. Local Retrieval Harness + Ceiling Test** | Build offline Wikipedia + `List of ...` + pageviews + `wordfreq` local tool server wrapped as a reusable agent environment (`verifiers` `ToolEnv` or lightweight Python harness). Benchmark a strong model + base Qwen3-4B/8B on `val` **before any RL**. | Establish environment ceiling: verify strong agent achieves ≥70% valid rate, ≥50% Deep Cut+ rate, and non-zero Krillion hits on `val`. Diagnose any missing categories (e.g., brands/pop culture) and patch index before training. |
| **3. Cold-Start Agent SFT** | Harvest verified multi-turn Deep Cut + hindsight Krillion trajectories on the 755 `train` prompts. LoRA-SFT local **Qwen3-4B** or **Qwen3-8B** with `<tool_response>` loss masking. | Local model reliably invokes tools, verifies constraints, beats prompted 7B baseline (`game pts > 32.2`, `valid > 65%`, `Deep Cut+ > 35%`), low invention rate on hand audit. |
| **4. Multi-Turn Retrieval RL** | Run multi-turn Dr. GRPO + uniqueness-aware advantages (`1 / f^α`) + assistant-only loss masking from the Stage 3 checkpoint (local MLX or `verifiers` + Tinker / VerlTool). | Improves first-guess Deep Cut+ rate, `list_max`, and Krillion hits over Stage 3 SFT on `val` while preserving validity and `PCMD`; confirm on `test` once locked. |
| **5. Editorial Gem Reranker** | Train pairwise/listwise reranker on `train` Krillion vs Deep Cut / Too Clever pairs (using Wikipedia lead + pageviews + `wordfreq`). Plug into agent toolset or final selection step. | Measurable `Recall@1` / `Recall@5` lift on true Krillion gems on `val`, translating into higher `hit_krillion` on `test`. |

---

## 8. Key Metrics to Track Every Run

Always report together (with 95% bootstrap CIs and miss hand-audits) so regressions cannot hide:
1. **First-guess & greedy `valid_rate`** (and grounded vs ungrounded miss split)
2. **First-guess & greedy `Deep Cut+` rate** (≥85 pts) — primary near-term target
3. **`hit_krillion`** (greedy, first-guess, and any-of-5) — north-star target
4. **`game_points_5_guesses`**, **`list_max`**, **`list_sum`**, and **`n_valid_unique`**
5. **Mode diversity (`PCMD` + `list_answer_diversity`)** and **multi-answer rate**
6. **Tool efficiency** (mean tool calls/prompt, median latency/prompt) for retrieval runs
