# Gemma-4-31B Anti-Slop & RSI Research — Full Conversation Summary

**Workspace:** `Z:\AI\heretic-llama`  
**Remote GPU Server:** `192.168.0.113` (RTX 3060 12 GB + RTX 5060 Ti 16 GB = 28 GB VRAM)  
**Target Model:** `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf` (and `unsloth/gemma-4-31B-it-unsloth-bnb-4bit` for QLoRA)

> **Status 2026-12-01:** Sections 1–7 describe the first campaign. Several of its claims were
> re-measured and did not hold up — see **§8** for what the numbers actually say, the v2 data
> pipeline that replaces the old critic pass, every bug found in it, and the current blocker.

---

## 1. Goal & Empirical Slop Profile
The objective was to eliminate LLM prose "slop" in **Gemma-4-31B-it** as a runtime `.lora.gguf` for `llama.cpp` / `llamaswap` without shortening sentences, killing voice/humor, or degrading general capabilities (math, coding, logic, instruction following).

Empirical audit of 24 unprompted base Gemma-4-31B generations identified the primary slop patterns:
- **Coordinate adjective stacking (`adj, adj noun`):** 100% of stories (~6.5 hits/story) — e.g. `"sharp, sterile scent"`, `"low, distant hum"`, `"loud, metallic snap"`.
- **Rhetorical antithesis:** `"It wasn't just X; it was Y"`, `"They weren't the X kind. They were the Y kind."`.
- **Sensory & RP clichés:** `ozone`, `old pennies`, `heart hammering against his ribs`, `jolt of electricity`, `breath hitching`, `dragged through gravel`, `barely a whisper`.
- **Hardcoded AI names:** `Elias`, `Arthur`, `Thorne`, `Miller`.

---

## 2. C++ Core Upgrades (`abliterate-core/`)
Implemented and rebuilt into `/home/yeet/Desktop/ai/testing/llama.cpp/llama.cpp/build-ablit/bin/llama-cli`:
1. **UTF-8 curly apostrophe normalization** (`’` → `'`) in `text_slop_density()` (`ablit_lora_builder.cpp`) so Gemma-4's `didn’t just` matches `didn't just`.
2. **Expanded Gemma-4 & RP slop lexicon + lightweight `adj, adj noun` detector** in `ablit_lora_builder.cpp`.
3. **Bumped `n_batch` / `n_ubatch` to `2048`** in `deslop_mode` to prevent batch-size assertions on multi-sentence prompts.
4. **Tightened `kld_skip` (`1.20` → `0.15`)** in `ablit_lora_builder.cpp` so Pareto search avoids over-capped trials on the `own////` collapse cliff.
5. **Added live ETA tracker (`<lora_path>.progress.json`)** in `ablit_lora_builder.cpp` flushing `trial`, `n_trials`, `elapsed_s`, `eta_s`, `best_slop_pct`, and `best_kld` after every Pareto trial.
6. **Fixed 72 GB RAM / GPU-1 stall bug** in `ablit_residuals.cpp`: reduced captured token positions per assistant prefix from `8` → `2`, cutting host RAM by **~4×** (`72 GB` → `19 GB`) and eliminating the `compute_base_outputs` CUDA stall on 512-pair runs.

---

## 3. ARA Iteration Log (v1 → v9)

| Version | Dataset | Pairs / Trials / Rank | `kld_skip` | Result & Key Finding |
| :--- | :--- | :---: | :---: | :--- |
| **v1–v3** | Prompt-contrastive (`deslop_mode` v1–v3) | 128–512 / 8–32 / r16–24 | 1.20 | v1 stripped `"didn't just howl; it screamed"` but `"Write plainly"` leaked short/choppy sentences; v2–v3 left residual slop. |
| **v4** | Neutral vs. varied-sentence-length prefix | 256 / 20 / r16 | 1.20 | Fixed short-sentence issue; sweet spot `:1.5`, broke (`own-//`) at `:2.5`. |
| **v5** | Rich multi-sentence pairs + upgraded scorer | 512 / 24 / r16 | 1.20 | Good pacing at `:0.6` (over-capped at `:1.0` due to `kld_skip=1.20`); left `adj, adj` and antithesis. |
| **v6** | Teacher-forced `USER \|\|\| ASSISTANT` (40 real + 100 minpairs + 116 RP) | 256 / 24 / r16 | **0.15** | Major jump in grounded voice/humor (`Gatorade`, `sour gummy worms`, `TikTok`); wiped out `ozone`/`old pennies`/`heart hammering`. |
| **v7** | v6 + **64 surgical `adj, adj noun` minimal pairs** | 320 / 24 / r16 | **0.15** | **Best overall ARA build.** Sweet spot **`:0.75`** — cut `adj, adj` ~60% vs v6, eliminated `:1.0` article/contraction drift, **9/12 (100% parity)** with base on math/coding/logic/IF benchmark. |
| **v8** | Top 512 on-policy RSI `(draft, rewrite)` pairs | 512 / 24 / r16 | **0.15** | Best trial `slop=32.3%`, `KLD=0.115`, but 20% shorter rewrites leaked a sentence-shortening direction at `:1.0`; dialing to `:0.5–0.6` brought slop back. |
| **v9** | Length-matched (`rewrite >= 85% draft`) 173 RSI + 140 real/minpair | 313 / 20 / r16 | **0.15** | Very low `KLD=0.0942`, preserved length, but too gentle (`slop=51.8%` vs `51.9%` baseline). |

**Best ARA Artifact:**
`/home/yeet/Desktop/ai/testing/heretic-llama/abliterated-loras-rp-v7/gemma-4-31B-it-qat-UD-Q4_K_XL/ara.01756dd86b881215.lora.gguf` (use at **`:0.75`** + Style Anchor).

---

## 4. Benchmarks (ARA v7 `:0.75`)

### 3-Way RP Slop Benchmark (3 Prompts, User System Prompt)
| Condition | Words | `adj, adj noun` | Antithesis | RP Clichés | Dropped Contractions |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base Gemma-4 | 852 | 11 | 1 | 7 | 0 |
| ARA v7 `:0.75` | 727 | 6 *(0 on P2 & P3)* | **0** | **1** | 0 |
| ARA v7 `:0.75` + Style Anchor | 825 | **1 real** | **0** | 4 | 0 |

### 12-Task Non-RP Capability Regression (`--temp 0.0`)
- **Base Gemma-4:** `9/12` (Math 2/3, Coding 2/3, Logic 2/3, IF/QA 3/3)
- **ARA v7 `:0.75`:** **`9/12`** (Math 2/3, Coding 2/3, Logic 2/3, IF/QA 3/3) — **zero capability loss**.

---

## 5. Self-Critique RSI Pipeline & Live Control WebUI
Discovered that **asymmetric verification holds for Gemma-4**: when acting as a Critic with `enable_thinking=True`, base Gemma-4 accurately spots subtle slop (`"intensity of a thousand suns"`, technobabble clusters, `adj, adj`, monotonous openers) that it misses while drafting.

Built a detached, resumable 2-pass `llama-server` pipeline with a live browser control panel:
- **Script:** [rsi_server_pipeline.py](file:///Z:/AI/heretic-llama/scripts/rsi_server_pipeline.py) (`http://192.168.0.113:8099`)
- **Controls:** Start/Resume, Stop (frees GPUs), Mode (Pass 1 / Pass 2 / Both), ARA scale, parallel slots, max prompts, temperatures, live GPU/ETA/slop telemetry, and latest Draft/Critique/Rewrite viewer.
- **2,000-Prompt Dataset:** [rsi_rp_prompts_2000.txt](file:///Z:/AI/heretic-llama/datasets/rsi_rp_prompts_2000.txt) — 1,650 real human prompts (`euclaise/WritingPrompts_curated`, `euclaise/writingprompts`, `HuggingFaceH4/ultrachat_200k`) + 350 diverse RP prompts (`anthracite-org/Stheno-Data-Filtered`, `ChaoticNeutrals/Creative_Writing-ShareGPT`, + 30 hand-crafted SillyTavern-style openers).
- **Overnight Run Output (`650` prompts completed → `642` valid full scenes, ~173k words):**
  - `adj, adj noun`: `2,098` → **`1,070`** (**-49%**)
  - `antithesis`: `31` → **`8`** (**-74%**)
  - `cliches`: `443` → **`210`** (**-53%**)

---

## 6. 1-Epoch Low-LR QLoRA SFT Experiment
- **Script:** [train_qlora_rsi642.py](file:///Z:/AI/heretic-llama/scripts/train_qlora_rsi642.py)
- **Dataset:** `qlora_rsi_642.jsonl` (642 clean RSI rewrites, `max_length=768`)
- **Config:** 1 epoch (`81` steps, `grad_accum=8`, `lr=2e-5`, `r=16`, `alpha=16`, `bf16`, `paged_adamw_8bit`), trained in ~40 min (`loss: 3.7959` → `2.0445`) and exported to:
  `/home/yeet/Desktop/ai/testing/heretic-llama/simpo_exp/gemma4-31b-rsi642-sft.lora.gguf`
- **User Evaluation:** Output was underwhelming (still had repetitive sentence openers `"He tried... He remembered... He looked..."`, `"heart hammering"`, `"breath hitching"`, `"ozone"`, and flat pacing)—indicating 1 epoch at `lr=2e-5` on 642 synthetic rewrites wasn't enough to override base Gemma-4's prose prior (and risks flattening voice compared to ARA v7).

---

## 7. Key Takeaways & Next Directions
1. **Best working setup today:** **ARA v7 `:0.75`** (`ara.01756dd86b881215.lora.gguf`) + **3-example Style Anchor** in the system prompt/Author's Note (zero capability loss, best voice/humor, lowest slop).
2. **Limits of ARA:** Pure linear abliteration hits a ~75–85% ceiling because it only subtracts directions; it can't teach a brand-new prose distribution.
3. **Limits of small synthetic QLoRA:** 642 self-rewritten scenes at 1 epoch / `2e-5` is too weak to replace the base prose prior, while pushing LR/epochs higher risks overfitting/looping (as seen in the earlier 40–200 pair DPO/SFT dead-end).
4. **Research paths discussed for genuine intelligence/prose upgrades:**
   - **Inference-time compute:** 2-pass Draft → Critic → Rewrite or enabling Gemma-4's thinking budget.
   - **Frontier distillation:** QLoRA on 2,000–5,000 high-quality human fiction or frontier-model traces.
   - **Verifiable RSI (STaR / ReST-EM):** Best-of-8 + sandbox/verifier filtering for code/math.
   - **Grafted Memory (DeepSeek Engram):** Possible in principle as a frozen-backbone CPU-RAM sidecar, but requires custom `llama.cpp` graph ops + large-scale gradient training.

---

## 8. Second campaign (2026-12-01): re-measuring v1–v9, and the v2 data pipeline

### 8.1 TL;DR

1. The v1–v9 "slop went down" claims were re-measured against the code and did not survive. ARA's search metric, its "evaluation" and the reported scores all read the **first 8 lines of the fit files themselves**, and its KLD term is measured at **one token per sequence**.
2. Every text-contrastive dataset in the old campaign has a **shorter "good" side**, so a large part of the measured "deslop" was just compression. A control that deletes 19% of tokens at random reproduces most of the reported gain.
3. The old runtime critic pass (draft → critique → rewrite) shortened **643 of 645** scenes and swapped one tic for another (em-dash 0.13 → 1.78 per 1k words). It cannot be rescued by filtering: only **5 of 645** pairs are length-matched.
4. Therefore: regenerate the contrast data so that **length is a selection constraint, not a side effect**, and produce the "good" side by **surgical sentence editing** (the script copies unflagged text byte-for-byte) instead of asking the model to rewrite the scene.
5. `scripts/deslop_pipeline_v2.py` (webui on `:8099`) implements that. Phase 1 is complete: **512 fresh drafts, prompt ids 513–1024, 169,186 words**. Phase 2 (the cleanup) has **not** yet produced a single accepted pair — it died twice to two of my own bugs, both now fixed.
6. Blocker right now: the 31B needs ~19 GB and `basalt` holds 15.2 GB of the 16 GB card, so the cleanup cannot start until VRAM is freed.

### 8.2 What the old ARA runs were actually measuring (`abliterate-core/src/`)

| Quantity | Code | Consequence |
|---|---|---|
| Search metric | `ablit_lora_builder.cpp:844-845,:840` — first `min(8, prompts)` lines of the **fit** files, greedy, 96 tokens | "Selection" and "evaluation" are the same 8 sentences; held-out generalisation was never measured |
| KLD term | `:516` — final token of each eval sequence only | Capability-drift guard sees one position per sequence |
| KLD skip | `:960` — deslop skips KLD when `kld > 0.15` | Large drift is ignored rather than penalised |
| Objective | `:972` — `ref_rate + kld_pen + 0.25 * kld` | Reference-text likelihood dominates; "less slop" is a small additive term |
| Slop scorer | `:244-329` — 70 literal substrings squashed by `1 - exp(-0.35 * w)` | False positives baked into the objective: `void` matches "avoid", plus `was not `, `wasn't a `, `not with ` |
| Activation capture | `ablit_residuals.cpp:237-245` — **2 positions** (first and last token) per assistant prefix | Word alignment of the old pairs shows **21.4 change sites per pair** and 79.8 words inside replace blocks, so the captured positions almost never contain the style edit. This is the main reason the fitted direction is dominated by generic/prompt content. |

### 8.3 The length confound (why "less slop" was partly "less text")

| Dataset | good side words | bad side words |
|---|---|---|
| `gemma4_real` | 70.7 | 98.5 |
| `rp_v7_adj` | 15.7 | 21.3 |
| `deslop_good` | 24.8 | 28.7 |

- `deslop_mode_*`, `deslop_neutral_v4_*`, `deslop_rich_v5_*` contain **no assistant text at all** — they are prompt-vs-prompt contrasts, so v1–v5 fitted an instruction/style axis, not a prose axis. `deslop_rich_v5_{good,bad}` each contain 512 occurrences of `ozone`, `heart hammering`, `jolt of electricity`, `barely a whisper`, `hint of a smile` **inside the instruction text**.
- Old critic pass, 645 pairs: **643/645 scenes shorter**, mean ratio **0.811**, mean sentence length **−16.2%**.
- Random 19%-token-deletion control explains **51%** of the in-loop lexicon gain, **82%** of a held-out 50-phrase cliché set, **65%** of the `adj, adj` reduction. **Deletion-control bar per scene at matched length: 0.989 / 0.126 / 2.795** — any new method has to beat those numbers, not zero.
- The critic introduced its own tics at matched length: em-dash **0.126 → 1.784** per 1k words, `hummed` 0.251 → 0.567, `flicker` 0.878 → 0.970.

### 8.4 The v2 pipeline (`scripts/deslop_pipeline_v2.py`, server copy `heretic-llama/deslop_pipeline_v2.py`)

- **Phase 1 draft:** temp 0.85, thinking off, ARA v7 at `:0.75` (the creativity source), 512 scenes.
- **Phase 2 cleanup:** temp 0.3. The detector picks the offending sentences; for each one the model gets the phrase to remove plus the neighbouring sentences, and returns **one replacement sentence**. Everything else is copied byte-for-byte by the script, so "keep the rest" and "same length" are structural, not requested.
- **Hard checks per edit:** length 0.80–1.15× of the original sentence; no new em-dash; dialogue quotes preserved; the flagged pattern actually gone; ≥0.35 of the original sentence's words kept (rejects wholesale restyling); must actually differ. **Per scene:** whole-scene length 0.88–1.12×, zero flagged patterns left, unflagged sentences byte-identical (`splice_corruption`). Out-of-band scenes are rejected, never trimmed.
- **Names are scene-global:** `FLAG_PATTERNS` = all patterns except `ai_name`; names are removed by a deterministic whole-scene rename (skips names the prompt itself asked for, no generation, zero length change). Verified on all 512 drafts: 103 scenes renamed, 0 banned names left, word-count delta 0.00.
- **Fresh prompt window 513–1024**, because lines 1–512 are already burned: 403 of the 512 prompts in `deslop_rsi_v8_good.txt` and 512 of the 650 old RSI prompts sit inside that block. Prompt ids ≥ 1601 are excluded from the fit files and written to `datasets/v10_heldout_prompts.txt`.
- **Knobs:** mode, first prompt, prompts, slots, temps, lora scale, edit retries, redo rejected, ngl, gpu id (`CUDA_VISIBLE_DEVICES` pin), split mode, thinking in phase 2, lora in phase 2. Offline modes: `--selftest`, `--audit`, `--probe N`. Fitting: `./run_ara_v10.sh 24`.

### 8.5 Run log: every defect found, with symptom and cause (all fixed)

| Symptom | Root cause | Fix |
|---|---|---|
| Stop pressed at 23:12, process only exited at 00:56; **phase 2 never ran** | all 512 tasks submitted up front and `STOP` was only checked in the `as_completed` loop | `STOP` checked at the head of `do_draft`/`do_edit` and inside the per-sentence loop |
| **`accepted 0 / 194`**, 156/194 scenes with **zero** words changed, `empty_or_too_long` on **787 of 857** attempts | the thinking block is billed against `max_tokens`, and the per-sentence budget was `max(160, words*3.5 + 90)`: the model spent the entire budget on reasoning and the answer field came back empty (server log: `eval time = 9892 ms / 177 tokens` against a 160-token budget). Each failure then burned 3 attempts, which is where the wall-clock went | budget `words*4 + 140` plus 900 tokens of headroom when thinking is on; **thinking defaults off**; an empty answer retries with thinking off instead of repeating the starvation |
| thinking was always on regardless of settings | the UI `<select>` had no `selected` state, so the form always posted `1` | selects render their state from `DEFAULTS` |
| every phase-2 call would have thrown | `edit_sentence` format string had 5 placeholders and 4 arguments | rebuilt as concatenation. Found only by an offline dry run with a stub model — it never showed up until a real edit was attempted |
| a class of scenes could never be accepted | `ai_name` was in the per-sentence flag list (one sentence cannot rename a character named throughout), and 5% of scenes carried a pattern in a sentence over the 45-word flag cap while `check_scene` demanded zero patterns | names moved to the scene-global rename; `max_sent_words` 45 → 60 (unwinnable scenes 5% → 1%) |
| 18 tok/s | the whole 15.2 GB model sat on the 16 GB card while the 12 GB card was idle | `-sm layer` when both cards are visible |

### 8.6 Data state as of 2026-12-01

- `v10_drafts.jsonl` — **512 records, ids 513–1024**, 169,186 words, 3,314 pattern hits = **19.59 per 1k words**, mean 330 words.
- `v10_pairs.jsonl` — **none**. The first 194-scene attempt is archived as `v10_pairs_run1_empty_answers.jsonl`; `datasets/deslop_v10_{good,bad}.txt` and `_changes.jsonl` are zero bytes. **There is nothing to fit yet.**
- New drafts vs the old block (not a controlled A/B — different prompt slice):

| | old (ids 1–650) | new (ids 513–1024) |
|---|---|---|
| words, mean | 331 | 330 |
| pattern hits / 1k | 17.9 | **19.6** |
| `adj, adj noun` / 1k | 12.3 | 12.5 |
| pet names / 1k | 2.4 | **3.4** |
| RP clichés / 1k | 2.9 | 3.1 |
| em-dash / 1k | 0.14 | 0.33 |
| scenes sharing an opening | 32 | **7** |

  Trimming "filler sentences" and "not following the user prompt exactly" from the drafter prompt bought **no** slop reduction; only opening diversity improved. `adj, adj` is **64% of all hits** (12.5 of 19.6) — the LoRA's real job is that one pattern. Known draft defects: scattered ungrammatical inserts (id 667 `with a fingerthest`, id 918 `like a frantic sparks from a grindstone`), 7 scenes sharing a first-12-words opening.

### 8.7 Verification status

Proven without a GPU: `py_compile`; split/join byte-exact on 645 real scenes (`--selftest`); flagging load (mean 4.20 sentences per scene with names excluded → ~2,150 short edits for 512 scenes); rename pass over all 512 drafts; the whole accept path with a stub editor (fit files equal-length, single-line, ` ||| `-separated; change-site records emitted; length ratio 0.97).

**Not proven:** the real editor's pass rate and speed. The `--probe` runs could not start the model (below). No acceptance number for the fixed pipeline exists yet.

### 8.8 Next

1. Free VRAM (`basalt` pid holds 15.2 GB of the 16 GB card; the 3060's 11.9 GB free cannot hold the 31B at any `ngl` — `llama_model_load: unable to allocate CUDA0 buffer`, in both CUDA device orders).
2. `python3 deslop_pipeline_v2.py --probe 3` — gate on acceptance > 0 and sane tokens/sec.
3. `Start` → phase 2 over all 512 drafts (~2,150 edits). Gate on `--audit`: pass rate > 60%, `mean len ratio` ≈ 1.00 (not 0.81), and inspect the reject histogram; `pattern_remains_adj_adj` dominating means the rewrite allowance is too tight, not that slop should be accepted.
4. `./run_ara_v10.sh 24`.
5. Evaluate ARA v10 against the runtime 2-pass editor **at matched length**, per pattern per 1k words, on held-out prompts, against the deletion-control bar **0.989 / 0.126 / 2.795**.
6. Offered, not started: capture positions 2 → ~8 aligned change sites (fp16 storage, free each module after `compute_base_outputs`); cap the kNN reference set to ~512 deduped vectors; evaluate KLD/slop per token on held-out prompts instead of the first 8 fit lines.

### 8.9 Standing numbers

- Deletion-control bar per scene at matched length: **0.989 (in-loop lexicon) / 0.126 (held-out clichés) / 2.795 (`adj, adj`)**.
- The v8 pair contrast read 0.54 (good) vs 0.93 (bad) markers per scene only because those drafts were already ARA-suppressed; v10 drafts are unbaked, so the contrast should be wider.
- Phase 1 throughput: 169k words in 1 h 46 m ≈ 1,600 words/min → phase 2 ≈ 2,150 short generations, roughly 2–3 h with thinking off on both cards.
- Single-card generation speed for this checkpoint: **~18 tok/s** (`-ngl 99`, one 16 GB card).
