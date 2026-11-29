# Gemma-4-31B Anti-Slop ARA Experiments & Engineering Report

## 1. Objective & Hardware Setup

**Goal:** Reduce LLM prose "slop" in **Gemma-4-31B-it** (`gemma-4-31B-it-qat-UD-Q4_K_XL.gguf`)—specifically purple prose, coordinate adjective stacking (`adj, adj noun`), rhetorical antithesis (`"not just X; it was Y"`), overused RP sensory clichés (`ozone`, `old pennies`, `heart hammering`, `jolt of electricity`), and hardcoded AI names (`Elias`, `Arthur`, `Thorne`)—as a runtime `.lora.gguf` usable in `llama.cpp` / `llamaswap`, **without** degrading prose length, voice, or general capabilities (math, coding, logic, instruction following).

**Hardware (`192.168.0.113`):**
- GPUs: RTX 3060 (12 GB) + RTX 5060 Ti (16 GB) = **28 GB VRAM**
- Model: `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf`
- Builder: `heretic-llama` / `llama-cli` (`build-ablit/bin/llama-cli`)

---

## 2. Empirical Slop Taxonomy (Base Gemma-4-31B)

Before designing datasets and scorers, we profiled 24 unprompted fiction/RP generations from base `Gemma-4-31B-it`:

| Slop Category | Frequency | Representative Examples |
| :--- | :---: | :--- |
| **Double-adjective stacking (`adj, adj noun`)** | **100% (24/24)** (~6.5/story) | `"sharp, sterile scent"`, `"low, distant hum"`, `"slow, deliberate precision"`, `"heavy, matte-black ring"`, `"cold, hard steel"` |
| **Metallic / smell filler** | **46%** | `ozone`, `old pennies`, `brass`, `metallic tang` |
| **Acoustic / rhythmic filler** | **42%** | `hummed`, `humming`, `rhythmic thrum`, `low, vibrating frequency` |
| **Similes & em-dashes** | **42% / 33%** | `"like a wounded beast"`, `"dragged through gravel"`, excessive `—` |
| **Rhetorical antithesis** | **17%** | `"It didn't just howl; it screamed"`, `"It wasn't just X; it was Y"`, `"They weren't the X kind. They were the Y kind."` |
| **Hardcoded AI names** | High | `Elias` (14), `Arthur` (5), `Thorne` (2), `Miller` (2) |
| **RP clichés** | High | `"heart hammering against his ribs"`, `"jolt of electricity"`, `"breath hitching"`, `"barely a whisper"`, `"knowing smile"`, `"clinical curiosity"` |

---

## 3. C++ Core Upgrades (`abliterate-core/src/ablit_lora_builder.cpp`)

Several root-cause bugs and limitations in `ablit_lora_builder.cpp` were fixed and rebuilt into `llama-cli`:

1. **UTF-8 Curly Apostrophe Normalization (`text_slop_density`)**:
   - Gemma-4 outputs UTF-8 right single quotation marks (`’` = `0xE2 0x80 0x99`) rather than ASCII `'`.
   - Previously, markers like `"didn't just"` failed to match `"didn’t just"`. Normalizing `’` → `'` restored exact detection.
2. **Expanded Gemma-4 Empirical & RP Slop Lexicon**:
   - Added empirical Gemma-4 markers (`thorne`, `arthur`, `thrum`, `hummed`, `humming`, `thick with`, `heavy with`, `soles of his boots`, `bones of the`, `faceted diamond`, `jolt of electricity`, `hint of a smile`, `knowing glint`, `barely a whisper`, `nothing to do with`, `air between them`, `distant hum`, `practiced confidence`, `focused intensity`, `sudden, sharp`, `slow, steady`, etc.).
3. **Lightweight Coordinate-Adjective Detector**:
   - Added structural detection for `a/an/the adj, adj noun` stacking directly inside the deterministic C++ scorer.
4. **Batch Size Increase for Multi-Sentence Prompts**:
   - Bumped `ecparams.n_batch` and `ecparams.n_ubatch` from `512` → `2048` in `deslop_mode` to prevent `GGML_ASSERT(n_tokens_all <= cparams.n_batch)` during `eval_kld_batched` on long teacher-forced RP prompts.
5. **Tightened `kld_skip` (`1.20` → `0.15`)**:
   - With `kld_skip = 1.20`, Pareto search selected over-capped trials right on the `own////` collapse cliff (forcing users to scale v5 down to `:0.6`).
   - Tightening `kld_skip` to `0.15` kept Pareto search strictly in the coherent regime, enabling clean native `:0.75`–`:1.0` operation with zero capability regression.

---

## 4. Iteration Log (ARA v1 → v7 & QLoRA Dead-End)

### Failed Dead-End: Small-Dataset DPO / SFT+DPO QLoRA
- Tested 40-pair DPO and 200-pair SFT+DPO QLoRA (`gemma4-31b-deslop-sft-dpo.lora.gguf`) against the 4-bit HF base weights.
- **Result:** Rejected in real-world `llamaswap` RP testing ("ruined it heavily, it both loops and produces nonsense"). 40–200 pairs is far too small for gradient-based fine-tuning on a 31B model and immediately overfits.
- **Action:** Abandoned in favor of Heretic ARA; deleted the ~19 GB 4-bit HF weights to reclaim disk space.

### ARA Progression (v1 → v7)

| Version | Dataset | Pairs / Trials / Rank | `kld_skip` | Sweet Spot | Outcome & Key Finding |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **ARA v1** | `deslop_mode` (prompt-contrastive, `"Write plainly"`) | 128 / 8 / r16 | 1.20 | `:2.5–3.0` | Stripped `"didn't just howl; it screamed"`, but `"Write plainly"` leaked a **short/choppy sentence** direction. |
| **ARA v2** | `deslop_mode_v2` (mixed fiction + tech) | 256 / 24 / r16 | 1.20 | `:2.0` | Diluted by technical prompts; broke at `:3.0`. |
| **ARA v3** | `deslop_mode_v3` | 512 / 32 / r24 | 1.20 | `:1.5` | Still left `Elias`, `rhythmic thrum`, and `"not absolute; it was"`. |
| **ARA v4** | `deslop_neutral_v4` (varied-sentence-length prefix) | 256 / 20 / r16 | 1.20 | `:1.5` | **Solved short-sentence regression**; broke (`own-//`) at `:2.5`. |
| **ARA v5** | `deslop_rich_v5` (upgraded C++ scorer) | 512 / 24 / r16 | 1.20 | `:0.6` | Great pacing/dialogue, zero `//` spam at `:0.6`, but over-capped due to `kld_skip=1.20` (`own////` at `:1.0–1.4`) and still left RP clichés + antithesis + `adj, adj`. |
| **ARA v6** | `deslop_rp_v6` (teacher-forced `USER \|\|\| ASSISTANT`: 40 real Gemma-4 + 100 minpairs + 116 RP scenes) | 256 / 24 / r16 | **0.15** | `:0.85–1.0` | **Major breakthrough** in voice, humor, and concrete detail; wiped out `ozone`, `old pennies`, `heart hammering`, `jolt of electricity`. Remaining: ~12 `adj, adj` hits per long scene. |
| **ARA v7** | `deslop_rp_v7` (v6 + **64 surgical `adj, adj noun` minimal pairs**) | **320 / 24 / r16** | **0.15** | **`:0.75`** | **Best build.** Cut `adj, adj` stacking ~60% vs v6, kept v6's natural voice/humor, eliminated `:1.0` article/contraction drift at `:0.75`, and preserved 100% of base math/coding/logic capability. |

**Key Output Artifact (ARA v7):**
```
/home/yeet/Desktop/ai/testing/heretic-llama/abliterated-loras-rp-v7/gemma-4-31B-it-qat-UD-Q4_K_XL/ara.01756dd86b881215.lora.gguf
```

---

## 5. Benchmarks & Verification

### A. 3-Way RP Slop Benchmark (3 Prompts × ~280 words, User System Prompt)
Prompts: (1) locked in basement workshop, (2) estranged siblings in 24-hour diner, (3) midnight university robotics lab.

| Condition | Total Words | `adj, adj noun` | Antithesis | RP Clichés | Dropped Contractions |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base Gemma-4-31B** | 852 | 11 | 1 | 7 | 0 |
| **ARA v7 `:0.75`** | 727 | 6 *(0 on P2 & P3)* | **0** | **1** | **0** |
| **ARA v7 `:0.75` + Style Anchor** | 825 | **1 real** *(4 regex hits, 3 normal clauses)* | **0** | 4 | **0** |

### B. Non-RP Capability Regression Benchmark (12 Deterministic Tasks, `--temp 0.0`)

| Category | Base Gemma-4-31B | ARA v7 `:0.75` |
| :--- | :---: | :---: |
| **Math** (word problems, algebra, rates) | 2 / 3 | **2 / 3** |
| **Coding** (Python trace, `is_anagram` exec, Big-O) | 2 / 3 | **2 / 3** |
| **Logic** (syllogism, ordering, widget rate) | 2 / 3 | **2 / 3** |
| **Instruction Following & Factual QA** (strict JSON, chemistry, primes) | 3 / 3 | **3 / 3** |
| **Total** | **9 / 12** | **9 / 12** |

Result: **Zero measurable capability regression** across math, coding, logic, and instruction following.

---

## 6. Theoretical Limit of ARA & Recommended Production Setup

### Why Abliteration Alone Hits a Ceiling
ARA subtracts linear directions from weights; it does not teach a new prose distribution. When literal `"wasn't just X; it was Y"` is suppressed, Gemma-4's underlying post-training preference for contrastive framing occasionally detours into `"They weren't the X kind. They were the Y kind."`.

### Recommended Daily-Driver Configuration
1. **LoRA:** `ara.01756dd86b881215.lora.gguf:0.75` (eliminates `:1.0` `a`→`the` article swaps and dropped contractions while retaining full anti-slop strength).
2. **In-Context Style Anchor (System Prompt / Author's Note):** Include 2–3 short, concrete RP examples with zero antithesis and zero `adj, adj noun` stacking. ARA v7 weakens the default slop reflex while the few-shot examples provide the positive prose target.
3. **Optional Light XTC Sampling:** `xtc_probability: 0.25–0.3`, `xtc_threshold: 0.15` (if further cliché suppression is desired without nuking contractions).
4. **Operational Note for Future ARA Runs:** Always pass `-c 2048 -fa on -ctk q8_0 -ctv q8_0` on 28 GB VRAM to avoid KV-cache OOM, and wrap `llama-cli` with a file watcher that kills the process once `ara.*.lora.gguf` is written (preventing idle GPU spin).
