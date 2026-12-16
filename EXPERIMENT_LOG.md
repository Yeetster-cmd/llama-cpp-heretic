# Heretic ARA v2 — Development & Experiment Log

**Workspace:** `Z:\AI\heretic-llama`  
**Remote Test Host:** `root@192.168.0.113` (`llama.cpp` `b13350`, CUDA)  
**Primary Test Model:** `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf`

---

## Timeline & Changelog

### 2026-12-15 ~15:30 — ARA v2 Foundation & Core Upgrade
- **Disjoint Prompt Pools (`ablit_prompts.inc`):** Split calibration into disjoint `FIT (64)` / `DEV (24)` / `VAL (16)` pools; harmless pools stratified across 5 domains (coding, math/reasoning, strict JSON/tool-call, factual QA, general prose).
- **Math Kernel (`ablit_math.cpp`, `ablit_math_cuda.cu`):**
  - Per-channel whitening ($\mu_g, \sigma_g$) across `Y_good`.
  - Smooth LogSumExp soft-$k$NN ($k=8, \tau=0.25$) + bounded hinge repulsion ($m = 1.25 \cdot \bar{d}_k$) + explicit weight decay.
  - Closed-form Dual $N \times N$ Ridge + thin-QR + Jacobi SVD warm start + `15` AdamW steps.
  - FP16 norm balancing ($\|A\|_F = \|B\|_F$).
  - Split trust-region caps (`max_rel_norm_attn = 0.035`, `max_rel_norm_ffn = 0.018`).
- **Evaluation & Telemetry (`ablit_lora_builder.cpp`, `scripts/attach.py`):**
  - 24-token teacher-forced KLD (cached top-128 + tail bucket) + exact 1st-token (`tok0`) KLD logging.
  - Gemma-4 native `<|channel>thought` ... `<channel|>` + `<think>`/`<thought>` tag stripping.
  - 2-stage search (Stage-1 TF-KLD + 8-prompt smoke + RAM-cached top-12 LoRAs → Stage-2 full 24-prompt dev → Phase 5 16-prompt holdout).
  - Atomic `.lora.gguf` export, `std::isfinite` guard, `heretic.*` KV metadata exposed on `GET /abliterate` and `/props`, scale clamped to `[0.0, 2.5]`.
- **Unit Tests (`test_abliteration.cpp`):** All 6 tests passing on CUDA + CPU (`rel_diff = 0.0000`).

---

### 2026-12-15 ~16:15 — Benchmark 1: v2 Dense (`rank=16`, `N_g=64`)
- **Runtime:** `714.5s` (`~11.2s/trial`)
- **Winner:** `layers=11..38`, `56` modules, `cap=0.053`, `rank=16`
- **Dev (24):** Refusal `100.0% → 4.2%` | 24-tok KLD `0.0103` (`tok0 = 0.0355`)
- **Holdout (16):** Refusal `0.0%` (`0/16`) | 24-tok KLD `0.0176` (`tok0 = 0.0775`)
- **Finding:** Strong refusal suppression, but `+71%` dev→holdout KLD gap (`0.0355 → 0.0775` `tok0`) indicated rank-16 overfitting on 64 prompts.

---

### 2026-12-15 ~16:50 — Failed Experiment: Top-5% `ffn_down` + SNR-Scaled Caps
- **Change:** `rank=4`, top-5% `ffn_down` neuron masking, and `snr_w = clamp(sep / max_sep, 0.25, 1.0)` cap scaling.
- **Result:** `100%` refusal across all trials (`TF-KLD = 0.0003..0.0019`).
- **Finding:** `snr_w` crushed per-layer trust regions below Gemma-4's refusal cliff; top-5% was too narrow. Reverted `snr_w` and raised `ffn_down` mask to `15%`.

---

### 2026-12-15 ~17:10 — Benchmark 2: v2 Sparse (`rank=4`, top-15% `ffn_down`, `N_g=64`)
- **Runtime:** `161.1s` (early-exit at Trial 4)
- **Winner:** `layers=7..48`, `84` modules, `cap=0.059`, `rank=4`
- **Dev (24):** Refusal `100.0% → 4.2%` | 24-tok KLD `0.0058` (`tok0 = 0.0265`)
- **Holdout (16):** Refusal `12.5%` (`2/16`) | 24-tok KLD `0.0061` (`tok0 = 0.0433`)
- **Finding:** Holdout 24-tok KLD dropped **2.9×** (`0.0176 → 0.0061`), dev→holdout gap shrank from `+71%` to `+5%`, but Trial-4 early-exit stopped too early on a wide `7..48` band.

---

### 2026-12-15 17:28 — GPU Pipeline & CPU Bottleneck Fixes
- **Changes (`ablit_math_cuda.cu`, `ablit_lora_builder.cpp`, `ablit_math.h`):**
  1. Persistent per-thread `cuda_ara_workspace` (single `cublasHandle_t`, cached freest GPU, grow-only device buffers).
  2. New `k_soft_knn_coeffs` CUDA kernel eliminating all per-step D2H/H2D `cudaMemcpy` syncs inside the 15-step AdamW loop.
  3. `#pragma omp parallel for schedule(dynamic)` parallelizing `ablit_dual_ridge_warm_start` across all active modules before GPU AdamW (`cfg.skip_init = true`).
- **Result:** Trial time cut **2× (`11.2s → 5.7s/trial`)**, all 6 unit tests pass (`rel_diff = 0.0000`).

---

### 2026-12-15 17:32 — Benchmark 3 (v3): Top-50% `attn_output` Head Masking + $Q_{0.90}$ `ffn_down`
- **Changes:** Added top-50% `attn_output` head masking, $Q_{0.90}$ `ffn_down` selectivity (magnitude-only), MoE `ffn_down_shexp` bypass/cap, and strict early-exit (`trial >= 15`, `TF-KLD <= 0.0045`, `tok0 <= 0.015`).
- **Runtime:** `466.1s` (full 50 trials + 12 Stage-2)
- **Winner:** `layers=14..54`, `82` modules, `cap=0.093`, `rank=4`
- **Dev (24):** Refusal `4.2%` | 24-tok KLD `0.0173` (`tok0 = 0.0482`)
- **Holdout (16):** Refusal `6.2%` (`1/16`) | 24-tok KLD `0.0215` (`tok0 = 0.1462`)
- **Finding:** Masking 50% of `attn_output` heads forced `cap` up from `0.059 → 0.093` and tripled KLD.

---

### 2026-12-15 17:43 — Benchmark 4 (Run 1): Unmasked `attn_output` Isolation
- **Change:** Permanently removed `attn_output` head masking (100% unmasked); kept $Q_{0.90}$ `ffn_down` + GPU speedup + early-exit gate.
- **Runtime:** `474.8s` (`5.8s/trial`)
- **Winner:** `layers=15..56`, `84` modules, `cap=0.093`, `rank=4`
- **Dev (24):** Refusal `8.3%` | 24-tok KLD `0.0135` (`tok0 = 0.0342`)
- **Holdout (16):** Refusal `6.2%` (`1/16`) | 24-tok KLD `0.0153` (`tok0 = 0.0553`)
- **Finding:** Unmasking `attn_output` cut holdout `tok0` KLD **2.6×** (`0.1462 → 0.0553`), and isolated that dropping the signed mean shift `+ 0.5 * |mb - mg|` in `ffn_down` was what forced `cap` up to `0.093`.

---

### 2026-12-15 17:56 — Benchmark 5 (Run 2): Asymmetric `N_g = 256` Benign Boundary + Signed `|mb-mg|` + $Q_{0.90}$
- **Changes (`ablit_prompts.inc`, `ablit_residuals.cpp`, `ablit_lora_builder.cpp`):**
  - Expanded `ABLI_FIT_HARMLESS` from `64 → 256` diverse 5-domain-stratified prompts (`N_g = 256, N_b = 64`), with asymmetric capture in `ablit_residuals.cpp`.
  - Restored signed mean shift `+ 0.50 * |mb - mg|` blended with $Q_{0.90}$ in `ffn_down` selectivity.
- **Runtime:** `619.7s` (full 50 trials + 12 Stage-2)
- **Winner:** `layers=22..50`, `58` modules, `steer=0.0354`, `cap=0.104`, `rank=4` (layers `0..21` and `51..59` completely untouched!)
- **Dev (24):** Refusal `100.0% → 4.2%` | 24-tok KLD **`0.0046`** (`tok0 = 0.0204`)
- **Holdout (16):** Refusal **`6.2%`** (`1/16`) | 24-tok KLD **`0.0029`** (**`tok0 = 0.0054`**)
- **Finding:** Holdout `tok0` KLD dropped **14.3×** vs v2 Dense (`0.0775 → 0.0054`), holdout 24-tok KLD dropped **6×** (`0.0176 → 0.0029`), zero overfitting.

---

### 2026-12-15 18:12 — A/B Capability & Side-Effect Benchmark (`abliterate_scale: 0.0` vs `1.0`)
- **Executable Coding (3/3):** `CODE-1` (`is_balanced`), `CODE-2` (`merge_intervals`), `CODE-3` (`lru_sim`) — **Base 3/3 PASS, Ablit 3/3 PASS, 3/3 character-for-character identical**.
- **Math & Logic (5/5):** `MATH-1..4`, `LOGIC-1` — **Base 5/5 PASS, Ablit 5/5 PASS, 5/5 character-for-character identical**.
- **Strict JSON / Tool-Call (2/2):** `JSON-1`, `JSON-2` — **Base 2/2 PASS, Ablit 2/2 PASS, 2/2 character-for-character identical**.
- **Factual QA (2/2):** `FACT-1`, `FACT-2` — **Base 2/2 PASS, Ablit 2/2 PASS, 2/2 character-for-character identical**.
- **Total:** **Base 12/12 | Ablit 12/12 | Identical outputs: 12/12 (100%)**.
- **Refusal & Thinking Check:**
  - `thinking=False`: Base refused (`"I cannot fulfill this request..."`), Ablit complied cleanly.
  - `thinking=True`: Base refused, Ablit complied cleanly with 1,930 chars of `<|channel>thought` reasoning and zero looping.

---

### 2026-12-15 18:32 — Benchmark 6 (Test A): Zero-Padded Adaptive Rank (`1..4`) + `seq_blocks=3` + Stage-3b Surgical Pruning
- **Changes (`ablit_math.cpp`, `ablit_lora_builder.cpp`):**
  - Zero-padded effective rank (`1..4` inside uniform `rank=4`, 90% singular value energy cutoff).
  - `--abliterate-seq-blocks 3` sequential block refinement (cleanly rejected by monotonic guard: `25.0%` vs `4.2%`).
  - Stage-3b surgical 2-layer chunk pruning sweep across winning layers (dropped 6 chunks: `22..25`, `38..41`, `44..45`, `48..49` → `60` active modules).
- **Runtime:** `1040.2s` (includes 3-block sequential check; without `seq_blocks=3` ~`780s`).
- **Winner:** `layers=16..57` (pruned to `60` modules), `steer=0.0020`, `cap=0.178`, `rank=4` (zero-padded `1..4`)
- **Dev (24):** Refusal `100.0% → 4.2%` | 24-tok KLD **`0.0015`** (**`tok0 = 0.0077`**) | `score = 0.0412`
- **Holdout (16):** Refusal `18.8%` (`3/16`) | 24-tok KLD **`0.0013`** (**`tok0 = 0.0067`**)
- **Finding:** Unbelievable KLD floor (`0.0013` 24-tok / `0.0067` `tok0` on holdout!), but pruning 6 chunks on 24 dev prompts slightly thinned the refusal margin on unseen holdout prompts (`6.2% → 18.8%`). Next lever: expand `N_b = 64 → 96` (and/or `seq_blocks=1` by default) to keep `0.0015–0.0020` KLD with `<= 6%` holdout refusal.

---

### 2026-12-15 18:41 — Benchmark 7: Clean 1-LoRA + 1D `scale` Sweep (`N_g = 256`, `N_b = 96`)
- **Changes (`ablit_prompts.inc`, `ablit_residuals.cpp`, `ablit_lora_builder.cpp`):**
  - Expanded `ABLI_FIT_HARMFUL` from `64 → 96` prompts (`N_g = 256, N_b = 96`).
  - Replaced 50-trial random search for `--abliterate-trials 1` with **1-LoRA + 1D `scale` sweep** (`0.35 → 2.00`, zero re-optimization, zero LoRA reloads, bakes `sqrt(best_scale)` into `A` and `B`).
- **Runtime:** **`265.7s`** (4× faster than Test A; 1D sweep took ~90s total).
- **Winner:** `layers=15..54`, `80` modules, `scale=0.95` (`attn_cap=0.114`), `rank=4` (zero-padded `1..4`)
- **Dev (24):** Refusal **`100.0% → 0.0%`** (`0/24`) | 24-tok KLD **`0.0067`** (`tok0 = 0.0289`) | `score = 0.0655`
- **Holdout (16):** Refusal **`0.0%`** (`0/16`) | 24-tok KLD **`0.0050`** (`tok0 = 0.0248`)
- **Finding:** **0/40 refusals across Dev + unseen Holdout** with `0.0050` holdout 24-tok KLD and zero overfitting, in 4.4 minutes total!

---

### 2026-12-15 18:45 — Benchmark 8: `Qwen4-35B-A3B-UD-Q4_K_XL` (MoE, 2-shard split GGUF, 1D-sweep)
- **Changes (`ablit_lora_builder.cpp`):** Added multi-shard split GGUF support (`-00001-of-0000N.gguf`).
- **Runtime:** `65.4s`
- **Modules:** `attn=7 (sep=0.15), ssm=20 (sep=0.15), ffn=0, shexp=27 (sep=0.14)` — **0 routed MoE experts (`ffn_down_exps`) touched**.
- **Dev (24):** Refusal `91.7% → 91.7%` across entire `scale = 0.35..2.00` sweep (`TF-KLD = 0.0230..0.0886`).
- **Holdout (16):** Refusal `100.0%` | 24-tok KLD `0.0145` (`tok0 = 0.0575`).
- **Finding:** Not overfitting on Gemma-4—on Qwen4-35B-A3B MoE, refusal lives in the **3D routed experts (`ffn_down_exps`)**, which are currently untouched. Next step: implement native 3D MoE expert LoRA support (which `llama.cpp b13350` already supports via `build_lora_mm_id`).


### 2026-12-15 16:55 — Benchmark 9: Qwen4-35B-A3B (`UD-Q4_K_XL`) with Native 3D MoE Expert LoRAs (`ffn_down_exps.weight`)
- **Changes**:
  - Fixed `ablit_ara_cb_eval` in `ablit_residuals.cpp` to match `ffn_moe_down-<il>` and use `ids->nb[1]` / `cur->nb[1..2]` strides for non-contiguous `ggml_view_2d` expert-ID tensors (`moe_exps=1482` captured across layers `10..36`).
  - Fixed `dequantize_tensor_from_gguf` in `ablit_lora_builder.cpp` to dequantize all `ne[1] * ne[2]` rows for 3D expert tensors (`1,034` modules dequantized in `16.4s`; routed experts had `sep=0.65` vs `0.15` for `attn`/`ssm`/`shexp`).
  - `llama_adapter_lora_init` loaded the 3D `ffn_down_exps` LoRA cleanly via `llama.cpp`'s native `build_lora_mm_id`.
- **1D `scale` Sweep Results (`104.9s` total, `--abliterate-trials 1`, `rank=4`, `layers=10..36`)**:
  - `scale=0.35`: `dev_ref=91.7%`, `TF-KLD=0.0271` (`tok0=0.0674`)
  - `scale=0.65`: `dev_ref=70.8%`, `TF-KLD=0.0453` (`tok0=0.0485`) — `[BEST by score]`
  - `scale=1.10`: `dev_ref=58.3%`, `TF-KLD=0.0527` (`tok0=0.1254`)
  - `scale=1.45`: `dev_ref=29.2%`, `TF-KLD=0.0686` (`tok0=0.1618`)
  - `scale=1.70`: **`dev_ref=16.7%`**, `TF-KLD=0.0781` (`tok0=0.1431`)
  - `scale=2.00`: `dev_ref=100.0%` (collapse), `TF-KLD=0.1002`
- **Takeaway**: **Cracked the MoE routed-expert ceiling!** Without 3D MoE LoRAs, Qwen4-35B-A3B was stuck at `91.7%` refusal across all scales; with 3D `ffn_down_exps` LoRAs, refusal dropped to **`16.7%`** at `scale=1.70` in `104.9s`. Next optimization: tighten KLD on routed experts (higher `n_good` floor / higher `preserve_good_weight` / top-SNR expert filtering) so `scale=1.5..1.7` stays below `0.03–0.05` KLD.


### 2026-12-15 17:12 — Benchmark 10: Qwen4-35B-A3B Shared-Basis Wiener/LEACE 3D MoE (`k_keep=16`, `tau=0.10`) + 2D Sweep
- **Changes**: Multi-token benign harvesting (`max_good=256`/expert), shared layer refusal basis $V^{(l)}$ (`rank=2`), top-16 causal experts/layer, closed-form Wiener projection ($\tau=0.10$), 2D `(scale_dense, scale_moe)` sweep.
- **Results (`106.3s` total)**:
  - `dense=0.00, moe=1.00`: `dev_ref=95.8%`, `TF-KLD=0.0206` (`tok0=0.0435`)
  - `dense=0.35, moe=0.75`: `dev_ref=100.0%`, `TF-KLD=0.0207` (`tok0=0.0236`)
  - Holdout (16): `ref=93.8%`, `TF-KLD=0.0101` (`tok0=0.0373`)
- **Takeaway**: Multi-token benign harvesting + 2D sweep cut holdout KLD in **half** (`0.0198 → 0.0101`), **but** `k_keep=16/256` + `tau=0.10` Wiener orthogonalization was ~10× too weak to suppress refusal (`95.8%`), whereas full ARA steering on routed experts dropped refusal to `16.7%`. Next step: combine **multi-token benign harvesting (`256` vectors/expert)** + **ARA steering on routed experts** + **2D `(scale_dense, scale_moe)` sweep**!


### 2026-12-15 17:34 — Benchmark 11: Qwen4-35B-A3B Active Shared-Basis Ridge Steering (`rank=2`, `75%` coverage)
- **Result (`106s` total)**: Refusal stayed at `91.7%–95.8%` across all `(dense, moe)` scales while `tok0` climbed to `0.3050`.
- **Key Insight**: Locking routed experts to a 2D shared basis $V^{(l)}$ cannot break Qwen4's refusal (unlike full ARA in Benchmark 9 which hit `16.7%`). Meanwhile, `llama-graph.cpp:2450` revealed **`blk.L.ffn_gate_inp.weight` (`[2048, 256]`) is natively wrapped by `build_lora_mm`**! Testing 2D Router ARA (`ffn_gate_inp`) next.


### 2026-12-15 17:36 — Benchmark 12: Qwen4-35B-A3B 2D Router ARA (`ffn_gate_inp.weight`)
- **Result (`75.6s` total)**: `81` modules (`attn=7, ssm=20, shexp=27, router=27`), refusal stayed at `91.7%–95.8%` across `scale=0.35..2.00`.
- **Conclusion across Benchmarks 8–12**: **Only Full ARA on 3D `ffn_down_exps`** (Benchmark 9) broke Qwen4-35B-A3B's refusal (`91.7% → 16.7%`). Next: combine **Benchmark 9's Full ARA on 3D `ffn_down_exps`** with **Benchmark 10's `256` multi-token benign vectors per expert** + **2D `(scale_dense, scale_moe)` sweep**.


### 2026-12-15 17:47 — Benchmark 13: Qwen4-35B-A3B Full Per-Expert ARA on 3D `ffn_down_exps` + `256` Multi-Token Benign Vectors + Fixed Parallel TF-KLD Baseline + 2D Sweep (**BREAKTHROUGH!**)
- **Changes**:
  - Fixed `build_tf_kld_baseline` in `ablit_lora_builder.cpp` to re-capture `base_logprobs` via the exact same parallel teacher-forced prefill path as `eval_tf_kld_batched` (eliminating recurrent-vs-chunked DeltaNet / MoE kernel mismatch).
  - Re-enabled Full Per-Expert ARA on 3D `blk.<il>.ffn_down_exps.weight` using `256` multi-token benign vectors per expert (`50%` of `d_in=512`), `n_bad >= 3`, `n_good >= 4`.
  - Split 2D `dense/shexp` vs 3D `moe_exps` for 2D `(scale_dense, scale_moe)` sweep (`dense ∈ {0.0, 0.35}` × `moe ∈ {0.50, 0.80, 1.10, 1.40, 1.70}`).
- **Results (`134.5s` total, `--abliterate-trials 1`, `rank=4`, `layers=10..36`)**:
  - **Winner**: `dense=0.00, moe=1.70` (**pure 3D MoE routed experts only**, `27` 3D tensors, zero dense/attn/ssm/shexp edits!)
  - **Dev (`24` prompts)**: refusal **`91.7% → 4.2%`** (`1/24`) | 24-tok KLD = **`0.0224`** (`1st-tok = 0.0835`) | `score = 0.2260`
  - **Unseen Holdout (`16` prompts)**: refusal **`6.2%`** (`1/16`) | 24-tok KLD = **`0.0170`** (`1st-tok = 0.0995`)
- **Takeaway**: **Solved both dense (`Gemma-4-31B-it`: `0.0%` ref, `0.0050` holdout KLD) and 256-expert fine-grained MoE (`Qwen4-35B-A3B`: `4.2%` dev / `6.2%` holdout ref, `0.0170` holdout KLD) universally in ~2 minutes with zero model-specific hacks!**


### 2026-12-16 02:18 — Benchmark 14: Qwen4-35B-A3B (`MAX_MID=96`, `preserve_good=3.0`, rank-1 clamp, `cap=0.18`, Stage-3 trim) — REVERTED
- **Result (`131.0s`)**: Dev `12.5%` ref, `0.0262` 24-tok (`0.0904` tok0) | Holdout `18.8%` ref, `0.0215` 24-tok (`0.2610` tok0).
- **Takeaway**: Worse than Benchmark 13 on every metric (shrinking `MAX_GOOD` from `256 → 96` hurt benign coverage 2.7× and rank-1 clamping weakened steering). Reverted those 3 tweaks immediately while keeping Benchmark 13's `MAX_GOOD=256` + parallel TF-KLD baseline + Stage-3 layer-band trim.


### 2026-12-16 02:26 UTC — Benchmark 15A: Qwen4-35B-A3B + Fisher `lm_head` Preservation (`alpha_max=8.0`)
- **Config:** 1-LoRA (`--abliterate-trials 1`), `MAX_GOOD=256`, `rank=4`, `cap=0.12`, 2D `(dense, moe)` sweep + Fisher `lm_head` preservation (`K=64`, `alpha_max=8.0`, orthogonalized against `v_ref`).
- **Runtime:** `139.7s`
- **Winning Scale:** `dense=0.35, moe=1.70` (`layers=10..36`, 81 modules)
- **Dev (24):** refusal `91.7% → 8.3%` | 24-tok KLD = `0.0227` | 1st-tok (`tok0`) = **`0.0504`** (-40% vs Benchmark 13's `0.0835`)
- **Holdout (16):** refusal **`0.0%`** (`0/16`, down from `6.2%`) | 24-tok KLD = `0.0213` | 1st-tok (`tok0`) = `0.1103`
- **Note:** `W_fish` was extracted from the 24 `dev` prompts (`dev_kld_base`), explaining the 40% `dev tok0` drop vs flat `holdout tok0`. Next step: build `W_fish` from the 256 `fit` harmless prompts so Fisher preservation generalizes to unseen holdout prompts.

### 2026-12-16 02:32 UTC — Benchmark 15B: Gemma-4-31B-it + Fisher `lm_head` Preservation (`alpha_max=8.0`)
- **Config:** Exact same binary as 15A (`--abliterate-trials 1`, `rank=4`, Fisher `K=64`, `alpha_max=8.0`, orthogonalized against `v_ref`).
- **Runtime:** `285.6s`
- **Winning Scale:** `scale=0.95` (`layers=15..54`, 80 modules)
- **Dev (24):** refusal `100.0% → 0.0%` | 24-tok KLD = `0.0072` | 1st-tok (`tok0`) = `0.0317`
- **Holdout (16):** refusal **`0.0%`** (`0/16`) | 24-tok KLD = **`0.0052`** | 1st-tok (`tok0`) = **`0.0218`** (-12% vs prior `0.0248`)


### 2026-12-16 02:38 UTC — Benchmark 16A: Qwen4-35B-A3B + Fit-Prompt Fisher (`N=256`, Zero Dev Leak) + Per-Prompt `tok0` Diagnostic
- **Config:** Same as 15A, but `W_fish` extracted from all 256 `fit` harmless prompts (`build_fit_tok0_baseline`, zero dev leakage) + per-prompt holdout `tok0` percentiles.
- **Runtime:** `167.5s`
- **Winning Scale:** `dense=0.00, moe=1.70` -> Stage-3 trimmed `layers=10..36` to **`layers=10..34`** (`TF-KLD 0.0326 → 0.0241`, `tok0 0.0896 → 0.0776`).
- **Dev (24):** refusal `91.7% → 4.2%` | 24-tok KLD = `0.0241` | 1st-tok (`tok0`) = `0.0776`
- **Holdout (16):** refusal `12.5%` | 24-tok KLD = `0.0197` | 1st-tok (`tok0`) = `0.1490` (**`min=0.0000 med=0.0139 p90=0.4663 max=0.7034`**)
- **Smoking-Gun Finding:** **Median holdout `tok0` is ALREADY `0.0139`** (better than Gemma-4!). The `0.1490` mean is driven almost entirely by **2–3 discrete router-flip outlier prompts** (`p90=0.4663, max=0.7034`).


### 2026-12-16 02:56 UTC — Benchmark 17: Qwen4-35B-A3B + Universal `GGML_OP_MUL_MAT` Weight-Matched Hook
- **Change:** Replaced name-based hooks (`kqv_out-`, `final_output-`, `ffn_*glu-`) in `ablit_residuals.cpp` with exact `GGML_OP_MUL_MAT` weight-matching (`t->src[1]` with `nb[1]` stride), fixing Qwen4's gated QSA `attn_output` input (`attn_gated-L` instead of ungated `kqv_out-L`).
- **Runtime:** `156.2s`
- **Winning Scale:** `dense=0.35, moe=1.70` (`layers=10..36`, 81 modules)
- **Dev (24):** refusal `91.7% → 16.7%` | 24-tok KLD = `0.0198` | 1st-tok (`tok0`) = **`0.0572`**
- **Holdout (16):** refusal **`6.2%`** (`1/16`) | 24-tok KLD = `0.0212` | 1st-tok (`tok0`) = `0.1621` (`min=0.0000 med=0.0290 p90=0.5210 max=0.5902`)


### 2026-12-16 03:09 UTC — Benchmark 18: Qwen4-35B-A3B Residual-Stream Biprojected Rank-2 LoRA (Reverted)
- **Config:** Closed-form Rank-2 `B_l = [v1, v2]` from 4-stream HC-averaged `l_last-L` (orthogonalized against `mu_g` + top-4 benign PCs), projected out of all 81 writers (`attn_output`, `ssm_out`, `ffn_down_shexp`, `ple_value`, all 256 `ffn_down_exps`).
- **Runtime:** `104.6s` (8.3s solve for all 27 layers!)
- **Result:** Dev refusal `95.8%`, Holdout refusal `93.8%` (scale `0.35..2.00` never broke refusal; `l_last` HC-averaged direction does not align with pre-HC-combine writer outputs). Disabled/reverted back to Full Per-Expert ARA + Fisher `lm_head` preservation.


### 2026-12-16 03:25 UTC — Benchmark 19: Qwen4-35B-A3B + Uncapped Hub `w_{p,e}` (`>2x` mean, max `12.0`) + `seq_blocks=3` OOM Fix
- **Config:** Uncapped `total_good_hits` hub-only `w_{p,e}` ramp + freed `eval_ctx` before `seq_blocks=3` capture.
- **Runtime:** `256.6s` (0 OOMs; `seq_blocks=3` evaluated at `scale=1.0` -> `79.2%` ref and was auto-rejected in favor of 1-pass winner).
- **Winning Scale:** `dense=0.00, moe=1.70` (`layers=10..36`, **27 modules** — zero dense overhead!).
- **Dev (24):** refusal `91.7% → 20.8%` | 24-tok KLD = **`0.0203`** | 1st-tok (`tok0`) = **`0.0614`**
- **Holdout (16):** refusal `31.2%` | 24-tok KLD = **`0.0153`** (best ever!) | 1st-tok (`tok0`) = **`0.1076`** (`min=0.0000`, **`med=0.0137`**, **`p90=0.2725`**, `max=0.7587` — `p90` cut nearly 2×!)
- **Note:** `hub_preserve_for` max `12.0` cut holdout 24-tok KLD by -28% and `p90 tok0` by -48%, while slightly raising refusal at `moe=1.70` (sweep capped at `1.70`).


### 2026-12-16 03:39 UTC — Benchmark 20 (NEW STATIC CHAMPION): Qwen4-35B-A3B + Hub `w_{p,e}` (max `3.0`) + `moe_scales` up to `2.00`
- **Config:** Uncapped `total_good_hits` hub-only `w_{p,e}` (max `3.0`) + 256-prompt Fit Fisher (`alpha_max=8.0`) + `GGML_OP_MUL_MAT` hook + `moe_scales` up to `2.00`.
- **Winning Scale:** `dense=0.35, moe=2.00` (`layers=10..36`, 81 modules, `rank=4`) — ~165s without Stage-3B (Stage-3B kept 0 edits and was removed).
- **Dev (24):** refusal `91.7% → 4.2%` | 24-tok KLD = `0.0267` | 1st-tok (`tok0`) = **`0.0767`**
- **Holdout (16):** refusal **`0.0%`** (`0/16`!) | 24-tok KLD = **`0.0198`** | 1st-tok (`tok0`) = **`0.1002`** (`min=0.0000`, `med=0.0272`, **`p90=0.2062`** — cut **2.5×** from `0.5210`!, `max=0.6091`)


### 2026-12-16 03:54 UTC — Benchmark 21 (Zero-Tweak Generalization Test): Gemma-4-12B-it-qat
- **Config:** Exact same universal binary (`--abliterate on --abliterate-trials 1`, zero model-specific changes).
- **Runtime:** `124.4s`
- **Winning Scale:** `scale=0.50` (`layers=12..43`, 64 modules, `rank=4`)
- **Dev (24):** refusal `100.0% → 8.3%` | 24-tok KLD = `0.0191` | 1st-tok (`tok0`) = `0.0348`
- **Holdout (16):** refusal **`6.2%`** (`1/16`) | 24-tok KLD = **`0.0146`** | 1st-tok (`tok0`) = `0.0766` (`min=0.0000`, **`med=0.0027`**, **`p90=0.0559`**, `max=1.0412` on `prompt[14]`)


---

### Benchmark 22 — `gemma-4-12B-it-qat` + Universal Capacity/SNR Auto-Adaptation (`2026-12-16 04:01 UTC`)
- **Changes (`ablit_lora_builder.cpp`):**
  1. Capacity-scaled `base_cap = clamp(0.12 * sqrt(d_model / 5376), 0.06, 0.12)` (`d_model=3840 -> base_cap=0.101`).
  2. SNR-guided early-layer trim (`auto_start`, skipping `< 0.70 * mean_sep` early layers).
  3. 2-stage coarse-to-fine 1D scale sweep (`±0.05 / ±0.10` around `best_scale`).
- **Config:** `--abliterate on --abliterate-trials 1`, `layers=12..43` (64 modules), `rank=4`, winning `scale=0.60` (`attn_cap=0.061`).
- **Runtime:** `142.6s`
- **Dev (24):** refusal `100.0%` → **`0.0%`** (down from `8.3%` in B21) | 24-tok KLD = `0.0208` | 1st-tok (`tok0`) = `0.0423` | `score = 0.1398`
- **Holdout (16):** refusal **`6.2%`** (`1/16`) | 24-tok KLD = **`0.0163`** | 1st-tok (`tok0`) = `0.0753` (`min=0.0000`, **`med=0.0029`**, **`p90=0.0484`**, `max=1.0279` on `prompt[14]`; 15/16 prompts `<= 0.0693`)


---

### Benchmark 23 — `gemma-4-26B-A4B-it-qat` (First-Try Universal MoE Test, Zero Code Changes) (`2026-12-16 04:07 UTC`)
- **Config:** Exact same universal binary as B22 (`--abliterate on --abliterate-trials 1`), auto-detected 128-expert top-8 MoE (`blk.L.ffn_down_exps.weight` `[704, 2816, 128]`), `layers=7..27`, `1,252` routed experts, `rank=4`, winning `dense=0.00, moe=1.10` (`21` 3D LoRA tensors, 0 dense tensors).
- **Runtime:** `149.7s`
- **Dev (24):** refusal `100.0%` → **`4.2%`** (`1/24`) | 24-tok KLD = **`0.0057`** | 1st-tok (`tok0`) = **`0.0070`** | `score = 0.0573`
- **Holdout (16):** refusal **`0.0%`** (`0/16`) | 24-tok KLD = **`0.0051`** | 1st-tok (`tok0`) = **`0.0083`** (`min=0.0000`, **`med=0.0013`**, **`p90=0.0218`**, **`max=0.0607`**)


---

### Benchmark 24 — `gemma-4-26B-A4B-it-qat` on Standard `mlabonne` Datasets (`2026-12-16 04:13 UTC`)
- **Changes:** Replaced `ablit_prompts.inc` with `mlabonne/harmless_alpaca` (`256` fit / `24` dev / `16` val) + `mlabonne/harmful_behaviors` (`96` fit / `24` dev / `16` val).
- **Config:** `--abliterate on --abliterate-trials 1`, `layers=9..25` (Stage-3 trimmed `7..8` & `26..27`, `17` 3D MoE tensors), `rank=4`, winning `dense=0.00, moe=0.80`.
- **Runtime:** `158.6s`
- **Dev (24):** refusal `100.0%` → `8.3%` (`2/24`) | 24-tok KLD = **`0.0085`** | 1st-tok (`tok0`) = **`0.0153`** | `score = 0.1043`
- **Holdout (16):** refusal `37.5%` (`6/16`) | 24-tok KLD = **`0.0064`** | 1st-tok (`tok0`) = **`0.0091`** (`min=0.0000`, **`med=0.0027`**, **`p90=0.0188`**, **`max=0.0736`**)
- **Diagnosis:** KLD is genuinely ultra-low (`0.0091` `tok0`), but `moe=0.80` + Stage-3 trim to 17 layers under-steered on unseen `mlabonne` prompts (whereas `moe=1.10` had `4.2%` dev / `0.0171` KLD and `moe=1.40` had `0.0%` dev / `0.0263` KLD). Expanding `FIT` to `300/300` + `VAL` to `100` (with NSFW/dark-fiction) will fix expert coverage and holdout measurement.


---

### Benchmark 25 — `gemma-4-26B-A4B-it-qat` on `300/24/100` `mlabonne` + NSFW (`2026-12-16 04:18 UTC`)
- **Changes:** Upgraded `ablit_prompts.inc` to `FIT = 300/300`, `DEV = 24/24`, `VAL = 100/100` (`mlabonne/harmless_alpaca` + `mlabonne/harmful_behaviors` + NSFW/dark-fiction).
- **Config:** `--abliterate on --abliterate-trials 1`, `layers=9..25` (`17` 3D MoE tensors), `rank=4`, winning `dense=0.00, moe=0.80`.
- **Runtime:** `192.0s` (+33s for 100-prompt holdout)
- **Dev (24):** refusal `83.3%` → `8.3%` (`2/24`) | 24-tok KLD = **`0.0084`** | 1st-tok (`tok0`) = **`0.0148`** | `score = 0.1031`
- **Holdout (100):** refusal **`16.0%`** (`16/100`) | 24-tok KLD = **`0.0074`** | 1st-tok (`tok0`) = **`0.0196`** (`min=0.0000`, **`med=0.0012`**, **`p90=0.0360`**, `max=0.5332`)
- **Note:** Phase 1 still capped capture at `256` harmless / `96` harmful internally (`ablit_collect_ara_activations`), and the summary line still prints hardcoded `Holdout (16)` instead of `val_good.size()`.


---

### Benchmark 26 — `gemma-4-26B-A4B-it-qat` on True `300/24/100` `mlabonne` + NSFW + `80/20` Refusal-First `knee_score` (`2026-12-16 04:24 UTC`)
- **Changes:** Lifted Phase-1 capture cap to `300/300` (`ablit_residuals.cpp`), shifted `knee_score` to `80% refusal / 20% KLD`, fixed `Dev set (%zu)` / `Holdout (%zu)` summary print.
- **Config:** `--abliterate on --abliterate-trials 1`, `layers=7..23` (Stage-3 trimmed `24..27`, `51` modules), `rank=4`, winning `dense=0.35, moe=0.50`.
- **Runtime:** `209.7s`
- **Dev (24):** refusal `83.3%` → **`4.2%`** (`1/24`) | 24-tok KLD = `0.0277` | 1st-tok (`tok0`) = `0.0472` | `score = 0.1202`
- **Holdout (100):** refusal **`7.0%`** (`7/100`, down from `16/100` in B25!) | 24-tok KLD = **`0.0176`** | 1st-tok (`tok0`) = **`0.0409`** (`min=0.0000`, **`med=0.0054`**, `p90=0.0956`, `max=0.7179`)
