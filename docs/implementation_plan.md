# Plug-and-Play Runtime Abliteration in `llama.cpp` Server (Faithful Heretic Method)

## Goal Description

Enable seamless **runtime abliteration** in `llama-server` via `--abliterate` so users can load a single unmodified quantized GGUF model and toggle abliteration ON/OFF (or adjust strength) at startup, globally via HTTP, or **per-request**—using **Heretic's exact abliteration math** and staying **maximally plug-and-play** when dropping in new `llama.cpp` versions.

Everything lives in a new isolated directory **`Z:\AI\heretic-llama\`**, leaving `Z:\AI\heretic` and `Z:\AI\llama.cpp` untouched.

### Key Architectural Insight (Verified Against `heretic` & `llama.cpp`)

Heretic (`src/heretic/modifiers/abliteration.py` & `ara.py`) does **not** project out activations at `l_out` (`build_cvec`). Instead, Heretic:
1. Captures per-layer **last-token residual means** on `good_prompts` and `bad_prompts` (with optional symmetric winsorization, accumulated in FP64 on CPU).
2. Computes **Projected Refusal Directions**:
   $$r_l = \text{normalize}(\mu_{\text{bad}, l} - \mu_{\text{good}, l}), \quad g_l = \text{normalize}(\mu_{\text{good}, l}), \quad r_l \leftarrow \text{normalize}\big(r_l - (r_l \cdot g_l) g_l\big)$$
3. Computes **component-specific weight-space LoRA deltas** on `attn.o_proj` (`blk.{il}.attn_output.weight`) and `mlp.down_proj` (`blk.{il}.ffn_down.weight`) with **separate** weight distributions (often keeping MLP ablation low or zero to preserve intelligence):
   - **Projected Abliteration (`RowNormalization.NONE` / `PRE`)**: Exact rank-1 LoRA (`lora_A = v^T W`, `lora_B = -w * v` or `W_row_norms * (-w * v)`).
   - **MPOA (`RowNormalization.FULL`, Heretic's default)**: Row-normalizes $W$, applies directional ablation, renormalizes rows back to original `W_row_norms`, computes $\Delta W = W' - W_{\text{orig}}$, and extracts a **rank-3 LoRA** via randomized truncated SVD (`U * sqrt(S)`, `sqrt(S) * V^T`).
   - **ARA (`ara.py`)**: Rank-50 LoRA exported directly from Heretic.
4. **Every one of these outputs is a 100% standard `llama.cpp` `.lora.gguf`!**

Because `llama.cpp` **already** natively supports runtime LoRAs (`llama_adapter_lora`, `build_lora_mm`, `build_lora_mm_id` for MoE, per-slot LoRA batching in `server_slot::can_batch_with`, KV prompt-cache isolation by `slot.prompt.lora`, `POST /lora-adapters`, and per-request `"lora"`):
- **ZERO changes to `libllama` core** (`include/llama.h`, `llama-adapter.*`, `llama-context.*`, `llama-graph.*` stay **100% untouched**!).
- **Only ~25 lines of plug-and-play hooks** across 3 `common`/`server` files to wire `--abliterate`, `GET/POST /abliterate`, and per-request `"abliterate"` / `"abliterate_scale"`!

---

## Two Plug-and-Play Tiers

| Tier | What You Need | What Works | How to Upgrade `llama.cpp` |
|---|---|---|---|
| **Tier 1: Thin-Hook Native (`--abliterate` inside `llama-server`)** | Any `llama.cpp` source tree + `scripts/attach.py` (~25 lines in 3 files, 0 `libllama` edits) | `--abliterate` (auto-compute & cache Heretic MPOA/Projected `.lora.gguf`), `--abliterate-file`, `GET/POST /abliterate`, per-request `"abliterate"` / `"abliterate_scale"` | Drop in new `llama.cpp` → `python scripts/attach.py` → rebuild |
| **Tier 2: Zero-Patch Stock Binary** | Any prebuilt stock `llama-server.exe` (no recompile!) + standalone `llama-abliterate` / `heretic_llama_proxy.py` | Pre-generates `<model>.heretic.lora.gguf` and wraps stock `llama-server.exe` with `--lora-init-without-apply`, translating `--abliterate`, `GET/POST /abliterate`, and per-request `"abliterate"` to native `/lora-adapters` + `"lora"` | Drop in new `llama-server.exe` → run immediately |

---

## Directory Layout (`Z:\AI\heretic-llama\`)

```text
Z:\AI\heretic-llama\
├── abliterate-core\                  # Out-of-tree C++17 library (95%+ of all code)
│   ├── CMakeLists.txt                # Builds libheretic-abliterate, llama-abliterate CLI, & tests
│   ├── include\
│   │   ├── ablit_residuals.h         # Batched cb_eval last-token residual collector (FP64 streaming)
│   │   ├── ablit_math.h              # Projected directions, winsorization, MPOA rank-3 SVD, rank-1 LoRA
│   │   ├── ablit_lora_builder.h      # 1-tensor-at-a-time streaming GGUF LoRA generator + cache
│   │   ├── ablit_cli.h               # common_abliteration_params + arg registration
│   │   └── ablit_server.h            # Server state, GET/POST /abliterate, per-request JSON -> LoRA idx
│   ├── src\
│   │   ├── ablit_residuals.cpp
│   │   ├── ablit_math.cpp
│   │   ├── ablit_lora_builder.cpp
│   │   ├── ablit_cli.cpp
│   │   ├── ablit_server.cpp
│   │   ├── ablit_prompts.inc         # Curated default harmless/harmful prompt pairs
│   │   └── main_cli.cpp              # Standalone `llama-abliterate` binary (for Tier 2 / offline use)
│   └── tests\
│       └── test_abliteration.cpp     # Unit tests comparing math directly against Heretic's abliteration.py
├── docs\
│   ├── implementation_plan.md        # This plan
│   └── fast_low_vram_plan.md         # Companion speed, low-VRAM & fast-toggle plan
├── heretic-export\
│   └── heretic_gguf_export.py        # Exports Heretic PEFT LoRA (ARA / MPOA) -> .lora.gguf
├── proxy\
│   └── heretic_llama_proxy.py        # Tier 2 zero-patch wrapper for stock llama-server.exe
├── prompts\
│   ├── good_prompts.txt
│   └── bad_prompts.txt
├── scripts\
│   ├── attach.py                     # Semantic-anchor attacher (--check / --attach / --detach)
│   ├── build.ps1
│   └── verify_e2e.py                 # End-to-end verification (supports testing against 192.168.0.113:8080 too)
└── llama.cpp\                        # Local clone of Z:\AI\llama.cpp (replaceable with any newer version)
```

---

## Exact Faithfulness to Heretic (`abliteration.py` → `abliterate-core`)

Every step mirrors `Z:\AI\heretic\src\heretic\modifiers\abliteration.py` and `model.py`:

1. **Residual Extraction (`ablit_residuals.cpp` ↔ `model.py:679-800`)**:
   - Format prompts with the model's chat template (`add_generation_prompt = true`, optional `response_prefix`).
   - Run prefill and hook `cb_eval` on `l_out-{il}` at the **last prompt token position** (`row = last_tok_idx`).
   - Apply optional symmetric winsorization (`winsorization_quantile < 1.0`) per prompt vector before accumulating in **FP64** on CPU.
   - Compute `good_means[il]` and `bad_means[il]` in FP32.
2. **Projected Refusal Directions (`ablit_math.cpp` ↔ `abliteration.py:187-215`)**:
   - `r[il] = normalize(bad_means[il] - good_means[il])`
   - If `orthogonalize_direction` (default `true`):
     `g[il] = normalize(good_means[il])`
     `r[il] = normalize(r[il] - dot(r[il], g[il]) * g[il])`
   - Supports both `direction_scope = "per_layer"` and `"global"` (`direction_index` with `lerp` + renormalize, exact match to `abliteration.py:318-326`).
3. **Separate Per-Component Weight Kernels (`abliteration.py:258-352`)**:
   - Independent `WeightDistribution` (`max_weight`, `max_weight_position`, `min_weight`, `min_weight_distance`) for:
     - **`attn.o_proj`** (`blk.{il}.attn_output.weight`, `blk.{il}.ssm_out.weight`): default `max_weight = 1.0`, `max_weight_position = 0.75 * last_layer`, `min_weight = 0.2`, `min_weight_distance = 0.4 * last_layer`.
     - **`mlp.down_proj`** (`blk.{il}.ffn_down.weight`, `blk.{il}.ffn_down_shexp.weight`): default `max_weight = 0.5` (or `0.0` with `--abliterate-attn-only`, matching Heretic issue #202!).
   - Also accepts a Heretic `reproduce.json` (`--abliterate-heretic-params reproduce.json`) to directly reuse Optuna-discovered `direction_index` and `weight_distributions`!
4. **Weight-Space LoRA Computation (`ablit_lora_builder.cpp` ↔ `abliteration.py:384-460`)**:
   - Processes **one tensor at a time** from the GGUF file (dequantized on-the-fly in System RAM via `ggml_get_type_traits(type)->to_float`—see `fast_low_vram_plan.md` for memory details):
   - **`--abliterate-norm none`** (rank-1): `lora_A = v^T W` (`[d_in, 1]`), `lora_B = -w * v` (`[1, d_out]`).
   - **`--abliterate-norm pre`** (rank-1): row-normalize `W` first, then `lora_B = W_row_norms * (-w * v)`.
   - **`--abliterate-norm full` (MPOA, Heretic default, rank-3)**:
     1. `W_row_norms = norm(W, row)`, `W_hat = W / W_row_norms`
     2. `W_mod = normalize_rows(W_hat + (-w * v) @ (v^T W_hat)) * W_row_norms`
     3. `Delta = W_mod - W`
     4. Randomized truncated SVD (`r = 3`, `q = 2*r + 4 = 10`, `niter = 6`, deterministic seed—exact match to `torch.svd_lowrank` in `abliteration.py:440-452`): `lora_B = U * sqrt(S)`, `lora_A = sqrt(S) * V^T`.
   - Writes standard `llama.cpp` `.lora.gguf` (`general.type = "adapter"`, `adapter.type = "lora"`, `adapter.lora.alpha = r`, tensors `<name>.lora_a` `[d_in, r]` and `<name>.lora_b` `[r, d_out]` in F16/BF16).

---

## Minimal Hook Footprint in `llama.cpp` (~25 Lines Across 4 Files, 0 `libllama` Edits!)

| # | `llama.cpp` File | Semantic Anchor | Hook Size | What It Does |
|---|---|---|---|---|
| 1 | `CMakeLists.txt` | `add_subdirectory(common)` | +3 lines | Links out-of-tree `abliterate-core` when `-DHERETIC_ABLITERATE_DIR=...` is passed |
| 2 | `common/common.h` & `common/arg.cpp` | `lora_init_without_apply` | +6 lines | Embeds `common_abliteration_params` + calls `ablit_register_args(...)` |
| 3 | `tools/server/server-task.h` & `.cpp` | `params.lora` | +6 lines | Parses `"abliterate"` / `"abliterate_scale"` into `task.params.abliterate_scale` |
| 4 | `tools/server/server.cpp` & `server-context.cpp` | `post_lora_adapters` / `get_task_lora` / `load_model` | +12 lines | Loads/builds `.lora.gguf` as `abliterate_lora_idx`, registers `GET/POST /abliterate`, and injects `{ abliterate_lora_idx: scale }` into `get_task_lora(task)` |

---

## CLI & HTTP API

### CLI Flags
- `--abliterate` — Enable runtime abliteration (auto-compute & cache Heretic `.lora.gguf` on-the-fly)
- `--abliterate-file FNAME` — Use an existing Heretic `.lora.gguf` (ARA or MPOA)
- `--abliterate-heretic-params FILE` — Optional Heretic `reproduce.json` to apply Optuna-tuned `direction_index` & `weight_distributions`
- `--abliterate-scale FLOAT` — Default strength (default `1.0`)
- `--abliterate-init-without-apply` — Load/cache at startup with initial scale `0.0` (opt-in per-request or via `POST /abliterate`)
- `--abliterate-norm full|pre|none` — Row normalization mode (default `full` = MPOA rank-3; `pre`/`none` = rank-1)
- `--abliterate-rank N` — SVD rank for `full` (MPOA) mode (default `3`)
- `--abliterate-attn-only` — Only ablate `attn_output` (leave `ffn_down` untouched)
- `--abliterate-fast` / `--abliterate-max-prompts N` / `--abliterate-lazy` — Speed & startup controls (see `fast_low_vram_plan.md`)

### HTTP Endpoints
- `GET /abliterate` → `{"available": true, "enabled": true, "scale": 1.0, "lora_id": 0, "norm": "full", "rank": 3, "source": "..."}`
- `POST /abliterate` → `{"enabled": false}` or `{"scale": 1.2}`
- Per-request on `/v1/chat/completions`, `/v1/completions`, `/completion`:
  - `"abliterate": true | false`
  - `"abliterate_scale": 0.0..2.0`

---

## Verification Plan

1. **Mathematical Parity Test (`test_abliteration.cpp` + Python cross-check)**:
   - Compare C++ `ablit_math` output (`residual_directions`, `lora_A`, `lora_B` for `none`, `pre`, and `full`/MPOA) against `Z:\AI\heretic\src\heretic\modifiers\abliteration.py` on identical synthetic weights & residuals → assert relative error `< 1e-4`.
2. **Plug-and-Play Attach/Detach Verification**:
   - `attach.py --check` → `--attach` → `--detach` → `git status` clean → `--attach` → build `llama-server` + `llama-abliterate`.
3. **End-to-End Server Verification (`verify_e2e.py`)**:
   - Test cold on-the-fly `.lora.gguf` build + warm cache load (<50 ms), `GET/POST /abliterate`, concurrent per-request `"abliterate": true` vs `false` with zero KV bleed, and Tier 2 zero-patch proxy against a stock `llama-server` (including compatibility check against `http://192.168.0.113:8080/v1` when ready).
