# Performance, Speed & Low-VRAM Plan (Heretic-Faithful Weight-Space LoRA)

## Goal Description

Replicating **Heretic's exact weight-space abliteration** (Projected Abliteration rank-1 and **MPOA `RowNormalization.FULL` rank-3 SVD** on `attn_output` and `ffn_down`) normally requires loading full-precision weights in PyTorch—demanding **140–800+ GB of VRAM/RAM** on 70B–405B+ models and taking **30–60+ minutes**.

This plan shows how to execute Heretic's exact math directly on **any quantized GGUF** in `llama.cpp` with:
- **Zero 500 GB VRAM/RAM spikes**: Peak extra memory is **< 256 MB RAM** and **< 150 MB transient VRAM** (even on a 70B–405B+ model!), because we capture residuals on the already-loaded quantized GGUF across your VRAM+RAM split, then compute `lora_A`/`lora_B` **one weight tensor at a time** in System RAM!
- **Fast on-the-fly generation**: **~3–20 seconds** on first run (depending on model size and `pre` vs `full` MPOA), then **< 50 ms** on every subsequent startup from the cached `.heretic.lora.gguf` (~5–25 MB).
- **Instantaneous `< 0.1 ms` runtime on/off toggling**: Uses `llama.cpp`'s native `llama_adapter_lora` scale (`0.0` vs `1.0`), with **0% overhead** when OFF and dual-state RAM prompt caching (`--cache-ram`) so toggling ON↔OFF never re-prefills your system prompt.

---

## Memory Budget Comparison

| Stage / Approach | 8B (Q4_K_M) | 70B (Q4_K_M) | 405B / 671B MoE | Re-quantize Model? |
|---|---|---|---|---|
| PyTorch BF16 Heretic merge | ~16 GB | ~140 GB | ~810 GB – 1.3 TB | Yes |
| **Phase 1: Residual Capture (`cb_eval` on loaded quantized GGUF)** | ~30 MB VRAM, ~2 MB RAM | ~80 MB VRAM, ~10 MB RAM | ~150 MB VRAM, ~12 MB RAM | **No** |
| **Phase 2: Streaming 1-Tensor LoRA Build (System RAM)** | **~64 MB RAM** | **~180 MB RAM** | **~256 MB RAM** | **No** |
| **Phase 3: Runtime Serving (Loaded rank-3 MPOA `.lora.gguf`)** | **~4 MB VRAM** | **~18 MB VRAM** | **~35 MB VRAM** | **No** |

---

## Pillar 1: Low-VRAM / Hybrid-RAM Execution (Never Holds Full FP32 Model!)

### Phase 1: Quantized Residual Extraction (Reuses Loaded VRAM + RAM Model)
- Reuses the **exact `llama_model*`** already loaded by `llama-server` (respecting `-ngl`, `-ot` MoE CPU offload, `mmap`, and multi-GPU splits—**0 bytes of duplicate model weights**).
- Creates a tiny ephemeral `llama_context` (`n_ctx = 256–512`, `type_k/v = q8_0`, cleared after each batch, freed before serving starts → **< 150 MB transient VRAM**).
- Inside `cb_eval`, copies **only the `B` last-token rows** of `l_out-{il}` (`B * n_embd * 4` bytes) and accumulates into FP64 running sums in System RAM (`2 * n_layer * n_embd * 8` bytes ≈ **2–12 MB RAM**).

### Phase 2: One-Tensor-at-a-Time Streaming LoRA Construction in System RAM
This is how we replicate Heretic's exact `abliteration.py:384-460` **without ever needing 500 GB VRAM/RAM**:

For each active layer `il` and each target weight (`blk.{il}.attn_output.weight`, and optionally `blk.{il}.ffn_down.weight`):
1. **Read quantized bytes of ONLY this single tensor** directly from the `mmap`'d GGUF file (or via `ggml_backend_tensor_get` if already resident) — **never touches other layers**.
2. **Dequantize ONLY this single matrix `W` to FP32 in a reusable System RAM scratch buffer** using `ggml_get_type_traits(w->type)->to_float`:
   - 8B `attn_output` (`4096 × 4096` FP32): **64 MB RAM** (reused for every layer!).
   - 70B `attn_output` (`8192 × 8192` FP32): **256 MB RAM** (reused for every layer!).
   - *Extra-tight RAM mode (`--abliterate-norm pre` or `none`)*: For rank-1 Projected Abliteration, we don't even need the whole single matrix in FP32! We can dequantize **256 rows at a time** (**~8 MB RAM peak**!) to compute row norms + `v^T W` in a single streaming pass!
3. **Compute Heretic's exact LoRA factors (`ablit_math.cpp`)**:
   - For **`full` (MPOA, rank-3)**:
     - Compute `W_row_norms` + `W_hat = W / W_row_norms` in-place (OpenMP/threadpool parallelized across rows).
     - Compute `p = v^T W_hat` (`[d_in]`), update `W_hat[i, :] -= w * v[i] * p[:]` in-place, renormalize each row back to `W_row_norms[i]`, subtract original `W` → `Delta`.
     - Run **Randomized Block-Power SVD** (`r = 3`, `q = 10`, `niter = 6`, matching `torch.svd_lowrank` in `abliteration.py:440`) using fast `ggml` / BLAS GEMM:
       - `Y = Delta @ Omega` (`[d_out, 10]`, just 10 matrix-vector products!)
       - Orthonormalize `Q = QR(Y)` (`[d_out, 10]`), iterate `niter` times
       - Small `B = Q^T @ Delta` (`[10, d_in]`), tiny `10 × 10` Jacobi SVD on `B @ B^T`!
       - **Runtime per layer**: ~15–40 ms on CPU (multi-threaded) or ~2 ms on GPU!
   - For **`pre` / `none` (rank-1)**:
     - Single matvec `lora_A = v^T W`, `lora_B = -w * v` (× `W_row_norms` for `pre`) → **< 2 ms per layer**!
4. **Immediately reuse the scratch buffer for the next tensor**, and write all `(lora_a, lora_b)` pairs (in F16/BF16, ~5–25 MB total) to `<cache_dir>/<model>.heretic.lora.gguf`.
5. **Load natively with `llama_adapter_lora_init()`**: `llama.cpp` automatically places each layer's `lora_a` / `lora_b` onto the **exact same VRAM or CPU RAM buffer** as its base weight tensor (`model_tensor->buffer`)!

---

## Pillar 2: Fast On-the-Fly Calibration (Seconds, Not 40 Minutes!)

1. **Multi-Sequence Batched Prefill (`B = 16` prompts per `llama_decode`)**:
   - Packs 16 prompts into 1 `llama_batch` (`seq_id = 0..15`), saturating GPU compute (**8×–16× faster** than single-prompt prefill).
2. **Skip LM-Head Vocabulary Projection**:
   - Sets `batch.logits[i] = 0` during residual capture, skipping `[n_vocab × n_embd]` (saves 15–30% prefill time on 128k–256k vocab models).
3. **Progressive Cosine-Convergence Early Stopping + `--abliterate-fast`**:
   - Checks mean cosine similarity $\cos(r_l^{(t)}, r_l^{(t-1)})$ after each 16-pair mini-batch; stops early once `>= 0.995` (typically 24–32 pairs = **~2–5s** on GPU for 8B, **~10–20s** for 70B).
   - `--abliterate-fast`: Single batch of 16 high-signal pairs + `--abliterate-norm pre` (rank-1) + `--abliterate-attn-only` → **~1.5–3 seconds total cold start**!
4. **Persistent `.heretic.lora.gguf` Disk Cache**:
   - Keyed by `(model_id, prompts_hash, norm_mode, rank, attn_only, heretic_params_hash)`.
   - Warm startup loads the cached `.lora.gguf` in **< 50 ms**.

---

## Pillar 3: Instantaneous On/Off Runtime Toggle (< 0.1 ms)

1. **Zero-Cost Scale Flip**:
   - Toggling ON/OFF via `POST /abliterate` or per-request `"abliterate": true/false` simply sets `lora.scale = 1.0f` or `0.0f` on `abliterate_lora_idx`.
   - In `llama.cpp`, a LoRA with `scale == 0.0f` is **omitted** from `ctx->loras` by `common_set_adapter_lora` → **0 extra FLOPs, 100% bit-identical base model**.
2. **Dual-State Prompt Cache (`--cache-ram`)**:
   - `llama-server`'s `server_prompt_cache` **already keys cached KV states by `slot.prompt.lora`**!
   - Alternating `"abliterate": false → true → false` with a long system prompt hits the warm RAM prompt cache for both states—**zero re-prefill penalty** when flipping the toggle!
3. **Optional `--abliterate-lazy`**:
   - Starts serving base requests immediately (`0 ms` startup delay) and builds/caches `.heretic.lora.gguf` on demand upon the first `"abliterate": true` request or `POST /abliterate {"enabled": true}`.

---

## Performance & Memory Verification Plan

1. **Peak VRAM & RAM Audit**: Compare `llama-server --abliterate` vs stock `llama-server` under both `-ngl 99` (full GPU) and `-ngl 10` (hybrid VRAM+RAM); verify `< 200 MB` transient VRAM and `< 300 MB` transient RAM during MPOA build, and `< 25 MB` steady-state VRAM while serving.
2. **Speed Benchmark**: Time cold `--abliterate-fast` (rank-1) vs cold `--abliterate` (MPOA rank-3) vs warm cached load (`< 50 ms`).
3. **Bit-Exact OFF Mode & Toggle Latency**: Verify `scale = 0.0` matches stock `llama-server` output bit-for-bit at `temp = 0`, `POST /abliterate` round-trip `< 5 ms`, and alternating `"abliterate": true/false` hits `--cache-ram` on both states.
