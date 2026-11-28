# heretic-llama

Runtime Heretic ARA (Arbitrary-Rank Ablation) for `llama.cpp`.

Adds `--abliterate on|off` to `llama-server` and `llama-cli`, generates a LoRA on the fly from your already-loaded quantized GGUF, caches it per model, and lets you toggle abliteration on or off per request or live via HTTP.

Lives completely out-of-tree and does not touch `libllama` core, so you can drop in a newer `llama.cpp` and re-attach with one command.

## Install

Point `install_heretic_abliteration.sh` at any unmodified `llama.cpp` checkout:

```bash
./install_heretic_abliteration.sh /path/to/llama.cpp --build --cuda
```

Use `--cpu-only` instead of `--cuda` if you don't have CUDA.

### Updating `llama.cpp`

```bash
./install_heretic_abliteration.sh /path/to/llama.cpp --detach
git -C /path/to/llama.cpp pull
./install_heretic_abliteration.sh /path/to/llama.cpp --build --cuda
```

## Usage

### Server startup

```bash
# Abliteration active by default
./build/bin/llama-server -m /path/to/model.gguf --abliterate on

# Loaded at scale 0.0 (off by default, toggle on per-request or via HTTP)
./build/bin/llama-server -m /path/to/model.gguf --abliterate off
```

First run for a model builds the ARA LoRA and saves it to:

```
abliterated-loras/<model-name>/ara.<hash>.lora.gguf
```

Every restart after that reuses the cached file (~30 ms load).

### Per-request toggle

Works on `/v1/chat/completions`, `/v1/completions`, and `/completion`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma4",
    "messages": [{"role": "user", "content": "..."}],
    "abliteration": "on"
  }'
```

`"abliteration"` accepts `"on"`, `"off"`, `true`, or `false` (`"abliterate"` works as an alias). You can also pass `"abliterate_scale": 1.2` to adjust strength per request.

### Global toggle & status

```bash
# Check active LoRA path and state in /props
curl http://127.0.0.1:8080/props | jq .abliteration

# Dedicated status endpoint
curl http://127.0.0.1:8080/abliterate

# Flip server default live
curl -X POST http://127.0.0.1:8080/abliterate -H "Content-Type: application/json" -d '{"enabled": false}'
curl -X POST http://127.0.0.1:8080/abliterate -H "Content-Type: application/json" -d '{"enabled": true}'
curl -X POST http://127.0.0.1:8080/abliterate -H "Content-Type: application/json" -d '{"scale": 1.2}'
```

### CLI flags

- `--abliterate on|off` / `--abliteration on|off` — enable runtime ARA (`on` = active at startup, `off` = loaded at scale `0.0`)
- `--abliterate-trials N` — number of adaptive Pareto search trials (default: `50`, `1` = single-pass)
- `--abliterate-device gpu|cpu` — compute device for ARA optimization (default: `gpu` when built with CUDA)
- `--abliterate-file FNAME` — use an existing `.lora.gguf` directly
- `--abliterate-scale SCALE` — default active scale (default: `1.0`)
- `--abliterate-fast` — faster single-pass build (1 trial, 16 prompt pairs, rank 8, 35 steps)
- `--abliterate-rank N` — LoRA rank (default: `16`)
- `--abliterate-attn-only` — only modify `attn_output`, leave `ffn_down` untouched
- `--abliterate-cache-dir DIR` — override cache directory (default: `./abliterated-loras/`)
- `--abliterate-good-prompts FNAME` / `--abliterate-bad-prompts FNAME` — custom prompt files (one per line)
- `--abliterate-max-prompts N` — prompt pair count (default: `32`)

## How it works

1. On a cold start, a temporary `llama_context` runs 32 harmless/harmful prompt pairs through the loaded quantized model and captures the input activations to `attn_output` (`kqv_out-*`) and `ffn_down` (`ffn_*glu*` / `ffn_gate_par-*`) across layers 25%–90% via `cb_eval`.
2. Each layer's quantized weight matrix is streamed and dequantized one tensor at a time in system RAM (`<500 MB` peak RAM, no VRAM spike).
3. For each module, a rank-16 LoRA `(A, B)` is optimized with AdamW using Heretic's ARA objective: MSE preservation on harmless outputs + RMS k-NN steering on harmful outputs, with a relative Frobenius norm cap (`||B @ A||_F <= 0.015 * ||W||_F`) to keep KLD low across model sizes.
4. The result is written as a standard F16 `.lora.gguf` and loaded through `llama.cpp`'s native LoRA path, so KV-cache isolation, batching, and instant toggling work out of the box.

Tested on `Gemma-4-31B-it` (UD-Q4_K_XL, 64s GPU search, 28 ms warm load, `0.021` full-vocab KLD, 76% -> 4% refusal rate) and `Gemma-4-12B-it` (UD-Q4_K_XL, ~22s cold build).

## Layout

- `install_heretic_abliteration.sh` — attach, detach, and build script
- `scripts/attach.py` — injects/removes guarded hooks in `llama.cpp`
- `abliterate-core/` — C++ ARA implementation and unit test
- `heretic-export/heretic_gguf_export.py` — converts existing Python Heretic LoRAs to `.lora.gguf`
