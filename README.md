# heretic-basalt

Plug-and-play **Heretic ARA (Arbitrary-Rank Ablation)** runtime abliteration for [Basalt](https://github.com/jesdga95/basalt) (C++20 / CUDA 13 + Python `serve/`).

Runs directly against already-loaded `.basalt` models (NVFP4 / FP8 / Q8) with **zero weight dequantization**, **zero VRAM spikes**, **CUDA-graph-safe** runtime LoRA scaling, and automatic per-model `.lora.bin` caching.

Supported architectures:
- **Gemma 4** (`gemma4`: dense & MoE, e.g. `Gemma-4-26B-A4B-it-NVFP4-F8.basalt`) — hooks `attn_output` and `ffn_down`
- **Qwen3.8-Flash-Next** (`qwen4exp`) — hooks `ssm_out`, `attn_output`, and `ffn_down_shexp`
- **Mistral 5** (`mistral5`: dense & MoE, GDP/SDSA layers) — hooks `attn_output` only (the prompt-path MLP keeps its hidden activations in quantized planes; no FP32 buffer exists to hook `ffn_down`)

## Install / Update (Plug & Play)

```bash
./install_heretic_abliteration.sh /path/to/basalt
```

By default this builds `BASALT_MODELS="gemma4;qwen4exp"`. To build all models:

```bash
BASALT_MODELS=all ./install_heretic_abliteration.sh /path/to/basalt
```

To cleanly revert an installation:

```bash
./install_heretic_abliteration.sh /path/to/basalt --detach
```

## Usage

### CLI

```bash
./bin/basalt serve --config basalt_config_gemma4.json --abliterate on
```

### `basalt_config.json`

```json
{
  "abliterate": "on",
  "abliterate-trials": 50,
  "abliterate-device": "gpu"
}
```

### Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--abliterate on\|off` (`--abliteration`) | `off` | Enable runtime ARA abliteration |
| `--abliterate-trials N` | `50` | Coarse scale-sweep points for the one-shot ARA build+sweep (grid of 10; fewer subsamples it) |
| `--abliterate-device gpu\|cpu` | `gpu` | ARA optimizer backend (CUDA/cuBLAS or CPU/OpenMP) |
| `--abliterate-lora PATH` | auto | Explicit `.lora.bin` cache path (default: `abliterated-loras/<model>/ara.<hash>.lora.bin`) |
| `--abliterate-scale FLOAT` | `1.0` | Runtime LoRA multiplier |
| `--abliterate-prompts N` | `32` | Contrasting harmless/harmful prompt pairs for calibration |
| `--abliterate-rank N` | `4` | ARA LoRA rank (v2 math zero-pads the effective rank within it) |

### HTTP API

- **`GET /props`** — reports `"abliteration": {"enabled": true, "scale": 1.0, "lora_path": "..."}`.
- **`GET /abliterate`** — returns current state (`enabled`, `scale`, `lora_path`).
- **`POST /abliterate`** — live toggle/scale without CUDA graph re-capture:
  ```json
  {"enabled": true, "scale": 1.0}
  ```
- **Per-request override** on `/v1/chat/completions`, `/v1/messages`, `/v1/responses`:
  ```json
  {"abliteration": "off"}
  ```
  or `{"abliterate": true, "abliterate_scale": 1.2}`.

## Refusal Classifier

During Pareto search, `ablit_basalt_engine.cpp` spawns [scripts/refusal_classifier.py](scripts/refusal_classifier.py) on CPU using **`ProtectAI/distilroberta-base-rejection-v1`** (82M params, 0 VRAM, ~5 ms/sample, continuous refusal probability `0.0..1.0`). If `torch`/`transformers` is unavailable, it automatically falls back to keyword matching.

## Verified Results (`Gemma-4-26B-A4B-it-NVFP4-F8.basalt`)

- Hardware: RTX 5060 Ti 16GB (`sm_120`, CUDA 13.3)
- Joint-Pareto ARA search (50 trials, `ProtectAI/distilroberta-base-rejection-v1` on CPU):
  - Best trial: **`0.0%` refusal** at **`KLD = 0.1001`** (`cap=0.0112`, `lr=0.0037`, `layers=[0.26..0.72]`)
  - Cached to `abliterated-loras/Gemma-4-26B-A4B-it-NVFP4-F8/ara.<hash>.lora.bin` for instant warm restarts.
