#pragma once

#include "ablit_params.h"
#include "llama.h"

#include <string>

// Ensures a Heretic-faithful .lora.gguf exists for `model`:
// - If params.file is non-empty, returns params.file directly.
// - Checks disk cache (<cache_dir>/<model_stem>.heretic.<hash>.lora.gguf).
// - On cache miss, runs batched residual capture + 1-tensor-at-a-time streaming
//   MPOA / Projected Abliteration LoRA construction in System RAM and writes the .lora.gguf.
bool ablit_ensure_lora_gguf(
        llama_model * model,
        const std::string & model_path,
        const common_abliteration_params & params,
        std::string & out_lora_path,
        std::string & out_error);
