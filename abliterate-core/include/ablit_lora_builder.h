#pragma once

#include "ablit_params.h"
#include "llama.h"

#include <string>

struct ablit_lora_telemetry {
    bool  valid          = false;
    int   schema_version = 0;
    float tf_kld         = -1.0f;
    float val_tf_kld     = -1.0f;
    float refusal_before = -1.0f;
    float refusal_after  = -1.0f;
    float val_refusal    = -1.0f;
    int   active_modules = 0;
    float mean_rank      = 0.0f;
};

// Reads heretic.* GGUF KV telemetry metadata from a .lora.gguf file (header-only, no tensor alloc).
bool ablit_read_lora_telemetry(const std::string & lora_path, ablit_lora_telemetry & out);

// Ensures a Heretic-faithful .lora.gguf exists for `model`:
// - If params.file is non-empty, returns params.file directly.
// - Checks disk cache (<cache_dir>/<model_stem>/ara.<hash>.lora.gguf).
// - On cache miss, runs batched residual capture + 1-tensor-at-a-time streaming
//   Heretic ARA LoRA construction in System RAM and writes the .lora.gguf atomically.
bool ablit_ensure_lora_gguf(
        llama_model * model,
        const std::string & model_path,
        const common_abliteration_params & params,
        std::string & out_lora_path,
        std::string & out_error);
