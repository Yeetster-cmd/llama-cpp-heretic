#pragma once

#include "ablit_params.h"
#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

struct ablit_module_io {
    int64_t d_in = 0;
    int     n_good = 0;
    int     n_bad  = 0;
    std::vector<float> X_good; // [n_good, d_in] row-major
    std::vector<float> X_bad;  // [n_bad,  d_in] row-major
};

struct ablit_ara_activations {
    std::vector<ablit_module_io> attn_in; // per layer: input to blk.{il}.attn_output.weight (kqv_out-{il})
    std::vector<ablit_module_io> ffn_in;  // per layer: input to blk.{il}.ffn_down.weight (ffn_*glu / ffn_gate_par)
};

// Collect per-layer module inputs directly on the loaded quantized llama_model via cb_eval.
bool ablit_collect_ara_activations(
    llama_model * model,
    const common_abliteration_params & params,
    const std::vector<std::string> & good_prompts,
    const std::vector<std::string> & bad_prompts,
    int layer_start,
    int layer_end,
    ablit_ara_activations & out_acts);
