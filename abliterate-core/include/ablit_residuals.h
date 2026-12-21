#pragma once

#include "ablit_params.h"
#include "llama.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct ablit_module_io {
    int64_t d_in = 0;
    int     n_good = 0;
    int     n_bad  = 0;
    int     n_good_boundary = 0; // turn-boundary harmless hits (for MoE routing frequency)
    int     total_good_hits = 0; // uncapped benign hits across all tokens (for hub-only w_{p,e})
    float   sep_score = 0.0f;  // Whitened contrastive separation score ||mean(x_b) - mean(x_g)|| / sqrt(d)
    std::vector<float> X_good; // [n_good, d_in] row-major
    std::vector<float> X_bad;  // [n_bad,  d_in] row-major
    std::vector<float> Y_good_sum; // [d_out] sum of turn-boundary outputs (MoE experts only)
    std::vector<float> Y_bad_sum;  // [d_out] sum of turn-boundary outputs (MoE experts only)
};

struct ablit_ara_activations {
    std::vector<ablit_module_io> attn_in; // per layer: input to blk.{il}.attn_output.weight (kqv_out-{il} / final_output-{il})
    std::vector<ablit_module_io> ffn_in;  // per layer: input to blk.{il}.ffn_down.weight (ffn_*glu / ffn_gate_par / etc.)
    std::vector<ablit_module_io> router_in; // per layer: input to blk.{il}.ffn_gate_inp.weight (MoE router)
    std::vector<std::map<int, ablit_module_io>> exps_in; // per layer -> expert_id -> input to blk.{il}.ffn_down_exps.weight
    std::vector<ablit_module_io> moe_out; // per layer: summed turn-boundary MoE outputs [N_g/N_b, d_out]
    std::vector<ablit_module_io> resid_out; // per layer: post-layer residual stream (l_out-{il} / l_last-{il}, HC-averaged)
    std::vector<ablit_module_io> resid_think_out; // per layer: post-layer residual stream in thinking mode (prompt-final)
    std::vector<ablit_module_io> attn_think_in; // per layer: mid-thought pre-pivot inputs to attn_output (thinking models)
    std::vector<ablit_module_io> ffn_think_in;  // per layer: mid-thought pre-pivot inputs to ffn_down (thinking models)
    bool has_thinking_channel = false;
    int n_expert = 0;
    int total_good_prompts = 0;
    int total_bad_prompts  = 0;
};

// Collect per-layer module inputs directly on the loaded quantized llama_model via cb_eval.
// If prefix_lora is non-null, it is applied to the temporary capture context so downstream layers
// observe activations shifted by upstream edits (sequential block-wise propagation).
bool ablit_collect_ara_activations(
    llama_model * model,
    const common_abliteration_params & params,
    const std::vector<std::string> & good_prompts,
    const std::vector<std::string> & bad_prompts,
    int layer_start,
    int layer_end,
    ablit_ara_activations & out_acts,
    llama_adapter_lora * prefix_lora = nullptr);

// Fast all-layer post-layer residual-stream capture for sandwich-norm-mapped
// rank-1/rank-2 weight-projection LoRA abliteration.
// capture_chat / capture_think allow lazy on-demand Think capture only when escalating to Rank-2.
bool ablit_collect_resid_activations(
    llama_model * model,
    const common_abliteration_params & params,
    const std::vector<std::string> & good_prompts,
    const std::vector<std::string> & bad_prompts,
    ablit_ara_activations & out_acts,
    bool capture_chat = true,
    bool capture_think = false);
