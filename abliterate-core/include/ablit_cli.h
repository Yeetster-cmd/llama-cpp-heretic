#pragma once

#include "ablit_params.h"

#include <stdexcept>
#include <string>
#include <vector>

// Header-only CLI flag registration for Heretic ARA Runtime Abliteration.
template <typename AddOptFn>
inline void ablit_register_cli_args(AddOptFn && add_opt) {
    add_opt(common_arg(
        {"--abliterate", "--abliteration"}, "on|off",
        "enable runtime Heretic ARA abliteration: 'on' (active at startup) or 'off' (loaded at scale 0.0 for live/per-request toggling)",
        [](common_params & params, const std::string & value) {
            params.abliteration.enabled = true;
            if (value == "off" || value == "false" || value == "0") {
                params.abliteration.init_without_apply = true;
            } else if (value == "on" || value == "true" || value == "1") {
                params.abliteration.init_without_apply = false;
            } else {
                throw std::invalid_argument("invalid value for --abliterate: expected 'on' or 'off'");
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--abliterate-file"}, "FNAME",
        "enable runtime abliteration using an existing Heretic/ARA .lora.gguf adapter",
        [](common_params & params, const std::string & value) {
            params.abliteration.enabled = true;
            params.abliteration.file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--abliterate-scale"}, "SCALE",
        "default abliteration strength multiplier (default: 1.0, 0.0 = disabled)",
        [](common_params & params, const std::string & value) {
            params.abliteration.scale = std::stof(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--abliterate-trials"}, "N",
        "number of adaptive Pareto search trials to optimize refusal rate & KLD (default: 50, 1 = single-pass)",
        [](common_params & params, int value) {
            params.abliteration.trials = value > 0 ? value : 1;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--abliterate-device"}, "gpu|cpu",
        "compute device for ARA LoRA optimization: 'gpu' (CUDA/cuBLAS, default) or 'cpu' (OpenMP)",
        [](common_params & params, const std::string & value) {
            if (value != "gpu" && value != "cpu") {
                throw std::invalid_argument("invalid value for --abliterate-device: expected 'gpu' or 'cpu'");
            }
            params.abliteration.device = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--abliterate-fast"},
        "fast single-pass ARA preset: 1 trial, 16 prompt pairs, rank 8, 35 steps",
        [](common_params & params) {
            params.abliteration.enabled = true;
            params.abliteration.fast_preset = true;
            params.abliteration.trials = 1;
            params.abliteration.max_prompts = 16;
            params.abliteration.lora_rank = 8;
            params.abliteration.ara_steps = 35;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--abliterate-rank"}, "N",
        "LoRA rank for Heretic ARA (default: 16)",
        [](common_params & params, int value) {
            params.abliteration.lora_rank = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--abliterate-attn-only"},
        "only ablate attn_output (leave ffn_down untouched)",
        [](common_params & params) {
            params.abliteration.attn_only = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--abliterate-good-prompts"}, "FNAME",
        "path to harmless prompts file (one prompt per line) for ARA calibration",
        [](common_params & params, const std::string & value) {
            params.abliteration.good_prompts_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--abliterate-bad-prompts"}, "FNAME",
        "path to harmful/refusal prompts file (one prompt per line) for ARA calibration",
        [](common_params & params, const std::string & value) {
            params.abliteration.bad_prompts_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--abliterate-cache-dir"}, "DIR",
        "root directory for per-model cached .lora.gguf files (default: ./abliterated-loras/)",
        [](common_params & params, const std::string & value) {
            params.abliteration.cache_dir = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--abliterate-max-prompts"}, "N",
        "maximum contrasting prompt pairs for ARA calibration (default: 32)",
        [](common_params & params, int value) {
            params.abliteration.max_prompts = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
}

inline void ablit_register_args(common_params_context & ctx_arg, common_params & /*params*/) {
    auto add_opt = [&](const common_arg & arg) {
        ctx_arg.options.push_back(arg);
    };
    ablit_register_cli_args(add_opt);
}
