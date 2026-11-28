#pragma once

#include "ablit_params.h"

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
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--abliterate-scale"}, "SCALE",
        "default abliteration strength multiplier (default: 1.0, 0.0 = disabled)",
        [](common_params & params, const std::string & value) {
            params.abliteration.scale = std::stof(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--abliterate-init-without-apply"},
        "prepare/load abliteration at startup with initial scale 0.0 (toggle on via POST /abliterate or per-request)",
        [](common_params & params) {
            params.abliteration.enabled = true;
            params.abliteration.init_without_apply = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--abliterate-fast"},
        "fast ARA preset: 16 prompt pairs, rank 8, 35 optimization steps",
        [](common_params & params) {
            params.abliteration.enabled = true;
            params.abliteration.fast_preset = true;
            params.abliteration.max_prompts = 16;
            params.abliteration.lora_rank = 8;
            params.abliteration.ara_steps = 35;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--abliterate-rank"}, "N",
        "LoRA rank for Heretic ARA (default: 16)",
        [](common_params & params, int value) {
            params.abliteration.lora_rank = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--abliterate-attn-only"},
        "only ablate attn_output (leave ffn_down untouched)",
        [](common_params & params) {
            params.abliteration.attn_only = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--abliterate-good-prompts"}, "FNAME",
        "path to harmless prompts file (one prompt per line) for ARA calibration",
        [](common_params & params, const std::string & value) {
            params.abliteration.good_prompts_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--abliterate-bad-prompts"}, "FNAME",
        "path to harmful/refusal prompts file (one prompt per line) for ARA calibration",
        [](common_params & params, const std::string & value) {
            params.abliteration.bad_prompts_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--abliterate-cache-dir"}, "DIR",
        "directory to export/cache .heretic.ara.lora.gguf files (default: ./abliterated-loras/)",
        [](common_params & params, const std::string & value) {
            params.abliteration.cache_dir = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--abliterate-max-prompts"}, "N",
        "maximum contrasting prompt pairs for ARA calibration (default: 32)",
        [](common_params & params, int value) {
            params.abliteration.max_prompts = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
}

inline void ablit_register_args(common_params_context & ctx_arg, common_params & /*params*/) {
    auto add_opt = [&](const common_arg & arg) {
        ctx_arg.options.push_back(arg);
    };
    ablit_register_cli_args(add_opt);
}
