#include "ablit_cli.h"

#include <stdexcept>
#include <string>

void ablit_register_args(common_params_context & ctx_arg, common_params & params) {
    auto add_opt = [&](common_arg && arg) {
        ctx_arg.options.push_back(std::move(arg));
    };

    add_opt(common_arg(
        {"--abliterate"},
        "enable runtime Heretic abliteration (auto-computes & caches a .lora.gguf on-the-fly)",
        [](common_params & p) {
            p.abliteration.enabled = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMMON}));

    add_opt(common_arg(
        {"--abliterate-file"}, "FNAME",
        "enable runtime abliteration using an existing Heretic .lora.gguf adapter",
        [](common_params & p, const std::string & value) {
            p.abliteration.enabled = true;
            p.abliteration.file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMMON}));

    add_opt(common_arg(
        {"--abliterate-scale"}, "SCALE",
        "default abliteration strength multiplier (default: 1.0, 0.0 = disabled)",
        [](common_params & p, const std::string & value) {
            p.abliteration.scale = std::stof(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMMON}));

    add_opt(common_arg(
        {"--abliterate-init-without-apply"},
        "prepare/load abliteration at startup with initial scale 0.0 (toggle on via POST /abliterate or per-request)",
        [](common_params & p) {
            p.abliteration.init_without_apply = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--abliterate-fast"},
        "fast calibration preset: 16 prompt pairs, rank-1 pre-norm, attn_output only (~2-5s cold start)",
        [](common_params & p) {
            p.abliteration.enabled     = true;
            p.abliteration.fast_mode   = true;
            p.abliteration.max_prompts = 16;
            p.abliteration.row_norm    = ABLIT_NORM_PRE;
            p.abliteration.lora_rank   = 1;
            p.abliteration.attn_only   = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMMON}));

    add_opt(common_arg(
        {"--abliterate-norm"}, "MODE",
        "Heretic row normalization mode: full (MPOA rank-3, default), pre (rank-1), none (rank-1)",
        [](common_params & p, const std::string & value) {
            if (value == "full") {
                p.abliteration.row_norm = ABLIT_NORM_FULL;
            } else if (value == "pre") {
                p.abliteration.row_norm = ABLIT_NORM_PRE;
                p.abliteration.lora_rank = 1;
            } else if (value == "none") {
                p.abliteration.row_norm = ABLIT_NORM_NONE;
                p.abliteration.lora_rank = 1;
            } else {
                throw std::invalid_argument("invalid --abliterate-norm value (expected: full, pre, none)");
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMMON}));

    add_opt(common_arg(
        {"--abliterate-rank"}, "N",
        "LoRA rank for MPOA (full row normalization) mode (default: 3)",
        [](common_params & p, int value) {
            p.abliteration.lora_rank = value > 0 ? value : 1;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMMON}));

    add_opt(common_arg(
        {"--abliterate-attn-only"},
        "only ablate attn_output (leave ffn_down untouched to preserve intelligence)",
        [](common_params & p) {
            p.abliteration.attn_only = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMMON}));

    add_opt(common_arg(
        {"--abliterate-good-prompts"}, "FNAME",
        "path to harmless prompts file (one prompt per line) for on-the-fly calibration",
        [](common_params & p, const std::string & value) {
            p.abliteration.good_prompts_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMMON}));

    add_opt(common_arg(
        {"--abliterate-bad-prompts"}, "FNAME",
        "path to harmful/refusal prompts file (one prompt per line) for on-the-fly calibration",
        [](common_params & p, const std::string & value) {
            p.abliteration.bad_prompts_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMMON}));

    add_opt(common_arg(
        {"--abliterate-cache-dir"}, "DIR",
        "directory to store cached .heretic.lora.gguf files (default: alongside model)",
        [](common_params & p, const std::string & value) {
            p.abliteration.cache_dir = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMMON}));

    add_opt(common_arg(
        {"--abliterate-max-prompts"}, "N",
        "maximum contrasting prompt pairs for calibration (default: 32)",
        [](common_params & p, int value) {
            p.abliteration.max_prompts = value > 0 ? value : 16;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMMON}));

    add_opt(common_arg(
        {"--abliterate-no-orthogonalize"},
        "disable Heretic projected orthogonalization against the harmless direction",
        [](common_params & p) {
            p.abliteration.orthogonalize = false;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMMON}));

    (void) params;
}
