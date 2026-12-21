#pragma once

#include <cstdint>
#include <string>

struct common_abliteration_params {
    bool        enabled            = false;
    std::string file;                       // Optional pre-built Heretic/ARA .lora.gguf
    float       scale              = 1.0f;  // Runtime LoRA multiplier (0.0 = disabled)
    bool        init_without_apply = false; // Load at startup with scale=0.0
    bool        fast_preset        = false; // Fast ARA preset (1 trial, 32 fit prompts, rank 8)

    // Heretic ARA (Arbitrary-Rank Ablation) parameters
    int         lora_rank          = 4;     // LoRA rank (default 4 to prevent overparameterization on 64 prompts)
    bool        attn_only          = false; // Only ablate attn_output (leave ffn_down untouched)
    int         max_prompts        = 64;    // Contrasting prompt pairs for ARA calibration (fit pool)
    int         batch_size         = 16;    // Multi-seq prompt batch size during activation capture
    int         layer_start        = -1;    // -1 = auto (searched in multi-trial mode, 25% in 1-trial)
    int         layer_end          = -1;    // -1 = auto (searched in multi-trial mode, 90% in 1-trial)

    int         trials             = 1;     // 1 = fast 1-LoRA + scale-sweep (default); >1 = multi-trial Pareto search
    std::string device             = "gpu"; // "gpu" (CUDA/cuBLAS when available) or "cpu"

    float       preserve_good_weight = 1.0f;
    float       steer_bad_weight     = 0.03f;
    float       overcorrect_weight   = 0.80f;
    float       max_rel_norm         = 0.035f; // Legacy uniform alias (maps to attn cap)
    float       max_rel_norm_attn    = 0.035f; // Trust-region cap for attn_output / ssm_out
    float       max_rel_norm_ffn     = 0.018f; // Trust-region cap for ffn_down / ffn_down_shexp
    int         neighbor_count       = 8;      // Soft-kNN neighbor count
    int         ara_steps            = 15;     // AdamW refinement steps (after dual-ridge warm start)
    float       ara_lr               = 0.002f;

    // ARA v2 guardrails & search knobs
    int         tf_kld_tokens        = 24;     // Teacher-forced continuation tokens for KLD eval
    float       max_kld              = 0.05f;  // Hard KLD guardrail for constrained Pareto knee pick
    int         seq_blocks           = 1;      // Sequential block-wise capture passes (1 = single-pass, 3 = sequential)
    bool        ridge_warm_start     = true;   // Dual N x N ridge warm start before AdamW
    int         prune_smoke_prompts  = 8;      // Stage-1 refusal smoke test prompt count
    bool        run_holdout          = false;  // Run 100-prompt unseen holdout validation after building LoRA

    uint32_t    seed               = 42;
    std::string good_prompts_file;
    std::string bad_prompts_file;
    std::string cache_dir;                  // Empty = ./abliterated-loras/<model_name>/
};
