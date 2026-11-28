#pragma once

#include <cstdint>
#include <string>

struct common_abliteration_params {
    bool        enabled            = false;
    std::string file;                       // Optional pre-built Heretic/ARA .lora.gguf
    float       scale              = 1.0f;  // Runtime LoRA multiplier (0.0 = disabled)
    bool        init_without_apply = false; // Load at startup with scale=0.0
    bool        fast_preset        = false; // Fast ARA preset (16 prompts, rank 8, 35 steps)

    // Heretic ARA (Arbitrary-Rank Ablation) parameters
    int         lora_rank          = 16;    // LoRA rank (ARA default up to 50; 16 is fast & strong)
    bool        attn_only          = false; // Only ablate attn_output (leave ffn_down untouched)
    int         max_prompts        = 32;    // Contrasting prompt pairs for ARA calibration
    int         batch_size         = 8;     // Multi-seq prompt batch size during activation capture
    int         layer_start        = -1;    // -1 = auto (25% of n_layer)
    int         layer_end          = -1;    // -1 = auto (90% of n_layer)

    float       preserve_good_weight = 1.0f;  // Weight on ||new_good_out - good_out||^2
    float       steer_bad_weight     = 0.01f; // Dimension-invariant RMS k-NN steering weight
    float       overcorrect_weight   = 0.80f; // Relative weight pushing bad_out away from bad_out
    int         neighbor_count       = 5;     // k for k-NN in ara_loss
    int         ara_steps            = 40;    // Optimization steps per module
    float       ara_lr               = 0.001f; // AdamW learning rate

    uint32_t    seed               = 42;
    std::string good_prompts_file;
    std::string bad_prompts_file;
    std::string cache_dir;                  // Empty = ./abliterated-loras/
};
