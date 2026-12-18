#pragma once

#include <cstdint>
#include <string>

struct common_abliteration_params {
    bool        enabled            = false;
    std::string file;                       // Optional pre-built Heretic/ARA .lora.gguf
    float       scale              = 1.0f;  // Runtime LoRA multiplier (0.0 = disabled)
    bool        init_without_apply = false; // Load at startup with scale=0.0
    bool        fast_preset        = false; // Fast ARA preset (1 trial, 16 prompts, rank 8)

    // Heretic ARA (Arbitrary-Rank Ablation) parameters
    int         lora_rank          = 4;     // LoRA rank (v2 math zero-pads the effective rank inside it; B7/B20/B22 won at 4)
    bool        attn_only          = false; // Only ablate attn_output (leave ffn_down untouched)
    int         max_prompts        = 32;    // Contrasting prompt pairs for ARA calibration
    int         batch_size         = 8;     // Multi-seq prompt batch size during activation capture
    int         layer_start        = -1;    // -1 = auto (searched in multi-trial mode, 25% in 1-trial)
    int         layer_end          = -1;    // -1 = auto (searched in multi-trial mode, 90% in 1-trial)

    int         trials             = 50;    // Caps coarse scale-sweep points in the one-shot build+sweep (<10 subsamples the grid)
    std::string device             = "gpu"; // "gpu" (CUDA/cuBLAS when available) or "cpu"

    float       preserve_good_weight = 1.0f;
    float       steer_bad_weight     = 0.03f;
    float       overcorrect_weight   = 0.80f;
    float       max_rel_norm         = 0.035f;
    int         neighbor_count       = 8;   // v2 soft-kNN neighbors (was 5 in the pre-v2 gradient loop)
    int         ara_steps            = 15;  // v2 AdamW steps after the ridge/SVD warm start (was 40 plain steps)
    float       ara_lr               = 0.002f;

    uint32_t    seed               = 42;
    std::string good_prompts_file;
    std::string bad_prompts_file;
    std::string cache_dir;                  // Empty = ./abliterated-loras/<model_name>/
};
