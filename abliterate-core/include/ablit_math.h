#pragma once

#include <cstdint>
#include <vector>

struct ablit_ara_config {
    int      rank                 = 16;
    float    preserve_good_weight = 1.0f;
    float    steer_bad_weight     = 0.03f;
    float    overcorrect_weight   = 0.80f;
    int      neighbor_count       = 5;
    int      steps                = 40;
    float    lr                   = 0.002f;
    uint32_t seed                 = 42;
    bool     use_gpu              = true;
};

struct ablit_ara_result {
    float initial_loss = 0.0f;
    float final_loss   = 0.0f;
};

// Heretic Arbitrary-Rank Ablation (ARA) per-module LoRA optimizer (auto-dispatches to CUDA/cuBLAS or CPU/OpenMP).
ablit_ara_result ablit_compute_lora_ara(
    const float * X_good, int n_good,
    const float * Y_good,
    const float * X_bad,  int n_bad,
    const float * Y_bad,
    int64_t d_in,
    int64_t d_out,
    const ablit_ara_config & cfg,
    std::vector<float> & out_A,
    std::vector<float> & out_B);

// Returns true if CUDA/cuBLAS ARA backend is compiled in and a CUDA device is available.
bool ablit_cuda_available();

// GPU cuBLAS Y [n, d_out] = X [n, d_in] @ W^T [d_in, d_out] (returns false on fallback to CPU)
bool ablit_matmul_ABT_cuda(const float * X, const float * W, float * Y, int n, int64_t d_out, int64_t d_in);

// Direct CUDA/cuBLAS ARA optimizer (called automatically by ablit_compute_lora_ara when cfg.use_gpu=true).
bool ablit_compute_lora_ara_cuda(
    const float * X_good, int n_good,
    const float * Y_good,
    const float * X_bad,  int n_bad,
    const float * Y_bad,
    int64_t d_in,
    int64_t d_out,
    const ablit_ara_config & cfg,
    std::vector<float> & out_A,
    std::vector<float> & out_B,
    ablit_ara_result & out_res);
