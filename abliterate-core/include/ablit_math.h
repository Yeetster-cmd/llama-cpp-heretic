#pragma once

#include <cstdint>
#include <vector>

struct ablit_ara_config {
    int      rank                  = 16;
    float    preserve_good_weight  = 1.0f;
    float    steer_bad_weight      = 0.03f;
    float    overcorrect_weight    = 0.80f;
    int      neighbor_count        = 8;
    float    soft_knn_temp         = 0.25f;
    float    repulsion_margin_mult = 1.25f;
    float    weight_decay          = 1e-4f;
    int      steps                 = 15;
    float    lr                    = 0.002f;
    uint32_t seed                  = 42;
    bool     use_gpu               = true;
    bool     ridge_warm_start      = true;
    bool     whiten_channels       = true;
    bool     balance_norms         = true;
    bool     skip_init             = false; // if true, caller pre-initialized out_A and out_B
    const float * fisher_W         = nullptr; // [fisher_k, d_out] row-major pre-scaled lm_head Fisher directions
    int      fisher_k              = 0;
    float    fisher_weight         = 0.0f;
    int      n_good_knn            = -1; // if >0 and <n_good, use only first n_good_knn rows of Y_good as k-NN targets (all n_good for preserve_good)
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

// Shared CPU helpers used by both CPU and CUDA backends.
void ablit_compute_whitening_stats(
    const float * Y_good, int n_good, int d_out,
    std::vector<float> & out_mean,
    std::vector<float> & out_inv_std);

bool ablit_dual_ridge_warm_start(
    const float * X_good, int n_good,
    const float * Y_good,
    const float * X_bad,  int n_bad,
    const float * Y_bad,
    const float * inv_std,
    int64_t d_in,
    int64_t d_out,
    const ablit_ara_config & cfg,
    std::vector<float> & out_A,
    std::vector<float> & out_B);

void ablit_balance_lora_norms(std::vector<float> & A, std::vector<float> & B);

// Returns true if CUDA/cuBLAS ARA backend is compiled in and a CUDA device is available.
bool ablit_cuda_available();

// GPU-accelerated Y_good = X_good @ W^T and Y_bad = X_bad @ W^T (uploads W once; returns false on OOM/CPU).
bool ablit_cuda_compute_base_outputs_pair(
    const float * X_good, int n_good,
    const float * X_bad,  int n_bad,
    const float * W, int64_t d_out, int64_t d_in,
    float * out_Y_good,
    float * out_Y_bad);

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
