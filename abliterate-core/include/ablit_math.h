#pragma once

#include <cstdint>
#include <vector>

struct ablit_ara_config {
    int      rank                 = 16;
    float    preserve_good_weight = 1.0f;
    float    steer_bad_weight     = 0.15f;
    float    overcorrect_weight   = 0.80f;
    int      neighbor_count       = 5;
    int      steps                = 60;
    float    lr                   = 0.01f;
    uint32_t seed                 = 42;
};

struct ablit_ara_result {
    float initial_loss = 0.0f;
    float final_loss   = 0.0f;
};

// Heretic Arbitrary-Rank Ablation (ARA) per-module LoRA optimizer.
// Given:
//   X_good: [n_good, d_in]  row-major
//   Y_good: [n_good, d_out] row-major (= X_good @ W_base^T)
//   X_bad:  [n_bad,  d_in]  row-major
//   Y_bad:  [n_bad,  d_out] row-major (= X_bad  @ W_base^T)
// Optimizes:
//   out_A: [rank, d_in]  (row-major)
//   out_B: [d_out, rank] (row-major)
// minimizing Heretic's ara_loss:
//   preserve_good_weight * MSE(new_Y_good, Y_good)
//   + steer_bad_weight * (mean_knn_dist(new_Y_bad, Y_good, k)
//                         - overcorrect_weight * mean_knn_dist(new_Y_bad, Y_bad, k))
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
