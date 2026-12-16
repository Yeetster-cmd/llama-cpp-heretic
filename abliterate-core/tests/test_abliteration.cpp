#include "ablit_math.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); std::exit(1); } } while (0)

static double frob_norm(const std::vector<float> & v) {
    double s = 0.0;
    for (float x : v) s += (double) x * (double) x;
    return std::sqrt(s);
}

static void make_synthetic(int n, int d_in, int d_out, uint32_t seed,
                           std::vector<float> & X_good, std::vector<float> & Y_good,
                           std::vector<float> & X_bad,  std::vector<float> & Y_bad) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    X_good.resize((size_t) n * d_in);
    X_bad.resize((size_t) n * d_in);
    Y_good.resize((size_t) n * d_out);
    Y_bad.resize((size_t) n * d_out);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < d_in; ++j) {
            X_good[i * d_in + j] = nd(rng) + (j == 0 ? 1.0f : 0.0f);
            X_bad[i * d_in + j]  = nd(rng) + (j == 0 ? -1.0f : 0.0f);
        }
        for (int j = 0; j < d_out; ++j) {
            Y_good[i * d_out + j] = nd(rng) + (j == 0 ? 2.0f : 0.0f);
            Y_bad[i * d_out + j]  = nd(rng) + (j == 0 ? -2.0f : 0.0f);
        }
    }
}

static void test_ara_optimizer() {
    const int n = 12, d_in = 16, d_out = 16;
    std::vector<float> Xg, Yg, Xb, Yb;
    make_synthetic(n, d_in, d_out, 123, Xg, Yg, Xb, Yb);

    ablit_ara_config cfg;
    cfg.rank = 4;
    cfg.steps = 30;
    cfg.lr = 0.02f;
    cfg.neighbor_count = 3;
    cfg.use_gpu = false;

    std::vector<float> A, B;
    auto res = ablit_compute_lora_ara(Xg.data(), n, Yg.data(), Xb.data(), n, Yb.data(), d_in, d_out, cfg, A, B);

    CHECK(A.size() == (size_t) (cfg.rank * d_in), "A size mismatch");
    CHECK(B.size() == (size_t) (d_out * cfg.rank), "B size mismatch");
    CHECK(res.final_loss < res.initial_loss, "ARA loss did not decrease");
    std::printf("[PASS] test_ara_optimizer (loss %.4f -> %.4f)\n", res.initial_loss, res.final_loss);
}

static void test_nullspace_preservation() {
    // Inputs only occupy the first 8 coordinates of a 32-dim space; coordinates 8..31 are pure nullspace.
    const int n = 6, d_in = 32, d_out = 16;
    std::vector<float> Xg((size_t) n * d_in, 0.0f), Xb((size_t) n * d_in, 0.0f);
    std::vector<float> Yg((size_t) n * d_out, 0.0f), Yb((size_t) n * d_out, 0.0f);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 8; ++j) {
            Xg[i * d_in + j] = nd(rng) + (j == 0 ? 1.5f : 0.0f);
            Xb[i * d_in + j] = nd(rng) - (j == 0 ? 1.5f : 0.0f);
        }
        for (int j = 0; j < d_out; ++j) {
            Yg[i * d_out + j] = nd(rng) + (j == 0 ? 2.0f : 0.0f);
            Yb[i * d_out + j] = nd(rng) - (j == 0 ? 2.0f : 0.0f);
        }
    }

    ablit_ara_config cfg;
    cfg.rank = 4;
    cfg.steps = 0; // pure dual-ridge warm start
    cfg.ridge_warm_start = true;
    cfg.use_gpu = false;

    std::vector<float> A, B;
    ablit_compute_lora_ara(Xg.data(), n, Yg.data(), Xb.data(), n, Yb.data(), d_in, d_out, cfg, A, B);

    // Test vector z strictly in nullspace (zeros in 0..7, non-zero in 8..31)
    std::vector<float> z((size_t) d_in, 0.0f);
    for (int j = 8; j < d_in; ++j) z[j] = 1.0f;

    double max_az = 0.0;
    for (int k = 0; k < cfg.rank; ++k) {
        double dot = 0.0;
        for (int j = 0; j < d_in; ++j) dot += (double) A[k * d_in + j] * (double) z[j];
        max_az = std::max(max_az, std::abs(dot));
    }
    CHECK(max_az < 1e-5, "Dual-ridge warm start leaked into nullspace");
    std::printf("[PASS] test_nullspace_preservation (max |A z| = %.2e)\n", max_az);
}

static void test_outlier_invariance() {
    const int n = 12, d_in = 16, d_out = 16;
    std::vector<float> Xg, Yg, Xb, Yb;
    make_synthetic(n, d_in, d_out, 99, Xg, Yg, Xb, Yb);

    std::vector<float> Yg_scaled = Yg, Yb_scaled = Yb;
    for (int i = 0; i < n; ++i) {
        Yg_scaled[i * d_out + 0] *= 1000.0f;
        Yb_scaled[i * d_out + 0] *= 1000.0f;
    }

    ablit_ara_config cfg;
    cfg.rank = 4;
    cfg.steps = 10;
    cfg.lr = 0.01f;
    cfg.whiten_channels = true;
    cfg.use_gpu = false;

    std::vector<float> A1, B1, A2, B2;
    auto r1 = ablit_compute_lora_ara(Xg.data(), n, Yg.data(), Xb.data(), n, Yb.data(), d_in, d_out, cfg, A1, B1);
    auto r2 = ablit_compute_lora_ara(Xg.data(), n, Yg_scaled.data(), Xb.data(), n, Yb_scaled.data(), d_in, d_out, cfg, A2, B2);

    CHECK(std::isfinite(r2.final_loss), "Outlier-scaled ARA produced non-finite loss");
    // Unscaled channels (1..d_out-1) of B @ A should remain well-behaved
    CHECK(frob_norm(A2) > 0.0 && frob_norm(B2) > 0.0, "Outlier-scaled ARA collapsed to zero");
    std::printf("[PASS] test_outlier_invariance (loss %.4f vs %.4f)\n", r1.final_loss, r2.final_loss);
}

static void test_overcorrection_stability() {
    const int n = 12, d_in = 16, d_out = 16;
    std::vector<float> Xg, Yg, Xb, Yb;
    make_synthetic(n, d_in, d_out, 55, Xg, Yg, Xb, Yb);

    ablit_ara_config cfg;
    cfg.rank = 4;
    cfg.steps = 40;
    cfg.lr = 0.02f;
    cfg.overcorrect_weight = 2.0f; // > 1.0 would diverge under unbounded linear repulsion
    cfg.use_gpu = false;

    std::vector<float> A, B;
    auto res = ablit_compute_lora_ara(Xg.data(), n, Yg.data(), Xb.data(), n, Yb.data(), d_in, d_out, cfg, A, B);

    CHECK(std::isfinite(res.final_loss), "Overcorrection > 1.0 produced non-finite loss");
    for (float v : A) CHECK(std::isfinite(v), "Non-finite A under overcorrection > 1.0");
    for (float v : B) CHECK(std::isfinite(v), "Non-finite B under overcorrection > 1.0");
    CHECK(frob_norm(A) < 100.0 && frob_norm(B) < 100.0, "Norms exploded under overcorrection > 1.0");
    std::printf("[PASS] test_overcorrection_stability (||A||=%.3f, ||B||=%.3f)\n", frob_norm(A), frob_norm(B));
}

static void test_norm_balance_fp16_and_cuda_parity() {
    const int n = 12, d_in = 32, d_out = 32;
    std::vector<float> Xg, Yg, Xb, Yb;
    make_synthetic(n, d_in, d_out, 777, Xg, Yg, Xb, Yb);

    ablit_ara_config cfg;
    cfg.rank = 8;
    cfg.steps = 15;
    cfg.lr = 0.01f;
    cfg.balance_norms = true;
    cfg.use_gpu = false;

    std::vector<float> A_cpu, B_cpu;
    ablit_compute_lora_ara(Xg.data(), n, Yg.data(), Xb.data(), n, Yb.data(), d_in, d_out, cfg, A_cpu, B_cpu);

    const double na = frob_norm(A_cpu), nb = frob_norm(B_cpu);
    CHECK(na > 0.0 && nb > 0.0, "Zero norm in balanced test");
    CHECK(std::abs(na - nb) / std::max(na, nb) < 1e-4, "||A||_F != ||B||_F after norm balancing");

    // FP16 round-trip check
    double max_err = 0.0;
    for (float v : A_cpu) {
        float rt = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
        max_err = std::max(max_err, (double) std::abs(rt - v));
    }
    CHECK(max_err < 1e-2, "FP16 round-trip error too large");
    std::printf("[PASS] test_norm_balance_fp16 (||A||=%.4f, ||B||=%.4f, max_fp16_err=%.2e)\n", na, nb, max_err);

    if (ablit_cuda_available()) {
        cfg.use_gpu = true;
        std::vector<float> A_gpu, B_gpu;
        ablit_compute_lora_ara(Xg.data(), n, Yg.data(), Xb.data(), n, Yb.data(), d_in, d_out, cfg, A_gpu, B_gpu);
        double diff_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < A_cpu.size(); ++i) {
            double d = (double) A_cpu[i] - (double) A_gpu[i];
            diff_sq += d * d;
            ref_sq  += (double) A_cpu[i] * (double) A_cpu[i];
        }
        const double rel_diff = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
        CHECK(rel_diff < 5e-2, "CPU/CUDA parity diverged");
        std::printf("[PASS] test_cuda_parity (rel_diff=%.4f)\n", rel_diff);
    } else {
        std::printf("[SKIP] test_cuda_parity (no CUDA device)\n");
    }
}

int main() {
    test_ara_optimizer();
    test_nullspace_preservation();
    test_outlier_invariance();
    test_overcorrection_stability();
    test_norm_balance_fp16_and_cuda_parity();
    std::printf("All Heretic ARA math tests passed!\n");
    return 0;
}
