#include "ablit_math.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); std::exit(1); } } while (0)

static void test_ara_optimizer() {
    const int n = 12;
    const int d_in = 16;
    const int d_out = 16;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> X_good(n * d_in), X_bad(n * d_in);
    std::vector<float> Y_good(n * d_out), Y_bad(n * d_out);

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

    ablit_ara_config cfg;
    cfg.rank = 4;
    cfg.steps = 60;
    cfg.lr = 0.05f;
    cfg.neighbor_count = 3;

    std::vector<float> A, B;
    auto res = ablit_compute_lora_ara(
        X_good.data(), n, Y_good.data(),
        X_bad.data(),  n, Y_bad.data(),
        d_in, d_out, cfg, A, B);

    CHECK(A.size() == (size_t) (cfg.rank * d_in), "A size mismatch");
    CHECK(B.size() == (size_t) (d_out * cfg.rank), "B size mismatch");
    CHECK(res.final_loss < res.initial_loss, "ARA loss did not decrease");
    std::printf("[PASS] test_ara_optimizer (loss %.4f -> %.4f)\n", res.initial_loss, res.final_loss);
}

int main() {
    test_ara_optimizer();
    std::printf("All Heretic ARA math tests passed!\n");
    return 0;
}
