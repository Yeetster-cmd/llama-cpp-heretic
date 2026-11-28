#include "ablit_math.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

namespace {

// Compute C = A @ B^T where A is [m, k], B is [n, k], C is [m, n]
void matmul_ABT(const float * A, const float * B, float * C, int m, int n, int k) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m; ++i) {
        const float * arow = A + (size_t) i * k;
        float * crow = C + (size_t) i * n;
        for (int j = 0; j < n; ++j) {
            const float * brow = B + (size_t) j * k;
            float sum = 0.0f;
            for (int t = 0; t < k; ++t) {
                sum += arow[t] * brow[t];
            }
            crow[j] = sum;
        }
    }
}

// Compute C = A @ B where A is [m, k], B is [k, n], C is [m, n]
void matmul_AB(const float * A, const float * B, float * C, int m, int n, int k) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m; ++i) {
        const float * arow = A + (size_t) i * k;
        float * crow = C + (size_t) i * n;
        std::fill(crow, crow + n, 0.0f);
        for (int t = 0; t < k; ++t) {
            const float a = arow[t];
            const float * brow = B + (size_t) t * n;
            for (int j = 0; j < n; ++j) {
                crow[j] += a * brow[j];
            }
        }
    }
}

// Compute C += A^T @ B where A is [m, d1], B is [m, d2], C is [d1, d2]
void matmul_ATB_add(const float * A, const float * B, float * C, int m, int d1, int d2) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < d1; ++i) {
        float * crow = C + (size_t) i * d2;
        for (int s = 0; s < m; ++s) {
            const float a = A[(size_t) s * d1 + i];
            const float * brow = B + (size_t) s * d2;
            for (int j = 0; j < d2; ++j) {
                crow[j] += a * brow[j];
            }
        }
    }
}

// Exact k-NN mean Euclidean distance loss and gradient wrt query points Q [n_q, d] against targets T [n_t, d].
// Adds weight * d(mean_knn_dist)/dQ into grad_Q [n_q, d].
float knn_dist_loss_and_grad(
        const float * Q, int n_q,
        const float * T, int n_t,
        int d, int k, float weight,
        float * grad_Q) {
    if (n_q <= 0 || n_t <= 0 || k <= 0 || weight == 0.0f) return 0.0f;
    const int kk = std::min(k, n_t);
    const float inv_sqrt_d = 1.0f / std::sqrt((float) std::max(1, d));
    const float inv_norm = (weight * inv_sqrt_d) / (float) (n_q * kk);

    double total_dist = 0.0;
    #pragma omp parallel for reduction(+:total_dist) schedule(static)
    for (int i = 0; i < n_q; ++i) {
        const float * qi = Q + (size_t) i * d;
        std::vector<std::pair<float, int>> dists((size_t) n_t);
        for (int j = 0; j < n_t; ++j) {
            const float * tj = T + (size_t) j * d;
            double sq = 0.0;
            for (int c = 0; c < d; ++c) {
                const double diff = (double) qi[c] - (double) tj[c];
                sq += diff * diff;
            }
            dists[j] = { (float) std::sqrt(sq + 1e-12), j };
        }
        std::nth_element(dists.begin(), dists.begin() + kk, dists.end());

        float * gi = grad_Q + (size_t) i * d;
        for (int m = 0; m < kk; ++m) {
            const float dist = dists[m].first;
            const int j = dists[m].second;
            total_dist += (double) dist;
            const float coeff = inv_norm / std::max(dist, 1e-6f);
            const float * tj = T + (size_t) j * d;
            for (int c = 0; c < d; ++c) {
                gi[c] += coeff * (qi[c] - tj[c]);
            }
        }
    }
    return (float) ((total_dist * (double) inv_sqrt_d) / (double) (n_q * kk));
}

} // namespace

ablit_ara_result ablit_compute_lora_ara(
        const float * X_good, int n_good,
        const float * Y_good,
        const float * X_bad,  int n_bad,
        const float * Y_bad,
        int64_t d_in,
        int64_t d_out,
        const ablit_ara_config & cfg,
        std::vector<float> & out_A,
        std::vector<float> & out_B) {
    ablit_ara_result res;
#ifdef ABLIT_USE_CUDA
    if (cfg.use_gpu && ablit_cuda_available()) {
        if (ablit_compute_lora_ara_cuda(X_good, n_good, Y_good, X_bad, n_bad, Y_bad, d_in, d_out, cfg, out_A, out_B, res)) {
            return res;
        }
    }
#endif
    const int r = std::max(1, std::min(cfg.rank, (int) std::min(d_in, d_out)));
    const size_t sz_A = (size_t) r * (size_t) d_in;
    const size_t sz_B = (size_t) d_out * (size_t) r;

    // Kaiming uniform init for A (matches PEFT / Heretic ara.py:298), zero init for B
    out_A.resize(sz_A);
    out_B.assign(sz_B, 0.0f);

    std::mt19937 rng(cfg.seed);
    const float bound = std::sqrt(1.0f / (float) d_in);
    std::uniform_real_distribution<float> udist(-bound, bound);
    for (float & v : out_A) v = udist(rng);

    if (n_good <= 0 || n_bad <= 0 || cfg.steps <= 0) {
        return res;
    }

    // Scratch buffers (all tiny: N x r and N x d_out)
    std::vector<float> H_g((size_t) n_good * r);
    std::vector<float> H_b((size_t) n_bad  * r);
    std::vector<float> dY_g((size_t) n_good * d_out);
    std::vector<float> new_Y_b((size_t) n_bad * d_out);

    std::vector<float> gY_g((size_t) n_good * d_out);
    std::vector<float> gY_b((size_t) n_bad  * d_out);
    std::vector<float> gH_g((size_t) n_good * r);
    std::vector<float> gH_b((size_t) n_bad  * r);

    std::vector<float> grad_A(sz_A), grad_B(sz_B);
    std::vector<float> m_A(sz_A, 0.0f), v_A(sz_A, 0.0f);
    std::vector<float> m_B(sz_B, 0.0f), v_B(sz_B, 0.0f);

    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float eps   = 1e-8f;
    const int   di    = (int) d_in;
    const int   do_   = (int) d_out;

    for (int step = 0; step < cfg.steps; ++step) {
        // Forward:
        // H_g = X_good @ A^T  [n_good, r]
        // H_b = X_bad  @ A^T  [n_bad,  r]
        matmul_ABT(X_good, out_A.data(), H_g.data(), n_good, r, di);
        matmul_ABT(X_bad,  out_A.data(), H_b.data(), n_bad,  r, di);

        // dY_g = H_g @ B^T    [n_good, d_out]
        // dY_b = H_b @ B^T    [n_bad,  d_out]
        matmul_ABT(H_g.data(), out_B.data(), dY_g.data(), n_good, do_, r);
        matmul_ABT(H_b.data(), out_B.data(), new_Y_b.data(), n_bad, do_, r);

        // new_Y_b = Y_bad + dY_b
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < new_Y_b.size(); ++i) {
            new_Y_b[i] += Y_bad[i];
        }

        // Loss 1: preserve_good_weight * mean((new_Y_g - Y_good)^2) = preserve_good_weight * mean(dY_g^2)
        double mse_sum = 0.0;
        const float mse_grad_scale = (2.0f * cfg.preserve_good_weight) / (float) (n_good * do_);
        #pragma omp parallel for reduction(+:mse_sum) schedule(static)
        for (size_t i = 0; i < dY_g.size(); ++i) {
            const float d = dY_g[i];
            mse_sum += (double) d * (double) d;
            gY_g[i] = mse_grad_scale * d;
        }
        const float loss_good = cfg.preserve_good_weight * (float) (mse_sum / (double) (n_good * do_));

        // Loss 2: steer_bad_weight * (knn(new_Y_b, Y_good) - overcorrect * knn(new_Y_b, Y_bad))
        std::fill(gY_b.begin(), gY_b.end(), 0.0f);
        const float dist_to_good = knn_dist_loss_and_grad(
            new_Y_b.data(), n_bad, Y_good, n_good, do_, cfg.neighbor_count,
            cfg.steer_bad_weight, gY_b.data());
        const float dist_to_bad = knn_dist_loss_and_grad(
            new_Y_b.data(), n_bad, Y_bad, n_bad, do_, cfg.neighbor_count,
            -cfg.steer_bad_weight * cfg.overcorrect_weight, gY_b.data());

        const float total_loss = loss_good + cfg.steer_bad_weight * (dist_to_good - cfg.overcorrect_weight * dist_to_bad);
        if (step == 0) res.initial_loss = total_loss;
        res.final_loss = total_loss;

        // Backward:
        // grad_B = gY_g^T @ H_g + gY_b^T @ H_b   [d_out, r]
        std::fill(grad_B.begin(), grad_B.end(), 0.0f);
        matmul_ATB_add(gY_g.data(), H_g.data(), grad_B.data(), n_good, do_, r);
        matmul_ATB_add(gY_b.data(), H_b.data(), grad_B.data(), n_bad,  do_, r);

        // gH_g = gY_g @ B  [n_good, r], gH_b = gY_b @ B  [n_bad, r]
        matmul_AB(gY_g.data(), out_B.data(), gH_g.data(), n_good, r, do_);
        matmul_AB(gY_b.data(), out_B.data(), gH_b.data(), n_bad,  r, do_);

        // grad_A = gH_g^T @ X_good + gH_b^T @ X_bad   [r, d_in]
        std::fill(grad_A.begin(), grad_A.end(), 0.0f);
        matmul_ATB_add(gH_g.data(), X_good, grad_A.data(), n_good, r, di);
        matmul_ATB_add(gH_b.data(), X_bad,  grad_A.data(), n_bad,  r, di);

        // Adam step with cosine LR decay
        const float progress = (float) step / (float) std::max(1, cfg.steps - 1);
        const float lr = cfg.lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * progress)));
        const float bc1 = 1.0f - std::pow(beta1, (float) (step + 1));
        const float bc2 = 1.0f - std::pow(beta2, (float) (step + 1));
        const float wd  = 0.05f;

        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < sz_A; ++i) {
            const float g = grad_A[i];
            m_A[i] = beta1 * m_A[i] + (1.0f - beta1) * g;
            v_A[i] = beta2 * v_A[i] + (1.0f - beta2) * g * g;
            out_A[i] = out_A[i] * (1.0f - lr * wd) - lr * (m_A[i] / bc1) / (std::sqrt(v_A[i] / bc2) + eps);
        }
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < sz_B; ++i) {
            const float g = grad_B[i];
            m_B[i] = beta1 * m_B[i] + (1.0f - beta1) * g;
            v_B[i] = beta2 * v_B[i] + (1.0f - beta2) * g * g;
            out_B[i] = out_B[i] * (1.0f - lr * wd) - lr * (m_B[i] / bc1) / (std::sqrt(v_B[i] / bc2) + eps);
        }
    }

    return res;
}

#ifndef ABLIT_USE_CUDA
bool ablit_cuda_available() { return false; }
bool ablit_matmul_ABT_cuda(const float *, const float *, float *, int, int64_t, int64_t) { return false; }
bool ablit_compute_lora_ara_cuda(
        const float *, int, const float *, const float *, int, const float *,
        int64_t, int64_t, const ablit_ara_config &,
        std::vector<float> &, std::vector<float> &, ablit_ara_result &) {
    return false;
}
#endif
