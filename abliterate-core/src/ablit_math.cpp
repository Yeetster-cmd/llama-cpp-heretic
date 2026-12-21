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

// Smooth LogSumExp soft-min k-NN distance in whitened coordinates.
// If hinge_margin > 0: computes bounded repulsion loss = mean(max(0, hinge_margin - softmin_i))
//   and adds weight * d(loss)/dQ (with negative sign on d_i when active).
// If hinge_margin <= 0: computes attraction loss = mean(softmin_i)
//   and adds weight * d(loss)/dQ.
float soft_knn_loss_and_grad(
        const float * Q, int n_q,
        const float * T, int n_t,
        const float * inv_std, // [d] or nullptr
        int d, int k, float temp, float weight,
        float hinge_margin,
        float * grad_Q) {
    if (n_q <= 0 || n_t <= 0 || k <= 0) return 0.0f;
    const int kk = std::min(k, n_t);
    const float inv_sqrt_d = 1.0f / std::sqrt((float) std::max(1, d));
    const float tau = std::max(1e-3f, temp);
    const float inv_nq = 1.0f / (float) n_q;

    double total_loss = 0.0;
    #pragma omp parallel for reduction(+:total_loss) schedule(static)
    for (int i = 0; i < n_q; ++i) {
        const float * qi = Q + (size_t) i * d;
        std::vector<std::pair<float, int>> dists((size_t) n_t);
        for (int j = 0; j < n_t; ++j) {
            const float * tj = T + (size_t) j * d;
            double sq = 0.0;
            if (inv_std) {
                for (int c = 0; c < d; ++c) {
                    const double diff = ((double) qi[c] - (double) tj[c]) * (double) inv_std[c];
                    sq += diff * diff;
                }
            } else {
                for (int c = 0; c < d; ++c) {
                    const double diff = (double) qi[c] - (double) tj[c];
                    sq += diff * diff;
                }
            }
            dists[j] = { (float) (std::sqrt(sq + 1e-12) * (double) inv_sqrt_d), j };
        }
        std::nth_element(dists.begin(), dists.begin() + kk, dists.end());

        float d_min = dists[0].first;
        for (int m = 1; m < kk; ++m) {
            if (dists[m].first < d_min) d_min = dists[m].first;
        }

        double sum_exp = 0.0;
        std::vector<float> w((size_t) kk);
        for (int m = 0; m < kk; ++m) {
            const double e = std::exp(-(double) (dists[m].first - d_min) / (double) tau);
            w[m] = (float) e;
            sum_exp += e;
        }
        const float inv_sum = 1.0f / (float) std::max(sum_exp, 1e-30);
        for (int m = 0; m < kk; ++m) w[m] *= inv_sum;

        // LogSumExp soft-min over top-kk: d_min - tau * log((1/kk) * sum_exp)
        const float soft_d = d_min - tau * (float) std::log(std::max(sum_exp / (double) kk, 1e-30));

        float eff_weight = 0.0f;
        if (hinge_margin > 0.0f) {
            const float gap = hinge_margin - soft_d;
            if (gap > 0.0f) {
                total_loss += (double) gap;
                eff_weight = -weight * inv_nq;
            }
        } else {
            total_loss += (double) soft_d;
            eff_weight = weight * inv_nq;
        }

        if (grad_Q && eff_weight != 0.0f) {
            float * gi = grad_Q + (size_t) i * d;
            for (int m = 0; m < kk; ++m) {
                const float dist_rms = std::max(dists[m].first, 1e-6f);
                const int j = dists[m].second;
                const float * tj = T + (size_t) j * d;
                // d(dist_rms)/d(q_c) = (q_c - t_c) * inv_std_c^2 / (d * dist_rms)
                const float coeff = eff_weight * w[m] / ((float) d * dist_rms);
                if (inv_std) {
                    for (int c = 0; c < d; ++c) {
                        const float s2 = inv_std[c] * inv_std[c];
                        gi[c] += coeff * (qi[c] - tj[c]) * s2;
                    }
                } else {
                    for (int c = 0; c < d; ++c) {
                        gi[c] += coeff * (qi[c] - tj[c]);
                    }
                }
            }
        }
    }
    return (float) (total_loss * (double) inv_nq);
}

// Cholesky decomposition L L^T = A (in-place lower triangle) for small symmetric positive-definite N x N matrix.
bool cholesky_decompose(std::vector<double> & A, int N) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[(size_t) i * N + j];
            for (int k = 0; k < j; ++k) {
                sum -= A[(size_t) i * N + k] * A[(size_t) j * N + k];
            }
            if (i == j) {
                if (sum <= 1e-18) return false;
                A[(size_t) i * N + j] = std::sqrt(sum);
            } else {
                A[(size_t) i * N + j] = sum / A[(size_t) j * N + j];
            }
        }
    }
    return true;
}

void cholesky_solve(const std::vector<double> & L, int N, std::vector<double> & b) {
    for (int i = 0; i < N; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) sum -= L[(size_t) i * N + k] * b[k];
        b[i] = sum / L[(size_t) i * N + i];
    }
    for (int i = N - 1; i >= 0; --i) {
        double sum = b[i];
        for (int k = i + 1; k < N; ++k) sum -= L[(size_t) k * N + i] * b[k];
        b[i] = sum / L[(size_t) i * N + i];
    }
}

// Modified Gram-Schmidt thin QR on row-major M [m, d] -> Q [k, d] (orthonormal rows), R [m, k] so M = R @ Q.
// Here m <= 128 is small, d is large.
int thin_qr_rows(const std::vector<float> & M, int m, int d,
                 std::vector<float> & Q, std::vector<double> & R) {
    Q.clear();
    R.assign((size_t) m * m, 0.0);
    int k = 0;
    std::vector<double> v((size_t) d);
    for (int i = 0; i < m; ++i) {
        const float * mrow = M.data() + (size_t) i * d;
        for (int c = 0; c < d; ++c) v[c] = (double) mrow[c];
        // Two-pass MGS for numerical orthogonality
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < k; ++j) {
                const float * qrow = Q.data() + (size_t) j * d;
                double dot = 0.0;
                for (int c = 0; c < d; ++c) dot += v[c] * (double) qrow[c];
                R[(size_t) i * m + j] += dot;
                for (int c = 0; c < d; ++c) v[c] -= dot * (double) qrow[c];
            }
        }
        double norm_sq = 0.0;
        for (int c = 0; c < d; ++c) norm_sq += v[c] * v[c];
        const double norm = std::sqrt(norm_sq);
        if (norm > 1e-10) {
            R[(size_t) i * m + k] = norm;
            const double inv_n = 1.0 / norm;
            Q.resize((size_t) (k + 1) * d);
            float * qnew = Q.data() + (size_t) k * d;
            for (int c = 0; c < d; ++c) qnew[c] = (float) (v[c] * inv_n);
            k++;
        }
    }
    return k;
}

// Symmetric Jacobi eigendecomposition of small n x n matrix A (A = V diag(evals) V^T).
// V is stored column-major: column j is eigenvector j -> V[i * n + j].
void jacobi_eigen_sym(std::vector<double> A, int n, std::vector<double> & evals, std::vector<double> & V) {
    V.assign((size_t) n * n, 0.0);
    for (int i = 0; i < n; ++i) V[(size_t) i * n + i] = 1.0;

    const int max_sweeps = 60;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                off += A[(size_t) p * n + q] * A[(size_t) p * n + q];
        if (off < 1e-24) break;

        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[(size_t) p * n + q];
                if (std::abs(apq) < 1e-15) continue;
                const double app = A[(size_t) p * n + p];
                const double aqq = A[(size_t) q * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                A[(size_t) p * n + p] = app - t * apq;
                A[(size_t) q * n + q] = aqq + t * apq;
                A[(size_t) p * n + q] = 0.0;
                A[(size_t) q * n + p] = 0.0;

                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A[(size_t) r * n + p];
                    const double arq = A[(size_t) r * n + q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    A[(size_t) r * n + p] = A[(size_t) p * n + r] = nrp;
                    A[(size_t) r * n + q] = A[(size_t) q * n + r] = nrq;
                }
                for (int r = 0; r < n; ++r) {
                    const double vrp = V[(size_t) r * n + p];
                    const double vrq = V[(size_t) r * n + q];
                    V[(size_t) r * n + p] = c * vrp - s * vrq;
                    V[(size_t) r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    evals.resize((size_t) n);
    for (int i = 0; i < n; ++i) evals[i] = A[(size_t) i * n + i];
}

} // namespace

void ablit_compute_whitening_stats(
        const float * Y_good, int n_good, int d_out,
        std::vector<float> & out_mean,
        std::vector<float> & out_inv_std) {
    out_mean.assign((size_t) d_out, 0.0f);
    out_inv_std.assign((size_t) d_out, 1.0f);
    if (n_good <= 1 || d_out <= 0) return;

    #pragma omp parallel for schedule(static)
    for (int c = 0; c < d_out; ++c) {
        double sum = 0.0;
        for (int i = 0; i < n_good; ++i) sum += (double) Y_good[(size_t) i * d_out + c];
        const double mean = sum / (double) n_good;
        double var = 0.0;
        for (int i = 0; i < n_good; ++i) {
            const double diff = (double) Y_good[(size_t) i * d_out + c] - mean;
            var += diff * diff;
        }
        var /= (double) n_good;
        out_mean[c] = (float) mean;
        out_inv_std[c] = (float) (1.0 / std::sqrt(var + 1e-5));
    }
}

void ablit_balance_lora_norms(std::vector<float> & A, std::vector<float> & B) {
    double norm_a_sq = 0.0, norm_b_sq = 0.0;
    for (float v : A) norm_a_sq += (double) v * (double) v;
    for (float v : B) norm_b_sq += (double) v * (double) v;
    const double na = std::sqrt(norm_a_sq);
    const double nb = std::sqrt(norm_b_sq);
    if (na <= 1e-12 || nb <= 1e-12) return;
    const float c = (float) std::sqrt(na / nb);
    const float inv_c = 1.0f / c;
    for (float & v : A) v *= inv_c;
    for (float & v : B) v *= c;
}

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
        std::vector<float> & out_B) {
    const int r = std::max(1, std::min(cfg.rank, (int) std::min(d_in, d_out)));
    const int di = (int) d_in;
    const int do_ = (int) d_out;
    const int N = n_good + n_bad;
    if (n_good <= 0 || n_bad <= 0 || N <= 0) return false;

    const float wp = std::sqrt(std::max(1e-6f, cfg.preserve_good_weight));
    const float ws = std::sqrt(std::max(1e-6f, cfg.steer_bad_weight));
    const int n_knn = (cfg.n_good_knn > 0 && cfg.n_good_knn < n_good) ? cfg.n_good_knn : n_good;
    const int kk = std::min(cfg.neighbor_count, n_knn);
    const float inv_sqrt_d = 1.0f / std::sqrt((float) std::max(1, do_));
    const float tau = std::max(1e-3f, cfg.soft_knn_temp);

    // 1. Compute soft-kNN target shifts R_b [n_bad, d_out] = ws * (Y_target_b - Y_bad)
    std::vector<float> R_b((size_t) n_bad * do_, 0.0f);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_bad; ++i) {
        const float * yb = Y_bad + (size_t) i * do_;
        std::vector<std::pair<float, int>> dists((size_t) n_knn);
        for (int j = 0; j < n_knn; ++j) {
            const float * yg = Y_good + (size_t) j * do_;
            double sq = 0.0;
            if (inv_std) {
                for (int c = 0; c < do_; ++c) {
                    const double diff = ((double) yb[c] - (double) yg[c]) * (double) inv_std[c];
                    sq += diff * diff;
                }
            } else {
                for (int c = 0; c < do_; ++c) {
                    const double diff = (double) yb[c] - (double) yg[c];
                    sq += diff * diff;
                }
            }
            dists[j] = { (float) (std::sqrt(sq + 1e-12) * (double) inv_sqrt_d), j };
        }
        std::nth_element(dists.begin(), dists.begin() + kk, dists.end());
        float d_min = dists[0].first;
        for (int m = 1; m < kk; ++m) if (dists[m].first < d_min) d_min = dists[m].first;

        double sum_e = 0.0;
        std::vector<float> w((size_t) kk);
        for (int m = 0; m < kk; ++m) {
            const double e = std::exp(-(double) (dists[m].first - d_min) / (double) tau);
            w[m] = (float) e;
            sum_e += e;
        }
        const float inv_s = 1.0f / (float) std::max(sum_e, 1e-30);
        for (int m = 0; m < kk; ++m) w[m] *= inv_s;

        float * rb = R_b.data() + (size_t) i * do_;
        for (int c = 0; c < do_; ++c) {
            float y_tgt = 0.0f;
            for (int m = 0; m < kk; ++m) {
                y_tgt += w[m] * Y_good[(size_t) dists[m].second * do_ + c];
            }
            rb[c] = ws * (y_tgt - yb[c]);
        }
    }

    // 2. Build weighted input matrix X [N, d_in] = [wp * X_good; ws * X_bad]
    std::vector<float> X((size_t) N * di);
    for (int i = 0; i < n_good; ++i) {
        const float * src = X_good + (size_t) i * di;
        float * dst = X.data() + (size_t) i * di;
        for (int c = 0; c < di; ++c) dst[c] = wp * src[c];
    }
    for (int i = 0; i < n_bad; ++i) {
        const float * src = X_bad + (size_t) i * di;
        float * dst = X.data() + (size_t) (n_good + i) * di;
        for (int c = 0; c < di; ++c) dst[c] = ws * src[c];
    }

    // 3. Gram matrix G = X @ X^T + lambda * I_N  [N, N]
    std::vector<double> G((size_t) N * N, 0.0);
    double trace = 0.0;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        const float * xi = X.data() + (size_t) i * di;
        for (int j = 0; j <= i; ++j) {
            const float * xj = X.data() + (size_t) j * di;
            double dot = 0.0;
            for (int c = 0; c < di; ++c) dot += (double) xi[c] * (double) xj[c];
            G[(size_t) i * N + j] = dot;
            G[(size_t) j * N + i] = dot;
        }
    }
    for (int i = 0; i < N; ++i) trace += G[(size_t) i * N + i];
    const double lambda = std::max(1e-6, 1e-2 * trace / (double) N);
    for (int i = 0; i < N; ++i) G[(size_t) i * N + i] += lambda;

    if (!cholesky_decompose(G, N)) return false;

    // 4. Solve G Z = E_bad -> Z [N, n_bad], then U = Z^T @ X [n_bad, d_in]
    std::vector<double> Z((size_t) n_bad * N, 0.0);
    for (int b = 0; b < n_bad; ++b) {
        std::vector<double> rhs((size_t) N, 0.0);
        rhs[n_good + b] = 1.0;
        cholesky_solve(G, N, rhs);
        for (int i = 0; i < N; ++i) Z[(size_t) b * N + i] = rhs[i];
    }

    std::vector<float> U((size_t) n_bad * di, 0.0f);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < n_bad; ++b) {
        float * urow = U.data() + (size_t) b * di;
        const double * zrow = Z.data() + (size_t) b * N;
        for (int i = 0; i < N; ++i) {
            const float z = (float) zrow[i];
            const float * xi = X.data() + (size_t) i * di;
            for (int c = 0; c < di; ++c) urow[c] += z * xi[c];
        }
    }

    // 5. Thin QR of U [n_bad, d_in] and R_b [n_bad, d_out]:
    //    U = R_u @ Q_u, R_b = R_v @ Q_v  =>  dW = R_b^T @ U = Q_v^T @ (R_v^T @ R_u) @ Q_u
    std::vector<float> Q_u, Q_v;
    std::vector<double> R_u, R_v;
    const int ku = thin_qr_rows(U,   n_bad, di,  Q_u, R_u);
    const int kv = thin_qr_rows(R_b, n_bad, do_, Q_v, R_v);
    if (ku <= 0 || kv <= 0) return false;

    // S = R_v^T @ R_u  [kv, ku]
    std::vector<double> S((size_t) kv * ku, 0.0);
    for (int i = 0; i < kv; ++i) {
        for (int j = 0; j < ku; ++j) {
            double sum = 0.0;
            for (int b = 0; b < n_bad; ++b) {
                sum += R_v[(size_t) b * n_bad + i] * R_u[(size_t) b * n_bad + j];
            }
            S[(size_t) i * ku + j] = sum;
        }
    }

    // Eigendecompose S^T @ S [ku, ku] to get right singular vectors V_s and singular values sigma
    std::vector<double> StS((size_t) ku * ku, 0.0);
    for (int i = 0; i < ku; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = 0.0;
            for (int p = 0; p < kv; ++p) sum += S[(size_t) p * ku + i] * S[(size_t) p * ku + j];
            StS[(size_t) i * ku + j] = StS[(size_t) j * ku + i] = sum;
        }
    }

    std::vector<double> evals, V_s;
    jacobi_eigen_sym(StS, ku, evals, V_s);

    std::vector<int> order((size_t) ku);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return evals[a] > evals[b]; });

    out_A.assign((size_t) r * di, 0.0f);
    out_B.assign((size_t) do_ * r, 0.0f);

    const int r_eff = std::min(r, std::min(ku, kv));
    double total_e = 0.0;
    for (int k = 0; k < r_eff; ++k) {
        if (evals[order[k]] > 1e-14) total_e += evals[order[k]];
    }
    double cum_e = 0.0;
    for (int k = 0; k < r_eff; ++k) {
        const int idx = order[k];
        const double ev = evals[idx];
        if (ev <= 1e-14) break;
        // Zero-padded adaptive effective rank: stop once top-k singular values explain >= 90% energy
        if (k >= 1 && total_e > 0.0 && cum_e >= 0.90 * total_e) break;
        cum_e += ev;
        const double sigma = std::sqrt(ev);
        const double sqrt_s = std::sqrt(sigma);
        const double inv_sqrt_s = 1.0 / sqrt_s;

        // Right singular vector v_k [ku], left singular vector u_k = (1/sigma) * S @ v_k [kv]
        // A[k, :] = sqrt(sigma) * v_k^T @ Q_u
        float * arow = out_A.data() + (size_t) k * di;
        for (int j = 0; j < ku; ++j) {
            const float coeff = (float) (sqrt_s * V_s[(size_t) j * ku + idx]);
            const float * qrow = Q_u.data() + (size_t) j * di;
            for (int c = 0; c < di; ++c) arow[c] += coeff * qrow[c];
        }

        // B[:, k] = sqrt(sigma) * Q_v^T @ u_k = (1/sqrt(sigma)) * Q_v^T @ (S @ v_k)
        std::vector<double> sv((size_t) kv, 0.0);
        for (int i = 0; i < kv; ++i) {
            double sum = 0.0;
            for (int j = 0; j < ku; ++j) sum += S[(size_t) i * ku + j] * V_s[(size_t) j * ku + idx];
            sv[i] = sum * inv_sqrt_s;
        }
        for (int i = 0; i < kv; ++i) {
            const float coeff = (float) sv[i];
            const float * qrow = Q_v.data() + (size_t) i * do_;
            for (int c = 0; c < do_; ++c) out_B[(size_t) c * r + k] += coeff * qrow[c];
        }
    }

    if (cfg.balance_norms) {
        ablit_balance_lora_norms(out_A, out_B);
    }
    return true;
}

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
    const int di = (int) d_in;
    const int do_ = (int) d_out;
    const size_t sz_A = (size_t) r * (size_t) d_in;
    const size_t sz_B = (size_t) d_out * (size_t) r;

    const int n_knn = (cfg.n_good_knn > 0 && cfg.n_good_knn < n_good) ? cfg.n_good_knn : n_good;

    std::vector<float> y_mean, y_inv_std;
    const float * inv_std_ptr = nullptr;
    if (cfg.whiten_channels && n_knn > 1) {
        ablit_compute_whitening_stats(Y_good, n_knn, do_, y_mean, y_inv_std);
        inv_std_ptr = y_inv_std.data();
    }

    bool warm_ok = false;
    if (cfg.ridge_warm_start && n_good > 0 && n_bad > 0) {
        warm_ok = ablit_dual_ridge_warm_start(
            X_good, n_good, Y_good, X_bad, n_bad, Y_bad, inv_std_ptr, d_in, d_out, cfg, out_A, out_B);
    }
    if (!warm_ok) {
        out_A.resize(sz_A);
        out_B.assign(sz_B, 0.0f);
        std::mt19937 rng(cfg.seed);
        const float bound = std::sqrt(1.0f / (float) d_in);
        std::uniform_real_distribution<float> udist(-bound, bound);
        for (float & v : out_A) v = udist(rng);
    }

    if (n_good <= 0 || n_bad <= 0 || cfg.steps <= 0) {
        return res;
    }

    // Baseline whitened distance from Y_bad to Y_good for bounded repulsion margin
    const float base_d0 = soft_knn_loss_and_grad(
        Y_bad, n_bad, Y_good, n_knn, inv_std_ptr, do_,
        cfg.neighbor_count, cfg.soft_knn_temp, 0.0f, 0.0f, nullptr);
    const float rep_margin = std::max(1e-4f, cfg.repulsion_margin_mult * base_d0);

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
    const float wd    = std::max(0.0f, cfg.weight_decay);

    for (int step = 0; step < cfg.steps; ++step) {
        matmul_ABT(X_good, out_A.data(), H_g.data(), n_good, r, di);
        matmul_ABT(X_bad,  out_A.data(), H_b.data(), n_bad,  r, di);

        matmul_ABT(H_g.data(), out_B.data(), dY_g.data(), n_good, do_, r);
        matmul_ABT(H_b.data(), out_B.data(), new_Y_b.data(), n_bad, do_, r);

        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < new_Y_b.size(); ++i) {
            new_Y_b[i] += Y_bad[i];
        }

        // Loss 1: preserve_good_weight * mean(dY_g^2)
        double mse_sum = 0.0;
        const float mse_grad_scale = (2.0f * cfg.preserve_good_weight) / (float) (n_good * do_);
        #pragma omp parallel for reduction(+:mse_sum) schedule(static)
        for (size_t i = 0; i < dY_g.size(); ++i) {
            const float d = dY_g[i];
            mse_sum += (double) d * (double) d;
            gY_g[i] = mse_grad_scale * d;
        }
        float loss_good = cfg.preserve_good_weight * (float) (mse_sum / (double) (n_good * do_));

        // Loss 1b: Fisher-weighted lm_head preservation: (alpha_fish / (N_g * d_out)) * ||W_fish dY_g^T||_F^2
        if (cfg.fisher_W && cfg.fisher_k > 0 && cfg.fisher_weight > 0.0f) {
            const int fk = cfg.fisher_k;
            const float fish_grad_scale = (2.0f * cfg.fisher_weight) / (float) (n_good * do_);
            double fish_sum = 0.0;
            #pragma omp parallel for reduction(+:fish_sum) schedule(static)
            for (int i = 0; i < n_good; ++i) {
                const float * dy = dY_g.data() + (size_t) i * do_;
                float * gy = gY_g.data() + (size_t) i * do_;
                for (int k = 0; k < fk; ++k) {
                    const float * wk = cfg.fisher_W + (size_t) k * do_;
                    float p = 0.0f;
                    for (int o = 0; o < do_; ++o) p += wk[o] * dy[o];
                    fish_sum += (double) p * (double) p;
                    const float sp = fish_grad_scale * p;
                    for (int o = 0; o < do_; ++o) gy[o] += sp * wk[o];
                }
            }
            loss_good += cfg.fisher_weight * (float) (fish_sum / (double) (n_good * do_));
        }

        // Loss 2: whitened smooth soft-kNN attraction + bounded hinge repulsion
        std::fill(gY_b.begin(), gY_b.end(), 0.0f);
        const float dist_to_good = soft_knn_loss_and_grad(
            new_Y_b.data(), n_bad, Y_good, n_knn, inv_std_ptr, do_,
            cfg.neighbor_count, cfg.soft_knn_temp, cfg.steer_bad_weight, 0.0f, gY_b.data());
        const float rep_hinge = soft_knn_loss_and_grad(
            new_Y_b.data(), n_bad, Y_bad, n_bad, inv_std_ptr, do_,
            cfg.neighbor_count, cfg.soft_knn_temp,
            cfg.steer_bad_weight * cfg.overcorrect_weight, rep_margin, gY_b.data());

        const float total_loss = loss_good + cfg.steer_bad_weight * (dist_to_good + cfg.overcorrect_weight * rep_hinge);
        if (step == 0) res.initial_loss = total_loss;
        res.final_loss = total_loss;

        std::fill(grad_B.begin(), grad_B.end(), 0.0f);
        matmul_ATB_add(gY_g.data(), H_g.data(), grad_B.data(), n_good, do_, r);
        matmul_ATB_add(gY_b.data(), H_b.data(), grad_B.data(), n_bad,  do_, r);

        matmul_AB(gY_g.data(), out_B.data(), gH_g.data(), n_good, r, do_);
        matmul_AB(gY_b.data(), out_B.data(), gH_b.data(), n_bad,  r, do_);

        std::fill(grad_A.begin(), grad_A.end(), 0.0f);
        matmul_ATB_add(gH_g.data(), X_good, grad_A.data(), n_good, r, di);
        matmul_ATB_add(gH_b.data(), X_bad,  grad_A.data(), n_bad,  r, di);

        const float progress = (float) step / (float) std::max(1, cfg.steps - 1);
        const float lr = cfg.lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * progress)));
        const float bc1 = 1.0f - std::pow(beta1, (float) (step + 1));
        const float bc2 = 1.0f - std::pow(beta2, (float) (step + 1));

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

    if (cfg.balance_norms) {
        ablit_balance_lora_norms(out_A, out_B);
    }
    return res;
}

#ifndef ABLIT_USE_CUDA
bool ablit_cuda_available() { return false; }
bool ablit_cuda_compute_base_outputs_pair(
        const float *, int, const float *, int, const float *, int64_t, int64_t, float *, float *) {
    return false;
}
bool ablit_compute_lora_ara_cuda(
        const float *, int, const float *, const float *, int, const float *,
        int64_t, int64_t, const ablit_ara_config &,
        std::vector<float> &, std::vector<float> &, ablit_ara_result &) {
    return false;
}
#endif
