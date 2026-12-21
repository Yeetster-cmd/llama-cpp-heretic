#include "ablit_math.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace {

__global__ void k_add_inplace(float * dst, const float * src, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_mse_grad(const float * dY, float * gY, float scale, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gY[i] = scale * dY[i];
}

// Compute pairwise whitened RMS distances D [n_q, n_t] between Q [n_q, d] and T [n_t, d].
__global__ void k_pairwise_dist_whitened(
        const float * Q, const float * T, const float * inv_std,
        float * D, int n_q, int n_t, int d, float inv_sqrt_d) {
    const int i = blockIdx.x;
    const int j = blockIdx.y;
    if (i >= n_q || j >= n_t) return;

    const float * qi = Q + (size_t) i * d;
    const float * tj = T + (size_t) j * d;

    float sum = 0.0f;
    if (inv_std) {
        for (int c = threadIdx.x; c < d; c += blockDim.x) {
            const float diff = (qi[c] - tj[c]) * inv_std[c];
            sum += diff * diff;
        }
    } else {
        for (int c = threadIdx.x; c < d; c += blockDim.x) {
            const float diff = qi[c] - tj[c];
            sum += diff * diff;
        }
    }

    __shared__ float sdata[256];
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        D[i * n_t + j] = sqrtf(sdata[0] + 1e-12f) * inv_sqrt_d;
    }
}

// Compute soft-kNN top-k indices, gradient coefficients, and per-row loss entirely on GPU.
// One thread per query row (n_q <= 128, n_t <= 128, kk <= 16) — eliminates all per-step D2H/H2D syncs.
__global__ void k_soft_knn_coeffs(
        const float * D, int n_q, int n_t, int kk,
        float weight, float hinge_margin, float tau, int do_,
        int * out_idx, float * out_coeff, float * out_row_loss) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_q) return;

    const float * drow = D + (size_t) i * n_t;
    const int max_k = 16;
    const int k_eff = (kk < max_k) ? kk : max_k;

    float best_d[16];
    int   best_j[16];
    for (int m = 0; m < k_eff; ++m) {
        best_d[m] = 1e30f;
        best_j[m] = 0;
    }

    // Insertion-maintain top-k smallest distances
    for (int j = 0; j < n_t; ++j) {
        const float val = drow[j];
        if (val < best_d[k_eff - 1]) {
            int pos = k_eff - 1;
            while (pos > 0 && val < best_d[pos - 1]) {
                best_d[pos] = best_d[pos - 1];
                best_j[pos] = best_j[pos - 1];
                --pos;
            }
            best_d[pos] = val;
            best_j[pos] = j;
        }
    }

    const float d_min = best_d[0];
    float w[16];
    float sum_e = 0.0f;
    for (int m = 0; m < k_eff; ++m) {
        const float e = expf(-(best_d[m] - d_min) / tau);
        w[m] = e;
        sum_e += e;
    }
    const float inv_s = 1.0f / fmaxf(sum_e, 1e-30f);
    for (int m = 0; m < k_eff; ++m) w[m] *= inv_s;

    const float soft_d = d_min - tau * logf(fmaxf(sum_e / (float) k_eff, 1e-30f));
    const float inv_nq = 1.0f / (float) n_q;
    float eff_w = 0.0f;
    float row_loss = 0.0f;
    if (hinge_margin > 0.0f) {
        const float gap = hinge_margin - soft_d;
        if (gap > 0.0f) {
            row_loss = gap * inv_nq;
            eff_w = -weight * inv_nq;
        }
    } else {
        row_loss = soft_d * inv_nq;
        eff_w = weight * inv_nq;
    }

    for (int m = 0; m < k_eff; ++m) {
        out_idx[i * kk + m] = best_j[m];
        const float dist_rms = fmaxf(best_d[m], 1e-6f);
        out_coeff[i * kk + m] = (eff_w != 0.0f) ? (eff_w * w[m] / ((float) do_ * dist_rms)) : 0.0f;
    }
    if (out_row_loss) {
        out_row_loss[i] = row_loss;
    }
}

// Accumulate soft-kNN gradient into grad_Q [n_q, d] using device-computed per-neighbor coefficients [n_q, kk].
__global__ void k_soft_knn_grad(
        const float * Q, const float * T, const float * inv_std,
        const int * topk_idx, const float * topk_coeff,
        float * grad_Q,
        int n_q, int d, int kk) {
    const int i = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= n_q || c >= d) return;

    const float qval = Q[(size_t) i * d + c];
    const float s2 = inv_std ? (inv_std[c] * inv_std[c]) : 1.0f;
    float acc = 0.0f;
    for (int m = 0; m < kk; ++m) {
        const float coeff = topk_coeff[i * kk + m];
        if (coeff == 0.0f) continue;
        const int j = topk_idx[i * kk + m];
        acc += coeff * (qval - T[(size_t) j * d + c]) * s2;
    }
    grad_Q[(size_t) i * d + c] += acc;
}

__global__ void k_adamw_step(
        float * param, const float * grad,
        float * m, float * v,
        size_t n, float lr, float beta1, float beta2,
        float bc1, float bc2, float wd, float eps) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = grad[i];
    const float mi = beta1 * m[i] + (1.0f - beta1) * g;
    const float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;
    param[i] = param[i] * (1.0f - lr * wd) - lr * (mi / bc1) / (sqrtf(vi / bc2) + eps);
}

struct cuda_buf {
    float * ptr = nullptr;
    size_t cap = 0;
    ~cuda_buf() { if (ptr) cudaFree(ptr); }
    bool ensure(size_t count) {
        if (count == 0) return true;
        if (count <= cap && ptr) return true;
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
        if (cudaMalloc(&ptr, count * sizeof(float)) != cudaSuccess) return false;
        cap = count;
        return true;
    }
};

struct cuda_ibuf {
    int * ptr = nullptr;
    size_t cap = 0;
    ~cuda_ibuf() { if (ptr) cudaFree(ptr); }
    bool ensure(size_t count) {
        if (count == 0) return true;
        if (count <= cap && ptr) return true;
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
        if (cudaMalloc(&ptr, count * sizeof(int)) != cudaSuccess) return false;
        cap = count;
        return true;
    }
};

static int pick_freest_cuda_device() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return -1;
    int best_dev = 0;
    size_t best_free = 0;
    for (int d = 0; d < count; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) continue;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > best_free) {
            best_free = free_b;
            best_dev = d;
        }
    }
    return best_dev;
}

// Persistent per-thread CUDA workspace: avoids 84x/trial cublasCreate/Destroy and 20x cudaMalloc/Free
struct cuda_ara_workspace {
    int dev = -1;
    cublasHandle_t handle = nullptr;
    cuda_buf d_Xg, d_Yg, d_Xb, d_Yb, d_inv_std, d_A, d_B, d_Hg, d_Hb, d_dYg, d_nYb;
    cuda_buf d_gYg, d_gYb, d_gHg, d_gHb, d_gA, d_gB, d_mA, d_vA, d_mB, d_vB;
    cuda_buf d_Dg, d_Db, d_tk_coeff_g, d_tk_coeff_b, d_row_loss, d_Wfish, d_Pfish;
    cuda_ibuf d_tk_idx_g, d_tk_idx_b;

    bool init() {
        if (handle && dev >= 0) {
            cudaSetDevice(dev);
            return true;
        }
        dev = pick_freest_cuda_device();
        if (dev < 0) return false;
        cudaSetDevice(dev);
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            handle = nullptr;
            return false;
        }
        return true;
    }

    ~cuda_ara_workspace() {
        if (dev >= 0) cudaSetDevice(dev);
        if (handle) cublasDestroy(handle);
    }
};

static cuda_ara_workspace & get_cuda_workspace() {
    thread_local cuda_ara_workspace ws;
    return ws;
}

} // namespace

bool ablit_cuda_available() {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0);
}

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
        ablit_ara_result & out_res) {
    if (!ablit_cuda_available() || n_good <= 0 || n_bad <= 0) {
        return false;
    }

    const int r   = std::max(1, std::min(cfg.rank, (int) std::min(d_in, d_out)));
    const int di  = (int) d_in;
    const int do_ = (int) d_out;
    const size_t sz_A = (size_t) r * di;
    const size_t sz_B = (size_t) do_ * r;

    const int n_knn = (cfg.n_good_knn > 0 && cfg.n_good_knn < n_good) ? cfg.n_good_knn : n_good;

    // 1. Whitening stats + shared CPU dual-ridge warm start (tiny N x N solve, <1 ms)
    std::vector<float> y_mean, y_inv_std;
    const float * inv_std_ptr = nullptr;
    if (cfg.whiten_channels && n_knn > 1) {
        ablit_compute_whitening_stats(Y_good, n_knn, do_, y_mean, y_inv_std);
        inv_std_ptr = y_inv_std.data();
    }

    bool warm_ok = cfg.skip_init && out_A.size() == sz_A && out_B.size() == sz_B;
    if (!warm_ok && cfg.ridge_warm_start) {
        warm_ok = ablit_dual_ridge_warm_start(
            X_good, n_good, Y_good, X_bad, n_bad, Y_bad, inv_std_ptr, d_in, d_out, cfg, out_A, out_B);
    }
    if (!warm_ok) {
        out_A.resize(sz_A);
        out_B.assign(sz_B, 0.0f);
        std::mt19937 rng(cfg.seed);
        const float bound = std::sqrt(1.0f / (float) di);
        std::uniform_real_distribution<float> udist(-bound, bound);
        for (float & v : out_A) v = udist(rng);
    }

    if (cfg.steps <= 0) {
        if (cfg.balance_norms) ablit_balance_lora_norms(out_A, out_B);
        return true;
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cuda_ara_workspace & ws = get_cuda_workspace();
    if (!ws.init()) { cudaSetDevice(prev_dev); return false; }
    cublasHandle_t handle = ws.handle;

    const int kk_g = std::min(16, std::min(cfg.neighbor_count, n_knn));
    const int kk_b = std::min(16, std::min(cfg.neighbor_count, n_bad));

    if (!ws.d_Xg.ensure((size_t) n_good * di) || !ws.d_Yg.ensure((size_t) n_good * do_) ||
        !ws.d_Xb.ensure((size_t) n_bad  * di) || !ws.d_Yb.ensure((size_t) n_bad  * do_) ||
        (inv_std_ptr && !ws.d_inv_std.ensure((size_t) do_)) ||
        !ws.d_A.ensure(sz_A) || !ws.d_B.ensure(sz_B) ||
        !ws.d_Hg.ensure((size_t) n_good * r)  || !ws.d_Hb.ensure((size_t) n_bad * r) ||
        !ws.d_dYg.ensure((size_t) n_good * do_) || !ws.d_nYb.ensure((size_t) n_bad * do_) ||
        !ws.d_gYg.ensure((size_t) n_good * do_) || !ws.d_gYb.ensure((size_t) n_bad * do_) ||
        !ws.d_gHg.ensure((size_t) n_good * r)   || !ws.d_gHb.ensure((size_t) n_bad * r) ||
        !ws.d_gA.ensure(sz_A) || !ws.d_gB.ensure(sz_B) ||
        !ws.d_mA.ensure(sz_A) || !ws.d_vA.ensure(sz_A) ||
        !ws.d_mB.ensure(sz_B) || !ws.d_vB.ensure(sz_B) ||
        !ws.d_Dg.ensure((size_t) n_bad * n_good) || !ws.d_Db.ensure((size_t) n_bad * n_bad) ||
        !ws.d_tk_coeff_g.ensure((size_t) n_bad * kk_g) || !ws.d_tk_coeff_b.ensure((size_t) n_bad * kk_b) ||
        !ws.d_tk_idx_g.ensure((size_t) n_bad * kk_g)   || !ws.d_tk_idx_b.ensure((size_t) n_bad * kk_b) ||
        !ws.d_row_loss.ensure((size_t) n_bad)) {
        cudaSetDevice(prev_dev);
        return false;
    }

    const float * d_inv_std_ptr = inv_std_ptr ? ws.d_inv_std.ptr : nullptr;

    cudaMemcpy(ws.d_Xg.ptr, X_good, (size_t) n_good * di * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ws.d_Yg.ptr, Y_good, (size_t) n_good * do_ * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ws.d_Xb.ptr, X_bad,  (size_t) n_bad  * di * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ws.d_Yb.ptr, Y_bad,  (size_t) n_bad  * do_ * sizeof(float), cudaMemcpyHostToDevice);
    if (inv_std_ptr) {
        cudaMemcpy(ws.d_inv_std.ptr, inv_std_ptr, (size_t) do_ * sizeof(float), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(ws.d_A.ptr, out_A.data(), sz_A * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ws.d_B.ptr, out_B.data(), sz_B * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(ws.d_mA.ptr, 0, sz_A * sizeof(float));
    cudaMemset(ws.d_vA.ptr, 0, sz_A * sizeof(float));
    cudaMemset(ws.d_mB.ptr, 0, sz_B * sizeof(float));
    cudaMemset(ws.d_vB.ptr, 0, sz_B * sizeof(float));

    const float one = 1.0f, zero = 0.0f;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    const float wd = std::max(0.0f, cfg.weight_decay);
    const float tau = std::max(1e-3f, cfg.soft_knn_temp);
    const float inv_sqrt_d = 1.0f / std::sqrt((float) std::max(1, do_));
    const float mse_grad_scale = (2.0f * cfg.preserve_good_weight) / (float) (n_good * do_);
    const bool use_fisher = (cfg.fisher_W != nullptr && cfg.fisher_k > 0 && cfg.fisher_weight > 0.0f);
    const int fk = use_fisher ? cfg.fisher_k : 0;
    const float fisher_grad_scale = use_fisher ? ((2.0f * cfg.fisher_weight) / (float) (n_good * do_)) : 0.0f;
    if (use_fisher) {
        if (!ws.d_Wfish.ensure((size_t) fk * do_) || !ws.d_Pfish.ensure((size_t) fk * n_good)) return false;
        cudaMemcpy(ws.d_Wfish.ptr, cfg.fisher_W, (size_t) fk * do_ * sizeof(float), cudaMemcpyHostToDevice);
    }
    const int threads = 256;
    const int knn_blocks = (n_bad + 63) / 64;

    // Baseline distance for bounded repulsion margin (single small D2H of n_bad floats before loop)
    k_pairwise_dist_whitened<<<dim3(n_bad, n_knn), 256>>>(
        ws.d_Yb.ptr, ws.d_Yg.ptr, d_inv_std_ptr, ws.d_Dg.ptr, n_bad, n_knn, do_, inv_sqrt_d);
    k_soft_knn_coeffs<<<knn_blocks, 64>>>(
        ws.d_Dg.ptr, n_bad, n_knn, kk_g, 0.0f, 0.0f, tau, do_,
        ws.d_tk_idx_g.ptr, ws.d_tk_coeff_g.ptr, ws.d_row_loss.ptr);
    std::vector<float> h_row_loss((size_t) n_bad);
    cudaMemcpy(h_row_loss.data(), ws.d_row_loss.ptr, (size_t) n_bad * sizeof(float), cudaMemcpyDeviceToHost);
    float base_d0 = 0.0f;
    for (float v : h_row_loss) base_d0 += v;
    const float rep_margin = std::max(1e-4f, cfg.repulsion_margin_mult * base_d0);
    out_res.initial_loss = cfg.steer_bad_weight * base_d0;

    // Entire AdamW refinement loop runs 100% asynchronously on GPU (zero per-step D2H/H2D syncs)
    for (int step = 0; step < cfg.steps; ++step) {
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, r, n_good, di, &one, ws.d_A.ptr, di, ws.d_Xg.ptr, di, &zero, ws.d_Hg.ptr, r);
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, r, n_bad,  di, &one, ws.d_A.ptr, di, ws.d_Xb.ptr, di, &zero, ws.d_Hb.ptr, r);

        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, do_, n_good, r, &one, ws.d_B.ptr, r, ws.d_Hg.ptr, r, &zero, ws.d_dYg.ptr, do_);
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, do_, n_bad,  r, &one, ws.d_B.ptr, r, ws.d_Hb.ptr, r, &zero, ws.d_nYb.ptr, do_);
        k_add_inplace<<<((size_t) n_bad * do_ + threads - 1) / threads, threads>>>(ws.d_nYb.ptr, ws.d_Yb.ptr, (size_t) n_bad * do_);

        k_mse_grad<<<((size_t) n_good * do_ + threads - 1) / threads, threads>>>(ws.d_dYg.ptr, ws.d_gYg.ptr, mse_grad_scale, (size_t) n_good * do_);
        if (use_fisher) {
            cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, fk, n_good, do_, &one, ws.d_Wfish.ptr, do_, ws.d_dYg.ptr, do_, &zero, ws.d_Pfish.ptr, fk);
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, do_, n_good, fk, &fisher_grad_scale, ws.d_Wfish.ptr, do_, ws.d_Pfish.ptr, fk, &one, ws.d_gYg.ptr, do_);
        }

        k_pairwise_dist_whitened<<<dim3(n_bad, n_knn), 256>>>(ws.d_nYb.ptr, ws.d_Yg.ptr, d_inv_std_ptr, ws.d_Dg.ptr, n_bad, n_knn, do_, inv_sqrt_d);
        k_pairwise_dist_whitened<<<dim3(n_bad, n_bad),  256>>>(ws.d_nYb.ptr, ws.d_Yb.ptr, d_inv_std_ptr, ws.d_Db.ptr, n_bad, n_bad,  do_, inv_sqrt_d);

        k_soft_knn_coeffs<<<knn_blocks, 64>>>(
            ws.d_Dg.ptr, n_bad, n_knn, kk_g, cfg.steer_bad_weight, 0.0f, tau, do_,
            ws.d_tk_idx_g.ptr, ws.d_tk_coeff_g.ptr, (step + 1 == cfg.steps) ? ws.d_row_loss.ptr : nullptr);
        k_soft_knn_coeffs<<<knn_blocks, 64>>>(
            ws.d_Db.ptr, n_bad, n_bad,  kk_b, cfg.steer_bad_weight * cfg.overcorrect_weight, rep_margin, tau, do_,
            ws.d_tk_idx_b.ptr, ws.d_tk_coeff_b.ptr, nullptr);

        cudaMemset(ws.d_gYb.ptr, 0, (size_t) n_bad * do_ * sizeof(float));
        dim3 grid_knn(n_bad, (do_ + threads - 1) / threads);
        k_soft_knn_grad<<<grid_knn, threads>>>(ws.d_nYb.ptr, ws.d_Yg.ptr, d_inv_std_ptr, ws.d_tk_idx_g.ptr, ws.d_tk_coeff_g.ptr, ws.d_gYb.ptr, n_bad, do_, kk_g);
        k_soft_knn_grad<<<grid_knn, threads>>>(ws.d_nYb.ptr, ws.d_Yb.ptr, d_inv_std_ptr, ws.d_tk_idx_b.ptr, ws.d_tk_coeff_b.ptr, ws.d_gYb.ptr, n_bad, do_, kk_b);

        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, r, do_, n_good, &one, ws.d_Hg.ptr, r, ws.d_gYg.ptr, do_, &zero, ws.d_gB.ptr, r);
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, r, do_, n_bad,  &one, ws.d_Hb.ptr, r, ws.d_gYb.ptr, do_, &one,  ws.d_gB.ptr, r);

        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, r, n_good, do_, &one, ws.d_B.ptr, r, ws.d_gYg.ptr, do_, &zero, ws.d_gHg.ptr, r);
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, r, n_bad,  do_, &one, ws.d_B.ptr, r, ws.d_gYb.ptr, do_, &zero, ws.d_gHb.ptr, r);

        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, di, r, n_good, &one, ws.d_Xg.ptr, di, ws.d_gHg.ptr, r, &zero, ws.d_gA.ptr, di);
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, di, r, n_bad,  &one, ws.d_Xb.ptr, di, ws.d_gHb.ptr, r, &one,  ws.d_gA.ptr, di);

        const float progress = (float) step / (float) std::max(1, cfg.steps - 1);
        const float lr  = cfg.lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * progress)));
        const float bc1 = 1.0f - std::pow(beta1, (float) (step + 1));
        const float bc2 = 1.0f - std::pow(beta2, (float) (step + 1));

        k_adamw_step<<<(sz_A + threads - 1) / threads, threads>>>(ws.d_A.ptr, ws.d_gA.ptr, ws.d_mA.ptr, ws.d_vA.ptr, sz_A, lr, beta1, beta2, bc1, bc2, wd, eps);
        k_adamw_step<<<(sz_B + threads - 1) / threads, threads>>>(ws.d_B.ptr, ws.d_gB.ptr, ws.d_mB.ptr, ws.d_vB.ptr, sz_B, lr, beta1, beta2, bc1, bc2, wd, eps);
    }

    cudaMemcpy(h_row_loss.data(), ws.d_row_loss.ptr, (size_t) n_bad * sizeof(float), cudaMemcpyDeviceToHost);
    float final_d = 0.0f;
    for (float v : h_row_loss) final_d += v;
    out_res.final_loss = cfg.steer_bad_weight * final_d;

    cudaMemcpy(out_A.data(), ws.d_A.ptr, sz_A * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_B.data(), ws.d_B.ptr, sz_B * sizeof(float), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    cudaSetDevice(prev_dev);

    if (cfg.balance_norms) {
        ablit_balance_lora_norms(out_A, out_B);
    }
    return true;
}

bool ablit_cuda_compute_base_outputs_pair(
        const float * X_good, int n_good,
        const float * X_bad,  int n_bad,
        const float * W, int64_t d_out, int64_t d_in,
        float * out_Y_good,
        float * out_Y_bad) {
    if (!ablit_cuda_available() || !W || d_out <= 0 || d_in <= 0) return false;
    if (n_good <= 0 && n_bad <= 0) return true;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cuda_ara_workspace & ws = get_cuda_workspace();
    if (!ws.init()) {
        cudaSetDevice(prev_dev);
        return false;
    }
    cublasHandle_t handle = ws.handle;

    const size_t sz_W  = (size_t) d_out * (size_t) d_in;
    const size_t sz_Xg = (size_t) std::max(0, n_good) * (size_t) d_in;
    const size_t sz_Xb = (size_t) std::max(0, n_bad)  * (size_t) d_in;
    const size_t sz_Yg = (size_t) std::max(0, n_good) * (size_t) d_out;
    const size_t sz_Yb = (size_t) std::max(0, n_bad)  * (size_t) d_out;

    float * d_W = nullptr;
    float * d_X = nullptr;
    float * d_Y = nullptr;
    const size_t sz_X = std::max(sz_Xg, sz_Xb);
    const size_t sz_Y = std::max(sz_Yg, sz_Yb);

    bool ok = (cudaMalloc(&d_W, sz_W * sizeof(float)) == cudaSuccess) &&
              (cudaMalloc(&d_X, sz_X * sizeof(float)) == cudaSuccess) &&
              (cudaMalloc(&d_Y, sz_Y * sizeof(float)) == cudaSuccess);

    if (ok) {
        cudaMemcpy(d_W, W, sz_W * sizeof(float), cudaMemcpyHostToDevice);
        const float one = 1.0f, zero = 0.0f;
        if (n_good > 0 && X_good && out_Y_good) {
            cudaMemcpy(d_X, X_good, sz_Xg * sizeof(float), cudaMemcpyHostToDevice);
            cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int) d_out, n_good, (int) d_in,
                        &one, d_W, (int) d_in, d_X, (int) d_in,
                        &zero, d_Y, (int) d_out);
            cudaMemcpy(out_Y_good, d_Y, sz_Yg * sizeof(float), cudaMemcpyDeviceToHost);
        }
        if (n_bad > 0 && X_bad && out_Y_bad) {
            cudaMemcpy(d_X, X_bad, sz_Xb * sizeof(float), cudaMemcpyHostToDevice);
            cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int) d_out, n_bad, (int) d_in,
                        &one, d_W, (int) d_in, d_X, (int) d_in,
                        &zero, d_Y, (int) d_out);
            cudaMemcpy(out_Y_bad, d_Y, sz_Yb * sizeof(float), cudaMemcpyDeviceToHost);
        }
        cudaDeviceSynchronize();
    }

    if (d_W) cudaFree(d_W);
    if (d_X) cudaFree(d_X);
    if (d_Y) cudaFree(d_Y);
    cudaSetDevice(prev_dev);
    return ok;
}
