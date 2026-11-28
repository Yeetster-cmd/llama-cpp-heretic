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

// Compute pairwise squared distances D [n_q, n_t] between Q [n_q, d] and T [n_t, d]
// One block per (i, j) pair! Since n_q, n_t <= 64, grid is tiny (<= 4096 blocks).
__global__ void k_pairwise_dist(const float * Q, const float * T, float * D, int n_q, int n_t, int d) {
    const int i = blockIdx.x;
    const int j = blockIdx.y;
    if (i >= n_q || j >= n_t) return;

    const float * qi = Q + (size_t) i * d;
    const float * tj = T + (size_t) j * d;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        const float diff = qi[c] - tj[c];
        sum += diff * diff;
    }

    __shared__ float sdata[256];
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        D[i * n_t + j] = sqrtf(sdata[0] + 1e-12f);
    }
}

// Accumulate k-NN gradient into grad_Q [n_q, d] using host-selected top-k indices [n_q, kk] and dists [n_q, kk]
__global__ void k_knn_grad(
        const float * Q, const float * T,
        const int * topk_idx, const float * topk_dist,
        float * grad_Q,
        int n_q, int d, int kk, float inv_norm) {
    const int i = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= n_q || c >= d) return;

    const float qval = Q[(size_t) i * d + c];
    float acc = 0.0f;
    for (int m = 0; m < kk; ++m) {
        const int j = topk_idx[i * kk + m];
        const float dist = fmaxf(topk_dist[i * kk + m], 1e-6f);
        const float coeff = inv_norm / dist;
        acc += coeff * (qval - T[(size_t) j * d + c]);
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
    ~cuda_buf() { if (ptr) cudaFree(ptr); }
    bool alloc(size_t count) { return cudaMalloc(&ptr, count * sizeof(float)) == cudaSuccess; }
};

struct cuda_ibuf {
    int * ptr = nullptr;
    ~cuda_ibuf() { if (ptr) cudaFree(ptr); }
    bool alloc(size_t count) { return cudaMalloc(&ptr, count * sizeof(int)) == cudaSuccess; }
};

struct cublas_scoped {
    cublasHandle_t handle = nullptr;
    cublas_scoped() { cublasCreate(&handle); }
    ~cublas_scoped() { if (handle) cublasDestroy(handle); }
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

} // namespace

bool ablit_cuda_available() {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0);
}

bool ablit_matmul_ABT_cuda(const float * X, const float * W, float * Y, int n, int64_t d_out, int64_t d_in) {
    if (!ablit_cuda_available() || n <= 0 || d_out <= 0 || d_in <= 0) return false;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    const int dev = pick_freest_cuda_device();
    if (dev < 0) return false;
    cudaSetDevice(dev);

    cublas_scoped cb;
    if (!cb.handle) { cudaSetDevice(prev_dev); return false; }

    cuda_buf d_X, d_W, d_Y;
    if (!d_X.alloc((size_t) n * d_in) || !d_W.alloc((size_t) d_out * d_in) || !d_Y.alloc((size_t) n * d_out)) {
        cudaSetDevice(prev_dev);
        return false;
    }
    cudaMemcpy(d_X.ptr, X, (size_t) n * d_in * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_W.ptr, W, (size_t) d_out * d_in * sizeof(float), cudaMemcpyHostToDevice);
    const float one = 1.0f, zero = 0.0f;
    cublasSgemm(cb.handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) d_out, n, (int) d_in,
                &one, d_W.ptr, (int) d_in, d_X.ptr, (int) d_in, &zero, d_Y.ptr, (int) d_out);
    cudaMemcpy(Y, d_Y.ptr, (size_t) n * d_out * sizeof(float), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    cudaSetDevice(prev_dev);
    return true;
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
    if (!ablit_cuda_available() || n_good <= 0 || n_bad <= 0 || cfg.steps <= 0) {
        return false;
    }

    const int r   = std::max(1, std::min(cfg.rank, (int) std::min(d_in, d_out)));
    const int di  = (int) d_in;
    const int do_ = (int) d_out;
    const size_t sz_A = (size_t) r * di;
    const size_t sz_B = (size_t) do_ * r;

    // Deterministic Kaiming init for A, zero init for B
    out_A.resize(sz_A);
    out_B.assign(sz_B, 0.0f);
    std::mt19937 rng(cfg.seed);
    const float bound = std::sqrt(1.0f / (float) di);
    std::uniform_real_distribution<float> udist(-bound, bound);
    for (float & v : out_A) v = udist(rng);

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    const int dev = pick_freest_cuda_device();
    if (dev < 0) return false;
    cudaSetDevice(dev);

    cublas_scoped cb;
    cublasHandle_t handle = cb.handle;
    if (!handle) { cudaSetDevice(prev_dev); return false; }

    const int kk_g = std::min(cfg.neighbor_count, n_good);
    const int kk_b = std::min(cfg.neighbor_count, n_bad);

    cuda_buf d_Xg, d_Yg, d_Xb, d_Yb, d_A, d_B, d_Hg, d_Hb, d_dYg, d_nYb;
    cuda_buf d_gYg, d_gYb, d_gHg, d_gHb, d_gA, d_gB, d_mA, d_vA, d_mB, d_vB;
    cuda_buf d_Dg, d_Db, d_tk_dist_g, d_tk_dist_b;
    cuda_ibuf d_tk_idx_g, d_tk_idx_b;

    if (!d_Xg.alloc((size_t) n_good * di) || !d_Yg.alloc((size_t) n_good * do_) ||
        !d_Xb.alloc((size_t) n_bad  * di) || !d_Yb.alloc((size_t) n_bad  * do_) ||
        !d_A.alloc(sz_A) || !d_B.alloc(sz_B) ||
        !d_Hg.alloc((size_t) n_good * r)  || !d_Hb.alloc((size_t) n_bad * r) ||
        !d_dYg.alloc((size_t) n_good * do_) || !d_nYb.alloc((size_t) n_bad * do_) ||
        !d_gYg.alloc((size_t) n_good * do_) || !d_gYb.alloc((size_t) n_bad * do_) ||
        !d_gHg.alloc((size_t) n_good * r)   || !d_gHb.alloc((size_t) n_bad * r) ||
        !d_gA.alloc(sz_A) || !d_gB.alloc(sz_B) ||
        !d_mA.alloc(sz_A) || !d_vA.alloc(sz_A) ||
        !d_mB.alloc(sz_B) || !d_vB.alloc(sz_B) ||
        !d_Dg.alloc((size_t) n_bad * n_good) || !d_Db.alloc((size_t) n_bad * n_bad) ||
        !d_tk_dist_g.alloc((size_t) n_bad * kk_g) || !d_tk_dist_b.alloc((size_t) n_bad * kk_b) ||
        !d_tk_idx_g.alloc((size_t) n_bad * kk_g)  || !d_tk_idx_b.alloc((size_t) n_bad * kk_b)) {
        return false;
    }

    cudaMemcpy(d_Xg.ptr, X_good, (size_t) n_good * di * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Yg.ptr, Y_good, (size_t) n_good * do_ * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Xb.ptr, X_bad,  (size_t) n_bad  * di * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Yb.ptr, Y_bad,  (size_t) n_bad  * do_ * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_A.ptr,  out_A.data(), sz_A * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_B.ptr,  0, sz_B * sizeof(float));
    cudaMemset(d_mA.ptr, 0, sz_A * sizeof(float));
    cudaMemset(d_vA.ptr, 0, sz_A * sizeof(float));
    cudaMemset(d_mB.ptr, 0, sz_B * sizeof(float));
    cudaMemset(d_vB.ptr, 0, sz_B * sizeof(float));

    std::vector<float> h_Dg((size_t) n_bad * n_good), h_Db((size_t) n_bad * n_bad);
    std::vector<int>   h_tk_idx_g((size_t) n_bad * kk_g), h_tk_idx_b((size_t) n_bad * kk_b);
    std::vector<float> h_tk_dist_g((size_t) n_bad * kk_g), h_tk_dist_b((size_t) n_bad * kk_b);

    const float one = 1.0f, zero = 0.0f;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, wd = 0.05f;
    const float inv_sqrt_d = 1.0f / std::sqrt((float) std::max(1, do_));
    const float mse_grad_scale = (2.0f * cfg.preserve_good_weight) / (float) (n_good * do_);

    auto select_topk = [](const std::vector<float> & D, int n_q, int n_t, int kk,
                          std::vector<int> & out_idx, std::vector<float> & out_dist) -> float {
        double sum = 0.0;
        std::vector<std::pair<float, int>> row((size_t) n_t);
        for (int i = 0; i < n_q; ++i) {
            for (int j = 0; j < n_t; ++j) row[j] = { D[i * n_t + j], j };
            std::nth_element(row.begin(), row.begin() + kk, row.end());
            for (int m = 0; m < kk; ++m) {
                out_dist[i * kk + m] = row[m].first;
                out_idx[i * kk + m]  = row[m].second;
                sum += row[m].first;
            }
        }
        return (float) (sum / (double) (n_q * kk));
    };

    const int threads = 256;
    for (int step = 0; step < cfg.steps; ++step) {
        // H_g = X_g @ A^T [n_good, r], H_b = X_b @ A^T [n_bad, r]
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, r, n_good, di, &one, d_A.ptr, di, d_Xg.ptr, di, &zero, d_Hg.ptr, r);
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, r, n_bad,  di, &one, d_A.ptr, di, d_Xb.ptr, di, &zero, d_Hb.ptr, r);

        // dY_g = H_g @ B^T [n_good, do_], nY_b = Y_b + H_b @ B^T [n_bad, do_]
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, do_, n_good, r, &one, d_B.ptr, r, d_Hg.ptr, r, &zero, d_dYg.ptr, do_);
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, do_, n_bad,  r, &one, d_B.ptr, r, d_Hb.ptr, r, &zero, d_nYb.ptr, do_);
        k_add_inplace<<<((size_t) n_bad * do_ + threads - 1) / threads, threads>>>(d_nYb.ptr, d_Yb.ptr, (size_t) n_bad * do_);

        // MSE grad on dY_g
        k_mse_grad<<<((size_t) n_good * do_ + threads - 1) / threads, threads>>>(d_dYg.ptr, d_gYg.ptr, mse_grad_scale, (size_t) n_good * do_);

        // Pairwise distances on GPU
        k_pairwise_dist<<<dim3(n_bad, n_good), 256>>>(d_nYb.ptr, d_Yg.ptr, d_Dg.ptr, n_bad, n_good, do_);
        k_pairwise_dist<<<dim3(n_bad, n_bad),  256>>>(d_nYb.ptr, d_Yb.ptr, d_Db.ptr, n_bad, n_bad,  do_);
        cudaMemcpy(h_Dg.data(), d_Dg.ptr, h_Dg.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_Db.data(), d_Db.ptr, h_Db.size() * sizeof(float), cudaMemcpyDeviceToHost);

        const float dist_g = select_topk(h_Dg, n_bad, n_good, kk_g, h_tk_idx_g, h_tk_dist_g) * inv_sqrt_d;
        const float dist_b = select_topk(h_Db, n_bad, n_bad,  kk_b, h_tk_idx_b, h_tk_dist_b) * inv_sqrt_d;
        const float approx_loss = cfg.steer_bad_weight * (dist_g - cfg.overcorrect_weight * dist_b);
        if (step == 0) out_res.initial_loss = approx_loss;
        out_res.final_loss = approx_loss;

        cudaMemcpy(d_tk_idx_g.ptr,  h_tk_idx_g.data(),  h_tk_idx_g.size()  * sizeof(int),   cudaMemcpyHostToDevice);
        cudaMemcpy(d_tk_dist_g.ptr, h_tk_dist_g.data(), h_tk_dist_g.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tk_idx_b.ptr,  h_tk_idx_b.data(),  h_tk_idx_b.size()  * sizeof(int),   cudaMemcpyHostToDevice);
        cudaMemcpy(d_tk_dist_b.ptr, h_tk_dist_b.data(), h_tk_dist_b.size() * sizeof(float), cudaMemcpyHostToDevice);

        cudaMemset(d_gYb.ptr, 0, (size_t) n_bad * do_ * sizeof(float));
        dim3 grid_knn(n_bad, (do_ + threads - 1) / threads);
        k_knn_grad<<<grid_knn, threads>>>(d_nYb.ptr, d_Yg.ptr, d_tk_idx_g.ptr, d_tk_dist_g.ptr, d_gYb.ptr,
            n_bad, do_, kk_g, (cfg.steer_bad_weight * inv_sqrt_d) / (float) (n_bad * kk_g));
        k_knn_grad<<<grid_knn, threads>>>(d_nYb.ptr, d_Yb.ptr, d_tk_idx_b.ptr, d_tk_dist_b.ptr, d_gYb.ptr,
            n_bad, do_, kk_b, (-cfg.steer_bad_weight * cfg.overcorrect_weight * inv_sqrt_d) / (float) (n_bad * kk_b));

        // Backward: grad_B = gY_g^T @ H_g + gY_b^T @ H_b [do_, r]
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, r, do_, n_good, &one, d_Hg.ptr, r, d_gYg.ptr, do_, &zero, d_gB.ptr, r);
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, r, do_, n_bad,  &one, d_Hb.ptr, r, d_gYb.ptr, do_, &one,  d_gB.ptr, r);

        // gH_g = gY_g @ B [n_good, r], gH_b = gY_b @ B [n_bad, r]
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, r, n_good, do_, &one, d_B.ptr, r, d_gYg.ptr, do_, &zero, d_gHg.ptr, r);
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, r, n_bad,  do_, &one, d_B.ptr, r, d_gYb.ptr, do_, &zero, d_gHb.ptr, r);

        // grad_A = gH_g^T @ X_g + gH_b^T @ X_b [r, di]
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, di, r, n_good, &one, d_Xg.ptr, di, d_gHg.ptr, r, &zero, d_gA.ptr, di);
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, di, r, n_bad,  &one, d_Xb.ptr, di, d_gHb.ptr, r, &one,  d_gA.ptr, di);

        // AdamW step
        const float progress = (float) step / (float) std::max(1, cfg.steps - 1);
        const float lr  = cfg.lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * progress)));
        const float bc1 = 1.0f - std::pow(beta1, (float) (step + 1));
        const float bc2 = 1.0f - std::pow(beta2, (float) (step + 1));

        k_adamw_step<<<(sz_A + threads - 1) / threads, threads>>>(d_A.ptr, d_gA.ptr, d_mA.ptr, d_vA.ptr, sz_A, lr, beta1, beta2, bc1, bc2, wd, eps);
        k_adamw_step<<<(sz_B + threads - 1) / threads, threads>>>(d_B.ptr, d_gB.ptr, d_mB.ptr, d_vB.ptr, sz_B, lr, beta1, beta2, bc1, bc2, wd, eps);
    }

    cudaMemcpy(out_A.data(), d_A.ptr, sz_A * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_B.data(), d_B.ptr, sz_B * sizeof(float), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    cudaSetDevice(prev_dev);
    return true;
}
