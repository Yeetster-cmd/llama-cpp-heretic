#include "ablit_basalt_runtime.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace heretic {

namespace {

// Stage 1: h[row, r] = sum_k A[r, k] * x[row, k]
template <typename XType>
__global__ void lora_proj_a_kernel(
    const XType* __restrict__ x,
    const float* __restrict__ A,
    float* __restrict__ h,
    const float* __restrict__ d_scale,
    int rows, int d_in, int rank)
{
    if (*d_scale == 0.0f) return;
    int row = blockIdx.y;
    int r   = blockIdx.x;
    if (row >= rows || r >= rank) return;

    const XType* x_row = x + (size_t)row * d_in;
    const float* a_row = A + (size_t)r * d_in;

    float sum = 0.0f;
    for (int k = threadIdx.x; k < d_in; k += blockDim.x) {
        float xv;
        if constexpr (std::is_same_v<XType, __nv_bfloat16>) {
            xv = __bfloat162float(x_row[k]);
        } else {
            xv = x_row[k];
        }
        sum += xv * a_row[k];
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }

    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();

    if (warp == 0) {
        int n_warps = (blockDim.x + 31) >> 5;
        float v = (lane < n_warps) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (lane == 0) {
            h[(size_t)row * rank + r] = v;
        }
    }
}

// Stage 2: y[row, o] += (*d_scale) * sum_r B[o, r] * h[row, r]
__global__ void lora_proj_b_add_kernel(
    const float* __restrict__ h,
    const float* __restrict__ B,
    float* __restrict__ y,
    const float* __restrict__ d_scale,
    int rows, int d_out, int rank)
{
    float scale = *d_scale;
    if (scale == 0.0f) return;

    int o   = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row >= rows || o >= d_out) return;

    const float* h_row = h + (size_t)row * rank;
    const float* b_row = B + (size_t)o * rank;

    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc += b_row[r] * h_row[r];
    }
    y[(size_t)row * d_out + o] += scale * acc;
}

__global__ void bf16_to_f32_row_kernel(const __nv_bfloat16* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void f16_to_f32_row_kernel(const __half* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void i8_to_f32_row_kernel(const int8_t* src, const float* row_scale, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (float)src[i] * (*row_scale);
}

__global__ void lora_proj_a_i8_kernel(
    const int8_t* __restrict__ x, const float* __restrict__ row_scales,
    const float* __restrict__ A, float* __restrict__ h,
    const float* __restrict__ d_scale, int rows, int d_in, int rank)
{
    if (*d_scale == 0.0f) return;
    int row = blockIdx.y;
    int r   = blockIdx.x;
    if (row >= rows || r >= rank) return;
    const int8_t* x_row = x + (size_t)row * d_in;
    const float*  a_row = A + (size_t)r * d_in;
    const float   rs    = row_scales[row];
    float sum = 0.0f;
    for (int k = threadIdx.x; k < d_in; k += blockDim.x) sum += ((float)x_row[k] * rs) * a_row[k];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float v = (lane < nw) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) h[(size_t)row * rank + r] = v;
    }
}

__global__ void lora_proj_a_f16_kernel(
    const __half* __restrict__ x, const float* __restrict__ A, float* __restrict__ h,
    const float* __restrict__ d_scale, int rows, int d_in, int rank)
{
    if (*d_scale == 0.0f) return;
    int row = blockIdx.y;
    int r   = blockIdx.x;
    if (row >= rows || r >= rank) return;
    const __half* x_row = x + (size_t)row * d_in;
    const float*  a_row = A + (size_t)r * d_in;
    float sum = 0.0f;
    for (int k = threadIdx.x; k < d_in; k += blockDim.x) sum += __half2float(x_row[k]) * a_row[k];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float v = (lane < nw) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) h[(size_t)row * rank + r] = v;
    }
}

__global__ void lora_proj_b_add_bf16_kernel(
    const float* __restrict__ h, const float* __restrict__ B, __nv_bfloat16* __restrict__ y,
    const float* __restrict__ d_scale, int rows, int d_out, int rank)
{
    float scale = *d_scale;
    if (scale == 0.0f) return;
    int o   = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row >= rows || o >= d_out) return;
    const float* h_row = h + (size_t)row * rank;
    const float* b_row = B + (size_t)o * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += b_row[r] * h_row[r];
    size_t idx = (size_t)row * d_out + o;
    y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + scale * acc);
}

__global__ void graph_capture_f32_kernel(
    const float* __restrict__ x, const float* __restrict__ y,
    float* __restrict__ cap_x, float* __restrict__ cap_y,
    const int* __restrict__ d_cap_on, const int* __restrict__ d_cap_row,
    int rows, int d_in, int d_out)
{
    if (*d_cap_on == 0) return;
    int r = *d_cap_row;
    if (r < 0 || r >= rows) r = rows - 1;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d_in)  cap_x[i] = x[(size_t)r * d_in + i];
    if (i < d_out) cap_y[i] = y[(size_t)r * d_out + i];
}

__global__ void graph_lora_proj_a_f32_kernel(
    const float* __restrict__ x,
    float* const* __restrict__ slot_A,
    const int* __restrict__ slot_rank,
    float* __restrict__ h,
    const float* __restrict__ d_scale,
    int slot, int rows, int d_in)
{
    if (*d_scale == 0.0f) return;
    int rank = slot_rank[slot];
    if (rank <= 0) return;
    const float* A = slot_A[slot];
    if (!A) return;
    int row = blockIdx.y;
    int r   = blockIdx.x;
    if (row >= rows || r >= rank) return;

    const float* x_row = x + (size_t)row * d_in;
    const float* a_row = A + (size_t)r * d_in;
    float sum = 0.0f;
    for (int k = threadIdx.x; k < d_in; k += blockDim.x) sum += x_row[k] * a_row[k];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float v = (lane < nw) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) h[(size_t)row * rank + r] = v;
    }
}

__global__ void graph_lora_proj_b_add_kernel(
    const float* __restrict__ h,
    float* const* __restrict__ slot_B,
    const int* __restrict__ slot_rank,
    float* __restrict__ y,
    const float* __restrict__ d_scale,
    int slot, int rows, int d_out)
{
    float scale = *d_scale;
    if (scale == 0.0f) return;
    int rank = slot_rank[slot];
    if (rank <= 0) return;
    const float* B = slot_B[slot];
    if (!B) return;
    int o   = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row >= rows || o >= d_out) return;
    const float* h_row = h + (size_t)row * rank;
    const float* b_row = B + (size_t)o * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += b_row[r] * h_row[r];
    y[(size_t)row * d_out + o] += scale * acc;
}

} // namespace

AblitRuntime& AblitRuntime::instance() {
    static AblitRuntime inst;
    return inst;
}

AblitRuntime::~AblitRuntime() {
    clear_loras();
    if (d_scale_) cudaFree(d_scale_);
    if (d_tmp_h_) cudaFree(d_tmp_h_);
    if (d_graph_h_) cudaFree(d_graph_h_);
}

void AblitRuntime::init(int device_id) {
    if (initialized_) return;
    if (device_id < 0) {
        cudaGetDevice(&device_id_);
    } else {
        device_id_ = device_id;
        cudaSetDevice(device_id_);
    }
    cudaMalloc(&d_scale_, (size_t)ABLIT_MAX_MODS * sizeof(float));
    float zeros[ABLIT_MAX_MODS] = {};
    cudaMemcpy(d_scale_, zeros, (size_t)ABLIT_MAX_MODS * sizeof(float), cudaMemcpyHostToDevice);

    // Pre-allocate resizable scratch for non-graph hooks (prefill/decode)
    tmp_h_cap_ = 2048 * 64;
    cudaMalloc(&d_tmp_h_, tmp_h_cap_ * sizeof(float));

    // Pre-allocate immutable scratch + graph capture pool for pre-captured CUDA graphs (never freed/reallocated)
    cudaMalloc(&d_graph_h_, (kGraphHCap + (size_t)kMaxGraphSlots * 16384) * sizeof(float));

    // Pre-allocate indirect slot tables for pre-captured CUDA graphs
    cudaMalloc(&d_slot_A_, kMaxGraphSlots * sizeof(float*));
    cudaMalloc(&d_slot_B_, kMaxGraphSlots * sizeof(float*));
    cudaMalloc(&d_slot_rank_, kMaxGraphSlots * sizeof(int));
    cudaMemset(d_slot_A_, 0, kMaxGraphSlots * sizeof(float*));
    cudaMemset(d_slot_B_, 0, kMaxGraphSlots * sizeof(float*));
    cudaMemset(d_slot_rank_, 0, kMaxGraphSlots * sizeof(int));
    cudaMalloc(&d_cap_on_, sizeof(int));
    cudaMalloc(&d_cap_row_, sizeof(int));
    int iz = 0;
    cudaMemcpy(d_cap_on_, &iz, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cap_row_, &iz, sizeof(int), cudaMemcpyHostToDevice);
    initialized_ = true;
}

void AblitRuntime::restore_device() const {
    if (initialized_) cudaSetDevice(device_id_);
}

void AblitRuntime::clear_loras() {
    for (auto& l : loras_) {
        if (l.d_A) cudaFree(l.d_A);
        if (l.d_B) cudaFree(l.d_B);
        l.d_A = nullptr;
        l.d_B = nullptr;
        l.rank = 0;
    }
    loras_.clear();
    max_layers_ = 0;
    has_any_lora_ = false;
    ++generation_;
}

bool AblitRuntime::upload_loras(const std::vector<AblitHostLora>& host_loras, float initial_scale) {
    init();
    cudaSetDevice(device_id_);
    clear_loras();

    int max_l = -1;
    for (const auto& hl : host_loras) {
        if (hl.layer > max_l) max_l = hl.layer;
    }
    if (max_l < 0) return false;

    max_layers_ = max_l + 1;
    loras_.resize((size_t)max_layers_ * ABLIT_MAX_MODS);

    for (const auto& hl : host_loras) {
        if (hl.layer < 0 || hl.kind < 0 || hl.kind >= ABLIT_MAX_MODS || hl.rank <= 0) continue;
        size_t idx = (size_t)hl.layer * ABLIT_MAX_MODS + hl.kind;
        auto& dst = loras_[idx];
        dst.layer = hl.layer;
        dst.kind  = hl.kind;
        dst.rank  = hl.rank;
        dst.d_in  = hl.d_in;
        dst.d_out = hl.d_out;

        size_t bytes_A = (size_t)hl.rank * hl.d_in * sizeof(float);
        size_t bytes_B = (size_t)hl.d_out * hl.rank * sizeof(float);
        if (cudaMalloc(&dst.d_A, bytes_A) != cudaSuccess ||
            cudaMalloc(&dst.d_B, bytes_B) != cudaSuccess) {
            clear_loras();
            return false;
        }
        cudaMemcpy(dst.d_A, hl.A.data(), bytes_A, cudaMemcpyHostToDevice);
        cudaMemcpy(dst.d_B, hl.B.data(), bytes_B, cudaMemcpyHostToDevice);
        has_any_lora_ = true;
    }

    default_scale_ = initial_scale;
    enabled_ = (initial_scale != 0.0f);
    // Sync device indirect tables for pre-captured CUDA graphs
    std::vector<float*> hA(kMaxGraphSlots, nullptr), hB(kMaxGraphSlots, nullptr);
    std::vector<int> hR(kMaxGraphSlots, 0);
    for (size_t i = 0; i < loras_.size() && i < (size_t)kMaxGraphSlots; ++i) {
        hA[i] = loras_[i].d_A;
        hB[i] = loras_[i].d_B;
        hR[i] = loras_[i].rank;
    }
    cudaMemcpy(d_slot_A_, hA.data(), kMaxGraphSlots * sizeof(float*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slot_B_, hB.data(), kMaxGraphSlots * sizeof(float*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slot_rank_, hR.data(), kMaxGraphSlots * sizeof(int), cudaMemcpyHostToDevice);
    set_scale(initial_scale);
    ++generation_;
    return has_any_lora_;
}

void AblitRuntime::set_scales(float s_attn, float s_ffn, void* stream) {
    if (has_residual_bank() && !res_dirs_.empty()) {
        current_scale_ = s_attn;
        enabled_ = (s_attn != 0.0f);
        generation_++;
        const int d = std::max(1, res_bank_.hidden_dim);
        for (int layer : res_bank_.layers) {
            auto it_d = res_dirs_.find(layer);
            auto it_s = res_base_scales_.find(layer);
            if (it_d == res_dirs_.end() || it_s == res_base_scales_.end() || it_s->second.empty()) {
                update_residual_layer(layer, 0, nullptr, nullptr);
                continue;
            }
            int r = std::min((int)it_s->second.size(), res_bank_.max_rank);
            if ((int)it_d->second.size() < r * d) {
                update_residual_layer(layer, 0, nullptr, nullptr);
                continue;
            }
            std::vector<float> sc((size_t)r);
            for (int k = 0; k < r; ++k) {
                float v = it_s->second[(size_t)k] * s_attn;
                if (v > 7.99f) v = 7.99f;
                if (v < -7.99f) v = -7.99f;
                sc[(size_t)k] = v;
            }
            auto it_gt = res_gate_taus_.find(layer);
            auto it_gb = res_gate_inv_betas_.find(layer);
            const float* gt = (it_gt != res_gate_taus_.end() && (int)it_gt->second.size() >= r) ? it_gt->second.data() : nullptr;
            const float* gb = (it_gb != res_gate_inv_betas_.end() && (int)it_gb->second.size() >= r) ? it_gb->second.data() : nullptr;
            update_residual_layer(layer, r, it_d->second.data(), sc.data(), gt, gb);
        }
        return;
    }
    if (!initialized_) init();
    const float mag = (std::fabs(s_attn) > std::fabs(s_ffn)) ? std::fabs(s_attn) : std::fabs(s_ffn);
    bool was_on = (current_scale_ != 0.0f);
    bool now_on = (mag != 0.0f);
    current_scale_ = (s_attn == s_ffn) ? s_attn : mag;
    if (was_on != now_on) ++generation_;
    float scales[ABLIT_MAX_MODS] = { s_attn, s_ffn };
    if (stream) {
        cudaMemcpyAsync(d_scale_, scales, (size_t)ABLIT_MAX_MODS * sizeof(float), cudaMemcpyHostToDevice, (cudaStream_t)stream);
    } else {
        cudaMemcpy(d_scale_, scales, (size_t)ABLIT_MAX_MODS * sizeof(float), cudaMemcpyHostToDevice);
    }
}

void AblitRuntime::set_scale(float scale, void* stream) {
    set_scales(scale, scale, stream);
}

void AblitRuntime::set_enabled(bool en) {
    enabled_ = en;
    set_scale(en ? default_scale_ : 0.0f);
}

void AblitRuntime::begin_capture(int target_row) {
    begin_capture_rows({ target_row });
}

void AblitRuntime::begin_capture_rows(const std::vector<int>& target_rows) {
    if (!initialized_) init();
    capturing_ = true;
    capture_rows_ = target_rows;
    capture_row_ = target_rows.empty() ? -1 : target_rows[0];
    capture_base_ = 0;
    captured_.clear();
    int one = 1;
    cudaMemcpy(d_cap_on_, &one, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cap_row_, &capture_row_, sizeof(int), cudaMemcpyHostToDevice);
}

void AblitRuntime::end_capture() {
    capturing_ = false;
    capture_row_ = -1;
    capture_rows_.clear();
    int zero = 0;
    if (d_cap_on_) cudaMemcpy(d_cap_on_, &zero, sizeof(int), cudaMemcpyHostToDevice);
    // Collect any graph-captured slots if direct capture didn't populate them
    if (captured_.empty()) {
        cudaDeviceSynchronize();
        for (int i = 0; i < kMaxGraphSlots; ++i) {
            auto& gs = graph_caps_[i];
            if (gs.layer >= 0 && gs.d_x && gs.d_y) {
                AblitCapturedPair p;
                p.layer = gs.layer;
                p.kind  = gs.kind;
                p.d_in  = gs.d_in;
                p.d_out = gs.d_out;
                p.x_in.resize(gs.d_in);
                p.y_out.resize(gs.d_out);
                cudaMemcpy(p.x_in.data(), gs.d_x, (size_t)gs.d_in * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(p.y_out.data(), gs.d_y, (size_t)gs.d_out * sizeof(float), cudaMemcpyDeviceToHost);
                captured_.push_back(std::move(p));
            }
        }
    }
}

void AblitRuntime::hook_graph_f32(int layer, int kind, const float* x_f32, float* y_f32,
                                  int rows, int d_in, int d_out, void* stream) {
    if (!initialized_) return; // Only active when initialized before graph capture (--abliterate on/off)
    int slot = layer * ABLIT_MAX_MODS + kind;
    if (slot < 0 || slot >= kMaxGraphSlots) return;
    cudaStream_t s = (cudaStream_t)stream;

    auto& gs = graph_caps_[slot];
    if (gs.d_x == nullptr && d_in <= 8192 && d_out <= 8192) {
        gs.layer = layer; gs.kind = kind; gs.d_in = d_in; gs.d_out = d_out;
        // Use immutable pre-allocated graph pool offset (no cudaMalloc during CUDA graph capture, never reallocated!)
        gs.d_x = d_graph_h_ + kGraphHCap + (size_t)slot * 16384;
        gs.d_y = gs.d_x + 8192;
    }
    if (gs.d_x && gs.d_y) {
        int nmax = (d_in > d_out) ? d_in : d_out;
        graph_capture_f32_kernel<<<(nmax + 255) / 256, 256, 0, s>>>(
            x_f32, y_f32, gs.d_x, gs.d_y, d_cap_on_, d_cap_row_, rows, d_in, d_out);
    }

    dim3 grid_a(32, rows); // up to rank 32
    graph_lora_proj_a_f32_kernel<<<grid_a, 256, 0, s>>>(
        x_f32, d_slot_A_, d_slot_rank_, d_graph_h_, d_scale_ + (kind == ABLIT_MOD_FFN_DOWN ? 1 : 0), slot, rows, d_in);
    dim3 grid_b((d_out + 255) / 256, rows);
    graph_lora_proj_b_add_kernel<<<grid_b, 256, 0, s>>>(
        d_graph_h_, d_slot_B_, d_slot_rank_, y_f32, d_scale_ + (kind == ABLIT_MOD_FFN_DOWN ? 1 : 0), slot, rows, d_out);
}

const AblitLayerLora* AblitRuntime::find_lora(int layer, int kind) const {
    if (!has_any_lora_ || layer < 0 || layer >= max_layers_ || kind < 0 || kind >= ABLIT_MAX_MODS) {
        return nullptr;
    }
    const auto& l = loras_[(size_t)layer * ABLIT_MAX_MODS + kind];
    return (l.rank > 0 && l.d_A && l.d_B) ? &l : nullptr;
}

void AblitRuntime::hook_f32(int layer, int kind, const float* x_f32, float* y_f32,
                            int rows, int d_in, int d_out, void* stream) {
    cudaStream_t s = (cudaStream_t)stream;

    if (capturing_) {
        bool synced = false;
        for (int tr : capture_rows_) {
            int r = ((tr < 0) ? (rows - 1) : tr) - capture_base_;
            if (r >= 0 && r < rows) {
                if (!synced) { cudaStreamSynchronize(s); synced = true; }
                AblitCapturedPair p;
                p.layer = layer;
                p.kind  = kind;
                p.d_in  = d_in;
                p.d_out = d_out;
                p.x_in.resize(d_in);
                p.y_out.resize(d_out);
                cudaMemcpy(p.x_in.data(), x_f32 + (size_t)r * d_in, (size_t)d_in * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(p.y_out.data(), y_f32 + (size_t)r * d_out, (size_t)d_out * sizeof(float), cudaMemcpyDeviceToHost);
                captured_.push_back(std::move(p));
            }
        }
        return;
    }

    const AblitLayerLora* lora = find_lora(layer, kind);
    if (!lora || lora->d_in != d_in || lora->d_out != d_out) return;
    if ((size_t)rows * lora->rank > tmp_h_cap_) return;

    dim3 grid_a(lora->rank, rows);
    lora_proj_a_kernel<float><<<grid_a, 256, 0, s>>>(
        x_f32, lora->d_A, d_tmp_h_, d_scale_ + (kind == ABLIT_MOD_FFN_DOWN ? 1 : 0), rows, d_in, lora->rank);

    dim3 grid_b((d_out + 255) / 256, rows);
    lora_proj_b_add_kernel<<<grid_b, 256, 0, s>>>(
        d_tmp_h_, lora->d_B, y_f32, d_scale_ + (kind == ABLIT_MOD_FFN_DOWN ? 1 : 0), rows, d_out, lora->rank);
}

void AblitRuntime::hook_bf16(int layer, int kind, const void* x_bf16, float* y_f32,
                             int rows, int d_in, int d_out, void* stream) {
    cudaStream_t s = (cudaStream_t)stream;
    const auto* x_ptr = static_cast<const __nv_bfloat16*>(x_bf16);

    if (capturing_) {
        float* d_tmp_x = nullptr;
        for (int tr : capture_rows_) {
            int r = ((tr < 0) ? (rows - 1) : tr) - capture_base_;
            if (r >= 0 && r < rows) {
                if (!d_tmp_x) cudaMalloc(&d_tmp_x, (size_t)d_in * sizeof(float));
                AblitCapturedPair p;
                p.layer = layer;
                p.kind  = kind;
                p.d_in  = d_in;
                p.d_out = d_out;
                p.x_in.resize(d_in);
                p.y_out.resize(d_out);
                bf16_to_f32_row_kernel<<<(d_in + 255) / 256, 256, 0, s>>>(x_ptr + (size_t)r * d_in, d_tmp_x, d_in);
                cudaStreamSynchronize(s);
                cudaMemcpy(p.x_in.data(), d_tmp_x, (size_t)d_in * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(p.y_out.data(), y_f32 + (size_t)r * d_out, (size_t)d_out * sizeof(float), cudaMemcpyDeviceToHost);
                captured_.push_back(std::move(p));
            }
        }
        if (d_tmp_x) cudaFree(d_tmp_x);
        return;
    }

    const AblitLayerLora* lora = find_lora(layer, kind);
    if (!lora || lora->d_in != d_in || lora->d_out != d_out) return;
    if ((size_t)rows * lora->rank > tmp_h_cap_) return;

    dim3 grid_a(lora->rank, rows);
    lora_proj_a_kernel<__nv_bfloat16><<<grid_a, 256, 0, s>>>(
        x_ptr, lora->d_A, d_tmp_h_, d_scale_ + (kind == ABLIT_MOD_FFN_DOWN ? 1 : 0), rows, d_in, lora->rank);

    dim3 grid_b((d_out + 255) / 256, rows);
    lora_proj_b_add_kernel<<<grid_b, 256, 0, s>>>(
        d_tmp_h_, lora->d_B, y_f32, d_scale_ + (kind == ABLIT_MOD_FFN_DOWN ? 1 : 0), rows, d_out, lora->rank);
}

void AblitRuntime::hook_i8_bf16(int layer, int kind, const int8_t* x_i8, const float* row_scales, void* y_bf16,
                                int rows, int d_in, int d_out, void* stream) {
    if (!initialized_ || rows <= 0) return;
    cudaStream_t st = (cudaStream_t)stream;

    if (capturing_) {
        float *d_x = nullptr, *d_y = nullptr;
        for (int tr : capture_rows_) {
            int r = ((tr < 0) ? (rows - 1) : tr) - capture_base_;
            if (r >= 0 && r < rows) {
                if (!d_x) {
                    cudaMalloc(&d_x, (size_t)d_in * sizeof(float));
                    cudaMalloc(&d_y, (size_t)d_out * sizeof(float));
                }
                AblitCapturedPair pair;
                pair.layer = layer; pair.kind = kind; pair.d_in = d_in; pair.d_out = d_out;
                pair.x_in.resize(d_in); pair.y_out.resize(d_out);
                i8_to_f32_row_kernel<<<(d_in + 255) / 256, 256, 0, st>>>(x_i8 + (size_t)r * d_in, row_scales + r, d_x, d_in);
                bf16_to_f32_row_kernel<<<(d_out + 255) / 256, 256, 0, st>>>((const __nv_bfloat16*)y_bf16 + (size_t)r * d_out, d_y, d_out);
                cudaMemcpyAsync(pair.x_in.data(), d_x, (size_t)d_in * sizeof(float), cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(pair.y_out.data(), d_y, (size_t)d_out * sizeof(float), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                captured_.push_back(std::move(pair));
            }
        }
        if (d_x) cudaFree(d_x);
        if (d_y) cudaFree(d_y);
        return;
    }

    if (!is_enabled()) return;
    const AblitLayerLora* l = find_lora(layer, kind);
    if (!l || l->d_in != d_in || l->d_out != d_out) return;

    size_t need_h = (size_t)rows * l->rank;
    if (need_h > tmp_h_cap_) {
        if (d_tmp_h_) cudaFree(d_tmp_h_);
        cudaMalloc(&d_tmp_h_, need_h * sizeof(float));
        tmp_h_cap_ = need_h;
    }
    lora_proj_a_i8_kernel<<<dim3(l->rank, rows), 256, 0, st>>>(x_i8, row_scales, l->d_A, d_tmp_h_, d_scale_ + (kind == ABLIT_MOD_FFN_DOWN ? 1 : 0), rows, d_in, l->rank);
    lora_proj_b_add_bf16_kernel<<<dim3((d_out + 255) / 256, rows), 256, 0, st>>>(d_tmp_h_, l->d_B, (__nv_bfloat16*)y_bf16, d_scale_ + (kind == ABLIT_MOD_FFN_DOWN ? 1 : 0), rows, d_out, l->rank);
}

void AblitRuntime::hook_f16_bf16(int layer, int kind, const void* x_f16, void* y_bf16,
                                 int rows, int d_in, int d_out, void* stream) {
    if (!initialized_ || rows <= 0) return;
    cudaStream_t st = (cudaStream_t)stream;

    if (capturing_) {
        float *d_x = nullptr, *d_y = nullptr;
        for (int tr : capture_rows_) {
            int r = ((tr < 0) ? (rows - 1) : tr) - capture_base_;
            if (r >= 0 && r < rows) {
                if (!d_x) {
                    cudaMalloc(&d_x, (size_t)d_in * sizeof(float));
                    cudaMalloc(&d_y, (size_t)d_out * sizeof(float));
                }
                AblitCapturedPair pair;
                pair.layer = layer; pair.kind = kind; pair.d_in = d_in; pair.d_out = d_out;
                pair.x_in.resize(d_in); pair.y_out.resize(d_out);
                f16_to_f32_row_kernel<<<(d_in + 255) / 256, 256, 0, st>>>((const __half*)x_f16 + (size_t)r * d_in, d_x, d_in);
                bf16_to_f32_row_kernel<<<(d_out + 255) / 256, 256, 0, st>>>((const __nv_bfloat16*)y_bf16 + (size_t)r * d_out, d_y, d_out);
                cudaMemcpyAsync(pair.x_in.data(), d_x, (size_t)d_in * sizeof(float), cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(pair.y_out.data(), d_y, (size_t)d_out * sizeof(float), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                captured_.push_back(std::move(pair));
            }
        }
        if (d_x) cudaFree(d_x);
        if (d_y) cudaFree(d_y);
        return;
    }

    if (!is_enabled()) return;
    const AblitLayerLora* l = find_lora(layer, kind);
    if (!l || l->d_in != d_in || l->d_out != d_out) return;

    size_t need_h = (size_t)rows * l->rank;
    if (need_h > tmp_h_cap_) {
        if (d_tmp_h_) cudaFree(d_tmp_h_);
        cudaMalloc(&d_tmp_h_, need_h * sizeof(float));
        tmp_h_cap_ = need_h;
    }
    lora_proj_a_f16_kernel<<<dim3(l->rank, rows), 256, 0, st>>>((const __half*)x_f16, l->d_A, d_tmp_h_, d_scale_ + (kind == ABLIT_MOD_FFN_DOWN ? 1 : 0), rows, d_in, l->rank);
    lora_proj_b_add_bf16_kernel<<<dim3((d_out + 255) / 256, rows), 256, 0, st>>>(d_tmp_h_, l->d_B, (__nv_bfloat16*)y_bf16, d_scale_ + (kind == ABLIT_MOD_FFN_DOWN ? 1 : 0), rows, d_out, l->rank);
}

bool AblitRuntime::save_lora_bin(const std::string& path,
                                 const std::vector<AblitHostLora>& loras,
                                 float optimal_scale,
                                 const std::string& model_id) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;

    const char magic[4] = {'H', 'A', 'R', 'A'};
    uint32_t version = 1;
    uint32_t count = (uint32_t)loras.size();
    uint32_t id_len = (uint32_t)model_id.size();

    f.write(magic, 4);
    f.write(reinterpret_cast<const char*>(&version), 4);
    f.write(reinterpret_cast<const char*>(&optimal_scale), 4);
    f.write(reinterpret_cast<const char*>(&id_len), 4);
    f.write(model_id.data(), id_len);
    f.write(reinterpret_cast<const char*>(&count), 4);

    for (const auto& l : loras) {
        f.write(reinterpret_cast<const char*>(&l.layer), 4);
        f.write(reinterpret_cast<const char*>(&l.kind), 4);
        f.write(reinterpret_cast<const char*>(&l.rank), 4);
        f.write(reinterpret_cast<const char*>(&l.d_in), 4);
        f.write(reinterpret_cast<const char*>(&l.d_out), 4);
        f.write(reinterpret_cast<const char*>(l.A.data()), (std::streamsize)l.A.size() * sizeof(float));
        f.write(reinterpret_cast<const char*>(l.B.data()), (std::streamsize)l.B.size() * sizeof(float));
    }
    return f.good();
}

bool AblitRuntime::load_lora_bin(const std::string& path,
                                 std::vector<AblitHostLora>& loras,
                                 float& optimal_scale) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    char magic[4] = {};
    uint32_t version = 0, id_len = 0, count = 0;
    f.read(magic, 4);
    if (std::memcmp(magic, "HARA", 4) != 0) return false;
    f.read(reinterpret_cast<char*>(&version), 4);
    if (version != 1) return false;
    f.read(reinterpret_cast<char*>(&optimal_scale), 4);
    f.read(reinterpret_cast<char*>(&id_len), 4);
    if (id_len > 4096) return false;
    f.seekg(id_len, std::ios::cur);
    f.read(reinterpret_cast<char*>(&count), 4);
    if (!f || count > 4096) return false;

    loras.clear();
    loras.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        AblitHostLora l;
        f.read(reinterpret_cast<char*>(&l.layer), 4);
        f.read(reinterpret_cast<char*>(&l.kind), 4);
        f.read(reinterpret_cast<char*>(&l.rank), 4);
        f.read(reinterpret_cast<char*>(&l.d_in), 4);
        f.read(reinterpret_cast<char*>(&l.d_out), 4);
        if (!f || l.rank <= 0 || l.d_in <= 0 || l.d_out <= 0) return false;
        l.A.resize((size_t)l.rank * l.d_in);
        l.B.resize((size_t)l.d_out * l.rank);
        f.read(reinterpret_cast<char*>(l.A.data()), (std::streamsize)l.A.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(l.B.data()), (std::streamsize)l.B.size() * sizeof(float));
        if (!f) return false;
        loras.push_back(std::move(l));
    }
    return true;
}


void AblitRuntime::register_residual_bank(const AblitResidualBankBridge& bridge) {
    res_bank_ = bridge;
}

void AblitRuntime::unregister_residual_bank(void* bank) {
    if (res_bank_.bank == bank) {
        res_bank_ = AblitResidualBankBridge{};
    }
}

bool AblitRuntime::update_residual_layer(int layer, int rank, const float* unit_vs, const float* scales,
                                         const float* gate_taus, const float* gate_inv_betas) {
    if (!has_residual_bank()) return false;
    return res_bank_.update_fn(res_bank_.bank, res_bank_.adapter_idx, layer, rank, unit_vs, scales, gate_taus, gate_inv_betas);
}

void AblitRuntime::set_residual_profile(const std::map<int, std::vector<float>>& unit_dirs,
                                        const std::map<int, std::vector<float>>& base_scales,
                                        const std::map<int, std::vector<float>>& gate_taus,
                                        const std::map<int, std::vector<float>>& gate_inv_betas) {
    res_dirs_ = unit_dirs;
    res_base_scales_ = base_scales;
    res_gate_taus_ = gate_taus;
    res_gate_inv_betas_ = gate_inv_betas;
}


__global__ void ablit_res_cap_graph_kernel(
    const int* __restrict__ d_cap_on,
    const float* __restrict__ x,
    float* __restrict__ dst,
    int rows, int d, int hc)
{
    if (*d_cap_on == 0) return;
    const int n_tok = rows / hc;
    if (n_tok <= 0) return;
    const int row_start = (n_tok - 1) * hc;
    const int total = hc * d;
    const float* src = x + (size_t)row_start * (size_t)d;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += blockDim.x * gridDim.x) {
        dst[idx] = src[idx];
    }
}

void AblitRuntime::init_residual_capture_buffers(int device, int max_hc) {
    if (!requested_ || !has_residual_bank() || res_bank_.hidden_dim <= 0) return;
    if (d_res_cap_on_ != nullptr) return; // already allocated on primary upload device
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(device);
    res_cap_device_ = device;
    if (cudaMalloc(&d_res_cap_on_, sizeof(int)) == cudaSuccess) {
        cudaMemset(d_res_cap_on_, 0, sizeof(int));
        const int d = res_bank_.hidden_dim;
        for (int layer : res_bank_.layers) {
            if (layer < 0 || layer >= kMaxResGraphLayers) continue;
            auto& slot = res_graph_slots_[layer];
            if (cudaMalloc(&slot.d_buf, (size_t)max_hc * (size_t)d * sizeof(float)) == cudaSuccess) {
                slot.layer = layer;
                slot.d = d;
                slot.max_hc = max_hc;
                slot.last_hc = 1;
            }
        }
    }
    cudaSetDevice(prev_dev);
}

void AblitRuntime::capture_residual_graph_f32(int layer, const float* x_f32, int rows, int d, int hc, void* stream) {
    if (!requested_ || !d_res_cap_on_ || !x_f32 || rows <= 0 || d <= 0 || layer < 0 || layer >= kMaxResGraphLayers) return;
    if (hc < 1) hc = 1;
    auto& slot = res_graph_slots_[layer];
    if (!slot.d_buf || slot.d != d || hc > slot.max_hc) return;
    slot.last_hc = hc;
    const int total = hc * d;
    const int threads = 256;
    const int blocks = std::min(64, (total + threads - 1) / threads);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    ablit_res_cap_graph_kernel<<<blocks, threads, 0, st>>>(d_res_cap_on_, x_f32, slot.d_buf, rows, d, hc);
}

void AblitRuntime::begin_residual_capture(int prompt_tokens) {
    res_capturing_ = true;
    res_prompt_tokens_ = prompt_tokens;
    res_layer_seen_tokens_.clear();
    res_captured_.clear();
    if (d_res_cap_on_ && res_cap_device_ >= 0) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(res_cap_device_);
        int one = 1;
        cudaMemcpy(d_res_cap_on_, &one, sizeof(int), cudaMemcpyHostToDevice);
        cudaSetDevice(prev_dev);
    }
}

void AblitRuntime::end_residual_capture() {
    res_capturing_ = false;
    res_prompt_tokens_ = 0;
    res_layer_seen_tokens_.clear();
    if (d_res_cap_on_ && res_cap_device_ >= 0) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(res_cap_device_);
        cudaDeviceSynchronize();
        int zero = 0;
        cudaMemcpy(d_res_cap_on_, &zero, sizeof(int), cudaMemcpyHostToDevice);
        if (res_captured_.empty()) {
            for (int l = 0; l < kMaxResGraphLayers; ++l) {
                const auto& slot = res_graph_slots_[l];
                if (!slot.d_buf || slot.d <= 0 || slot.last_hc <= 0) continue;
                AblitResidualSample samp;
                samp.layer = slot.layer;
                samp.d = slot.d;
                samp.hc = slot.last_hc;
                samp.rows.resize((size_t)slot.last_hc * (size_t)slot.d);
                if (cudaMemcpy(samp.rows.data(), slot.d_buf,
                               samp.rows.size() * sizeof(float),
                               cudaMemcpyDeviceToHost) == cudaSuccess) {
                    res_captured_.push_back(std::move(samp));
                }
            }
        }
        cudaSetDevice(prev_dev);
    }
}

void AblitRuntime::capture_residual_f32(int layer, const float* x_f32, int rows, int d, void* stream) {
    if (!res_capturing_ || !x_f32 || rows <= 0 || d <= 0 || layer < 0) return;

    // Determine hyper-connection multiplicity (hc = 1 for standard residual, 4 for HC).
    // When prefill processes a single prompt of T tokens in one chunk, rows == T * hc.
    // When chunked into slices of chunk_T tokens, rows == chunk_T * hc.
    int hc = 1;
    if (res_prompt_tokens_ > 0 && rows >= res_prompt_tokens_ && (rows % res_prompt_tokens_) == 0) {
        hc = rows / res_prompt_tokens_;
    } else if (res_prompt_tokens_ > 0 && (rows % 4) == 0 && res_prompt_tokens_ > (rows / 4)) {
        // Chunked prefill on HC=4 model if T > chunk_T
        hc = 4;
    }
    if (hc < 1 || hc > 16) hc = 1;
    int chunk_tokens = rows / hc;
    if (chunk_tokens <= 0) return;

    if ((int)res_layer_seen_tokens_.size() <= layer) {
        res_layer_seen_tokens_.resize((size_t)layer + 1, 0);
    }
    int prev_toks = res_layer_seen_tokens_[layer];
    res_layer_seen_tokens_[layer] = prev_toks + chunk_tokens;

    int target_tok = (res_prompt_tokens_ > 0) ? (res_prompt_tokens_ - 1) : (chunk_tokens - 1);
    if (target_tok < prev_toks || target_tok >= prev_toks + chunk_tokens) {
        return; // target token not in this chunk
    }
    int local_tok = target_tok - prev_toks;
    int row_start = local_tok * hc;
    if (row_start + hc > rows) return;

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (st) cudaStreamSynchronize(st);
    else cudaDeviceSynchronize();

    AblitResidualSample samp;
    samp.layer = layer;
    samp.d = d;
    samp.hc = hc;
    samp.rows.resize((size_t)hc * (size_t)d);
    cudaError_t err = cudaMemcpy(
        samp.rows.data(),
        x_f32 + (size_t)row_start * (size_t)d,
        (size_t)hc * (size_t)d * sizeof(float),
        cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) {
        res_captured_.push_back(std::move(samp));
    }
}

} // namespace heretic
