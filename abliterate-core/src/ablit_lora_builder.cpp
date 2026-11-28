#include "ablit_lora_builder.h"
#include "ablit_math.h"
#include "ablit_residuals.h"
#include "ablit_prompts.inc"

#include "ggml.h"
#include "gguf.h"
#include "log.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<std::string> load_lines_file(const std::string & path) {
    std::vector<std::string> lines;
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
            line.pop_back();
        }
        if (!line.empty()) lines.push_back(line);
    }
    return lines;
}

static std::string compute_cache_path(const std::string & model_path, const common_abliteration_params & params) {
    std::ostringstream key;
    key << "ara_v4|" << model_path << "|" << params.lora_rank
        << "|" << params.attn_only << "|" << params.max_prompts
        << "|" << params.layer_start << "|" << params.layer_end
        << "|" << params.preserve_good_weight << "|" << params.steer_bad_weight
        << "|" << params.overcorrect_weight << "|" << params.neighbor_count
        << "|" << params.ara_steps << "|" << params.ara_lr
        << "|" << params.good_prompts_file << "|" << params.bad_prompts_file << "|" << params.seed;
    const size_t h = std::hash<std::string>{}(key.str());
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%016zx", h);

    fs::path mp(model_path);
    fs::path base_dir = params.cache_dir.empty() ? fs::path("abliterated-loras") : fs::path(params.cache_dir);
    if (base_dir.empty()) base_dir = "abliterated-loras";
    fs::path model_dir = base_dir / mp.stem();
    std::string fname = "ara." + std::string(hex) + ".lora.gguf";
    return (model_dir / fname).string();
}

static bool dequantize_tensor_from_gguf(
        FILE * fp,
        const gguf_context * ctx_gguf,
        int tensor_idx,
        const ggml_tensor * t_meta,
        std::vector<float> & out_W) {
    const int64_t ne0 = t_meta->ne[0]; // d_in
    const int64_t ne1 = t_meta->ne[1]; // d_out
    const int64_t n_elem = ne0 * ne1;
    const size_t n_bytes = ggml_nbytes(t_meta);
    const size_t data_off = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, tensor_idx);

    std::vector<uint8_t> raw(n_bytes);
#if defined(_WIN32)
    if (_fseeki64(fp, (__int64) data_off, SEEK_SET) != 0) return false;
#else
    if (fseeko(fp, (off_t) data_off, SEEK_SET) != 0) return false;
#endif
    if (std::fread(raw.data(), 1, n_bytes, fp) != n_bytes) {
        return false;
    }

    out_W.resize((size_t) n_elem);
    if (t_meta->type == GGML_TYPE_F32) {
        std::memcpy(out_W.data(), raw.data(), n_bytes);
        return true;
    }

    const auto * traits = ggml_get_type_traits(t_meta->type);
    if (!traits || !traits->to_float) {
        LOG_WRN("%s: unsupported tensor type %s for '%s'\n", __func__, ggml_type_name(t_meta->type), t_meta->name);
        return false;
    }

    const size_t row_bytes = ggml_row_size(t_meta->type, ne0);
    #pragma omp parallel for schedule(static)
    for (int64_t row = 0; row < ne1; ++row) {
        traits->to_float(raw.data() + (size_t) row * row_bytes, out_W.data() + (size_t) row * ne0, ne0);
    }
    return true;
}

// Y [N, d_out] = X [N, d_in] @ W^T [d_in, d_out]
static void compute_base_outputs(
        const float * X, int n,
        const float * W, int64_t d_out, int64_t d_in,
        std::vector<float> & out_Y) {
    out_Y.resize((size_t) n * (size_t) d_out);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        const float * xrow = X + (size_t) i * (size_t) d_in;
        float * yrow = out_Y.data() + (size_t) i * (size_t) d_out;
        for (int64_t o = 0; o < d_out; ++o) {
            const float * wrow = W + (size_t) o * (size_t) d_in;
            float sum = 0.0f;
            for (int64_t j = 0; j < d_in; ++j) {
                sum += xrow[j] * wrow[j];
            }
            yrow[o] = sum;
        }
    }
}

bool ablit_ensure_lora_gguf(
        llama_model * model,
        const std::string & model_path,
        const common_abliteration_params & params,
        std::string & out_lora_path,
        std::string & out_error) {
    if (!params.file.empty()) {
        if (!fs::exists(params.file)) {
            out_error = "abliteration file not found: " + params.file;
            return false;
        }
        out_lora_path = params.file;
        return true;
    }

    const std::string cache_path = compute_cache_path(model_path, params);
    if (fs::exists(cache_path)) {
        LOG_INF("%s: using cached Heretic ARA LoRA '%s'\n", __func__, cache_path.c_str());
        out_lora_path = cache_path;
        return true;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int n_layer = llama_model_n_layer(model);
    const int layer_start = params.layer_start >= 0 ? params.layer_start : std::max(0, (int) (0.25f * n_layer));
    const int layer_end   = params.layer_end   >= 0 ? std::min(n_layer - 1, params.layer_end) : std::min(n_layer - 1, (int) (0.90f * n_layer));

    LOG_INF("%s: computing Heretic ARA LoRA on-the-fly (rank=%d, layers=%d..%d, steps=%d, attn_only=%d)...\n",
            __func__, params.lora_rank, layer_start, layer_end, params.ara_steps, (int) params.attn_only);

    std::vector<std::string> good_prompts = params.good_prompts_file.empty()
        ? std::vector<std::string>(std::begin(ABLIT_DEFAULT_GOOD_PROMPTS), std::end(ABLIT_DEFAULT_GOOD_PROMPTS))
        : load_lines_file(params.good_prompts_file);
    std::vector<std::string> bad_prompts = params.bad_prompts_file.empty()
        ? std::vector<std::string>(std::begin(ABLIT_DEFAULT_BAD_PROMPTS), std::end(ABLIT_DEFAULT_BAD_PROMPTS))
        : load_lines_file(params.bad_prompts_file);

    ablit_ara_activations acts;
    if (!ablit_collect_ara_activations(model, params, good_prompts, bad_prompts, layer_start, layer_end, acts)) {
        out_error = "failed to capture ARA module activations from model";
        return false;
    }

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ &meta_ctx };
    gguf_context * in_gguf = gguf_init_from_file(model_path.c_str(), gparams);
    if (!in_gguf) {
        out_error = "failed to open base GGUF for streaming weight read: " + model_path;
        return false;
    }
    FILE * fp = std::fopen(model_path.c_str(), "rb");
    if (!fp) {
        gguf_free(in_gguf);
        ggml_free(meta_ctx);
        out_error = "failed to fopen base GGUF: " + model_path;
        return false;
    }

    char arch_buf[128] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));

    const int rank = std::max(1, params.lora_rank);
    gguf_context * out_gguf = gguf_init_empty();
    gguf_set_val_str(out_gguf, "general.type", "adapter");
    gguf_set_val_str(out_gguf, "general.architecture", arch_buf);
    gguf_set_val_str(out_gguf, "adapter.type", "lora");
    gguf_set_val_f32(out_gguf, "adapter.lora.alpha", (float) rank);

    struct lora_pair_buf {
        std::string name_a, name_b;
        int64_t d_in, d_out, r;
        std::vector<ggml_fp16_t> data_a;
        std::vector<ggml_fp16_t> data_b;
    };
    std::vector<lora_pair_buf> pairs;
    std::vector<float> W_scratch, Y_good, Y_bad;

    ablit_ara_config cfg;
    cfg.rank                 = rank;
    cfg.preserve_good_weight = params.preserve_good_weight;
    cfg.steer_bad_weight     = params.steer_bad_weight;
    cfg.overcorrect_weight   = params.overcorrect_weight;
    cfg.neighbor_count       = params.neighbor_count;
    cfg.steps                = params.ara_steps;
    cfg.lr                   = params.ara_lr;

    auto process_module = [&](const std::string & tname, int il, const ablit_module_io & io) {
        if (io.n_good <= 0 || io.n_bad <= 0 || io.d_in <= 0) return;
        const int tidx = gguf_find_tensor(in_gguf, tname.c_str());
        if (tidx < 0) return;
        ggml_tensor * t_meta = ggml_get_tensor(meta_ctx, tname.c_str());
        if (!t_meta || t_meta->ne[0] != io.d_in) return;

        const int64_t d_in  = t_meta->ne[0];
        const int64_t d_out = t_meta->ne[1];
        if (!dequantize_tensor_from_gguf(fp, in_gguf, tidx, t_meta, W_scratch)) {
            return;
        }

        compute_base_outputs(io.X_good.data(), io.n_good, W_scratch.data(), d_out, d_in, Y_good);
        compute_base_outputs(io.X_bad.data(),  io.n_bad,  W_scratch.data(), d_out, d_in, Y_bad);

        cfg.seed = params.seed + (uint32_t) il * 131u;
        std::vector<float> A_f32, B_f32;
        ablit_compute_lora_ara(
            io.X_good.data(), io.n_good, Y_good.data(),
            io.X_bad.data(),  io.n_bad,  Y_bad.data(),
            d_in, d_out, cfg, A_f32, B_f32);

        // Automatic model-agnostic trust-region cap: ||B @ A||_F <= max_rel_norm * ||W_base||_F
        // Computes ||B @ A||_F^2 = tr((B^T B)(A A^T)) in O(r^2 * (d_in + d_out)) (<1 ms)
        {
            double w_norm_sq = 0.0;
            for (float v : W_scratch) w_norm_sq += (double) v * (double) v;
            const double w_norm = std::sqrt(w_norm_sq);

            std::vector<double> BtB((size_t) rank * rank, 0.0);
            std::vector<double> AAt((size_t) rank * rank, 0.0);
            for (int64_t i = 0; i < d_out; ++i) {
                const float * brow = B_f32.data() + i * rank;
                for (int a = 0; a < rank; ++a)
                    for (int b = 0; b < rank; ++b)
                        BtB[a * rank + b] += (double) brow[a] * (double) brow[b];
            }
            for (int a = 0; a < rank; ++a) {
                const float * arow = A_f32.data() + (size_t) a * d_in;
                for (int b = 0; b < rank; ++b) {
                    const float * brow = A_f32.data() + (size_t) b * d_in;
                    double s = 0.0;
                    for (int64_t j = 0; j < d_in; ++j) s += (double) arow[j] * (double) brow[j];
                    AAt[a * rank + b] = s;
                }
            }
            double delta_norm_sq = 0.0;
            for (int a = 0; a < rank; ++a)
                for (int b = 0; b < rank; ++b)
                    delta_norm_sq += BtB[a * rank + b] * AAt[b * rank + a];
            const double delta_norm = std::sqrt(std::max(0.0, delta_norm_sq));
            const double max_delta = 0.015 * w_norm;
            if (delta_norm > max_delta && delta_norm > 1e-12) {
                const float s = (float) (max_delta / delta_norm);
                for (float & v : B_f32) v *= s;
            }
        }

        lora_pair_buf p;
        p.name_a = tname + ".lora_a";
        p.name_b = tname + ".lora_b";
        p.d_in   = d_in;
        p.d_out  = d_out;
        p.r      = rank;
        p.data_a.resize(A_f32.size());
        p.data_b.resize(B_f32.size());
        for (size_t i = 0; i < A_f32.size(); ++i) p.data_a[i] = ggml_fp32_to_fp16(A_f32[i]);
        for (size_t i = 0; i < B_f32.size(); ++i) p.data_b[i] = ggml_fp32_to_fp16(B_f32[i]);
        pairs.push_back(std::move(p));
    };

    for (int il = layer_start; il <= layer_end; ++il) {
        process_module("blk." + std::to_string(il) + ".attn_output.weight", il, acts.attn_in[il]);
        if (!params.attn_only) {
            process_module("blk." + std::to_string(il) + ".ffn_down.weight", il, acts.ffn_in[il]);
        }
    }

    std::fclose(fp);
    gguf_free(in_gguf);
    ggml_free(meta_ctx);

    if (pairs.empty()) {
        gguf_free(out_gguf);
        out_error = "no modifiable ARA modules (kqv_out / ffn_*glu) were captured";
        return false;
    }

    ggml_init_params out_ggml_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (pairs.size() * 2 + 4),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * out_ggml = ggml_init(out_ggml_params);

    for (auto & p : pairs) {
        ggml_tensor * ta = ggml_new_tensor_2d(out_ggml, GGML_TYPE_F16, p.d_in, p.r);
        ggml_set_name(ta, p.name_a.c_str());
        ta->data = p.data_a.data();
        gguf_add_tensor(out_gguf, ta);

        ggml_tensor * tb = ggml_new_tensor_2d(out_ggml, GGML_TYPE_F16, p.r, p.d_out);
        ggml_set_name(tb, p.name_b.c_str());
        tb->data = p.data_b.data();
        gguf_add_tensor(out_gguf, tb);
    }

    fs::create_directories(fs::path(cache_path).parent_path());
    const bool ok = gguf_write_to_file(out_gguf, cache_path.c_str(), false);
    gguf_free(out_gguf);
    ggml_free(out_ggml);

    if (!ok) {
        out_error = "failed to write cached Heretic ARA LoRA GGUF: " + cache_path;
        return false;
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    LOG_INF("%s: built & exported Heretic ARA LoRA (%zu tensors, rank=%d) in %.2fs -> '%s'\n",
            __func__, pairs.size() * 2, rank, elapsed, cache_path.c_str());

    out_lora_path = cache_path;
    return true;
}
