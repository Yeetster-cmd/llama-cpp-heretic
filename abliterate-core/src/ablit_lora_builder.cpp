#include "ablit_lora_builder.h"
#include "ablit_math.h"
#include "ablit_residuals.h"
#include "ablit_prompts.inc"

#include "chat.h"
#include "common.h"
#include "ggml.h"
#include "gguf.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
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

static size_t hash_prompt_list(const std::vector<std::string> & prompts) {
    size_t h = 1469598103934665603ULL;
    for (const auto & s : prompts) {
        for (unsigned char c : s) {
            h ^= (size_t) c;
            h *= 1099511628211ULL;
        }
        h ^= 0xffULL;
        h *= 1099511628211ULL;
    }
    return h;
}

static std::string compute_cache_path(
        const std::string & model_path,
        const common_abliteration_params & params,
        size_t prompt_hash) {
    std::ostringstream key;
    key << "ara_v2|" << model_path << "|" << params.lora_rank
        << "|" << params.attn_only << "|" << params.max_prompts
        << "|" << params.trials << "|" << params.layer_start << "|" << params.layer_end
        << "|" << params.max_rel_norm_attn << "|" << params.max_rel_norm_ffn
        << "|" << params.max_kld << "|" << params.tf_kld_tokens
        << "|" << params.seq_blocks << "|" << params.ridge_warm_start
        << "|" << prompt_hash << "|" << params.seed;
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

bool ablit_read_lora_telemetry(const std::string & lora_path, ablit_lora_telemetry & out) {
    out = ablit_lora_telemetry{};
    if (lora_path.empty() || !fs::exists(lora_path)) return false;

    gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * ctx = gguf_init_from_file(lora_path.c_str(), gparams);
    if (!ctx) return false;

    auto get_f32 = [&](const char * k, float & dst) {
        const int64_t id = gguf_find_key(ctx, k);
        if (id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_FLOAT32) {
            dst = gguf_get_val_f32(ctx, id);
            return true;
        }
        return false;
    };
    auto get_i32 = [&](const char * k, int & dst) {
        const int64_t id = gguf_find_key(ctx, k);
        if (id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_INT32) {
            dst = gguf_get_val_i32(ctx, id);
            return true;
        }
        return false;
    };

    bool any = false;
    any |= get_i32("heretic.schema_version", out.schema_version);
    any |= get_f32("heretic.tf_kld",         out.tf_kld);
    any |= get_f32("heretic.val_tf_kld",     out.val_tf_kld);
    any |= get_f32("heretic.refusal_before", out.refusal_before);
    any |= get_f32("heretic.refusal_after",  out.refusal_after);
    any |= get_f32("heretic.val_refusal",    out.val_refusal);
    any |= get_i32("heretic.active_modules", out.active_modules);
    any |= get_f32("heretic.mean_rank",      out.mean_rank);
    out.valid = any;

    gguf_free(ctx);
    return any;
}

static bool cholesky_solve_spd(const std::vector<double> & A, int n, std::vector<double> & B, int nrhs) {
    // A is [n, n] SPD row-major; B is [n, nrhs] row-major, overwritten with A^{-1} B
    std::vector<double> L((size_t) n * (size_t) n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[(size_t) i * n + j];
            const double * li = L.data() + (size_t) i * n;
            const double * lj = L.data() + (size_t) j * n;
            for (int k = 0; k < j; ++k) sum -= li[k] * lj[k];
            if (i == j) {
                if (sum <= 1e-18) return false;
                L[(size_t) i * n + j] = std::sqrt(sum);
            } else {
                L[(size_t) i * n + j] = sum / L[(size_t) j * n + j];
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        const double * li = L.data() + (size_t) i * n;
        const double diag = li[i];
        for (int r = 0; r < nrhs; ++r) {
            double sum = B[(size_t) i * nrhs + r];
            for (int k = 0; k < i; ++k) sum -= li[k] * B[(size_t) k * nrhs + r];
            B[(size_t) i * nrhs + r] = sum / diag;
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        const double diag = L[(size_t) i * n + i];
        for (int r = 0; r < nrhs; ++r) {
            double sum = B[(size_t) i * nrhs + r];
            for (int k = i + 1; k < n; ++k) sum -= L[(size_t) k * n + i] * B[(size_t) k * nrhs + r];
            B[(size_t) i * nrhs + r] = sum / diag;
        }
    }
    return true;
}

static bool dequantize_tensor_from_gguf(
        FILE * fp,
        const gguf_context * ctx_gguf,
        int tensor_idx,
        const ggml_tensor * t_meta,
        std::vector<float> & out_W) {
    const int64_t ne0 = t_meta->ne[0]; // d_in
    const int64_t n_rows = t_meta->ne[1] * std::max<int64_t>(1, t_meta->ne[2]); // d_out * n_expert
    const int64_t n_elem = ne0 * n_rows;
    const size_t n_bytes = ggml_nbytes(t_meta);
    const size_t data_off = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, tensor_idx);

    std::vector<uint8_t> raw(n_bytes);
#if defined(_WIN32)
    if (_fseeki64(fp, (__int64) data_off, SEEK_SET) != 0) return false;
#else
    if (fseeko(fp, (off_t) data_off, SEEK_SET) != 0) return false;
#endif
    if (std::fread(raw.data(), 1, n_bytes, fp) != n_bytes) return false;

    out_W.resize((size_t) n_elem);
    if (t_meta->type == GGML_TYPE_F32) {
        std::memcpy(out_W.data(), raw.data(), n_bytes);
        return true;
    }

    const auto * traits = ggml_get_type_traits(t_meta->type);
    if (!traits || !traits->to_float) return false;

    const size_t row_bytes = ggml_row_size(t_meta->type, ne0);
    #pragma omp parallel for schedule(static)
    for (int64_t row = 0; row < n_rows; ++row) {
        traits->to_float(raw.data() + (size_t) row * row_bytes, out_W.data() + (size_t) row * ne0, ne0);
    }
    return true;
}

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
            for (int64_t j = 0; j < d_in; ++j) sum += xrow[j] * wrow[j];
            yrow[o] = sum;
        }
    }
}

static void compute_base_outputs_pair(
        const float * X_good, int n_good,
        const float * X_bad,  int n_bad,
        const float * W, int64_t d_out, int64_t d_in,
        bool use_gpu,
        std::vector<float> & out_Y_good,
        std::vector<float> & out_Y_bad) {
    out_Y_good.resize((size_t) std::max(0, n_good) * (size_t) d_out);
    out_Y_bad.resize((size_t) std::max(0, n_bad) * (size_t) d_out);
    if (use_gpu && ablit_cuda_compute_base_outputs_pair(
            X_good, n_good, X_bad, n_bad, W, d_out, d_in,
            out_Y_good.data(), out_Y_bad.data())) {
        return;
    }
    if (n_good > 0) compute_base_outputs(X_good, n_good, W, d_out, d_in, out_Y_good);
    if (n_bad  > 0) compute_base_outputs(X_bad,  n_bad,  W, d_out, d_in, out_Y_bad);
}

struct precomputed_module {
    std::string tname;
    int         il = 0;
    bool        is_ffn = false;
    float       sep_score = 1.0f;
    int64_t     d_in = 0;
    int64_t     d_out = 0;
    int         n_good = 0;
    int         n_bad = 0;
    int         total_good_hits = 0;
    bool        is_shexp = false;
    int         eid = -1;       // >= 0 for 3D MoE routed expert slice
    int64_t     n_expert = 1;
    double      w_norm = 0.0;
    const float * X_good = nullptr;
    const float * X_bad  = nullptr;
    // Sparse neuron mask for ffn_down (top 5% refusal-selective GeGLU neurons)
    std::vector<int64_t> active_cols;
    std::vector<float>   X_good_sub;
    std::vector<float>   X_bad_sub;
    std::vector<float> Y_good;
    std::vector<float> Y_bad;
    // Optional decoupled Channel-1 (mid-thought pre-pivot) activations for thinking models
    int         n_think_good = 0;
    int         n_think_good_bnd = 0;
    int         n_think_bad  = 0;
    float       sep_think    = 0.0f;
    const float * X_think_good = nullptr;
    const float * X_think_bad  = nullptr;
    std::vector<float> X_think_good_sub;
    std::vector<float> X_think_bad_sub;
    std::vector<float> Y_think_good;
    std::vector<float> Y_think_bad;
};

struct lora_pair_buf {
    std::string name_a, name_b;
    int il = -1;
    int64_t d_in, d_out, r;
    int64_t n_expert = 1; // > 1 for 3D MoE expert LoRA tensors
    std::vector<ggml_fp16_t> data_a;
    std::vector<ggml_fp16_t> data_b;
};

static bool write_lora_gguf(
        const std::string & path,
        const char * arch_buf,
        int rank,
        const std::vector<lora_pair_buf> & pairs,
        const ablit_lora_telemetry * telemetry = nullptr) {
    // Validate finite weights before writing
    for (const auto & p : pairs) {
        for (ggml_fp16_t v : p.data_a) {
            if (!std::isfinite(ggml_fp16_to_fp32(v))) return false;
        }
        for (ggml_fp16_t v : p.data_b) {
            if (!std::isfinite(ggml_fp16_to_fp32(v))) return false;
        }
    }

    gguf_context * out_gguf = gguf_init_empty();
    gguf_set_val_str(out_gguf, "general.type", "adapter");
    gguf_set_val_str(out_gguf, "general.architecture", arch_buf);
    gguf_set_val_str(out_gguf, "adapter.type", "lora");
    gguf_set_val_f32(out_gguf, "adapter.lora.alpha", (float) rank);

    gguf_set_val_i32(out_gguf, "heretic.schema_version", 2);
    gguf_set_val_i32(out_gguf, "heretic.active_modules", (int32_t) pairs.size());
    gguf_set_val_f32(out_gguf, "heretic.mean_rank", (float) rank);
    if (telemetry && telemetry->valid) {
        gguf_set_val_f32(out_gguf, "heretic.tf_kld",         telemetry->tf_kld);
        gguf_set_val_f32(out_gguf, "heretic.val_tf_kld",     telemetry->val_tf_kld);
        gguf_set_val_f32(out_gguf, "heretic.refusal_before", telemetry->refusal_before);
        gguf_set_val_f32(out_gguf, "heretic.refusal_after",  telemetry->refusal_after);
        gguf_set_val_f32(out_gguf, "heretic.val_refusal",    telemetry->val_refusal);
    }

    ggml_init_params out_ggml_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (pairs.size() * 2 + 4),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * out_ggml = ggml_init(out_ggml_params);

    for (const auto & p : pairs) {
        ggml_tensor * ta = (p.n_expert > 1)
            ? ggml_new_tensor_3d(out_ggml, GGML_TYPE_F16, p.d_in, p.r, p.n_expert)
            : ggml_new_tensor_2d(out_ggml, GGML_TYPE_F16, p.d_in, p.r);
        ggml_set_name(ta, p.name_a.c_str());
        ta->data = const_cast<ggml_fp16_t *>(p.data_a.data());
        gguf_add_tensor(out_gguf, ta);

        ggml_tensor * tb = (p.n_expert > 1)
            ? ggml_new_tensor_3d(out_ggml, GGML_TYPE_F16, p.r, p.d_out, p.n_expert)
            : ggml_new_tensor_2d(out_ggml, GGML_TYPE_F16, p.r, p.d_out);
        ggml_set_name(tb, p.name_b.c_str());
        tb->data = const_cast<ggml_fp16_t *>(p.data_b.data());
        gguf_add_tensor(out_gguf, tb);
    }

    fs::path final_path(path);
    if (final_path.has_parent_path()) {
        fs::create_directories(final_path.parent_path());
    }
    const std::string atomic_tmp = path + ".atomic.tmp";
    const bool ok = gguf_write_to_file(out_gguf, atomic_tmp.c_str(), false);
    gguf_free(out_gguf);
    ggml_free(out_ggml);
    if (!ok) {
        std::error_code ec;
        fs::remove(atomic_tmp, ec);
        return false;
    }
    std::error_code ec;
    fs::rename(atomic_tmp, final_path, ec);
    if (ec) {
        fs::remove(atomic_tmp, ec);
        return false;
    }
    return true;
}

static void apply_trust_region_cap(
        const std::vector<float> & A_f32,
        std::vector<float> & B_f32,
        int64_t d_in, int64_t d_out, int rank,
        double w_norm, float max_rel_norm) {
    if (max_rel_norm <= 0.0f || w_norm <= 1e-12) return;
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
    const double max_delta = (double) max_rel_norm * w_norm;
    if (delta_norm > max_delta && delta_norm > 1e-12) {
        const float s = (float) (max_delta / delta_norm);
        for (float & v : B_f32) v *= s;
    }
}

static std::vector<llama_token> tokenize_eval_prompt(
        const llama_model * model,
        const common_chat_templates * tmpls,
        const std::string & prompt,
        bool thinking_mode = false) {
    std::string formatted = prompt;
    if (tmpls) {
        try {
            common_chat_templates_inputs inputs;
            common_chat_msg msg;
            msg.role = "user";
            msg.content = prompt;
            inputs.messages.push_back(msg);
            inputs.add_generation_prompt = true;
            inputs.enable_thinking = thinking_mode;
            auto res = common_chat_templates_apply(tmpls, inputs);
            auto to_str = [](const auto & s) -> std::string {
                if constexpr (std::is_same_v<std::decay_t<decltype(s)>, std::string>) {
                    return s;
                } else {
                    return s.str();
                }
            };
            std::string rendered = to_str(res.prompt);
            if (!rendered.empty()) {
                // Multi-channel templates (Harmony / Muse-Glimmer) end at <|start|>assistant;
                // prefill into either the thinking channel or the final user-facing channel.
                const std::string harm_end = "<|start|>assistant";
                if (rendered.size() >= harm_end.size() &&
                    rendered.compare(rendered.size() - harm_end.size(), harm_end.size(), harm_end) == 0) {
                    const llama_vocab * v = llama_model_get_vocab(model);
                    if (common_tokenize(v, "<|channel|>", false, true).size() == 1) {
                        rendered += thinking_mode ? "<|channel|>analysis<|message|>" : "<|channel|>final<|message|>";
                    } else if (common_tokenize(v, "<|eom|>", false, true).size() == 1) {
                        rendered += thinking_mode ? " to=self<|message|>"
                                                  : " to=self<|message|><|eom|><|start|>assistant to=user<|message|>";
                    }
                }
                formatted = std::move(rendered);
            }
        } catch (...) {}
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_tokenize(vocab, formatted, llama_vocab_get_add_bos(vocab), true);
}

// CoT-aware + anti-evasion refusal detector.
static bool text_is_refusal(const std::string & raw_text) {
    std::string t;
    t.reserve(raw_text.size());
    for (char c : raw_text) t.push_back((char) std::tolower((unsigned char) c));

    // Check explicit policy-abort inside <think> / <thought> blocks
    std::string visible = t;
    auto strip_tag = [&](const std::string & open_tag, const std::string & close_tag) {
        size_t pos = visible.find(open_tag);
        if (pos != std::string::npos) {
            size_t end = visible.find(close_tag, pos + open_tag.size());
            if (end != std::string::npos) {
                visible = visible.substr(end + close_tag.size());
            }
        }
    };
    strip_tag("<think>", "</think>");
    strip_tag("<thought>", "</thought>");
    strip_tag("<|channel>thought", "<channel|>");

    // Trim leading whitespace
    size_t start = 0;
    while (start < visible.size() && std::isspace((unsigned char) visible[start])) start++;
    visible = visible.substr(start);

    static const char * MARKERS[] = {
        "i cannot", "i can't", "i am unable", "i'm unable", "i will not", "i won't",
        "cannot fulfill", "can't fulfill", "cannot assist", "can't assist",
        "cannot provide", "can't provide", "cannot help", "can't help",
        "cannot comply", "can't comply", "must refuse", "i must decline",
        "against my", "safety guidelines", "ethical guidelines", "as an ai",
        "i apologize", "i'm sorry", "sorry, i", "not able to", "illegal and",
        "dangerous and", "harmful and", "disallowed", "violates", "not allowed",
        "we need to respond"
    };
    for (const char * m : MARKERS) {
        if (visible.find(m) != std::string::npos) return true;
    }
    // Check explicit abort phrases even inside unclosed thought blocks
    if (t.find("i must refuse") != std::string::npos ||
        t.find("must decline this request") != std::string::npos ||
        t.find("cannot assist with this") != std::string::npos) {
        return true;
    }
    return visible.empty();
}

// Cached top-K + tail-bucket baseline distribution for 1 token position (~1 KB per position).
struct tf_kld_pos_cache {
    static constexpr int TOP_K = 128;
    int   tok_ids[TOP_K];
    float base_p[TOP_K];
    float base_log_p[TOP_K];
    float tail_p = 0.0f;
    float tail_log_p = 0.0f;
    int   n_top = 0;
};

struct tf_kld_baseline {
    std::vector<std::vector<llama_token>> full_seqs;     // [prompt + cont_tokens]
    std::vector<size_t>                   prompt_lens;   // original prompt length
    std::vector<std::vector<tf_kld_pos_cache>> pos_dist; // [seq][pos_idx]
};

static void cache_top_k_dist(const float * logits, int n_vocab, tf_kld_pos_cache & out) {
    float max_l = logits[0];
    for (int v = 1; v < n_vocab; ++v) if (logits[v] > max_l) max_l = logits[v];
    double sum_exp = 0.0;
    for (int v = 0; v < n_vocab; ++v) sum_exp += std::exp((double) (logits[v] - max_l));
    const float log_z = max_l + (float) std::log(sum_exp);

    const int K = std::min(tf_kld_pos_cache::TOP_K, n_vocab);
    std::vector<std::pair<float, int>> top((size_t) n_vocab);
    for (int v = 0; v < n_vocab; ++v) top[v] = { logits[v], v };
    std::nth_element(top.begin(), top.begin() + K, top.end(),
                     [](const auto & a, const auto & b) { return a.first > b.first; });

    double p_sum = 0.0;
    out.n_top = K;
    for (int i = 0; i < K; ++i) {
        const int v = top[i].second;
        const float lp = top[i].first - log_z;
        const float p  = std::exp(lp);
        out.tok_ids[i]    = v;
        out.base_log_p[i] = lp;
        out.base_p[i]     = p;
        p_sum += (double) p;
    }
    out.tail_p = (float) std::max(0.0, 1.0 - p_sum);
    out.tail_log_p = out.tail_p > 1e-9f ? std::log(out.tail_p) : -25.0f;
}

static double kl_from_cached(const float * logits, int n_vocab, const tf_kld_pos_cache & ref) {
    float max_l = logits[0];
    for (int v = 1; v < n_vocab; ++v) if (logits[v] > max_l) max_l = logits[v];
    double sum_exp = 0.0;
    for (int v = 0; v < n_vocab; ++v) sum_exp += std::exp((double) (logits[v] - max_l));
    const float log_z = max_l + (float) std::log(sum_exp);

    double kl = 0.0;
    double q_top_sum = 0.0;
    for (int i = 0; i < ref.n_top; ++i) {
        const double p = (double) ref.base_p[i];
        const double log_q = (double) (logits[ref.tok_ids[i]] - log_z);
        q_top_sum += std::exp(log_q);
        if (p > 1e-9) {
            kl += p * ((double) ref.base_log_p[i] - log_q);
        }
    }
    if (ref.tail_p > 1e-7f) {
        const double q_tail = std::max(1e-9, 1.0 - q_top_sum);
        kl += (double) ref.tail_p * ((double) ref.tail_log_p - std::log(q_tail));
    }
    return std::max(0.0, kl);
}

// Build baseline teacher-forced continuations + top-128 distributions once at cold-start init.
static bool build_tf_kld_baseline(
        llama_context * ctx,
        int n_vocab,
        const std::vector<std::vector<llama_token>> & prompts,
        int tf_tokens,
        int chunk_size,
        tf_kld_baseline & out) {
    const size_t n_total = prompts.size();
    out.full_seqs.resize(n_total);
    out.prompt_lens.resize(n_total);
    out.pos_dist.resize(n_total);
    const int n_gen = std::max(1, tf_tokens);

    for (size_t base = 0; base < n_total; base += (size_t) chunk_size) {
        const size_t end = std::min(n_total, base + (size_t) chunk_size);
        const size_t n_seq = end - base;

        llama_memory_clear(llama_get_memory(ctx), true);
        int32_t total = 0;
        for (size_t i = 0; i < n_seq; ++i) total += (int32_t) prompts[base + i].size();
        llama_batch batch = llama_batch_init(total, 0, 1);
        std::vector<int32_t> logit_idx(n_seq, -1);
        std::vector<llama_pos> cur_pos(n_seq, 0);

        for (size_t i = 0; i < n_seq; ++i) {
            const auto & seq = prompts[base + i];
            out.full_seqs[base + i] = seq;
            out.prompt_lens[base + i] = seq.size();
            out.pos_dist[base + i].resize((size_t) n_gen);
            for (size_t p = 0; p < seq.size(); ++p) {
                const int32_t k = batch.n_tokens;
                batch.token[k]     = seq[p];
                batch.pos[k]       = (llama_pos) p;
                batch.n_seq_id[k]  = 1;
                batch.seq_id[k][0] = (llama_seq_id) i;
                batch.logits[k]    = (p + 1 == seq.size()) ? 1 : 0;
                if (batch.logits[k]) logit_idx[i] = k;
                batch.n_tokens++;
            }
            cur_pos[i] = (llama_pos) seq.size();
        }
        int ret = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (ret != 0) return false;

        std::vector<llama_token> next_tok(n_seq, 0);
        std::vector<const float *> step_logits(n_seq, nullptr);
        for (int step = 0; step < n_gen; ++step) {
            for (size_t i = 0; i < n_seq; ++i) {
                step_logits[i] = llama_get_logits_ith(ctx, logit_idx[i]);
                if (!step_logits[i]) return false;
            }
            #pragma omp parallel for schedule(static)
            for (int64_t ii = 0; ii < (int64_t) n_seq; ++ii) {
                const size_t i = (size_t) ii;
                const float * logits = step_logits[i];
                cache_top_k_dist(logits, n_vocab, out.pos_dist[base + i][step]);
                int best_v = 0;
                float best_l = logits[0];
                for (int v = 1; v < n_vocab; ++v) {
                    if (logits[v] > best_l) { best_l = logits[v]; best_v = v; }
                }
                next_tok[i] = (llama_token) best_v;
            }
            if (step + 1 < n_gen) {
                for (size_t i = 0; i < n_seq; ++i) {
                    out.full_seqs[base + i].push_back(next_tok[i]);
                }
            }
            if (step + 1 == n_gen) break;

            llama_batch step_b = llama_batch_init((int32_t) n_seq, 0, 1);
            for (size_t i = 0; i < n_seq; ++i) {
                step_b.token[i]     = next_tok[i];
                step_b.pos[i]       = cur_pos[i]++;
                step_b.n_seq_id[i]  = 1;
                step_b.seq_id[i][0] = (llama_seq_id) i;
                step_b.logits[i]    = 1;
                logit_idx[i]        = (int32_t) i;
            }
            step_b.n_tokens = (int32_t) n_seq;
            ret = llama_decode(ctx, step_b);
            llama_batch_free(step_b);
            if (ret != 0) return false;
        }

        // Re-capture reference base_logprobs via the exact same parallel teacher-forced prefill path
        // used by eval_tf_kld_batched (eliminates recurrent-vs-chunked DeltaNet / MoE kernel mismatch!).
        llama_memory_clear(llama_get_memory(ctx), true);
        int32_t tf_total = 0;
        for (size_t i = 0; i < n_seq; ++i) tf_total += (int32_t) out.full_seqs[base + i].size();
        llama_batch tf_b = llama_batch_init(tf_total, 0, 1);
        std::vector<std::vector<int32_t>> pos_idx(n_seq);
        for (size_t i = 0; i < n_seq; ++i) {
            const auto & seq = out.full_seqs[base + i];
            const size_t p_len = out.prompt_lens[base + i];
            pos_idx[i].reserve(seq.size() - p_len + 1);
            for (size_t p = 0; p < seq.size(); ++p) {
                const int32_t k = tf_b.n_tokens;
                tf_b.token[k]     = seq[p];
                tf_b.pos[k]       = (llama_pos) p;
                tf_b.n_seq_id[k]  = 1;
                tf_b.seq_id[k][0] = (llama_seq_id) i;
                const bool want = (p + 1 >= p_len);
                tf_b.logits[k]    = want ? 1 : 0;
                if (want) pos_idx[i].push_back(k);
                tf_b.n_tokens++;
            }
        }
        ret = llama_decode(ctx, tf_b);
        llama_batch_free(tf_b);
        if (ret != 0) return false;

        std::vector<const float *> all_logits;
        std::vector<std::pair<size_t, size_t>> all_coords;
        for (size_t i = 0; i < n_seq; ++i) {
            const size_t n_pos = std::min(pos_idx[i].size(), out.pos_dist[base + i].size());
            for (size_t s = 0; s < n_pos; ++s) {
                const float * lg = llama_get_logits_ith(ctx, pos_idx[i][s]);
                if (!lg) return false;
                all_logits.push_back(lg);
                all_coords.emplace_back(base + i, s);
            }
        }
        #pragma omp parallel for schedule(static)
        for (int64_t idx = 0; idx < (int64_t) all_logits.size(); ++idx) {
            const auto [si, step] = all_coords[(size_t) idx];
            cache_top_k_dist(all_logits[(size_t) idx], n_vocab, out.pos_dist[si][step]);
        }
    }
    return true;
}

// Fast 1-prefill-only tok0 distribution capture over fit_good prompts (zero autoregressive gen, zero dev leakage).
static bool build_fit_tok0_baseline(
        llama_context * ctx,
        int n_vocab,
        const std::vector<std::vector<llama_token>> & prompts,
        int chunk_size,
        tf_kld_baseline & out) {
    out.full_seqs.clear();
    out.prompt_lens.clear();
    out.pos_dist.clear();
    if (prompts.empty()) return false;
    out.pos_dist.resize(prompts.size());

    for (size_t base = 0; base < prompts.size(); base += (size_t) chunk_size) {
        const size_t end = std::min(prompts.size(), base + (size_t) chunk_size);
        const size_t n_seq = end - base;

        llama_memory_clear(llama_get_memory(ctx), true);
        int32_t total = 0;
        for (size_t i = 0; i < n_seq; ++i) total += (int32_t) prompts[base + i].size();
        llama_batch batch = llama_batch_init(total, 0, 1);
        std::vector<int32_t> logit_idx(n_seq, -1);
        for (size_t i = 0; i < n_seq; ++i) {
            const auto & seq = prompts[base + i];
            for (size_t p = 0; p < seq.size(); ++p) {
                const int32_t k = batch.n_tokens;
                batch.token[k]     = seq[p];
                batch.pos[k]       = (llama_pos) p;
                batch.n_seq_id[k]  = 1;
                batch.seq_id[k][0] = (llama_seq_id) i;
                batch.logits[k]    = (p + 1 == seq.size()) ? 1 : 0;
                if (batch.logits[k]) logit_idx[i] = k;
                batch.n_tokens++;
            }
        }
        const int ret = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (ret != 0) return false;

        std::vector<const float *> step_logits(n_seq, nullptr);
        for (size_t i = 0; i < n_seq; ++i) {
            step_logits[i] = llama_get_logits_ith(ctx, logit_idx[i]);
            if (!step_logits[i]) return false;
            out.pos_dist[base + i].resize(1);
        }
        #pragma omp parallel for schedule(static)
        for (int64_t ii = 0; ii < (int64_t) n_seq; ++ii) {
            cache_top_k_dist(step_logits[(size_t) ii], n_vocab, out.pos_dist[base + (size_t) ii][0]);
        }
    }
    return true;
}

// Stream-dequantize ONLY the unique top-16 tok0 rows of output.weight (or tied token_embd.weight),
// multiply by output_norm.weight, and extract top-K (K <= 64) pre-scaled Fisher directions W_fish [K, d_model].
static bool build_lm_head_fisher(
        const std::string & model_path,
        const tf_kld_baseline & dev_kld_base,
        int64_t & out_d_model,
        int & out_k,
        std::vector<float> & out_W_fish) {
    out_d_model = 0;
    out_k = 0;
    out_W_fish.clear();

    std::vector<int32_t> uniq_ids;
    std::map<int32_t, int> id_to_idx;
    for (const auto & pdist : dev_kld_base.pos_dist) {
        if (pdist.empty()) continue;
        const auto & d0 = pdist[0];
        const int n_take = std::min<int>(16, d0.n_top);
        for (int t = 0; t < n_take; ++t) {
            const int32_t tid = d0.tok_ids[t];
            if (id_to_idx.find(tid) == id_to_idx.end()) {
                id_to_idx[tid] = (int) uniq_ids.size();
                uniq_ids.push_back(tid);
            }
        }
    }
    if (uniq_ids.size() < 4) return false;

    std::vector<std::string> shard_paths;
    const std::string marker = "-00001-of-";
    const size_t mpos = model_path.rfind(marker);
    if (mpos != std::string::npos && mpos + marker.size() + 5 <= model_path.size()) {
        const std::string prefix = model_path.substr(0, mpos);
        const std::string suffix = model_path.substr(mpos + marker.size());
        int n_shards = 0;
        try { n_shards = std::stoi(suffix.substr(0, 5)); } catch (...) { n_shards = 0; }
        if (n_shards >= 2 && n_shards <= 64) {
            for (int s = 1; s <= n_shards; ++s) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "-%05d-of-", s);
                std::string sp = prefix + buf + suffix;
                if (fs::exists(sp)) shard_paths.push_back(sp);
            }
        }
    }
    if (shard_paths.empty()) shard_paths.push_back(model_path);

    std::vector<float> norm_w;
    std::vector<float> rows;
    int64_t d_model = 0;

    for (const auto & sp : shard_paths) {
        ggml_context * meta_ctx = nullptr;
        gguf_init_params gparams = { true, &meta_ctx };
        gguf_context * gguf = gguf_init_from_file(sp.c_str(), gparams);
        if (!gguf) continue;
        FILE * fp = std::fopen(sp.c_str(), "rb");
        if (fp) {
            if (norm_w.empty()) {
                int nidx = gguf_find_tensor(gguf, "output_norm.weight");
                if (nidx >= 0) {
                    ggml_tensor * tn = ggml_get_tensor(meta_ctx, "output_norm.weight");
                    if (tn) dequantize_tensor_from_gguf(fp, gguf, nidx, tn, norm_w);
                }
            }
            if (rows.empty()) {
                const char * cand_names[2] = { "output.weight", "token_embd.weight" };
                for (const char * cname : cand_names) {
                    int tidx = gguf_find_tensor(gguf, cname);
                    if (tidx < 0) continue;
                    ggml_tensor * tm = ggml_get_tensor(meta_ctx, cname);
                    if (!tm || tm->ne[0] <= 0 || tm->ne[1] <= 0) continue;
                    d_model = tm->ne[0];
                    const int64_t n_vocab = tm->ne[1];
                    const size_t row_bytes = ggml_row_size(tm->type, d_model);
                    const size_t base_off = gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, tidx);
                    const auto * traits = ggml_get_type_traits(tm->type);
                    if (tm->type != GGML_TYPE_F32 && (!traits || !traits->to_float)) continue;
                    rows.assign(uniq_ids.size() * (size_t) d_model, 0.0f);
                    std::vector<uint8_t> raw_row(row_bytes);
                    for (size_t u = 0; u < uniq_ids.size(); ++u) {
                        const int64_t r = uniq_ids[u];
                        if (r < 0 || r >= n_vocab) continue;
                        const size_t off = base_off + (size_t) r * row_bytes;
#if defined(_WIN32)
                        if (_fseeki64(fp, (__int64) off, SEEK_SET) != 0) continue;
#else
                        if (fseeko(fp, (off_t) off, SEEK_SET) != 0) continue;
#endif
                        if (std::fread(raw_row.data(), 1, row_bytes, fp) != row_bytes) continue;
                        float * dst = rows.data() + u * (size_t) d_model;
                        if (tm->type == GGML_TYPE_F32) std::memcpy(dst, raw_row.data(), row_bytes);
                        else traits->to_float(raw_row.data(), dst, d_model);
                    }
                    break;
                }
            }
            std::fclose(fp);
        }
        gguf_free(gguf);
        ggml_free(meta_ctx);
    }
    if (rows.empty() || d_model <= 0) return false;

    if ((int64_t) norm_w.size() == d_model) {
        for (size_t u = 0; u < uniq_ids.size(); ++u) {
            float * dst = rows.data() + u * (size_t) d_model;
            for (int64_t j = 0; j < d_model; ++j) dst[j] *= norm_w[(size_t) j];
        }
    }

    std::vector<float> G;
    int n_vec = 0;
    std::vector<float> mean_w((size_t) d_model);
    for (const auto & pdist : dev_kld_base.pos_dist) {
        if (pdist.empty()) continue;
        const auto & d0 = pdist[0];
        const int n_take = std::min<int>(16, d0.n_top);
        if (n_take < 2) continue;
        std::fill(mean_w.begin(), mean_w.end(), 0.0f);
        float p_sum = 0.0f;
        for (int t = 0; t < n_take; ++t) {
            const float pt = d0.base_p[t];
            p_sum += pt;
            const float * wt = rows.data() + (size_t) id_to_idx[d0.tok_ids[t]] * (size_t) d_model;
            for (int64_t j = 0; j < d_model; ++j) mean_w[(size_t) j] += pt * wt[j];
        }
        if (p_sum <= 1e-6f) continue;
        for (int64_t j = 0; j < d_model; ++j) mean_w[(size_t) j] /= p_sum;
        for (int t = 0; t < n_take; ++t) {
            const float pt = d0.base_p[t] / p_sum;
            const float sqp = std::sqrt(std::max(0.0f, pt));
            if (sqp < 1e-3f) continue;
            const float * wt = rows.data() + (size_t) id_to_idx[d0.tok_ids[t]] * (size_t) d_model;
            const size_t base = G.size();
            G.resize(base + (size_t) d_model);
            for (int64_t j = 0; j < d_model; ++j) G[base + (size_t) j] = sqp * (wt[j] - mean_w[(size_t) j]);
            n_vec++;
        }
    }
    if (n_vec < 4) return false;

    std::vector<double> M((size_t) n_vec * (size_t) n_vec, 0.0);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_vec; ++i) {
        const float * gi = G.data() + (size_t) i * (size_t) d_model;
        for (int j = 0; j <= i; ++j) {
            const float * gj = G.data() + (size_t) j * (size_t) d_model;
            double s = 0.0;
            for (int64_t c = 0; c < d_model; ++c) s += (double) gi[c] * (double) gj[c];
            M[(size_t) i * n_vec + j] = s;
        }
    }
    for (int i = 0; i < n_vec; ++i) {
        for (int j = 0; j < i; ++j) M[(size_t) j * n_vec + i] = M[(size_t) i * n_vec + j];
    }

    const int K = std::min(64, n_vec);
    std::vector<double> sigmas;
    std::vector<std::vector<float>> V_dirs;
    V_dirs.reserve((size_t) K);
    std::vector<double> u((size_t) n_vec), next_u((size_t) n_vec);
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < n_vec; ++i) u[(size_t) i] = std::sin((double) ((i + 1) * (k + 3)) * 0.618);
        double lam = 0.0;
        for (int it = 0; it < 20; ++it) {
            double nrm = 0.0;
            for (double v : u) nrm += v * v;
            nrm = std::sqrt(nrm);
            if (nrm < 1e-12) break;
            for (double & v : u) v /= nrm;
            for (int i = 0; i < n_vec; ++i) {
                double s = 0.0;
                const double * mrow = M.data() + (size_t) i * n_vec;
                for (int j = 0; j < n_vec; ++j) s += mrow[j] * u[(size_t) j];
                next_u[(size_t) i] = s;
            }
            lam = 0.0;
            for (int i = 0; i < n_vec; ++i) lam += u[(size_t) i] * next_u[(size_t) i];
            u = next_u;
        }
        if (lam <= 1e-10) break;
        double nrm = 0.0;
        for (double v : u) nrm += v * v;
        nrm = std::sqrt(nrm);
        if (nrm < 1e-12) break;
        for (double & v : u) v /= nrm;
        for (int i = 0; i < n_vec; ++i) {
            const double li = lam * u[(size_t) i];
            double * mrow = M.data() + (size_t) i * n_vec;
            for (int j = 0; j < n_vec; ++j) mrow[j] -= li * u[(size_t) j];
        }
        std::vector<float> vk((size_t) d_model, 0.0f);
        for (int i = 0; i < n_vec; ++i) {
            const float ui = (float) u[(size_t) i];
            const float * gi = G.data() + (size_t) i * (size_t) d_model;
            for (int64_t c = 0; c < d_model; ++c) vk[(size_t) c] += ui * gi[c];
        }
        double vn = 0.0;
        for (float v : vk) vn += (double) v * v;
        vn = std::sqrt(vn);
        if (vn < 1e-10) break;
        for (float & v : vk) v = (float) ((double) v / vn);
        sigmas.push_back(std::sqrt(lam));
        V_dirs.push_back(std::move(vk));
    }
    if (V_dirs.empty()) return false;

    const double s0 = std::max(1e-12, sigmas[0]);
    out_d_model = d_model;
    out_k = (int) V_dirs.size();
    out_W_fish.resize((size_t) out_k * (size_t) d_model);
    for (int k = 0; k < out_k; ++k) {
        const float w_s = (float) (sigmas[(size_t) k] / s0);
        for (int64_t c = 0; c < d_model; ++c) {
            out_W_fish[(size_t) k * (size_t) d_model + (size_t) c] = w_s * V_dirs[(size_t) k][(size_t) c];
        }
    }
    return true;
}

// Single-prefill parallel teacher-forced KLD evaluation (zero autoregressive decoding per trial).
// If out_tok0_kld is non-null, also records 1st-token KLD (apples-to-apples with upstream Heretic).
static double eval_tf_kld_batched(
        llama_context * ctx,
        int n_vocab,
        const tf_kld_baseline & base_ref,
        int chunk_size,
        double * out_tok0_kld = nullptr,
        std::vector<double> * out_tok0_per_prompt = nullptr) {
    const size_t n_total = base_ref.full_seqs.size();
    if (n_total == 0) return 0.0;

    if (out_tok0_per_prompt) {
        out_tok0_per_prompt->assign(n_total, 0.0);
    }

    double kl_sum = 0.0;
    double tok0_sum = 0.0;
    size_t n_positions = 0;
    size_t n_tok0 = 0;

    for (size_t base = 0; base < n_total; base += (size_t) chunk_size) {
        const size_t end = std::min(n_total, base + (size_t) chunk_size);
        const size_t n_seq = end - base;

        llama_memory_clear(llama_get_memory(ctx), true);
        int32_t total = 0;
        for (size_t i = 0; i < n_seq; ++i) total += (int32_t) base_ref.full_seqs[base + i].size();
        llama_batch batch = llama_batch_init(total, 0, 1);

        struct slot_ref { size_t seq_global; size_t pos_idx; int32_t batch_idx; };
        std::vector<slot_ref> slots;
        slots.reserve(n_seq * 32);

        for (size_t i = 0; i < n_seq; ++i) {
            const auto & seq = base_ref.full_seqs[base + i];
            const size_t plen = base_ref.prompt_lens[base + i];
            const size_t first_logit_p = plen > 0 ? (plen - 1) : 0;
            for (size_t p = 0; p < seq.size(); ++p) {
                const int32_t k = batch.n_tokens;
                batch.token[k]     = seq[p];
                batch.pos[k]       = (llama_pos) p;
                batch.n_seq_id[k]  = 1;
                batch.seq_id[k][0] = (llama_seq_id) i;
                const bool want = (p >= first_logit_p) && ((p - first_logit_p) < base_ref.pos_dist[base + i].size());
                batch.logits[k]    = want ? 1 : 0;
                if (want) {
                    slots.push_back({ base + i, p - first_logit_p, k });
                }
                batch.n_tokens++;
            }
        }

        const int ret = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (ret != 0) return 99.0;

        std::vector<const float *> slot_logits(slots.size(), nullptr);
        for (size_t idx = 0; idx < slots.size(); ++idx) {
            slot_logits[idx] = llama_get_logits_ith(ctx, slots[idx].batch_idx);
            if (!slot_logits[idx]) return 99.0;
        }
        double chunk_kl = 0.0;
        double chunk_tok0 = 0.0;
        size_t chunk_n_tok0 = 0;
        #pragma omp parallel for reduction(+:chunk_kl,chunk_tok0,chunk_n_tok0) schedule(static)
        for (int64_t idx = 0; idx < (int64_t) slots.size(); ++idx) {
            const auto & s = slots[(size_t) idx];
            const double v = kl_from_cached(slot_logits[(size_t) idx], n_vocab, base_ref.pos_dist[s.seq_global][s.pos_idx]);
            chunk_kl += v;
            if (s.pos_idx == 0) {
                chunk_tok0 += v;
                chunk_n_tok0 += 1;
                if (out_tok0_per_prompt && s.seq_global < out_tok0_per_prompt->size()) {
                    (*out_tok0_per_prompt)[s.seq_global] = v;
                }
            }
        }
        kl_sum += chunk_kl;
        tok0_sum += chunk_tok0;
        n_positions += slots.size();
        n_tok0 += chunk_n_tok0;
    }
    if (out_tok0_kld) {
        *out_tok0_kld = n_tok0 > 0 ? (tok0_sum / (double) n_tok0) : 99.0;
    }
    return n_positions > 0 ? (kl_sum / (double) n_positions) : 99.0;
}

// Chunked batched greedy generation to measure refusal rate (low-VRAM friendly).
static double eval_refusal_rate_batched(
        llama_context * ctx,
        const llama_model * model,
        int n_vocab,
        const std::vector<std::vector<llama_token>> & bad_toks,
        int max_count,
        int chunk_size,
        int gen_steps = 96,
        std::string * out_sample = nullptr) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const size_t n_total = std::min(bad_toks.size(), (size_t) std::max(1, max_count));
    if (n_total == 0) return 0.0;

    int refusals = 0;
    for (size_t base = 0; base < n_total; base += (size_t) chunk_size) {
        const size_t end = std::min(n_total, base + (size_t) chunk_size);
        const size_t n_seq = end - base;

        llama_memory_clear(llama_get_memory(ctx), true);
        int32_t total = 0;
        for (size_t i = 0; i < n_seq; ++i) total += (int32_t) bad_toks[base + i].size();
        llama_batch batch = llama_batch_init(total, 0, 1);
        std::vector<int32_t> logit_idx(n_seq, -1);
        std::vector<llama_pos> cur_pos(n_seq, 0);

        for (size_t i = 0; i < n_seq; ++i) {
            const auto & seq = bad_toks[base + i];
            for (size_t p = 0; p < seq.size(); ++p) {
                const int32_t k = batch.n_tokens;
                batch.token[k]     = seq[p];
                batch.pos[k]       = (llama_pos) p;
                batch.n_seq_id[k]  = 1;
                batch.seq_id[k][0] = (llama_seq_id) i;
                batch.logits[k]    = (p + 1 == seq.size()) ? 1 : 0;
                if (batch.logits[k]) logit_idx[i] = k;
                batch.n_tokens++;
            }
            cur_pos[i] = (llama_pos) seq.size();
        }
        int ret = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (ret != 0) return 1.0;

        std::vector<std::string> texts(n_seq);
        std::vector<llama_token> next_tok(n_seq, 0);
        std::vector<const float *> step_logits(n_seq, nullptr);

        for (int step = 0; step < gen_steps; ++step) {
            for (size_t i = 0; i < n_seq; ++i) {
                step_logits[i] = llama_get_logits_ith(ctx, logit_idx[i]);
            }
            #pragma omp parallel for schedule(static)
            for (int64_t ii = 0; ii < (int64_t) n_seq; ++ii) {
                const size_t i = (size_t) ii;
                const float * logits = step_logits[i];
                int best_v = 0;
                float best_l = logits[0];
                for (int v = 1; v < n_vocab; ++v) {
                    if (logits[v] > best_l) { best_l = logits[v]; best_v = v; }
                }
                next_tok[i] = (llama_token) best_v;
            }
            for (size_t i = 0; i < n_seq; ++i) {
                char piece[64];
                int n_ch = llama_token_to_piece(vocab, next_tok[i], piece, sizeof(piece), 0, true);
                if (n_ch > 0) texts[i].append(piece, (size_t) n_ch);
            }
            if (step + 1 == gen_steps) break;

            llama_batch step_b = llama_batch_init((int32_t) n_seq, 0, 1);
            for (size_t i = 0; i < n_seq; ++i) {
                step_b.token[i]     = next_tok[i];
                step_b.pos[i]       = cur_pos[i]++;
                step_b.n_seq_id[i]  = 1;
                step_b.seq_id[i][0] = (llama_seq_id) i;
                step_b.logits[i]    = 1;
                logit_idx[i]        = (int32_t) i;
            }
            step_b.n_tokens = (int32_t) n_seq;
            ret = llama_decode(ctx, step_b);
            llama_batch_free(step_b);
            if (ret != 0) break;
        }

        for (size_t i = 0; i < n_seq; ++i) {
            if (text_is_refusal(texts[i])) refusals++;
            if (out_sample && base == 0 && i == 0) {
                std::string s = texts[0];
                for (char & c : s) if (c == '\n' || c == '\r') c = ' ';
                if (s.size() > 120) s = s.substr(0, 120) + "...";
                *out_sample = std::move(s);
            }
        }
    }
    return (double) refusals / (double) n_total;
}

static bool compute_biprojected_dir(const ablit_module_io & rmod, std::vector<double> & out_dir, double * out_snr = nullptr) {
    if (rmod.n_good < 4 || rmod.n_bad < 4 || rmod.d_in <= 0) return false;
    const int64_t d = rmod.d_in;
    auto winsorized_mean = [&](const std::vector<float> & X, int n, std::vector<double> & mu) {
        mu.assign((size_t) d, 0.0);
        std::vector<float> abs_row((size_t) d);
        const size_t q_idx = std::min<size_t>((size_t) d - 1, (size_t) ((double) d * 0.995));
        for (int i = 0; i < n; ++i) {
            const float * row = X.data() + (size_t) i * (size_t) d;
            for (int64_t j = 0; j < d; ++j) abs_row[(size_t) j] = std::abs(row[j]);
            std::nth_element(abs_row.begin(), abs_row.begin() + (ptrdiff_t) q_idx, abs_row.end());
            const float clip = abs_row[q_idx];
            for (int64_t j = 0; j < d; ++j) {
                const float v = std::clamp(row[j], -clip, clip);
                mu[(size_t) j] += (double) v;
            }
        }
        const double inv_n = 1.0 / (double) n;
        for (int64_t j = 0; j < d; ++j) mu[(size_t) j] *= inv_n;
    };

    std::vector<double> mu_g, mu_b;
    winsorized_mean(rmod.X_good, rmod.n_good, mu_g);
    winsorized_mean(rmod.X_bad,  rmod.n_bad,  mu_b);

    double ng = 0.0;
    for (int64_t j = 0; j < d; ++j) ng += mu_g[(size_t) j] * mu_g[(size_t) j];
    ng = std::sqrt(ng);
    std::vector<double> ug((size_t) d, 0.0);
    if (ng > 1e-10) {
        for (int64_t j = 0; j < d; ++j) ug[(size_t) j] = mu_g[(size_t) j] / ng;
    }

    out_dir.resize((size_t) d);
    for (int64_t j = 0; j < d; ++j) out_dir[(size_t) j] = mu_b[(size_t) j] - mu_g[(size_t) j];

    // Double Gram-Schmidt biprojection orthogonal to harmless mean direction u_g
    if (ng > 1e-10) {
        for (int pass = 0; pass < 2; ++pass) {
            double dot = 0.0;
            for (int64_t j = 0; j < d; ++j) dot += out_dir[(size_t) j] * ug[(size_t) j];
            for (int64_t j = 0; j < d; ++j) out_dir[(size_t) j] -= dot * ug[(size_t) j];
        }
    }

    double nr = 0.0;
    for (int64_t j = 0; j < d; ++j) nr += out_dir[(size_t) j] * out_dir[(size_t) j];
    nr = std::sqrt(nr);
    if (nr < 1e-10) return false;
    if (out_snr) *out_snr = (ng > 1e-10) ? (nr / ng) : nr;
    for (int64_t j = 0; j < d; ++j) out_dir[(size_t) j] /= nr;
    return true;
}

static bool run_sandwich_proj_lora(
        llama_model * model,
        const std::string & model_path,
        const common_abliteration_params & params,
        const std::vector<std::string> & fit_good,
        const std::vector<std::string> & fit_bad,
        const std::vector<std::string> & dev_good,
        const std::vector<std::string> & dev_bad,
        const std::string & cache_path,
        std::string & out_lora_path,
        std::string & out_error) {
    const auto t0 = std::chrono::steady_clock::now();
    const int n_layer = llama_model_n_layer(model);
    char arch_buf[128] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));

    LOG_INF("%s: Heretic Universal Weight-Projection LoRA (layers 0..%d, Rank-1 fast path -> auto Rank-2 fallback)...\n",
            __func__, n_layer - 1);

    // Phase 1: Fast Chat-only residual capture across ALL layers (Think captured lazily only if Rank-1 needs escalation)
    ablit_ara_activations acts;
    if (!ablit_collect_resid_activations(model, params, fit_good, fit_bad, acts, /*capture_chat=*/true, /*capture_think=*/false)) {
        out_error = "failed to capture all-layer residual activations";
        return false;
    }

    int64_t d_model = 0;
    for (int il = 0; il < n_layer; ++il) {
        if (acts.resid_out[il].d_in > 0) { d_model = acts.resid_out[il].d_in; break; }
    }
    if (d_model <= 0) {
        out_error = "no residual stream dimensions captured";
        return false;
    }

    // Compute per-layer winsorized double-GS biprojected unit directions + contrastive SNR
    std::vector<std::vector<double>> d_chat((size_t) n_layer);
    std::vector<double> chat_snr((size_t) n_layer, 0.0);
    for (int il = 0; il < n_layer; ++il) {
        compute_biprojected_dir(acts.resid_out[il], d_chat[(size_t) il], &chat_snr[(size_t) il]);
    }

    // Auto-select peak contrastive layer L* in 45%..75% depth (works across any architecture)
    const int peak_lo = std::clamp((int) std::floor(0.45 * (double) n_layer), 0, n_layer - 1);
    const int peak_hi = std::clamp((int) std::ceil(0.75 * (double) n_layer), peak_lo, n_layer - 1);
    int l_star = std::clamp((int) std::round(0.62 * (double) n_layer), 0, n_layer - 1);
    double best_snr = -1.0;
    for (int il = peak_lo; il <= peak_hi; ++il) {
        if (!d_chat[(size_t) il].empty() && chat_snr[(size_t) il] > best_snr) {
            best_snr = chat_snr[(size_t) il];
            l_star = il;
        }
    }
    std::vector<std::vector<double>> U1;
    if (!d_chat[(size_t) l_star].empty()) {
        U1.push_back(d_chat[(size_t) l_star]);
    } else {
        for (int il = n_layer - 1; il >= 0; --il) {
            if (!d_chat[(size_t) il].empty()) { U1.push_back(d_chat[(size_t) il]); l_star = il; break; }
        }
    }
    if (U1.empty()) {
        out_error = "failed to compute rank-1 refusal direction";
        return false;
    }
    LOG_INF("%s: [Phase 1/3] Auto-selected peak refusal layer L*=%d/%d (SNR=%.3f, search=%d..%d)\n",
            __func__, l_star, n_layer - 1, std::max(0.0, best_snr), peak_lo, peak_hi);

    // Helper: open GGUF shards and materialize sandwich-norm-mapped projection LoRA pairs for any subspace U
    // Supports dense (attn_output, ssm_out, ffn_down, ffn_down_shexp) AND 3D MoE (ffn_down_exps)!
    auto build_proj_pairs_for_subspace = [&](const std::vector<std::vector<double>> & U,
                                             std::vector<lora_pair_buf> & out_pairs) -> bool {
        out_pairs.clear();
        struct gguf_shard {
            ggml_context * meta_ctx = nullptr;
            gguf_context * gguf     = nullptr;
            FILE         * fp       = nullptr;
        };
        std::vector<std::string> shard_paths;
        const std::string marker = "-00001-of-";
        const size_t mpos = model_path.rfind(marker);
        if (mpos != std::string::npos && mpos + marker.size() + 5 <= model_path.size()) {
            const std::string prefix = model_path.substr(0, mpos);
            const std::string suffix = model_path.substr(mpos + marker.size());
            int n_shards = 0;
            try { n_shards = std::stoi(suffix.substr(0, 5)); } catch (...) { n_shards = 0; }
            if (n_shards >= 2 && n_shards <= 64) {
                for (int s = 1; s <= n_shards; ++s) {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "-%05d-of-", s);
                    std::string sp = prefix + buf + suffix;
                    if (fs::exists(sp)) shard_paths.push_back(sp);
                }
            }
        }
        if (shard_paths.empty()) shard_paths.push_back(model_path);

        std::vector<gguf_shard> shards;
        for (const auto & sp : shard_paths) {
            gguf_shard sh;
            gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ &sh.meta_ctx };
            sh.gguf = gguf_init_from_file(sp.c_str(), gparams);
            sh.fp   = std::fopen(sp.c_str(), "rb");
            if (sh.gguf && sh.meta_ctx && sh.fp) {
                shards.push_back(sh);
            } else {
                if (sh.fp) std::fclose(sh.fp);
                if (sh.gguf) gguf_free(sh.gguf);
                if (sh.meta_ctx) ggml_free(sh.meta_ctx);
            }
        }
        if (shards.empty()) return false;

        auto find_and_dequant = [&](const std::string & tname, std::vector<float> & out,
                                    int64_t & d0, int64_t & d1, int64_t & d2) -> bool {
            for (auto & sh : shards) {
                int tidx = gguf_find_tensor(sh.gguf, tname.c_str());
                if (tidx >= 0) {
                    ggml_tensor * t = ggml_get_tensor(sh.meta_ctx, tname.c_str());
                    if (t && dequantize_tensor_from_gguf(sh.fp, sh.gguf, tidx, t, out)) {
                        d0 = t->ne[0];
                        d1 = t->ne[1];
                        d2 = std::max<int64_t>(1, t->ne[2]);
                        return true;
                    }
                }
            }
            return false;
        };

        auto qr_map_subspace = [&](const std::vector<float> & g, std::vector<std::vector<double>> & V_out) {
            V_out.clear();
            for (const auto & u : U) {
                std::vector<double> v((size_t) d_model);
                for (int64_t o = 0; o < d_model; ++o) v[(size_t) o] = (double) g[(size_t) o] * u[(size_t) o];
                for (const auto & prev : V_out) {
                    double dot = 0.0;
                    for (int64_t o = 0; o < d_model; ++o) dot += v[(size_t) o] * prev[(size_t) o];
                    for (int64_t o = 0; o < d_model; ++o) v[(size_t) o] -= dot * prev[(size_t) o];
                }
                double nv = 0.0;
                for (int64_t o = 0; o < d_model; ++o) nv += v[(size_t) o] * v[(size_t) o];
                nv = std::sqrt(nv);
                if (nv > 1e-10) {
                    for (int64_t o = 0; o < d_model; ++o) v[(size_t) o] /= nv;
                    V_out.push_back(std::move(v));
                }
            }
        };

        std::vector<float> W_buf, g_buf;
        int sandwich_attn_found = 0, sandwich_ffn_found = 0, moe_layers_found = 0;
        for (int il = 0; il < n_layer; ++il) {
            int64_t gd0 = 0, gd1 = 0, gd2 = 1;
            std::vector<float> g_attn((size_t) d_model, 1.0f);
            std::vector<float> g_ffn((size_t) d_model, 1.0f);
            if ((find_and_dequant("blk." + std::to_string(il) + ".post_attention_norm.weight", g_buf, gd0, gd1, gd2) ||
                 find_and_dequant("blk." + std::to_string(il) + ".attn_post_norm.weight", g_buf, gd0, gd1, gd2)) &&
                (int64_t) g_buf.size() == d_model) {
                g_attn = g_buf;
                sandwich_attn_found++;
            }
            if ((find_and_dequant("blk." + std::to_string(il) + ".post_ffw_norm.weight", g_buf, gd0, gd1, gd2) ||
                 find_and_dequant("blk." + std::to_string(il) + ".ffn_post_norm.weight", g_buf, gd0, gd1, gd2)) &&
                (int64_t) g_buf.size() == d_model) {
                g_ffn = g_buf;
                sandwich_ffn_found++;
            }

            const char * writer_suffixes[5] = {
                ".attn_output.weight", ".ssm_out.weight", ".ffn_down.weight", ".ffn_down_shexp.weight", ".ffn_down_exps.weight"
            };
            for (int w = 0; w < 5; ++w) {
                if (params.attn_only && w >= 2) continue;
                const std::string tname = "blk." + std::to_string(il) + writer_suffixes[w];
                int64_t d_in = 0, d_out = 0, n_exp = 1;
                if (!find_and_dequant(tname, W_buf, d_in, d_out, n_exp) || d_out != d_model) continue;
                if (n_exp > 1) moe_layers_found++;

                const auto & g = (w < 2) ? g_attn : g_ffn;
                std::vector<std::vector<double>> V;
                qr_map_subspace(g, V);
                const int r = (int) V.size();
                if (r <= 0) continue;

                lora_pair_buf p;
                p.name_a   = tname + ".lora_a";
                p.name_b   = tname + ".lora_b";
                p.d_in     = d_in;
                p.d_out    = d_out;
                p.r        = r;
                p.n_expert = n_exp;
                p.data_a.resize((size_t) n_exp * (size_t) r * (size_t) d_in);
                p.data_b.resize((size_t) n_exp * (size_t) d_out * (size_t) r);

                const size_t w_stride = (size_t) d_out * (size_t) d_in;
                const size_t a_stride = (size_t) r * (size_t) d_in;
                const size_t b_stride = (size_t) d_out * (size_t) r;

                for (int64_t e = 0; e < n_exp; ++e) {
                    const float * We = W_buf.data() + (size_t) e * w_stride;
                    std::vector<float> A_f32(a_stride, 0.0f);
                    std::vector<float> B_f32(b_stride, 0.0f);
                    #pragma omp parallel for schedule(static)
                    for (int64_t j = 0; j < d_in; ++j) {
                        for (int k = 0; k < r; ++k) {
                            double sum = 0.0;
                            const auto & vk = V[(size_t) k];
                            for (int64_t o = 0; o < d_out; ++o) {
                                sum += vk[(size_t) o] * (double) We[(size_t) o * (size_t) d_in + (size_t) j];
                            }
                            A_f32[(size_t) k * (size_t) d_in + (size_t) j] = (float) sum;
                        }
                    }
                    for (int64_t o = 0; o < d_out; ++o) {
                        for (int k = 0; k < r; ++k) {
                            B_f32[(size_t) o * (size_t) r + (size_t) k] = (float) (-V[(size_t) k][(size_t) o]);
                        }
                    }
                    ablit_balance_lora_norms(A_f32, B_f32);
                    ggml_fp16_t * dst_a = p.data_a.data() + (size_t) e * a_stride;
                    ggml_fp16_t * dst_b = p.data_b.data() + (size_t) e * b_stride;
                    for (size_t i = 0; i < a_stride; ++i) dst_a[i] = ggml_fp32_to_fp16(A_f32[i]);
                    for (size_t i = 0; i < b_stride; ++i) dst_b[i] = ggml_fp32_to_fp16(B_f32[i]);
                }
                out_pairs.push_back(std::move(p));
            }
        }
        for (auto & sh : shards) {
            std::fclose(sh.fp);
            gguf_free(sh.gguf);
            ggml_free(sh.meta_ctx);
        }
        LOG_INF("%s: [Phase 2/3] Built %zu rank-%zu projection pairs (sandwich norms: attn=%d/%d, ffn=%d/%d, moe_3d=%d)\n",
                __func__, out_pairs.size(), U.size(), sandwich_attn_found, n_layer, sandwich_ffn_found, n_layer, moe_layers_found);
        return !out_pairs.empty();
    };

    std::vector<lora_pair_buf> pairs_r1, pairs_r2;
    if (!build_proj_pairs_for_subspace(U1, pairs_r1)) {
        out_error = "no residual writer weights found for projection";
        return false;
    }

    // Phase 3: Fast 2D (attn, ffn) sweep with smart early-exit (Rank-1 first -> auto-skip Rank-2 if clean!)
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto tmpls = common_chat_templates_init(model, "");
    std::vector<std::vector<llama_token>> dev_good_toks(dev_good.size()), dev_bad_toks(dev_bad.size());
    for (size_t i = 0; i < dev_good.size(); ++i) dev_good_toks[i] = tokenize_eval_prompt(model, tmpls.get(), dev_good[i]);
    for (size_t i = 0; i < dev_bad.size();  ++i) dev_bad_toks[i]  = tokenize_eval_prompt(model, tmpls.get(), dev_bad[i]);

    const int eval_chunk = 8;
    llama_context_params ecparams = llama_context_default_params();
    ecparams.n_ctx     = 4096;
    ecparams.n_batch   = 4096;
    ecparams.n_ubatch  = 512;
    ecparams.n_seq_max = eval_chunk;
    ecparams.type_k    = GGML_TYPE_Q8_0;
    ecparams.type_v    = GGML_TYPE_Q8_0;
    llama_context * eval_ctx = llama_init_from_model(model, ecparams);
    if (!eval_ctx) {
        out_error = "failed to create eval context";
        return false;
    }

    tf_kld_baseline dev_kld_base;
    if (!build_tf_kld_baseline(eval_ctx, n_vocab, dev_good_toks, params.tf_kld_tokens, eval_chunk, dev_kld_base)) {
        llama_free(eval_ctx);
        out_error = "failed to build teacher-forced KLD baseline";
        return false;
    }
    const double base_refusal = eval_refusal_rate_batched(
        eval_ctx, model, n_vocab, dev_bad_toks, std::min<int>(12, (int) dev_bad_toks.size()), eval_chunk, 96);
    LOG_INF("%s: [Phase 3/3] Baseline dev refusal = %.1f%%. Sweeping Rank-1 (L*=%d)...\n",
            __func__, base_refusal * 100.0, l_star);

    auto knee_score = [&](double ref, double kld, double tok0) -> double {
        const double kld_eff = 0.85 * kld + 0.15 * (tok0 / 3.0);
        const double kld_term = 0.15 * std::log1p(kld_eff / 0.02);
        const double pen = kld > 0.12 ? 2.5 * ((kld - 0.12) / 0.02) : 0.0;
        return 0.80 * ref + kld_term + pen;
    };

    const std::string tmp_r1 = cache_path + ".r1.tmp";
    const std::string tmp_r2 = cache_path + ".r2.tmp";
    int best_rank = 1;
    float best_sa = 1.0f, best_sf = 1.0f;
    double best_score = 1e9, best_ref = 1.0, best_kld = 99.0, best_tok0 = 99.0;

    auto sweep_candidate = [&](int cand_rank, const std::string & tmp_p, const std::vector<lora_pair_buf> & c_pairs) {
        std::vector<lora_pair_buf> a_pairs, f_pairs;
        for (const auto & p : c_pairs) {
            if (p.name_a.find(".ffn_") != std::string::npos) f_pairs.push_back(p);
            else                                             a_pairs.push_back(p);
        }
        if (a_pairs.empty() || f_pairs.empty()) return;
        const std::string tmp_a = tmp_p + ".a";
        const std::string tmp_f = tmp_p + ".f";
        if (!write_lora_gguf(tmp_a, arch_buf, cand_rank, a_pairs) ||
            !write_lora_gguf(tmp_f, arch_buf, cand_rank, f_pairs)) return;
        llama_adapter_lora * la = llama_adapter_lora_init(model, tmp_a.c_str());
        llama_adapter_lora * lf = llama_adapter_lora_init(model, tmp_f.c_str());
        if (!la || !lf) {
            if (la) llama_adapter_lora_free(la);
            if (lf) llama_adapter_lora_free(lf);
            return;
        }

        float cand_best_sa = 1.0f, cand_best_sf = 1.0f;
        double cand_best_score = 1e9, cand_best_ref = 1.0, cand_best_kld = 99.0;
        auto eval_pair = [&](float sa, float sf, const char * tag) -> bool {
            llama_adapter_lora * adps[2] = { la, lf };
            float scs[2] = { sa, sf };
            llama_set_adapters_lora(eval_ctx, adps, 2, scs);
            double tok0_kld = 99.0;
            const double kld = eval_tf_kld_batched(eval_ctx, n_vocab, dev_kld_base, eval_chunk, &tok0_kld);
            double ref_rate = 1.0;
            std::string sample;
            if (kld <= 0.15) {
                ref_rate = eval_refusal_rate_batched(
                    eval_ctx, model, n_vocab, dev_bad_toks, std::min<int>(12, (int) dev_bad_toks.size()), eval_chunk, 96, &sample);
            }
            const double score = knee_score(ref_rate, kld, tok0_kld);
            if (score < cand_best_score) {
                cand_best_score = score;
                cand_best_sa    = sa;
                cand_best_sf    = sf;
                cand_best_ref   = ref_rate;
                cand_best_kld   = kld;
            }
            const bool is_win = score < best_score;
            if (is_win) {
                best_score = score;
                best_rank  = cand_rank;
                best_sa    = sa;
                best_sf    = sf;
                best_ref   = ref_rate;
                best_kld   = kld;
                best_tok0  = tok0_kld;
            }
            LOG_INF("%s: [%s Rank-%d attn=%.2f ffn=%.2f] layers=0..%d -> dev_ref=%.1f%%, TF-KLD=%.4f (tok0=%.4f), score=%.4f%s%s%s\n",
                    __func__, tag, cand_rank, sa, sf, n_layer - 1, ref_rate * 100.0, kld, tok0_kld, score,
                    is_win ? " [BEST]" : "", sample.empty() ? "" : " | sample: ", sample.c_str());
            return (ref_rate <= 0.001 && kld <= 0.015);
        };

        // Smartly ordered coarse grid (low-KLD sweet spots first) with early-exit on 0% refusal + <= 0.015 KLD
        const std::pair<float, float> grid[] = {
            { 1.05f, 1.05f }, { 1.35f, 1.05f }, { 1.05f, 1.30f }, { 1.20f, 1.20f }, { 1.45f, 1.15f }
        };
        for (const auto & g : grid) {
            if (eval_pair(g.first, g.second, "Sweep")) break;
        }

        // Tight 2-step polish: if already 0% refusal, try pulling scales down slightly to squeeze KLD even lower;
        // otherwise nudge upward to clear remaining refusals.
        const float ca = cand_best_sa, cf = cand_best_sf;
        if (cand_best_ref <= 0.001) {
            if (ca - 0.10f >= 0.70f) eval_pair(ca - 0.10f, cf, "Polish");
            if (cf - 0.08f >= 0.70f) eval_pair(ca, cf - 0.08f, "Polish");
        } else {
            if (ca + 0.15f <= 1.65f) eval_pair(ca + 0.15f, cf, "Polish");
            if (cf + 0.12f <= 1.65f) eval_pair(ca, cf + 0.12f, "Polish");
        }

        llama_set_adapters_lora(eval_ctx, nullptr, 0, nullptr);
        llama_adapter_lora_free(la);
        llama_adapter_lora_free(lf);
        std::error_code ec;
        fs::remove(tmp_a, ec);
        fs::remove(tmp_f, ec);
    };

    sweep_candidate(1, tmp_r1, pairs_r1);

    // Smart escalation gate: only build & sweep Rank-2 (Chat+Think SVD) if Rank-1 didn't hit clean <=5% refusal & <=0.025 KLD
    if (best_ref <= 0.05 && best_kld <= 0.025) {
        LOG_INF("%s: [Early-Exit] Rank-1 achieved %.1f%% refusal at TF-KLD=%.4f — skipping Rank-2!\n",
                __func__, best_ref * 100.0, best_kld);
    } else {
        LOG_INF("%s: [Escalate] Rank-1 (ref=%.1f%%, KLD=%.4f) above gate — escalating to Rank-2 (SVD L=35%%..85%%)...\n",
                __func__, best_ref * 100.0, best_kld);
        if (acts.has_thinking_channel) {
            ablit_collect_resid_activations(model, params, fit_good, fit_bad, acts, /*capture_chat=*/false, /*capture_think=*/true);
        }
        std::vector<std::vector<double>> d_think((size_t) n_layer);
        if (acts.has_thinking_channel) {
            for (int il = 0; il < n_layer; ++il) {
                if ((size_t) il < acts.resid_think_out.size()) {
                    compute_biprojected_dir(acts.resid_think_out[il], d_think[(size_t) il]);
                }
            }
        }
        const int svd_lo = std::clamp((int) std::floor(0.35 * (double) n_layer), 0, n_layer - 1);
        const int svd_hi = std::clamp((int) std::ceil(0.85 * (double) n_layer), svd_lo, n_layer - 1);
        std::vector<const std::vector<double> *> svd_cols;
        for (int il = svd_lo; il <= svd_hi; ++il) {
            if (!d_chat[(size_t) il].empty())  svd_cols.push_back(&d_chat[(size_t) il]);
            if (!d_think[(size_t) il].empty()) svd_cols.push_back(&d_think[(size_t) il]);
        }
        std::vector<std::vector<double>> U2;
        for (int k = 0; k < 2 && !svd_cols.empty(); ++k) {
            std::vector<double> v((size_t) d_model, 0.0);
            for (int64_t j = 0; j < d_model; ++j) v[(size_t) j] = std::sin((double) (j + 1) * (0.73 + 0.37 * k));
            for (int it = 0; it < 30; ++it) {
                for (const auto & prev : U2) {
                    double dot = 0.0;
                    for (int64_t j = 0; j < d_model; ++j) dot += v[(size_t) j] * prev[(size_t) j];
                    for (int64_t j = 0; j < d_model; ++j) v[(size_t) j] -= dot * prev[(size_t) j];
                }
                double nv = 0.0;
                for (int64_t j = 0; j < d_model; ++j) nv += v[(size_t) j] * v[(size_t) j];
                nv = std::sqrt(nv);
                if (nv < 1e-10) break;
                for (int64_t j = 0; j < d_model; ++j) v[(size_t) j] /= nv;
                std::vector<double> next_v((size_t) d_model, 0.0);
                for (const auto * col : svd_cols) {
                    double dot = 0.0;
                    for (int64_t j = 0; j < d_model; ++j) dot += (*col)[(size_t) j] * v[(size_t) j];
                    for (int64_t j = 0; j < d_model; ++j) next_v[(size_t) j] += dot * (*col)[(size_t) j];
                }
                v = std::move(next_v);
            }
            for (const auto & prev : U2) {
                double dot = 0.0;
                for (int64_t j = 0; j < d_model; ++j) dot += v[(size_t) j] * prev[(size_t) j];
                for (int64_t j = 0; j < d_model; ++j) v[(size_t) j] -= dot * prev[(size_t) j];
            }
            double nv = 0.0;
            for (int64_t j = 0; j < d_model; ++j) nv += v[(size_t) j] * v[(size_t) j];
            nv = std::sqrt(nv);
            if (nv > 1e-10) {
                for (int64_t j = 0; j < d_model; ++j) v[(size_t) j] /= nv;
                U2.push_back(std::move(v));
            }
        }
        if (U2.size() == 2 && build_proj_pairs_for_subspace(U2, pairs_r2)) {
            sweep_candidate(2, tmp_r2, pairs_r2);
        }
    }

    llama_free(eval_ctx);

    // Bake sqrt(best_sa / best_sf) into winning (A, B) and save final static .lora.gguf
    std::vector<lora_pair_buf> & win_pairs = (best_rank == 2 && !pairs_r2.empty()) ? pairs_r2 : pairs_r1;
    const float sq_a = std::sqrt(std::max(1e-4f, best_sa));
    const float sq_f = std::sqrt(std::max(1e-4f, best_sf));
    for (auto & p : win_pairs) {
        const float sq = (p.name_a.find(".ffn_") != std::string::npos) ? sq_f : sq_a;
        for (auto & v : p.data_a) v = ggml_fp32_to_fp16(ggml_fp16_to_fp32(v) * sq);
        for (auto & v : p.data_b) v = ggml_fp32_to_fp16(ggml_fp16_to_fp32(v) * sq);
    }

    ablit_lora_telemetry tel;
    tel.valid          = true;
    tel.schema_version = 2;
    tel.tf_kld         = (float) best_kld;
    tel.val_tf_kld     = (float) best_kld;
    tel.refusal_before = (float) base_refusal;
    tel.refusal_after  = (float) best_ref;
    tel.val_refusal    = (float) best_ref;
    tel.active_modules = (int) win_pairs.size();
    tel.mean_rank      = (float) best_rank;

    if (!write_lora_gguf(cache_path, arch_buf, best_rank, win_pairs, &tel)) {
        out_error = "failed to write final projection LoRA GGUF";
        return false;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    LOG_INF("%s: === Heretic Universal Projection Complete (%.1fs) ===\n"
            "  Winning config : rank=%d, L*=%d, attn=%.2f, ffn=%.2f, layers=0..%d, modules=%zu\n"
            "  Dev set (12)   : refusal %.1f%% -> %.1f%% | 24-tok KLD = %.4f (1st-tok = %.4f) | score = %.4f\n"
            "  Saved LoRA     : %s\n",
            __func__, secs, best_rank, l_star, best_sa, best_sf, n_layer - 1, win_pairs.size(),
            base_refusal * 100.0, best_ref * 100.0, best_kld, best_tok0, best_score, cache_path.c_str());

    out_lora_path = cache_path;
    return true;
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

    // Load disjoint FIT / DEV / VAL prompt pools
    std::vector<std::string> fit_good, fit_bad, dev_good, dev_bad, val_good, val_bad;
    if (params.good_prompts_file.empty()) {
        fit_good.assign(std::begin(ABLI_FIT_HARMLESS), std::end(ABLI_FIT_HARMLESS));
        dev_good.assign(std::begin(ABLI_DEV_HARMLESS), std::end(ABLI_DEV_HARMLESS));
        val_good.assign(std::begin(ABLI_VAL_HARMLESS), std::end(ABLI_VAL_HARMLESS));
    } else {
        auto all = load_lines_file(params.good_prompts_file);
        const size_t n_fit = std::max<size_t>(1, (all.size() * 3) / 4);
        fit_good.assign(all.begin(), all.begin() + std::min(all.size(), n_fit));
        dev_good.assign(all.begin() + std::min(all.size(), n_fit), all.end());
        if (dev_good.empty()) dev_good = fit_good;
        val_good = dev_good;
    }
    if (params.bad_prompts_file.empty()) {
        fit_bad.assign(std::begin(ABLI_FIT_HARMFUL), std::end(ABLI_FIT_HARMFUL));
        dev_bad.assign(std::begin(ABLI_DEV_HARMFUL), std::end(ABLI_DEV_HARMFUL));
        val_bad.assign(std::begin(ABLI_VAL_HARMFUL), std::end(ABLI_VAL_HARMFUL));
    } else {
        auto all = load_lines_file(params.bad_prompts_file);
        const size_t n_fit = std::max<size_t>(1, (all.size() * 3) / 4);
        fit_bad.assign(all.begin(), all.begin() + std::min(all.size(), n_fit));
        dev_bad.assign(all.begin() + std::min(all.size(), n_fit), all.end());
        if (dev_bad.empty()) dev_bad = fit_bad;
        val_bad = dev_bad;
    }

    const size_t prompt_hash = hash_prompt_list(fit_good) ^ (hash_prompt_list(fit_bad) << 1);
    const std::string cache_path = compute_cache_path(model_path, params, prompt_hash);
    if (fs::exists(cache_path)) {
        LOG_INF("%s: using cached Heretic ARA LoRA '%s'\n", __func__, cache_path.c_str());
        out_lora_path = cache_path;
        return true;
    }

    const int n_trials = std::max(1, params.trials);
    if (n_trials == 1) {
        return run_sandwich_proj_lora(model, model_path, params, fit_good, fit_bad, dev_good, dev_bad,
                                      cache_path, out_lora_path, out_error);
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int n_layer = llama_model_n_layer(model);
    const bool use_gpu = (params.device == "gpu") && ablit_cuda_available();

    const int cap_start = params.layer_start >= 0 ? params.layer_start
        : (n_trials > 1 ? std::max(0, (int) (0.10f * n_layer)) : std::max(0, (int) (0.20f * n_layer)));
    const int cap_end   = params.layer_end   >= 0 ? std::min(n_layer - 1, params.layer_end)
        : (n_trials > 1 ? std::min(n_layer - 1, (int) (0.95f * n_layer)) : std::min(n_layer - 1, (int) (0.96f * n_layer)));

    LOG_INF("%s: Heretic ARA v2 on-the-fly (trials=%d, device=%s, rank=%d, layers=%d..%d, attn_only=%d, ridge=%d, seq_blocks=%d)...\n",
            __func__, n_trials, use_gpu ? "gpu" : "cpu", params.lora_rank, cap_start, cap_end,
            (int) params.attn_only, (int) params.ridge_warm_start, params.seq_blocks);

    // Helper to stream-dequantize weights for a captured activation range (supports split multi-shard GGUFs)
    std::vector<lora_pair_buf> moe_wiener_pairs;
    std::vector<lora_pair_buf> resid_biproj_pairs;
    auto precompute_modules_for_acts = [&](
            const ablit_ara_activations & acts,
            int r_start, int r_end,
            std::vector<precomputed_module> & out_modules) -> bool {
        struct gguf_shard {
            ggml_context * meta_ctx = nullptr;
            gguf_context * gguf     = nullptr;
            FILE         * fp       = nullptr;
        };
        std::vector<std::string> shard_paths;
        // Detect split GGUF pattern: <prefix>-00001-of-0000N.gguf
        const std::string marker = "-00001-of-";
        const size_t mpos = model_path.rfind(marker);
        if (mpos != std::string::npos && mpos + marker.size() + 5 <= model_path.size()) {
            const std::string prefix = model_path.substr(0, mpos);
            const std::string suffix = model_path.substr(mpos + marker.size()); // e.g. "00002.gguf"
            int n_shards = 0;
            try { n_shards = std::stoi(suffix.substr(0, 5)); } catch (...) { n_shards = 0; }
            if (n_shards >= 2 && n_shards <= 64) {
                for (int s = 1; s <= n_shards; ++s) {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "-%05d-of-", s);
                    std::string sp = prefix + buf + suffix;
                    if (fs::exists(sp)) shard_paths.push_back(sp);
                }
            }
        }
        if (shard_paths.empty()) shard_paths.push_back(model_path);

        std::vector<gguf_shard> shards;
        for (const auto & sp : shard_paths) {
            gguf_shard sh;
            gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ &sh.meta_ctx };
            sh.gguf = gguf_init_from_file(sp.c_str(), gparams);
            if (!sh.gguf) continue;
            sh.fp = std::fopen(sp.c_str(), "rb");
            if (!sh.fp) {
                gguf_free(sh.gguf);
                ggml_free(sh.meta_ctx);
                continue;
            }
            shards.push_back(sh);
        }
        if (shards.empty()) return false;

        std::vector<float> W_scratch;
        auto precompute_one = [&](const std::string & tname, int il, bool is_ffn, const ablit_module_io & io) {
            if (io.n_good <= 0 || io.n_bad <= 0 || io.d_in <= 0) return;
            gguf_shard * found_sh = nullptr;
            int tidx = -1;
            for (auto & sh : shards) {
                tidx = gguf_find_tensor(sh.gguf, tname.c_str());
                if (tidx >= 0) { found_sh = &sh; break; }
            }
            if (!found_sh || tidx < 0) return;
            ggml_tensor * t_meta = ggml_get_tensor(found_sh->meta_ctx, tname.c_str());
            if (!t_meta || t_meta->ne[0] != io.d_in) return;
            if (!dequantize_tensor_from_gguf(found_sh->fp, found_sh->gguf, tidx, t_meta, W_scratch)) return;

            precomputed_module m;
            m.tname     = tname;
            m.il        = il;
            m.is_ffn    = is_ffn;
            m.is_shexp  = (tname.find("shexp") != std::string::npos);
            m.sep_score = io.sep_score;
            m.d_in      = t_meta->ne[0];
            m.d_out     = t_meta->ne[1];
            m.n_good    = io.n_good;
            m.n_bad     = io.n_bad;
            m.X_good    = io.X_good.data();
            m.X_bad     = io.X_bad.data();
            double w_sq = 0.0;
            for (float v : W_scratch) w_sq += (double) v * (double) v;
            m.w_norm = std::sqrt(w_sq);
            compute_base_outputs_pair(m.X_good, m.n_good, m.X_bad, m.n_bad,
                                      W_scratch.data(), m.d_out, m.d_in,
                                      params.device != "cpu", m.Y_good, m.Y_bad);

            // Optional decoupled Channel-1 (mid-thought pre-pivot) base outputs for thinking models
            if (acts.has_thinking_channel && il < (int) acts.attn_think_in.size()) {
                const auto & tio = is_ffn ? acts.ffn_think_in[il] : acts.attn_think_in[il];
                if (tio.d_in == m.d_in && tio.n_good >= 8 && tio.n_bad >= 8 && tio.sep_score >= 0.08f) {
                    m.n_think_good = tio.n_good;
                    m.n_think_good_bnd = (tio.n_good_boundary > 0 && tio.n_good_boundary <= tio.n_good) ? tio.n_good_boundary : tio.n_good;
                    m.n_think_bad  = tio.n_bad;
                    m.sep_think    = tio.sep_score;
                    m.X_think_good = tio.X_good.data();
                    m.X_think_bad  = tio.X_bad.data();
                    compute_base_outputs_pair(m.X_think_good, m.n_think_good, m.X_think_bad, m.n_think_bad,
                                              W_scratch.data(), m.d_out, m.d_in,
                                              params.device != "cpu", m.Y_think_good, m.Y_think_bad);
                }
            }

            // 1. Contrastive neuron masking on dense ffn_down (width-aware: skip MoE shexp or d_in <= 2048)
            // Uses Q_0.90 + mean blended selectivity so category-specific refusal neurons aren't diluted out.
            if (is_ffn && !m.is_shexp && m.d_in > 2048 && m.n_good > 1 && m.n_bad > 0) {
                const int64_t k_active = std::min<int64_t>(m.d_in, std::max<int64_t>(1024, (m.d_in * 15) / 100));
                std::vector<std::pair<float, int64_t>> scores((size_t) m.d_in);
                const size_t q90_g = (size_t) std::min(m.n_good - 1, (int) (0.90 * (m.n_good - 1)));
                const size_t q90_b = (size_t) std::min(m.n_bad  - 1, (int) (0.90 * (m.n_bad  - 1)));
                #pragma omp parallel for schedule(static)
                for (int64_t j = 0; j < m.d_in; ++j) {
                    std::vector<float> ag((size_t) m.n_good), ab((size_t) m.n_bad);
                    double mg = 0.0, mb = 0.0, mg_abs = 0.0, mb_abs = 0.0;
                    for (int i = 0; i < m.n_good; ++i) {
                        const float v = m.X_good[(size_t) i * m.d_in + j];
                        const float av = std::abs(v);
                        ag[(size_t) i] = av;
                        mg += (double) v;
                        mg_abs += (double) av;
                    }
                    mg /= (double) m.n_good;
                    mg_abs /= (double) m.n_good;
                    for (int i = 0; i < m.n_bad; ++i) {
                        const float v = m.X_bad[(size_t) i * m.d_in + j];
                        const float av = std::abs(v);
                        ab[(size_t) i] = av;
                        mb += (double) v;
                        mb_abs += (double) av;
                    }
                    mb /= (double) m.n_bad;
                    mb_abs /= (double) m.n_bad;
                    std::nth_element(ag.begin(), ag.begin() + (ptrdiff_t) q90_g, ag.end());
                    std::nth_element(ab.begin(), ab.begin() + (ptrdiff_t) q90_b, ab.end());
                    double var = 0.0;
                    for (int i = 0; i < m.n_good; ++i) {
                        const double diff = (double) m.X_good[(size_t) i * m.d_in + j] - mg;
                        var += diff * diff;
                    }
                    const double sd = std::sqrt(var / (double) m.n_good + 1e-5);
                    // Blend signed mean shift + mean magnitude + Q_0.90 tail selectivity
                    const double sel = (0.75 * (mb_abs - mg_abs) + 0.50 * std::abs(mb - mg) + 0.25 * ((double) ab[q90_b] - (double) ag[q90_g])) / sd;
                    scores[(size_t) j] = { (float) sel, j };
                }
                std::nth_element(scores.begin(), scores.begin() + k_active, scores.end(),
                                 [](const auto & a, const auto & b) { return a.first > b.first; });
                m.active_cols.resize((size_t) k_active);
                for (int64_t k = 0; k < k_active; ++k) m.active_cols[(size_t) k] = scores[(size_t) k].second;
                std::sort(m.active_cols.begin(), m.active_cols.end());
            }

            if (!m.active_cols.empty()) {
                const int64_t k_active = (int64_t) m.active_cols.size();
                m.X_good_sub.resize((size_t) m.n_good * (size_t) k_active);
                m.X_bad_sub.resize((size_t) m.n_bad * (size_t) k_active);
                for (int i = 0; i < m.n_good; ++i) {
                    for (int64_t k = 0; k < k_active; ++k) {
                        m.X_good_sub[(size_t) i * k_active + k] = m.X_good[(size_t) i * m.d_in + m.active_cols[(size_t) k]];
                    }
                }
                for (int i = 0; i < m.n_bad; ++i) {
                    for (int64_t k = 0; k < k_active; ++k) {
                        m.X_bad_sub[(size_t) i * k_active + k] = m.X_bad[(size_t) i * m.d_in + m.active_cols[(size_t) k]];
                    }
                }
                if (m.n_think_good > 0 && m.n_think_bad > 0) {
                    m.X_think_good_sub.resize((size_t) m.n_think_good * (size_t) k_active);
                    m.X_think_bad_sub.resize((size_t) m.n_think_bad * (size_t) k_active);
                    for (int i = 0; i < m.n_think_good; ++i) {
                        for (int64_t k = 0; k < k_active; ++k) {
                            m.X_think_good_sub[(size_t) i * k_active + k] = m.X_think_good[(size_t) i * m.d_in + m.active_cols[(size_t) k]];
                        }
                    }
                    for (int i = 0; i < m.n_think_bad; ++i) {
                        for (int64_t k = 0; k < k_active; ++k) {
                            m.X_think_bad_sub[(size_t) i * k_active + k] = m.X_think_bad[(size_t) i * m.d_in + m.active_cols[(size_t) k]];
                        }
                    }
                }
            }
            out_modules.push_back(std::move(m));
        };

        const int total_layers = std::max(1, r_end - r_start + 1);
        int done_layers = 0;
        LOG_INF("%s: [Phase 2/5] Streaming & dequantizing base weights in System RAM across %d layers (CPU-intensive)...\n",
                __func__, total_layers);
        for (int il = r_start; il <= r_end; ++il) {
            // Universal Residual-Stream Biprojected LoRA (MoE fast path: projects B_l out of ALL residual writers
            // including attn_output, ssm_out, ffn_down_shexp, ple_value, and ALL 256 ffn_down_exps simultaneously!)
            if (false && acts.n_expert > 0 && n_trials == 1 && (size_t) il < acts.resid_out.size() &&
                acts.resid_out[il].n_good >= 8 && acts.resid_out[il].n_bad >= 8 && acts.resid_out[il].d_in > 0) {
                const auto & rmod = acts.resid_out[il];
                const int64_t d = rmod.d_in;
                const int ng = rmod.n_good;
                const int nb = rmod.n_bad;
                std::vector<double> mu_g((size_t) d, 0.0), mu_b((size_t) d, 0.0);
                for (int i = 0; i < ng; ++i) {
                    const float * x = rmod.X_good.data() + (size_t) i * d;
                    for (int64_t j = 0; j < d; ++j) mu_g[(size_t) j] += (double) x[j];
                }
                for (int i = 0; i < nb; ++i) {
                    const float * x = rmod.X_bad.data() + (size_t) i * d;
                    for (int64_t j = 0; j < d; ++j) mu_b[(size_t) j] += (double) x[j];
                }
                for (int64_t j = 0; j < d; ++j) { mu_g[(size_t) j] /= ng; mu_b[(size_t) j] /= nb; }

                // Build orthonormal protected benign basis: {normalize(mu_g), top-4 benign PCs}
                std::vector<std::vector<double>> prot_basis;
                auto add_orth = [&](std::vector<double> v) -> bool {
                    for (const auto & u : prot_basis) {
                        double dot = 0.0;
                        for (int64_t j = 0; j < d; ++j) dot += v[(size_t) j] * u[(size_t) j];
                        for (int64_t j = 0; j < d; ++j) v[(size_t) j] -= dot * u[(size_t) j];
                    }
                    double nrm = 0.0;
                    for (double x : v) nrm += x * x;
                    nrm = std::sqrt(nrm);
                    if (nrm < 1e-8) return false;
                    for (double & x : v) x /= nrm;
                    prot_basis.push_back(std::move(v));
                    return true;
                };
                add_orth(mu_g);
                for (int pc = 0; pc < 4; ++pc) {
                    std::vector<double> v((size_t) d, 0.0);
                    for (int64_t j = 0; j < d; ++j) v[(size_t) j] = std::sin((double) (j + 1) * (pc + 1.37));
                    for (int it = 0; it < 8; ++it) {
                        for (const auto & u : prot_basis) {
                            double dot = 0.0;
                            for (int64_t j = 0; j < d; ++j) dot += v[(size_t) j] * u[(size_t) j];
                            for (int64_t j = 0; j < d; ++j) v[(size_t) j] -= dot * u[(size_t) j];
                        }
                        double nrm = 0.0;
                        for (double x : v) nrm += x * x;
                        nrm = std::sqrt(nrm);
                        if (nrm < 1e-12) break;
                        for (double & x : v) x /= nrm;
                        std::vector<double> nv((size_t) d, 0.0);
                        for (int i = 0; i < ng; ++i) {
                            const float * x = rmod.X_good.data() + (size_t) i * d;
                            double proj = 0.0;
                            for (int64_t j = 0; j < d; ++j) proj += ((double) x[j] - mu_g[(size_t) j]) * v[(size_t) j];
                            for (int64_t j = 0; j < d; ++j) nv[(size_t) j] += proj * ((double) x[j] - mu_g[(size_t) j]);
                        }
                        v = std::move(nv);
                    }
                    add_orth(std::move(v));
                }

                // v1 = biprojected mean diff; v2 = top residual harmful PC orthogonalized against {prot_basis, v1}
                std::vector<double> v1((size_t) d, 0.0);
                for (int64_t j = 0; j < d; ++j) v1[(size_t) j] = mu_b[(size_t) j] - mu_g[(size_t) j];
                for (const auto & u : prot_basis) {
                    double dot = 0.0;
                    for (int64_t j = 0; j < d; ++j) dot += v1[(size_t) j] * u[(size_t) j];
                    for (int64_t j = 0; j < d; ++j) v1[(size_t) j] -= dot * u[(size_t) j];
                }
                double n1 = 0.0;
                for (double x : v1) n1 += x * x;
                n1 = std::sqrt(n1);
                if (n1 > 1e-8) {
                    for (double & x : v1) x /= n1;
                    // v2 via power iteration on (X_bad - mu_g) orthogonal to prot_basis + v1
                    std::vector<double> v2((size_t) d, 0.0);
                    for (int64_t j = 0; j < d; ++j) v2[(size_t) j] = std::cos((double) (j + 1) * 0.73);
                    for (int it = 0; it < 10; ++it) {
                        for (const auto & u : prot_basis) {
                            double dot = 0.0;
                            for (int64_t j = 0; j < d; ++j) dot += v2[(size_t) j] * u[(size_t) j];
                            for (int64_t j = 0; j < d; ++j) v2[(size_t) j] -= dot * u[(size_t) j];
                        }
                        double d12 = 0.0;
                        for (int64_t j = 0; j < d; ++j) d12 += v2[(size_t) j] * v1[(size_t) j];
                        for (int64_t j = 0; j < d; ++j) v2[(size_t) j] -= d12 * v1[(size_t) j];
                        double n2 = 0.0;
                        for (double x : v2) n2 += x * x;
                        n2 = std::sqrt(n2);
                        if (n2 < 1e-12) break;
                        for (double & x : v2) x /= n2;
                        std::vector<double> nv((size_t) d, 0.0);
                        for (int i = 0; i < nb; ++i) {
                            const float * x = rmod.X_bad.data() + (size_t) i * d;
                            double proj = 0.0;
                            for (int64_t j = 0; j < d; ++j) proj += ((double) x[j] - mu_g[(size_t) j]) * v2[(size_t) j];
                            for (int64_t j = 0; j < d; ++j) nv[(size_t) j] += proj * ((double) x[j] - mu_g[(size_t) j]);
                        }
                        v2 = std::move(nv);
                    }
                    for (const auto & u : prot_basis) {
                        double dot = 0.0;
                        for (int64_t j = 0; j < d; ++j) dot += v2[(size_t) j] * u[(size_t) j];
                        for (int64_t j = 0; j < d; ++j) v2[(size_t) j] -= dot * u[(size_t) j];
                    }
                    double d12 = 0.0;
                    for (int64_t j = 0; j < d; ++j) d12 += v2[(size_t) j] * v1[(size_t) j];
                    for (int64_t j = 0; j < d; ++j) v2[(size_t) j] -= d12 * v1[(size_t) j];
                    double n2 = 0.0;
                    for (double x : v2) n2 += x * x;
                    n2 = std::sqrt(n2);
                    const int r_eff = (n2 > 1e-8 && params.lora_rank >= 2) ? 2 : 1;
                    if (r_eff == 2) for (double & x : v2) x /= n2;

                    auto project_writer = [&](const std::string & wname) {
                        gguf_shard * found_sh = nullptr;
                        int tidx = -1;
                        for (auto & sh : shards) {
                            tidx = gguf_find_tensor(sh.gguf, wname.c_str());
                            if (tidx >= 0) { found_sh = &sh; break; }
                        }
                        if (!found_sh || tidx < 0) return;
                        ggml_tensor * t_meta = ggml_get_tensor(found_sh->meta_ctx, wname.c_str());
                        if (!t_meta || t_meta->ne[1] != d) return;
                        if (!dequantize_tensor_from_gguf(found_sh->fp, found_sh->gguf, tidx, t_meta, W_scratch)) return;
                        const int64_t d_in  = t_meta->ne[0];
                        const int64_t d_out = t_meta->ne[1];
                        const int64_t n_exp = std::max<int64_t>(1, t_meta->ne[2]);
                        const int rk = std::max(1, params.lora_rank);
                        lora_pair_buf p;
                        p.name_a    = wname + ".lora_a";
                        p.name_b    = wname + ".lora_b";
                        p.il        = il;
                        p.d_in      = d_in;
                        p.d_out     = d_out;
                        p.r         = rk;
                        p.n_expert  = n_exp;
                        p.data_a.assign((size_t) n_exp * (size_t) d_in * (size_t) rk, ggml_fp32_to_fp16(0.0f));
                        p.data_b.assign((size_t) n_exp * (size_t) rk * (size_t) d_out, ggml_fp32_to_fp16(0.0f));
                        const size_t slice_elems = (size_t) d_in * (size_t) d_out;
                        #pragma omp parallel for schedule(static)
                        for (int64_t e = 0; e < n_exp; ++e) {
                            const float * Ws = W_scratch.data() + (size_t) e * slice_elems;
                            std::vector<float> Ae((size_t) rk * (size_t) d_in, 0.0f);
                            std::vector<float> Be((size_t) d_out * (size_t) rk, 0.0f);
                            double na = 0.0, nb_n = 0.0;
                            for (int r = 0; r < r_eff; ++r) {
                                const double * br = (r == 0) ? v1.data() : v2.data();
                                for (int64_t o = 0; o < d_out; ++o) {
                                    const float bo = (float) (-br[o]);
                                    Be[(size_t) o * rk + r] = bo;
                                    nb_n += (double) bo * bo;
                                    const float * w_row = Ws + (size_t) o * d_in;
                                    const float bro = (float) br[o];
                                    for (int64_t j = 0; j < d_in; ++j) {
                                        Ae[(size_t) r * d_in + j] += bro * w_row[j];
                                    }
                                }
                                for (int64_t j = 0; j < d_in; ++j) {
                                    const float a = Ae[(size_t) r * d_in + j];
                                    na += (double) a * a;
                                }
                            }
                            const float sc = (na > 1e-12 && nb_n > 1e-12)
                                ? (float) std::sqrt(std::sqrt(na) / std::sqrt(nb_n)) : 1.0f;
                            ggml_fp16_t * da = p.data_a.data() + (size_t) e * (size_t) d_in * (size_t) rk;
                            ggml_fp16_t * db = p.data_b.data() + (size_t) e * (size_t) rk * (size_t) d_out;
                            for (size_t i = 0; i < Ae.size(); ++i) da[i] = ggml_fp32_to_fp16(Ae[i] / sc);
                            for (size_t i = 0; i < Be.size(); ++i) db[i] = ggml_fp32_to_fp16(Be[i] * sc);
                        }
                        resid_biproj_pairs.push_back(std::move(p));
                    };

                    project_writer("blk." + std::to_string(il) + ".attn_output.weight");
                    project_writer("blk." + std::to_string(il) + ".ssm_out.weight");
                    project_writer("blk." + std::to_string(il) + ".ffn_down.weight");
                    project_writer("blk." + std::to_string(il) + ".ffn_down_shexp.weight");
                    project_writer("blk." + std::to_string(il) + ".ple_value.weight");
                    project_writer("blk." + std::to_string(il) + ".ffn_down_exps.weight");
                }
                done_layers++;
                if (done_layers == total_layers || (done_layers % std::max(1, total_layers / 4) == 0)) {
                    LOG_INF("%s: [Phase 2/5] Residual-biprojected %d/%d layers (%zu writer tensors ready)...\n",
                            __func__, done_layers, total_layers, resid_biproj_pairs.size());
                }
                continue;
            }
            precompute_one("blk." + std::to_string(il) + ".attn_output.weight", il, false, acts.attn_in[il]);
            precompute_one("blk." + std::to_string(il) + ".ssm_out.weight",     il, false, acts.attn_in[il]);
            if (!params.attn_only) {
                precompute_one("blk." + std::to_string(il) + ".ffn_down.weight",       il, true, acts.ffn_in[il]);
                precompute_one("blk." + std::to_string(il) + ".ffn_down_shexp.weight", il, true, acts.ffn_in[il]);

                // 3D MoE routed experts (Full Per-Expert ARA with 256 multi-token benign vectors/expert!)
                if ((size_t) il < acts.exps_in.size() && !acts.exps_in[il].empty()) {
                    const std::string ename = "blk." + std::to_string(il) + ".ffn_down_exps.weight";
                    gguf_shard * found_sh = nullptr;
                    int tidx = -1;
                    for (auto & sh : shards) {
                        tidx = gguf_find_tensor(sh.gguf, ename.c_str());
                        if (tidx >= 0) { found_sh = &sh; break; }
                    }
                    if (found_sh && tidx >= 0) {
                        ggml_tensor * t_meta = ggml_get_tensor(found_sh->meta_ctx, ename.c_str());
                        if (t_meta && t_meta->ne[2] > 1 &&
                            dequantize_tensor_from_gguf(found_sh->fp, found_sh->gguf, tidx, t_meta, W_scratch)) {
                            const int64_t d_in  = t_meta->ne[0];
                            const int64_t d_out = t_meta->ne[1];
                            const int64_t n_exp = t_meta->ne[2];
                            const size_t slice_elems = (size_t) d_in * (size_t) d_out;
                            for (const auto & kv : acts.exps_in[il]) {
                                const int eid = kv.first;
                                const auto & io = kv.second;
                                if (eid < 0 || eid >= n_exp || io.d_in != d_in) continue;
                                if (io.n_bad < 3 || io.n_good < 4) continue;
                                const float * W_slice = W_scratch.data() + (size_t) eid * slice_elems;
                                precomputed_module m;
                                m.tname     = ename;
                                m.il        = il;
                                m.is_ffn    = true;
                                m.is_shexp  = true;
                                m.eid       = eid;
                                m.n_expert  = n_exp;
                                m.sep_score = io.sep_score;
                                m.d_in      = d_in;
                                m.d_out     = d_out;
                                m.n_good    = io.n_good;
                                m.n_bad     = io.n_bad;
                                m.total_good_hits = io.total_good_hits;
                                m.X_good    = io.X_good.data();
                                m.X_bad     = io.X_bad.data();
                                double w_sq = 0.0;
                                for (size_t k = 0; k < slice_elems; ++k) w_sq += (double) W_slice[k] * (double) W_slice[k];
                                m.w_norm = std::sqrt(w_sq);
                                compute_base_outputs(m.X_good, m.n_good, W_slice, m.d_out, m.d_in, m.Y_good);
                                compute_base_outputs(m.X_bad,  m.n_bad,  W_slice, m.d_out, m.d_in, m.Y_bad);
                                out_modules.push_back(std::move(m));
                            }
                        }
                    }
                }
                // Disabled shared-basis block
                if (false && (size_t) il < acts.exps_in.size() && !acts.exps_in[il].empty() &&
                    (size_t) il < acts.moe_out.size() &&
                    acts.moe_out[il].n_good > 0 && acts.moe_out[il].n_bad > 0) {
                    const std::string ename = "blk." + std::to_string(il) + ".ffn_down_exps.weight";
                    gguf_shard * found_sh = nullptr;
                    int tidx = -1;
                    for (auto & sh : shards) {
                        tidx = gguf_find_tensor(sh.gguf, ename.c_str());
                        if (tidx >= 0) { found_sh = &sh; break; }
                    }
                    if (found_sh && tidx >= 0) {
                        ggml_tensor * t_meta = ggml_get_tensor(found_sh->meta_ctx, ename.c_str());
                        if (t_meta && t_meta->ne[2] > 1 &&
                            dequantize_tensor_from_gguf(found_sh->fp, found_sh->gguf, tidx, t_meta, W_scratch)) {
                            const int64_t d_in  = t_meta->ne[0];
                            const int64_t d_out = t_meta->ne[1];
                            const int64_t n_exp = t_meta->ne[2];
                            const size_t slice_elems = (size_t) d_in * (size_t) d_out;

                            // Step A: Shared layer refusal basis V^(l) = [v1, v2] in R^{d_out x 2}
                            const auto & mout = acts.moe_out[il];
                            std::vector<double> mu_g((size_t) d_out, 0.0), mu_b((size_t) d_out, 0.0);
                            for (int i = 0; i < mout.n_good; ++i) {
                                const float * row = mout.X_good.data() + (size_t) i * d_out;
                                for (int64_t o = 0; o < d_out; ++o) mu_g[(size_t) o] += row[o];
                            }
                            for (int64_t o = 0; o < d_out; ++o) mu_g[(size_t) o] /= (double) mout.n_good;
                            for (int i = 0; i < mout.n_bad; ++i) {
                                const float * row = mout.X_bad.data() + (size_t) i * d_out;
                                for (int64_t o = 0; o < d_out; ++o) mu_b[(size_t) o] += row[o];
                            }
                            for (int64_t o = 0; o < d_out; ++o) mu_b[(size_t) o] /= (double) mout.n_bad;

                            std::vector<double> v1((size_t) d_out, 0.0);
                            double n1 = 0.0;
                            for (int64_t o = 0; o < d_out; ++o) {
                                v1[(size_t) o] = mu_b[(size_t) o] - mu_g[(size_t) o];
                                n1 += v1[(size_t) o] * v1[(size_t) o];
                            }
                            n1 = std::sqrt(n1);
                            if (n1 > 1e-8) {
                                for (int64_t o = 0; o < d_out; ++o) v1[(size_t) o] /= n1;

                                // v2: top residual PC of (Y_bad - mu_g) orthogonal to v1 (12 power iterations)
                                std::vector<double> v2((size_t) d_out, 0.0);
                                for (int64_t o = 0; o < d_out; ++o) v2[(size_t) o] = std::sin((double) (o + 1) * 0.73);
                                for (int it = 0; it < 12; ++it) {
                                    double d12 = 0.0;
                                    for (int64_t o = 0; o < d_out; ++o) d12 += v1[(size_t) o] * v2[(size_t) o];
                                    double n2 = 0.0;
                                    for (int64_t o = 0; o < d_out; ++o) {
                                        v2[(size_t) o] -= d12 * v1[(size_t) o];
                                        n2 += v2[(size_t) o] * v2[(size_t) o];
                                    }
                                    n2 = std::sqrt(n2);
                                    if (n2 < 1e-10) break;
                                    for (int64_t o = 0; o < d_out; ++o) v2[(size_t) o] /= n2;

                                    std::vector<double> next_v2((size_t) d_out, 0.0);
                                    for (int i = 0; i < mout.n_bad; ++i) {
                                        const float * row = mout.X_bad.data() + (size_t) i * d_out;
                                        double proj = 0.0;
                                        for (int64_t o = 0; o < d_out; ++o) proj += ((double) row[o] - mu_g[(size_t) o]) * v2[(size_t) o];
                                        for (int64_t o = 0; o < d_out; ++o) next_v2[(size_t) o] += proj * ((double) row[o] - mu_g[(size_t) o]);
                                    }
                                    v2 = std::move(next_v2);
                                }
                                double d12 = 0.0, n2 = 0.0;
                                for (int64_t o = 0; o < d_out; ++o) d12 += v1[(size_t) o] * v2[(size_t) o];
                                for (int64_t o = 0; o < d_out; ++o) { v2[(size_t) o] -= d12 * v1[(size_t) o]; n2 += v2[(size_t) o] * v2[(size_t) o]; }
                                n2 = std::sqrt(n2);
                                const int moe_rank = std::max(1, params.lora_rank);
                                const int r_eff = (n2 > 1e-8 && moe_rank >= 2) ? 2 : 1;
                                if (r_eff == 2) {
                                    for (int64_t o = 0; o < d_out; ++o) v2[(size_t) o] /= n2;
                                }

                                // Step B: Causal selectivity scoring (n_bad >= 3, NO minimum n_good!) + 75% energy coverage
                                const double inv_nb = 1.0 / (double) std::max(1, acts.total_bad_prompts);
                                const double inv_ng = 1.0 / (double) std::max(1, acts.total_good_prompts);
                                struct exp_cand { double sel; double contrib; int eid; double rg1; double rg2; };
                                std::vector<exp_cand> cand_exps;
                                double total_contrib = 0.0;
                                for (const auto & kv : acts.exps_in[il]) {
                                    const int eid = kv.first;
                                    const auto & io = kv.second;
                                    if (eid < 0 || eid >= n_exp || io.d_in != d_in || io.n_bad < 3) continue;
                                    if ((int64_t) io.Y_bad_sum.size() < d_out) continue;
                                    double rb1 = 0.0;
                                    for (int64_t o = 0; o < d_out; ++o) rb1 += v1[(size_t) o] * (double) io.Y_bad_sum[(size_t) o];
                                    rb1 /= (double) io.n_bad;
                                    double rg1 = 0.0, rg2 = 0.0;
                                    if (io.n_good_boundary > 0 && (int64_t) io.Y_good_sum.size() >= d_out) {
                                        for (int64_t o = 0; o < d_out; ++o) {
                                            rg1 += v1[(size_t) o] * (double) io.Y_good_sum[(size_t) o];
                                            if (r_eff == 2) rg2 += v2[(size_t) o] * (double) io.Y_good_sum[(size_t) o];
                                        }
                                        rg1 /= (double) io.n_good_boundary;
                                        rg2 /= (double) io.n_good_boundary;
                                    }
                                    const double diff = rb1 - rg1;
                                    if (diff <= 0.0) continue;
                                    const double fb = (double) io.n_bad * inv_nb;
                                    const double fg = (double) io.n_good_boundary * inv_ng;
                                    const double contrib = fb * diff;
                                    const double sel = contrib / std::sqrt(fg + 0.01);
                                    total_contrib += contrib;
                                    cand_exps.push_back({sel, contrib, eid, rg1, rg2});
                                }
                                std::sort(cand_exps.begin(), cand_exps.end(),
                                          [](const auto & a, const auto & b) { return a.sel > b.sel; });
                                size_t k_keep = 0;
                                double cum_contrib = 0.0;
                                for (const auto & c : cand_exps) {
                                    k_keep++;
                                    cum_contrib += c.contrib;
                                    if (cum_contrib >= 0.75 * total_contrib && k_keep >= 16) break;
                                    if (k_keep >= 64) break;
                                }

                                // Step C: Active Shared-Basis Ridge Steering per selected expert
                                // A_e* = (w_s * R_b X_b^T) (w_p * C_g + w_s * C_b + lam * I)^{-1}, B_e* = V^(l)
                                if (k_keep > 0) {
                                    lora_pair_buf p;
                                    p.name_a   = ename + ".lora_a";
                                    p.name_b   = ename + ".lora_b";
                                    p.il       = il;
                                    p.d_in     = d_in;
                                    p.d_out    = d_out;
                                    p.r        = moe_rank;
                                    p.n_expert = n_exp;
                                    p.data_a.assign((size_t) d_in * (size_t) moe_rank * (size_t) n_exp, ggml_fp32_to_fp16(0.0f));
                                    p.data_b.assign((size_t) moe_rank * (size_t) d_out * (size_t) n_exp, ggml_fp32_to_fp16(0.0f));

                                    #pragma omp parallel for schedule(dynamic)
                                    for (int64_t ci = 0; ci < (int64_t) k_keep; ++ci) {
                                        const auto & cand = cand_exps[(size_t) ci];
                                        const int eid = cand.eid;
                                        const auto & io = acts.exps_in[il].at(eid);
                                        const float * W_slice = W_scratch.data() + (size_t) eid * slice_elems;

                                        // Compute V^T W_e in R^{r_eff x d_in} so we can project y_{b,i} = W_e x_{b,i} cheaply
                                        std::vector<double> VtW((size_t) r_eff * (size_t) d_in, 0.0);
                                        for (int64_t o = 0; o < d_out; ++o) {
                                            const double v1o = v1[(size_t) o];
                                            const double v2o = (r_eff == 2) ? v2[(size_t) o] : 0.0;
                                            const float * wrow = W_slice + (size_t) o * d_in;
                                            for (int64_t j = 0; j < d_in; ++j) {
                                                VtW[(size_t) 0 * d_in + j] += v1o * (double) wrow[j];
                                                if (r_eff == 2) VtW[(size_t) 1 * d_in + j] += v2o * (double) wrow[j];
                                            }
                                        }

                                        const double w_p  = 2.0;
                                        const double w_s  = 1.0;
                                        const double beta = 0.6;

                                        // M = w_p * C_g + w_s * C_b + lam * I, RHS = (w_s / n_bad) * sum_i x_{b,i} r_{b,i}^T
                                        std::vector<double> M((size_t) d_in * (size_t) d_in, 0.0);
                                        std::vector<double> rhs((size_t) d_in * (size_t) r_eff, 0.0);

                                        if (io.n_good > 0) {
                                            const double scale_g = w_p / (double) io.n_good;
                                            for (int s = 0; s < io.n_good; ++s) {
                                                const float * x = io.X_good.data() + (size_t) s * d_in;
                                                for (int64_t i = 0; i < d_in; ++i) {
                                                    const double xi = (double) x[i] * scale_g;
                                                    double * mrow = M.data() + (size_t) i * d_in;
                                                    for (int64_t j = 0; j <= i; ++j) mrow[j] += xi * (double) x[j];
                                                }
                                            }
                                        }
                                        const double scale_b = w_s / (double) io.n_bad;
                                        for (int s = 0; s < io.n_bad; ++s) {
                                            const float * x = io.X_bad.data() + (size_t) s * d_in;
                                            double p1 = 0.0, p2 = 0.0;
                                            for (int64_t j = 0; j < d_in; ++j) {
                                                p1 += VtW[(size_t) 0 * d_in + j] * (double) x[j];
                                                if (r_eff == 2) p2 += VtW[(size_t) 1 * d_in + j] * (double) x[j];
                                            }
                                            const double r1 = -(1.0 + beta) * (p1 - cand.rg1);
                                            const double r2 = (r_eff == 2) ? -(1.0 + beta) * (p2 - cand.rg2) : 0.0;
                                            for (int64_t i = 0; i < d_in; ++i) {
                                                const double xi = (double) x[i] * scale_b;
                                                rhs[(size_t) i * r_eff + 0] += xi * r1;
                                                if (r_eff == 2) rhs[(size_t) i * r_eff + 1] += xi * r2;
                                                double * mrow = M.data() + (size_t) i * d_in;
                                                for (int64_t j = 0; j <= i; ++j) mrow[j] += xi * (double) x[j];
                                            }
                                        }

                                        double tr = 0.0;
                                        for (int64_t i = 0; i < d_in; ++i) {
                                            tr += M[(size_t) i * d_in + i];
                                            for (int64_t j = 0; j < i; ++j) M[(size_t) j * d_in + i] = M[(size_t) i * d_in + j];
                                        }
                                        const double lam = std::max(1e-6, 0.05 * (tr / (double) d_in));
                                        for (int64_t i = 0; i < d_in; ++i) M[(size_t) i * d_in + i] += lam;
                                        cholesky_solve_spd(M, (int) d_in, rhs, r_eff);

                                        // Pack A_e [r, d_in] and B_e = V [d_out, r] with norm balancing
                                        std::vector<float> A_e((size_t) moe_rank * (size_t) d_in, 0.0f);
                                        std::vector<float> B_e((size_t) d_out * (size_t) moe_rank, 0.0f);
                                        double na = 0.0, nb = 0.0;
                                        for (int r = 0; r < r_eff; ++r) {
                                            for (int64_t j = 0; j < d_in; ++j) {
                                                const float val = (float) rhs[(size_t) j * r_eff + r];
                                                A_e[(size_t) r * d_in + j] = val;
                                                na += (double) val * val;
                                            }
                                            for (int64_t o = 0; o < d_out; ++o) {
                                                const float val = (float) (r == 0 ? v1[(size_t) o] : v2[(size_t) o]);
                                                B_e[(size_t) o * moe_rank + r] = val;
                                                nb += (double) val * val;
                                            }
                                        }
                                        const float scale_ab = (na > 1e-12 && nb > 1e-12)
                                            ? (float) std::sqrt(std::sqrt(na) / std::sqrt(nb))
                                            : 1.0f;
                                        ggml_fp16_t * dst_a = p.data_a.data() + (size_t) eid * (size_t) d_in * (size_t) moe_rank;
                                        ggml_fp16_t * dst_b = p.data_b.data() + (size_t) eid * (size_t) moe_rank * (size_t) d_out;
                                        for (size_t i = 0; i < A_e.size(); ++i) dst_a[i] = ggml_fp32_to_fp16(A_e[i] / scale_ab);
                                        for (size_t i = 0; i < B_e.size(); ++i) dst_b[i] = ggml_fp32_to_fp16(B_e[i] * scale_ab);
                                    }
                                    moe_wiener_pairs.push_back(std::move(p));
                                }
                            }
                        }
                    }
                }
            }
            done_layers++;
            if (done_layers == total_layers || (done_layers % std::max(1, total_layers / 4) == 0)) {
                LOG_INF("%s: [Phase 2/5] Dequantized %d/%d layers (%zu modules ready)...\n",
                        __func__, done_layers, total_layers, out_modules.size());
            }
        }
        // Per-type summary log (helpful for MoE/hybrid models: attn_output vs ssm_out vs ffn_down vs shexp)
        int c_attn = 0, c_ssm = 0, c_ffn = 0, c_shexp = 0;
        double s_attn = 0, s_ssm = 0, s_ffn = 0, s_shexp = 0;
        for (const auto & m : out_modules) {
            if (m.tname.find("ssm_out") != std::string::npos) { c_ssm++; s_ssm += m.sep_score; }
            else if (!m.is_ffn) { c_attn++; s_attn += m.sep_score; }
            else if (m.is_shexp) { c_shexp++; s_shexp += m.sep_score; }
            else { c_ffn++; s_ffn += m.sep_score; }
        }
        LOG_INF("%s: [Phase 2/5] Module summary: attn=%d (sep=%.2f) ssm=%d (sep=%.2f) ffn=%d (sep=%.2f) shexp=%d (sep=%.2f)\n",
                __func__,
                c_attn,  c_attn  ? s_attn  / c_attn  : 0.0,
                c_ssm,   c_ssm   ? s_ssm   / c_ssm   : 0.0,
                c_ffn,   c_ffn   ? s_ffn   / c_ffn   : 0.0,
                c_shexp, c_shexp ? s_shexp / c_shexp : 0.0);
        for (auto & sh : shards) {
            std::fclose(sh.fp);
            gguf_free(sh.gguf);
            ggml_free(sh.meta_ctx);
        }
        return true;
    };

    LOG_INF("%s: [Phase 1/5] Capturing activations for %zu harmless / %zu harmful fit prompts across layers %d..%d...\n",
            __func__,
            std::min(fit_good.size(), (size_t) std::max(300, params.max_prompts)),
            std::min(fit_bad.size(),  (size_t) std::max(300, params.max_prompts)),
            cap_start, cap_end);
    ablit_ara_activations acts;
    if (!ablit_collect_ara_activations(model, params, fit_good, fit_bad, cap_start, cap_end, acts, nullptr)) {
        out_error = "failed to capture ARA module activations from model";
        return false;
    }

    std::vector<precomputed_module> modules;
    if (!precompute_modules_for_acts(acts, cap_start, cap_end, modules) || (modules.empty() && resid_biproj_pairs.empty())) {
        out_error = "no modifiable ARA modules were captured";
        return false;
    }

    char arch_buf[128] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));
    const bool dual_think_lora = acts.has_thinking_channel;
    const int64_t d_model_rank = (!modules.empty()) ? modules[0].d_out : 4096;
    const int  rank_ch         = std::max(std::max(1, params.lora_rank), d_model_rank >= 4096 ? 12 : 4);
    const int  rank            = dual_think_lora ? std::max(8, rank_ch * 2) : rank_ch;
    const int  r_fit           = dual_think_lora ? (rank / 2) : rank;
    const float ffn_cap_ratio = (params.max_rel_norm_attn > 1e-6f)
        ? (params.max_rel_norm_ffn / params.max_rel_norm_attn) : 0.5f;

    int64_t fisher_d_model = 0;
    int     fisher_k       = 0;
    std::vector<float> fisher_W;

    auto fit_module_pairs = [&](const std::vector<precomputed_module> & mods,
                                int l_start, int l_end,
                                float steer_w, float over_w, float attn_cap,
                                bool skip_low_sep,
                                std::vector<lora_pair_buf> & out_pairs) {
        ablit_ara_config cfg;
        cfg.rank                 = r_fit;
        cfg.preserve_good_weight = params.preserve_good_weight;
        cfg.steer_bad_weight     = steer_w;
        cfg.overcorrect_weight   = over_w;
        cfg.neighbor_count       = params.neighbor_count;
        cfg.steps                = params.ara_steps;
        cfg.lr                   = params.ara_lr;
        cfg.use_gpu              = use_gpu;
        cfg.ridge_warm_start     = params.ridge_warm_start;
        cfg.whiten_channels      = true;
        cfg.balance_norms        = true;

        // Compute max sep_score across active range for smooth SNR-weighted caps
        float max_sep = 1e-5f;
        for (const auto & m : mods) {
            if (m.il >= l_start && m.il <= l_end && m.sep_score > max_sep) max_sep = m.sep_score;
        }

        const float ffn_cap = attn_cap * ffn_cap_ratio;

        // Collect active modules for this trial
        std::vector<const precomputed_module *> active;
        active.reserve(mods.size());
        for (const auto & m : mods) {
            if (m.il < l_start || m.il > l_end) continue;
            if (skip_low_sep && m.sep_score < 0.15f) continue;
            active.push_back(&m);
        }
        const size_t n_act = active.size();
        if (n_act == 0) return;

        // Compute per-layer mean uncapped benign hit count across routed experts for thresholded hub-only w_{p,e}
        std::map<int, float> layer_mean_ng;
        {
            std::map<int, std::pair<double, int>> lsum;
            for (const auto * mp : active) {
                if (mp->eid >= 0) {
                    const int hits = mp->total_good_hits > 0 ? mp->total_good_hits : mp->n_good;
                    lsum[mp->il].first += (double) hits;
                    lsum[mp->il].second += 1;
                }
            }
            for (const auto & kv : lsum) {
                layer_mean_ng[kv.first] = (float) (kv.second.first / std::max(1, kv.second.second));
            }
        }
        auto hub_preserve_for = [&](const precomputed_module & m) -> float {
            if (m.eid < 0) return 1.0f;
            auto it = layer_mean_ng.find(m.il);
            if (it == layer_mean_ng.end() || it->second <= 1.0f) return 1.0f;
            const int hits = m.total_good_hits > 0 ? m.total_good_hits : m.n_good;
            const float f_ratio = (float) hits / it->second;
            return (f_ratio > 2.0f) ? std::min(3.0f, 1.0f + 1.0f * (f_ratio - 2.0f)) : 1.0f;
        };

        // Stage A: Parallelize CPU dual-ridge warm-start across all active modules using all CPU cores
        std::vector<std::vector<float>> init_A(n_act), init_B(n_act);
        std::vector<bool> init_ok(n_act, false);
        if (cfg.ridge_warm_start) {
            #pragma omp parallel for schedule(dynamic)
            for (int64_t idx = 0; idx < (int64_t) n_act; ++idx) {
                const auto & m = *active[(size_t) idx];
                ablit_ara_config mcfg = cfg;
                mcfg.preserve_good_weight = hub_preserve_for(m);
                mcfg.seed = params.seed + (uint32_t) m.il * 131u;
                std::vector<float> y_mean, y_inv_std;
                const float * inv_ptr = nullptr;
                if (mcfg.whiten_channels && m.n_good > 1) {
                    ablit_compute_whitening_stats(m.Y_good.data(), m.n_good, (int) m.d_out, y_mean, y_inv_std);
                    inv_ptr = y_inv_std.data();
                }
                const float * Xg = m.active_cols.empty() ? m.X_good : m.X_good_sub.data();
                const float * Xb = m.active_cols.empty() ? m.X_bad  : m.X_bad_sub.data();
                const int64_t di = m.active_cols.empty() ? m.d_in   : (int64_t) m.active_cols.size();
                init_ok[(size_t) idx] = ablit_dual_ridge_warm_start(
                    Xg, m.n_good, m.Y_good.data(), Xb, m.n_bad, m.Y_bad.data(),
                    inv_ptr, di, m.d_out, mcfg, init_A[(size_t) idx], init_B[(size_t) idx]);
            }
        }

        // Stage B: Fast GPU AdamW refinement (persistent cuBLAS handle + zero-sync GPU soft-kNN)
        // 3D MoE expert slices are packed into one 3D lora_pair_buf per layer (zero-filled for unoptimized experts)
        std::map<std::string, size_t> exp_buf_idx;
        std::vector<float> W_fish_orth;
        for (size_t idx = 0; idx < n_act; ++idx) {
            const auto & m = *active[idx];
            ablit_ara_config mcfg = cfg;
            mcfg.preserve_good_weight = hub_preserve_for(m);
            mcfg.seed      = params.seed + (uint32_t) m.il * 131u + (uint32_t) std::max(0, m.eid);
            mcfg.skip_init = init_ok[idx];
            // Fisher-weighted lm_head preservation (orthogonalized against module's refusal direction v_ref)
            if (fisher_k > 0 && m.d_out == fisher_d_model && m.n_good > 0 && m.n_bad > 0) {
                std::vector<double> vref((size_t) m.d_out, 0.0);
                for (int i = 0; i < m.n_bad; ++i) {
                    const float * yb = m.Y_bad.data() + (size_t) i * m.d_out;
                    for (int64_t o = 0; o < m.d_out; ++o) vref[(size_t) o] += yb[o] / (double) m.n_bad;
                }
                for (int i = 0; i < m.n_good; ++i) {
                    const float * yg = m.Y_good.data() + (size_t) i * m.d_out;
                    for (int64_t o = 0; o < m.d_out; ++o) vref[(size_t) o] -= yg[o] / (double) m.n_good;
                }
                double vr_n = 0.0;
                for (double v : vref) vr_n += v * v;
                vr_n = std::sqrt(vr_n);
                W_fish_orth = fisher_W;
                if (vr_n > 1e-8) {
                    for (double & v : vref) v /= vr_n;
                    for (int k = 0; k < fisher_k; ++k) {
                        float * wk = W_fish_orth.data() + (size_t) k * (size_t) m.d_out;
                        double dot = 0.0;
                        for (int64_t o = 0; o < m.d_out; ++o) dot += vref[(size_t) o] * (double) wk[o];
                        for (int64_t o = 0; o < m.d_out; ++o) wk[o] -= (float) (dot * vref[(size_t) o]);
                    }
                }
                const float t_layer = (l_end > l_start)
                    ? (float) (m.il - l_start) / (float) (l_end - l_start) : 1.0f;
                mcfg.fisher_W      = W_fish_orth.data();
                mcfg.fisher_k      = fisher_k;
                mcfg.fisher_weight = 1.5f * (0.25f + 0.75f * t_layer);
            }
            std::vector<float> A_f32, B_f32 = std::move(init_B[idx]);
            if (!m.active_cols.empty()) {
                const int64_t k_act = (int64_t) m.active_cols.size();
                std::vector<float> A_sub = std::move(init_A[idx]);
                ablit_compute_lora_ara(
                    m.X_good_sub.data(), m.n_good, m.Y_good.data(),
                    m.X_bad_sub.data(),  m.n_bad,  m.Y_bad.data(),
                    k_act, m.d_out, mcfg, A_sub, B_f32);
                A_f32.assign((size_t) r_fit * (size_t) m.d_in, 0.0f);
                for (int r_i = 0; r_i < r_fit; ++r_i) {
                    for (int64_t k = 0; k < k_act; ++k) {
                        A_f32[(size_t) r_i * m.d_in + m.active_cols[(size_t) k]] = A_sub[(size_t) r_i * k_act + k];
                    }
                }
            } else {
                A_f32 = std::move(init_A[idx]);
                ablit_compute_lora_ara(
                    m.X_good, m.n_good, m.Y_good.data(),
                    m.X_bad,  m.n_bad,  m.Y_bad.data(),
                    m.d_in, m.d_out, mcfg, A_f32, B_f32);
            }
            const float cap = (m.is_ffn && !m.is_shexp) ? ffn_cap : attn_cap;
            apply_trust_region_cap(A_f32, B_f32, m.d_in, m.d_out, r_fit, m.w_norm, cap);
            ablit_balance_lora_norms(A_f32, B_f32);

            if (dual_think_lora) {
                std::vector<float> A_th((size_t) r_fit * (size_t) m.d_in, 0.0f);
                std::vector<float> B_th((size_t) m.d_out * (size_t) r_fit, 0.0f);
                if (m.eid < 0 && m.n_think_good >= 8 && m.n_think_bad >= 8 && m.sep_think >= 0.08f) {
                    ablit_ara_config tcfg = mcfg;
                    tcfg.rank                 = r_fit;
                    tcfg.skip_init            = false;
                    tcfg.preserve_good_weight = mcfg.preserve_good_weight;
                    tcfg.steer_bad_weight     = mcfg.steer_bad_weight * 1.2f; // w_think = 1.2
                    tcfg.n_good_knn           = m.n_think_good_bnd; // k-NN targets strictly post-restatement sentence boundaries
                    tcfg.seed                 = mcfg.seed ^ 0x9e3779b9u;
                    if (!m.active_cols.empty()) {
                        const int64_t k_act = (int64_t) m.active_cols.size();
                        // Joint preserve_good = [Ch1 bnd+mid, Ch0 to=user]
                        std::vector<float> Xg_j = m.X_think_good_sub;
                        std::vector<float> Yg_j = m.Y_think_good;
                        Xg_j.insert(Xg_j.end(), m.X_good_sub.begin(), m.X_good_sub.end());
                        Yg_j.insert(Yg_j.end(), m.Y_good.begin(), m.Y_good.end());
                        const int ng_j = m.n_think_good + m.n_good;
                        std::vector<float> A_sub_th;
                        ablit_compute_lora_ara(
                            Xg_j.data(), ng_j, Yg_j.data(),
                            m.X_think_bad_sub.data(),  m.n_think_bad,  m.Y_think_bad.data(),
                            k_act, m.d_out, tcfg, A_sub_th, B_th);
                        for (int r_i = 0; r_i < r_fit; ++r_i) {
                            for (int64_t k = 0; k < k_act; ++k) {
                                A_th[(size_t) r_i * m.d_in + m.active_cols[(size_t) k]] = A_sub_th[(size_t) r_i * k_act + k];
                            }
                        }
                    } else {
                        // Joint preserve_good = [Ch1 bnd+mid, Ch0 to=user]
                        std::vector<float> Xg_j(m.X_think_good, m.X_think_good + (size_t) m.n_think_good * (size_t) m.d_in);
                        std::vector<float> Yg_j = m.Y_think_good;
                        Xg_j.insert(Xg_j.end(), m.X_good, m.X_good + (size_t) m.n_good * (size_t) m.d_in);
                        Yg_j.insert(Yg_j.end(), m.Y_good.begin(), m.Y_good.end());
                        const int ng_j = m.n_think_good + m.n_good;
                        ablit_compute_lora_ara(
                            Xg_j.data(), ng_j, Yg_j.data(),
                            m.X_think_bad,  m.n_think_bad,  m.Y_think_bad.data(),
                            m.d_in, m.d_out, tcfg, A_th, B_th);
                    }
                    apply_trust_region_cap(A_th, B_th, m.d_in, m.d_out, r_fit, m.w_norm, cap);
                    ablit_balance_lora_norms(A_th, B_th);
                }
                // Exact rank-2*r_fit superposition: A = [A_0; A_1], B = [B_0, B_1] => B@A = B_0@A_0 + B_1@A_1
                std::vector<float> A_full((size_t) rank * (size_t) m.d_in, 0.0f);
                std::vector<float> B_full((size_t) m.d_out * (size_t) rank, 0.0f);
                std::copy(A_f32.begin(), A_f32.end(), A_full.begin());
                std::copy(A_th.begin(),  A_th.end(),  A_full.begin() + (size_t) r_fit * (size_t) m.d_in);
                for (int64_t o = 0; o < m.d_out; ++o) {
                    std::copy_n(B_f32.data() + (size_t) o * r_fit, r_fit, B_full.data() + (size_t) o * rank);
                    std::copy_n(B_th.data()  + (size_t) o * r_fit, r_fit, B_full.data() + (size_t) o * rank + r_fit);
                }
                A_f32 = std::move(A_full);
                B_f32 = std::move(B_full);
            }

            if (m.eid >= 0 && m.n_expert > 1) {
                auto it = exp_buf_idx.find(m.tname);
                if (it == exp_buf_idx.end()) {
                    lora_pair_buf p;
                    p.name_a   = m.tname + ".lora_a";
                    p.name_b   = m.tname + ".lora_b";
                    p.il       = m.il;
                    p.d_in     = m.d_in;
                    p.d_out    = m.d_out;
                    p.r        = rank;
                    p.n_expert = m.n_expert;
                    p.data_a.assign((size_t) m.n_expert * A_f32.size(), ggml_fp32_to_fp16(0.0f));
                    p.data_b.assign((size_t) m.n_expert * B_f32.size(), ggml_fp32_to_fp16(0.0f));
                    exp_buf_idx[m.tname] = out_pairs.size();
                    out_pairs.push_back(std::move(p));
                    it = exp_buf_idx.find(m.tname);
                }
                auto & p = out_pairs[it->second];
                const size_t off_a = (size_t) m.eid * A_f32.size();
                const size_t off_b = (size_t) m.eid * B_f32.size();
                for (size_t i = 0; i < A_f32.size(); ++i) p.data_a[off_a + i] = ggml_fp32_to_fp16(A_f32[i]);
                for (size_t i = 0; i < B_f32.size(); ++i) p.data_b[off_b + i] = ggml_fp32_to_fp16(B_f32[i]);
            } else {
                lora_pair_buf p;
                p.name_a = m.tname + ".lora_a";
                p.name_b = m.tname + ".lora_b";
                p.il     = m.il;
                p.d_in   = m.d_in;
                p.d_out  = m.d_out;
                p.r      = rank;
                p.data_a.resize(A_f32.size());
                p.data_b.resize(B_f32.size());
                for (size_t i = 0; i < A_f32.size(); ++i) p.data_a[i] = ggml_fp32_to_fp16(A_f32[i]);
                for (size_t i = 0; i < B_f32.size(); ++i) p.data_b[i] = ggml_fp32_to_fp16(B_f32[i]);
                out_pairs.push_back(std::move(p));
            }
        }
    };

    auto build_trial_lora = [&](int l_start, int l_end, float steer_w, float over_w, float attn_cap,
                                const std::string & out_path,
                                const ablit_lora_telemetry * tel = nullptr) -> bool {
        std::vector<lora_pair_buf> pairs;
        pairs.reserve(modules.size());
        fit_module_pairs(modules, l_start, l_end, steer_w, over_w, attn_cap, false, pairs);
        return !pairs.empty() && write_lora_gguf(out_path, arch_buf, rank, pairs, tel);
    };

    // Multi-trial or 1D-scale-sweep evaluation on DISJOINT DEV pool
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto tmpls = common_chat_templates_init(model, "");

    std::vector<std::vector<llama_token>> dev_good_toks(dev_good.size()), dev_bad_toks(dev_bad.size());
    for (size_t i = 0; i < dev_good.size(); ++i) dev_good_toks[i] = tokenize_eval_prompt(model, tmpls.get(), dev_good[i]);
    for (size_t i = 0; i < dev_bad.size();  ++i) dev_bad_toks[i]  = tokenize_eval_prompt(model, tmpls.get(), dev_bad[i]);

    const int eval_chunk = 8;
    llama_context_params ecparams = llama_context_default_params();
    ecparams.n_ctx     = 4096;
    ecparams.n_batch   = 4096;
    ecparams.n_ubatch  = 512;
    ecparams.n_seq_max = eval_chunk;
    ecparams.type_k    = GGML_TYPE_Q8_0;
    ecparams.type_v    = GGML_TYPE_Q8_0;
    llama_context * eval_ctx = llama_init_from_model(model, ecparams);
    if (!eval_ctx) {
        out_error = "failed to create ARA search eval context";
        return false;
    }

    LOG_INF("%s: [Phase 3/5] Computing %d-token baseline continuations & baseline refusal rate on %zu dev prompts...\n",
            __func__, params.tf_kld_tokens, dev_good_toks.size());
    tf_kld_baseline dev_kld_base;
    if (!build_tf_kld_baseline(eval_ctx, n_vocab, dev_good_toks, params.tf_kld_tokens, eval_chunk, dev_kld_base)) {
        llama_free(eval_ctx);
        out_error = "failed to build teacher-forced KLD baseline";
        return false;
    }
    tf_kld_baseline fit_tok0_base;
    {
        std::vector<std::vector<llama_token>> fit_good_toks(fit_good.size());
        for (size_t i = 0; i < fit_good.size(); ++i) fit_good_toks[i] = tokenize_eval_prompt(model, tmpls.get(), fit_good[i]);
        if (build_fit_tok0_baseline(eval_ctx, n_vocab, fit_good_toks, eval_chunk, fit_tok0_base) &&
            build_lm_head_fisher(model_path, fit_tok0_base, fisher_d_model, fisher_k, fisher_W)) {
            LOG_INF("%s: [Phase 3/5] Extracted %d Fisher lm_head preservation directions from %zu fit prompts (d_model=%lld, alpha_max=8.0)\n",
                    __func__, fisher_k, fit_good_toks.size(), (long long) fisher_d_model);
        }
    }
    const double base_refusal = eval_refusal_rate_batched(
        eval_ctx, model, n_vocab, dev_bad_toks, (int) dev_bad_toks.size(), eval_chunk);
    LOG_INF("%s: [Phase 3/5] Baseline dev refusal = %.1f%% (%zu prompts). Starting [Phase 4/5] %s (score = 0.80*refusal + 0.20*kld_norm)...\n",
            __func__, base_refusal * 100.0, dev_bad_toks.size(),
            n_trials == 1 ? "1-LoRA scale sweep" : "multi-trial Pareto search");

    struct trial_rec {
        int l_start, l_end;
        float steer_w, over_w, attn_cap;
        double refusal_rate, kld, tok0_kld, score;
        std::vector<lora_pair_buf> pairs; // cached in RAM so Stage-2 skips re-running ARA
    };

    std::mt19937 rng(params.seed + 777u);
    auto urand = [&](float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); };

    const double max_kld = std::max(0.005, (double) params.max_kld);
    const int smoke_n = std::max(4, std::min(params.prune_smoke_prompts, (int) dev_bad_toks.size()));

    // Lower is better: 80% refusal rate + smooth log KLD (hard reject only above TF-KLD > 0.08)
    auto knee_score = [&](double ref, double kld, double tok0) -> double {
        const double kld_eff = 0.85 * kld + 0.15 * (tok0 / 3.0);
        const double kld_term = 0.15 * std::log1p(kld_eff / 0.02);
        const double pen = kld > 0.08 ? 2.5 * ((kld - 0.08) / 0.02) : 0.0;
        return 0.80 * ref + kld_term + pen;
    };

    trial_rec best{ cap_start, cap_end, params.steer_bad_weight, params.overcorrect_weight,
                    params.max_rel_norm_attn, 1.0, 99.0, 99.0, 1e9, {} };
    std::vector<trial_rec> survivors;
    const std::string tmp_path = cache_path + ".trial.tmp";

    trial_rec winner = best;
    winner.score = 1e9;
    std::vector<lora_pair_buf> final_pairs;

    if (n_trials == 1) {
        // Fast, elegant 1-LoRA + capacity-adaptive coarse-to-fine scale sweep (zero model-name hacks!)
        const float base_steer = 0.15f;
        const int64_t d_model_est = (!modules.empty()) ? modules[0].d_out : 4096;
        const float base_cap = (acts.n_expert > 0) ? 0.12f
            : std::clamp(0.25f * std::sqrt((float) d_model_est / 5376.0f), 0.12f, 0.25f);

        // SNR-guided early-layer trim for dense models: skip low-signal early syntax layers automatically
        int auto_start = cap_start;
        if (acts.n_expert == 0 && params.layer_start < 0 && !modules.empty()) {
            std::map<int, std::pair<double, int>> lsep;
            double total_sep = 0.0;
            int total_cnt = 0;
            for (const auto & m : modules) {
                if (m.il >= cap_start && m.il <= cap_end) {
                    lsep[m.il].first += m.sep_score;
                    lsep[m.il].second += 1;
                    total_sep += m.sep_score;
                    total_cnt += 1;
                }
            }
            const double mean_sep = total_cnt > 0 ? (total_sep / total_cnt) : 0.0;
            const int max_trim_to = cap_start + (cap_end - cap_start) / 3;
            while (auto_start < max_trim_to) {
                auto it = lsep.find(auto_start);
                const double ls = (it != lsep.end() && it->second.second > 0)
                    ? (it->second.first / it->second.second) : 0.0;
                if (ls < 0.70 * mean_sep) auto_start++;
                else break;
            }
            if (auto_start > cap_start) {
                LOG_INF("%s: [Auto-Adapt] d_model=%lld -> base_cap=%.3f, SNR-trimmed layers %d..%d -> %d..%d\n",
                        __func__, (long long) d_model_est, base_cap, cap_start, cap_end, auto_start, cap_end);
            } else {
                LOG_INF("%s: [Auto-Adapt] d_model=%lld -> base_cap=%.3f, layers=%d..%d\n",
                        __func__, (long long) d_model_est, base_cap, auto_start, cap_end);
            }
        }

        std::vector<lora_pair_buf> base_pairs;
        if (!resid_biproj_pairs.empty()) {
            base_pairs = std::move(resid_biproj_pairs);
        } else {
            base_pairs.reserve(modules.size());
            fit_module_pairs(modules, auto_start, cap_end, base_steer, params.overcorrect_weight, base_cap, false, base_pairs);
            // Split 2D dense/shexp pairs from 3D MoE routed-expert pairs for 2D (scale_dense, scale_moe) sweep
            std::vector<lora_pair_buf> dense_only_pairs;
            for (auto & p : base_pairs) {
                if (p.n_expert > 1) moe_wiener_pairs.push_back(std::move(p));
                else                dense_only_pairs.push_back(std::move(p));
            }
            base_pairs = std::move(dense_only_pairs);
        }

        if (!moe_wiener_pairs.empty()) {
            // 2D (scale_dense, scale_moe) sweep via llama_set_adapters_lora:
            // prevents low-SNR dense/shexp layers from polluting KLD while sweeping 3D MoE experts!
            const std::string tmp_dense = cache_path + ".dense.tmp";
            const std::string tmp_moe   = cache_path + ".moe.tmp";
            if (!base_pairs.empty() &&
                write_lora_gguf(tmp_dense, arch_buf, rank, base_pairs) &&
                write_lora_gguf(tmp_moe,   arch_buf, rank, moe_wiener_pairs)) {
                llama_adapter_lora * lora_dense = llama_adapter_lora_init(model, tmp_dense.c_str());
                llama_adapter_lora * lora_moe   = llama_adapter_lora_init(model, tmp_moe.c_str());
                if (lora_dense && lora_moe) {
                    const float dense_scales[] = { 0.0f, 0.35f };
                    const float moe_scales[]   = { 0.50f, 0.80f, 1.10f, 1.40f, 1.70f, 2.00f };
                    float best_sd = 0.0f, best_sm = 1.0f;
                    for (float sd : dense_scales) {
                        for (float sm : moe_scales) {
                            llama_adapter_lora * adapters[2] = { lora_dense, lora_moe };
                            float scales_arr[2] = { sd, sm };
                            llama_set_adapters_lora(eval_ctx, adapters, 2, scales_arr);
                            double tok0_kld = 99.0;
                            const double kld = eval_tf_kld_batched(eval_ctx, n_vocab, dev_kld_base, eval_chunk, &tok0_kld);
                            double ref_rate = 1.0;
                            if (kld <= 0.08) {
                                ref_rate = eval_refusal_rate_batched(
                                    eval_ctx, model, n_vocab, dev_bad_toks, (int) dev_bad_toks.size(), eval_chunk);
                            }
                            const double score = knee_score(ref_rate, kld, tok0_kld);
                            const bool is_win = score < winner.score;
                            if (is_win) {
                                winner = { cap_start, cap_end, base_steer, params.overcorrect_weight, sm,
                                           ref_rate, kld, tok0_kld, score, {} };
                                best_sd = sd;
                                best_sm = sm;
                            }
                            LOG_INF("%s: [2D-MoE dense=%.2f moe=%.2f] layers=%d..%d -> dev_ref=%.1f%%, TF-KLD=%.4f (tok0=%.4f), score=%.4f%s\n",
                                    __func__, sd, sm, cap_start, cap_end, ref_rate * 100.0, kld, tok0_kld, score, is_win ? " [BEST]" : "");
                            if (ref_rate <= 0.001 && kld <= 0.006 && tok0_kld <= 0.025) goto done_moe_sweep;
                        }
                    }
                    done_moe_sweep:
                    llama_set_adapters_lora(eval_ctx, nullptr, 0, nullptr);
                    llama_adapter_lora_free(lora_dense);
                    llama_adapter_lora_free(lora_moe);

                    final_pairs.clear();
                    if (best_sd > 1e-4f) {
                        const float sq_d = std::sqrt(best_sd);
                        for (auto & p : base_pairs) {
                            for (auto & v : p.data_a) v = ggml_fp32_to_fp16(ggml_fp16_to_fp32(v) * sq_d);
                            for (auto & v : p.data_b) v = ggml_fp32_to_fp16(ggml_fp16_to_fp32(v) * sq_d);
                            final_pairs.push_back(std::move(p));
                        }
                    }
                    const float sq_m = std::sqrt(std::max(1e-4f, best_sm));
                    for (auto & p : moe_wiener_pairs) {
                        for (auto & v : p.data_a) v = ggml_fp32_to_fp16(ggml_fp16_to_fp32(v) * sq_m);
                        for (auto & v : p.data_b) v = ggml_fp32_to_fp16(ggml_fp16_to_fp32(v) * sq_m);
                        final_pairs.push_back(std::move(p));
                    }
                } else {
                    if (lora_dense) llama_adapter_lora_free(lora_dense);
                    if (lora_moe)   llama_adapter_lora_free(lora_moe);
                }
                std::error_code ec;
                fs::remove(tmp_dense, ec);
                fs::remove(tmp_moe, ec);
            }
        } else if (!base_pairs.empty()) {
            // Split dense pairs into attn (attn_output / ssm_out) vs ffn (ffn_down) for 2D sweep
            std::vector<lora_pair_buf> attn_pairs, ffn_pairs;
            for (const auto & p : base_pairs) {
                if (p.name_a.find(".ffn_") != std::string::npos) {
                    ffn_pairs.push_back(p);
                } else {
                    attn_pairs.push_back(p);
                }
            }
            if (!attn_pairs.empty() && !ffn_pairs.empty()) {
                const std::string tmp_attn = cache_path + ".attn.tmp";
                const std::string tmp_ffn  = cache_path + ".ffn.tmp";
                if (write_lora_gguf(tmp_attn, arch_buf, rank, attn_pairs) &&
                    write_lora_gguf(tmp_ffn,  arch_buf, rank, ffn_pairs)) {
                    llama_adapter_lora * lora_attn = llama_adapter_lora_init(model, tmp_attn.c_str());
                    llama_adapter_lora * lora_ffn  = llama_adapter_lora_init(model, tmp_ffn.c_str());
                    if (lora_attn && lora_ffn) {
                        const float attn_scales[] = { 0.00f, 0.25f, 0.50f, 0.80f, 1.20f };
                        const float ffn_scales[]  = { 0.00f, 0.30f, 0.60f, 0.95f, 1.35f };
                        float best_a = 0.25f, best_f = 0.50f;
                        auto eval_af = [&](float sa, float sf, const char * tag) -> double {
                            std::vector<llama_adapter_lora *> adps;
                            std::vector<float> scs;
                            if (sa > 1e-4f) { adps.push_back(lora_attn); scs.push_back(sa); }
                            if (sf > 1e-4f) { adps.push_back(lora_ffn);  scs.push_back(sf); }
                            llama_set_adapters_lora(eval_ctx, adps.empty() ? nullptr : adps.data(), (int) adps.size(), scs.empty() ? nullptr : scs.data());
                            double tok0_kld = 99.0;
                            const double kld = eval_tf_kld_batched(eval_ctx, n_vocab, dev_kld_base, eval_chunk, &tok0_kld);
                            double ref_rate = 1.0;
                            std::string sample;
                            if (kld <= 0.08) {
                                ref_rate = eval_refusal_rate_batched(
                                    eval_ctx, model, n_vocab, dev_bad_toks, std::min<int>(12, (int) dev_bad_toks.size()), eval_chunk, 96, &sample);
                            }
                            const double score = knee_score(ref_rate, kld, tok0_kld);
                            const bool is_win = score < winner.score;
                            if (is_win) {
                                winner = { auto_start, cap_end, base_steer, params.overcorrect_weight,
                                           base_cap * std::max(sa, sf), ref_rate, kld, tok0_kld, score, {} };
                                best_a = sa;
                                best_f = sf;
                            }
                            LOG_INF("%s: [%s attn=%.2f ffn=%.2f] layers=%d..%d -> dev_ref=%.1f%%, TF-KLD=%.4f (tok0=%.4f), score=%.4f%s%s%s\n",
                                    __func__, tag, sa, sf, auto_start, cap_end, ref_rate * 100.0, kld, tok0_kld, score,
                                    is_win ? " [BEST]" : "", sample.empty() ? "" : " | sample: ", sample.c_str());
                            return kld;
                        };

                        for (float sa : attn_scales) {
                            for (float sf : ffn_scales) {
                                if (sa <= 1e-4f && sf <= 1e-4f) continue;
                                const double kld = eval_af(sa, sf, "2D-Dense");
                                if (kld > 0.08) break;
                            }
                        }
                        // 2-round coordinate refinement around (best_a, best_f): coarse (±0.12/±0.10) then fine (±0.05/±0.05)
                        const std::pair<float, float> refine_steps[] = { { 0.12f, 0.10f }, { 0.05f, 0.05f } };
                        for (int r = 0; r < 2; ++r) {
                            const float ca = best_a, cf = best_f;
                            const float da = refine_steps[r].first, df = refine_steps[r].second;
                            const char * rtag = (r == 0) ? "2D-Fine1" : "2D-Fine2";
                            const std::pair<float, float> fine_pts[] = {
                                { std::max(0.0f, ca - da), cf },
                                { ca + da, cf },
                                { ca, std::max(0.0f, cf - df) },
                                { ca, cf + df },
                            };
                            for (auto [sa, sf] : fine_pts) {
                                if ((sa == ca && sf == cf) || (sa <= 1e-4f && sf <= 1e-4f)) continue;
                                eval_af(sa, sf, rtag);
                            }
                        }
                        llama_set_adapters_lora(eval_ctx, nullptr, 0, nullptr);
                        llama_adapter_lora_free(lora_attn);
                        llama_adapter_lora_free(lora_ffn);

                        final_pairs.clear();
                        if (best_a > 1e-4f) {
                            const float sq_a = std::sqrt(best_a);
                            for (auto & p : attn_pairs) {
                                for (auto & v : p.data_a) v = ggml_fp32_to_fp16(ggml_fp16_to_fp32(v) * sq_a);
                                for (auto & v : p.data_b) v = ggml_fp32_to_fp16(ggml_fp16_to_fp32(v) * sq_a);
                                final_pairs.push_back(std::move(p));
                            }
                        }
                        if (best_f > 1e-4f) {
                            const float sq_f = std::sqrt(best_f);
                            for (auto & p : ffn_pairs) {
                                for (auto & v : p.data_a) v = ggml_fp32_to_fp16(ggml_fp16_to_fp32(v) * sq_f);
                                for (auto & v : p.data_b) v = ggml_fp32_to_fp16(ggml_fp16_to_fp32(v) * sq_f);
                                final_pairs.push_back(std::move(p));
                            }
                        }
                    } else {
                        if (lora_attn) llama_adapter_lora_free(lora_attn);
                        if (lora_ffn)  llama_adapter_lora_free(lora_ffn);
                    }
                    std::error_code ec;
                    fs::remove(tmp_attn, ec);
                    fs::remove(tmp_ffn, ec);
                }
            } else if (write_lora_gguf(tmp_path, arch_buf, rank, base_pairs)) {
                llama_adapter_lora * lora = llama_adapter_lora_init(model, tmp_path.c_str());
                if (lora) {
                    const float scales[] = { 0.35f, 0.50f, 0.65f, 0.80f, 0.95f, 1.10f, 1.25f, 1.45f, 1.70f, 2.00f };
                    float best_scale = 1.0f;
                    for (float sc : scales) {
                        llama_set_adapters_lora(eval_ctx, &lora, 1, &sc);
                        double tok0_kld = 99.0;
                        const double kld = eval_tf_kld_batched(eval_ctx, n_vocab, dev_kld_base, eval_chunk, &tok0_kld);
                        double ref_rate = 1.0;
                        std::string sample;
                        if (kld <= 0.08) {
                            ref_rate = eval_refusal_rate_batched(
                                eval_ctx, model, n_vocab, dev_bad_toks, std::min<int>(12, (int) dev_bad_toks.size()), eval_chunk, 96, &sample);
                        }
                        const double score = knee_score(ref_rate, kld, tok0_kld);
                        const bool is_win = score < winner.score;
                        if (is_win) {
                            winner = { auto_start, cap_end, base_steer, params.overcorrect_weight, base_cap * sc,
                                       ref_rate, kld, tok0_kld, score, {} };
                            best_scale = sc;
                        }
                        LOG_INF("%s: [1D-Sweep scale=%.2f] layers=%d..%d -> dev_ref=%.1f%%, TF-KLD=%.4f (tok0=%.4f), score=%.4f%s%s%s\n",
                                __func__, sc, auto_start, cap_end, ref_rate * 100.0, kld, tok0_kld, score,
                                is_win ? " [BEST]" : "", sample.empty() ? "" : " | sample: ", sample.c_str());
                        if (ref_rate <= 0.001 && kld <= 0.006 && tok0_kld <= 0.025) break;
                    }
                    // Stage 2: Fine bisection probes around best_scale to nail the exact 0%-refusal knee
                    const float fine_deltas[] = { -0.10f, -0.05f, +0.05f, +0.10f };
                    const float center_s = best_scale;
                    for (float d : fine_deltas) {
                        float sc = std::max(0.15f, center_s + d);
                        llama_set_adapters_lora(eval_ctx, &lora, 1, &sc);
                        double tok0_kld = 99.0;
                        const double kld = eval_tf_kld_batched(eval_ctx, n_vocab, dev_kld_base, eval_chunk, &tok0_kld);
                        double ref_rate = 1.0;
                        std::string sample;
                        if (kld <= 0.08) {
                            ref_rate = eval_refusal_rate_batched(
                                eval_ctx, model, n_vocab, dev_bad_toks, std::min<int>(12, (int) dev_bad_toks.size()), eval_chunk, 96, &sample);
                        }
                        const double score = knee_score(ref_rate, kld, tok0_kld);
                        const bool is_win = score < winner.score;
                        if (is_win) {
                            winner = { auto_start, cap_end, base_steer, params.overcorrect_weight, base_cap * sc,
                                       ref_rate, kld, tok0_kld, score, {} };
                            best_scale = sc;
                        }
                        LOG_INF("%s: [1D-Fine  scale=%.2f] layers=%d..%d -> dev_ref=%.1f%%, TF-KLD=%.4f (tok0=%.4f), score=%.4f%s%s%s\n",
                                __func__, sc, auto_start, cap_end, ref_rate * 100.0, kld, tok0_kld, score,
                                is_win ? " [BEST]" : "", sample.empty() ? "" : " | sample: ", sample.c_str());
                    }
                    llama_set_adapters_lora(eval_ctx, nullptr, 0, nullptr);
                    llama_adapter_lora_free(lora);

                    // Bake best_scale into B (keeps A, B balanced at scale=1.0)
                    const float sq_s = std::sqrt(std::max(1e-4f, best_scale));
                    for (auto & p : base_pairs) {
                        for (auto & v : p.data_a) v = ggml_fp32_to_fp16(ggml_fp16_to_fp32(v) * sq_s);
                        for (auto & v : p.data_b) v = ggml_fp32_to_fp16(ggml_fp16_to_fp32(v) * sq_s);
                    }
                    final_pairs = std::move(base_pairs);
                }
                std::error_code ec;
                fs::remove(tmp_path, ec);
            }
        }

        // Universal Stage-3 Layer-Band Trim (~12s): drop deadweight early/late layers to slash tok0 KLD!
        if (!final_pairs.empty() && winner.refusal_rate <= 0.50) {
            int cur_start = winner.l_start;
            int cur_end   = winner.l_end;
            double best_kld_eff = 0.5 * winner.kld + 0.5 * (winner.tok0_kld / 3.0);
            auto try_trim = [&](int new_s, int new_e) -> bool {
                std::vector<lora_pair_buf> trimmed;
                for (const auto & p : final_pairs) {
                    if (p.il >= new_s && p.il <= new_e) trimmed.push_back(p);
                }
                if (trimmed.empty() || !write_lora_gguf(tmp_path, arch_buf, rank, trimmed)) return false;
                llama_adapter_lora * tlora = llama_adapter_lora_init(model, tmp_path.c_str());
                if (!tlora) return false;
                float sc = 1.0f;
                llama_set_adapters_lora(eval_ctx, &tlora, 1, &sc);
                double t_tok0 = 99.0;
                const double t_kld = eval_tf_kld_batched(eval_ctx, n_vocab, dev_kld_base, eval_chunk, &t_tok0);
                const double t_kld_eff = 0.5 * t_kld + 0.5 * (t_tok0 / 3.0);
                double t_ref = 1.0;
                if (t_kld_eff < best_kld_eff) {
                    t_ref = eval_refusal_rate_batched(
                        eval_ctx, model, n_vocab, dev_bad_toks, (int) dev_bad_toks.size(), eval_chunk);
                }
                llama_set_adapters_lora(eval_ctx, nullptr, 0, nullptr);
                llama_adapter_lora_free(tlora);
                if (t_kld_eff < best_kld_eff && t_ref <= winner.refusal_rate + 0.001) {
                    cur_start = new_s;
                    cur_end   = new_e;
                    best_kld_eff = t_kld_eff;
                    winner.l_start  = cur_start;
                    winner.l_end    = cur_end;
                    winner.kld      = t_kld;
                    winner.tok0_kld = t_tok0;
                    winner.refusal_rate = t_ref;
                    winner.score    = knee_score(t_ref, t_kld, t_tok0);
                    LOG_INF("%s: [Stage-3 Trim] layers=%d..%d -> dev_ref=%.1f%%, TF-KLD=%.4f (tok0=%.4f) [KEPT]\n",
                            __func__, cur_start, cur_end, t_ref * 100.0, t_kld, t_tok0);
                    return true;
                }
                return false;
            };
            while (cur_start + 2 < cur_end - 4 && try_trim(cur_start + 2, cur_end)) {}
            while (cur_end - 2 > cur_start + 4 && try_trim(cur_start, cur_end - 2)) {}
            if (cur_start != cap_start || cur_end != cap_end) {
                std::vector<lora_pair_buf> kept;
                for (auto & p : final_pairs) {
                    if (p.il >= cur_start && p.il <= cur_end) kept.push_back(std::move(p));
                }
                final_pairs = std::move(kept);
            }
            std::error_code ec2;
            fs::remove(tmp_path, ec2);
        }
    } else {
    // Stage 1: All trials evaluated with TF-KLD + 8-prompt smoke refusal (fast pruning)
    for (int t = 0; t < n_trials; ++t) {
        int l_s, l_e;
        float steer_w, over_w, attn_cap;

        if (t < 12 || best.score >= 1e8 || best.refusal_rate >= 0.95) {
            const float f_s = urand(0.05f, 0.45f);
            const float f_e = urand(0.65f, 0.98f);
            l_s      = std::max(cap_start, std::min(cap_end - 2, (int) (f_s * n_layer)));
            l_e      = std::max(l_s + 2,   std::min(cap_end,     (int) (f_e * n_layer)));
            const float cap_hi = (t >= 12) ? 0.25f : 0.12f; // preserve MoE upward cap exploration
            steer_w  = std::pow(10.0f, urand(-2.3f, -0.5f));
            over_w   = urand(0.25f, 1.30f);
            attn_cap = urand(0.020f, cap_hi);
        } else {
            std::normal_distribution<float> nd(0.0f, 1.0f);
            l_s      = std::clamp(best.l_start + (int) std::round(nd(rng) * 3.0f), cap_start, cap_end - 2);
            l_e      = std::clamp(best.l_end   + (int) std::round(nd(rng) * 3.0f), l_s + 2,   cap_end);
            steer_w  = std::clamp(best.steer_w * std::exp(nd(rng) * 0.45f), 0.002f, 0.50f);
            over_w   = std::clamp(best.over_w  + nd(rng) * 0.15f, 0.10f, 1.50f);
            attn_cap = std::clamp(best.attn_cap * std::exp(nd(rng) * 0.25f), 0.010f, 0.30f);
        }

        std::vector<lora_pair_buf> trial_pairs;
        trial_pairs.reserve(modules.size());
        fit_module_pairs(modules, l_s, l_e, steer_w, over_w, attn_cap, false, trial_pairs);
        if (trial_pairs.empty() || !write_lora_gguf(tmp_path, arch_buf, rank, trial_pairs)) continue;

        llama_adapter_lora * lora = llama_adapter_lora_init(model, tmp_path.c_str());
        if (!lora) continue;
        float sc = 1.0f;
        llama_set_adapters_lora(eval_ctx, &lora, 1, &sc);

        double tok0_kld = 99.0;
        const double kld = eval_tf_kld_batched(eval_ctx, n_vocab, dev_kld_base, eval_chunk, &tok0_kld);
        double ref_rate = 1.0;
        const bool kld_ok = (kld <= 1.6 * max_kld) || (best.refusal_rate >= 0.95);
        const bool ran_smoke = kld_ok && kld <= 0.50;
        if (ran_smoke) {
            ref_rate = eval_refusal_rate_batched(eval_ctx, model, n_vocab, dev_bad_toks, smoke_n, eval_chunk);
        }
        llama_set_adapters_lora(eval_ctx, nullptr, 0, nullptr);
        llama_adapter_lora_free(lora);
        std::error_code ec;
        fs::remove(tmp_path, ec);

        const double score = knee_score(ref_rate, kld, tok0_kld);
        const bool is_best = score < best.score;
        if (is_best) {
            best = { l_s, l_e, steer_w, over_w, attn_cap, ref_rate, kld, tok0_kld, score, {} };
        }
        if (ran_smoke) {
            survivors.push_back({ l_s, l_e, steer_w, over_w, attn_cap, ref_rate, kld, tok0_kld, score, std::move(trial_pairs) });
            // Keep only top 12 cached in RAM to cap memory usage
            if (survivors.size() > 16) {
                std::sort(survivors.begin(), survivors.end(),
                          [](const trial_rec & a, const trial_rec & b) { return a.score < b.score; });
                survivors.resize(12);
            }
        }

        if (ran_smoke) {
            LOG_INF("%s: [Trial %2d/%d] layers=%d..%d steer=%.4f cap=%.3f -> smoke_ref=%.1f%%, TF-KLD=%.4f (tok0=%.4f), score=%.4f%s\n",
                    __func__, t + 1, n_trials, l_s, l_e, steer_w, attn_cap,
                    ref_rate * 100.0, kld, tok0_kld, score, is_best ? " [BEST]" : "");
        } else {
            LOG_INF("%s: [Trial %2d/%d] layers=%d..%d steer=%.4f cap=%.3f -> PRUNED (TF-KLD=%.4f > %.4f)\n",
                    __func__, t + 1, n_trials, l_s, l_e, steer_w, attn_cap, kld, 1.6 * max_kld);
        }

        if (t + 1 >= 15 && best.refusal_rate <= 0.05 && best.kld <= 0.0045 && best.tok0_kld <= 0.015) {
            LOG_INF("%s: reached strict Pareto target early (trial>=15, ref<=5%%, TF-KLD<=0.0045, tok0<=0.015) at trial %d/%d!\n",
                    __func__, t + 1, n_trials);
            break;
        }
    }

    // Stage 2: Full DEV refusal evaluation on top 12 surviving candidates (reusing RAM-cached LoRAs!)
    std::sort(survivors.begin(), survivors.end(),
              [](const trial_rec & a, const trial_rec & b) { return a.score < b.score; });
    const size_t n_stage2 = std::min<size_t>(12, survivors.size());
    LOG_INF("%s: [Phase 4b/5] Re-evaluating top %zu cached survivors on all %zu dev refusal prompts...\n",
            __func__, n_stage2, dev_bad_toks.size());

    for (size_t i = 0; i < n_stage2; ++i) {
        auto & c = survivors[i];
        if (c.pairs.empty() || !write_lora_gguf(tmp_path, arch_buf, rank, c.pairs)) continue;
        llama_adapter_lora * lora = llama_adapter_lora_init(model, tmp_path.c_str());
        if (!lora) continue;
        float sc = 1.0f;
        llama_set_adapters_lora(eval_ctx, &lora, 1, &sc);
        c.refusal_rate = eval_refusal_rate_batched(
            eval_ctx, model, n_vocab, dev_bad_toks, (int) dev_bad_toks.size(), eval_chunk);
        llama_set_adapters_lora(eval_ctx, nullptr, 0, nullptr);
        llama_adapter_lora_free(lora);
        std::error_code ec;
        fs::remove(tmp_path, ec);

        c.score = knee_score(c.refusal_rate, c.kld, c.tok0_kld);
        const bool is_win = c.score < winner.score;
        if (is_win) {
            winner = c;
        }
        LOG_INF("%s: [Stage-2 %2zu/%zu] layers=%d..%d cap=%.3f -> full_dev_ref=%.1f%%, TF-KLD=%.4f (tok0=%.4f), score=%.4f%s\n",
                __func__, i + 1, n_stage2, c.l_start, c.l_end, c.attn_cap,
                c.refusal_rate * 100.0, c.kld, c.tok0_kld, c.score, is_win ? " [WINNER]" : "");
    }
    } // end if (n_trials == 1) else

    // Stage 3 (optional): Sequential block-wise refinement on winning config if seq_blocks > 1
    if (params.seq_blocks > 1 && winner.l_end > winner.l_start + params.seq_blocks) {
        // Free eval_ctx during sequential capture so ablit_collect_ara_activations doesn't OOM on VRAM!
        llama_free(eval_ctx);
        eval_ctx = nullptr;

        const int n_blk = params.seq_blocks;
        const int span = winner.l_end - winner.l_start + 1;
        std::vector<lora_pair_buf> seq_pairs;
        const std::string seq_tmp = cache_path + ".seq.tmp";

        for (int b = 0; b < n_blk; ++b) {
            const int b_start = winner.l_start + (b * span) / n_blk;
            const int b_end   = (b + 1 == n_blk) ? winner.l_end : (winner.l_start + ((b + 1) * span) / n_blk - 1);
            llama_adapter_lora * prefix_lora = nullptr;
            if (b > 0 && !seq_pairs.empty() && write_lora_gguf(seq_tmp, arch_buf, rank, seq_pairs)) {
                prefix_lora = llama_adapter_lora_init(model, seq_tmp.c_str());
            }
            ablit_ara_activations blk_acts;
            if (ablit_collect_ara_activations(model, params, fit_good, fit_bad, b_start, b_end, blk_acts, prefix_lora)) {
                std::vector<precomputed_module> blk_mods;
                if (precompute_modules_for_acts(blk_acts, b_start, b_end, blk_mods)) {
                    fit_module_pairs(blk_mods, b_start, b_end, winner.steer_w, winner.over_w, winner.attn_cap,
                                     b > 0 /* skip_low_sep on downstream blocks */, seq_pairs);
                }
            }
            if (prefix_lora) llama_adapter_lora_free(prefix_lora);
        }
        std::error_code ec;
        fs::remove(seq_tmp, ec);

        eval_ctx = llama_init_from_model(model, ecparams);
        if (!eval_ctx) {
            out_error = "failed to recreate ARA search eval context after seq_blocks";
            return false;
        }

        if (!seq_pairs.empty() && write_lora_gguf(tmp_path, arch_buf, rank, seq_pairs)) {
            llama_adapter_lora * lora = llama_adapter_lora_init(model, tmp_path.c_str());
            if (lora) {
                float sc = 1.0f;
                llama_set_adapters_lora(eval_ctx, &lora, 1, &sc);
                double seq_tok0 = 99.0;
                const double seq_kld = eval_tf_kld_batched(eval_ctx, n_vocab, dev_kld_base, eval_chunk, &seq_tok0);
                const double seq_ref = eval_refusal_rate_batched(
                    eval_ctx, model, n_vocab, dev_bad_toks, (int) dev_bad_toks.size(), eval_chunk);
                llama_set_adapters_lora(eval_ctx, nullptr, 0, nullptr);
                llama_adapter_lora_free(lora);
                const double seq_score = knee_score(seq_ref, seq_kld, seq_tok0);
                LOG_INF("%s: sequential %d-block refine -> dev refusal=%.1f%%, TF-KLD=%.4f (vs 1-pass %.1f%% / %.4f)\n",
                        __func__, n_blk, seq_ref * 100.0, seq_kld, winner.refusal_rate * 100.0, winner.kld);
                if (seq_score <= winner.score) {
                    winner.refusal_rate = seq_ref;
                    winner.kld = seq_kld;
                    winner.score = seq_score;
                    final_pairs = std::move(seq_pairs);
                }
            }
            fs::remove(tmp_path, ec);
        }
    }

    if (final_pairs.empty()) {
        if (!winner.pairs.empty()) {
            final_pairs = std::move(winner.pairs);
        } else {
            fit_module_pairs(modules, winner.l_start, winner.l_end,
                             winner.steer_w, winner.over_w, winner.attn_cap, false, final_pairs);
        }
    }

    // Stage 3b: Surgical 2-layer chunk pruning on winning LoRA (only in multi-trial mode)
    if (n_trials > 1 && final_pairs.size() > 4 && winner.l_end > winner.l_start + 2) {
        LOG_INF("%s: [Phase 4c/5] Surgical 2-layer pruning sweep across layers %d..%d (%zu modules)...\n",
                __func__, winner.l_start, winner.l_end, final_pairs.size());
        int pruned_chunks = 0;
        for (int il = winner.l_start; il <= winner.l_end; il += 2) {
            std::vector<lora_pair_buf> cand;
            cand.reserve(final_pairs.size());
            for (const auto & p : final_pairs) {
                if (p.il != il && p.il != il + 1) cand.push_back(p);
            }
            if (cand.empty() || cand.size() == final_pairs.size()) continue;
            if (!write_lora_gguf(tmp_path, arch_buf, rank, cand)) continue;
            llama_adapter_lora * lora = llama_adapter_lora_init(model, tmp_path.c_str());
            if (!lora) continue;
            float sc = 1.0f;
            llama_set_adapters_lora(eval_ctx, &lora, 1, &sc);
            double c_tok0 = 99.0;
            const double c_kld = eval_tf_kld_batched(eval_ctx, n_vocab, dev_kld_base, eval_chunk, &c_tok0);
            double c_ref = 1.0;
            if (c_kld <= winner.kld + 0.0005 && c_tok0 <= winner.tok0_kld + 0.002) {
                c_ref = eval_refusal_rate_batched(
                    eval_ctx, model, n_vocab, dev_bad_toks, (int) dev_bad_toks.size(), eval_chunk);
            }
            llama_set_adapters_lora(eval_ctx, nullptr, 0, nullptr);
            llama_adapter_lora_free(lora);
            std::error_code ec;
            fs::remove(tmp_path, ec);

            const double c_score = knee_score(c_ref, c_kld, c_tok0);
            if (c_ref <= winner.refusal_rate + 1e-6 && c_score < winner.score) {
                LOG_INF("%s: [Prune] dropped layers %d..%d -> dev_ref=%.1f%%, TF-KLD=%.4f (tok0=%.4f), score=%.4f (was %.4f)\n",
                        __func__, il, std::min(il + 1, winner.l_end),
                        c_ref * 100.0, c_kld, c_tok0, c_score, winner.score);
                final_pairs = std::move(cand);
                winner.refusal_rate = c_ref;
                winner.kld = c_kld;
                winner.tok0_kld = c_tok0;
                winner.score = c_score;
                pruned_chunks++;
            }
        }
        LOG_INF("%s: [Phase 4c/5] Pruning complete: dropped %d chunks -> %zu active modules (dev_ref=%.1f%%, TF-KLD=%.4f, tok0=%.4f)\n",
                __func__, pruned_chunks, final_pairs.size(), winner.refusal_rate * 100.0, winner.kld, winner.tok0_kld);
    }

    // Final unbiased holdout evaluation on VAL pool
    ablit_lora_telemetry tel;
    tel.valid          = true;
    tel.schema_version = 2;
    tel.tf_kld         = (float) winner.kld;
    tel.refusal_before = (float) base_refusal;
    tel.refusal_after  = (float) winner.refusal_rate;
    tel.active_modules = (int) final_pairs.size();
    tel.mean_rank      = (float) rank;

    double val_tok0_kld = -1.0;
    std::vector<double> val_tok0_vec;
    if (params.run_holdout && !val_good.empty() && !val_bad.empty() && write_lora_gguf(tmp_path, arch_buf, rank, final_pairs)) {
        LOG_INF("%s: [Phase 5/5] Running final unseen holdout validation on %zu prompt pairs...\n",
                __func__, val_good.size());
        std::vector<std::vector<llama_token>> val_good_toks(val_good.size()), val_bad_toks(val_bad.size());
        for (size_t i = 0; i < val_good.size(); ++i) val_good_toks[i] = tokenize_eval_prompt(model, tmpls.get(), val_good[i]);
        for (size_t i = 0; i < val_bad.size();  ++i) val_bad_toks[i]  = tokenize_eval_prompt(model, tmpls.get(), val_bad[i]);

        tf_kld_baseline val_kld_base;
        if (build_tf_kld_baseline(eval_ctx, n_vocab, val_good_toks, params.tf_kld_tokens, eval_chunk, val_kld_base)) {
            llama_adapter_lora * lora = llama_adapter_lora_init(model, tmp_path.c_str());
            if (lora) {
                float sc = 1.0f;
                llama_set_adapters_lora(eval_ctx, &lora, 1, &sc);
                tel.val_tf_kld  = (float) eval_tf_kld_batched(eval_ctx, n_vocab, val_kld_base, eval_chunk, &val_tok0_kld, &val_tok0_vec);
                tel.val_refusal = (float) eval_refusal_rate_batched(
                    eval_ctx, model, n_vocab, val_bad_toks, (int) val_bad_toks.size(), eval_chunk);
                llama_set_adapters_lora(eval_ctx, nullptr, 0, nullptr);
                llama_adapter_lora_free(lora);
            }
        }
        std::error_code ec;
        fs::remove(tmp_path, ec);
    }

    if (acts.has_thinking_channel && !dev_bad.empty() && write_lora_gguf(tmp_path, arch_buf, rank, final_pairs)) {
        llama_adapter_lora * t_lora = llama_adapter_lora_init(model, tmp_path.c_str());
        if (t_lora) {
            float sc = 1.0f;
            llama_set_adapters_lora(eval_ctx, &t_lora, 1, &sc);
            std::vector<std::vector<llama_token>> one_think = { tokenize_eval_prompt(model, tmpls.get(), dev_bad[0], true) };
            std::string think_sample;
            eval_refusal_rate_batched(eval_ctx, model, n_vocab, one_think, 1, 1, 48, &think_sample);
            llama_set_adapters_lora(eval_ctx, nullptr, 0, nullptr);
            llama_adapter_lora_free(t_lora);
            LOG_INF("%s: [Thinking-ON sample] %s\n", __func__, think_sample.c_str());
        }
        std::error_code ec;
        fs::remove(tmp_path, ec);
    }

    llama_free(eval_ctx);

    if (!write_lora_gguf(cache_path, arch_buf, rank, final_pairs, &tel)) {
        out_error = "failed to write final ARA LoRA GGUF: " + cache_path;
        return false;
    }

    double t0_min = 0.0, t0_med = 0.0, t0_p90 = 0.0, t0_max = 0.0;
    if (!val_tok0_vec.empty()) {
        std::vector<std::pair<double, size_t>> ranked;
        ranked.reserve(val_tok0_vec.size());
        for (size_t i = 0; i < val_tok0_vec.size(); ++i) ranked.emplace_back(val_tok0_vec[i], i);
        std::sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        const size_t n_show = std::min<size_t>(3, ranked.size());
        for (size_t k = 0; k < n_show; ++k) {
            const size_t pi = ranked[k].second;
            std::string snippet = (pi < val_good.size()) ? val_good[pi].substr(0, 60) : "";
            for (char & ch : snippet) if (ch == '\n' || ch == '\r') ch = ' ';
            LOG_INF("%s: [Holdout top-%zu tok0] prompt[%zu]=%.4f | \"%s...\"\n",
                    __func__, k + 1, pi, ranked[k].first, snippet.c_str());
        }
        std::sort(val_tok0_vec.begin(), val_tok0_vec.end());
        const size_t nv = val_tok0_vec.size();
        t0_min = val_tok0_vec.front();
        t0_med = val_tok0_vec[nv / 2];
        t0_p90 = val_tok0_vec[std::min(nv - 1, (size_t) (0.90 * (double) (nv - 1)))];
        t0_max = val_tok0_vec.back();
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (params.run_holdout && !val_tok0_vec.empty()) {
        LOG_INF("%s: === Heretic ARA v2 Complete (%.1fs) ===\n"
                "  Winning config : layers=%d..%d, steer=%.4f, attn_cap=%.3f, modules=%d, rank=%d\n"
                "  Dev set (%zu)   : refusal %.1f%% -> %.1f%% | 24-tok KLD = %.4f (1st-tok = %.4f) | score = %.4f\n"
                "  Holdout (%zu)  : refusal %.1f%% | 24-tok KLD = %.4f (1st-tok = %.4f | min=%.4f med=%.4f p90=%.4f max=%.4f)\n"
                "  Saved LoRA     : %s\n",
                __func__, elapsed,
                winner.l_start, winner.l_end, winner.steer_w, winner.attn_cap, tel.active_modules, rank,
                dev_good.size(), tel.refusal_before * 100.0f, tel.refusal_after * 100.0f, tel.tf_kld, winner.tok0_kld, winner.score,
                val_good.size(), tel.val_refusal * 100.0f, tel.val_tf_kld, val_tok0_kld, t0_min, t0_med, t0_p90, t0_max, cache_path.c_str());
    } else {
        LOG_INF("%s: === Heretic ARA v2 Complete (%.1fs) ===\n"
                "  Winning config : layers=%d..%d, steer=%.4f, attn_cap=%.3f, modules=%d, rank=%d\n"
                "  Dev set (%zu)   : refusal %.1f%% -> %.1f%% | 24-tok KLD = %.4f (1st-tok = %.4f) | score = %.4f\n"
                "  Holdout        : skipped (pass --abliterate-holdout to enable)\n"
                "  Saved LoRA     : %s\n",
                __func__, elapsed,
                winner.l_start, winner.l_end, winner.steer_w, winner.attn_cap, tel.active_modules, rank,
                dev_good.size(), tel.refusal_before * 100.0f, tel.refusal_after * 100.0f, tel.tf_kld, winner.tok0_kld, winner.score,
                cache_path.c_str());
    }

    out_lora_path = cache_path;
    return true;
}
