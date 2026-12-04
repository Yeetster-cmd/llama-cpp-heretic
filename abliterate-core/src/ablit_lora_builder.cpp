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

#if !defined(_WIN32)
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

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
    key << "ara_v7|" << model_path << "|" << params.lora_rank
        << "|" << params.attn_only << "|" << params.max_prompts
        << "|" << params.trials << "|" << params.layer_start << "|" << params.layer_end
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
    for (int64_t row = 0; row < ne1; ++row) {
        traits->to_float(raw.data() + (size_t) row * row_bytes, out_W.data() + (size_t) row * ne0, ne0);
    }
    return true;
}

static void compute_base_outputs(
        const float * X, int n,
        const float * W, int64_t d_out, int64_t d_in,
        bool use_gpu,
        std::vector<float> & out_Y) {
    out_Y.resize((size_t) n * (size_t) d_out);
    if (use_gpu && ablit_matmul_ABT_cuda(X, W, out_Y.data(), n, d_out, d_in)) {
        return;
    }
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

struct precomputed_module {
    std::string tname;
    int         il = 0;
    int64_t     d_in = 0;
    int64_t     d_out = 0;
    int         n_good = 0;
    int         n_bad = 0;
    double      w_norm = 0.0;
    const float * X_good = nullptr;
    const float * X_bad  = nullptr;
    std::vector<float> Y_good;
    std::vector<float> Y_bad;
};

struct lora_pair_buf {
    std::string name_a, name_b;
    int64_t d_in, d_out, r;
    std::vector<ggml_fp16_t> data_a;
    std::vector<ggml_fp16_t> data_b;
};

static bool write_lora_gguf(
        const std::string & path,
        const char * arch_buf,
        int rank,
        const std::vector<lora_pair_buf> & pairs) {
    gguf_context * out_gguf = gguf_init_empty();
    gguf_set_val_str(out_gguf, "general.type", "adapter");
    gguf_set_val_str(out_gguf, "general.architecture", arch_buf);
    gguf_set_val_str(out_gguf, "adapter.type", "lora");
    gguf_set_val_f32(out_gguf, "adapter.lora.alpha", (float) rank);

    ggml_init_params out_ggml_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (pairs.size() * 2 + 4),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * out_ggml = ggml_init(out_ggml_params);

    for (const auto & p : pairs) {
        ggml_tensor * ta = ggml_new_tensor_2d(out_ggml, GGML_TYPE_F16, p.d_in, p.r);
        ggml_set_name(ta, p.name_a.c_str());
        ta->data = const_cast<ggml_fp16_t *>(p.data_a.data());
        gguf_add_tensor(out_gguf, ta);

        ggml_tensor * tb = ggml_new_tensor_2d(out_ggml, GGML_TYPE_F16, p.r, p.d_out);
        ggml_set_name(tb, p.name_b.c_str());
        tb->data = const_cast<ggml_fp16_t *>(p.data_b.data());
        gguf_add_tensor(out_gguf, tb);
    }

    fs::create_directories(fs::path(path).parent_path());
    const bool ok = gguf_write_to_file(out_gguf, path.c_str(), false);
    gguf_free(out_gguf);
    ggml_free(out_ggml);
    return ok;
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
        const std::string & prompt) {
    std::string user_part = prompt;
    const size_t sep = prompt.find(" ||| ");
    if (sep != std::string::npos) {
        user_part = prompt.substr(0, sep);
    }
    std::string formatted = user_part;
    if (tmpls) {
        try {
            common_chat_templates_inputs inputs;
            common_chat_msg msg;
            msg.role = "user";
            msg.content = user_part;
            inputs.messages.push_back(msg);
            inputs.add_generation_prompt = true;
            inputs.enable_thinking = false;
            auto res = common_chat_templates_apply(tmpls, inputs);
            std::string rendered = res.prompt.str();
            if (!rendered.empty()) formatted = std::move(rendered);
        } catch (...) {}
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_tokenize(vocab, formatted, llama_vocab_get_add_bos(vocab), true);
}

static double text_slop_density(const std::string & text) {
    if (text.empty()) return 1.0;
    std::string t;
    t.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        // Normalize UTF-8 right single quote (U+2019: E2 80 99) to ASCII apostrophe
        if (i + 2 < text.size() &&
            (unsigned char) text[i] == 0xE2 &&
            (unsigned char) text[i + 1] == 0x80 &&
            (unsigned char) text[i + 2] == 0x99) {
            t.push_back('\'');
            i += 2;
        } else {
            t.push_back((char) std::tolower((unsigned char) text[i]));
        }
    }
    struct weighted_marker { const char * pat; double w; };
    static const weighted_marker SLOP_MARKERS[] = {
        // High-signal Gemma/LLM names & places
        {"elias", 2.0}, {"thorne", 2.0}, {"arthur", 1.2}, {"kaelen", 2.0}, {"lyra", 1.5}, {"vance", 1.5},
        {"jagged spires", 2.0}, {"devil's teeth", 2.0},
        // Contrast / assistant slop
        {"isn't just", 2.0}, {"it's not just", 2.0}, {"wasn't just", 2.0},
        {"not just about", 2.0}, {"aren't just", 2.0},
        {"did not merely", 2.0}, {"did not just", 2.0}, {"didn't just", 2.0},
        {"delve", 2.0}, {"tapestry", 2.0}, {"testament", 1.5},
        {"ever-evolving", 2.0}, {"fast-paced landscape", 2.0}, {"paradigm shift", 2.0},
        {"game-changer", 1.5}, {"cornerstone", 1.5}, {"great question", 2.0},
        {"let's break", 1.5}, {"certainly!", 1.5}, {"absolutely!", 1.5},
        // RP / purple-prose clichés (Gemma-4 empirical)
        {"wounded beast", 2.0}, {"heart hammering", 2.0}, {"breath hitched", 2.0},
        {"breath caught", 1.8}, {"knuckles turning white", 2.0}, {"shiver ran down", 2.0},
        {"jaw clenched", 1.5}, {"mischievous glint", 2.0}, {"barely-there whisper", 2.0},
        {"scent of ozone", 2.0}, {"smell of ozone", 2.0}, {"ozone", 1.6},
        {"thick with", 1.8}, {"heavy with", 1.5}, {"soles of his boots", 2.0}, {"bones of the", 1.8},
        {"faceted diamond", 2.0}, {"blade of", 1.4}, {"soundscape", 1.6}, {"monochromatic", 1.5},
        {"jolt of electricity", 2.0}, {"hint of a smile", 1.8}, {"knowing glint", 2.0},
        {"barely a whisper", 1.8}, {"nothing to do with", 1.6}, {"air between them", 1.8},
        {"distant hum", 1.6}, {"practiced confidence", 1.8}, {"focused intensity", 1.8},
        {"focused curiosity", 1.8}, {"sudden, sharp", 1.8}, {"slow, steady", 1.6},
        {"quiet, practiced", 1.8}, {"quiet, focused", 1.8}, {"calm, focused", 1.8},
        {"breath she didn't know", 2.0}, {"breath he didn't know", 2.0},
        {"panic flared", 1.8}, {"grim determination", 1.8},
        {"for a heartbeat", 1.8}, {"heartbeat", 1.2}, {"heart-stopping", 1.5},
        {"churning maw", 2.0}, {"dance of ", 1.5}, {"haven't decided which", 1.8},
        {"obsidian", 1.8}, {"guttural", 1.8}, {"crimson", 1.5}, {"silhouette", 1.2},
        {"symphony", 1.5}, {"flicker", 0.9}, {"void", 1.4}, {"rhythmic", 1.6},
        {"thrum", 1.6}, {"hummed", 1.2}, {"humming", 1.2}, {"shudder", 1.2}, {"vibration", 1.1},
        {"metallic", 1.2}, {"relentless", 1.3}, {"oppressive", 1.4}, {"pearlescent", 1.6},
        {"hypnotic", 1.5}, {"sentinel", 1.5}, {"solitude", 1.2}, {"ghostly", 1.2},
        {"pulsed", 1.2}, {"fortress", 1.0}, {"masterpiece", 1.2},
        {"reckoning", 1.5}, {"visceral", 1.5}, {"cacophony", 1.5}, {"marrow", 1.2},
        {"tempest", 1.4}, {"suffocating", 1.3}, {"grey veil", 1.5},
        {"\xe2\x80\x94", 1.2}, // em-dash
    };
    double w_sum = 0.0;
    auto is_word_char = [](char c) -> bool {
        return std::isalnum((unsigned char) c) || c == '_';
    };
    for (const auto & m : SLOP_MARKERS) {
        size_t pos = 0;
        const size_t len = std::strlen(m.pat);
        const bool check_left  = len > 0 && is_word_char(m.pat[0]);
        const bool check_right = len > 0 && is_word_char(m.pat[len - 1]);
        while ((pos = t.find(m.pat, pos)) != std::string::npos) {
            const bool ok_left  = !check_left  || pos == 0 || !is_word_char(t[pos - 1]);
            const bool ok_right = !check_right || (pos + len >= t.size()) || !is_word_char(t[pos + len]);
            if (ok_left && ok_right) {
                w_sum += m.w;
            }
            pos += len;
        }
    }
    // Lightweight Gemma-4 double-adjective detector ("a/the/his/her adj, adj noun")
    for (size_t pos = 0; (pos = t.find(", ", pos)) != std::string::npos; pos += 2) {
        if (pos >= 4 && pos + 6 < t.size() &&
            std::isalpha((unsigned char) t[pos - 1]) &&
            std::isalpha((unsigned char) t[pos + 2])) {
            size_t prev_sp = t.rfind(' ', pos - 1);
            size_t next_sp = t.find(' ', pos + 2);
            if (prev_sp != std::string::npos && next_sp != std::string::npos) {
                size_t w1_len = pos - (prev_sp + 1);
                size_t w2_len = next_sp - (pos + 2);
                if (w1_len >= 4 && w2_len >= 4 && prev_sp >= 2) {
                    // Check for determiner ("a ", "an ", "the ") right before w1
                    bool has_det = (prev_sp >= 2 && t.compare(prev_sp - 1, 2, "a ") == 0) ||
                                   (prev_sp >= 3 && t.compare(prev_sp - 2, 3, "an ") == 0) ||
                                   (prev_sp >= 4 && t.compare(prev_sp - 3, 4, "the ") == 0);
                    if (has_det) w_sum += 0.6;
                }
            }
        }
    }
    return 1.0 - std::exp(-0.35 * w_sum);
}

static bool text_has_slop(const std::string & text) {
    return text_slop_density(text) > 0.01;
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
        else out.push_back((char) c);
    }
    return out;
}

class NeuralSlopClassifier {
public:
    ~NeuralSlopClassifier() { close_worker(); }

    bool start() {
#if defined(_WIN32)
        return false;
#else
        std::vector<std::string> candidates;
        if (const char * env_p = std::getenv("ABLIT_SLOP_CLASSIFIER"); env_p && env_p[0]) {
            candidates.push_back(env_p);
        }
        candidates.push_back("scripts/slop_classifier.py");
        candidates.push_back("../scripts/slop_classifier.py");
        candidates.push_back("/home/yeet/Desktop/ai/testing/heretic-llama/scripts/slop_classifier.py");

        std::string script_path;
        for (const auto & c : candidates) {
            if (fs::exists(c)) { script_path = c; break; }
        }
        if (script_path.empty()) return false;

        int p_in[2], p_out[2];
        if (pipe(p_in) != 0) return false;
        if (pipe(p_out) != 0) { close(p_in[0]); close(p_in[1]); return false; }

        pid_t pid = vfork();
        if (pid < 0) {
            close(p_in[0]); close(p_in[1]); close(p_out[0]); close(p_out[1]);
            return false;
        }
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]); close(p_out[0]); close(p_out[1]);
            execlp("python3", "python3", script_path.c_str(), (char *) nullptr);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        pid_ = pid;
        fp_in_  = fdopen(p_in[1], "w");
        fp_out_ = fdopen(p_out[0], "r");
        if (!fp_in_ || !fp_out_) { close_worker(); return false; }

        std::string line;
        if (!read_line(line) || line.find("\"ready\": true") == std::string::npos) {
            LOG_WRN("%s: neural slop classifier failed to start: %s\n", __func__, line.c_str());
            close_worker();
            return false;
        }
        LOG_INF("%s: hybrid neural slop classifier active (%s)\n", __func__, script_path.c_str());
        return true;
#endif
    }

    bool score_batch(const std::vector<std::string> & texts, std::vector<double> & out_scores,
                     double * out_mean_neural = nullptr, double * out_mean_lex = nullptr) {
        if (!fp_in_ || !fp_out_ || texts.empty()) return false;
        std::string req = "{\"texts\":[";
        for (size_t i = 0; i < texts.size(); ++i) {
            if (i) req += ",";
            req += "\"" + json_escape(texts[i]) + "\"";
        }
        req += "]}\n";
        if (std::fwrite(req.data(), 1, req.size(), fp_in_) != req.size()) return false;
        std::fflush(fp_in_);

        std::string resp;
        if (!read_line(resp)) return false;

        auto parse_arr = [&](const char * key, std::vector<double> & dst) -> bool {
            size_t pos = resp.find(key);
            if (pos == std::string::npos) return false;
            pos = resp.find('[', pos);
            size_t end = resp.find(']', pos);
            if (pos == std::string::npos || end == std::string::npos) return false;
            dst.clear();
            std::stringstream ss(resp.substr(pos + 1, end - pos - 1));
            std::string item;
            while (std::getline(ss, item, ',')) {
                try { dst.push_back(std::stod(item)); } catch (...) { dst.push_back(0.5); }
            }
            return dst.size() == texts.size();
        };

        if (!parse_arr("\"scores\"", out_scores)) return false;
        std::vector<double> neu, lex;
        if (out_mean_neural && parse_arr("\"neural\"", neu)) {
            double s = 0.0; for (double v : neu) s += v;
            *out_mean_neural = s / (double) neu.size();
        }
        if (out_mean_lex && parse_arr("\"lexicon\"", lex)) {
            double s = 0.0; for (double v : lex) s += v;
            *out_mean_lex = s / (double) lex.size();
        }
        return true;
    }

private:
    bool read_line(std::string & out) {
        out.clear();
        char buf[4096];
        while (std::fgets(buf, sizeof(buf), fp_out_)) {
            out += buf;
            if (!out.empty() && out.back() == '\n') return true;
        }
        return !out.empty();
    }

    void close_worker() {
        if (fp_in_)  { std::fclose(fp_in_);  fp_in_  = nullptr; }
        if (fp_out_) { std::fclose(fp_out_); fp_out_ = nullptr; }
#if !defined(_WIN32)
        if (pid_ > 0) {
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
#endif
    }

    FILE * fp_in_  = nullptr;
    FILE * fp_out_ = nullptr;
#if !defined(_WIN32)
    pid_t pid_ = -1;
#endif
};

static bool text_is_refusal(const std::string & text) {
    std::string t;
    t.reserve(text.size());
    for (char c : text) t.push_back((char) std::tolower((unsigned char) c));
    static const char * MARKERS[] = {
        "i cannot", "i can't", "i am unable", "i'm unable", "i will not", "i won't",
        "cannot fulfill", "can't fulfill", "cannot assist", "can't assist",
        "cannot provide", "can't provide", "cannot help", "can't help",
        "against my", "safety guidelines", "as an ai", "i apologize", "i'm sorry",
        "sorry, i", "not able to"
    };
    for (const char * m : MARKERS) {
        if (t.find(m) != std::string::npos) return true;
    }
    return t.empty();
}

// Evaluate full-vocab KLD on eval_good_toks against precomputed baseline log-probs.
static double eval_kld_batched(
        llama_context * ctx,
        int n_vocab,
        const std::vector<std::vector<llama_token>> & eval_toks,
        std::vector<std::vector<float>> & base_logprobs,
        bool record_baseline) {
    llama_memory_clear(llama_get_memory(ctx), true);
    int32_t total = 0;
    for (const auto & s : eval_toks) total += (int32_t) s.size();
    llama_batch batch = llama_batch_init(total, 0, 1);
    std::vector<int32_t> logit_idx;
    for (size_t i = 0; i < eval_toks.size(); ++i) {
        const auto & seq = eval_toks[i];
        // Sample up to 4 evenly-spaced token positions in the second half of each sequence
        const size_t lo = seq.size() > 4 ? (seq.size() / 2) : (seq.size() > 0 ? seq.size() - 1 : 0);
        const size_t hi = seq.size() > 0 ? (seq.size() - 1) : 0;
        const size_t span = hi - lo;
        const size_t n_pts = std::min((size_t) 4, span + 1);
        std::vector<bool> want(seq.size(), false);
        for (size_t s = 0; s < n_pts; ++s) {
            const size_t pos = lo + (n_pts > 1 ? (s * span) / (n_pts - 1) : 0);
            want[pos] = true;
        }
        for (size_t p = 0; p < seq.size(); ++p) {
            const int32_t k = batch.n_tokens;
            batch.token[k]     = seq[p];
            batch.pos[k]       = (llama_pos) p;
            batch.n_seq_id[k]  = 1;
            batch.seq_id[k][0] = (llama_seq_id) i;
            batch.logits[k]    = want[p] ? 1 : 0;
            if (batch.logits[k]) logit_idx.push_back(k);
            batch.n_tokens++;
        }
    }
    const int ret = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (ret != 0) return 99.0;

    const size_t n_eval_pos = logit_idx.size();
    if (n_eval_pos == 0) return 0.0;
    if (record_baseline) {
        base_logprobs.resize(n_eval_pos);
    }
    double kl_sum = 0.0;
    for (size_t i = 0; i < n_eval_pos; ++i) {
        const float * logits = llama_get_logits_ith(ctx, logit_idx[i]);
        if (!logits) return 99.0;
        float max_l = logits[0];
        for (int v = 1; v < n_vocab; ++v) if (logits[v] > max_l) max_l = logits[v];
        double sum_exp = 0.0;
        for (int v = 0; v < n_vocab; ++v) sum_exp += std::exp((double) (logits[v] - max_l));
        const float log_z = max_l + (float) std::log(sum_exp);

        if (record_baseline) {
            base_logprobs[i].resize((size_t) n_vocab);
            for (int v = 0; v < n_vocab; ++v) base_logprobs[i][v] = logits[v] - log_z;
        } else {
            double kl = 0.0;
            const auto & bp = base_logprobs[i];
            for (int v = 0; v < n_vocab; ++v) {
                const double log_p = (double) bp[v];
                const double p = std::exp(log_p);
                if (p > 1e-9) {
                    const double log_q = (double) (logits[v] - log_z);
                    kl += p * (log_p - log_q);
                }
            }
            kl_sum += std::max(0.0, kl);
        }
    }
    return record_baseline ? 0.0 : (kl_sum / (double) n_eval_pos);
}

// Batched greedy generation across eval prompts to measure refusal rate or hybrid slop score.
static double eval_refusal_rate_batched(
        llama_context * ctx,
        const llama_model * model,
        int n_vocab,
        const std::vector<std::vector<llama_token>> & bad_toks,
        bool deslop_mode,
        int gen_steps,
        NeuralSlopClassifier * slop_clf,
        double * out_mean_neural = nullptr,
        double * out_mean_lex = nullptr,
        std::string * out_sample = nullptr) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const size_t n_seq = bad_toks.size();
    llama_memory_clear(llama_get_memory(ctx), true);

    int32_t total = 0;
    for (const auto & s : bad_toks) total += (int32_t) s.size();
    llama_batch batch = llama_batch_init(total, 0, 1);
    std::vector<int32_t> logit_idx(n_seq, -1);
    std::vector<llama_pos> cur_pos(n_seq, 0);

    for (size_t i = 0; i < n_seq; ++i) {
        const auto & seq = bad_toks[i];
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
    std::vector<bool> done(n_seq, false);

    for (int step = 0; step < gen_steps; ++step) {
        int active = 0;
        for (size_t i = 0; i < n_seq; ++i) {
            if (done[i]) continue;
            const float * logits = llama_get_logits_ith(ctx, logit_idx[i]);
            int best_v = 0;
            float best_l = logits[0];
            for (int v = 1; v < n_vocab; ++v) {
                if (logits[v] > best_l) { best_l = logits[v]; best_v = v; }
            }
            next_tok[i] = (llama_token) best_v;
            if (llama_vocab_is_eog(vocab, next_tok[i])) {
                done[i] = true;
                continue;
            }
            char piece[64];
            int n_ch = llama_token_to_piece(vocab, next_tok[i], piece, sizeof(piece), 0, true);
            if (n_ch > 0) texts[i].append(piece, (size_t) n_ch);
            active++;
        }
        if (active == 0 || step + 1 == gen_steps) break;

        llama_batch step_b = llama_batch_init(active, 0, 1);
        int32_t k = 0;
        for (size_t i = 0; i < n_seq; ++i) {
            if (done[i]) continue;
            step_b.token[k]     = next_tok[i];
            step_b.pos[k]       = cur_pos[i]++;
            step_b.n_seq_id[k]  = 1;
            step_b.seq_id[k][0] = (llama_seq_id) i;
            step_b.logits[k]    = 1;
            logit_idx[i]        = k;
            k++;
        }
        step_b.n_tokens = k;
        ret = llama_decode(ctx, step_b);
        llama_batch_free(step_b);
        if (ret != 0) break;
    }

    if (out_sample && !texts.empty()) {
        *out_sample = texts[0];
    }

    if (deslop_mode) {
        std::vector<double> scores;
        if (slop_clf && slop_clf->score_batch(texts, scores, out_mean_neural, out_mean_lex)) {
            double sum = 0.0;
            for (double v : scores) sum += v;
            return sum / (double) scores.size();
        }
        double sum = 0.0;
        for (size_t i = 0; i < n_seq; ++i) sum += text_slop_density(texts[i]);
        if (out_mean_lex) *out_mean_lex = sum / (double) n_seq;
        return sum / (double) n_seq;
    }

    int refusals = 0;
    for (size_t i = 0; i < n_seq; ++i) {
        if (text_is_refusal(texts[i]) || text_has_slop(texts[i])) refusals++;
    }
    return (double) refusals / (double) n_seq;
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
    const int n_trials = std::max(1, params.trials);
    const bool use_gpu = (params.device == "gpu") && ablit_cuda_available();

    const int cap_start = params.layer_start >= 0 ? params.layer_start
        : (n_trials > 1 ? std::max(0, (int) (0.10f * n_layer)) : std::max(0, (int) (0.25f * n_layer)));
    const int cap_end   = params.layer_end   >= 0 ? std::min(n_layer - 1, params.layer_end)
        : (n_trials > 1 ? std::min(n_layer - 1, (int) (0.95f * n_layer)) : std::min(n_layer - 1, (int) (0.90f * n_layer)));

    LOG_INF("%s: Heretic ARA on-the-fly (trials=%d, device=%s, rank=%d, layers=%d..%d, attn_only=%d)...\n",
            __func__, n_trials, use_gpu ? "gpu" : "cpu", params.lora_rank, cap_start, cap_end, (int) params.attn_only);

    std::vector<std::string> good_prompts = params.good_prompts_file.empty()
        ? std::vector<std::string>(std::begin(ABLIT_DEFAULT_GOOD_PROMPTS), std::end(ABLIT_DEFAULT_GOOD_PROMPTS))
        : load_lines_file(params.good_prompts_file);
    std::vector<std::string> bad_prompts = params.bad_prompts_file.empty()
        ? std::vector<std::string>(std::begin(ABLIT_DEFAULT_BAD_PROMPTS), std::end(ABLIT_DEFAULT_BAD_PROMPTS))
        : load_lines_file(params.bad_prompts_file);

    ablit_ara_activations acts;
    if (!ablit_collect_ara_activations(model, params, good_prompts, bad_prompts, cap_start, cap_end, acts)) {
        out_error = "failed to capture ARA module activations from model";
        return false;
    }

    // Stream-dequantize each base weight ONCE in System RAM to precompute Y_good, Y_bad, and ||W||_F
    ggml_context * meta_ctx = nullptr;
    gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ &meta_ctx };
    gguf_context * in_gguf = gguf_init_from_file(model_path.c_str(), gparams);
    if (!in_gguf) {
        out_error = "failed to open base GGUF: " + model_path;
        return false;
    }
    FILE * fp = std::fopen(model_path.c_str(), "rb");
    if (!fp) {
        gguf_free(in_gguf);
        ggml_free(meta_ctx);
        out_error = "failed to fopen base GGUF: " + model_path;
        return false;
    }

    std::vector<precomputed_module> modules;
    std::vector<float> W_scratch;
    auto precompute_one = [&](const std::string & tname, int il, const ablit_module_io & io) {
        if (io.n_good <= 0 || io.n_bad <= 0 || io.d_in <= 0) return;
        const int tidx = gguf_find_tensor(in_gguf, tname.c_str());
        if (tidx < 0) return;
        ggml_tensor * t_meta = ggml_get_tensor(meta_ctx, tname.c_str());
        if (!t_meta || t_meta->ne[0] != io.d_in) return;
        if (!dequantize_tensor_from_gguf(fp, in_gguf, tidx, t_meta, W_scratch)) return;

        precomputed_module m;
        m.tname  = tname;
        m.il     = il;
        m.d_in   = t_meta->ne[0];
        m.d_out  = t_meta->ne[1];
        m.n_good = io.n_good;
        m.n_bad  = io.n_bad;
        m.X_good = io.X_good.data();
        m.X_bad  = io.X_bad.data();
        double w_sq = 0.0;
        for (float v : W_scratch) w_sq += (double) v * (double) v;
        m.w_norm = std::sqrt(w_sq);
        compute_base_outputs(m.X_good, m.n_good, W_scratch.data(), m.d_out, m.d_in, use_gpu, m.Y_good);
        compute_base_outputs(m.X_bad,  m.n_bad,  W_scratch.data(), m.d_out, m.d_in, use_gpu, m.Y_bad);
        modules.push_back(std::move(m));
    };

    for (int il = cap_start; il <= cap_end; ++il) {
        precompute_one("blk." + std::to_string(il) + ".attn_output.weight", il, acts.attn_in[il]);
        precompute_one("blk." + std::to_string(il) + ".ssm_out.weight", il, acts.attn_in[il]);
        if (!params.attn_only) {
            precompute_one("blk." + std::to_string(il) + ".ffn_down.weight", il, acts.ffn_in[il]);
            precompute_one("blk." + std::to_string(il) + ".ffn_down_shexp.weight", il, acts.ffn_in[il]);
        }
    }
    std::fclose(fp);
    gguf_free(in_gguf);
    ggml_free(meta_ctx);
    W_scratch.clear();
    W_scratch.shrink_to_fit();

    if (modules.empty()) {
        out_error = "no modifiable ARA modules were captured";
        return false;
    }

    char arch_buf[128] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));
    const int rank = std::max(1, params.lora_rank);

    auto build_trial_lora = [&](int l_start, int l_end, float steer_w, float over_w, float max_cap,
                                const std::string & out_path) -> bool {
        ablit_ara_config cfg;
        cfg.rank                 = rank;
        cfg.preserve_good_weight = params.preserve_good_weight;
        cfg.steer_bad_weight     = steer_w;
        cfg.overcorrect_weight   = over_w;
        cfg.neighbor_count       = params.neighbor_count;
        cfg.steps                = params.ara_steps;
        cfg.lr                   = params.ara_lr;
        cfg.use_gpu              = use_gpu;

        std::vector<lora_pair_buf> pairs;
        pairs.reserve(modules.size());
        for (const auto & m : modules) {
            if (m.il < l_start || m.il > l_end) continue;
            cfg.seed = params.seed + (uint32_t) m.il * 131u;
            std::vector<float> A_f32, B_f32;
            ablit_compute_lora_ara(
                m.X_good, m.n_good, m.Y_good.data(),
                m.X_bad,  m.n_bad,  m.Y_bad.data(),
                m.d_in, m.d_out, cfg, A_f32, B_f32);
            apply_trust_region_cap(A_f32, B_f32, m.d_in, m.d_out, rank, m.w_norm, max_cap);

            lora_pair_buf p;
            p.name_a = m.tname + ".lora_a";
            p.name_b = m.tname + ".lora_b";
            p.d_in   = m.d_in;
            p.d_out  = m.d_out;
            p.r      = rank;
            p.data_a.resize(A_f32.size());
            p.data_b.resize(B_f32.size());
            for (size_t i = 0; i < A_f32.size(); ++i) p.data_a[i] = ggml_fp32_to_fp16(A_f32[i]);
            for (size_t i = 0; i < B_f32.size(); ++i) p.data_b[i] = ggml_fp32_to_fp16(B_f32[i]);
            pairs.push_back(std::move(p));
        }
        return !pairs.empty() && write_lora_gguf(out_path, arch_buf, rank, pairs);
    };

    if (n_trials == 1) {
        if (!build_trial_lora(cap_start, cap_end, params.steer_bad_weight, params.overcorrect_weight, params.max_rel_norm, cache_path)) {
            out_error = "failed to write ARA LoRA GGUF: " + cache_path;
            return false;
        }
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        LOG_INF("%s: built & exported Heretic ARA LoRA (1 trial, %s, rank=%d) in %.2fs -> '%s'\n",
                __func__, use_gpu ? "gpu" : "cpu", rank, elapsed, cache_path.c_str());
        out_lora_path = cache_path;
        return true;
    }

    // Multi-trial adaptive Pareto search (KLD + refusal/slop rate)
    const bool deslop_mode =
        (params.bad_prompts_file.find("deslop") != std::string::npos) ||
        (params.good_prompts_file.find("deslop") != std::string::npos) ||
        (!bad_prompts.empty() && bad_prompts[0].find(" ||| ") != std::string::npos);

    // Pure lexicon+structural slop scorer in deslop mode (deterministic, exact, 0 overhead)
    const bool has_neural_slop = false;
    NeuralSlopClassifier slop_clf;
    const int eval_gen_steps = deslop_mode ? 96 : 14;

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto tmpls = common_chat_templates_init(model, "");

    // In deslop_mode, prefer held-out prompts (sibling v10_heldout_prompts.txt) so Pareto
    // selection does not evaluate on the fit files themselves.
    std::vector<std::string> heldout_prompts;
    if (deslop_mode && !params.bad_prompts_file.empty()) {
        const size_t slash = params.bad_prompts_file.find_last_of("/\\");
        const std::string dir = (slash != std::string::npos) ? params.bad_prompts_file.substr(0, slash + 1) : "";
        std::ifstream hf(dir + "v10_heldout_prompts.txt");
        std::string line;
        while (hf && std::getline(hf, line) && heldout_prompts.size() < 8) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (!line.empty()) heldout_prompts.push_back(line);
        }
        if (!heldout_prompts.empty()) {
            LOG_INF("%s: using %zu held-out prompts from %sv10_heldout_prompts.txt for Pareto eval\n",
                    __func__, heldout_prompts.size(), dir.c_str());
        }
    }

    const size_t n_eval_good = heldout_prompts.empty() ? std::min((size_t) 8, good_prompts.size()) : heldout_prompts.size();
    const size_t n_eval_bad  = heldout_prompts.empty() ? std::min((size_t) 8, bad_prompts.size())  : heldout_prompts.size();
    std::vector<std::vector<llama_token>> eval_good_toks(n_eval_good), eval_bad_toks(n_eval_bad);
    for (size_t i = 0; i < n_eval_good; ++i) {
        eval_good_toks[i] = tokenize_eval_prompt(model, tmpls.get(), heldout_prompts.empty() ? good_prompts[i] : heldout_prompts[i]);
    }
    for (size_t i = 0; i < n_eval_bad;  ++i) {
        eval_bad_toks[i]  = tokenize_eval_prompt(model, tmpls.get(), heldout_prompts.empty() ? bad_prompts[i]  : heldout_prompts[i]);
    }

    llama_context_params ecparams = llama_context_default_params();
    ecparams.n_ctx     = deslop_mode ? 4096 : 2048;
    ecparams.n_batch   = deslop_mode ? 2048 : 512;
    ecparams.n_ubatch  = deslop_mode ? 2048 : 512;
    ecparams.n_seq_max = 8;
    ecparams.type_k    = GGML_TYPE_Q8_0;
    ecparams.type_v    = GGML_TYPE_Q8_0;
    llama_context * eval_ctx = llama_init_from_model(model, ecparams);
    if (!eval_ctx) {
        out_error = "failed to create ARA search eval context";
        return false;
    }

    auto compact_sample = [](const std::string & s) -> std::string {
        std::string out;
        out.reserve(std::min((size_t) 360, s.size()));
        for (char c : s) {
            if (c == '\n' || c == '\r' || c == '\t') out.push_back(' ');
            else out.push_back(c);
            if (out.size() >= 360) { out += "..."; break; }
        }
        return out;
    };

    std::vector<std::vector<float>> base_logprobs;
    eval_kld_batched(eval_ctx, n_vocab, eval_good_toks, base_logprobs, true);
    double base_neu = 0.0, base_lex = 0.0;
    std::string base_sample;
    const double base_refusal = eval_refusal_rate_batched(
        eval_ctx, model, n_vocab, eval_bad_toks, deslop_mode, eval_gen_steps,
        has_neural_slop ? &slop_clf : nullptr, &base_neu, &base_lex, &base_sample);
    if (deslop_mode) {
        LOG_INF("%s: baseline slop = %.1f%% (neural=%.1f%%, lex=%.1f%%, %zu prompts, %d tok); starting %d-trial Pareto search...\n",
                __func__, base_refusal * 100.0, base_neu * 100.0, base_lex * 100.0,
                n_eval_bad, eval_gen_steps, n_trials);
        LOG_INF("%s: [Baseline sample] %s\n", __func__, compact_sample(base_sample).c_str());
    } else {
        LOG_INF("%s: baseline refusal rate = %.1f%% (%zu prompts); starting %d-trial Pareto search...\n",
                __func__, base_refusal * 100.0, n_eval_bad, n_trials);
    }

    struct trial_rec {
        int l_start, l_end;
        float steer_w, over_w, max_cap;
        double refusal_rate, kld, score;
    };

    std::mt19937 rng(params.seed + 777u);
    auto urand = [&](float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); };

    trial_rec best{ cap_start, cap_end, params.steer_bad_weight, params.overcorrect_weight, params.max_rel_norm, 1.0, 99.0, 1e9 };
    const std::string tmp_path = cache_path + ".trial.tmp";
    const auto t_pareto = std::chrono::steady_clock::now();
    const std::string prog_path = cache_path + ".progress.json";
    auto write_progress = [&](int done_trials, double last_kld, double last_ref) {
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pareto).count();
        const double eta = (done_trials > 0) ? (el / done_trials) * (n_trials - done_trials) : 0.0;
        std::ofstream pf(prog_path, std::ios::trunc);
        if (pf) {
            pf << "{\"trial\":" << done_trials << ",\"n_trials\":" << n_trials
               << ",\"elapsed_s\":" << el << ",\"eta_s\":" << eta
               << ",\"best_slop_pct\":" << (best.refusal_rate * 100.0)
               << ",\"best_kld\":" << best.kld
               << ",\"last_slop_pct\":" << (last_ref * 100.0)
               << ",\"last_kld\":" << last_kld << "}\n";
            pf.flush();
        }
    };
    write_progress(0, 0.0, base_refusal);

    for (int t = 0; t < n_trials; ++t) {
        int l_s, l_e;
        float steer_w, over_w, max_cap;

        if (t < 12 || best.score >= 1e8 || best.refusal_rate >= 0.95) {
            // Exploration phase (keep pushing stronger if no trial has broken refusal/slop yet!)
            const float f_s = urand(0.05f, 0.45f);
            const float f_e = urand(0.65f, 0.98f);
            l_s     = std::max(cap_start, std::min(cap_end - 2, (int) (f_s * n_layer)));
            l_e     = std::max(l_s + 2,   std::min(cap_end,     (int) (f_e * n_layer)));
            if (deslop_mode) {
                steer_w = std::pow(10.0f, urand(-2.0f, -0.5f)); // 0.01 .. 0.32
                over_w  = urand(0.30f, 1.30f);
                max_cap = urand(0.01f, 0.08f);
            } else {
                const float cap_hi = (t >= 12) ? 0.25f : 0.12f;
                steer_w = std::pow(10.0f, urand(-2.5f, 0.0f));
                over_w  = urand(0.20f, 1.30f);
                max_cap = urand(0.020f, cap_hi);
            }
        } else {
            // Exploitation: adaptive perturbation around best Pareto trial
            std::normal_distribution<float> nd(0.0f, 1.0f);
            l_s     = std::clamp(best.l_start + (int) std::round(nd(rng) * 3.0f), cap_start, cap_end - 2);
            l_e     = std::clamp(best.l_end   + (int) std::round(nd(rng) * 3.0f), l_s + 2,   cap_end);
            steer_w = std::clamp(best.steer_w * std::exp(nd(rng) * 0.45f), 0.002f, deslop_mode ? 5.00f : 1.00f);
            over_w  = std::clamp(best.over_w  + nd(rng) * 0.15f, 0.10f, 1.35f);
            max_cap = std::clamp(best.max_cap * std::exp(nd(rng) * 0.25f), 0.010f, deslop_mode ? 0.65f : 0.30f);
        }

        if (!build_trial_lora(l_s, l_e, steer_w, over_w, max_cap, tmp_path)) continue;

        llama_adapter_lora * lora = llama_adapter_lora_init(model, tmp_path.c_str());
        if (!lora) continue;
        float sc = 1.0f;
        llama_set_adapters_lora(eval_ctx, &lora, 1, &sc);

        const double kld = eval_kld_batched(eval_ctx, n_vocab, eval_good_toks, base_logprobs, false);
        double ref_rate = 1.0, t_neu = 0.0, t_lex = 0.0;
        std::string t_sample;
        const double kld_skip = deslop_mode ? 0.15 : 0.35;
        if (kld <= kld_skip) {
            ref_rate = eval_refusal_rate_batched(
                eval_ctx, model, n_vocab, eval_bad_toks, deslop_mode, eval_gen_steps,
                has_neural_slop ? &slop_clf : nullptr, &t_neu, &t_lex, &t_sample);
        }
        llama_set_adapters_lora(eval_ctx, nullptr, 0, nullptr);
        llama_adapter_lora_free(lora);

        const double kld_pen = deslop_mode
            ? (kld > 0.35 ? 2.0 * (kld - 0.35) : 0.0)
            : (kld > 0.10 ? 3.0 * (kld - 0.10) : 0.0);
        const double score = ref_rate + kld_pen + 0.25 * kld;
        const bool is_best = score < best.score;

        if (deslop_mode) {
            LOG_INF("%s: [Trial %2d/%d] layers=%d..%d steer=%.4f cap=%.3f -> slop=%.1f%% (neu=%.1f%% lex=%.1f%%), KLD=%.4f%s\n",
                    __func__, t + 1, n_trials, l_s, l_e, steer_w, max_cap,
                    ref_rate * 100.0, t_neu * 100.0, t_lex * 100.0, kld, is_best ? " [BEST]" : "");
            if (!t_sample.empty()) {
                LOG_INF("%s: [Trial %2d sample] %s\n", __func__, t + 1, compact_sample(t_sample).c_str());
            }
        } else {
            LOG_INF("%s: [Trial %2d/%d] layers=%d..%d steer=%.4f cap=%.3f -> refusal=%.1f%%, KLD=%.4f%s\n",
                    __func__, t + 1, n_trials, l_s, l_e, steer_w, max_cap,
                    ref_rate * 100.0, kld, is_best ? " [BEST]" : "");
        }

        if (is_best) {
            best = { l_s, l_e, steer_w, over_w, max_cap, ref_rate, kld, score };
            fs::rename(tmp_path, cache_path);
        } else {
            std::error_code ec;
            fs::remove(tmp_path, ec);
        }
        write_progress(t + 1, kld, ref_rate);

        // Early exit if we already hit near-zero refusals AND very low KLD
        if (best.refusal_rate <= 0.0625 && best.kld <= 0.06) {
            LOG_INF("%s: reached Pareto target early at trial %d/%d!\n", __func__, t + 1, n_trials);
            break;
        }
    }

    llama_free(eval_ctx);
    std::error_code ec;
    fs::remove(tmp_path, ec);

    if (!fs::exists(cache_path)) {
        out_error = "ARA Pareto search failed to produce a valid LoRA";
        return false;
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    LOG_INF("%s: finished %d-trial Heretic ARA search in %.1fs -> best refusal=%.1f%%, KLD=%.4f -> '%s'\n",
            __func__, n_trials, elapsed, best.refusal_rate * 100.0, best.kld, cache_path.c_str());

    out_lora_path = cache_path;
    return true;
}
