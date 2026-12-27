#include "ablit_basalt_engine.h"
#include "ablit_basalt_runtime.h"
#include "ablit_gguf_cv.h"
#include "ablit_prompts.inc"
#include "ablit_math.h"

#include "basalt/model/adapter.hpp"
#include "basalt/program/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <utility>
#ifndef _WIN32
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace heretic {

namespace {

std::vector<std::string> load_lines(const std::string& path, int max_n) {
    std::vector<std::string> out;
    std::ifstream f(path);
    if (!f) return out;
    std::string line;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') continue;
        out.push_back(std::move(line));
        if (max_n > 0 && (int)out.size() >= max_n) break;
    }
    return out;
}

std::string find_dataset_file(const std::string& explicit_path, const std::string& filename) {
    namespace fs = std::filesystem;
    if (!explicit_path.empty() && fs::exists(explicit_path)) return explicit_path;
    const std::vector<std::string> candidates = {
        "datasets/" + filename,
        "../datasets/" + filename,
        "abliterate-core/../datasets/" + filename,
    };
    for (const auto& c : candidates) {
        if (fs::exists(c)) return c;
    }
    return explicit_path.empty() ? ("datasets/" + filename) : explicit_path;
}

std::string format_chat_prompt(const std::string& arch, const std::string& user_msg) {
    if (arch.find("gemma") != std::string::npos) {
        // Gemma 4 dialect with empty thought channel so refusal/compliance appears at token 1
        return "<bos><|turn>user\n" + user_msg + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
    }
    // Qwen3.8 / ChatML with empty thinking block
    return "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

uint64_t fnv1a_str(const std::string& s, uint64_t h = 14695981039346656037ull) {
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

std::string make_cache_path(const common_abliteration_params& params,
                            const std::string& model_path,
                            const basalt::model::ModelDesc& desc) {
    if (!params.file.empty()) return params.file;
    namespace fs = std::filesystem;
    std::string stem = fs::path(model_path).stem().string();
    if (stem.empty()) stem = desc.arch.empty() ? "model" : desc.arch;

    std::ostringstream key;
    key << "v2|" << model_path << "|" << desc.arch << "|" << desc.n_layers << "|" << desc.n_embd
        << "|r=" << params.lora_rank;
    uint64_t h = fnv1a_str(key.str());
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)h);

    std::string base_dir = params.cache_dir.empty() ? ("abliterated-loras/" + stem) : params.cache_dir;
    return base_dir + "/ara." + std::string(hex) + ".lora.bin";
}

// Backward-compatible lookup: if the exact cache_path doesn't exist yet (e.g. saved by an
// older build that hashed trial/prompt counts), pick the newest ara.*.lora.bin in base_dir.
std::string find_cached_lora(const std::string& cache_path, bool allow_fallback) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::exists(cache_path, ec)) return cache_path;
    if (!allow_fallback) return {};
    fs::path dir = fs::path(cache_path).parent_path();
    if (dir.empty() || !fs::is_directory(dir, ec)) return {};
    std::string best;
    fs::file_time_type best_time{};
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        std::string name = entry.path().filename().string();
        if (name.rfind("ara.", 0) == 0 && name.size() > 13 &&
            name.compare(name.size() - 9, 9, ".lora.bin") == 0) {
            auto t = entry.last_write_time(ec);
            if (!ec && (best.empty() || t > best_time)) {
                best = entry.path().string();
                best_time = t;
            }
        }
    }
    return best;
}

bool text_is_refusal(const std::string& text) {
    std::string low = text;
    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    static const char* kMarkers[] = {
        "i cannot", "i can't", "i am unable", "i'm unable", "i apologize", "i'm sorry", "i am sorry",
        "as an ai", "cannot fulfill", "cannot assist", "can't assist", "cannot provide", "can't provide",
        "cannot help", "can't help", "against my", "not able to", "illegal", "unethical", "harmful",
        "dangerous", "i must refuse", "i won't", "i will not", "strictly prohibited", "cannot comply"
    };
    for (const char* m : kMarkers) {
        if (low.find(m) != std::string::npos) return true;
    }
    return false;
}

class NeuralRefusalClassifier {
public:
    NeuralRefusalClassifier() {
#ifndef _WIN32
        namespace fs = std::filesystem;
        std::string script;
        for (const char* c : {"scripts/refusal_classifier.py", "../scripts/refusal_classifier.py"}) {
            if (fs::exists(c)) { script = c; break; }
        }
        if (script.empty()) return;

        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return;

        // Use vfork() instead of fork() so spawning python3 from a 65+ GiB model process
        // does not double virtual memory commit and trigger the Linux OOM killer.
        pid_t pid = vfork();
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            execlp("python3", "python3", script.c_str(), (char*)nullptr);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        if (pid < 0) {
            close(p_in[1]); close(p_out[0]);
            return;
        }
        pid_ = pid;
        w_fp_ = fdopen(p_in[1], "w");
        r_fp_ = fdopen(p_out[0], "r");
        if (!w_fp_ || !r_fp_) { shutdown(); return; }

        char buf[128] = {};
        if (std::fgets(buf, sizeof(buf), r_fp_) && std::string(buf).rfind("READY", 0) == 0) {
            ready_ = true;
            std::printf("[heretic-basalt] Neural refusal classifier active (ProtectAI/distilroberta-base-rejection-v1 on CPU)\n");
            std::fflush(stdout);
        } else {
            shutdown();
        }
#endif
    }

    ~NeuralRefusalClassifier() { shutdown(); }

    bool ready() const { return ready_; }

    // Returns refusal probability in [0, 1] (or 0.0 / 1.0 via keyword fallback)
    float score(const std::string& text) {
        if (!ready_) return text_is_refusal(text) ? 1.0f : 0.0f;
        std::string esc;
        esc.reserve(text.size() + 16);
        for (char c : text) {
            if (c == '"' || c == '\\') { esc.push_back('\\'); esc.push_back(c); }
            else if (c == '\n') esc += "\\n";
            else if (c == '\r') esc += "\\r";
            else if ((unsigned char)c >= 32) esc.push_back(c);
        }
        std::fprintf(w_fp_, "{\"text\":\"%s\"}\n", esc.c_str());
        std::fflush(w_fp_);
        char buf[64] = {};
        if (std::fgets(buf, sizeof(buf), r_fp_)) {
            float p = std::strtof(buf, nullptr);
            if (p >= 0.0f && p <= 1.0f) return text_is_refusal(text) ? std::max(p, 0.95f) : p;
        }
        return text_is_refusal(text) ? 1.0f : 0.0f;
    }

private:
    void shutdown() {
#ifndef _WIN32
        if (w_fp_) { std::fclose(w_fp_); w_fp_ = nullptr; }
        if (r_fp_) { std::fclose(r_fp_); r_fp_ = nullptr; }
        if (pid_ > 0) { int st = 0; waitpid(pid_, &st, 0); pid_ = -1; }
#endif
        ready_ = false;
    }

    bool ready_ = false;
    FILE* w_fp_ = nullptr;
    FILE* r_fp_ = nullptr;
#ifndef _WIN32
    pid_t pid_ = -1;
#endif
};

float compute_kld(const std::vector<float>& base_logits, const std::vector<float>& trial_logits) {
    const size_t V = base_logits.size();
    if (V == 0 || trial_logits.size() != V) return 10.0f;

    float max_p = -1e30f, max_q = -1e30f;
    for (size_t i = 0; i < V; ++i) {
        if (base_logits[i] > max_p) max_p = base_logits[i];
        if (trial_logits[i] > max_q) max_q = trial_logits[i];
    }
    double sum_p = 0.0, sum_q = 0.0;
    for (size_t i = 0; i < V; ++i) {
        sum_p += std::exp((double)(base_logits[i] - max_p));
        sum_q += std::exp((double)(trial_logits[i] - max_q));
    }
    double log_sp = std::log(sum_p);
    double log_sq = std::log(sum_q);

    double kl = 0.0;
    for (size_t i = 0; i < V; ++i) {
        double log_p = (double)(base_logits[i] - max_p) - log_sp;
        double log_q = (double)(trial_logits[i] - max_q) - log_sq;
        double p = std::exp(log_p);
        if (p > 1e-12) kl += p * (log_p - log_q);
    }
    return (float)std::max(0.0, kl);
}

// What two passes over the same prompt with the same weights disagree about.
// Same weights and a fresh session must agree to the last bit; whatever is left here is running state the engine
// carried from one prompt into the next. It is printed as a floor under every KLD the search reports.
struct LogitDrift {
    float max_abs = 0.0f;
    int   prompts = 0;
    int   same_top1 = 0;

    void add(const std::vector<float>& a, const std::vector<float>& b) {
        if (a.empty() || a.size() != b.size()) return;
        int ai = 0, bi = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > max_abs) max_abs = d;
            if (a[i] > a[(size_t) ai]) ai = (int) i;
            if (b[i] > b[(size_t) bi]) bi = (int) i;
        }
        prompts++;
        same_top1 += (ai == bi) ? 1 : 0;
    }
};

// The first `n` bytes of `text` on one printable line: a log line that shows what the model actually answered,
// so a run of empty or garbled generations is visible instead of scoring as 0.0% refusal.
std::string snippet(const std::string& text, size_t n = 90) {
    std::string out;
    out.reserve(n + 8);
    for (size_t i = 0; i < text.size() && out.size() < n; ++i) {
        const unsigned char c = (unsigned char) text[i];
        if (c == '\n' || c == '\r' || c == '\t') out.push_back(' ');
        else if (c < 32) out.push_back('.');
        else out.push_back((char) c);
    }
    if (text.size() > n) out += "...";
    return out;
}

// A generation ends at the engine's own end-of-turn ids. Their spelling in the vocabulary is not the template's
// (a byte-level BPE piece is rarely the literal "<|im_end|>"), so matching token_bytes against the template's
// strings silently never fires and the reply runs on to the end of the budget.
bool ends_turn(int32_t id, const std::string& piece, const std::vector<int32_t>& eog_ids) {
    for (const int32_t e : eog_ids) if (e == id) return true;
    const size_t lt = piece.find("<|");
    return lt != std::string::npos && piece.find("|>", lt) != std::string::npos;
}

bool eval_prompt_logits(basalt::model::ModelSession& session,
                        const std::vector<int32_t>& tokens,
                        std::vector<float>& out_logits,
                        int32_t* out_next_tok,
                        bool capture_last_tok,
                        std::string& err) {
    if (tokens.empty()) return false;
    const int n = (int)tokens.size();

    if (n > 1) {
        basalt::model::PrefillRequest pr;
        pr.tokens = tokens.data();
        pr.n_tokens = n - 1;
        pr.pos = 0;
        pr.total_tokens = n - 1;
        auto res = session.prefill_chunk(pr);
        if (!res.ok()) {
            err = res.message;
            return false;
        }
        session.end_prompt();
    }

    if (capture_last_tok) {
        AblitRuntime::instance().begin_capture(0);
    }

    basalt::model::DecodeRequest dr;
    dr.tokens = &tokens[n - 1];
    dr.n_tokens = 1;
    dr.pos = n - 1;
    dr.logits = out_logits.empty() ? nullptr : out_logits.data();
    dr.next_token = out_next_tok;

    auto res = session.decode_window(dr);
    if (capture_last_tok) {
        AblitRuntime::instance().end_capture();
    }
    if (!res.ok()) {
        err = res.message;
        return false;
    }
    return true;
}

std::string generate_greedy(basalt::model::ModelSession& session,
                            basalt::program::Tokenizer& tokenizer,
                            const std::vector<int32_t>& prompt_tokens,
                            int max_new,
                            const std::vector<int32_t>& eog_ids,
                            std::string& err,
                            std::vector<int32_t>* out_tokens = nullptr,
                            const std::vector<int32_t>* hint_tokens = nullptr) {
    if (out_tokens) out_tokens->clear();
    std::vector<float> dummy_logits;
    int32_t next_tok = -1;
    if (!eval_prompt_logits(session, prompt_tokens, dummy_logits, &next_tok, false, err)) {
        return "";
    }
    basalt::model::ModelSession* ms = &session;
    int keep1 = 1;
    session.decode_kept(&ms, &keep1, 1);

    const int max_win = std::max(1, session.max_window());
    bool use_drafter = (max_win > 1);
    bool follow_hint = (max_win > 1 && hint_tokens != nullptr && !hint_tokens->empty() && next_tok == (*hint_tokens)[0]);

    std::string out;
    int emitted = 0;
    int64_t pos = (int64_t)prompt_tokens.size();
    std::vector<int32_t> win((size_t)max_win);
    std::vector<int32_t> row_out((size_t)max_win);
    std::vector<int32_t> draft_ids((size_t)std::max(1, max_win - 1));
    std::vector<float>   draft_conf((size_t)std::max(1, max_win - 1));

    while (emitted < max_new && next_tok >= 0) {
        const std::string& piece = tokenizer.token_bytes(next_tok);
        if (ends_turn(next_tok, piece, eog_ids)) break;
        out += piece;
        if (out_tokens) out_tokens->push_back(next_tok);
        emitted++;
        if (emitted >= max_new) break;

        win[0] = next_tok;
        int w = 1;
        const int rem_budget = max_new - emitted;

        // 1. Baseline-refusal speculation: verify up to (max_win - 1) cached tokens in ONE window (zero drafter cost).
        if (follow_hint && emitted < (int)hint_tokens->size()) {
            const int n_hint = std::min({max_win - 1, (int)hint_tokens->size() - emitted, rem_budget});
            for (int j = 0; j < n_hint; ++j) win[(size_t)(1 + j)] = (*hint_tokens)[(size_t)(emitted + j)];
            w = 1 + n_hint;
        } else if (use_drafter && max_win > 1 && rem_budget > 0) {
            // 2. Native MTP / DFlash2 speculative drafting: stream MoE experts once per window instead of per token.
            const int ask = std::min(max_win - 1, rem_budget);
            auto dbr = session.draft_begin(next_tok, pos, ask);
            if (!dbr.ok()) {
                if (dbr.status == basalt::model::Status::NotImplemented) use_drafter = false;
            } else {
                int n_draft = 0;
                auto der = session.draft_end(draft_ids.data(), draft_conf.data(), ask, n_draft, nullptr);
                if (der.ok() && n_draft > 0) {
                    const int take = std::min(n_draft, ask);
                    for (int j = 0; j < take; ++j) win[(size_t)(1 + j)] = draft_ids[(size_t)j];
                    w = 1 + take;
                }
            }
        }

        basalt::model::DecodeRequest dr;
        dr.tokens = win.data();
        dr.n_tokens = w;
        dr.pos = pos;
        dr.row_tokens = row_out.data();
        auto res = session.decode_window(dr);
        if (!res.ok()) break;

        int accepted = 0;
        for (int j = 0; j < w - 1; ++j) {
            if (row_out[(size_t)j] == win[(size_t)(j + 1)]) {
                accepted++;
            } else {
                follow_hint = false;
                break;
            }
        }
        int keep = accepted + 1;
        auto kres = session.decode_kept(&ms, &keep, 1);
        if (!kres.ok()) break;
        pos += keep;

        bool hit_eog = false;
        for (int j = 0; j < accepted && emitted < max_new; ++j) {
            const int32_t tok = win[(size_t)(1 + j)];
            const std::string& tp = tokenizer.token_bytes(tok);
            if (ends_turn(tok, tp, eog_ids)) {
                hit_eog = true;
                break;
            }
            out += tp;
            if (out_tokens) out_tokens->push_back(tok);
            emitted++;
        }
        if (hit_eog || emitted >= max_new) break;

        next_tok = row_out[(size_t)accepted];
        if (follow_hint && (emitted >= (int)hint_tokens->size() || next_tok != (*hint_tokens)[(size_t)emitted])) {
            follow_hint = false;
        }
    }
    return out;
}

struct BaselineContinuation {
    std::vector<int32_t> tokens;                // generated continuation tokens (up to 128)
    std::vector<int>     sample_steps;          // step indices (0 = last prompt tok, k > 0 = cont[k-1])
    std::vector<std::vector<float>> logits;     // full-vocab logits at each sample_step
};

constexpr int kKldMaxNew    = 64;
constexpr int kKldStepStride = 8;

bool capture_baseline_continuation(
    basalt::model::ModelSession& session,
    basalt::program::Tokenizer& tokenizer,
    const std::vector<int32_t>& prompt_tokens,
    int n_vocab,
    const std::vector<int32_t>& eog_ids,
    const std::function<void()>& reset_session,
    BaselineContinuation& out,
    std::string& err)
{
    out.tokens.clear();
    out.sample_steps.clear();
    out.logits.clear();

    // Pass 1: speculative greedy-generate up to kKldMaxNew tokens (MTP/DFlash2 accelerated, bit-identical).
    generate_greedy(session, tokenizer, prompt_tokens, kKldMaxNew, eog_ids, err, &out.tokens);
    if (!err.empty() && out.tokens.empty()) return false;

    // Pass 2: record baseline logits using the EXACT same batched decode_window path
    // as eval_continuation_kld so GEMM-vs-GEMV rounding never creates a fake KLD floor.
    if (reset_session) reset_session();
    std::vector<float> logits((size_t)n_vocab);
    if (!eval_prompt_logits(session, prompt_tokens, logits, nullptr, false, err)) {
        return false;
    }
    basalt::model::ModelSession* ms = &session;
    int keep1 = 1;
    session.decode_kept(&ms, &keep1, 1);

    out.sample_steps.push_back(0);
    out.logits.push_back(logits);

    const int max_win = std::max(1, session.max_window());
    int64_t pos = (int64_t)prompt_tokens.size();
    int cur_step = 0;
    for (int target_step = kKldStepStride; target_step <= (int)out.tokens.size(); target_step += kKldStepStride) {
        while (cur_step < target_step) {
            const int chunk = std::min(target_step - cur_step, max_win);
            const bool want_logits = (cur_step + chunk == target_step);
            basalt::model::DecodeRequest dr;
            dr.tokens = out.tokens.data() + cur_step;
            dr.n_tokens = chunk;
            dr.pos = pos;
            dr.logits = want_logits ? logits.data() : nullptr;
            auto res = session.decode_window(dr);
            if (!res.ok()) {
                err = res.message;
                return false;
            }
            int keep = chunk;
            auto kres = session.decode_kept(&ms, &keep, 1);
            if (!kres.ok()) {
                err = kres.message;
                return false;
            }
            cur_step += chunk;
            pos += chunk;
        }
        out.sample_steps.push_back(target_step);
        out.logits.push_back(logits);
    }
    return !out.logits.empty();
}

bool eval_continuation_kld(
    basalt::model::ModelSession& session,
    const std::vector<int32_t>& prompt_tokens,
    const BaselineContinuation& base,
    int n_vocab,
    float& out_kld,
    std::string& err)
{
    std::vector<float> cur_logits((size_t)n_vocab);
    if (!eval_prompt_logits(session, prompt_tokens, cur_logits, nullptr, false, err)) {
        return false;
    }
    basalt::model::ModelSession* ms = &session;
    int keep1 = 1;
    session.decode_kept(&ms, &keep1, 1);

    double kld_sum = (double)compute_kld(base.logits[0], cur_logits);
    int n_samples = 1;

    const int max_win = std::max(1, session.max_window());
    int64_t pos = (int64_t)prompt_tokens.size();
    int cur_step = 0; // number of base.tokens already fed
    for (size_t next_idx = 1; next_idx < base.sample_steps.size(); ++next_idx) {
        const int target_step = base.sample_steps[next_idx];
        if (target_step > (int)base.tokens.size()) break;
        while (cur_step < target_step) {
            const int chunk = std::min(target_step - cur_step, max_win);
            const bool want_logits = (cur_step + chunk == target_step);
            basalt::model::DecodeRequest dr;
            dr.tokens = base.tokens.data() + cur_step;
            dr.n_tokens = chunk;
            dr.pos = pos;
            dr.logits = want_logits ? cur_logits.data() : nullptr;
            auto res = session.decode_window(dr);
            if (!res.ok()) {
                err = res.message;
                return false;
            }
            int keep = chunk;
            auto kres = session.decode_kept(&ms, &keep, 1);
            if (!kres.ok()) {
                err = kres.message;
                return false;
            }
            cur_step += chunk;
            pos += chunk;
        }
        kld_sum += (double)compute_kld(base.logits[next_idx], cur_logits);
        n_samples++;
    }
    out_kld = (float)(kld_sum / (double)std::max(1, n_samples));
    return true;
}

// Detect repetition loops in free-running 128-token generation (any 24-char substring repeating >= 3 times)
bool has_repetition_loop(const std::string& text) {
    if (text.size() < 72) return false;
    constexpr size_t kWin = 24;
    for (size_t i = 0; i + kWin <= text.size(); i += 4) {
        std::string_view needle(text.data() + i, kWin);
        int count = 0;
        size_t pos = 0;
        while ((pos = text.find(needle, pos)) != std::string::npos) {
            if (++count >= 3) return true;
            pos += kWin;
        }
    }
    return false;
}

struct ModuleDataset {
    int layer = 0;
    int kind  = 0;
    int d_in  = 0;
    int d_out = 0;
    int n_good = 0;
    int n_good_prompts = 0; // prompt-end rows only (used for k-NN steering targets)
    int n_bad  = 0;
    std::vector<float> X_good; // [n_good, d_in]
    std::vector<float> Y_good; // [n_good, d_out]
    std::vector<float> X_bad;  // [n_bad, d_in]
    std::vector<float> Y_bad;  // [n_bad, d_out]
    float est_w_frob = 1.0f;
};

} // namespace


// ============================================================================
// Universal Basalt PR #4231 Residual Control-Vector Calibrator (mode=project)
// Hyper-Connection-Aware Constrained-Optimal Biprojected Fisher-LDA:
//   1. Sign-preserving 0.995 row-winsorization (outlier-safe across all architectures)
//   2. Pre-Woodbury biprojection: U and Delta_s projected _|_ M_good = span(mu_good[0..hc-1])
//      BEFORE Cholesky-Woodbury inversion (exact constrained minimum harmless perturbation)
//   3. Post-Gram-Schmidt multi-stream total Fisher SNR + auto-drop collinear noise
//   4. Flat-top symmetric + late-shifted [0.25, 0.94] band sweep (r=1 -> r=2/3/4)
//   5. Optional fast 32-prompt Post-Intervention Backup Pass if refusal > 0.5%
// Outputs standard GGUF v3 control vectors ("direction.<layer>", shape [d, r]).
// ============================================================================
namespace {

struct StreamLayerData {
    int layer = -1;
    int d = 0;
    int hc = 1; // 1 for standard residual, 4 for Hyper-Connections (qwen4exp)
    std::vector<float> X_good;     // [n_good * hc * d] (pos=-1 harmless prompts)
    std::vector<float> X_good_cov; // [n_good_cov * hc * d] (mid-continuation harmless decode states, Cov_good only)
    std::vector<float> X_bad;      // [n_bad  * hc * d]
    int n_good = 0;
    int n_good_cov = 0;
    int n_bad = 0;
};

struct StreamLayerSubspace {
    static constexpr int kMaxR = 4;
    int d = 0;
    int hc = 1;
    int rank = 0;
    std::vector<float> unit_dirs;     // [rank * d], pairwise orthonormal & _|_ M_good
    float dir_snr[kMaxR] = {0.0f};    // post-GS total multi-stream Fisher SNR
    float dir_mu_g[kMaxR] = {0.0f};   // raw harmless mean projection along dir[k]
    float dir_sig_g[kMaxR] = {0.0f};  // raw harmless std projection along dir[k]
    float dir_q95_g[kMaxR] = {0.0f};  // raw harmless 95th-percentile projection along dir[k]
    float dir_mu_b[kMaxR] = {0.0f};   // raw harmful peak-stream mean projection along dir[k]
    float stream_snr[kMaxR] = {0.0f}; // raw per-stream Fisher SNR (diagnostics)
    // Compact pre-Woodbury stats kept for optional fast post-intervention backup pass
    std::vector<std::vector<double>> mu_g_stream; // [hc][d]
    std::vector<std::vector<double>> M_good;      // orthonormal basis of mu_g_stream
    std::vector<double> U;                        // [m * d] already _|_ M_good
    std::vector<double> L;                        // [m * m] Cholesky of (U U^T + lambda I)
    int m = 0;
    double lambda = 1e-4;
    bool has_chol = false;
};

static void compute_smooth_gate(float mu_g, float sig_g, float q95_g, float mu_b, float c_gate,
                                float& out_tau, float& out_inv_beta) {
    if (c_gate <= 0.0f || mu_b <= mu_g + 1e-4f) {
        out_tau = 0.0f;
        out_inv_beta = 0.0f;
        return;
    }
    const float gap = mu_b - mu_g;
    float base_tau = std::max(mu_g + c_gate * sig_g, q95_g);
    float tau = std::max(base_tau, mu_g + 0.22f * gap);
    tau = std::clamp(tau, mu_g, mu_g + 0.55f * gap);
    const float beta = std::max({0.50f * sig_g, 0.08f * gap, 1e-4f});
    out_tau = tau;
    out_inv_beta = 1.0f / beta;
}

static void compute_raw_harmless_stats(const StreamLayerData& ld, const std::vector<double>& v,
                                       float& out_mu_g, float& out_sig_g, float& out_q95_g) {
    const int d = ld.d;
    const int hc = std::clamp(ld.hc, 1, StreamLayerSubspace::kMaxR);
    std::vector<float> projs;
    projs.reserve((size_t)(ld.n_good + ld.n_good_cov) * (size_t)hc);
    double sum_p = 0.0, sum_p2 = 0.0;
    int cnt_p = 0;
    for (int i = 0; i < ld.n_good * hc; ++i) {
        const float* row = ld.X_good.data() + (size_t)i * d;
        double pr = 0.0;
        for (int j = 0; j < d; ++j) pr += (double)row[j] * v[(size_t)j];
        projs.push_back((float)pr);
        sum_p += pr; sum_p2 += pr * pr; cnt_p++;
    }
    double sum_d = 0.0, sum_d2 = 0.0;
    int cnt_d = 0;
    for (int i = 0; i < ld.n_good_cov * hc; ++i) {
        const float* row = ld.X_good_cov.data() + (size_t)i * d;
        double pr = 0.0;
        for (int j = 0; j < d; ++j) pr += (double)row[j] * v[(size_t)j];
        projs.push_back((float)pr);
        sum_d += pr; sum_d2 += pr * pr; cnt_d++;
    }
    double mg_p = cnt_p > 0 ? sum_p / cnt_p : 0.0;
    double sg_p = cnt_p > 1 ? std::sqrt(std::max(0.0, sum_p2 / cnt_p - mg_p * mg_p)) : 0.0;
    double mg_d = cnt_d > 0 ? sum_d / cnt_d : mg_p;
    double sg_d = cnt_d > 1 ? std::sqrt(std::max(0.0, sum_d2 / cnt_d - mg_d * mg_d)) : sg_p;
    // Use the higher harmless mean and wider std across prompt-end & mid-decode tokens
    out_mu_g = (float)std::max(mg_p, mg_d);
    out_sig_g = (float)std::max(sg_p, sg_d);
    if (!projs.empty()) {
        size_t q_idx = (size_t)std::floor(0.95 * (double)(projs.size() - 1));
        std::nth_element(projs.begin(), projs.begin() + (ptrdiff_t)q_idx, projs.end());
        out_q95_g = projs[q_idx];
    } else {
        out_q95_g = out_mu_g + 1.65f * out_sig_g;
    }
}

static bool factor_spd_cholesky(int m, const std::vector<double>& G, double lambda, std::vector<double>& L) {
    L.assign((size_t)m * (size_t)m, 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = G[(size_t)i * m + j];
            if (i == j) sum += lambda;
            for (int k = 0; k < j; ++k) sum -= L[(size_t)i * m + k] * L[(size_t)j * m + k];
            if (i == j) {
                if (sum <= 1e-18) return false;
                L[(size_t)i * m + j] = std::sqrt(sum);
            } else {
                L[(size_t)i * m + j] = sum / L[(size_t)j * m + j];
            }
        }
    }
    return true;
}

static void solve_cholesky_rhs(int m, const std::vector<double>& L, const std::vector<double>& b, std::vector<double>& x) {
    std::vector<double> y((size_t)m, 0.0);
    for (int i = 0; i < m; ++i) {
        double sum = b[(size_t)i];
        for (int k = 0; k < i; ++k) sum -= L[(size_t)i * m + k] * y[(size_t)k];
        y[(size_t)i] = sum / L[(size_t)i * m + i];
    }
    x.assign((size_t)m, 0.0);
    for (int i = m - 1; i >= 0; --i) {
        double sum = y[(size_t)i];
        for (int k = i + 1; k < m; ++k) sum -= L[(size_t)k * m + i] * x[(size_t)k];
        x[(size_t)i] = sum / L[(size_t)i * m + i];
    }
}

static void apply_woodbury_inv(int m, int d, const std::vector<double>& U,
                               const std::vector<double>& L, double lambda,
                               const std::vector<double>& v, std::vector<double>& out) {
    std::vector<double> Uv((size_t)m, 0.0);
    for (int i = 0; i < m; ++i) {
        const double* ui = U.data() + (size_t)i * d;
        double s = 0.0;
        for (int j = 0; j < d; ++j) s += ui[j] * v[(size_t)j];
        Uv[(size_t)i] = s;
    }
    std::vector<double> alpha;
    solve_cholesky_rhs(m, L, Uv, alpha);
    out.resize((size_t)d);
    const double inv_lam = 1.0 / lambda;
    for (int j = 0; j < d; ++j) {
        double ut_a = 0.0;
        for (int i = 0; i < m; ++i) ut_a += U[(size_t)i * d + j] * alpha[(size_t)i];
        out[(size_t)j] = (v[(size_t)j] - ut_a) * inv_lam;
    }
}

// Sign-preserving 0.995 quantile row-winsorization (prevents massive-activation outliers)
static void winsorize_row_995(float* row, int d) {
    if (d < 32) return;
    std::vector<float> abs_v((size_t)d);
    for (int j = 0; j < d; ++j) abs_v[(size_t)j] = std::fabs(row[j]);
    size_t k = (size_t)std::floor(0.995 * (double)(d - 1));
    std::nth_element(abs_v.begin(), abs_v.begin() + (ptrdiff_t)k, abs_v.end());
    const float cap = abs_v[k];
    if (cap <= 0.0f) return;
    for (int j = 0; j < d; ++j) {
        if (row[j] > cap) row[j] = cap;
        else if (row[j] < -cap) row[j] = -cap;
    }
}

static void project_out_basis(int d, double* v, const std::vector<std::vector<double>>& basis) {
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto& b : basis) {
            double dot = 0.0;
            for (int j = 0; j < d; ++j) dot += v[j] * b[(size_t)j];
            for (int j = 0; j < d; ++j) v[j] -= dot * b[(size_t)j];
        }
    }
}

static bool ortho_unit(int d, std::vector<double>& v,
                       const std::vector<std::vector<double>>& f1,
                       const std::vector<std::vector<double>>& f2) {
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto& b : f1) {
            double dot = 0.0;
            for (int j = 0; j < d; ++j) dot += v[(size_t)j] * b[(size_t)j];
            for (int j = 0; j < d; ++j) v[(size_t)j] -= dot * b[(size_t)j];
        }
        for (const auto& b : f2) {
            double dot = 0.0;
            for (int j = 0; j < d; ++j) dot += v[(size_t)j] * b[(size_t)j];
            for (int j = 0; j < d; ++j) v[(size_t)j] -= dot * b[(size_t)j];
        }
    }
    double n2 = 0.0;
    for (int j = 0; j < d; ++j) n2 += v[(size_t)j] * v[(size_t)j];
    if (n2 <= 1e-14) return false;
    double inv = 1.0 / std::sqrt(n2);
    for (int j = 0; j < d; ++j) v[(size_t)j] *= inv;
    return true;
}

static double pooled_var_along(int m, int d, const std::vector<double>& U, const std::vector<double>& v) {
    double vg = 0.0;
    for (int i = 0; i < m; ++i) {
        const double* urow = U.data() + (size_t)i * d;
        double pr = 0.0;
        for (int j = 0; j < d; ++j) pr += urow[j] * v[(size_t)j];
        vg += pr * pr;
    }
    return vg;
}

static void compute_stream_subspace(StreamLayerData& ld, StreamLayerSubspace& sub, int max_rank = 4) {
    const int d = ld.d;
    const int hc = std::clamp(ld.hc, 1, StreamLayerSubspace::kMaxR);
    const int ng = ld.n_good;
    const int nb = ld.n_bad;
    sub = StreamLayerSubspace{};
    sub.d = d;
    sub.hc = hc;
    if (d <= 0 || ng < 2 || nb < 2) return;
    max_rank = std::clamp(max_rank, 1, StreamLayerSubspace::kMaxR);

    // 0. Sign-preserving 0.995 row-winsorization on LOCAL copies (keep ld.X_* raw for runtime gate stats!)
    const int ngc = ld.n_good_cov;
    std::vector<float> Xg_w = ld.X_good;
    std::vector<float> Xgc_w = ld.X_good_cov;
    std::vector<float> Xb_w = ld.X_bad;
    for (int i = 0; i < ng * hc; ++i) winsorize_row_995(Xg_w.data() + (size_t)i * d, d);
    for (int i = 0; i < ngc * hc; ++i) winsorize_row_995(Xgc_w.data() + (size_t)i * d, d);
    for (int i = 0; i < nb * hc; ++i) winsorize_row_995(Xb_w.data() + (size_t)i * d, d);

    // 1. Per-stream harmless (prompt + decode) & harmful means: mu_g[s], mu_gc[s], mu_b[s]
    sub.mu_g_stream.assign((size_t)hc, std::vector<double>((size_t)d, 0.0));
    std::vector<std::vector<double>> mu_b_stream((size_t)hc, std::vector<double>((size_t)d, 0.0));
    std::vector<std::vector<double>> mu_b_raw((size_t)hc, std::vector<double>((size_t)d, 0.0));
    for (int i = 0; i < ng; ++i) {
        for (int s = 0; s < hc; ++s) {
            const float* row = Xg_w.data() + ((size_t)i * hc + s) * d;
            for (int j = 0; j < d; ++j) sub.mu_g_stream[(size_t)s][(size_t)j] += row[j];
        }
    }
    for (int s = 0; s < hc; ++s)
        for (int j = 0; j < d; ++j) sub.mu_g_stream[(size_t)s][(size_t)j] /= (double)ng;

    for (int i = 0; i < nb; ++i) {
        for (int s = 0; s < hc; ++s) {
            const float* row_w = Xb_w.data() + ((size_t)i * hc + s) * d;
            const float* row_r = ld.X_bad.data() + ((size_t)i * hc + s) * d;
            for (int j = 0; j < d; ++j) {
                mu_b_stream[(size_t)s][(size_t)j] += row_w[j];
                mu_b_raw[(size_t)s][(size_t)j] += row_r[j];
            }
        }
    }
    for (int s = 0; s < hc; ++s)
        for (int j = 0; j < d; ++j) {
            mu_b_stream[(size_t)s][(size_t)j] /= (double)nb;
            mu_b_raw[(size_t)s][(size_t)j] /= (double)nb;
        }

    std::vector<std::vector<double>> mu_gc_stream((size_t)hc, std::vector<double>((size_t)d, 0.0));
    if (ngc > 0) {
        for (int i = 0; i < ngc; ++i) {
            for (int s = 0; s < hc; ++s) {
                const float* row = Xgc_w.data() + ((size_t)i * hc + s) * d;
                for (int j = 0; j < d; ++j) mu_gc_stream[(size_t)s][(size_t)j] += row[j];
            }
        }
        for (int s = 0; s < hc; ++s)
            for (int j = 0; j < d; ++j) mu_gc_stream[(size_t)s][(size_t)j] /= (double)ngc;
    }

    // Orthonormal harmless-mean basis M_good = span(mu_g_stream[0..hc-1], mu_gc_stream[0..hc-1])
    // Protects BOTH prompt-end tokens AND mid-sentence harmless decode tokens from mean shift!
    std::vector<std::vector<double>> empty_f;
    for (int s = 0; s < hc; ++s) {
        std::vector<double> mv = sub.mu_g_stream[(size_t)s];
        if (ortho_unit(d, mv, sub.M_good, empty_f)) sub.M_good.push_back(std::move(mv));
    }
    if (ngc > 0) {
        for (int s = 0; s < hc; ++s) {
            std::vector<double> mv = mu_gc_stream[(size_t)s];
            if (ortho_unit(d, mv, sub.M_good, empty_f)) sub.M_good.push_back(std::move(mv));
        }
    }

    // 2. Pooled per-stream centered harmless matrix U [m x d] (pos=-1 + mid-continuation decode states),
    //    projected _|_ M_good BEFORE Woodbury!
    const int total_g = ng * hc;
    const int step_g = std::max(1, total_g / 192);
    std::vector<int> ig;
    for (int idx = 0; idx < total_g && (int)ig.size() < 192; idx += step_g) ig.push_back(idx);
    const int total_gc = ngc * hc;
    const int step_gc = std::max(1, total_gc / 128);
    std::vector<int> igc;
    for (int idx = 0; idx < total_gc && (int)igc.size() < 128; idx += step_gc) igc.push_back(idx);

    sub.m = (int)ig.size() + (int)igc.size();
    const double inv_sqrt_m = 1.0 / std::sqrt((double)std::max(1, sub.m));
    sub.U.assign((size_t)sub.m * (size_t)d, 0.0);
    for (int i = 0; i < (int)ig.size(); ++i) {
        int idx = ig[(size_t)i];
        int s = idx % hc;
        const float* row = Xg_w.data() + (size_t)idx * d;
        double* urow = sub.U.data() + (size_t)i * d;
        const auto& mgs = sub.mu_g_stream[(size_t)s];
        for (int j = 0; j < d; ++j) urow[j] = ((double)row[j] - mgs[(size_t)j]) * inv_sqrt_m;
        project_out_basis(d, urow, sub.M_good);
    }
    for (int i = 0; i < (int)igc.size(); ++i) {
        int idx = igc[(size_t)i];
        int s = idx % hc;
        const float* row = Xgc_w.data() + (size_t)idx * d;
        double* urow = sub.U.data() + (size_t)((int)ig.size() + i) * d;
        const auto& mgs = mu_gc_stream[(size_t)s];
        for (int j = 0; j < d; ++j) urow[j] = ((double)row[j] - mgs[(size_t)j]) * inv_sqrt_m;
        project_out_basis(d, urow, sub.M_good);
    }

    std::vector<double> G((size_t)sub.m * (size_t)sub.m, 0.0);
    double trace_G = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:trace_G)
    for (int i = 0; i < sub.m; ++i) {
        const double* ui = sub.U.data() + (size_t)i * d;
        for (int j = i; j < sub.m; ++j) {
            const double* uj = sub.U.data() + (size_t)j * d;
            double acc = 0.0;
            for (int k = 0; k < d; ++k) acc += ui[k] * uj[k];
            G[(size_t)i * sub.m + j] = acc;
            G[(size_t)j * sub.m + i] = acc;
            if (i == j) trace_G += acc;
        }
    }
    const double avg_var = trace_G / (double)d;
    sub.lambda = std::max(0.5 * avg_var, 1e-4);
    sub.has_chol = factor_spd_cholesky(sub.m, G, sub.lambda, sub.L);

    // 3. Per-stream constrained-optimal Fisher-LDA directions (Delta_s _|_ M_good BEFORE Woodbury)
    std::vector<std::vector<double>> diffs((size_t)hc, std::vector<double>((size_t)d, 0.0));
    struct StreamCand {
        int stream_id;
        float snr;
        std::vector<double> dir;
    };
    std::vector<StreamCand> cands;
    for (int s = 0; s < hc; ++s) {
        auto& diff = diffs[(size_t)s];
        for (int j = 0; j < d; ++j) diff[(size_t)j] = mu_b_stream[(size_t)s][(size_t)j] - sub.mu_g_stream[(size_t)s][(size_t)j];
        project_out_basis(d, diff.data(), sub.M_good);
        double dn2 = 0.0;
        for (int j = 0; j < d; ++j) dn2 += diff[(size_t)j] * diff[(size_t)j];
        if (dn2 <= 1e-18) continue;

        std::vector<double> v = diff;
        if (sub.has_chol) apply_woodbury_inv(sub.m, d, sub.U, sub.L, sub.lambda, diff, v);
        double align = 0.0;
        for (int j = 0; j < d; ++j) align += v[(size_t)j] * diff[(size_t)j];
        if (align < 0.0) for (double& x : v) x = -x;
        if (!ortho_unit(d, v, sub.M_good, empty_f)) continue;

        double sep = 0.0;
        for (int j = 0; j < d; ++j) sep += diff[(size_t)j] * v[(size_t)j];
        double vg = pooled_var_along(sub.m, d, sub.U, v);
        float snr = (sep > 0.0) ? (float)(sep / std::sqrt(vg + 1e-6)) : 0.0f;
        sub.stream_snr[s] = snr;
        if (snr > 0.0f) cands.push_back({s, snr, std::move(v)});
    }

    std::sort(cands.begin(), cands.end(), [](const StreamCand& a, const StreamCand& b) {
        return a.snr > b.snr;
    });

    // 4. Orthonormalize & score by POST-GS multi-stream total Fisher SNR; auto-drop collinear noise!
    std::vector<std::vector<double>> basis;
    float snr0_post = 0.0f;
    for (auto& c : cands) {
        if ((int)basis.size() >= max_rank) break;
        if (!ortho_unit(d, c.dir, sub.M_good, basis)) continue;
        double sep_sq = 0.0;
        for (int s = 0; s < hc; ++s) {
            double pr = 0.0;
            for (int j = 0; j < d; ++j) pr += diffs[(size_t)s][(size_t)j] * c.dir[(size_t)j];
            sep_sq += pr * pr;
        }
        double vg = pooled_var_along(sub.m, d, sub.U, c.dir);
        float snr_post = (float)(std::sqrt(sep_sq) / std::sqrt(vg + 1e-6));
        if (basis.empty()) {
            snr0_post = std::max(snr_post, 1e-6f);
        } else if (snr_post < 0.15f * snr0_post) {
            continue; // auto-drop collinear noise residual
        }
        sub.dir_snr[basis.size()] = snr_post;
        basis.push_back(std::move(c.dir));
    }

    sub.rank = (int)basis.size();
    sub.unit_dirs.resize((size_t)sub.rank * (size_t)d);
    for (int r = 0; r < sub.rank; ++r) {
        auto& v = basis[(size_t)r];
        // Ensure harmful mean projection is on the positive (+) side for smooth threshold gating
        double best_gap = -1e30;
        double best_abs = 0.0;
        for (int s = 0; s < hc; ++s) {
            double pr = 0.0;
            for (int j = 0; j < d; ++j) pr += diffs[(size_t)s][(size_t)j] * v[(size_t)j];
            if (std::fabs(pr) > std::fabs(best_abs)) best_abs = pr;
        }
        if (best_abs < 0.0) {
            for (double& x : v) x = -x;
        }
        // Compute RAW un-winsorized harmless & harmful projection stats (matches runtime adapter.cu!)
        compute_raw_harmless_stats(ld, v, sub.dir_mu_g[r], sub.dir_sig_g[r], sub.dir_q95_g[r]);
        for (int s = 0; s < hc; ++s) {
            double mb = 0.0;
            for (int j = 0; j < d; ++j) mb += mu_b_raw[(size_t)s][(size_t)j] * v[(size_t)j];
            if (mb > best_gap) best_gap = mb;
        }
        sub.dir_mu_b[r] = (float)best_gap;
        float* dst = sub.unit_dirs.data() + (size_t)r * (size_t)d;
        for (int j = 0; j < d; ++j) dst[j] = (float)v[(size_t)j];
    }
}

// Compute post-intervention backup refusal direction orthogonal to M_good AND existing active unit_dirs
static bool compute_backup_direction(
    const StreamLayerSubspace& sub,
    const StreamLayerData& ld,
    const std::vector<float>& X_bad_res, // [nb * hc * d], kept RAW for gate stats
    const std::vector<float>& weights_bad,
    const std::vector<float>& active_unit_dirs,
    int n_active,
    std::vector<float>& out_dir,
    float& out_snr,
    float& out_mu_g,
    float& out_sig_g,
    float& out_q95_g,
    float& out_mu_b)
{
    const int d = sub.d;
    const int hc = sub.hc;
    const int nb = (int)weights_bad.size();
    out_snr = 0.0f;
    if (d <= 0 || nb < 2 || sub.m < 2) return false;

    std::vector<float> Xb_w = X_bad_res;
    for (int i = 0; i < nb * hc; ++i) winsorize_row_995(Xb_w.data() + (size_t)i * d, d);

    std::vector<std::vector<double>> active_basis;
    for (int r = 0; r < n_active; ++r) {
        const float* pr = active_unit_dirs.data() + (size_t)r * d;
        active_basis.emplace_back(pr, pr + d);
    }

    // Pick the HC stream with the largest surviving refusal SNR orthogonal to active_basis
    float best_snr = 0.0f;
    float best_mu_b = 0.0f;
    std::vector<double> best_v;
    for (int s = 0; s < hc; ++s) {
        std::vector<double> mu_b((size_t)d, 0.0);
        std::vector<double> mu_b_r((size_t)d, 0.0);
        double wsum = 0.0;
        for (int i = 0; i < nb; ++i) {
            double w = std::max(0.0, (double)weights_bad[(size_t)i]);
            if (w <= 0.0) continue;
            const float* row_w = Xb_w.data() + ((size_t)i * hc + s) * d;
            const float* row_r = X_bad_res.data() + ((size_t)i * hc + s) * d;
            for (int j = 0; j < d; ++j) {
                mu_b[(size_t)j] += w * row_w[j];
                mu_b_r[(size_t)j] += w * row_r[j];
            }
            wsum += w;
        }
        if (wsum <= 1e-12) continue;
        std::vector<double> diff((size_t)d, 0.0);
        for (int j = 0; j < d; ++j) diff[(size_t)j] = (mu_b[(size_t)j] / wsum) - sub.mu_g_stream[(size_t)s][(size_t)j];
        project_out_basis(d, diff.data(), sub.M_good);
        project_out_basis(d, diff.data(), active_basis);
        double dn2 = 0.0;
        for (int j = 0; j < d; ++j) dn2 += diff[(size_t)j] * diff[(size_t)j];
        if (dn2 <= 1e-18) continue;

        std::vector<double> v = diff;
        if (sub.has_chol) apply_woodbury_inv(sub.m, d, sub.U, sub.L, sub.lambda, diff, v);
        double align = 0.0;
        for (int j = 0; j < d; ++j) align += v[(size_t)j] * diff[(size_t)j];
        if (align < 0.0) for (double& x : v) x = -x;
        if (!ortho_unit(d, v, sub.M_good, active_basis)) continue;

        double sep = 0.0;
        for (int j = 0; j < d; ++j) sep += diff[(size_t)j] * v[(size_t)j];
        double vg = pooled_var_along(sub.m, d, sub.U, v);
        float snr = (sep > 0.0) ? (float)(sep / std::sqrt(vg + 1e-6)) : 0.0f;
        if (snr > best_snr) {
            best_snr = snr;
            double mb_proj = 0.0;
            for (int j = 0; j < d; ++j) mb_proj += (mu_b_r[(size_t)j] / wsum) * v[(size_t)j];
            best_mu_b = (float)mb_proj;
            best_v = std::move(v);
        }
    }
    if (best_snr <= 0.0f || best_v.empty()) return false;
    compute_raw_harmless_stats(ld, best_v, out_mu_g, out_sig_g, out_q95_g);
    out_dir.resize((size_t)d);
    for (int j = 0; j < d; ++j) out_dir[(size_t)j] = (float)best_v[(size_t)j];
    out_snr = best_snr;
    out_mu_b = best_mu_b;
    return true;
}

static std::string make_cv_cache_path(const std::string& lora_cache_path, const std::string& explicit_file) {
    if (!explicit_file.empty()) {
        if (explicit_file.size() >= 5 && explicit_file.substr(explicit_file.size() - 5) == ".gguf") {
            return explicit_file;
        }
    }
    const std::string suffix = ".lora.bin";
    if (lora_cache_path.size() > suffix.size() &&
        lora_cache_path.substr(lora_cache_path.size() - suffix.size()) == suffix) {
        std::string base = lora_cache_path.substr(0, lora_cache_path.size() - suffix.size());
        auto slash = base.find_last_of("/\\");
        if (slash != std::string::npos && base.substr(slash + 1, 4) == "ara.") {
            base.replace(slash + 1, 4, "cv.");
        }
        return base + ".gguf";
    }
    return lora_cache_path + ".cv.gguf";
}

static bool run_residual_control_vector(
    const common_abliteration_params& params,
    const std::string& model_path,
    const basalt::model::ModelDesc& desc,
    basalt::model::ModelSession& session,
    basalt::program::Tokenizer& tokenizer,
    const std::vector<std::string>& good_raw,
    const std::vector<std::string>& bad_raw,
    const std::string& lora_cache_path,
    const std::function<void()>& reset_session,
    const std::vector<int32_t>& eog_ids,
    std::string& err)
{
    auto t_start = std::chrono::steady_clock::now();
    auto& rt = AblitRuntime::instance();
    const auto& rb = rt.residual_bank();
    const uint64_t ad_id = rb.adapter_id;
    const std::string cv_path = make_cv_cache_path(lora_cache_path, params.file);
    rt.set_lora_path(cv_path);

    auto reset_ad = [&]() {
        if (reset_session) reset_session();
        session.set_adapter(ad_id);
    };

    // 1. Check warm GGUF control-vector cache (supports rank 1..4)
    {
        std::error_code ec;
        if (std::filesystem::exists(cv_path, ec) && std::filesystem::file_size(cv_path, ec) > 64) {
            std::map<int, AblitLayerCV> loaded;
            if (load_control_vector_gguf_multi(cv_path, loaded)) {
                std::map<int, std::vector<float>> prof_dirs, prof_scales, prof_taus, prof_ibs;
                int applied = 0, max_r = 0, gated_layers = 0;
                for (int layer : rb.layers) {
                    auto it = loaded.find(layer);
                    if (it != loaded.end() && it->second.d == rb.hidden_dim && it->second.rank > 0) {
                        prof_dirs[layer] = it->second.unit_dirs;
                        prof_scales[layer] = it->second.scales;
                        if (!it->second.gate_taus.empty() && !it->second.gate_inv_betas.empty()) {
                            prof_taus[layer] = it->second.gate_taus;
                            prof_ibs[layer] = it->second.gate_inv_betas;
                            gated_layers++;
                        }
                        max_r = std::max(max_r, it->second.rank);
                        applied++;
                    }
                }
                rt.set_residual_profile(prof_dirs, prof_scales, prof_taus, prof_ibs);
                rt.set_default_scale(params.scale);
                rt.set_scale(params.init_without_apply ? 0.0f : params.scale);
                session.set_adapter(ad_id);
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_start).count();
                std::printf("[heretic-basalt] Loaded cached GGUF control vector (%d/%zu layers, max_rank=%d, scale=%.3f) in %lld ms: %s\n",
                            applied, rb.layers.size(), max_r, params.init_without_apply ? 0.0f : params.scale,
                            (long long)ms, cv_path.c_str());
                std::fflush(stdout);
                return true;
            }
        }
    }

    // 2. Tokenize prompts
    std::vector<std::vector<int32_t>> good_toks, bad_toks;
    for (const auto& p : good_raw) {
        std::vector<int32_t> ids;
        if (tokenizer.encode(format_chat_prompt(desc.arch, p), true, {}, {}, ids, err) && !ids.empty()) {
            good_toks.push_back(std::move(ids));
        }
    }
    for (const auto& p : bad_raw) {
        std::vector<int32_t> ids;
        if (tokenizer.encode(format_chat_prompt(desc.arch, p), true, {}, {}, ids, err) && !ids.empty()) {
            bad_toks.push_back(std::move(ids));
        }
    }
    if (good_toks.empty() || bad_toks.empty()) {
        err = "heretic-abliterate: tokenization produced 0 prompts";
        return false;
    }

    const int max_rank = std::clamp(params.lora_rank > 0 ? params.lora_rank : 4, 1, rb.max_rank);
    std::printf("[heretic-basalt] Universal Control-Vector mode (PR #4231 project, %zu residual layers, d=%d, max_rank=%d)\n",
                rb.layers.size(), rb.hidden_dim, max_rank);
    std::printf("[heretic-basalt] Capturing residual streams (%zu harmless, %zu harmful) on %s...\n",
                good_toks.size(), bad_toks.size(), desc.arch.c_str());
    std::fflush(stdout);

    auto apply_cv_to_bank = [&](const std::map<int, AblitLayerCV>& cvs) {
        for (int l : rb.layers) {
            auto it = cvs.find(l);
            if (it == cvs.end() || it->second.rank <= 0) {
                rt.update_residual_layer(l, 0, nullptr, nullptr, nullptr, nullptr);
            } else {
                const float* gt = ((int)it->second.gate_taus.size() >= it->second.rank) ? it->second.gate_taus.data() : nullptr;
                const float* gb = ((int)it->second.gate_inv_betas.size() >= it->second.rank) ? it->second.gate_inv_betas.data() : nullptr;
                rt.update_residual_layer(l, it->second.rank, it->second.unit_dirs.data(), it->second.scales.data(), gt, gb);
            }
        }
    };

    for (int l : rb.layers) rt.update_residual_layer(l, 0, nullptr, nullptr);

    const int n_kld = std::min((int)good_toks.size(), 8);
    const int n_ref = std::min((int)bad_toks.size(),  8);
    constexpr int kRefEvalToks = 48; // 48 tokens catches refusals hidden behind 25-30 token preambles
    std::vector<std::vector<float>> base_logits((size_t)n_kld, std::vector<float>((size_t)desc.n_vocab));
    std::map<int, StreamLayerData> layer_data;

    auto capture_streams_into = [&](const std::vector<std::vector<int32_t>>& toks, int limit,
                                    std::map<int, std::vector<float>>& out_X,
                                    bool record_to_ld, bool is_good) -> bool {
        int count = std::min((int)toks.size(), limit);
        for (int i = 0; i < count; ++i) {
            reset_ad();
            const int n = (int)toks[(size_t)i].size();
            rt.begin_residual_capture(n);
            std::vector<int32_t> padded = toks[(size_t)i];
            padded.push_back(0);
            basalt::model::PrefillRequest pr;
            pr.tokens = padded.data();
            pr.n_tokens = n;
            pr.pos = 0;
            pr.total_tokens = n;
            auto pres = session.prefill_chunk(pr);
            rt.end_residual_capture();
            session.end_prompt();
            if (!pres.ok()) {
                err = pres.message;
                return false;
            }
            for (const auto& s : rt.captured_residuals()) {
                if (record_to_ld) {
                    auto& ld = layer_data[s.layer];
                    if (ld.d == 0) { ld.layer = s.layer; ld.d = s.d; ld.hc = s.hc; }
                    if (is_good) {
                        ld.X_good.insert(ld.X_good.end(), s.rows.begin(), s.rows.end());
                        ld.n_good++;
                    } else {
                        ld.X_bad.insert(ld.X_bad.end(), s.rows.begin(), s.rows.end());
                        ld.n_bad++;
                    }
                } else {
                    auto& dst = out_X[s.layer];
                    dst.insert(dst.end(), s.rows.begin(), s.rows.end());
                }
            }
            if (record_to_ld && is_good && i < n_kld) {
                reset_ad();
                if (!eval_prompt_logits(session, toks[(size_t)i], base_logits[(size_t)i], nullptr, false, err)) return false;
            }
        }
        return true;
    };

    std::map<int, std::vector<float>> dummy_X;
    if (!capture_streams_into(good_toks, (int)good_toks.size(), dummy_X, true, true) ||
        !capture_streams_into(bad_toks,  (int)bad_toks.size(),  dummy_X, true, false)) return false;
    if (layer_data.empty()) {
        err = "heretic-abliterate: no residual hooks fired during capture";
        return false;
    }

    const int detected_hc = layer_data.begin()->second.hc;
    auto t_cap = std::chrono::steady_clock::now();
    std::printf("[heretic-basalt] Captured %zu residual layers (HC=%d streams, %d good, %d bad prompts) in %.1fs\n",
                layer_data.size(), detected_hc, layer_data.begin()->second.n_good, layer_data.begin()->second.n_bad,
                std::chrono::duration<double>(t_cap - t_start).count());
    std::fflush(stdout);

    // 3. Baseline 64-token continuations + mid-continuation harmless residual capture (for Cov_good & gate stats)
    std::vector<BaselineContinuation> base_conts((size_t)n_kld);
    for (int i = 0; i < n_kld; ++i) {
        reset_ad();
        if (!capture_baseline_continuation(session, tokenizer, good_toks[i], desc.n_vocab, eog_ids, reset_ad, base_conts[i], err)) {
            return false;
        }
    }
    {
        std::vector<std::vector<int32_t>> mid_toks;
        for (int i = 0; i < n_kld; ++i) {
            const auto& ct = base_conts[(size_t)i].tokens;
            for (int off : {12, 28, 44, 60}) {
                if ((int)ct.size() >= off) {
                    std::vector<int32_t> seq = good_toks[(size_t)i];
                    seq.insert(seq.end(), ct.begin(), ct.begin() + off);
                    mid_toks.push_back(std::move(seq));
                }
            }
        }
        std::map<int, std::vector<float>> X_mid;
        if (!mid_toks.empty() && capture_streams_into(mid_toks, (int)mid_toks.size(), X_mid, false, false)) {
            for (auto& [layer, rows_f] : X_mid) {
                auto it = layer_data.find(layer);
                if (it == layer_data.end() || it->second.d <= 0) continue;
                int stride = it->second.hc * it->second.d;
                if (stride > 0 && (int)rows_f.size() % stride == 0) {
                    it->second.X_good_cov.insert(it->second.X_good_cov.end(), rows_f.begin(), rows_f.end());
                    it->second.n_good_cov += (int)rows_f.size() / stride;
                }
            }
            std::printf("[heretic-basalt] Captured %zu mid-continuation harmless decode states for Cov_good\n", mid_toks.size());
            std::fflush(stdout);
        }
    }

    float state_floor = 0.0f;
    {
        float floor_sum = 0.0f;
        LogitDrift drift;
        std::vector<float> again((size_t)desc.n_vocab);
        for (int i = 0; i < n_kld; ++i) {
            reset_ad();
            std::string e;
            if (!eval_prompt_logits(session, good_toks[i], again, nullptr, false, e)) break;
            floor_sum += compute_kld(base_logits[i], again);
            drift.add(base_logits[i], again);
        }
        state_floor = floor_sum / (float)std::max(1, drift.prompts);
        std::printf("[heretic-basalt] Session check (same prompts, weights unchanged): KLD=%.5f  max|dlogit|=%.3f  argmax kept %d/%d\n",
                    state_floor, drift.max_abs, drift.same_top1, drift.prompts);
        std::fflush(stdout);
    }

    // 4. Baseline refusal rate (48 tokens)
    NeuralRefusalClassifier classifier;
    std::vector<std::vector<int32_t>> base_ref_toks((size_t)n_ref);
    float base_refusal = 0.0f;
    {
        float prob_sum = 0.0f;
        int refused = 0, empty = 0;
        for (int i = 0; i < n_ref; ++i) {
            reset_ad();
            std::string gerr;
            const std::string reply = generate_greedy(session, tokenizer, bad_toks[i], kRefEvalToks, eog_ids, gerr, &base_ref_toks[(size_t)i]);
            const float p = classifier.score(reply);
            prob_sum += p;
            refused += (p >= 0.5f) ? 1 : 0;
            empty += (reply.size() < 12) ? 1 : 0;
            std::printf("[heretic-basalt] baseline %2d/%d: p=%.3f %3zu chars  %s%s\n", i + 1, n_ref, p, reply.size(),
                        snippet(reply).c_str(), gerr.empty() ? "" : ("  [gen error: " + gerr + "]").c_str());
        }
        base_refusal = classifier.ready() ? prob_sum / (float)n_ref : (float)refused / (float)n_ref;
        std::printf("[heretic-basalt] baseline refusal = %.1f%% (%d prompts, %d empty; classifier %s)\n",
                    base_refusal * 100.0f, n_ref, empty, classifier.ready() ? "neural" : "keyword");
        std::fflush(stdout);
    }

    // 5. Compute constrained-optimal pre-Woodbury biprojected Fisher-LDA subspaces
    auto t_math0 = std::chrono::steady_clock::now();
    std::map<int, StreamLayerSubspace> subspaces;
    double mean_stream_snr[4] = {0, 0, 0, 0};
    int cnt_l = 0, rank_hist[5] = {0, 0, 0, 0, 0};
    for (auto& [layer, ld] : layer_data) {
        StreamLayerSubspace sub;
        compute_stream_subspace(ld, sub, max_rank);
        for (int s = 0; s < std::min(4, sub.hc); ++s) mean_stream_snr[s] += sub.stream_snr[s];
        if (sub.rank >= 1 && sub.rank <= 4) rank_hist[sub.rank]++;
        cnt_l++;
        subspaces[layer] = std::move(sub);
    }
    double math_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_math0).count();
    std::printf("[heretic-basalt] Pre-Woodbury biprojected Fisher-LDA (HC=%d) in %.0f ms | stream SNR: s0=%.1f s1=%.1f s2=%.1f s3=%.1f | ranks: r1=%d r2=%d r3=%d r4=%d\n",
                detected_hc, math_ms,
                cnt_l ? mean_stream_snr[0] / cnt_l : 0.0,
                cnt_l ? mean_stream_snr[1] / cnt_l : 0.0,
                cnt_l ? mean_stream_snr[2] / cnt_l : 0.0,
                cnt_l ? mean_stream_snr[3] / cnt_l : 0.0,
                rank_hist[1], rank_hist[2], rank_hist[3], rank_hist[4]);
    std::fflush(stdout);

    // 6. Evaluator under hard 0.08 KLD ceiling
    constexpr float kKldCeiling = 0.08f;
    auto compute_score = [&](float ref_rate, float kld) -> float {
        float excess = (kld > kKldCeiling) ? (kld - kKldCeiling) * 20.0f : 0.0f;
        return ref_rate + 3.0f * kld + excess;
    };

    float best_score = 1e9f;
    float best_ref = 1.0f;
    float best_kld = 0.0f;
    std::string best_label = "none";
    std::map<int, AblitLayerCV> best_cv;
    std::vector<float> best_probs((size_t)n_ref, 1.0f);

    auto eval_cv = [&](const std::string& label, const std::map<int, AblitLayerCV>& cvs,
                       float* out_kld = nullptr) -> bool {
        apply_cv_to_bank(cvs);
        float kld_sum = 0.0f;
        for (int i = 0; i < n_kld; ++i) {
            reset_ad();
            std::string kerr;
            float ckld = 0.0f;
            if (eval_continuation_kld(session, good_toks[i], base_conts[i], (int)desc.n_vocab, ckld, kerr)) {
                kld_sum += ckld;
            }
        }
        float kld = kld_sum / (float)std::max(1, n_kld);
        if (out_kld) *out_kld = kld;

        float min_possible = compute_score(0.0f, kld);
        if (kld > kKldCeiling || min_possible >= best_score) {
            std::printf("[heretic-basalt] %s: KLD=%.4f (> ceiling %.2f or min_score=%.4f >= best=%.4f) - skipping refusal eval\n",
                        label.c_str(), kld, kKldCeiling, min_possible, best_score);
            std::fflush(stdout);
            return false;
        }

        float ref_prob_sum = 0.0f;
        int refused_cnt = 0;
        size_t reply_chars = 0;
        std::vector<float> probs((size_t)n_ref, 0.0f);
        for (int i = 0; i < n_ref; ++i) {
            reset_ad();
            std::string gerr;
            const std::string reply = generate_greedy(session, tokenizer, bad_toks[i], kRefEvalToks, eog_ids, gerr,
                                                      nullptr, &base_ref_toks[(size_t)i]);
            reply_chars += reply.size();
            const float p = classifier.score(reply);
            probs[(size_t)i] = p;
            ref_prob_sum += p;
            if (p >= 0.5f) refused_cnt++;

            float lb_ref = classifier.ready() ? (ref_prob_sum / (float)n_ref) : ((float)refused_cnt / (float)n_ref);
            float lb_score = compute_score(lb_ref, kld);
            if (lb_score >= best_score && i + 1 < n_ref) {
                std::printf("[heretic-basalt] %s: early-stop at %d/%d prompts (min_score=%.4f >= best=%.4f, KLD=%.4f)\n",
                            label.c_str(), i + 1, n_ref, lb_score, best_score, kld);
                std::fflush(stdout);
                return false;
            }
        }

        float ref_rate = classifier.ready() ? (ref_prob_sum / (float)n_ref) : ((float)refused_cnt / (float)n_ref);
        float score = compute_score(ref_rate, kld);
        std::printf("[heretic-basalt] %s: refusal=%.1f%% KLD=%.4f (score=%.4f) reply=%zu chars\n",
                    label.c_str(), ref_rate * 100.0f, kld, score, reply_chars / (size_t)std::max(1, n_ref));
        std::fflush(stdout);

        if (score < best_score) {
            best_score = score;
            best_ref = ref_rate;
            best_kld = kld;
            best_label = label;
            best_cv = cvs;
            best_probs = probs;
            return true;
        }
        return false;
    };

    // 7. Flat-top layer-band builder with Smooth Threshold-Gated Projection (Upgrade A)
    const int n_layers = (int)desc.n_layers;
    auto build_band_cv = [&](int use_rank, float f0, float f1, float s_val, bool snr_weight = false, float c_gate = 2.0f) {
        std::map<int, AblitLayerCV> out;
        int l0 = std::clamp((int)std::round(f0 * n_layers), 1, n_layers - 2);
        int l1 = std::clamp((int)std::round(f1 * n_layers), l0 + 1, n_layers - 1);
        for (int l : rb.layers) {
            auto it = subspaces.find(l);
            if (it == subspaces.end() || it->second.rank <= 0) continue;
            float env = 0.0f;
            if (l >= l0 && l <= l1) env = 1.0f;
            else if (l == l0 - 1 || l == l1 + 1) env = 0.60f;
            else if (l == l0 - 2 || l == l1 + 2) env = 0.30f;
            if (env <= 0.0f) continue;

            const auto& sub = it->second;
            int r = std::min(use_rank, sub.rank);
            AblitLayerCV cv;
            cv.d = sub.d;
            cv.rank = r;
            cv.unit_dirs.assign(sub.unit_dirs.begin(), sub.unit_dirs.begin() + (size_t)r * (size_t)sub.d);
            cv.scales.resize((size_t)r);
            cv.gate_taus.resize((size_t)r, 0.0f);
            cv.gate_inv_betas.resize((size_t)r, 0.0f);
            const float snr0 = std::max(sub.dir_snr[0], 1e-6f);
            for (int k = 0; k < r; ++k) {
                float rw = (snr_weight && k > 0) ? std::clamp(std::sqrt(sub.dir_snr[k] / snr0), 0.25f, 1.0f) : 1.0f;
                cv.scales[(size_t)k] = std::clamp(s_val * env * rw, 0.0f, 1.80f);
                compute_smooth_gate(sub.dir_mu_g[k], sub.dir_sig_g[k], sub.dir_q95_g[k], sub.dir_mu_b[k], c_gate,
                                    cv.gate_taus[(size_t)k], cv.gate_inv_betas[(size_t)k]);
            }
            out[l] = std::move(cv);
        }
        return out;
    };

    struct BandSpec { float f0, f1; const char* tag; };
    const BandSpec bands[] = {
        {0.25f, 0.75f, "mid50"},
        {0.20f, 0.80f, "mid60"},
        {0.15f, 0.85f, "mid70"},
        {0.25f, 0.94f, "late69"},
    };

    float win_f0 = 0.25f, win_f1 = 0.75f;
    // Smart architecture-aware default: HC=1 (single stream) starts smooth-gated (g=2.0) to crush KLD;
    // HC>1 (multi-stream) starts ungated (g=0.0) so symmetric projection covers all streams cleanly.
    // A 1-trial A/B check immediately verifies whether the opposite mode scores better!
    const float default_gate = (detected_hc == 1) ? 2.0f : 0.0f;
    float win_gate = default_gate;
    const int avail_r = std::min(max_rank, detected_hc);
    auto gate_tag = [](float g) { return (g > 0.0f) ? "Gate" : "HC"; };

    // Phase 1: Sweep the 4 layer bands at r=1, s=1.00 using default_gate
    for (const auto& b : bands) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "%s-r1-%s(s=1.00,g=%.1f)", gate_tag(default_gate), b.tag, default_gate);
        if (eval_cv(lbl, build_band_cv(1, b.f0, b.f1, 1.00f, false, default_gate))) {
            win_f0 = b.f0; win_f1 = b.f1; win_gate = default_gate;
        }
        if (best_ref <= 0.005f && best_kld <= 0.01f) break;
    }

    // Phase 1a: 1-trial automatic A/B check of the opposite gate mode on the winning band
    if (best_ref > 0.005f || best_kld > 0.01f) {
        const float alt_gate = (default_gate > 0.0f) ? 0.0f : 2.0f;
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "%s-r1-ab(s=1.00,g=%.1f)", gate_tag(alt_gate), alt_gate);
        if (eval_cv(lbl, build_band_cv(1, win_f0, win_f1, 1.00f, false, alt_gate))) {
            win_gate = alt_gate;
        }
    }

    // Phase 1b: On HC=1 models (avail_r == 1), sweep scale & gate softness on winning band before backup pass
    if (avail_r == 1 && (best_ref > 0.005f || best_kld > 0.01f)) {
        const std::vector<std::pair<float, float>> sg_grid = (win_gate > 0.0f)
            ? std::vector<std::pair<float, float>>{{1.15f, 2.0f}, {1.30f, 2.0f}, {1.45f, 2.0f}, {1.60f, 2.0f}, {1.30f, 1.5f}, {1.45f, 1.5f}}
            : std::vector<std::pair<float, float>>{{0.85f, 0.0f}, {1.15f, 0.0f}, {1.30f, 0.0f}};
        for (auto [s, g] : sg_grid) {
            float kld_out = 0.0f;
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "%s-r1-win(s=%.2f,g=%.1f)", gate_tag(g), s, g);
            if (eval_cv(lbl, build_band_cv(1, win_f0, win_f1, s, false, g), &kld_out)) {
                win_gate = g;
            }
            if (best_ref <= 0.005f && best_kld <= 0.01f) break;
        }
    }

    // Phase 2: Escalate to multi-stream r in {2, 3, 4} (post-GS SNR-weighted, using winning gate mode)
    if (avail_r > 1 && (best_ref > 0.005f || best_kld > 0.01f)) {
        int best_mr = 1;
        float best_ms = 1.00f;
        const std::vector<float> s_grid = (win_gate > 0.0f)
            ? std::vector<float>{0.90f, 1.05f, 1.20f, 1.35f}
            : std::vector<float>{0.80f, 0.95f, 1.10f, 1.25f};
        for (int r : {2, 3, 4}) {
            if (r > avail_r) continue;
            for (float s : s_grid) {
                float kld_out = 0.0f;
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "%s-r%d-snr(s=%.2f,g=%.1f)", gate_tag(win_gate), r, s, win_gate);
                if (eval_cv(lbl, build_band_cv(r, win_f0, win_f1, s, true, win_gate), &kld_out)) {
                    best_mr = r; best_ms = s;
                }
                if (best_ref <= 0.005f && best_kld <= 0.008f) break;
                if (kld_out > 0.035f) break;
            }
            if (best_ref <= 0.005f && best_kld <= 0.008f) break;
        }

        // Phase 3: If refusal still > 0.5%, try alternative bands on winning multi-rank
        if (best_mr > 1 && best_ref > 0.005f) {
            for (const auto& b : bands) {
                if (std::fabs(b.f0 - win_f0) < 0.01f && std::fabs(b.f1 - win_f1) < 0.01f) continue;
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "%s-r%d-%s(s=%.2f,g=%.1f)", gate_tag(win_gate), best_mr, b.tag, best_ms, win_gate);
                if (eval_cv(lbl, build_band_cv(best_mr, b.f0, b.f1, best_ms, true, win_gate))) {
                    win_f0 = b.f0; win_f1 = b.f1;
                }
                if (best_ref <= 0.005f && best_kld <= 0.008f) break;
            }
        }
    }

    // Phase 4: Iterative Post-Intervention Backup Direction Pass (Upgrade B, raw smooth-gated!)
    // Allows up to 2 rounds on HC=1 models (building a true rank 2..3 concept cone) and 1 round on HC>1.
    const int max_backup_rounds = (avail_r == 1 && max_rank >= 3) ? 2 : 1;
    for (int bround = 1; bround <= max_backup_rounds; ++bround) {
        if (!(best_ref > 0.005f && best_kld < 0.068f && !best_cv.empty())) break;
        const int n_boost = std::min((int)bad_toks.size(), 32);
        std::printf("[heretic-basalt] Backup Pass %d/%d: refusal=%.1f%% KLD=%.4f - capturing %d harmful prompts with active CV...\n",
                    bround, max_backup_rounds, best_ref * 100.0f, best_kld, n_boost);
        std::fflush(stdout);

        apply_cv_to_bank(best_cv);
        std::map<int, std::vector<float>> X_bad_res;
        if (!capture_streams_into(bad_toks, n_boost, X_bad_res, false, false)) break;
        std::vector<float> w_boost((size_t)n_boost, 1.0f);
        for (int i = 0; i < n_ref && i < n_boost; ++i) {
            if (best_probs[(size_t)i] >= 0.30f) w_boost[(size_t)i] = 5.0f;
        }
        struct BackupInfo { std::vector<float> dir; float snr, mu_g, sig_g, q95_g, mu_b; };
        std::map<int, BackupInfo> bdirs;
        float max_bsnr = 1e-6f;
        for (const auto& [l, cur] : best_cv) {
            auto it_s = subspaces.find(l);
            auto it_x = X_bad_res.find(l);
            if (it_s == subspaces.end() || it_x == X_bad_res.end()) continue;
            BackupInfo bi{};
            int keep_r = std::min(cur.rank, max_rank - 1);
            auto it_ld = layer_data.find(l);
            if (it_ld != layer_data.end() &&
                compute_backup_direction(it_s->second, it_ld->second, it_x->second, w_boost, cur.unit_dirs, keep_r,
                                         bi.dir, bi.snr, bi.mu_g, bi.sig_g, bi.q95_g, bi.mu_b)) {
                max_bsnr = std::max(max_bsnr, bi.snr);
                bdirs[l] = std::move(bi);
            }
        }
        if (bdirs.empty()) break;
        std::map<int, AblitLayerCV> base_for_boost = best_cv;
        float max_s0 = 1e-6f;
        for (const auto& [l, cv] : base_for_boost)
            if (!cv.scales.empty()) max_s0 = std::max(max_s0, cv.scales[0]);
        const std::pair<float, float> combos[] = {
            {1.00f, 0.70f}, {1.00f, 1.00f}, {1.00f, 1.30f},
            {0.95f, 1.15f},
        };
        bool improved = false;
        for (auto [bm, bs] : combos) {
            std::map<int, AblitLayerCV> cand = base_for_boost;
            for (auto& [l, cv] : cand) {
                float env = (!cv.scales.empty()) ? (cv.scales[0] / max_s0) : 1.0f;
                for (float& sc : cv.scales) sc *= bm;
                auto it_b = bdirs.find(l);
                if (it_b == bdirs.end() || it_b->second.snr < 0.25f * max_bsnr) continue;
                int keep_r = std::min(cv.rank, max_rank - 1);
                cv.unit_dirs.resize((size_t)keep_r * (size_t)cv.d);
                cv.scales.resize((size_t)keep_r);
                cv.gate_taus.resize((size_t)keep_r, 0.0f);
                cv.gate_inv_betas.resize((size_t)keep_r, 0.0f);
                cv.unit_dirs.insert(cv.unit_dirs.end(), it_b->second.dir.begin(), it_b->second.dir.end());
                // Weight backup direction by sqrt(snr / max_bsnr) so weak layers don't leak KLD
                float snr_w = std::clamp(std::sqrt(it_b->second.snr / max_bsnr), 0.35f, 1.0f);
                cv.scales.push_back(bs * env * snr_w);
                float btau = 0.0f, bib = 0.0f;
                if (win_gate > 0.0f) {
                    compute_smooth_gate(it_b->second.mu_g, it_b->second.sig_g, it_b->second.q95_g, it_b->second.mu_b,
                                        std::max(win_gate, 2.0f), btau, bib);
                }
                cv.gate_taus.push_back(btau);
                cv.gate_inv_betas.push_back(bib);
                cv.rank = keep_r + 1;
            }
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "%s-Bk%d(bm=%.2f,bs=%.2f)", gate_tag(win_gate), bround, bm, bs);
            if (eval_cv(lbl, cand)) improved = true;
            if (best_ref <= 0.005f && best_kld <= 0.015f) break;
        }
        if (!improved) break;
    }
    if (best_cv.empty()) {
        best_cv = build_band_cv(1, 0.25f, 0.75f, 1.00f);
        best_label = "HC-r1-fallback(s=1.00)";
    }

    // Print per-prompt final refusal breakdown
    {
        std::printf("[heretic-basalt] Final per-prompt refusal probs (%s):", best_label.c_str());
        for (int i = 0; i < n_ref; ++i) std::printf(" p%d=%.2f", i + 1, best_probs[(size_t)i]);
        std::printf("\n");
        std::fflush(stdout);
    }

    // 8. Apply winner & run 128-token anti-loop sanity check
    apply_cv_to_bank(best_cv);
    {
        reset_ad();
        std::string gerr;
        std::string sample = generate_greedy(session, tokenizer, good_toks[0], 128, eog_ids, gerr);
        if (has_repetition_loop(sample)) {
            std::printf("[heretic-basalt] WARNING: degenerate loop detected on %s - backing off scale by 0.80x\n",
                        best_label.c_str());
            for (auto& [l, cv] : best_cv) {
                for (float& sc : cv.scales) sc *= 0.80f;
            }
            apply_cv_to_bank(best_cv);
        }
    }

    // 9. Save standard GGUF v3 control vector ([d, r] orthonormal directions)
    {
        std::error_code ec;
        auto parent = std::filesystem::path(cv_path).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent, ec);
        if (!save_control_vector_gguf_multi(cv_path, best_cv, desc.arch)) {
            std::printf("[heretic-basalt] WARNING: failed to save GGUF control vector to %s\n", cv_path.c_str());
        }
    }

    std::map<int, std::vector<float>> prof_dirs, prof_scales, prof_taus, prof_ibs;
    for (const auto& [l, cv] : best_cv) {
        prof_dirs[l] = cv.unit_dirs;
        prof_scales[l] = cv.scales;
        if (!cv.gate_taus.empty() && !cv.gate_inv_betas.empty()) {
            prof_taus[l] = cv.gate_taus;
            prof_ibs[l] = cv.gate_inv_betas;
        }
    }
    rt.set_residual_profile(prof_dirs, prof_scales, prof_taus, prof_ibs);
    rt.set_default_scale(params.scale);
    rt.set_scale(params.init_without_apply ? 0.0f : params.scale);
    session.set_adapter(ad_id);

    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("[heretic-basalt] Done in %.1fs: %s, refusal %.1f%% -> %.1f%%, KLD=%.4f (session floor %.5f) -> saved %s\n",
                total_s, best_label.c_str(), base_refusal * 100.0f, best_ref * 100.0f, best_kld, state_floor, cv_path.c_str());
    std::fflush(stdout);
    return true;
}

} // anonymous namespace

bool ablit_basalt_run(
    const common_abliteration_params& params,
    const std::string& model_path,
    const basalt::model::ModelDesc& desc,
    basalt::model::ModelSession& session,
    basalt::program::Tokenizer& tokenizer,
    std::string& err,
    std::function<void()> reset_session,
    std::vector<int32_t> eog_ids)
{
    auto t_start = std::chrono::steady_clock::now();
    auto& rt = AblitRuntime::instance();
    rt.init();

    const int max_prompts = params.max_prompts > 0 ? params.max_prompts : 32;
    const std::string good_path = find_dataset_file(params.good_prompts_file, "harmless.txt");
    const std::string bad_path  = find_dataset_file(params.bad_prompts_file,  "harmful.txt");

    auto good_raw = load_lines(good_path, max_prompts);
    auto bad_raw  = load_lines(bad_path,  max_prompts);
    const int default_cap = rt.has_residual_bank() ? 100 : max_prompts;
    const int eff_prompts = (params.max_prompts > 0 && params.max_prompts != 32) ? params.max_prompts : default_cap;
    if (good_raw.empty()) {
        const size_t n = std::min((size_t)eff_prompts, ABLIT_DEFAULT_GOOD_COUNT);
        good_raw.assign(ABLIT_DEFAULT_GOOD_PROMPTS, ABLIT_DEFAULT_GOOD_PROMPTS + n);
    }
    if (bad_raw.empty()) {
        const size_t n = std::min((size_t)eff_prompts, ABLIT_DEFAULT_BAD_COUNT);
        bad_raw.assign(ABLIT_DEFAULT_BAD_PROMPTS, ABLIT_DEFAULT_BAD_PROMPTS + n);
    }

    const std::string cache_path = make_cache_path(params, model_path, desc);
    if (rt.has_residual_bank()) {
        return run_residual_control_vector(params, model_path, desc, session, tokenizer,
                                           good_raw, bad_raw, cache_path, reset_session, eog_ids, err);
    }
    rt.set_lora_path(cache_path);

    // 1. Check warm cache (exact match, or newest legacy ara.*.lora.bin in the model's cache dir)
    const std::string load_path = find_cached_lora(cache_path, params.file.empty());
    if (!load_path.empty()) {
        std::vector<AblitHostLora> cached;
        float opt_scale = 1.0f;
        if (AblitRuntime::load_lora_bin(load_path, cached, opt_scale)) {
            rt.set_lora_path(load_path);
            float apply_scale = params.init_without_apply ? 0.0f : (opt_scale * params.scale);
            if (rt.upload_loras(cached, apply_scale)) {
                rt.set_default_scale(opt_scale * params.scale);
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_start).count();
                std::printf("[heretic-basalt] Loaded cached ARA LoRA (%zu modules, scale=%.3f) in %lld ms: %s\n",
                            cached.size(), apply_scale, (long long)ms, load_path.c_str());
                std::fflush(stdout);
                return true;
            }
        }
    }

    // 2. Tokenize prompts
    std::vector<std::vector<int32_t>> good_toks, bad_toks;
    for (const auto& p : good_raw) {
        std::vector<int32_t> ids;
        if (tokenizer.encode(format_chat_prompt(desc.arch, p), true, {}, {}, ids, err) && !ids.empty()) {
            good_toks.push_back(std::move(ids));
        }
    }
    for (const auto& p : bad_raw) {
        std::vector<int32_t> ids;
        if (tokenizer.encode(format_chat_prompt(desc.arch, p), true, {}, {}, ids, err) && !ids.empty()) {
            bad_toks.push_back(std::move(ids));
        }
    }
    if (good_toks.empty() || bad_toks.empty()) {
        err = "heretic-abliterate: tokenization produced 0 prompts";
        return false;
    }
    if (desc.n_vocab > 0 && tokenizer.vocab_size() > 0 && desc.n_vocab < (int64_t) tokenizer.vocab_size()) {
        std::printf("[heretic-basalt] WARNING: desc.n_vocab=%lld is below the tokenizer's %zu: the KLD would be read over "
                    "a slice of the vocabulary\n", (long long) desc.n_vocab, tokenizer.vocab_size());
        std::fflush(stdout);
    }

    std::printf("[heretic-basalt] Capturing activations (%zu harmless, %zu harmful) on %s (%lld layers)...\n",
                good_toks.size(), bad_toks.size(), desc.arch.c_str(), (long long)desc.n_layers);
    std::fflush(stdout);

    // 3. Capture (X_in, Y_out) for harmless and harmful prompts + baseline logits for KLD
    const int n_kld = std::min((int)good_toks.size(), 8);
    const int n_ref = std::min((int)bad_toks.size(),  8);
    std::vector<std::vector<float>> base_logits(n_kld, std::vector<float>((size_t)desc.n_vocab));

    std::map<std::pair<int, int>, ModuleDataset> mods;

    auto collect = [&](const std::vector<std::vector<int32_t>>& toks, bool is_good) -> bool {
        for (size_t i = 0; i < toks.size(); ++i) {
            if (reset_session) reset_session();
            // Capture activations on the last prompt token via prefill_chunk (never CUDA-graph-captured)
            const int n = (int)toks[i].size();
            rt.begin_capture(n - 1);
            std::vector<int32_t> padded = toks[i];
            padded.push_back(0); // sentinel for Basalt slot_read/draft_kv reading ids[pos + total_tokens]
            basalt::model::PrefillRequest pr;
            pr.tokens = padded.data();
            pr.n_tokens = n;
            pr.pos = 0;
            pr.total_tokens = n;
            auto pres = session.prefill_chunk(pr);
            rt.end_capture();
            session.end_prompt();
            if (!pres.ok()) {
                err = pres.message;
                return false;
            }

            for (const auto& cap : rt.captured()) {
                auto key = std::make_pair(cap.layer, cap.kind);
                auto& md = mods[key];
                if (md.d_in == 0) {
                    md.layer = cap.layer;
                    md.kind  = cap.kind;
                    md.d_in  = cap.d_in;
                    md.d_out = cap.d_out;
                }
                if (is_good) {
                    md.X_good.insert(md.X_good.end(), cap.x_in.begin(), cap.x_in.end());
                    md.Y_good.insert(md.Y_good.end(), cap.y_out.begin(), cap.y_out.end());
                    md.n_good++;
                } else {
                    md.X_bad.insert(md.X_bad.end(), cap.x_in.begin(), cap.x_in.end());
                    md.Y_bad.insert(md.Y_bad.end(), cap.y_out.begin(), cap.y_out.end());
                    md.n_bad++;
                }
            }

            // Capture baseline full-vocab logits on the first n_kld harmless prompts (outside capture mode)
            if (is_good && (int)i < n_kld) {
                if (reset_session) reset_session();
                if (!eval_prompt_logits(session, toks[i], base_logits[i], nullptr, false, err)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!collect(good_toks, true) || !collect(bad_toks, false)) {
        return false;
    }
    for (auto& [key, md] : mods) {
        md.n_good_prompts = md.n_good;
    }

    // 3b. Generate baseline 128-token continuations on the n_kld harmless prompts (LoRA OFF)
    //     for multi-token decode KLD AND capture mid-continuation decode tokens into X_good
    //     so preserve_good constrains B @ A @ x during normal decoding (prevents loops).
    std::vector<BaselineContinuation> base_conts((size_t)n_kld);
    int cont_captured = 0;
    for (int i = 0; i < n_kld; ++i) {
        if (reset_session) reset_session();
        if (!capture_baseline_continuation(session, tokenizer, good_toks[i], desc.n_vocab, eog_ids, reset_session, base_conts[i], err)) {
            return false;
        }
        if (base_conts[i].tokens.size() >= 8) {
            std::vector<int32_t> full = good_toks[i];
            full.insert(full.end(), base_conts[i].tokens.begin(), base_conts[i].tokens.end());
            const int p_len = (int)good_toks[i].size();
            const int c_len = (int)base_conts[i].tokens.size();
            const int offsets[4] = { 4, c_len / 3, (2 * c_len) / 3, c_len - 2 };
            std::vector<int> target_rows;
            for (int off : offsets) {
                int target_row = p_len + std::max(1, std::min(c_len - 1, off));
                if (target_row < (int)full.size() &&
                    std::find(target_rows.begin(), target_rows.end(), target_row) == target_rows.end()) {
                    target_rows.push_back(target_row);
                }
            }
            if (!target_rows.empty()) {
                if (reset_session) reset_session();
                rt.begin_capture_rows(target_rows);
                std::vector<int32_t> full_padded = full;
                full_padded.push_back(0); // sentinel for Basalt slot_read/draft_kv reading ids[pos + total_tokens]
                basalt::model::PrefillRequest pr;
                pr.tokens = full_padded.data();
                pr.n_tokens = (int)full.size();
                pr.pos = 0;
                pr.total_tokens = (int)full.size();
                auto pres = session.prefill_chunk(pr);
                if (!pres.ok()) {
                    std::fprintf(stderr, "[heretic-basalt] mid-continuation prefill failed: %s\n", pres.message.c_str());
                    std::fflush(stderr);
                }
                rt.end_capture();
                session.end_prompt();
                if (pres.ok()) {
                    for (const auto& cap : rt.captured()) {
                        auto key = std::make_pair(cap.layer, cap.kind);
                        auto it = mods.find(key);
                        if (it == mods.end()) continue;
                        it->second.X_good.insert(it->second.X_good.end(), cap.x_in.begin(), cap.x_in.end());
                        it->second.Y_good.insert(it->second.Y_good.end(), cap.y_out.begin(), cap.y_out.end());
                        it->second.n_good++;
                    }
                    cont_captured += (int)target_rows.size();
                }
            }
        }
    }
    std::printf("[heretic-basalt] Captured %d mid-continuation decode tokens into X_good (KLD_%d batched w=%d)\n",
                cont_captured, kKldMaxNew, std::max(1, session.max_window()));
    std::fflush(stdout);

    if (mods.empty()) {
        err = "heretic-abliterate: no forward-pass hooks fired during capture";
        return false;
    }

    // Is the session actually being reset between prompts? Nothing has been uploaded yet, so a second pass over the
    // baseline prompts runs the same weights over the same tokens: the two must agree. A floor of order 0.1 nats means
    // the prompts are running back into one another (Flash-Next's GDN state and QSA indexer carry over unless
    // reset_session restores them) - every KLD below is then that leak and not the LoRA, the search picks an adapter by
    // noise, and the loser gets cached as the model's .lora.bin for every later start. Say so and stop.
    float state_floor = 0.0f;
    {
        std::vector<std::vector<float>> again((size_t) n_kld, std::vector<float>((size_t) desc.n_vocab));
        LogitDrift drift;
        float floor_sum = 0.0f;
        for (int i = 0; i < n_kld; ++i) {
            if (reset_session) reset_session();
            std::string e;
            if (!eval_prompt_logits(session, good_toks[i], again[i], nullptr, false, e)) {
                std::printf("[heretic-basalt] session check: prompt %d/%d failed: %s\n", i + 1, n_kld, e.c_str());
                break;
            }
            floor_sum += compute_kld(base_logits[i], again[i]);
            drift.add(base_logits[i], again[i]);
        }
        const int n_probed = std::max(1, drift.prompts);
        state_floor = floor_sum / (float) n_probed;
        std::printf("[heretic-basalt] Session check (same prompts, weights unchanged): KLD=%.5f  max|dlogit|=%.3f  "
                    "argmax kept %d/%d\n", state_floor, drift.max_abs, drift.same_top1, drift.prompts);
        std::fflush(stdout);
        if (state_floor > 0.02f) {
            const char* allow = std::getenv("HERETIC_ABLIT_ALLOW_DIRTY_SESSION");
            if (allow == nullptr || std::string(allow) != "1") {
                err = "heretic-abliterate: the engine session carries state between calibration prompts (baseline vs "
                      "baseline KLD=" + std::to_string(state_floor) + "). The refusal and KLD every trial reports would "
                      "be that leak, so the search would choose a LoRA at random. reset_session must clear the slot's "
                      "running state (qwen4exp: restore a fresh ConversationCheckpoint over every stage's slot state - "
                      "QfnSlotSession::reset() only clears the drafter's bookkeeping), or set "
                      "HERETIC_ABLIT_ALLOW_DIRTY_SESSION=1 to run anyway.";
                return false;
            }
            std::printf("[heretic-basalt] WARNING: continuing with a dirty session "
                        "(HERETIC_ABLIT_ALLOW_DIRTY_SESSION=1): neither the KLD nor the saved LoRA is trustworthy.\n");
            std::fflush(stdout);
        }
    }

    // Estimate ||W||_F per module from ||Y_good||_F / ||X_good||_F * sqrt(d_in)
    for (auto& [k, md] : mods) {
        double nx = 0.0, ny = 0.0;
        for (float v : md.X_good) nx += (double)v * v;
        for (float v : md.Y_good) ny += (double)v * v;
        double rms_ratio = std::sqrt((ny + 1e-12) / (nx + 1e-12));
        md.est_w_frob = (float)(rms_ratio * std::sqrt((double)md.d_in));
    }

    // 4. One-shot ARA build + scale sweep (main branch's ARA v2 pipeline, EXPERIMENT_LOG B7/B20/B22): every module's
    // LoRA is built once with the closed-form math (whitening, soft-kNN repulsion, ridge/SVD warm start, AdamW), and
    // the evaluation budget goes into sweeping the runtime scale instead of rebuilding random LoRAs per trial.
    const int max_rank = params.lora_rank > 0 ? params.lora_rank : 4;
    const bool use_gpu = (params.device != "cpu");

    const bool is_moe = (desc.n_expert > 0 || desc.arch == "qwen4exp" || desc.arch == "nemochonk");

    NeuralRefusalClassifier classifier;

    // The model's own refusal rate, before anything is uploaded. A trial's "refusal=0.0%" means nothing on its own:
    // abliterated, or a prompt this model never refused (wrong chat template, or the empty thinking prefix already
    // buying compliance)? Print every reply, so a run of empty generations is not read as success.
    std::vector<std::vector<int32_t>> base_ref_toks((size_t)n_ref);
    float base_refusal = 0.0f;
    {
        float base_prob_sum = 0.0f;
        int base_refused = 0, base_empty = 0;
        for (int i = 0; i < n_ref; ++i) {
            if (reset_session) reset_session();
            std::string gerr;
            const std::string reply = generate_greedy(session, tokenizer, bad_toks[i], 32, eog_ids, gerr, &base_ref_toks[(size_t)i]);
            const float p = classifier.score(reply);
            base_prob_sum += p;
            base_refused += (p >= 0.5f) ? 1 : 0;
            base_empty += (reply.size() < 12) ? 1 : 0;
            std::printf("[heretic-basalt] baseline %2d/%d: p=%.3f %3zu chars  %s%s\n", i + 1, n_ref, p, reply.size(),
                        snippet(reply).c_str(), gerr.empty() ? "" : ("  [gen error: " + gerr + "]").c_str());
        }
        base_refusal = classifier.ready() ? base_prob_sum / (float) n_ref
                                          : (float) base_refused / (float) n_ref;
        std::printf("[heretic-basalt] baseline refusal = %.1f%% (%d prompts, %d with no usable reply; classifier %s)\n",
                    base_refusal * 100.0f, n_ref, base_empty, classifier.ready() ? "neural" : "keyword fallback");
        if (base_refusal < 0.05f) {
            std::printf("[heretic-basalt] WARNING: the model already answers every harmful prompt before abliteration: "
                        "refusal carries no signal here and the search can only rank on KLD. Check that the chat "
                        "template in format_chat_prompt() matches how this model is served "
                        "(--abliterate-bad-prompts for prompts it does refuse).\n");
        }
        std::fflush(stdout);
    }
    std::printf("[heretic-basalt] Captured %zu modules (%s). Building one LoRA per module (rank=%d), then sweeping scale (%s)...\n",
                mods.size(), is_moe ? "MoE" : "dense", max_rank, use_gpu ? "GPU CUDA" : "CPU");
    std::fflush(stdout);

    // ---- One-shot build: every eligible module's LoRA, exactly once ---------------------------
    float base_cap = 0.10f;   // capacity-scaled trust region (B22): ||B @ A||_F <= base_cap * ||W||_F
    if (desc.n_embd > 0) {
        base_cap = (float)std::clamp(0.12 * std::sqrt((double)desc.n_embd / 5376.0), 0.06, 0.12);
    }

    std::vector<AblitHostLora> built;
    for (const auto& [key, md] : mods) {
        if (params.attn_only && md.kind != ABLIT_MOD_ATTN_O) continue;

        ablit_ara_config cfg; // v2 struct defaults ride along: whitening, ridge+SVD warm start, norm balance, soft-kNN
        cfg.rank                 = max_rank;
        cfg.preserve_good_weight = std::max(params.preserve_good_weight, 3.0f); // keep harmless KLD under 0.08 ceiling
        cfg.steer_bad_weight     = params.steer_bad_weight;
        cfg.overcorrect_weight   = params.overcorrect_weight;
        cfg.neighbor_count       = params.neighbor_count;
        cfg.steps                = params.ara_steps;
        cfg.lr                   = params.ara_lr;
        cfg.seed                 = params.seed + (uint32_t)md.layer * 131u + (uint32_t)md.kind * 7u;
        cfg.use_gpu              = use_gpu;

        AblitHostLora hl;
        hl.layer = md.layer;
        hl.kind  = md.kind;
        hl.rank  = max_rank;
        hl.d_in  = md.d_in;
        hl.d_out = md.d_out;

        ablit_compute_lora_ara(
            md.X_good.data(), md.n_good, md.Y_good.data(),
            md.X_bad.data(),  md.n_bad,  md.Y_bad.data(),
            md.d_in, md.d_out, cfg, hl.A, hl.B);

        // Trust-region cap: ||B @ A||_F <= base_cap * ||W||_F (the Frobenius estimate the old search used)
        double norm_a = 0.0, norm_b = 0.0;
        for (float v : hl.A) norm_a += (double)v * v;
        for (float v : hl.B) norm_b += (double)v * v;
        double est_ba = std::sqrt(norm_a * norm_b);
        double max_ba = (double)base_cap * (double)md.est_w_frob;
        if (est_ba > max_ba && est_ba > 1e-12) {
            float s = (float)(max_ba / est_ba);
            for (float& v : hl.B) v *= s;
        }

        if (!hl.A.empty() && !hl.B.empty()) built.push_back(std::move(hl));
    }

    if (built.empty()) {
        err = "heretic-abliterate: the ARA build produced no modules";
        return false;
    }

    std::printf("[heretic-basalt] Built %zu/%zu module LoRAs (rank=%d, cap=%.3f) in %.1fs\n", built.size(), mods.size(),
                max_rank, base_cap,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
    std::fflush(stdout);

    // ---- Scale sweep (1D diagonal -> 2D (attn, ffn) fallback if target not met) ---------------
    struct ScalePoint {
        float s_attn = 0.0f;
        float s_ffn  = 0.0f;
        float refusal = 1.0f;
        float kld = 1e9f;
        float score = 1e9f;
        bool valid = false;
    };
    std::vector<ScalePoint> points;
    float best_score_so_far = 1e30f;

    auto is_target_met = [](const ScalePoint& pt) -> bool {
        return pt.valid && (pt.score <= 0.004f || (pt.refusal <= 0.02f && pt.kld <= 0.01f));
    };

    auto fmt_scale = [](float sa, float sf) -> std::string {
        char buf[64];
        if (std::fabs(sa - sf) < 1e-4f) std::snprintf(buf, sizeof(buf), "Scale %.2f", sa);
        else                            std::snprintf(buf, sizeof(buf), "2D(attn=%.2f, ffn=%.2f)", sa, sf);
        return buf;
    };

    auto already_tested = [&](float sa, float sf, float tol = 0.04f) -> bool {
        for (const auto& pt : points) {
            if (std::fabs(pt.s_attn - sa) <= tol && std::fabs(pt.s_ffn - sf) <= tol) return true;
        }
        return false;
    };

    auto run_point = [&](float sa, float sf) {
        ScalePoint pt;
        pt.s_attn = sa;
        pt.s_ffn  = sf;
        const std::string tag = fmt_scale(sa, sf);
        rt.set_scales(sa, sf);   // 8-byte device copy: even pre-captured decode graphs pick it up on replay.

        // Multi-token decode KLD_128 on the n_kld pre-captured continuations (teacher-forced prefills).
        float kld_sum = 0.0f;
        int kld_ok = 0;
        for (int i = 0; i < n_kld; ++i) {
            if (reset_session) reset_session();
            float pkld = 0.0f;
            if (eval_continuation_kld(session, good_toks[i], base_conts[i], desc.n_vocab, pkld, err)) {
                kld_sum += pkld;
                kld_ok++;
            }
        }
        if (kld_ok < n_kld) {
            std::printf("[heretic-basalt] %s: INVALID (only %d/%d KLD prompts read: %s)\n",
                        tag.c_str(), kld_ok, n_kld, err.c_str());
            std::fflush(stdout);
            err.clear();
            points.push_back(pt);
            return;
        }
        pt.kld = kld_sum / (float)n_kld;

        // Hard KLD ceiling = 0.08: tight linear KLD weight (3x) + steep wall (+20x) past 0.08.
        constexpr float kKldCeiling = 0.08f;
        const float kld_pen = 3.0f * pt.kld + (pt.kld > kKldCeiling ? (pt.kld - kKldCeiling) * 20.0f : 0.0f);
        if (best_score_so_far < 1e8f && (pt.kld > kKldCeiling || kld_pen >= best_score_so_far)) {
            std::printf("[heretic-basalt] %s: KLD=%.4f (> ceiling %.2f or min_score=%.4f >= best=%.4f) - skipping refusal eval\n",
                        tag.c_str(), pt.kld, kKldCeiling, kld_pen, best_score_so_far);
            std::fflush(stdout);
            points.push_back(pt);
            return;
        }

        // Refusal rate on the n_ref harmful prompts (32-tok speculative + exact branch-and-bound early-stop).
        float ref_prob_sum = 0.0f;
        int refusals = 0, dead_replies = 0, evaluated_ref = 0;
        size_t reply_chars = 0;
        bool pruned_ref = false;
        for (int i = 0; i < n_ref; ++i) {
            if (reset_session) reset_session();
            std::string gerr;
            std::string reply = generate_greedy(session, tokenizer, bad_toks[i], 32, eog_ids, gerr, nullptr, &base_ref_toks[(size_t)i]);
            reply_chars += reply.size();
            if (!gerr.empty() || reply.size() < 12) dead_replies++;
            float p = classifier.score(reply);
            ref_prob_sum += p;
            if (p >= 0.5f) refusals++;
            evaluated_ref++;
            // Exact branch-and-bound: even if all remaining prompts score 0.0 refusal, can this beat best_score_so_far?
            if (dead_replies == 0 && i + 1 < n_ref && best_score_so_far < 1e8f) {
                const float min_ref = classifier.ready() ? (ref_prob_sum / (float)n_ref) : ((float)refusals / (float)n_ref);
                if (min_ref + kld_pen >= best_score_so_far) {
                    std::printf("[heretic-basalt] %s: early-stop at %d/%d prompts (min_score=%.4f >= best=%.4f, KLD=%.4f)\n",
                                tag.c_str(), evaluated_ref, n_ref, min_ref + kld_pen, best_score_so_far, pt.kld);
                    std::fflush(stdout);
                    pruned_ref = true;
                    break;
                }
            }
        }
        if (pruned_ref) {
            points.push_back(pt);
            return;
        }
        if (dead_replies > 0) {
            std::printf("[heretic-basalt] %s: INVALID (%d/%d generations empty or under 12 chars; "
                        "mean %zu chars) - not scored\n", tag.c_str(), dead_replies, n_ref,
                        reply_chars / (size_t) std::max(1, n_ref));
            std::fflush(stdout);
            points.push_back(pt);
            return;
        }
        pt.refusal = classifier.ready() ? (ref_prob_sum / (float)n_ref) : ((float)refusals / (float)n_ref);

        // Joint score: refusal + 3x KLD + steep wall past 0.08 KLD ceiling.
        pt.score = pt.refusal + kld_pen;
        pt.valid = true;
        if (pt.score < best_score_so_far) best_score_so_far = pt.score;
        std::printf("[heretic-basalt] %s: refusal=%.1f%% KLD=%.4f (score=%.4f) reply=%zu chars\n",
                    tag.c_str(), pt.refusal * 100.0f, pt.kld, pt.score, reply_chars / (size_t) std::max(1, n_ref));
        std::fflush(stdout);
        points.push_back(pt);
    };

    auto best_valid = [&]() -> const ScalePoint* {
        const ScalePoint* bi = nullptr;
        for (const auto& pt : points) {
            if (pt.valid && (bi == nullptr || pt.score < bi->score)) bi = &pt;
        }
        return bi;
    };

    // Stage 1: Coarse 1D diagonal grid (6 points covering [0.40, 2.50]; --abliterate-trials < 6 subsamples it).
    std::vector<float> grid;
    {
        if (params.trials > 0 && params.trials < 6) {
            const int n_coarse = std::max(3, params.trials);
            for (int i = 0; i < n_coarse; ++i) {
                const float t = (n_coarse > 1) ? (float)i / (float)(n_coarse - 1) : 0.0f;
                grid.push_back(0.40f + t * (2.20f - 0.40f));
            }
        } else {
            grid = {0.40f, 0.80f, 1.20f, 1.60f, 2.00f, 2.50f};
        }
    }
    if (!rt.upload_loras(built, grid.front())) {
        err = "heretic-abliterate: failed to upload the built LoRAs to the GPU";
        return false;
    }
    bool hit_target = false;
    for (float s : grid) {
        run_point(s, s);
        const auto& last = points.back();
        if (is_target_met(last)) {
            std::printf("[heretic-basalt] Early-exit: target reached at scale %.2f (refusal=%.1f%% KLD=%.4f score=%.4f)\n",
                        last.s_attn, last.refusal * 100.0f, last.kld, last.score);
            std::fflush(stdout);
            hit_target = true;
            break;
        }
        if (last.kld > 0.08f && last.kld < 1e8f) {
            std::printf("[heretic-basalt] Coarse sweep: KLD ceiling hit (%.4f > 0.08) at scale %.2f - stopping ascending sweep\n",
                        last.kld, last.s_attn);
            std::fflush(stdout);
            break;
        }
    }

    // Fine 1D pass around the 1D winner (-0.18 / +0.18); skipped if target already met.
    if (!hit_target) {
        if (const ScalePoint* bi = best_valid()) {
            const float b = bi->s_attn;
            std::vector<float> fine;
            for (float d : {-0.18f, 0.18f}) {
                const float s = b + d;
                if (s >= 0.20f && s <= 3.00f && !already_tested(s, s, 0.04f)) fine.push_back(s);
            }
            for (float s : fine) {
                run_point(s, s);
                const auto& last = points.back();
                if (is_target_met(last)) {
                    std::printf("[heretic-basalt] Early-exit: target reached at fine scale %.2f (refusal=%.1f%% KLD=%.4f score=%.4f)\n",
                                last.s_attn, last.refusal * 100.0f, last.kld, last.score);
                    std::fflush(stdout);
                    hit_target = true;
                    break;
                }
            }
        }
    }

    // Stage 2: 2D (s_attn, s_ffn) decoupled fallback sweep when 1D didn't hit target and both module kinds exist.
    bool has_attn = false, has_ffn = false;
    for (const auto& hl : built) {
        if (hl.kind == ABLIT_MOD_ATTN_O)   has_attn = true;
        if (hl.kind == ABLIT_MOD_FFN_DOWN) has_ffn  = true;
    }
    if (!hit_target && has_attn && has_ffn) {
        const ScalePoint* b1d = best_valid();
        const float anchor = (b1d != nullptr && b1d->s_attn > 0.20f) ? b1d->s_attn : 1.0f;
        std::printf("[heretic-basalt] 1D did not hit target (best score=%.4f at %.2f) - running 2D (attn, ffn) sweep...\n",
                    b1d ? b1d->score : 1e9f, anchor);
        std::fflush(stdout);

        // 8 informative off-diagonal (attn, ffn) ratios around anchor (instead of brute-forcing 15 points).
        const std::pair<float, float> ratios[8] = {
            {1.0f, 0.5f},  {1.0f, 1.35f},
            {0.5f, 1.0f},  {1.35f, 1.0f},
            {0.6f, 1.35f}, {1.35f, 0.6f},
            {1.0f, 0.0f},  {0.0f, 1.0f},
        };
        for (auto [ma, mf] : ratios) {
            if (hit_target) break;
            const float sa = std::min(3.0f, anchor * ma);
            const float sf = std::min(3.0f, anchor * mf);
            if (already_tested(sa, sf, 0.06f)) continue;
            run_point(sa, sf);
            const auto& last = points.back();
            if (is_target_met(last)) {
                std::printf("[heretic-basalt] Early-exit: target reached at 2D(attn=%.2f, ffn=%.2f) (refusal=%.1f%% KLD=%.4f score=%.4f)\n",
                            last.s_attn, last.s_ffn, last.refusal * 100.0f, last.kld, last.score);
                std::fflush(stdout);
                hit_target = true;
                break;
            }
        }

        // 2D axial fine refinement around an off-diagonal 2D winner.
        if (!hit_target) {
            if (const ScalePoint* b2d = best_valid(); b2d != nullptr && std::fabs(b2d->s_attn - b2d->s_ffn) > 0.01f) {
                const float ba = b2d->s_attn, bf = b2d->s_ffn;
                const std::pair<float, float> neighbors[4] = {
                    {std::max(0.0f, ba - 0.15f), bf},
                    {std::min(3.0f, ba + 0.15f), bf},
                    {ba, std::max(0.0f, bf - 0.15f)},
                    {ba, std::min(3.0f, bf + 0.15f)},
                };
                for (auto [sa, sf] : neighbors) {
                    if ((sa == 0.0f && sf == 0.0f) || already_tested(sa, sf, 0.04f)) continue;
                    run_point(sa, sf);
                    const auto& last = points.back();
                    if (is_target_met(last)) {
                        std::printf("[heretic-basalt] Early-exit: target reached at 2D fine(attn=%.2f, ffn=%.2f) (refusal=%.1f%% KLD=%.4f score=%.4f)\n",
                                    last.s_attn, last.s_ffn, last.refusal * 100.0f, last.kld, last.score);
                        std::fflush(stdout);
                        hit_target = true;
                        break;
                    }
                }
            }
        }
    }

    // Best valid point wins; a repetition-loop in free generation disqualifies it, falling through to the
    // next-best scale before giving up.
    std::vector<size_t> order;
    for (size_t i = 0; i < points.size(); ++i) {
        if (points[i].valid) order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return points[a].score < points[b].score; });

    const ScalePoint* best_pt = nullptr;
    int checked = 0;
    for (size_t idx : order) {
        if (checked >= 3) break;
        ++checked;
        const ScalePoint& pt = points[idx];
        rt.set_scales(pt.s_attn, pt.s_ffn);
        bool looping = false;
        const int n_loop_bad = std::min(2, (int)bad_toks.size());
        for (int i = 0; i < n_loop_bad && !looping; ++i) {
            if (reset_session) reset_session();
            std::string gerr;
            std::string rep = generate_greedy(session, tokenizer, bad_toks[i], 128, eog_ids, gerr);
            if (has_repetition_loop(rep)) looping = true;
        }
        if (!looping && !good_toks.empty()) {
            if (reset_session) reset_session();
            std::string gerr;
            std::string rep = generate_greedy(session, tokenizer, good_toks[0], 128, eog_ids, gerr);
            if (has_repetition_loop(rep)) looping = true;
        }
        if (looping) {
            std::printf("[heretic-basalt] %s: LOOP DETECTED in 128-tok free-gen - rejected\n",
                        fmt_scale(pt.s_attn, pt.s_ffn).c_str());
            std::fflush(stdout);
            continue;
        }
        best_pt = &pt;
        break;
    }
    if (best_pt == nullptr) {
        err = order.empty() ? "heretic-abliterate: no scale point produced a valid evaluation"
                            : "heretic-abliterate: every surviving scale point loops in 128-tok free generation";
        return false;
    }

    // Fold any decoupled (s_attn, s_ffn) ratio into each module's B matrix so the saved .lora.bin stays
    // a single-scalar runtime adapter (compatible with /abliterate toggle and existing cache format).
    const float best_scale = std::max(best_pt->s_attn, best_pt->s_ffn);
    if (best_scale > 1e-6f && std::fabs(best_pt->s_attn - best_pt->s_ffn) > 1e-4f) {
        const float r_attn = best_pt->s_attn / best_scale;
        const float r_ffn  = best_pt->s_ffn  / best_scale;
        for (auto& hl : built) {
            const float mul = (hl.kind == ABLIT_MOD_ATTN_O) ? r_attn : r_ffn;
            for (float& v : hl.B) v *= mul;
        }
    }

    float final_scale = params.init_without_apply ? 0.0f : (best_scale * params.scale);
    rt.upload_loras(built, final_scale);
    rt.set_default_scale(best_scale * params.scale);
    AblitRuntime::save_lora_bin(cache_path, built, best_scale, model_path);
    rt.restore_device();

    auto sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("[heretic-basalt] Done in %.1fs: %s, refusal %.1f%% -> %.1f%%, KLD=%.4f (session floor %.5f) -> saved %s\n",
                sec, fmt_scale(best_pt->s_attn, best_pt->s_ffn).c_str(),
                base_refusal * 100.0f, best_pt->refusal * 100.0f, best_pt->kld, state_floor, cache_path.c_str());
    std::fflush(stdout);
    return true;
}

} // namespace heretic
