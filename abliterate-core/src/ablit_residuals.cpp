#include "ablit_residuals.h"

#include "chat.h"
#include "common.h"
#include "ggml-backend.h"
#include "log.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

struct ablit_ara_cb_state {
    int n_layer = 0;
    int layer_start = 0;
    int layer_end   = 0;
    bool attn_only  = false;
    bool is_bad     = false;

    std::vector<int64_t> last_token_indices;
    std::vector<float>   scratch;
    ablit_ara_activations * acts = nullptr;
};

static bool parse_layer_suffix(const char * name, const char * prefix, int & out_il) {
    const size_t plen = std::strlen(prefix);
    if (std::strncmp(name, prefix, plen) != 0) return false;
    try {
        out_il = std::stoi(name + plen);
        return true;
    } catch (...) {
        return false;
    }
}

static bool ablit_ara_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<ablit_ara_cb_state *>(user_data);

    int il = -1;
    bool is_attn = false;
    bool is_ffn  = false;

    if (parse_layer_suffix(t->name, "kqv_out-", il) ||
        parse_layer_suffix(t->name, "final_output-", il)) {
        is_attn = true;
    } else if (!st->attn_only && (
               parse_layer_suffix(t->name, "ffn_geglu-", il) ||
               parse_layer_suffix(t->name, "ffn_geglu_erf-", il) ||
               parse_layer_suffix(t->name, "ffn_swiglu-", il) ||
               parse_layer_suffix(t->name, "ffn_swiglu_limited-", il) ||
               parse_layer_suffix(t->name, "ffn_swiglu_oai-", il) ||
               parse_layer_suffix(t->name, "ffn_reglu-", il) ||
               parse_layer_suffix(t->name, "ffn_gate_par-", il) ||
               parse_layer_suffix(t->name, "ffn_gelu-", il) ||
               parse_layer_suffix(t->name, "ffn_gelu_erf-", il) ||
               parse_layer_suffix(t->name, "ffn_silu-", il) ||
               parse_layer_suffix(t->name, "ffn_relu-", il) ||
               parse_layer_suffix(t->name, "ffn_act-", il))) {
        is_ffn = true;
    } else {
        return !ask; // don't request callback for unrelated tensors
    }

    if (il < st->layer_start || il > st->layer_end || il < 0 || il >= st->n_layer) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32) {
        return true;
    }

    const int64_t d_in = t->ne[0];
    const int64_t n_tok = t->ne[1];
    if (d_in <= 0 || n_tok <= 0) return true;

    auto & mod = is_attn ? st->acts->attn_in[il] : st->acts->ffn_in[il];
    if (mod.d_in == 0) {
        mod.d_in = d_in;
    } else if (mod.d_in != d_in) {
        return true;
    }

    if ((int64_t) st->scratch.size() < d_in) {
        st->scratch.resize((size_t) d_in);
    }

    auto & dst = st->is_bad ? mod.X_bad : mod.X_good;
    auto & cnt = st->is_bad ? mod.n_bad : mod.n_good;

    for (int64_t tok_idx : st->last_token_indices) {
        if (tok_idx < 0 || tok_idx >= n_tok) continue;
        const size_t offset = (size_t) tok_idx * (size_t) d_in * sizeof(float);
        ggml_backend_tensor_get(t, st->scratch.data(), offset, (size_t) d_in * sizeof(float));
        dst.insert(dst.end(), st->scratch.begin(), st->scratch.begin() + d_in);
        cnt += 1;
    }
    return true;
}

struct tokenized_prompt {
    std::vector<llama_token> toks;
    size_t asst_start = 0; // 0 = no assistant prefix (capture last token only)
};

static tokenized_prompt tokenize_prompt_with_template(
        const llama_model * model,
        const common_chat_templates * tmpls,
        const std::string & prompt) {
    // Support optional "USER_PROMPT ||| ASSISTANT_PREFIX" for mid-generation style steering (e.g. deslop)
    std::string user_part = prompt;
    std::string asst_prefix;
    const size_t sep = prompt.find(" ||| ");
    if (sep != std::string::npos) {
        user_part   = prompt.substr(0, sep);
        asst_prefix = prompt.substr(sep + 5);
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
            if (!rendered.empty()) {
                formatted = std::move(rendered);
            }
        } catch (...) {
            formatted = user_part;
        }
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);

    tokenized_prompt out;
    out.toks = common_tokenize(vocab, formatted, add_bos, true);
    if (!asst_prefix.empty()) {
        out.asst_start = out.toks.size();
        auto asst_toks = common_tokenize(vocab, asst_prefix, false, true);
        out.toks.insert(out.toks.end(), asst_toks.begin(), asst_toks.end());
    }
    return out;
}

bool ablit_collect_ara_activations(
        llama_model * model,
        const common_abliteration_params & params,
        const std::vector<std::string> & good_prompts,
        const std::vector<std::string> & bad_prompts,
        int layer_start,
        int layer_end,
        ablit_ara_activations & out_acts) {
    if (!model || good_prompts.empty() || bad_prompts.empty()) {
        return false;
    }

    const int n_layer = llama_model_n_layer(model);
    const size_t n_pairs = std::min({
        good_prompts.size(),
        bad_prompts.size(),
        (size_t) std::max(1, params.max_prompts)
    });

    auto tmpls = common_chat_templates_init(model, "");

    std::vector<tokenized_prompt> good_toks(n_pairs), bad_toks(n_pairs);
    size_t max_len = 32;
    for (size_t i = 0; i < n_pairs; ++i) {
        good_toks[i] = tokenize_prompt_with_template(model, tmpls.get(), good_prompts[i]);
        bad_toks[i]  = tokenize_prompt_with_template(model, tmpls.get(), bad_prompts[i]);
        if (good_toks[i].toks.size() > 512) good_toks[i].toks.resize(512);
        if (bad_toks[i].toks.size()  > 512) bad_toks[i].toks.resize(512);
        max_len = std::max({max_len, good_toks[i].toks.size(), bad_toks[i].toks.size()});
    }

    // Precompute aligned change-site token positions for each (good, bad) pair.
    // For surgical edits, capturing the token right before each divergence focuses
    // the residual contrast on the actual slop-vs-clean decision instead of fixed endpoints.
    std::vector<std::vector<size_t>> good_cap_pos(n_pairs), bad_cap_pos(n_pairs);
    const size_t max_sites_per_pair = 3; // <=3 positions/pair keeps host RAM <= ~28 GB on 512x31B
    for (size_t i = 0; i < n_pairs; ++i) {
        const auto & g = good_toks[i].toks;
        const auto & b = bad_toks[i].toks;
        const size_t gs = good_toks[i].asst_start;
        const size_t bs = bad_toks[i].asst_start;
        if (gs > 0 && gs < g.size() && bs > 0 && bs < b.size()) {
            size_t pg = gs, pb = bs;
            while (pg < g.size() && pb < b.size() && good_cap_pos[i].size() < max_sites_per_pair) {
                if (g[pg] == b[pb]) {
                    ++pg;
                    ++pb;
                    continue;
                }
                // Resync after the edited span using a 3-token anchor within a 48-token window.
                // IMPORTANT: Do NOT capture pg-1 / pb-1! Before the first edit, the causal prefix
                // is identical so h_good[pg-1] == h_bad[pb-1] (zero contrast). Instead, capture
                // the divergent token (pg / pb) and the first resync token after the edit
                // (pg+dg / pb+db), where the residual stream has fully encoded the slop vs clean span.
                bool synced = false;
                const size_t win = 48;
                size_t best_dg = 0, best_db = 0;
                for (size_t dist = 1; dist <= win && !synced; ++dist) {
                    for (size_t dg = 0; dg <= dist && !synced; ++dg) {
                        const size_t db = dist - dg;
                        if (pg + dg + 2 < g.size() && pb + db + 2 < b.size() &&
                            g[pg + dg]     == b[pb + db] &&
                            g[pg + dg + 1] == b[pb + db + 1] &&
                            g[pg + dg + 2] == b[pb + db + 2]) {
                            best_dg = dg;
                            best_db = db;
                            synced = true;
                        }
                    }
                }
                if (synced) {
                    // Capture the first token after the edited span (same anchor token, different causal span)
                    good_cap_pos[i].push_back(pg + best_dg);
                    bad_cap_pos[i].push_back(pb + best_db);
                    pg += best_dg + 3;
                    pb += best_db + 3;
                } else {
                    // Unsynced tail edit: capture a token inside the divergent span
                    good_cap_pos[i].push_back(std::min(pg + 2, g.size() - 1));
                    bad_cap_pos[i].push_back(std::min(pb + 2, b.size() - 1));
                    break;
                }
            }
        }
    }

    const int max_bp_for_vram = std::max(1, (int) (2048 / std::max((size_t) 64, max_len + 8)));
    const int batch_prompts = std::max(1, std::min({params.batch_size, (int) n_pairs, max_bp_for_vram}));
    const int n_ctx_needed  = std::max(512, (int) (batch_prompts * (max_len + 8)));

    out_acts.attn_in.assign((size_t) n_layer, ablit_module_io{});
    out_acts.ffn_in.assign((size_t) n_layer, ablit_module_io{});

    ablit_ara_cb_state st;
    st.n_layer     = n_layer;
    st.layer_start = layer_start;
    st.layer_end   = layer_end;
    st.attn_only   = params.attn_only;
    st.acts        = &out_acts;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) n_ctx_needed;
    cparams.n_batch         = (uint32_t) n_ctx_needed;
    cparams.n_ubatch        = std::min((uint32_t) 512, (uint32_t) n_ctx_needed);
    cparams.n_seq_max       = (uint32_t) batch_prompts;
    cparams.type_k          = GGML_TYPE_Q8_0;
    cparams.type_v          = GGML_TYPE_Q8_0;
    cparams.cb_eval         = ablit_ara_cb_eval;
    cparams.cb_eval_user_data = &st;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        LOG_ERR("%s: failed to create temporary ARA calibration context\n", __func__);
        return false;
    }

    auto eval_batch = [&](const std::vector<tokenized_prompt> & toks, size_t start, size_t end, bool is_bad) -> bool {
        llama_memory_clear(llama_get_memory(ctx), true);
        st.is_bad = is_bad;
        st.last_token_indices.clear();

        int32_t total_tokens = 0;
        for (size_t i = start; i < end; ++i) total_tokens += (int32_t) toks[i].toks.size();
        if (total_tokens == 0) return true;

        llama_batch batch = llama_batch_init(total_tokens, 0, 1);
        int32_t seq_id = 0;
        for (size_t i = start; i < end; ++i) {
            const auto & seq = toks[i].toks;
            const int32_t seq_offset = batch.n_tokens;
            for (size_t p = 0; p < seq.size(); ++p) {
                const bool is_last_overall = (i + 1 == end && p + 1 == seq.size());
                const int32_t k = batch.n_tokens;
                batch.token[k]     = seq[p];
                batch.pos[k]       = (llama_pos) p;
                batch.n_seq_id[k]  = 1;
                batch.seq_id[k][0] = seq_id;
                batch.logits[k]    = is_last_overall ? 1 : 0;
                batch.n_tokens++;
            }
            const auto & cap_pos = is_bad ? bad_cap_pos[i] : good_cap_pos[i];
            if (!cap_pos.empty()) {
                for (size_t pos : cap_pos) {
                    st.last_token_indices.push_back(seq_offset + (int32_t) pos);
                }
            } else if (toks[i].asst_start > 0 && toks[i].asst_start < seq.size()) {
                // Fallback: capture up to 2 evenly-spaced token positions inside the assistant prefix
                const size_t lo = toks[i].asst_start - 1;
                const size_t hi = seq.size() - 1;
                const size_t span = hi - lo;
                const size_t n_samples = std::min((size_t) 2, span + 1);
                for (size_t s = 0; s < n_samples; ++s) {
                    const size_t pos = lo + (n_samples > 1 ? (s * span) / (n_samples - 1) : 0);
                    st.last_token_indices.push_back(seq_offset + (int32_t) pos);
                }
            } else {
                st.last_token_indices.push_back(batch.n_tokens - 1);
            }
            seq_id++;
        }

        const int ret = llama_decode(ctx, batch);
        llama_batch_free(batch);
        return ret == 0;
    };

    for (size_t start = 0; start < n_pairs; start += (size_t) batch_prompts) {
        const size_t end = std::min(n_pairs, start + (size_t) batch_prompts);
        if (!eval_batch(good_toks, start, end, false) || !eval_batch(bad_toks, start, end, true)) {
            llama_free(ctx);
            return false;
        }
    }

    llama_free(ctx);
    LOG_INF("%s: captured ARA module inputs for %zu prompt pairs across layers %d..%d\n",
            __func__, n_pairs, layer_start, layer_end);
    return true;
}
