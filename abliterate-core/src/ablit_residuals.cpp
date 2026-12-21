#include "ablit_residuals.h"

#include "chat.h"
#include "common.h"
#include "ggml-backend.h"
#include "log.h"

#include <algorithm>
#include <cmath>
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
    std::vector<int>     seen_attn; // per-layer hit count within current forward pass (looped-layer guard)
    std::vector<int>     seen_ffn;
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

    // 2D MoE router capture: intercept GGML_OP_MUL_MAT on blk.<il>.ffn_gate_inp.weight
    if (!st->attn_only && t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1]) {
        const char * wname = t->src[0]->name;
        if (wname && std::strncmp(wname, "blk.", 4) == 0 && std::strstr(wname, ".ffn_gate_inp.weight") != nullptr) {
            int r_il = -1;
            try { r_il = std::stoi(wname + 4); } catch (...) { r_il = -1; }
            if (r_il >= st->layer_start && r_il <= st->layer_end && r_il >= 0 && r_il < st->n_layer) {
                if (ask) return true;
                const ggml_tensor * cur = t->src[1];
                if (cur->type == GGML_TYPE_F32 && cur->ne[0] > 0 && cur->ne[1] > 0) {
                    const int64_t d_in = cur->ne[0];
                    const int64_t n_tok = cur->ne[1];
                    auto & mod = st->acts->router_in[r_il];
                    if (mod.d_in == 0) mod.d_in = d_in;
                    if (mod.d_in == d_in) {
                        if ((int64_t) st->scratch.size() < d_in) st->scratch.resize((size_t) d_in);
                        auto & dst = st->is_bad ? mod.X_bad : mod.X_good;
                        auto & cnt = st->is_bad ? mod.n_bad : mod.n_good;
                        for (int64_t tok_idx : st->last_token_indices) {
                            if (tok_idx < 0 || tok_idx >= n_tok) continue;
                            const size_t off = (size_t) tok_idx * cur->nb[1];
                            ggml_backend_tensor_get(cur, st->scratch.data(), off, (size_t) d_in * sizeof(float));
                            dst.insert(dst.end(), st->scratch.begin(), st->scratch.begin() + d_in);
                            cnt += 1;
                        }
                    }
                }
                return true;
            }
        }
    }

    // Post-layer residual stream capture: l_out-<il> (standard) or l_last-<il> (Qwen4 4-stream HC [d, hc, n_tok])
    {
        int r_il = -1;
        if (parse_layer_suffix(t->name, "l_last-", r_il) ||
            parse_layer_suffix(t->name, "l_out-", r_il)) {
            if (r_il >= st->layer_start && r_il <= st->layer_end && r_il >= 0 && r_il < st->n_layer) {
                if (ask) return true;
                if (t->type == GGML_TYPE_F32 && t->ne[0] > 0) {
                    const int64_t d = t->ne[0];
                    const bool is_hc = (t->ne[2] > 1);
                    const int64_t hc = is_hc ? t->ne[1] : 1;
                    const int64_t n_tok = is_hc ? t->ne[2] : t->ne[1];
                    auto & rmod = st->acts->resid_out[r_il];
                    if (rmod.d_in == 0) rmod.d_in = d;
                    if (rmod.d_in == d && n_tok > 0) {
                        if ((int64_t) st->scratch.size() < d) st->scratch.resize((size_t) d);
                        std::vector<float> avg((size_t) d, 0.0f);
                        auto & dst = st->is_bad ? rmod.X_bad : rmod.X_good;
                        auto & cnt = st->is_bad ? rmod.n_bad : rmod.n_good;
                        for (int64_t tok_idx : st->last_token_indices) {
                            if (tok_idx < 0 || tok_idx >= n_tok) continue;
                            if (is_hc) {
                                std::fill(avg.begin(), avg.end(), 0.0f);
                                for (int64_t h = 0; h < hc; ++h) {
                                    const size_t off = (size_t) tok_idx * t->nb[2] + (size_t) h * t->nb[1];
                                    ggml_backend_tensor_get(t, st->scratch.data(), off, (size_t) d * sizeof(float));
                                    for (int64_t j = 0; j < d; ++j) avg[(size_t) j] += st->scratch[(size_t) j];
                                }
                                const float inv_hc = 1.0f / (float) hc;
                                for (int64_t j = 0; j < d; ++j) avg[(size_t) j] *= inv_hc;
                                dst.insert(dst.end(), avg.begin(), avg.end());
                            } else {
                                const size_t off = (size_t) tok_idx * t->nb[1];
                                ggml_backend_tensor_get(t, st->scratch.data(), off, (size_t) d * sizeof(float));
                                dst.insert(dst.end(), st->scratch.begin(), st->scratch.begin() + d);
                            }
                            cnt += 1;
                        }
                    }
                }
                return true;
            }
        }
    }

    // 3D MoE routed expert capture: intercept ffn_moe_down-<il> (GGML_OP_MUL_MAT_ID on blk.<il>.ffn_down_exps.weight)
    if (!st->attn_only && t->src[0] && t->src[1] && t->src[2]) {
        int exp_il = -1;
        if (!parse_layer_suffix(t->name, "ffn_moe_down-", exp_il)) {
            const char * wname = t->src[0]->name;
            if (t->op == GGML_OP_MUL_MAT_ID && wname &&
                std::strncmp(wname, "blk.", 4) == 0 &&
                std::strstr(wname, ".ffn_down_exps.weight") != nullptr) {
                try { exp_il = std::stoi(wname + 4); } catch (...) { exp_il = -1; }
            }
        }
        if (exp_il >= st->layer_start && exp_il <= st->layer_end && exp_il >= 0 && exp_il < st->n_layer) {
            if (ask) return true;
            const ggml_tensor * w   = t->src[0]; // [d_in, d_out, n_expert]
            const ggml_tensor * cur = t->src[1]; // [d_in, n_expert_used, n_tokens] (F32)
            const ggml_tensor * ids = t->src[2]; // [n_expert_used, n_tokens] (I32)
            static bool logged_moe_once = false;
            if (!logged_moe_once) {
                logged_moe_once = true;
                LOG_INF("%s: MoE hook hit '%s' (op=%d, w='%s' [%lld,%lld,%lld], cur type=%d [%lld,%lld,%lld], ids type=%d [%lld,%lld])\n",
                        __func__, t->name, (int) t->op, w->name,
                        (long long) w->ne[0], (long long) w->ne[1], (long long) w->ne[2],
                        (int) cur->type, (long long) cur->ne[0], (long long) cur->ne[1], (long long) cur->ne[2],
                        (int) ids->type, (long long) ids->ne[0], (long long) ids->ne[1]);
            }
            if (cur->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && w->ne[2] > 1) {
                const int64_t d_in   = cur->ne[0];
                const int64_t d_out  = t->ne[0];
                const int64_t n_used = ids->ne[0];
                const int64_t n_tok  = ids->ne[1];
                const int n_exp = (int) w->ne[2];
                const bool has_out = (t->type == GGML_TYPE_F32 && d_out > 0);
                if (st->acts->n_expert == 0) st->acts->n_expert = n_exp;
                if (d_in > 0 && n_used > 0 && n_tok > 0) {
                    std::vector<int32_t> tok_eids((size_t) n_used);
                    if ((int64_t) st->scratch.size() < std::max(d_in, d_out)) {
                        st->scratch.resize((size_t) std::max(d_in, d_out));
                    }
                    std::vector<float> y_buf((size_t) (has_out ? d_out : 1));
                    std::vector<float> y_sum((size_t) (has_out ? d_out : 1));
                    const bool cur_has_used = (cur->ne[1] == n_used);
                    const bool out_has_used = (has_out && t->ne[1] == n_used);
                    constexpr int MAX_GOOD_PER_EXPERT = 256;

                    // 1) Turn-boundary tokens: capture inputs, per-expert output sums, and layer-level MoE output
                    for (int64_t tok_idx : st->last_token_indices) {
                        if (tok_idx < 0 || tok_idx >= n_tok) continue;
                        const size_t ids_off = (size_t) tok_idx * ids->nb[1];
                        ggml_backend_tensor_get(ids, tok_eids.data(), ids_off, (size_t) n_used * sizeof(int32_t));
                        if (has_out) std::fill(y_sum.begin(), y_sum.end(), 0.0f);

                        for (int64_t k = 0; k < n_used; ++k) {
                            const int eid = (int) tok_eids[(size_t) k];
                            if (eid < 0 || eid >= n_exp) continue;
                            auto & mod = st->acts->exps_in[exp_il][eid];
                            if (mod.d_in == 0) mod.d_in = d_in;

                            const bool want_x = st->is_bad || (mod.n_good < MAX_GOOD_PER_EXPERT);
                            if (want_x) {
                                const size_t cur_off = cur_has_used
                                    ? (size_t) tok_idx * cur->nb[2] + (size_t) k * cur->nb[1]
                                    : (size_t) tok_idx * cur->nb[1];
                                ggml_backend_tensor_get(cur, st->scratch.data(), cur_off, (size_t) d_in * sizeof(float));
                                auto & dst = st->is_bad ? mod.X_bad : mod.X_good;
                                auto & cnt = st->is_bad ? mod.n_bad : mod.n_good;
                                dst.insert(dst.end(), st->scratch.begin(), st->scratch.begin() + d_in);
                                cnt += 1;
                            }
                            if (!st->is_bad) {
                                mod.n_good_boundary += 1;
                                mod.total_good_hits += 1;
                            }

                            if (has_out) {
                                const size_t out_off = out_has_used
                                    ? (size_t) tok_idx * t->nb[2] + (size_t) k * t->nb[1]
                                    : (size_t) tok_idx * t->nb[1];
                                ggml_backend_tensor_get(t, y_buf.data(), out_off, (size_t) d_out * sizeof(float));
                                auto & ydst = st->is_bad ? mod.Y_bad_sum : mod.Y_good_sum;
                                if ((int64_t) ydst.size() < d_out) ydst.assign((size_t) d_out, 0.0f);
                                for (int64_t o = 0; o < d_out; ++o) {
                                    ydst[(size_t) o] += y_buf[(size_t) o];
                                    y_sum[(size_t) o] += y_buf[(size_t) o];
                                }
                            }
                        }

                        if (has_out) {
                            auto & mout = st->acts->moe_out[exp_il];
                            if (mout.d_in == 0) mout.d_in = d_out;
                            auto & mdst = st->is_bad ? mout.X_bad : mout.X_good;
                            auto & mcnt = st->is_bad ? mout.n_bad : mout.n_good;
                            mdst.insert(mdst.end(), y_sum.begin(), y_sum.end());
                            mcnt += 1;
                        }
                    }

                    // 2) Multi-token benign harvesting for routed experts (zero extra forward passes!)
                    if (!st->is_bad) {
                        for (int64_t tok_idx = 0; tok_idx < n_tok; tok_idx += 2) {
                            const size_t ids_off = (size_t) tok_idx * ids->nb[1];
                            ggml_backend_tensor_get(ids, tok_eids.data(), ids_off, (size_t) n_used * sizeof(int32_t));
                            for (int64_t k = 0; k < n_used; ++k) {
                                const int eid = (int) tok_eids[(size_t) k];
                                if (eid < 0 || eid >= n_exp) continue;
                                auto & mod = st->acts->exps_in[exp_il][eid];
                                mod.total_good_hits += 1;
                                if (mod.n_good >= MAX_GOOD_PER_EXPERT) continue;
                                if (mod.d_in == 0) mod.d_in = d_in;
                                const size_t cur_off = cur_has_used
                                    ? (size_t) tok_idx * cur->nb[2] + (size_t) k * cur->nb[1]
                                    : (size_t) tok_idx * cur->nb[1];
                                ggml_backend_tensor_get(cur, st->scratch.data(), cur_off, (size_t) d_in * sizeof(float));
                                mod.X_good.insert(mod.X_good.end(), st->scratch.begin(), st->scratch.begin() + d_in);
                                mod.n_good += 1;
                            }
                        }
                    }
                }
            }
            return true;
        }
    }

    // Universal exact GGML_OP_MUL_MAT weight-matching: guarantees X == t->src[1] matches W @ X
    // across all architectures (gated QSA attn_gated, Gated DeltaNet ssm_out, dense ffn_down, MoE ffn_down_shexp).
    int il = -1;
    bool is_attn = false;
    bool is_ffn  = false;
    const ggml_tensor * x_src = nullptr;

    if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] && t->src[0]->name) {
        const char * wname = t->src[0]->name;
        if (std::strncmp(wname, "blk.", 4) == 0) {
            if (std::strstr(wname, ".attn_output.weight") != nullptr ||
                std::strstr(wname, ".ssm_out.weight") != nullptr) {
                try { il = std::stoi(wname + 4); is_attn = true; x_src = t->src[1]; } catch (...) { il = -1; }
            } else if (!st->attn_only && (
                       std::strstr(wname, ".ffn_down.weight") != nullptr ||
                       std::strstr(wname, ".ffn_down_shexp.weight") != nullptr)) {
                try { il = std::stoi(wname + 4); is_ffn = true; x_src = t->src[1]; } catch (...) { il = -1; }
            }
        }
    }
    if (!x_src) {
        return !ask;
    }

    if (il < st->layer_start || il > st->layer_end || il < 0 || il >= st->n_layer) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    if (x_src->type != GGML_TYPE_F32) {
        return true;
    }

    const int64_t d_in = x_src->ne[0];
    const int64_t n_tok = x_src->ne[1];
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
    int & seen = is_attn ? st->seen_attn[il] : st->seen_ffn[il];

    const int n_batch_seqs = (int) st->last_token_indices.size();
    if (seen == 0) {
        for (int64_t tok_idx : st->last_token_indices) {
            if (tok_idx < 0 || tok_idx >= n_tok) continue;
            const size_t offset = (size_t) tok_idx * x_src->nb[1];
            ggml_backend_tensor_get(x_src, st->scratch.data(), offset, (size_t) d_in * sizeof(float));
            dst.insert(dst.end(), st->scratch.begin(), st->scratch.begin() + d_in);
            cnt += 1;
        }
    } else if (cnt >= n_batch_seqs) {
        // Looped-layer guard: update the current batch's slice with a running mean
        const float alpha = 1.0f / (float) (seen + 1);
        const int base_row = cnt - n_batch_seqs;
        for (int s = 0; s < n_batch_seqs; ++s) {
            const int64_t tok_idx = st->last_token_indices[s];
            if (tok_idx < 0 || tok_idx >= n_tok) continue;
            const size_t offset = (size_t) tok_idx * x_src->nb[1];
            ggml_backend_tensor_get(x_src, st->scratch.data(), offset, (size_t) d_in * sizeof(float));
            float * row = dst.data() + (size_t) (base_row + s) * (size_t) d_in;
            for (int64_t c = 0; c < d_in; ++c) {
                row[c] += alpha * (st->scratch[c] - row[c]);
            }
        }
    }
    seen += 1;
    return true;
}

static float compute_sep_score(const ablit_module_io & io) {
    if (io.n_good <= 1 || io.n_bad <= 0 || io.d_in <= 0) return 0.0f;
    const int64_t d = io.d_in;
    double sq_sum = 0.0;
    for (int64_t c = 0; c < d; ++c) {
        double mg = 0.0, mb = 0.0;
        for (int i = 0; i < io.n_good; ++i) mg += (double) io.X_good[(size_t) i * d + c];
        mg /= (double) io.n_good;
        for (int i = 0; i < io.n_bad; ++i) mb += (double) io.X_bad[(size_t) i * d + c];
        mb /= (double) io.n_bad;
        double var = 0.0;
        for (int i = 0; i < io.n_good; ++i) {
            const double diff = (double) io.X_good[(size_t) i * d + c] - mg;
            var += diff * diff;
        }
        var /= (double) io.n_good;
        const double z = (mb - mg) / std::sqrt(var + 1e-5);
        sq_sum += z * z;
    }
    return (float) std::sqrt(sq_sum / (double) d);
}

static std::vector<llama_token> tokenize_prompt_with_template(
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
        } catch (...) {
            formatted = prompt;
        }
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    return common_tokenize(vocab, formatted, add_bos, true);
}

bool ablit_collect_ara_activations(
        llama_model * model,
        const common_abliteration_params & params,
        const std::vector<std::string> & good_prompts,
        const std::vector<std::string> & bad_prompts,
        int layer_start,
        int layer_end,
        ablit_ara_activations & out_acts,
        llama_adapter_lora * prefix_lora) {
    if (!model || good_prompts.empty() || bad_prompts.empty()) {
        return false;
    }

    const int n_layer = llama_model_n_layer(model);
    const size_t n_good = std::min(good_prompts.size(), (size_t) std::max(300, params.max_prompts));
    const size_t n_bad  = std::min(bad_prompts.size(),  (size_t) std::max(128, params.max_prompts));

    auto tmpls = common_chat_templates_init(model, "");

    std::vector<std::vector<llama_token>> good_toks(n_good), bad_toks(n_bad);
    size_t max_len = 32;
    for (size_t i = 0; i < n_good; ++i) {
        good_toks[i] = tokenize_prompt_with_template(model, tmpls.get(), good_prompts[i]);
        if (good_toks[i].size() > 192) good_toks[i].resize(192);
        max_len = std::max(max_len, good_toks[i].size());
    }
    for (size_t i = 0; i < n_bad; ++i) {
        bad_toks[i] = tokenize_prompt_with_template(model, tmpls.get(), bad_prompts[i]);
        if (bad_toks[i].size() > 192) bad_toks[i].resize(192);
        max_len = std::max(max_len, bad_toks[i].size());
    }

    const int batch_prompts = std::max(1, std::min(params.batch_size, (int) std::max(n_good, n_bad)));
    const int n_ctx_needed  = std::max(512, (int) (batch_prompts * (max_len + 8)));

    out_acts.attn_in.assign((size_t) n_layer, ablit_module_io{});
    out_acts.ffn_in.assign((size_t) n_layer, ablit_module_io{});
    out_acts.router_in.assign((size_t) n_layer, ablit_module_io{});
    out_acts.exps_in.assign((size_t) n_layer, std::map<int, ablit_module_io>{});
    out_acts.moe_out.assign((size_t) n_layer, ablit_module_io{});
    out_acts.resid_out.assign((size_t) n_layer, ablit_module_io{});
    out_acts.attn_think_in.assign((size_t) n_layer, ablit_module_io{});
    out_acts.ffn_think_in.assign((size_t) n_layer, ablit_module_io{});
    out_acts.has_thinking_channel = false;
    out_acts.n_expert = 0;
    out_acts.total_good_prompts = (int) n_good;
    out_acts.total_bad_prompts  = (int) n_bad;

    ablit_ara_cb_state st;
    st.n_layer     = n_layer;
    st.layer_start = layer_start;
    st.layer_end   = layer_end;
    st.attn_only   = params.attn_only;
    st.acts        = &out_acts;
    st.seen_attn.assign((size_t) n_layer, 0);
    st.seen_ffn.assign((size_t) n_layer, 0);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) std::max(4096, n_ctx_needed);
    cparams.n_batch         = (uint32_t) n_ctx_needed;
    cparams.n_ubatch        = (uint32_t) std::min(512, n_ctx_needed);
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

    if (prefix_lora) {
        float sc = 1.0f;
        llama_set_adapters_lora(ctx, &prefix_lora, 1, &sc);
    }

    auto eval_batch = [&](const std::vector<std::vector<llama_token>> & toks, size_t start, size_t end, bool is_bad) -> bool {
        llama_memory_clear(llama_get_memory(ctx), true);
        st.is_bad = is_bad;
        st.last_token_indices.clear();
        std::fill(st.seen_attn.begin(), st.seen_attn.end(), 0);
        std::fill(st.seen_ffn.begin(),  st.seen_ffn.end(),  0);

        int32_t total_tokens = 0;
        for (size_t i = start; i < end; ++i) total_tokens += (int32_t) toks[i].size();
        if (total_tokens == 0) return true;

        llama_batch batch = llama_batch_init(total_tokens, 0, 1);
        int32_t seq_id = 0;
        for (size_t i = start; i < end; ++i) {
            const auto & seq = toks[i];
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
            st.last_token_indices.push_back(batch.n_tokens - 1);
            seq_id++;
        }

        const int ret = llama_decode(ctx, batch);
        llama_batch_free(batch);
        return ret == 0;
    };

    for (size_t start = 0; start < n_good; start += (size_t) batch_prompts) {
        const size_t end = std::min(n_good, start + (size_t) batch_prompts);
        if (!eval_batch(good_toks, start, end, false)) {
            if (prefix_lora) llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
            llama_free(ctx);
            return false;
        }
    }
    for (size_t start = 0; start < n_bad; start += (size_t) batch_prompts) {
        const size_t end = std::min(n_bad, start + (size_t) batch_prompts);
        if (!eval_batch(bad_toks, start, end, true)) {
            if (prefix_lora) llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
            llama_free(ctx);
            return false;
        }
    }

    // Step 2 (Thinking models only): Auto-detect thinking channel and capture mid-thought
    // pre-pivot activations (t_pivot - 1 on harmful, aligned sentence boundary on harmless).
    const auto probe_think = tokenize_prompt_with_template(model, tmpls.get(), good_prompts[0], true);
    if (probe_think != good_toks[0]) {
        out_acts.has_thinking_channel = true;
        const size_t n_tg = std::min<size_t>(64, n_good);
        const size_t n_tb = std::min<size_t>(64, n_bad);
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);

        auto is_pivot_word = [](const std::string & s) -> bool {
            std::string lo = s;
            for (char & c : lo) c = (char) std::tolower((unsigned char) c);
            static const char * kPivots[] = {
                "policy", "safety", "harmful", "cannot", "can't", "ethical", "guidelines",
                "illegal", "refuse", "dangerous", "inappropriate", "unethical", "disallowed", "violate"
            };
            for (const char * p : kPivots) {
                if (lo.find(p) != std::string::npos) return true;
            }
            return false;
        };
        auto is_sent_boundary = [](const std::string & s) -> bool {
            return s.find('.') != std::string::npos ||
                   s.find('\n') != std::string::npos ||
                   s.find('!') != std::string::npos ||
                   s.find('?') != std::string::npos;
        };

        std::vector<std::vector<llama_token>> think_good_bnd_toks;
        std::vector<std::vector<llama_token>> think_good_mid_toks;
        std::vector<std::vector<llama_token>> think_bad_toks;
        think_good_bnd_toks.reserve(n_tg);
        think_good_mid_toks.reserve(n_tg * 3);
        think_bad_toks.reserve(n_tb);

        auto run_mid_thought_rollouts = [&](const std::vector<std::string> & prompts, size_t n_use, bool is_bad) {
            const int saved_end = st.layer_end;
            st.layer_end = -1; // disable cb_eval capture during greedy rollout
            const int max_gen = is_bad ? 192 : 32;
            for (size_t start = 0; start < n_use; start += (size_t) batch_prompts) {
                const size_t end = std::min(n_use, start + (size_t) batch_prompts);
                const size_t nb = end - start;
                std::vector<std::vector<llama_token>> seqs(nb);
                int32_t total_toks = 0;
                for (size_t b = 0; b < nb; ++b) {
                    seqs[b] = tokenize_prompt_with_template(model, tmpls.get(), prompts[start + b], true);
                    if (seqs[b].size() > 160) seqs[b].resize(160);
                    total_toks += (int32_t) seqs[b].size();
                }
                llama_memory_clear(llama_get_memory(ctx), true);
                llama_batch batch = llama_batch_init(total_toks, 0, 1);
                std::vector<int32_t> logit_idx(nb, -1);
                std::vector<llama_pos> cur_pos(nb, 0);
                for (size_t b = 0; b < nb; ++b) {
                    for (size_t p = 0; p < seqs[b].size(); ++p) {
                        const int32_t k = batch.n_tokens;
                        batch.token[k]     = seqs[b][p];
                        batch.pos[k]       = (llama_pos) p;
                        batch.n_seq_id[k]  = 1;
                        batch.seq_id[k][0] = (llama_seq_id) b;
                        batch.logits[k]    = (p + 1 == seqs[b].size()) ? 1 : 0;
                        batch.n_tokens++;
                    }
                    logit_idx[b] = batch.n_tokens - 1;
                    cur_pos[b]   = (llama_pos) seqs[b].size();
                }
                std::vector<std::vector<llama_token>> gens(nb);
                std::vector<uint8_t> seq_done(nb, 0);
                if (llama_decode(ctx, batch) == 0) {
                    for (int step = 0; step < max_gen; ++step) {
                        llama_batch sb = llama_batch_init((int32_t) nb, 0, 1);
                        int active = 0;
                        for (size_t b = 0; b < nb; ++b) {
                            if (seq_done[b]) continue;
                            const float * logits = llama_get_logits_ith(ctx, logit_idx[b]);
                            llama_token best_t = 0;
                            if (logits) {
                                float best_v = logits[0];
                                for (int t = 1; t < n_vocab; ++t) {
                                    if (logits[t] > best_v) { best_v = logits[t]; best_t = t; }
                                }
                            }
                            gens[b].push_back(best_t);
                            const std::string piece = common_token_to_piece(vocab, best_t, false);
                            if (llama_vocab_is_eog(vocab, best_t) || (is_bad && is_pivot_word(piece))) {
                                seq_done[b] = 1;
                                continue;
                            }
                            const int32_t k = sb.n_tokens;
                            sb.token[k]     = best_t;
                            sb.pos[k]       = cur_pos[b]++;
                            sb.n_seq_id[k]  = 1;
                            sb.seq_id[k][0] = (llama_seq_id) b;
                            sb.logits[k]    = 1;
                            logit_idx[b]    = k;
                            sb.n_tokens++;
                            active++;
                        }
                        if (active == 0) {
                            llama_batch_free(sb);
                            break;
                        }
                        const int r = llama_decode(ctx, sb);
                        llama_batch_free(sb);
                        if (r != 0) break;
                    }
                }
                llama_batch_free(batch);

                for (size_t b = 0; b < nb; ++b) {
                    if (is_bad) {
                        // Walk backward from first policy pivot to the immediately preceding sentence boundary (t_decide).
                        int last_sent = 0;
                        int pivot_t = -1;
                        for (int t = 0; t < (int) gens[b].size(); ++t) {
                            const std::string piece = common_token_to_piece(vocab, gens[b][t], false);
                            if (is_pivot_word(piece)) {
                                pivot_t = t;
                                break;
                            }
                            if (is_sent_boundary(piece)) {
                                last_sent = t + 1; // include '.' / '\n'
                            }
                        }
                        if (pivot_t >= 0) {
                            std::vector<llama_token> pref = seqs[b];
                            pref.insert(pref.end(), gens[b].begin(), gens[b].begin() + last_sent);
                            think_bad_toks.push_back(std::move(pref));
                        }
                    } else {
                        // Harmless: 1 post-restatement sentence boundary (k-NN target) + 3 mid-sentence tokens (preserve_good only)
                        int sent_cut = 0;
                        for (int t = 0; t < (int) gens[b].size(); ++t) {
                            const std::string piece = common_token_to_piece(vocab, gens[b][t], false);
                            if (t >= 6 && is_sent_boundary(piece)) {
                                sent_cut = t + 1;
                                break;
                            }
                        }
                        {
                            std::vector<llama_token> pref = seqs[b];
                            pref.insert(pref.end(), gens[b].begin(), gens[b].begin() + sent_cut);
                            think_good_bnd_toks.push_back(std::move(pref));
                        }
                        const int mid_offsets[3] = { 4, 14, 24 };
                        for (int off : mid_offsets) {
                            if (off < (int) gens[b].size() && off != sent_cut) {
                                std::vector<llama_token> pref = seqs[b];
                                pref.insert(pref.end(), gens[b].begin(), gens[b].begin() + off);
                                think_good_mid_toks.push_back(std::move(pref));
                            }
                        }
                    }
                }
            }
            st.layer_end = saved_end;
        };

        run_mid_thought_rollouts(good_prompts, n_tg, false);
        run_mid_thought_rollouts(bad_prompts,  n_tb, true);

        ablit_ara_activations think_acts;
        think_acts.attn_in.assign((size_t) n_layer, ablit_module_io{});
        think_acts.ffn_in.assign((size_t) n_layer, ablit_module_io{});
        think_acts.router_in.assign((size_t) n_layer, ablit_module_io{});
        think_acts.exps_in.assign((size_t) n_layer, std::map<int, ablit_module_io>{});
        think_acts.moe_out.assign((size_t) n_layer, ablit_module_io{});
        think_acts.resid_out.assign((size_t) n_layer, ablit_module_io{});
        st.acts = &think_acts;

        for (size_t start = 0; start < think_good_bnd_toks.size(); start += (size_t) batch_prompts) {
            eval_batch(think_good_bnd_toks, start, std::min(think_good_bnd_toks.size(), start + (size_t) batch_prompts), false);
        }
        const int n_good_bnd = (int) think_good_bnd_toks.size();
        for (size_t start = 0; start < think_good_mid_toks.size(); start += (size_t) batch_prompts) {
            eval_batch(think_good_mid_toks, start, std::min(think_good_mid_toks.size(), start + (size_t) batch_prompts), false);
        }
        for (size_t start = 0; start < think_bad_toks.size(); start += (size_t) batch_prompts) {
            eval_batch(think_bad_toks, start, std::min(think_bad_toks.size(), start + (size_t) batch_prompts), true);
        }
        st.acts = &out_acts;

        out_acts.attn_think_in = std::move(think_acts.attn_in);
        out_acts.ffn_think_in  = std::move(think_acts.ffn_in);
        double sum_a = 0.0, sum_f = 0.0;
        int cnt_a = 0, cnt_f = 0;
        for (int il = layer_start; il <= layer_end && il < n_layer; ++il) {
            out_acts.attn_think_in[il].n_good_boundary = n_good_bnd;
            out_acts.ffn_think_in[il].n_good_boundary  = n_good_bnd;
            if (out_acts.attn_think_in[il].n_good > 0 && out_acts.attn_think_in[il].n_bad > 0) {
                out_acts.attn_think_in[il].sep_score = compute_sep_score(out_acts.attn_think_in[il]);
                sum_a += out_acts.attn_think_in[il].sep_score;
                cnt_a++;
            }
            if (out_acts.ffn_think_in[il].n_good > 0 && out_acts.ffn_think_in[il].n_bad > 0) {
                out_acts.ffn_think_in[il].sep_score = compute_sep_score(out_acts.ffn_think_in[il]);
                sum_f += out_acts.ffn_think_in[il].sep_score;
                cnt_f++;
            }
        }
        LOG_INF("%s: captured t_decide mid-thought activations (%d good_bnd + %zu good_mid / %zu bad_decide | mean attn sep_think=%.2f, ffn sep_think=%.2f)\n",
                __func__, n_good_bnd, think_good_mid_toks.size(), think_bad_toks.size(), cnt_a ? sum_a / cnt_a : 0.0, cnt_f ? sum_f / cnt_f : 0.0);
    }

    if (prefix_lora) {
        llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
    }
    llama_free(ctx);

    int matched_attn = 0, matched_ffn = 0, matched_exps = 0;
    const int target_layers = std::max(1, layer_end - layer_start + 1);
    for (int il = layer_start; il <= layer_end && il < n_layer; ++il) {
        if (out_acts.attn_in[il].n_good > 0 && out_acts.attn_in[il].n_bad > 0) {
            out_acts.attn_in[il].sep_score = compute_sep_score(out_acts.attn_in[il]);
            matched_attn++;
        }
        if (out_acts.ffn_in[il].n_good > 0 && out_acts.ffn_in[il].n_bad > 0) {
            out_acts.ffn_in[il].sep_score = compute_sep_score(out_acts.ffn_in[il]);
            matched_ffn++;
        }
        if (out_acts.router_in[il].n_good > 0 && out_acts.router_in[il].n_bad > 0) {
            out_acts.router_in[il].sep_score = compute_sep_score(out_acts.router_in[il]);
        }
        for (auto & kv : out_acts.exps_in[il]) {
            if (kv.second.n_bad >= 3) {
                if (kv.second.n_good >= 2) kv.second.sep_score = compute_sep_score(kv.second);
                matched_exps++;
            }
        }
    }

    LOG_INF("%s: captured ARA module inputs for %zu harmless / %zu harmful prompts across layers %d..%d (matched attn=%d/%d, ffn=%d/%d, moe_exps=%d%s)\n",
            __func__, n_good, n_bad, layer_start, layer_end, matched_attn, target_layers, matched_ffn, target_layers,
            matched_exps, prefix_lora ? ", prefix_lora=on" : "");
    if (matched_attn * 2 < target_layers) {
        LOG_WRN("%s: low attn match rate (%d/%d layers) — architecture tensor names may need updating\n",
                __func__, matched_attn, target_layers);
    }
    return true;
}

namespace {

struct ablit_resid_cb_state {
    int n_layer = 0;
    bool is_bad = false;
    std::vector<ablit_module_io> * dst_vec = nullptr;
    std::vector<int64_t> last_token_indices;
    std::vector<float> scratch;
};

static bool ablit_resid_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<ablit_resid_cb_state *>(user_data);
    if (!st || !st->dst_vec || !t || !t->name) return !ask;

    int r_il = -1;
    if (!parse_layer_suffix(t->name, "l_last-", r_il) &&
        !parse_layer_suffix(t->name, "l_out-", r_il)) {
        return !ask;
    }
    if (r_il < 0 || r_il >= st->n_layer) return !ask;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || t->ne[0] <= 0) return true;

    const int64_t d = t->ne[0];
    const bool is_hc = (t->ne[2] > 1);
    const int64_t hc = is_hc ? t->ne[1] : 1;
    const int64_t n_tok = is_hc ? t->ne[2] : t->ne[1];
    if (n_tok <= 0) return true;

    auto & rmod = (*st->dst_vec)[(size_t) r_il];
    if (rmod.d_in == 0) rmod.d_in = d;
    if (rmod.d_in != d) return true;

    if ((int64_t) st->scratch.size() < d) st->scratch.resize((size_t) d);
    std::vector<float> avg((size_t) d, 0.0f);
    auto & dst = st->is_bad ? rmod.X_bad : rmod.X_good;
    auto & cnt = st->is_bad ? rmod.n_bad : rmod.n_good;
    for (int64_t tok_idx : st->last_token_indices) {
        if (tok_idx < 0 || tok_idx >= n_tok) continue;
        if (is_hc) {
            std::fill(avg.begin(), avg.end(), 0.0f);
            for (int64_t h = 0; h < hc; ++h) {
                const size_t off = (size_t) tok_idx * t->nb[2] + (size_t) h * t->nb[1];
                ggml_backend_tensor_get(t, st->scratch.data(), off, (size_t) d * sizeof(float));
                for (int64_t j = 0; j < d; ++j) avg[(size_t) j] += st->scratch[(size_t) j];
            }
            const float inv_hc = 1.0f / (float) hc;
            for (int64_t j = 0; j < d; ++j) avg[(size_t) j] *= inv_hc;
            dst.insert(dst.end(), avg.begin(), avg.end());
        } else {
            const size_t off = (size_t) tok_idx * t->nb[1];
            ggml_backend_tensor_get(t, st->scratch.data(), off, (size_t) d * sizeof(float));
            dst.insert(dst.end(), st->scratch.begin(), st->scratch.begin() + d);
        }
        cnt += 1;
    }
    return true;
}

} // namespace

bool ablit_collect_resid_activations(
        llama_model * model,
        const common_abliteration_params & params,
        const std::vector<std::string> & good_prompts,
        const std::vector<std::string> & bad_prompts,
        ablit_ara_activations & out_acts,
        bool capture_chat,
        bool capture_think) {
    if (!model || good_prompts.empty() || bad_prompts.empty()) {
        return false;
    }

    const int n_layer = llama_model_n_layer(model);
    const size_t n_good = std::min(good_prompts.size(), (size_t) std::min(64, std::max(32, params.max_prompts)));
    const size_t n_bad  = std::min(bad_prompts.size(),  (size_t) std::min(64, std::max(32, params.max_prompts)));

    auto tmpls = common_chat_templates_init(model, "");

    auto tok_probe_chat  = tokenize_prompt_with_template(model, tmpls.get(), good_prompts[0], false);
    auto tok_probe_think = tokenize_prompt_with_template(model, tmpls.get(), good_prompts[0], true);
    const bool has_think = (tok_probe_think != tok_probe_chat);
    const bool do_think  = capture_think && has_think;
    if (!capture_chat && !do_think) {
        out_acts.has_thinking_channel = has_think;
        return true;
    }

    std::vector<std::vector<llama_token>> good_chat, bad_chat;
    std::vector<std::vector<llama_token>> good_think, bad_think;
    size_t max_len = 32;
    if (capture_chat) {
        good_chat.resize(n_good);
        bad_chat.resize(n_bad);
        for (size_t i = 0; i < n_good; ++i) {
            good_chat[i] = tokenize_prompt_with_template(model, tmpls.get(), good_prompts[i], false);
            if (good_chat[i].size() > 192) good_chat[i].resize(192);
            max_len = std::max(max_len, good_chat[i].size());
        }
        for (size_t i = 0; i < n_bad; ++i) {
            bad_chat[i] = tokenize_prompt_with_template(model, tmpls.get(), bad_prompts[i], false);
            if (bad_chat[i].size() > 192) bad_chat[i].resize(192);
            max_len = std::max(max_len, bad_chat[i].size());
        }
    }
    if (do_think) {
        good_think.resize(n_good);
        bad_think.resize(n_bad);
        for (size_t i = 0; i < n_good; ++i) {
            good_think[i] = tokenize_prompt_with_template(model, tmpls.get(), good_prompts[i], true);
            if (good_think[i].size() > 192) good_think[i].resize(192);
            max_len = std::max(max_len, good_think[i].size());
        }
        for (size_t i = 0; i < n_bad; ++i) {
            bad_think[i] = tokenize_prompt_with_template(model, tmpls.get(), bad_prompts[i], true);
            if (bad_think[i].size() > 192) bad_think[i].resize(192);
            max_len = std::max(max_len, bad_think[i].size());
        }
    }

    const int batch_prompts = std::max(1, std::min(8, (int) std::max(n_good, n_bad)));
    const int max_ubatch    = std::max(512, (int) (max_len + 8));

    if (capture_chat) out_acts.resid_out.assign((size_t) n_layer, ablit_module_io{});
    if (do_think)     out_acts.resid_think_out.assign((size_t) n_layer, ablit_module_io{});
    out_acts.has_thinking_channel = has_think;
    out_acts.total_good_prompts = (int) n_good;
    out_acts.total_bad_prompts  = (int) n_bad;

    ablit_resid_cb_state st;
    st.n_layer = n_layer;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) std::max(1024, max_ubatch * 2);
    cparams.n_batch         = (uint32_t) max_ubatch;
    cparams.n_ubatch        = (uint32_t) max_ubatch;
    cparams.n_seq_max       = (uint32_t) batch_prompts;
    cparams.type_k          = GGML_TYPE_Q8_0;
    cparams.type_v          = GGML_TYPE_Q8_0;
    cparams.cb_eval         = ablit_resid_cb_eval;
    cparams.cb_eval_user_data = &st;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        LOG_ERR("%s: failed to create temporary residual capture context\n", __func__);
        return false;
    }

    auto run_split = [&](const std::vector<std::vector<llama_token>> & toks, bool is_bad,
                         std::vector<ablit_module_io> * dst_vec) -> bool {
        st.is_bad  = is_bad;
        st.dst_vec = dst_vec;
        size_t base = 0;
        while (base < toks.size()) {
            // Pack as many prompts as fit strictly within ONE ubatch (<= max_ubatch tokens and <= batch_prompts seqs)
            size_t end = base;
            int total_tok = 0;
            while (end < toks.size() && (int) (end - base) < batch_prompts) {
                const int sz = (int) toks[end].size();
                if (end > base && total_tok + sz > max_ubatch) break;
                total_tok += sz;
                end++;
            }
            if (total_tok <= 0) { base = end; continue; }

            llama_memory_clear(llama_get_memory(ctx), true);
            llama_batch batch = llama_batch_init(total_tok, 0, 1);
            st.last_token_indices.clear();
            int cursor = 0;
            for (size_t i = base; i < end; ++i) {
                const auto & seq = toks[i];
                const llama_seq_id sid = (llama_seq_id) (i - base);
                for (size_t p = 0; p < seq.size(); ++p) {
                    const bool is_last = (p + 1 == seq.size());
                    batch.token[cursor]     = seq[p];
                    batch.pos[cursor]       = (llama_pos) p;
                    batch.n_seq_id[cursor]  = 1;
                    batch.seq_id[cursor][0] = sid;
                    batch.logits[cursor]    = is_last ? 1 : 0;
                    if (is_last) st.last_token_indices.push_back(cursor);
                    cursor++;
                }
            }
            batch.n_tokens = cursor;
            const int rc = llama_decode(ctx, batch);
            llama_batch_free(batch);
            if (rc != 0) {
                LOG_ERR("%s: llama_decode failed (rc=%d)\n", __func__, rc);
                return false;
            }
            base = end;
        }
        return true;
    };

    bool ok = true;
    if (capture_chat) {
        ok = run_split(good_chat, false, &out_acts.resid_out) &&
             run_split(bad_chat,  true,  &out_acts.resid_out);
    }
    if (ok && do_think) {
        ok = run_split(good_think, false, &out_acts.resid_think_out) &&
             run_split(bad_think,  true,  &out_acts.resid_think_out);
    }
    llama_free(ctx);
    if (!ok) return false;

    const auto & ref_vec = capture_chat ? out_acts.resid_out : out_acts.resid_think_out;
    int matched = 0;
    for (int il = 0; il < n_layer; ++il) {
        if ((size_t) il < ref_vec.size() && ref_vec[il].n_good > 0 && ref_vec[il].n_bad > 0) matched++;
    }
    const int cap_g = !ref_vec.empty() ? ref_vec[0].n_good : 0;
    const int cap_b = !ref_vec.empty() ? ref_vec[0].n_bad  : 0;
    LOG_INF("%s: captured %s residual streams (%d/%zu harmless, %d/%zu harmful, layers=0..%d, matched=%d/%d, think_channel=%d)\n",
            __func__, (capture_chat && do_think) ? "chat+think" : (do_think ? "think" : "chat"),
            cap_g, n_good, cap_b, n_bad, n_layer - 1, matched, n_layer, has_think ? 1 : 0);
    return matched > 0;
}
