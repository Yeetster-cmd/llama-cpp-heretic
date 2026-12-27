#!/usr/bin/env python3
"""
Plug-and-play semantic patcher for attaching/detaching Heretic abliteration
(PR #4231 residual control vectors + smooth threshold gates + legacy ARA hooks)
onto an unmodified Basalt checkout (Gemma4 + Qwen4/Qwen3.8 + Mistral5 + CLI + Python server).

Usage:
    python3 scripts/attach_basalt.py /path/to/basalt
    python3 scripts/attach_basalt.py /path/to/basalt --check
    python3 scripts/attach_basalt.py /path/to/basalt --detach
"""

import argparse
import sys
from pathlib import Path

MARK_BEGIN = "// [heretic-abliterate begin]"
MARK_END   = "// [heretic-abliterate end]"
PY_BEGIN   = "# [heretic-abliterate begin]"
PY_END     = "# [heretic-abliterate end]"
CM_BEGIN   = "# [heretic-abliterate begin]"
CM_END     = "# [heretic-abliterate end]"


def strip_blocks(text: str, begin: str, end: str) -> str:
    lines = text.splitlines(keepends=True)
    out = []
    skip = False
    for line in lines:
        if begin in line:
            skip = True
            continue
        if skip:
            if end in line:
                skip = False
            continue
        out.append(line)
    return "".join(out)


def insert_after(text: str, anchor: str, snippet: str, begin: str, end: str) -> tuple[str, bool]:
    if begin in text and snippet.strip() in text:
        return text, True
    idx = text.find(anchor)
    if idx < 0:
        return text, False
    pos = idx + len(anchor)
    nl = text.find("\n", pos)
    if nl < 0:
        nl = len(text)
    else:
        nl += 1
    block = f"{begin}\n{snippet.rstrip()}\n{end}\n"
    return text[:nl] + block + text[nl:], True


def insert_before(text: str, anchor: str, snippet: str, begin: str, end: str) -> tuple[str, bool]:
    if begin in text and snippet.strip() in text:
        return text, True
    idx = text.find(anchor)
    if idx < 0:
        return text, False
    line_start = text.rfind("\n", 0, idx) + 1
    block = f"{begin}\n{snippet.rstrip()}\n{end}\n"
    return text[:line_start] + block + text[line_start:], True


def replace_once(text: str, old: str, new: str) -> tuple[str, bool]:
    if new in text:
        return text, True
    if old in text:
        return text.replace(old, new, 1), True
    return text, False


def patch_file(path: Path, ops: list, detach: bool, check: bool) -> bool:
    if not path.exists():
        print(f"  [MISS] {path}")
        return False
    orig = path.read_text(encoding="utf-8")
    ext = path.suffix
    if ext in (".py", ".toml"):            # both comment with '#'
        b, e = PY_BEGIN, PY_END
    elif path.name == "CMakeLists.txt" or ext == ".cmake":
        b, e = CM_BEGIN, CM_END
    else:
        b, e = MARK_BEGIN, MARK_END

    if detach:
        cleaned = strip_blocks(orig, b, e)
        for mode, anchor, snippet in reversed(ops):
            if mode == "replace" and snippet in cleaned:
                cleaned = cleaned.replace(snippet, anchor, 1)
        if not check and cleaned != orig:
            path.write_text(cleaned, encoding="utf-8")
        print(f"  [DETACH] {path.name}")
        return True

    cur = strip_blocks(orig, b, e)
    all_ok = True
    for mode, anchor, snippet in ops:
        if mode == "after":
            cur, ok = insert_after(cur, anchor, snippet, b, e)
        elif mode == "before":
            cur, ok = insert_before(cur, anchor, snippet, b, e)
        elif mode == "replace":
            cur, ok = replace_once(cur, anchor, snippet)
        else:
            ok = False
        if not ok:
            print(f"  [FAIL] {path.name}: anchor not found ({mode}): {anchor[:60]!r}")
            all_ok = False
    if all_ok and not check and cur != orig:
        path.write_text(cur, encoding="utf-8")
    status = "OK" if all_ok else "FAIL"
    print(f"  [{status}] {path.name}")
    return all_ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("basalt_dir", type=Path)
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    root = args.basalt_dir.resolve()
    ok = True

    # 1. CMakeLists.txt & cmake/model_libs.cmake
    ok &= patch_file(root / "CMakeLists.txt", [
        ("after",
         "include(cmake/target_arch.cmake)",
         "include_directories(${CMAKE_SOURCE_DIR}/abliterate-core/include)\nadd_subdirectory(abliterate-core)"),
        ("after",
         "include(${CMAKE_CURRENT_LIST_DIR}/cmake/programs.cmake)",
         "# the targets whose sources call the ablit hooks link the library; PUBLIC so CMake\n"
         "# orders heretic-abliterate after them on every final link line\n"
         "if(TARGET heretic-abliterate)\n"
         "  foreach(_ablit_t serve_shared model_gemma4 model_qwen4exp model_nemochonk model_mistral5 basalt)\n"
         "    if(TARGET ${_ablit_t})\n"
         "      target_link_libraries(${_ablit_t} PUBLIC heretic-abliterate)\n"
         "    endif()\n"
         "  endforeach()\n"
         "endif()"),
    ], args.detach, args.check)

    ok &= patch_file(root / "cmake/model_libs.cmake", [
        ("replace",
         "target_link_libraries(model_gemma4 PUBLIC model engine_session gemma4_kernels",
         "target_link_libraries(model_gemma4 PUBLIC model engine_session adapter_bank gemma4_kernels"),
    ], args.detach, args.check)

    # 1b. data/flags.toml - gen.py writes the engine's parser rows and help, the server's argparse and the config
    # JSON schema from it; without these rows `--abliterate` is an unknown flag to both programs
    ok &= patch_file(root / "data/flags.toml", [
        ("after",
         'eos-ids.doc = {binary = "engine", default = "the pack\'s", text = "The end-of-turn tokens."}',
         'abliterate.flag = {value = "on|off", type = "custom"}\n'
         'abliterate.help = "Heretic runtime abliteration: on activates the adapter at start, off loads it at scale 0 for live toggling"\n'
         'abliterate-trials.flag = {value = "N", type = "i64", min = 1, default = 50}\n'
         'abliterate-trials.help = "coarse scale-sweep points for calibration (grid of {default}; fewer subsamples it)"\n'
         'abliterate-device.flag = {value = "gpu|cpu", type = "custom"}\n'
         'abliterate-device.help = "abliteration optimizer backend: gpu (CUDA/cuBLAS) or cpu"\n'
         'abliterate-lora.flag = {value = "PATH", type = "custom", by_hand = true}\n'
         'abliterate-lora.help = "explicit control-vector cache path (default abliterated-loras/<model>/cv.<hash>.gguf)"\n'
         'abliterate-scale.flag = {value = "FLOAT", type = "f64", default = 1.0}\n'
         'abliterate-scale.help = "runtime abliteration multiplier (default {default})"\n'
         'abliterate-prompts.flag = {value = "N", type = "i64", min = 1, default = 32}\n'
         'abliterate-prompts.help = "contrasting harmless/harmful prompt pairs for calibration (default {default})"\n'
         'abliterate-rank.flag = {value = "N", type = "i64", min = 1, default = 4}\n'
         'abliterate-rank.help = "maximum control-vector rank (default {default})"'),
        ("before",
         "[bench]",
         'abliterate.flag = {value = "on|off", choices = ["on", "off"]}\n'
         'abliterate.help = "Heretic runtime abliteration: on or off (forwarded to the engine as `--abliterate`)"\n'
         'abliterate-trials.flag = {value = "N", type = "int"}\n'
         'abliterate-trials.help = "scale-sweep points forwarded to the engine as `--abliterate-trials`"\n'
         'abliterate-device.help = "abliteration optimizer device forwarded to the engine: gpu or cpu (`--abliterate-device`)"\n'
         'abliterate-lora.flag = {value = "PATH", by_hand = true}\n'
         'abliterate-lora.help = "explicit control-vector cache path forwarded to the engine (`--abliterate-lora`)"\n'
         'abliterate-scale.flag = {value = "FLOAT", type = "float"}\n'
         'abliterate-scale.help = "runtime abliteration scale forwarded to the engine (`--abliterate-scale`)"\n'
         'abliterate-prompts.flag = {value = "N", type = "int"}\n'
         'abliterate-prompts.help = "calibration prompt pairs forwarded to the engine (`--abliterate-prompts`)"\n'
         'abliterate-rank.flag = {value = "N", type = "int"}\n'
         'abliterate-rank.help = "control-vector rank forwarded to the engine (`--abliterate-rank`)"'),
    ], args.detach, args.check)

    # 2. include/basalt/program/options.hpp
    ok &= patch_file(root / "include/basalt/program/options.hpp", [
        ("after",
         "#include <vector>",
         '#include "ablit_params.h"'),
        ("after",
         "bool grammar = false;",
         "    common_abliteration_params abliteration;"),
    ], args.detach, args.check)

    # 3. src/program/cli/arguments.cpp
    ok &= patch_file(root / "src/program/cli/arguments.cpp", [
        ("after",
         '#include "arguments.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         "    case Flag::serve: o.serve = true; break;",
         '    case Flag::abliterate: {\n'
         '        const std::string value = args.next(row.name);\n'
         '        o.abliteration.enabled = true;\n'
         '        o.abliteration.init_without_apply = (value == "off" || value == "0" || value == "false");\n'
         '        heretic::AblitRuntime::instance().set_requested(true);\n'
         '        break;\n'
         '    }\n'
         '    case Flag::abliterate_trials: o.abliteration.trials = (int) v.number; break;\n'
         '    case Flag::abliterate_device: o.abliteration.device = args.next(row.name); break;\n'
         '    case Flag::abliterate_lora: o.abliteration.file = args.next(row.name); break;\n'
         '    case Flag::abliterate_scale: o.abliteration.scale = (float) v.real; break;\n'
         '    case Flag::abliterate_prompts: o.abliteration.max_prompts = (int) v.number; break;\n'
         '    case Flag::abliterate_rank: o.abliteration.lora_rank = (int) v.number; break;'),
    ], args.detach, args.check)

    # 3b. PR #4231 Residual adapter bank + smooth threshold gate CUDA kernel + capture hooks
    ok &= patch_file(root / "include/basalt/adapter/bank.hpp", [
        ("after",
         "    const Factors* host(int place, int adapter) const;",
         "    /// In-place GPU update of a multi-rank (<=4) Residual (mode=project) adapter layer (CUDA-graph-safe).\n"
         "    bool update_residual(int adapter, int layer, int rank, const float* unit_vs, const float* scales, const float* gate_taus = nullptr, const float* gate_inv_betas = nullptr);"),
    ], args.detach, args.check)

    ok &= patch_file(root / "include/basalt/kernels/adapter.hpp", [
        ("after",
         "    int32_t pad = 0;",
         "    float gate_tau[4] = {0.0f, 0.0f, 0.0f, 0.0f};      ///< smooth threshold gate center per rank (0..3)\n"
         "    float gate_inv_beta[4] = {0.0f, 0.0f, 0.0f, 0.0f}; ///< <= 0: ungated (standard LoRA / project)"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/adapter/adapter.cpp", [
        ("after",
         "    for (const Named& n : named) {",
         '        if (n.files.size() == 1 && n.files[0].path == "__heretic_residual__") {\n'
         '            bool any = false;\n'
         '            for (const Place& pl : places.list) {\n'
         '                if (pl.kind == Place::Kind::Residual) {\n'
         '                    dense_slab += detail::slab_aligned((uint64_t) pl.in * 16) + detail::slab_aligned((uint64_t) pl.out * 16);\n'
         '                    any = true;\n'
         '                }\n'
         '            }\n'
         '            if (any) out.rank = std::max(out.rank, 4);\n'
         '            continue;\n'
         '        }'),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/adapter/apply.cpp", [
        ("after",
         '#include "basalt/adapter/apply.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("before",
         "    if (n > 0) ka::window(x, x_num, in, in, dests, n, y_num, rows, {adapter, div, bank.stride()}, {z, rank}, stream);",
         "    if (heretic::AblitRuntime::instance().is_requested() && x_num == Num::F32) {\n"
         "        for (const Step& s : steps) {\n"
         "            const Place& p = bank.places().list[(size_t) s.place];\n"
         "            if (p.kind == Place::Kind::Residual) {\n"
         "                heretic::AblitRuntime::instance().capture_residual_graph_f32(p.layer, static_cast<const float*>(x), rows, p.in, div, stream);\n"
         "            }\n"
         "        }\n"
         "    }"),
        ("after",
         "void chunk(const Bank& bank, int device, int adapter, std::span<const Step> steps, const void* x, Num x_num, Num y_num,\n"
         "           int64_t rows, float* z, void* stream) {",
         "    if (heretic::AblitRuntime::instance().is_capturing_residual() && x_num == Num::F32) {\n"
         "        for (const Step& s : steps) {\n"
         "            const Place& p = bank.places().list[(size_t) s.place];\n"
         "            if (p.kind == Place::Kind::Residual) {\n"
         "                heretic::AblitRuntime::instance().capture_residual_f32(p.layer, static_cast<const float*>(x), (int) rows, p.in, stream);\n"
         "            }\n"
         "        }\n"
         "    }"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/adapter/bank.cpp", [
        ("after",
         '#include "steps.hpp"',
         '#include "ablit_basalt_runtime.h"\n#include <cmath>'),
        ("after",
         "Bank::~Bank() {",
         "    heretic::AblitRuntime::instance().unregister_residual_bank(this);"),
        ("after",
         "    for (const Named& n : named) {",
         '        if (n.files.size() == 1 && n.files[0].path == "__heretic_residual__") {\n'
         '            std::vector<int> res_places;\n'
         '            std::vector<int> res_layers;\n'
         '            int hidden_dim = 0;\n'
         '            for (size_t i = 0; i < places_.list.size(); ++i) {\n'
         '                if (places_.list[i].kind == Place::Kind::Residual) {\n'
         '                    res_places.push_back((int) i);\n'
         '                    res_layers.push_back(places_.list[i].layer);\n'
         '                    hidden_dim = places_.list[i].in;\n'
         '                }\n'
         '            }\n'
         '            if (res_places.empty()) continue; // model has no Residual places; fall back to ARA LoRA\n'
         '            Adapter a;\n'
         '            a.id = 0x4845524554494301ULL;\n'
         '            a.decode_only = false;\n'
         '            a.at.reserve(res_places.size());\n'
         '            for (int pidx : res_places) {\n'
         '                const Place& pl = places_.list[(size_t) pidx];\n'
         '                constexpr int kHereticRank = 4;\n'
         '                Factors f;\n'
         '                f.place = pidx;\n'
         '                f.rank = kHereticRank;\n'
         '                f.scale = 1.0f;\n'
         '                f.type = Num::F32;\n'
         '                f.a.assign((size_t) kHereticRank * (size_t) pl.in * sizeof(float), 0);\n'
         '                f.b.assign((size_t) kHereticRank * (size_t) pl.out * sizeof(float), 0);\n'
         '                ranks_[(size_t) pidx] = std::max(ranks_[(size_t) pidx], kHereticRank);\n'
         '                max_rank_ = std::max(max_rank_, kHereticRank);\n'
         '                a.at.push_back(std::move(f));\n'
         '            }\n'
         '            const int ad_idx = (int) adapters_.size();\n'
         '            names_.push_back(n.name);\n'
         '            adapters_.push_back(std::move(a));\n'
         '            heretic::AblitResidualBankBridge br;\n'
         '            br.bank = this;\n'
         '            br.adapter_idx = ad_idx;\n'
         '            br.adapter_id = 0x4845524554494301ULL;\n'
         '            br.layers = std::move(res_layers);\n'
         '            br.hidden_dim = hidden_dim;\n'
         '            br.max_rank = 4;\n'
         '            br.update_fn = [](void* bk, int ai, int layer, int rank, const float* unit_vs, const float* scales,\n'
         '                              const float* gate_taus, const float* gate_inv_betas) -> bool {\n'
         '                return static_cast<Bank*>(bk)->update_residual(ai, layer, rank, unit_vs, scales, gate_taus, gate_inv_betas);\n'
         '            };\n'
         '            heretic::AblitRuntime::instance().register_residual_bank(br);\n'
         '            continue;\n'
         '        }'),
        ("replace",
         "    return place(card, device, false, 0, 0, err);",
         "    if (!place(card, device, false, 0, 0, err)) return false;\n"
         "    heretic::AblitRuntime::instance().init_residual_capture_buffers(device, 4);\n"
         "    return true;"),
        ("before",
         "}  // namespace basalt::adapter",
         "bool Bank::update_residual(int adapter, int layer, int rank, const float* unit_vs, const float* scales,\n"
         "                           const float* gate_taus, const float* gate_inv_betas) {\n"
         "    if (adapter < 0 || (size_t) adapter >= adapters_.size()) return false;\n"
         "    int pidx = -1;\n"
         "    for (size_t i = 0; i < places_.list.size(); ++i) {\n"
         "        if (places_.list[i].kind == Place::Kind::Residual && places_.list[i].layer == layer) {\n"
         "            pidx = (int) i;\n"
         "            break;\n"
         "        }\n"
         "    }\n"
         "    if (pidx < 0) return false;\n"
         "    const Place& pl = places_.list[(size_t) pidx];\n"
         "    constexpr int kMaxR = 4;\n"
         "    const int r = (unit_vs != nullptr && scales != nullptr && rank > 0) ? std::min(rank, kMaxR) : 0;\n"
         "    const size_t total_floats = (size_t) kMaxR * (size_t) pl.in;\n"
         "    const size_t nbytes = total_floats * sizeof(float);\n"
         "    std::vector<float> a_buf(total_floats, 0.0f);\n"
         "    std::vector<float> b_buf(total_floats, 0.0f);\n"
         "    for (int k = 0; k < r; ++k) {\n"
         "        const float sk = scales[k];\n"
         "        if (!std::isfinite(sk) || std::fabs(sk) <= 1e-7f) continue;\n"
         "        const float* src = unit_vs + (size_t) k * (size_t) pl.in;\n"
         "        float* dst_a = a_buf.data() + (size_t) k * (size_t) pl.in;\n"
         "        float* dst_b = b_buf.data() + (size_t) k * (size_t) pl.out;\n"
         "        for (int j = 0; j < pl.in; ++j) {\n"
         "            dst_a[j] = src[j];\n"
         "            dst_b[j] = -sk * src[j];\n"
         "        }\n"
         "    }\n"
         "    for (Factors& f : adapters_[(size_t) adapter].at) {\n"
         "        if (f.place == pidx) {\n"
         "            f.scale = 1.0f;\n"
         "            if (f.a.size() == nbytes) std::memcpy(f.a.data(), a_buf.data(), nbytes);\n"
         "            if (f.b.size() == nbytes) std::memcpy(f.b.data(), b_buf.data(), nbytes);\n"
         "            break;\n"
         "        }\n"
         "    }\n"
         "    const size_t slot = (size_t) adapter * places_.list.size() + (size_t) pidx;\n"
         "    for (auto& [device, card] : cards_) {\n"
         "        if (card.table == nullptr || slot >= card.rows.size()) continue;\n"
         "        kernels::adapter::Factors& row = card.rows[slot];\n"
         "        if (row.a == nullptr || row.b == nullptr) continue;\n"
         "        const core::OnDevice on(device);\n"
         "        if (cudaMemcpy(const_cast<void*>(row.a), a_buf.data(), nbytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;\n"
         "        if (cudaMemcpy(const_cast<void*>(row.b), b_buf.data(), nbytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;\n"
         "        row.scale = 1.0f;\n"
         "        for (int k = 0; k < kMaxR; ++k) {\n"
         "            row.gate_tau[k] = (k < r && gate_taus != nullptr) ? gate_taus[k] : 0.0f;\n"
         "            row.gate_inv_beta[k] = (k < r && gate_inv_betas != nullptr) ? gate_inv_betas[k] : 0.0f;\n"
         "        }\n"
         "        if (cudaMemcpy(card.table + slot, &row, sizeof(row), cudaMemcpyHostToDevice) != cudaSuccess) return false;\n"
         "    }\n"
         "    return true;\n"
         "}"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/kernels/cuda/adapter.cu", [
        ("before",
         "template <class X, class Y>\n__device__ __forceinline__ void step_stage(",
         "__device__ __forceinline__ float apply_gate(const Factors& f, int r, float p) {\n"
         "    if (r >= 4) return p;\n"
         "    const float inv_beta = f.gate_inv_beta[r];\n"
         "    if (inv_beta <= 0.0f) return p;\n"
         "    const float u = fminf(fmaxf((p - f.gate_tau[r]) * inv_beta, -20.0f), 20.0f);\n"
         "    return p / (1.0f + __expf(-u));\n"
         "}"),
        ("after",
         "                shrink_row_4pair<SamePos>(tid >> 5, tid & 31, f, p.in, (const X*) p.x + row * p.x_ld, z, part);",
         "                if (tid < f.rank && tid < 4 && f.gate_inv_beta[tid] > 0.0f) z[tid] = apply_gate(f, tid, z[tid]);\n"
         "                __syncthreads();"),
        ("replace",
         '                                 [&](int t, int r, float v) { if (mask >> t & 1) z[(int64_t) t * p.z_ld + r] = v; });',
         '                                 [&](int t, int r, float v) { if (mask >> t & 1) z[(int64_t) t * p.z_ld + r] = apply_gate(f, r, v); });'),
        ("replace",
         '        auto put = [&](int t, int r, float v) { if (mask >> t & 1) z[(int64_t) t * p.z_ld + r] = v; };',
         '        auto put = [&](int t, int r, float v) { if (mask >> t & 1) z[(int64_t) t * p.z_ld + r] = apply_gate(f, r, v); };'),
        ("replace",
         '                          [&](int t, int r, float v) { z[(int64_t) t * p.z_ld + r] = v; });',
         '                          [&](int t, int r, float v) { z[(int64_t) t * p.z_ld + r] = apply_gate(f, r, v); });'),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/program/generate/adapter.cpp", [
        ("after",
         "    lreq.adapters = o.adapters;",
         '    if (o.abliteration.enabled) {\n'
         '        bool has_default = false;\n'
         '        for (const auto& ad : lreq.adapters) {\n'
         '            if (ad.name.empty()) { has_default = true; break; }\n'
         '        }\n'
         '        if (!has_default) {\n'
         '            basalt::adapter::Named heretic_res;\n'
         '            heretic_res.name = "";\n'
         '            basalt::adapter::File f;\n'
         '            f.path = "__heretic_residual__";\n'
         '            f.scale = 1.0f;\n'
         '            f.mode = "project";\n'
         '            heretic_res.files.push_back(std::move(f));\n'
         '            lreq.adapters.push_back(std::move(heretic_res));\n'
         '        }\n'
         '    }'),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/program/serve/session_runtime.hpp", [
        ("after",
         "#pragma once",
         '#include "ablit_basalt_runtime.h"'),
        ("replace",
         "    uint64_t adapter_id(const std::string& name, bool& known) override { return sessions_[0]->adapter_id(name, known); }",
         "    uint64_t adapter_id(const std::string& name, bool& known) override {\n"
         "        if (name.empty()) {\n"
         "            const auto& rt = heretic::AblitRuntime::instance();\n"
         "            if (rt.has_residual_bank() && rt.get_scale() != 0.0f) {\n"
         "                known = true;\n"
         "                return rt.residual_bank().adapter_id;\n"
         "            }\n"
         "        }\n"
         "        return sessions_[0]->adapter_id(name, known);\n"
         "    }"),
    ], args.detach, args.check)

    # 4. src/models/gemma4/ (PR #4231 Residual adapter bank + decode/prefill wiring + CUDA graph invalidation)
    ok &= patch_file(root / "src/models/gemma4/model.hpp", [
        ("after",
         '#include "basalt/core/pooled_kv.hpp"',
         '#include "basalt/adapter/bank.hpp"'),
        ("after",
         "    const model::LoadRequest& flags() const { return flags_; }",
         "    const adapter::Bank* adapters() const { return adapter_rank_ > 0 ? &bank_ : nullptr; }\n"
         "    int adapter_rank() const { return adapter_rank_; }"),
        ("after",
         "    std::vector<uint64_t> layer_bytes_;",
         "    adapter::Bank bank_;\n"
         "    int adapter_rank_ = 0;"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/gemma4/model.cpp", [
        ("before",
         "model::Result Gemma4Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,",
         "namespace {\n"
         "adapter::Places gemma4_adapter_places(const Geometry& g) {\n"
         "    adapter::Places p;\n"
         '    p.archs = {"gemma4"};\n'
         "    p.list.resize((size_t) g.n_layers);\n"
         "    for (int l = 0; l < g.n_layers; ++l) {\n"
         "        adapter::Place& s = p.list[(size_t) l];\n"
         "        s.kind = adapter::Place::Kind::Residual;\n"
         "        s.layer = l;\n"
         "        s.in = s.out = g.n_embd;\n"
         "    }\n"
         "    return p;\n"
         "}\n"
         "}  // namespace"),
        ("after",
         "    desc_.context_length = g.context_length;",
         "    if (!req.adapters.empty()) {\n"
         "        if (!bank_.read(gemma4_adapter_places(g), req.adapters, err))\n"
         '            return {model::Status::Error, core::refuse_settings("--adapter: " + err)};\n'
         "        adapter_rank_ = std::max(1, bank_.max_rank());\n"
         "    }"),
        ("before",
         "    if (tier_ && lendable_pre == 0) {",
         "    if (adapter_rank_ > 0) {\n"
         "        std::string aerr;\n"
         "        if (!bank_.upload(aerr) || !bank_.holds(0, pack_.geo.n_layers, true, aerr))\n"
         '            return {model::Status::Error, "gemma4: " + aerr};\n'
         "    }"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/gemma4/prompt.hpp", [
        ("replace",
         "    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false);",
         "    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false, int adapter = -1);"),
        ("replace",
         "    void picture(const float* emb, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st);",
         "    void picture(const float* emb, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int adapter = -1);"),
        ("replace",
         "    void layers(int rows, int64_t pos0, bool span, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false);",
         "    void layers(int rows, int64_t pos0, bool span, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false, int adapter = -1);"),
        ("replace",
         "    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr, *xn_ = nullptr;   // [C][E]",
         "    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr, *xn_ = nullptr, *ad_z_ = nullptr;   // [C][E]"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/gemma4/prompt.cpp", [
        ("after",
         '#include "models/gemma4/prompt.hpp"',
         '#include "ablit_basalt_runtime.h"\n#include "basalt/adapter/apply.hpp"'),
        ("after",
         "    io_ = c.take<int32_t>(2 * C);",
         "    ad_z_ = c.take<float>(bk::adapter::scratch_floats(bk::adapter::kMaxDests, (int) C, 32));"),
        ("replace",
         "void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced) {",
         "void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced, int adapter) {"),
        ("replace",
         "    layers(rows, pos0, false, caches, st, paced);",
         "    layers(rows, pos0, false, caches, st, paced, adapter);"),
        ("replace",
         "void PromptPath::picture(const float* emb, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st) {",
         "void PromptPath::picture(const float* emb, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int adapter) {"),
        ("replace",
         "    layers(rows, pos0, true, caches, st);",
         "    layers(rows, pos0, true, caches, st, false, adapter);"),
        ("replace",
         "void PromptPath::layers(int rows, int64_t pos0, bool span, const std::vector<SegKv>& caches, cudaStream_t st, bool paced) {",
         "void PromptPath::layers(int rows, int64_t pos0, bool span, const std::vector<SegKv>& caches, cudaStream_t st, bool paced, int adapter) {"),
        ("after",
         "fp8::gemm(w.o.w, E, qd, w.o.scale, act_, rows, tmp_, E, fp8::Epilogue::Store, st);",
         "        heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_ATTN_O, q_, tmp_, rows, (int)qd, E, st);"),
        ("after",
         "        ffn_end(fe, rows, E, st);",
         "        if (m_->adapters()) {\n"
         "            const adapter::Step on{l, x_, E};\n"
         "            adapter::chunk(*m_->adapters(), m_->device(), adapter, {&on, 1}, x_, adapter::Num::F32, adapter::Num::F32, rows, ad_z_, st);\n"
         "        }"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/gemma4/session.cpp", [
        ("replace",
         "    s.io = (int32_t*) a(2 * R * 4);",
         "    s.io = (int32_t*) a(3 * R * 4);\n"
         "    s.ad_z = f((int64_t) bk::adapter::scratch_floats(bk::adapter::kMaxDests, (int) R, 32));"),
        ("replace",
         "    if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 2 * kBatchRows * 4) != cudaSuccess) ok = false;",
         "    if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 3 * kBatchRows * 4) != cudaSuccess) ok = false;"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/gemma4/session_decode.cpp", [
        ("replace",
         "    key.push_back((uint64_t) stage(v.w.tokens.data(), v.w.rows, 0, v.w.positions.data()));",
         "    key.push_back((uint64_t) stage(v.w.tokens.data(), v.w.rows, 0, v.w.positions.data(), &v));"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/gemma4/session_internal.hpp", [
        ("after",
         '#include "models/gemma4/experts.hpp"',
         '#include "basalt/adapter/apply.hpp"'),
        ("replace",
         "    int32_t* io = nullptr;                                                              // tokens [R], positions [R]",
         "    int32_t* io = nullptr;                                                              // tokens [R], positions [R], adapter [R]\n"
         "    float* ad_z = nullptr;                                                              // adapter scratch"),
        ("after",
         "    model::Result copy_logits(int row, float* out) override;",
         "    uint64_t adapter_id(const std::string& name, bool& known) const override { return adapter::id_of(m_.adapters(), name, known); }\n"
         "    bool adapter_decode_only(uint64_t id) const override { return adapter::decode_only_of(m_.adapters(), id); }\n"
         "    void set_adapter(uint64_t id) override { adapter_ = m_.adapters() ? m_.adapters()->by_id(id) : adapter::Bank::kBase; }"),
        ("replace",
         "    int64_t stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions);",
         "    int64_t stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions, const model::BatchView* v = nullptr);"),
        ("after",
         "    std::set<uint64_t> direct_;                        // the shapes whose first window has run",
         "    uint64_t ablit_gen_ = 0;                            // captured graphs dropped when the ARA LoRA set changes"),
        ("after",
         "    int head_rows_ = 0;",
         "    int adapter_ = adapter::Bank::kBase;"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/gemma4/session_prompt.cpp", [
        ("replace",
         "                sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.beside);",
         "                sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.beside, adapter_);"),
        ("replace",
         "        sh_->prompt.picture(rows, n_rows, pos, caches_, stream_);",
         "        sh_->prompt.picture(rows, n_rows, pos, caches_, stream_, adapter_);"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/gemma4/session_forward.cpp", [
        ("after",
         '#include "models/gemma4/session_internal.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("replace",
         "int64_t Session::stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions) {",
         "int64_t Session::stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions, const model::BatchView* v) {"),
        ("replace",
         "    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;",
         "    int32_t* io = io_h_ + (size_t) slot * 3 * kBatchRows;"),
        ("replace",
         "    cudaMemcpyAsync(x_->io, io, (size_t) 2 * R * 4, cudaMemcpyHostToDevice, stream_);",
         "    if (m_.adapters()) {\n"
         "        std::fill_n(io + 2 * R, rows, adapter_);\n"
         "        if (v) {\n"
         "            for (int i = 0; i < v->n; ++i)\n"
         "                std::fill_n(io + 2 * R + v->w.segs[(size_t) i].row0, v->w.segs[(size_t) i].rows,\n"
         "                            static_cast<const Session*>(v->ss[i])->adapter_);\n"
         "        }\n"
         "    }\n"
         "    cudaMemcpyAsync(x_->io, io, (size_t) (m_.adapters() ? 3 : 2) * R * 4, cudaMemcpyHostToDevice, stream_);"),
        ("after",
         "bool Session::launch_window(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err) {",
         "    if (const uint64_t g = heretic::AblitRuntime::instance().generation(); g != ablit_gen_) {\n"
         "        cudaStreamSynchronize(stream_);\n"
         "        graphs_.clear();\n"
         "        direct_.clear();\n"
         "        ablit_gen_ = g;\n"
         "    }"),
        ("after",
         "product(w.o, x.tmp, E, rows);",
         "            heretic::ablit_hook_bf16(l, heretic::ABLIT_MOD_ATTN_O, x.act, x.tmp, rows, (int)w.o.K, E, stream_);"),
        ("after",
         "product(w.down, x.mlp, E, rows);",
         "            heretic::ablit_hook_bf16(l, heretic::ABLIT_MOD_FFN_DOWN, x.act, x.mlp, rows, (int)w.down.K, E, stream_);"),
        ("replace",
         "        if (l + 1 < g_.n_layers) {   // the next layer's attention input, or the final norm\n"
         "            fe.next_w = m_.layer(l + 1).attn_norm, fe.act = x.act;\n"
         "        } else {\n"
         "            fe.next_w = m_.output_norm(), fe.xn = x.xn;\n"
         "        }\n"
         "        ffn_end(fe, rows, E, stream_);",
         "        if (m_.adapters()) {\n"
         "            ffn_end(fe, rows, E, stream_);\n"
         "            const adapter::Step on{l, x.x, E};\n"
         "            adapter::window(*m_.adapters(), m_.device(), {&on, 1}, x.x, adapter::Num::F32, adapter::Num::F32, rows, x.io + 2 * x.R, x.ad_z, stream_);\n"
         "            if (l + 1 < g_.n_layers) {\n"
         "                wg::norm_pack(x.x, m_.layer(l + 1).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);\n"
         "            } else {\n"
         "                bk::rms_norm_rows(x.x, m_.output_norm(), rows, E, g_.rms_eps, x.xn, stream_);\n"
         "            }\n"
         "        } else {\n"
         "            if (l + 1 < g_.n_layers) {   // the next layer's attention input, or the final norm\n"
         "                fe.next_w = m_.layer(l + 1).attn_norm, fe.act = x.act;\n"
         "            } else {\n"
         "                fe.next_w = m_.output_norm(), fe.xn = x.xn;\n"
         "            }\n"
         "            ffn_end(fe, rows, E, stream_);\n"
         "        }"),
    ], args.detach, args.check)

    # 6. src/models/qwen4exp/ (residual capture + load bypass + legacy hooks)
    ok &= patch_file(root / "src/models/qwen4exp/load/adapters.cpp", [
        ("after",
         "    if (off != nullptr) {",
         '        if (o.adapters.size() == 1 && o.adapters[0].files.size() == 1 &&\n'
         '            o.adapters[0].files[0].path == "__heretic_residual__") {\n'
         '            return 0;\n'
         '        }'),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/qwen4exp/prefill/adapter.cpp", [
        ("after",
         '#include "basalt/kernels/adapter.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         "    r_widen(m.Rb, T * D, m.cs);",
         "    if (heretic::AblitRuntime::instance().is_capturing_residual()) {\n"
         "        heretic::AblitRuntime::instance().capture_residual_f32((int) l, m.R, (int) (T * (D / N)), (int) N, m.cs);\n"
         "    }"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/qwen4exp/prefill/gdn.cpp", [
        ("after",
         '#include "run.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         '        if (!defer_output(wo) && !dense_proj(m.gemm, false, v, nullptr, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi()))\n            return false;',
         '        heretic::ablit_hook_i8_bf16((int)v.layer(), heretic::ABLIT_MOD_ATTN_O, (const int8_t*)plane, i8::plane_scales(plane, T, K), m.bo, (int)T, (int)wo->ne0, (int)wo->ne1, m.cs);'),
        ("after",
         '        if (!dense_proj(m.gemm, true, v, m.yn, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi()))\n            return false;',
         '        heretic::ablit_hook_f16_bf16((int)v.layer(), heretic::ABLIT_MOD_ATTN_O, m.yn, m.bo, (int)T, (int)wo->ne0, (int)wo->ne1, m.cs);'),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/qwen4exp/prefill/qsa.cpp", [
        ("after",
         '#include "run.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         '    if (!(from_plane && defer_output(wo)) &&\n        !dense_proj(m.gemm, g.native_dense, v, from_plane ? nullptr : m.attn_h, T, {{"attn_output.weight", wo, out_rows()}},\n                    err, out_epi()))\n        return false;',
         '    if (rows_i8)\n'
         '        heretic::ablit_hook_i8_bf16((int)v.layer(), heretic::ABLIT_MOD_ATTN_O, (const int8_t*)plane, i8::plane_scales(plane, T, ZV), m.bo, (int)T, (int)wo->ne0, (int)wo->ne1, m.cs);\n'
         '    else\n'
         '        heretic::ablit_hook_f16_bf16((int)v.layer(), heretic::ABLIT_MOD_ATTN_O, m.attn_h, m.bo, (int)T, (int)wo->ne0, (int)wo->ne1, m.cs);'),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/qwen4exp/decode/verify/capture.cpp", [
        ("after",
         '#include "common.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("before",
         "    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {",
         "    if (heretic::AblitRuntime::instance().is_requested()) heretic::AblitRuntime::instance().init();"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/qwen4exp/decode/verify/batch_capture.cpp", [
        ("after",
         '#include "common.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("before",
         "    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {",
         "    if (heretic::AblitRuntime::instance().is_requested()) heretic::AblitRuntime::instance().init();"),
    ], args.detach, args.check)

    if (root / "src/models/qwen4exp/serve/slot_read.cpp").exists():
        ok &= patch_file(root / "src/models/qwen4exp/serve/slot_read.cpp", [
            ("after",
             '#include "slot_read.hpp"',
             '#include "ablit_basalt_runtime.h"'),
            ("before",
             "    const bool ok = slot_read_with_mrope(window, own_table, [&](bool select) {",
             "    if (heretic::AblitRuntime::instance().is_capturing()) {\n"
             "        const bool cap_ok = read_prompt();\n"
             "        sp.should_stop = nullptr;\n"
             "        read_no_split_ = false;\n"
             "        committed = cap_ok;\n"
             "        claim_guard.set_keep(cap_ok);\n"
             "        return cap_ok ? 0 : 1;\n"
             "    }"),
        ], args.detach, args.check)

    ok &= patch_file(root / "src/models/qwen4exp/prefill/shared_expert.cpp", [
        ("after",
         '#include "run.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         '            if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ffn_down_shexp.weight", wsd, m.shared}}, err, i8::Epilogue::StoreBF16))\n                return false;',
         '            void* plane = m.gemm.i8_plane();\n'
         '            heretic::ablit_hook_i8_bf16((int)v.layer(), heretic::ABLIT_MOD_FFN_DOWN, (const int8_t*)plane, i8::plane_scales(plane, T, SFF), m.shared, (int)T, (int)wsd->ne0, (int)wsd->ne1, m.cs);'),
        ("after",
         '        if (!dense_proj(m.gemm, true, v, m.sgate, T,\n                        {{"ffn_down_shexp.weight", wsd, m.tp_sync != nullptr ? (void*) m.tp_bo32 : (void*) m.shared}}, err,\n                        m.tp_sync != nullptr ? i8::Epilogue::Store : i8::Epilogue::StoreBF16))\n            return false;',
         '        heretic::ablit_hook_f16_bf16((int)v.layer(), heretic::ABLIT_MOD_FFN_DOWN, m.sgate, m.shared, (int)T, (int)wsd->ne0, (int)wsd->ne1, m.cs);'),
    ], args.detach, args.check)

    # 7. src/program/serve/protocol.cpp (live ABLITERATE scale command + INFO reporting)
    ok &= patch_file(root / "src/program/serve/protocol.cpp", [
        ("after",
         '#include "state.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         'if (l == "STOP") { stop_req.store(true); continue; }',
         '            if (l.rfind("ABLITERATE ", 0) == 0) {\n'
         '                float s = std::strtof(l.c_str() + 11, nullptr);\n'
         '                heretic::AblitRuntime::instance().set_scale(s);\n'
         '                continue;\n'
         '            }'),
        ("after",
         'if (text_tokenizer_note.empty()) std::printf("INFO text_prompt=1\\n");',
         '    if (heretic::AblitRuntime::instance().has_loras()) {\n'
         '        std::printf("INFO abliterate_lora=%s\\n", heretic::AblitRuntime::instance().lora_path().c_str());\n'
         '        std::printf("INFO abliterate_scale=%.4f\\n", heretic::AblitRuntime::instance().get_scale());\n'
         '    }'),
        ("before",
         '    after_input_start();',
         '    if (o.abliteration.enabled) heretic::AblitRuntime::instance().init();'),
    ], args.detach, args.check)

    # 8. src/program/serve/session_engine.cpp (run calibration on startup before READY)
    ok &= patch_file(root / "src/program/serve/session_engine.cpp", [
        ("after",
         '#include "session_runtime.hpp"',
         '#include "ablit_basalt_engine.h"\n#include "ablit_basalt_runtime.h"'),
        ("before",
         'std::printf("READY %lld stop\\n", (long long) o.max_context);',
         '    if (o.abliteration.enabled) {\n'
         '        std::string ab_err;\n'
         '        if (!heretic::ablit_basalt_run(o.abliteration, o.model, model_.desc(), *sessions_[0], text_tokenizer, ab_err)) {\n'
         '            basalt::log::warn("heretic-basalt", "abliteration failed: %s", ab_err.c_str());\n'
         '        } else {\n'
         '            std::printf("INFO abliterate_lora=%s\\n", heretic::AblitRuntime::instance().lora_path().c_str());\n'
         '            std::printf("INFO abliterate_scale=%.4f\\n", heretic::AblitRuntime::instance().get_scale());\n'
         '            std::printf("INFO abliterate_default_scale=%.4f\\n", heretic::AblitRuntime::instance().get_default_scale());\n'
         '        }\n'
         '    }'),
    ], args.detach, args.check)

    # 9. serve/handler.py (/props + GET/POST /abliterate + per-request abliteration toggle)
    ok &= patch_file(root / "serve/handler.py", [
        ("after",
         '            elif path == "/props":\n                if self._authorized():\n                    self._props()',
         '            elif path == "/abliterate":\n'
         '                if self._authorized():\n'
         '                    _ab_svc = router.shown()\n'
         '                    _ab_info = getattr(_ab_svc.engine, "info", {}) if _ab_svc else {}\n'
         '                    _ab_sc = float(_ab_info.get("abliterate_scale", "0.0"))\n'
         '                    self._json(200, {"enabled": _ab_sc != 0.0, "scale": _ab_sc, "lora_path": _ab_info.get("abliterate_lora", "")})'),
        ("before",
         '                if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):',
         '                if path == "/abliterate":\n'
         '                    sc = float(req.get("scale", 1.0 if req.get("enabled", True) else 0.0))\n'
         '                    if req.get("enabled") is False:\n'
         '                        sc = 0.0\n'
         '                    proc = getattr(self.svc.engine, "proc", None)\n'
         '                    if proc and proc.stdin:\n'
         '                        proc.stdin.write(f"ABLITERATE {sc:.4f}\\n")\n'
         '                        proc.stdin.flush()\n'
         '                        self.svc.engine.info["abliterate_scale"] = f"{sc:.4f}"\n'
         '                        self.svc.engine.info["abliterate_server_scale"] = f"{sc:.4f}"\n'
         '                    self._json(200, {"enabled": sc != 0.0, "scale": sc, "lora_path": self.svc.engine.info.get("abliterate_lora", "")})\n'
         '                    return'),
        ("before",
         '                    if path == "/v1/responses":',
         '                    _ab_info = getattr(self.svc.engine, "info", {})\n'
         '                    if _ab_info.get("abliterate_lora"):\n'
         '                        if "abliterate_server_scale" not in _ab_info:\n'
         '                            _ab_info["abliterate_server_scale"] = _ab_info.get("abliterate_scale", "0.0")\n'
         '                        _ab_srv = float(_ab_info.get("abliterate_server_scale", "0.0"))\n'
         '                        _ab_act = float(_ab_info.get("abliterate_default_scale", "1.0"))\n'
         '                        if _ab_act <= 0.0:\n'
         '                            _ab_act = 1.0\n'
         '                        _ab_kw = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}\n'
         '                        _ab_has = any(k in req for k in ("abliteration", "abliterate", "abliterate_scale")) or any(k in _ab_kw for k in ("abliteration", "abliterate", "abliterate_scale"))\n'
         '                        if _ab_has:\n'
         '                            _ab_val = req.get("abliteration", req.get("abliterate", _ab_kw.get("abliteration", _ab_kw.get("abliterate", True))))\n'
         '                            _ab_on = _ab_val not in (False, "off", "0", 0, "false")\n'
         '                            _ab_sc = float(req.get("abliterate_scale", _ab_kw.get("abliterate_scale", _ab_act))) if _ab_on else 0.0\n'
         '                        else:\n'
         '                            _ab_sc = _ab_srv\n'
         '                        _ab_cur = float(_ab_info.get("abliterate_scale", "-1.0"))\n'
         '                        _ab_proc = getattr(self.svc.engine, "proc", None)\n'
         '                        if _ab_proc and _ab_proc.stdin and abs(_ab_sc - _ab_cur) > 1e-6:\n'
         '                            _ab_proc.stdin.write(f"ABLITERATE {_ab_sc:.4f}\\n")\n'
         '                            _ab_proc.stdin.flush()\n'
         '                            _ab_info["abliterate_scale"] = f"{_ab_sc:.4f}"'),
    ], args.detach, args.check)

    # 9b. serve/handler_pages.py (_props reports the abliteration adapter)
    ok &= patch_file(root / "serve/handler_pages.py", [
        ("before",
         '            self._json(200, props)',
         '            ab_lora = getattr(svc.engine, "info", {}).get("abliterate_lora")\n'
         '            if ab_lora:\n'
         '                ab_scale = float(getattr(svc.engine, "info", {}).get("abliterate_scale", "1.0"))\n'
         '                props["abliteration"] = {"enabled": ab_scale != 0.0, "scale": ab_scale, "lora_path": ab_lora}\n'
         '            _enc = getattr(svc.template, "encoder", None)\n'
         '            _efforts = getattr(_enc, "SUPPORTED_REASONING_EFFORTS", None)\n'
         '            if _efforts:\n'
         '                props["reasoning_efforts"] = list(_efforts)'),
    ], args.detach, args.check)

    # 9c. src/models/qwen4exp/decode/mtp/prefill.cpp (skip MTP prefill during activation capture)
    ok &= patch_file(root / "src/models/qwen4exp/decode/mtp/prefill.cpp", [
        ("after",
         '#include "common.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         'bool MtpDrafter::prefill_cur(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,\n'
         '                             std::string& err, int64_t first_needed) {',
         '    if (heretic::AblitRuntime::instance().is_capturing()) return true;'),
    ], args.detach, args.check)

    # 10. serve/config.py (forward --abliterate* into the engine words)
    ok &= patch_file(root / "serve/config.py", [
        ("before",
         '    return a, file_argv + cli, file_words, cli_words',
         '    if getattr(a, "abliterate", None):\n'
         '        (cli_words if getattr(a_cli, "abliterate", None) else file_words).extend(["--abliterate", str(a.abliterate)])\n'
         '    for _k, _flag in (("abliterate_trials", "--abliterate-trials"), ("abliterate_device", "--abliterate-device"),\n'
         '                      ("abliterate_lora", "--abliterate-lora"), ("abliterate_scale", "--abliterate-scale"),\n'
         '                      ("abliterate_prompts", "--abliterate-prompts"), ("abliterate_rank", "--abliterate-rank")):\n'
         '        _v = getattr(a, _k, None)\n'
         '        if _v is not None:\n'
         '            (cli_words if getattr(a_cli, _k, None) is not None else file_words).extend([_flag, str(_v)])'),
    ], args.detach, args.check)

    # 11. serve/engine/process.py (raise READY timeout) + process_lines.py (echo [heretic-basalt] lines to stderr)
    ok &= patch_file(root / "serve/engine/process.py", [
        ("after",
         'ENGINE_READY_S = 900.0',
         'ENGINE_READY_S = 3600.0'),
    ], args.detach, args.check)

    ok &= patch_file(root / "serve/engine/process_lines.py", [
        ("after",
         'def log_unparsed(line: str, log) -> None:\n'
         '    """Write an engine stdout line the server does not parse to the engine log, as it came."""',
         '    if "[heretic-basalt]" in line:                       # calibration progress reaches the console before READY\n'
         '        import sys as _sys\n'
         '        _sys.stderr.write(line.rstrip() + "\\n")\n'
         '        _sys.stderr.flush()'),
    ], args.detach, args.check)

    # 12. src/models/qwen4exp/decode/verify/record_gdn.cpp, record_qsa.cpp & record_adapter.cpp
    ok &= patch_file(root / "src/models/qwen4exp/decode/verify/record_gdn.cpp", [
        ("after",
         '#include "record.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         "dense_proj(4, wout->native_type, wout->native_data, v_.xq_, v_.bo_, (int) ZV, (int) N, n, cs);",
         "    heretic::ablit_hook_graph_f32((int)l, heretic::ABLIT_MOD_ATTN_O, v_.y_, v_.bo_, n, (int)ZV, (int)N, cs);"),
        ("after",
         "        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS; ra.gate_act = gate_act;",
         "        if (heretic::AblitRuntime::instance().is_requested()) ra.y = v_.y_;"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/qwen4exp/decode/verify/record_qsa.cpp", [
        ("after",
         '#include "record.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         "dense_proj(16, wo->native_type, wo->native_data, v_.xq_, v_.bo_, (int) (NH * HD), (int) N, n, cs);",
         "    heretic::ablit_hook_graph_f32((int)l, heretic::ABLIT_MOD_ATTN_O, v_.attn32_, v_.bo_, n, (int)(NH * HD), (int)N, cs);"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/qwen4exp/decode/verify/record_adapter.cpp", [
        ("after",
         '#include "basalt/models/qwen4exp/kernels/gr.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("replace",
         "    if (!down && !touched(step.l, Proj::Gate) && !touched(step.l, Proj::Up)) return;",
         "    const bool ablit = heretic::AblitRuntime::instance().is_requested();\n"
         "    if (!down && !ablit && !touched(step.l, Proj::Gate) && !touched(step.l, Proj::Up)) return;"),
        ("replace",
         "        else s.r->adapt(s.l, {{Proj::Down, s.out, N}}, s.up, F, kAdShared, s.on, t0, n);",
         "        else {\n"
         "            s.r->adapt(s.l, {{Proj::Down, s.out, N}}, s.up, F, kAdShared, s.on, t0, n);\n"
         "            heretic::ablit_hook_graph_f32((int) s.l, heretic::ABLIT_MOD_FFN_DOWN,\n"
         "                                          s.up + (size_t) t0 * F, s.out + (size_t) t0 * N,\n"
         "                                          n, (int) F, (int) N, s.on);\n"
         "        }"),
        ("replace",
         "    nw.step_down = down;",
         "    nw.step_down = down || ablit;"),
    ], args.detach, args.check)

    # 13. src/models/nemochonk/session.cpp (optional; skipped if not present)
    if (root / "src/models/nemochonk/session.cpp").exists():
        ok &= patch_file(root / "src/models/nemochonk/session.cpp", [
            ("after",
             '#include "models/nemochonk/session.hpp"',
             '#include "ablit_basalt_runtime.h"'),
            ("after",
             '            q8_mv_one(T(l, "gdp.wo.weight"), d_gdp_onorm_, d_upd_, D, o_dim);',
             '            heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_ATTN_O, d_gdp_onorm_, d_upd_, W, o_dim, D, stream_);'),
            ("after",
             '            q8_mv_one(T(l, "attn_output.weight"), d_attn_o_, d_upd_, D, g.n_heads * g.head_dim);',
             '            heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_ATTN_O, d_attn_o_, d_upd_, W, g.n_heads * g.head_dim, D, stream_);'),
            ("after",
             '                q8_mv_one(T(l, "ffn_down.weight"), d_ffn_h_, d_upd_, D, g.n_ff);',
             '                heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_FFN_DOWN, d_ffn_h_, d_upd_, W, g.n_ff, D, stream_);'),
            ("after",
             '                q8_mv(T(l, "ffn_down.weight"), d_upd_, D, g.n_ff);',
             '                if (heretic::AblitRuntime::instance().is_capturing() || heretic::AblitRuntime::instance().has_loras()) {\n'
             '                    clamped_relu2_f32(d_ffn_h_, W * g.n_ff, g.relu2_clamp, stream_);\n'
             '                    heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_FFN_DOWN, d_ffn_h_, d_upd_, W, g.n_ff, D, stream_);\n'
             '                }'),
            ("after",
             '                q8_mv_one(T(l, "ffn_down_shexp.weight"), d_ffn_h_, d_upd2_, D, g.n_ff_exp);',
             '                heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_FFN_DOWN, d_ffn_h_, d_upd2_, W, g.n_ff_exp, D, stream_);'),
            ("after",
             '                q8_mv(T(l, "ffn_down_shexp.weight"), d_upd2_, D, g.n_ff_exp);',
             '                if (heretic::AblitRuntime::instance().is_capturing() || heretic::AblitRuntime::instance().has_loras()) {\n'
             '                    clamped_relu2_f32(d_ffn_h_, W * g.n_ff_exp, g.relu2_clamp, stream_);\n'
             '                    heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_FFN_DOWN, d_ffn_h_, d_upd2_, W, g.n_ff_exp, D, stream_);\n'
             '                }'),
        ], args.detach, args.check)

    # 14. src/models/mistral5/ (attention-output hooks on the GDP and SDSA layers)
    if (root / "src/models/mistral5/session_forward.cpp").exists():
        ok &= patch_file(root / "src/models/mistral5/session_forward.cpp", [
            ("after",
             '#include "models/mistral5/session_internal.hpp"',
             '#include "ablit_basalt_runtime.h"'),
            ("after",
             '        const BlockWeights& b = blocks[bi];',
             '        ablit_l_ = (int) bi;   // the hooks inside gdp()/sdsa() read this block index (-1 outside body())'),
            ("after",
             '    mx8(w, b.gdp.out, nullptr, rows, w.upd);',
             '    if (ablit_l_ >= 0) heretic::ablit_hook_f32(ablit_l_, heretic::ABLIT_MOD_ATTN_O, w.go, w.upd, rows,\n'
             '                                            (int) b.gdp.out.K, (int) b.gdp.out.rows, stream_);'),
            ("after",
             '    mx8(w, s.out, rows_f32 ? att : nullptr, rows, out);',
             '    if (ablit_l_ >= 0) heretic::ablit_hook_f32(ablit_l_, heretic::ABLIT_MOD_ATTN_O, att, out, rows,\n'
             '                                            (int) s.out.K, (int) s.out.rows, stream_);'),
            ("after",
             '    stage(w_, tokens, rows, pos0);',
             '    heretic::AblitRuntime::instance().set_capture_base((int)pos0);   // window-local hook rows vs. the global capture target'),
            ("after",
             '            auto it = graphs_.find(key);',
             '            if (heretic::AblitRuntime::instance().is_capturing()) nocapture_.insert(key);   // heretic: replayed or freshly captured graphs never run the host hooks; calibration shapes stay direct'),
        ], args.detach, args.check)

        ok &= patch_file(root / "src/models/mistral5/session_prompt.cpp", [
            ("after",
             '#include "models/mistral5/prompt.hpp"',
             '#include "ablit_basalt_runtime.h"'),
            ("before",
             '            body(w, rows, 0, keys_of(pos0 + rows - 1), false, -1, 0, pos0 + rows, progress);',
             '            heretic::AblitRuntime::instance().set_capture_base((int)pos0);   // chunk rows are window-local; the capture target is global'),
            ("before",
             '                body(w, n_of(s), 0, keys_of(at(s) + n_of(s) - 1), false, bi, 0, at(s) + n_of(s));',
             '                heretic::AblitRuntime::instance().set_capture_base((int) at(s));   // per-slice staging (#3190): hook rows are slice-local to their own position'),
        ], args.detach, args.check)

        ok &= patch_file(root / "src/models/mistral5/session_internal.hpp", [
            ("after",
             '    void mx8(Work& w, const Mx8& m, const float* x, int rows, float* y);',
             '    int ablit_l_ = -1;                              // the block index body() is launching; hooks read it'),
        ], args.detach, args.check)

        ok &= patch_file(root / "src/models/mistral5/session_mtp.cpp", [
            ("after",
             '        bk::rms_norm_rows(b.dr.x, mt.attn_norm, rows, E, eps, w.xa, stream_);',
             "        ablit_l_ = -1;   // the drafter's forward is not a hooked block: no stale layer id"),
            ("after",
             '        bk::rms_norm_rows(ds_.x, mt.attn_norm, 1, E, eps, w.xa, stream_);',
             '        ablit_l_ = -1;   // single-row draft likewise'),
        ], args.detach, args.check)

    # data/flags.toml changed: regenerate every file gen.py writes from it (engine rows, help, server parser, schema, docs)
    gen = root / "tools" / "flags" / "gen.py"
    if gen.exists() and not args.check:
        import subprocess
        ok &= subprocess.run([sys.executable or "python3", str(gen)], cwd=root).returncode == 0

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
