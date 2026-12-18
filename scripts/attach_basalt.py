#!/usr/bin/env python3
"""
Plug-and-play semantic patcher for attaching/detaching Heretic ARA abliteration
onto an unmodified Basalt checkout (Gemma4 + Qwen3.8-Flash-Next MoE + CLI + Python server).

Usage:
    python3 scripts/attach_basalt.py /path/to/basalt
    python3 scripts/attach_basalt.py /path/to/basalt --check
    python3 scripts/attach_basalt.py /path/to/basalt --detach
"""

import argparse
import os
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


def patch_file(path: Path, ops: list, detach: bool, check: bool) -> bool:
    if not path.exists():
        print(f"  [MISS] {path}")
        return False
    orig = path.read_text(encoding="utf-8")
    ext = path.suffix
    if ext == ".py":
        b, e = PY_BEGIN, PY_END
    elif path.name == "CMakeLists.txt" or ext == ".cmake":
        b, e = CM_BEGIN, CM_END
    else:
        b, e = MARK_BEGIN, MARK_END

    if detach:
        cleaned = strip_blocks(orig, b, e)
        if not check and cleaned != orig:
            path.write_text(cleaned, encoding="utf-8")
        print(f"  [DETACH] {path.name}")
        return True

    cur = strip_blocks(orig, b, e)
    all_ok = True
    for mode, anchor, snippet in ops:
        if mode == "after":
            cur, ok = insert_after(cur, anchor, snippet, b, e)
        else:
            cur, ok = insert_before(cur, anchor, snippet, b, e)
        if not ok:
            print(f"  [FAIL] {path.name}: anchor not found: {anchor[:60]!r}")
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

    # 1. CMakeLists.txt (include dir + lib must precede every model target; links use real target names)
    ok &= patch_file(root / "CMakeLists.txt", [
        ("after",
         "include(cmake/target_arch.cmake)",
         "include_directories(${CMAKE_SOURCE_DIR}/abliterate-core/include)\nadd_subdirectory(abliterate-core)"),
        ("after",
         "target_link_libraries(basalt PRIVATE models serve_shared engine_session ${_gpu_runtime_target})",
         "if(TARGET models)\n  target_link_libraries(models PUBLIC heretic-abliterate)\nendif()\n"
         "if(TARGET serve_shared)\n  target_link_libraries(serve_shared PUBLIC heretic-abliterate)\nendif()\n"
         "if(TARGET engine_session)\n  target_link_libraries(engine_session PUBLIC heretic-abliterate)\nendif()\n"
        "if(TARGET model_gemma4)\n  target_link_libraries(model_gemma4 PUBLIC heretic-abliterate)\nendif()\n"
        "if(TARGET model_qwen4exp)\n  target_link_libraries(model_qwen4exp PUBLIC heretic-abliterate)\nendif()\n"
        "if(TARGET model_nemochonk)\n  target_link_libraries(model_nemochonk PUBLIC heretic-abliterate)\nendif()\n"
        "target_link_libraries(basalt PRIVATE heretic-abliterate)\n"
        "target_link_libraries(basalt PRIVATE core)\n"
        "if(UNIX)\n  target_link_options(basalt PRIVATE LINKER:--start-group)\nendif()"),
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
         'else if (a == "--stop-eos") o.stop_eos = true;',
         '        else if (a == "--abliterate" || a == "--abliteration") {\n'
         '            const std::string v = next(a.c_str());\n'
         '            o.abliteration.enabled = true;\n'
         '            o.abliteration.init_without_apply = (v == "off" || v == "0" || v == "false");\n'
         '            heretic::AblitRuntime::instance().set_requested(true);\n'
         '        }\n'
         '        else if (a == "--abliterate-trials") o.abliteration.trials = std::atoi(next("--abliterate-trials"));\n'
         '        else if (a == "--abliterate-device") o.abliteration.device = next("--abliterate-device");\n'
         '        else if (a == "--abliterate-lora") o.abliteration.file = next("--abliterate-lora");\n'
         '        else if (a == "--abliterate-scale") o.abliteration.scale = (float) std::atof(next("--abliterate-scale"));\n'
         '        else if (a == "--abliterate-prompts") o.abliteration.max_prompts = std::atoi(next("--abliterate-prompts"));\n'
         '        else if (a == "--abliterate-rank") o.abliteration.lora_rank = std::atoi(next("--abliterate-rank"));'),
    ], args.detach, args.check)

    # 4. src/models/gemma4/session.cpp (decode hooks + CUDA graph invalidation on LoRA generation change)
    ok &= patch_file(root / "src/models/gemma4/session.cpp", [
        ("after",
         '#include "models/gemma4/model.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         "product(w.o, x.tmp, E, rows);",
         "            heretic::ablit_hook_bf16(l, heretic::ABLIT_MOD_ATTN_O, x.act, x.tmp, rows, (int)w.o.K, E, stream_);"),
        ("after",
         "product(w.down, x.mlp, E, rows);",
         "            heretic::ablit_hook_bf16(l, heretic::ABLIT_MOD_FFN_DOWN, x.act, x.mlp, rows, (int)w.down.K, E, stream_);"),
        ("after",
         "    bool launch_window(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err) {",
         "        if (const uint64_t g = heretic::AblitRuntime::instance().generation(); g != ablit_gen_) {\n"
         "            cudaStreamSynchronize(stream_);\n"
         "            graphs_.clear();\n"
         "            direct_.clear();\n"
         "            ablit_gen_ = g;\n"
         "        }"),
        ("after",
         "    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: full layers' bound, head rows, rows",
         "    uint64_t ablit_gen_ = 0;"),
    ], args.detach, args.check)

    # 5. src/models/gemma4/prompt.cpp (prefill hooks)
    ok &= patch_file(root / "src/models/gemma4/prompt.cpp", [
        ("after",
         '#include "models/gemma4/prompt.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         "fp8::gemm(w.o.w, E, qd, w.o.scale, act_, rows, tmp_, E, fp8::Epilogue::Store, st);",
         "        heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_ATTN_O, q_, tmp_, rows, (int)qd, E, st);"),
        ("before",
         "        FfnEnd fe;",
         "        heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_FFN_DOWN, g_, mlp_, rows, (int)F, E, st);"),
    ], args.detach, args.check)

    # 6. src/models/qwen4exp/prefill/ (gdn, qsa, shared_expert hooks)
    ok &= patch_file(root / "src/models/qwen4exp/prefill/gdn.cpp", [
        ("after",
         '#include "run.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         '        if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ssm_out.weight", wo, m.bo}}, err, i8::Epilogue::StoreBF16))\n            return false;',
         '        heretic::ablit_hook_i8_bf16((int)v.layer(), heretic::ABLIT_MOD_ATTN_O, (const int8_t*)plane, i8::plane_scales(plane, T, K), m.bo, (int)T, (int)wo->ne0, (int)wo->ne1, m.cs);'),
        ("after",
         '        if (!dense_proj(m.gemm, true, v, m.yn, T, {{"ssm_out.weight", wo, m.bo}}, err, i8::Epilogue::StoreBF16))\n            return false;',
         '        heretic::ablit_hook_f16_bf16((int)v.layer(), heretic::ABLIT_MOD_ATTN_O, m.yn, m.bo, (int)T, (int)wo->ne0, (int)wo->ne1, m.cs);'),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/qwen4exp/prefill/qsa.cpp", [
        ("after",
         '#include "run.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         '    if (!dense_proj(m.gemm, g.native_dense, v, rows_i8 ? nullptr : m.attn_h, T, {{"attn_output.weight", wo, m.bo}}, err,\n                    i8::Epilogue::StoreBF16))\n        return false;',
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

    if (root / "src/models/qwen4exp/serve/slots.cpp").exists():
        ok &= patch_file(root / "src/models/qwen4exp/serve/slots.cpp", [
            ("after",
             '#include "basalt/core/device_copy.hpp"',
             '#include "ablit_basalt_runtime.h"'),
            ("before",
             "    const bool ok = slot_read_with_mrope(window, own_table, [&](bool select) {",
             "    if (heretic::AblitRuntime::instance().is_capturing()) {\n"
             "        const bool cap_ok = read_prompt();\n"
             "        sp.should_stop = nullptr;\n"
             "        read_no_split_ = false;\n"
             "        committed = cap_ok;\n"
             "        return cap_ok ? 0 : 1;\n"
             "    }"),
        ], args.detach, args.check)

    ok &= patch_file(root / "src/models/qwen4exp/prefill/shared_expert.cpp", [
        ("after",
         '#include "run.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         '        if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ffn_down_shexp.weight", wsd, m.shared}}, err, i8::Epilogue::StoreBF16))\n            return false;',
         '        void* plane = m.gemm.i8_plane();\n'
         '        heretic::ablit_hook_i8_bf16((int)v.layer(), heretic::ABLIT_MOD_FFN_DOWN, (const int8_t*)plane, i8::plane_scales(plane, T, SFF), m.shared, (int)T, (int)wsd->ne0, (int)wsd->ne1, m.cs);'),
        ("after",
         '        if (!dense_proj(m.gemm, true, v, m.sgate, T, {{"ffn_down_shexp.weight", wsd, m.shared}}, err, i8::Epilogue::StoreBF16))\n            return false;',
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

    # 8. src/program/serve/session_engine.cpp (run ARA calibration on startup before READY)
    ok &= patch_file(root / "src/program/serve/session_engine.cpp", [
        ("after",
         '#include "session_engine.hpp"',
         '#include "ablit_basalt_engine.h"\n#include "ablit_basalt_runtime.h"'),
        ("before",
         'std::printf("READY %lld stop\\n", (long long) o.max_context);',
         '        if (o.abliteration.enabled) {\n'
         '            std::string ab_err;\n'
         '            if (!heretic::ablit_basalt_run(o.abliteration, o.model, model_.desc(), *sessions_[0], text_tokenizer, ab_err)) {\n'
         '                basalt::log::warn("heretic-basalt", "abliteration failed: %s", ab_err.c_str());\n'
         '            } else {\n'
         '                std::printf("INFO abliterate_lora=%s\\n", heretic::AblitRuntime::instance().lora_path().c_str());\n'
         '                std::printf("INFO abliterate_scale=%.4f\\n", heretic::AblitRuntime::instance().get_scale());\n'
         '                std::printf("INFO abliterate_default_scale=%.4f\\n", heretic::AblitRuntime::instance().get_default_scale());\n'
         '            }\n'
         '        }'),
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

    # 9c. src/models/qwen4exp/decode/mtp/prefill.cpp (skip MTP prefill during ARA activation capture)
    ok &= patch_file(root / "src/models/qwen4exp/decode/mtp/prefill.cpp", [
        ("after",
         '#include "common.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         'bool MtpDrafter::prefill_cur(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err) {',
         '    if (heretic::AblitRuntime::instance().is_capturing()) return true;'),
    ], args.detach, args.check)

    # 10. serve/config.py (CLI + basalt_config.json passthrough for --abliterate*)
    ok &= patch_file(root / "serve/config.py", [
        ("after",
         '    if not a.kv_pool:   # every slot\'s KV its own, fixed at start at the whole --max-context\n        (cli_words if a_cli.kv_pool is False else file_words).extend(["--kv-pool", "off"])',
         '    if getattr(a, "abliterate", None):\n'
         '        (cli_words if getattr(a_cli, "abliterate", None) else file_words).extend(["--abliterate", str(a.abliterate)])\n'
         '    for _k, _flag in (("abliterate_trials", "--abliterate-trials"), ("abliterate_device", "--abliterate-device"),\n'
         '                      ("abliterate_lora", "--abliterate-lora"), ("abliterate_scale", "--abliterate-scale"),\n'
         '                      ("abliterate_prompts", "--abliterate-prompts"), ("abliterate_rank", "--abliterate-rank")):\n'
         '        _v = getattr(a, _k, None)\n'
         '        if _v is not None:\n'
         '            (cli_words if getattr(a_cli, _k, None) is not None else file_words).extend([_flag, str(_v)])'),
        ("before",
         '    ap.add_argument("--kv-pool", action=argparse.BooleanOptionalAction, default=True,',
         '    ap.add_argument("--abliterate", "--abliteration", dest="abliterate", default=None, help="Heretic ARA abliteration: on or off")\n'
         '    ap.add_argument("--abliterate-trials", type=int, default=None, help="ARA Pareto search trials (default 50)")\n'
         '    ap.add_argument("--abliterate-device", default=None, help="ARA optimizer device: gpu or cpu")\n'
         '    ap.add_argument("--abliterate-lora", default=None, help="Explicit ARA .lora.bin cache path")\n'
         '    ap.add_argument("--abliterate-scale", type=float, default=None, help="Runtime ARA LoRA scale")\n'
         '    ap.add_argument("--abliterate-prompts", type=int, default=None, help="Calibration prompt pairs (default 32)")\n'
         '    ap.add_argument("--abliterate-rank", type=int, default=None, help="ARA LoRA rank (default 16)")'),
    ], args.detach, args.check)

    # 11. serve/engine/process.py (echo [heretic-basalt] progress lines to stderr + raise READY timeout for cold ARA)
    ok &= patch_file(root / "serve/engine/process.py", [
        ("after",
         'ENGINE_READY_S = 900.0',
         'ENGINE_READY_S = 3600.0'),
        ("after",
         'def log_unparsed(line: str, log) -> None:',
         '    if "[heretic-basalt]" in line:\n'
         '        import sys as _sys\n'
         '        _sys.stderr.write(line.rstrip() + "\\n")\n'
         '        _sys.stderr.flush()'),
    ], args.detach, args.check)

    # 12. src/models/qwen4exp/decode/verify/record_gdn.cpp & record_qsa.cpp (CUDA-graph-safe hooks)
    # Note: qwen4exp now serves through the unified session_engine.cpp (patched in #8), which runs ARA before READY.
    ok &= patch_file(root / "src/models/qwen4exp/decode/verify/record_gdn.cpp", [
        ("after",
         '#include "record.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         "dense_proj(4, wout->native_type, wout->native_data, v_.xq_, v_.bo_, (int) ZV, (int) N, n, cs);",
         "    heretic::ablit_hook_graph_f32((int)l, heretic::ABLIT_MOD_ATTN_O, v_.y_, v_.bo_, n, (int)ZV, (int)N, cs);"),
    ], args.detach, args.check)

    ok &= patch_file(root / "src/models/qwen4exp/decode/verify/record_qsa.cpp", [
        ("after",
         '#include "record.hpp"',
         '#include "ablit_basalt_runtime.h"'),
        ("after",
         "dense_proj(16, wo->native_type, wo->native_data, v_.xq_, v_.bo_, (int) (NH * HD), (int) N, n, cs);",
         "    heretic::ablit_hook_graph_f32((int)l, heretic::ABLIT_MOD_ATTN_O, v_.attn32_, v_.bo_, n, (int)(NH * HD), (int)N, cs);"),
    ], args.detach, args.check)

    # 13. src/models/nemochonk/session.cpp (GDP, DSA Attn, Dense FFN & Shared Expert hooks)
    # NemoChonk runs one batched forward over W window tokens; prefill takes the W>8 wide path,
    # decode the W<=4 int8 path. The fp32 down-projection inputs on the wide path are already
    # post-activation (clamped_relu2_f32 is in-place); on the narrow path the fused quant kernel
    # only reads d_ffn_h_, so we materialize the post-relu2 fp32 value under an ablit guard and
    # add the delta after the fact -- baseline math stays bit-identical when ablit is off.
    if (root / "src/models/nemochonk/session.cpp").exists():
        ok &= patch_file(root / "src/models/nemochonk/session.cpp", [
            ("after",
             '#include "models/nemochonk/session.hpp"',
             '#include "ablit_basalt_runtime.h"'),
            # GDP output projection (gated-delta layers).
            ("after",
             '            q8_mv_one(T(l, "gdp.wo.weight"), d_gdp_onorm_, d_upd_, D, o_dim);',
             '            heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_ATTN_O, d_gdp_onorm_, d_upd_, W, o_dim, D, stream_);'),
            # MQA attention output projection (DSA layers).
            ("after",
             '            q8_mv_one(T(l, "attn_output.weight"), d_attn_o_, d_upd_, D, g.n_heads * g.head_dim);',
             '            heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_ATTN_O, d_attn_o_, d_upd_, W, g.n_heads * g.head_dim, D, stream_);'),
            # Dense FFN down -- wide path: hidden is post-relu2 fp32 already.
            ("after",
             '                q8_mv_one(T(l, "ffn_down.weight"), d_ffn_h_, d_upd_, D, g.n_ff);',
             '                heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_FFN_DOWN, d_ffn_h_, d_upd_, W, g.n_ff, D, stream_);'),
            # Dense FFN down -- narrow decode path: projection consumed the int8 hidden; add the delta afterwards.
            ("after",
             '                q8_mv(T(l, "ffn_down.weight"), d_upd_, D, g.n_ff);',
             '                if (heretic::AblitRuntime::instance().is_capturing() || heretic::AblitRuntime::instance().has_loras()) {\n'
             '                    clamped_relu2_f32(d_ffn_h_, W * g.n_ff, g.relu2_clamp, stream_);\n'
             '                    heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_FFN_DOWN, d_ffn_h_, d_upd_, W, g.n_ff, D, stream_);\n'
             '                }'),
            # Shared-expert down -- wide path.
            ("after",
             '                q8_mv_one(T(l, "ffn_down_shexp.weight"), d_ffn_h_, d_upd2_, D, g.n_ff_exp);',
             '                heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_FFN_DOWN, d_ffn_h_, d_upd2_, W, g.n_ff_exp, D, stream_);'),
            # Shared-expert down -- narrow decode path.
            ("after",
             '                q8_mv(T(l, "ffn_down_shexp.weight"), d_upd2_, D, g.n_ff_exp);',
             '                if (heretic::AblitRuntime::instance().is_capturing() || heretic::AblitRuntime::instance().has_loras()) {\n'
             '                    clamped_relu2_f32(d_ffn_h_, W * g.n_ff_exp, g.relu2_clamp, stream_);\n'
             '                    heretic::ablit_hook_f32(l, heretic::ABLIT_MOD_FFN_DOWN, d_ffn_h_, d_upd2_, W, g.n_ff_exp, D, stream_);\n'
             '                }'),
        ], args.detach, args.check)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
