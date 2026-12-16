#!/usr/bin/env python3
"""
Plug-and-play semantic-anchor attacher for Heretic Runtime Abliteration on llama.cpp.

Usage:
    python attach.py --llama-dir /path/to/llama.cpp --check
    python attach.py --llama-dir /path/to/llama.cpp
    python attach.py --llama-dir /path/to/llama.cpp --detach

Injects minimal marker-delimited forwarding hooks into llama.cpp (ZERO libllama edits!)
so any newer upstream llama.cpp can be dropped in and attached cleanly.
"""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

C_BEGIN = "// >>> HERETIC-ABLITERATE-BEGIN"
C_END   = "// <<< HERETIC-ABLITERATE-END"
M_BEGIN = "# >>> HERETIC-ABLITERATE-BEGIN"
M_END   = "# <<< HERETIC-ABLITERATE-END"


@dataclass
class Hook:
    rel_path: str
    anchor: str
    position: str  # "after" or "before"
    code: str
    is_cmake: bool = False


HOOKS: list[Hook] = [
    # 1. Root CMakeLists.txt: expose abliterate-core include dir to common and add_subdirectory
    Hook(
        rel_path="CMakeLists.txt",
        anchor="if (LLAMA_BUILD_COMMON)\n    add_subdirectory(common)\nendif()",
        position="after",
        is_cmake=True,
        code=(
            'if (DEFINED HERETIC_ABLITERATE_DIR AND EXISTS "${HERETIC_ABLITERATE_DIR}/CMakeLists.txt")\n'
            '    if (TARGET llama-common)\n'
            '        target_include_directories(llama-common PUBLIC "${HERETIC_ABLITERATE_DIR}/include")\n'
            '    endif()\n'
            '    add_subdirectory("${HERETIC_ABLITERATE_DIR}" "${CMAKE_BINARY_DIR}/abliterate-core")\n'
            'endif()'
        ),
    ),
    # 2. tools/server/CMakeLists.txt: link heretic-abliterate into server-context
    Hook(
        rel_path="tools/server/CMakeLists.txt",
        anchor="target_link_libraries(${TARGET} PUBLIC llama-common mtmd ${CMAKE_THREAD_LIBS_INIT})",
        position="after",
        is_cmake=True,
        code=(
            "if (TARGET heretic-abliterate)\n"
            "    target_link_libraries(${TARGET} PUBLIC heretic-abliterate)\n"
            "endif()"
        ),
    ),
    # 3. common/common.h: include ablit_params.h + embed common_abliteration_params
    Hook(
        rel_path="common/common.h",
        anchor="#pragma once",
        position="after",
        code='#include "ablit_params.h"',
    ),
    Hook(
        rel_path="common/common.h",
        anchor="    bool lora_init_without_apply = false;",
        position="after",
        code="    common_abliteration_params abliteration;",
    ),
    # 4. common/arg.cpp: include ablit_cli.h + register --abliterate* CLI options
    Hook(
        rel_path="common/arg.cpp",
        anchor='#include "arg.h"',
        position="after",
        code='#include "ablit_cli.h"',
    ),
    Hook(
        rel_path="common/arg.cpp",
        anchor="        {\x22--lora-init-without-apply\x22},",
        position="before",
        code="    ablit_register_args(ctx_arg, params);\n    add_opt(common_arg(",
    ),
    # 5. tools/server/server-task.h: add per-request abliterate_scale to slot_params
    Hook(
        rel_path="tools/server/server-task.h",
        anchor="    std::map<int, float> lora; // mapping adapter ID -> scale",
        position="after",
        code="    std::optional<float> abliterate_scale; // nullopt => inherit global, <0 => default active, 0 => off",
    ),
    # 6. tools/server/server-schema.cpp: parse per-request "abliterate" & "abliterate_scale"
    Hook(
        rel_path="tools/server/server-schema.cpp",
        anchor="            ctx.params.lora = parse_lora_request(lora);\n        }));",
        position="after",
        code=(
            '    auto parse_ablit_toggle = [](const json & val, const char * field) -> float {\n'
            '        if (val.is_boolean()) return val.get<bool>() ? -1.0f : 0.0f;\n'
            '        if (val.is_string()) {\n'
            '            const auto s = val.get<std::string>();\n'
            '            if (s == "on" || s == "true" || s == "1") return -1.0f;\n'
            '            if (s == "off" || s == "false" || s == "0") return 0.0f;\n'
            '        }\n'
            '        throw std::runtime_error(std::string("Error: \'") + field + "\' must be \'on\', \'off\', or a boolean");\n'
            '    };\n'
            '\n'
            '    add((new field_json("abliterate"))\n'
            '        ->set_desc("Enable (on/true) or disable (off/false) runtime Heretic ARA abliteration for this request")\n'
            '        ->set_handler([parse_ablit_toggle](field_eval_context & ctx, const json & data) {\n'
            '            ctx.params.abliterate_scale = parse_ablit_toggle(data.at("abliterate"), "abliterate");\n'
            '        }));\n'
            '\n'
            '    add((new field_json("abliteration"))\n'
            '        ->set_desc("Enable (on/true) or disable (off/false) runtime Heretic ARA abliteration for this request")\n'
            '        ->set_handler([parse_ablit_toggle](field_eval_context & ctx, const json & data) {\n'
            '            ctx.params.abliterate_scale = parse_ablit_toggle(data.at("abliteration"), "abliteration");\n'
            '        }));\n'
            '\n'
            '    add((new field_json("abliterate_scale"))\n'
            '        ->set_desc("Override runtime Heretic ARA abliteration strength multiplier for this request (0.0 disables)")\n'
            '        ->set_handler([&](field_eval_context & ctx, const json & data) {\n'
            '            const auto & val = data.at("abliterate_scale");\n'
            '            if (!val.is_number()) {\n'
            '                throw std::runtime_error("Error: \'abliterate_scale\' must be a number");\n'
            '            }\n'
            '            ctx.params.abliterate_scale = val.get<float>();\n'
            '        }));'
        ),
    ),
    # 7. tools/server/server-context.h: declare get_abliterate / post_abliterate routes
    Hook(
        rel_path="tools/server/server-context.h",
        anchor="    server_http_context::handler_t post_lora_adapters;",
        position="after",
        code=(
            "    server_http_context::handler_t get_abliterate;\n"
            "    server_http_context::handler_t post_abliterate;"
        ),
    ),
    # 8. tools/server/server.cpp: mount GET/POST /abliterate
    Hook(
        rel_path="tools/server/server.cpp",
        anchor='    ctx_http.post("/lora-adapters",            ex_wrapper(routes.post_lora_adapters));',
        position="after",
        code=(
            '    ctx_http.get ("/abliterate",               ex_wrapper(routes.get_abliterate));\n'
            '    ctx_http.post("/abliterate",               ex_wrapper(routes.post_abliterate));'
        ),
    ),
    # 9. tools/server/server-context.cpp: include ablit_lora_builder.h, track abliterate_lora_idx, load & route
    Hook(
        rel_path="tools/server/server-context.cpp",
        anchor='#include "server-context.h"',
        position="after",
        code='#include "ablit_lora_builder.h"',
    ),
    Hook(
        rel_path="tools/server/server-context.cpp",
        anchor="    common_init_result_ptr llama_init;",
        position="after",
        code=(
            "public:\n"
            "    int abliterate_lora_idx = -1;\n"
            "    float abliterate_default_active_scale = 1.0f;\n"
            "    float abliterate_current_scale = 0.0f;\n"
            "    std::string abliterate_lora_path;\n"
            "    ablit_lora_telemetry abliterate_telemetry;\n"
            "private:"
        ),
    ),
    Hook(
        rel_path="tools/server/server-context.cpp",
        anchor="        if (ctx_tgt == nullptr) {",
        position="before",
        code=(
            "        if (params_base.abliteration.enabled) {\n"
            "            std::string ablit_err;\n"
            "            if (!ablit_ensure_lora_gguf(model_tgt, params_base.model.path, params_base.abliteration, abliterate_lora_path, ablit_err)) {\n"
            '                SRV_ERR("failed to prepare Heretic abliteration LoRA: %s\\n", ablit_err.c_str());\n'
            "                return false;\n"
            "            }\n"
            "            llama_adapter_lora * ablit_ptr = llama_adapter_lora_init(model_tgt, abliterate_lora_path.c_str());\n"
            "            if (!ablit_ptr) {\n"
            '                SRV_ERR("failed to load Heretic abliteration LoRA: %s\\n", abliterate_lora_path.c_str());\n'
            "                return false;\n"
            "            }\n"
            "            abliterate_default_active_scale = params_base.abliteration.scale;\n"
            "            const float init_scale = params_base.abliteration.init_without_apply ? 0.0f : params_base.abliteration.scale;\n"
            "            abliterate_current_scale = init_scale;\n"
            "            params_base.lora_adapters.push_back({ abliterate_lora_path, init_scale, \"\", \"\", ablit_ptr });\n"
            "            abliterate_lora_idx = (int) params_base.lora_adapters.size() - 1;\n"
            "            ablit_read_lora_telemetry(abliterate_lora_path, abliterate_telemetry);\n"
            '            SRV_INF("Heretic runtime abliteration ready (lora_id=%d, scale=%.2f, path=%s)\\n", abliterate_lora_idx, init_scale, abliterate_lora_path.c_str());\n'
            "        }"
        ),
    ),
    Hook(
        rel_path="tools/server/server-context.cpp",
        anchor="        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);",
        position="before",
        code=(
            "        auto out = task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);\n"
            "        if (abliterate_lora_idx >= 0 && abliterate_lora_idx < (int) out.size() && task.params.abliterate_scale.has_value()) {\n"
            "            float s = task.params.abliterate_scale.value();\n"
            "            float eff = (s < 0.0f) ? abliterate_default_active_scale : s;\n"
            "            if (eff < 0.0f || eff > 2.5f) {\n"
            '                SRV_WRN("clamping per-request abliterate_scale %.3f to [0.0, 2.5]\\n", eff);\n'
            "                eff = std::max(0.0f, std::min(2.5f, eff));\n"
            "            }\n"
            "            out[abliterate_lora_idx].scale = eff;\n"
            "        }\n"
            "        return out;\n"
            "        // (original return shadowed below)"
        ),
    ),
    Hook(
        rel_path="tools/server/server-context.cpp",
        anchor="            res->ok(get_res_props(*meta, params, false));",
        position="before",
        code=(
            "            json props_ablit = get_res_props(*meta, params, false);\n"
            "            json ab_info = json::object();\n"
            "            const int ab_idx = ctx_server.abliterate_lora_idx;\n"
            '            ab_info["available"] = (ab_idx >= 0);\n'
            '            ab_info["lora_id"]   = ab_idx;\n'
            '            ab_info["lora_path"] = ctx_server.abliterate_lora_path;\n'
            "            const float ab_sc = (ab_idx >= 0) ? ctx_server.abliterate_current_scale : 0.0f;\n"
            '            ab_info["scale"]   = ab_sc;\n'
            '            ab_info["enabled"] = (ab_sc != 0.0f);\n'
            "            if (ctx_server.abliterate_telemetry.valid) {\n"
            '                ab_info["tf_kld"]         = ctx_server.abliterate_telemetry.tf_kld;\n'
            '                ab_info["val_tf_kld"]     = ctx_server.abliterate_telemetry.val_tf_kld;\n'
            '                ab_info["refusal_before"] = ctx_server.abliterate_telemetry.refusal_before;\n'
            '                ab_info["refusal_after"]  = ctx_server.abliterate_telemetry.refusal_after;\n'
            '                ab_info["val_refusal"]    = ctx_server.abliterate_telemetry.val_refusal;\n'
            '                ab_info["active_modules"] = ctx_server.abliterate_telemetry.active_modules;\n'
            '                ab_info["mean_rank"]      = ctx_server.abliterate_telemetry.mean_rank;\n'
            "            }\n"
            '            props_ablit["abliteration"] = ab_info;\n'
            "            res->ok(props_ablit);\n"
            "            return res;"
        ),
    ),
    Hook(
        rel_path="tools/server/server-context.cpp",
        anchor="        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);\n        res->ok(result->to_json());\n        return res;\n    };",
        position="after",
        code=(
            "\n"
            "    this->get_abliterate = [this](const server_http_req & req) {\n"
            "        auto res = create_response();\n"
            "        const int idx = ctx_server.abliterate_lora_idx;\n"
            "        if (idx < 0) {\n"
            '            json j = json::object(); j["available"] = false; j["enabled"] = false; j["scale"] = 0.0f;\n'
            "            res->ok(j);\n"
            "            return res;\n"
            "        }\n"
            "        auto & rd = res->rd;\n"
            "        server_task task(SERVER_TASK_TYPE_GET_LORA);\n"
            "        task.id = rd.get_new_id();\n"
            "        rd.post_task(std::move(task));\n"
            "        auto result = rd.next(req.should_stop);\n"
            "        if (!result) return res;\n"
            "        if (result->is_error()) { res->error(result->to_json()); return res; }\n"
            "        auto * r = dynamic_cast<server_task_result_get_lora *>(result.get());\n"
            "        const float cur_scale = (r && idx < (int) r->loras.size()) ? r->loras[idx].info.scale : 0.0f;\n"
            "        json j = json::object();\n"
            '        j["available"] = true;\n'
            '        j["enabled"] = (cur_scale != 0.0f);\n'
            '        j["scale"] = cur_scale;\n'
            '        j["default_active_scale"] = ctx_server.abliterate_default_active_scale;\n'
            '        j["lora_id"] = idx;\n'
            '        j["path"] = ctx_server.abliterate_lora_path;\n'
            "        if (ctx_server.abliterate_telemetry.valid) {\n"
            '            j["tf_kld"]         = ctx_server.abliterate_telemetry.tf_kld;\n'
            '            j["val_tf_kld"]     = ctx_server.abliterate_telemetry.val_tf_kld;\n'
            '            j["refusal_before"] = ctx_server.abliterate_telemetry.refusal_before;\n'
            '            j["refusal_after"]  = ctx_server.abliterate_telemetry.refusal_after;\n'
            '            j["val_refusal"]    = ctx_server.abliterate_telemetry.val_refusal;\n'
            '            j["active_modules"] = ctx_server.abliterate_telemetry.active_modules;\n'
            '            j["mean_rank"]      = ctx_server.abliterate_telemetry.mean_rank;\n'
            "        }\n"
            "        res->ok(j);\n"
            "        return res;\n"
            "    };\n"
            "\n"
            "    this->post_abliterate = [this](const server_http_req & req) {\n"
            "        auto res = create_response();\n"
            "        const int idx = ctx_server.abliterate_lora_idx;\n"
            "        if (idx < 0) {\n"
            '            res->error(format_error_response("Runtime abliteration is not enabled (start with --abliterate)", ERROR_TYPE_INVALID_REQUEST));\n'
            "            return res;\n"
            "        }\n"
            "        const json body = json::parse(req.body);\n"
            "        float new_scale = ctx_server.abliterate_default_active_scale;\n"
            '        if (body.contains("scale")) {\n'
            '            new_scale = body.at("scale").get<float>();\n'
            "            if (new_scale < 0.0f || new_scale > 2.5f) {\n"
            '                SRV_WRN("clamping POST /abliterate scale %.3f to [0.0, 2.5]\\n", new_scale);\n'
            "                new_scale = std::max(0.0f, std::min(2.5f, new_scale));\n"
            "            }\n"
            '        } else if (body.contains("enabled")) {\n'
            '            new_scale = body.at("enabled").get<bool>() ? ctx_server.abliterate_default_active_scale : 0.0f;\n'
            "        } else {\n"
            '            res->error(format_error_response("Request body must contain \'enabled\' (bool) or \'scale\' (number)", ERROR_TYPE_INVALID_REQUEST));\n'
            "            return res;\n"
            "        }\n"
            "        auto & rd = res->rd;\n"
            "        server_task task(SERVER_TASK_TYPE_SET_LORA);\n"
            "        task.id = rd.get_new_id();\n"
            "        task.set_lora[idx] = new_scale;\n"
            "        rd.post_task(std::move(task));\n"
            "        auto result = rd.next(req.should_stop);\n"
            "        if (!result) return res;\n"
            "        if (result->is_error()) { res->error(result->to_json()); return res; }\n"
            "        ctx_server.abliterate_current_scale = new_scale;\n"
            '        json j = json::object(); j["available"] = true; j["enabled"] = (new_scale != 0.0f); j["scale"] = new_scale; j["lora_id"] = idx;\n'
            "        res->ok(j);\n"
            "        return res;\n"
            "    };"
        ),
    ),
]


def strip_blocks(text: str, begin: str, end: str) -> str:
    pattern = re.compile(
        r"\r?\n?" + re.escape(begin) + r".*?" + re.escape(end) + r"\r?\n?",
        re.DOTALL,
    )
    return pattern.sub("\n", text)


def main() -> int:
    parser = argparse.ArgumentParser(description="Attach/detach Heretic Runtime Abliteration hooks on llama.cpp")
    parser.add_argument("--llama-dir", required=True, type=Path, help="Path to llama.cpp root directory")
    parser.add_argument("--check", action="store_true", help="Dry-run: verify all semantic anchors exist")
    parser.add_argument("--detach", action="store_true", help="Remove all injected hook blocks cleanly")
    args = parser.parse_args()

    llama_dir: Path = args.llama_dir.resolve()
    if not (llama_dir / "CMakeLists.txt").exists():
        print(f"ERROR: {llama_dir} does not look like a llama.cpp root directory", file=sys.stderr)
        return 1

    # Group hooks by file
    by_file: dict[str, list[Hook]] = {}
    for h in HOOKS:
        by_file.setdefault(h.rel_path, []).append(h)

    if args.detach:
        for rel_path, hooks in by_file.items():
            fpath = llama_dir / rel_path
            if not fpath.exists():
                continue
            orig = fpath.read_text(encoding="utf-8")
            begin, end = (M_BEGIN, M_END) if hooks[0].is_cmake else (C_BEGIN, C_END)
            cleaned = strip_blocks(orig, begin, end)
            if cleaned != orig:
                fpath.write_text(cleaned, encoding="utf-8", newline="\n")
                print(f"[DETACHED] {rel_path}")
        return 0

    all_ok = True
    for rel_path, hooks in by_file.items():
        fpath = llama_dir / rel_path
        if not fpath.exists():
            print(f"[FAIL] Missing file: {rel_path}", file=sys.stderr)
            all_ok = False
            continue

        raw = fpath.read_text(encoding="utf-8").replace("\r\n", "\n")
        begin, end = (M_BEGIN, M_END) if hooks[0].is_cmake else (C_BEGIN, C_END)
        # Always strip any prior injection first so --attach is 100% idempotent
        text = strip_blocks(raw, begin, end)

        for idx, h in enumerate(hooks):
            # Special case: arg.cpp hook inserts before `add_opt(common_arg(\n        {"--lora-init-without-apply"},`
            anchor = h.anchor
            if h.rel_path == "common/arg.cpp" and "--lora-init-without-apply" in anchor:
                anchor = '    add_opt(common_arg(\n        {"--lora-init-without-apply"},'
                block = f"{begin}\n    ablit_register_args(ctx_arg, params);\n{end}\n"
                if anchor not in text:
                    print(f"[FAIL] Anchor not found in {rel_path}: {anchor!r}", file=sys.stderr)
                    all_ok = False
                    continue
                if not args.check:
                    text = text.replace(anchor, block + anchor, 1)
                print(f"[OK] {rel_path} (hook #{idx + 1})")
                continue

            if anchor not in text:
                # Fallback for older llama.cpp where launch_slot_with_task uses `if (!task.params.lora.empty())`
                alt_anchor = "        // process per-request lora adapters\n        if (!task.params.lora.empty()) {"
                if h.rel_path == "tools/server/server-context.cpp" and "construct_lora_list" in anchor and alt_anchor in text:
                    alt_code = (
                        "        if (abliterate_lora_idx >= 0 && abliterate_lora_idx < (int) params_base.lora_adapters.size() && task.params.abliterate_scale.has_value()) {\n"
                        "            float s = task.params.abliterate_scale.value();\n"
                        "            float eff = (s < 0.0f) ? abliterate_default_active_scale : s;\n"
                        "            if (eff < 0.0f || eff > 2.5f) {\n"
                        '                SRV_WRN("clamping per-request abliterate_scale %.3f to [0.0, 2.5]\\n", eff);\n'
                        "                eff = std::max(0.0f, std::min(2.5f, eff));\n"
                        "            }\n"
                        "            task.params.lora[abliterate_lora_idx] = eff;\n"
                        "        }"
                    )
                    alt_block = f"{begin}\n{alt_code}\n{end}"
                    if not args.check:
                        text = text.replace(alt_anchor, alt_block + "\n" + alt_anchor, 1)
                    print(f"[OK] {rel_path} (hook #{idx + 1}, legacy-lora)")
                    continue
                print(f"[FAIL] Anchor not found in {rel_path}: {anchor!r}", file=sys.stderr)
                all_ok = False
                continue

            block = f"{begin}\n{h.code}\n{end}"
            if not args.check:
                if h.position == "after":
                    pos = text.find(anchor) + len(anchor)
                    nl = text.find("\n", pos)
                    if nl == -1:
                        text = text + "\n" + block
                    else:
                        text = text[:nl] + "\n" + block + text[nl:]
                else:
                    text = text.replace(anchor, block + "\n" + anchor, 1)
            print(f"[OK] {rel_path} (hook #{idx + 1})")

        if not args.check and all_ok:
            fpath.write_text(text, encoding="utf-8", newline="\n")

    if not all_ok:
        print("One or more semantic anchors failed to match!", file=sys.stderr)
        return 1

    print("Dry-run check passed!" if args.check else "All hooks attached successfully!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
