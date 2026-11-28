#!/usr/bin/env python3
"""
Standalone Heretic -> llama.cpp .lora.gguf exporter.

Converts any Heretic PEFT LoRA adapter directory (ExportStrategy.ADAPTER — from either
ARA rank-50 or MPOA/Abliteration rank-1..3) into a llama.cpp-compatible .lora.gguf
ready for `llama-server --abliterate-file <adapter.lora.gguf>`.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert a Heretic PEFT LoRA adapter to llama.cpp .lora.gguf")
    parser.add_argument("--adapter-dir", required=True, type=Path, help="Path to Heretic exported PEFT LoRA directory")
    parser.add_argument("--base-model", required=True, help="HF model ID or local path to base model config")
    parser.add_argument("--out", required=True, type=Path, help="Output .lora.gguf file path")
    parser.add_argument("--outtype", default="f16", choices=["f32", "f16", "bf16", "q8_0"], help="Output tensor dtype")
    parser.add_argument("--llama-cpp-dir", required=True, type=Path, help="Path to llama.cpp containing convert_lora_to_gguf.py")
    args = parser.parse_args()

    converter = args.llama_cpp_dir / "convert_lora_to_gguf.py"
    if not converter.exists():
        print(f"ERROR: convert_lora_to_gguf.py not found at {converter}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(converter),
        "--base", str(args.base_model),
        "--outfile", str(args.out),
        "--outtype", args.outtype,
        str(args.adapter_dir),
    ]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
