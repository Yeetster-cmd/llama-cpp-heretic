#!/usr/bin/env bash
# Plug-and-play installer for Heretic ARA Runtime Abliteration on any unmodified llama.cpp
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ABLI_CORE_DIR="$SCRIPT_DIR/abliterate-core"
ATTACH_PY="$SCRIPT_DIR/scripts/attach.py"

usage() {
    cat <<EOF
Usage: $(basename "$0") <path-to-llama.cpp> [options]

Options:
  --detach            Cleanly remove all injected hooks (run before 'git pull')
  --check             Dry-run: verify all semantic hooks match this llama.cpp version
  --no-build          Attach hooks only (skip CMake configure/build)
  --build             (Default) Configure and build llama-server, llama-cli, and test-abliteration
  --build-dir <dir>   CMake build directory (default: build)
  --cuda              Force -DGGML_CUDA=ON (default: auto-detected if nvcc is in PATH)
  --cpu-only          Force -DGGML_CUDA=OFF
  -j <N>              Parallel build jobs (default: nproc)
  -h, --help          Show this help message

Examples:
  # Plug & Play attach + auto-build (auto-detects CUDA and CPU cores):
  $(basename "$0") /path/to/llama.cpp

  # Update upstream llama.cpp cleanly:
  $(basename "$0") /path/to/llama.cpp --detach
  git -C /path/to/llama.cpp pull
  $(basename "$0") /path/to/llama.cpp
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 1
fi

LLAMA_DIR=""
MODE="attach"
DO_BUILD=1
BUILD_DIR="build"
CUDA_FLAG="auto"
JOBS="$(nproc 2>/dev/null || echo 8)"

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --check) MODE="check"; shift ;;
        --detach) MODE="detach"; shift ;;
        --build) DO_BUILD=1; shift ;;
        --no-build) DO_BUILD=0; shift ;;
        --build-dir) BUILD_DIR="$2"; shift 2 ;;
        --cuda) CUDA_FLAG="ON"; shift ;;
        --cpu-only) CUDA_FLAG="OFF"; shift ;;
        -j) JOBS="$2"; shift 2 ;;
        -*) echo "Unknown option: $1" >&2; usage; exit 1 ;;
        *)
            if [[ -z "$LLAMA_DIR" ]]; then
                LLAMA_DIR="$1"
            else
                echo "Unexpected argument: $1" >&2; usage; exit 1
            fi
            shift
            ;;
    esac
done

if [[ -z "$LLAMA_DIR" || ! -f "$LLAMA_DIR/CMakeLists.txt" ]]; then
    echo "ERROR: '$LLAMA_DIR' does not look like a llama.cpp root directory." >&2
    exit 1
fi

LLAMA_DIR="$(cd "$LLAMA_DIR" && pwd)"

if [[ "$MODE" == "detach" ]]; then
    echo "==> Detaching Heretic ARA hooks from $LLAMA_DIR..."
    python3 "$ATTACH_PY" --llama-dir "$LLAMA_DIR" --detach
    echo "==> Done! $LLAMA_DIR is clean for upstream git pull."
    exit 0
fi

if [[ "$MODE" == "check" ]]; then
    echo "==> Checking semantic hooks against $LLAMA_DIR..."
    python3 "$ATTACH_PY" --llama-dir "$LLAMA_DIR" --check
    exit 0
fi

echo "==> Checking semantic hooks against $LLAMA_DIR..."
python3 "$ATTACH_PY" --llama-dir "$LLAMA_DIR" --check

echo "==> Attaching Heretic ARA Runtime Abliteration hooks..."
python3 "$ATTACH_PY" --llama-dir "$LLAMA_DIR"

if [[ "$DO_BUILD" -eq 1 ]]; then
    if [[ "$CUDA_FLAG" == "auto" ]]; then
        if command -v nvcc >/dev/null 2>&1; then
            CUDA_FLAG="ON"
        else
            CUDA_FLAG="OFF"
        fi
    fi

    echo "==> Configuring CMake in $LLAMA_DIR/$BUILD_DIR (GGML_CUDA=$CUDA_FLAG)..."
    cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/$BUILD_DIR" \
        -DGGML_CUDA="$CUDA_FLAG" \
        -DHERETIC_ABLITERATE_DIR="$ABLI_CORE_DIR"

    echo "==> Building llama-server, llama-cli, and test-abliteration (-j$JOBS)..."
    cmake --build "$LLAMA_DIR/$BUILD_DIR" --target llama-server llama-cli test-abliteration -j"$JOBS"

    echo "==> Running Heretic ARA math unit tests..."
    "$LLAMA_DIR/$BUILD_DIR/bin/test-abliteration"

    echo ""
    echo "==> SUCCESS! Binaries ready:"
    echo "    $LLAMA_DIR/$BUILD_DIR/bin/llama-server --abliterate on|off [--abliterate-trials 50] [--abliterate-device gpu|cpu]"
    echo "    $LLAMA_DIR/$BUILD_DIR/bin/llama-cli    --abliterate on|off ..."
else
    echo ""
    echo "==> Hooks attached! To build, run:"
    echo "    cmake -S \"$LLAMA_DIR\" -B \"$LLAMA_DIR/$BUILD_DIR\" -DGGML_CUDA=ON -DHERETIC_ABLITERATE_DIR=\"$ABLI_CORE_DIR\""
    echo "    cmake --build \"$LLAMA_DIR/$BUILD_DIR\" --target llama-server llama-cli -j$JOBS"
fi
