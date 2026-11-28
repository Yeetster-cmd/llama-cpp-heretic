#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 /path/to/basalt [--detach]"
    echo "Env:   BASALT_MODELS='gemma4;qwen4exp' (or 'all')"
    exit 1
fi

BASALT_DIR="$(cd "$1" && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DETACH="${2:-}"
MODELS="${BASALT_MODELS:-gemma4;qwen4exp}"

if [ "$DETACH" = "--detach" ]; then
    echo "[heretic-basalt] Detaching from $BASALT_DIR..."
    python3 "$SCRIPT_DIR/scripts/attach_basalt.py" "$BASALT_DIR" --detach
    rm -rf "$BASALT_DIR/abliterate-core"
    rm -f "$BASALT_DIR/scripts/refusal_classifier.py"
    echo "[heretic-basalt] Detached cleanly."
    exit 0
fi

echo "[heretic-basalt] Installing Heretic ARA abliteration into $BASALT_DIR..."
rm -rf "$BASALT_DIR/abliterate-core"
cp -r "$SCRIPT_DIR/abliterate-core" "$BASALT_DIR/abliterate-core"
mkdir -p "$BASALT_DIR/scripts"
cp -f "$SCRIPT_DIR/scripts/refusal_classifier.py" "$BASALT_DIR/scripts/refusal_classifier.py"
chmod +x "$BASALT_DIR/scripts/refusal_classifier.py"

python3 "$SCRIPT_DIR/scripts/attach_basalt.py" "$BASALT_DIR"

BUILD_DIR="$BASALT_DIR/build"
if [ -f "$BUILD_DIR/CMakeCache.txt" ] && ! grep -q "CMAKE_HOME_DIRECTORY:INTERNAL=$BASALT_DIR$" "$BUILD_DIR/CMakeCache.txt"; then
    BUILD_DIR="$BASALT_DIR/build-ablit"
    echo "[heretic-basalt] Existing build/ points to another path; using $BUILD_DIR"
fi

echo "[heretic-basalt] Configuring and building Basalt (models=$MODELS)..."
cmake -S "$BASALT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release "-DBASALT_MODELS=$MODELS" -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build "$BUILD_DIR" -j --target basalt

echo "[heretic-basalt] Done! Run with:"
echo "  $BASALT_DIR/bin/basalt serve --config basalt_config_gemma4.json --abliterate on"
