#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 /path/to/basalt [--detach]"
    exit 1
fi

BASALT_DIR="$(cd "$1" && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DETACH="${2:-}"

if [ "$DETACH" = "--detach" ]; then
    echo "[heretic-basalt] Detaching from $BASALT_DIR..."
    python3 "$SCRIPT_DIR/scripts/attach_basalt.py" "$BASALT_DIR" --detach
    rm -rf "$BASALT_DIR/abliterate-core"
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

echo "[heretic-basalt] Configuring and building Basalt..."
cmake -S "$BASALT_DIR" -B "$BASALT_DIR/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BASALT_DIR/build" -j --target basalt

echo "[heretic-basalt] Done! Run with: $BASALT_DIR/bin/basalt serve --config basalt_config_gemma4.json --abliterate on"
