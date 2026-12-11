#!/usr/bin/env bash
# Configure, build and test the controller on the Pi (after sync_to_pi.sh).
#   tools/pi_build.sh            build + ctest
#   tools/pi_build.sh --no-test  build only
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/tools/pi_env.sh"
RUN_TESTS=1
[[ "${1:-}" == "--no-test" ]] && RUN_TESTS=0

"${SSH[@]}" "$PI" bash -s -- "$PI_DIR" "$RUN_TESTS" <<'EOF'
set -euo pipefail
cd "$HOME/$1/controller"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -Donnxruntime_ROOT="$HOME/opt/onnxruntime" > build.log 2>&1 \
  || { tail -40 build.log; exit 1; }
cmake --build build -j3 >> build.log 2>&1 || { grep -E "error|Error" -A3 build.log | head -60; exit 1; }
echo "built $(ls build/pineapple_exploy_controller) ($(du -sh build | cut -f1) build dir, $(df -h --output=avail ~ | tail -1 | tr -d ' ') free)"
if [[ "$2" == 1 ]]; then
  ctest --test-dir build --output-on-failure
fi
EOF
