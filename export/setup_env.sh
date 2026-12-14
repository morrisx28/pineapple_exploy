#!/usr/bin/env bash
# Create export/.venv-rpo: rpo_rl_mjlab's locked dependencies (CUDA 12.8
# torch), mjlab itself (editable) and exploy, pinned. The name differs from
# main's export/.venv (pineapple_rl_mjlab), so the two can live side by side in
# one checkout. VENV and MJLAB override the defaults.
#
# The lock is reused rather than resolved again: a fresh resolve picks torch and
# warp builds that need a newer NVIDIA driver than the workstation has.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
MJLAB="${MJLAB:-/home/csl/test/rpo_rl_mjlab}"
EXPLOY_REV="a02905cf173077023e849267115efab8c9b1e620"
VENV="${VENV:-$HERE/.venv-rpo}"

uv venv --python 3.12 "$VENV"
REQS="$(mktemp)"
trap 'rm -f "$REQS"' EXIT
uv export --project "$MJLAB" --frozen --extra cu128 --no-dev --no-emit-project \
  --no-hashes > "$REQS"
uv pip install --python "$VENV/bin/python" -r "$REQS" \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$VENV/bin/python" --no-deps -e "$MJLAB"
uv pip install --python "$VENV/bin/python" \
  "exploy @ git+https://github.com/rai-opensource/exploy.git@$EXPLOY_REV" \
  onnx onnxruntime
uv pip install --python "$VENV/bin/python" --no-deps -e "$HERE"
echo "Created $VENV"
