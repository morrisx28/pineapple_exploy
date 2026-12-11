#!/usr/bin/env bash
# One-time Pi setup, without sudo: the official onnxruntime aarch64 release in
# ~/opt/onnxruntime. Everything else the controller needs is already on the Pi
# (gcc 13, cmake, Eigen, fmt, yaml-cpp, unitree_sdk2 in /opt/unitree_robotics)
# or is fetched by CMake (nlohmann_json headers, googletest).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/tools/pi_env.sh"

"${SSH[@]}" "$PI" bash -s -- "$ORT_VERSION" <<'EOF'
set -euo pipefail
version="$1"
dest="$HOME/opt/onnxruntime"
if [[ -f "$dest/VERSION_NUMBER" && "$(cat "$dest/VERSION_NUMBER")" == "$version" ]]; then
  echo "onnxruntime $version already in $dest"
  exit 0
fi
avail_mb=$(df -m --output=avail "$HOME" | tail -1)
if (( avail_mb < 400 )); then
  echo "only ${avail_mb} MB free; need ~400 MB for onnxruntime and the build" >&2
  exit 1
fi
mkdir -p "$HOME/opt"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
name="onnxruntime-linux-aarch64-$version"
url="https://github.com/microsoft/onnxruntime/releases/download/v$version/$name.tgz"
if command -v curl >/dev/null; then
  curl -fsSL -o "$tmp/ort.tgz" "$url"
elif command -v wget >/dev/null; then
  wget -q -O "$tmp/ort.tgz" "$url"
else
  python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' \
    "$url" "$tmp/ort.tgz"
fi
tar -xzf "$tmp/ort.tgz" -C "$tmp"
rm -rf "$dest"
mv "$tmp/$name" "$dest"
echo "installed onnxruntime $version in $dest ($(du -sh "$dest" | cut -f1))"
EOF
