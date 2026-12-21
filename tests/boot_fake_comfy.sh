#!/bin/sh
# Start a throwaway ComfyUI with this pack and the fake skill, for tests/e2e_comfy.py.
#   sh tests/boot_fake_comfy.sh <ComfyUI checkout> <work dir> [port]      (run with ComfyUI's Python on PATH as python)
# The work dir gets base/ (custom_nodes, input, output, user) and media/; nothing outside it is written.
set -eu
pack=$(cd "$(dirname "$0")/.." && pwd)
comfy=$(cd "$1" && pwd)
work=$(mkdir -p "$2" && cd "$2" && pwd)
port=${3:-8199}
python=${PYTHON:-python}
mkdir -p "$work/base/custom_nodes"
ln -sfn "$pack" "$work/base/custom_nodes/ComfyUI-MiniMax-H3-Mac"
"$python" "$pack/tests/make_media.py" "$work/media" >/dev/null
cd "$comfy"
H3_SKILL_DIR="$pack/tests/fake_skill" H3_FAKE_MEDIA="$work/media" H3_FAKE_PY="$(command -v python3)" \
  exec "$python" main.py --cpu --base-directory "$work/base" --port "$port" --disable-auto-launch
