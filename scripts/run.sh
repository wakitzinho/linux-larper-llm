#!/usr/bin/env bash
# NixOS launcher: run a script with the .venv python plus the library paths
# that pip wheels expect but NixOS does not put on the default search path.
#
#   ./scripts/run.sh scripts/sample.py --adapter out/adapter --load-4bit --interactive
#
# Sets:
#   /run/opengl-driver/lib  -> libcuda.so.1 (the NVIDIA driver), used by torch
#                              and bitsandbytes
#   <gcc>/lib               -> libstdc++.so.6, needed by the torch/transformers
#                              wheels; taken from the venv python's closure so
#                              no store hash is hardcoded
set -euo pipefail
cd "$(dirname "$0")/.."

PY=".venv/bin/python"
if [[ ! -x $PY ]]; then
    echo "no .venv/python found - see kaggle/README.md section 7" >&2
    exit 1
fi

libs=()
if [[ -d /run/opengl-driver/lib ]]; then
    libs+=("/run/opengl-driver/lib")
fi

# NixOS: pip wheels link against libstdc++, which is not on the default path.
# Ask nix-store for the closure of the real interpreter we are about to run.
gcc_lib="$(nix-store -qR "$(readlink -f "$PY")" 2>/dev/null \
    | grep -E 'gcc-[0-9.]+-lib$' | head -n1 || true)"
if [[ -n $gcc_lib ]]; then
    libs+=("$gcc_lib/lib")
fi

if ((${#libs[@]})); then
    joined="$(IFS=:; echo "${libs[*]}")"
    export LD_LIBRARY_PATH="$joined${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec "$PY" "$@"
