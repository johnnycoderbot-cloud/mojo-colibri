#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "Metal is available only on macOS; use the CPU, Vulkan, or OpenVINO build here." >&2
    exit 2
fi

make -C c clean
make -C c glm METAL=1 ARCH=native
