#!/usr/bin/env bash
set -euo pipefail

: "${CONDA_PREFIX:?Run this script with: pixi run -e vulkan build-colibri-vulkan}"

make -C c clean
make -C c glm \
    VULKAN=1 \
    ARCH=native \
    VULKAN_CFLAGS="-I$CONDA_PREFIX/include" \
    VULKAN_LDFLAGS="-L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib -lvulkan"
