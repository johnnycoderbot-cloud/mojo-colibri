#!/usr/bin/env bash
set -euo pipefail

: "${CONDA_PREFIX:?Run this script with: pixi run -e vulkan test-colibri-vulkan}"

# The Vulkan feature includes Mesa llvmpipe so correctness tests work on a
# machine without a configured GPU driver. A caller-provided ICD always wins.
software_icd="$CONDA_PREFIX/share/vulkan/icd.d/lvp_icd.x86_64.json"
if [[ -z "${VK_ICD_FILENAMES:-}" && -f "$software_icd" ]]; then
    export VK_ICD_FILENAMES="$software_icd"
fi

make -C c vulkan-test \
    VULKAN_CFLAGS="-I$CONDA_PREFIX/include" \
    VULKAN_LDFLAGS="-L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib -lvulkan"
