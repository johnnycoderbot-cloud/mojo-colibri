#!/usr/bin/env bash
set -euo pipefail

: "${CONDA_PREFIX:?Run through a Pixi backend environment.}"

backend="${1:-}"
if [[ -z "$backend" ]]; then
    echo "usage: $0 openvino|vulkan [stress options]" >&2
    exit 2
fi
shift

case "$backend" in
    openvino)
        binary="/tmp/colibri-stress-openvino"
        g++ -O3 -std=c++17 -fopenmp -DSTRESS_OPENVINO \
            -I"$CONDA_PREFIX/include" \
            c/backend_openvino.cpp c/tools/stress_portable_backend.cpp \
            -L"$CONDA_PREFIX/lib" -Wl,-rpath,"$CONDA_PREFIX/lib" \
            -lopenvino -o "$binary"
        ;;
    vulkan)
        binary="/tmp/colibri-stress-vulkan"
        shader="/tmp/colibri-stress-vulkan.spv"
        object="/tmp/colibri-stress-vulkan.o"
        glslangValidator -V c/backend_vulkan.comp -o "$shader"
        cc -O3 -std=c11 -pthread -I"$CONDA_PREFIX/include" \
            -c c/backend_vulkan.c -o "$object"
        g++ -O3 -std=c++17 -fopenmp -DSTRESS_VULKAN \
            c/tools/stress_portable_backend.cpp "$object" \
            -L"$CONDA_PREFIX/lib" -Wl,-rpath,"$CONDA_PREFIX/lib" \
            -pthread -lvulkan -o "$binary"
        export COLI_VULKAN_SHADER="$shader"
        software_icd="$CONDA_PREFIX/share/vulkan/icd.d/lvp_icd.x86_64.json"
        if [[ -z "${VK_ICD_FILENAMES:-}" && -f "$software_icd" ]]; then
            export VK_ICD_FILENAMES="$software_icd"
        fi
        ;;
    *)
        echo "backend must be openvino or vulkan" >&2
        exit 2
        ;;
esac

exec "$binary" "$@"
