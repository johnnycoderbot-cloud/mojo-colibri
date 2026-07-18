#!/usr/bin/env bash
set -euo pipefail

: "${CONDA_PREFIX:?Run this script with: pixi run -e openvino test-colibri-openvino}"

make -C c openvino-test \
    OPENVINO_CFLAGS="-I$CONDA_PREFIX/include" \
    OPENVINO_LDFLAGS="-L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib -lopenvino -lstdc++"
