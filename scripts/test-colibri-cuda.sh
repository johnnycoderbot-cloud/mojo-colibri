#!/usr/bin/env bash
set -euo pipefail

: "${CONDA_PREFIX:?Run this script through Pixi}"

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cuda_arch="${COLIBRI_CUDA_ARCH:-native}"

make -C c cuda-test \
    CUDA=1 \
    ARCH=native \
    CUDA_ARCH="$cuda_arch" \
    CUDA_HOME="$CONDA_PREFIX" \
    NVCC="$CONDA_PREFIX/bin/nvcc"
