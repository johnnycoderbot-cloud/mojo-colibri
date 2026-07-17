#!/usr/bin/env bash
set -euo pipefail

: "${CONDA_PREFIX:?Run this script through Pixi}"

cuda_arch="${COLIBRI_CUDA_ARCH:-native}"

cuda_args=(
    CUDA=1
    ARCH=native
    CUDA_ARCH="$cuda_arch"
    CUDA_HOME="$CONDA_PREFIX"
    NVCC="$CONDA_PREFIX/bin/nvcc"
)
link_flags="-lm -fopenmp -pthread -L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib -lcudart -lstdc++"

make -C c clean
make -C c glm "${cuda_args[@]}" LDFLAGS="$link_flags"
