#!/usr/bin/env bash
set -euo pipefail

make -C c olmoe-kernel-bench ARCH=native
iterations="${1:-20}"
for threads in 8 16 32; do
    for format in int8 int4 fp4-e2m1; do
        if [[ "$format" == "fp4-e2m1" ]]; then
            OMP_NUM_THREADS="$threads" IDOT=0 c/olmoe-kernel-bench "$format" "$iterations"
        else
            OMP_NUM_THREADS="$threads" IDOT=1 c/olmoe-kernel-bench "$format" "$iterations"
        fi
    done
done
