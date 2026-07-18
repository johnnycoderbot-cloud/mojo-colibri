#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${COLI_MODEL:-}" ]]; then
    echo "Set COLI_MODEL to a converted Colibri model directory." >&2
    exit 2
fi

host="${COLIBRI_HOST:-127.0.0.1}"
port="${COLIBRI_PORT:-8000}"
model_id="${COLIBRI_MODEL_ID:-colibri-local}"
api_key="${COLI_API_KEY:-local-secret}"
backend="${COLIBRI_BACKEND:-auto}"
utilization="${COLI_UTILIZATION:-adaptive}"

case "$backend" in
    auto|cpu|metal|vulkan|openvino) ;;
    *)
        echo "COLIBRI_BACKEND must be auto, cpu, metal, vulkan, or openvino." >&2
        exit 2
        ;;
esac

# This integration is intentionally free of the optional CUDA path inherited
# from upstream Colibri. Clear stale shell settings before launching.
export COLI_CUDA=0
unset COLI_GPU COLI_GPUS CUDA_DENSE CUDA_EXPERT_GB

if [[ "$backend" == "vulkan" && -z "${VK_ICD_FILENAMES:-}" && -n "${CONDA_PREFIX:-}" ]]; then
    software_icd="$CONDA_PREFIX/share/vulkan/icd.d/lvp_icd.x86_64.json"
    if ! compgen -G '/usr/share/vulkan/icd.d/*.json' >/dev/null && [[ -f "$software_icd" ]]; then
        export VK_ICD_FILENAMES="$software_icd"
    fi
fi

args=(
    serve
    --model "$COLI_MODEL"
    --host "$host"
    --port "$port"
    --model-id "$model_id"
    --api-key "$api_key"
    --backend "$backend"
    --utilization "$utilization"
    --auto-tier
)

if [[ -n "${COLIBRI_RAM_GB:-}" ]]; then
    args+=(--ram "$COLIBRI_RAM_GB")
fi

exec python3 c/coli "${args[@]}"
