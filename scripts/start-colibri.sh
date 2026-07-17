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
gpu="${COLIBRI_GPU:-auto}"

args=(
    serve
    --model "$COLI_MODEL"
    --host "$host"
    --port "$port"
    --model-id "$model_id"
    --api-key "$api_key"
    --gpu "$gpu"
    --auto-tier
)

if [[ -n "${COLIBRI_RAM_GB:-}" ]]; then
    args+=(--ram "$COLIBRI_RAM_GB")
fi

if [[ -n "${COLIBRI_VRAM_GB:-}" ]]; then
    args+=(--vram "$COLIBRI_VRAM_GB")
fi

exec python3 c/coli "${args[@]}"
