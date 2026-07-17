#!/usr/bin/env bash
set -euo pipefail

python scripts/mock_colibri_server.py &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT

for _ in {1..50}; do
    if curl --silent --fail http://127.0.0.1:18080/v1/models >/dev/null; then
        break
    fi
    sleep 0.1
done

export COLIBRI_URL=http://127.0.0.1:18080/v1/chat/completions
export COLIBRI_MODEL_ID=colibri-local
export COLI_API_KEY=local-secret

response="$(mojo mojo/colibri_client.mojo)"
printf '%s\n' "$response"
grep --quiet "Mojo to Colibri IPC is working" <<<"$response"
