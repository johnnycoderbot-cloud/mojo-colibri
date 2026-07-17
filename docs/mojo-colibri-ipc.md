# Mojo + Colibri local IPC

This project runs Colibri as a persistent OpenAI-compatible service and uses
Mojo as a local controller. HTTP is intentionally bound to loopback; its
overhead is negligible relative to model inference, but Python interop is not
zero-cost.

Pixi stores the managed environment in its detached cache. This keeps Mojo's
Python bridge away from environment paths containing spaces while the lock file
remains in the project for reproducibility.

## Verify the toolchains

```bash
pixi run mojo --version
pixi run check-mojo-gpu
pixi run build-colibri-cuda
pixi run test-colibri
pixi run test-colibri-cuda
pixi run check-mojo-client
pixi run test-ipc
```

`build-colibri-cuda` uses the project-local CUDA 13.3 compiler and targets the
detected GPU by default. Set `COLIBRI_CUDA_ARCH` (for example, `sm_86` for an
RTX 3070) to select an architecture explicitly. `build-colibri` remains
available for a CPU-only binary.

## Start Colibri

Point `COLI_MODEL` at a converted model directory. Colibri detects available
resources by default. Optional RAM and VRAM values are placement budgets, not
eager allocations.

```bash
export COLI_MODEL=/path/to/colibri-model
export COLI_API_KEY=local-secret
pixi run start-colibri
```

For a system with roughly 512 GiB of RAM and an 8 GB RTX 3070, conservative
explicit budgets are:

```bash
export COLIBRI_RAM_GB=448
export COLIBRI_VRAM_GB=6
export COLIBRI_CUDA_ARCH=sm_86
```

The model directory is needed only when starting the real server. No large
model is required to build or test the client and Colibri runtime.

`pixi run test-ipc` launches a temporary OpenAI-compatible mock endpoint and
proves the complete Mojo request/response path without model weights.

## Send a request from Mojo

In a second terminal:

```bash
export COLI_API_KEY=local-secret
export COLIBRI_PROMPT='Summarize the NUMA topology of this server.'
pixi run run-mojo-client
```

The client targets
`http://127.0.0.1:8000/v1/chat/completions` by default. Override
`COLIBRI_URL` or `COLIBRI_MODEL_ID` when needed.
