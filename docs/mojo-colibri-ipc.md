# Mojo + Colibri local IPC

This project runs Colibri as a persistent OpenAI-compatible service and uses
Mojo as a local controller. The controller is backend-neutral: CPU, Vulkan,
OpenVINO, and Metal all expose the same local endpoint. HTTP is bound to
loopback by default.

The default configuration is CPU-first and contains no CUDA dependency. The
launcher clears inherited CUDA settings before starting Colibri, so NVIDIA
hardware is never required.

Pixi stores each managed environment in its detached cache. This keeps Mojo's
Python bridge away from paths containing spaces while `pixi.lock` keeps every
environment reproducible.

## Backend behavior

- `cpu` is the required baseline and runs the complete model.
- `vulkan` uses a standard Khronos compute shader for resident f32, int8,
  int4, and int2 matrix operations. Streaming experts use CPU fallback.
- `openvino` constructs equivalent OpenVINO graphs. It defaults to the CPU and
  can target an installed Intel GPU or NPU plugin.
- `metal` uses Colibri's existing Apple GPU backend on macOS.

The Vulkan environment includes Mesa llvmpipe for correctness testing when no
hardware Vulkan driver is available. A real Vulkan device and driver are still
needed for GPU acceleration. Backend failure never changes model precision;
the affected tensor returns to the native CPU implementation.

## Verify CPU and Mojo

```bash
pixi install
pixi run mojo --version
pixi run build-colibri
pixi run test-colibri
pixi run check-mojo-client
pixi run test-ipc
```

`test-ipc` launches a temporary authenticated endpoint and proves the complete
Mojo request/response path without model weights.

## Verify Vulkan

```bash
pixi install -e vulkan
pixi run -e vulkan check-backends
pixi run -e vulkan build-colibri-vulkan
pixi run -e vulkan test-colibri-vulkan
```

At runtime the Vulkan loader uses a system hardware driver when one is
installed. `COLI_VULKAN_DEVICE` selects a physical-device index and
`COLI_VULKAN_SHADER` overrides the generated SPIR-V file location.

## Verify OpenVINO

```bash
pixi install -e openvino
pixi run -e openvino check-backends
pixi run -e openvino build-colibri-openvino
pixi run -e openvino test-colibri-openvino
```

The default OpenVINO device is `CPU`. To request an installed Intel accelerator:

```bash
export COLI_OPENVINO_DEVICE=GPU  # or NPU
```

OpenVINO defaults to accuracy execution mode so an installed plugin cannot
silently reduce precision. `COLI_OPENVINO_MODE=performance` is an explicit
opt-in for workloads that have passed their own output oracle.

## Build Metal

On macOS:

```bash
make -C c clean
make -C c glm METAL=1 ARCH=native
```

## Start Colibri

Point `COLI_MODEL` at a converted model directory, choose the backend matching
the binary just built, and start the local service:

```bash
export COLI_MODEL=/path/to/colibri-model
export COLI_API_KEY=choose-a-private-key
export COLIBRI_BACKEND=cpu  # cpu, vulkan, openvino, or metal
pixi run start-colibri
```

Use `pixi run -e vulkan start-colibri` or
`pixi run -e openvino start-colibri` for those optional environments. Colibri
automatically selects a safe RAM budget. `COLIBRI_RAM_GB` can provide an
explicit placement budget; it is not an eager allocation.

For OLMoE experiments, `c/olmoe auto auto ...` separately selects a safe
expert-cache capacity from currently available physical RAM and reads the
declared INT8, INT4, or FP4 format from `colibri_config.json`. If all experts
fit, the cache retains all of them and disk is touched only on initial misses.

The model directory is needed only for the real server. Model weights are not
downloaded during builds or correctness tests.

## Send a request from Mojo

In a second terminal:

```bash
export COLI_API_KEY=choose-a-private-key
export COLIBRI_PROMPT='Summarize the NUMA topology of this server.'
pixi run run-mojo-client
```

The client targets `http://127.0.0.1:8000/v1/chat/completions` by default.
Override `COLIBRI_URL` or `COLIBRI_MODEL_ID` when needed.
