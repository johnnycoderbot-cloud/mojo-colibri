# Automatic AI runtime routing

## What this is

The runtime router is the front door for local model execution. A user gives it
a model; it detects the model format, operating system, installed runtimes, and
working hardware paths, then launches the fastest compatible path that has
actually passed calibration.

It is designed to solve a common local-AI problem: having a CPU, GPU, NPU, lots
of RAM, and several runtimes does not mean one program can safely split every
graph across all of them. Each model format and operator set has different
requirements. The router makes that choice once, measures comparable choices,
caches the result for that exact model and hardware, and falls back after a
failure.

CUDA and NVIDIA hardware are not dependencies. An NVIDIA GPU can still be used
through Vulkan or Windows DirectML, just like compatible AMD and Intel GPUs.

## How the automatic choice works

```text
model path
   |
   +-- inspect format: Colibri / GGUF / ONNX / MLIR / VMFB / repository
   +-- inspect hardware: CPU / RAM / Vulkan / OpenVINO / Metal / framework devices
   +-- inspect installed adapters
   |
   v
reject incompatible paths
   |
   v
benchmark comparable healthy paths on first use
   |
   v
choose measured winner -> launch -> fall back if it fails
                          |
                          +-- save result by model + hardware + task
```

The cache is `%LOCALAPPDATA%\colibri\routes.json` on Windows and
`$XDG_CACHE_HOME/colibri/routes.json` (or `~/.cache/colibri/routes.json`) on
Linux and macOS. A model change, hardware/driver change, different task, or
explicit cache removal triggers a new decision. A recent failed path is
temporarily demoted so the same crash is not repeated on every launch.

The selector optimizes completed work, not device-usage percentages. Keeping a
GPU at 100% while making a small graph slower is not efficient. For example, a
small ONNX graph may be faster on a many-core CPU because GPU dispatch overhead
is larger than the computation; calibration is allowed to choose CPU.

## Runtime paths

| Model/path | Automatic native target | Fallback | Notes |
|---|---|---|---|
| Colibri converted sparse MoE | Vulkan, OpenVINO, Metal, or CPU according to the compiled engine and hardware | CPU | Colibri controls RAM-resident and streamed expert tiers. |
| ONNX | Installed ONNX Runtime execution providers, measured against one another | CPU EP | Windows installs DirectML; Windows ML-compatible providers can be discovered when installed. |
| GGUF | Current upstream llama.cpp | llama.cpp CPU layers | Vulkan/Metal/SYCL builds are detected from the binary rather than assumed. |
| MLIR / VMFB | IREE Vulkan or LLVM-CPU when its compiler and runner CLIs are installed | another compatible runtime, if any | Experimental opt-in adapter; IREE does not provide a Direct3D backend here. |
| supported repository model | MAX Engine when installed on a supported OS | format-specific runtime | MAX/Mojo remains optional. Native Windows uses Colibri/ONNX/llama.cpp instead of requiring WSL. |
| Browser model | Fable Gemma 4 custom WebGPU kernels | WebLLM portable model catalog | Runs inside the browser with no local inference server. The browser and WebGPU adapter control device access. |

The browser route is selected in the web interface and is intentionally separate
from the native CLI router. Browser security does not allow the native router to
take over arbitrary web workloads, and the web page cannot schedule unrelated
desktop applications. Within the WebGPU workspace, the exact Fable kernel path
is the default. Apple adapters receive the original M4-tuned commit; other
adapters receive the correctness-patched profile. The portable WebLLM path then
chooses a compatible shader variant from the detected adapter features.

DirectML is a supported native Windows compatibility path, but Microsoft now
recommends Windows ML for new Windows deployment work and keeps DirectML in
sustained engineering. The router therefore identifies the execution provider,
benchmarks it, and never calls every Windows GPU path “Windows ML” merely for
marketing.

## Install

Native Windows PowerShell:

```powershell
.\scripts\install-ai-runtime.ps1
```

This creates `c\mio_env`, installs ONNX Runtime DirectML without CUDA, installs
the current upstream llama.cpp package when `winget` is available, builds the
best detected Colibri backend, and prints the adapters that are truly runnable.
Use `-SkipLlama` or `-SkipColibriBuild` when managing those components yourself.

Linux or macOS:

```bash
bash scripts/install-ai-runtime.sh
```

The portable installer creates the same isolated environment, installs ONNX
Runtime CPU, and builds the native Colibri choice (Vulkan on compatible Linux,
Metal on compatible macOS, otherwise CPU). IREE, OpenVINO, and MAX are optional
toolchains; installing their official packages makes them discoverable without
changing application code.

## Use

List what this computer can actually run:

```powershell
.\c\mio_env\Scripts\python.exe .\scripts\auto-route.py adapters
```

Show the choice without launching:

```powershell
.\c\mio_env\Scripts\python.exe .\scripts\auto-route.py plan D:\AI\Models\model.onnx
```

Run any recognized local model. The task is inferred from its format:

```powershell
.\c\mio_env\Scripts\python.exe .\scripts\auto-route.py run D:\AI\Models\model.onnx
.\c\mio_env\Scripts\python.exe .\scripts\auto-route.py run D:\AI\Models\model.gguf --prompt "Hello"
.\c\mio_env\Scripts\python.exe .\scripts\auto-route.py serve D:\AI\Models\colibri-model
```

Force a path for debugging or comparison:

```powershell
.\c\mio_env\Scripts\python.exe .\scripts\auto-route.py run model.onnx --runtime onnxruntime
.\c\mio_env\Scripts\python.exe .\scripts\auto-route.py run model.gguf --runtime llama.cpp
.\c\mio_env\Scripts\python.exe .\scripts\auto-route.py run converted-model --runtime colibri --device-backend cpu
```

Calibrate comparable paths explicitly:

```powershell
.\c\mio_env\Scripts\python.exe .\scripts\auto-route.py calibrate model.onnx --repetitions 20
```

ONNX accelerator calibration compares numerical output to the CPU reference.
A fast result that fails correctness is recorded as a failed path, not selected.

## Training, fine-tuning, quantization, and data work

Model-runtime routing covers compiled inference and serving. The lifecycle
planner covers the surrounding work because training frameworks have different
device APIs:

```powershell
.\c\mio_env\Scripts\python.exe .\scripts\ai-pipeline.py plan
.\c\mio_env\Scripts\python.exe .\scripts\ai-pipeline.py run --activity training -- python train.py
.\c\mio_env\Scripts\python.exe .\scripts\ai-pipeline.py run --activity quantization -- python quantize.py
.\c\mio_env\Scripts\python.exe .\scripts\ai-pipeline.py run --activity machine-learning -- python fit.py
.\c\mio_env\Scripts\python.exe .\scripts\ai-pipeline.py run --activity image-generation -- python generate_image.py
.\c\mio_env\Scripts\python.exe .\scripts\ai-pipeline.py run --activity video-generation -- python generate_video.py
```

For inference/evaluation, `--model` connects the lifecycle planner directly to
the format-aware router, so no child program is required:

```powershell
python .\scripts\ai-pipeline.py --model D:\AI\Models\model.onnx run --activity inference
```

The planner probes frameworks in isolated processes and sets their device and
thread environment. It currently understands PyTorch (including DirectML), JAX,
TensorFlow, scikit-learn, and MAX availability. A device that has no installed
framework/provider is reported but is not falsely described as active. NPU and
TPU execution require an installed local provider or explicit remote adapter.

Image and video placement covers diffusion/transformer denoisers, attention,
VAE/decoder graphs, and frame-batched temporal work through the installed
framework adapter. The project does not pretend that an arbitrary diffusion
checkpoint has a universal request schema: the user's model-specific runner
(for example a Diffusers or another native pipeline) is launched inside the
selected environment. The lifecycle stress suite executes real convolutional
image latents and multi-frame temporal batches on that selected device.

## RAM-first rule

Physical RAM is always preferred over disk when the model safely fits. Colibri
computes a RAM budget from currently available memory, reserves space for the
operating system, activations, and KV cache, and retains all experts when they
fit. Storage becomes the source for the initial load and later cache misses—not
an artificial requirement. Smaller computers automatically use a bounded LRU
RAM tier and stream only the missing experts.

The router does not create a RAM disk: copying weights into a RAM disk would
consume memory twice when the runtime already uses mapped files and the OS page
cache. The efficient rule is to retain live weights and hot pages in real RAM.

## Precision and quality

Routing is separate from quantization. FP32, FP16/BF16, FP8, FP4 E2M1, INT8,
INT4, and INT32 describe different storage or arithmetic choices; they are not
interchangeable. Colibri records the selected format, uses INT32 or FP32
accumulation where required, and verifies reconstruction during conversion.
The user chooses or approves a quantized model; the router does not silently
lower precision simply to make a model fit.

OLMoE token-oracle evaluation is strict by default: every requested token and
the first generated token must match, otherwise the evaluator exits non-zero
and the router records a failed path. A deliberate quality study can lower the
threshold with `--oracle-min-match 0.90`; this is an explicit user decision,
not an automatic production downgrade. Conversion shards are replaced
atomically and `colibri_config.json` is published only after all shards finish,
so an interrupted conversion is never advertised as runnable.

## Experimental llama.cpp forks

The “Fable 5” fork shown in the supplied video remains an opt-in benchmark
candidate, not a default. Its published changes pin POSIX-mapped weights for
CUDA DMA and overlap CUDA expert transfers. That condition does not match native
Windows/Vulkan, and the fork can lag current upstream llama.cpp. The adapter is
therefore compatible only on Linux with a detected CUDA build and only wins
after a same-model benchmark. Current upstream llama.cpp remains the default on
this Windows machine and already exposes the current Gemma 4 MTP/draft features.

## Boundaries

- One graph is not automatically split across every device. That is safe only
  when a runtime supports the model's operators, transfers, memory ownership,
  and synchronization.
- “Detected” is different from “usable.” Selection requires a compiled engine
  or installed execution provider.
- IREE is a Vulkan/CPU/Metal compiler route here, not a DirectX replacement.
- Mojo is the controller language and MAX is an optional graph/runtime stack;
  neither is required for native Windows execution.

Primary references: [Windows ML overview](https://learn.microsoft.com/windows/ai/new-windows-ml/overview),
[Windows ML execution providers](https://learn.microsoft.com/windows/ai/new-windows-ml/initialize-execution-providers),
[ONNX Runtime DirectML requirements](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html),
[IREE deployment backends](https://iree.dev/guides/deployment-configurations/),
[llama.cpp](https://github.com/ggml-org/llama.cpp), and
[MAX packages](https://docs.modular.com/max/packages).
