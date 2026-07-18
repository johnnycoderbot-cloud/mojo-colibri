# Browser-native WebGPU

## What this path is

Instinct AI has a browser execution path in addition to its native Colibri,
ONNX Runtime, llama.cpp, IREE, and optional MAX paths. WebGPU lets JavaScript
submit compute work to the GPU through the browser. On Windows that normally
maps through the browser's Direct3D 12 implementation; macOS normally maps to
Metal; Linux browser implementations commonly map to Vulkan.

No inference server handles the prompt. The page, JavaScript, tokenizer, and
model weights are still downloaded on first use. The weights then live in
browser-managed cache storage and active tensors live in GPU memory while the
model is loaded.

```text
Instinct AI WebGPU tab
        |
        +-- Fable Gemma 4 (default)
        |      static page + custom WGSL kernels
        |                       |
        |                       v
        |                 browser WebGPU -> GPU driver
        |
        +-- portable fallback
               WebLLM worker + selected q4 model
                                |
                                v
                          browser WebGPU -> GPU driver
```

## The two browser paths

| Path | Purpose | Runtime |
|---|---|---|
| **Fable Gemma 4** | The high-speed implementation shown in the Gemma browser demonstration | Two exact commits of `webml-community/gemma-4-webgpu-kernels`: original M4-tuned kernels on Apple, correctness-patched kernels elsewhere |
| **Portable models** | General browser fallback for smaller Gemma, Qwen, Llama, and SmolLM choices | Apache-2.0 WebLLM in a dedicated Web Worker, lazy-loaded only when selected |

The Fable path is the default. The portable path is not described as the
source of the reported Gemma 4 speed.

## Automatic Fable profile

| Detected adapter | Commit | Policy |
|---|---|---|
| Apple | `158f16a` | Preserve the original Fable subgroup kernels that were measured at approximately 250–255 tok/s on M4 Max. |
| NVIDIA, AMD, Intel, unknown | `a632b11` | Disable the currently unsafe subgroup and subgroup-matrix paths and use the portable workgroup kernels. |

Both directories are Git submodules pointing to the exact upstream repository.
The browser requests a high-performance adapter, reads its reported identity,
and selects the profile without asking the user.

## Why a patched upstream commit is pinned

The upstream `main` commit `158f16a` loaded on Windows in testing, but its
first generation produced a repetitive corrupted loop. The live counter
showed roughly 138 tok/s, but that number was invalid because the tokens were
wrong.

For non-Apple adapters, Instinct AI pins upstream proposal `a632b11`, **Fix
Windows WebGPU subgroup generation corruption**. It keeps the Fable kernels but
avoids unstable subgroup/subgroup-matrix variants on the affected path and adds
safer fetch, EOS, and variant handling. Apple adapters keep upstream `158f16a`
because that is the profile on which the 250–255 tok/s result was tuned.

Validation on July 17, 2026:

| Check | Result |
|---|---|
| WebGPU device request | Passed |
| Model download | 1.97 GB, completed |
| Kernel warm-up | Passed with no browser warning/error |
| First uncached ready time | 228.8 seconds |
| Cached ready time | 38.6 seconds |
| Correctness prompt | `Instinct AI WebGPU works locally.` |
| Short generation measurement | 8 tokens, 285 ms TTFT, 66.1 tok/s |
| Long correctness benchmark | 272 tokens, 417 ms TTFT, 127.4 tok/s |
| Unsafe subgroup experiment | ~143 tok/s, rejected because output repeated `Aula…` instead of answering |

The long run used an RTX 3070 through Windows WebGPU. It did **not** reproduce
200 tok/s correctly on this hardware. The demo's approximately 250–255 tok/s
figure is specifically attributed to an Apple M4 Max and kernels tuned on that
machine. Browser, operating system, driver, GPU, prompt length, and selected
kernel variant all change the result. A high token counter is rejected when the
generated text fails the prompt.

## Get and run it

The Fable repositories are Git submodules so each exact source commit and its
history remain separate and attributable:

```powershell
git clone --recurse-submodules https://github.com/johnnycoderbot-cloud/mojo-colibri.git
cd mojo-colibri\web
npm ci
npm run dev
```

For an existing checkout:

```powershell
git submodule update --init --recursive
```

Open the web console, select **WebGPU**, leave **Fable Gemma 4** selected, and
press **Load model**. The first load downloads the model. Later loads use the
browser cache unless the browser evicts it or site data is cleared.

The page must be served from HTTPS or localhost. Opening `index.html` directly
from a `file:` URL is not a supported WebGPU deployment.

## What “no server, no install” means

- **No inference server:** token generation runs in the browser process on the
  local GPU.
- **No native runtime install for a visitor:** the visitor does not install
  CUDA, Python, Mojo, Colibri, or a desktop inference application.
- **There is a first-use download:** this Gemma build fetched about 1.97 GB of
  model data in the measured run.
- **The browser cache is not system RAM:** persistent cached weights are
  browser-managed storage. When loaded, the runtime creates GPU buffers. A web
  page cannot treat arbitrary system RAM or a `D:` drive as an unrestricted
  model filesystem.
- **Offline is conditional:** cached weights remain local, but this upstream
  page also imports fonts and small JavaScript packages from public CDNs. A
  fully air-gapped distribution must vendor those dependencies separately.

## Automatic selection

Instinct AI first selects the Apple-fast or portable-safe Fable commit from the
adapter identity. Inside that profile, the Fable runtime owns operation-level
kernel selection. Its manifests select a compatible WGSL implementation based
on the adapter's features and limits. Instinct AI does not force the unsafe
Windows subgroup path simply because it reports a higher token counter.

The portable fallback probes `navigator.gpu`, asks for the high-performance
adapter, selects q4f16 when `shader-f16` is advertised, and otherwise selects
q4f32. WebLLM runs in a worker so model execution does not freeze the React
interface. This browser decision is separate from the native command-line
router because a native process cannot obtain a browser's `GPUAdapter` on the
browser's behalf.

## Source and redistribution

The Fable Space currently has no declared license file or license field. This
project therefore references a pinned submodule, preserves attribution, and
does not claim ownership of that code. Anyone redistributing a bundled copy
should confirm permission with the upstream author. WebLLM, used for the
portable fallback, is Apache-2.0.

Primary references:

- [Fable Gemma 4 WebGPU Space](https://huggingface.co/spaces/webml-community/gemma-4-webgpu-kernels)
- [Windows subgroup correctness proposal](https://huggingface.co/spaces/webml-community/gemma-4-webgpu-kernels/discussions/8)
- [Gemma 4 E2B QAT Mobile model](https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers)
- [WebLLM](https://github.com/mlc-ai/web-llm)
- [MDN WebGPU API](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API)
