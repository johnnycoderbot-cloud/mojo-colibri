# Native Vulkan tuning on RTX 3070 — 2026-07-17

## Outcome

Instinct's native, vendor-neutral Vulkan matrix backend now selects a measured
optimized profile for this RTX 3070. The runtime verifies compute subgroup
arithmetic and 256-thread workgroup support before using it. The winning kernel
uses:

- four packed INT8 weights per storage-buffer load;
- a 256-lane workgroup;
- hardware subgroup reductions instead of a shared-memory reduction at every
  power-of-two step; and
- a per-submit fence instead of waiting for the entire Vulkan queue to become
  idle.

This path does not use WebGPU, CUDA, WSL, or an NVIDIA-specific API. Other GPU
models retain the portable shader until they are measured, and devices without
the required Vulkan subgroup capabilities cannot opt in. A missing or rejected
optimized shader asset also falls back safely.

## Correctness-gated optimization loop

The tuner compiles each candidate, compares its output with the CPU reference,
and rejects a candidate on any compile, execution, parse, non-finite, or error
tolerance failure. It measures the real OLMoE expert shapes at decode (`S=1`)
and a batched `S=16` fixture:

- gate and up projections: `2048 -> 1024`, weighted twice;
- down projection: `1024 -> 2048`, weighted once.

Five runs per shape were reduced by the median. The card was not isolated:
Windows/browser/desktop workloads held approximately 5.4 GiB of VRAM and were
observed using up to 32% GPU during parts of the campaign. The result is a
contention-aware lower bound, not a clean-room peak figure.

| Kernel | WG | Weighted decode | Weighted S16 batch fixture | Decision |
|---|---:|---:|---:|---|
| Portable shared reduction | 64 | 22.699 GFLOP/s | 67.564 GFLOP/s | baseline |
| Packed INT8 + subgroup | 256 | **29.873 GFLOP/s** | **102.788 GFLOP/s** | selected |

The selected kernel improved the weighted decode mix by **31.6%** and the
weighted S16 batch fixture by **52.1%**. All five tested subgroup workgroups
(`32, 64, 128, 256, 512`) passed the CPU-reference gate; WG256 won both mixes.

Current `olmoe.exe` iterates prompt samples one at a time, so its expert path
does not yet issue S16 calls. The S16 number measures batching potential for a
future routed-token batch; it is not an end-to-end OLMoE prefill claim.

Reproduce the loop from native PowerShell:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\tune-vulkan.ps1 `
  -Repeats 5 -DecodeIterations 1500 -PrefillIterations 300 `
  -OutputDirectory .\c\.vulkan-tuning\final
```

Use `-Kernel portable` to measure the fallback. The default is the optimized
`subgroup-int8` strategy. The tuner discovers the Vulkan SDK and native MSYS2
UCRT64 compiler; MSYS2 here is a Windows toolchain, not WSL. It reports rather
than silently installs a winner: retain one with `-KeepArtifacts` or
`-OutputDirectory`, then set the printed `COLI_VULKAN_SHADER` path.

## Stress result after integration

The rebuilt backend ran for 8 seconds per benchmark phase with eight callers,
20 init/shutdown cycles, and 16 simultaneously resident tensors:

- correctness: 32/32 cases, zero failures;
- lifecycle: 20/20, zero failures;
- warm concurrency: 96/96 calls, zero errors;
- `S=1`: 18.772 GFLOP/s, p50 0.0892 ms;
- `S=16`: 65.151 GFLOP/s, p50 0.4692 ms;
- sustained `S=1`: 17.235 GFLOP/s for 16 seconds;
- RSS drift: -0.20 MiB.

The stress fixture uses packed INT4 at `1024 x 1024`, so its throughput is not
directly comparable with the INT8 OLMoE-shape table. Its role is regression,
concurrency, lifecycle, and memory-stability validation.

## Experimental OLMoE hookup

The OLMoE runner now has an explicitly enabled resident Vulkan tier for row-INT8
expert projections. It keeps a bounded least-recently-used cache of GPU tensor
triplets, falls back to CPU projection-by-projection on failure, and frees GPU
state before backend shutdown. It is not enabled by default:

```powershell
$env:SNAP = 'D:\path\to\OLMoE-colibri-int8'
$env:COLI_OLMOE_VULKAN = '1'
$env:COLI_VULKAN_SHADER_DIR = (Resolve-Path .\c).Path
.\c\olmoe.exe 64 int8 .\ref.json
```

`COLI_VULKAN_EXPERTS` defaults to 64 resident triplets. The high-residency
comparison used a temporary budget of 1024; the 12-token fixture actually
touched 627 triplets and reported 6,144 successful projections per generation,
zero Vulkan failures, and no evictions. Across three repeated generations it
reported 18,432/18,432 successful projections and reproduced all 12 reference
tokens exactly.

The final shipping-default run also exercised the bounded LRU: 64/64 triplets
resident, 1,775 evictions, 6,144/6,144 successful Vulkan projections, zero
failures, and 12/12 matching tokens. It took 56.0 seconds (0.21 token/s) because
the small cache repeatedly uploaded experts; this is the safe memory default,
not the fastest profile.

The optimized upload path combines weight and scale allocation, uses persistent
staging memory, and submits each expert triplet as one upload batch. On the final
ordinary-descriptor run:

| Exact 12-token path | Cold generation | Warm generation | Oracle |
|---|---:|---:|---:|
| Vulkan, 627 resident triplets | 45.917 s | 3.493-3.768 s | 12/12 |
| CPU, integer-dot disabled | 43.730 s | 3.618 s | 12/12 |

The ranges are too close to claim an end-to-end GPU speedup on these dual Xeon
6244 CPUs. An integer-dot CPU control reached 0.29 token/s cold but matched only
9/12 tokens, so it was rejected. The Vulkan OLMoE tier therefore remains an
experimental opt-in; the verified WG256 matrix kernel remains the automatic
RTX 3070 optimization.

## Scope boundary

The +31.6% and +52.1% figures are native matrix-kernel gains, not language-model
token-rate gains. The real token oracle is the release gate for the experimental
OLMoE hookup, and it passed, but the end-to-end comparison was a tie on this
machine. Future automatic GPU routing must win the complete workload—not only a
microbenchmark—while preserving the same tokens and bounded VRAM use.
