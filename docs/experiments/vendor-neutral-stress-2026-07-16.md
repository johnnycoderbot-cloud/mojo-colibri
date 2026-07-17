# Vendor-neutral Mojo/Colibri stress report — 2026-07-16

## Outcome

The CPU path is correct and stable, and a real OLMoE model benefits strongly
from keeping experts in RAM. This report records the original failures and the
2026-07-17 remediation results. Vulkan concurrency, OpenVINO accuracy mode,
real INT4/FP4 encoding, RAM auto-tiering, and the HTTP backlog were corrected.
The remaining product limitation is that the OLMoE test engine is not yet the
persistent text engine behind `coli serve` and Mojo.

No NVIDIA or CUDA path was used for these measurements.

## Remediation results — 2026-07-17

- OpenVINO now compiles in `accuracy` execution mode by default. The complete
  32-case shape/format sweep passes, including the four former INT8 failures.
  `COLI_OPENVINO_MODE=performance` is an explicit opt-in. The final five-second
  run measured 52.5 GFLOP/s at `S=1`, 415.8 GFLOP/s at `S=16`, and 0.50 MiB
  RSS drift over the ten-second sustained phase.
- Vulkan serializes access to its shared queue, descriptor, command buffer, and
  staging buffers. The eight-caller rerun completed 96/96 correctly with no
  crash. A 64-lane shader experiment crashed the installed llvmpipe compiler,
  so the compatible scalar shader remains the default until physical-GPU
  testing is available. The final run passed cold and warm concurrency with
  0.00 MiB RSS drift; llvmpipe delivered 0.78 GFLOP/s at `S=1` and 1.99
  GFLOP/s at `S=16`, so CPU is correctly preferred on this host.
- `convert_olmoe.py` now emits physically packed INT4 or FP4 E2M1 rather than
  relabeled INT8. Each converted container declares its encoding, group size,
  and accumulator in `colibri_config.json`.
- OLMoE selects cache capacity from `MemAvailable`. With about 521 GB available,
  it selected all 64 experts per layer; after first-load misses, no expert is
  evicted back to the SATA disk.
- The HTTP listen backlog is at least 128. The former 5,000-request/64-client
  failure now completes 5,000/5,000 with 1,093 req/s and 78.2 ms p99.
- OLMoE CPU thread selection is format-aware. Integer kernels auto-cap at eight
  threads; AVX-512 FP4 auto-caps at sixteen. Explicit settings still win.

### Real precision results

| Expert format | Payload | Peak RSS | Time / speed | Oracle | Decision |
|---|---:|---:|---:|---:|---|
| INT8, AVX-512 INT32, 8 threads | 6.4 GB | 6.76 GB | 63.0 s / 0.25 tok/s | 16/16 | safe default |
| per-row INT4, INT32 | 3.2 GB | 4.28 GB | 54.0 s / 0.30 tok/s | 5/16 | reject for automatic use |
| grouped INT4-128, INT32 | 3.4 GB | 4.55 GB | 43.7 s / 0.37 tok/s | 1/16 | reject for automatic use |
| grouped FP4 E2M1-128, AVX-512 decode | 3.4 GB | 4.42 GB | 35.5 s / 0.45 tok/s | 15/16 | opt-in, near-oracle |

The exact-activation per-row INT4 rerun produced the same token sequence as its
INT32 run, proving that weight quantization—not INT8 activation quantization—was
the quality failure. The conversion verifier measured relative RMSE of 15.51%
for per-row INT4, 12.06% for grouped INT4-128, and 10.95% for grouped FP4 E2M1.
Lower weight RMSE did not guarantee greedy token identity, hence the token gate.

### CPU thread and kernel distribution

Real expert shape `[1024, 2048]`, 100 calls:

| Format | 8 threads | 16 threads | 32 threads |
|---|---:|---:|---:|
| INT8 / INT32 | 33.3 GFLOP/s | 18.5 GFLOP/s | 1.37 GFLOP/s |
| INT4 / INT32 | 47.0 GFLOP/s | 29.2 GFLOP/s | 1.62 GFLOP/s |
| FP4 E2M1 / FP32 | 42.5 GFLOP/s | 76.7 GFLOP/s | 1.76 GFLOP/s |

The 32-thread collapse is OpenMP synchronization overhead on small per-expert
calls, not a lack of CPU capacity. Using fewer threads both reduces fan load and
increases useful work. The FP4 AVX-512 decoder improved its 8-thread kernel from
about 2.3 to 42.5 GFLOP/s and improved the 16-token real run from 58.6 to
35.5 seconds.

## Test system

- CPU: Intel Xeon Gold 6244, 16 physical cores / 32 logical processors exposed
  to the Linux runtime, AVX-512 VNNI available
- Memory: 503 GiB available to the Linux runtime during the test
- Model drive: `D:` — Seagate ST2000DM001, 2 TB SATA HDD, healthy
- OpenVINO: 2026.2, CPU device
- Vulkan: Mesa llvmpipe 22.1.1, 256-bit software device
- Physical Intel/AMD Vulkan GPU, Intel GPU/NPU, and Apple Metal were not
  available on this host

## Real model

The downloaded model is the official Apache-2.0
[`allenai/OLMoE-1B-7B-0125-Instruct`](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct),
pinned to revision `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`.

- Source: `D:\AI\Models\allenai__OLMoE-1B-7B-0125-Instruct`
- Colibri container: `D:\AI\Models\allenai__OLMoE-1B-7B-0125-Instruct-colibri-int8`
- Source shards: 3, 3,219 indexed tensors, 12.888 GiB
- Converted container: 6.904 GiB
- Converted expert tensors: 3,072 int8 weights plus 3,072 FP32 row-scale tensors
- Dense tensors retained as BF16: 147

Every shard opened successfully and the source index count exactly matched the
tensor count found in the three files.

## Real-model measurements

| Run | Dense load | Peak RSS | Cache hit | Speed | Correctness |
|---|---:|---:|---:|---:|---:|
| Hugging Face FP32 CPU oracle, 16 new tokens | 133.3 s | 42.62 GiB | n/a | 0.132 tok/s | reference |
| Colibri int8, cache 64, 16 new tokens | 11.6 s | 6.76 GiB | 84.3% | 0.22 tok/s | 16/16 exact |
| Colibri int8, cache 64, 64 new tokens | 11.4 s | 7.46 GiB | 91.6% | 0.59 tok/s | first 16/16 exact |
| Colibri int8, cache 8, 16 new tokens | 11.0 s | 2.55 GiB | 28.9% | 0.07 tok/s | 16/16 exact |

The 64-token fixture extends the verified 16-token oracle only to control run
length. Only its first 16 continuation tokens are a correctness oracle; all 64
tokens are valid for throughput, RSS, and cache statistics.

The cache-64 run was about 3.1 times faster than cache-8 on the same 16-token
oracle. This directly confirms that the large RAM pool can hide the SATA HDD
after experts become resident. The longer run improved to 0.59 tok/s as the hit
rate rose above 91%.

## Original backend kernel stress (pre-fix baseline)

The reusable harness tested all four formats (FP32, int8, packed int4, int2),
odd dimensions, allocation/free loops, sustained 1024×1024 MatMul, resident
tensor scaling, and concurrent calls.

### OpenVINO CPU

- Correctness sweep: 28/32 passed; four int8 shapes failed the configured
  tolerance. Worst observed relative error was 1.2939%.
- Precision probe: default execution produced 0.4476% relative error on the
  probe; `execution_mode=ACCURACY` reduced it to `2.21e-7`.
- Decode shape (`S=1`, 1024×1024 int4): 14,091 calls/s, p50 0.0680 ms,
  p95 0.0923 ms, p99 0.1129 ms, 29.55 GFLOP/s.
- Prefill shape (`S=16`): 3,921 calls/s, p50 0.2461 ms, p95 0.2858 ms,
  p99 0.3108 ms, 131.57 GFLOP/s.
- Sustained decode RSS growth: 0.61 MiB over 10 seconds.
- Eight callers: 96/96 calls correct, but the single infer-request mutex
  serializes work rather than scaling throughput.
- Resident scaling: 32 tensors containing 16.12 MiB of source int4 weights
  increased RSS by 48.92 MiB, approximately 3.0 times the packed source size.

The harness's scalar/OpenMP CPU reference exists for correctness, not as a fair
speed comparison with Colibri's AVX-512 VNNI kernels. Backend-vs-reference
"speedup" numbers are therefore intentionally excluded here.

### Vulkan / Mesa llvmpipe

- Single-thread correctness: 32/32 passed.
- Twenty-five create/free cycles: passed with no observed RSS growth.
- Resident scaling: 16.12 MiB source weights added 16.12 MiB RSS and were
  released cleanly.
- Decode shape: about 482 calls/s, p50 2.01 ms, approximately 1.01 GFLOP/s.
- Prefill shape: about 59 calls/s, p50 16.58 ms, approximately 1.98 GFLOP/s.
- Eight callers: one run returned incorrect output on 82/96 calls; a smaller
  isolated reproduction ended in a segmentation fault.

The concurrency failure matches the implementation: one global input buffer,
output buffer, descriptor set, and command buffer are reused without a lock.
The performance limitation also matches the implementation: one shader lane per
output, host-visible weights, synchronous submission, and `vkQueueWaitIdle()`
after every MatMul.

## IPC stress

The model-free local HTTP boundary was tested separately from inference:

| Requests | Concurrency | Result | Throughput | p99 | Peak server RSS |
|---:|---:|---|---:|---:|---:|
| 3,000 | 16 | 3,000 HTTP 200 | 922.7 req/s | 23.1 ms | 18.5 MiB |
| 5,000 | 64 | 4 connection failures | 958.4 req/s | 1,044 ms | 19.0 MiB |
| 5,000 | 64, post-fix | 5,000 HTTP 200 | 1,093.1 req/s | 78.2 ms | not sampled |

The high-concurrency tail is the threaded Python HTTP accept/connection path,
not token generation. Real inference has an additional bounded scheduler and
will normally reject excess work before reaching this transport rate.

## Sanitizer and regression checks

- All dependency-free C tests passed under AddressSanitizer and
  UndefinedBehaviorSanitizer.
- The AVX-512 VNNI int8/int4 exactness tests passed.
- The final 73-test Python regression suite passed (three PyTorch-only
  converter tests skip in the minimal environment and pass in the converter
  environment).
- No sustained CPU-path memory growth or lifecycle failure was observed.

## Original confirmed defects and bottlenecks (pre-fix)

1. **Critical — Vulkan concurrent dispatch is unsafe.** It corrupts results and
   can segfault. It must not be used with more than one inference context.
2. **High — OLMoE is not connected to the product API.** `coli serve` and Mojo
   always launch the GLM engine. `olmoe` is a separate one-shot CPU executable,
   so this real MoE cannot exercise Mojo, Vulkan, or OpenVINO end to end.
3. **High — OpenVINO default precision changes int8 results.** Accuracy mode
   fixes the tested error and should be the correctness default or an explicit
   user choice.
4. **High — `convert_olmoe.py --ebits` is ignored.** `--ebits 4` and
   `--ebits 8` produced byte-identical int8 weights, identical scales, and the
   same `-127..127` range. The script also falsely describes its output as
   int4 and prints a 4-bit launch command.
5. **Medium — OpenVINO expands packed resident weights.** The measured 3× RSS
   multiplier can become significant across a large resident model.
6. **Medium — OLMoE discards its RAM cache after each run.** It has no persistent
   serve loop, so cache warmth cannot survive between user requests.
7. **Medium — Vulkan is a correctness prototype, not an optimized GPU kernel.**
   It needs parallel workgroups, device-local buffers, fences, and safe request
   contexts before physical-GPU performance claims are justified.
8. **Medium — HTTP tail latency collapses above the tested connection backlog.**
   Sixty-four simultaneous fresh connections caused failures and one-second
   p99 latency even without inference.

## Original recommended order of work

1. Give Vulkan a lock immediately for correctness, then replace the global
   dispatch state with a per-context pool and rerun the eight-caller test.
2. Add a persistent OLMoE engine protocol compatible with `openai_server.py`,
   then expose it through the same Mojo controller and backend selector.
3. Compile OpenVINO in accuracy mode by default and add the failing int8 shapes
   to permanent regression tests; make performance mode an explicit opt-in.
4. Either implement true packed int4 in `convert_olmoe.py` or remove/rename the
   ignored `--ebits` option and correct all output text.
5. On this machine, use OLMoE cache capacity 64. Its measured 7.46 GiB peak is
   trivial relative to available RAM and prevents the SATA HDD from dominating.
6. Keep the service persistent so the expert cache survives across prompts.
7. Optimize Vulkan only after correctness: parallel shader tiles, device-local
   immutable weights, reusable fences, and hardware-specific measurements on a
   non-NVIDIA Vulkan device.

## Reproduction tools

- `c/tools/stress_portable_backend.cpp`
- `c/tools/probe_openvino_precision.py`
- `scripts/stress-portable-backends.sh`
- `scripts/stress-ipc.py`

Example commands:

```bash
pixi run -e openvino bash scripts/stress-portable-backends.sh openvino \
  --seconds 5 --threads 8 --lifecycle 10 --resident 32

pixi run -e vulkan bash scripts/stress-portable-backends.sh vulkan \
  --seconds 5 --threads 1 --lifecycle 10 --resident 32

python scripts/stress-ipc.py --spawn-mock --requests 3000 --concurrency 16
```
