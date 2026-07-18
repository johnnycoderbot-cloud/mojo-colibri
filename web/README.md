# colibrì web

React/Vite interface for an OpenAI-compatible colibrì server.

It also includes a browser-native WebGPU workspace. The default embeds two pinned
commits of the exact Fable Gemma 4 WebGPU kernel repository: the original
M4-optimized path for Apple adapters and the correctness-patched path for other
adapters. A worker-isolated WebLLM runtime provides the portable model fallback.

Clone the repository with its pinned Fable submodule:

```sh
git clone --recurse-submodules https://github.com/johnnycoderbot-cloud/mojo-colibri.git
```

For an existing checkout:

```sh
git submodule update --init --recursive
```

```sh
npm install
npm run dev
```

The default endpoint is `http://127.0.0.1:8000/v1`. Start the API server from
PR #21 (or any compatible backend), then use **Probe server** to load its models.

Local validation:

```sh
npm test
npm run build
```

The test suite stays browser-light: API requests use a mocked `fetch`, while
runtime capability and storage behavior are covered through pure helpers. It
checks that `/health` is resolved next to (not below) the OpenAI `/v1` prefix,
supports both boolean and numeric `scheduler.active` responses, and sends the
colibrì-specific `cache_slot` field only when KV-slot support was advertised.

The endpoint and selected model are persisted locally. API keys are intentionally
memory-only; startup/persistence also removes the legacy `colibri.apiKey` value.

The WebGPU helper tests cover capability probing, `shader-f16` model selection,
and unsupported-browser handling. Real browser QA is still required because
adapter drivers and WGSL compilers cannot be represented by a mocked unit test.
See [the WebGPU guide](../docs/WEBGPU.md) for the tested kernel commit and limits.
