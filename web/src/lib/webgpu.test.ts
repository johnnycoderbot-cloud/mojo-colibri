import { describe, expect, it } from "vitest"

import { browserModelOptions, formatBytes, probeWebGpu } from "./webgpu"

describe("browser WebGPU routing", () => {
  it("chooses f16 model variants only when shader-f16 is advertised", () => {
    expect(browserModelOptions(["shader-f16"])[0].precision).toBe("q4f16")
    expect(browserModelOptions([])[0].precision).toBe("q4f32")
  })

  it("reports unsupported insecure and non-WebGPU contexts", async () => {
    expect((await probeWebGpu({}, false)).reason).toMatch(/HTTPS|localhost/)
    expect((await probeWebGpu({}, true)).reason).toMatch(/navigator\.gpu/)
  })

  it("captures adapter, limits, and browser-cache capacity", async () => {
    const result = await probeWebGpu({
      gpu: {
        requestAdapter: async () => ({
          features: new Set(["shader-f16"]),
          limits: { maxStorageBufferBindingSize: 2 ** 30 },
          info: { vendor: "test-vendor", architecture: "test-arch" },
        }),
      },
      storage: {
        estimate: async () => ({ usage: 1024, quota: 4096 }),
        persisted: async () => true,
      },
    })
    expect(result.supported).toBe(true)
    expect(result.vendor).toBe("test-vendor")
    expect(result.features).toContain("shader-f16")
    expect(result.storageQuota).toBe(4096)
    expect(result.storagePersisted).toBe(true)
  })

  it("formats browser storage without overstating precision", () => {
    expect(formatBytes(null)).toBe("unknown")
    expect(formatBytes(1024 ** 3)).toBe("1.00 GB")
  })
})
