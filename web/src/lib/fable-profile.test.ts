import { describe, expect, it } from "vitest"

import { selectFableProfile } from "./fable-profile"

describe("Fable kernel profile routing", () => {
  it("keeps the M-series optimized upstream path on Apple adapters", () => {
    expect(selectFableProfile({ vendor: "apple", architecture: "apple m4 max" })).toBe("apple-fast")
  })

  it("uses the correctness profile for non-Apple and unknown adapters", () => {
    expect(selectFableProfile({ vendor: "nvidia", architecture: "ampere" })).toBe("portable-safe")
    expect(selectFableProfile({ vendor: "amd", architecture: "rdna3" })).toBe("portable-safe")
    expect(selectFableProfile(undefined)).toBe("portable-safe")
  })
})
