import { lazy, Suspense, useEffect, useState } from "react"
import { ExternalLink, LoaderCircle, MonitorDot, Zap } from "lucide-react"

import { selectFableProfile, type FableProfile } from "@/lib/fable-profile"

const PortableWebGpuRuntime = lazy(() =>
  import("./WebGpuRuntime").then((module) => ({ default: module.PortableWebGpuRuntime })),
)

type BrowserPath = "fable" | "portable"
const FABLE_SAFE_COMMIT = "a632b11c7af443e3bacf6cbdeb64e6c5ae00b52e"
const FABLE_APPLE_COMMIT = "158f16ae0f672943ca304d59c47c8e3a264e399e"

interface LightweightGpuAdapter {
  info?: { vendor?: string; architecture?: string; device?: string; description?: string }
}

interface LightweightGpuNavigator {
  gpu?: {
    requestAdapter: (options?: { powerPreference?: "high-performance" | "low-power" }) => Promise<LightweightGpuAdapter | null>
  }
}

export function WebGpuHub() {
  const [path, setPath] = useState<BrowserPath>("fable")
  const [fableProfile, setFableProfile] = useState<FableProfile>("portable-safe")
  const base = import.meta.env.BASE_URL.endsWith("/") ? import.meta.env.BASE_URL : `${import.meta.env.BASE_URL}/`
  const appleFast = fableProfile === "apple-fast"
  const fableCommit = appleFast ? FABLE_APPLE_COMMIT : FABLE_SAFE_COMMIT
  const fableDirectory = appleFast ? "fable-gemma-fast" : "fable-gemma"

  useEffect(() => {
    let cancelled = false
    const gpuNavigator = navigator as unknown as LightweightGpuNavigator
    if (!gpuNavigator.gpu) return
    void gpuNavigator.gpu.requestAdapter({ powerPreference: "high-performance" })
      .then((adapter) => {
        if (cancelled || !adapter) return
        setFableProfile(selectFableProfile(adapter.info))
      })
      .catch(() => { /* the safe profile remains selected */ })
    return () => { cancelled = true }
  }, [])

  return (
    <div className="webgpu-hub">
      <header className="webgpu-pathbar">
        <div className="webgpu-path-tabs" aria-label="WebGPU runtime">
          <button className={path === "fable" ? "active" : ""} onClick={() => setPath("fable")}>
            <Zap className="size-4" /><span>Fable Gemma 4<small>optimized WGSL kernels</small></span>
          </button>
          <button className={path === "portable" ? "active" : ""} onClick={() => setPath("portable")}>
            <MonitorDot className="size-4" /><span>Portable models<small>general WebLLM fallback</small></span>
          </button>
        </div>
        <a href={`https://huggingface.co/spaces/webml-community/gemma-4-webgpu-kernels/commit/${fableCommit}`} target="_blank" rel="noreferrer">
          Pinned upstream source <ExternalLink className="size-3.5" />
        </a>
      </header>

      {path === "fable" ? (
        <section className="fable-runtime">
          <div className="fable-runtime-note">
            <span><strong>Exact Fable kernel runtime</strong> · Gemma 4 E2B QAT Mobile · {appleFast ? "Apple fast profile" : "portable safety profile"}</span>
            <span>{appleFast ? "M-series adapter detected; using the upstream kernels tuned at ~250 tok/s on M4 Max." : "Non-Apple adapter detected; unsafe subgroup kernels are disabled to protect output correctness."}</span>
          </div>
          <iframe
            className="fable-runtime-frame"
            src={`${base}${fableDirectory}/index.html?runtime=${fableCommit.slice(0, 7)}`}
            title="Gemma 4 E2B with Fable WebGPU kernels"
            allow="clipboard-write; fullscreen"
          />
        </section>
      ) : (
        <Suspense fallback={<div className="webgpu-lazy"><LoaderCircle className="size-5 animate-spin" /> Loading portable WebGPU engine…</div>}>
          <PortableWebGpuRuntime />
        </Suspense>
      )}
    </div>
  )
}
