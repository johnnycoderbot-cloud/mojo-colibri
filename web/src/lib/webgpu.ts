import { prebuiltAppConfig, type ModelRecord } from "@mlc-ai/web-llm"

export interface WebGpuProbe {
  supported: boolean
  secureContext: boolean
  adapterName: string
  vendor: string
  architecture: string
  features: string[]
  maxStorageBufferBindingSize: number | null
  storageUsage: number | null
  storageQuota: number | null
  storagePersisted: boolean | null
  reason: string
}

export interface BrowserModelOption {
  id: string
  label: string
  detail: string
  precision: "q4f16" | "q4f32"
  vramMb: number | null
  contextWindow: number | null
}

interface AdapterInfoLike {
  vendor?: string
  architecture?: string
  device?: string
  description?: string
}

interface AdapterLike {
  features: ReadonlySet<string>
  limits?: { maxStorageBufferBindingSize?: number }
  info?: AdapterInfoLike
  requestAdapterInfo?: () => Promise<AdapterInfoLike>
}

interface NavigatorLike {
  gpu?: {
    requestAdapter: (options?: { powerPreference?: "high-performance" | "low-power" }) => Promise<AdapterLike | null>
  }
  storage?: {
    estimate?: () => Promise<{ usage?: number; quota?: number }>
    persisted?: () => Promise<boolean>
  }
}

const MODEL_FAMILIES = [
  {
    label: "SmolLM2 360M",
    detail: "Lightest · fastest first load",
    f16: "SmolLM2-360M-Instruct-q4f16_1-MLC",
    f32: "SmolLM2-360M-Instruct-q4f32_1-MLC",
  },
  {
    label: "Qwen 3.5 0.8B",
    detail: "Balanced small assistant",
    f16: "Qwen3.5-0.8B-q4f16_1-MLC",
    f32: "Qwen3.5-0.8B-q4f32_1-MLC",
  },
  {
    label: "Gemma 2 2B",
    detail: "Gemma browser path · larger download",
    f16: "gemma-2-2b-it-q4f16_1-MLC",
    f32: "gemma-2-2b-it-q4f32_1-MLC",
  },
  {
    label: "Llama 3.2 3B",
    detail: "Higher quality · about 2–3 GB VRAM",
    f16: "Llama-3.2-3B-Instruct-q4f16_1-MLC",
    f32: "Llama-3.2-3B-Instruct-q4f32_1-MLC",
  },
] as const

const modelRecords = new Map<string, ModelRecord>(
  prebuiltAppConfig.model_list.map((record) => [record.model_id, record]),
)

function modelOption(id: string, label: string, detail: string): BrowserModelOption | null {
  const record = modelRecords.get(id)
  if (!record) return null
  return {
    id,
    label,
    detail,
    precision: id.includes("q4f16") ? "q4f16" : "q4f32",
    vramMb: record.vram_required_MB ?? null,
    contextWindow: record.overrides?.context_window_size ?? null,
  }
}

export function browserModelOptions(features: Iterable<string>): BrowserModelOption[] {
  const supported = new Set(features)
  const preferF16 = supported.has("shader-f16")
  return MODEL_FAMILIES.flatMap((family) => {
    const primary = modelOption(preferF16 ? family.f16 : family.f32, family.label, family.detail)
    const fallback = modelOption(preferF16 ? family.f32 : family.f16, family.label, family.detail)
    return primary ? [primary] : fallback ? [fallback] : []
  })
}

export function formatBytes(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return "unknown"
  if (value < 1024) return `${value} B`
  const units = ["KB", "MB", "GB", "TB"]
  let size = value
  let unit = -1
  do {
    size /= 1024
    unit++
  } while (size >= 1024 && unit < units.length - 1)
  return `${size.toFixed(size >= 10 ? 1 : 2)} ${units[unit]}`
}

export async function probeWebGpu(
  navigatorLike: NavigatorLike,
  secureContext = true,
): Promise<WebGpuProbe> {
  const base: WebGpuProbe = {
    supported: false,
    secureContext,
    adapterName: "Unavailable",
    vendor: "",
    architecture: "",
    features: [],
    maxStorageBufferBindingSize: null,
    storageUsage: null,
    storageQuota: null,
    storagePersisted: null,
    reason: "",
  }

  if (!secureContext) {
    return { ...base, reason: "WebGPU requires HTTPS or localhost." }
  }
  if (!navigatorLike.gpu) {
    return { ...base, reason: "This browser does not expose navigator.gpu." }
  }

  const adapter = await navigatorLike.gpu.requestAdapter({ powerPreference: "high-performance" })
  if (!adapter) {
    return { ...base, reason: "The browser could not obtain a WebGPU adapter." }
  }

  let info = adapter.info ?? {}
  if (!Object.keys(info).length && adapter.requestAdapterInfo) {
    try { info = await adapter.requestAdapterInfo() } catch { /* privacy-restricted browsers may deny adapter details */ }
  }

  let estimate: { usage?: number; quota?: number } = {}
  let persisted: boolean | null = null
  try { estimate = await navigatorLike.storage?.estimate?.() ?? {} } catch { /* optional browser API */ }
  try { persisted = await navigatorLike.storage?.persisted?.() ?? null } catch { /* optional browser API */ }

  const adapterName = info.description || info.device || info.vendor || "WebGPU adapter"
  return {
    ...base,
    supported: true,
    adapterName,
    vendor: info.vendor ?? "",
    architecture: info.architecture ?? "",
    features: [...adapter.features].sort(),
    maxStorageBufferBindingSize: adapter.limits?.maxStorageBufferBindingSize ?? null,
    storageUsage: estimate.usage ?? null,
    storageQuota: estimate.quota ?? null,
    storagePersisted: persisted,
    reason: "WebGPU adapter ready.",
  }
}
