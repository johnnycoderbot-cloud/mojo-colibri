import { useEffect, useMemo, useRef, useState } from "react"
import {
  ArrowUp,
  CircleStop,
  Download,
  ExternalLink,
  Gauge,
  HardDrive,
  LoaderCircle,
  MemoryStick,
  MessageSquareText,
  MonitorDot,
  Power,
  ShieldCheck,
  Trash2,
  Zap,
} from "lucide-react"
import {
  CreateWebWorkerMLCEngine,
  deleteModelAllInfoInCache,
  hasModelInCache,
  prebuiltAppConfig,
  type MLCEngineInterface,
} from "@mlc-ai/web-llm"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import {
  browserModelOptions,
  formatBytes,
  probeWebGpu,
  type WebGpuProbe,
} from "@/lib/webgpu"

const appConfig = { ...prebuiltAppConfig, cacheBackend: "cache" as const }

interface BrowserMessage {
  id: string
  role: "user" | "assistant"
  content: string
}

type EngineState = "idle" | "loading" | "ready" | "generating" | "error"

function id() {
  try { return crypto.randomUUID() } catch { return `${Date.now()}-${Math.random()}` }
}

function message(role: BrowserMessage["role"], content: string): BrowserMessage {
  return { id: id(), role, content }
}

function errorText(cause: unknown) {
  return cause instanceof Error ? cause.message : String(cause)
}

export function PortableWebGpuRuntime() {
  const [probe, setProbe] = useState<WebGpuProbe | null>(null)
  const [probeError, setProbeError] = useState("")
  const [selectedModel, setSelectedModel] = useState("")
  const [engineState, setEngineState] = useState<EngineState>("idle")
  const [loadProgress, setLoadProgress] = useState(0)
  const [loadStatus, setLoadStatus] = useState("Waiting for browser capability check")
  const [cached, setCached] = useState(false)
  const [messages, setMessages] = useState<BrowserMessage[]>([])
  const [draft, setDraft] = useState("")
  const [error, setError] = useState("")
  const [tokPerSec, setTokPerSec] = useState<number | null>(null)
  const [ttft, setTtft] = useState<number | null>(null)
  const [generatedTokens, setGeneratedTokens] = useState(0)
  const [runtimeStats, setRuntimeStats] = useState("")
  const engineRef = useRef<MLCEngineInterface | null>(null)
  const workerRef = useRef<Worker | null>(null)
  const bottomRef = useRef<HTMLDivElement>(null)

  const options = useMemo(() => browserModelOptions(probe?.features ?? []), [probe?.features])
  const selected = options.find((option) => option.id === selectedModel) ?? options[0]

  useEffect(() => {
    let cancelled = false
    void probeWebGpu(navigator, window.isSecureContext)
      .then((result) => {
        if (cancelled) return
        setProbe(result)
        setLoadStatus(result.reason)
      })
      .catch((cause) => {
        if (cancelled) return
        setProbeError(errorText(cause))
        setLoadStatus("WebGPU capability check failed")
      })
    return () => { cancelled = true }
  }, [])

  useEffect(() => {
    if (!selectedModel && options.length) setSelectedModel(options[0].id)
  }, [options, selectedModel])

  useEffect(() => {
    let cancelled = false
    if (!selectedModel) return
    void hasModelInCache(selectedModel, appConfig)
      .then((value) => { if (!cancelled) setCached(value) })
      .catch(() => { if (!cancelled) setCached(false) })
    return () => { cancelled = true }
  }, [selectedModel])

  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: "smooth" }) }, [messages])

  useEffect(() => () => {
    engineRef.current?.interruptGenerate()
    workerRef.current?.terminate()
    engineRef.current = null
    workerRef.current = null
  }, [])

  const loadModel = async () => {
    if (!probe?.supported || !selectedModel || engineState === "loading") return
    setEngineState("loading")
    setError("")
    setLoadProgress(0)
    setTokPerSec(null)
    setTtft(null)
    try {
      try { await navigator.storage?.persist?.() } catch { /* best-effort cache retention */ }
      const worker = new Worker(new URL("./webgpu.worker.ts", import.meta.url), { type: "module" })
      workerRef.current = worker
      const engine = await CreateWebWorkerMLCEngine(worker, selectedModel, {
        appConfig,
        initProgressCallback: (report) => {
          setLoadProgress(Math.max(0, Math.min(1, report.progress)))
          setLoadStatus(report.text)
        },
      })
      engineRef.current = engine
      setCached(true)
      setEngineState("ready")
      setLoadProgress(1)
      setLoadStatus("Model ready in the browser")
    } catch (cause) {
      workerRef.current?.terminate()
      workerRef.current = null
      engineRef.current = null
      setEngineState("error")
      setError(`WebGPU model load failed: ${errorText(cause)}`)
    }
  }

  const unload = async () => {
    const engine = engineRef.current
    engineRef.current = null
    try { await engine?.unload() } catch { /* worker termination still releases the browser device */ }
    workerRef.current?.terminate()
    workerRef.current = null
    setEngineState("idle")
    setLoadProgress(0)
    setLoadStatus(cached ? "Cached locally · ready to reload" : "WebGPU adapter ready")
  }

  const clearModelCache = async () => {
    await unload()
    try {
      await deleteModelAllInfoInCache(selectedModel, appConfig)
      setCached(false)
      setLoadStatus("Cached model files removed")
    } catch (cause) {
      setError(`Could not clear the browser cache: ${errorText(cause)}`)
    }
  }

  const send = async () => {
    const engine = engineRef.current
    const content = draft.trim()
    if (!engine || !content || engineState !== "ready") return
    const user = message("user", content)
    const assistant = message("assistant", "")
    const history = [...messages, user]
    setMessages([...history, assistant])
    setDraft("")
    setError("")
    setEngineState("generating")
    setGeneratedTokens(0)
    setTokPerSec(null)
    setTtft(null)
    setRuntimeStats("")
    const started = performance.now()
    let firstTokenAt: number | null = null
    let chunkCount = 0
    let completionTokens = 0
    try {
      const stream = await engine.chat.completions.create({
        messages: history.map(({ role, content: text }) => ({ role, content: text })),
        stream: true,
        stream_options: { include_usage: true },
        max_tokens: 512,
        temperature: 0.7,
      })
      for await (const chunk of stream) {
        const delta = chunk.choices[0]?.delta?.content ?? ""
        if (delta) {
          if (firstTokenAt === null) {
            firstTokenAt = performance.now()
            setTtft(firstTokenAt - started)
          }
          chunkCount++
          setGeneratedTokens(chunkCount)
          setMessages((current) => current.map((item) =>
            item.id === assistant.id ? { ...item, content: item.content + delta } : item,
          ))
        }
        if (chunk.usage?.completion_tokens) completionTokens = chunk.usage.completion_tokens
      }
      const finished = performance.now()
      const decodeStart = firstTokenAt ?? started
      const elapsed = Math.max((finished - decodeStart) / 1000, 0.001)
      const measuredTokens = completionTokens || chunkCount
      setGeneratedTokens(measuredTokens)
      setTokPerSec(measuredTokens / elapsed)
      try { setRuntimeStats(await engine.runtimeStatsText()) } catch { /* optional diagnostic */ }
    } catch (cause) {
      setError(`Browser generation failed: ${errorText(cause)}`)
      setMessages((current) => current.filter((item) => item.id !== assistant.id || item.content))
    } finally {
      setEngineState(engineRef.current ? "ready" : "idle")
    }
  }

  const supported = probe?.supported === true
  const busy = engineState === "loading" || engineState === "generating"

  return (
    <div className="webgpu-page">
      <section className="webgpu-intro">
        <div>
          <span className="eyebrow">BROWSER-NATIVE EXECUTION</span>
          <h2>Local AI, with no inference server.</h2>
          <p>WebGPU maps browser compute to the operating system&apos;s GPU stack. The model downloads on first use, stays in browser-managed storage, and executes in a dedicated worker so the interface remains responsive.</p>
        </div>
        <a className="gemma-demo-link" href="https://huggingface.co/spaces/webml-community/gemma-4-webgpu-kernels" target="_blank" rel="noreferrer">
          <Zap className="size-4" />
          <span><strong>Gemma 4 kernel demo</strong><small>~250 tok/s on M4 Max · experimental</small></span>
          <ExternalLink className="size-4" />
        </a>
      </section>

      <section className="webgpu-capabilities" aria-live="polite">
        <div><MonitorDot /><span>Adapter<strong>{probe?.adapterName || (probeError ? "Probe failed" : "Checking…")}</strong></span></div>
        <div><Zap /><span>Precision<strong>{probe?.features.includes("shader-f16") ? "Automatic q4f16" : "Automatic q4f32"}</strong></span></div>
        <div><MemoryStick /><span>Max GPU buffer<strong>{formatBytes(probe?.maxStorageBufferBindingSize ?? null)}</strong></span></div>
        <div><HardDrive /><span>Browser storage<strong>{formatBytes(probe?.storageUsage ?? null)} / {formatBytes(probe?.storageQuota ?? null)}</strong></span></div>
      </section>

      {!supported ? (
        <div className="webgpu-warning" role="alert">
          <MonitorDot />
          <div><strong>{probe ? "WebGPU is unavailable" : "Checking WebGPU support"}</strong><p>{probe?.reason || probeError || "Requesting a high-performance browser adapter…"}</p></div>
        </div>
      ) : null}

      <section className="webgpu-controls">
        <div className="webgpu-model-field">
          <label htmlFor="webgpu-model">Browser model</label>
          <select id="webgpu-model" value={selectedModel} disabled={busy || engineState === "ready"} onChange={(event) => setSelectedModel(event.target.value)}>
            {options.map((option) => <option key={option.id} value={option.id}>{option.label} · {option.precision}</option>)}
          </select>
          <span>{selected?.detail} · {selected?.vramMb ? `~${(selected.vramMb / 1024).toFixed(1)} GB working GPU memory` : "memory varies"}</span>
        </div>
        <div className="webgpu-load-block">
          <div className="webgpu-status-line"><span>{loadStatus}</span><strong>{Math.round(loadProgress * 100)}%</strong></div>
          <div className="webgpu-progress"><i style={{ width: `${loadProgress * 100}%` }} /></div>
          <div className="webgpu-load-actions">
            {engineState === "ready" || engineState === "generating" ? (
              <Button variant="secondary" onClick={() => void unload()} disabled={engineState === "generating"}><Power className="size-4" /> Unload</Button>
            ) : (
              <Button onClick={() => void loadModel()} disabled={!supported || engineState === "loading"}>
                {engineState === "loading" ? <LoaderCircle className="size-4 animate-spin" /> : <Download className="size-4" />}
                {cached ? "Load cached model" : "Download and load"}
              </Button>
            )}
            <Button variant="ghost" onClick={() => void clearModelCache()} disabled={!cached || busy}><Trash2 className="size-4" /> Remove cache</Button>
          </div>
        </div>
      </section>

      <section className="webgpu-chat">
        <div className="webgpu-chat-head">
          <div><ShieldCheck className="size-4" /><span><strong>On-device session</strong><small>No prompt API calls</small></span></div>
          <div className="webgpu-metrics">
            {tokPerSec !== null ? <Badge className="badge-speed"><Gauge className="size-3" /> {tokPerSec.toFixed(1)} tok/s</Badge> : null}
            {ttft !== null ? <Badge>TTFT {(ttft / 1000).toFixed(2)}s</Badge> : null}
            {generatedTokens ? <Badge>{generatedTokens} tokens</Badge> : null}
            {cached ? <Badge>cached</Badge> : null}
          </div>
        </div>

        <div className="webgpu-thread">
          {!messages.length ? (
            <div className="webgpu-empty">
              <MessageSquareText />
              <h3>{engineState === "ready" ? "The browser model is ready." : "Load a model to begin."}</h3>
              <p>The first load fetches model files. Later loads reuse the browser cache unless the browser evicts it or you remove it.</p>
            </div>
          ) : messages.map((item) => (
            <article className={`webgpu-message ${item.role}`} key={item.id}>
              <span>{item.role === "user" ? "You" : "WebGPU"}</span>
              <p>{item.content || <i className="webgpu-thinking">Generating locally…</i>}</p>
            </article>
          ))}
          <div ref={bottomRef} />
        </div>

        <div className="webgpu-composer">
          {error ? <div className="error-banner" role="alert">{error}</div> : null}
          <Textarea value={draft} disabled={engineState !== "ready"} placeholder={engineState === "ready" ? "Message the browser model…" : "Load a WebGPU model first…"} onChange={(event) => setDraft(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void send() } }} />
          <div>
            <span>{runtimeStats || "Dedicated Web Worker · browser Cache API"}</span>
            {engineState === "generating" ? (
              <Button variant="destructive" size="icon" aria-label="Stop browser generation" onClick={() => engineRef.current?.interruptGenerate()}><CircleStop className="size-4" /></Button>
            ) : (
              <Button size="icon" aria-label="Send to browser model" disabled={!draft.trim() || engineState !== "ready"} onClick={() => void send()}><ArrowUp className="size-4" /></Button>
            )}
          </div>
        </div>
      </section>
    </div>
  )
}
