import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react"
import { useConnection } from "../app/Connection"
import { AsWritten, useRewriterSetting } from "../panels/common"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { isAuxiliaryModelSlot, lookupTool, PRIMARY_MODEL_SLOTS, slotLeaf, stripRelease } from "./autoRoute"
import type { NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { formatInferredParamChips, madeAsWritten } from "./inferredParams"
import { valuesOf } from "./shown"

const IDLE_ENHANCE_MS = 1800

export interface EnhancedEntry {
  prompt?: string | null
  negative_prompt?: string | null
  active?: boolean
  basis?: string | null
  rewriter?: string | null
  rewriter_label?: string | null
  checkpoint?: string | null
  reused?: boolean | null
  timing_ms?: number | null
  inferred_params?: Record<string, unknown> | null
}

function readEnhancedMap(raw: unknown): Record<string, EnhancedEntry> {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {}
  return raw as Record<string, EnhancedEntry>
}

function modelRefOf(entry: unknown): string | null {
  if (typeof entry === "string") {
    const trimmed = entry.trim()
    return trimmed ? trimmed : null
  }
  if (entry && typeof entry === "object" && !Array.isArray(entry)) {
    const ref = (entry as Record<string, unknown>).ref
    if (typeof ref === "string") {
      const trimmed = ref.trim()
      return trimmed ? trimmed : null
    }
  }
  return null
}

function primaryModelRefOf(models: unknown): string | null {
  const direct = modelRefOf(models)
  if (direct) return direct
  if (!models || typeof models !== "object" || Array.isArray(models)) return null
  const entries = Object.entries(models as Record<string, unknown>)
    .map(([slot, entry]) => ({ slot, ref: modelRefOf(entry) }))
    .filter((item): item is { slot: string; ref: string } => item.ref !== null)
    .sort((a, b) => (a.slot < b.slot ? -1 : a.slot > b.slot ? 1 : 0))
  for (const preferred of PRIMARY_MODEL_SLOTS) {
    const found = entries.find((item) => slotLeaf(item.slot).toLowerCase() === preferred)
    if (found) return found.ref
  }
  return entries.find((item) => !isAuxiliaryModelSlot(item.slot))?.ref ?? null
}

function stripKeyPrefix(raw: string): string {
  const trimmed = raw.trim()
  if (trimmed.startsWith("_/")) return trimmed.slice(2).trim()
  if (trimmed.startsWith("local/")) return trimmed.slice(6).trim()
  return trimmed
}

/** Deterministic per-model key matching Rust `crates/calcifer/src/project/format.rs::model_key`. */
export function activeEnhancedModelKey(tool: string | null | undefined, models: unknown): string | null {
  if (!tool) return null
  const plain = stripKeyPrefix(stripRelease(tool))
  if (!plain) return null
  const rawModel = primaryModelRefOf(models)
  if (rawModel) {
    const slug = stripRelease(rawModel)
    if (slug) return `${plain}@${slug}`
  }
  return plain
}

function lookupEnhancedForModelKey(
  enhancedMap: Record<string, EnhancedEntry>,
  modelKey: string | null,
): EnhancedEntry | undefined {
  if (!modelKey) return undefined
  if (Object.prototype.hasOwnProperty.call(enhancedMap, modelKey)) {
    return enhancedMap[modelKey]
  }
  const match = Object.entries(enhancedMap).find(([k]) => stripKeyPrefix(k) === modelKey)
  return match?.[1]
}

/**
 * Selects ONLY the active model's enhanced entry (never leaking an entry written for a different
 * model such as `minimax-h3-image` after switching the card to `qwen-image-2`, `cl-1740`).
 */
export function selectActiveEnhancedEntry(
  enhancedMap: Record<string, EnhancedEntry>,
  modelKey: string | null,
  basis: string | null | undefined,
  enhancerMode: string,
): EnhancedEntry | undefined {
  if (!modelKey || !basis || enhancerMode === "off") return undefined
  const held = lookupEnhancedForModelKey(enhancedMap, modelKey)
  if (!held || held.active !== true) return undefined
  if (held.rewriter !== enhancerMode) return undefined
  // One saved without a length and sound stands for any (`basis_holds`, cr-675).
  const plus = basis.indexOf("+")
  const legacyBasis = plus > 0 ? basis.slice(0, plus) : null
  if (!held.basis || (held.basis !== basis && held.basis !== legacyBasis)) return undefined
  return held
}

/** Matches `api::canonical_prompt::is_valid_custom_target` (`<org>/<pkg>/<fn>[@rel]`). */
function isCustomEnhancerTarget(raw: string): boolean {
  if (!raw || raw.length > 256 || raw.includes("..")) return false
  const at = raw.indexOf("@")
  const base = at >= 0 ? raw.slice(0, at) : raw
  const rel = at >= 0 ? raw.slice(at + 1) : null
  if (rel !== null && !/^[A-Za-z0-9._+-]+$/.test(rel)) return false
  const parts = base.split("/")
  return (
    parts.length === 3 &&
    parts.every((seg) => seg.length > 0 && !/^\.+$/.test(seg) && /^[A-Za-z0-9._-]+$/.test(seg))
  )
}

/** What it mentions has a box with nothing in it yet: then a rewrite can't say what it was written from, and no render would send it. */
const readsUnmade = (asset: NodeRecord["asset"]) => (asset?.reads ?? []).some((read) => read.version == null && !read.key)

/** What rewrites `name`'s prompt, whether that's nothing by its own choice (`skips`), and the rewrite that a render would send now. */
export function useRewrite(name: string, view: NodeRecord) {
  const store = useCanvasStore()
  // The box's own choice as a render reads it (`EnhancerMode::parse_lenient`), else Settings'.
  const own = String(store.valueOf(name, "rewriter") ?? "").trim()
  const ownLower = own.toLowerCase()
  const skips = /^(off|raw|none)$/.test(ownLower)
  const setting = useRewriterSetting()
  const enhancerMode = skips
    ? "off"
    : /^(native|official)$/.test(ownLower)
      ? "official"
      : /^(qwen-?4|auto|default|(_\/)?prompt-enhancer\/enhance)$/.test(ownLower)
        ? "qwen4"
        : isCustomEnhancerTarget(own)
          ? own
          : setting
  const tool = view.asset?.tool ?? null
  const rawModels = store.valueOf(name, "models") ?? null
  const models = JSON.stringify(rawModels)
  const enhancedMap = useMemo(() => readEnhancedMap(store.valueOf(name, "enhanced")), [store, name, view.asset?.fields])
  const activeModelKey = useMemo(() => activeEnhancedModelKey(tool, rawModels), [tool, models])
  // Only the active model's rewrite written from what the box says now, by the rewriter it asks for, is sent. One saved without a length and sound stands for any (`basis_holds`).
  const activeRaw = lookupEnhancedForModelKey(enhancedMap, activeModelKey)
  return { enhancerMode, skips, tool, rawModels, activeModelKey, activeRaw, entry: selectActiveEnhancedEntry(enhancedMap, activeModelKey, view.asset?.basis, enhancerMode) }
}

/**
 * Collapsed-by-default disclosure drawer beneath the primary prompt box (`cl-1454` Phase 1B).
 * Triggers debounced (~1.8s idle) and on-blur speculative backend enhancement that writes directly
 * into project CRDT state, then shows the rewrite a render would send. It's to be read: a person's own words go in the prompt above,
 * and one box can skip the rewrite (cl-1476).
 */
export function EnhancedPromptDrawer({
  name,
  view,
  prompt,
  blurTick,
}: {
  name: string
  view: NodeRecord
  prompt: string
  blurTick: number
}) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const tools = useSignal(store.tools)
  const panelId = useId()

  const { enhancerMode, skips, entry, activeModelKey, activeRaw, tool, rawModels } = useRewrite(name, view)
  const off = enhancerMode === "off"
  const serverTool = view.serverAsset?.tool ?? null
  const models = JSON.stringify(rawModels)
  const toolObj = lookupTool(tools, tool, view.asset?.kind)
  const inferredChips = useMemo(
    () => formatInferredParamChips(entry?.inferred_params, toolObj?.fields),
    [entry?.inferred_params, toolObj?.fields],
  )
  const rewrite = entry?.prompt ?? ""
  const waits = !off && readsUnmade(view.asset)
  const outdated = !rewrite && Boolean(activeRaw?.prompt)
  const reqKey =
    store.projectId && tool
      ? `${store.projectId}|${name}|${tool}|${models}|${enhancerMode}|${prompt.trim()}`
      : ""

  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const lastRequestedRef = useRef<string>("")
  const prevBlurRef = useRef(blurTick)
  const prevToolRef = useRef<string | null>(serverTool)

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
      abortRef.current = null
    }
  }, [])

  const triggerEnhance = useCallback(
    async (opts: { speculative: boolean; force: boolean }) => {
      const projectId = store.projectId
      const trimmed = prompt.trim()
      if (!projectId || !tool || serverTool !== tool || !trimmed || enhancerMode === "off" || waits) return
      if (!opts.force && reqKey === lastRequestedRef.current) return
      lastRequestedRef.current = reqKey

      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller
      setBusy(true)
      if (opts.force) setNote(null)
      try {
        await store.ready(name)
        if (controller.signal.aborted || readsUnmade(store.get(name)?.asset)) return
        const res = await client.enhanceAsset(
          projectId,
          name,
          { speculative: opts.speculative, force: opts.force },
          controller.signal,
        )
        if (controller.signal.aborted) return
        if (res.model_key && activeModelKey && stripKeyPrefix(res.model_key) !== activeModelKey) {
          if (lastRequestedRef.current === reqKey) {
            lastRequestedRef.current = ""
          }
          return
        }
        if (res.status === "skipped" && res.note) {
          setNote(res.note)
        } else {
          setNote(null)
        }
      } catch {
        if (lastRequestedRef.current === reqKey) {
          lastRequestedRef.current = ""
        }
        // Speculative/background enhancement errors never disrupt prompt editing.
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null
          setBusy(false)
        }
      }
    },
    [store, name, tool, serverTool, reqKey, activeModelKey, prompt, enhancerMode, waits, client],
  )

  // Speculative pre-enhance after ~1.8s idle pause (cancelled cleanly on further typing or pending tool switch).
  useEffect(() => {
    const trimmed = prompt.trim()
    if (enhancerMode === "off" || waits || !trimmed || !store.projectId || !tool || serverTool !== tool) {
      // Its own end resets `busy`; asked for again if it's wanted again.
      abortRef.current?.abort()
      lastRequestedRef.current = ""
      return
    }
    const timer = window.setTimeout(() => {
      void triggerEnhance({ speculative: true, force: false })
    }, IDLE_ENHANCE_MS)
    return () => window.clearTimeout(timer)
  }, [prompt, enhancerMode, waits, models, store.projectId, tool, serverTool, triggerEnhance])

  // Speculative pre-enhance immediately once a switched tool has committed on Calcifer (`cl-1740`).
  useEffect(() => {
    if (!tool || serverTool !== tool) return
    if (tool === prevToolRef.current) return
    prevToolRef.current = tool
    setNote(null)
    if (enhancerMode === "off" || waits || !prompt.trim() || !store.projectId) return
    if (entry) {
      lastRequestedRef.current = reqKey
      return
    }
    void triggerEnhance({ speculative: true, force: false })
  }, [tool, serverTool, entry, reqKey, enhancerMode, waits, prompt, store.projectId, triggerEnhance])

  // Speculative pre-enhance immediately on prompt box exit (blur).
  useEffect(() => {
    if (blurTick === prevBlurRef.current) return
    prevBlurRef.current = blurTick
    if (enhancerMode === "off" || !prompt.trim() || serverTool !== tool) return
    void triggerEnhance({ speculative: true, force: false })
  }, [blurTick, enhancerMode, prompt, serverTool, tool, triggerEnhance])

  const asWritten = off ? madeAsWritten(toolObj?.fields ?? [], valuesOf(view)) : ""
  const badge = off ? ["Off", asWritten].filter(Boolean).join(" · ") : busy ? "Enhancing…" : rewrite ? entry?.rewriter_label || "Ready" : ""

  return (
    <div className="enhanced-drawer canvas-control" data-enhanced-drawer={name}>
      <button
        type="button"
        className="enhanced-drawer-toggle canvas-control"
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => setOpen((was) => !was)}
      >
        <span className="enhanced-drawer-chevron" aria-hidden="true">
          <Icon name="forward" />
        </span>
        <span className="enhanced-drawer-title">Enhanced prompt</span>
        {badge && <span className="enhanced-drawer-badge">{badge}</span>}
      </button>
      {open && (
        <div id={panelId} className="enhanced-drawer-body">
          {inferredChips.length > 0 && (
            <div className="inferred-params-chips" role="list" aria-label="Inferred parameters" data-inferred-params="true">
              {inferredChips.map((chip) => (
                <span key={chip.key} role="listitem" className="inferred-param-chip" data-inferred-param={chip.key} title={chip.title}>
                  {chip.label}
                </span>
              ))}
            </div>
          )}
          {rewrite ? (
            <p className="enhanced-drawer-text">{rewrite}</p>
          ) : (
            <p className="enhanced-drawer-note muted">
              {off ? `Renders send your prompt as you wrote it${asWritten && `: ${asWritten}`}.` : waits ? "This mentions a box that isn't made yet. Your prompt is rewritten once it is." : busy ? "Enhancing your prompt…" : outdated ? "Something the last rewrite was written from has changed. A render asks for a new one." : "The rewrite of your prompt appears here once it's ready."}
            </p>
          )}
          <div className="enhanced-drawer-actions">
            <button
              type="button"
              className="tb canvas-control"
              disabled={busy || off || waits || serverTool !== tool || !prompt.trim()}
              onClick={() => void triggerEnhance({ speculative: false, force: true })}
            >
              {busy ? "Enhancing…" : "Refresh"}
            </button>
            <AsWritten checked={off} fixed={off && !skips} onChange={(checked) => void store.setField(name, "rewriter", checked ? "off" : null)} />
          </div>
          {note && <p className="enhanced-drawer-note muted">{note}</p>}
        </div>
      )}
    </div>
  )
}
