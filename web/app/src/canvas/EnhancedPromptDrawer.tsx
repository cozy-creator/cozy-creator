import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react"
import type { EnhancingNow } from "../api/calcifer"
import { useConnection } from "../app/Connection"
import { AsWritten, useRewriterSetting } from "../panels/common"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import {
  activeEnhancedModelKey,
  lookupEnhancedForModelKey,
  lookupTool,
  readEnhancedMap,
  resolveEnhancerMode,
  selectActiveEnhancedEntry,
  type EnhancedEntry,
} from "./autoRoute"
import { fieldsOf } from "./controls"
import type { NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { formatInferredParamChips, madeAsWritten } from "./inferredParams"
import { valuesOf } from "./shown"

export { activeEnhancedModelKey, resolveEnhancerMode, selectActiveEnhancedEntry, type EnhancedEntry }

const IDLE_ENHANCE_MS = 1800

/** Formats the concise drawer toggle pill when Qwen-4 skipped one or more optional references (`cl-1851`). */
export function skippedRefsPillText(omitted: readonly string[] | null | undefined): string | null {
  const count = Array.isArray(omitted) ? omitted.filter((id) => typeof id === "string" && id.trim().length > 0).length : 0
  if (count === 0) return null
  return count === 1 ? "1 ref skipped" : `${count} refs skipped`
}

/** Merges a newly pinned semantic reference ID into existing pinned IDs without case-insensitive duplicates. */
export function mergePinnedReferences(existing: readonly string[] | null | undefined, addId: string): string[] {
  const cleanAdd = addId.trim()
  const out: string[] = []
  const seen = new Set<string>()
  for (const raw of existing ?? []) {
    const trimmed = typeof raw === "string" ? raw.trim() : ""
    const key = trimmed.toLowerCase()
    if (trimmed && !seen.has(key)) {
      seen.add(key)
      out.push(trimmed)
    }
  }
  if (cleanAdd && !seen.has(cleanAdd.toLowerCase())) {
    out.push(cleanAdd)
  }
  return out
}

/** Removes a previously pinned semantic reference ID (case-insensitive) so Include pins can be toggled back off. */
export function removePinnedReference(existing: readonly string[] | null | undefined, removeId: string): string[] {
  const removeKey = removeId.trim().toLowerCase()
  const out: string[] = []
  const seen = new Set<string>()
  for (const raw of existing ?? []) {
    const trimmed = typeof raw === "string" ? raw.trim() : ""
    const key = trimmed.toLowerCase()
    if (trimmed && key !== removeKey && !seen.has(key)) {
      seen.add(key)
      out.push(trimmed)
    }
  }
  return out
}

/** Builds the `POST /enhance` request body, preserving explicit `pinned_references: []` when unpinning the last pin. */
export function buildEnhanceRequestBody(opts: {
  speculative: boolean
  force: boolean
  pinnedReferences?: string[]
}): { speculative: boolean; force: boolean; pinned_references?: string[] } {
  return {
    speculative: opts.speculative,
    force: opts.force,
    ...(opts.pinnedReferences !== undefined ? { pinned_references: opts.pinnedReferences } : {}),
  }
}

function stripKeyPrefix(raw: string): string {
  const trimmed = raw.trim()
  if (trimmed.startsWith("_/")) return trimmed.slice(2).trim()
  if (trimmed.startsWith("local/")) return trimmed.slice(6).trim()
  return trimmed
}

/** What it mentions has a box with nothing in it yet: then a rewrite can't say what it was written from, and no render would send it. */
const readsUnmade = (asset: NodeRecord["asset"]) => (asset?.reads ?? []).some((read) => read.version == null && !read.key)

/** What rewrites `name`'s prompt, whether that's nothing by its own choice (`skips`), and the rewrite that a render would send now. */
export function useRewrite(name: string, view: NodeRecord) {
  const store = useCanvasStore()
  // The box's own choice as a render reads it (`EnhancerMode::parse_lenient`), else Settings'.
  const own = String(store.valueOf(name, "rewriter") ?? "").trim()
  const skips = /^(off|raw|none)$/.test(own.toLowerCase())
  const enhancerMode = resolveEnhancerMode(own, useRewriterSetting())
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
 * Selects live enhancement status ONLY when it belongs to the active model key and enhancer is enabled
 * (never leaking a queued/enhancing badge across model switches, `cl-1855`).
 */
export function selectActiveEnhancing(
  enhancing: EnhancingNow | null | undefined,
  modelKey: string | null,
  enhancerMode: string,
): EnhancingNow | null {
  if (!enhancing || !modelKey || enhancerMode === "off") return null
  if (stripKeyPrefix(enhancing.model_key) !== modelKey) return null
  return enhancing
}

export interface EnhancedDrawerPresentation {
  phase: "off" | "queued" | "enhancing" | "ready" | "idle"
  badge: string
  bodyNote: string
  canRefresh: boolean
  canCancel: boolean
}

/** Pure calm-UX state projection for `EnhancedPromptDrawer` (`cl-1855`). */
export function describeEnhancedDrawerState(opts: {
  off: boolean
  /** With the rewriter off: the settings that then go out unchosen (`madeAsWritten`). */
  asWritten?: string
  waits: boolean
  /** It's another draft than the one the box says, which alone is rewritten ahead. */
  aside?: boolean
  outdated: boolean
  hasPrompt: boolean
  serverToolMatches: boolean
  localBusy: boolean
  rewrite: string
  entryLabel?: string | null
  liveEnhancing: EnhancingNow | null
}): EnhancedDrawerPresentation {
  const { off, asWritten, waits, aside, outdated, hasPrompt, serverToolMatches, localBusy, rewrite, entryLabel, liveEnhancing } = opts
  const canInvoke = !off && !waits && !aside && serverToolMatches && hasPrompt
  if (off) {
    return {
      phase: "off",
      badge: ["Off", asWritten].filter(Boolean).join(" · "),
      bodyNote: `Renders send your prompt as you wrote it${asWritten ? `: ${asWritten}` : ""}.`,
      canRefresh: false,
      canCancel: false,
    }
  }
  if (liveEnhancing?.phase === "queued") {
    const label = liveEnhancing.rewriter_label?.trim() || "Qwen-4"
    return {
      phase: "queued",
      badge: `Queued for ${label}…`,
      bodyNote: `Queued for ${label}… It will enhance automatically when the GPU is free.`,
      canRefresh: canInvoke,
      canCancel: true,
    }
  }
  if (liveEnhancing?.phase === "enhancing" || localBusy) {
    return {
      phase: "enhancing",
      badge: "Enhancing…",
      bodyNote: "Enhancing your prompt…",
      canRefresh: false,
      canCancel: true,
    }
  }
  if (rewrite) {
    return {
      phase: "ready",
      badge: entryLabel || "Ready",
      bodyNote: "",
      canRefresh: canInvoke,
      canCancel: false,
    }
  }
  return {
    phase: "idle",
    badge: "",
    bodyNote: waits
      ? "This mentions a box that isn't made yet. Your prompt is rewritten once it is."
      : aside
        ? "This draft's prompt is rewritten when it's rendered."
      : outdated
        ? "Something the last rewrite was written from has changed. A render asks for a new one."
        : "The rewrite of your prompt appears here once it's ready.",
    canRefresh: canInvoke,
    canCancel: false,
  }
}

/** The rewrite of box `name`'s words: asked for as somebody pauses or leaves them (`blurTick`), and what it's at. Calcifer writes it into the
 *  project. `prompt`: the words as they're typed now. */
export function useRewriting({ name, view, prompt, blurTick }: { name: string; view: NodeRecord; prompt: string; blurTick: number }) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const tools = useSignal(store.tools)

  const { enhancerMode, skips, entry, activeModelKey, activeRaw, tool, rawModels } = useRewrite(name, view)
  const off = enhancerMode === "off"
  const serverTool = view.serverAsset?.tool ?? null
  const models = JSON.stringify(rawModels)
  // Of a model, what its box's words ask for: an edit's kind is nothing to a new video.
  const toolFields = useMemo(() => (view.asset && tool === view.asset.tool ? fieldsOf(view.asset, tools) : lookupTool(tools, tool, view.asset?.kind)?.fields), [tools, tool, view.asset])
  const inferredChips = useMemo(
    // What was set by hand since counts instead, and megapixels over the original's size, too.
    () => formatInferredParamChips(entry?.inferred_params, toolFields).filter((chip) => [chip.key, ...(chip.key === "keep_size" ? ["megapixels"] : [])].every((field) => store.valueOf(name, field) == null)),
    [entry?.inferred_params, toolFields, store, name, view.asset?.fields],
  )
  const rewrite = entry?.prompt ?? ""
  const waits = !off && readsUnmade(view.asset)
  const aside = store.writesAside(name)
  const outdated = !rewrite && Boolean(activeRaw?.prompt)
  const draftId = store.activeDraftIdOf(name) ?? "live"
  const liveEnhancing = useMemo(
    () => selectActiveEnhancing(view.asset?.enhancing, activeModelKey, enhancerMode),
    [view.asset?.enhancing, activeModelKey, enhancerMode],
  )
  const reqKey =
    store.projectId && tool
      ? `${store.projectId}|${name}|${draftId}|${tool}|${models}|${enhancerMode}|${prompt.trim()}`
      : ""

  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const idleTimerRef = useRef<number | null>(null)
  const lastRequestedRef = useRef<string>("")
  const prevBlurRef = useRef(blurTick)
  const prevToolRef = useRef<string | null>(serverTool)

  const clearIdleTimer = useCallback(() => {
    if (idleTimerRef.current !== null) {
      window.clearTimeout(idleTimerRef.current)
      idleTimerRef.current = null
    }
  }, [])

  const askRef = useRef<(opts: { speculative: boolean; force: boolean }) => Promise<void>>(async () => {})

  // Whoever goes on to another box is still owed the rewrite of what they typed here: Calcifer keeps its place in line (cl-1855).
  useEffect(() => {
    return () => {
      const typed = idleTimerRef.current !== null
      clearIdleTimer()
      if (typed) void askRef.current({ speculative: true, force: false })
    }
  }, [clearIdleTimer])

  const triggerEnhance = useCallback(
    async (opts: { speculative: boolean; force: boolean; takesPlace?: boolean; pinnedReferences?: string[] }) => {
      const projectId = store.projectId
      const trimmed = prompt.trim()
      if (!projectId || !tool || serverTool !== tool || !trimmed || enhancerMode === "off" || waits || aside) return
      if (!opts.force && !opts.takesPlace && reqKey === lastRequestedRef.current) return
      clearIdleTimer()
      lastRequestedRef.current = reqKey
      // Only its answer is no longer listened to. What Calcifer has in line goes on until the box's words change.
      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller
      setBusy(true)
      if (opts.force || opts.takesPlace) setNote(null)
      try {
        await store.ready(name)
        if (controller.signal.aborted || readsUnmade(store.get(name)?.asset)) return
        const res = await client.enhanceAsset(
          projectId,
          name,
          buildEnhanceRequestBody(opts),
          controller.signal,
        )
        if (controller.signal.aborted || abortRef.current !== controller) return
        if (res.model_key && activeModelKey && stripKeyPrefix(res.model_key) !== activeModelKey) {
          if (lastRequestedRef.current === reqKey) {
            lastRequestedRef.current = ""
          }
          return
        }
        if (res.status === "superseded" || res.status === "canceled") {
          clearIdleTimer()
          setNote(null)
        } else if (res.status === "skipped" && res.note) {
          setNote(res.note)
        } else {
          setNote(null)
        }
      } catch {
        if (!controller.signal.aborted && abortRef.current === controller && lastRequestedRef.current === reqKey) {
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
    [clearIdleTimer, store, name, tool, serverTool, reqKey, activeModelKey, prompt, enhancerMode, waits, aside, client],
  )

  askRef.current = triggerEnhance

  const cancelEnhance = useCallback(() => {
    clearIdleTimer()
    abortRef.current?.abort()
    abortRef.current = null
    // Keep `reqKey` marked as handled so neither a pending idle timer nor a subsequent blur
    // resurrects the canceled rewrite until the user edits the prompt or clicks Refresh (`cl-1855`).
    lastRequestedRef.current = reqKey
    setBusy(false)
    setNote(null)
    if (store.projectId) {
      void client.cancelEnhanceAsset(store.projectId, name).catch(() => {})
    }
  }, [clearIdleTimer, reqKey, store.projectId, name, client])

  // Speculative pre-enhance after ~1.8s idle pause (immediately cancels stale in-flight/queued
  // speculative requests on further typing, draft switch, or pending tool switch, `cl-1855`).
  useEffect(() => {
    clearIdleTimer()
    const trimmed = prompt.trim()
    if (enhancerMode === "off" || waits || !trimmed || !store.projectId || !tool || serverTool !== tool) {
      // Its own end resets `busy`; asked for again if it's wanted again.
      abortRef.current?.abort()
      lastRequestedRef.current = ""
      setNote(null)
      return
    }
    if (lastRequestedRef.current && reqKey !== lastRequestedRef.current) {
      abortRef.current?.abort()
      lastRequestedRef.current = ""
      setNote(null)
    }
    if (lastRequestedRef.current === reqKey) {
      return
    }
    idleTimerRef.current = window.setTimeout(() => {
      idleTimerRef.current = null
      void triggerEnhance({ speculative: true, force: false })
    }, IDLE_ENHANCE_MS)
    return () => {
      clearIdleTimer()
    }
  }, [clearIdleTimer, prompt, draftId, enhancerMode, waits, models, reqKey, store.projectId, tool, serverTool, triggerEnhance])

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

  const asWritten = off ? madeAsWritten(toolFields ?? [], valuesOf(view)) : ""
  const presentation = describeEnhancedDrawerState({
    off,
    asWritten,
    waits,
    aside,
    outdated,
    hasPrompt: Boolean(prompt.trim()),
    serverToolMatches: serverTool === tool,
    localBusy: busy,
    rewrite,
    entryLabel: entry?.rewriter_label,
    liveEnhancing,
  })
  const isQueued = presentation.phase === "queued"
  const omittedRefs = !off && Array.isArray(entry?.omitted_references)
    ? entry.omitted_references.filter((id) => typeof id === "string" && id.trim().length > 0)
    : []
  const pinnedRefs = !off && Array.isArray(entry?.pinned_references)
    ? entry.pinned_references.filter((id) => typeof id === "string" && id.trim().length > 0)
    : []

  const can = !busy && !waits && !aside && serverTool === tool && Boolean(prompt.trim())
  return {
    off, skips, entry, rewrite, inferredChips, presentation, note, omittedRefs, pinnedRefs, can, toolFields, stale: rewrite ? "" : (activeRaw?.prompt ?? ""),
    refresh: () => void triggerEnhance({ speculative: false, force: !isQueued, takesPlace: isQueued }),
    cancel: cancelEnhance,
    include: (id: string) => void triggerEnhance({ speculative: false, force: true, pinnedReferences: mergePinnedReferences(entry?.pinned_references, id) }),
    letGo: (id: string) => void triggerEnhance({ speculative: false, force: true, pinnedReferences: removePinnedReference(entry?.pinned_references, id) }),
  }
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
  const panelId = useId()
  const [open, setOpen] = useState(false)
  const { off, skips, rewrite, inferredChips, presentation, note, omittedRefs, pinnedRefs, can, refresh, cancel, include, letGo } = useRewriting({ name, view, prompt, blurTick })
  const skippedPill = off ? null : skippedRefsPillText(omittedRefs)

  return (
    <div className="enhanced-drawer canvas-control" data-enhanced-drawer={name} data-enhance-phase={presentation.phase}>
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
        {skippedPill && (
          <span className="enhanced-drawer-badge is-skipped" data-skipped-refs-pill="true">
            {skippedPill}
          </span>
        )}
        {presentation.badge && <span className="enhanced-drawer-badge">{presentation.badge}</span>}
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
            <p className="enhanced-drawer-note muted">{presentation.bodyNote}</p>
          )}
          {omittedRefs.length > 0 && (
            <div className="enhanced-drawer-omitted" data-omitted-refs="true">
              <span className="enhanced-drawer-omitted-label">Skipped references:</span>
              <ul className="enhanced-drawer-omitted-list">
                {omittedRefs.map((refId) => (
                  <li key={refId} className="enhanced-drawer-omitted-item">
                    <code className="enhanced-drawer-omitted-id">{refId}</code>
                    <button
                      type="button"
                      className="tb enhanced-drawer-include canvas-control"
                      aria-pressed="false"
                      data-pin-ref={refId}
                      disabled={!can}
                      onClick={() => include(refId)}
                    >
                      Include
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {pinnedRefs.length > 0 && (
            <div className="enhanced-drawer-pinned" data-pinned-refs="true">
              <span className="enhanced-drawer-omitted-label">Included references:</span>
              <ul className="enhanced-drawer-omitted-list">
                {pinnedRefs.map((refId) => (
                  <li key={refId} className="enhanced-drawer-pinned-item">
                    <code className="enhanced-drawer-omitted-id">{refId}</code>
                    <button
                      type="button"
                      className="tb enhanced-drawer-unpin canvas-control"
                      aria-pressed="true"
                      data-unpin-ref={refId}
                      title="Unpin and let the rewriter decide"
                      disabled={!can}
                      onClick={() => letGo(refId)}
                    >
                      Included ×
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
          <div className="enhanced-drawer-actions">
            <button
              type="button"
              className="tb canvas-control"
              disabled={!presentation.canRefresh}
              onClick={refresh}
            >
              {presentation.phase === "enhancing" ? "Enhancing…" : "Refresh"}
            </button>
            {presentation.canCancel && (
              <button
                type="button"
                className="tb canvas-control"
                onClick={cancel}
              >
                Cancel
              </button>
            )}
            <AsWritten checked={off} fixed={off && !skips} onChange={(checked) => void store.setField(name, "rewriter", checked ? "off" : null)} />
          </div>
          {note && presentation.phase !== "queued" && <p className="enhanced-drawer-note muted">{note}</p>}
        </div>
      )}
    </div>
  )
}
