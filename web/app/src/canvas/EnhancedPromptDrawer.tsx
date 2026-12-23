import { useQuery } from "@tanstack/react-query"
import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import type { NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"

const IDLE_ENHANCE_MS = 1800

interface EnhancedEntry {
  prompt?: string | null
  negative_prompt?: string | null
  active?: boolean
  basis?: string | null
  rewriter?: string | null
  rewriter_label?: string | null
  checkpoint?: string | null
  reused?: boolean | null
  timing_ms?: number | null
  manual?: boolean | null
}

function plainToolId(tool: string): string {
  const withoutRelease = tool.trim().split("@")[0]?.trim() ?? ""
  return withoutRelease.replace(/^(_\/|local\/)/, "").trim()
}

function primaryModelSlug(models: unknown): string | null {
  if (typeof models === "string") {
    const slug = models.trim().split("@")[0]?.trim()
    return slug || null
  }
  if (!models || typeof models !== "object" || Array.isArray(models)) return null
  const entries = Object.entries(models as Record<string, unknown>)
    .map(([slot, value]) => {
      const ref =
        typeof value === "string"
          ? value
          : value && typeof value === "object" && typeof (value as { ref?: unknown }).ref === "string"
            ? ((value as { ref: string }).ref as string)
            : ""
      return [slot, ref.trim()] as const
    })
    .filter(([, ref]) => ref.length > 0)
    .sort(([a], [b]) => a.localeCompare(b))
  const preferred =
    entries.find(([slot]) => /(?:^|\.)(?:model|base_model|checkpoint|transformer)$/i.test(slot)) ?? entries[0]
  if (!preferred) return null
  const slug = preferred[1].split("@")[0]?.trim()
  return slug || null
}

function activeModelKey(tool: string | null | undefined, models: unknown): string {
  if (!tool) return ""
  const plain = plainToolId(tool)
  if (!plain) return ""
  const slug = primaryModelSlug(models)
  return slug ? `${plain}@${slug}` : plain
}

function readEnhancedMap(raw: unknown): Record<string, EnhancedEntry> {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {}
  return raw as Record<string, EnhancedEntry>
}

/**
 * Collapsed-by-default disclosure drawer beneath the primary prompt box (`cl-1454` Phase 1B).
 * Triggers debounced (~1.8s idle) and on-blur speculative backend enhancement that writes directly
 * into project CRDT state, then displays the CRDT-synced enhanced prompt with inspect/edit/clear controls.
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
  const panelId = useId()
  const { data: settings } = useQuery({
    queryKey: ["settings"],
    queryFn: ({ signal }) => client.settings(signal),
    enabled: !client.transport.channel,
    staleTime: 60_000,
  })

  const enhancerMode = settings?.prompt_enhancer || "qwen4"
  const tool = view.asset?.tool ?? null
  const modelsField = store.valueOf(name, "models")
  const modelKey = useMemo(() => activeModelKey(tool, modelsField), [tool, modelsField])
  const enhancedMap = useMemo(() => readEnhancedMap(store.valueOf(name, "enhanced")), [store, name, view.asset?.fields])
  const entry = useMemo(() => {
    if (modelKey && enhancedMap[modelKey]) return enhancedMap[modelKey]
    const plain = tool ? plainToolId(tool) : ""
    if (plain && enhancedMap[plain]) return enhancedMap[plain]
    return undefined
  }, [enhancedMap, modelKey, tool])

  const syncedText = typeof entry?.prompt === "string" ? entry.prompt : ""

  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<string | null>(null)
  const [draft, setDraft] = useState(syncedText)
  const [editing, setEditing] = useState(false)

  const abortRef = useRef<AbortController | null>(null)
  const lastRequestedRef = useRef<string>("")
  const prevBlurRef = useRef(blurTick)

  useEffect(() => {
    if (!editing) setDraft(syncedText)
  }, [syncedText, editing])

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
      if (!projectId || !tool || !trimmed || enhancerMode === "off") return
      const reqKey = `${projectId}|${name}|${modelKey}|${enhancerMode}|${trimmed}`
      if (!opts.force && reqKey === lastRequestedRef.current) return
      lastRequestedRef.current = reqKey

      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller
      setBusy(true)
      if (opts.force) setNote(null)
      try {
        await store.save(name)
        if (controller.signal.aborted) return
        const res = await client.enhanceAsset(
          projectId,
          name,
          { speculative: opts.speculative, force: opts.force },
          controller.signal,
        )
        if (controller.signal.aborted) return
        if (res.status === "skipped" && res.note) {
          setNote(res.note)
        } else {
          setNote(null)
        }
      } catch {
        // Speculative/background enhancement errors never disrupt prompt editing.
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null
          setBusy(false)
        }
      }
    },
    [store, name, tool, modelKey, prompt, enhancerMode, client],
  )

  // Speculative pre-enhance after ~1.8s idle pause (cancelled cleanly on further typing).
  useEffect(() => {
    const trimmed = prompt.trim()
    if (enhancerMode === "off" || !trimmed || !store.projectId || !tool) {
      abortRef.current?.abort()
      abortRef.current = null
      return
    }
    const timer = window.setTimeout(() => {
      void triggerEnhance({ speculative: true, force: false })
    }, IDLE_ENHANCE_MS)
    return () => window.clearTimeout(timer)
  }, [prompt, enhancerMode, modelKey, store.projectId, tool, triggerEnhance])

  // Speculative pre-enhance immediately on prompt box exit (blur).
  useEffect(() => {
    if (blurTick === prevBlurRef.current) return
    prevBlurRef.current = blurTick
    if (enhancerMode === "off" || !prompt.trim()) return
    void triggerEnhance({ speculative: true, force: false })
  }, [blurTick, enhancerMode, prompt, triggerEnhance])

  const commitManualEdit = () => {
    setEditing(false)
    const nextText = draft.trim()
    if (nextText === syncedText.trim() || !modelKey) return
    if (!nextText) {
      clearEnhanced()
      return
    }
    const nextMap: Record<string, EnhancedEntry> = {
      ...enhancedMap,
      [modelKey]: {
        ...(entry ?? {}),
        prompt: nextText,
        active: true,
        manual: true,
      },
    }
    void store.setField(name, "enhanced", nextMap)
  }

  const clearEnhanced = () => {
    setDraft("")
    setNote(null)
    lastRequestedRef.current = ""
    if (!modelKey) return
    const nextMap: Record<string, EnhancedEntry> = { ...enhancedMap }
    delete nextMap[modelKey]
    const plain = tool ? plainToolId(tool) : ""
    if (plain) delete nextMap[plain]
    void store.setField(name, "enhanced", Object.keys(nextMap).length ? nextMap : null)
  }

  const badge = busy
    ? "Enhancing…"
    : enhancerMode === "off"
      ? "Off"
      : entry?.manual
        ? "Edited"
        : entry?.rewriter_label || (syncedText ? "Ready" : "")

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
          <textarea
            className="enhanced-drawer-input canvas-control"
            aria-label="Enhanced prompt"
            rows={4}
            placeholder={
              enhancerMode === "off"
                ? "Prompt enhancement is turned off in Settings."
                : busy
                  ? "Enhancing prompt…"
                  : "Enhanced prompt will appear here once ready, or type to override."
            }
            value={draft}
            onFocus={() => setEditing(true)}
            onChange={(event) => setDraft(event.target.value)}
            onBlur={commitManualEdit}
          />
          <div className="enhanced-drawer-actions">
            <button
              type="button"
              className="tb canvas-control"
              disabled={busy || enhancerMode === "off" || !prompt.trim()}
              onClick={() => void triggerEnhance({ speculative: false, force: true })}
            >
              {busy ? "Enhancing…" : "Refresh"}
            </button>
            {syncedText && (
              <button type="button" className="tb canvas-control" onClick={clearEnhanced}>
                Clear
              </button>
            )}
          </div>
          {note && <p className="enhanced-drawer-note muted">{note}</p>}
        </div>
      )}
    </div>
  )
}
