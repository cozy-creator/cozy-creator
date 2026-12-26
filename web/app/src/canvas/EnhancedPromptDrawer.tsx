import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react"
import { useConnection } from "../app/Connection"
import { AsWritten, useRewriterSetting } from "../panels/common"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import type { NodeRecord } from "./CanvasStore"
import { chosenOf, grouped, promptSaved, type Setting, settingsOf, settingWords } from "./chosen"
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
  /** No rewrite could be used: `prompt` is the person's own, for the settings that were read from it. */
  as_written?: boolean
}

function readEnhancedMap(raw: unknown): Record<string, EnhancedEntry> {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {}
  return raw as Record<string, EnhancedEntry>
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
  const tools = useSignal(store.tools)
  const { client } = useConnection()
  const panelId = useId()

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
  const off = enhancerMode === "off"
  const tool = view.asset?.tool ?? null
  const models = JSON.stringify(store.valueOf(name, "models") ?? null)
  const basis = view.asset?.basis
  const enhancedMap = useMemo(() => readEnhancedMap(store.valueOf(name, "enhanced")), [store, name, view.asset?.fields])
  // Only one written from what the box says now, by the rewriter it asks for, is sent.
  const entry = off || !basis ? undefined : Object.values(enhancedMap).find((held) => held.basis === basis && held.rewriter === enhancerMode)
  const rewrite = entry?.prompt ?? ""
  const waits = !off && readsUnmade(view.asset)
  const outdated = !rewrite && Object.values(enhancedMap).some((held) => held.prompt)

  const settings = settingsOf(view, tools)
  // What's set by hand isn't asked of the rewriter, and its words have to fit it.
  const byHand = JSON.stringify(settings.filter(({ by }) => by === "person").map(({ field, value }) => [field.field, value]))

  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<string | null>(null)
  const [unread, setUnread] = useState<"later" | "failed" | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const lastRequestedRef = useRef<string>("")
  const prevBlurRef = useRef(blurTick)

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
      if (!projectId || !tool || !trimmed || enhancerMode === "off" || waits) return
      const reqKey = `${projectId}|${name}|${models}|${enhancerMode}|${byHand}|${trimmed}`
      if (!opts.force && reqKey === lastRequestedRef.current) return
      lastRequestedRef.current = reqKey

      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller
      setBusy(true)
      setUnread(null)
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
        setNote((res.status === "skipped" || res.status === "later") && res.note ? res.note : null)
        setUnread(res.status === "later" ? "later" : res.status === "skipped" ? "failed" : null)
      } catch {
        // Speculative/background enhancement errors never disrupt prompt editing.
        if (!controller.signal.aborted) setUnread("failed")
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null
          setBusy(false)
        }
      }
    },
    [store, name, tool, models, byHand, prompt, enhancerMode, waits, client],
  )

  // Speculative pre-enhance after ~1.8s idle pause (cancelled cleanly on further typing).
  useEffect(() => {
    // One for the words as they were would only keep its machine from the next.
    abortRef.current?.abort()
    const trimmed = prompt.trim()
    if (enhancerMode === "off" || waits || !trimmed || !store.projectId || !tool) {
      // Asked for again if it's wanted again.
      lastRequestedRef.current = ""
      return
    }
    const timer = window.setTimeout(() => {
      void triggerEnhance({ speculative: true, force: false })
    }, IDLE_ENHANCE_MS)
    return () => window.clearTimeout(timer)
  }, [prompt, enhancerMode, waits, models, byHand, store.projectId, tool, triggerEnhance])

  // Speculative pre-enhance immediately on prompt box exit (blur).
  useEffect(() => {
    if (blurTick === prevBlurRef.current) return
    prevBlurRef.current = blurTick
    if (enhancerMode === "off" || !prompt.trim()) return
    void triggerEnhance({ speculative: true, force: false })
  }, [blurTick, enhancerMode, prompt, triggerEnhance])

  // Put off for want of a free machine, it's asked again once one is.
  const free = useSignal(store.machineFree)
  const wasFree = useRef(free)
  useEffect(() => {
    const turned = free && !wasFree.current
    wasFree.current = free
    if (!turned || unread !== "later") return
    lastRequestedRef.current = ""
    void triggerEnhance({ speculative: true, force: false })
  }, [free, unread, triggerEnhance])

  const reads = !off && !waits && Boolean(tool && prompt.trim()) && settings.length > 0
  const read = Boolean(rewrite && chosenOf(view) && promptSaved(view, tools))
  const reading = !reads || read ? undefined : busy ? "now" : (unread ?? "now")
  useEffect(() => {
    if (store.get(name)?.ui.reading !== reading) store.patchUi(name, { reading })
  }, [store, name, reading])
  const badge = off ? "Off" : busy ? "Enhancing…" : entry?.as_written ? "As written" : rewrite ? entry?.rewriter_label || "Ready" : ""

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
      <ReadSettings settings={settings} reading={reading} set={(field, value) => void store.setField(name, field, value)} />
      {open && (
        <div id={panelId} className="enhanced-drawer-body">
          {entry?.as_written ? (
            <p className="enhanced-drawer-note muted">{entry.rewriter_label || "The rewriter"} gave no usable rewrite, so your prompt goes as you wrote it. Another wording may help.</p>
          ) : rewrite ? (
            <p className="enhanced-drawer-text">{rewrite}</p>
          ) : (
            <p className="enhanced-drawer-note muted">
              {off ? "Renders send your prompt as you wrote it." : waits ? "This mentions a box that isn't made yet. Your prompt is rewritten once it is." : busy ? "Enhancing your prompt…" : outdated ? "Something the last rewrite was written from has changed. A render asks for a new one." : "The rewrite of your prompt appears here once it's ready."}
            </p>
          )}
          <div className="enhanced-drawer-actions">
            <button
              type="button"
              className="tb canvas-control"
              disabled={busy || off || waits || !prompt.trim()}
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

/** What the rewriter read from the prompt, what it chose by itself, and what's set by hand, which one click gives back to it. */
function ReadSettings({ settings, reading, set }: { settings: Setting[]; reading?: "now" | "later" | "failed"; set: (field: string, value: unknown) => void }) {
  const by = (who: Setting["by"]) => settings.filter((setting) => setting.by === who)
  const usual = by("default").filter(({ value }) => value !== false)
  const groups = ([["From your words", "words"], ["Chosen", "rewriter"], ["By hand", "person"]] as const).map(([label, who]) => ({ label, held: by(who) })).filter(({ held }) => held.length)
  if (!reading && !groups.length) return null
  return (
    <div className="enhanced-drawer-chosen" role="group" aria-label="Settings of this render">
      {groups.map(({ label, held }) => (
        <span key={label} className="enhanced-drawer-read">
          <span className="muted">{label}</span>
          {grouped(held).map(({ words, said, held: turned }) => {
            const byHand = turned[0].by === "person"
            const label = turned.map(({ field }) => field.label).join(", ")
            return (
              <button
                key={label}
                type="button"
                className="tb canvas-control"
                aria-label={byHand ? `${label}: back to Auto` : `${label}: set by hand`}
                title={byHand ? "Back to Auto" : `${said ? `“${said}”. ` : ""}Click to set it by hand`}
                onClick={() => turned.forEach(({ field, value }) => set(field.field, byHand ? null : value))}
              >
                {words}
                {byHand && <Icon name="close" />}
              </button>
            )
          })}
        </span>
      ))}
      {reading === "now" && <span className="muted" role="status">Reading your words…</span>}
      {reading === "later" && <span className="muted" role="status">Your words are read when you press Render.</span>}
      {reading === "failed" && <span className="muted" role="status">Your words couldn’t be read. Render tries again{usual.length ? `; if that fails too, the usual goes: ${usual.map(({ field, value }) => settingWords(field, value)).join(", ")}` : ""}.</span>}
    </div>
  )
}
