import { type FocusEvent, type KeyboardEvent, useEffect, useRef, useState } from "react"
import { ApiError } from "../api/client"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import { say } from "../ui/notes"
import type { NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { shownOf } from "./shown"

interface DescribableAsset {
  kind: string
  sha256?: string | null
  absent?: boolean
  prefixes?: ReadonlyArray<{ main?: { field?: string; absent?: boolean } | null }>
}

function canAutoDescribeAsset(asset: DescribableAsset | undefined): boolean {
  if (!asset || asset.kind !== "image") return false
  if (asset.sha256 && !asset.absent) return true
  return Boolean(asset.prefixes?.some((version) => version.main && !version.main.absent && version.main.field === "image"))
}

function showAssetDescription(asset: DescribableAsset | undefined, description: unknown): boolean {
  if (!asset || asset.kind !== "image") return false
  return canAutoDescribeAsset(asset) || (typeof description === "string" && description.trim().length > 0)
}

function formatVlmError(error: { code?: string; message?: string; remedy?: string | null }): string {
  const message = error.message?.trim()
  const remedy = error.remedy?.trim()
  if (message && remedy && !message.includes(remedy)) return `${message} ${remedy}`
  if (message) return message
  if (error.code === "vlm_unavailable") return "No VLM backend is ready. Connect a machine or configure a VLM endpoint."
  return "Couldn't complete VLM request."
}

/**
 * Compact, quiet inline Asset Description control for image/character/prop/environment assets
 * in Focus view (`#4408` Phase 3): click to edit inline (persisted via `PATCH /v1/projects/{id}/assets/{name}`),
 * or click Auto-describe (`POST /v1/projects/{id}/assets/{name}/caption`) with spinner and error hint.
 */
export function AssetDescription({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const raw = store.valueOf(name, "description")
  const storeDescription = typeof raw === "string" ? raw : ""
  const asset = view.asset
  const canDescribe = canAutoDescribeAsset(asset)
  const visible = showAssetDescription(asset, raw)

  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState("")
  const [busy, setBusy] = useState(false)
  const [justDescribed, setJustDescribed] = useState<{ asset: string; base: string; text: string } | null>(null)

  const containerRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const abortRef = useRef<AbortController | null>(null)
  const requestIdRef = useRef(0)
  const editingRef = useRef(editing)
  editingRef.current = editing
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      requestIdRef.current++
      abortRef.current?.abort()
      abortRef.current = null
    }
  }, [])

  useEffect(() => {
    requestIdRef.current++
    abortRef.current?.abort()
    abortRef.current = null
    setEditing(false)
    setBusy(false)
    setJustDescribed(null)
  }, [name])

  useEffect(() => {
    if (justDescribed && (justDescribed.asset !== name || storeDescription === justDescribed.text)) {
      setJustDescribed(null)
    }
  }, [justDescribed, name, storeDescription])

  useEffect(() => {
    if (!editing || !inputRef.current) return
    const el = inputRef.current
    el.focus({ preventScroll: true })
    const end = el.value.length
    el.setSelectionRange(end, end)
  }, [editing])

  if (!visible || !asset) return null

  const shownDescription =
    justDescribed && justDescribed.asset === name && storeDescription === justDescribed.base
      ? justDescribed.text
      : storeDescription

  const openEditor = () => {
    setDraft(shownDescription)
    setEditing(true)
  }

  const commitEdit = () => {
    const next = draft.trim()
    setEditing(false)
    if (next === shownDescription.trim()) return
    // Abort any in-flight auto-describe so a late response never overwrites a manual edit.
    if (abortRef.current) {
      requestIdRef.current++
      abortRef.current.abort()
      abortRef.current = null
      setBusy(false)
    }
    setJustDescribed(null)
    void store.setField(name, "description", next || null)
  }

  const cancelEdit = () => {
    setEditing(false)
    setDraft(shownDescription)
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.nativeEvent.isComposing) return
    if (event.key === "Escape") {
      event.preventDefault()
      event.stopPropagation()
      cancelEdit()
      return
    }
    if (event.key === "Enter" && (!event.shiftKey || event.metaKey || event.ctrlKey)) {
      event.preventDefault()
      event.stopPropagation()
      commitEdit()
    }
  }

  const handleBlur = (event: FocusEvent<HTMLTextAreaElement>) => {
    const nextTarget = event.relatedTarget as Node | null
    if (nextTarget && containerRef.current?.contains(nextTarget)) return
    commitEdit()
  }

  const autoDescribe = async () => {
    if (busy || !canDescribe) return
    const projectId = store.projectId
    if (!projectId) return

    const reqId = ++requestIdRef.current
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    setBusy(true)

    const shown = shownOf(view)
    const body = shown && !shown.absent && shown.number !== undefined ? { version: shown.number } : {}
    const servedName = store.servedName(name)

    try {
      const result = await client.captionAsset(projectId, servedName, body, controller.signal)
      if (!mountedRef.current || controller.signal.aborted || requestIdRef.current !== reqId) return
      const description = result.description.trim()
      if (description) {
        setJustDescribed({ asset: name, base: storeDescription, text: description })
        if (editingRef.current) setDraft(description)
        store.ports.readAgain([store.servedName(name)])
      }
    } catch (caught) {
      if (!mountedRef.current || requestIdRef.current !== reqId) return
      if (caught instanceof DOMException && caught.name === "AbortError") return
      const message = caught instanceof ApiError
        ? formatVlmError(caught.body)
        : caught instanceof Error
          ? caught.message
          : "Couldn't auto-describe this image."
      say(message, caught)
    } finally {
      if (mountedRef.current && requestIdRef.current === reqId) {
        abortRef.current = null
        setBusy(false)
      }
    }
  }

  const autoButton = canDescribe ? (
    <button
      type="button"
      className={`desc-auto canvas-control ${busy ? "busy" : ""}`}
      disabled={busy || !store.projectId}
      aria-label={busy ? "Describing image" : "Auto-describe image"}
      title={shownDescription ? "Regenerate description from image" : "Auto-describe this image"}
      onMouseDown={(event) => event.preventDefault()}
      onClick={() => void autoDescribe()}
    >
      {busy ? <span className="desc-spinner" aria-hidden="true" /> : <Icon name="touch" />}
      {busy ? "Describing…" : "Auto-describe"}
    </button>
  ) : null

  return (
    <div ref={containerRef} className="asset-description canvas-control" data-asset-description="">
      {editing ? (
        <div className="desc-open">
          <div className="desc-head">
            <span className="desc-label">Description</span>
            <div className="desc-actions">
              {autoButton}
              <button
                type="button"
                className="desc-done canvas-control"
                onMouseDown={(event) => event.preventDefault()}
                onClick={commitEdit}
              >
                Done
              </button>
            </div>
          </div>
          <textarea
            ref={inputRef}
            className="field desc-input canvas-control"
            rows={2}
            aria-label="Asset description"
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={handleKeyDown}
            onBlur={handleBlur}
          />
        </div>
      ) : (
        <div className="desc-row">
          <button
            type="button"
            className={`desc-line canvas-control ${shownDescription ? "" : "empty"}`}
            aria-label={shownDescription ? `Edit description: ${shownDescription}` : "Add description"}
            title={shownDescription || "Click to add a description"}
            onClick={openEditor}
          >
            {shownDescription || "Add description…"}
          </button>
        </div>
      )}
    </div>
  )
}
