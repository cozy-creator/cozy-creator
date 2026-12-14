import { type PointerEvent, useCallback, useEffect, useRef, useState } from "react"
import { createPortal } from "react-dom"
import type { CropAssetRequest } from "../api/client"
import { useConnection } from "../app/Connection"
import { say } from "../ui/notes"
import { useCanvasStore } from "./context"
import {
  aspectRatioForPreset,
  CROP_ASPECT_PRESETS,
  type CropAspectPreset,
  type CropHandle,
  type CropRect,
  clampCropRect,
  cropPixels,
  fitCropToAspect,
  IDENTITY_CROP,
  isIdentityCrop,
  minCropFraction,
  moveCropRect,
  resizeCropRect,
} from "./cropMath"
import { useFocusLayer } from "./FocusFrame"
import "./CropOverlay.css"

export interface CropOverlayProps {
  name: string
  version?: number
  srcW: number
  srcH: number
  onClose: () => void
}

type DragMode = "move" | CropHandle

interface ActiveDrag {
  pointerId: number
  target: HTMLElement
  mode: DragMode
  startX: number
  startY: number
  width: number
  height: number
  startRect: CropRect
  latest: { clientX: number; clientY: number } | null
  rafId: number | null
}

const HANDLES: readonly { id: CropHandle; label: string }[] = [
  { id: "nw", label: "Resize top-left corner" },
  { id: "n", label: "Resize top edge" },
  { id: "ne", label: "Resize top-right corner" },
  { id: "e", label: "Resize right edge" },
  { id: "se", label: "Resize bottom-right corner" },
  { id: "s", label: "Resize bottom edge" },
  { id: "sw", label: "Resize bottom-left corner" },
  { id: "w", label: "Resize left edge" },
]

/**
 * Interactive Dual-Box Frame Overlay & floating crop toolbar for Focus mode (`#4465` Phase 2).
 *
 * Box 1 is the fitted source image in `FocusFrame`; Box 2 is the crisp draggable/resizable
 * crop selection rendered directly over it via `FocusLayer.overlay`, paired with a compact
 * floating toolbar rendered below the frame via `FocusLayer.cropBar`.
 */
export function CropOverlay({ name, version, srcW, srcH, onClose }: CropOverlayProps) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const layer = useFocusLayer()

  const [rect, setRect] = useState<CropRect>(() => ({ ...IDENTITY_CROP }))
  const [preset, setPreset] = useState<CropAspectPreset>("free")
  const [saving, setSaving] = useState(false)
  const [dragMode, setDragMode] = useState<DragMode | null>(null)

  const overlayRef = useRef<HTMLDivElement>(null)
  const dragRef = useRef<ActiveDrag | null>(null)
  const rectRef = useRef(rect)
  rectRef.current = rect
  const savingRef = useRef(saving)
  savingRef.current = saving
  const targetAspect = aspectRatioForPreset(preset, srcW, srcH)
  const targetAspectRef = useRef(targetAspect)
  targetAspectRef.current = targetAspect
  const abortRef = useRef<AbortController | null>(null)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      const active = dragRef.current
      if (active?.rafId !== null && active?.rafId !== undefined) {
        cancelAnimationFrame(active.rafId)
      }
      dragRef.current = null
      abortRef.current?.abort()
      abortRef.current = null
    }
  }, [])

  // Move keyboard focus into the crop overlay on entry so Enter/Escape work immediately.
  useEffect(() => {
    if (!layer?.overlay) return
    overlayRef.current?.focus({ preventScroll: true })
  }, [layer?.overlay])

  const unchanged = isIdentityCrop(rect)
  const { pxW, pxH } = cropPixels(rect, srcW, srcH)

  const cancelCrop = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    onClose()
  }, [onClose])

  const applyCrop = useCallback(async () => {
    if (savingRef.current) return
    const currentRect = rectRef.current
    if (isIdentityCrop(currentRect)) return
    const projectId = store.projectId
    if (!projectId) return

    const clamped = clampCropRect(currentRect, minCropFraction(srcW, srcH))
    const body: CropAssetRequest = {
      ...(version !== undefined ? { version } : {}),
      x: clamped.x,
      y: clamped.y,
      w: clamped.w,
      h: clamped.h,
    }

    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    savingRef.current = true
    setSaving(true)

    try {
      const resolvedBefore = store.resolveName(name)
      const servedName = store.servedName(resolvedBefore)
      const res = await client.cropAsset(projectId, servedName, body, controller.signal)
      if (!mountedRef.current || controller.signal.aborted) return
      const resolvedAfter = store.resolveName(name)
      store.pickTake(resolvedAfter, res.version)
      store.readAgain([store.servedName(resolvedAfter)])
      onClose()
    } catch (caught) {
      if (!mountedRef.current || controller.signal.aborted) return
      if (caught instanceof DOMException && caught.name === "AbortError") return
      say("Couldn't crop this image", caught)
    } finally {
      if (abortRef.current === controller) abortRef.current = null
      savingRef.current = false
      if (mountedRef.current) setSaving(false)
    }
  }, [client, name, onClose, srcH, srcW, store, version])

  // Escape exits crop mode without leaving Focus; Enter applies the crop.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.isComposing || event.metaKey || event.ctrlKey || event.altKey) return
      const target = event.target instanceof Element ? event.target : null
      if (target?.closest("input, textarea, select, [contenteditable]:not([contenteditable='false'])")) return
      if (event.key === "Escape") {
        event.preventDefault()
        event.stopPropagation()
        cancelCrop()
        return
      }
      if (event.key === "Enter") {
        // Allow keyboard-focused buttons inside the toolbar (e.g. aspect presets, Reset, Cancel) to activate normally.
        if (target?.closest(".crop-toolbar button:not(.crop-apply)")) return
        event.preventDefault()
        event.stopPropagation()
        if (!savingRef.current && !isIdentityCrop(rectRef.current)) {
          void applyCrop()
        }
      }
    }
    window.addEventListener("keydown", onKeyDown, true)
    return () => window.removeEventListener("keydown", onKeyDown, true)
  }, [applyCrop, cancelCrop])

  const computeDragRect = useCallback(
    (active: ActiveDrag, clientX: number, clientY: number): CropRect => {
      const dx = (clientX - active.startX) / active.width
      const dy = (clientY - active.startY) / active.height
      if (active.mode === "move") {
        return moveCropRect(active.startRect, dx, dy)
      }
      return resizeCropRect(active.startRect, active.mode, dx, dy, {
        srcW,
        srcH,
        targetAspect: targetAspectRef.current,
      })
    },
    [srcW, srcH],
  )

  const endDrag = useCallback(
    (pointerId: number, finalPoint?: { clientX: number; clientY: number }) => {
      const active = dragRef.current
      if (!active || active.pointerId !== pointerId) return
      if (active.rafId !== null) {
        cancelAnimationFrame(active.rafId)
        active.rafId = null
      }
      if (finalPoint) {
        const next = computeDragRect(active, finalPoint.clientX, finalPoint.clientY)
        rectRef.current = next
        setRect(next)
      }
      dragRef.current = null
      setDragMode(null)
      if (active.target.hasPointerCapture(active.pointerId)) {
        try {
          active.target.releasePointerCapture(active.pointerId)
        } catch {
          // Capture may already have been released by the browser.
        }
      }
    },
    [computeDragRect],
  )

  const startDrag = (event: PointerEvent<HTMLElement>, mode: DragMode) => {
    if (event.button !== 0 || savingRef.current) return
    event.preventDefault()
    event.stopPropagation()
    const host = overlayRef.current
    if (!host) return
    const bounds = host.getBoundingClientRect()
    if (bounds.width <= 0 || bounds.height <= 0) return

    if (dragRef.current) {
      endDrag(dragRef.current.pointerId)
    }

    const target = event.currentTarget
    try {
      target.setPointerCapture(event.pointerId)
    } catch {
      return
    }
    host.focus({ preventScroll: true })
    dragRef.current = {
      pointerId: event.pointerId,
      target,
      mode,
      startX: event.clientX,
      startY: event.clientY,
      width: bounds.width,
      height: bounds.height,
      startRect: rectRef.current,
      latest: null,
      rafId: null,
    }
    setDragMode(mode)
  }

  const moveDrag = (event: PointerEvent<HTMLElement>) => {
    const active = dragRef.current
    if (!active || active.pointerId !== event.pointerId) return
    event.stopPropagation()
    active.latest = { clientX: event.clientX, clientY: event.clientY }
    if (active.rafId === null) {
      active.rafId = requestAnimationFrame(() => {
        active.rafId = null
        if (dragRef.current !== active || !active.latest) return
        const next = computeDragRect(active, active.latest.clientX, active.latest.clientY)
        rectRef.current = next
        setRect(next)
      })
    }
  }

  const finishDrag = (event: PointerEvent<HTMLElement>) => {
    if (dragRef.current?.pointerId !== event.pointerId) return
    event.stopPropagation()
    endDrag(event.pointerId, { clientX: event.clientX, clientY: event.clientY })
  }

  const abortDrag = (event: PointerEvent<HTMLElement>) => {
    if (dragRef.current?.pointerId !== event.pointerId) return
    endDrag(event.pointerId)
  }

  const selectPreset = (nextPreset: CropAspectPreset) => {
    if (saving) return
    setPreset(nextPreset)
    const ratio = aspectRatioForPreset(nextPreset, srcW, srcH)
    if (ratio !== null) {
      setRect((prev) => fitCropToAspect(prev, ratio, srcW, srcH))
    }
  }

  const resetCrop = () => {
    if (saving) return
    setPreset("free")
    setRect({ ...IDENTITY_CROP })
  }

  if (!layer?.overlay) return null

  const leftPct = rect.x * 100
  const topPct = rect.y * 100
  const widthPct = rect.w * 100
  const heightPct = rect.h * 100
  const rightPct = Math.max(0, (1 - rect.x - rect.w) * 100)
  const bottomPct = Math.max(0, (1 - rect.y - rect.h) * 100)

  const frameOverlay = (
    <div
      ref={overlayRef}
      className="crop-overlay canvas-control"
      tabIndex={-1}
      role="region"
      aria-label="Image crop selection"
      data-dragging={dragMode || undefined}
      data-saving={saving || undefined}
      onPointerDown={(event) => event.stopPropagation()}
      onClick={(event) => event.stopPropagation()}
      onDoubleClick={(event) => event.stopPropagation()}
    >
      {/* 4 non-overlapping scrim regions around Box 2 so the selected crop area stays crystal clear. */}
      <div className="crop-scrim crop-scrim-top" style={{ height: `${topPct}%` }} aria-hidden="true" />
      <div className="crop-scrim crop-scrim-bottom" style={{ height: `${bottomPct}%` }} aria-hidden="true" />
      <div
        className="crop-scrim crop-scrim-left"
        style={{ top: `${topPct}%`, height: `${heightPct}%`, width: `${leftPct}%` }}
        aria-hidden="true"
      />
      <div
        className="crop-scrim crop-scrim-right"
        style={{ top: `${topPct}%`, height: `${heightPct}%`, width: `${rightPct}%` }}
        aria-hidden="true"
      />

      {/* Box 2: draggable crop selection with rule-of-thirds guides and 8 tactile handles. */}
      <div
        className="crop-box"
        style={{
          left: `${leftPct}%`,
          top: `${topPct}%`,
          width: `${widthPct}%`,
          height: `${heightPct}%`,
        }}
        onPointerDown={(event) => startDrag(event, "move")}
        onPointerMove={moveDrag}
        onPointerUp={finishDrag}
        onPointerCancel={abortDrag}
        onLostPointerCapture={abortDrag}
      >
        <div className="crop-grid" aria-hidden="true">
          <span className="crop-grid-v crop-grid-v1" />
          <span className="crop-grid-v crop-grid-v2" />
          <span className="crop-grid-h crop-grid-h1" />
          <span className="crop-grid-h crop-grid-h2" />
        </div>
        {HANDLES.map((handle) => (
          <div
            key={handle.id}
            className={`crop-handle crop-handle-${handle.id}`}
            data-crop-handle={handle.id}
            role="slider"
            aria-label={handle.label}
            aria-valuenow={handle.id === "n" || handle.id === "s" ? pxH : pxW}
            tabIndex={-1}
            onPointerDown={(event) => startDrag(event, handle.id)}
            onPointerMove={moveDrag}
            onPointerUp={finishDrag}
            onPointerCancel={abortDrag}
            onLostPointerCapture={abortDrag}
          />
        ))}
      </div>
    </div>
  )

  const toolbar = (
    <div
      className="crop-toolbar canvas-control"
      role="toolbar"
      aria-label="Crop controls"
      onPointerDown={(event) => event.stopPropagation()}
      onClick={(event) => event.stopPropagation()}
    >
      <div className="crop-presets" role="group" aria-label="Aspect ratio">
        {CROP_ASPECT_PRESETS.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`crop-preset ${preset === item.id ? "on" : ""}`}
            aria-pressed={preset === item.id}
            disabled={saving}
            onClick={() => selectPreset(item.id)}
          >
            {item.label}
          </button>
        ))}
      </div>

      <span className="crop-sep" aria-hidden="true" />

      <span className="crop-pixels" data-crop-pixels={`${pxW}x${pxH}`} aria-live="polite">
        {pxW} × {pxH} px
      </span>

      <span className="crop-sep" aria-hidden="true" />

      <div className="crop-actions">
        {!unchanged && (
          <button
            type="button"
            className="crop-btn crop-reset"
            disabled={saving}
            onClick={resetCrop}
          >
            Reset
          </button>
        )}
        <button
          type="button"
          className="crop-btn crop-cancel"
          title="Cancel crop (Esc)"
          onClick={cancelCrop}
        >
          Cancel
        </button>
        <button
          type="button"
          className="crop-btn crop-apply"
          disabled={unchanged || saving || !store.projectId}
          title={unchanged ? "Adjust the crop frame first" : "Apply crop (Enter)"}
          onClick={() => void applyCrop()}
        >
          {saving && <span className="crop-spinner" aria-hidden="true" />}
          {saving ? "Cropping…" : "Apply Crop"}
        </button>
      </div>
    </div>
  )

  return (
    <>
      {createPortal(frameOverlay, layer.overlay)}
      {layer.cropBar ? createPortal(toolbar, layer.cropBar) : null}
    </>
  )
}
