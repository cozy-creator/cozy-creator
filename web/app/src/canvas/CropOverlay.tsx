import { type PointerEvent, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react"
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
  clampEditFrame,
  computeCropScrims,
  computeDualBoxViewport,
  computeOutpaintStrips,
  type DualBoxViewport,
  fitCropToAspect,
  fitEditFrameToAspect,
  framePixels,
  IDENTITY_CROP,
  isIdentityCrop,
  isOutpaintRect,
  minCropFraction,
  moveCropRect,
  moveEditFrame,
  resizeCropRect,
  toStageRect,
} from "./cropMath"
import { useFocusLayer } from "./FocusFrame"
import "./CropOverlay.css"

export interface CropOverlayProps {
  name: string
  version?: number
  srcW: number
  srcH: number
  /** Enables expanding Box 2 outside Box 1 for generative outpaint / uncrop framing. */
  canOutpaint?: boolean
  /** Allows instant local lossless `POST /crop` when Box 2 stays inside Box 1 (defaults to `true`). */
  canInstantCrop?: boolean
  /** Optional saved `edit_frame` to restore when re-opening Dual-Box framing. */
  initialRect?: CropRect | null
  /** Saves an outpaint (or non-destructive edit) `edit_frame` onto the card for GPU rendering. */
  onApplyFrame?: (frame: CropRect) => void
  /** Clears a previously saved `edit_frame` from the card. */
  onClearFrame?: () => void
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
  stageViewport: DualBoxViewport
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

/** Breathing room around the Dual-Box union when outpaint expansion is enabled so outer handles are easy to drag. */
const OUTPAINT_STAGE_PAD = 0.08

/**
 * Interactive Dual-Box Edit Frame overlay & floating toolbar for Focus mode (`#4465`).
 *
 * Box 1 is the unstretched original image; Box 2 is the draggable/resizable output frame that can
 * stay inside Box 1 (instant lossless crop via `POST /crop`) or expand outside Box 1 (outpaint /
 * combined crop+outpaint saved into the card's `edit_frame` + aspect ratio for GPU rendering).
 */
export function CropOverlay({
  name,
  version,
  srcW,
  srcH,
  canOutpaint = false,
  canInstantCrop = true,
  initialRect = null,
  onApplyFrame,
  onClearFrame,
  onClose,
}: CropOverlayProps) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const layer = useFocusLayer()

  const hasSavedFrame = Boolean(initialRect && !isIdentityCrop(initialRect))
  const [rect, setRect] = useState<CropRect>(() =>
    initialRect ? clampEditFrame(initialRect, minCropFraction(srcW, srcH)) : { ...IDENTITY_CROP },
  )
  const [preset, setPreset] = useState<CropAspectPreset>("free")
  const [saving, setSaving] = useState(false)
  const [dragMode, setDragMode] = useState<DragMode | null>(null)
  const [lockedViewport, setLockedViewport] = useState<DualBoxViewport | null>(null)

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

  const stagePad = canOutpaint ? OUTPAINT_STAGE_PAD : 0
  const settledViewport = computeDualBoxViewport(rect, stagePad)
  const activeViewport = lockedViewport ?? settledViewport
  const activeViewportRef = useRef(activeViewport)
  activeViewportRef.current = activeViewport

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

  // Keep FocusFrame's Box 1 image transform synchronized uniformly with the Dual-Box stage viewport.
  useLayoutEffect(() => {
    if (!layer) return
    const needsStage = canOutpaint || activeViewport.scale < 0.9999 || Math.abs(activeViewport.tx) > 1e-4 || Math.abs(activeViewport.ty) > 1e-4
    layer.setCropStage(
      needsStage
        ? {
            scale: activeViewport.scale,
            tx: activeViewport.tx,
            ty: activeViewport.ty,
            dragging: dragMode !== null,
          }
        : null,
    )
  }, [layer, canOutpaint, activeViewport.scale, activeViewport.tx, activeViewport.ty, dragMode])

  useLayoutEffect(() => {
    return () => {
      layer?.setCropStage(null)
    }
  }, [layer])

  // Move keyboard focus into the crop overlay on entry so Enter/Escape work immediately.
  useEffect(() => {
    if (!layer?.overlay) return
    overlayRef.current?.focus({ preventScroll: true })
  }, [layer?.overlay])

  const unchanged = isIdentityCrop(rect)
  const outpainting = canOutpaint && isOutpaintRect(rect)
  const { pxW, pxH } = framePixels(rect, srcW, srcH)
  const canSubmit = !saving && (!unchanged || hasSavedFrame) && (outpainting || !canInstantCrop || Boolean(store.projectId) || hasSavedFrame)

  const cancelCrop = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    onClose()
  }, [onClose])

  const applyCrop = useCallback(async () => {
    if (savingRef.current) return
    const currentRect = rectRef.current
    if (isIdentityCrop(currentRect)) {
      if (hasSavedFrame && onClearFrame) {
        onClearFrame()
        onClose()
      }
      return
    }

    const mins = minCropFraction(srcW, srcH)
    if (canOutpaint && isOutpaintRect(currentRect)) {
      if (!onApplyFrame) return
      const clamped = clampEditFrame(currentRect, mins)
      onApplyFrame(clamped)
      onClose()
      return
    }

    if (!canInstantCrop) {
      if (!onApplyFrame) return
      const clamped = clampCropRect(currentRect, mins)
      onApplyFrame(clamped)
      onClose()
      return
    }

    const projectId = store.projectId
    if (!projectId) return

    const clamped = clampCropRect(currentRect, mins)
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
      if (hasSavedFrame) onClearFrame?.()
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
  }, [canInstantCrop, canOutpaint, client, hasSavedFrame, name, onApplyFrame, onClearFrame, onClose, srcH, srcW, store, version])

  // Escape exits crop mode without leaving Focus; Enter applies the crop or outpaint frame.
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
        if (!savingRef.current && (!isIdentityCrop(rectRef.current) || hasSavedFrame)) {
          void applyCrop()
        }
      }
    }
    window.addEventListener("keydown", onKeyDown, true)
    return () => window.removeEventListener("keydown", onKeyDown, true)
  }, [applyCrop, cancelCrop, hasSavedFrame])

  const computeDragRect = useCallback(
    (active: ActiveDrag, clientX: number, clientY: number): CropRect => {
      const denomX = active.width * active.stageViewport.scale
      const denomY = active.height * active.stageViewport.scale
      const dx = denomX > 0 ? (clientX - active.startX) / denomX : 0
      const dy = denomY > 0 ? (clientY - active.startY) / denomY : 0
      if (active.mode === "move") {
        return canOutpaint
          ? moveEditFrame(active.startRect, dx, dy, minCropFraction(srcW, srcH))
          : moveCropRect(active.startRect, dx, dy)
      }
      return resizeCropRect(active.startRect, active.mode, dx, dy, {
        srcW,
        srcH,
        targetAspect: targetAspectRef.current,
        allowOutpaint: canOutpaint,
      })
    },
    [canOutpaint, srcW, srcH],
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
      setLockedViewport(null)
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
    const capturedViewport = activeViewportRef.current
    dragRef.current = {
      pointerId: event.pointerId,
      target,
      mode,
      startX: event.clientX,
      startY: event.clientY,
      width: bounds.width,
      height: bounds.height,
      startRect: rectRef.current,
      stageViewport: capturedViewport,
      latest: null,
      rafId: null,
    }
    setLockedViewport(capturedViewport)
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
    const samePreset = preset === nextPreset
    setPreset(nextPreset)
    const ratio = aspectRatioForPreset(nextPreset, srcW, srcH)
    if (ratio !== null) {
      setRect((prev) => {
        if (!canOutpaint) return fitCropToAspect(prev, ratio, srcW, srcH)
        const mode: "crop" | "outpaint" = samePreset
          ? isOutpaintRect(prev)
            ? "crop"
            : "outpaint"
          : isOutpaintRect(prev)
            ? "outpaint"
            : "crop"
        return fitEditFrameToAspect(prev, ratio, srcW, srcH, mode)
      })
    }
  }

  const resetCrop = () => {
    if (saving) return
    setPreset("free")
    setRect({ ...IDENTITY_CROP })
  }

  if (!layer?.overlay) return null

  const box1Stage = toStageRect(IDENTITY_CROP, activeViewport)
  const box2Stage = toStageRect(rect, activeViewport)
  const scrims = computeCropScrims(rect).map((scrim) => toStageRect(scrim, activeViewport))
  const outpaintStrips = canOutpaint
    ? computeOutpaintStrips(rect).map((strip) => toStageRect(strip, activeViewport))
    : []

  const pct = (value: number) => `${value * 100}%`

  const applyLabel = saving
    ? "Cropping…"
    : outpainting
      ? "Apply Outpaint Frame"
      : unchanged && hasSavedFrame
        ? "Clear Frame"
        : !canInstantCrop
          ? "Apply Crop Frame"
          : "Apply Crop"

  const applyTitle = !canSubmit
    ? "Adjust the frame first"
    : outpainting
      ? "Save outpaint frame & aspect ratio for Render (Enter)"
      : unchanged && hasSavedFrame
        ? "Clear saved frame (Enter)"
        : "Apply crop (Enter)"

  const frameOverlay = (
    <div
      ref={overlayRef}
      className="crop-overlay canvas-control"
      tabIndex={-1}
      role="region"
      aria-label={canOutpaint ? "Image crop and outpaint frame selection" : "Image crop selection"}
      data-dragging={dragMode || undefined}
      data-saving={saving || undefined}
      data-outpainting={outpainting || undefined}
      onPointerDown={(event) => event.stopPropagation()}
      onClick={(event) => event.stopPropagation()}
      onDoubleClick={(event) => event.stopPropagation()}
    >
      {/* Dimmed scrim strictly over cropped-out parts of Box 1 (`Box 1 \ Box 2`). */}
      {scrims.map((scrim, index) => (
        <div
          key={`scrim-${index}`}
          className="crop-scrim"
          style={{
            left: pct(scrim.x),
            top: pct(scrim.y),
            width: pct(scrim.w),
            height: pct(scrim.h),
          }}
          aria-hidden="true"
        />
      ))}

      {/* Subtle hatched/tinted canvas-extension guide over outpaint margins (`Box 2 \ Box 1`). */}
      {outpaintStrips.map((strip, index) => (
        <div
          key={`outpaint-${index}`}
          className="crop-outpaint-region"
          data-outpaint-region="true"
          style={{
            left: pct(strip.x),
            top: pct(strip.y),
            width: pct(strip.w),
            height: pct(strip.h),
          }}
          aria-hidden="true"
        />
      ))}

      {/* Box 1: subtle reference outline around the unstretched original image boundaries. */}
      {(canOutpaint || outpainting) && (
        <div
          className="crop-source-outline"
          style={{
            left: pct(box1Stage.x),
            top: pct(box1Stage.y),
            width: pct(box1Stage.w),
            height: pct(box1Stage.h),
          }}
          aria-hidden="true"
        />
      )}

      {/* Box 2: draggable/resizable output frame with rule-of-thirds guides and 8 tactile handles. */}
      <div
        className="crop-box"
        data-outpaint={outpainting || undefined}
        style={{
          left: pct(box2Stage.x),
          top: pct(box2Stage.y),
          width: pct(box2Stage.w),
          height: pct(box2Stage.h),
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
      aria-label={canOutpaint ? "Crop and outpaint controls" : "Crop controls"}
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
            title={
              canOutpaint && item.id !== "free" && preset === item.id
                ? outpainting
                  ? "Click again to fit inside original image"
                  : "Click again to expand outside original image (outpaint)"
                : undefined
            }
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
      {outpainting && (
        <span className="crop-mode-badge" data-crop-mode="outpaint">
          Outpaint
        </span>
      )}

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
          title="Cancel (Esc)"
          onClick={cancelCrop}
        >
          Cancel
        </button>
        <button
          type="button"
          className="crop-btn crop-apply"
          disabled={!canSubmit}
          title={applyTitle}
          onClick={() => void applyCrop()}
        >
          {saving && <span className="crop-spinner" aria-hidden="true" />}
          {applyLabel}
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
