import { type PointerEvent, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react"
import { createPortal } from "react-dom"
import type { CropAssetRequest } from "../api/client"
import { useConnection } from "../app/Connection"
import { say } from "../ui/notes"
import { useCanvasStore } from "./context"
import {
  anchoredMoveViewport,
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
  expandEditFrameScale,
  fitCropToAspect,
  fitEditFrameToAspect,
  framePixelAspect,
  framePixels,
  IDENTITY_CROP,
  isEditFrameCentered,
  isIdentityCrop,
  isOutpaintRect,
  isPureCropRect,
  minCropFraction,
  moveCropRect,
  moveEditFrame,
  moveSourceInEditFrame,
  outpaintMarginPixels,
  resizeCropRect,
  snapSourceMoveInEditFrame,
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
  /** Defaults aspect presets to symmetric outpaint expansion (true when framing `<edit:target>`). */
  defaultOutpaint?: boolean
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

type DragMode = "move" | "move-source" | CropHandle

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
  defaultOutpaint = false,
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
  const [framingMode, setFramingMode] = useState<"crop" | "outpaint">(() => {
    if (!canOutpaint) return "crop"
    if (initialRect && !isIdentityCrop(initialRect)) return isOutpaintRect(initialRect) ? "outpaint" : "crop"
    return defaultOutpaint ? "outpaint" : "crop"
  })
  const [saving, setSaving] = useState(false)
  const [dragMode, setDragMode] = useState<DragMode | null>(null)
  const [lockedViewport, setLockedViewport] = useState<DualBoxViewport | null>(null)
  const [snapGuides, setSnapGuides] = useState<{ centerX: boolean; centerY: boolean } | null>(null)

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

  const computeDragResult = useCallback(
    (
      active: ActiveDrag,
      clientX: number,
      clientY: number,
    ): { rect: CropRect; viewport: DualBoxViewport; guides: { centerX: boolean; centerY: boolean } | null } => {
      const denomX = active.width * active.stageViewport.scale
      const denomY = active.height * active.stageViewport.scale
      const dx = denomX > 0 ? (clientX - active.startX) / denomX : 0
      const dy = denomY > 0 ? (clientY - active.startY) / denomY : 0
      const mins = minCropFraction(srcW, srcH)
      if (active.mode === "move-source") {
        const raw = moveSourceInEditFrame(active.startRect, dx, dy, mins)
        const snapRadiusX = 6 / Math.max(1, denomX)
        const snapRadiusY = 6 / Math.max(1, denomY)
        const snapped = snapSourceMoveInEditFrame(raw, snapRadiusX, snapRadiusY)
        return {
          rect: snapped.rect,
          viewport: anchoredMoveViewport(active.stageViewport, active.startRect, snapped.rect),
          guides: { centerX: snapped.centerX, centerY: snapped.centerY },
        }
      }
      if (active.mode === "move") {
        const next = canOutpaint
          ? moveEditFrame(active.startRect, dx, dy, mins)
          : moveCropRect(active.startRect, dx, dy)
        const centered = isEditFrameCentered(next, 2e-3)
        return {
          rect: next,
          viewport: active.stageViewport,
          guides: isOutpaintRect(next) ? centered : null,
        }
      }
      const next = resizeCropRect(active.startRect, active.mode, dx, dy, {
        srcW,
        srcH,
        targetAspect: targetAspectRef.current,
        allowOutpaint: canOutpaint,
      })
      return { rect: next, viewport: active.stageViewport, guides: null }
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
      let finalRect = rectRef.current
      if (finalPoint) {
        const result = computeDragResult(active, finalPoint.clientX, finalPoint.clientY)
        finalRect = result.rect
        rectRef.current = result.rect
        setRect(result.rect)
      }
      if (canOutpaint) {
        if (isOutpaintRect(finalRect)) setFramingMode("outpaint")
        else if (isPureCropRect(finalRect)) setFramingMode("crop")
      }
      dragRef.current = null
      setLockedViewport(null)
      setSnapGuides(null)
      setDragMode(null)
      if (active.target.hasPointerCapture(active.pointerId)) {
        try {
          active.target.releasePointerCapture(active.pointerId)
        } catch {
          // Capture may already have been released by the browser.
        }
      }
    },
    [canOutpaint, computeDragResult],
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
    const startRect = rectRef.current
    dragRef.current = {
      pointerId: event.pointerId,
      target,
      mode,
      startX: event.clientX,
      startY: event.clientY,
      width: bounds.width,
      height: bounds.height,
      startRect,
      stageViewport: capturedViewport,
      latest: null,
      rafId: null,
    }
    setLockedViewport(capturedViewport)
    setSnapGuides(
      mode === "move-source" || (mode === "move" && isOutpaintRect(startRect))
        ? isEditFrameCentered(startRect, 2e-3)
        : null,
    )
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
        const result = computeDragResult(active, active.latest.clientX, active.latest.clientY)
        rectRef.current = result.rect
        setRect(result.rect)
        if (active.mode === "move-source") setLockedViewport(result.viewport)
        setSnapGuides(result.guides)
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
      setRect((prev) => {
        if (!canOutpaint) return fitCropToAspect(prev, ratio, srcW, srcH)
        return fitEditFrameToAspect(prev, ratio, srcW, srcH, framingMode)
      })
    }
  }

  const selectFramingMode = (nextMode: "crop" | "outpaint") => {
    if (saving || !canOutpaint) return
    setFramingMode(nextMode)
    setRect((prev) => {
      if (nextMode === "crop") {
        if (!isOutpaintRect(prev)) return prev
        const ratio = targetAspect ?? framePixelAspect(prev, srcW, srcH)
        const base = fitCropToAspect(IDENTITY_CROP, ratio, srcW, srcH)
        // If fitting to original aspect yields full 1:1, step slightly inside so Crop mode shows a clear inset box.
        if (isIdentityCrop(base)) return { x: 0.125, y: 0.125, w: 0.75, h: 0.75 }
        return base
      }
      if (isOutpaintRect(prev)) return prev
      const fitted = targetAspect ? fitEditFrameToAspect(prev, targetAspect, srcW, srcH, "outpaint") : prev
      if (isOutpaintRect(fitted)) return fitted
      return expandEditFrameScale(prev, 1.5, targetAspect, srcW, srcH)
    })
  }

  const marginInfo = outpaintMarginPixels(rect, srcW, srcH)
  const resolvedExpandBase = (() => {
    const aspect =
      targetAspect !== null && targetAspect > 0 && Number.isFinite(targetAspect)
        ? targetAspect
        : isOutpaintRect(rect)
          ? framePixelAspect(rect, srcW, srcH)
          : null
    return aspect !== null ? fitEditFrameToAspect(IDENTITY_CROP, aspect, srcW, srcH, "outpaint") : IDENTITY_CROP
  })()
  const activeScaleFactor = resolvedExpandBase.w > 0 ? rect.w / resolvedExpandBase.w : 1

  const applyExpandScale = (factor: number) => {
    if (saving || !canOutpaint) return
    setFramingMode("outpaint")
    if (outpainting && marginInfo.centered && Math.abs(activeScaleFactor - factor) < 0.02) {
      setRect(
        targetAspect !== null
          ? fitEditFrameToAspect(IDENTITY_CROP, targetAspect, srcW, srcH, "outpaint")
          : { ...IDENTITY_CROP },
      )
      return
    }
    setRect((prev) => expandEditFrameScale(prev, factor, targetAspect, srcW, srcH))
  }

  const centerSource = () => {
    if (saving || !canOutpaint) return
    const mins = minCropFraction(srcW, srcH)
    setRect((prev) => clampEditFrame({ ...prev, x: 0.5 - prev.w / 2, y: 0.5 - prev.h / 2 }, mins))
  }

  const resetCrop = () => {
    if (saving) return
    setPreset("free")
    setFramingMode(defaultOutpaint ? "outpaint" : "crop")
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

  const showCenterGuideV = Boolean(outpainting && (dragMode === "move-source" || dragMode === "move") && snapGuides?.centerX)
  const showCenterGuideH = Boolean(outpainting && (dragMode === "move-source" || dragMode === "move") && snapGuides?.centerY)
  const offsetText = marginInfo.centered
    ? "Centered"
    : `X ${marginInfo.offsetX >= 0 ? `+${marginInfo.offsetX}` : marginInfo.offsetX}, Y ${marginInfo.offsetY >= 0 ? `+${marginInfo.offsetY}` : marginInfo.offsetY}`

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

      {/* Draggable Box 1 hit layer during outpaint so dragging the original image moves it smoothly inside Box 2. */}
      {canOutpaint && outpainting && (
        <div
          className="crop-source-mover"
          data-crop-source-mover="true"
          role="button"
          tabIndex={-1}
          aria-label="Drag original image inside output canvas"
          title="Drag original image to reposition inside output canvas"
          style={{
            left: pct(box1Stage.x),
            top: pct(box1Stage.y),
            width: pct(box1Stage.w),
            height: pct(box1Stage.h),
          }}
          onPointerDown={(event) => startDrag(event, "move-source")}
          onPointerMove={moveDrag}
          onPointerUp={finishDrag}
          onPointerCancel={abortDrag}
          onLostPointerCapture={abortDrag}
        >
          <span className="crop-source-tag" aria-hidden="true">Original · Drag to place</span>
        </div>
      )}

      {/* Box 2: draggable/resizable output frame with rule-of-thirds guides, center-snap guides, and 8 tactile handles. */}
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
          {showCenterGuideV && <span className="crop-center-guide crop-center-guide-v" data-center-guide="x" />}
          {showCenterGuideH && <span className="crop-center-guide crop-center-guide-h" data-center-guide="y" />}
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
              canOutpaint && item.id !== "free"
                ? framingMode === "outpaint"
                  ? `Expand symmetrically to ${item.label}`
                  : `Crop to ${item.label}`
                : undefined
            }
            disabled={saving}
            onClick={() => selectPreset(item.id)}
          >
            {item.label}
          </button>
        ))}
      </div>

      {canOutpaint && (
        <>
          <span className="crop-sep" aria-hidden="true" />
          <div className="crop-mode-group" role="group" aria-label="Framing mode">
            <button
              type="button"
              className={`crop-preset ${framingMode === "crop" ? "on" : ""}`}
              data-crop-mode-toggle="crop"
              aria-pressed={framingMode === "crop"}
              title="Crop inside original image"
              disabled={saving}
              onClick={() => selectFramingMode("crop")}
            >
              Crop
            </button>
            <button
              type="button"
              className={`crop-preset ${framingMode === "outpaint" ? "on" : ""}`}
              data-crop-mode-toggle="outpaint"
              aria-pressed={framingMode === "outpaint"}
              title="Expand canvas symmetrically around original image"
              disabled={saving}
              onClick={() => selectFramingMode("outpaint")}
            >
              Expand
            </button>
          </div>
          <div className="crop-expand-scales" role="group" aria-label="Quick expand scale">
            {[1.5, 2].map((factor) => {
              const active = outpainting && marginInfo.centered && Math.abs(activeScaleFactor - factor) < 0.02
              return (
                <button
                  key={factor}
                  type="button"
                  className={`crop-preset crop-scale-btn ${active ? "on" : ""}`}
                  data-crop-expand={String(factor)}
                  aria-pressed={active}
                  title={`Expand canvas ${factor}× symmetrically around original image`}
                  disabled={saving}
                  onClick={() => applyExpandScale(factor)}
                >
                  {factor}×
                </button>
              )
            })}
            {outpainting && !marginInfo.centered && (
              <button
                type="button"
                className="crop-preset crop-center-btn"
                data-crop-center="true"
                title="Center original image inside output canvas"
                disabled={saving}
                onClick={centerSource}
              >
                Center
              </button>
            )}
          </div>
        </>
      )}

      <span className="crop-sep" aria-hidden="true" />

      <span className="crop-pixels" data-crop-pixels={`${pxW}x${pxH}`} aria-live="polite">
        {pxW} × {pxH} px
      </span>
      {outpainting && (
        <>
          <span className="crop-offset" data-crop-offset={`${marginInfo.offsetX},${marginInfo.offsetY}`}>
            {offsetText}
          </span>
          <span className="crop-mode-badge" data-crop-mode="outpaint">
            Outpaint
          </span>
        </>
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
