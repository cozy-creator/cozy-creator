import { type PointerEvent, useEffect, useRef, useState } from "react"
import type { ToolField } from "../../api/calcifer"
import { Icon } from "../../ui/Icon"
import { useSignal } from "../../ui/signal"
import { autoWords, isFramed, shapeFallback, shortAutoWords } from "../cardViewModel"
import { useCanvasStore } from "../context"
import { fieldsOf, shapeNear } from "../controls"
import { type FocusResizeStage, useFocusResize } from "../FocusFrame"
import { computeCenterFitResize, ratioBoundsOf } from "../focusResizeMath"
import { ratioWords } from "../ratios"
import { isRatio, reshapes } from "../shown"
import type { NodeRecord } from "../state"

/** The corner changes output shape smoothly around Focus's center within its tool's bounds, committing once on release.
 *  A Timeline says its `shape`, always, since its film is made again in whatever shape it's given; `onShape`: what's done with a new one. */
export function CornerResize({ name, view, width, shape, onShape }: { name: string; view: NodeRecord; width: number; shape?: string; onShape?: (shape: string) => void }) {
  const store = useCanvasStore()
  const focusResize = useFocusResize()
  const focusResizeRef = useRef(focusResize)
  focusResizeRef.current = focusResize
  const tools = useSignal(store.tools)
  const control = view.asset && (shape || reshapes(view)) ? fieldsOf(view.asset, tools).find((held) => held.type === "shape") : undefined
  const ratios = (control?.ratios ?? []).filter(isRatio)
  const resizable = Boolean(control && ratios.length !== 1)
  const dynamic = Boolean(control?.auto) && ratios.length !== 1
  const defaultShape = ratios.length === 1 ? ratios[0] : control ? shapeFallback(control) : "1:1"
  const held = control ? store.valueOf(name, control.field) : undefined
  const override = isRatio(held) ? held : null
  const hasOverride = held !== undefined && held !== null && held !== ""
  const badge = Boolean(control && (shape || (view.ui.hereWords && (view.asset?.kind === "image" || view.asset?.kind === "video") && !isFramed(view.asset))))

  type ActiveDrag = {
    pointerId: number
    target: HTMLDivElement
    stage: FocusResizeStage | null
    bounds: { minRatio: number; maxRatio: number }
    start: { x: number; y: number }
    grabOffset: { x: number; y: number }
    control: ToolField
    latest: { clientX: number; clientY: number } | null
    moved: boolean
    lastShape: string | null
    rafId: number | null
    onKeyDown: (event: KeyboardEvent) => void
  }

  const drag = useRef<ActiveDrag | null>(null)
  const [nearest, setNearest] = useState<string | null>(null)
  const said = nearest ?? shape ?? override
  const label = said && said === shape ? said : said ? ratioWords(said) : dynamic ? shortAutoWords(view) : ratioWords(defaultShape)

  const beginDrag = (active: ActiveDrag): boolean => {
    if (active.stage) return true
    const stage = focusResizeRef.current?.start()
    if (!stage) return false
    const clampGrip = (value: number) => Math.max(-24, Math.min(24, value))
    active.stage = stage
    active.grabOffset = stage.wasZoomed
      ? { x: 0, y: 0 }
      : {
          x: clampGrip(stage.frameRect.right - active.start.x),
          y: clampGrip(stage.frameRect.bottom - active.start.y),
        }
    return true
  }

  const applyPoint = (active: ActiveDrag, point: { clientX: number; clientY: number }): string | null => {
    if (!active.stage) return null
    const next = computeCenterFitResize(active.stage, point, active.grabOffset, active.bounds)
    focusResizeRef.current?.move(next.width, next.height)
    const shape = shapeNear(active.control, next.ratio)
    if (shape !== active.lastShape) {
      active.lastShape = shape
      setNearest(shape)
    }
    return shape
  }

  const teardownDrag = (active: ActiveDrag) => {
    if (active.rafId !== null) {
      cancelAnimationFrame(active.rafId)
      active.rafId = null
    }
    window.removeEventListener("keydown", active.onKeyDown, true)
    drag.current = null
    if (active.target.hasPointerCapture(active.pointerId)) {
      try {
        active.target.releasePointerCapture(active.pointerId)
      } catch {
        // Capture may already have been released by the browser.
      }
    }
  }

  const cancelDrag = () => {
    const active = drag.current
    if (!active) return
    const wasStarted = active.stage !== null
    teardownDrag(active)
    setNearest(null)
    if (wasStarted) focusResizeRef.current?.end(false)
  }

  useEffect(() => {
    if (!resizable) cancelDrag()
  }, [resizable])

  useEffect(
    () => () => {
      const active = drag.current
      if (!active) return
      const wasStarted = active.stage !== null
      if (active.rafId !== null) cancelAnimationFrame(active.rafId)
      window.removeEventListener("keydown", active.onKeyDown, true)
      drag.current = null
      if (wasStarted) focusResizeRef.current?.end(false)
    },
    [],
  )

  const moved = (event: PointerEvent<HTMLDivElement>) => {
    const active = drag.current
    if (!active || active.pointerId !== event.pointerId) return
    if (!active.moved) {
      if (Math.hypot(event.clientX - active.start.x, event.clientY - active.start.y) < 2) return
      if (!beginDrag(active)) {
        teardownDrag(active)
        setNearest(null)
        return
      }
      active.moved = true
    }
    active.latest = { clientX: event.clientX, clientY: event.clientY }
    if (active.rafId === null) {
      active.rafId = requestAnimationFrame(() => {
        active.rafId = null
        if (drag.current !== active || !active.latest) return
        applyPoint(active, active.latest)
      })
    }
  }

  const commit = (event: PointerEvent<HTMLDivElement>) => {
    const active = drag.current
    if (!active || active.pointerId !== event.pointerId) return
    const dragged = active.moved || Math.hypot(event.clientX - active.start.x, event.clientY - active.start.y) >= 2
    const finalShape =
      dragged && beginDrag(active) ? applyPoint(active, { clientX: event.clientX, clientY: event.clientY }) : null
    const wasStarted = active.stage !== null
    teardownDrag(active)
    if (finalShape && onShape) {
      if (finalShape !== shape) onShape(finalShape)
    } else if (finalShape) {
      store.setShape(name, active.control, undefined, finalShape)
    }
    if (wasStarted) focusResizeRef.current?.end(Boolean(finalShape))
    setNearest(null)
  }

  const abort = (event: PointerEvent<HTMLDivElement>) => {
    if (drag.current?.pointerId === event.pointerId) cancelDrag()
  }

  const resetShape = () => {
    if (!control) return
    cancelDrag()
    store.patchUi(name, { shape: undefined })
    if (dynamic) store.unshape(name, control.field)
    else void store.setField(name, control.field, defaultShape)
  }

  return (
    <>
      {badge && (
        <span
          className="ratio-rest"
          data-output-aspect={label}
          title={
            said
              ? `Output aspect ratio: ${label}`
              : dynamic && view.ui.autoFrom
                ? `Output aspect ratio: ${autoWords(view)}`
                : "Output aspect ratio"
          }
        >
          {label}
          {hasOverride && !shape && (
            <button
              type="button"
              className="ratio-clear canvas-control"
              aria-label={dynamic ? "Auto aspect ratio" : `Reset aspect ratio to ${defaultShape}`}
              title={dynamic ? "Back to Auto" : `Reset to ${defaultShape}`}
              onPointerDown={(event) => event.stopPropagation()}
              onClick={(event) => {
                event.stopPropagation()
                resetShape()
              }}
            >
              <Icon name="close" />
            </button>
          )}
        </span>
      )}
      {nearest && !badge && (
        <div className="ratio-live">
          <span>{ratioWords(nearest)}</span>
        </div>
      )}
      {resizable && (
        <div
          className="corner canvas-control"
          role="slider"
          aria-label="Its size"
          aria-valuenow={Math.round(width)}
          title="Drag to resize aspect ratio"
          tabIndex={-1}
          onClick={(event) => event.stopPropagation()}
          onPointerDown={(event) => {
            if (event.button !== 0 || !control || !resizable || !focusResize) return
            event.stopPropagation()
            event.preventDefault()
            if (drag.current) cancelDrag()
            const target = event.currentTarget
            try {
              target.setPointerCapture(event.pointerId)
            } catch {
              return
            }
            const onKeyDown = (keyEvent: KeyboardEvent) => {
              if (keyEvent.key !== "Escape") return
              keyEvent.preventDefault()
              keyEvent.stopPropagation()
              cancelDrag()
            }
            window.addEventListener("keydown", onKeyDown, true)
            drag.current = {
              pointerId: event.pointerId,
              target,
              stage: null,
              bounds: ratioBoundsOf(control),
              start: { x: event.clientX, y: event.clientY },
              grabOffset: { x: 0, y: 0 },
              control,
              latest: null,
              moved: false,
              lastShape: null,
              rafId: null,
              onKeyDown,
            }
          }}
          onPointerMove={moved}
          onPointerUp={commit}
          onPointerCancel={abort}
          onLostPointerCapture={abort}
        />
      )}
    </>
  )
}
