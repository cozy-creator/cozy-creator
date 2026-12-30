import { type ReactNode, useCallback, useEffect, useRef, useState } from "react"
import { useSignal } from "../ui/signal"
import type { NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { useRewrite } from "./EnhancedPromptDrawer"
import { atDefault, fieldsOf } from "./controls"
import {
  type ContinuousMegapixelsSpec,
  type DiscreteMegapixelsSpec,
  formatMegapixelsValue,
  megapixelsFieldOf,
  resolveMegapixelsBarSpec,
  shouldPromoteMegapixels,
  stepMegapixelsValue,
} from "./megapixelsBar"
import { useClosesInPlace } from "./RenderOnNew"
import { WhenOff, whenOff } from "./When"
import "./FocusParameters.css"

function DiscreteMegapixelsBar({ name, spec }: { name: string; spec: DiscreteMegapixelsSpec }) {
  const store = useCanvasStore()
  const { field } = spec
  return (
    <div className="mp-bar mp-bar-discrete canvas-control" role="radiogroup" aria-label={field.label}>
      {spec.unsetChoice && (
        <button
          type="button"
          role="radio"
          aria-checked={spec.activeIndex < 0}
          className={`mp-seg canvas-control ${spec.activeIndex < 0 ? "on" : ""}`}
          onClick={() => void store.setField(name, field.field, null)}
        >
          {spec.unsetLabel}
        </button>
      )}
      {spec.options.map((option, i) => (
        <button
          key={JSON.stringify(option)}
          type="button"
          role="radio"
          aria-checked={i === spec.activeIndex}
          className={`mp-seg canvas-control ${i === spec.activeIndex ? "on" : ""}`}
          onClick={() => void store.setField(name, field.field, option)}
        >
          {spec.labels[i]}
        </button>
      ))}
      {spec.showTrailingUnit && (
        <span className="mp-unit" aria-hidden="true">
          {spec.unit}
        </span>
      )}
    </div>
  )
}

function ContinuousMegapixelsBar({ name, toolId, spec }: { name: string; toolId: string; spec: ContinuousMegapixelsSpec }) {
  const store = useCanvasStore()
  const { field } = spec
  const [open, setOpen] = useState(false)
  const [moving, setMoving] = useState<number | null>(null)
  const movingRef = useRef<number | null>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const popoverRef = useRef<HTMLDivElement>(null)

  const commit = useCallback(() => {
    const next = movingRef.current
    movingRef.current = null
    setMoving(null)
    if (next !== null && next !== spec.held) void store.setField(name, field.field, next)
  }, [store, name, field.field, spec.held])

  const closePopover = useCallback(() => {
    commit()
    setOpen(false)
  }, [commit])

  useEffect(() => {
    movingRef.current = null
    setMoving(null)
    setOpen(false)
  }, [name, toolId])

  useClosesInPlace(
    open,
    (element) => Boolean(popoverRef.current?.contains(element) || triggerRef.current?.contains(element)),
    closePopover,
  )

  const shown = moving ?? spec.shown
  const isAuto = spec.isAuto && moving === null
  const pillLabel = moving !== null ? `${formatMegapixelsValue(moving)} ${spec.unit}` : spec.pillLabel
  const readout = isAuto ? "Auto" : `${formatMegapixelsValue(shown)} ${spec.unit}`

  const stepBy = (direction: -1 | 1) => {
    const next = stepMegapixelsValue(spec, shown, direction)
    movingRef.current = null
    setMoving(null)
    void store.setField(name, field.field, next)
  }

  return (
    <div className="mp-bar mp-bar-continuous canvas-control">
      <button
        ref={triggerRef}
        type="button"
        className={`mp-bar-trigger canvas-control ${!isAuto ? "has-value" : ""}`}
        aria-label={`${field.label}: ${pillLabel}`}
        aria-expanded={open}
        aria-haspopup="dialog"
        title={field.label}
        onClick={() => (open ? closePopover() : setOpen(true))}
      >
        <span>{pillLabel === "Auto" ? `Auto ${spec.unit}` : pillLabel}</span>
        <span className="mp-caret" aria-hidden="true">▾</span>
      </button>
      {open && (
        <div
          ref={popoverRef}
          className="mp-popover canvas-control"
          role="dialog"
          aria-label={field.label}
          onPointerDown={(event) => event.stopPropagation()}
          onClick={(event) => event.stopPropagation()}
        >
          <div className="mp-popover-head">
            <span className="mp-popover-title">{field.label}</span>
            <span className="mp-popover-value">{readout}</span>
          </div>
          <div className="mp-popover-controls">
            <button
              type="button"
              className="mp-step canvas-control"
              aria-label={`Decrease ${field.label}`}
              disabled={shown <= spec.min}
              onClick={() => stepBy(-1)}
            >
              −
            </button>
            <label className={`slide ${isAuto ? "auto" : ""}`} title={field.label}>
              <input
                className="canvas-control"
                type="range"
                aria-label={field.label}
                min={spec.min}
                max={Math.max(spec.max, shown)}
                step={spec.step}
                value={shown}
                onChange={(event) => {
                  const next = Number(event.target.value)
                  movingRef.current = next
                  setMoving(next)
                }}
                onPointerUp={commit}
                onKeyUp={commit}
                onBlur={commit}
              />
            </label>
            <button
              type="button"
              className="mp-step canvas-control"
              aria-label={`Increase ${field.label}`}
              disabled={shown >= spec.max}
              onClick={() => stepBy(1)}
            >
              +
            </button>
          </div>
          <div className="mp-popover-foot">
            <span className="mp-popover-bounds">
              {formatMegapixelsValue(spec.min)}–{formatMegapixelsValue(spec.max)} {spec.unit}
            </span>
            {field.auto && spec.held !== undefined ? (
              <button
                type="button"
                className="mp-reset canvas-control"
                aria-label={`${field.label}: Auto`}
                onClick={() => {
                  movingRef.current = null
                  setMoving(null)
                  void store.setField(name, field.field, null)
                }}
              >
                Reset to Auto
              </button>
            ) : !field.auto && !atDefault(field, spec.held) ? (
              <button
                type="button"
                className="mp-reset canvas-control"
                aria-label={`Reset ${field.label}`}
                onClick={() => {
                  movingRef.current = null
                  setMoving(null)
                  void store.setField(name, field.field, null)
                }}
              >
                Reset ({formatMegapixelsValue(spec.fallback)} {spec.unit})
              </button>
            ) : null}
          </div>
        </div>
      )}
    </div>
  )
}

/** First-class `megapixels` control promoted into the Focus model bar beside `Overrides`. */
export function MegapixelsBarControl({ name, view, row = (_, control) => control }: { name: string; view: NodeRecord; /** Where it stands beside its name. */ row?: (label: string, control: ReactNode) => ReactNode }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const { enhancerMode, entry } = useRewrite(name, view)
  if (!view.asset?.tool) return null
  const fields = fieldsOf(view.asset, tools)
  const field = megapixelsFieldOf(fields)
  if (!field || !shouldPromoteMegapixels(view, field)) return null
  const chosen = entry?.inferred_params
  const megapixels = typeof chosen?.megapixels === "number" ? chosen.megapixels : undefined
  const words = field.inferable ? { read: entry || enhancerMode === "off" ? { megapixels, original: chosen?.keep_size === true } : undefined } : undefined
  const spec = resolveMegapixelsBarSpec(field, store.valueOf(name, field.field), words)
  if (!spec) return null
  return row(
    "Size",
    <WhenOff why={whenOff(field, fields, (peer) => store.valueOf(name, peer))}>
      {spec.mode === "discrete" ? (
        <DiscreteMegapixelsBar name={name} spec={spec} />
      ) : (
        <ContinuousMegapixelsBar name={name} toolId={view.asset.tool} spec={spec} />
      )}
    </WhenOff>,
  )
}
