import { type CSSProperties, type DragEvent, useEffect, useLayoutEffect, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { signal, useSignal } from "../../ui/signal"
import type { CanvasStore } from "../CanvasStore"
import { Thumb } from "../Media"
import { baseOf, formatFramePoint, framePointToken, type FramePointSelector } from "../ranges"
import { shownOf } from "../shown"
import { wouldCreateCycle } from "./timelineGraph"
import {
  isEditShot,
  rateOf,
  shotById,
  shotColorIndex,
  shotDisplayLabel,
  shotNameKey,
  type Shot,
  type VideoPlanV2,
} from "./videoPlan"

/** Custom drag-and-drop MIME type for scrubbing & dragging a timeline frame onto clips or References. */
export const DRAG_FRAME_MIME = "application/x-cozy-timeline-frame"

export interface DraggedTimelineFrame {
  readonly shotId?: string
  readonly sourceBase: string
  readonly selector: FramePointSelector
  readonly token: string
  readonly thumbUrl?: string | null
}

export interface ActivePinFrame {
  readonly shotId?: string
  readonly sourceBase: string
  readonly label: string
  readonly selector: FramePointSelector
  readonly thumbUrl?: string | null
}

export interface PinFrameMenuProps {
  readonly plan: VideoPlanV2
  readonly activeFrame: ActivePinFrame | null
  readonly selectedShotId?: string | null
  readonly assetName?: string
  readonly store?: CanvasStore
  readonly open: boolean
  readonly onToggle: (open: boolean) => void
  readonly onPinAsRef: (targetShotId: string, frame: ActivePinFrame) => void
  readonly onPinAsKeyframe: (targetShotId: string, frame: ActivePinFrame, atS: number) => void
  readonly onPinImageKeyframe?: (targetShotId: string, imageMention: string, atS: number) => void
  readonly onExportPng?: () => void
  readonly canExportPng?: boolean
}

const POPOVER_WIDTH = 312
const NOOP_NAMES_SIGNAL = signal(0)

/**
 * Scrub-and-Pin Frame UX (`cl-1847`):
 * Pins the current frame as a reference or keyframe, and lets the user pin project pictures
 * into the selected shot. Portals the popover to `document.body` (`position: fixed; z-index: 100`)
 * with viewport-aware flip so it is never clipped by the player edge or covered by zoom controls.
 */
export function PinFrameMenu({
  plan,
  activeFrame,
  selectedShotId,
  assetName,
  store,
  open,
  onToggle,
  onPinAsRef,
  onPinAsKeyframe,
  onPinImageKeyframe,
  onExportPng,
  canExportPng = false,
}: PinFrameMenuProps) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const popoverRef = useRef<HTMLDivElement>(null)
  const [kfAnchor, setKfAnchor] = useState<"first" | "mid" | "last">("first")
  const [popoverStyle, setPopoverStyle] = useState<CSSProperties | null>(null)
  useSignal(store ? store.names : NOOP_NAMES_SIGNAL)

  useLayoutEffect(() => {
    if (!open) {
      setPopoverStyle(null)
      return
    }
    const updatePosition = () => {
      const btn = triggerRef.current
      if (!btn) return
      const rect = btn.getBoundingClientRect()
      const vw = window.innerWidth
      const vh = window.innerHeight
      const margin = 10
      const width = Math.min(POPOVER_WIDTH, vw - margin * 2)
      const left = Math.max(margin, Math.min(vw - width - margin, rect.right - width))
      const spaceBelow = vh - rect.bottom - margin
      const spaceAbove = rect.top - margin
      // Prefer opening downward (clear of the video player & +/- zoom buttons); flip upward only if tight below.
      if (spaceBelow >= 260 || spaceBelow >= spaceAbove) {
        setPopoverStyle({
          position: "fixed",
          top: Math.round(rect.bottom + 8),
          left: Math.round(left),
          width,
          maxHeight: Math.max(180, Math.floor(spaceBelow - 8)),
          zIndex: 100,
        })
      } else {
        setPopoverStyle({
          position: "fixed",
          bottom: Math.round(vh - rect.top + 8),
          left: Math.round(left),
          width,
          maxHeight: Math.max(180, Math.floor(spaceAbove - 8)),
          zIndex: 100,
        })
      }
    }
    updatePosition()
    window.addEventListener("resize", updatePosition)
    window.addEventListener("scroll", updatePosition, true)
    return () => {
      window.removeEventListener("resize", updatePosition)
      window.removeEventListener("scroll", updatePosition, true)
    }
  }, [open])

  useEffect(() => {
    if (!open) return
    const onPointerDown = (e: globalThis.PointerEvent) => {
      const target = e.target as Node
      if (wrapRef.current?.contains(target) || popoverRef.current?.contains(target)) return
      onToggle(false)
    }
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault()
        e.stopPropagation()
        onToggle(false)
      }
    }
    document.addEventListener("pointerdown", onPointerDown)
    document.addEventListener("keydown", onKeyDown)
    return () => {
      document.removeEventListener("pointerdown", onPointerDown)
      document.removeEventListener("keydown", onKeyDown)
    }
  }, [open, onToggle])

  const token = activeFrame ? `<${framePointToken(activeFrame.sourceBase, activeFrame.selector)}>` : null
  const said = activeFrame ? `${activeFrame.label} · ${formatFramePoint(activeFrame.selector)}` : ""
  const fps = rateOf(plan)

  const targetShots: Shot[] = activeFrame?.shotId
    ? plan.shots.filter((s) => shotNameKey(s.id) !== shotNameKey(activeFrame.shotId!))
    : plan.shots

  const selectedShot = selectedShotId ? shotById(plan, selectedShotId) : undefined
  const selectedCanPinImage = Boolean(
    selectedShot && !isEditShot(plan, selectedShot.id) && store && assetName && onPinImageKeyframe,
  )
  const pictureAssets =
    selectedCanPinImage && store && assetName
      ? [...new Set(store.namesLike("", assetName).map((n) => baseOf(n)))]
          .filter((n) => n !== assetName)
          .map((n) => store.get(n))
          .filter(
            (rec): rec is NonNullable<typeof rec> =>
              Boolean(rec?.asset && (rec.asset.kind === "image" || rec.asset.fields?.character)),
          )
      : []

  const anchorSecondsFor = (shot: Shot): number => {
    if (kfAnchor === "first") return shot.continue_from ? Number((1 / fps).toFixed(3)) : 0
    if (kfAnchor === "last") return Number(((shot.frames - 1) / fps).toFixed(3))
    return Number((shot.frames / 2 / fps).toFixed(3))
  }

  const onDragStartChip = (e: DragEvent<HTMLSpanElement>) => {
    if (!activeFrame || !token) return
    const payload: DraggedTimelineFrame = {
      shotId: activeFrame.shotId,
      sourceBase: activeFrame.sourceBase,
      selector: activeFrame.selector,
      token,
      thumbUrl: activeFrame.thumbUrl,
    }
    e.dataTransfer.setData(DRAG_FRAME_MIME, JSON.stringify(payload))
    e.dataTransfer.setData("text/plain", token)
    e.dataTransfer.effectAllowed = "copy"
  }

  const popover =
    open && activeFrame && token && popoverStyle
      ? createPortal(
          <div
            ref={popoverRef}
            className="pin-frame-popover canvas-control"
            role="dialog"
            aria-label="Pin current frame"
            style={popoverStyle}
          >
            <div className="pin-frame-head">
              {activeFrame.thumbUrl && <img className="pin-frame-preview" src={activeFrame.thumbUrl} alt="" />}
              <div className="pin-frame-meta">
                <strong>{said}</strong>
                <code>{token}</code>
              </div>
            </div>

            {selectedShot && selectedCanPinImage && pictureAssets.length > 0 && onPinImageKeyframe && (
              <div className="pin-frame-section">
                <div className="pin-frame-section-row">
                  <span className="pin-frame-section-title">
                    Pin picture into {shotDisplayLabel(selectedShot)}
                  </span>
                  <div className="pin-anchor-pills" role="group" aria-label="Keyframe position">
                    {(["first", "mid", "last"] as const).map((pos) => (
                      <button
                        key={pos}
                        type="button"
                        className={`pin-anchor-pill${kfAnchor === pos ? " active" : ""}`}
                        onClick={() => setKfAnchor(pos)}
                      >
                        {pos === "first" ? "Start" : pos === "mid" ? "Mid" : "End"}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="pin-frame-targets">
                  {pictureAssets.slice(0, 12).map((rec) => {
                    const file = shownOf(rec)
                    const atS = anchorSecondsFor(selectedShot)
                    return (
                      <button
                        key={`pic:${rec.id}`}
                        type="button"
                        className="tb pin-target-btn"
                        onClick={() => {
                          onPinImageKeyframe(selectedShot.id, `<${rec.localName}>`, atS)
                          onToggle(false)
                        }}
                      >
                        {file?.sha256 && (
                          <span className="ref-chip-thumb" aria-hidden>
                            <Thumb sha256={file.sha256} cardWidth={48} />
                          </span>
                        )}
                        <span>{rec.localName}</span>
                        <span className="pin-target-time">@ {atS.toFixed(1)} s</span>
                      </button>
                    )
                  })}
                </div>
              </div>
            )}

            <div className="pin-frame-section">
              <div className="pin-frame-section-title">Use frame as reference in…</div>
              {targetShots.length === 0 ? (
                <p className="pin-frame-empty">Add another shot to reuse this frame as a reference.</p>
              ) : (
                <div className="pin-frame-targets">
                  {targetShots.map((target) => {
                    const cycles = Boolean(
                      activeFrame.shotId && wouldCreateCycle(plan, { fromShot: activeFrame.shotId, toShot: target.id }),
                    )
                    return (
                      <button
                        key={`ref:${target.id}`}
                        type="button"
                        className="tb pin-target-btn"
                        disabled={cycles}
                        title={cycles ? "Would create a loop" : `Add ${said} to ${shotDisplayLabel(target)} References`}
                        onClick={() => {
                          onPinAsRef(target.id, activeFrame)
                          onToggle(false)
                        }}
                      >
                        <span
                          className="ref-chip-dot"
                          style={{ background: `var(--shot-${shotColorIndex(plan, target.id)})` }}
                        />
                        <span>{shotDisplayLabel(target)}</span>
                        {cycles && <span className="pin-cycle-tag">Would loop</span>}
                      </button>
                    )
                  })}
                </div>
              )}
            </div>

            <div className="pin-frame-section">
              <div className="pin-frame-section-row">
                <span className="pin-frame-section-title">Pin frame as keyframe in…</span>
                <div className="pin-anchor-pills" role="group" aria-label="Keyframe position">
                  {(["first", "mid", "last"] as const).map((pos) => (
                    <button
                      key={pos}
                      type="button"
                      className={`pin-anchor-pill${kfAnchor === pos ? " active" : ""}`}
                      onClick={() => setKfAnchor(pos)}
                    >
                      {pos === "first" ? "Start" : pos === "mid" ? "Mid" : "End"}
                    </button>
                  ))}
                </div>
              </div>
              {targetShots.length === 0 ? (
                <p className="pin-frame-empty">No other shots available.</p>
              ) : (
                <div className="pin-frame-targets">
                  {targetShots.map((target) => {
                    const cycles = Boolean(
                      activeFrame.shotId && wouldCreateCycle(plan, { fromShot: activeFrame.shotId, toShot: target.id }),
                    )
                    const atS = anchorSecondsFor(target)
                    return (
                      <button
                        key={`kf:${target.id}`}
                        type="button"
                        className="tb pin-target-btn"
                        disabled={cycles}
                        title={cycles ? "Would create a loop" : `Pin ${said} at ${atS}s on ${shotDisplayLabel(target)}`}
                        onClick={() => {
                          onPinAsKeyframe(target.id, activeFrame, atS)
                          onToggle(false)
                        }}
                      >
                        <span
                          className="ref-chip-dot"
                          style={{ background: `var(--shot-${shotColorIndex(plan, target.id)})` }}
                        />
                        <span>
                          {shotDisplayLabel(target)} @ {atS.toFixed(1)} s
                        </span>
                        {cycles && <span className="pin-cycle-tag">Would loop</span>}
                      </button>
                    )
                  })}
                </div>
              )}
            </div>

            {onExportPng && (
              <div className="pin-frame-footer">
                <button
                  type="button"
                  className="tb pin-export-png"
                  disabled={!canExportPng}
                  onClick={() => {
                    onExportPng()
                    onToggle(false)
                  }}
                >
                  Save frame to canvas
                </button>
              </div>
            )}
          </div>,
          document.body,
        )
      : null

  return (
    <div ref={wrapRef} className="pin-frame-controls">
      <button
        ref={triggerRef}
        type="button"
        className="tb pin-frame-btn"
        title="Pin current frame as a reference or keyframe (P)"
        aria-expanded={open}
        aria-keyshortcuts="p"
        disabled={!activeFrame}
        onClick={() => onToggle(!open)}
      >
        Pin frame…
      </button>
      {activeFrame && token && (
        <span
          className="pin-frame-drag-chip"
          draggable
          title={`Drag ${said} onto any clip to pin a keyframe or onto References`}
          onDragStart={onDragStartChip}
        >
          <span className="pin-drag-grip" aria-hidden>
            ⋮⋮
          </span>
          <code>{said}</code>
        </span>
      )}
      {popover}
    </div>
  )
}
