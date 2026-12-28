import { type DragEvent, useEffect, useRef, useState } from "react"
import { formatFramePoint, framePointToken, type FramePointSelector } from "../ranges"
import { wouldCreateCycle } from "./timelineGraph"
import {
  rateOf,
  shotColorIndex,
  shotDisplayLabel,
  shotNameKey,
  type Shot,
  type VideoPlanV2,
} from "./videoPlan"

/** Custom drag-and-drop MIME type for scrubbing & dragging a timeline frame onto clips or Reference Tray. */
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
  readonly open: boolean
  readonly onToggle: (open: boolean) => void
  readonly onPinAsRef: (targetShotId: string, frame: ActivePinFrame) => void
  readonly onPinAsKeyframe: (targetShotId: string, frame: ActivePinFrame, atS: number) => void
  readonly onExportPng?: () => void
  readonly canExportPng?: boolean
}

/**
 * Scrub-and-Pin Frame UX (`cl-1847` §3.3):
 * Replaces canvas-polluting `Remember this view` with zero-stray-PNG `<segN:t>` / `<Video:t>`
 * pinning (Reference Tray + Pinned Keyframes + direct draggable frame chip).
 */
export function PinFrameMenu({
  plan,
  activeFrame,
  open,
  onToggle,
  onPinAsRef,
  onPinAsKeyframe,
  onExportPng,
  canExportPng = false,
}: PinFrameMenuProps) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const [kfAnchor, setKfAnchor] = useState<"first" | "mid" | "last">("first")

  useEffect(() => {
    if (!open) return
    const onPointerDown = (e: globalThis.PointerEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) onToggle(false)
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
  const fps = rateOf(plan)

  const targetShots: Shot[] = activeFrame?.shotId
    ? plan.shots.filter((s) => shotNameKey(s.id) !== shotNameKey(activeFrame.shotId!))
    : plan.shots

  const anchorSecondsFor = (shot: Shot): number => {
    if (kfAnchor === "first") return shot.continue_from ? Number((1 / fps).toFixed(3)) : 0
    if (kfAnchor === "last") return Number(((shot.frames - 1) / fps).toFixed(3))
    return Number(((shot.frames / 2) / fps).toFixed(3))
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

  return (
    <div ref={wrapRef} className="pin-frame-controls">
      <button
        type="button"
        className="tb pin-frame-btn"
        title="Pin current frame as <segN:t> reference or keyframe (P)"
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
          title={`Drag ${token} onto any clip to pin a keyframe or onto Reference Tray`}
          onDragStart={onDragStartChip}
        >
          <span className="pin-drag-grip" aria-hidden>
            ⋮⋮
          </span>
          <code>{token}</code>
        </span>
      )}

      {open && activeFrame && token && (
        <div className="pin-frame-popover canvas-control" role="dialog" aria-label="Pin current frame">
          <div className="pin-frame-head">
            {activeFrame.thumbUrl && <img className="pin-frame-preview" src={activeFrame.thumbUrl} alt="" />}
            <div className="pin-frame-meta">
              <strong>{activeFrame.label} · {formatFramePoint(activeFrame.selector)}</strong>
              <code>{token}</code>
              <span className="pin-frame-zero-png">Zero stray canvas PNGs — extracted on demand</span>
            </div>
          </div>

          <div className="pin-frame-section">
            <div className="pin-frame-section-title">Use as reference in…</div>
            {targetShots.length === 0 ? (
              <p className="pin-frame-empty">Add another shot to pin cross-shot references.</p>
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
                      title={cycles ? "Would create cycle" : `Add ${token} to ${shotDisplayLabel(target)} Reference Tray`}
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
                      {cycles && <span className="pin-cycle-tag">Would create cycle</span>}
                    </button>
                  )
                })}
              </div>
            )}
          </div>

          <div className="pin-frame-section">
            <div className="pin-frame-section-row">
              <span className="pin-frame-section-title">Pin as keyframe in…</span>
              <div className="pin-anchor-pills" role="group" aria-label="Keyframe position">
                {(["first", "mid", "last"] as const).map((pos) => (
                  <button
                    key={pos}
                    type="button"
                    className={`pin-anchor-pill${kfAnchor === pos ? " active" : ""}`}
                    onClick={() => setKfAnchor(pos)}
                  >
                    {pos === "first" ? "First 0:00" : pos === "mid" ? "Mid" : "Last"}
                  </button>
                ))}
              </div>
            </div>
            {targetShots.length === 0 ? (
              <p className="pin-frame-empty">No target shots available.</p>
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
                      title={cycles ? "Would create cycle" : `Pin ${token} at ${atS}s on ${shotDisplayLabel(target)}`}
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
                        {shotDisplayLabel(target)} @ {atS.toFixed(1)}s
                      </span>
                      {cycles && <span className="pin-cycle-tag">Would create cycle</span>}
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
                Export PNG to canvas
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
