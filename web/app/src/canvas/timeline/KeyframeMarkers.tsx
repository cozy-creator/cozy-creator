import { type KeyboardEvent, type PointerEvent, useRef, useState } from "react"
import { baseOf, formatFramePoint, framePointOf, stripRolePrefix } from "../ranges"
import type { CanvasStore } from "../CanvasStore"
import { Thumb } from "../Media"
import { findSnapFrame, parseShotFrameRef, shotColorIndex, type Shot, type TimelineClip, type VideoPlanV2 } from "./videoPlan"

export interface KeyframeMarkersProps {
  readonly plan: VideoPlanV2
  readonly shot: Shot
  readonly clip: TimelineClip
  readonly fps: number
  readonly scale: number
  readonly clipWidthPx: number
  readonly assetName: string
  readonly store: CanvasStore
  readonly selectedIndex: number | null
  readonly snapEnabled: boolean
  readonly snapTargets: readonly number[]
  readonly onSelect: (index: number) => void
  readonly onCommitMove: (index: number, nextAtS: number) => void
  readonly onRemove: (index: number) => void
}

interface DragState {
  pointerId: number
  index: number
  startX: number
  startAtS: number
  currentAtS: number
}

function formatSecLabel(seconds: number): string {
  const safe = Math.max(0, seconds)
  const mins = Math.floor(safe / 60)
  const rem = safe % 60
  return `${mins}:${rem.toFixed(2).padStart(5, "0")}`
}

/**
 * Draggable/slidable `cr-757` pinned keyframe markers rendered directly on a clip at exact `at_s`.
 * Zoom-adaptive: compact `10×10px` diamond at low zoom, expanding to a `24×18px` micro-thumb when
 * zoomed in (`clipWidthPx >= 140`), hovered, or selected.
 */
export function KeyframeMarkers({
  plan,
  shot,
  clip,
  fps,
  scale,
  clipWidthPx,
  assetName,
  store,
  selectedIndex,
  snapEnabled,
  snapTargets,
  onSelect,
  onCommitMove,
  onRemove,
}: KeyframeMarkersProps) {
  const dragRef = useRef<DragState | null>(null)
  const [dragging, setDragging] = useState<{ index: number; at_s: number } | null>(null)
  const [hovered, setHovered] = useState<number | null>(null)

  const keyframes = shot.keyframes ?? []
  if (!keyframes.length || !(scale > 0)) return null

  const clipFrames = clip.out - clip.in
  const durationS = shot.frames / fps
  const minAtS = shot.continue_from ? 1 / fps : 0
  const maxAtS = Math.max(minAtS, (shot.frames - 1) / fps)

  const resolveThumb = (image: string): { sha256?: string; badge?: string; shotColor?: number; label: string } => {
    const trimmed = image.trim()
    const inner = trimmed.startsWith("<") && trimmed.endsWith(">") ? trimmed.slice(1, -1) : trimmed
    const segRef = parseShotFrameRef(plan, trimmed)
    if (segRef) {
      return {
        badge: formatFramePoint(segRef.selector),
        shotColor: shotColorIndex(plan, segRef.shot.id),
        label: `${segRef.shot.label || segRef.shot.id} · ${formatFramePoint(segRef.selector)}`,
      }
    }
    const fp = framePointOf(inner)
    if (fp) {
      return {
        badge: formatFramePoint(fp.selector),
        label: `${stripRolePrefix(fp.base)} · ${formatFramePoint(fp.selector)}`,
      }
    }
    if (/^sha256:[a-f0-9]{64}$/i.test(trimmed)) {
      return { sha256: trimmed, label: "Pinned frame" }
    }
    const file = store.fileOf(inner, assetName)
    return {
      sha256: file?.sha256,
      label: baseOf(inner),
    }
  }

  return (
    <div className="kf-markers" aria-label="Pinned keyframes">
      {keyframes.map((kf, index) => {
        const displayAtS = dragging?.index === index ? dragging.at_s : kf.at_s
        const shotFrame = displayAtS * fps
        if (shotFrame < clip.in - 0.5 || shotFrame > clip.out + 0.5) return null
        const localFrame = Math.max(0, Math.min(clipFrames, shotFrame - clip.in))
        const left = localFrame * scale
        const isFirst = Math.round(shotFrame) === 0
        const isLast = Math.round(shotFrame) >= shot.frames - 1
        const isSelected = selectedIndex === index
        const isHovered = hovered === index
        const showThumb = clipWidthPx >= 140 || isSelected || isHovered || dragging?.index === index
        const thumb = resolveThumb(kf.image)

        const onPointerDown = (e: PointerEvent<HTMLButtonElement>) => {
          if (e.button !== 0) return
          e.preventDefault()
          e.stopPropagation()
          e.currentTarget.focus({ preventScroll: true })
          try {
            e.currentTarget.setPointerCapture(e.pointerId)
          } catch {
            // Ignore capture failure in synthetic test environments.
          }
          onSelect(index)
          dragRef.current = {
            pointerId: e.pointerId,
            index,
            startX: e.clientX,
            startAtS: kf.at_s,
            currentAtS: kf.at_s,
          }
          setDragging({ index, at_s: kf.at_s })
        }

        const onPointerMove = (e: PointerEvent<HTMLButtonElement>) => {
          const d = dragRef.current
          if (!d || d.pointerId !== e.pointerId || d.index !== index) return
          e.stopPropagation()
          const deltaFrames = (e.clientX - d.startX) / scale
          const rawShotFrame = d.startAtS * fps + deltaFrames
          let nextAtS: number
          if (e.altKey) {
            nextAtS = Math.round((rawShotFrame / fps) * 20) / 20
          } else if (snapEnabled) {
            const timelineFrame = clip.at + (rawShotFrame - clip.in)
            const snapped = findSnapFrame(timelineFrame, scale, snapTargets, 8)
            const snappedShotFrame = snapped.snapped ? clip.in + (snapped.frame - clip.at) : Math.round(rawShotFrame)
            nextAtS = snappedShotFrame / fps
          } else {
            nextAtS = Math.round(rawShotFrame) / fps
          }
          nextAtS = Math.max(minAtS, Math.min(maxAtS, Math.round(nextAtS * 1000) / 1000))
          d.currentAtS = nextAtS
          setDragging({ index, at_s: nextAtS })
        }

        const finishDrag = (commit: boolean) => {
          const d = dragRef.current
          if (!d || d.index !== index) return
          dragRef.current = null
          setDragging(null)
          if (commit && Math.abs(d.currentAtS - d.startAtS) > 1e-4) {
            onCommitMove(index, d.currentAtS)
          }
        }

        const onKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
          if (e.key === "Delete" || e.key === "Backspace") {
            e.preventDefault()
            e.stopPropagation()
            onRemove(index)
            return
          }
          if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
            e.preventDefault()
            e.stopPropagation()
            const stepFrames = e.shiftKey ? 10 : 1
            const delta = (e.key === "ArrowLeft" ? -1 : 1) * (stepFrames / fps)
            const next = Math.max(minAtS, Math.min(maxAtS, kf.at_s + delta))
            if (Math.abs(next - kf.at_s) > 1e-4) onCommitMove(index, next)
          }
        }

        return (
          <button
            key={`${kf.image}:${index}`}
            type="button"
            className={`kf-marker${isSelected ? " selected" : ""}${isFirst ? " edge-start" : ""}${isLast ? " edge-end" : ""}${dragging?.index === index ? " dragging" : ""}`}
            style={{ left }}
            data-kf-index={index}
            data-at-s={displayAtS.toFixed(3)}
            title={`Keyframe ${thumb.label} @ ${formatSecLabel(displayAtS)} / ${durationS.toFixed(1)}s — drag to slide, Delete to remove`}
            aria-label={`Keyframe ${thumb.label} at ${formatSecLabel(displayAtS)}`}
            onPointerEnter={() => setHovered(index)}
            onPointerLeave={() => setHovered((cur) => (cur === index ? null : cur))}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={(e) => {
              if (dragRef.current?.pointerId === e.pointerId) finishDrag(true)
            }}
            onPointerCancel={() => finishDrag(false)}
            onLostPointerCapture={() => finishDrag(false)}
            onClick={(e) => {
              e.stopPropagation()
              onSelect(index)
            }}
            onKeyDown={onKeyDown}
          >
            {showThumb && (
              <span className="kf-thumb-chip" aria-hidden>
                {thumb.sha256 ? (
                  <Thumb sha256={thumb.sha256} cardWidth={64} />
                ) : (
                  <span
                    className="kf-thumb-fallback"
                    style={
                      thumb.shotColor !== undefined
                        ? { borderBottom: `2px solid var(--shot-${thumb.shotColor})` }
                        : undefined
                    }
                  >
                    {thumb.badge ?? "KF"}
                  </span>
                )}
              </span>
            )}
            <span className="kf-diamond" aria-hidden />
            {dragging?.index === index && <span className="kf-time-tip">{formatSecLabel(displayAtS)}</span>}
          </button>
        )
      })}
    </div>
  )
}
