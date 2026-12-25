import { type KeyboardEvent, type PointerEvent, useEffect, useRef, useState } from "react"

export type TrimSide = "from" | "to"

export interface TrimRange {
  readonly from: number
  readonly to: number
}

export interface TrimBounds {
  readonly min: number
  readonly max: number
  readonly minSpan?: number
}

/** Clamps moving `side` of `current` to `frame` inside `[min, max]` while maintaining at least `minSpan` frames. */
export function clampTrimRange(bounds: TrimBounds, current: TrimRange, side: TrimSide, frame: number): TrimRange {
  const min = Math.floor(bounds.min)
  const max = Math.max(min, Math.floor(bounds.max))
  const span = Math.max(1, Math.min(max - min, Math.floor(bounds.minSpan ?? 1)))
  const target = Math.round(frame)
  if (side === "from") {
    const to = Math.max(min + span, Math.min(max, Math.round(current.to)))
    const from = Math.max(min, Math.min(to - span, target))
    return { from, to }
  }
  const from = Math.max(min, Math.min(max - span, Math.round(current.from)))
  const to = Math.max(from + span, Math.min(max, target))
  return { from, to }
}

/** Maps a pointer `clientX` inside `rect` to a clamped integer frame in `[min, max]`. */
export function frameAtClientX(rect: { left: number; width: number }, clientX: number, min: number, max: number): number {
  if (!(rect.width > 0) || max <= min) return min
  const fraction = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width))
  return Math.round(min + fraction * (max - min))
}

export interface UseBoundedTrimOptions {
  readonly min?: number
  readonly max: number
  readonly minSpan?: number
  readonly from: number
  readonly to: number
  readonly getRect: () => { left: number; width: number } | null | undefined
  readonly onPreview?: (range: TrimRange) => void
  readonly onCommit: (range: TrimRange) => void
  readonly onCancel?: () => void
}

interface ActiveTrimDrag {
  pointerId: number
  side: TrimSide
  target: HTMLElement
  startFrom: number
  startTo: number
  latest: TrimRange
}

/**
 * Shared bounded trim-handle interaction with strict pointer ownership, cancel/lost-capture cleanup,
 * keyboard frame stepping, stale-edit rejection, and a single commit on release.
 */
export function useBoundedTrim(options: UseBoundedTrimOptions) {
  const min = options.min ?? 0
  const { max, minSpan = 1, from, to } = options
  const latestOptions = useRef(options)
  latestOptions.current = options
  const active = useRef<ActiveTrimDrag | null>(null)
  const [held, setHeld] = useState<TrimRange | null>(null)

  const releaseCapture = (drag: ActiveTrimDrag) => {
    if (drag.target.hasPointerCapture?.(drag.pointerId)) {
      try {
        drag.target.releasePointerCapture(drag.pointerId)
      } catch {
        // Capture may already have been released by the browser.
      }
    }
  }

  const cancel = () => {
    const drag = active.current
    if (!drag) return
    active.current = null
    releaseCapture(drag)
    setHeld(null)
    latestOptions.current.onCancel?.()
  }

  useEffect(() => () => { active.current = null }, [])

  const range: TrimRange = held ?? { from, to }

  const handleProps = (side: TrimSide) => ({
    onPointerDown(event: PointerEvent<HTMLElement>) {
      if (event.button !== 0) return
      event.stopPropagation()
      if (active.current) cancel()
      const target = event.currentTarget
      try {
        target.setPointerCapture(event.pointerId)
      } catch {
        return
      }
      const initial: TrimRange = { from: latestOptions.current.from, to: latestOptions.current.to }
      active.current = {
        pointerId: event.pointerId,
        side,
        target,
        startFrom: initial.from,
        startTo: initial.to,
        latest: initial,
      }
      setHeld(initial)
    },
    onPointerMove(event: PointerEvent<HTMLElement>) {
      const drag = active.current
      if (!drag || drag.pointerId !== event.pointerId || drag.side !== side) return
      const rect = latestOptions.current.getRect()
      if (!rect) return
      const cur = latestOptions.current
      const frame = frameAtClientX(rect, event.clientX, cur.min ?? 0, cur.max)
      const next = clampTrimRange({ min: cur.min ?? 0, max: cur.max, minSpan: cur.minSpan }, drag.latest, side, frame)
      if (next.from === drag.latest.from && next.to === drag.latest.to) return
      drag.latest = next
      setHeld(next)
      cur.onPreview?.(next)
    },
    onPointerUp(event: PointerEvent<HTMLElement>) {
      const drag = active.current
      if (!drag || drag.pointerId !== event.pointerId || drag.side !== side) return
      const cur = latestOptions.current
      const rect = cur.getRect()
      const final = rect
        ? clampTrimRange(
            { min: cur.min ?? 0, max: cur.max, minSpan: cur.minSpan },
            drag.latest,
            side,
            frameAtClientX(rect, event.clientX, cur.min ?? 0, cur.max),
          )
        : drag.latest
      active.current = null
      releaseCapture(drag)
      setHeld(null)
      // Reject stale commit if the underlying range changed externally during the drag.
      if (cur.from !== drag.startFrom || cur.to !== drag.startTo) {
        cur.onCancel?.()
        return
      }
      if (final.from !== drag.startFrom || final.to !== drag.startTo) {
        cur.onCommit(final)
      }
    },
    onPointerCancel(event: PointerEvent<HTMLElement>) {
      if (active.current?.pointerId === event.pointerId) cancel()
    },
    onLostPointerCapture(event: PointerEvent<HTMLElement>) {
      if (active.current?.pointerId === event.pointerId) cancel()
    },
    onKeyDown(event: KeyboardEvent<HTMLElement>) {
      if (event.key === "Escape" && active.current) {
        event.preventDefault()
        event.stopPropagation()
        cancel()
        return
      }
      const step = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0
      if (!step) return
      event.preventDefault()
      const cur = latestOptions.current
      const base = active.current?.latest ?? { from: cur.from, to: cur.to }
      const next = clampTrimRange(
        { min: cur.min ?? 0, max: cur.max, minSpan: cur.minSpan },
        base,
        side,
        (side === "from" ? base.from : base.to) + step,
      )
      if (next.from !== base.from || next.to !== base.to) {
        if (active.current) {
          active.current.latest = next
          setHeld(next)
          cur.onPreview?.(next)
        } else {
          cur.onCommit(next)
        }
      }
    },
  })

  return { range, bounds: { min, max, minSpan }, handleProps, cancel }
}
