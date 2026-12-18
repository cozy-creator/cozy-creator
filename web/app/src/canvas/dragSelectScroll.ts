/**
 * Pure scrolling helpers for smooth drag-to-highlight inside scrollable prompt boxes (`MentionText.tsx`).
 *
 * Supports:
 * - Finding the nearest vertically scrollable container (the `.mention-text` itself, or `.frame-sections` / ancestor)
 * - Frame-rate-independent auto-scroll velocity near/past top and bottom edges
 * - Clamping selection sampling points to the visible edge while auto-scrolling so selection tracks smoothly
 * - Normalizing wheel deltas during an active drag-highlight
 */

export interface BoxRect {
  top: number
  bottom: number
  left: number
  right: number
}

const SCROLLABLE_OVERFLOW = new Set(["auto", "scroll", "overlay"])

/** Inner edge band (px) where smooth auto-scrolling starts while dragging a text highlight. */
export const DRAG_SCROLL_EDGE_PX = 24

function isVerticallyScrollable(node: HTMLElement): boolean {
  if (node.scrollHeight <= node.clientHeight + 1) return false
  const style = window.getComputedStyle(node)
  return SCROLLABLE_OVERFLOW.has(style.overflowY)
}

/**
 * Walks up from `el` to find the nearest vertically scrollable element (`overflowY: auto|scroll|overlay`
 * and `scrollHeight > clientHeight`), stopping before `document.body` / `document.documentElement`,
 * and falling back to `el` if nothing currently overflows.
 */
export function findScrollContainer(el: HTMLElement): HTMLElement {
  if (isVerticallyScrollable(el)) return el
  let cursor = el.parentElement
  while (cursor && cursor !== document.body && cursor !== document.documentElement) {
    if (isVerticallyScrollable(cursor)) return cursor
    cursor = cursor.parentElement
  }
  return el
}

/**
 * Computes vertical auto-scroll speed in pixels/second for a pointer at `clientY`
 * relative to `[top, bottom]` of the scroll container.
 * Negative scrolls up; positive scrolls down; 0 means stationary.
 */
export function dragScrollVelocity(
  clientY: number,
  top: number,
  bottom: number,
  edgeBand = DRAG_SCROLL_EDGE_PX,
): number {
  if (bottom <= top) return 0
  const band = Math.min(edgeBand, Math.max(0, (bottom - top) / 3))
  if (clientY < top) {
    return -(180 + Math.min(780, (top - clientY) * 6))
  }
  if (band > 0 && clientY < top + band) {
    return -((top + band - clientY) / band) * 160
  }
  if (clientY > bottom) {
    return 180 + Math.min(780, (clientY - bottom) * 6)
  }
  if (band > 0 && clientY > bottom - band) {
    return ((clientY - (bottom - band)) / band) * 160
  }
  return 0
}

/**
 * Computes the `(x, y)` coordinates to pass to `placeIn(el, x, y)` during drag-scroll:
 * while the scroll container still has room to scroll in the pointer's direction, clamps `(x, y)`
 * to the visible edge line so selection tracks smoothly line-by-line instead of jumping to the end;
 * once at the scroll boundary, returns raw `(clientX, clientY)` so dragging past the edge selects start/end.
 */
export function clampedSelectionPoint(
  clientX: number,
  clientY: number,
  elRect: BoxRect,
  scrollRect: BoxRect,
  scrollTop: number,
  maxScrollTop: number,
): { x: number; y: number } {
  const visTop = Math.max(elRect.top, scrollRect.top)
  const visBottom = Math.min(elRect.bottom, scrollRect.bottom)
  const clampX = (x: number) =>
    elRect.right - elRect.left > 4 ? Math.max(elRect.left + 2, Math.min(elRect.right - 2, x)) : x

  if (clientY > visBottom && scrollTop < maxScrollTop - 1) {
    return {
      x: clampX(clientX),
      y: Math.max(visTop + 2, visBottom - 2),
    }
  }
  if (clientY < visTop && scrollTop > 1) {
    return {
      x: clampX(clientX),
      y: Math.min(visBottom - 2, visTop + 2),
    }
  }
  return { x: clientX, y: clientY }
}

/** Normalizes a `WheelEvent`'s `deltaY` into CSS pixels. */
export function wheelDeltaPx(event: { deltaY: number; deltaMode: number }, pageHeight: number): number {
  if (event.deltaMode === 1) return event.deltaY * 20
  if (event.deltaMode === 2) return event.deltaY * Math.max(40, pageHeight)
  return event.deltaY
}
