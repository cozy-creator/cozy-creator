import { ratioOf } from "./shown"

export interface FocusResizeRect {
  left: number
  top: number
  right: number
  bottom: number
  width: number
  height: number
}

export interface FocusResizeStage {
  centerX: number
  centerY: number
  maxWidth: number
  maxHeight: number
  /** The frame hangs from here instead of standing around `centerY`. */
  top?: number
  frameRect: FocusResizeRect
  wasZoomed?: boolean
}

export interface FocusResizeBounds {
  minRatio: number
  maxRatio: number
  minExtent?: number
}

export interface FocusResizeFrame {
  width: number
  height: number
  ratio: number
}

export const DEFAULT_MIN_EXTENT = 96
const DEFAULT_MIN_RATIO = 0.25
const DEFAULT_MAX_RATIO = 4

/** Derives `[minRatio, maxRatio]` from a shape field's explicit ratio list or its numeric bounds. */
export function ratioBoundsOf(field: { ratios?: readonly unknown[] | null; min?: number | null; max?: number | null } | undefined): { minRatio: number; maxRatio: number } {
  const parsed = (field?.ratios ?? [])
    .map((entry) => ratioOf(entry))
    .filter((value): value is number => value !== undefined && Number.isFinite(value) && value > 0)
  if (parsed.length > 0) {
    return {
      minRatio: Math.min(...parsed),
      maxRatio: Math.max(...parsed),
    }
  }
  const min = typeof field?.min === "number" && Number.isFinite(field.min) && field.min > 0 ? field.min : DEFAULT_MIN_RATIO
  const max = typeof field?.max === "number" && Number.isFinite(field.max) && field.max > 0 ? field.max : DEFAULT_MAX_RATIO
  return min <= max ? { minRatio: min, maxRatio: max } : { minRatio: max, maxRatio: min }
}

/** Scales `(width, height)` down proportionally if needed so it never exceeds `(maxWidth, maxHeight)`. */
export function clampSizeToRoom(width: number, height: number, maxWidth: number, maxHeight: number): { width: number; height: number } {
  if (!Number.isFinite(width) || width <= 0 || !Number.isFinite(height) || height <= 0) return { width: 0, height: 0 }
  if (!Number.isFinite(maxWidth) || maxWidth <= 0 || !Number.isFinite(maxHeight) || maxHeight <= 0) return { width: 0, height: 0 }
  const scale = Math.min(1, maxWidth / width, maxHeight / height)
  return {
    width: Math.min(maxWidth, width * scale),
    height: Math.min(maxHeight, height * scale),
  }
}

/** Fits `ratio` (`width / height`) tightly into `(maxWidth, maxHeight)`, matching Focus room fit. */
export function fitRatioToRoom(ratio: number, maxWidth: number, maxHeight: number): { width: number; height: number } {
  if (!Number.isFinite(ratio) || ratio <= 0) return { width: 0, height: 0 }
  if (!Number.isFinite(maxWidth) || maxWidth <= 0 || !Number.isFinite(maxHeight) || maxHeight <= 0) return { width: 0, height: 0 }
  const width = Math.min(maxWidth, maxHeight * ratio)
  const height = Math.min(maxHeight, width / ratio)
  return { width, height }
}

/**
 * Computes the dead-centered, aspect-bounded, full-room preview frame dimensions for a bottom-right corner drag.
 *
 * 1. Projects the dragged corner with its initial grab offset so there is zero jump on pointerdown.
 * 2. Computes symmetrical center-anchored extents `rawW = max(minExtent, 2 * (cornerX - centerX))` and
 *    `rawH = max(minExtent, 2 * (cornerY - centerY))`.
 * 3. Clamps the resulting aspect ratio `rawW / rawH` to `[minRatio, maxRatio]`.
 * 4. Fits `ratio` tightly into `(maxWidth, maxHeight)` (matching Focus room fit) so inward, diagonal,
 *    and ratio-clamped drags stay full-sized with zero shrink-and-pop on release.
 */
export function computeCenterFitResize(
  stage: Pick<FocusResizeStage, "centerX" | "centerY" | "top" | "maxWidth" | "maxHeight">,
  pointer: { clientX: number; clientY: number },
  grabOffset: { x: number; y: number },
  bounds: FocusResizeBounds,
): FocusResizeFrame {
  const minExtent = typeof bounds.minExtent === "number" && Number.isFinite(bounds.minExtent) && bounds.minExtent > 0 ? bounds.minExtent : DEFAULT_MIN_EXTENT
  const rawMin = typeof bounds.minRatio === "number" && Number.isFinite(bounds.minRatio) && bounds.minRatio > 0 ? bounds.minRatio : DEFAULT_MIN_RATIO
  const rawMax = typeof bounds.maxRatio === "number" && Number.isFinite(bounds.maxRatio) && bounds.maxRatio > 0 ? bounds.maxRatio : DEFAULT_MAX_RATIO
  const [minRatio, maxRatio] = rawMin <= rawMax ? [rawMin, rawMax] : [rawMax, rawMin]

  const cornerX = pointer.clientX + grabOffset.x
  const cornerY = pointer.clientY + grabOffset.y

  const rawW = Math.max(minExtent, 2 * (cornerX - stage.centerX))
  const rawH = Math.max(minExtent, stage.top === undefined ? 2 * (cornerY - stage.centerY) : cornerY - stage.top)

  const rawRatio = rawW / rawH
  const ratio = Number.isNaN(rawRatio)
    ? Math.max(minRatio, Math.min(maxRatio, 1))
    : Math.max(minRatio, Math.min(maxRatio, rawRatio))

  const fitted = fitRatioToRoom(ratio, stage.maxWidth, stage.maxHeight)
  return {
    width: fitted.width,
    height: fitted.height,
    ratio,
  }
}
