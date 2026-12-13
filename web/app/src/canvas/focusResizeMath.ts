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

/**
 * Computes the dead-centered, aspect-bounded, unclipped preview frame dimensions for a bottom-right corner drag.
 *
 * 1. Projects the dragged corner with its initial grab offset so there is zero jump on pointerdown.
 * 2. Computes symmetrical center-anchored extents `rawW = 2 * (cornerX - centerX)` and `rawH = 2 * (cornerY - centerY)`.
 * 3. Clamps the resulting aspect ratio to `[minRatio, maxRatio]`.
 * 4. Uniformly scales down to fit strictly inside `(maxWidth, maxHeight)` while preserving `ratio`.
 */
export function computeCenterFitResize(
  stage: Pick<FocusResizeStage, "centerX" | "centerY" | "maxWidth" | "maxHeight">,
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
  const rawH = Math.max(minExtent, 2 * (cornerY - stage.centerY))

  const boundedW = Math.min(rawW, rawH * maxRatio)
  const boundedH = Math.min(rawH, rawW / minRatio)
  const ratio = boundedW / boundedH

  const fitted = clampSizeToRoom(boundedW, boundedH, stage.maxWidth, stage.maxHeight)
  return {
    width: fitted.width,
    height: fitted.height,
    ratio,
  }
}
