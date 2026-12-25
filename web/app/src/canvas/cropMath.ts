/**
 * Pure geometry math for Focus-mode Dual-Box Edit Frame: interactive crop & outpaint (`#4465`).
 *
 * Box 1 (original image) occupies `[0, 1] × [0, 1]` in normalized source-image coordinates,
 * where `(0, 0)` is the top-left pixel and `(1, 1)` is the bottom-right pixel.
 * Box 2 (output frame) can stay strictly inside `[0, 1]^2` (instant lossless crop), extend outside
 * `[0, 1]^2` (outpaint), or overlap partially (combined crop + outpaint).
 */

export interface CropRect {
  x: number
  y: number
  w: number
  h: number
  /**
   * When `true` on an outpaint frame, keeps original image pixels strictly untouched inside the
   * frame (pure outpainting). Omitted or `false` allows editing across the expanded canvas.
   */
  preserve_interior?: boolean
}

export type CropHandle = "nw" | "n" | "ne" | "e" | "se" | "s" | "sw" | "w"

export type CropAspectPreset = "free" | "original" | "1:1" | "4:3" | "3:4" | "16:9" | "9:16"

export interface CropAspectOption {
  readonly id: CropAspectPreset
  readonly label: string
}

export const CROP_ASPECT_PRESETS: readonly CropAspectOption[] = [
  { id: "free", label: "Free" },
  { id: "original", label: "Original" },
  { id: "1:1", label: "1:1" },
  { id: "4:3", label: "4:3" },
  { id: "3:4", label: "3:4" },
  { id: "16:9", label: "16:9" },
  { id: "9:16", label: "9:16" },
] as const

export const IDENTITY_CROP: CropRect = { x: 0, y: 0, w: 1, h: 1 }

/** Minimum crop side in source pixels so crops never collapse into unusable slivers. */
export const MIN_CROP_PIXELS = 16

/** Maximum normalized width or height in UI outpaint mode (`4×` source image dimension). */
export const MAX_OUTPAINT_SPAN = 4

/** Tolerance used to distinguish pure crop from outpaint across Box 1's `[0, 1]^2` boundary. */
export const OUTPAINT_EPS = 1e-4

/** Minimum fraction of Box 1 that Box 2 must continue to overlap on each axis. */
export const MIN_OVERLAP_FRACTION = 0.05

export interface MinCropFraction {
  minW: number
  minH: number
}

export interface CropPixels {
  pxX: number
  pxY: number
  pxW: number
  pxH: number
}

export interface DualBoxViewport {
  /** Uniform scale applied to Box 1 and Box 2 so their union fits cleanly inside the stage. */
  scale: number
  /** Horizontal stage offset in fraction of frame width (`transform-origin: 0 0`). */
  tx: number
  /** Vertical stage offset in fraction of frame height (`transform-origin: 0 0`). */
  ty: number
  /** Union bounding box of Box 1 (`[0, 1]^2`) and Box 2 in Box 1 normalized coordinates. */
  union: CropRect
}

export interface ResizeCropOptions {
  srcW: number
  srcH: number
  /** Target pixel aspect ratio (`width / height`), or `null` / `undefined` for freeform crop. */
  targetAspect?: number | null
  minPixels?: number
  /** When `true`, allows dragging Box 2 outside `[0, 1] × [0, 1]` for outpaint / uncrop framing. */
  allowOutpaint?: boolean
  /** Maximum normalized width or height when `allowOutpaint` is `true` (default `MAX_OUTPAINT_SPAN`). */
  maxSpan?: number
}

const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value))

/** Minimum normalized width & height so the resulting crop is at least `minPixels × minPixels`. */
export function minCropFraction(srcW: number, srcH: number, minPixels = MIN_CROP_PIXELS): MinCropFraction {
  const floor = Math.max(1, minPixels)
  return {
    minW: srcW > 0 && Number.isFinite(srcW) ? Math.min(1, floor / srcW) : 0.01,
    minH: srcH > 0 && Number.isFinite(srcH) ? Math.min(1, floor / srcH) : 0.01,
  }
}

/** Resolves a named aspect preset to its target pixel aspect ratio (`width / height`), or `null` for Free. */
export function aspectRatioForPreset(preset: CropAspectPreset, srcW: number, srcH: number): number | null {
  switch (preset) {
    case "free":
      return null
    case "original":
      return srcW > 0 && srcH > 0 && Number.isFinite(srcW) && Number.isFinite(srcH) ? srcW / srcH : 1
    case "1:1":
      return 1
    case "4:3":
      return 4 / 3
    case "3:4":
      return 3 / 4
    case "16:9":
      return 16 / 9
    case "9:16":
      return 9 / 16
  }
}

/**
 * Clamps a crop rect inside `[0, 1] × [0, 1]` while enforcing minimum normalized dimensions.
 * `minFrac` may be a uniform fraction or per-axis `{ minW, minH }` from `minCropFraction(srcW, srcH)`.
 */
export function clampCropRect(rect: CropRect, minFrac: number | MinCropFraction = 0.01): CropRect {
  if (
    !Number.isFinite(rect.x) ||
    !Number.isFinite(rect.y) ||
    !Number.isFinite(rect.w) ||
    !Number.isFinite(rect.h)
  ) {
    return { ...IDENTITY_CROP }
  }
  const minW = clamp(typeof minFrac === "number" ? minFrac : minFrac.minW, 0, 1)
  const minH = clamp(typeof minFrac === "number" ? minFrac : minFrac.minH, 0, 1)
  const w = clamp(rect.w, minW, 1)
  const h = clamp(rect.h, minH, 1)
  const x = clamp(rect.x, 0, Math.max(0, 1 - w))
  const y = clamp(rect.y, 0, Math.max(0, 1 - h))
  return {
    x,
    y,
    w: Math.min(w, 1 - x),
    h: Math.min(h, 1 - y),
  }
}

/** Translates a crop rect by normalized `(dx, dy)` while preserving its exact size inside `[0, 1] × [0, 1]`. */
export function moveCropRect(startRect: CropRect, dx: number, dy: number): CropRect {
  const safe = clampCropRect(startRect, 0)
  const stepX = Number.isFinite(dx) ? dx : 0
  const stepY = Number.isFinite(dy) ? dy : 0
  return {
    x: clamp(safe.x + stepX, 0, Math.max(0, 1 - safe.w)),
    y: clamp(safe.y + stepY, 0, Math.max(0, 1 - safe.h)),
    w: safe.w,
    h: safe.h,
  }
}

/**
 * Fits a crop rect to a target pixel aspect ratio around its current center, staying inside `[0, 1] × [0, 1]`
 * and respecting the minimum pixel size guard. Returns the clamped rect unchanged for `null` (Free).
 */
export function fitCropToAspect(
  rect: CropRect,
  targetAspect: number | null,
  srcW: number,
  srcH: number,
  minPixels = MIN_CROP_PIXELS,
): CropRect {
  const mins = minCropFraction(srcW, srcH, minPixels)
  const safe = clampCropRect(rect, mins)
  if (targetAspect === null || !(targetAspect > 0) || !Number.isFinite(targetAspect)) {
    return safe
  }
  const srcAspect = srcW > 0 && srcH > 0 && Number.isFinite(srcW) && Number.isFinite(srcH) ? srcW / srcH : 1
  const normRatio = targetAspect / srcAspect
  const cx = safe.x + safe.w / 2
  const cy = safe.y + safe.h / 2

  let nextW: number
  let nextH: number
  if (isIdentityCrop(safe)) {
    if (normRatio >= 1) {
      nextW = 1
      nextH = 1 / normRatio
    } else {
      nextH = 1
      nextW = normRatio
    }
  } else {
    const area = Math.max(safe.w * safe.h, mins.minW * mins.minH)
    nextW = Math.sqrt(area * normRatio)
    nextH = nextW / normRatio
  }

  const minScale = Math.max(mins.minW / nextW, mins.minH / nextH)
  if (minScale > 1) {
    nextW *= minScale
    nextH *= minScale
  }
  const maxScale = Math.min(1 / nextW, 1 / nextH)
  if (maxScale < 1) {
    nextW *= maxScale
    nextH *= maxScale
  }

  // Final guard if a tiny source image cannot satisfy both minPixels and exact targetAspect simultaneously.
  if (nextW < mins.minW || nextH < mins.minH) {
    return clampCropRect(
      {
        x: cx - nextW / 2,
        y: cy - nextH / 2,
        w: nextW,
        h: nextH,
      },
      mins,
    )
  }

  const x = clamp(cx - nextW / 2, 0, Math.max(0, 1 - nextW))
  const y = clamp(cy - nextH / 2, 0, Math.max(0, 1 - nextH))
  return { x, y, w: nextW, h: nextH }
}

/**
 * Computes the next crop rect when dragging any of the 8 edge/corner handles from `startRect`
 * by normalized `(dx, dy)`. Opposite anchor edges/corners stay pinned without jumping.
 */
export function resizeCropRect(
  startRect: CropRect,
  handle: CropHandle,
  dx: number,
  dy: number,
  options: ResizeCropOptions,
): CropRect {
  const {
    srcW,
    srcH,
    targetAspect = null,
    minPixels = MIN_CROP_PIXELS,
    allowOutpaint = false,
    maxSpan = MAX_OUTPAINT_SPAN,
  } = options
  const mins = minCropFraction(srcW, srcH, minPixels)
  if (allowOutpaint) {
    return resizeEditFrameRect(startRect, handle, dx, dy, {
      srcW,
      srcH,
      targetAspect,
      mins,
      maxSpan: Number.isFinite(maxSpan) && maxSpan >= 1 ? maxSpan : MAX_OUTPAINT_SPAN,
    })
  }
  const safe = clampCropRect(startRect, mins)
  const stepX = Number.isFinite(dx) ? dx : 0
  const stepY = Number.isFinite(dy) ? dy : 0

  const left = safe.x
  const right = safe.x + safe.w
  const top = safe.y
  const bottom = safe.y + safe.h
  const cx = (left + right) / 2
  const cy = (top + bottom) / 2

  // Freeform resize: each active axis moves independently while the opposite edge stays pinned.
  if (targetAspect === null || !(targetAspect > 0) || !Number.isFinite(targetAspect)) {
    let nextX = left
    let nextW = safe.w
    let nextY = top
    let nextH = safe.h

    if (handle.includes("w")) {
      const nextLeft = clamp(left + stepX, 0, right - mins.minW)
      nextX = nextLeft
      nextW = right - nextLeft
    } else if (handle.includes("e")) {
      const nextRight = clamp(right + stepX, left + mins.minW, 1)
      nextX = left
      nextW = nextRight - left
    }

    if (handle.includes("n")) {
      const nextTop = clamp(top + stepY, 0, bottom - mins.minH)
      nextY = nextTop
      nextH = bottom - nextTop
    } else if (handle.includes("s")) {
      const nextBottom = clamp(bottom + stepY, top + mins.minH, 1)
      nextY = top
      nextH = nextBottom - top
    }

    return clampCropRect({ x: nextX, y: nextY, w: nextW, h: nextH }, mins)
  }

  // Aspect-locked resize: account for source image pixel aspect ratio so pixelW / pixelH === targetAspect.
  const validSrcW = srcW > 0 && Number.isFinite(srcW) ? srcW : 1
  const validSrcH = srcH > 0 && Number.isFinite(srcH) ? srcH : 1
  const srcAspect = validSrcW / validSrcH
  const normRatio = targetAspect / srcAspect
  const effMinW = Math.max(mins.minW, mins.minH * normRatio)
  const effMinH = effMinW / normRatio

  // Corner handles: opposite corner stays pinned; project dragged extent smoothly onto pixel aspect ray.
  if (handle.length === 2) {
    const sx = handle.includes("e") ? 1 : -1
    const sy = handle.includes("s") ? 1 : -1
    const anchorX = sx > 0 ? left : right
    const anchorY = sy > 0 ? top : bottom

    const maxW = sx > 0 ? 1 - anchorX : anchorX
    const maxH = sy > 0 ? 1 - anchorY : anchorY
    const boundW = Math.min(maxW, maxH * normRatio)

    const rawW = safe.w + sx * stepX
    const rawH = safe.h + sy * stepY
    const pxW = rawW * validSrcW
    const pxH = rawH * validSrcH
    const projectedH = (pxW * targetAspect + pxH) / ((targetAspect * targetAspect + 1) * validSrcH)
    const projectedW = projectedH * normRatio

    const nextW = clamp(projectedW, Math.min(effMinW, boundW), boundW)
    const nextH = nextW / normRatio
    const nextX = sx > 0 ? anchorX : anchorX - nextW
    const nextY = sy > 0 ? anchorY : anchorY - nextH
    return {
      x: clamp(nextX, 0, Math.max(0, 1 - nextW)),
      y: clamp(nextY, 0, Math.max(0, 1 - nextH)),
      w: nextW,
      h: nextH,
    }
  }

  // Edge handles: opposite edge stays pinned; perpendicular axis expands/contracts around its center.
  if (handle === "n" || handle === "s") {
    const anchorY = handle === "s" ? top : bottom
    const maxH = handle === "s" ? 1 - anchorY : anchorY
    const boundH = Math.min(maxH, 1 / normRatio)
    const rawH = handle === "s" ? safe.h + stepY : safe.h - stepY
    const nextH = clamp(rawH, Math.min(effMinH, boundH), boundH)
    const nextW = nextH * normRatio
    const nextX = clamp(cx - nextW / 2, 0, Math.max(0, 1 - nextW))
    const nextY = handle === "s" ? anchorY : anchorY - nextH
    return {
      x: nextX,
      y: clamp(nextY, 0, Math.max(0, 1 - nextH)),
      w: nextW,
      h: nextH,
    }
  }

  // "e" or "w"
  const anchorX = handle === "e" ? left : right
  const maxW = handle === "e" ? 1 - anchorX : anchorX
  const boundW = Math.min(maxW, normRatio)
  const rawW = handle === "e" ? safe.w + stepX : safe.w - stepX
  const nextW = clamp(rawW, Math.min(effMinW, boundW), boundW)
  const nextH = nextW / normRatio
  const nextX = handle === "e" ? anchorX : anchorX - nextW
  const nextY = clamp(cy - nextH / 2, 0, Math.max(0, 1 - nextH))
  return {
    x: clamp(nextX, 0, Math.max(0, 1 - nextW)),
    y: nextY,
    w: nextW,
    h: nextH,
  }
}

/** Converts a normalized crop rect into integer pixel coordinates and dimensions for UI readout. */
export function cropPixels(rect: CropRect, srcW: number, srcH: number): CropPixels {
  const w = Number.isFinite(srcW) ? Math.max(0, Math.round(srcW)) : 0
  const h = Number.isFinite(srcH) ? Math.max(0, Math.round(srcH)) : 0
  if (w <= 0 || h <= 0) return { pxX: 0, pxY: 0, pxW: 0, pxH: 0 }
  const safe = clampCropRect(rect, 0)
  const pxX = clamp(Math.round(safe.x * w), 0, Math.max(0, w - 1))
  const pxY = clamp(Math.round(safe.y * h), 0, Math.max(0, h - 1))
  const pxW = clamp(Math.round(safe.w * w), 1, Math.max(1, w - pxX))
  const pxH = clamp(Math.round(safe.h * h), 1, Math.max(1, h - pxY))
  return { pxX, pxY, pxW, pxH }
}

/** True when the crop rect covers the entire image with no meaningful change. */
export function isIdentityCrop(rect: CropRect, eps = 1e-4): boolean {
  return (
    Math.abs(rect.x) <= eps &&
    Math.abs(rect.y) <= eps &&
    Math.abs(rect.w - 1) <= eps &&
    Math.abs(rect.h - 1) <= eps
  )
}

/** True when any edge of Box 2 extends outside Box 1 (`[0, 1] × [0, 1]`), requiring outpainting. */
export function isOutpaintRect(rect: CropRect, eps = OUTPAINT_EPS): boolean {
  return rect.x < -eps || rect.y < -eps || rect.x + rect.w > 1 + eps || rect.y + rect.h > 1 + eps
}

/** True when Box 2 is strictly inside Box 1 and smaller than the full image (instant lossless crop). */
export function isPureCropRect(rect: CropRect, eps = OUTPAINT_EPS): boolean {
  return !isIdentityCrop(rect, eps) && !isOutpaintRect(rect, eps)
}

/** Exact output pixel aspect ratio (`(w * srcW) / (h * srcH)`) for Box 2. */
export function framePixelAspect(rect: CropRect, srcW: number, srcH: number): number {
  if (
    !(srcW > 0) ||
    !(srcH > 0) ||
    !Number.isFinite(srcW) ||
    !Number.isFinite(srcH) ||
    !(rect.w > 0) ||
    !(rect.h > 0) ||
    !Number.isFinite(rect.w) ||
    !Number.isFinite(rect.h)
  ) {
    return 1
  }
  return (rect.w * srcW) / (rect.h * srcH)
}

/** Converts a normalized Box 2 rect (crop or outpaint) into integer output pixel coordinates & size. */
export function framePixels(rect: CropRect, srcW: number, srcH: number): CropPixels {
  const w = Number.isFinite(srcW) ? Math.max(0, Math.round(srcW)) : 0
  const h = Number.isFinite(srcH) ? Math.max(0, Math.round(srcH)) : 0
  if (w <= 0 || h <= 0) return { pxX: 0, pxY: 0, pxW: 0, pxH: 0 }
  if (!isOutpaintRect(rect)) return cropPixels(rect, w, h)
  const safe = clampEditFrame(rect, 0)
  return {
    pxX: Math.round(safe.x * w),
    pxY: Math.round(safe.y * h),
    pxW: Math.max(1, Math.round(safe.w * w)),
    pxH: Math.max(1, Math.round(safe.h * h)),
  }
}

/** Parses and validates a saved `edit_frame` JSON value, returning `null` if unset or invalid. */
export function parseEditFrame(value: unknown, maxSpan = 8): CropRect | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null
  const obj = value as Record<string, unknown>
  const x = typeof obj.x === "number" ? obj.x : Number.NaN
  const y = typeof obj.y === "number" ? obj.y : Number.NaN
  const w = typeof obj.w === "number" ? obj.w : Number.NaN
  const h = typeof obj.h === "number" ? obj.h : Number.NaN
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(w) || !Number.isFinite(h)) return null
  if (w <= 0 || h <= 0 || w > maxSpan || h > maxSpan) return null
  const ox = Math.min(x + w, 1) - Math.max(x, 0)
  const oy = Math.min(y + h, 1) - Math.max(y, 0)
  if (ox <= 1e-6 || oy <= 1e-6) return null
  const rect: CropRect = { x, y, w, h }
  if (typeof obj.preserve_interior === "boolean" && isOutpaintRect(rect)) {
    rect.preserve_interior = obj.preserve_interior
  }
  return rect
}

/**
 * Resolves the initial `Lock interior` state when opening Dual-Box framing:
 * - Reopening an already-saved outpaint frame restores its saved lock state (omitted means unlocked).
 * - Fresh framing or reopening a pure crop uses the workflow's `defaultPreserveInterior`.
 */
export function resolveInitialPreserveInterior(
  initialRect: CropRect | null | undefined,
  defaultPreserveInterior = false,
): boolean {
  if (initialRect && isOutpaintRect(initialRect)) {
    return Boolean(initialRect.preserve_interior)
  }
  return Boolean(defaultPreserveInterior)
}

/**
 * Clamps a Dual-Box EditFrame so dimensions stay in `[minFrac, maxSpan]` and Box 2 always keeps a
 * strictly positive overlap with Box 1 (`[0, 1] × [0, 1]`).
 */
export function clampEditFrame(
  rect: CropRect,
  minFrac: number | MinCropFraction = 0.01,
  maxSpan = MAX_OUTPAINT_SPAN,
): CropRect {
  if (
    !Number.isFinite(rect.x) ||
    !Number.isFinite(rect.y) ||
    !Number.isFinite(rect.w) ||
    !Number.isFinite(rect.h)
  ) {
    return { ...IDENTITY_CROP }
  }
  const span = Number.isFinite(maxSpan) && maxSpan >= 1 ? maxSpan : MAX_OUTPAINT_SPAN
  const minW = clamp(typeof minFrac === "number" ? minFrac : minFrac.minW, 0, 1)
  const minH = clamp(typeof minFrac === "number" ? minFrac : minFrac.minH, 0, 1)
  const w = clamp(rect.w, minW, span)
  const h = clamp(rect.h, minH, span)
  const minOvX = Math.min(Math.max(minW, MIN_OVERLAP_FRACTION), w, 1)
  const minOvY = Math.min(Math.max(minH, MIN_OVERLAP_FRACTION), h, 1)
  const x = clamp(rect.x, minOvX - w, 1 - minOvX)
  const y = clamp(rect.y, minOvY - h, 1 - minOvY)
  return { x, y, w, h }
}

/** Translates Box 2 by normalized `(dx, dy)` preserving exact size and positive overlap with Box 1. */
export function moveEditFrame(
  startRect: CropRect,
  dx: number,
  dy: number,
  minFrac: number | MinCropFraction = 0,
  maxSpan = MAX_OUTPAINT_SPAN,
): CropRect {
  const safe = clampEditFrame(startRect, minFrac, maxSpan)
  const stepX = Number.isFinite(dx) ? dx : 0
  const stepY = Number.isFinite(dy) ? dy : 0
  return clampEditFrame({ x: safe.x + stepX, y: safe.y + stepY, w: safe.w, h: safe.h }, minFrac, maxSpan)
}

/**
 * Moves Box 1 (the original image `[0, 1]^2`) by normalized `(dx, dy)` inside the larger output
 * canvas Box 2 (`startRect`). In Box 1-normalized `edit_frame` coordinates this shifts Box 2 by
 * `(-dx, -dy)` while preserving exact canvas size and positive overlap with Box 1.
 */
export function moveSourceInEditFrame(
  startRect: CropRect,
  dx: number,
  dy: number,
  minFrac: number | MinCropFraction = 0,
  maxSpan = MAX_OUTPAINT_SPAN,
): CropRect {
  const stepX = Number.isFinite(dx) ? dx : 0
  const stepY = Number.isFinite(dy) ? dy : 0
  return moveEditFrame(startRect, -stepX, -stepY, minFrac, maxSpan)
}

export interface SnappedSourceMove {
  rect: CropRect
  centerX: boolean
  centerY: boolean
  edgeX: boolean
  edgeY: boolean
}

/**
 * Snaps a source-reposition drag cleanly to Box 2's horizontal/vertical centerlines and flush
 * inner edges (when Box 2 covers Box 1 on that axis) within the given normalized snap radii.
 */
export function snapSourceMoveInEditFrame(
  rect: CropRect,
  snapRadiusX: number,
  snapRadiusY: number,
): SnappedSourceMove {
  const rx = Number.isFinite(snapRadiusX) && snapRadiusX > 0 ? snapRadiusX : 0
  const ry = Number.isFinite(snapRadiusY) && snapRadiusY > 0 ? snapRadiusY : 0

  let x = rect.x
  let centerX = false
  let edgeX = false
  const centeredX = 0.5 - rect.w / 2
  if (Math.abs(x - centeredX) <= rx) {
    x = centeredX
    centerX = true
  } else if (rect.w >= 1 - OUTPAINT_EPS) {
    const flushLeft = 0
    const flushRight = 1 - rect.w
    if (Math.abs(x - flushLeft) <= rx) {
      x = flushLeft
      edgeX = true
    } else if (Math.abs(x - flushRight) <= rx) {
      x = flushRight
      edgeX = true
    }
  }

  let y = rect.y
  let centerY = false
  let edgeY = false
  const centeredY = 0.5 - rect.h / 2
  if (Math.abs(y - centeredY) <= ry) {
    y = centeredY
    centerY = true
  } else if (rect.h >= 1 - OUTPAINT_EPS) {
    const flushTop = 0
    const flushBottom = 1 - rect.h
    if (Math.abs(y - flushTop) <= ry) {
      y = flushTop
      edgeY = true
    } else if (Math.abs(y - flushBottom) <= ry) {
      y = flushBottom
      edgeY = true
    }
  }

  return {
    rect: { x, y, w: rect.w, h: rect.h },
    centerX,
    centerY,
    edgeX,
    edgeY,
  }
}

/** Reports whether Box 1 (`[0, 1]^2`) is centered horizontally and/or vertically inside Box 2. */
export function isEditFrameCentered(rect: CropRect, eps = 1e-3): { centerX: boolean; centerY: boolean } {
  const cx = rect.x + rect.w / 2
  const cy = rect.y + rect.h / 2
  return {
    centerX: Math.abs(cx - 0.5) <= eps,
    centerY: Math.abs(cy - 0.5) <= eps,
  }
}

/** Computes exact pixel offset of Box 1 inside Box 2 and outpaint margins around Box 1. */
export function outpaintMarginPixels(
  rect: CropRect,
  srcW: number,
  srcH: number,
): { offsetX: number; offsetY: number; left: number; top: number; right: number; bottom: number; centered: boolean } {
  const w = Number.isFinite(srcW) ? Math.max(0, Math.round(srcW)) : 0
  const h = Number.isFinite(srcH) ? Math.max(0, Math.round(srcH)) : 0
  const offsetX = Math.round(-rect.x * w)
  const offsetY = Math.round(-rect.y * h)
  const { centerX, centerY } = isEditFrameCentered(rect, 2e-3)
  return {
    offsetX,
    offsetY,
    left: Math.max(0, offsetX),
    top: Math.max(0, offsetY),
    right: Math.max(0, Math.round((rect.x + rect.w - 1) * w)),
    bottom: Math.max(0, Math.round((rect.y + rect.h - 1) * h)),
    centered: centerX && centerY,
  }
}

/**
 * Expands Box 2 symmetrically around Box 1's center (`(0.5, 0.5)`) by `scale` (e.g. `1.5×`, `2×`)
 * relative to the minimal contain frame for `targetAspect` (or Box 1's aspect when `null`).
 */
export function expandEditFrameScale(
  rect: CropRect,
  scale: number,
  targetAspect: number | null,
  srcW: number,
  srcH: number,
  minPixels = MIN_CROP_PIXELS,
  maxSpan = MAX_OUTPAINT_SPAN,
): CropRect {
  const mins = minCropFraction(srcW, srcH, minPixels)
  const span = Number.isFinite(maxSpan) && maxSpan >= 1 ? maxSpan : MAX_OUTPAINT_SPAN
  const factor = Number.isFinite(scale) && scale > 0 ? scale : 1
  const resolvedAspect =
    targetAspect !== null && targetAspect > 0 && Number.isFinite(targetAspect)
      ? targetAspect
      : isOutpaintRect(rect)
        ? framePixelAspect(rect, srcW, srcH)
        : null
  const base =
    resolvedAspect !== null
      ? fitEditFrameToAspect(IDENTITY_CROP, resolvedAspect, srcW, srcH, "outpaint", minPixels, span)
      : { ...IDENTITY_CROP }
  let nextW = base.w * factor
  let nextH = base.h * factor
  const cap = Math.min(span / nextW, span / nextH)
  if (cap < 1) {
    nextW *= cap
    nextH *= cap
  }
  return clampEditFrame(
    {
      x: 0.5 - nextW / 2,
      y: 0.5 - nextH / 2,
      w: nextW,
      h: nextH,
    },
    mins,
    span,
  )
}

/**
 * Computes a stage viewport that keeps Box 2 visually pinned at its `pointerDown` stage position
 * while Box 1 moves smoothly beneath/inside it during a `"move-source"` drag.
 */
export function anchoredMoveViewport(
  startViewport: DualBoxViewport,
  startRect: CropRect,
  nextRect: CropRect,
): DualBoxViewport {
  return {
    ...startViewport,
    tx: startViewport.tx + (startRect.x - nextRect.x) * startViewport.scale,
    ty: startViewport.ty + (startRect.y - nextRect.y) * startViewport.scale,
  }
}

/**
 * Fits Box 2 to `targetAspect` in either `"crop"` mode (staying inside `[0, 1]^2`) or `"outpaint"`
 * mode (expanding outward around the current center so the full Box 1 `[0, 1]^2` is contained
 * without cropping off original image pixels).
 */
export function fitEditFrameToAspect(
  rect: CropRect,
  targetAspect: number | null,
  srcW: number,
  srcH: number,
  mode: "crop" | "outpaint" = "crop",
  minPixels = MIN_CROP_PIXELS,
  maxSpan = MAX_OUTPAINT_SPAN,
): CropRect {
  if (mode === "crop") {
    return fitCropToAspect(rect, targetAspect, srcW, srcH, minPixels)
  }
  const mins = minCropFraction(srcW, srcH, minPixels)
  const safe = clampEditFrame(rect, mins, maxSpan)
  if (targetAspect === null || !(targetAspect > 0) || !Number.isFinite(targetAspect)) {
    return safe
  }
  const srcAspect = srcW > 0 && srcH > 0 && Number.isFinite(srcW) && Number.isFinite(srcH) ? srcW / srcH : 1
  const normRatio = targetAspect / srcAspect
  const span = Number.isFinite(maxSpan) && maxSpan >= 1 ? maxSpan : MAX_OUTPAINT_SPAN

  // Expand around Box 1's center so the entire source image fits inside Box 2 uncropped.
  let nextW: number
  let nextH: number
  if (normRatio >= 1) {
    nextH = 1
    nextW = normRatio
  } else {
    nextW = 1
    nextH = 1 / normRatio
  }
  // If already outpainting with matching or larger scale, preserve center while capping to maxSpan.
  const maxScale = Math.min(span / nextW, span / nextH)
  if (maxScale < 1) {
    nextW *= maxScale
    nextH *= maxScale
  }
  const cx = !isOutpaintRect(safe)
    ? 0.5
    : nextW >= 1
      ? clamp(safe.x + safe.w / 2, 1 - nextW / 2, nextW / 2)
      : 0.5
  const cy = !isOutpaintRect(safe)
    ? 0.5
    : nextH >= 1
      ? clamp(safe.y + safe.h / 2, 1 - nextH / 2, nextH / 2)
      : 0.5
  return clampEditFrame(
    {
      x: cx - nextW / 2,
      y: cy - nextH / 2,
      w: nextW,
      h: nextH,
    },
    mins,
    span,
  )
}

function resizeEditFrameRect(
  startRect: CropRect,
  handle: CropHandle,
  dx: number,
  dy: number,
  opts: {
    srcW: number
    srcH: number
    targetAspect: number | null
    mins: MinCropFraction
    maxSpan: number
  },
): CropRect {
  const { srcW, srcH, targetAspect, mins, maxSpan } = opts
  const safe = clampEditFrame(startRect, mins, maxSpan)
  const stepX = Number.isFinite(dx) ? dx : 0
  const stepY = Number.isFinite(dy) ? dy : 0

  const left = safe.x
  const right = safe.x + safe.w
  const top = safe.y
  const bottom = safe.y + safe.h
  const cx = (left + right) / 2
  const cy = (top + bottom) / 2
  const minOvX = Math.min(Math.max(mins.minW, MIN_OVERLAP_FRACTION), 1)
  const minOvY = Math.min(Math.max(mins.minH, MIN_OVERLAP_FRACTION), 1)

  if (targetAspect === null || !(targetAspect > 0) || !Number.isFinite(targetAspect)) {
    let nextX = left
    let nextW = safe.w
    let nextY = top
    let nextH = safe.h

    if (handle.includes("w")) {
      const maxLeft = Math.min(right - mins.minW, 1 - Math.min(minOvX, right))
      const nextLeft = clamp(left + stepX, right - maxSpan, maxLeft)
      nextX = nextLeft
      nextW = right - nextLeft
    } else if (handle.includes("e")) {
      const minRight = Math.max(left + mins.minW, Math.min(minOvX, 1 - left))
      const nextRight = clamp(right + stepX, minRight, left + maxSpan)
      nextX = left
      nextW = nextRight - left
    }

    if (handle.includes("n")) {
      const maxTop = Math.min(bottom - mins.minH, 1 - Math.min(minOvY, bottom))
      const nextTop = clamp(top + stepY, bottom - maxSpan, maxTop)
      nextY = nextTop
      nextH = bottom - nextTop
    } else if (handle.includes("s")) {
      const minBottom = Math.max(top + mins.minH, Math.min(minOvY, 1 - top))
      const nextBottom = clamp(bottom + stepY, minBottom, top + maxSpan)
      nextY = top
      nextH = nextBottom - top
    }

    return clampEditFrame({ x: nextX, y: nextY, w: nextW, h: nextH }, mins, maxSpan)
  }

  const validSrcW = srcW > 0 && Number.isFinite(srcW) ? srcW : 1
  const validSrcH = srcH > 0 && Number.isFinite(srcH) ? srcH : 1
  const srcAspect = validSrcW / validSrcH
  const normRatio = targetAspect / srcAspect
  const effMinW = Math.max(mins.minW, mins.minH * normRatio)
  const effMinH = effMinW / normRatio
  const boundW = Math.min(maxSpan, maxSpan * normRatio)
  const boundH = boundW / normRatio

  if (handle.length === 2) {
    const sx = handle.includes("e") ? 1 : -1
    const sy = handle.includes("s") ? 1 : -1
    const anchorX = sx > 0 ? left : right
    const anchorY = sy > 0 ? top : bottom

    const ovMinW = sx > 0 ? Math.max(0, minOvX - anchorX) : Math.max(0, anchorX - (1 - minOvX))
    const ovMinH = sy > 0 ? Math.max(0, minOvY - anchorY) : Math.max(0, anchorY - (1 - minOvY))
    const minW = Math.max(effMinW, ovMinW, ovMinH * normRatio)

    const rawW = safe.w + sx * stepX
    const rawH = safe.h + sy * stepY
    const pxW = rawW * validSrcW
    const pxH = rawH * validSrcH
    const projectedH = (pxW * targetAspect + pxH) / ((targetAspect * targetAspect + 1) * validSrcH)
    const projectedW = projectedH * normRatio

    const nextW = clamp(projectedW, Math.min(minW, boundW), boundW)
    const nextH = nextW / normRatio
    const nextX = sx > 0 ? anchorX : anchorX - nextW
    const nextY = sy > 0 ? anchorY : anchorY - nextH
    return { x: nextX, y: nextY, w: nextW, h: nextH }
  }

  if (handle === "n" || handle === "s") {
    const anchorY = handle === "s" ? top : bottom
    const ovMinH = handle === "s" ? Math.max(0, minOvY - anchorY) : Math.max(0, anchorY - (1 - minOvY))
    const minH = Math.max(effMinH, ovMinH)
    const rawH = handle === "s" ? safe.h + stepY : safe.h - stepY
    const nextH = clamp(rawH, Math.min(minH, boundH), boundH)
    const nextW = nextH * normRatio
    const ovX = Math.min(minOvX, nextW, 1)
    const nextX = clamp(cx - nextW / 2, ovX - nextW, 1 - ovX)
    const nextY = handle === "s" ? anchorY : anchorY - nextH
    return { x: nextX, y: nextY, w: nextW, h: nextH }
  }

  // "e" or "w"
  const anchorX = handle === "e" ? left : right
  const ovMinW = handle === "e" ? Math.max(0, minOvX - anchorX) : Math.max(0, anchorX - (1 - minOvX))
  const minW = Math.max(effMinW, ovMinW)
  const rawW = handle === "e" ? safe.w + stepX : safe.w - stepX
  const nextW = clamp(rawW, Math.min(minW, boundW), boundW)
  const nextH = nextW / normRatio
  const nextX = handle === "e" ? anchorX : anchorX - nextW
  const ovY = Math.min(minOvY, nextH, 1)
  const nextY = clamp(cy - nextH / 2, ovY - nextH, 1 - ovY)
  return { x: nextX, y: nextY, w: nextW, h: nextH }
}

/**
 * Computes the uniform scale & translation mapping Box 1 (`[0, 1]^2`) and Box 2 (`rect`) cleanly
 * into the `[0, 1] × [0, 1]` Focus stage with ZERO aspect distortion.
 */
export function computeDualBoxViewport(rect: CropRect, padFraction = 0): DualBoxViewport {
  const safePad = Number.isFinite(padFraction) ? clamp(padFraction, 0, 0.35) : 0
  const minX = Math.min(0, Number.isFinite(rect.x) ? rect.x : 0)
  const minY = Math.min(0, Number.isFinite(rect.y) ? rect.y : 0)
  const maxX = Math.max(1, Number.isFinite(rect.x + rect.w) ? rect.x + rect.w : 1)
  const maxY = Math.max(1, Number.isFinite(rect.y + rect.h) ? rect.y + rect.h : 1)
  const unionW = Math.max(1, maxX - minX)
  const unionH = Math.max(1, maxY - minY)
  const avail = 1 - 2 * safePad
  const scale = Math.min(avail / unionW, avail / unionH)
  const unionCx = (minX + maxX) / 2
  const unionCy = (minY + maxY) / 2
  return {
    scale,
    tx: 0.5 - unionCx * scale,
    ty: 0.5 - unionCy * scale,
    union: { x: minX, y: minY, w: unionW, h: unionH },
  }
}

/** Maps a Box-1-normalized rectangle into stage `[0, 1] × [0, 1]` coordinates under `viewport`. */
export function toStageRect(rect: CropRect, viewport: DualBoxViewport): CropRect {
  return {
    x: viewport.tx + rect.x * viewport.scale,
    y: viewport.ty + rect.y * viewport.scale,
    w: rect.w * viewport.scale,
    h: rect.h * viewport.scale,
  }
}

/**
 * Computes up to 4 non-overlapping dimmed scrim rectangles covering `Box 1 \ Box 2`
 * (the cropped-out portion of the original image) in Box 1 normalized coordinates.
 */
export function computeCropScrims(rect: CropRect): CropRect[] {
  const ovLeft = clamp(rect.x, 0, 1)
  const ovTop = clamp(rect.y, 0, 1)
  const ovRight = clamp(rect.x + rect.w, 0, 1)
  const ovBottom = clamp(rect.y + rect.h, 0, 1)
  const ovH = Math.max(0, ovBottom - ovTop)
  const scrims: CropRect[] = []
  if (ovTop > 1e-6) scrims.push({ x: 0, y: 0, w: 1, h: ovTop })
  if (1 - ovBottom > 1e-6) scrims.push({ x: 0, y: ovBottom, w: 1, h: 1 - ovBottom })
  if (ovLeft > 1e-6 && ovH > 1e-6) scrims.push({ x: 0, y: ovTop, w: ovLeft, h: ovH })
  if (1 - ovRight > 1e-6 && ovH > 1e-6) scrims.push({ x: ovRight, y: ovTop, w: 1 - ovRight, h: ovH })
  return scrims
}

/**
 * Computes up to 4 non-overlapping outpaint margin rectangles covering `Box 2 \ Box 1`
 * (regions extending outside the original image) in Box 1 normalized coordinates.
 */
export function computeOutpaintStrips(rect: CropRect): CropRect[] {
  const x0 = rect.x
  const y0 = rect.y
  const x1 = rect.x + rect.w
  const y1 = rect.y + rect.h
  const ovTop = clamp(y0, 0, 1)
  const ovBottom = clamp(y1, 0, 1)
  const ovH = Math.max(0, ovBottom - ovTop)
  const strips: CropRect[] = []
  if (y0 < -1e-6) strips.push({ x: x0, y: y0, w: rect.w, h: Math.min(0, y1) - y0 })
  if (y1 > 1 + 1e-6) {
    const startY = Math.max(1, y0)
    strips.push({ x: x0, y: startY, w: rect.w, h: y1 - startY })
  }
  if (x0 < -1e-6 && ovH > 1e-6) strips.push({ x: x0, y: ovTop, w: Math.min(0, x1) - x0, h: ovH })
  if (x1 > 1 + 1e-6 && ovH > 1e-6) {
    const startX = Math.max(1, x0)
    strips.push({ x: startX, y: ovTop, w: x1 - startX, h: ovH })
  }
  return strips
}
