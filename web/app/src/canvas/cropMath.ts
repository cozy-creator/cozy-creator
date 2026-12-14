/**
 * Pure geometry math for Focus-mode interactive image crop (`#4465` Phase 2).
 *
 * All crop rectangles live in normalized `[0, 1] × [0, 1]` source-image coordinates,
 * where `(0, 0)` is the top-left pixel and `(1, 1)` is the bottom-right pixel.
 */

export interface CropRect {
  x: number
  y: number
  w: number
  h: number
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

export interface ResizeCropOptions {
  srcW: number
  srcH: number
  /** Target pixel aspect ratio (`width / height`), or `null` / `undefined` for freeform crop. */
  targetAspect?: number | null
  minPixels?: number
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
  const { srcW, srcH, targetAspect = null, minPixels = MIN_CROP_PIXELS } = options
  const mins = minCropFraction(srcW, srcH, minPixels)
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
