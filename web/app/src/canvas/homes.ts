import type { Card } from "../api/calcifer"
import type { Box } from "./graph"

// Centralized 2D grid placement for boxes without explicit canvas positions (cl-1418; supersedes cl-1319).
// Both batch placement (`cozy apply`, drops, multi-file picks) and sequential one-by-one programmatic placement
// expand outward into a balanced ~16:9 2D grid rather than stacking infinitely in 1–2 columns.

/** Horizontal gap between columns of placed boxes. */
export const GAP_X = 64
/** Vertical gap under each box's laid height (which already includes its under-card room). */
export const GAP_Y = 16
/** Target aspect ratio (width / height) for balanced 2D grid expansion. */
const SCREEN = 16 / 9
const EPS = 1e-6
/** Maximum distance between neighboring cards to still be treated as part of the same local grid cluster. */
const CLUSTER_LINK_MARGIN = 256

export interface Size {
  w: number
  h: number
}

export interface TileGaps {
  gapX?: number
  gapY?: number
}

type Point = { x: number; y: number }

/** Symmetric distance of an aspect ratio (`w / h`) from `SCREEN` (16:9). */
const offScreen = (shape: number) => Math.abs(Math.log(Math.max(shape, EPS) / SCREEN))

/** Whether `a` and `b` come strictly closer than `(GAP_X, GAP_Y)`. Exact gap separation is clear. */
function overlaps(a: Box, b: Box): boolean {
  return (
    a.x < b.x + b.w + GAP_X - EPS &&
    b.x < a.x + a.w + GAP_X - EPS &&
    a.y < b.y + b.h + GAP_Y - EPS &&
    b.y < a.y + a.h + GAP_Y - EPS
  )
}

/** Whether `a` and `b` overlap as plain rectangles (no gap). */
function intersects(a: Box, b: Box): boolean {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h
}

/** Whether `a` and `b` are close enough to belong to the same local grid cluster. */
function nearBoxes(a: Box, b: Box): boolean {
  return (
    a.x < b.x + b.w + CLUSTER_LINK_MARGIN &&
    b.x < a.x + a.w + CLUSTER_LINK_MARGIN &&
    a.y < b.y + b.h + CLUSTER_LINK_MARGIN &&
    b.y < a.y + a.h + CLUSTER_LINK_MARGIN
  )
}

/**
 * Connected cluster(s) of `placed` boxes reachable from any box currently intersecting viewport `on`.
 * Empty when `on` shows blank canvas (e.g. the user panned far away from existing boxes).
 */
function clusterInView(on: Box, placed: Box[]): Box[] {
  const included = new Set<number>()
  const queue: number[] = []
  for (let i = 0; i < placed.length; i++) {
    if (intersects(on, placed[i])) {
      included.add(i)
      queue.push(i)
    }
  }
  while (queue.length) {
    const idx = queue.shift()!
    const cur = placed[idx]
    for (let j = 0; j < placed.length; j++) {
      if (included.has(j)) continue
      if (nearBoxes(cur, placed[j])) {
        included.add(j)
        queue.push(j)
      }
    }
  }
  return [...included].map((i) => placed[i])
}

/** `sizes` laid out in `columns`, row by row from `(0, 0)`: each column as wide as its widest box, each row as tall as its tallest. */
function inColumns(sizes: Size[], columns: number, gapX: number, gapY: number): { at: Point[]; w: number; h: number } {
  const widths: number[] = []
  const heights: number[] = []
  sizes.forEach(({ w, h }, i) => {
    const col = i % columns
    const row = Math.floor(i / columns)
    widths[col] = Math.max(widths[col] ?? 0, w)
    heights[row] = Math.max(heights[row] ?? 0, h)
  })
  const lefts = [0]
  for (const w of widths) lefts.push(lefts[lefts.length - 1] + w + gapX)
  const tops = [0]
  for (const h of heights) tops.push(tops[tops.length - 1] + h + gapY)
  return {
    at: sizes.map((_, i) => ({ x: lefts[i % columns], y: tops[Math.floor(i / columns)] })),
    w: lefts[lefts.length - 1] - gapX,
    h: tops[tops.length - 1] - gapY,
  }
}

/**
 * Tile `sizes` in their given order, left to right in rows that wrap, choosing the column count
 * that brings the resulting 2D grid block closest to 16:9.
 */
export function tile(sizes: Size[], { gapX = GAP_X, gapY = GAP_Y }: TileGaps = {}): { at: Point[]; w: number; h: number } {
  if (!sizes.length) return { at: [], w: 0, h: 0 }
  const narrowest = Math.min(...sizes.map(({ w }) => w))
  const tallest = Math.max(...sizes.map(({ h }) => h))
  let best = inColumns(sizes, 1, gapX, gapY)
  for (let columns = 2; columns <= sizes.length; columns++) {
    // Lower bound on the block's aspect ratio for `columns` or more: once even the narrowest/tallest
    // bound exceeds 16:9 and is already worse than `best`, adding further columns cannot improve fit.
    const least = (columns * narrowest + (columns - 1) * gapX) / (Math.ceil(sizes.length / columns) * (tallest + gapY))
    if (least > SCREEN && offScreen(least) >= offScreen(best.w / best.h)) break
    const next = inColumns(sizes, columns, gapX, gapY)
    if (offScreen(next.w / next.h) < offScreen(best.w / best.h)) best = next
  }
  return best
}

/**
 * Row-major scan inside an empty viewport region `on` for the first `(x, y)` where a `w × h` block sits clear of `placed`.
 */
function roomIn(on: Box, w: number, h: number, placed: Box[]): Point | undefined {
  if (w > on.w + EPS || h > on.h + EPS) return undefined
  const maxY = on.y + on.h - h + EPS
  const maxX = on.x + on.w - w + EPS
  const rawRows: number[] = [on.y]
  for (const box of placed) {
    rawRows.push(box.y, box.y + box.h + GAP_Y)
  }
  const rows = [...new Set(rawRows)]
    .filter((y) => y >= on.y - EPS && y <= maxY)
    .sort((a, b) => a - b)

  for (const y of rows) {
    const across = placed
      .filter((other) => other.y < y + h + GAP_Y - EPS && y < other.y + other.h + GAP_Y - EPS)
      .sort((a, b) => a.x - b.x)
    let x = on.x
    for (;;) {
      const blocker = across.find((other) => other.x < x + w + GAP_X - EPS && x < other.x + other.w + GAP_X - EPS)
      if (!blocker) break
      x = Math.max(x + 1, blocker.x + blocker.w + GAP_X)
      if (x > maxX) break
    }
    if (x <= maxX) {
      const cand: Box = { x, y, w, h }
      if (!placed.some((other) => overlaps(cand, other))) return { x, y }
    }
  }
  return undefined
}

/** Bounding box of non-empty `boxes`. */
function boundsOf(boxes: Box[]): { left: number; top: number; right: number; bottom: number; w: number; h: number } {
  let left = Infinity
  let top = Infinity
  let right = -Infinity
  let bottom = -Infinity
  for (const box of boxes) {
    if (box.x < left) left = box.x
    if (box.y < top) top = box.y
    if (box.x + box.w > right) right = box.x + box.w
    if (box.y + box.h > bottom) bottom = box.y + box.h
  }
  return { left, top, right, bottom, w: right - left, h: bottom - top }
}

/** Choose right (`right + GAP_X, top`) or below (`left, bottom + GAP_Y`) of `anchor`, guaranteed clear of `allBoxes`. */
function beside(anchor: Box[], block: Size, allBoxes: Box[] = anchor): Point {
  if (!anchor.length) return { x: 0, y: 0 }
  const { left, top, right, bottom, w, h } = boundsOf(anchor)
  const rightOff = offScreen((w + GAP_X + block.w) / Math.max(h, block.h))
  const downOff = offScreen(Math.max(w, block.w) / (h + GAP_Y + block.h))
  const rightPos: Point = { x: right + GAP_X, y: top }
  const downPos: Point = { x: left, y: bottom + GAP_Y }
  const candidates = rightOff <= downOff ? [rightPos, downPos] : [downPos, rightPos]
  for (const pos of candidates) {
    const cand: Box = { x: pos.x, y: pos.y, w: block.w, h: block.h }
    if (!allBoxes.some((other) => overlaps(cand, other))) return pos
  }
  // If a distant cluster collided with both edges of `anchor`, expand cleanly outside the global bounds.
  const global = boundsOf(allBoxes)
  const gRightOff = offScreen((global.w + GAP_X + block.w) / Math.max(global.h, block.h))
  const gDownOff = offScreen(Math.max(global.w, block.w) / (global.h + GAP_Y + block.h))
  return gRightOff <= gDownOff ? { x: global.right + GAP_X, y: global.top } : { x: global.left, y: global.bottom + GAP_Y }
}

/**
 * Place a single box into the expanding 2D grid around `anchor` (always clear of `allBoxes`):
 * 1. Fill any open cell in existing grid rows inside `anchor`'s bounding box (row-by-row, left-to-right),
 *    so sequential additions produce a dense, aligned grid instead of a hollow L-shape.
 * 2. When existing rows are full, expand right (new column) or down (new row), whichever keeps the overall
 *    bounding box closest to 16:9.
 */
function placeOneInGrid(anchor: Box[], { w, h }: Size, allBoxes: Box[] = anchor): Point {
  if (!anchor.length) return { x: 0, y: 0 }
  const { left, top, right, bottom } = boundsOf(anchor)

  // Step A: Fill open cells inside the existing grid bounding box before expanding outward.
  // Collect true row starts only: a slightly tucked card sitting inside an existing row band
  // must not create a phantom intermediate row that cascades cards downward below the grid.
  const sortedByY = [...anchor].sort((a, b) => a.y - b.y)
  const rowTops: number[] = []
  let rowMinBottom = -Infinity
  for (const box of sortedByY) {
    if (box.y >= rowMinBottom - EPS) {
      rowTops.push(box.y)
      rowMinBottom = box.y + box.h
    } else if (box.y + box.h < rowMinBottom) {
      rowMinBottom = box.y + box.h
    }
  }
  for (let rowIdx = 0; rowIdx < rowTops.length; rowIdx++) {
    const rowY = rowTops[rowIdx]
    const nextRowY = rowIdx + 1 < rowTops.length ? rowTops[rowIdx + 1] : bottom
    let x = left
    while (x + w <= right + EPS) {
      const cand: Box = { x, y: rowY, w, h }
      const blocker = allBoxes.find((other) => overlaps(cand, other))
      if (!blocker) return { x, y: rowY }

      // On rows below the top row, if the blocker at `(x, rowY)` protrudes down from an upper row,
      // check the single tucked spot directly below it (never cascading into lower rows).
      if (rowY > top + EPS && blocker.y < rowY - GAP_Y + EPS) {
        const candY = blocker.y + blocker.h + GAP_Y
        if (candY < nextRowY - EPS && !allBoxes.some((other) => overlaps({ x, y: candY, w, h }, other))) {
          return { x, y: candY }
        }
      }

      x = Math.max(x + 1, blocker.x + blocker.w + GAP_X)
    }
  }

  // Step B: All existing rows inside the grid bounds are full — expand right or down nearest 16:9.
  return beside(anchor, { w, h }, allBoxes)
}

/**
 * Find non-overlapping canvas homes for `names` clear of `placed`.
 * - Single box (`names.length === 1`):
 *   - If empty canvas -> inside `on`, else `(0, 0)`.
 *   - If it reads an existing box and the spot directly right of the rightmost read is free -> sit right there.
 *   - Else if `on` (visible viewport) shows empty canvas with no existing boxes -> place cleanly inside `on`.
 *   - Else -> expand the existing local grid (the cluster in view if `on` is given, else all `placed`) into a
 *     dense, aligned, balanced ~16:9 2D grid (`placeOneInGrid`).
 * - Batch (`names.length > 1`):
 *   - Tile into a balanced ~16:9 2D grid block (`tile`), placed inside `on` when viewing blank canvas and it fits,
 *     else cleanly beside the existing grid (`beside`).
 */
export function homesFor(
  names: string[],
  placed: Map<string, Box>,
  size: (name: string) => Size,
  reads: (name: string) => string[],
  on?: Box,
): Map<string, Card> {
  if (!names.length) return new Map()
  const boxes = [...placed.values()]
  const sizes = names.map(size)
  const localCluster = on && boxes.length ? clusterInView(on, boxes) : []

  if (names.length === 1) {
    const [name] = names
    const s = sizes[0]
    let at: Point | undefined

    if (!boxes.length) {
      at = (on && roomIn(on, s.w, s.h, boxes)) ?? { x: 0, y: 0 }
    } else {
      const readBoxes = reads(name).flatMap((source) => placed.get(source) ?? [])
      if (readBoxes.length) {
        const rightmost = readBoxes.reduce((most, one) => (one.x + one.w > most.x + most.w ? one : most))
        const direct: Box = { x: rightmost.x + rightmost.w + GAP_X, y: rightmost.y, w: s.w, h: s.h }
        if (!boxes.some((other) => overlaps(direct, other))) {
          at = { x: direct.x, y: direct.y }
        }
      }
      if (!at) {
        if (on && !localCluster.length) {
          // User panned away to empty canvas: start the new node right where they're looking.
          at = roomIn(on, s.w, s.h, boxes) ?? placeOneInGrid(boxes, s, boxes)
        } else {
          // Existing nodes are in view (or no viewport): extend the existing grid cleanly in row/column alignment.
          const anchor = localCluster.length ? localCluster : boxes
          at = placeOneInGrid(anchor, s, boxes)
        }
      }
    }

    return new Map([[name, { x: Math.round(at.x), y: Math.round(at.y), w: s.w }]])
  }

  const block = tile(sizes)
  const from =
    on && !localCluster.length
      ? (roomIn(on, block.w, block.h, boxes) ?? beside(boxes, block, boxes))
      : beside(localCluster.length ? localCluster : boxes, block, boxes)
  return new Map(
    names.map((name, i) => [name, { x: Math.round(from.x + block.at[i].x), y: Math.round(from.y + block.at[i].y), w: sizes[i].w }]),
  )
}
