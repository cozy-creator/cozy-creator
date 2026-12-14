import type { Viewport as PixiViewport } from "pixi-viewport"
import type { Box } from "../graph"

export interface Point { x: number; y: number }
/** CSS pixels from the canvas element's top left, and world-to-screen scale. */
export interface Viewport extends Point { zoom: number }
type Padding = { top?: number; right?: number; bottom?: number; left?: number }
export interface Fit { bounds: readonly Box[]; padding?: Padding; minZoom?: number; maxZoom?: number; duration?: number }

export const MIN_ZOOM = 0.05
export const MAX_ZOOM = 4

/** A camera move's curve, easeInOutSine, over its time from 0 to 1: what's timed with a move (Focus's fade) follows it too. */
export const glide = (t: number) => t >= 1 ? 1 : t <= 0 ? 0 : (1 - Math.cos(Math.PI * t)) / 2

const same = (a: Viewport, b: Viewport) => a.x === b.x && a.y === b.y && a.zoom === b.zoom
const valid = (view: Viewport) => Number.isFinite(view.x) && Number.isFinite(view.y) && Number.isFinite(view.zoom) && view.zoom > 0
const GESTURES = ["drag", "pinch", "wheel", "decelerate"] as const

interface FitBox { left: number; top: number; right: number; bottom: number; cx: number; cy: number }
interface FitBounds { left: number; top: number; right: number; bottom: number }
interface FitCluster extends FitBounds { count: number; spanRatio: number; centerX: number; centerY: number; medianDistSq: number; originDistSq: number }

/** Exact 2D sweep up to this box count; above it, O(N) spatial-grid clustering avoids superlinear stalls on huge boards. */
const EXACT_CLUSTER_LIMIT = 250

const medianOf = (sorted: ArrayLike<number>): number => {
  const mid = sorted.length >> 1
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

const isBetterCluster = (cand: FitCluster, best: FitCluster): boolean => {
  if (cand.count !== best.count) return cand.count > best.count
  if (Math.abs(cand.spanRatio - best.spanRatio) > 1e-6) return cand.spanRatio < best.spanRatio
  if (Math.abs(cand.medianDistSq - best.medianDistSq) > 1e-6) return cand.medianDistSq < best.medianDistSq
  if (Math.abs(cand.originDistSq - best.originDistSq) > 1e-6) return cand.originDistSq < best.originDistSq
  if (cand.centerX !== best.centerX) return cand.centerX < best.centerX
  return cand.centerY < best.centerY
}

const boundsOf = (boxes: readonly FitBox[]): FitBounds => {
  let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity
  for (const box of boxes) {
    if (box.left < left) left = box.left
    if (box.top < top) top = box.top
    if (box.right > right) right = box.right
    if (box.bottom > bottom) bottom = box.bottom
  }
  return { left, top, right, bottom }
}

const makeCluster = (
  count: number,
  left: number,
  top: number,
  right: number,
  bottom: number,
  width: number,
  height: number,
  medianX: number,
  medianY: number,
): FitCluster => {
  const centerX = (left + right) / 2, centerY = (top + bottom) / 2
  return {
    count,
    left,
    top,
    right,
    bottom,
    spanRatio: Math.max(Math.max(1, right - left) / width, Math.max(1, bottom - top) / height),
    centerX,
    centerY,
    medianDistSq: (centerX - medianX) ** 2 + (centerY - medianY) ** 2,
    originDistSq: centerX ** 2 + centerY ** 2,
  }
}

/** O(N) spatial-grid cluster finder for large boards (> EXACT_CLUSTER_LIMIT boxes). */
function findGridCluster(
  boxes: readonly FitBox[],
  winW: number,
  winH: number,
  width: number,
  height: number,
): FitBounds {
  const xs = new Float64Array(boxes.length)
  const ys = new Float64Array(boxes.length)
  const cellW = Math.max(1, winW / 2), cellH = Math.max(1, winH / 2)
  interface Cell extends FitBounds { gx: number; gy: number; boxes: FitBox[] }
  const grid = new Map<string, Cell>()

  for (let i = 0; i < boxes.length; i++) {
    const box = boxes[i]
    xs[i] = box.cx
    ys[i] = box.cy
    const gx = Math.floor(box.cx / cellW), gy = Math.floor(box.cy / cellH)
    const key = `${gx},${gy}`
    let cell = grid.get(key)
    if (!cell) {
      cell = { gx, gy, boxes: [box], left: box.left, top: box.top, right: box.right, bottom: box.bottom }
      grid.set(key, cell)
    } else {
      cell.boxes.push(box)
      if (box.left < cell.left) cell.left = box.left
      if (box.top < cell.top) cell.top = box.top
      if (box.right > cell.right) cell.right = box.right
      if (box.bottom > cell.bottom) cell.bottom = box.bottom
    }
  }
  xs.sort()
  ys.sort()
  const medianX = medianOf(xs), medianY = medianOf(ys)

  let best: (FitCluster & { gx: number; gy: number }) | null = null
  for (const cell of grid.values()) {
    let count = 0, cl = Infinity, ct = Infinity, cr = -Infinity, cb = -Infinity
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        const neighbor = grid.get(`${cell.gx + dx},${cell.gy + dy}`)
        if (!neighbor) continue
        count += neighbor.boxes.length
        if (neighbor.left < cl) cl = neighbor.left
        if (neighbor.top < ct) ct = neighbor.top
        if (neighbor.right > cr) cr = neighbor.right
        if (neighbor.bottom > cb) cb = neighbor.bottom
      }
    }
    const cand = makeCluster(count, cl, ct, cr, cb, width, height, medianX, medianY)
    const better = !best || isBetterCluster(cand, best)
      || (!isBetterCluster(best, cand) && (cell.gx < best.gx || (cell.gx === best.gx && cell.gy < best.gy)))
    if (better) best = { ...cand, gx: cell.gx, gy: cell.gy }
  }

  if (!best) return boundsOf(boxes)
  // If the winning 3×3 neighborhood already fits within one (winW × winH) viewport, frame it whole.
  if (best.right - best.left <= winW + 1e-6 && best.bottom - best.top <= winH + 1e-6) {
    return { left: best.left, top: best.top, right: best.right, bottom: best.bottom }
  }

  // Otherwise clip to a (winW × winH) window centered on the occupied winning cell's median, guaranteeing
  // every box in the winning cell stays in view without falling into a bimodal gap.
  const centerCell = grid.get(`${best.gx},${best.gy}`)!
  const cxs = new Float64Array(centerCell.boxes.length)
  const cys = new Float64Array(centerCell.boxes.length)
  for (let i = 0; i < centerCell.boxes.length; i++) {
    cxs[i] = centerCell.boxes[i].cx
    cys[i] = centerCell.boxes[i].cy
  }
  cxs.sort()
  cys.sort()
  const anchorX = medianOf(cxs), anchorY = medianOf(cys)
  const halfW = winW / 2 + 1e-6, halfH = winH / 2 + 1e-6
  let cl = Infinity, ct = Infinity, cr = -Infinity, cb = -Infinity
  let matched = 0
  for (let dx = -1; dx <= 1; dx++) {
    for (let dy = -1; dy <= 1; dy++) {
      const neighbor = grid.get(`${best.gx + dx},${best.gy + dy}`)
      if (!neighbor) continue
      for (const box of neighbor.boxes) {
        if (Math.abs(box.cx - anchorX) > halfW || Math.abs(box.cy - anchorY) > halfH) continue
        matched++
        if (box.left < cl) cl = box.left
        if (box.top < ct) ct = box.top
        if (box.right > cr) cr = box.right
        if (box.bottom > cb) cb = box.bottom
      }
    }
  }
  return matched > 0 ? { left: cl, top: ct, right: cr, bottom: cb } : { left: best.left, top: best.top, right: best.right, bottom: best.bottom }
}

/**
 * Compute the target viewport that frames `bounds` inside a `rectWidth × rectHeight` pane.
 * When every box fits at or above `minZoom`, frames the full union. When outliers push the full
 * union below `minZoom`, picks the densest cluster that fits inside one `(width / minZoom) × (height / minZoom)`
 * viewport and fits that cluster cleanly instead of centering on an empty midpoint at `minZoom`.
 */
export function computeFitViewport({
  bounds,
  rectWidth,
  rectHeight,
  padding = {},
  minZoom = MIN_ZOOM,
  maxZoom = MAX_ZOOM,
}: {
  bounds: readonly Box[]
  rectWidth: number
  rectHeight: number
  padding?: Padding
  minZoom?: number
  maxZoom?: number
}): Viewport | null {
  if (!Number.isFinite(rectWidth) || !Number.isFinite(rectHeight) || rectWidth <= 0 || rectHeight <= 0) return null
  const floorZoom = Number.isFinite(minZoom) && minZoom > 0 ? minZoom : MIN_ZOOM
  const ceilZoom = Number.isFinite(maxZoom) && maxZoom > 0 ? maxZoom : MAX_ZOOM
  const boxes: FitBox[] = []
  for (const box of bounds) {
    if (![box.x, box.y, box.w, box.h].every(Number.isFinite)) continue
    const left = Math.min(box.x, box.x + box.w), right = Math.max(box.x, box.x + box.w)
    const top = Math.min(box.y, box.y + box.h), bottom = Math.max(box.y, box.y + box.h)
    const cx = (left + right) / 2, cy = (top + bottom) / 2
    if (![left, top, right, bottom, cx, cy].every(Number.isFinite)) continue
    boxes.push({ left, top, right, bottom, cx, cy })
  }
  if (!boxes.length) return null
  const room = (value = 0) => Math.max(0, Number.isFinite(value) ? value : 0)
  const [pl, pt, pr, pb] = [room(padding.left), room(padding.top), room(padding.right), room(padding.bottom)]
  const width = Math.max(1, rectWidth - pl - pr), height = Math.max(1, rectHeight - pt - pb)

  const union = boundsOf(boxes)
  const rawUnionZoom = Math.min(width / Math.max(1, union.right - union.left), height / Math.max(1, union.bottom - union.top))
  if (rawUnionZoom >= floorZoom || boxes.length === 1) {
    const zoom = Math.max(floorZoom, Math.min(ceilZoom, rawUnionZoom))
    return { x: pl + width / 2 - ((union.left + union.right) / 2) * zoom, y: pt + height / 2 - ((union.top + union.bottom) / 2) * zoom, zoom }
  }

  const winW = width / floorZoom
  const winH = height / floorZoom

  let target: FitBounds
  if (boxes.length > EXACT_CLUSTER_LIMIT) {
    target = findGridCluster(boxes, winW, winH, width, height)
  } else {
    const byX = boxes
      .map((box, index) => ({ ...box, xRank: index }))
      .sort((a, b) => a.cx - b.cx || a.cy - b.cy || a.left - b.left || a.top - b.top)
    for (let i = 0; i < byX.length; i++) byX[i].xRank = i
    const byY = [...byX].sort((a, b) => a.cy - b.cy || a.cx - b.cx || a.top - b.top || a.left - b.left)
    const medianX = medianOf(byX.map((box) => box.cx))
    const medianY = medianOf(byY.map((box) => box.cy))

    let best: FitCluster | null = null
    let prevJ = -1
    let j = 0
    for (let i = 0; i < byX.length; i++) {
      while (j + 1 < byX.length && byX[j + 1].cx - byX[i].cx <= winW + 1e-6) j++
      if (j === prevJ) continue
      prevJ = j
      if (best && j - i + 1 < best.count) continue

      const slab = byY.filter((box) => box.xRank >= i && box.xRank <= j)
      let prevYl = -1
      let yl = 0
      for (let yk = 0; yk < slab.length; yk++) {
        while (yl + 1 < slab.length && slab[yl + 1].cy - slab[yk].cy <= winH + 1e-6) yl++
        if (yl === prevYl) continue
        prevYl = yl
        const count = yl - yk + 1
        if (best && count < best.count) continue

        let cl = Infinity, ct = Infinity, cr = -Infinity, cb = -Infinity
        for (let k = yk; k <= yl; k++) {
          const box = slab[k]
          if (box.left < cl) cl = box.left
          if (box.top < ct) ct = box.top
          if (box.right > cr) cr = box.right
          if (box.bottom > cb) cb = box.bottom
        }
        const cand = makeCluster(count, cl, ct, cr, cb, width, height, medianX, medianY)
        if (!best || isBetterCluster(cand, best)) best = cand
      }
    }
    target = best ?? union
  }

  const zoom = Math.max(floorZoom, Math.min(ceilZoom, width / Math.max(1, target.right - target.left), height / Math.max(1, target.bottom - target.top)))
  return { x: pl + width / 2 - ((target.left + target.right) / 2) * zoom, y: pt + height / 2 - ((target.top + target.bottom) / 2) * zoom, zoom }
}

/** The one camera: pixi-viewport, read once per tick after its update. Until a renderer binds it, it holds the saved view. */
export class Camera {
  private view: Viewport
  private viewport: PixiViewport | null = null
  private element: HTMLElement | null = null
  private moving = false
  private still = 0
  private enabled = true
  private held = false
  private coast = true
  private animation: { resolve(landed: boolean): void } | null = null
  private moves = new Set<(view: Viewport) => void>()
  private ends = new Set<(view: Viewport) => void>()
  private draws = new Set<() => void>()
  private drawn = false
  /** The canvas element's place on the page, read once per layout change, not on every conversion (each read forces layout). */
  private rect: DOMRect | null = null
  /** Asks the canvas for a tick: a move or an animation of the camera needs frames. */
  wake: () => void = () => {}

  constructor(initial?: Viewport | null) {
    this.view = initial && valid(initial) ? { ...initial } : { x: 0, y: 0, zoom: 1 }
  }

  getViewport = (): Viewport => this.view
  get hasDrawn() { return this.drawn }
  get isMoving() { return this.moving || Boolean(this.animation) }

  subscribeCamera = (listener: (view: Viewport) => void) => { this.moves.add(listener); return () => { this.moves.delete(listener) } }
  subscribeCameraEnd = (listener: (view: Viewport) => void) => { this.ends.add(listener); return () => { this.ends.delete(listener) } }
  subscribeDrawn = (listener: () => void) => { this.draws.add(listener); return () => { this.draws.delete(listener) } }

  markDrawn(value = true) {
    if (this.drawn === value) return
    this.drawn = value
    for (const listener of this.draws) listener()
  }

  bind(element: HTMLElement, viewport: PixiViewport): () => void {
    this.element = element
    this.viewport = viewport
    this.measure()
    this.place(this.view)
    this.setInteractionEnabled(this.enabled)
    return () => {
      if (this.viewport !== viewport) return
      this.finish(false)
      this.viewport = null
      this.element = null
      this.markDrawn(false)
    }
  }

  /** After each viewport.update: publish what moved; a gesture ends once two ticks pass with nothing moving. Returns whether to keep ticking. */
  sync(): boolean {
    const viewport = this.viewport
    if (!viewport) return false
    if (this.animation && !viewport.plugins.get("animate")) this.finish(false)
    const view = { x: viewport.x, y: viewport.y, zoom: viewport.scale.x }
    if (valid(view) && !same(view, this.view)) {
      this.view = view
      this.moving = true
      this.still = 0
      for (const listener of this.moves) listener(view)
      return true
    }
    if (!this.moving) return Boolean(this.animation)
    if (++this.still < 2 || this.animation || this.decelerating()) return true
    this.moving = false
    for (const listener of this.ends) listener(this.view)
    return false
  }

  private decelerating(): boolean {
    const plugin = this.viewport?.plugins.get("decelerate") as unknown as { x: number | null; y: number | null } | undefined
    return Boolean(plugin && (plugin.x || plugin.y))
  }

  /** The element moved or resized (the Stage calls it from its ResizeObserver). */
  measure() { this.rect = this.element?.getBoundingClientRect() ?? null }

  screenToWorld(point: Point): Point {
    const rect = this.rect
    return { x: (point.x - (rect?.left ?? 0) - this.view.x) / this.view.zoom, y: (point.y - (rect?.top ?? 0) - this.view.y) / this.view.zoom }
  }

  worldToScreen(point: Point): Point {
    const rect = this.rect
    return { x: point.x * this.view.zoom + this.view.x + (rect?.left ?? 0), y: point.y * this.view.zoom + this.view.y + (rect?.top ?? 0) }
  }

  /** Programmatic moves (Focus, Home, Fit) may go past the hand-zoom limits; only gestures clamp. */
  setViewport(target: Viewport, { duration = 0 }: { duration?: number } = {}): Promise<boolean> {
    if (!valid(target)) return Promise.resolve(false)
    this.finish(false)
    const viewport = this.viewport
    if (!viewport || !(duration > 0) || same(target, this.view)) {
      this.place(target)
      return Promise.resolve(true)
    }
    viewport.plugins.pause("clamp-zoom")
    return new Promise((resolve) => {
      this.animation = { resolve }
      viewport.animate({
        position: { x: (viewport.screenWidth / 2 - target.x) / target.zoom, y: (viewport.screenHeight / 2 - target.y) / target.zoom },
        scale: target.zoom, time: duration, ease: (time: number, from: number, by: number, total: number) => from + by * glide(time / total), removeOnInterrupt: true,
        callbackOnComplete: () => { this.place(target); this.finish(true) },
      })
      viewport.dirty = true
      this.wake()
    })
  }

  fitView({ bounds, padding = {}, minZoom = MIN_ZOOM, maxZoom = MAX_ZOOM, duration }: Fit): Promise<boolean> {
    this.measure()
    const rect = this.rect
    if (!rect || rect.width <= 0 || rect.height <= 0) return Promise.resolve(false)
    const target = computeFitViewport({ bounds, rectWidth: rect.width, rectHeight: rect.height, padding, minZoom, maxZoom })
    if (!target) return Promise.resolve(false)
    return this.setViewport(target, { duration })
  }

  setInteractionEnabled(enabled: boolean) {
    this.enabled = enabled
    this.gestures()
  }

  /** A press the canvas owns (a card, a marquee, a corner, a hand's pan): the viewport's own drag and glide sit it out. */
  hold(held: boolean, coast = true) {
    this.held = held
    this.coast = coast
    this.gestures()
  }

  private gestures() {
    const plugins = this.viewport?.plugins
    if (!plugins) return
    for (const name of GESTURES) {
      const plugin = plugins.get(name)
      const pause = !this.enabled || (this.held && (name === "drag" || name === "decelerate")) || (name === "decelerate" && !this.coast)
      // Resuming drag clears its anchor: only a change touches it, so a hand still on the canvas isn't interrupted.
      if (!plugin || plugin.paused === pause) continue
      if (pause) plugins.pause(name)
      else plugins.resume(name)
    }
  }

  private place(view: Viewport) {
    const viewport = this.viewport
    if (viewport) {
      viewport.position.set(view.x, view.y)
      viewport.scale.set(view.zoom)
      viewport.dirty = true
      this.wake()
    }
    if (same(view, this.view)) return
    this.view = { ...view }
    this.moving = true
    this.still = 0
    for (const listener of this.moves) listener(this.view)
    if (!viewport) { this.moving = false; for (const listener of this.ends) listener(this.view) }
  }

  private finish(landed: boolean) {
    const held = this.animation
    if (!held) return
    this.animation = null
    this.viewport?.plugins.remove("animate")
    this.viewport?.plugins.resume("clamp-zoom")
    held.resolve(landed)
  }
}
