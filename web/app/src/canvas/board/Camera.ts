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
interface FitCluster { count: number; left: number; top: number; right: number; bottom: number; spanRatio: number; centerX: number; centerY: number; medianDistSq: number; originDistSq: number }

const medianOf = (sorted: readonly number[]): number => {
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

  let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity
  for (const box of boxes) {
    if (box.left < left) left = box.left
    if (box.top < top) top = box.top
    if (box.right > right) right = box.right
    if (box.bottom > bottom) bottom = box.bottom
  }
  const rawUnionZoom = Math.min(width / Math.max(1, right - left), height / Math.max(1, bottom - top))
  if (rawUnionZoom >= floorZoom || boxes.length === 1) {
    const zoom = Math.max(floorZoom, Math.min(ceilZoom, rawUnionZoom))
    return { x: pl + width / 2 - ((left + right) / 2) * zoom, y: pt + height / 2 - ((top + bottom) / 2) * zoom, zoom }
  }

  const winW = width / floorZoom
  const winH = height / floorZoom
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
      const centerX = (cl + cr) / 2, centerY = (ct + cb) / 2
      const cand: FitCluster = {
        count,
        left: cl,
        top: ct,
        right: cr,
        bottom: cb,
        spanRatio: Math.max(Math.max(1, cr - cl) / width, Math.max(1, cb - ct) / height),
        centerX,
        centerY,
        medianDistSq: (centerX - medianX) ** 2 + (centerY - medianY) ** 2,
        originDistSq: centerX ** 2 + centerY ** 2,
      }
      if (!best || isBetterCluster(cand, best)) best = cand
    }
  }

  const target = best ?? { left, top, right, bottom }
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
