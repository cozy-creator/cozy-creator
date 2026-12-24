// Demand-driven Pixi animation scheduler, adaptive slow-frame throttling, first-read microtask fast-path (cl-1018),
// and open-latency telemetry (`open.log`) extracted from Stage.tsx.
import type { Container, Renderer } from "pixi.js"
import type { Viewport as PixiViewport } from "pixi-viewport"
import type { Board } from "./Board"
import type { Scene } from "./Scene"

/** A frame slower than this on average, from frame to frame, is a slow machine's: decorative animation stands still. */
export const SLOW_FRAME_MS = 40
/** Pulse-only animation frames (loading shimmer, render wave, indeterminate bar) are capped to ~30 fps. */
export const ANIM_INTERVAL_MS = 30

export interface OpenMetrics {
  read: number
  cards: number
  previews: number
  log: number[][]
}

export interface RenderLoopOptions {
  board: Board
  stage: Container
  hasRead(): boolean
  visible(): boolean
  renderer(): Renderer | null
  viewport(): PixiViewport | null
  scene(): Scene | null
  onCameraMoved(): void
  updateScene(slow: boolean): { animating: boolean; pulseOnly: boolean; wake: number | null }
}

export interface RenderLoop {
  invalidate(): void
  requestPaint(): void
  renderInitial(): void
  stop(): void
  destroy(): void
  readonly frames: number
  readonly open: OpenMetrics
  readonly running: boolean
}

export function createRenderLoop(o: RenderLoopOptions): RenderLoop {
  let stopped = false
  let dirty = true
  let paintOnly = false
  let animating = false
  let pulseOnly = false
  let frames = 0
  let frame = 0
  let running = false
  let last = 0
  let lastAnim = 0
  // How long a frame takes while drawing: on slow/software machines, decorative shimmers stand still.
  let pace = 16
  let paced = 0
  let slow = false
  let drawSoon = false
  let wakeTimer: ReturnType<typeof setTimeout> | undefined

  // The open, counted (cl-1018): frames from first tick with the project read to every card built (`cards`)
  // and every in-view picture drawn (`previews`), plus start/scene/render ms per frame.
  const open: OpenMetrics = { read: -1, cards: -1, previews: -1, log: [] }
  let pictured = 0
  let drewMore = 0
  let shownBlank = false
  let readDrawn = false

  const stop = () => {
    running = false
    cancelAnimationFrame(frame)
    frame = 0
  }

  const loop = (time: number) => {
    frame = 0
    const animOnly = !dirty && !paintOnly && animating && pulseOnly && !o.board.camera.isMoving && !o.board.fade.moving
    if (animOnly && time - lastAnim < ANIM_INTERVAL_MS) {
      last = time
      if (running && !stopped) frame = requestAnimationFrame(loop)
      return
    }
    const took = time - last
    if (!animOnly && paced++ > 0) {
      pace += (Math.min(took, 500) - pace) * 0.1
      slow = slow ? pace > SLOW_FRAME_MS / 2 : pace > SLOW_FRAME_MS
    }
    const delta = Math.min(100, Math.max(0, took))
    last = time
    lastAnim = time
    tick(delta, Math.min(1000, Math.max(0, took)))
    if (running && !stopped) frame = requestAnimationFrame(loop)
  }

  const start = () => {
    if (running) return
    running = true
    last = performance.now()
    lastAnim = 0
    paced = 0
    frame = requestAnimationFrame(loop)
  }

  // A project's first frame is drawn as its read lands, not waiting for the next animation frame (cl-1018).
  const drawNow = () => {
    drawSoon = false
    if (open.read < 0 && o.hasRead() && running && !stopped) tick(0)
  }

  const invalidate = () => {
    dirty = true
    if (stopped || !o.renderer() || !o.visible()) return
    start()
    if (open.read < 0 && o.hasRead() && !drawSoon) {
      drawSoon = true
      queueMicrotask(drawNow)
    }
  }

  const requestPaint = () => {
    paintOnly = true
    if (stopped || !o.renderer() || !o.visible()) return
    start()
  }

  const tick = (delta: number, took = delta) => {
    const renderer = o.renderer()
    const viewport = o.viewport()
    const scene = o.scene()
    if (stopped || !renderer || !viewport || !scene) return
    if (!o.visible()) { stop(); return }

    const began = performance.now()
    if (open.read < 0 && o.hasRead()) open.read = frames
    let moving = false
    let fading = false
    try {
      viewport.update(delta)
      // A glide (zoom step, fit) runs in real time on slow frames; coasting keeps the 100 ms cap so a flick never jumps.
      if (took > delta) (viewport.plugins.get("animate") as { update(elapsed: number): void } | null)?.update(took - delta)
      fading = o.board.fade.moving
      o.board.fade.advance(took)
      moving = o.board.camera.sync()
    } catch (error) { console.error("Camera:", error) }

    if (moving) o.onCameraMoved()

    let updatedScene = false
    if (dirty || moving || animating || fading || o.board.fade.moving) {
      dirty = false
      paintOnly = false
      try {
        const result = o.updateScene(slow)
        updatedScene = true
        animating = result.animating
        pulseOnly = result.pulseOnly
        clearTimeout(wakeTimer)
        if (result.wake !== null) wakeTimer = setTimeout(invalidate, result.wake)
      } catch (error) { console.error("Scene:", error) }
    } else if (paintOnly) {
      paintOnly = false
    }

    // Skip blank-over-blank presents so a software compositor doesn't stall behind empty frames while a project loads (cl-1018).
    const blank = scene.blank
    const paint = !(blank && shownBlank)
    shownBlank = blank
    const updated = performance.now()
    if (paint) {
      renderer.render(o.stage)
      frames++
    }
    if (o.hasRead() && updatedScene && frames > 0) readDrawn = true

    if (paint && open.read >= 0 && open.previews < 0) {
      const rendered = performance.now()
      const held = scene.coverage
      if (open.log.length < 24) open.log.push([Math.round(began), Math.round(updated - began), Math.round(rendered - updated)])
      if (open.cards < 0 && held.inView > 0 && held.built >= held.inView) open.cards = frames - open.read
      if (held.pictured > pictured) drewMore++
      pictured = held.pictured
      if (open.cards >= 0 && held.pictured >= held.wanting) open.previews = drewMore
    }

    if (!o.board.camera.hasDrawn && (readDrawn || [...scene.views()].length > 0)) o.board.camera.markDrawn()
    if (!dirty && !paintOnly && !moving && !animating && !o.board.camera.isMoving && !o.board.fade.moving) stop()
  }

  return {
    invalidate,
    requestPaint,
    renderInitial() {
      const renderer = o.renderer()
      const scene = o.scene()
      if (!renderer || !scene) return
      renderer.render(o.stage)
      frames++
      shownBlank = scene.blank
    },
    stop,
    destroy() {
      stopped = true
      clearTimeout(wakeTimer)
      stop()
    },
    get frames() { return frames },
    get open() { return open },
    get running() { return running },
  }
}
