// Pixi's optional math methods, which its typings declare whether or not they're installed.
import "pixi.js/math-extras"
import { Container, Rectangle, type Renderer, TexturePool } from "pixi.js"
import { Viewport as PixiViewport } from "pixi-viewport"
import { memo, type ReactNode, useEffect, useId, useLayoutEffect, useRef, useState } from "react"
import { useQueryClient } from "@tanstack/react-query"
import type { MachineList, Run } from "../../api/calcifer"
import { useConnection } from "../../app/Connection"
import { machinesQuery, runFullQuery } from "../../api/queries"
import { installingOf, ownActivity, waitsOnOf } from "../../panels/machines/activity"
import { useSignal, tabShown } from "../../ui/signal"
import { theme } from "../../ui/theme"
import { glimpseOf, isRenderAsked, placingOf, type CanvasStore, type ElementNode, type NodeRecord } from "../CanvasStore"
import { carried } from "../checkpoints"
import { NameField } from "../NameField"
import { HEAD, watched } from "../shown"
import { SAID, unseenSaid, viewState } from "../StateDot"
import type { Viewport } from "./Camera"
import { MAX_ZOOM, MIN_ZOOM, WORLD_MAX, WORLD_MIN } from "./Camera"
import { hitOf } from "./CardView"
import { useBoard } from "./context"
import { inspection } from "./inspect"
import { createInteraction } from "./Interaction"
import { Media } from "./Media"
import { pictureBox, type RunContext } from "./presentation"
import { type Chosen, parkRenderer, takeRenderer } from "./renderer"
import { Scene } from "./Scene"
import { forgetMeasurements, onFontsLoaded } from "./text"

/** What a box's dots say on hover: its run's state, then what's new and not looked at. */
const dotsSaid = (view: NodeRecord) => {
  const state = viewState(view), count = view.asset?.unseen?.length ?? 0
  return [state && state !== "unseen" ? SAID[state] : "", count ? unseenSaid(count, view.asset?.noun ?? "version") : ""].filter(Boolean).join(". ")
}

type Pointer = MouseEvent | PointerEvent

export interface StageProps {
  store: CanvasStore
  active: boolean
  disabled: boolean
  locked?: boolean
  children?: ReactNode
  onReady?(): void
  onSelectionChange(value: { nodes: readonly ElementNode[] }): void
  onMoveStart?(): void
  onMoveEnd(event: unknown, view: Viewport): void
  onNodeClick(event: MouseEvent, node: ElementNode): void
  onNodeDoubleClick(event: MouseEvent, node: ElementNode): void
  onPaneClick(): void
  /** A double click on open canvas, at `at` on the canvas. */
  onPaneDoubleClick(event: MouseEvent, at: { x: number; y: number }): void
  onNodeContextMenu(event: MouseEvent, node: ElementNode): void
  onDragStart(event: Pointer, node: ElementNode, nodes: ElementNode[]): void
  onDrag(event: Pointer, node: ElementNode, nodes: ElementNode[]): void
  onDragStop(event: Pointer, node: ElementNode, nodes: ElementNode[]): void
  onDragCancel(nodes: ElementNode[]): void
}

/** A frame slower than this on average, from frame to frame, is a slow machine's: decorative animation stands still. */
const SLOW_FRAME_MS = 40
/** Pulse-only animation frames (loading shimmer, render wave, indeterminate bar) are capped to ~30 fps. */
const ANIM_INTERVAL_MS = 30
/** A wheel event this soon after the last is the same gesture: a trackpad's stream, its glide after the hand has gone. */
const WHEEL_GAP_MS = 200
/** And this many frames: a stalled page draws none, so its stall is no pause. */
const WHEEL_GAP_FRAMES = 3

interface CardSummary { id: string; name: string; label: string; selected: boolean; cancel: boolean }

const CardOption = memo(function CardOption({ card }: { card: CardSummary }) {
  return <li role="option" data-asset={card.name} aria-selected={card.selected}>{card.label}</li>
})

const CardCancelAction = memo(function CardCancelAction({ name, store }: { name: string; store: CanvasStore }) {
  return <button type="button" className="canvas-control" aria-label={`Cancel ${name}'s render`} onClick={() => {
    const view = store.get(name), take = view && watched(view)
    if (take) store.cancelTake(name, { id: take.id, run: take.run })
    else store.cancelRender(name)
  }}>Cancel</button>
})

/** The canvas: one renderer, frames drawn on demand, the scene, the camera, input, and DOM only where text is typed. */
export function Stage(props: StageProps) {
  const { store, active, disabled } = props
  const board = useBoard()
  const { client, bridge, privateViewEpoch, signedOut } = useConnection()
  const queries = useQueryClient()
  useSignal(privateViewEpoch)
  const projectEpoch = store.projectId ? bridge.projectEpoch(store.projectId) : 0
  const loggedOut = useSignal(signedOut)
  const helpId = useId()
  const root = useRef<HTMLDivElement>(null)
  const world = useRef<HTMLDivElement>(null)
  const latest = useRef(props)
  latest.current = props
  const live = useRef({ invalidate: () => {}, enable: () => {} })
  const [failed, setFailed] = useState<string | null>(null)
  const [lostGraphics, setLostGraphics] = useState(false)
  // Bumped when a lost GPU context comes back: the canvas starts over on a new renderer (cl-1043).
  const [generation, setGeneration] = useState(0)
  const [said, setSaid] = useState("")
  const [overlays, setOverlays] = useState<{ id: string; name: string; draft?: string; box: { x: number; y: number; w: number; under: number } }[]>([])
  const [cards, setCards] = useState<CardSummary[]>([])
  const focused = useSignal(store.focusedName)
  const entering = useSignal(store.focusEntering)
  useLayoutEffect(() => { live.current.enable(); live.current.invalidate() }, [active, disabled, focused, entering])

  useEffect(() => {
    const element = root.current
    if (!element) return
    let stopped = false, lost = false, restart = false
    let renderer: Renderer | null = null, viewport: PixiViewport | null = null, scene: Scene | null = null
    let interaction: ReturnType<typeof createInteraction> | null = null
    let wakeTimer: ReturnType<typeof setTimeout> | undefined
    let dirty = true, paintOnly = false, animating = false, pulseOnly = false, frames = 0, width = element.clientWidth, height = element.clientHeight
    // The open, counted (cl-1018): frames rendered from the first tick that has the project read to the first with every box in view built
    // (cards); how many frames drew pictures until every one in view is drawn (previews); and each of those frames' start, scene and render ms.
    const open = { read: -1, cards: -1, previews: -1, log: [] as number[][] }
    let pictured = 0, drewMore = 0, shownBlank = false, readDrawn = false
    const stops: (() => void)[] = []
    const stage = new Container({ eventMode: "static" })
    // Frames on demand: asked for, the next animation frame draws. Not Pixi's Ticker: started on demand it skips a frame stamped before its start,
    // and a box let go between a frame's vsync and its callbacks showed a frame late.
    let frame = 0, running = false, last = 0, lastAnim = 0
    // How long a frame takes here, from frame to frame while the canvas draws on: slow (a software renderer, a weak or saving machine), the
    // render wave and loading pulse stand still, as they do with reduced motion, so a shimmer never takes the CPU from the machine's own work.
    let pace = 16, paced = 0, slow = false
    const loop = (time: number) => {
      frame = 0
      const animOnly = !dirty && !paintOnly && animating && pulseOnly && !board.camera.isMoving && !board.fade.moving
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
    const start = () => { if (running) return; running = true; last = performance.now(); lastAnim = 0; paced = 0; frame = requestAnimationFrame(loop) }
    const stop = () => { running = false; cancelAnimationFrame(frame); frame = 0 }
    const requestPaint = () => {
      paintOnly = true
      if (stopped || !renderer || !visible()) return
      start()
    }
    const media = new Media({ client, project: store.projectId ?? "", changed: () => invalidate(), paintOnly: requestPaint })
    const visible = () => latest.current.active && tabShown.get() && !lost
    // A project's first frame is drawn as its read lands, not at the next animation frame after the tasks that read queued (cl-1018): the
    // next frame paints it, as it would the page's own boxes.
    let drawSoon = false
    const drawNow = () => { drawSoon = false; if (open.read < 0 && store.hasRead && running && !stopped) tick(0) }
    const invalidate = () => {
      dirty = true
      if (stopped || !renderer || !visible()) return
      start()
      if (open.read < 0 && store.hasRead && !drawSoon) { drawSoon = true; queueMicrotask(drawNow) }
    }
    // A trackpad's wheel goes on after the hand has gone (cl-955): a stream that began while the canvas was held (Focus, its way back from
    // Focus) is one gesture, all of it held, until it pauses. It's followed on the whole page, as it begins over Focus, which isn't the
    // canvas's. A pause is WHEEL_GAP_MS and WHEEL_GAP_FRAMES frames with no wheel, counted from its last event or from when the canvas is
    // given back, whichever is later: a page that stalls as Focus closes (400-600 ms on a runner) draws few frames, and the glide's events
    // held up behind it are the same gesture, not a new one on a canvas no longer held (focus cell, e2e 43977862491, 43983471717,
    // 43986572620, 43989518296: the canvas scrolled 63-72 px, or zoomed).
    let wheelLast = -Infinity, wheelFrames = WHEEL_GAP_FRAMES, wheelHeld = false, counting = 0, wasDisabled = latest.current.disabled
    const countFrames = () => { wheelFrames++; counting = wheelFrames < WHEEL_GAP_FRAMES ? requestAnimationFrame(countFrames) : 0 }
    const followWheel = () => {
      const now = performance.now()
      if (now - wheelLast > WHEEL_GAP_MS && wheelFrames >= WHEEL_GAP_FRAMES) wheelHeld = latest.current.disabled
      wheelLast = now
      wheelFrames = 0
      counting ||= requestAnimationFrame(countFrames)
    }
    const enable = () => {
      const on = visible()
      media.setVisible(on)
      board.camera.setInteractionEnabled(on && !latest.current.disabled)
      if (!on) interaction?.cancel()
      if (wasDisabled && !latest.current.disabled && wheelHeld && performance.now() - wheelLast < 1000) {
        wheelLast = performance.now()
        wheelFrames = 0
        counting ||= requestAnimationFrame(countFrames)
      }
      wasDisabled = latest.current.disabled
    }
    live.current = { invalidate, enable }
    /** The renderer chosen and why, or why none started: what inspection reports. */
    let chosen: Chosen | null = null, refused = ""
    const project = store.projectId

    // Run context for a card's progress line: its machine, what it waits on, an install for its tool (RunFace's inputs).
    // Each run's full read asked once for each state it was seen in: asked again when it fails or the run moves on. Asked once only, a read
    // that failed left the card without its request for the whole run, and its references never drawn (references, e2e 44012485586).
    const asked = new Map<number, string>()
    const merged = new WeakMap<object, { full: object; run: NonNullable<ReturnType<CanvasStore["get"]>>["run"] }>()
    const machinesKey = machinesQuery(client).queryKey
    let cachedMachines = queries.getQueryData(machinesKey)
    const cachedRuns = new Map<number, Run | undefined>()
    if (store.projectId) {
      for (const query of queries.getQueryCache().findAll({ queryKey: ["project-run", store.projectId] })) {
        const key = query.queryKey
        if (key[3] === "full" && key[4] === 0 && typeof key[2] === "number") {
          cachedRuns.set(key[2], query.state.data as Run | undefined)
        }
      }
    }
    // Memoized by its inputs' identities: a frame recomputes no card's context unless its view, the machines or its run's read changed.
    const contexts = new WeakMap<object, { machines: unknown; full: unknown; tools: unknown; value: RunContext | undefined }>()
    const contextOf = (view: NonNullable<ReturnType<CanvasStore["get"]>>): RunContext | undefined => {
      const machinesData = cachedMachines
      const fullData = view.run && store.projectId ? cachedRuns.get(view.run.number) : undefined
      const toolsData = store.tools.get()
      const held = contexts.get(view)
      if (held && held.machines === machinesData && held.full === fullData && held.tools === toolsData) return held.value
      const value = contextFresh(view, machinesData, fullData, toolsData)
      contexts.set(view, { machines: machinesData, full: fullData, tools: toolsData, value })
      return value
    }
    const contextFresh = (
      view: NonNullable<ReturnType<CanvasStore["get"]>>,
      machinesData: MachineList | undefined,
      full: Run | undefined,
      toolsData: ReturnType<CanvasStore["tools"]["get"]>,
    ): RunContext | undefined => {
      const machines = machinesData?.machines ?? []
      let run = view.run
      const rendering = view.asset?.standing === "making" || view.ui.queued || isRenderAsked(view) || Boolean(glimpseOf(view))
      if (run && store.projectId && rendering) {
        // Only what the live run lacks: its request. The live run's own fields (queue position, stage) always win.
        if (full) {
          const held = merged.get(run)
          if (held?.full === full) run = held.run
          else { const live = run; run = { ...live, request: full.request }; merged.set(live, { full, run }) }
        }
        else if (asked.get(run.number) !== run.status) {
          asked.set(run.number, run.status)
          const number = run.number
          const query = runFullQuery(client, store.projectId, number, 0)
          void queries.ensureQueryData(query).then((data) => { cachedRuns.set(number, data); invalidate() }, () => { asked.delete(number); setTimeout(invalidate, 1000) })
        }
      }
      const machine = run?.machine ? machines.find((m) => m.name === run.machine) : undefined
      const on = run ? waitsOnOf(ownActivity(machine, store.projectId), run) : undefined
      const tool = view.asset?.tool ? toolsData.get(view.asset.tool) : undefined
      const installing = run ? undefined : installingOf(machines, tool?.installs ?? tool?.package, store.projectId)
      return run || installing ? { run, machine, on, installing: installing?.operation, installingOn: installing?.machine } : undefined
    }

    const placeWorld = () => {
      const view = board.camera.getViewport()
      if (world.current) world.current.style.transform = `translate(${view.x}px,${view.y}px) scale(${view.zoom})`
    }
    // What's typed over a box (its name) fades with it as Focus opens and closes.
    const fadeWorld = () => {
      for (const over of world.current?.children ?? []) {
        const element = over as HTMLElement, faded = board.fade.of(element.dataset.id ?? "")
        element.style.opacity = faded < 1 ? String(faded) : ""
        element.style.visibility = faded > 0 ? "" : "hidden"
        element.inert = faded < 1
      }
    }

    const tick = (delta: number, took = delta) => {
      if (stopped || !renderer || !viewport || !scene) return
      if (!visible()) { stop(); return }
      const began = performance.now()
      if (open.read < 0 && store.hasRead) open.read = frames
      let moving = false, fading = false
      try {
        viewport.update(delta)
        // A glide (a zoom step, a fit) runs in real time where frames are slow: the rest of a long frame moves it on, never stretching it
        // out. Coasting keeps the 100 ms step, so a flick never jumps.
        if (took > delta) (viewport.plugins.get("animate") as { update(elapsed: number): void } | null)?.update(took - delta)
        // Focus's fade keeps the move's time: the same frames, the same milliseconds.
        fading = board.fade.moving
        board.fade.advance(took)
        moving = board.camera.sync()
      } catch (error) { console.error("Camera:", error) }
      if (moving) placeWorld()
      let updatedScene = false
      if (dirty || moving || animating || fading || board.fade.moving) {
        dirty = false
        paintOnly = false
        try {
          cachedMachines = queries.getQueryData(machinesKey)
          const hidden = new Set<string>()
          const focus = store.focusedName.get()
          if (focus && !store.focusEntering.get()) hidden.add(focus)
          const result = scene.update({ moving: board.camera.isMoving, camera: board.camera.getViewport(), width, height, dpr: devicePixelRatio || 1, settled: !board.camera.isMoving, slow, theme: theme.get() === "dark" ? "dark" : "paper", now: performance.now(), hidden, offering: element.closest(".stage")?.hasAttribute("data-offering") ?? false })
          updatedScene = true
          animating = result.animating
          pulseOnly = result.pulseOnly
          fadeWorld()
          clearTimeout(wakeTimer)
          if (result.wake !== null) wakeTimer = setTimeout(invalidate, result.wake)
        } catch (error) { console.error("Scene:", error) }
      } else if (paintOnly) {
        paintOnly = false
      }
      // A frame always presents, whatever a card did: the canvas never freezes. One with nothing to draw over a canvas already blank (a project
      // on its way) isn't drawn: a software compositor copies the whole canvas each frame, and the project's read waited behind it (cl-1018).
      const blank = scene.blank, paint = !(blank && shownBlank)
      shownBlank = blank
      const updated = performance.now()
      if (paint) { renderer.render(stage); frames++ }
      if (store.hasRead && updatedScene && frames > 0) readDrawn = true
      if (paint && open.read >= 0 && open.previews < 0) {
        const rendered = performance.now(), held = scene.coverage
        if (open.log.length < 24) open.log.push([Math.round(began), Math.round(updated - began), Math.round(rendered - updated)])
        if (open.cards < 0 && held.inView > 0 && held.built >= held.inView) open.cards = frames - open.read
        // Previews: the frames that drew more pictures than the one before, until all are drawn; a frame an animation alone asked for (the
        // loading pulse on a GPU) draws none and isn't counted.
        if (held.pictured > pictured) drewMore++
        pictured = held.pictured
        if (open.cards >= 0 && held.pictured >= held.wanting) open.previews = drewMore
      }
      if (!board.camera.hasDrawn && (readDrawn || [...scene.views()].length > 0)) board.camera.markDrawn()
      if (!dirty && !paintOnly && !moving && !animating && !board.camera.isMoving && !board.fade.moving) stop()
    }

    const ready = async () => {
      const taken = await takeRenderer(width, height)
      const made = taken.renderer
      if (stopped) { made.destroy({ removeView: true }); return }
      renderer = made
      chosen = taken
      if (taken.backend === "webgl") {
        const gl = "gl" in made ? (made as unknown as { gl: WebGLRenderingContext }).gl : null
        media.setUploader((source) => {
          if (stopped || lost || gl?.isContextLost()) return false
          made.texture.initSource(source)
          return true
        })
      }
      // No global move walks every card on every pointer move: Interaction listens to the window while it holds a press.
      made.events.features.globalMove = false
      made.canvas.className = "canvas-pixels canvas-pane"
      element.prepend(made.canvas)
      const contextLost = (event: Event) => { event.preventDefault(); lost = true; setLostGraphics(true); enable() }
      // A context given back holds none of what was drawn, and Pixi's own restore left some pictures black (cl-1043): the canvas starts over
      // on a new renderer and context, from the board and the store, with no reload.
      const contextRestored = () => { lost = false; restart = true; setLostGraphics(false); setGeneration((count) => count + 1) }
      made.canvas.addEventListener("webglcontextlost", contextLost)
      made.canvas.addEventListener("webglcontextrestored", contextRestored)
      stops.push(() => { made.canvas.removeEventListener("webglcontextlost", contextLost); made.canvas.removeEventListener("webglcontextrestored", contextRestored) })
      viewport = new PixiViewport({ screenWidth: width, screenHeight: height, events: made.events, noTicker: true, passiveWheel: false, ignoreWheelFromOtherElements: true, disableOnContextMenu: true })
      // The stage clips input in screen pixels. A second hit area in world coordinates can use a stale Pixi transform
      // when the camera moves without painting a new frame, as it does on an empty board.
      viewport.forceHitArea = { contains: () => true }
      viewport.enableRenderGroup()
      viewport.cursor = "grab"
      viewport.drag({ wheel: true }).pinch().wheel({ wheelZoom: false, trackpadPinch: true, smooth: false }).decelerate({ friction: 0.93 }).clampZoom({ minScale: MIN_ZOOM, maxScale: MAX_ZOOM }).clamp({ left: WORLD_MIN, right: WORLD_MAX, top: WORLD_MIN, bottom: WORLD_MAX, underflow: "center" })
      // A gesture moves the viewport between ticks; it starts one.
      viewport.on("moved", invalidate).on("zoomed", invalidate)
      stage.hitArea = new Rectangle(0, 0, width, height)
      // Over the world, in screen pixels: the selection's and the hover's rings.
      const overlay = new Container({ eventMode: "none" })
      stage.addChild(viewport, overlay)
      const layer = new Container({ eventMode: "passive" })
      viewport.addChild(layer)
      scene = new Scene({ world: layer, overlay, board, store, client, media, software: taken.backend === "canvas", invalidate, paintOnly: requestPaint, contextOf })
      board.camera.wake = board.fade.wake = invalidate
      stops.push(board.camera.bind(element, viewport), () => { board.camera.wake = board.fade.wake = () => {} })
      // The held stream's events stop here; the page's own (Focus's zoom) go on.
      const wheel = (event: WheelEvent) => { if (wheelHeld) { event.stopImmediatePropagation(); event.preventDefault() } }
      addEventListener("wheel", followWheel, { capture: true, passive: true })
      element.addEventListener("wheel", wheel, { capture: true, passive: false })
      stops.push(() => { removeEventListener("wheel", followWheel, { capture: true }); element.removeEventListener("wheel", wheel, { capture: true }); cancelAnimationFrame(counting) })
      interaction = createInteraction({
        root: element, stage, viewport, camera: board.camera, board, store, hitOf,
        scene: {
          setHover: (hit) => {
            scene?.setHover(hit)
            // A truncated name reads whole on hover (zoom-never-moves-nodes), its dots/note controls what they mean: the browser's own tooltip.
            const view = hit && (hit.part === "title" || hit.part === "dot" || hit.part === "collapse" || hit.part === "detach") ? store.get(hit.name) : undefined
            const said = view && (
              hit?.part === "title" ? view.localName
                : hit?.part === "collapse" ? (view.ui.collapsed ? "Expand note" : "Collapse note")
                  : hit?.part === "detach" ? (view.ui.attachedTo ? `Detach from ${view.ui.attachedTo}` : "Detach note")
                    : dotsSaid(view)
            )
            if (said) element.title = said
            else element.removeAttribute("title")
          }, setResize: (name, label) => scene?.setResize(name, label), setMarquee: (box) => scene?.setMarquee(box), leadsOf: (name) => scene?.leadsOf(name) },
        props: () => latest.current, invalidate,
      })
      const resize = new ResizeObserver(() => {
        width = element.clientWidth; height = element.clientHeight
        board.camera.measure()
        if (width > 0 && height > 0 && renderer && viewport) { renderer.resize(width, height, devicePixelRatio || 1); viewport.resize(width, height); stage.hitArea = new Rectangle(0, 0, width, height); invalidate() }
      })
      resize.observe(element)
      stops.push(() => resize.disconnect())
      // A move to a screen of another density re-renders sharp.
      let density: MediaQueryList | null = null
      const watchDensity = () => {
        density?.removeEventListener("change", densityChanged)
        density = matchMedia(`(resolution: ${devicePixelRatio || 1}dppx)`)
        density.addEventListener("change", densityChanged)
      }
      const densityChanged = () => { renderer?.resize(width, height, devicePixelRatio || 1); watchDensity(); invalidate() }
      watchDensity()
      stops.push(() => density?.removeEventListener("change", densityChanged))
      enable()
      // One frame now: Pixi's events hit-test what was last rendered, and a pointer can move before the first tick.
      renderer.render(stage)
      frames++
      shownBlank = scene.blank
      latest.current.onReady?.()
      setFailed(null)
      invalidate()
    }
    void ready().catch((error) => { refused = error instanceof Error ? error.message : String(error); if (!stopped) setFailed(refused) })

    // What the page shows outside the GPU: the name field over its box, and the accessible list of every card.
    let prevCards: CardSummary[] = []
    const prevCardsById = new Map<string, CardSummary>()
    let cardsFrame = 0
    let overlaysFrame = 0
    let prevOverlaysEmpty = true
    const sameOverlays = (a: typeof overlays, b: typeof overlays) =>
      a.length === b.length && a.every((one, i) => {
        const other = b[i]
        return one.id === other.id && one.name === other.name && one.draft === other.draft
          && one.box.x === other.box.x && one.box.y === other.box.y && one.box.w === other.box.w && one.box.under === other.box.under
      })
    const sameCards = (a: CardSummary[], b: CardSummary[]) =>
      a.length === b.length && a.every((one, i) => one === b[i])
    const publishOverlays = () => {
      const drafts = store.draftIds
      if (!drafts.size) {
        if (!prevOverlaysEmpty) {
          prevOverlaysEmpty = true
          setOverlays((previous) => (previous.length ? [] : previous))
        }
        return
      }
      const next: typeof overlays = []
      // The box open in Focus has its fields there; the canvas draws none over it.
      const focused = store.focusedName.get()
      for (const id of drafts) {
        const node = board.getNode(id)
        if (!node) continue
        const view = store.get(node.data.name)
        if (!view || view.ui.draftName === undefined || node.data.name === focused) continue
        const body = pictureBox({ id: node.id, name: node.data.name, box: node.bounds, view, selected: Boolean(node.selected) })
        next.push({ id: node.id, name: node.data.name, draft: view.ui.draftName, box: { x: node.bounds.x, y: node.bounds.y, w: node.bounds.w, under: body.y + body.h - node.bounds.y } })
      }
      prevOverlaysEmpty = next.length === 0
      setOverlays((previous) => (sameOverlays(previous, next) ? previous : next))
    }
    const scheduleOverlays = () => {
      if (!store.draftIds.size && prevOverlaysEmpty) return
      if (overlaysFrame) return
      overlaysFrame = requestAnimationFrame(() => {
        overlaysFrame = 0
        if (!stopped) publishOverlays()
      })
    }
    const publishCards = (changed?: ReadonlySet<string>) => {
      const nodes = board.getNodes()
      // Fast path during drags: if count is unchanged and no changed node altered its name or selection, skip O(N) rebuild.
      // Pure reorders emit changed.size === 0 and must still rebuild order.
      if (changed && changed.size > 0 && nodes.length === prevCards.length) {
        let relevant = false
        for (const id of changed) {
          const node = board.getNode(id)
          const was = prevCardsById.get(id)
          if (!node || !was || was.name !== node.data.name || was.selected !== Boolean(node.selected)) {
            relevant = true
            break
          }
        }
        if (!relevant) return
      }
      const list: CardSummary[] = nodes.map((node) => {
        const view = store.get(node.data.name)
        const state = view ? viewState(view) : null
        const going = Boolean(view?.asset && !placingOf(view) && (view.asset.standing === "making" || view.ui.queued || isRenderAsked(view)))
        const label = `${view?.localName ?? node.data.name}${state ? `, ${state}` : ""}`
        const selected = Boolean(node.selected)
        const was = prevCardsById.get(node.id)
        if (was && was.name === node.data.name && was.label === label && was.selected === selected && was.cancel === going) return was
        return { id: node.id, name: node.data.name, label, selected, cancel: going }
      })
      if (!sameCards(prevCards, list)) {
        prevCards = list
        prevCardsById.clear()
        for (const item of list) prevCardsById.set(item.id, item)
        setCards(list)
      }
    }
    const scheduleCards = () => {
      if (cardsFrame) return
      cardsFrame = requestAnimationFrame(() => {
        cardsFrame = 0
        if (!stopped) publishCards()
      })
    }
    const publishDom = () => {
      publishOverlays()
      publishCards()
    }
    let announced = ""
    const announcedSelected = new Set<string>()
    const announce = (changed?: ReadonlySet<string>) => {
      if (changed && changed.size > 0) {
        let selectionChanged = false
        for (const id of changed) {
          const node = board.getNode(id)
          if (Boolean(node?.selected) !== announcedSelected.has(id)) {
            selectionChanged = true
            break
          }
        }
        if (!selectionChanged) return
      }
      const nodes = board.getNodes().filter((node) => node.selected)
      const key = nodes.map((node) => node.id).join(" ")
      if (key !== announced) {
        announced = key
        announcedSelected.clear()
        for (const node of nodes) announcedSelected.add(node.id)
        latest.current.onSelectionChange({ nodes })
        // The selected box, said by name to a screen reader as the arrows walk the boxes.
        const first = nodes[0]
        setSaid(first ? store.get(first.data.name)?.localName ?? first.data.name : "")
      }
    }
    stops.push(
      () => { if (cardsFrame) { cancelAnimationFrame(cardsFrame); cardsFrame = 0 } },
      () => { if (overlaysFrame) { cancelAnimationFrame(overlaysFrame); overlaysFrame = 0 } },
      board.subscribeNodes((changed) => { announce(changed); scheduleOverlays(); publishCards(changed); invalidate() }),
      // A move of the camera ends a hover: what was under the pointer has moved; a new one comes with the pointer's next move.
      board.camera.subscribeCamera(() => { placeWorld(); if (scene?.hovered) scene.setHover(null); latest.current.onMoveStart?.() }),
      // ...and the pointer's next move over a still canvas brings back what it rests on.
      (() => {
        const rehover = () => { const hit = interaction?.state().hover; if (hit && !scene?.hovered && !board.camera.isMoving) scene?.setHover(hit) }
        element.addEventListener("pointermove", rehover, { passive: true })
        return () => element.removeEventListener("pointermove", rehover)
      })(),
      board.camera.subscribeCameraEnd((view) => { TexturePool.clear(true); latest.current.onMoveEnd(null, view); invalidate() }),
      store.sceneRevision.subscribe(() => { scheduleOverlays(); scheduleCards(); invalidate() }),
      store.tools.subscribe(invalidate), store.names.subscribe(invalidate), store.snapPreview.subscribe(invalidate), store.focusedName.subscribe(() => publishOverlays()), theme.subscribe(invalidate), carried.subscribe(invalidate),
      tabShown.subscribe(() => { enable(); invalidate() }),
      onFontsLoaded(() => { scene?.redrawAll(); invalidate() }),
      queries.getQueryCache().subscribe((event) => {
        const key = event.query.queryKey
        if (key[0] === "machines") {
          if (event.type === "updated" || event.type === "removed") {
            cachedMachines = queries.getQueryData(machinesKey)
            if (event.type === "updated" && event.action.type === "success") invalidate()
          }
          return
        }
        if (key[0] === "project-run" && key[1] === store.projectId && key[3] === "full" && key[4] === 0 && typeof key[2] === "number") {
          if (event.type === "removed") {
            cachedRuns.delete(key[2])
          } else if (event.type === "updated") {
            cachedRuns.set(key[2], event.query.state.data as Run | undefined)
            if (event.action.type === "success") invalidate()
          }
          return
        }
        if (event.type === "updated" && event.action.type === "success" && key[0] === "project-run" && key[1] === store.projectId) {
          invalidate()
        }
      }),
    )
    publishDom()
    placeWorld()
    // What lies at a client point for a drop: the topmost box whose body is there, past any box being carried.
    const unbindCanvasAt = store.bindPorts({
      canvasAt: (x, y) => {
        if (!visible()) return null
        const top = document.elementFromPoint(x, y)
        if (!top || !element.contains(top)) return null
        const point = board.camera.screenToWorld({ x, y })
        const under = board.query({ x: point.x, y: point.y, w: 0, h: 0 }).reverse()
        const found = under.sort((a, b) => Number(Boolean(b.selected)) - Number(Boolean(a.selected))).find((node) => {
          const view = store.get(node.data.name)
          if (!view || store.isDragging(node.data.name)) return false
          const body = pictureBox({ id: node.id, name: node.data.name, box: node.bounds, view, selected: Boolean(node.selected) })
          return point.x >= body.x && point.x <= body.x + body.w && point.y >= node.bounds.y && point.y <= body.y + body.h
        })
        return found?.data.name ?? null
      },
    })
    stops.push(unbindCanvasAt)
    Object.defineProperty(element, "canvasInspection", {
      configurable: true,
      value: inspection({ board, store, scene: () => scene, interaction: () => interaction, media, frames: () => frames, open: () => open, ticking: () => running, renderer: () => renderer, graphics: () => chosen ? { backend: chosen.backend, why: chosen.why, gpu: chosen.gpu, state: "ready" as const } : { backend: "none" as const, state: refused ? "failed" as const : "starting" as const, refused }, retired: () => stopped }),
    })
    return () => {
      stopped = true
      clearTimeout(wakeTimer)
      stop()
      interaction?.destroy()
      for (const stop of stops) stop()
      scene?.destroy()
      media.destroy()
      stage.destroy({ children: true })
      TexturePool.clear(true)
      // A project switch keeps the page's one renderer and context (its textures are already gone with the scene and media); a lock or a
      // sign-out loses the context whole, so nothing of a private project's pictures stays on the card.
      const locked = signedOut.get() || store.projectId === null || (project !== null && bridge.projectEpoch(project) !== projectEpoch)
      if (renderer && chosen && !locked && !restart) parkRenderer(chosen)
      else {
        // Pixi's destroy loses the GL context itself; one already lost isn't lost again (WebKit logs that as an error).
        const gl = renderer && "gl" in renderer ? (renderer as unknown as { gl: WebGLRenderingContext; context: { extensions: { loseContext?: unknown } } }) : null
        if (gl?.gl.isContextLost()) gl.context.extensions.loseContext = undefined
        renderer?.destroy({ removeView: true })
      }
      forgetMeasurements()
      delete (element as HTMLDivElement & { canvasInspection?: unknown }).canvasInspection
      live.current = { invalidate: () => {}, enable: () => {} }
    }
  }, [board, store, client, queries, projectEpoch, loggedOut, generation])

  return <div ref={root} className="canvas-root" tabIndex={0} role="region" aria-label="Project canvas" aria-describedby={helpId}>
    {props.children}
    <div ref={world} className="canvas-world">
      {overlays.map(({ id, name, draft, box }) => <div key={name} className="canvas-over" data-id={id} style={{ left: box.x, top: box.y, width: box.w }}>
        {draft !== undefined && <div className="canvas-name card"><div className="head" style={{ height: HEAD }}>
          <NameField name={name} draft={draft} onCancel={() => { if (placingOf(store.get(name))) store.cancel(name); else store.patchUi(name, { draftName: undefined }) }} />
        </div></div>}
      </div>)}
    </div>
    <ul className="canvas-cards sr-only" role="listbox" aria-label="Boxes on the canvas" aria-multiselectable="true">
      {cards.map((card) => <CardOption key={card.name} card={card} />)}
    </ul>
    {/* What the drawn Cancel does, for a keyboard or a screen reader. */}
    <div className="canvas-actions sr-only" role="group" aria-label="Renders on the canvas">
      {cards.filter((card) => card.cancel).map((card) => <CardCancelAction key={card.name} name={card.name} store={store} />)}
    </div>
    <span id={helpId} className="sr-only">Use the arrow keys to pick a box, Enter to open it and Escape to go back. Drag empty space to move around, or Shift-drag to select several boxes.</span>
    <span className="sr-only" aria-live="polite">{said}</span>
    {lostGraphics && <div className="empty-canvas" role="alert"><p>The browser stopped drawing the canvas. It comes back as soon as the browser restores its graphics.</p></div>}
    {failed && <div className="empty-canvas" role="alert"><p>This browser couldn't draw the canvas ({failed}). Turn on hardware acceleration in its settings, or open this page in another browser.</p></div>}
  </div>
}
