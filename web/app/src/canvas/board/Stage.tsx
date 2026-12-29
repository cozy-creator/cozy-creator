// Pixi's optional math methods, which its typings declare whether or not they're installed.
import "pixi.js/math-extras"
import { Container, Rectangle, type Renderer, TexturePool } from "pixi.js"
import { Viewport as PixiViewport } from "pixi-viewport"
import { memo, type ReactNode, useEffect, useId, useLayoutEffect, useRef, useState } from "react"
import { useQueryClient } from "@tanstack/react-query"
import { useConnection } from "../../app/Connection"
import { tabShown, useSignal } from "../../ui/signal"
import { theme } from "../../ui/theme"
import type { CanvasStore, ElementNode } from "../CanvasStore"
import { carried } from "../checkpoints"
import { NameField } from "../NameField"
import { HEAD, watched } from "../shown"
import type { Viewport } from "./Camera"
import { MAX_ZOOM, MIN_ZOOM, WORLD_MAX, WORLD_MIN } from "./Camera"
import { hitOf } from "./CardView"
import { useBoard } from "./context"
import { createDomBridge, hoverTitleOf, type CardSummary, type NameOverlay } from "./DomBridge"
import { inspection } from "./inspect"
import { createInteraction } from "./Interaction"
import { Media } from "./Media"
import { type Chosen, parkRenderer, takeRenderer } from "./renderer"
import { createRenderLoop } from "./RenderLoop"
import { createRunContextCache } from "./RunContextCache"
import { Scene } from "./Scene"
import { forgetMeasurements, onFontsLoaded } from "./text"
import { createWheelGuard } from "./WheelGuard"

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

/** The canvas composer: wires Pixi renderer, RenderLoop, WheelGuard, RunContextCache, DomBridge, Scene, and Interaction. */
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
  const [overlays, setOverlays] = useState<NameOverlay[]>([])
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
    let chosen: Chosen | null = null, refused = ""
    let width = element.clientWidth, height = element.clientHeight
    const project = store.projectId
    const stage = new Container({ eventMode: "static" })
    const stops: (() => void)[] = []

    const visible = () => latest.current.active && tabShown.get() && !lost
    const wheelGuard = createWheelGuard({ element, isDisabled: () => latest.current.disabled })

    const domBridge = createDomBridge({
      element,
      world: () => world.current,
      board,
      store,
      visible,
      onSelectionChange: (value) => latest.current.onSelectionChange(value),
      setSaid,
      setOverlays,
      setCards,
    })

    const renderLoop = createRenderLoop({
      board,
      stage,
      hasRead: () => store.hasRead,
      visible,
      renderer: () => renderer,
      viewport: () => viewport,
      scene: () => scene,
      onCameraMoved: domBridge.placeWorld,
      updateScene: (slow) => {
        runContext.refreshMachines()
        const hidden = new Set<string>()
        const focus = store.focusedName.get()
        if (focus && !store.focusEntering.get()) {
          hidden.add(focus)
          // Once Focus has settled, no canvas box should ever shine through behind it (including after external deletes).
          for (const node of board.getNodes()) hidden.add(node.data.name)
        }
        const result = scene!.update({
          moving: board.camera.isMoving,
          camera: board.camera.getViewport(),
          width,
          height,
          dpr: devicePixelRatio || 1,
          settled: !board.camera.isMoving,
          slow,
          theme: theme.get() === "dark" ? "dark" : "paper",
          now: performance.now(),
          hidden,
          offering: element.closest(".stage")?.hasAttribute("data-offering") ?? false,
        })
        domBridge.fadeWorld()
        return result
      },
    })

    const invalidate = () => renderLoop.invalidate()
    const requestPaint = () => renderLoop.requestPaint()

    const runContext = createRunContextCache({
      client,
      queries,
      projectId: () => store.projectId,
      tools: () => store.tools.get(),
      invalidate,
    })

    const media = new Media({ client, project: store.projectId ?? "", changed: invalidate, paintOnly: requestPaint })

    const enable = () => {
      const on = visible()
      media.setVisible(on)
      board.camera.setInteractionEnabled(on && !latest.current.disabled)
      if (!on) interaction?.cancel()
      wheelGuard.syncDisabled(latest.current.disabled)
    }
    live.current = { invalidate, enable }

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
      // No global move walks every card on every pointer move: Interaction listens to window while holding a press.
      made.events.features.globalMove = false
      made.canvas.className = "canvas-pixels canvas-pane"
      element.prepend(made.canvas)

      const contextLost = (event: Event) => { event.preventDefault(); lost = true; setLostGraphics(true); enable() }
      // Context restore starts fresh on a new renderer so Pixi textures never stay black (cl-1043).
      const contextRestored = () => { lost = false; restart = true; setLostGraphics(false); setGeneration((count) => count + 1) }
      made.canvas.addEventListener("webglcontextlost", contextLost)
      made.canvas.addEventListener("webglcontextrestored", contextRestored)
      stops.push(() => {
        made.canvas.removeEventListener("webglcontextlost", contextLost)
        made.canvas.removeEventListener("webglcontextrestored", contextRestored)
      })

      viewport = new PixiViewport({ screenWidth: width, screenHeight: height, events: made.events, noTicker: true, passiveWheel: false, ignoreWheelFromOtherElements: true, disableOnContextMenu: true })
      viewport.forceHitArea = { contains: () => true }
      viewport.enableRenderGroup()
      viewport.cursor = "grab"
      viewport.drag({ wheel: true }).pinch().wheel({ wheelZoom: false, trackpadPinch: true, smooth: false }).decelerate({ friction: 0.93 }).clampZoom({ minScale: MIN_ZOOM, maxScale: MAX_ZOOM }).clamp({ left: WORLD_MIN, right: WORLD_MAX, top: WORLD_MIN, bottom: WORLD_MAX, underflow: "center" })
      viewport.on("moved", invalidate).on("zoomed", invalidate)

      stage.hitArea = new Rectangle(0, 0, width, height)
      const overlay = new Container({ eventMode: "none" })
      stage.addChild(viewport, overlay)
      const layer = new Container({ eventMode: "passive" })
      viewport.addChild(layer)

      scene = new Scene({ world: layer, overlay, board, store, client, media, software: taken.backend === "canvas", invalidate, paintOnly: requestPaint, contextOf: runContext.contextOf })
      board.camera.wake = board.fade.wake = invalidate
      stops.push(board.camera.bind(element, viewport), () => { board.camera.wake = board.fade.wake = () => {} })

      interaction = createInteraction({
        root: element,
        stage,
        viewport,
        camera: board.camera,
        board,
        store,
        hitOf,
        scene: {
          setHover: (hit) => {
            scene?.setHover(hit)
            const tip = hoverTitleOf(hit, store)
            if (tip) element.title = tip
            else element.removeAttribute("title")
          },
          setResize: (name, label) => scene?.setResize(name, label),
          setMarquee: (box) => scene?.setMarquee(box),
          leadsOf: (name) => scene?.leadsOf(name),
        },
        props: () => latest.current,
        invalidate,
      })

      const resize = new ResizeObserver(() => {
        // Covered (cl-1067), it keeps its cards: seen again, they're there at once.
        if (!element.clientWidth || !element.clientHeight) return
        width = element.clientWidth
        height = element.clientHeight
        board.camera.measure()
        if (renderer && viewport) {
          renderer.resize(width, height, devicePixelRatio || 1)
          viewport.resize(width, height)
          stage.hitArea = new Rectangle(0, 0, width, height)
          invalidate()
        }
      })
      resize.observe(element)
      stops.push(() => resize.disconnect())

      // Re-render sharp when moving between displays of different pixel density.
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
      // One frame now so Pixi's hit-test boundary has a rendered scene before the first tick.
      renderLoop.renderInitial()
      latest.current.onReady?.()
      setFailed(null)
      invalidate()
    }
    void ready().catch((error) => { refused = error instanceof Error ? error.message : String(error); if (!stopped) setFailed(refused) })

    const rehover = () => {
      const hit = interaction?.state().hover
      if (hit && !scene?.hovered && !board.camera.isMoving) scene?.setHover(hit)
    }
    element.addEventListener("pointermove", rehover, { passive: true })

    stops.push(
      () => element.removeEventListener("pointermove", rehover),
      board.subscribeNodes((changed) => {
        domBridge.announce(changed)
        domBridge.scheduleOverlays()
        domBridge.publishCards(changed)
        invalidate()
      }),
      board.camera.subscribeCamera(() => {
        domBridge.placeWorld()
        if (scene?.hovered) scene.setHover(null)
        latest.current.onMoveStart?.()
      }),
      board.camera.subscribeCameraEnd((view) => { TexturePool.clear(true); latest.current.onMoveEnd(null, view); invalidate() }),
      store.sceneRevision.subscribe(() => { domBridge.scheduleOverlays(); domBridge.scheduleCards(); invalidate() }),
      store.tools.subscribe(invalidate),
      store.names.subscribe(invalidate),
      store.snapPreview.subscribe(invalidate),
      store.focusedName.subscribe(() => domBridge.publishOverlays()),
      theme.subscribe(invalidate),
      carried.subscribe(invalidate),
      tabShown.subscribe(() => { enable(); invalidate() }),
      onFontsLoaded(() => { scene?.redrawAll(); invalidate() }),
    )

    domBridge.publishAll()

    Object.defineProperty(element, "canvasInspection", {
      configurable: true,
      value: inspection({
        board,
        store,
        scene: () => scene,
        interaction: () => interaction,
        media,
        frames: () => renderLoop.frames,
        open: () => renderLoop.open,
        ticking: () => renderLoop.running,
        renderer: () => renderer,
        graphics: () =>
          chosen
            ? { backend: chosen.backend, why: chosen.why, gpu: chosen.gpu, state: "ready" as const }
            : { backend: "none" as const, state: refused ? "failed" as const : "starting" as const, refused },
        retired: () => stopped,
      }),
    })

    return () => {
      stopped = true
      renderLoop.destroy()
      interaction?.destroy()
      wheelGuard.destroy()
      runContext.destroy()
      domBridge.destroy()
      for (const stop of stops) stop()
      scene?.destroy()
      media.destroy()
      stage.destroy({ children: true })
      TexturePool.clear(true)
      // Project switches keep the parked renderer; vault locks or sign-outs destroy the context whole.
      const locked = signedOut.get() || store.projectId === null || (project !== null && bridge.projectEpoch(project) !== projectEpoch)
      if (renderer && chosen && !locked && !restart) parkRenderer(chosen)
      else {
        // Avoid losing an already-lost WebGL context again (WebKit logs that as an error).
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
          <NameField name={name} draft={draft} onCancel={() => store.cancelName(name)} />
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
