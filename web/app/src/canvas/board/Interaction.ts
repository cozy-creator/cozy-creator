// Thin DOM/Pixi event adapter over the pure `gestureFsm` state machine (#4650).
// Every pointer/cancel transition delegates to `stepGesture()` and executes returned `GestureCommand`s.
import type { Container, FederatedPointerEvent } from "pixi.js"
import type { Viewport as PixiViewport } from "pixi-viewport"
import { takesKeys } from "../../ui/press"
import { placingOf, type CanvasStore, type ElementNode } from "../CanvasStore"
import type { Box } from "../graph"
import { aspectOf, bodyBox, bodyWidth, NARROWEST, watched, WIDEST } from "../shown"
import type { Board } from "./Board"
import type { Camera } from "./Camera"
import {
  activePointerId, INITIAL_GESTURE_STATE, isCameraHeld, PART_TAP_HANDLERS, readingOrder, stepGesture,
  type GestureCommand, type GestureEnv, type GestureEvent, type GestureState, type TapContext, type TapRecord,
} from "./gestureFsm"
import type { StageProps } from "./Stage"

export type Part = "body" | "title" | "delete" | "cancel" | "corner" | "untool" | "dot" | "waits" | "collapse" | "detach"
export interface Hit { name: string; part: Part }

export interface InteractionOptions {
  /** `.canvas-root`: keyboard focus. Keys are heard on window, as the page's other shortcuts are. */
  root: HTMLElement
  /** `eventMode: "static"`, its hit area the screen: every card part's events bubble to it. */
  stage: Container
  /** Background pan, pinch and wheel: the camera's. */
  viewport: PixiViewport
  /** `hold`s the viewport's drag while a press is this module's. */
  camera: Camera
  board: Board
  store: CanvasStore
  /** The card part a display object belongs to, or null for the background. */
  hitOf(target: Container | null): Hit | null
  scene: { setHover(hit: Hit | null): void; setResize(name: string | null, label?: string): void; setMarquee(box: Box | null): void; leadsOf(name: string): { machine: string; on: string } | undefined }
  /** The surface's latest props. */
  props(): StageProps
  invalidate(): void
}

export interface Interaction {
  cancel(): void
  destroy(): void
  state(): { pointerDown: boolean; dragging: boolean; marquee: boolean; resizing: string | null; hover: Hit | null; locked: boolean }
}

interface CommandIo { federated?: FederatedPointerEvent; pointer?: PointerEvent; keyboard?: KeyboardEvent }
type CommandExecutors = { [K in GestureCommand["type"]]: (cmd: Extract<GestureCommand, { type: K }>, io: CommandIo) => void }
const ARROW_STEP: Record<string, number> = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }

export function createInteraction(o: InteractionOptions): Interaction {
  const { root, stage, camera, board, store, scene } = o
  let gesture: GestureState = INITIAL_GESTURE_STATE
  let hover: Hit | null = null
  let under: Hit | null = null
  let space = false
  let finger = false
  let lastCardTap: TapRecord | null = null
  let lastPaneTap: TapRecord | null = null
  let listeningMove = false
  const touches = new Set<number>()

  const native = (e: FederatedPointerEvent) => e.nativeEvent as PointerEvent
  const client = (e: { clientX: number; clientY: number }) => ({ x: e.clientX, y: e.clientY })
  const locked = () => Boolean(o.props().locked)

  // A finger's flick carries the canvas on; a mouse's or pen's pan stops where it's let go.
  const syncCamera = () => camera.hold(isCameraHeld(gesture), gesture.kind === "idle" || finger)
  const syncMoveListener = () => {
    const need = activePointerId(gesture) !== null
    if (need === listeningMove) return
    listeningMove = need
    if (need) window.addEventListener("pointermove", move)
    else window.removeEventListener("pointermove", move)
  }

  const setHover = (hit: Hit | null) => {
    if (hover?.name === hit?.name && hover?.part === hit?.part) return
    hover = hit
    scene.setHover(hit)
    o.invalidate()
  }

  const capture = (e: FederatedPointerEvent) => {
    const target = e.nativeEvent.target
    if (target instanceof Element && e.pointerType !== "touch") target.setPointerCapture?.(e.pointerId)
  }
  const release = (e: FederatedPointerEvent) => {
    const target = e.nativeEvent.target
    if (target instanceof Element && target.hasPointerCapture?.(e.pointerId)) target.releasePointerCapture(e.pointerId)
  }

  const refit = () => {
    const owner = store.inPlace
    if (!owner) return
    owner.pulled = false
    requestAnimationFrame(() => { if (store.inPlace === owner) store.ports.fitHere(true) })
  }

  const tapContextFor = (name: string, modified: boolean): TapContext => ({
    name,
    modified,
    remove: (names) => store.remove(names),
    takeToolOff: (id) => store.takeToolOff(id),
    toggleCollapsed: (id) => store.toggleCollapsed(id),
    detachNote: (id) => store.detachNote(id),
    showWaited: (id) => { const leads = scene.leadsOf(id); if (leads) store.ports.showWaited(leads.machine, leads.on) },
    cancelNode: (id) => {
      const view = store.get(id), take = view && watched(view)
      if (placingOf(view)) store.cancel(id)
      else if (take) store.cancelTake(id, { id: take.id, run: take.run })
      else store.cancelRender(id)
    },
    openName: (id) => store.openName(id),
  })

  const buildEnv = (): GestureEnv => {
    const props = o.props()
    return {
      active: props.active,
      disabled: props.disabled,
      locked: Boolean(props.locked),
      spaceHeld: space,
      activeTouchCount: touches.size,
      lastCardTap,
      lastPaneTap,
      selectedIds: () => new Set(board.getNodes().filter((node) => node.selected).map((node) => node.id)),
      nodesForIds: (ids) => board.getNodes().filter((node) => ids.has(node.id)),
      followersOf: (nodes) => store.attachedNodesOf([...nodes]),
      nodeById: (id) => board.getNode(id),
      getViewport: () => camera.getViewport(),
      screenToWorld: (point) => camera.screenToWorld(point),
      queryBox: (box) => board.query(box).map((node) => node.id),
      resizeStartOf: (name) => {
        const view = store.get(name), pose = store.poseOf(name)
        return view && pose ? { startW: pose.w, startBodyW: bodyWidth(view, pose.w), startH: bodyBox(view, pose).w / aspectOf(view) } : null
      },
      isPointOnBox: (point) => board.getNodes().some((node) => {
        const box = store.boxOf(node.data.name)
        return Boolean(box && point.x >= box.x && point.x <= box.x + box.w && point.y >= box.y && point.y <= box.y + box.h)
      }),
      minWidth: NARROWEST,
      maxWidth: WIDEST,
    }
  }

  const executors: CommandExecutors = {
    focus_root: () => root.focus({ preventScroll: true }),
    capture_pointer: (_cmd, io) => { if (io.federated) capture(io.federated) },
    prevent_default: (_cmd, io) => { io.federated?.preventDefault(); io.keyboard?.preventDefault() },
    select: (cmd) => board.select(cmd.ids),
    set_viewport: (cmd) => { void camera.setViewport(cmd.viewport) },
    set_marquee: (cmd) => scene.setMarquee(cmd.box),
    start_resize: (cmd) => { if (store.inPlace) store.inPlace.pulled = true; scene.setResize(cmd.name) },
    resize_preview: (cmd) => { if (store.get(cmd.name)) { store.setWidth(cmd.name, cmd.width, false); scene.setResize(cmd.name) } },
    commit_resize: (cmd) => { if (cmd.width !== undefined) store.setWidth(cmd.name, cmd.width); scene.setResize(null); refit() },
    cancel_resize: (cmd) => { store.cancelPull(cmd.name, cmd.restoreWidth); scene.setResize(null); refit() },
    drag_start: (cmd, io) => { if (io.pointer) o.props().onDragStart(io.pointer, cmd.nodes[0], [...cmd.nodes]) },
    drag_move: (cmd, io) => {
      board.upsertNodes(cmd.all)
      if (!io.pointer) return
      const now = cmd.nodes.map((node) => board.getNode(node.id)).filter((node): node is ElementNode => Boolean(node))
      o.props().onDrag(io.pointer, now[0], now)
    },
    drag_stop: (cmd, io) => {
      if (!io.federated) return
      const live = cmd.nodes.map((one) => board.getNode(one.id) ?? one)
      o.props().onDragStop(native(io.federated), live[0], live)
    },
    drag_cancel: (cmd) => o.props().onDragCancel([...cmd.nodes]),
    tap_card: (cmd, io) => {
      const node = board.getNode(cmd.nodeId)
      if (!node || !io.federated) return
      const event = native(io.federated), props = o.props()
      props.onNodeClick(event, node)
      const consumed = PART_TAP_HANDLERS[cmd.part](tapContextFor(cmd.name, cmd.modified))
      if (!consumed && cmd.doubleTap) props.onNodeDoubleClick(event, node)
    },
    pane_click: () => o.props().onPaneClick(),
    pane_double_click: (cmd, io) => { if (io.federated) o.props().onPaneDoubleClick(native(io.federated), cmd.world) },
    record_card_tap: (cmd) => { lastCardTap = cmd.tap },
    record_pane_tap: (cmd) => { lastPaneTap = cmd.tap },
    clear_transient: () => { touches.clear(); lastCardTap = lastPaneTap = null; space = false; root.style.cursor = ""; setHover(null) },
    invalidate: () => o.invalidate(),
  }

  const dispatch = (event: GestureEvent, io: CommandIo = {}) => {
    const step = stepGesture(gesture, event, buildEnv())
    gesture = step.next
    syncMoveListener()
    for (const cmd of step.commands) (executors[cmd.type] as (c: GestureCommand, i: CommandIo) => void)(cmd, io)
    syncCamera()
  }

  const over = (e: FederatedPointerEvent) => {
    under = o.hitOf(e.target as Container | null)
    if (gesture.kind === "idle" && e.pointerType === "mouse") setHover(under)
  }
  const out = (e: FederatedPointerEvent) => {
    if (o.hitOf(e.target as Container | null)?.name === under?.name) under = null
    if (gesture.kind === "idle" && e.pointerType === "mouse") setHover(under)
  }

  const down = (e: FederatedPointerEvent) => {
    if (e.button > 1 || o.props().disabled || locked() || gesture.kind === "cropping") return
    // Capture field state BEFORE focusing root: root.focus() synchronously blurs an active inline NameField
    // (`store.acceptName()` -> `board.updateNode`), so hit/node resolution must happen after focus commits.
    const leftField = takesKeys(document.activeElement)
    root.focus({ preventScroll: true })
    if (gesture.kind === "idle") finger = e.pointerType === "touch"
    if (e.pointerType === "touch") touches.add(e.pointerId)
    const hit = o.hitOf(e.target as Container | null)
    const node = hit ? board.byName(hit.name) ?? null : null
    dispatch({
      type: "pointer_down", pointerId: e.pointerId, pointerType: e.pointerType, button: e.button, client: client(e),
      shiftKey: e.shiftKey, ctrlKey: e.ctrlKey, metaKey: e.metaKey, altKey: e.altKey, hit, node,
      leftField, now: performance.now(),
    }, { federated: e })
  }

  // Moves are heard on window only while a press owns a pointer: past canvas/window edges without Pixi globalMove overhead.
  const move = (e: PointerEvent) => {
    dispatch({ type: "pointer_move", pointerId: e.pointerId, client: client(e), altKey: e.altKey }, { pointer: e })
  }

  const up = (e: FederatedPointerEvent) => {
    if (e.pointerType === "touch") touches.delete(e.pointerId)
    if (activePointerId(gesture) !== e.pointerId) { syncCamera(); return }
    release(e)
    dispatch({
      type: "pointer_up", pointerId: e.pointerId, pointerType: e.pointerType, client: client(e),
      shiftKey: e.shiftKey, ctrlKey: e.ctrlKey, metaKey: e.metaKey, altKey: e.altKey, now: performance.now(),
    }, { federated: e })
    setHover(e.pointerType === "mouse" ? under : null)
  }

  const cancelled = (e: FederatedPointerEvent) => {
    if (e.pointerType === "touch") touches.delete(e.pointerId)
    dispatch({ type: "pointer_cancel", pointerId: e.pointerId })
  }

  const cancel = () => dispatch({ type: "cancel" })
  const onBlur = () => dispatch({ type: "blur" })
  const anchorNode = () => board.getNodes().find((node) => node.selected)

  const keyDown = (event: KeyboardEvent) => {
    if (takesKeys(event.target)) return
    if (event.key === "Escape" && gesture.kind !== "idle") { dispatch({ type: "escape" }, { keyboard: event }); return }
    const props = o.props()
    if (!props.active || props.disabled) return
    if (event.code === "Space") {
      space = true
      root.style.cursor = "grab"
      if (event.target === root || event.target === document.body) event.preventDefault()
      return
    }
    if (event.target !== root) return
    const anchor = anchorNode()
    if (event.key === "Enter") {
      const view = anchor ? store.get(anchor.data.name) : undefined
      if (anchor && view?.asset && !placingOf(view) && view.ui.draftName === undefined) {
        event.preventDefault(); event.stopImmediatePropagation()
        store.ports.openHere(anchor.data.name)
      }
      return
    }
    if (event.key === "ContextMenu" || (event.key === "F10" && event.shiftKey)) {
      if (!anchor) return
      event.preventDefault(); event.stopImmediatePropagation()
      const at = camera.worldToScreen({ x: anchor.bounds.x + anchor.bounds.w / 2, y: anchor.bounds.y + anchor.bounds.h / 2 })
      props.onNodeContextMenu(new MouseEvent("contextmenu", { clientX: at.x, clientY: at.y, cancelable: true }), anchor)
      return
    }
    const step = ARROW_STEP[event.key]
    if (!step) return
    event.preventDefault(); event.stopImmediatePropagation()
    const order = readingOrder(board.getNodes())
    const at = anchor ? order.findIndex((node) => node.id === anchor.id) : -1
    const next = at < 0 ? order[0] : order[Math.max(0, Math.min(order.length - 1, at + step))]
    if (next) { board.select([next.id]); void camera.fitView({ bounds: [next.bounds], maxZoom: camera.getViewport().zoom }) }
  }
  const keyUp = (event: KeyboardEvent) => { if (event.code === "Space") { space = false; root.style.cursor = "" } }

  const menu = (event: MouseEvent) => {
    const props = o.props()
    if (!props.active || props.disabled || locked() || !under) return
    const node = board.byName(under.name)
    if (node) props.onNodeContextMenu(event, node)
  }

  stage.on("pointerdowncapture", down)
  stage.on("pointerup", up)
  stage.on("pointerupoutside", up)
  stage.on("pointercancel", cancelled)
  stage.on("pointerover", over)
  stage.on("pointerout", out)
  root.addEventListener("contextmenu", menu)
  window.addEventListener("keydown", keyDown, true)
  window.addEventListener("keyup", keyUp, true)
  window.addEventListener("blur", onBlur)
  syncCamera()

  return {
    cancel,
    destroy() {
      cancel()
      stage.off("pointerdowncapture", down)
      window.removeEventListener("pointermove", move)
      listeningMove = false
      stage.off("pointerup", up)
      stage.off("pointerupoutside", up)
      stage.off("pointercancel", cancelled)
      stage.off("pointerover", over)
      stage.off("pointerout", out)
      root.removeEventListener("contextmenu", menu)
      window.removeEventListener("keydown", keyDown, true)
      window.removeEventListener("keyup", keyUp, true)
      window.removeEventListener("blur", onBlur)
    },
    state: () => ({
      pointerDown: activePointerId(gesture) !== null,
      dragging: gesture.kind === "dragging_nodes",
      marquee: gesture.kind === "marquee_selecting",
      resizing: gesture.kind === "resizing_node" ? gesture.name : null,
      hover,
      locked: locked(),
    }),
  }
}
