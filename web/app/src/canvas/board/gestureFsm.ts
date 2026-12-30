// Pure, zero-DOM pointer-gesture finite state machine for canvas interaction (#4650).
// Every transition is deterministic: `stepGesture(state, event, env) -> { next, commands }`.
import type { ElementNode } from "../CanvasStore"
import type { Box } from "../graph"
import { WORLD_MAX, WORLD_MIN, type Point, type Viewport } from "./Camera"
import type { Hit, Part } from "./CardView"

/** A press that moved less than this, in screen pixels, is a tap. */
export const TAP_PX = 4
/** A card drag begins this far from its press, in screen pixels. */
export const DRAG_PX = 3
export const DOUBLE_MS = 500
export const DOUBLE_PX = 16
export const DEFAULT_MIN_WIDTH = 160
export const DEFAULT_MAX_WIDTH = 1600

/** Parts whose tap performs a direct card action and neither drags the card nor opens Focus on double-tap. */
const ACTION_PARTS: ReadonlySet<Part> = new Set(["delete", "cancel", "untool", "waits", "collapse", "detach", "more"])

export type PanSource = "space" | "middle" | "background" | "touch_card"
export interface TapRecord { readonly name?: string; readonly at: number; readonly x: number; readonly y: number }

export type GestureState =
  | { readonly kind: "idle" }
  | { readonly kind: "panning"; readonly pointerId: number; readonly origin: Point; readonly startCamera: Viewport; readonly source: PanSource; readonly leftField?: boolean; readonly touchCard?: { readonly hit: Hit; readonly nodeId: string } }
  | { readonly kind: "marquee_selecting"; readonly pointerId: number; readonly origin: Point; readonly worldStart: Point; readonly additive: ReadonlySet<string>; readonly box: Box }
  | { readonly kind: "card_pressed"; readonly pointerId: number; readonly hit: Hit; readonly node: ElementNode; readonly origin: Point; readonly worldStart: Point; readonly nodes: readonly ElementNode[]; readonly followers: readonly ElementNode[]; readonly draggable: boolean }
  | { readonly kind: "dragging_nodes"; readonly pointerId: number; readonly origin: Point; readonly worldStart: Point; readonly nodes: readonly ElementNode[]; readonly followers: readonly ElementNode[] }
  | { readonly kind: "resizing_node"; readonly pointerId: number; readonly name: string; readonly origin: Point; readonly zoom: number; readonly startW: number; readonly startBodyW: number; readonly startH: number; readonly currentW?: number }
  | { readonly kind: "cropping"; readonly name: string }

export const INITIAL_GESTURE_STATE: GestureState = { kind: "idle" }

export type GestureEvent =
  | { readonly type: "pointer_down"; readonly pointerId: number; readonly pointerType: string; readonly button: number; readonly client: Point; readonly shiftKey: boolean; readonly ctrlKey: boolean; readonly metaKey: boolean; readonly altKey: boolean; readonly hit: Hit | null; readonly node: ElementNode | null; readonly leftField: boolean; readonly now: number }
  | { readonly type: "pointer_move"; readonly pointerId: number; readonly client: Point; readonly altKey: boolean }
  | { readonly type: "pointer_up"; readonly pointerId: number; readonly pointerType: string; readonly client: Point; readonly shiftKey: boolean; readonly ctrlKey: boolean; readonly metaKey: boolean; readonly altKey: boolean; readonly now: number }
  | { readonly type: "pointer_cancel"; readonly pointerId: number }
  | { readonly type: "pinch_abort" }
  | { readonly type: "escape" }
  | { readonly type: "blur" }
  | { readonly type: "cancel" }
  | { readonly type: "enter_crop"; readonly name: string }
  | { readonly type: "exit_crop" }

export type GestureCommand =
  | { readonly type: "focus_root" }
  | { readonly type: "capture_pointer" }
  | { readonly type: "prevent_default" }
  | { readonly type: "select"; readonly ids: readonly string[] }
  | { readonly type: "set_viewport"; readonly viewport: Viewport }
  | { readonly type: "set_marquee"; readonly box: Box | null }
  | { readonly type: "start_resize"; readonly name: string }
  | { readonly type: "resize_preview"; readonly name: string; readonly width: number }
  | { readonly type: "commit_resize"; readonly name: string; readonly width?: number }
  | { readonly type: "cancel_resize"; readonly name: string; readonly restoreWidth: number }
  | { readonly type: "drag_start"; readonly nodes: readonly ElementNode[] }
  | { readonly type: "drag_move"; readonly all: readonly ElementNode[]; readonly nodes: readonly ElementNode[]; readonly altCopy: boolean }
  | { readonly type: "drag_stop"; readonly nodes: readonly ElementNode[]; readonly altCopy: boolean }
  | { readonly type: "drag_cancel"; readonly nodes: readonly ElementNode[] }
  | { readonly type: "tap_card"; readonly nodeId: string; readonly name: string; readonly part: Part; readonly modified: boolean; readonly doubleTap: boolean }
  | { readonly type: "pane_click" }
  | { readonly type: "pane_double_click"; readonly world: Point }
  | { readonly type: "record_card_tap"; readonly tap: TapRecord | null }
  | { readonly type: "record_pane_tap"; readonly tap: TapRecord | null }
  | { readonly type: "clear_transient" }
  | { readonly type: "invalidate" }

export interface GestureEnv {
  readonly active: boolean
  readonly disabled: boolean
  readonly locked: boolean
  readonly spaceHeld: boolean
  readonly activeTouchCount: number
  readonly lastCardTap: TapRecord | null
  readonly lastPaneTap: TapRecord | null
  readonly selectedIds: () => ReadonlySet<string>
  readonly nodesForIds: (ids: ReadonlySet<string>) => readonly ElementNode[]
  readonly followersOf: (nodes: readonly ElementNode[]) => readonly ElementNode[]
  readonly nodeById: (id: string) => ElementNode | undefined
  readonly getViewport: () => Viewport
  readonly screenToWorld: (point: Point) => Point
  readonly queryBox: (box: Box) => readonly string[]
  readonly resizeStartOf: (name: string) => { startW: number; startBodyW: number; startH: number } | null
  readonly isPointOnBox: (world: Point) => boolean
  readonly minWidth?: number
  readonly maxWidth?: number
}

export interface GestureStep { readonly next: GestureState; readonly commands: readonly GestureCommand[] }

export interface TapContext {
  readonly name: string
  readonly modified: boolean
  readonly remove: (names: string[]) => void
  readonly takeToolOff: (name: string) => void
  readonly toggleCollapsed: (name: string) => void
  readonly detachNote: (name: string) => void
  readonly openMenu: (name: string) => void
  readonly showWaited: (name: string) => void
  readonly cancelNode: (name: string) => void
  readonly openName: (name: string) => void
}

/** Returns `true` when the part action consumes the tap (suppressing double-tap open). */
export type PartTapHandler = (ctx: TapContext) => boolean

/** Exhaustive card-part tap dispatch table replacing imperative `if (part === ...)` chains. */
export const PART_TAP_HANDLERS: Record<Part, PartTapHandler> = {
  delete: (ctx) => { ctx.remove([ctx.name]); return true },
  untool: (ctx) => { ctx.takeToolOff(ctx.name); return true },
  collapse: (ctx) => { ctx.toggleCollapsed(ctx.name); return true },
  detach: (ctx) => { ctx.detachNote(ctx.name); return true },
  more: (ctx) => { ctx.openMenu(ctx.name); return true },
  waits: (ctx) => { ctx.showWaited(ctx.name); return true },
  cancel: (ctx) => { ctx.cancelNode(ctx.name); return true },
  title: (ctx) => { if (!ctx.modified) ctx.openName(ctx.name); return false },
  body: () => false,
  dot: () => false,
  corner: () => false,
}

const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y)
const isModified = (e: { shiftKey: boolean; ctrlKey: boolean; metaKey: boolean }) => e.shiftKey || e.ctrlKey || e.metaKey
const cloneNodes = (nodes: readonly ElementNode[], selectedIds?: ReadonlySet<string>): ElementNode[] =>
  nodes.map((node) => ({
    ...node,
    selected: selectedIds ? selectedIds.has(node.id) : node.selected,
    position: { ...node.position },
    bounds: { ...node.bounds },
  }))

export const activePointerId = (state: GestureState): number | null =>
  state.kind === "idle" || state.kind === "cropping" ? null : state.pointerId

/** Whether PixiViewport's own drag/decelerate plugins should sit out the current gesture. */
export const isCameraHeld = (state: GestureState): boolean =>
  state.kind !== "idle" && (state.kind !== "panning" || state.source === "space" || state.source === "middle")

/** Clamp a group drag delta so every dragged node and attached follower stays within world bounds. */
export function clampDragDelta(nodes: readonly ElementNode[], dx: number, dy: number): Point {
  let minDx = Number.NEGATIVE_INFINITY, maxDx = Number.POSITIVE_INFINITY
  let minDy = Number.NEGATIVE_INFINITY, maxDy = Number.POSITIVE_INFINITY
  for (const node of nodes) {
    const w = node.bounds.w > 0 ? node.bounds.w : node.data.width
    const h = node.bounds.h > 0 ? node.bounds.h : node.data.width
    minDx = Math.max(minDx, WORLD_MIN - node.position.x, WORLD_MIN - node.bounds.x)
    maxDx = Math.min(maxDx, WORLD_MAX - w - node.position.x, WORLD_MAX - w - node.bounds.x)
    minDy = Math.max(minDy, WORLD_MIN - node.position.y, WORLD_MIN - node.bounds.y)
    maxDy = Math.min(maxDy, WORLD_MAX - h - node.position.y, WORLD_MAX - h - node.bounds.y)
  }
  return {
    x: minDx <= maxDx ? Math.min(maxDx, Math.max(minDx, dx)) : dx,
    y: minDy <= maxDy ? Math.min(maxDy, Math.max(minDy, dy)) : dy,
  }
}

/** Canvas-mode corner resize always scales proportionally, clamped to [minWidth, maxWidth]. */
export function computeResizeWidth(
  origin: Point, at: Point, zoom: number, startW: number, startBodyW: number, startH: number,
  minWidth = DEFAULT_MIN_WIDTH, maxWidth = DEFAULT_MAX_WIDTH,
): number | null {
  if (!(zoom > 0) || !Number.isFinite(zoom) || !(startBodyW > 0) || !(startH > 0)) return null
  const raw = startW * Math.max(1 + (at.x - origin.x) / zoom / startBodyW, 1 + (at.y - origin.y) / zoom / startH)
  return Number.isFinite(raw) ? Math.min(maxWidth, Math.max(minWidth, raw)) : null
}

/** Every box in reading order (rows top to bottom, left to right within each row). */
export function readingOrder(nodes: readonly ElementNode[]): ElementNode[] {
  const rows: ElementNode[][] = []
  for (const node of [...nodes].sort((a, b) => a.bounds.y - b.bounds.y || a.bounds.x - b.bounds.x)) {
    const row = rows.at(-1)
    if (row && node.bounds.y < row[0].bounds.y + row[0].bounds.h / 2) row.push(node)
    else rows.push([node])
  }
  return rows.flatMap((row) => row.sort((a, b) => a.bounds.x - b.bounds.x))
}

function buildDragMove(
  nodes: readonly ElementNode[], followers: readonly ElementNode[], worldStart: Point,
  client: Point, altCopy: boolean, env: GestureEnv,
): Extract<GestureCommand, { type: "drag_move" }> | null {
  const worldAt = env.screenToWorld(client)
  const dx = worldAt.x - worldStart.x, dy = worldAt.y - worldStart.y
  if (!Number.isFinite(dx) || !Number.isFinite(dy)) return null
  const all = [...nodes, ...followers]
  const delta = clampDragDelta(all, dx, dy)
  const movedAll = all.map((node) => ({
    ...node,
    position: { x: node.position.x + delta.x, y: node.position.y + delta.y },
    bounds: { ...node.bounds, x: node.bounds.x + delta.x, y: node.bounds.y + delta.y },
  }))
  return { type: "drag_move", all: movedAll, nodes: movedAll.slice(0, nodes.length), altCopy }
}

const ABORT_FOR: { [K in GestureState["kind"]]: (s: Extract<GestureState, { kind: K }>) => GestureCommand[] } = {
  idle: () => [],
  card_pressed: () => [],
  cropping: () => [],
  dragging_nodes: (s) => [{ type: "drag_cancel", nodes: s.nodes }],
  resizing_node: (s) => [{ type: "cancel_resize", name: s.name, restoreWidth: s.startW }],
  marquee_selecting: () => [{ type: "set_marquee", box: null }],
  panning: (s) => (s.source === "space" || s.source === "middle" ? [{ type: "set_viewport", viewport: s.startCamera }] : []),
}

const abortCommands = (state: GestureState): GestureCommand[] =>
  (ABORT_FOR[state.kind] as (s: GestureState) => GestureCommand[])(state)

function stepPointerDown(
  state: GestureState, event: Extract<GestureEvent, { type: "pointer_down" }>, env: GestureEnv,
): GestureStep {
  if (event.button > 1 || env.disabled || env.locked || state.kind === "cropping") return { next: state, commands: [] }
  const commands: GestureCommand[] = [{ type: "focus_root" }]
  // A second finger hands control to PixiViewport's pinch: whatever the first began is abandoned.
  if (event.pointerType === "touch" && env.activeTouchCount > 1) {
    commands.push(...abortCommands(state), { type: "record_card_tap", tap: null }, { type: "record_pane_tap", tap: null }, { type: "invalidate" })
    return { next: INITIAL_GESTURE_STATE, commands }
  }
  if (state.kind !== "idle") return { next: state, commands }

  if (env.spaceHeld || event.button === 1) {
    commands.push({ type: "capture_pointer" }, { type: "record_pane_tap", tap: null }, { type: "prevent_default" }, { type: "invalidate" })
    return {
      next: { kind: "panning", pointerId: event.pointerId, origin: event.client, startCamera: { ...env.getViewport() }, source: env.spaceHeld ? "space" : "middle" },
      commands,
    }
  }

  if (event.hit && event.node && event.hit.part === "corner") {
    const metrics = env.resizeStartOf(event.hit.name)
    commands.push({ type: "record_pane_tap", tap: null }, { type: "invalidate" })
    if (!metrics) return { next: INITIAL_GESTURE_STATE, commands }
    commands.push({ type: "capture_pointer" }, { type: "start_resize", name: event.hit.name }, { type: "prevent_default" })
    return {
      next: { kind: "resizing_node", pointerId: event.pointerId, name: event.hit.name, origin: event.client, zoom: env.getViewport().zoom, ...metrics },
      commands,
    }
  }

  if (event.hit && event.node) {
    const mod = isModified(event), wasSelected = Boolean(event.node.selected)
    const nextSelected = new Set(mod || wasSelected ? env.selectedIds() : [event.node.id])
    if (mod) {
      if (nextSelected.has(event.node.id)) nextSelected.delete(event.node.id)
      else nextSelected.add(event.node.id)
      commands.push({ type: "select", ids: [...nextSelected] })
    } else if (!wasSelected) {
      commands.push({ type: "select", ids: [event.node.id] })
    }
    commands.push({ type: "record_pane_tap", tap: null }, { type: "prevent_default" }, { type: "invalidate" })
    if (event.pointerType === "touch" && !wasSelected) {
      return {
        next: { kind: "panning", pointerId: event.pointerId, origin: event.client, startCamera: { ...env.getViewport() }, source: "touch_card", touchCard: { hit: event.hit, nodeId: event.node.id } },
        commands,
      }
    }
    const picked = env.nodesForIds(nextSelected)
    const draggable = !mod && !ACTION_PARTS.has(event.hit.part)
    if (draggable) commands.push({ type: "capture_pointer" })
    return {
      next: { kind: "card_pressed", pointerId: event.pointerId, hit: event.hit, node: event.node, origin: event.client, worldStart: env.screenToWorld(event.client), nodes: cloneNodes(picked, nextSelected), followers: cloneNodes(env.followersOf(picked), nextSelected), draggable },
      commands,
    }
  }

  if (event.shiftKey && event.pointerType !== "touch") {
    const worldStart = env.screenToWorld(event.client)
    const additive = event.ctrlKey || event.metaKey ? new Set(env.selectedIds()) : new Set<string>()
    commands.push({ type: "capture_pointer" }, { type: "record_pane_tap", tap: null }, { type: "prevent_default" }, { type: "invalidate" })
    return {
      next: { kind: "marquee_selecting", pointerId: event.pointerId, origin: event.client, worldStart, additive, box: { x: worldStart.x, y: worldStart.y, w: 0, h: 0 } },
      commands,
    }
  }

  commands.push({ type: "capture_pointer" }, { type: "invalidate" })
  return {
    next: { kind: "panning", pointerId: event.pointerId, origin: event.client, startCamera: { ...env.getViewport() }, source: "background", leftField: event.leftField },
    commands,
  }
}

function stepPointerMove(
  state: GestureState, event: Extract<GestureEvent, { type: "pointer_move" }>, env: GestureEnv,
): GestureStep {
  if (activePointerId(state) !== event.pointerId) return { next: state, commands: [] }

  switch (state.kind) {
    case "panning": {
      if (state.source === "space" || state.source === "middle") {
        return {
          next: state,
          commands: [{ type: "set_viewport", viewport: { ...state.startCamera, x: state.startCamera.x + event.client.x - state.origin.x, y: state.startCamera.y + event.client.y - state.origin.y } }],
        }
      }
      if (state.source === "touch_card" && distance(event.client, state.origin) >= TAP_PX) {
        return { next: state, commands: [{ type: "record_card_tap", tap: null }] }
      }
      return { next: state, commands: [] }
    }
    case "marquee_selecting": {
      const to = env.screenToWorld(event.client)
      const box: Box = { x: Math.min(state.worldStart.x, to.x), y: Math.min(state.worldStart.y, to.y), w: Math.abs(to.x - state.worldStart.x), h: Math.abs(to.y - state.worldStart.y) }
      return {
        next: { ...state, box },
        commands: [{ type: "select", ids: [...state.additive, ...env.queryBox(box)] }, { type: "set_marquee", box }, { type: "invalidate" }],
      }
    }
    case "resizing_node": {
      const width = computeResizeWidth(state.origin, event.client, state.zoom, state.startW, state.startBodyW, state.startH, env.minWidth, env.maxWidth)
      if (width === null) return { next: state, commands: [] }
      return { next: { ...state, currentW: width }, commands: [{ type: "resize_preview", name: state.name, width }, { type: "invalidate" }] }
    }
    case "card_pressed": {
      const dist = distance(event.client, state.origin)
      const clearTap = dist >= TAP_PX
      const commands: GestureCommand[] = clearTap ? [{ type: "record_card_tap", tap: null }] : []
      if (!state.draggable || env.activeTouchCount > 1 || dist < DRAG_PX) return { next: state, commands }
      const moveCmd = buildDragMove(state.nodes, state.followers, state.worldStart, event.client, event.altKey, env)
      if (!moveCmd) return { next: state, commands }
      if (!clearTap) commands.push({ type: "record_card_tap", tap: null })
      commands.push({ type: "drag_start", nodes: state.nodes }, moveCmd, { type: "invalidate" })
      return { next: { kind: "dragging_nodes", pointerId: state.pointerId, origin: state.origin, worldStart: state.worldStart, nodes: state.nodes, followers: state.followers }, commands }
    }
    case "dragging_nodes": {
      if (env.activeTouchCount > 1) return { next: state, commands: [] }
      const moveCmd = buildDragMove(state.nodes, state.followers, state.worldStart, event.client, event.altKey, env)
      return moveCmd ? { next: state, commands: [moveCmd, { type: "invalidate" }] } : { next: state, commands: [] }
    }
    case "idle":
    case "cropping":
      return { next: state, commands: [] }
  }
}

function finishCardTap(
  nodeId: string, part: Part, origin: Point, event: Extract<GestureEvent, { type: "pointer_up" }>, env: GestureEnv,
): GestureCommand[] {
  const live = env.nodeById(nodeId)
  if (!live || distance(event.client, origin) >= TAP_PX) return []
  const name = live.data.name, isAction = ACTION_PARTS.has(part), last = env.lastCardTap
  const doubleTap = !isAction && last !== null && last.name === name && event.now - last.at < DOUBLE_MS && distance(event.client, last) < DOUBLE_PX
  const commands: GestureCommand[] = [{ type: "tap_card", nodeId, name, part, modified: isModified(event), doubleTap }]
  if (!isAction) commands.push({ type: "record_card_tap", tap: doubleTap ? null : { name, at: event.now, x: event.client.x, y: event.client.y } })
  return commands
}

function finishBackgroundUp(
  state: Extract<GestureState, { kind: "panning" }>, event: Extract<GestureEvent, { type: "pointer_up" }>, env: GestureEnv,
): GestureCommand[] {
  if (distance(event.client, state.origin) >= TAP_PX || isModified(event)) return [{ type: "record_pane_tap", tap: null }]
  const commands: GestureCommand[] = [{ type: "select", ids: [] }, { type: "pane_click" }]
  const leftField = Boolean(state.leftField), last = env.lastPaneTap
  const doubleTap = !leftField && last !== null && event.now - last.at < DOUBLE_MS && distance(event.client, last) < DOUBLE_PX
  if (!doubleTap) {
    commands.push({ type: "record_pane_tap", tap: leftField ? null : { at: event.now, x: event.client.x, y: event.client.y } })
    return commands
  }
  commands.push({ type: "record_pane_tap", tap: null })
  if (env.active && !env.disabled && !env.locked) {
    const world = env.screenToWorld(event.client)
    if (!env.isPointOnBox(world)) commands.push({ type: "pane_double_click", world })
  }
  return commands
}

function stepPointerUp(
  state: GestureState, event: Extract<GestureEvent, { type: "pointer_up" }>, env: GestureEnv,
): GestureStep {
  if (activePointerId(state) !== event.pointerId) return { next: state, commands: [] }
  const commands: GestureCommand[] = []
  if (state.kind === "resizing_node") commands.push({ type: "commit_resize", name: state.name, width: state.currentW })
  else if (state.kind === "marquee_selecting") commands.push({ type: "set_marquee", box: null })
  else if (state.kind === "dragging_nodes") commands.push({ type: "drag_stop", nodes: state.nodes, altCopy: event.altKey })
  else if (state.kind === "card_pressed") commands.push(...finishCardTap(state.node.id, state.hit.part, state.origin, event, env))
  else if (state.kind === "panning" && state.source === "background") commands.push(...finishBackgroundUp(state, event, env))
  else if (state.kind === "panning" && state.source === "touch_card" && state.touchCard) commands.push(...finishCardTap(state.touchCard.nodeId, state.touchCard.hit.part, state.origin, event, env))
  commands.push({ type: "invalidate" })
  return { next: INITIAL_GESTURE_STATE, commands }
}

const stepCancel = (state: GestureState, withPreventDefault = false): GestureStep => ({
  next: INITIAL_GESTURE_STATE,
  commands: [...(withPreventDefault ? [{ type: "prevent_default" } as const] : []), ...abortCommands(state), { type: "clear_transient" }, { type: "invalidate" }],
})

/** Pure pointer-gesture reducer covering every GestureState × GestureEvent transition. */
export function stepGesture(state: GestureState, event: GestureEvent, env: GestureEnv): GestureStep {
  switch (event.type) {
    case "pointer_down": return stepPointerDown(state, event, env)
    case "pointer_move": return stepPointerMove(state, event, env)
    case "pointer_up": return stepPointerUp(state, event, env)
    case "pointer_cancel": return activePointerId(state) === event.pointerId ? stepCancel(state) : { next: state, commands: [] }
    case "pinch_abort": return { next: INITIAL_GESTURE_STATE, commands: [...abortCommands(state), { type: "record_card_tap", tap: null }, { type: "record_pane_tap", tap: null }, { type: "invalidate" }] }
    case "escape": return state.kind === "idle" ? { next: state, commands: [] } : stepCancel(state, true)
    case "blur":
    case "cancel": return stepCancel(state)
    case "enter_crop": return { next: { kind: "cropping", name: event.name }, commands: [...abortCommands(state), { type: "invalidate" }] }
    case "exit_crop": return state.kind === "cropping" ? { next: INITIAL_GESTURE_STATE, commands: [{ type: "invalidate" }] } : { next: state, commands: [] }
  }
}
