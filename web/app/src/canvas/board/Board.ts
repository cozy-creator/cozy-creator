import type { Box } from "../graph"
import { Camera, type Fit, type Point, type Viewport } from "./Camera"
import { Fade } from "./Fade"

/** A card's logical geometry. It outlives its display objects: culling never loses a position, a selection or a drag. */
export interface CanvasNode {
  id: string
  type: "element" | "entity"
  data: { name: string; width: number }
  /** The canonical anchor the store saves. */
  position: Point
  /** The displayed envelope; its top left need not be the anchor. */
  bounds: Box
  selected?: boolean
  gliding?: boolean
}
type Patch = Partial<Omit<CanvasNode, "id">>
type Listener = (changed: ReadonlySet<string>) => void

const CELL = 1024
const same = (a: CanvasNode, b: CanvasNode) => a.type === b.type && a.data.name === b.data.name && a.data.width === b.data.width
  && a.position.x === b.position.x && a.position.y === b.position.y && a.bounds.x === b.bounds.x && a.bounds.y === b.bounds.y
  && a.bounds.w === b.bounds.w && a.bounds.h === b.bounds.h && Boolean(a.selected) === Boolean(b.selected) && Boolean(a.gliding) === Boolean(b.gliding)
const cellsOf = (box: Box) => {
  const keys: string[] = []
  for (let x = Math.floor(box.x / CELL); x <= Math.floor((box.x + box.w) / CELL); x++)
    for (let y = Math.floor(box.y / CELL); y <= Math.floor((box.y + box.h) / CELL); y++) keys.push(`${x},${y}`)
  return keys
}

/** The canvas the page talks to: every card's geometry and selection, a grid to find them by place, and the camera. */
export class Board {
  readonly camera: Camera
  /** The other boxes' opacity as Focus opens and closes. */
  readonly fade = new Fade()
  private nodes: CanvasNode[] = []
  private byId = new Map<string, CanvasNode>()
  private order = new Map<string, number>()
  private names = new Map<string, string>()
  private grid = new Map<string, Set<string>>()
  private cells = new Map<string, string[]>()
  private listeners = new Set<Listener>()

  constructor(initial?: Viewport | null) {
    this.camera = new Camera(initial)
  }

  getNodes = (): readonly CanvasNode[] => this.nodes
  getNode = (id: string): CanvasNode | undefined => this.byId.get(id)
  /** The first card by this name, as the page has always looked one up (a transient duplicate never hides the first). Strictly O(1). */
  byName = (name: string): CanvasNode | undefined => {
    const id = this.names.get(name)
    return id ? this.byId.get(id) : undefined
  }
  selected = (): CanvasNode[] => this.nodes.filter((node) => node.selected)

  subscribeNodes = (listener: Listener) => { this.listeners.add(listener); return () => { this.listeners.delete(listener) } }

  /** The cards whose envelope meets `box`, in board order. */
  query(box: Box): CanvasNode[] {
    const right = box.x + box.w, bottom = box.y + box.h
    const minX = Math.floor(box.x / CELL), maxX = Math.floor(right / CELL)
    const minY = Math.floor(box.y / CELL), maxY = Math.floor(bottom / CELL)
    const cellCount = (maxX - minX + 1) * (maxY - minY + 1)
    if (cellCount > this.nodes.length) {
      const found: CanvasNode[] = []
      for (const node of this.nodes) {
        if (node.bounds.x <= right && node.bounds.x + node.bounds.w >= box.x
          && node.bounds.y <= bottom && node.bounds.y + node.bounds.h >= box.y) {
          found.push(node)
        }
      }
      return found
    }
    const seen = new Set<string>()
    const found: CanvasNode[] = []
    for (let cx = minX; cx <= maxX; cx++) {
      for (let cy = minY; cy <= maxY; cy++) {
        const cell = this.grid.get(`${cx},${cy}`)
        if (!cell) continue
        for (const id of cell) {
          if (seen.has(id)) continue
          seen.add(id)
          const node = this.byId.get(id)
          if (node && node.bounds.x <= right && node.bounds.x + node.bounds.w >= box.x
            && node.bounds.y <= bottom && node.bounds.y + node.bounds.h >= box.y) {
            found.push(node)
          }
        }
      }
    }
    if (found.length > 1) found.sort((a, b) => (this.order.get(a.id) ?? 0) - (this.order.get(b.id) ?? 0))
    return found
  }

  /** Whether any card's envelope strictly overlaps `box` (used by BackToContent without allocating an array of all bounds). */
  hasNodeIn(box: Box): boolean {
    if (!this.nodes.length) return false
    const right = box.x + box.w, bottom = box.y + box.h
    const minX = Math.floor(box.x / CELL), maxX = Math.floor(right / CELL)
    const minY = Math.floor(box.y / CELL), maxY = Math.floor(bottom / CELL)
    const cellCount = (maxX - minX + 1) * (maxY - minY + 1)
    if (cellCount > this.nodes.length) {
      for (const node of this.nodes) {
        if (node.bounds.x + node.bounds.w > box.x && node.bounds.x < right
          && node.bounds.y + node.bounds.h > box.y && node.bounds.y < bottom) return true
      }
      return false
    }
    const seen = new Set<string>()
    for (let cx = minX; cx <= maxX; cx++) {
      for (let cy = minY; cy <= maxY; cy++) {
        const cell = this.grid.get(`${cx},${cy}`)
        if (!cell) continue
        for (const id of cell) {
          if (seen.has(id)) continue
          seen.add(id)
          const node = this.byId.get(id)
          if (node && node.bounds.x + node.bounds.w > box.x && node.bounds.x < right
            && node.bounds.y + node.bounds.h > box.y && node.bounds.y < bottom) return true
        }
      }
    }
    return false
  }

  replaceNodes(nodes: readonly CanvasNode[]) {
    const changed = new Set<string>()
    const next = new Map<string, CanvasNode>()
    for (const node of nodes) {
      const previous = this.byId.get(node.id)
      const kept = previous && same(previous, node) ? previous : node
      if (kept !== previous) changed.add(node.id)
      next.set(node.id, kept)
    }
    for (const id of this.byId.keys()) if (!next.has(id)) changed.add(id)
    const ordered = [...next.values()]
    if (!changed.size && ordered.length === this.nodes.length && ordered.every((node, i) => node === this.nodes[i])) return
    this.byId = next
    this.nodes = ordered
    this.order = new Map()
    this.names = new Map()
    for (let i = 0; i < ordered.length; i++) {
      const node = ordered[i]
      this.order.set(node.id, i)
      if (!this.names.has(node.data.name)) this.names.set(node.data.name, node.id)
    }
    for (const id of changed) this.index(id)
    for (const listener of this.listeners) listener(changed)
  }

  upsertNodes(nodes: CanvasNode | readonly CanvasNode[]) {
    const list = "id" in nodes ? [nodes] : nodes
    if (!list.length) return
    const replacements = new Map<string, CanvasNode>()
    const appended: CanvasNode[] = []
    const appendedById = new Map<string, number>()
    const changed = new Set<string>()
    let renamed = false
    for (const node of list) {
      const existing = this.byId.get(node.id)
      const previous = replacements.get(node.id) ?? (existing ?? (appendedById.has(node.id) ? appended[appendedById.get(node.id)!] : undefined))
      if (previous && same(previous, node)) continue
      if (existing) {
        if (previous && previous.data.name !== node.data.name) renamed = true
        replacements.set(node.id, node)
      } else {
        const idx = appendedById.get(node.id)
        if (idx !== undefined) {
          if (appended[idx].data.name !== node.data.name) renamed = true
          appended[idx] = node
        } else {
          appendedById.set(node.id, appended.length)
          appended.push(node)
        }
      }
      changed.add(node.id)
    }
    if (!changed.size) return
    const nextNodes = replacements.size
      ? this.nodes.map((held) => replacements.get(held.id) ?? held)
      : [...this.nodes]
    if (appended.length) {
      const base = nextNodes.length
      for (let i = 0; i < appended.length; i++) {
        nextNodes.push(appended[i])
        this.order.set(appended[i].id, base + i)
      }
    }
    this.nodes = nextNodes
    for (const [id, node] of replacements) this.byId.set(id, node)
    for (const node of appended) this.byId.set(node.id, node)
    if (renamed) {
      // Preserve the first-in-board-order owner invariant across renames and transient duplicate names in one O(N) pass.
      this.names = new Map()
      for (const node of this.nodes) if (!this.names.has(node.data.name)) this.names.set(node.data.name, node.id)
    } else {
      for (const node of appended) if (!this.names.has(node.data.name)) this.names.set(node.data.name, node.id)
    }
    for (const id of changed) this.index(id)
    for (const listener of this.listeners) listener(changed)
  }

  /** A position alone moves the envelope with it; explicit bounds replace it. */
  updateNode(id: string, patch: Patch | ((node: CanvasNode) => Patch)) {
    const node = this.byId.get(id)
    if (!node) return
    const update = typeof patch === "function" ? patch(node) : patch
    const bounds = update.bounds ?? (update.position
      ? { ...node.bounds, x: node.bounds.x + update.position.x - node.position.x, y: node.bounds.y + update.position.y - node.position.y }
      : node.bounds)
    this.upsertNodes({ ...node, ...update, id, bounds })
  }

  removeNodes(ids: Iterable<string>) {
    const gone = new Set(ids)
    this.replaceNodes(this.nodes.filter((node) => !gone.has(node.id)))
  }

  select(ids: Iterable<string>) {
    const wanted = new Set(ids)
    const changed = this.nodes.filter((node) => Boolean(node.selected) !== wanted.has(node.id))
    if (changed.length) this.upsertNodes(changed.map((node) => ({ ...node, selected: wanted.has(node.id) })))
  }

  private index(id: string) {
    for (const key of this.cells.get(id) ?? []) this.grid.get(key)?.delete(id)
    const node = this.byId.get(id)
    if (!node) { this.cells.delete(id); return }
    const keys = cellsOf(node.bounds)
    this.cells.set(id, keys)
    for (const key of keys) {
      let cell = this.grid.get(key)
      if (!cell) this.grid.set(key, (cell = new Set()))
      cell.add(id)
    }
  }

  // The camera, for the page's existing callers.
  getViewport = () => this.camera.getViewport()
  getDestination = () => this.camera.getDestination()
  getRect = () => this.camera.getRect()
  setViewport = (view: Viewport, move?: { duration?: number; clamp?: boolean }) => this.camera.setViewport(view, move)
  fitView = (fit: Partial<Fit> = {}) => this.camera.fitView({ ...fit, bounds: fit.bounds ?? this.nodes.map((node) => node.bounds) })
  screenToWorld = (point: Point) => this.camera.screenToWorld(point)
  worldToScreen = (point: Point) => this.camera.worldToScreen(point)
  subscribeCamera = (listener: (view: Viewport) => void) => this.camera.subscribeCamera(listener)
  subscribeCameraEnd = (listener: (view: Viewport) => void) => this.camera.subscribeCameraEnd(listener)
  subscribeDrawn = (listener: () => void) => this.camera.subscribeDrawn(listener)
  get hasDrawn() { return this.camera.hasDrawn }
}
