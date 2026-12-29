import { Color, Container, Graphics } from "pixi.js"
import type { Client } from "../../api/client"
import type { CanvasStore } from "../CanvasStore"
import { carried } from "../checkpoints"
import { connectorSegment } from "../attach"
import { GLIDE_MS } from "../clear"
import type { Box } from "../graph"
import { bandOf, BODY, hexOf, nameZoomOf, shownOf, TITLE } from "../shown"
import type { Board, CanvasNode } from "./Board"
import type { Viewport } from "./Camera"
import { CardView, type CardEnv, type CardState, type Hit, type Palette } from "./CardView"
import type { Media } from "./Media"
import { onlyHere } from "../pageFiles"
import { pictureBox, present, type Presentation, type RunContext, type SceneNode, type ScenePicture } from "./presentation"
import { fontEpoch } from "./text"

export interface Frame { moving: boolean; slow: boolean; camera: Viewport; width: number; height: number; dpr: number; settled: boolean; theme: string; now: number; hidden: ReadonlySet<string>; offering: boolean }
interface Held { view: CardView; node?: SceneNode; show?: Presentation; key?: unknown[]; state?: CardState; glide?: { from: { x: number; y: number }; began: number }; landing?: number; waits?: boolean; shown?: boolean; faded?: number }

const MARGIN = 160
const SPARE_MAX = 64
/** A box's name sits this far over it (app.css): a ring that would reach it is drawn inside the box's edge. */
const NAME_FOOT = 12
const ease = (t: number) => 1 - (1 - t) ** 3

/** The cards in view, each with its own CardView; virtualization over the board's grid. Every card's work is isolated. */
export class Scene {
  readonly layer = new Container({ eventMode: "passive", sortableChildren: true })
  private held = new Map<string, Held>()
  private spare: CardView[] = []
  private hover: Hit | null = null
  private resize: { name: string; label: string } | null = null
  private marqueeLayer = new Container({ eventMode: "none", isRenderGroup: true })
  private connectorsLayer = new Container({ eventMode: "none", isRenderGroup: true })
  private marquee = new Graphics()
  private connectors = new Graphics()
  private rings = new Graphics()
  private connectorsKey = ""
  private ringsKey = ""
  private ringed = new Map<string, { kind: "selected" | "hovered"; px: number; inside: boolean }>()
  private zoom = 1
  private palette?: { theme: string; colors: Palette }
  private faults = new Set<string>()
  private resolution = 1
  private settledZoom = 1
  private settledTitleSize = TITLE
  private landed = new Set<string>()
  private reducedMotionQuery: MediaQueryList | null = typeof matchMedia === "function" ? matchMedia("(prefers-reduced-motion: reduce)") : null
  private reducedMotion = this.reducedMotionQuery?.matches ?? false
  private onReducedMotion = (event: MediaQueryListEvent) => { this.reducedMotion = event.matches; this.o.invalidate() }
  /** After the last update: boxes in view, those built, those with a picture to show, and those whose picture is drawn or said unavailable. */
  coverage = { inView: 0, built: 0, wanting: 0, pictured: 0 }
  env?: CardEnv

  constructor(private o: { world: Container; overlay: Container; board: Board; store: CanvasStore; client: Client; media: Media; software: boolean; invalidate(): void; paintOnly(): void; contextOf(view: SceneNode["view"]): RunContext | undefined }) {
    this.marquee.eventMode = "none"
    this.connectors.eventMode = "none"
    this.rings.eventMode = "none"
    this.connectorsLayer.addChild(this.connectors)
    this.marqueeLayer.addChild(this.marquee)
    o.world.addChild(this.connectorsLayer, this.layer, this.marqueeLayer)
    o.overlay.addChild(this.rings)
    this.reducedMotionQuery?.addEventListener("change", this.onReducedMotion)
  }

  setHover(hit: Hit | null) { if (hit?.name !== this.hover?.name || hit?.part !== this.hover?.part) { this.hover = hit; this.o.invalidate() } }
  setResize(name: string | null, label?: string) { this.resize = name ? { name, label: label ?? "" } : null; this.o.invalidate() }
  /** Nothing to draw: no card, no marquee, no ring. */
  get blank() { return this.held.size === 0 && !this.marqueeOn && this.ringed.size === 0 }
  private marqueeOn = false
  setMarquee(box: Box | null) {
    this.marqueeOn = Boolean(box)
    this.marquee.clear()
    if (box && this.palette) this.marquee.rect(box.x, box.y, box.w, box.h).fill({ color: this.palette.colors.select, alpha: 0.1 }).stroke({ width: 1 / this.zoom, color: this.palette.colors.select })
    this.o.invalidate()
  }
  get hovered() { return this.hover }
  get resizing() { return this.resize?.name ?? null }

  /** One frame's scene work. Returns whether a card animates (another frame), whether only pulse animations are running, and when a clock next needs a repaint. */
  update(frame: Frame): { animating: boolean; pulseOnly: boolean; wake: number | null } {
    const { camera, now } = frame
    const zoom = this.zoom = Math.max(0.0001, camera.zoom)
    if (frame.settled || !this.env) {
      this.settledZoom = zoom
      this.settledTitleSize = Math.max(TITLE, BODY * nameZoomOf(zoom))
      this.resolution = Math.max(1, Math.min(4, 2 ** Math.ceil(Math.log2(Math.max(0.001, zoom * frame.dpr)))))
    }
    if (this.palette?.theme !== frame.theme) this.palette = { theme: frame.theme, colors: paletteOf() }
    const env = this.env = this.environment(frame, zoom)
    const screen = { x: -camera.x / zoom, y: -camera.y / zoom, w: frame.width / zoom, h: frame.height / zoom }
    const margin = MARGIN / zoom
    const view = { x: screen.x - margin, y: screen.y - margin, w: screen.w + margin * 2, h: screen.h + margin * 2 }
    const keepMargin = (MARGIN * 2) / zoom
    const keepView = { x: screen.x - keepMargin, y: screen.y - keepMargin, w: screen.w + keepMargin * 2, h: screen.h + keepMargin * 2 }
    const live = new Set<string>()
    let motion = false, pulse = false, wake: number | null = null
    const tools = this.o.store.tools.get()
    const going = carried.get()
    const visit = (node: CanvasNode) => {
      if (live.has(node.id)) return
      const viewOf = this.o.store.get(node.data.name)
      if (!viewOf) return
      live.add(node.id)
      let held = this.held.get(node.id)
      if (!held) {
        const card = this.spare.pop() ?? new CardView()
        this.layer.addChild(card.root)
        held = { view: card }
        this.held.set(node.id, held)
      }
      try {
        // While something is carried, every box that would take it says so (AddOns' outline, now drawn at rest).
        const takes = Boolean(going && viewOf.asset && !going.whyNot(node.data.name, viewOf, tools))
        const res = this.card(held, node, viewOf, frame, env, tools, takes, screen)
        if (res.motion) motion = true
        if (res.pulse) pulse = true
        const show = held.show
        if (show?.progress?.time) wake = Math.min(wake ?? 1000, 1000 - (Date.now() % 1000))
        if (show?.progress?.settles != null) wake = Math.min(wake ?? Infinity, Math.max(0, show.progress.settles - Date.now()) + 1)
      } catch (error) {
        held.view.fault(held.node ?? { id: node.id, name: node.data.name, box: node.bounds, view: viewOf, selected: Boolean(node.selected) }, env)
        // The broken tile stands in its own box, never where its view last was (a new view sits at 0,0, over the box there).
        const root = held.view.root, faded = held.faded = this.o.board.fade.of(node.id)
        root.scale.set(1); root.alpha = faded; root.zIndex = 0
        root.position.set(node.bounds.x, node.bounds.y)
        root.visible = !frame.hidden.has(node.data.name) && faded > 0
        root.eventMode = faded < 1 ? "none" : "passive"
        const message = `${node.id}:${error instanceof Error ? error.message : String(error)}`
        if (!this.faults.has(message)) { this.faults.add(message); console.error(`Couldn't draw ${node.data.name}:`, error) }
      }
    }
    for (const node of this.o.board.query(view)) visit(node)
    // A card still gliding toward a place out of view keeps drawing until it has left.
    for (const [id, held] of this.held) if (!live.has(id) && held.glide && now - held.glide.began < GLIDE_MS) { const node = this.o.board.getNode(id); if (node) visit(node) }
    for (const [id, held] of this.held) {
      if (live.has(id)) continue
      const node = this.o.board.getNode(id)
      if (
        node
        && node.bounds.x <= keepView.x + keepView.w && node.bounds.x + node.bounds.w >= keepView.x
        && node.bounds.y <= keepView.y + keepView.h && node.bounds.y + node.bounds.h >= keepView.y
      ) {
        // Keep card built inside the 2× hysteresis band to avoid destroy/rebuild churn at pan edges,
        // while halting any animations and hiding if faded/hidden/moved.
        held.view.stopAnimate()
        const faded = held.faded = this.o.board.fade.of(id)
        if (frame.hidden.has(node.data.name) || faded <= 0 || (held.node && held.node.box !== node.bounds)) {
          held.view.root.visible = false
        }
        continue
      }
      this.release(id, held)
    }
    let wanting = 0, pictured = 0
    for (const held of this.held.values()) {
      if (!held.show?.picture) continue
      wanting++
      const handle = held.view.picture?.handle
      if (handle?.texture || handle?.failed) pictured++
    }
    this.coverage = { inView: live.size, built: this.held.size, wanting, pictured }
    this.drawConnectors(frame, zoom)
    this.drawRings(frame, zoom)
    const fading = this.o.board.fade.moving
    return { animating: motion || pulse || fading, pulseOnly: pulse && !motion && !fading, wake }
  }

  /** Subtle latch bridges connecting attached text notes to their host cards, plus live drag-snap preview. */
  private drawConnectors(frame: Frame, zoom: number) {
    const g = this.connectors, colors = this.palette?.colors
    if (!colors) {
      if (this.connectorsKey !== "") { this.connectorsKey = ""; g.clear() }
      return
    }
    const worldBodyOf = (held: Held): Box | null => {
      const node = held.node, root = held.view.root
      if (!node || !root.visible) return null
      const body = pictureBox(node), scale = root.scale.x
      return {
        x: root.x + (body.x - node.box.x) * scale,
        y: root.y + (body.y - node.box.y) * scale,
        w: body.w * scale,
        h: body.h * scale,
      }
    }
    const pairs: { hostBody: Box; noteBody: Box; active: boolean; faded: number }[] = []
    for (const held of this.held.values()) {
      const node = held.node, hostName = held.show?.attachedTo
      if (!node || !hostName || !held.view.root.visible) continue
      const hostHeld = this.viewOf(hostName)
      if (!hostHeld?.node || !hostHeld.view.root.visible) continue
      const hostBody = worldBodyOf(hostHeld), noteBody = worldBodyOf(held)
      if (!hostBody || !noteBody) continue
      const faded = Math.min(held.faded ?? 1, hostHeld.faded ?? 1)
      if (faded <= 0) continue
      const active = node.selected || hostHeld.node.selected || this.hover?.name === node.name || this.hover?.name === hostHeld.node.name
      pairs.push({ hostBody, noteBody, active, faded })
    }
    const snap = this.o.store.snapPreview.get()
    const showSnap = Boolean(snap && !frame.hidden.has(snap.host))
    if (!pairs.length && !showSnap) {
      if (this.connectorsKey !== "") { this.connectorsKey = ""; g.clear() }
      return
    }
    const zoomBand = Math.round(Math.max(0.25, zoom) * 16) / 16
    const parts: string[] = [`${colors.select}:${colors.noteLatch}:${colors.noteLatchAlpha}:${zoomBand}`]
    for (const p of pairs) {
      parts.push(`${p.hostBody.x},${p.hostBody.y},${p.hostBody.w},${p.hostBody.h}|${p.noteBody.x},${p.noteBody.y},${p.noteBody.w},${p.noteBody.h}|${p.active ? 1 : 0}|${p.faded}`)
    }
    let snapHostBody: Box | null = null
    let snapSlotBody: Box | null = null
    if (showSnap && snap) {
      const hostHeld = this.viewOf(snap.host)
      snapHostBody = hostHeld ? worldBodyOf(hostHeld) : null
      const noteView = this.o.store.get(snap.note)
      snapSlotBody = noteView
        ? pictureBox({ id: "snap", name: snap.note, box: snap.slot, view: noteView, selected: false })
        : snap.slot
      parts.push(`S:${snapSlotBody.x},${snapSlotBody.y},${snapSlotBody.w},${snapSlotBody.h}:${snapHostBody ? `${snapHostBody.x},${snapHostBody.y},${snapHostBody.w},${snapHostBody.h}` : ""}`)
    }
    const key = parts.join(";")
    if (key === this.connectorsKey) return
    this.connectorsKey = key
    g.clear()
    const strokeW = Math.max(1.25, 1.5 / zoomBand)
    const dotR = Math.max(2, 2.5 / zoomBand)
    for (const p of pairs) {
      const seg = connectorSegment(p.hostBody, p.noteBody)
      const color = p.active ? colors.select : colors.noteLatch
      const alpha = (p.active ? 0.85 : colors.noteLatchAlpha) * p.faded
      if (Math.abs(seg.y1 - seg.y2) < 2) {
        g.moveTo(seg.x1, seg.y1).lineTo(seg.x2, seg.y2).stroke({ width: strokeW, color, alpha, cap: "round" })
      } else {
        const midX = seg.x1 + (seg.x2 - seg.x1) * 0.5
        g.moveTo(seg.x1, seg.y1).lineTo(midX, seg.y1).lineTo(midX, seg.y2).lineTo(seg.x2, seg.y2).stroke({ width: strokeW, color, alpha, cap: "round", join: "round" })
      }
      g.circle(seg.x1, seg.y1, dotR).circle(seg.x2, seg.y2, dotR).fill({ color, alpha })
    }
    if (showSnap && snapSlotBody) {
      // Dashed snap ghost rectangle at the target latched slot.
      const dash = 7 / zoomBand, gap = 4 / zoomBand
      const drawEdge = (x1: number, y1: number, x2: number, y2: number) => {
        const len = Math.hypot(x2 - x1, y2 - y1)
        for (let at = 0; at < len; at += dash + gap) {
          const a = at / len, b = Math.min(1, (at + dash) / len)
          g.moveTo(x1 + (x2 - x1) * a, y1 + (y2 - y1) * a).lineTo(x1 + (x2 - x1) * b, y1 + (y2 - y1) * b)
        }
      }
      g.roundRect(snapSlotBody.x, snapSlotBody.y, snapSlotBody.w, snapSlotBody.h, 6).fill({ color: colors.select, alpha: 0.08 })
      drawEdge(snapSlotBody.x, snapSlotBody.y, snapSlotBody.x + snapSlotBody.w, snapSlotBody.y)
      drawEdge(snapSlotBody.x + snapSlotBody.w, snapSlotBody.y, snapSlotBody.x + snapSlotBody.w, snapSlotBody.y + snapSlotBody.h)
      drawEdge(snapSlotBody.x + snapSlotBody.w, snapSlotBody.y + snapSlotBody.h, snapSlotBody.x, snapSlotBody.y + snapSlotBody.h)
      drawEdge(snapSlotBody.x, snapSlotBody.y + snapSlotBody.h, snapSlotBody.x, snapSlotBody.y)
      g.stroke({ width: strokeW, color: colors.select, alpha: 0.75 })
      if (snapHostBody) {
        const seg = connectorSegment(snapHostBody, snapSlotBody)
        g.moveTo(seg.x1, seg.y1).lineTo(seg.x2, seg.y2).stroke({ width: strokeW * 1.2, color: colors.select, alpha: 0.9, cap: "round" })
        g.circle(seg.x1, seg.y1, dotR).circle(seg.x2, seg.y2, dotR).fill({ color: colors.select, alpha: 0.9 })
      }
    }
  }

  /** The selection and the hover as Figma draws them (Paul, 11-16): one line in --select on the box's edge, 2 px selected and 1 px under
   *  the pointer, in screen pixels at every zoom and on device pixels. Where it would reach the name over the box, just inside its edge.
   *  One Graphics in screen space holds every ring, redrawn with the frame: a zoom re-inks no card. */
  private drawRings(frame: Frame, zoom: number) {
    const rings = this.rings, colors = this.palette?.colors
    if (!colors) {
      if (this.ringsKey !== "") { this.ringsKey = ""; rings.clear(); this.ringed.clear() }
      return
    }
    const { camera, dpr } = frame
    const snap = (value: number) => Math.round(value * dpr) / dpr
    const items: { name: string; kind: "selected" | "hovered"; l: number; t: number; r: number; b: number; px: number; inside: boolean; faded: number }[] = []
    for (const held of this.held.values()) {
      const node = held.node, root = held.view.root
      if (!node || !root.visible) continue
      const hovered = !node.selected && this.hover?.name === node.name && !node.view.ui.hot
      if (!node.selected && !hovered) continue
      const px = node.selected ? 2 : 1, inside = NAME_FOOT * zoom < px + 1
      const body = pictureBox(node), scale = root.scale.x
      const x = (root.x + (body.x - node.box.x) * scale) * zoom + camera.x, y = (root.y + (body.y - node.box.y) * scale) * zoom + camera.y
      items.push({
        name: node.name, kind: node.selected ? "selected" : "hovered",
        l: snap(x), t: snap(y), r: snap(x + body.w * scale * zoom), b: snap(y + body.h * scale * zoom),
        px, inside, faded: held.faded ?? 1,
      })
    }
    if (!items.length) {
      if (this.ringsKey !== "") { this.ringsKey = ""; rings.clear(); this.ringed.clear() }
      return
    }
    const keyParts: string[] = [String(colors.select)]
    for (const it of items) keyParts.push(`${it.name}:${it.l},${it.t},${it.r},${it.b},${it.px},${it.inside ? 1 : 0},${it.faded}`)
    const key = keyParts.join(";")
    if (key === this.ringsKey) return
    this.ringsKey = key
    rings.clear()
    this.ringed.clear()
    // A box fading with Focus fades its ring with it, each in a fill of its own; drawn first, so the one fill of the rest holds none of them.
    const solid: typeof items = []
    const addRect = (it: (typeof items)[number]) => {
      if (it.inside) rings.rect(it.l, it.t, it.r - it.l, it.px).rect(it.l, it.b - it.px, it.r - it.l, it.px).rect(it.l, it.t + it.px, it.px, it.b - it.t - 2 * it.px).rect(it.r - it.px, it.t + it.px, it.px, it.b - it.t - 2 * it.px)
      else rings.rect(it.l - it.px, it.t - it.px, it.r - it.l + 2 * it.px, it.px).rect(it.l - it.px, it.b, it.r - it.l + 2 * it.px, it.px).rect(it.l - it.px, it.t, it.px, it.b - it.t).rect(it.r, it.t, it.px, it.b - it.t)
    }
    for (const it of items) {
      if (it.faded < 1) { addRect(it); rings.fill({ color: colors.select, alpha: it.faded }) }
      else solid.push(it)
      this.ringed.set(it.name, { kind: it.kind, px: it.px, inside: it.inside })
    }
    for (const it of solid) addRect(it)
    if (solid.length) rings.fill(colors.select)
  }

  /** The ring drawn on a box in the last frame, if any. */
  ringOf(name: string) { return this.ringed.get(name) ?? null }

  private environment(frame: Frame, zoom: number): CardEnv {
    const band = bandOf(zoom)
    return {
      palette: this.palette!.colors, theme: frame.theme, zoom, band,
      titleSize: Math.max(TITLE, BODY * nameZoomOf(zoom)), settledTitleSize: this.settledTitleSize,
      resolution: this.resolution, epoch: fontEpoch(), moving: frame.moving, media: this.o.media, reduced: this.reducedMotion, software: this.o.software || frame.slow,
      invalidate: this.o.invalidate, paintOnly: this.o.paintOnly,
      request: (picture, width) => this.request(picture, width, frame.dpr),
      onLost: (sha256) => this.o.store.lostFile(sha256),
      onRevealed: (name, aspect) => {
        const view = this.o.store.get(name)
        if (aspect && view && !view.ui.aspect && !view.asset?.width && !view.entity && !view.asset?.timeline) this.o.store.setAspect(name, aspect)
      },
    }
  }

  private card(held: Held, node: CanvasNode, view: NonNullable<ReturnType<CanvasStore["get"]>>, frame: Frame, env: CardEnv, tools: unknown, takes: boolean, screen: Box): { motion: boolean; pulse: boolean } {
    const store = this.o.store
    const name = node.data.name
    const dragging = store.isDragging(name)
    const runContext = this.o.contextOf(view)
    const previous = held.node
    const offering = dragging && frame.offering
    // A pan touches no card's objects: the same inputs keep the same node, and no per-card allocation happens.
    const scene: SceneNode = previous && previous.box === node.bounds && previous.view === view && previous.selected === Boolean(node.selected) && previous.gliding === node.gliding
      && previous.dragging === dragging && previous.offering === offering && previous.runContext === runContext
      ? previous : { id: node.id, name, box: node.bounds, view, selected: Boolean(node.selected), gliding: node.gliding, dragging, offering, runContext }
    const second = held.show?.progress?.time ? Math.floor(Date.now() / 1000) : 0
    const key = held.key ?? (held.key = [])
    // A phase its face held back, due: presented again to draw it.
    const due = held.show?.progress?.settles != null && Date.now() >= held.show.progress.settles
    const usesNames = Boolean(
      held.show?.entity
      || held.show?.from
      || held.show?.progress
      || held.show?.words.includes("<")
      || view.asset?.prefixes?.some((p) => p.pickup)
      || (held.show?.references.length && !runContext?.run),
    )
    const namesDep = usesNames ? store.names.get() : 0
    const k0 = view, k1 = tools, k2 = runContext?.run, k3 = runContext?.machine, k4 = runContext?.on,
      k5 = runContext?.installing, k6 = second, k7 = namesDep, k8 = due, k9 = runContext?.rewriter?.operation
    const stale = key.length !== 10
      || key[0] !== k0 || key[1] !== k1 || key[2] !== k2 || key[3] !== k3
      || key[4] !== k4 || key[5] !== k5 || key[6] !== k6 || key[7] !== k7 || key[8] !== k8 || key[9] !== k9
    if (stale || !held.show) {
      key[0] = k0; key[1] = k1; key[2] = k2; key[3] = k3
      key[4] = k4; key[5] = k5; key[6] = k6; key[7] = k7; key[8] = k8; key[9] = k9
      held.show = present(store, scene)
      const nowUsesNames = Boolean(
        held.show.entity
        || held.show.from
        || held.show.progress
        || held.show.words.includes("<")
        || view.asset?.prefixes?.some((p) => p.pickup)
        || (held.show.references.length && !runContext?.run),
      )
      key[7] = nowUsesNames ? store.names.get() : 0
    }
    held.node = scene
    const card = held.view
    const state = held.state ?? (held.state = { hover: null, dragging: false, offering: false, resizing: null, dropTarget: false, broken: false })
    state.hover = this.hover?.name === name ? this.hover.part : null
    state.dragging = dragging
    state.offering = scene.offering ?? false
    state.resizing = this.resize?.name === name ? this.resize.label : null
    state.dropTarget = takes && !dragging
    state.broken = false
    card.update(scene, held.show!, state, env)
    // Position: the store's box, slid there when the store says it glides, never re-laid out by a move alone.
    const now = frame.now
    if (previous && (previous.box.x !== node.bounds.x || previous.box.y !== node.bounds.y)) {
      held.glide = node.gliding && !dragging && !env.reduced ? { from: { x: card.root.x, y: card.root.y }, began: now } : undefined
    }
    let animating = false
    let x = node.bounds.x, y = node.bounds.y
    if (held.glide) {
      const t = Math.min(1, (now - held.glide.began) / GLIDE_MS)
      if (t >= 1) held.glide = undefined
      else { const p = ease(t); x = held.glide.from.x + (x - held.glide.from.x) * p; y = held.glide.from.y + (y - held.glide.from.y) * p; animating = true }
    }
    let scale = dragging ? (scene.offering ? 0.7 : 1.015) : 1
    let alpha = dragging ? (scene.offering ? 0.55 : 0.94) : 1
    if (view.ui.landing && !store.files.get(shownOf(view)?.sha256) && !this.landed.has(node.id) && !env.reduced) { this.landed.add(node.id); held.landing = now }
    if (held.landing !== undefined) {
      const t = (now - held.landing) / 260
      if (t >= 1) { held.landing = undefined; if (store.get(name) === view && view.ui.landing) store.patchUi(name, { landing: undefined }) }
      else { scale *= t < 0.6 ? 0.82 + 0.22 * ease(t / 0.6) : 1.04 - 0.04 * ease((t - 0.6) / 0.4); alpha *= t < 0.6 ? 0.4 + 0.6 * ease(t / 0.6) : 1; animating = true }
    }
    // Focus's fade: gone, a box isn't drawn; on its way out or back, it takes no pointer.
    const faded = held.faded = this.o.board.fade.of(node.id)
    card.root.scale.set(scale)
    card.root.position.set(x + node.bounds.w * (1 - scale) / 2, y + node.bounds.h * (1 - scale) / 2)
    card.root.alpha = alpha * faded
    card.root.eventMode = faded < 1 ? "none" : "passive"
    card.root.zIndex = dragging ? 3 : state.hover ? 2 : node.selected ? 1 : 0
    // A file dropped is first drawn with its picture: held back until it's decoded or can't be (upload: "each is first drawn where and as it
    // stays, its picture decoded"). A quarter second at most let twenty dropped at once on a slow machine show empty first (e2e
    // 43973616269). Held whether it's still being placed or Calcifer's row for it came first (a read reaches the store as it lands,
    // cl-1018); only a file dropped here has a picture of its own bytes, and a box already drawn stays.
    const main = card.picture
    const waits = held.waits = Boolean(!held.shown && main?.local && !main.handle?.texture && !main.handle?.failed && !main.next?.failed)
    card.root.visible = !frame.hidden.has(name) && !waits && faded > 0
    if (card.root.visible) held.shown = true
    card.pin(Math.max(0.0001, frame.camera.zoom), env.titleSize)
    const onScreen = card.root.visible
      && node.bounds.x + node.bounds.w > screen.x
      && node.bounds.x < screen.x + screen.w
      && node.bounds.y + node.bounds.h > screen.y
      && node.bounds.y < screen.y + screen.h
    const pulse = onScreen ? card.animate(now, env) : (card.stopAnimate(), false)
    return { motion: animating || waits, pulse }
  }

  private request(picture: ScenePicture, width: number, dpr: number): ReturnType<CardEnv["request"]> {
    const project = this.o.store.projectId
    // At the canvas's own zoom: in Focus and on the way back, the one it rests at outside it (cl-1207).
    const zoom = this.o.store.restZoom ?? this.settledZoom
    const size = Math.max(256, Math.min(4096, 2 ** Math.ceil(Math.log2(Math.max(1, width * zoom * dpr)))))
    const here = this.o.store.files.get(picture.sha256)
    if (here?.picture) return { source: { kind: "local" as const, url: here.picture, file: here.file }, width: size, local: true }
    if (here?.of) {
      const drawn = this.request({ kind: picture.kind, ...here.of }, width, dpr)
      return drawn && { ...drawn, cut: here.rect }
    }
    if (!project || onlyHere(picture.sha256)) return null
    if (picture.glimpse) return { source: { kind: "output" as const, run: picture.glimpse.run, output: picture.glimpse.output, index: picture.glimpse.index, rev: picture.glimpse.rev }, width: size, local: false }
    if (!picture.sha256) return null
    const sha256 = hexOf(picture.sha256)
    if (size > 2048 && picture.kind === "image" && picture.path) {
      return {
        source: { kind: "file" as const, sha256, path: picture.path },
        width: size,
        local: false,
        standIn: { source: { kind: "thumb" as const, sha256 }, width: 512 },
      }
    }
    if (size > 512 && picture.kind === "image") {
      const thumbWidth = size <= 1024 ? 1024 : 2048
      return {
        source: { kind: "thumb" as const, sha256, width: thumbWidth },
        width: size,
        local: false,
        standIn: { source: { kind: "thumb" as const, sha256 }, width: 512 },
      }
    }
    return { source: { kind: "thumb" as const, sha256 }, width: Math.min(size, 512), local: false }
  }

  /** Context restored: every resident card draws again at once. */
  redrawAll() { for (const held of this.held.values()) { held.key = undefined; held.view.refresh() } this.faults.clear(); this.o.invalidate() }

  views(): Iterable<[string, Held]> { return this.held }
  viewOf(name: string): Held | undefined { const id = this.o.board.byName(name)?.id; return id ? this.held.get(id) : undefined }
  /** Where the card's "Waiting for …" words lead, as it shows them now. */
  leadsOf(name: string) { return this.viewOf(name)?.show?.progress?.leads }
  get settled() { return this.settledZoom }

  private release(id: string, held: Held) {
    this.held.delete(id)
    if (this.spare.length < SPARE_MAX) {
      held.view.reset()
      held.view.root.removeFromParent()
      this.spare.push(held.view)
    } else {
      held.view.destroy()
    }
  }

  destroy() {
    this.reducedMotionQuery?.removeEventListener("change", this.onReducedMotion)
    for (const [id, held] of [...this.held]) {
      this.held.delete(id)
      held.view.destroy()
    }
    for (const view of this.spare) view.destroy()
    this.spare = []
    this.layer.destroy({ children: true })
    this.connectorsLayer.destroy({ children: true })
    this.marqueeLayer.destroy({ children: true })
    this.rings.destroy()
  }
}

/** The page's tokens, once per theme. */
function paletteOf(): Palette {
  const css = getComputedStyle(document.documentElement)
  const read = (name: string, fallback: string) => new Color(css.getPropertyValue(name).trim() || fallback)
  const num = (name: string, fallback: string) => read(name, fallback).toNumber()
  const edge = read("--box-edge", "#ffffff40"), shade = read("--box-shade", "#0000008c")
  const mark = read("--mark", "#ffffff38"), mark2 = read("--mark2", "#ffffff70")
  const noteEdge = read("--note-edge", "#756b5699"), noteLatch = read("--note-latch", "#a1927399")
  return {
    card: num("--card", "#17181b"), well: num("--well", "#0a0a0b"), line: num("--line", "#2b2d32"), ink: num("--ink", "#e8e6e1"), mute: num("--mute", "#a3a5ac"),
    select: num("--select", "#0d99ff"),
    queued: num("--state-queued", "#9a9ca3"), paused: num("--state-queued", "#9a9ca3"), running: num("--state-running", "#5aa9ff"), unseen: num("--state-unseen", "#4ade80"), failed: num("--state-failed", "#f0625d"),
    ember: num("--ember", "#ff8a3d"), ember2: num("--ember2", "#ffb37d"), slot: num("--ood", "#e6c14b"),
    line2: num("--line2", "#3a3d44"), mark: mark.toNumber(), markAlpha: mark.alpha, mark2: mark2.toNumber(), mark2Alpha: mark2.alpha,
    box: num("--box", "#202226"), edge: edge.toNumber(), edgeAlpha: edge.alpha, shade: shade.toNumber(), shadeAlpha: shade.alpha,
    noteBg: num("--note-bg", "#23221d"), noteEdge: noteEdge.toNumber(), noteEdgeAlpha: noteEdge.alpha, noteLatch: noteLatch.toNumber(), noteLatchAlpha: noteLatch.alpha,
    check: css.getPropertyValue("--check").trim() || "#fbfbfb", check2: css.getPropertyValue("--check2").trim() || "#e8e8e8",
  }
}
