// Incremental DOM/a11y bridge (name overlays, screen-reader card list, live selection announcements,
// hover tooltip text, world transform/fade sync, and `canvasAt` hit-test) extracted from Stage.tsx.
import { isRenderAsked, type CanvasStore, type ElementNode, type NodeRecord } from "../CanvasStore"
import { formatRenderFailure } from "../../ui/errorCopy"
import { setBoxRect } from "../../ui/inPlace"
import { whyFailed } from "../shown"
import { SAID, unseenSaid, viewState } from "../StateDot"
import type { Board } from "./Board"
import type { Hit } from "./CardView"
import { pictureBox } from "./presentation"

export interface CardSummary {
  id: string
  name: string
  label: string
  selected: boolean
  cancel: boolean
}

export interface NameOverlay {
  id: string
  name: string
  draft?: string
  box: { x: number; y: number; w: number; under: number }
}

/** What a box's dots say on hover: its run's state, then what's new and not looked at. */
export const dotsSaid = (view: NodeRecord): string => {
  const state = viewState(view)
  const count = view.asset?.unseen?.length ?? 0
  const why = state === "failed" ? whyFailed(view) : null
  return [why ? formatRenderFailure(view.localName, why).headline.replace(/\.$/, "") : state && state !== "unseen" ? SAID[state] : "", count ? unseenSaid(count, view.asset?.noun ?? "version") : ""]
    .filter(Boolean)
    .join(". ")
}

/** Browser tooltip text for a hovered card part (truncated title, note controls, or state dots). */
export function hoverTitleOf(hit: Hit | null, store: CanvasStore): string {
  if (!hit) return ""
  if (hit.part !== "title" && hit.part !== "dot" && hit.part !== "collapse" && hit.part !== "detach" && hit.part !== "more") return ""
  const view = store.get(hit.name)
  if (!view) return ""
  switch (hit.part) {
    case "title":
      return view.localName
    case "collapse":
      return view.ui.collapsed ? "Expand note" : "Collapse note"
    case "more":
      return "What can be done with it"
    case "detach":
      return view.ui.attachedTo ? `Detach from ${view.ui.attachedTo}` : "Detach note"
    case "dot":
      return dotsSaid(view)
  }
}

const sameOverlays = (a: readonly NameOverlay[], b: readonly NameOverlay[]) =>
  a.length === b.length &&
  a.every((one, i) => {
    const other = b[i]
    return (
      one.id === other.id &&
      one.name === other.name &&
      one.draft === other.draft &&
      one.box.x === other.box.x &&
      one.box.y === other.box.y &&
      one.box.w === other.box.w &&
      one.box.under === other.box.under
    )
  })

const sameCards = (a: readonly CardSummary[], b: readonly CardSummary[]) =>
  a.length === b.length && a.every((one, i) => one === b[i])

export interface DomBridgeOptions {
  element: HTMLElement
  world(): HTMLElement | null
  board: Board
  store: CanvasStore
  visible(): boolean
  onSelectionChange(value: { nodes: readonly ElementNode[] }): void
  setSaid(text: string): void
  setOverlays(updater: (previous: NameOverlay[]) => NameOverlay[]): void
  setCards(cards: CardSummary[]): void
}

export interface DomBridge {
  placeWorld(): void
  fadeWorld(): void
  publishOverlays(): void
  scheduleOverlays(): void
  publishCards(changed?: ReadonlySet<string>): void
  scheduleCards(): void
  announce(changed?: ReadonlySet<string>): void
  publishAll(): void
  destroy(): void
}

export function createDomBridge(o: DomBridgeOptions): DomBridge {
  const { element, world, board, store, visible } = o
  let stopped = false
  let prevCards: CardSummary[] = []
  const prevCardsById = new Map<string, CardSummary>()
  let cardsFrame = 0
  let overlaysFrame = 0
  let prevOverlaysEmpty = true
  let announced = ""
  const announcedSelected = new Set<string>()

  const placeWorld = () => {
    const container = world()
    if (!container) return
    const view = board.camera.getViewport()
    container.style.transform = `translate(${view.x}px,${view.y}px) scale(${view.zoom})`
  }

  // What's typed over a box (its name) fades with it as Focus opens and closes.
  const fadeWorld = () => {
    for (const over of world()?.children ?? []) {
      const el = over as HTMLElement
      const faded = board.fade.of(el.dataset.id ?? "")
      el.style.opacity = faded < 1 ? String(faded) : ""
      el.style.visibility = faded > 0 ? "" : "hidden"
      el.inert = faded < 1
    }
  }

  const publishOverlays = () => {
    const drafts = store.draftIds
    if (!drafts.size) {
      if (!prevOverlaysEmpty) {
        prevOverlaysEmpty = true
        o.setOverlays((previous) => (previous.length ? [] : previous))
      }
      return
    }
    const next: NameOverlay[] = []
    // The box open in Focus has its fields there; the canvas draws none over it.
    const focused = store.focusedName.get()
    for (const id of drafts) {
      const node = board.getNode(id)
      if (!node) continue
      const view = store.get(node.data.name)
      if (!view || view.ui.draftName === undefined || node.data.name === focused) continue
      const body = pictureBox({ id: node.id, name: node.data.name, box: node.bounds, view, selected: Boolean(node.selected) })
      next.push({
        id: node.id,
        name: node.data.name,
        draft: view.ui.draftName,
        box: { x: node.bounds.x, y: node.bounds.y, w: node.bounds.w, under: body.y + body.h - node.bounds.y },
      })
    }
    prevOverlaysEmpty = next.length === 0
    o.setOverlays((previous) => (sameOverlays(previous, next) ? previous : next))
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
    // Pure reorders emit changed.size === 0 and still rebuild order.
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
      const going = Boolean(view?.asset && (view.asset.standing === "making" || view.ui.queued || isRenderAsked(view)))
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
      o.setCards(list)
    }
  }

  const scheduleCards = () => {
    if (cardsFrame) return
    cardsFrame = requestAnimationFrame(() => {
      cardsFrame = 0
      if (!stopped) publishCards()
    })
  }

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
      o.onSelectionChange({ nodes })
      // The selected box, said by name to a screen reader as the arrows walk the boxes.
      const first = nodes[0]
      o.setSaid(first ? store.get(first.data.name)?.localName ?? first.data.name : "")
    }
  }

  // Where a box is drawn, for what's said at it; none while the canvas is covered by Focus.
  setBoxRect((name) => {
    const node = visible() && !store.focusedName.get() ? board.byName(name) : undefined
    if (!node) return null
    const { x, y, w, h } = node.bounds
    const [from, to] = [board.camera.worldToScreen({ x, y }), board.camera.worldToScreen({ x: x + w, y: y + h })]
    return new DOMRect(from.x, from.y, to.x - from.x, to.y - from.y)
  })

  // What lies at a client point for a drop: the topmost box whose body is there, past any box being carried.
  const unbindCanvasAt = store.bindPorts({
    canvasAt: (x, y) => {
      if (!visible()) return null
      const top = document.elementFromPoint(x, y)
      if (!top || !element.contains(top)) return null
      const point = board.camera.screenToWorld({ x, y })
      const under = board.query({ x: point.x, y: point.y, w: 0, h: 0 }).reverse()
      const found = under
        .sort((a, b) => Number(Boolean(b.selected)) - Number(Boolean(a.selected)))
        .find((node) => {
          const view = store.get(node.data.name)
          if (!view || store.isDragging(node.data.name)) return false
          const body = pictureBox({ id: node.id, name: node.data.name, box: node.bounds, view, selected: Boolean(node.selected) })
          return point.x >= body.x && point.x <= body.x + body.w && point.y >= node.bounds.y && point.y <= body.y + body.h
        })
      return found?.data.name ?? null
    },
  })

  return {
    placeWorld,
    fadeWorld,
    publishOverlays,
    scheduleOverlays,
    publishCards,
    scheduleCards,
    announce,
    publishAll() {
      publishOverlays()
      publishCards()
      placeWorld()
    },
    destroy() {
      stopped = true
      if (cardsFrame) { cancelAnimationFrame(cardsFrame); cardsFrame = 0 }
      if (overlaysFrame) { cancelAnimationFrame(overlaysFrame); overlaysFrame = 0 }
      unbindCanvasAt()
      setBoxRect(() => null)
    },
  }
}
