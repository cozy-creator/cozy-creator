// HTML5 file drop, file picker, internal LET_GO/carriedAt drop routing, and node drag/Alt-copy callbacks (#4650 §3.1).
import {
  type ChangeEvent,
  type DragEvent,
  type MouseEvent as ReactMouseEvent,
  type RefObject,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react"
import { say } from "../../ui/notes"
import { importRaws } from "../character/edit"
import type { Board } from "../board/Board"
import type { CanvasStore, ElementNode } from "../CanvasStore"
import { carriedAt, LET_GO, type LetGo, type Load } from "../carry"
import { boxAt, carriedOver, letGo } from "../checkpoints"
import { copyOf, middleOf } from "../copy"
import type { Placer } from "../place"

export const ACCEPT = "image/*,video/*,audio/*"

type Pointing = ReactMouseEvent | MouseEvent | TouchEvent
const pointOf = (event: Pointing) => ("clientX" in event ? event : event.changedTouches[0])
const altHeld = (event: Pointing) => event.altKey
const hasFiles = (event: DragEvent) => event.dataTransfer.types.includes("Files")

const draggedEls = (nodes: ElementNode[]) => {
  const ids = new Set(nodes.map((node) => node.id))
  return [...document.querySelectorAll<HTMLElement>(".canvas-node[data-id]")].filter((element) =>
    ids.has(element.dataset.id!),
  )
}

export interface UseProjectDropHandlerOptions {
  active: boolean
  store: CanvasStore
  flow: Board
  placer: Placer
  stage: RefObject<HTMLDivElement | null>
  visibleCentre: () => { x: number; y: number }
  selectOnly: (names: string[]) => void
}

export interface ProjectDropHandler {
  veil: boolean
  picker: RefObject<HTMLInputElement | null>
  choose: () => void
  picked: (event: ChangeEvent<HTMLInputElement>) => void
  onDragEnter: (event: DragEvent) => void
  onDragOver: (event: DragEvent) => void
  onDragLeave: (event: DragEvent) => void
  onDrop: (event: DragEvent) => void
  nodeDragStart: (_: unknown, __: unknown, nodes: ElementNode[]) => void
  nodeDrag: (event: Pointing, _: unknown, nodes: ElementNode[]) => void
  nodeDragStop: (event: Pointing, _: unknown, nodes: ElementNode[]) => void
  dragCancel: (nodes: ElementNode[]) => void
}

export function useProjectDropHandler({
  active,
  store,
  flow,
  placer,
  stage,
  visibleCentre,
  selectOnly,
}: UseProjectDropHandlerOptions): ProjectDropHandler {
  const [veil, setVeil] = useState(false)
  const picker = useRef<HTMLInputElement>(null)
  const choose = useCallback(() => picker.current?.click(), [])

  // Never leave a drop veil stuck visible when the canvas is covered or locked.
  useEffect(() => {
    if (!active) setVeil(false)
  }, [active])

  const picked = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const files = [...(event.target.files ?? [])]
      event.target.value = ""
      if (!files.length) return
      placer.add(files, visibleCentre(), undefined, undefined, true)
    },
    [placer, visibleCentre],
  )

  // What's carried in the page, let go here: on a box that takes it, else by what it is.
  const land = useCallback(
    (load: Load, x: number, y: number) => {
      if (letGo(store, x, y)) return
      const point = flow.screenToWorld({ x, y })
      const under = boxAt(store, x, y)
      if (load.name) {
        const target = store.dropTargetAt(x, y, [])
        if (target) target.drop([load.name], x, y)
        else if (under) store.takeInto(under, [load.name])
        store.setHot(null)
        return
      }
      if (load.tool) placer.addTool(load.tool, point, load.fields)
      if (load.take && !(under && store.takePicture(under, load.take))) placer.addFile(load.take, point)
    },
    [placer, flow, store],
  )

  useEffect(() => {
    const el = stage.current
    if (!el) return
    const heard = (event: Event) => {
      const { load, x, y } = (event as LetGo).detail
      land(load, x, y)
    }
    el.addEventListener(LET_GO, heard)
    return () => el.removeEventListener(LET_GO, heard)
  }, [stage, land])

  // While something's carried, what would take it says so.
  useEffect(
    () =>
      carriedAt.subscribe(() => {
        const at = carriedAt.get()
        if (at) carriedOver(store, at.x, at.y)
        else store.setHot(null)
      }),
    [store],
  )

  // Files from the computer: the browser's own drag.
  const onDragEnter = useCallback((event: DragEvent) => {
    if (hasFiles(event)) setVeil(true)
  }, [])

  const onDragOver = useCallback((event: DragEvent) => {
    if (!hasFiles(event)) return
    event.preventDefault()
    event.dataTransfer.dropEffect = "copy"
  }, [])

  const onDragLeave = useCallback((event: DragEvent) => {
    if (!event.currentTarget.contains(event.relatedTarget as globalThis.Node | null)) setVeil(false)
  }, [])

  const onDrop = useCallback(
    (event: DragEvent) => {
      if (!hasFiles(event)) return
      setVeil(false)
      // Taken already, by the timeline they were let go on.
      if (event.defaultPrevented) return
      event.preventDefault()
      const point = flow.screenToWorld({ x: event.clientX, y: event.clientY })
      const open = store.focusedName.get()
      const under = open ?? boxAt(store, event.clientX, event.clientY)
      const files = [...event.dataTransfer.files]
      if (!files.length) return
      const target = under ? store.get(under) : undefined
      if (target?.asset?.fields?.character) importRaws(store, target, files)
      else if (under && store.joins(under)) placer.join(files, under)
      else if (open) {
        const placed = (names: string[]) => (target?.asset?.tool ? store.takeInto(open, names) : say(`Put ${names.join(", ")} beside ${open}`))
        store.ports.placeFiles(files, { placed }, open)
      } else if (under && store.get(under)?.asset?.tool) placer.add(files, point, { placed: (names) => store.takeInto(under, names) })
      else placer.add(files, point)
    },
    [placer, flow, store],
  )

  // While something's carried, what could take it says so, with no render of anything it isn't.
  const carrying = useCallback((held: boolean) => stage.current?.toggleAttribute("data-carrying", held), [stage])

  const dragStart = useCallback(
    (nodes: ElementNode[]) => {
      carrying(true)
      store.dragStarted(nodes)
    },
    [store, carrying],
  )

  const dragging = useCallback(
    (event: Pointing, nodes: ElementNode[]) => {
      const { clientX, clientY } = pointOf(event)
      // Alt or Option held, it's a copy that's carried: it goes where it's let go, into nothing.
      const copying = altHeld(event)
      stage.current?.toggleAttribute("data-copying", copying)
      if (copying) {
        stage.current?.removeAttribute("data-offering")
        store.updateDragSnap(nodes, true)
        return store.setHot(null)
      }
      const names = nodes.map((node) => node.data.name)
      const { target, why } = store.offered(clientX, clientY, names, draggedEls(nodes))
      if (!why) target?.over(names, clientX, clientY)
      const offering = Boolean(target) && !why
      stage.current?.toggleAttribute("data-offering", offering)
      store.updateDragSnap(nodes, offering)
    },
    [store, stage],
  )

  const clearDrag = useCallback(() => {
    carrying(false)
    stage.current?.removeAttribute("data-offering")
    stage.current?.removeAttribute("data-copying")
    store.refusing.set(null)
    store.snapPreview.set(null)
    store.setHot(null)
  }, [store, stage, carrying])

  const dragCancel = useCallback(
    (nodes: ElementNode[]) => {
      store.dragDropped(nodes)
      clearDrag()
    },
    [store, clearDrag],
  )

  const dragStop = useCallback(
    (event: Pointing, nodes: ElementNode[]) => {
      if (!nodes.some((node) => store.isDragging(node.data.name))) return
      // Let go with Alt or Option held, copies land there and what was carried goes back where it was, as in Figma.
      if (altHeld(event)) {
        const copies = nodes.flatMap((node) => (node.type === "element" ? (copyOf(store, node.data.name, true) ?? []) : []))
        dragCancel(nodes)
        if (copies.length) selectOnly(placer.paste(copies, middleOf(copies), "Copied"))
        return
      }
      const { clientX, clientY } = pointOf(event)
      const { target, why } = store.offered(
        clientX,
        clientY,
        nodes.map((node) => node.data.name),
        draggedEls(nodes),
      )
      clearDrag()
      if (!target) {
        return store.dragStopped(nodes)
      }
      // Let go on what takes boxes, what was carried goes back where it was: a drop is never a move, a refused one included.
      store.dragDropped(nodes)
      if (why) say(why)
      else target.drop(nodes.map((node) => node.data.name), clientX, clientY)
    },
    [store, placer, selectOnly, clearDrag, dragCancel],
  )

  const nodeDragStart = useCallback((_: unknown, __: unknown, nodes: ElementNode[]) => dragStart(nodes), [dragStart])
  const nodeDrag = useCallback((event: Pointing, _: unknown, nodes: ElementNode[]) => dragging(event, nodes), [dragging])
  const nodeDragStop = useCallback((event: Pointing, _: unknown, nodes: ElementNode[]) => dragStop(event, nodes), [dragStop])

  return {
    veil,
    picker,
    choose,
    picked,
    onDragEnter,
    onDragOver,
    onDragLeave,
    onDrop,
    nodeDragStart,
    nodeDrag,
    nodeDragStop,
    dragCancel,
  }
}
