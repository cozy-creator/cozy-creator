// HTML5 file drop, file picker, what is let go from a list, and node drag/Alt-copy callbacks (#4650 §3.1).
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
import { importRaws } from "../character/edit"
import type { Board } from "../board/Board"
import type { CanvasStore, ElementNode } from "../CanvasStore"
import { LET_GO, type LetGo, type Load } from "../carry"
import { copyOf, middleOf } from "../copy"
import type { Placer } from "../place"

export const ACCEPT = "image/*,video/*,audio/*"

type Pointing = ReactMouseEvent | MouseEvent | TouchEvent
const altHeld = (event: Pointing) => event.altKey
const hasFiles = (event: DragEvent) => event.dataTransfer.types.includes("Files")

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

  // What's carried in the page, let go here: a box of its own, whatever lies there.
  const land = useCallback(
    (load: Load, x: number, y: number) => {
      const point = flow.screenToWorld({ x, y })
      if (load.tool) placer.addTool(load.tool, point)
      if (load.take) placer.addFile(load.take, point)
    },
    [placer, flow],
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
      const files = [...event.dataTransfer.files]
      if (!files.length) return
      const open = store.focusedName.get()
      // On the canvas each is a box of its own, whatever lies there; in Focus they're for the open box.
      if (!open) return placer.add(files, flow.screenToWorld({ x: event.clientX, y: event.clientY }))
      const target = store.get(open)
      if (target?.asset?.fields?.character) importRaws(store, target, files)
      else if (store.joins(open)) placer.join(files, open)
      else store.ports.placeFiles(files, { placed: (names) => { if (target?.asset?.tool) store.takeInto(open, names) } }, open)
    },
    [placer, flow, store],
  )

  const dragStop = useCallback(
    (event: Pointing, nodes: ElementNode[]) => {
      if (!nodes.some((node) => store.isDragging(node.data.name))) return
      const { clientX: x, clientY: y } = "clientX" in event ? event : event.changedTouches[0]!
      const talk = document.elementFromPoint(x, y)?.closest(".assistant-talk")
      // Let go on the chat, boxes are named there and go back where they were: they'd lie under it.
      if (talk) {
        store.dragDropped(nodes)
        for (const node of nodes) talk.dispatchEvent(new CustomEvent(LET_GO, { detail: { load: { name: node.data.name }, x, y } }) satisfies LetGo)
        return
      }
      if (!altHeld(event)) return store.dragStopped(nodes)
      // Let go with Alt or Option held, copies land there and what was carried goes back where it was, as in Figma.
      const copies = nodes.flatMap((node) => (node.type === "element" ? (copyOf(store, node.data.name, true) ?? []) : []))
      store.dragDropped(nodes)
      if (copies.length) selectOnly(placer.paste(copies, middleOf(copies), "Copied"))
    },
    [store, placer, selectOnly],
  )

  const nodeDragStart = useCallback((_: unknown, __: unknown, nodes: ElementNode[]) => store.dragStarted(nodes), [store])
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
    nodeDragStop,
    dragCancel: useCallback((nodes: ElementNode[]) => store.dragDropped(nodes), [store]),
  }
}
