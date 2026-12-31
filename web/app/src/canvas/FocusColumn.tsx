import { type ReactNode, type RefObject, useLayoutEffect, useRef, useSyncExternalStore } from "react"
import { loadAssistantHeight } from "../app/view"
import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import { focusMs } from "./hooks/useFocusCameraController"

const wide = () => matchMedia("(min-width: 760px)")
const onWide = (listener: () => void) => {
  const query = wide()
  query.addEventListener("change", listener)
  return () => query.removeEventListener("change", listener)
}

/** Whether a side of Focus has its room beside the picture. Folded, it gives it up, and the picture grows into it: not while a film plays or a
 *  clip is dragged, but once that's over. Opened, it has it at once. */
export function useHasRoom(open: boolean): boolean {
  const still = useSignal(useCanvasStore().still) > 0
  const had = useRef(open)
  if (open || !still) had.current = open
  return had.current
}

/** Whether the assistant's chat has a place of its own in Focus: it's open, and the window has room for that. */
export function useChatBeside(): boolean {
  const open = useSignal(useCanvasStore().assistantOpen)
  return useHasRoom(useSyncExternalStore(onWide, () => wide().matches) && open)
}

/** As the chat itself opens and shuts (AssistantCard.css). */
const MOVE = { duration: 300, easing: "cubic-bezier(0.3, 0.75, 0.25, 1)" }

/** What `element` holds has its new place and size at once as `when` changes, and is seen going there from where it was. `wide`: as wide as it
 *  was at first, else scaled. */
export function useGoesThere(element: RefObject<HTMLElement | null>, when: unknown, wide = false) {
  const was = useRef(when)
  const from = useRef<DOMRect | null>(null)
  if (was.current !== when) {
    was.current = when
    from.current = element.current?.getBoundingClientRect() ?? null
  }
  useLayoutEffect(() => {
    const before = from.current
    from.current = null
    if (!before?.width || !focusMs()) return
    // Before the next frame is drawn, once all of the page has its new place.
    const drawn = requestAnimationFrame(() => {
      const held = element.current
      if (!held || held.closest("[data-resizing]")) return
      const now = held.getBoundingClientRect()
      if (!now.width) return
      const [x, y] = [before.left - now.left, before.top - now.top]
      // It ends as none: what reads its place afterwards reads the true one.
      held.animate(
        wide
          ? [{ transform: `translate(${x}px, ${y}px)`, width: `${before.width}px` }, { transform: "none", width: `${now.width}px` }]
          : [{ transformOrigin: "0 0", transform: `translate(${x}px, ${y}px) scale(${before.width / now.width})` }, { transformOrigin: "0 0", transform: "none" }],
        MOVE,
      )
    })
    return () => cancelAnimationFrame(drawn)
  }, [element, when, wide])
}

/** The left column of Focus: room for the assistant's chat while it's open, and the references below it. The chat has
 *  what they leave, and most of the column in any case: more of them scroll. Beside a film it's as high as the film's room. It isn't in here itself,
 *  as it's the same one on the canvas: it lies over its room (`AssistantCard`). */
export function FocusColumn({ children }: { children?: ReactNode }) {
  const store = useCanvasStore()
  const beside = useChatBeside()
  const pulled = useSignal(store.chatPulled) ?? loadAssistantHeight("focus")
  const room = useRef<HTMLDivElement>(null)
  const below = useRef<HTMLDivElement>(null)
  useGoesThere(below, beside, true)
  useLayoutEffect(() => {
    const held = room.current
    if (!beside || !held) return
    const measure = () => {
      const { top, height, width } = held.getBoundingClientRect()
      const was = store.chatRoom.get()
      if (was?.top !== top || was.height !== height || was.width !== width) store.chatRoom.set({ top, height, width })
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(held)
    // What stands over the column moves it.
    if (held.closest(".focus-body")) observer.observe(held.closest(".focus-body")!)
    return () => {
      observer.disconnect()
      store.chatRoom.set(null)
    }
  }, [store, beside])
  return (
    <div className="focus-column">
      {beside && <div ref={room} className="focus-chat-room" data-pulled={pulled ? true : undefined} style={pulled ? { flexBasis: pulled } : undefined} />}
      {children && <div ref={below} className="focus-column-below">{children}</div>}
    </div>
  )
}
