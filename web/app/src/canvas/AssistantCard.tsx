import { type KeyboardEvent, type PointerEvent, useCallback, useEffect, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { loadAssistantHeight, saveAssistantHeight } from "../app/view"
import { useSignal } from "../ui/signal"
import { AssistantTalk, useAssistant } from "./AssistantTalk"
import { useCanvasStore } from "./context"
import "./AssistantCard.css"

const KEY = /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘/" : "Ctrl+/"
const talk = () => document.querySelector<HTMLElement>(".assistant-talk")

/** Opens and shuts the chat with the project's assistant, by its key too, and says while it's shut that something came. `slot`: the cat and
 *  the symbol in the header, which it lies over, seen only by its focus ring and its dot. */
export function AssistantButton({ slot }: { slot: HTMLElement | null }) {
  const store = useCanvasStore()
  const open = useSignal(store.assistantOpen)
  const { asset } = useAssistant().view
  const landed = asset?.prefixes?.length ?? 0
  // What there is as the project is first read isn't news.
  const seen = useRef<number>(undefined)
  if (open || (asset && seen.current === undefined)) seen.current = landed
  const news = !open && (landed > (seen.current ?? landed) || Boolean(asset?.work?.some((work) => work.asks)))
  // Where the caret was before it went to the chat.
  const cameFrom = useRef<Element | null>(null)
  const toCaret = useCallback(() => {
    cameFrom.current = document.activeElement
    store.assistantCaret.set(true)
  }, [store])
  const toggle = useCallback(() => {
    if (!store.assistantOpen.get()) {
      store.openAssistant(true)
      return toCaret()
    }
    const back = talk()?.contains(document.activeElement) ? cameFrom.current : null
    store.openAssistant(false)
    if (back instanceof HTMLElement && back.isConnected) back.focus({ preventScroll: true })
  }, [store, toCaret])
  useEffect(() => {
    // On many keyboards a / is typed with Shift.
    const key = (event: globalThis.KeyboardEvent) => {
      if (!(event.metaKey || event.ctrlKey) || event.altKey || event.key !== "/") return
      event.preventDefault()
      event.stopPropagation()
      // Open, with the caret elsewhere, the key brings it here.
      if (store.assistantOpen.get() && !talk()?.contains(document.activeElement)) toCaret()
      else toggle()
    }
    window.addEventListener("keydown", key, true)
    return () => window.removeEventListener("keydown", key, true)
  }, [store, toCaret, toggle])
  return slot && createPortal(
    <button type="button" className="assistant-button" aria-expanded={open} aria-label={open ? "Hide the assistant" : `Show the assistant${news ? ", which has something new" : ""}`} title={`${open ? "Hide" : "Talk to"} the assistant (${KEY})`} onClick={toggle}>
      {news && <span className="assistant-news" />}
    </button>,
    slot,
  )
}

const LEAST = 200
const TOP = 112

/** The chat with the project's assistant as a card at the top left, opening downwards. Its lower edge is pulled; a double click on that gives it its
 *  own height back. */
export function AssistantCard({ project }: { project: string }) {
  const store = useCanvasStore()
  const open = useSignal(store.assistantOpen)
  // In a picture's Focus its column says where it stands and how high.
  const room = useSignal(store.chatRoom)
  const where = room ? "focus" : "canvas"
  const [heights, setHeights] = useState(() => ({ canvas: loadAssistantHeight("canvas"), focus: loadAssistantHeight("focus") }))
  const height = heights[where]
  const setHeight = (height: number | undefined) => {
    setHeights({ ...heights, [where]: height })
    if (room) store.chatPulled.set(height)
  }
  const [pulling, setPulling] = useState(false)
  const element = useRef<HTMLElement>(null)
  // It's seen opening and shutting, and has any other height at once.
  const [stands, setStands] = useState(open)
  useEffect(() => {
    const done = setTimeout(() => setStands(open), 320)
    return () => clearTimeout(done)
  }, [open])
  const top = room?.top ?? TOP
  const size: React.CSSProperties & Record<`--${string}`, string> = room ? { top, "--h": `${room.height}px` } : height ? { "--wanted": `${height}px` } : {}
  const within = (wanted: number) => Math.round(Math.max(LEAST, Math.min(wanted, innerHeight - top - 64)))
  const pull = (event: PointerEvent<HTMLDivElement>) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) setHeight(within(event.clientY - top))
  }
  const step = (event: KeyboardEvent<HTMLDivElement>) => {
    const by = event.key === "ArrowUp" ? -24 : event.key === "ArrowDown" ? 24 : 0
    if (!by) return
    event.preventDefault()
    const next = within((element.current?.offsetHeight ?? LEAST) + by)
    setHeight(next)
    saveAssistantHeight(where, next)
  }
  const letGo = () => {
    if (!pulling) return
    setPulling(false)
    saveAssistantHeight(where, height)
  }
  return (
    <aside
      ref={element}
      className="assistant canvas-control"
      aria-label="Assistant"
      data-open={open || undefined}
      data-turning={stands !== open || undefined}
      inert={!open}
      style={size}
      onKeyDown={(event) => {
        // Its keys aren't the canvas's, but for Undo.
        if (!(event.metaKey || event.ctrlKey) || !["z", "y"].includes(event.key.toLowerCase())) event.stopPropagation()
        if (event.key === "Escape" && !event.isDefaultPrevented() && document.activeElement instanceof HTMLElement) document.activeElement.blur()
      }}
    >
      <div className="assistant-sheet">
        <div className="assistant-inside"><AssistantTalk project={project} /></div>
      </div>
      <div
        className="assistant-edge"
        role="separator"
        aria-orientation="horizontal"
        aria-label="Height of the chat"
        aria-valuemin={LEAST}
        aria-valuenow={height}
        tabIndex={0}
        onPointerDown={(event) => {
          if (event.button !== 0) return
          event.preventDefault()
          event.currentTarget.setPointerCapture(event.pointerId)
          setPulling(true)
        }}
        onPointerMove={pull}
        onLostPointerCapture={letGo}
        onDoubleClick={() => {
          saveAssistantHeight(where, undefined)
          setHeight(undefined)
        }}
        onKeyDown={step}
      />
    </aside>
  )
}
