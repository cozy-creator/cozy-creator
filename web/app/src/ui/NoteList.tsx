import { AnimatePresence, m } from "framer-motion"
import { useEffect, useLayoutEffect, useRef } from "react"
import { useConnection } from "../app/Connection"
import { useAskedImage } from "../app/media"
import { Icon } from "./Icon"
import { ITEM_TRANSITION, POPOVER_TRANSITION } from "./motion"
import { dismiss, hold, listing, markViewed, type Note, noteProject, notes, open, past, remove, unviewed } from "./notes"
import { pressBeganOutside } from "./press"
import { useSignal } from "./signal"
import "./NoteList.css"

const BELL = "M10 3.2a4.8 4.8 0 00-4.8 4.8v3.6L3.7 14h12.6l-1.5-2.4V8A4.8 4.8 0 0010 3.2zM8.2 16.4a1.9 1.9 0 003.6 0"

function NotePicture({ project, sha256 }: { project: string; sha256: string }) {
  const { client } = useConnection()
  const image = useAskedImage(project, sha256, client.thumb(project, sha256))
  return image.src ? <img key={image.request} className="note-picture" src={image.src} alt="" draggable={false} onLoad={image.onLoad} onError={image.onError} /> : <span className="note-picture" />
}

/** One notice: pressed, it opens what it's about. */
function Line({ note, isNew, off, offLabel }: { note: Note; isNew?: boolean; off: () => void; offLabel: string }) {
  const [first] = note.all
  return (
    <div className="note" data-note={note.id} data-unviewed={isNew ? "" : undefined}>
      <button type="button" className="note-open" onClick={() => open(note)}>
        {first.what === "done" && first.sha256 && note.project && <NotePicture project={note.project} sha256={first.sha256} />}
        <span className="line">{note.message}</span>
      </button>
      <button type="button" className="iconb" aria-label={offLabel} title={offLabel} onClick={off}>
        <Icon name="close" />
      </button>
    </div>
  )
}

/** The bell in the header, beside the menu: it lists the notices. A new one, and the list, open below the header, where nothing is worked with. */
export function Notes() {
  const project = useSignal(noteProject)
  const mine = (note: Note) => !note.project || note.project === project
  const up = useSignal(notes).filter(mine)
  const said = useSignal(past).filter(mine).reverse()
  const isNew = useSignal(unviewed)
  const listed = useSignal(listing)
  const root = useRef<HTMLDivElement>(null)
  const list = useRef<HTMLDivElement>(null)
  const count = said.filter(({ id }) => isNew.has(id)).length
  const label = count > 0 ? `Notifications (${count} new)` : "Notifications"
  const shut = () => {
    markViewed(...said.map(({ id }) => id))
    listing.set(false)
  }
  useLayoutEffect(() => { if (listed) list.current?.focus({ preventScroll: true }) }, [listed])
  useEffect(() => {
    if (!listed) return
    const inside = (element: Element) => Boolean(root.current?.contains(element))
    const click = (event: MouseEvent) => {
      if (event.button === 0 && event.target instanceof Element && !inside(event.target) && pressBeganOutside(inside)) shut()
    }
    const key = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return
      event.preventDefault()
      event.stopPropagation()
      shut()
      root.current?.querySelector<HTMLElement>(".notes-bell")?.focus({ preventScroll: true })
    }
    document.addEventListener("click", click, true)
    window.addEventListener("keydown", key, true)
    return () => {
      document.removeEventListener("click", click, true)
      window.removeEventListener("keydown", key, true)
    }
  })
  return (
    <div className="notes" ref={root}>
      <button type="button" className="tb notes-bell" aria-label={label} title={label} aria-haspopup="dialog" aria-expanded={listed} onClick={() => (listed ? shut() : listing.set(true))}>
        <svg className="icon" viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
          <path d={BELL} />
        </svg>
        {count > 0 && <span className="notes-count">{count > 99 ? "99+" : count}</span>}
      </button>
      {listed ? (
        <m.div ref={list} className="notes-log" role="dialog" aria-label="Notifications" tabIndex={-1} onKeyDown={(event) => event.stopPropagation()}
          initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} transition={POPOVER_TRANSITION}>
          {said.length ? (
            <>
              <div className="notes-log-head">
                <b>Notifications</b>
                <button type="button" className="notes-log-clear" onClick={() => remove(...said.map(({ id }) => id))}>
                  Clear all
                </button>
              </div>
              {said.map((note) => <Line key={note.id} note={note} isNew={isNew.has(note.id)} off={() => remove(note.id)} offLabel="Remove" />)}
            </>
          ) : (
            <p className="notes-none">No notifications.</p>
          )}
        </m.div>
      ) : (
        <div className="note-stack" role="status" onPointerEnter={() => hold(true)} onPointerLeave={() => hold(false)}>
          <AnimatePresence initial={false}>
            {up.map((note) => (
              <m.div key={note.id} layout initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0, overflow: "visible" }} exit={{ opacity: 0, y: -10, height: 0, overflow: "hidden" }} transition={ITEM_TRANSITION}>
                <Line note={note} off={() => dismiss(note.id)} offLabel="Dismiss" />
              </m.div>
            ))}
          </AnimatePresence>
        </div>
      )}
    </div>
  )
}
