import { AnimatePresence, motion } from "framer-motion"
import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { useConnection } from "../app/Connection"
import { useAskedImage } from "../app/media"
import { CopyError } from "./CopyError"
import { Icon } from "./Icon"
import { ITEM_TRANSITION, POPOVER_TRANSITION } from "./motion"
import {
  clearHistory,
  close,
  details,
  dismiss,
  hasMore,
  held,
  markAllViewed,
  type Note,
  notes,
  openHistory,
  opened,
  openNote,
  past,
  removePast,
  unread,
  unviewed,
} from "./notes"
import { pressBeganOutside } from "./press"
import { useSignal } from "./signal"
import "./NoteList.css"

/** A note's picture: a take's thumbnail, asked for as every file is (`useAskedImage`): one just made may not be drawn yet. */
function NotePicture({ picture }: { picture: NonNullable<Note["picture"]> }) {
  const { client } = useConnection()
  const image = useAskedImage(picture.project, picture.sha256, client.thumb(picture.project, picture.sha256))
  return image.src ? <img key={image.request} className="note-picture" src={image.src} alt="" draggable={false} onLoad={image.onLoad} onError={image.onError} /> : <span className="note-picture" />
}

/** Drawn as Icon draws: 20 by 20, in the text's colour. */
const Glyph = ({ d }: { d: string }) => (
  <svg className="icon" viewBox="0 0 20 20" width="14" height="14" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
    <path d={d} />
  </svg>
)
const BELL = "M10 3.2a4.8 4.8 0 00-4.8 4.8v3.6L3.7 14h12.6l-1.5-2.4V8A4.8 4.8 0 0010 3.2zM8.2 16.4a1.9 1.9 0 003.6 0"
const MORE = "M5.5 12.5L10 8l4.5 4.5"

/** One note on one line (Paul, 11-16): its words cut short with an ellipsis, its buttons on the line. History rows always expand on click
 *  or ⌃ so every notification can be read and copied in full; live toasts expand when they have more to show than fits on the line. */
function Line({
  note,
  live,
  isUnviewed,
  open,
  onRemove,
}: {
  note: Note
  live: boolean
  isUnviewed?: boolean
  open: () => void
  onRemove?: () => void
}) {
  const words = useRef<HTMLSpanElement>(null)
  const [cut, setCut] = useState(false)
  useLayoutEffect(() => {
    const line = words.current
    if (!line) return
    const measure = () => setCut(line.scrollWidth > line.clientWidth + 1)
    measure()
    const sized = new ResizeObserver(measure)
    sized.observe(line)
    return () => sized.disconnect()
  }, [note.message])
  const opens = !live || cut || hasMore(note)
  return (
    <div
      className="note"
      data-note={note.id}
      data-opens={opens || undefined}
      data-unviewed={!live && isUnviewed ? "" : undefined}
      data-viewed={!live && !isUnviewed ? "" : undefined}
      onPointerEnter={live ? () => held.add(note.id) : undefined}
      onPointerLeave={live ? () => held.delete(note.id) : undefined}
      onClick={(event) => {
        if (!opens || (event.target instanceof Element && event.target.closest("button"))) return
        // Words selected to copy, not a click.
        const selected = window.getSelection()
        if (selected && !selected.isCollapsed && event.currentTarget.contains(selected.anchorNode)) return
        open()
      }}
    >
      {!live && (
        <span
          className={isUnviewed ? "note-dot" : "note-dot note-dot-read"}
          role={isUnviewed ? "img" : undefined}
          aria-label={isUnviewed ? "Unread" : undefined}
          aria-hidden={!isUnviewed || undefined}
        />
      )}
      {note.picture && <NotePicture picture={note.picture} />}
      <span ref={words} className="line">
        {note.message}
      </span>
      {opens && (
        <button type="button" className="iconb note-more" aria-label="Show all" title="Show all" onClick={open}>
          <Glyph d={MORE} />
        </button>
      )}
      {live && note.action && (
        <button
          type="button"
          className="tb note-act"
          onClick={() => {
            dismiss(note.id, { viewed: true })
            note.action?.run()
          }}
        >
          {note.action.label}
        </button>
      )}
      {live ? (
        <button type="button" className="iconb" aria-label="Dismiss" title="Dismiss" onClick={() => dismiss(note.id, { viewed: true })}>
          <Icon name="close" />
        </button>
      ) : (
        <button
          type="button"
          className="iconb note-remove"
          aria-label="Remove notification"
          title="Remove notification"
          onClick={(event) => {
            event.stopPropagation()
            onRemove?.()
          }}
        >
          <Icon name="close" />
        </button>
      )}
    </div>
  )
}

/** A note in full: its whole message, remedy and picture, and an error's details and whole text to copy. While it's open no note goes. */
function Opened({ note, live, back }: { note: Note; live: boolean; back: () => void }) {
  const shell = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => shell.current?.focus({ preventScroll: true }), [])
  const more = details(note)
  return (
    <div
      ref={shell}
      className="note-open"
      role="dialog"
      aria-label="Notification"
      tabIndex={-1}
      onKeyDown={(event) => event.stopPropagation()}
    >
      <div className="note-open-head">
        <p className="note-open-message">{note.message}</p>
        <CopyError text={note.copy ?? note.message} title={note.copy ? "Copy the whole error" : "Copy notification"} />
        <button type="button" className="iconb" aria-label="Close" title="Close" onClick={back}>
          <Icon name="close" />
        </button>
      </div>
      {note.picture && (
        <div className="note-open-picture">
          <NotePicture picture={note.picture} />
        </div>
      )}
      {note.remedy && <p className="note-open-remedy">{note.remedy}</p>}
      {more && <pre className="note-open-details">{more}</pre>}
      {live && note.action && (
        <div className="note-open-acts">
          <button
            type="button"
            className="tb"
            onClick={() => {
              close()
              dismiss(note.id, { viewed: true })
              note.action?.run()
            }}
          >
            {note.action.label}
          </button>
        </div>
      )}
    </div>
  )
}

/** Every note this page has said, newest first, each on its line as it was said; one opens in full as a note does. */
function History({ said, unviewedIds, count }: { said: Note[]; unviewedIds: ReadonlySet<number>; count: number }) {
  const shell = useRef<HTMLDivElement>(null)
  const nextFocus = useRef<string | null>(null)
  const ordered = [...said].reverse()
  useLayoutEffect(() => shell.current?.focus({ preventScroll: true }), [])
  useLayoutEffect(() => {
    const selector = nextFocus.current
    if (!selector) return
    nextFocus.current = null
    const target = selector === ".notes-log" ? shell.current : shell.current?.querySelector<HTMLElement>(selector)
    ;(target ?? shell.current)?.focus({ preventScroll: true })
  })
  return (
    <div
      ref={shell}
      className="note-open notes-log"
      role="dialog"
      aria-label="Notifications"
      tabIndex={-1}
      onKeyDown={(event) => event.stopPropagation()}
    >
      {ordered.length ? (
        <>
          <div className="notes-log-head">
            <span className="notes-log-title">Notifications</span>
            <div className="notes-log-actions">
              {count > 0 && (
                <button
                  type="button"
                  className="notes-log-action"
                  onClick={() => {
                    nextFocus.current = ".notes-log-clear"
                    markAllViewed()
                  }}
                >
                  Mark all read
                </button>
              )}
              <button
                type="button"
                className="notes-log-action notes-log-clear"
                onClick={() => {
                  nextFocus.current = ".notes-log"
                  clearHistory()
                }}
              >
                Clear all
              </button>
            </div>
          </div>
          <ul>
            <AnimatePresence initial={false}>
              {ordered.map((note, index) => (
                <motion.li
                  key={note.id}
                  layout
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: "auto" }}
                  exit={{ opacity: 0, x: -16, height: 0 }}
                  transition={ITEM_TRANSITION}
                  style={{ overflow: "hidden" }}
                >
                  <Line
                    note={note}
                    live={false}
                    isUnviewed={unviewedIds.has(note.id)}
                    open={() => openNote(note.id, true)}
                    onRemove={() => {
                      const neighbor = ordered[index + 1] ?? ordered[index - 1]
                      nextFocus.current = neighbor ? `[data-note="${neighbor.id}"] .note-remove` : ".notes-log"
                      removePast(note.id)
                    }}
                  />
                </motion.li>
              ))}
            </AnimatePresence>
          </ul>
        </>
      ) : (
        <p className="notes-none">No notifications yet.</p>
      )}
    </div>
  )
}

/** The notes against the window's bottom left (Paul, 11-16), over the Notifications button. A note or the history opens in the notes' place;
 *  Esc or its ✕ closes it (a note opened from the history goes back to it), as does a click whose press began outside it (Paul, 11-12). */
export function Notes() {
  const lines = useSignal(notes)
  const said = useSignal(past)
  const open = useSignal(opened)
  const unviewedIds = useSignal(unviewed)
  const count = useSignal(unread)
  const root = useRef<HTMLDivElement>(null)
  // Where the keys go once what's open closes: back where they came from.
  const refocus = useRef<string | null>(null)
  useLayoutEffect(() => {
    if (!refocus.current) return
    const to = root.current?.querySelector<HTMLElement>(refocus.current) ?? root.current?.querySelector<HTMLElement>(".notes-bell")
    refocus.current = null
    to?.focus({ preventScroll: true })
  })
  const listing = Boolean(open && "history" in open)
  const shown = open && "note" in open ? (said.find((note) => note.id === open.note) ?? lines.find((note) => note.id === open.note)) : undefined
  const bellLabel = count > 0 ? `Notifications (${count} unread)` : "Notifications"
  const back = () => {
    const now = opened.get()
    if (!now) return
    if ("history" in now) {
      refocus.current = ".notes-bell"
      return close()
    }
    refocus.current = `[data-note="${now.note}"] .note-more`
    if (now.back) openHistory()
    else close()
  }
  useEffect(() => {
    if (!open) return
    const inside = (element: Element) => Boolean(root.current?.contains(element))
    const click = (event: MouseEvent) => {
      if (event.button === 0 && event.target instanceof Element && !inside(event.target) && pressBeganOutside(inside)) close()
    }
    const key = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return
      event.preventDefault()
      event.stopPropagation()
      back()
    }
    document.addEventListener("click", click, true)
    window.addEventListener("keydown", key, true)
    return () => {
      document.removeEventListener("click", click, true)
      window.removeEventListener("keydown", key, true)
    }
  }, [open])
  useEffect(() => {
    if (open && "note" in open && !shown) close()
  }, [open, shown])
  return (
    <div className="notes" ref={root}>
      <AnimatePresence initial={false}>
        {(listing || shown) && (
          <motion.div
            key="notes-popover"
            initial={{ opacity: 0, y: 8, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 6, scale: 0.97 }}
            transition={POPOVER_TRANSITION}
            style={{ transformOrigin: "bottom left" }}
          >
            {listing ? (
              <History said={said} unviewedIds={unviewedIds} count={count} />
            ) : shown ? (
              <Opened note={shown} live={lines.some((note) => note.id === shown.id)} back={back} />
            ) : null}
          </motion.div>
        )}
      </AnimatePresence>
      {!listing && !shown && (
        <div className="note-stack" role="status">
          <AnimatePresence initial={false}>
            {lines.map((note) => (
              <motion.div
                key={note.id}
                layout
                initial={{ opacity: 0, y: 10, scale: 0.97 }}
                animate={{ opacity: 1, y: 0, scale: 1, overflow: "visible" }}
                exit={{ opacity: 0, x: -16, height: 0, overflow: "hidden" }}
                transition={ITEM_TRANSITION}
              >
                <Line note={note} live open={() => openNote(note.id, false)} />
              </motion.div>
            ))}
          </AnimatePresence>
        </div>
      )}
      <button
        type="button"
        className="notes-bell"
        aria-label={bellLabel}
        title={bellLabel}
        aria-haspopup="dialog"
        aria-expanded={listing}
        onClick={() => (listing ? back() : openHistory())}
      >
        <Glyph d={BELL} />
        <AnimatePresence>
          {count > 0 && (
            <motion.span
              key="count"
              className="notes-count"
              initial={{ scale: 0.5, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.5, opacity: 0 }}
              transition={POPOVER_TRANSITION}
            >
              {count > 99 ? "99+" : count}
            </motion.span>
          )}
        </AnimatePresence>
      </button>
    </div>
  )
}
