import { signal } from "./signal"
import { formatErrorNotice } from "./errorCopy"

/** A line the page says: a file it couldn't take, a move that didn't land. What it offers is a button, never a command to run. */
export interface Note {
  id: number
  message: string
  remedy?: string
  /** Raw technical diagnostic text hidden behind a collapsible "Details" toggle on translated/technical errors. */
  technical?: string
  /** What it offers, for as long as it's up. */
  action?: { label: string; run: () => void }
  /** The other way on, beside `action`: once it's opened, or on its line where there's no more to open. */
  other?: { label: string; run: () => void }
  /** An error's whole text, to copy and paste: every error the page says has it. */
  copy?: string
  /** A small picture of what it's about: a take's thumbnail, by its project and file (cl-937). */
  picture?: { project: string; sha256: string }
  /** The project this note belongs to, so locking/retiring an encrypted project purges it from history too. */
  project?: string
}

/** Notes the pointer is on. While it's on any, none goes: one gone from under it moves the rest, and the one reached for stays put. */
export const held = new Set<number>()
/** Live toasts whose inline Details section is expanded: held open until collapsed or dismissed. */
export const expanded = new Set<number>()
/** Note IDs whose action button has already been triggered: prevents duplicate execution during exit transitions. */
const acted = new Set<number>()

export const notes = signal<Note[]>([])
/** Every note this page has said, newest last (Paul, 11-16: "go back and read ones you missed"). Kept for the page's life, nowhere else. */
export const past = signal<Note[]>([])
/** IDs of notifications in `past` that have not yet been viewed (Paul, 2026-12-09). */
export const unviewed = signal<ReadonlySet<number>>(new Set())
/** Count of unviewed notifications; always synchronized with `unviewed.get().size`. */
export const unread = signal(0)
/** What's open over the notes: the history, or one note in full (`back`: Esc goes back to the history). */
export const opened = signal<{ history: true } | { note: number; back: boolean } | null>(null)
let last = 0
let activeProject: string | undefined
const timers = new Map<number, ReturnType<typeof setTimeout>>()

/** Sets the currently open project so project-scoped notes created without an explicit `offer.project` are still tagged. */
export function setNoteProject(project: string | undefined) {
  activeProject = project
}

/** Every note goes by itself (Paul, 11-16): after this long, or `OFFERED_MS` with something to press. */
const SAID_MS = 6_000
const OFFERED_MS = 10_000
export const KEPT = 100

function setUnviewed(next: Set<number>) {
  unviewed.set(next)
  unread.set(next.size)
}

function clearTimer(id: number) {
  const timer = timers.get(id)
  if (timer !== undefined) {
    clearTimeout(timer)
    timers.delete(id)
  }
}

export const isUnviewed = (id: number) => unviewed.get().has(id)

export interface SayOffer {
  action?: NonNullable<Note["action"]>
  other?: Note["other"]
  picture?: Note["picture"]
  remedy?: string
  technical?: string
  copy?: string
  project?: string
}

export function say(message: string, error?: unknown, offer?: SayOffer): number {
  const formatted = error !== undefined && offer?.technical === undefined ? formatErrorNotice(message, error) : undefined
  const text = formatted ? formatted.headline : message
  const technical = offer?.technical ?? formatted?.technical
  const remedy = offer?.remedy ?? formatted?.remedy
  const copy = offer?.copy ?? formatted?.copy ?? technical
  const project = offer?.project ?? offer?.picture?.project ?? activeProject
  const id = ++last
  const note: Note = { id, message: text, remedy, technical, action: offer?.action, other: offer?.other, copy, picture: offer?.picture, project }
  const live = notes.get()
  const overflow = live.length - 7
  if (overflow > 0) {
    for (const evicted of live.slice(0, overflow)) {
      clearTimer(evicted.id)
      held.delete(evicted.id)
      expanded.delete(evicted.id)
    }
  }
  notes.set([...live.slice(-7), note])
  const nextPast = [...past.get().slice(1 - KEPT), note]
  past.set(nextPast)
  const kept = new Set(nextPast.map((item) => item.id))
  const nextUnviewed = new Set<number>()
  for (const existing of unviewed.get()) {
    if (kept.has(existing)) nextUnviewed.add(existing)
  }
  nextUnviewed.add(id)
  setUnviewed(nextUnviewed)
  expire(id, offer?.action || technical ? OFFERED_MS : SAID_MS)
  return id
}

/** Its time runs out after `ms`, unless the notes are held then: the pointer or the keys on one, its text selected, its Details expanded,
 *  or a note or the history open over them. Then it waits until they're let go. Auto-expiring hides the live toast without marking the notification viewed. */
function expire(id: number, ms: number) {
  clearTimer(id)
  const timer = setTimeout(() => {
    timers.delete(id)
    if (!notes.get().some((note) => note.id === id)) return
    const selected = typeof window !== "undefined" ? window.getSelection?.() : null
    const inIt = Boolean(selected && !selected.isCollapsed && selected.anchorNode?.parentElement?.closest(`[data-note="${id}"]`))
    const keys = Boolean(typeof document !== "undefined" && document.activeElement?.closest?.(".note-stack"))
    if (opened.get() || notes.get().some((note) => held.has(note.id) || expanded.has(note.id)) || inIt || keys) expire(id, 1_000)
    else dismiss(id)
  }, ms)
  timers.set(id, timer)
}

export function markViewed(id: number) {
  const current = unviewed.get()
  if (!current.has(id)) return
  const next = new Set(current)
  next.delete(id)
  setUnviewed(next)
}

export function markAllViewed() {
  if (unviewed.get().size === 0 && unread.get() === 0) return
  setUnviewed(new Set())
}

export function dismiss(id: number, options?: { viewed?: boolean }): boolean {
  clearTimer(id)
  held.delete(id)
  expanded.delete(id)
  const current = notes.get()
  const next = current.filter((note) => note.id !== id)
  const existed = next.length !== current.length
  if (existed) notes.set(next)
  if (options?.viewed) markViewed(id)
  return existed
}

/** Triggers a live toast's action at most once, guarding against rapid double-clicks during the exit animation. */
export function runAction(note: Note, options?: { closeOpened?: boolean; other?: boolean }): boolean {
  const offered = options?.other ? note.other : note.action
  if (!offered || acted.has(note.id)) return false
  if (!dismiss(note.id, { viewed: true })) return false
  acted.add(note.id)
  if (options?.closeOpened) close()
  offered.run()
  return true
}

/** Off the page and out of its history: a person took it out, or what it says didn't happen after all. */
export function removePast(id: number) {
  clearTimer(id)
  held.delete(id)
  expanded.delete(id)
  acted.delete(id)
  notes.set(notes.get().filter((note) => note.id !== id))
  past.set(past.get().filter((note) => note.id !== id))
  markViewed(id)
  const open = opened.get()
  if (open && "note" in open && open.note === id) close()
}

export function clearHistory() {
  for (const id of [...timers.keys()]) clearTimer(id)
  held.clear()
  expanded.clear()
  acted.clear()
  notes.set([])
  past.set([])
  markAllViewed()
  const open = opened.get()
  if (open && "note" in open) close()
}

/** Drops every live toast, history entry, unread count, and timer belonging to `project` (used when locking/retiring a project). */
export function purgeProjectNotes(project: string) {
  const purged = new Set<number>()
  const curNotes = notes.get()
  const nextNotes = curNotes.filter((note) => {
    if (note.project === project) {
      purged.add(note.id)
      return false
    }
    return true
  })
  const curPast = past.get()
  const nextPast = curPast.filter((note) => {
    if (note.project === project) {
      purged.add(note.id)
      return false
    }
    return true
  })
  if (purged.size === 0) return
  for (const id of purged) {
    clearTimer(id)
    held.delete(id)
    expanded.delete(id)
    acted.delete(id)
  }
  if (nextNotes.length !== curNotes.length) notes.set(nextNotes)
  if (nextPast.length !== curPast.length) past.set(nextPast)
  const curUnviewed = unviewed.get()
  let removedUnviewed = false
  const nextUnviewed = new Set<number>()
  for (const id of curUnviewed) {
    if (purged.has(id)) removedUnviewed = true
    else nextUnviewed.add(id)
  }
  if (removedUnviewed) setUnviewed(nextUnviewed)
  const open = opened.get()
  if (open && "note" in open && purged.has(open.note)) close()
}

/** What its one line leaves out, beyond words cut short: technical diagnostics when separated, else the error's text past its message and remedy. */
export const details = (note: Note) =>
  note.technical ??
  (note.copy
    ?.split("\n")
    .filter((line) => line !== note.message && line !== note.remedy)
    .join("\n") ?? "")

/** A note opens in full when its line can't show all of it: copyable error text, a remedy, technical details or a picture (or its words
 *  cut short, which the line measures). */
export const hasMore = (note: Note) => Boolean(note.copy || note.remedy || note.technical || note.picture || details(note))

export function openNote(id: number, back: boolean) {
  held.clear()
  markViewed(id)
  opened.set({ note: id, back })
}

export function openHistory() {
  held.clear()
  opened.set({ history: true })
}

export function close() {
  opened.set(null)
}
