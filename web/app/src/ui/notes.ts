import { signal, tabShown } from "./signal"

// Notices say what happened by itself, later, and could be missed: a run is done, a run failed, a rental is ready (docs/DESIGN.md, "Notices").
// What a person does shows itself, and what's refused of it is said where they did it (`here.ts`). `happened` is the one way to make a notice.

/** Where it happened: what a click on its notice opens. */
export interface Place {
  /** Its project; none: a machine's or Cozy's own. */
  project?: string
  /** What it's called now. */
  name: () => string
  /** Whether it's open: a box in Focus, a machine's drawer. */
  isOpen: () => boolean
  open: () => void
}

type Made = "image" | "video" | "audio" | "text"
/** What can happen by itself. A sentence of its own (`why`) stands for one alone; of several, the notice says how many. */
export type Happened = { at: Place } & (
  | { what: "done"; kind: string; sha256?: string }
  | { what: "failed"; why: string }
  | { what: "unsent" | "deleted" | "installed"; why: string }
  | { what: "ready" | "ended"; why?: string }
  | { what: "downloaded" | "removed"; model: string }
)

export interface Note {
  id: number
  message: string
  what: Happened["what"]
  all: Happened[]
  project?: string
}

/** What each says stands nowhere else, so none of these is counted together with another. */
const ALONE: readonly Happened["what"][] = ["unsent", "deleted", "installed"]
/** How long one is up. It stays in the bell's list. */
const UP_MS = 8_000
export const KEPT = 100
const MANY: Record<Made, string> = { image: "pictures", video: "videos", audio: "sounds", text: "texts" }

/** Those that are up. */
export const notes = signal<readonly Note[]>([])
/** Every one of this page, newest last. Kept for the page's life, nowhere else. */
export const past = signal<readonly Note[]>([])
/** Those not looked at yet, by id. */
export const unviewed = signal<ReadonlySet<number>>(new Set())
/** The open project: another's notices wait until it's open again. */
export const noteProject = signal<string | undefined>(undefined)
export const listing = signal(false)
/** The pointer is on one: none goes from under it. */
let held = false
let last = 0
const timers = new Map<number, ReturnType<typeof setTimeout>>()

function words(all: Happened[]): string {
  const [first] = all
  const name = first.at.name()
  const n = all.length
  switch (first.what) {
    case "done": {
      if (n === 1) return `${name} is done`
      const kinds = new Set(all.map((one) => (one as typeof first).kind))
      return `${n} ${(kinds.size === 1 && MANY[first.kind as Made]) || "renders"} are done`
    }
    case "failed":
      return n === 1 ? first.why : `${n} renders failed`
    case "unsent":
    case "deleted":
    case "installed":
      return first.why
    case "ready":
      return n === 1 ? `${name} is ready` : `${n} machines are ready`
    case "ended":
      return n === 1 ? (first.why ?? `${name} has ended`) : `${n} machines have ended`
    case "downloaded":
      return n === 1 ? `${first.model} is downloaded on ${name}` : `${n} models are downloaded`
    case "removed":
      return n === 1 ? `${first.model} was removed from ${name} to make room` : `${n} models were removed to make room`
  }
}

/** Says that it happened, unless the person is watching it: it's open, and the page is in front. One of a kind that's still up says both. */
export function happened(one: Happened): void {
  if (tabShown.get() && one.at.isOpen()) return
  const up = ALONE.includes(one.what) ? undefined : notes.get().find((note) => note.what === one.what && note.project === one.at.project)
  const all = up ? [...up.all, one] : [one]
  const note: Note = { id: up?.id ?? ++last, what: one.what, all, project: one.at.project, message: words(all) }
  const other = (held: Note) => held.id !== note.id
  notes.set([...notes.get().filter(other), note])
  past.set([...past.get().filter(other), note].slice(-KEPT))
  const kept = new Set(past.get().map(({ id }) => id))
  unviewed.set(new Set([...unviewed.get(), note.id].filter((id) => kept.has(id))))
  goes(note.id)
}

/** It goes after its time, once the page is in front and nothing holds it. */
function goes(id: number) {
  clearTimeout(timers.get(id))
  timers.set(id, setTimeout(() => (held || listing.get() || !tabShown.get() ? goes(id) : down(id)), UP_MS))
}

function down(id: number) {
  clearTimeout(timers.get(id))
  timers.delete(id)
  notes.set(notes.get().filter((note) => note.id !== id))
}

export const hold = (on: boolean) => void (held = on)

export function markViewed(...ids: number[]) {
  unviewed.set(new Set([...unviewed.get()].filter((id) => !ids.includes(id))))
}

export function dismiss(id: number) {
  down(id)
  markViewed(id)
}

/** Off the page and out of the list. */
export function remove(...ids: number[]) {
  for (const id of ids) dismiss(id)
  past.set(past.get().filter((note) => !ids.includes(note.id)))
}

/** What it's about, opened. */
export function open(note: Note) {
  held = false
  listing.set(false)
  dismiss(note.id)
  note.all[0].at.open()
}

/** Nothing of `project` stays: it was locked. */
export const purgeProjectNotes = (project: string) => remove(...past.get().filter((note) => note.project === project).map(({ id }) => id))
