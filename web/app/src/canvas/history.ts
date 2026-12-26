import type { Client } from "../api/client"
import type { HistoryEntry } from "../api/calcifer"
import { signal } from "../ui/signal"

/** What Undo or Redo takes: an entry of the project's history, or an edit of this page's that may not be one yet. */
export interface Target {
  entry?: string
  edit?: string
}

/** One thing this page did: the edit its writes share, its words until Calcifer's, and what it showed before, which Undo shows at once. */
export interface Step<S> {
  edit: string
  words: string
  before: S
  /** What it showed after, once undone: Redo shows it again. */
  after?: S
  entry?: string
}

/** What Undo or Redo would take now, as its button says it. */
export interface Next {
  target: Target
  words: string
  by?: HistoryEntry["by"]
}

const LISTED = 50
const STEPS = 200

const keyOf = (target: Target) => (target.entry !== undefined ? `#${target.entry}` : `edit:${target.edit}`)

/**
 * The project's history as this page knows it (Calcifer's `history`): every edit, whoever made it, and this page's own edits before Calcifer
 * says they're entries. Undo and Redo show at once what they'll come to, and go to Calcifer in their turn like any write, so the next press
 * goes on from there.
 */
export class PageHistory<S> {
  /** Newest first, as last read. */
  readonly entries = signal<HistoryEntry[]>([])
  /** What Undo and Redo take moved. */
  readonly moved = signal(0)
  private steps: Step<S>[] = []
  /** Undone (true) or done again (false) as this page asked, until the history says so. */
  private asked = new Map<string, boolean>()
  /** What this page undid, the last first: Redo takes these, until something new is done. */
  private redos: Target[] = []
  /** What Calcifer's Undo and Redo would take, as last read. */
  private undo?: string
  private redo?: string
  private retired = false
  private reading = false
  private again = false
  private client: Client
  private project: () => string | null
  /** The edits still on their way to Calcifer. */
  private owed: () => Set<string>

  constructor(client: Client, project: () => string | null, owed: () => Set<string>) {
    this.client = client
    this.project = project
    this.owed = owed
  }

  retire() {
    this.retired = true
    this.steps = []; this.asked.clear(); this.redos = []; this.undo = this.redo = undefined; this.again = false
    this.entries.set([])
    this.tell()
  }

  private tell() {
    this.moved.set(this.moved.get() + 1)
  }

  /** Read again, once at a time: what comes meanwhile reads once more after. */
  read() {
    const id = this.project()
    if (!id || this.retired) return
    if (this.reading) {
      this.again = true
      return
    }
    this.reading = true
    const owed = this.owed()
    this.client.history(id, LISTED).then(
      (history) => {
        if (this.retired) return
        this.undo = history.undo ?? undefined
        this.redo = history.redo ?? undefined
        for (const entry of history.entries) {
          for (const edit of entry.edits ?? []) {
            const step = this.steps.find((held) => held.edit === edit)
            if (step) step.entry = entry.id
          }
          // What this page asked, the history says now.
          for (const key of [`#${entry.id}`, ...(entry.edits ?? []).map((edit) => `edit:${edit}`)]) {
            if (this.asked.get(key) === Boolean(entry.undone)) this.asked.delete(key)
          }
        }
        // Writes go in order: one of this page's that isn't listed while a later one is made nothing, unless it still waits for an upload.
        const listed = new Set(history.entries.flatMap((entry) => entry.edits ?? []))
        const last = this.steps.reduce((at, step, i) => (listed.has(step.edit) ? i : at), -1)
        this.steps = this.steps.filter((step, at) => at >= last || step.entry !== undefined || listed.has(step.edit) || owed.has(step.edit))
        this.entries.set(history.entries)
        this.tell()
      },
      () => {},
    ).finally(() => {
      this.reading = false
      if (this.again) {
        this.again = false
        this.read()
      }
    })
  }

  /** This page did something new: Redo no longer takes what came before it. */
  did(step: Step<S>) {
    if (this.retired) return
    this.steps.push(step)
    if (this.steps.length > STEPS) this.steps.shift()
    this.redos = []
    this.tell()
  }

  /** Its writes were refused: there's nothing to undo. */
  forget(edit: string) {
    this.steps = this.steps.filter((step) => step.edit !== edit)
    this.tell()
  }

  /** A write of it changed nothing, which Calcifer doesn't list: there's nothing to undo, unless another of its writes is an entry. */
  unmade(edit: string) {
    if (this.stepOf({ edit })?.entry === undefined) this.forget(edit)
  }

  /** The newest of this page's own, if its last write is still on its way. */
  latest(): Step<S> | undefined {
    return this.steps.at(-1)
  }

  /** The page's ids for what `target` names. */
  editsOf(target: Target): string[] {
    return target.edit ? [target.edit] : (this.entries.get().find((entry) => entry.id === target.entry)?.edits ?? [])
  }

  /** What `edit` changed as the history says it, whether that's undone now, and the boxes it left as they were changed since. None: it's no
   *  entry, or an old one. */
  entryOf(edit: string): { words: string; undone: boolean; except: string[] } | undefined {
    const entry = this.entries.get().find((held) => held.edits?.includes(edit))
    return entry && { words: entry.words, undone: this.undone(entry), except: entry.undone?.except ?? [] }
  }

  stepOf(target: Target): Step<S> | undefined {
    const edits = target.edit ? [target.edit] : (this.entries.get().find((entry) => entry.id === target.entry)?.edits ?? [])
    return this.steps.find((step) => edits.includes(step.edit))
  }

  private undone(entry: HistoryEntry): boolean {
    for (const key of [`#${entry.id}`, ...(entry.edits ?? []).map((edit) => `edit:${edit}`)]) {
      const asked = this.asked.get(key)
      if (asked !== undefined) return asked
    }
    return Boolean(entry.undone)
  }

  /** What Undo takes now: this page's newest, while it isn't an entry yet, else what Calcifer's Undo would. While a step is on its way, the
   *  entry this page just did again, or the next one that stands. Of this page's own, always what was done last, though an upload's entry comes
   *  after those of what was done since. */
  nextUndo(): Next | undefined {
    const entries = this.entries.get()
    const at = entries.findIndex((held) => held.id === this.undo)
    const top = entries.find((held, i) => !this.undone(held) && (held.undone || (at >= 0 && i >= at)))
    const own = [...this.steps].reverse().find((step) => !this.isUndone({ edit: step.edit }))
    const entry = own && entries.find((held) => held.edits?.includes(own.edit))
    if (own && !entry) return { target: { edit: own.edit }, words: own.words }
    const later = entry && top && this.stepOf({ entry: top.id }) && entries.indexOf(top) < entries.indexOf(entry)
    const next = later ? entry : top
    return next && { target: { entry: next.id }, words: next.words, by: next.by }
  }

  /** What Redo takes now: what this page undid last, else what Calcifer's Redo would. */
  nextRedo(): Next | undefined {
    for (const target of this.redos) {
      if (!this.isUndone(target)) continue
      return { target, words: this.wordsOf(target) }
    }
    const entry = this.entries.get().find((held) => held.id === this.redo)
    return entry && this.undone(entry) ? { target: { entry: entry.id }, words: entry.words, by: entry.by } : undefined
  }

  private isUndone(target: Target): boolean {
    const asked = this.asked.get(keyOf(target))
    if (asked !== undefined) return asked
    const entry = this.entries.get().find((held) => (target.entry !== undefined ? held.id === target.entry : held.edits?.includes(target.edit ?? "")))
    return entry ? this.undone(entry) : false
  }

  wordsOf(target: Target): string {
    const entry = this.entries.get().find((held) => (target.entry !== undefined ? held.id === target.entry : held.edits?.includes(target.edit ?? "")))
    return entry?.words ?? this.stepOf(target)?.words ?? "that"
  }

  /** Undone (or done again) as this page asked, shown so until the history says. */
  mark(target: Target, undone: boolean) {
    this.asked.set(keyOf(target), undone)
    const key = keyOf(target)
    this.redos = this.redos.filter((held) => keyOf(held) !== key)
    if (undone) this.redos.unshift(target)
    this.tell()
  }

  /** What this page asked was refused: the history is as it says. */
  unmark(target: Target) {
    this.asked.delete(keyOf(target))
    this.tell()
  }
}
