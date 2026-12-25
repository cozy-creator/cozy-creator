import { signal } from "../ui/signal"
import type { AssetPatch } from "./calcifer"
import { ApiError } from "./client"
import { isProjectRetired, projectRetired } from "./transport"

/** One thing a person did. The page already shows it; this is its way to Calcifer. */
export interface Action<T = unknown> {
  /** What it changes, by names of the page's own: it goes after what's queued before it that changes or needs any of that. */
  changes?: readonly string[]
  /** What it uses as it was when this was done: it goes after what changes any of that, and is refused with what won't come (`giveUp`). */
  needs?: readonly string[]
  /** What it only goes after: what changes that later may go before it. */
  after?: readonly string[]
  /** What it can't be sent without: a file's bytes. Until that's there, only what changes, needs or comes after the same waits behind it. Asked
   *  again with a refusal, which may only mean that it's gone since; nothing to wait for, and it's refused. */
  until?(refusal?: unknown): Promise<unknown> | undefined
  /** The edit of the project's history it's part of. */
  edit?: string
  /** Local project privacy scope; never serialized or sent as authority. */
  project?: string | null
  /** One try. `once` ends it. `action` is made with the action and goes with every try (`Write.action`), so every try is the same ask. */
  send(once: AbortSignal, action: string): Promise<T>
  /** Calcifer has it. */
  done?(answer: T): void
  /** Calcifer said no: what the page showed goes, and a line says why. */
  refused?(error: unknown): void
  /** A try whose answer never came may have landed, and this try's refusal may only say so: what to take for its answer, or nothing. */
  landed?(error: ApiError): T | undefined
  /** The page's own view under this key (what's selected, where the canvas is), no change of the person's: it isn't counted as waiting or
   *  kept for closing, and a later one with the key takes its place at the back. */
  view?: string
}

/** What's on its way to Calcifer, as the top bar says it. */
export interface Owed {
  /** Changes not known to be saved. */
  count: number
  /** The one going has waited past a moment, or couldn't reach Calcifer: said until all are saved. */
  slow: boolean
  /** What Calcifer said kept it from saving, where that's more than not answering. */
  held?: string
}

/** What the queue took a try's failure for: Calcifer is the same, the way there isn't. */
const LOST = new Set([0, 408, 429, 502, 503, 504])
const FIRST_PAUSE_MS = 250
const LONGEST_PAUSE_MS = 5000
/** Waiting this long on one is worth a word. */
const SLOW_MS = 2000
const HELD = "file_held"

/** A try that didn't reach Calcifer, or whose answer never came back: the same ask goes again. */
export function lost(error: unknown): boolean {
  return (error instanceof ApiError && LOST.has(error.status)) || (error instanceof DOMException && error.name === "AbortError" && !isProjectRetired(error))
}

/** What a canvas uses of the queue. */
export type OutboxPort = Pick<Outbox, "add" | "back" | "wait" | "owed" | "edits"> & { giveUp(error: unknown, things?: readonly string[]): void }

/**
 * Ordered, one at a time, for every project this tab has open: frontend first, then this, then the answer. What can't reach Calcifer waits here,
 * however long, and goes when it can; only an upload is overtaken, by what has nothing to do with it. It lives as long as the tab: leaving with
 * something in it asks the browser's own question.
 */

export class Outbox {
  readonly owed = signal<Owed>({ count: 0, slow: false })
  /** Nothing queued, being sent or on its way, the page's own view included: a reload now loses none of it. */
  readonly quiet = signal(true)
  private queue: Action<any>[] = []
  /** Those of the queue that can't be sent yet (`until`). */
  private waiting = new Set<Action<any>>()
  private going = false
  private trying?: AbortController
  private wakes = new Set<() => void>()
  private slowly?: ReturnType<typeof setTimeout>
  private blocked = new Set<string>()
  private cancelled = new WeakSet<Action<any>>()
  private active = new Map<Action<any>, AbortController>()

  /** The existing shared queue, with project ownership attached by its canvas. */
  scoped(project: () => string | null, initial: string | null = null): OutboxPort {
    let owner = initial
    const owned = () => (owner = project() ?? owner)
    return {
      owed: this.owed,
      add: (action) => {
        if (owned() && !project()) return void action.refused?.(projectRetired())
        // The first file on an empty canvas is queued before its project is made.
        this.add({ ...action, get project() { return owned() } })
      },
      edits: () => this.edits(),
      giveUp: (error, things) => this.giveUp(owned(), error, things),
      back: () => this.back(),
      wait: (tries, signal) => this.wait(tries, signal),
    }
  }

  allowProject(project: string) { this.blocked.delete(project) }

  /** Cancel only this project's queued bodies and suppress late private callbacks. */
  discardProject(project: string) {
    this.blocked.add(project)
    const error = new ApiError(423, { kind: "conflict", code: "project_locked", message: "The project was locked before this change was saved" })
    const discarded = new Set([...this.queue, ...this.active.keys()].filter((action) => action.project === project))
    this.queue = this.queue.filter((action) => !discarded.has(action))
    for (const action of discarded) {
      this.cancelled.add(action)
      this.waiting.delete(action)
      this.active.get(action)?.abort(projectRetired())
      this.active.delete(action)
      action.refused?.(error)
    }
    for (const wake of [...this.wakes]) wake()
    this.tell({ slow: false, held: undefined })
  }

  constructor() {
    addEventListener("beforeunload", (event) => {
      if (this.unsent()) event.preventDefault()
    })
  }

  /** Changes not saved yet, the page's own view aside. */
  unsent() {
    return this.queue.filter((action) => !action.view).length
  }
  /** The edits of the project's history that something here is still part of. */
  edits(): Set<string> {
    return new Set(this.queue.flatMap(({ edit }) => edit ?? []))
  }
  /** Once nothing is owed: every edit answered, saved or refused. */
  async saved(): Promise<void> {
    while (this.owed.get().count) {
      await new Promise<void>((done) => { const stop = this.owed.subscribe(() => { stop(); done() }) })
    }
  }

  add<T>(action: Action<T>) {
    if (action.project && this.blocked.has(action.project)) {
      action.refused?.(new ApiError(423, { kind: "conflict", code: "project_locked", message: "Unlock the project to save this change" }))
      return
    }
    if (action.view) this.queue = this.queue.filter((held) => held.view !== action.view || this.active.has(held))
    this.queue.push(action)
    this.hold(action, action.until?.())
    this.tell()
    void this.drain()
  }

  /** `action` isn't sent until `ready`. */
  private hold(action: Action<any>, ready: Promise<unknown> | undefined) {
    if (!ready) return
    this.waiting.add(action)
    ready.then(
      () => {
        if (this.waiting.delete(action)) void this.drain()
      },
      (error) => {
        if (!this.waiting.delete(action)) return
        this.settle(action)
        action.refused?.(error)
        void this.drain()
      },
    )
  }

  /** Those that can't go yet: they wait for something, or for one before them that does. */
  private held(): Set<Action<any>> {
    const held = new Set<Action<any>>()
    const changed = new Set<string>()
    const used = new Set<string>()
    for (const action of this.queue) {
      const named = (things: readonly string[] = []) => things.map((thing) => `${action.project} ${thing}`)
      const changes = named(action.changes)
      const needs = named(action.needs)
      if (!this.waiting.has(action) && !changes.some((thing) => changed.has(thing) || used.has(thing)) && ![...needs, ...named(action.after)].some((thing) => changed.has(thing))) continue
      held.add(action)
      for (const thing of changes) changed.add(thing)
      for (const thing of needs) used.add(thing)
    }
    return held
  }

  private next(): Action<any> | undefined {
    const held = this.held()
    return this.queue.find((action) => !held.has(action))
  }

  /** Refuses what of `project` needs any of `things`, which won't come. None said: whatever of it waits for what it needs. */
  private giveUp(project: string | null, error: unknown, things?: readonly string[]) {
    const held = this.held()
    for (const action of [...this.queue]) {
      if (action.project !== project || this.active.has(action)) continue
      if (!(things ? action.needs?.some((thing) => things.includes(thing)) : action.needs && held.has(action))) continue
      this.settle(action)
      action.refused?.(error)
    }
    void this.drain()
  }

  /** `action` is answered. */
  private settle(action: Action<any>) {
    this.active.delete(action)
    this.queue = this.queue.filter((held) => held !== action)
    this.tell(this.queue.length ? {} : { slow: false, held: undefined })
  }

  private watchSlow() {
    clearTimeout(this.slowly)
    this.slowly = this.queue.length ? setTimeout(() => this.tell({ slow: true }), SLOW_MS) : undefined
  }

  /** Calcifer answers again: what's waiting goes now, and a try that may never be answered goes again. */
  back() {
    this.trying?.abort()
    for (const wake of [...this.wakes]) wake()
  }

  /** Waits out a try that couldn't reach Calcifer: longer each time, and no longer than until it answers again or `signal` ends it. */
  wait(tries: number, signal?: AbortSignal): Promise<void> {
    return new Promise((done) => {
      const end = () => {
        clearTimeout(timer)
        this.wakes.delete(end)
        signal?.removeEventListener("abort", end)
        done()
      }
      const timer = setTimeout(end, Math.min(LONGEST_PAUSE_MS, FIRST_PAUSE_MS * 2 ** (tries - 1)))
      this.wakes.add(end)
      signal?.addEventListener("abort", end, { once: true })
    })
  }

  private tell(change: Partial<Owed> = {}) {
    const now = { ...this.owed.get(), ...change, count: this.unsent() }
    const was = this.owed.get()
    if (now.count !== was.count || now.slow !== was.slow || now.held !== was.held) this.owed.set(now)
    const quiet = !this.queue.length
    if (quiet !== this.quiet.get()) this.quiet.set(quiet)
  }

  private async drain() {
    if (this.going) return
    this.going = true
    for (let action = this.next(); action; action = this.next()) {
      this.watchSlow()
      await this.attempt(action)
    }
    this.going = false
    this.watchSlow()
  }

  private async attempt<T>(action: Action<T>) {
    const id = crypto.randomUUID()
    for (let tries = 1; ; tries++) {
      if (this.cancelled.has(action)) return
      const trying = new AbortController()
      this.active.set(action, trying)
      this.trying = trying
      let answer: T
      try {
        answer = await action.send(trying.signal, id)
      } catch (error) {
        if (this.cancelled.has(action)) return
        if (lost(error)) {
          this.tell({ slow: true, held: error instanceof ApiError && error.body.code === HELD ? error.message : undefined })
          if (!trying.signal.aborted) await this.wait(tries)
          continue
        }
        const was = tries > 1 && error instanceof ApiError ? action.landed?.(error) : undefined
        const again = was === undefined ? action.until?.(error) : undefined
        if (again) {
          this.active.delete(action)
          return this.hold(action, again)
        }
        this.settle(action)
        if (was === undefined) action.refused?.(error)
        else action.done?.(was)
        return
      }
      if (this.cancelled.has(action)) return
      this.settle(action)
      action.done?.(answer)
      return
    }
  }
}

/** A box's last word: its words typed or on their way, as one write, under the key it goes with. */
export interface LastWord {
  /** The box's node id. */
  box: string
  /** The box, as Calcifer calls it. */
  name: string
  body: AssetPatch
  /** Its `Idempotency-Key`'s action: the same ask again is the same key, which Calcifer does once. */
  action: string
  at: number
}

/** Less than Calcifer keeps a write's answer under its key (a day): sent again after that, it could be done twice. */
const LAST_WORD_KEPT_MS = 20 * 60 * 60 * 1000
const lastWordsKey = (project: string) => `cozy.typed:${project}`

function readLastWords(project: string): Record<string, LastWord> {
  try {
    const held: unknown = JSON.parse(sessionStorage.getItem(lastWordsKey(project)) ?? "{}")
    if (!held || typeof held !== "object") return {}
    return Object.fromEntries(Object.entries(held as Record<string, LastWord>).filter(([, word]) =>
      typeof word?.box === "string" && typeof word.name === "string" && typeof word.action === "string" && typeof word.body === "object" && Date.now() - word.at < LAST_WORD_KEPT_MS))
  } catch {
    return {}
  }
}

function writeLastWords(project: string, words: Record<string, LastWord>) {
  try {
    if (Object.keys(words).length) sessionStorage.setItem(lastWordsKey(project), JSON.stringify(words))
    else sessionStorage.removeItem(lastWordsKey(project))
  } catch {
    // Storage refused: the keepalive write as the page goes is the only one.
  }
}

/**
 * What's typed in a plain project, written ahead (cl-973): each box's last word is kept in this tab as it's typed, by its key, replacing the one
 * before it (`was`), so a reload at any instant sends it again, and Calcifer does it once whether or not it got out. Only for a project checked
 * as unencrypted: an encrypted project's words never go into the browser's storage. Kept as the session is, through a reload, gone with the tab.
 */
export function keepLastWord(project: string, word: LastWord | null, was?: string) {
  const words = readLastWords(project)
  if (was) delete words[was]
  if (word) words[word.action] = word
  writeLastWords(project, words)
}

/** What this tab last kept of a project's typing, to send again. */
export const lastWordsOf = (project: string): LastWord[] => Object.values(readLastWords(project))

/** A project now encrypted: nothing of its words stays in the browser. */
export function forgetLastWords(project: string) {
  try { sessionStorage.removeItem(lastWordsKey(project)) } catch { /* nothing kept */ }
}
