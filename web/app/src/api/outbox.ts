import { signal } from "../ui/signal"
import type { AssetPatch } from "./calcifer"
import { ApiError } from "./client"
import { isProjectRetired, projectRetired } from "./transport"

/** Told the project's revision that the answer to a write named (`Cozy-Revision`): the write is in that one. */
export type Heard = (at: number) => void

declare const inTurn: unique symbol
/** The signal of a try behind every file before it. What starts a run takes no other (`WriteInTurn`), so none can be sent past the queue. */
export type InTurn = AbortSignal & { readonly [inTurn]: true }

/** One thing a person did. The page already shows it; this is its way to Calcifer. */
export type Action<T = unknown> = Doing<T> & (
  /** One try. `once` ends it. `action` is made with the action and goes with every try (`Write.action`), so every try is the same ask. */
  | { uses?: undefined; send: (once: AbortSignal, action: string, heard: Heard) => Promise<T> }
  /** It uses the project as it is now, a render or a question to a chat: all before it goes first, and all after it later. It's never sent without
   *  what one before it was to bring. By these names it can be taken back (`giveUp`). */
  | { uses: readonly string[]; send: (once: InTurn, action: string, heard: Heard) => Promise<T> }
)

export interface Doing<T> {
  /** What it changes, by names of the page's own: it goes after what's queued before it that changes any of that. */
  changes?: readonly string[]
  /** What it only goes after: what changes that later may go before it. */
  after?: readonly string[]
  /** What it can't be sent without: a file's bytes. Until they're there, only what changes or comes after the same waits behind it, and
   *  what `uses` the project. Asked again with a refusal, which may only mean that they're gone since; nothing to wait for, and it's refused. */
  until?(refusal?: unknown): Promise<unknown> | undefined
  /** The box or take it brings, as a person calls it by now: refused, all that `uses` the project after it is too. */
  brings?(): string
  /** It waits for nothing that waits: a cancel. */
  atOnce?: boolean
  /** A new name for what's still being made: it goes right after that, before all that says it. */
  naming?: boolean
  /** The edit of the project's history it's part of. */
  edit?: string
  /** Local project privacy scope; never serialized or sent as authority. */
  project?: string | null
  /** Calcifer has it, and the project from its revision `at` on, if the answer named one. */
  done?(answer: T, at?: number): void
  /** Calcifer said no: what the page showed goes, and a line says why. */
  refused?(error: unknown, at?: number): void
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
/** What keeps it from saving that a person can do something about. */
const HELD = new Set(["file_held", "disk_failed", "project_shut"])
/** Why a render or a question wasn't sent: a file before it isn't with Calcifer. */
export const FILE_NOT_SAVED = "file_not_saved"

/** A try that didn't reach Calcifer, or whose answer never came back: the same ask goes again. */
export function lost(error: unknown): boolean {
  return (error instanceof ApiError && LOST.has(error.status)) || (error instanceof DOMException && error.name === "AbortError" && !isProjectRetired(error))
}

const isFile = (action: Action<any>) => Boolean(action.brings && action.until)

/** What a canvas uses of the queue. */
export type OutboxPort = Pick<Outbox, "add" | "back" | "wait" | "owed" | "edits"> & { giveUp(error: unknown, name?: string): boolean }

/**
 * Ordered, one at a time, for every project this tab has open: frontend first, then this, then the answer. What can't reach Calcifer waits here,
 * however long, and goes when it can; only an upload is overtaken, by what doesn't use it. It lives as long as the tab: leaving with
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
  /** How many files each locked project never got. Nothing else is known of them any more. */
  private missing = new Map<string, number>()
  private cancelled = new WeakSet<Action<any>>()
  /** Taken back while being tried, and why: not tried again. */
  private calledOff = new WeakMap<Action<any>, unknown>()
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
      giveUp: (error, name) => this.giveUp(owned(), error, name),
      back: () => this.back(),
      wait: (tries, signal) => this.wait(tries, signal),
    }
  }

  allowProject(project: string) {
    this.blocked.delete(project)
    const files = this.missing.get(project)
    this.missing.delete(project)
    if (files) this.missed?.(project, files)
  }

  /** Cancel only this project's queued bodies and suppress late private callbacks. */
  discardProject(project: string) {
    this.blocked.add(project)
    const error = new ApiError(423, { kind: "conflict", code: "project_locked", message: "The project was locked before this change was saved" })
    const discarded = new Set([...this.queue, ...this.active.keys()].filter((action) => action.project === project))
    this.miss(project, [...discarded].filter(isFile).length)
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

  private miss(project: string, files: number) {
    if (files) this.missing.set(project, (this.missing.get(project) ?? 0) + files)
  }

  /** `missed` is told how many files a project never got, once it's unlocked again. */
  constructor(private readonly missed?: (project: string, files: number) => void) {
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
    this.queue.splice(this.placeOf(action), 0, action)
    this.hold(action, action.until?.())
    this.tell()
    void this.drain()
  }

  private placeOf({ naming, project, changes }: Action<any>): number {
    if (!naming) return this.queue.length
    const same = (held: Action<any> | undefined) => held?.project === project && held?.changes?.some((thing) => changes?.includes(thing))
    const made = this.queue.findIndex(same)
    if (made < 0) return this.queue.length
    let at = made + 1
    while (this.queue[at]?.naming && same(this.queue[at])) at++
    return at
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
        this.refuse(action, error)
        void this.drain()
      },
    )
  }

  /** Those that can't go yet: they wait for something, or for one before them that does. */
  private held(): Set<Action<any>> {
    const held = new Set<Action<any>>()
    const changed = new Set<string>()
    for (const action of this.queue) {
      if (action.view || action.atOnce) continue
      const named = (things: readonly string[] = []) => things.map((thing) => `${action.project} ${thing}`)
      const before = [...held].filter(({ project }) => project === action.project)
      const waits = this.waiting.has(action) || (action.uses ? before.length > 0 : before.some(({ uses }) => uses)) || named([...(action.changes ?? []), ...(action.after ?? [])]).some((thing) => changed.has(thing))
      if (!waits) continue
      held.add(action)
      for (const thing of named(action.changes)) changed.add(thing)
    }
    return held
  }

  private next(): Action<any> | undefined {
    const held = this.held()
    return this.queue.find((action) => !held.has(action))
  }

  /** Takes back what `uses` `project`: by `name`, or all that waits and wasn't tried. Whether there was any that Calcifer can't have heard of: one
   *  that was tried may have landed. */
  private giveUp(project: string | null, error: unknown, name?: string): boolean {
    const held = this.held()
    const mine = this.queue.filter((action) => action.project === project && action.uses && (name === undefined ? held.has(action) : action.uses.includes(name)))
    const given = mine.filter((action) => !this.active.has(action))
    if (name !== undefined) {
      for (const action of mine) if (this.active.has(action)) this.calledOff.set(action, error)
      for (const wake of [...this.wakes]) wake()
    }
    for (const action of given) this.settle(action)
    for (const action of given) action.refused?.(error)
    if (given.length) void this.drain()
    return given.length > 0
  }

  /** `action` is refused, and with what it was to bring, all that was to use the project after it. */
  private refuse(action: Action<any>, error: unknown, at?: number) {
    // Locked before the page heard of it: this file is lost with the rest.
    if (action.project && isFile(action) && error instanceof ApiError && error.body.code === "project_locked") this.miss(action.project, 1)
    const brought = action.brings?.()
    const uses = brought ? this.queue.slice(this.queue.indexOf(action)).filter((later) => later.uses && later.project === action.project) : []
    for (const one of [action, ...uses]) this.settle(one)
    action.refused?.(error, at)
    for (const one of uses) one.refused?.(new ApiError(409, { kind: "conflict", code: FILE_NOT_SAVED, message: `${brought} wasn't saved` }))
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
      if (this.calledOff.has(action)) return this.refuse(action, this.calledOff.get(action))
      const trying = new AbortController()
      this.active.set(action, trying)
      this.trying = trying
      let answer: T, at: number | undefined
      try {
        answer = await action.send(trying.signal as InTurn, id, (revision) => void (at = revision))
      } catch (error) {
        if (this.cancelled.has(action)) return
        if (lost(error)) {
          this.tell({ slow: true, held: error instanceof ApiError && HELD.has(error.body.code) ? error.message : undefined })
          if (!trying.signal.aborted && !this.calledOff.has(action)) await this.wait(tries)
          continue
        }
        const was = tries > 1 && error instanceof ApiError ? action.landed?.(error) : undefined
        const again = was === undefined ? action.until?.(error) : undefined
        if (again) {
          this.active.delete(action)
          return this.hold(action, again)
        }
        if (was === undefined) return this.refuse(action, error, at)
        this.settle(action)
        action.done?.(was, at)
        return
      }
      if (this.cancelled.has(action)) return
      this.settle(action)
      action.done?.(answer, at)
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
  /** The draft of it that they were typed in. None: the box itself. */
  draft?: string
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
