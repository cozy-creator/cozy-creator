import type { Client } from "../api/client"
import type { HistoryEntry } from "../api/calcifer"
import { signal } from "../ui/signal"

/** Scope name for canvas-level free-roam history (`cl-1842`). */
export const SCOPE_CANVAS = "canvas"

/** What Undo or Redo takes: an entry of the project's history, an edit of this page's, and an optional scope. */
export interface Target {
  entry?: string
  edit?: string
  scope?: string
}

/** One thing this page did: the edit its writes share, its scope, its words until Calcifer's, and what it showed before. */
export interface Step<S> {
  edit: string
  scope: string
  /** Optional local NodeId so provisional `node_name:...` scopes upgrade cleanly to canonical `node:<box_id>` on ack. */
  nodeId?: string
  /** Done to a box from the canvas (a star, something let go on it): Undo there takes it, as in the box's own history. */
  onCanvas?: boolean
  /** Whether optimistic undo/redo should touch existing asset fields (true for node-scoped steps, merge, reshape-with-width). */
  touchesAsset?: boolean
  /** Done on this scope's page to another box too, or to that alone: Calcifer files it there, and what it lists of this scope says nothing of it. */
  apart?: boolean
  /** When the newest entry listed of its scope was made, as it was done. */
  seen?: number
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
 * The project's scoped history as this page knows it (Calcifer's `history`, `cl-1842`): canvas-level edits stay in `"canvas"`,
 * while single-node internal edits live in `"node:<box_id>"`. Undo and Redo walk strictly within the active scope with
 * independent per-scope redo stacks, while explicit `{ edit }` targets (toast Undo / ChatWork inline Undo) remain reachable.
 */
export class PageHistory<S> {
  /** Newest first for the active scope, as last read. */
  readonly entries = signal<HistoryEntry[]>([])
  /** What Undo and Redo take moved. */
  readonly moved = signal(0)
  private activeScope: string = SCOPE_CANVAS
  private scopedEntries = new Map<string, HistoryEntry[]>()
  private heads = new Map<string, { undo?: string; redo?: string }>()
  private steps: Step<S>[] = []
  /** Undone (true) or done again (false) as this page asked, until the history says so. */
  private asked = new Map<string, boolean>()
  /** What this page undid per scope, the last first: Redo takes these until something new is done in that scope. */
  private redos = new Map<string, Target[]>()
  /** Entries observed across scopes (including SSE events), so explicit `{ edit }` lookups stay accurate. */
  private observed = new Map<string, HistoryEntry>()
  /** Chat/explicit edits we already tried hydrating via unscoped history read (prevents repeat fetches on reload). */
  private hydratedEdits = new Set<string>()
  private hydrating = false
  private retired = false
  private readingScope = new Map<string, { again: boolean }>()
  private client: Client
  private project: () => string | null
  /** The edits still on their way to Calcifer. */
  private owed: () => Set<string>

  /** Whether the box of a step is still there. */
  private holds: (nodeId: string) => boolean

  constructor(client: Client, project: () => string | null, owed: () => Set<string>, holds: (nodeId: string) => boolean = () => true) {
    this.holds = holds
    this.client = client
    this.project = project
    this.owed = owed
  }

  get scope(): string {
    return this.activeScope
  }

  /** Switch the active history scope (e.g. `"canvas"` <-> `"node:<box_id>"`) and refresh it from Calcifer. */
  setScope(scope: string) {
    if (this.retired || !scope || this.activeScope === scope) return
    this.activeScope = scope
    this.entries.set(this.scopedEntries.get(scope) ?? [])
    this.tell()
    this.read(scope)
  }

  /** Upgrade a provisional `node_name:<key>` scope to its canonical `node:<box_id>` once creation acks. */
  rekeyScope(fromScope: string, toScope: string, nodeId?: string) {
    if (this.retired || !fromScope || !toScope || fromScope === toScope) return
    let changed = false
    for (const step of this.steps) {
      if (step.scope === fromScope || (nodeId && step.nodeId === nodeId && step.scope !== SCOPE_CANVAS)) {
        step.scope = toScope
        changed = true
      }
    }
    const prevRedos = this.redos.get(fromScope)
    if (prevRedos?.length) {
      this.redos.delete(fromScope)
      const existing = this.redos.get(toScope) ?? []
      this.redos.set(toScope, [...prevRedos.map((target) => ({ ...target, scope: toScope })), ...existing])
      changed = true
    }
    if (this.activeScope === fromScope) {
      this.activeScope = toScope
      this.entries.set(this.scopedEntries.get(toScope) ?? [])
      this.tell()
      this.read(toScope)
    } else if (changed) {
      this.tell()
    }
  }

  retire() {
    this.retired = true
    this.activeScope = SCOPE_CANVAS
    this.scopedEntries.clear()
    this.heads.clear()
    this.steps = []
    this.asked.clear()
    this.redos.clear()
    this.observed.clear()
    this.hydratedEdits.clear()
    this.hydrating = false
    this.readingScope.clear()
    this.entries.set([])
    this.tell()
  }

  private tell() {
    this.moved.set(this.moved.get() + 1)
  }

  /** Handle an SSE `history` event: observe reported heads and refresh the active scope (plus chat scopes when relevant). */
  onEvent(undo?: HistoryEntry | null, redo?: HistoryEntry | null) {
    if (this.retired) return
    if (undo) this.observed.set(undo.id, undo)
    if (redo) this.observed.set(redo.id, redo)
    this.read(this.activeScope)
    for (const entry of [undo, redo]) {
      if (entry?.by.via === "chat" && entry.scope && entry.scope !== this.activeScope) {
        this.read(entry.scope)
      }
    }
  }

  /** Hydrate `observed` via one unscoped history read when a cross-scope `{ edit }` (e.g. ChatWork inline Undo after reload) is not yet known locally. */
  ensureObserved(edit: string) {
    const id = this.project()
    if (!id || this.retired || !edit) return
    if (this.findEntry({ edit }) || this.hydratedEdits.has(edit) || this.hydrating) return
    this.hydratedEdits.add(edit)
    this.hydrating = true
    this.client
      .history(id, LISTED)
      .then(
        (history) => {
          if (this.retired) return
          let changed = false
          for (const entry of history.entries) {
            const prev = this.observed.get(entry.id)
            if (!prev || Boolean(prev.undone) !== Boolean(entry.undone) || prev.words !== entry.words) {
              this.observed.set(entry.id, entry)
              changed = true
            }
          }
          if (changed) this.tell()
        },
        () => {},
      )
      .finally(() => {
        this.hydrating = false
      })
  }

  /** Read `scope` again, once at a time per scope: what comes meanwhile reads once more after. */
  read(scope: string = this.activeScope) {
    const id = this.project()
    if (!id || this.retired) return
    const inFlight = this.readingScope.get(scope)
    if (inFlight) {
      inFlight.again = true
      return
    }
    const state = { again: false }
    this.readingScope.set(scope, state)
    const owed = this.owed()
    this.client.history(id, LISTED, scope).then(
      (history) => {
        if (this.retired) return
        this.heads.set(scope, { undo: history.undo ?? undefined, redo: history.redo ?? undefined })
        // One no longer listed among those of its time was deleted for good ("Delete now"): there's nothing to undo or do again.
        const listedSince = history.entries.length < LISTED ? 0 : (history.entries.at(-1)?.at_ms ?? 0)
        for (const was of this.scopedEntries.get(scope) ?? [])
          if (was.at_ms > listedSince && !history.entries.some((entry) => entry.id === was.id)) this.drop(was, scope)
        this.scopedEntries.set(scope, history.entries)
        for (const entry of history.entries) {
          this.observed.set(entry.id, entry)
          for (const edit of entry.edits ?? []) {
            const step = this.steps.find((held) => held.edit === edit)
            if (step) {
              step.entry = entry.id
              if (entry.scope && !step.apart) step.scope = entry.scope
            }
          }
          // What this page asked, the history says now.
          for (const key of [`#${entry.id}`, ...(entry.edits ?? []).map((edit) => `edit:${edit}`)]) {
            if (this.asked.get(key) === Boolean(entry.undone)) this.asked.delete(key)
          }
        }
        // Writes go in order within a scope: prune only steps belonging to `scope`, never another scope's steps.
        const listed = new Set(history.entries.flatMap((entry) => entry.edits ?? []))
        const lastInScope = this.steps.reduce((at, step, i) => (step.scope === scope && listed.has(step.edit) ? i : at), -1)
        this.steps = this.steps.filter(
          (step, at) =>
            step.scope !== scope ||
            at >= lastInScope ||
            step.apart ||
            step.entry !== undefined ||
            listed.has(step.edit) ||
            owed.has(step.edit),
        )
        if (this.activeScope === scope) {
          this.entries.set(history.entries)
        }
        this.tell()
      },
      () => {},
    ).finally(() => {
      const cur = this.readingScope.get(scope)
      this.readingScope.delete(scope)
      if (!this.retired && cur?.again) {
        this.read(scope)
      }
    })
  }

  private drop(entry: HistoryEntry, scope: string) {
    const names = (target: Target) => target.entry === entry.id || Boolean(target.edit && entry.edits?.includes(target.edit))
    this.observed.delete(entry.id)
    // It's listed elsewhere by now, as it came to change another box.
    if (this.stepOf({ entry: entry.id, edit: entry.edits?.[0] })?.apart) return
    this.steps = this.steps.filter((step) => !names(step))
    const left = (this.redos.get(scope) ?? []).filter((target) => !names(target))
    if (left.length) this.redos.set(scope, left)
    else this.redos.delete(scope)
  }

  /** This page did something new in `step.scope`: clears Redo ONLY for `step.scope`. */
  did(step: Step<S>) {
    if (this.retired) return
    step.seen = this.entriesFor(step.scope)[0]?.at_ms
    this.steps.push(step)
    let count = 0
    for (let i = this.steps.length - 1; i >= 0; i--) {
      if (this.steps[i].scope === step.scope) {
        count++
        if (count > STEPS) this.steps.splice(i, 1)
      }
    }
    this.redos.delete(step.scope)
    if (step.onCanvas) this.redos.delete(SCOPE_CANVAS)
    const head = this.heads.get(step.scope)
    if (head?.redo) this.heads.set(step.scope, { ...head, redo: undefined })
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

  /** The newest of this page's own (in `scope` when given), if its last write is still on its way. */
  latest(scope?: string): Step<S> | undefined {
    if (!scope) return this.steps.at(-1)
    for (let i = this.steps.length - 1; i >= 0; i--) {
      if (this.steps[i].scope === scope) return this.steps[i]
    }
    return undefined
  }

  private entriesFor(scope: string): HistoryEntry[] {
    return scope === this.activeScope ? this.entries.get() : (this.scopedEntries.get(scope) ?? [])
  }

  private findEntry(target: Target): HistoryEntry | undefined {
    const matches = (held: HistoryEntry) =>
      target.entry !== undefined ? held.id === target.entry : Boolean(target.edit && held.edits?.includes(target.edit))
    if (target.scope) {
      const scopedHit = this.entriesFor(target.scope).find(matches)
      if (scopedHit) return scopedHit
    }
    const activeHit = this.entries.get().find(matches)
    if (activeHit) return activeHit
    for (const list of this.scopedEntries.values()) {
      const hit = list.find(matches)
      if (hit) return hit
    }
    for (const held of this.observed.values()) {
      if (matches(held)) return held
    }
    return undefined
  }

  scopeOf(target: Target): string {
    if (target.scope) return target.scope
    const entry = this.findEntry(target)
    if (entry?.scope) return entry.scope
    const step = this.stepOf(target)
    if (step?.scope) return step.scope
    return this.activeScope
  }

  /** The page's ids for what `target` names. */
  editsOf(target: Target): string[] {
    return target.edit ? [target.edit] : (this.findEntry(target)?.edits ?? [])
  }

  /** What `edit` changed as the history says it, whether that's undone now, and the boxes it left as they were changed since. None: it's no
   *  entry, or an old one. */
  entryOf(edit: string): { words: string; undone: boolean; except: string[] } | undefined {
    const entry = this.findEntry({ edit })
    return entry && { words: entry.words, undone: this.undone(entry), except: entry.undone?.except ?? [] }
  }

  stepOf(target: Target): Step<S> | undefined {
    const edits = target.edit ? [target.edit] : (this.findEntry(target)?.edits ?? [])
    return this.steps.find((step) => edits.includes(step.edit))
  }

  private undone(entry: HistoryEntry): boolean {
    for (const key of [`#${entry.id}`, ...(entry.edits ?? []).map((edit) => `edit:${edit}`)]) {
      const asked = this.asked.get(key)
      if (asked !== undefined) return asked
    }
    return Boolean(entry.undone)
  }

  /** Whether the canvas's Undo can take `step`, done there to a box: nothing was done in that box since, which would be in its way, and the box is there. */
  private reachable(step: Step<S>): boolean {
    if (!step.onCanvas || (step.nodeId && !this.holds(step.nodeId))) return false
    const next = this.nextUndo(step.scope)?.target
    return Boolean(next && this.editsOf(next).includes(step.edit))
  }

  /** What Undo takes now in `scope`: this page's newest in `scope`, while it isn't an entry yet or another window's is newer, else what Calcifer's
   *  Undo for `scope` would. */
  nextUndo(scope: string = this.activeScope): Next | undefined {
    const entries = this.entriesFor(scope)
    const undoHead = this.heads.get(scope)?.undo
    const at = entries.findIndex((held) => held.id === undoHead)
    const top = entries.find((held, i) => !this.undone(held) && (held.undone || (at >= 0 && i >= at)))
    const own = [...this.steps].reverse().find((step) => (step.scope === scope || (scope === SCOPE_CANVAS && this.reachable(step))) && !this.isUndone({ edit: step.edit }))
    if (own && own.scope !== scope) return { target: { edit: own.edit, scope: own.scope }, words: own.words }
    const entry = own && entries.find((held) => held.edits?.includes(own.edit))
    // A step that's filed elsewhere has no place among these entries: what somebody else did here since goes before it.
    const since = own?.apart && top && top.at_ms > (own.seen ?? 0) && !this.stepOf({ entry: top.id })
    if (own && !entry && !since) return { target: { edit: own.edit, scope }, words: own.words }
    const later = entry && top && this.stepOf({ entry: top.id }) && entries.indexOf(top) < entries.indexOf(entry)
    // What another window did to the box meanwhile, in another draft of it maybe, is that window's to take back.
    const theirs = entry && top?.by.via === "page" && top.by.client !== entry.by.client
    const next = later || theirs ? entry : top
    return next && { target: { entry: next.id, scope }, words: next.words, by: next.by }
  }

  /** What Redo takes now in `scope`: what this page undid last in `scope`, else what Calcifer's Redo for `scope` would. */
  nextRedo(scope: string = this.activeScope): Next | undefined {
    const stack = this.redos.get(scope) ?? []
    for (const target of stack) {
      if (!this.isUndone(target)) continue
      return { target: target.scope ? target : { ...target, scope }, words: this.wordsOf(target) }
    }
    const redoHead = this.heads.get(scope)?.redo
    const entry = redoHead ? this.entriesFor(scope).find((held) => held.id === redoHead) : undefined
    return entry && this.undone(entry) ? { target: { entry: entry.id, scope }, words: entry.words, by: entry.by } : undefined
  }

  private isUndone(target: Target): boolean {
    const asked = this.asked.get(keyOf(target))
    if (asked !== undefined) return asked
    const entry = this.findEntry(target)
    return entry ? this.undone(entry) : false
  }

  wordsOf(target: Target): string {
    const entry = this.findEntry(target)
    return entry?.words ?? this.stepOf(target)?.words ?? "that"
  }

  /** Whose Redo has `target` once it's undone: the canvas's, if it was done and undone there. */
  private stackOf(target: Target): string {
    return this.activeScope === SCOPE_CANVAS && this.stepOf(target)?.onCanvas ? SCOPE_CANVAS : this.scopeOf(target)
  }

  /** Undone (or done again) as this page asked, shown so until the history says. */
  mark(target: Target, undone: boolean) {
    const key = keyOf(target)
    this.asked.set(key, undone)
    const scope = this.stackOf(target)
    const stack = (this.redos.get(scope) ?? []).filter((held) => keyOf(held) !== key)
    if (undone) stack.unshift(target.scope ? target : { ...target, scope: this.scopeOf(target) })
    if (stack.length) this.redos.set(scope, stack)
    else this.redos.delete(scope)
    this.tell()
  }

  /** What this page asked was refused: the history is as it says. It stays its box's own to undo, and no longer stands in the canvas's way. */
  unmark(target: Target) {
    const key = keyOf(target)
    this.asked.delete(key)
    const scope = this.stackOf(target)
    const step = this.stepOf(target)
    if (step) step.onCanvas = false
    const stack = (this.redos.get(scope) ?? []).filter((held) => keyOf(held) !== key)
    if (stack.length) this.redos.set(scope, stack)
    else this.redos.delete(scope)
    this.tell()
  }
}
