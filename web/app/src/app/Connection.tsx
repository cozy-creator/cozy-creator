import { QueryClient } from "@tanstack/react-query"
import { createContext, useContext } from "react"
import { Client } from "../api/client"
import { EventStream } from "../api/events"
import { forgetPictures } from "../api/kept"
import { Outbox } from "../api/outbox"
import { nextProjectOrder } from "../api/projectOrder"
import { applyRunsToLists, hearing, isCursorAtOrPast, machinesQuery, newerRun, projectsQuery, withAssets } from "../api/queries"
import { heardThumb } from "../api/thumbs"
import { sameOrigin } from "../api/transport"
import type { Asset, Machine, MachineList, ProjectState, Run, StreamEvent, CalciferStatus, ProjectEventCursor } from "../api/calcifer"
import type { Project } from "../types"
import { revokeProjectMedia } from "../canvas/Media"
import { clearSteady } from "../canvas/RunFace"
import type { CanvasStore } from "../canvas/CanvasStore"
import { signal } from "../ui/signal"
import { forgetProjectView, protectProjectView } from "./view"
import { purgeProjectNotes, say } from "../ui/notes"

const READ_GAP_MS = 250
/** More than this changing at once is read whole. */
const MOST_ASSETS = 64
/** Maximum detached idle project stores kept parked across project switches (cl-1399 WL-8 / cl-1404 WC-10). */
const MAX_PARKED_CANVASES = 3

/** Coalesced inline `project.changed` delta queued for the next animation frame (cl-1399 WL-4). */
interface PendingInline {
  rows: Map<string, Asset>
  gone: Set<string>
  state?: ProjectState
  heads: Record<string, string[]>
  cursor: ProjectEventCursor | null
  began: number
  /** The whole read it goes onto (`wholeBegan`). One that landed since has all of this, or later. */
  onto?: number
}

/** What's to read of a project, and when it last was. */
interface Owed {
  timer?: ReturnType<typeof setTimeout>
  read: number
  flying: boolean
  urgent: boolean
  names: Set<string>
  gone: Set<string>
  head: boolean
  whole: boolean
  wholeCursor: ProjectEventCursor | null
}

/** Stream events into the query cache. The stream invalidates, so nothing goes stale by itself. */
export class Bridge {
  /** Calcifer came back as another version: the page reloads itself when it's safe to (`reloadWhenSafe`). */
  readonly newVersion = signal<string | null>(null)
  private queries: QueryClient
  private client: Client
  private stream: EventStream
  private canvases: Map<string, CanvasStore>
  private version: string | null = null
  private revs = new Map<string, string>()
  private owed = new Map<string, Owed>()
  private runs = new Map<string, Run>()
  private runListeners = new Set<(run: Run) => void>()
  private flushing = false
  private flushTimer?: ReturnType<typeof setTimeout>
  private completedRuns = new Set<string>()
  private privateBlocked = new Set<string>()
  private privacyEpoch = new Map<string, number>()
  /** The boxes the stream has said are gone from each project, until it says they're back: no read asks for one, which could only find it gone. */
  private gone = new Map<string, Set<string>>()
  /** The boxes this page has taken off itself (a delete, an Undo of a paste, a Redo of a delete), until the stream says they're gone, the
   *  page says they're back, or the stream says one changed after Calcifer answered its taking off: another writer's add, which always shows.
   *  Before that answer, a change it says may be of before the page took it off, and a read would find it gone. By name: whether it's answered. */
  private taken = new Map<string, Map<string, boolean>>()
  /** Absent newest-version tokens that already used their one-shot `READ_GAP_MS` bypass, by project id. */
  private fastRead = new Map<string, Set<string>>()
  /** Inline `project.changed` deltas batched per animation frame (cl-1399 WL-4). */
  private pendingInline = new Map<string, PendingInline>()
  private inlineFrame: { kind: "raf"; id: number } | { kind: "timer"; id: ReturnType<typeof setTimeout> } | null = null
  /** True only while waiting for the first `hello` of a fresh boot before any live stream or reconnect, so cold boot doesn't refetch what just resolved. */
  private awaitingInitialHello: boolean

  allowProject(id: string) { this.privateBlocked.delete(id); this.client.allowProject(id) }

  forgetProject(id: string) {
    this.client.retireProject(id)
    this.stream.setCursor(id, null)
    this.privateBlocked.add(id)
    this.privacyEpoch.set(id, (this.privacyEpoch.get(id) ?? 0) + 1)
    const held = this.owed.get(id)
    if (held?.timer) clearTimeout(held.timer)
    this.owed.delete(id)
    this.revs.delete(id)
    this.gone.delete(id)
    this.taken.delete(id)
    this.fastRead.delete(id)
    this.pendingInline.delete(id)
    for (const token of this.completedRuns) if (token.startsWith(`${id}\0`)) this.completedRuns.delete(token)
    for (const [number, run] of this.runs) if (run.project_id === id) this.runs.delete(number)
  }

  constructor(
    queries: QueryClient,
    client: Client,
    stream: EventStream,
    canvases: Map<string, CanvasStore>,
    private vaultChanged: (id: string, state: string) => void,
    awaitingInitialHello = false,
  ) {
    this.queries = queries
    this.client = client
    this.stream = stream
    this.canvases = canvases
    this.awaitingInitialHello = awaitingInitialHello
  }

  /** Called when the stream reconnects or joins an already-live follower session before any `hello` arrives. */
  noteStreamEstablished() {
    this.awaitingInitialHello = false
  }

  projectEpoch(id: string) { return this.privacyEpoch.get(id) ?? 0 }

  setVersion(version: string) {
    this.version = version
  }

  /**
   * What the stream said changed of a project: at once if none was read lately, else one read per `READ_GAP_MS`, so a burst shows as it goes,
   * in few reads. One at a time, and one more if it changed during that read. Only what changed is read, whatever else the project holds.
   */
  changed(id: string, change: { assets?: string[] | null; gone?: string[]; head?: boolean; cursor?: ProjectEventCursor | null }) {
    if (this.privateBlocked.has(id)) return
    let slot = this.owed.get(id)
    if (!slot) this.owed.set(id, (slot = { read: 0, flying: false, urgent: false, names: new Set(), gone: new Set(), head: false, whole: false, wholeCursor: null }))
    // What's said last of a box is what's read: changed, then gone, it's gone, and no read asks for it; gone, then back, it's read.
    let gone = this.gone.get(id)
    if (!gone) this.gone.set(id, (gone = new Set()))
    const taken = this.taken.get(id)
    for (const name of change.assets ?? []) {
      slot.names.add(name)
      slot.gone.delete(name)
      gone.delete(name)
      if (taken?.get(name)) taken.delete(name)
    }
    for (const name of change.gone ?? []) {
      slot.gone.add(name)
      slot.names.delete(name)
      gone.add(name)
      taken?.delete(name)
    }
    slot.head ||= Boolean(change.head)
    if (!change.assets) {
      this.pendingInline.delete(id)
      const cursor = change.cursor ?? null
      if (!slot.whole) slot.wholeCursor = cursor
      else if (!cursor || !slot.wholeCursor || cursor.generation !== slot.wholeCursor.generation) slot.wholeCursor = null
      else if (cursor.sequence > slot.wholeCursor.sequence) slot.wholeCursor = cursor
      slot.whole = true
    }
    this.go(id, slot)
  }

  /** What this page wants read again of a project, as the stream would say it changed: never a box the stream has said is gone,
   *  unless `fresh` says this page just created or restored it. One this page took off and now asks for is back. */
  readAgain(id: string, names: string[], fresh = false) {
    const [gone, taken] = [this.gone.get(id), this.taken.get(id)]
    for (const name of names) {
      taken?.delete(name)
      if (fresh) gone?.delete(name)
    }
    this.changed(id, { assets: names.filter((name) => !gone?.has(name)), head: true })
  }

  /** Boxes this page has taken off: a read of one still owed goes, and none asks for one again until it's gone or back, as it could only
   *  find it gone. */
  forget(id: string, names: string[]) {
    let taken = this.taken.get(id)
    if (!taken) this.taken.set(id, (taken = new Map()))
    const slot = this.owed.get(id)
    const pending = this.pendingInline.get(id)
    for (const name of names) {
      taken.set(name, false)
      slot?.names.delete(name)
      pending?.rows.delete(name)
    }
  }

  /** Calcifer answered the taking off of these: from now a change the stream says of one is another writer's, and it's read. */
  forgotten(id: string, names: string[]) {
    const taken = this.taken.get(id)
    for (const name of names) if (taken?.has(name)) taken.set(name, true)
  }

  /** Tokens for targeted assets whose newest version is currently `absent` and has not yet used its one-shot fast refresh. */
  private landingAssetTokens(id: string, held: Owed): string[] {
    if (held.whole || !held.names.size) return []
    const state = this.queries.getQueryData<Project>(["project", id])
    if (!state?.assets?.length) return []
    const seen = this.fastRead.get(id)
    const tokens: string[] = []
    for (const asset of state.assets) {
      if (!held.names.has(asset.name)) continue
      const latest = [...(asset.prefixes ?? [])].reverse().find((version) => !version.failure)
      const newestAbsent = latest ? Boolean(latest.main?.absent) : Boolean(asset.absent)
      if (newestAbsent) {
        const token = latest ? `${asset.name}\0v${latest.number}:${latest.main?.sha256 ?? ""}` : `${asset.name}\0${asset.sha256 ?? ""}`
        if (!seen?.has(token)) tokens.push(token)
        continue
      }
      const finishedRun = asset.standing === "making" ? (asset.making ?? []).find((n) => this.completedRuns.has(`${id}\0${n}`)) : undefined
      if (finishedRun !== undefined) {
        const token = `${asset.name}\0done:${finishedRun}`
        if (!seen?.has(token)) tokens.push(token)
      }
    }
    return tokens
  }

  private go(id: string, held: Owed) {
    if (this.privateBlocked.has(id)) return
    if (held.flying) return
    const baseDelay = held.read > 0 ? Math.max(0, held.read + READ_GAP_MS - performance.now()) : 0
    const urgentTokens = baseDelay > 0 ? this.landingAssetTokens(id, held) : []
    const urgent = urgentTokens.length > 0
    if (held.timer !== undefined) {
      if (!urgent || held.urgent) return
      clearTimeout(held.timer)
      held.timer = undefined
    }
    if (urgent) {
      let seen = this.fastRead.get(id)
      if (!seen) this.fastRead.set(id, (seen = new Set()))
      for (const token of urgentTokens) seen.add(token)
      while (seen.size > 512) {
        const oldest = seen.values().next().value
        if (oldest === undefined) break
        seen.delete(oldest)
      }
    }
    held.urgent = urgent
    const delay = urgent ? 0 : baseDelay
    held.timer = setTimeout(async () => {
      held.timer = undefined
      held.urgent = false
      held.flying = true
      held.read = performance.now()
      await this.read(id, held)
      held.flying = false
      if (held.whole || held.head || held.names.size || held.gone.size) this.go(id, held)
    }, delay)
  }

  private async read(id: string, held: Owed) {
    if (this.privateBlocked.has(id)) return
    const epoch = this.privacyEpoch.get(id) ?? 0
    const key = ["project", id]
    const tooMany = held.names.size > MOST_ASSETS
    const whole = held.whole || tooMany
    const cursor = held.wholeCursor
    const taken = this.taken.get(id)
    const [names, gone, head] = [[...held.names].filter((name) => !taken?.has(name)), [...held.gone], held.head]
    held.names.clear()
    held.gone.clear()
    Object.assign(held, { head: false, whole: false, wholeCursor: null })
    const query = this.queries.getQueryCache().find({ queryKey: key })
    // Hidden projects keep their cached copy + cursor and catch up via SSE replay on show (cl-1360).
    if (!query?.getObserversCount()) return
    // A first read still going may be older than this: this waits for it, and then what changed is read over it.
    await query.promise?.catch(() => {})
    const state = this.queries.getQueryData<Project>(key)
    const covered = isCursorAtOrPast(state?.covered, cursor)
    if (tooMany || (whole && !covered) || state === undefined) {
      await this.queries.refetchQueries({ queryKey: key })
      return
    }
    const began = nextProjectOrder()
    const heard = hearing(this.stream, id)
    try {
      // What changed, in one read that says a box gone as an answer: one deleted as it's asked for is no 404 a browser logs (cl-973).
      const [read, said] = await Promise.all([
        names.length ? this.client.readAssets(id, names) : undefined,
        head ? this.client.projectHead(id) : undefined,
      ])
      if (this.privateBlocked.has(id) || (this.privacyEpoch.get(id) ?? 0) !== epoch) return
      // What the stream brought meanwhile goes in first, not with the next frame: the state would count as new as this read with a box in it
      // from before both, and what a person typed and saved since would go from their field for that frame (cl-1702).
      this.clearInlineFlush()
      this.flushInline()
      // A box the stream brought since is as it said, and one this page took off meanwhile stays off: this read is older. One the stream
      // only named is read again after this.
      const newer = new Set(heard.since(read?.covered).flatMap(({ event }) => [...(event.rows ?? []).map(({ name }) => name), ...(event.gone ?? [])]))
      const asked = (read?.found ?? []).filter(({ name }) => !newer.has(name) && !this.taken.get(id)?.has(name))
      const at = read?.heads ?? []
      const heads: Record<string, string[]> = Object.fromEntries(at.length ? asked.map((asset) => [asset.name, at]) : [])
      // One not found went after the stream said it changed: renamed or deleted, as the stream says next. Taken off now, a rename would
      // come as another box, and its Focus and what's typed in it would go.
      const left = gone.filter((name) => this.gone.get(id)?.has(name))
      const each = <T,>(what: T | null | undefined): Record<string, T> => (what == null ? {} : Object.fromEntries(asked.map(({ name }) => [name, what])))
      if (asked.length || left.length || said) this.queries.setQueryData<Project>(key, (state) => state && { ...withAssets(state, asked, left, said, heads, cursor, each(began), each(read?.covered)), began })
      if (cursor) this.stream.setCursor(id, cursor)
    } catch {
      // Whatever kept it from reading those, the next says why, of all of it.
      held.whole = true
      held.wholeCursor = null
    } finally {
      heard.done()
    }
  }

  /** Refreshes small global queries on reconnect/resync; projects catch up via `PUT /v1/events/{stream}` `have` replay (cl-1360). */
  private refreshGlobals(behind: boolean) {
    void this.queries.invalidateQueries({ predicate: ({ queryKey }) => queryKey[0] !== "project" }, { cancelRefetch: behind })
  }

  onRun(listener: (run: Run) => void): () => void {
    this.runListeners.add(listener)
    return () => this.runListeners.delete(listener)
  }

  /** One of Calcifer's jobs as it moves (cl-1028): its machine lists it at once. Once it ends, the machine is read again: Calcifer keeps
   *  the newest ended of each job type and outcome, which a job's record doesn't say. */
  private jobMoved(job: Run) {
    const name = job.machine ?? "local"
    const holding = (machine: Machine): Machine => ({ ...machine, jobs: [job, ...(machine.jobs ?? []).filter((held) => held.id !== job.id)] })
    for (const [key, list] of this.queries.getQueriesData<MachineList>({ queryKey: ["machines"] })) {
      if (list) this.queries.setQueryData<MachineList>(key, { ...list, machines: list.machines.map((machine) => (machine.name === name ? holding(machine) : machine)) })
    }
    this.queries.setQueryData<Machine>(["machine", name], (machine) => machine && holding(machine))
    if (job.status !== "queued" && job.status !== "in_progress") {
      void this.queries.invalidateQueries({ queryKey: ["machines"] })
      void this.queries.invalidateQueries({ queryKey: ["machine", name] })
    }
  }

  private flushRuns = () => {
    this.flushing = false
    if (this.flushTimer !== undefined) {
      clearTimeout(this.flushTimer)
      this.flushTimer = undefined
    }
    const batch = [...this.runs.values()].filter((run) => !run.project_id || !this.privateBlocked.has(run.project_id))
    this.runs.clear()
    for (const run of batch) {
      if (run.project_id) {
        this.queries.setQueryData<Run>(["project-run", run.project_id, run.number], (prev) => newerRun(prev, run))
      } else this.jobMoved(run)
      for (const listener of this.runListeners) listener(run)
    }
    const ended = batch.some((run) => run.status !== "queued" && run.status !== "in_progress")
    // A list shows a run it holds as it changes; one it doesn't hold may be new to it, so it's read again.
    const byProject = new Map<string, Run[]>()
    for (const run of batch) {
      if (!run.project_id) continue
      const list = byProject.get(run.project_id)
      if (list) list.push(run)
      else byProject.set(run.project_id, [run])
    }
    for (const [project, scoped] of byProject) {
      applyRunsToLists(this.queries, project, scoped, { invalidateOnNew: true, ended })
    }
  }

  private clearInlineFlush() {
    if (!this.inlineFrame) return
    if (this.inlineFrame.kind === "raf") cancelAnimationFrame(this.inlineFrame.id)
    else clearTimeout(this.inlineFrame.id)
    this.inlineFrame = null
  }

  private scheduleInlineFlush() {
    if (this.inlineFrame) return
    if (typeof requestAnimationFrame === "function" && typeof document !== "undefined" && document.visibilityState !== "hidden") {
      this.inlineFrame = { kind: "raf", id: requestAnimationFrame(this.flushInline) }
    } else {
      this.inlineFrame = { kind: "timer", id: setTimeout(this.flushInline, 16) }
    }
  }

  private flushInline = () => {
    this.inlineFrame = null
    if (!this.pendingInline.size) return
    const batches = [...this.pendingInline.entries()]
    this.pendingInline.clear()
    for (const [id, batch] of batches) {
      if (this.privateBlocked.has(id)) continue
      const rows = [...batch.rows.values()]
      if (!rows.length && !batch.gone.size && !batch.state && !batch.cursor) continue
      this.queries.setQueryData<Project>(["project", id], (prev) =>
        prev && prev.wholeBegan === batch.onto ? {
          ...withAssets(
            prev,
            rows,
            batch.gone,
            batch.state ? { ...batch.state, ...(prev.entities !== undefined ? { entities: prev.entities } : {}) } : undefined,
            batch.heads,
            batch.cursor,
          ),
          began: batch.began,
        } : prev,
      )
      if (batch.cursor) this.stream.setCursor(id, batch.cursor)
    }
  }

  private machines(change: (machines: Machine[]) => Machine[]) {
    this.queries.setQueryData<MachineList>(["machines"], (list) => list && { ...list, machines: change(list.machines) })
  }

  handle = (event: StreamEvent) => {
    switch (event.type) {
      case "hello":
        if (this.version && event.version !== this.version) this.newVersion.set(event.version)
        if (this.awaitingInitialHello) {
          this.awaitingInitialHello = false
          break
        }
        this.runs.clear()
        this.pendingInline.clear()
        this.clearInlineFlush()
        this.revs.clear()
        for (const [id, epoch] of this.privacyEpoch) this.privacyEpoch.set(id, epoch + 1)
        this.vaultChanged("", "recheck")
        this.refreshGlobals(false)
        break
      case "resync":
        this.runs.clear()
        this.pendingInline.clear()
        this.clearInlineFlush()
        this.revs.clear()
        for (const [id, epoch] of this.privacyEpoch) this.privacyEpoch.set(id, epoch + 1)
        this.vaultChanged("", "recheck")
        this.refreshGlobals(true)
        this.stream.resync()
        break
      case "run.updated":
        if (event.run.project_id && this.privateBlocked.has(event.run.project_id)) break
        if (event.run.project_id && event.run.status === "completed") {
          this.completedRuns.add(`${event.run.project_id}\0${event.run.number}`)
          while (this.completedRuns.size > 512) {
            const oldest = this.completedRuns.values().next().value
            if (oldest === undefined) break
            this.completedRuns.delete(oldest)
          }
        }
        const runKey = `${event.run.project_id ?? "job"}\0${event.run.id}`
        this.runs.set(runKey, newerRun(this.runs.get(runKey), event.run))
        if (event.run.status !== "queued" && event.run.status !== "in_progress") {
          // Terminal run updates (completed / failed / canceled) and local export landings flush immediately.
          if (this.flushTimer !== undefined) {
            clearTimeout(this.flushTimer)
            this.flushTimer = undefined
            this.flushing = false
          }
          if (!this.flushing) {
            this.flushing = true
            queueMicrotask(this.flushRuns)
          }
        } else if (!this.flushing) {
          this.flushing = true
          this.flushTimer = setTimeout(this.flushRuns, 16)
        }
        break
      case "machine.updated":
        this.machines((machines) => {
          const known = machines.some((machine) => machine.name === event.machine.name)
          return known ? machines.map((machine) => (machine.name === event.machine.name ? event.machine : machine)) : [...machines, event.machine]
        })
        break
      case "machine.removed":
        this.machines((machines) => machines.filter((machine) => machine.name !== event.name))
        break
      case "project.vault": {
        if (event.state === "plain") {
          this.forgetProject(event.id)
          // Discard old status work before the purge rerenders Shell. Only its
          // fresh status reply can release private read and persistence guards.
          this.queries.removeQueries({ queryKey: ["project-vault", event.id], exact: true })
          this.vaultChanged(event.id, event.state)
          break
        }
        if (event.state === "unlocked") this.allowProject(event.id)
        else this.forgetProject(event.id)
        this.queries.setQueryData(["project-vault", event.id], (held: import("../api/calcifer").VaultStatus | undefined) => ({
          ...(held ?? { path: "", idle_timeout_s: 1800 }), encrypted: true, state: event.state,
          ...(event.state === "unlocked" ? {} : { view: null, expires_at_ms: null }),
        }))
        this.vaultChanged(event.id, event.state)
        void this.queries.invalidateQueries({ queryKey: ["project-vault", event.id] })
        break
      }
      // The index changed (a project renamed or deleted, cl-1097): the tabs and the list read it again.
      case "projects.changed":
        void this.queries.invalidateQueries({ queryKey: ["projects"] })
        break
      // What's listed changed (cl-1126): an install, an uninstall, local code's interface kept anew. Refresh tools and package views.
      case "tools.changed":
        void this.queries.invalidateQueries({ queryKey: ["tools"] })
        void this.queries.invalidateQueries({ queryKey: ["installed-packages"] })
        void this.queries.invalidateQueries({ queryKey: ["tools-browse"] })
        break
      case "appearance":
        this.queries.setQueryData(["appearance"], event.appearance)
        break
      // Its folder gone, nothing of it is read again: whatever shows it says where it was (cl-980).
      case "project.gone":
        this.queries.setQueryData(["project-gone", event.id], event.path)
        void this.queries.cancelQueries({ queryKey: ["project", event.id] })
        void this.queries.cancelQueries({ queryKey: ["canvas", event.id] })
        void this.queries.invalidateQueries({ queryKey: ["projects"] })
        break
      case "project.changed": {
        if (this.privateBlocked.has(event.id)) break
        const state = this.queries.getQueryData<Project>(["project", event.id])
        const queuedCursor = this.pendingInline.get(event.id)?.cursor
        // Guard multi-tab `{whole: true}` and stale/duplicate events: a tab already at `>= cursor`
        // ignores the signal instead of re-fetching the whole project (cl-1360).
        if (event.cursor && (isCursorAtOrPast(state?.covered, event.cursor) || isCursorAtOrPast(queuedCursor, event.cursor))) {
          break
        }
        const revision = event.cursor ? JSON.stringify([event.cursor.generation, event.cursor.sequence]) : event.rev
        if (this.revs.get(event.id) === revision) break
        if (event.whole || (event.rows == null && event.assets == null && event.state == null)) {
          this.revs.set(event.id, revision)
          this.changed(event.id, { cursor: event.cursor })
          break
        }
        // Apply inline rows, head, canvas, runs, and thumbs directly without `/read` or `?assets=false` (cl-1142, cl-1360).
        if (event.rows != null || event.state != null || event.canvas != null || event.runs?.length || event.thumbs?.length) {
          const began = nextProjectOrder()
          // Of a box read since, what comes late from before that read is no news (cl-1702).
          const news = (name: string) => !isCursorAtOrPast(state?.coveredOf?.[name], event.cursor)
          const rows = (event.rows ?? []).filter(({ name }) => news(name))
          const gone = (event.gone ?? []).filter(news)
          const taken = this.taken.get(event.id)
          let goneSet = this.gone.get(event.id)
          if (!goneSet) this.gone.set(event.id, (goneSet = new Set()))
          const filteredRows = rows.filter((row) => {
            goneSet!.delete(row.name)
            if (taken?.get(row.name)) taken.delete(row.name)
            return !taken?.has(row.name)
          })
          for (const name of gone) {
            goneSet.add(name)
            taken?.delete(name)
          }
          const at = event.heads ?? []
          const needsAssetFetch = Boolean(event.assets?.length && event.rows == null)
          const needsHeadFetch = Boolean(event.head && event.state == null)
          // With a read of the whole owed, what this covers leaves out what that's for.
          const inlineCursor = needsAssetFetch || needsHeadFetch || this.owed.get(event.id)?.whole ? null : (event.cursor ?? null)
          if (state || needsAssetFetch || needsHeadFetch) {
            this.revs.set(event.id, revision)
          }
          if (state && (filteredRows.length || gone.length || event.state != null || inlineCursor)) {
            let batch = this.pendingInline.get(event.id)
            if (!batch || batch.onto !== state.wholeBegan) {
              batch = { rows: new Map(), gone: new Set(), heads: {}, cursor: null, began, onto: state.wholeBegan }
              this.pendingInline.set(event.id, batch)
            }
            for (const row of filteredRows) {
              batch.rows.set(row.name, row)
              batch.gone.delete(row.name)
              if (at.length) batch.heads[row.name] = at
            }
            for (const name of gone) {
              batch.gone.add(name)
              batch.rows.delete(name)
              delete batch.heads[name]
            }
            if (event.state != null) batch.state = event.state
            if (inlineCursor && (!batch.cursor || batch.cursor.generation !== inlineCursor.generation || inlineCursor.sequence > batch.cursor.sequence)) {
              batch.cursor = inlineCursor
            }
            batch.began = began
            this.scheduleInlineFlush()
          }
          if (event.canvas) {
            this.canvases.get(event.id)?.applyRows(event.canvas, event.canvas_seq ?? 0)
          }
          if (event.runs?.length) {
            for (const run of event.runs) {
              const runKey = `${run.project_id ?? "job"}\0${run.id}`
              this.runs.set(runKey, newerRun(this.runs.get(runKey), run))
            }
            this.flushRuns()
          }
          if (event.thumbs?.length) {
            for (const sha256 of event.thumbs) {
              heardThumb({ type: "thumb", project: event.id, sha256 })
            }
          }
          if (needsAssetFetch || needsHeadFetch) {
            this.changed(event.id, {
              assets: needsAssetFetch ? event.assets : [],
              head: needsHeadFetch,
              cursor: event.cursor,
            })
          }
          break
        }
        this.revs.set(event.id, revision)
        this.changed(event.id, event)
        break
      }
    }
  }
}

export interface Connection {
  client: Client
  queries: QueryClient
  stream: EventStream
  bridge: Bridge
  /** What a person did, in order, on its way to this Calcifer, whichever project it's in. */
  outbox: Outbox
  /** Each project's canvas as it was last shown, by its id. */
  canvases: Map<string, CanvasStore>
  /** Records `store` as most-recently-used and retires oldest detached idle stores past the LRU cap (cl-1399 WL-8). */
  keepCanvas(id: string, store: CanvasStore): void
  retireProject(id: string): void
  privateViewEpoch: ReturnType<typeof signal<number>>
  /** Which try a call is on, when it isn't the first; 0 otherwise. */
  attempt: ReturnType<typeof signal<number>>
  signedOut: ReturnType<typeof signal<boolean>>
  status: CalciferStatus
}

export type Boot = { connection: Connection } | { failed: "signed_out" | "unreachable" }

/** Whether a React Query cache key holds private plaintext data belonging to project `id` that must be purged on lock/retirement. */
export function isPrivateProjectQuery(id: string, queryKey: readonly unknown[]): boolean {
  const [kind, project, tools] = queryKey
  return (
    (project === id &&
      kind !== "project-vault" &&
      kind !== "project-reference" &&
      (["canvas", "history", "asset-versions"].includes(String(kind)) || String(kind).startsWith("project"))) ||
    (kind === "tools" && tools === id) ||
    kind === "named-run"
  )
}

export async function connect(): Promise<Boot> {
  const attempt = signal(0)
  const signedOut = signal(false)
  signedOut.subscribe(() => forgetPictures())
  const client = new Client(sameOrigin(), { signedOut: () => signedOut.set(true), attempt: (n: number) => attempt.set(n) })
  let status: CalciferStatus
  try {
    status = await client.status()
  } catch {
    if (signedOut.get()) return { failed: "signed_out" }
    return { failed: "unreachable" }
  }
  const queries = new QueryClient({
    defaultOptions: {
      queries: { staleTime: Infinity, retry: false, refetchOnWindowFocus: false, refetchOnReconnect: false },
    },
  })
  const stream = new EventStream(client)
  const outbox = new Outbox((project, files) =>
    say(files === 1 ? "A file wasn't saved. Add it again." : `${files} files weren't saved. Add them again.`, undefined, { project }))
  const canvases = new Map<string, CanvasStore>()
  const keepCanvas = (id: string, store: CanvasStore) => {
    canvases.delete(id)
    canvases.set(id, store)
    let parked = 0
    for (const [keptId, keptStore] of canvases) {
      if (keptId !== id && keptStore.evictable) parked++
    }
    if (parked <= MAX_PARKED_CANVASES) return
    for (const [keptId, keptStore] of canvases) {
      if (parked <= MAX_PARKED_CANVASES) break
      if (keptId === id || !keptStore.evictable) continue
      canvases.delete(keptId)
      keptStore.retire()
      parked--
    }
  }
  const privateViewEpoch = signal(0)
  const retireProject = (id: string) => {
    bridge.forgetProject(id)
    outbox.discardProject(id)
    canvases.get(id)?.retire()
    canvases.delete(id)
    forgetProjectView(id)
    revokeProjectMedia(id)
    forgetPictures(id)
    clearSteady(id)
    // Its protection status and its address stay: they are what the locked page shows. Dropped, they are asked again, and the lock
    // they answer retires the project again, and again (a locked project opened from the list reloaded for ever, Paul 11-16).
    // Its tools too (`["tools", q, project]`), as they can list its own code; another project's, or none's, are no business of its lock
    // (cl-1110: a lock elsewhere cancelled a tab's tool read mid-retry).
    const privateData = ({ queryKey }: { queryKey: readonly unknown[] }) => isPrivateProjectQuery(id, queryKey)
    void queries.cancelQueries({ predicate: privateData })
    void queries.resetQueries({ predicate: privateData })
    queries.removeQueries({ predicate: privateData })
    purgeProjectNotes(id)
    privateViewEpoch.set(privateViewEpoch.get() + 1)
  }
  const bridge = new Bridge(queries, client, stream, canvases, (id, state) => {
    if (id) protectProjectView(id, true)
    if (state === "unlocked") { outbox.allowProject(id); return }
    if (id) return retireProject(id)
    // The connection was gone, and nothing is known of any project since: their pictures are asked for again.
    forgetPictures()
    privateViewEpoch.set(privateViewEpoch.get() + 1)
  }, true)
  // Before a lock, a storage change or a stop closes a project, Calcifer asks for what its pages typed of it: this tab writes its own now
  // and, once each is answered, says so. One that can't be written says why in its box; the project closes all the same.
  const save = async (id: string) => {
    try {
      await canvases.get(id)?.prepareClose()
      await outbox.saved()
    } catch {
      // Said where it was typed.
    } finally {
      stream.saved(id)
    }
  }
  bridge.setVersion(status.version)
  stream.subscribe(bridge.handle)
  stream.subscribe(heardThumb)
  // Calcifer's jobs (installs, updates: cl-1028) come only while something here shows a machine.
  const machineView = ({ queryKey }: { queryKey: readonly unknown[] }) => queryKey[0] === "machines" || queryKey[0] === "machine"
  queries.getQueryCache().subscribe(({ type, query }) => {
    if (type === "updated" && query.queryKey[0] === "project" && typeof query.queryKey[1] === "string") {
      const data = query.state.data as Project | undefined
      if (data?.covered) stream.setCursor(query.queryKey[1], data.covered)
    }
    if (!["observerAdded", "observerRemoved", "removed"].includes(type) || !machineView(query)) return
    stream.showMachines(queries.getQueryCache().findAll({ predicate: machineView }).some((held) => held.getObserversCount() > 0))
  })
  stream.subscribe((event) => {
    if (event.type === "hello") outbox.back()
    if (event.type === "project.saving") void save(event.id)
  })
  stream.health.subscribe(() => {
    const { state } = stream.health.get()
    if (state === "reconnecting") {
      bridge.noteStreamEstablished()
    } else if (state === "live") {
      // Defer past a synchronous `hello` emitted right after `say({ state: "live" })` on the holding tab;
      // a follower tab receiving `{ health: "live" }` via BroadcastChannel gets no `hello`, so any later
      // `hello` after a failover or reconnect still triggers a full refresh.
      queueMicrotask(() => bridge.noteStreamEstablished())
    }
  })
  stream.start()
  // Warm topbar tab queries as soon as the connection opens, in parallel with route/vault reads.
  void queries.prefetchQuery(projectsQuery(client))
  void queries.prefetchQuery(machinesQuery(client))
  return { connection: { client, queries, stream, bridge, outbox, canvases, keepCanvas, retireProject, privateViewEpoch, attempt, signedOut, status } }
}

const Context = createContext<Connection | null>(null)
export const ConnectionProvider = Context.Provider

export function useConnection(): Connection {
  const connection = useContext(Context)
  if (!connection) throw new Error("no connection")
  return connection
}
