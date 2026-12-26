import { infiniteQueryOptions, keepPreviousData, queryOptions, replaceEqualDeep, type InfiniteData, type QueryClient } from "@tanstack/react-query"
import type { Asset, CalciferStatus, ProjectEventCursor, Run, RunList, StreamEvent } from "./calcifer"
import type { Project } from "../types"
import type { Client, RunFilter } from "./client"
import type { EventStream } from "./events"
import { nextProjectOrder } from "./projectOrder"
import { rememberProjectView } from "../app/view"

function isProject(value: unknown): value is Project {
  return typeof value === "object" && value !== null && Array.isArray((value as Project).assets)
}

/** Keyed by name, so an asset that didn't change keeps its identity whatever moved around it. */
function keepAssets(old: unknown, next: unknown): unknown {
  if (!isProject(next)) return replaceEqualDeep(old, next)
  if (!isProject(old)) return next
  return { ...next, assets: kept(old.assets, next.assets), entities: kept(old.entities ?? [], next.entities ?? []) }
}

function kept<T extends { name: string }>(before: T[], after: T[]): T[] {
  const known = new Map(before.map((row) => [row.name, row]))
  return after.map((row) => {
    const was = known.get(row.name)
    return was && (was === row || JSON.stringify(was) === JSON.stringify(row)) ? was : row
  })
}

/** Whether cached cursor `have` is already at or past `target` in the same Calcifer generation (cl-1360). */
export function isCursorAtOrPast(
  have: import("./calcifer").ProjectEventCursor | null | undefined,
  target: import("./calcifer").ProjectEventCursor | null | undefined,
): boolean {
  return Boolean(have && target && have.generation === target.generation && have.sequence >= target.sequence)
}

/** A state with these assets as they now are, each read at `heads`, these gone, and with `head`, all that's now said of the project besides them: what it no
 *  longer says isn't in it. Advances `covered` when a newer `cursor` is provided (cl-1360). */
export function withAssets(
  state: Project,
  rows: Asset[],
  gone: Iterable<string>,
  head?: Project,
  heads?: Record<string, string[]>,
  cursor?: import("./calcifer").ProjectEventCursor | null,
  beganOf?: Record<string, number>,
  coveredOf?: Project["coveredOf"],
): Project {
  const fresh = new Map(rows.map((row) => [row.name, row]))
  const left = new Set(gone)
  const assets = state.assets.flatMap((row) => {
    if (left.has(row.name)) return []
    const now = fresh.get(row.name)
    fresh.delete(row.name)
    return [now ?? row]
  })
  assets.push(...fresh.values())
  const covered = cursor && !isCursorAtOrPast(state.covered, cursor) ? cursor : (state.covered ?? cursor ?? undefined)
  const entities = head?.entities ?? state.entities
  return {
    ...(head ?? state),
    ...(entities !== undefined ? { entities } : {}),
    assets,
    covered,
    heads: head?.heads ?? state.heads,
    headsOf: { ...state.headsOf, ...heads },
    wholeBegan: state.wholeBegan,
    beganOf: { ...state.beganOf, ...beganOf },
    coveredOf: { ...state.coveredOf, ...coveredOf },
  }
}

/** What the stream says of project `id` from here until `done`, for a read asked for now: `since` is what it said after that read's `covered`,
 *  so the read is older than that. After a restart Calcifer counts anew, and nothing is (cl-1681). */
export function hearing(stream: Pick<EventStream, "subscribe">, id: string) {
  const said: { event: Extract<StreamEvent, { type: "project.changed" }>; began: number }[] = []
  const done = stream.subscribe((event) => {
    if (event.type === "project.changed" && event.id === id) said.push({ event, began: nextProjectOrder() })
  })
  const since = (covered: ProjectEventCursor | null | undefined) =>
    said.filter(({ event: { cursor } }) => cursor && covered && cursor.generation === covered.generation && cursor.sequence > covered.sequence)
  return { since, done }
}

export const projectQuery = (client: Client, stream: EventStream, id: string) =>
  queryOptions({
    queryKey: ["project", id],
    queryFn: async ({ signal }) => {
      await stream.whenShown(id, signal)
      signal.throwIfAborted()
      const began = nextProjectOrder()
      const heard = hearing(stream, id)
      try {
        const read = await client.project(id, signal)
        signal.throwIfAborted()
        // What changed while it was read is laid over it. A change told without its rows is `Bridge.read`'s to read, so nothing from it on is covered.
        let owed = false
        return heard.since(read.covered).reduce<Project>((state, { event: { rows, gone, state: head, heads, cursor }, began }) => {
          owed ||= !rows
          if (!rows) return state
          const each = <T>(value: T) => Object.fromEntries(rows.map(({ name }) => [name, value]))
          return { ...withAssets(state, rows, gone ?? [], head ?? undefined, heads?.length ? each(heads) : {}, owed ? null : cursor, each(began)), began }
        }, { ...read, began, wholeBegan: began })
      } finally {
        heard.done()
      }
    },
    structuralSharing: keepAssets,
  })

export const projectViewQuery = (client: Client, stream: EventStream, id: string) =>
  queryOptions({
    queryKey: ["project-view", id],
    queryFn: async ({ signal }) => {
      await stream.whenShown(id, signal)
      signal.throwIfAborted()
      const view = await client.projectView(id, signal)
      signal.throwIfAborted()
      rememberProjectView(id, view)
      return view
    },
  })

/** Read once, and again only when Calcifer says it changed (`tools.changed`, cl-1126): installed tools only. */
export const toolsQuery = (client: Client, q: string, project: string | null) =>
  queryOptions({
    queryKey: ["tools", q, project],
    queryFn: ({ signal }) => client.tools(q, project, signal),
    placeholderData: keepPreviousData,
  })

/** Built-in Strassen/LLM packages and locally installed `.wasm` packages (`GET /v1/packages/installed`). */
export const installedPackagesQuery = (client: Client) =>
  queryOptions({
    queryKey: ["installed-packages"],
    queryFn: ({ signal }) => client.installedPackages(signal),
  })

export const canvasQuery = (client: Client, stream: EventStream, id: string) =>
  queryOptions({
    queryKey: ["canvas", id],
    queryFn: async ({ signal }) => {
      await stream.whenShown(id, signal)
      signal.throwIfAborted()
      const began = performance.now()
      return { ...(await client.canvas(id, signal)), began }
    },
    structuralSharing: false,
  })

/** How the page looks everywhere (cl-1097): kept by the stream's `appearance`, and read again at each `hello`. */
export const appearanceQuery = (client: Client) =>
  queryOptions({
    queryKey: ["appearance"],
    queryFn: ({ signal }) => client.appearance(signal),
  })

export const projectsQuery = (client: Client) =>
  queryOptions({
    queryKey: ["projects"],
    queryFn: () => client.projects(),
  })

export const runsQuery = (client: Client, project: string, filter: RunFilter, limit = 50) =>
  queryOptions({
    queryKey: ["project-runs", project, filter, limit],
    queryFn: ({ signal }) => client.runs(project, filter, limit, signal),
  })

export const runsInfiniteQuery = (client: Client, project: string, filter: RunFilter, pageSize = 50) =>
  infiniteQueryOptions({
    queryKey: ["project-runs", project, filter, "pages"],
    initialPageParam: undefined as number | undefined,
    queryFn: ({ pageParam, signal }) => client.runs(project, filter, pageSize, signal, pageParam),
    getNextPageParam: (lastPage) =>
      lastPage.older > 0 && lastPage.runs.length > 0 ? Math.min(...lastPage.runs.map((run) => run.number)) : undefined,
  })

/** Kept live by `run.updated`, which carries a run's state, progress and outputs. */
export const runQuery = (client: Client, project: string, number: number) =>
  queryOptions({
    queryKey: ["project-run", project, number],
    queryFn: ({ signal }) => client.run({ project, run: number }, signal),
  })

/** A run's result, under a key of its own: `run.updated` writes its run's key with runs that carry none. A settled result never changes. */
export const runResultQuery = (client: Client, project: string, number: number) =>
  queryOptions({
    queryKey: ["project-run", project, number, "result"],
    queryFn: async ({ signal }) => (await client.run({ project, run: number }, signal)).result ?? null,
    staleTime: (query) => (query.state.data ? Number.POSITIVE_INFINITY : 0),
  })

/** What only `?detail=full` says, read again when `stage` moves: a queued run's prompt may still be rewritten, and its report comes once it
 *  ended. What was read stands until then. */
export const runFullQuery = (client: Client, project: string, number: number, stage: number) =>
  queryOptions({
    queryKey: ["project-run", project, number, "full", stage],
    queryFn: ({ signal }) => client.runFull({ project, run: number }, signal),
    placeholderData: (held, of) => (of?.queryKey[1] === project && of.queryKey[2] === number ? held : undefined),
  })

export const machinesQuery = (client: Client) =>
  queryOptions({
    queryKey: ["machines"],
    queryFn: () => client.machines(),
  })

/** One machine that isn't in the list: an ended one's record. Reading a live one's would start `local`. Read again each time it's
 *  wanted: one read while it was live (just ordered, before the list held it) is stale once it ends and leaves the list. */
export const machineQuery = (client: Client, name: string) =>
  queryOptions({
    queryKey: ["machine", name],
    queryFn: ({ signal }) => client.machine(name, signal),
    staleTime: 0,
  })

export const rentalSkusQuery = (client: Client) =>
  queryOptions({
    queryKey: ["rental-skus"],
    queryFn: ({ signal }) => client.rentalSkus(signal),
  })

/** Whether `run` has reached a terminal state (settled timestamp or non-live status). */
export const isTerminalRun = (run: Run): boolean =>
  run.settled_at_ms != null || (run.status !== "queued" && run.status !== "in_progress")

/**
 * Picks the fresher of `current` and `incoming` for the same run, never letting a non-terminal
 * snapshot (e.g. a late `cancelRun` HTTP answer) overwrite a terminal one already received from the stream.
 */
export function newerRun(current: Run | undefined, incoming: Run): Run {
  if (!current || current.id !== incoming.id) return incoming
  const curTerminal = isTerminalRun(current)
  const incTerminal = isTerminalRun(incoming)
  if (curTerminal && !incTerminal) return current
  if (!curTerminal && incTerminal) return incoming
  if (curTerminal && incTerminal) {
    return (current.settled_at_ms ?? 0) > (incoming.settled_at_ms ?? 0) ? current : incoming
  }
  if (current.cancel_requested && !incoming.cancel_requested) {
    return { ...incoming, cancel_requested: true }
  }
  return incoming
}

/** `list` as `changed` leaves it, and whether it must be read again: a run it doesn't hold may be new to it. */
export function runsAfter(list: RunList, filter: RunFilter, changed: Run[]): { list: RunList; again: boolean } {
  const byNumber = new Map<number, Run>()
  for (const run of changed) byNumber.set(run.number, newerRun(byNumber.get(run.number), run))
  const held = new Set(list.runs.map((run) => run.number))
  const lowest = Math.min(...list.runs.map((run) => run.number))
  const belongs = (run: Run) => (!filter.status || run.status === filter.status) && (!filter.machine || run.machine === filter.machine)
  const runs = list.runs
    .map((run) => {
      const next = byNumber.get(run.number)
      return next ? newerRun(run, next) : run
    })
    .filter(belongs)
  return { list: { ...list, runs }, again: changed.some((run) => !held.has(run.number) && belongs(run) && (!list.older || run.number > lowest)) }
}

type RunListCache = RunList | InfiniteData<RunList>

function isInfiniteRunList(value: RunListCache): value is InfiniteData<RunList> {
  return "pages" in value && Array.isArray(value.pages)
}

/** Applies updated `changed` runs across every cached `["project-runs", ...]` query (both flat and paged) for `project`. */
export function applyRunsToLists(
  queries: QueryClient,
  project: string,
  changed: Run[],
  options: { invalidateOnNew?: boolean; ended?: boolean } = {},
) {
  if (!changed.length) return
  for (const [key, entry] of queries.getQueriesData<RunListCache>({ queryKey: ["project-runs"] })) {
    if (!entry || key[1] !== project) continue
    const filter = key[2] as RunFilter
    let again = false
    if (isInfiniteRunList(entry)) {
      const heldAll = new Set(entry.pages.flatMap((page) => page.runs.map((run) => run.number)))
      const pages = entry.pages.map((page) => runsAfter(page, filter, changed).list)
      const allNumbers = entry.pages.flatMap((page) => page.runs.map((run) => run.number))
      const lowest = Math.min(...allNumbers)
      const lastOlder = entry.pages.at(-1)?.older ?? 0
      const belongs = (run: Run) => (!filter.status || run.status === filter.status) && (!filter.machine || run.machine === filter.machine)
      again = changed.some((run) => !heldAll.has(run.number) && belongs(run) && (!lastOlder || run.number > lowest))
      queries.setQueryData<InfiniteData<RunList>>(key, { ...entry, pages })
    } else {
      const after = runsAfter(entry, filter, changed)
      again = after.again
      queries.setQueryData<RunList>(key, after.list)
    }
    if (options.invalidateOnNew) {
      const stale = Boolean(options.ended) && queries.isFetching({ queryKey: key, exact: true }) > 0
      if (again || stale) void queries.invalidateQueries({ queryKey: key, exact: true }, { cancelRefetch: stale })
    }
  }
}

/** Whether this computer is signed in moves when a person signs in or out, and with each `hello`. */
export const statusQuery = (client: Client, initial: CalciferStatus) =>
  queryOptions({
    queryKey: ["status"],
    queryFn: () => client.status(),
    initialData: initial,
  })
