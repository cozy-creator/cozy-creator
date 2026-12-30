import { infiniteQueryOptions, keepPreviousData, queryOptions, replaceEqualDeep, type InfiniteData, type QueryClient } from "@tanstack/react-query"
import type { Asset, CalciferStatus, ProjectEventCursor, ProjectState, Run, RunList, StreamEvent } from "./calcifer"
import type { Project } from "../types"
import type { Client, RunFilter } from "./client"
import type { EventStream } from "./events"
import { rememberProjectView } from "../app/view"

function isProject(value: unknown): value is Project {
  return typeof value === "object" && value !== null && Array.isArray((value as Project).assets)
}

/** Keyed by name, so an asset that didn't change keeps its identity whatever moved around it. */
function keepAssets(old: unknown, next: unknown): unknown {
  if (!isProject(next)) return replaceEqualDeep(old, next)
  if (!isProject(old)) return next
  const now = newest(old, next)
  return { ...now, assets: kept(old.assets, now.assets), entities: kept(old.entities ?? [], now.entities ?? []) }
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

/** The project's revision that what `state` says of `name` is from: a box, or that there's none by it. */
export const seqAt = (state: Project | null | undefined, name: string): number => state?.seqOf?.[name] ?? state?.seq ?? 0

type At = readonly [seq: number, told: number]
const atOf = (state: Project, name: string): At =>
  state.seqOf?.[name] === undefined ? [state.seq, state.told ?? 0] : [state.seqOf[name], state.toldOf?.[name] ?? 0]
const headAt = (state: Project): At => (state.headSeq === undefined ? [state.seq, state.told ?? 0] : [state.headSeq, state.headTold ?? 0])
/** What moves without a commit, as a render's progress, is told at the same revision: there the stream's events have the order. */
const newer = ([seq, told]: At, [thanSeq, thanTold]: At) => seq > thanSeq || (seq === thanSeq && told > thanTold)

/** What Calcifer said of a project at revision `seq`, all of it or some. */
export interface Said {
  seq: number
  /** The stream's event it's of, or that it has if it was read. None known: it's taken for the newest at its revision. */
  told?: number
  rows?: Asset[]
  gone?: Iterable<string>
  /** All that's said of the project besides its boxes: what it no longer says isn't in it. */
  head?: ProjectState
  /** The heads `rows` were read at. */
  heads?: string[]
  /** The stream's event that this covers. */
  cursor?: ProjectEventCursor | null
  /** Which Calcifer said it (`ProjectEventCursor`), where no `cursor` does. */
  generation?: string
}

/** `state` with what was `said`: of each name, and of the rest, only what isn't older than what's there (cl-1704). */
export function withAssets(state: Project, said: Said): Project {
  const { seq, head, cursor } = said
  // Another Calcifer counts from where its project is, which may have been put back from a copy meanwhile.
  const by = cursor?.generation ?? said.generation
  if (by && state.covered && by !== state.covered.generation) state = { ...state, seq: 0, told: 0, seqOf: undefined, toldOf: undefined, headSeq: undefined, headTold: undefined, covered: undefined }
  const isNews = (was: At) => !newer(was, [seq, said.told ?? Number.POSITIVE_INFINITY])
  const toldBy = (was: At) => said.told ?? (was[0] === seq ? was[1] : 0)
  const news = (name: string) => isNews(atOf(state, name))
  const fresh = new Map((said.rows ?? []).flatMap((row) => (news(row.name) ? [[row.name, row] as const] : [])))
  const left = new Set([...(said.gone ?? [])].filter((name) => !fresh.has(name) && news(name)))
  const names = [...fresh.keys(), ...left]
  const assets = state.assets.flatMap((row) => (left.has(row.name) ? [] : [fresh.get(row.name) ?? row]))
  const held = new Set(state.assets.map(({ name }) => name))
  assets.push(...[...fresh.values()].filter(({ name }) => !held.has(name)))
  const top = head && isNews(headAt(state)) ? head : undefined
  const each = <T>(value: (name: string) => T) => Object.fromEntries(names.map((name) => [name, value(name)]))
  const covered = cursor && !isCursorAtOrPast(state.covered, cursor) ? cursor : (state.covered ?? cursor ?? undefined)
  const { entities } = { ...state, ...top } as Project
  return {
    ...(top ?? state),
    ...(entities !== undefined ? { entities } : {}),
    assets,
    covered,
    // Those the boxes were read at, never newer ones: a list changed here is merged by what stood at them.
    heads: state.heads,
    headsOf: said.heads?.length ? { ...state.headsOf, ...Object.fromEntries([...fresh.keys()].map((name) => [name, said.heads!])) } : state.headsOf,
    seq: state.seq,
    told: state.told,
    ...(names.length ? { seqOf: { ...state.seqOf, ...each(() => seq) }, toldOf: { ...state.toldOf, ...each((name) => toldBy(atOf(state, name))) } } : { seqOf: state.seqOf, toldOf: state.toldOf }),
    ...(top ? { headSeq: seq, headTold: toldBy(headAt(state)) } : { headSeq: state.headSeq, headTold: state.headTold }),
  }
}

/** The whole project as `read`, with what's newer of it in `held`: it was read before that came. */
function newest(held: Project, read: Project): Project {
  if (!read.covered || held.covered?.generation !== read.covered.generation) return read
  if (held.seq > read.seq) return held
  const later = Object.keys(held.seqOf ?? {}).filter((name) => newer(atOf(held, name), atOf(read, name)))
  const headed = newer(headAt(held), headAt(read))
  if (!later.length && !headed) return read
  const rows = new Map(held.assets.map((row) => [row.name, row]))
  let state = read
  for (const name of later) {
    const row = rows.get(name)
    const [seq, told] = atOf(held, name)
    state = withAssets(state, { seq, told, ...(row ? { rows: [row], heads: held.headsOf?.[name] ?? held.heads } : { gone: [name] }) })
  }
  const [seq, top] = headAt(held)
  return headed ? withAssets(state, { seq, told: top, head: held, cursor: held.covered }) : state
}

export const projectQuery = (client: Client, stream: EventStream, id: string) =>
  queryOptions({
    queryKey: ["project", id],
    queryFn: async ({ signal }) => {
      await stream.whenShown(id, signal)
      signal.throwIfAborted()
      // What's told while it's first read has no state to go into yet: it's laid over it. What's told without its rows is `Bridge.read`'s to read,
      // so nothing from that on is covered.
      const told: Extract<StreamEvent, { type: "project.changed" }>[] = []
      const done = stream.subscribe((event) => {
        if (event.type === "project.changed" && event.id === id) told.push(event)
      })
      try {
        const said = await client.project(id, signal)
        signal.throwIfAborted()
        const read: Project = { ...said, told: said.covered?.sequence }
        let owed = false
        return told.reduce<Project>((state, { seq, rows, gone, state: head, heads, cursor }) => {
          if (!cursor || cursor.generation !== read.covered?.generation || isCursorAtOrPast(read.covered, cursor)) return state
          owed ||= !rows
          return rows ? withAssets(state, { seq: seq ?? 0, told: cursor.sequence, rows, gone, head: head ?? undefined, heads, cursor: owed ? null : cursor }) : state
        }, read)
      } finally {
        done()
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

/** Files the project's renders made and nothing in it uses any more. Asked again each time its settings open, and forgotten as it's locked
 *  (`isPrivateProjectQuery`, by the key's first word). */
export const leftoversQuery = (client: Client, id: string) =>
  queryOptions({
    queryKey: ["project-leftovers", id],
    queryFn: ({ signal }) => client.leftovers(id, signal),
    staleTime: 0,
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

/** Whether the Hub has a model that isn't installed yet. */
export const moreModelsQuery = (client: Client) =>
  queryOptions({
    // With the lists it's of: what reads those again reads this again.
    queryKey: ["tools-browse", "any"],
    queryFn: async ({ signal }) => {
      for (let offset = 0; ; offset += 50) {
        const page = await client.browseTools("", 50, signal, offset)
        if (page.packages.some((found) => found.wasm && !found.builtin && !found.installed)) return true
        if (page.older <= 0 || !page.packages.length) return false
      }
    },
    staleTime: 60_000,
  })

/** Who is signed in. Not over a channel, which has no account. */
export const accountQuery = (client: Client) =>
  queryOptions({
    queryKey: ["account"],
    queryFn: ({ signal }) => client.account(signal),
    enabled: !client.transport.channel,
  })

/** Whether this computer is signed in moves when a person signs in or out, and with each `hello`. */
export const statusQuery = (client: Client, initial: CalciferStatus) =>
  queryOptions({
    queryKey: ["status"],
    queryFn: () => client.status(),
    initialData: initial,
  })
