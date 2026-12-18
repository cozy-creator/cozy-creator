import { keepPreviousData, queryOptions, replaceEqualDeep } from "@tanstack/react-query"
import type { Asset, Run, RunList, CalciferStatus } from "./calcifer"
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
  }
}

export const projectQuery = (client: Client, stream: EventStream, id: string) =>
  queryOptions({
    queryKey: ["project", id],
    queryFn: async ({ signal }) => {
      await stream.whenShown(id, signal)
      signal.throwIfAborted()
      const began = nextProjectOrder()
      const state = await client.project(id, signal)
      signal.throwIfAborted()
      return { ...state, began, wholeBegan: began }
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

/** What only `?detail=full` says, read again when `settled` moves: its report comes once it ended. */
export const runFullQuery = (client: Client, project: string, number: number, settled: number) =>
  queryOptions({
    queryKey: ["project-run", project, number, "full", settled],
    queryFn: ({ signal }) => client.runFull({ project, run: number }, signal),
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

/** `list` as `changed` leaves it, and whether it must be read again: a run it doesn't hold may be new to it. */
export function runsAfter(list: RunList, filter: RunFilter, changed: Run[]): { list: RunList; again: boolean } {
  const byNumber = new Map(changed.map((run) => [run.number, run]))
  const held = new Set(list.runs.map((run) => run.number))
  const lowest = Math.min(...list.runs.map((run) => run.number))
  const belongs = (run: Run) => (!filter.status || run.status === filter.status) && (!filter.machine || run.machine === filter.machine)
  const runs = list.runs.map((run) => byNumber.get(run.number) ?? run).filter(belongs)
  return { list: { ...list, runs }, again: changed.some((run) => !held.has(run.number) && belongs(run) && (!list.older || run.number > lowest)) }
}

/** Whether this computer is signed in moves when a person signs in or out, and with each `hello`. */
export const statusQuery = (client: Client, initial: CalciferStatus) =>
  queryOptions({
    queryKey: ["status"],
    queryFn: () => client.status(),
    initialData: initial,
  })
