// WeakMap-memoized RunContext provider + React Query `runFullQuery` retry tracker extracted from Stage.tsx.
import type { QueryClient } from "@tanstack/react-query"
import type { MachineList, Run } from "../../api/calcifer"
import type { Client } from "../../api/client"
import { machinesQuery, runFullQuery } from "../../api/queries"
import { installingOf, ownActivity, rewriterOf, waitsOnOf } from "../../panels/machines/activity"
import { glimpseOf, isRenderAsked, type CanvasStore, type NodeRecord } from "../CanvasStore"
import type { RunContext } from "./presentation"

export interface RunContextCacheOptions {
  client: Client
  queries: QueryClient
  /** Read dynamically because a new project created via first drop assigns `store.projectId` in place without remounting Stage. */
  projectId(): string | null
  tools(): ReturnType<CanvasStore["tools"]["get"]>
  invalidate(): void
}

export interface RunContextCache {
  contextOf(view: NodeRecord): RunContext | undefined
  refreshMachines(): void
  destroy(): void
}

const RETRY_DELAY_MS = 1000

export function createRunContextCache(o: RunContextCacheOptions): RunContextCache {
  const { client, queries, projectId, tools, invalidate } = o
  let stopped = false
  const retryTimers = new Set<ReturnType<typeof setTimeout>>()

  // Each run's full read asked once per observed status; asked again if it fails or the run advances (e2e 44012485586).
  const asked = new Map<number, string>()
  const merged = new WeakMap<object, { full: object; run: NonNullable<NodeRecord["run"]> }>()
  const contexts = new WeakMap<object, { pid: string | null; machines: unknown; full: unknown; tools: unknown; value: RunContext | undefined }>()

  const machinesKey = machinesQuery(client).queryKey
  let cachedMachines = queries.getQueryData<MachineList>(machinesKey)
  const cachedRuns = new Map<number, Run | undefined>()
  let seededProjectId: string | null = null

  const syncProject = (pid: string | null) => {
    if (pid === seededProjectId) return
    seededProjectId = pid
    asked.clear()
    cachedRuns.clear()
    if (!pid) return
    for (const query of queries.getQueryCache().findAll({ queryKey: ["project-run", pid] })) {
      const key = query.queryKey
      if (key[3] === "full" && key[4] === 0 && typeof key[2] === "number") {
        cachedRuns.set(key[2], query.state.data as Run | undefined)
      }
    }
  }
  syncProject(projectId())

  const scheduleRetry = () => {
    if (stopped) return
    const timer = setTimeout(() => {
      retryTimers.delete(timer)
      if (!stopped) invalidate()
    }, RETRY_DELAY_MS)
    retryTimers.add(timer)
  }

  const computeFresh = (
    view: NodeRecord,
    pid: string | null,
    machinesData: MachineList | undefined,
    full: Run | undefined,
    toolsData: ReturnType<CanvasStore["tools"]["get"]>,
  ): RunContext | undefined => {
    const machines = machinesData?.machines ?? []
    let run = view.run
    const rendering = view.asset?.standing === "making" || view.ui.queued || isRenderAsked(view) || Boolean(glimpseOf(view))
    if (run && pid && rendering) {
      // Only borrow the request from the full read; the live run's queue position & stage always win.
      if (full) {
        const held = merged.get(run)
        if (held?.full === full) run = held.run
        else {
          const live = run
          run = { ...live, request: full.request }
          merged.set(live, { full, run })
        }
      } else if (asked.get(run.number) !== run.status) {
        asked.set(run.number, run.status)
        const number = run.number
        const query = runFullQuery(client, pid, number, 0)
        void queries.ensureQueryData(query).then(
          (data) => {
            if (stopped || projectId() !== pid) return
            cachedRuns.set(number, data)
            invalidate()
          },
          () => {
            if (projectId() === pid) asked.delete(number)
            scheduleRetry()
          },
        )
      }
    }
    const machine = run?.machine ? machines.find((m) => m.name === run.machine) : undefined
    const on = run ? waitsOnOf(ownActivity(machine, pid), run) : undefined
    const tool = view.asset?.tool ? toolsData.get(view.asset.tool) : undefined
    const installing = run ? undefined : installingOf(machines, tool?.installs ?? tool?.package, pid)
    const rewriter = run || !view.ui.rewriting ? undefined : rewriterOf(machines, pid)
    return run || installing || rewriter
      ? { run, machine, on, installing: installing?.operation, installingOn: installing?.machine, rewriter }
      : undefined
  }

  const unsubscribe = queries.getQueryCache().subscribe((event) => {
    const key = event.query.queryKey
    if (key[0] === "machines") {
      if (event.type === "updated" || event.type === "removed") {
        cachedMachines = queries.getQueryData<MachineList>(machinesKey)
        if (event.type === "updated" && event.action.type === "success") invalidate()
      }
      return
    }
    const pid = projectId()
    if (!pid) return
    syncProject(pid)
    if (key[0] === "project-run" && key[1] === pid && key[3] === "full" && key[4] === 0 && typeof key[2] === "number") {
      if (event.type === "removed") {
        cachedRuns.delete(key[2])
      } else if (event.type === "updated") {
        cachedRuns.set(key[2], event.query.state.data as Run | undefined)
        if (event.action.type === "success") invalidate()
      }
      return
    }
    if (event.type === "updated" && event.action.type === "success" && key[0] === "project-run" && key[1] === pid) {
      invalidate()
    }
  })

  return {
    contextOf(view: NodeRecord): RunContext | undefined {
      const pid = projectId()
      syncProject(pid)
      const machinesData = cachedMachines
      const fullData = view.run && pid ? cachedRuns.get(view.run.number) : undefined
      const toolsData = tools()
      const held = contexts.get(view)
      if (held && held.pid === pid && held.machines === machinesData && held.full === fullData && held.tools === toolsData) return held.value
      const value = computeFresh(view, pid, machinesData, fullData, toolsData)
      contexts.set(view, { pid, machines: machinesData, full: fullData, tools: toolsData, value })
      return value
    },
    refreshMachines() {
      cachedMachines = queries.getQueryData<MachineList>(machinesKey)
    },
    destroy() {
      stopped = true
      unsubscribe()
      for (const timer of retryTimers) clearTimeout(timer)
      retryTimers.clear()
    },
  }
}
