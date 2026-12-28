import { useQuery } from "@tanstack/react-query"
import { machinesQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import type { ClientRun, Machine, Operation, OperationKind, Readied, Run } from "../../api/calcifer"
import { incompleteFraction, leftWords, percentOf, shown, span } from "../format"
import { byteProgress, rateWords, runName as runLabel, settled, size, stageLine, target } from "../runs/words"
import { endingWords, fetchesToStart, holdWords } from "./words"

/** One thing a machine is doing, or Calcifer with it: an operation (`KINDS`), a run, a run of another project or of the open one while it's
 *  locked (`own`; its state alone), a locked project's run (`locked`: Calcifer says nothing more of it, cl-1130), a run another computer
 *  sent (`client`, as the machine says it, cl-1193), what holds it up with no job (`hold`: an SSH session, a keepalive), or the machine
 *  coming up. */
export type Doing =
  | { kind: "operation"; key: string; operation: Operation }
  | { kind: "run"; key: string; run: Run; on?: Operation; gpus?: number[] }
  | { kind: "other"; key: string; state: string; own?: boolean; locked?: boolean; gpus?: number[] }
  | { kind: "client"; key: string; other: ClientRun }
  | { kind: "hold"; key: string; words: string }
  | { kind: "boot"; key: string; name: string; words: string }

/** Whether `machine` has more than one GPU. */
export const isMultiGpu = (machine: Machine | undefined): boolean => (machine?.status?.gpus?.length ?? 0) > 1

/** Deduplicated, ascending non-negative physical GPU indices. */
export function normalizeGpus(gpus: readonly number[] | null | undefined): number[] {
  if (!gpus?.length) return []
  return [...new Set(gpus)].filter((index) => Number.isInteger(index) && index >= 0).sort((a, b) => a - b)
}

/** Concise label for the GPU(s) a load, inference run, or GPU queue lane occupies:
 *  `[0]` -> `GPU 0`, `[0, 1]` -> `GPU 0–1`, `[0, 1, 2, 3]` -> `GPU 0–3`, `[0, 2]` -> `GPU 0, 2`.
 *  Shown on both single-GPU and multi-GPU machines whenever GPUs are assigned (Owner decision 2026-12-23). */
export function gpuLabel(gpus: readonly number[] | null | undefined, show = true): string | undefined {
  if (!show) return undefined
  const sorted = normalizeGpus(gpus)
  if (!sorted.length) return undefined
  if (sorted.length === 1) return `GPU ${sorted[0]}`
  const ranges: string[] = []
  let start = sorted[0]
  let end = sorted[0]
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i] === end + 1) {
      end = sorted[i]
    } else {
      ranges.push(start === end ? `${start}` : `${start}\u2013${end}`)
      start = sorted[i]
      end = sorted[i]
    }
  }
  ranges.push(start === end ? `${start}` : `${start}\u2013${end}`)
  return `GPU ${ranges.join(", ")}`
}

/** Sorted physical GPU indices reported by `machine` (excluding out-of-service GPUs when `healthyOnly` is true). */
export function machineGpuIndices(machine: Machine | undefined, healthyOnly = false): number[] {
  const statusGpus = machine?.status?.gpus
  if (statusGpus) {
    return normalizeGpus(
      (healthyOnly ? statusGpus.filter((gpu) => !gpu.out_of_service) : statusGpus).map((gpu) => gpu.index),
    )
  }
  const rental = machine?.rental
  if (rental && rental.gpus > 0 && rental.accelerator.toLowerCase() !== "cpu") {
    return Array.from({ length: rental.gpus }, (_, index) => index)
  }
  return []
}

/** Effective physical GPU indices for a run or client job. Trusts explicit `gpus` whenever provided
 *  (active runs or GPU-pinned queued runs), and only infers the machine's full GPU set when an active
 *  run reports `width === machineGpus.length` on an older node that omitted explicit indices. */
export function resolvedRunGpus(
  gpus: readonly number[] | null | undefined,
  width: number | null | undefined,
  active: boolean,
  machine: Machine | undefined,
): number[] {
  const explicit = normalizeGpus(gpus)
  if (explicit.length) return explicit
  if (!active || !width || width <= 0) return []
  const healthy = machineGpuIndices(machine, true)
  if (healthy.length > 0 && width === healthy.length) return healthy
  const all = machineGpuIndices(machine, false)
  if (all.length > 0 && width === all.length) return all
  return []
}

/** Effective physical GPU indices occupied by (or explicitly pinned to) a `Doing` item on `machine`. */
export function doingGpus(doing: Doing, machine: Machine | undefined): number[] {
  if (doing.kind === "run") {
    if (doing.run.status === "canceled") return []
    return resolvedRunGpus(doing.gpus, doing.run.gpu_width, working(doing.run, doing.on), machine)
  }
  if (doing.kind === "other") {
    return normalizeGpus(doing.gpus)
  }
  if (doing.kind === "client") {
    return resolvedRunGpus(doing.other.gpus, doing.other.width, Boolean(doing.other.running), machine)
  }
  return []
}

/** One GPU-segmented section of a machine's dropdown or queue (`GPU 0`, `GPU 1`, `GPU 0–1`, or general `Queue`). */
export interface GpuSegment<T> {
  key: string
  kind: "gpu" | "general"
  label: string
  detail?: string
  gpus: number[]
  items: T[]
  idle: boolean
}

/** Segments a machine's activity or queue items by physical GPU placement (Owner decision 2026-12-23):
 *  - Multi-GPU combined jobs (e.g. `[0, 1]`) form one combined lane (`GPU 0–1`) that consumes those GPUs.
 *  - Remaining GPUs on a multi-GPU machine each get a per-GPU lane (`GPU 0`, `GPU 1`, ...); when at least
 *    one GPU is active, unoccupied healthy GPUs are emitted with `idle: true` so free capacity is visible at a glance.
 *  - Non-GPU-specific items (downloads, installs, holds, boots, unassigned queued runs) go into a separate `Queue` lane.
 *  - When `items` is empty, returns `[]` so idle machines keep their clean empty state. */
export function segmentByGpu<T>(
  machine: Machine | undefined,
  items: readonly T[],
  gpusOf: (item: T) => readonly number[] | null | undefined,
): GpuSegment<T>[] {
  if (!items.length) return []

  const grouped = new Map<string, { gpus: number[]; items: T[] }>()
  const general: T[] = []

  for (const item of items) {
    const gpus = normalizeGpus(gpusOf(item))
    if (!gpus.length) {
      general.push(item)
      continue
    }
    const key = gpus.join(",")
    const existing = grouped.get(key)
    if (existing) existing.items.push(item)
    else grouped.set(key, { gpus, items: [item] })
  }

  const statusGpus = machine?.status?.gpus ?? []
  const healthyIndices = machineGpuIndices(machine, true)
  const gpuNames = new Map(statusGpus.map((gpu) => [gpu.index, gpu.name]))
  const distinctModels = new Set(statusGpus.map((gpu) => gpu.name).filter(Boolean))
  const heterogeneous = distinctModels.size > 1

  const coveredByCombined = new Set<number>()
  for (const { gpus } of grouped.values()) {
    if (gpus.length > 1) {
      for (const index of gpus) coveredByCombined.add(index)
    }
  }

  const gpuSegments: GpuSegment<T>[] = []
  const hasAnyGpuActivity = grouped.size > 0
  const multiGpu = healthyIndices.length > 1 || statusGpus.length > 1

  for (const [key, entry] of grouped) {
    const label = gpuLabel(entry.gpus) ?? `GPU ${key}`
    const detail =
      entry.gpus.length > 1
        ? `${entry.gpus.length} GPUs`
        : heterogeneous
          ? gpuNames.get(entry.gpus[0])
          : undefined
    gpuSegments.push({
      key: `gpu:${key}`,
      kind: "gpu",
      label,
      ...(detail ? { detail } : {}),
      gpus: entry.gpus,
      items: entry.items,
      idle: false,
    })
  }

  if (multiGpu && hasAnyGpuActivity) {
    for (const index of healthyIndices) {
      const singleKey = String(index)
      if (grouped.has(singleKey) || coveredByCombined.has(index)) continue
      const detail = heterogeneous ? gpuNames.get(index) : undefined
      gpuSegments.push({
        key: `gpu:${singleKey}`,
        kind: "gpu",
        label: `GPU ${index}`,
        ...(detail ? { detail } : {}),
        gpus: [index],
        items: [],
        idle: true,
      })
    }
  }

  gpuSegments.sort((a, b) => a.gpus[0] - b.gpus[0] || b.gpus.length - a.gpus.length)

  const out: GpuSegment<T>[] = [...gpuSegments]
  if (general.length) {
    out.push({
      key: "general",
      kind: "general",
      label: "Queue",
      gpus: [],
      items: general,
      idle: false,
    })
  }
  return out
}

/** A package as a box says it: this computer's own without its `local/`, the Hub's own without its `_/`. */
export const packageWords = (pkg: string) => shown(pkg).replace(/^local\//, "")

/** Every kind of operation in its row (cl-1761): its mark, its word, and what it's called to one who may not know what it's about. A kind
 *  that `OperationKind` gets has none until it's here, which the compiler says. */
export const KINDS: Record<OperationKind, { mark: "download" | "upload" | "install" | "work"; word: string; nameless: string }> = {
  download: { mark: "download", word: "Download", nameless: "A model" },
  install: { mark: "install", word: "Install", nameless: "A package" },
  result: { mark: "download", word: "Result", nameless: "Another project's result" },
  send: { mark: "upload", word: "Upload", nameless: "Another project's files" },
  encrypt: { mark: "install", word: "Encrypting", nameless: "A project" },
  decrypt: { mark: "install", word: "Decrypting", nameless: "A project" },
  sync: { mark: "upload", word: "Syncing", nameless: "A project" },
  publish: { mark: "upload", word: "Publishing", nameless: "A package" },
  update: { mark: "install", word: "Update", nameless: "Cozy" },
  remove: { mark: "install", word: "Removed", nameless: "A model" },
  clear: { mark: "install", word: "Cleared", nameless: "Old results and caches" },
  import: { mark: "download", word: "File", nameless: "Another project's file" },
  dataset_pull: { mark: "download", word: "Dataset", nameless: "A dataset" },
  dataset_push: { mark: "upload", word: "Dataset", nameless: "A dataset" },
  edit: { mark: "work", word: "Video", nameless: "Another project's video" },
  other: { mark: "install", word: "Working", nameless: "This machine" },
}

/** An operation's name, computed once by Calcifer (`operation.display_label`); a result's, its box's where the open project has it. */
export const operationName = (operation: Operation, boxes?: Map<number, string>) => {
  if (operation.kind === "result") return boxes?.get(operation.runs[0]) ?? operation.names[0] ?? KINDS.result.nameless
  return operation.display_label || (operation.kind === "download" || operation.kind === "remove" ? operation.subject : packageWords(operation.subject)) || KINDS[operation.kind].nameless
}

const sentence = (text: string) => text.charAt(0).toUpperCase() + text.slice(1)

/** How far an operation is and whom it's for, its row's line under its name; empty: there's no more to say. */
export function operationWords(operation: Operation): string {
  const { kind } = operation
  // One that's asked for by itself is for nobody else.
  const whom = operation.project || operation.unnamed ? ` · for ${waitersWords(operation)}` : ""
  // What no run waits for, as this computer's libraries, says what it's for.
  if (kind === "download" && (whom || operation.runs.length)) return fetchedWords(operation) + whom
  if (kind === "install") return sentence(operation.stage || "installing") + whom
  const share = operation.share == null ? "" : [`${percentOf(operation.share)}%`, operation.eta_s ? leftWords(operation.eta_s) : ""].filter(Boolean).join(" · ")
  const moved = share || (operation.bytes_total || operation.bytes_done ? fetchedWords(operation) : "")
  return [moved, sentence(operation.stage ?? ""), kind === "send" && operation.subject ? "ahead of your render" : ""].filter(Boolean).join(" · ")
}

/** An active speculative preload (`PUT /v1/prepare`): shown in the machine card dropdown
 *  without counting as an active user run or extending the rental's idle timer. */
export interface SpeculativePreload {
  key: string
  label: string
  subject: string
  stage: string
  bytesDone: number
  bytesTotal: number
  bytesPerS?: number | null
  etaS?: number | null
  bytesHere?: number
  reason?: string
  names?: string[]
  gpus?: number[]
}

const ACTIVE_SPECULATIVE_STAGES = new Set(["planning", "installing", "downloading", "staging", "loading"])

function isActiveSpeculativeAhead(item: Readied): boolean {
  if (!item.speculative) return false
  const stage = item.readiness?.stage
  if (stage) return ACTIVE_SPECULATIVE_STAGES.has(stage)
  return item.state === "queued" || item.state === "preparing" || item.state === "running"
}

export const waits = (run: Run) => run.status === "queued" || run.machine_state === "queued"

/** What a machine does that `project`'s views see, and Calcifer with it: what it installs and downloads, whichever runs wait on it (cl-1205, cl-1218), naming
 *  this computer's own runs and that project's (another project's it only counts, and one naming another shown project's isn't here). */
export const ownActivity = (machine: Machine | undefined, project: string | null | undefined) =>
  [...(machine?.operations ?? []), ...(machine?.status?.activity ?? [])].filter((operation) => !operation.project || operation.project === project)

/** `machine` with the `files` this page is sending, if it's this computer's (cl-1761): Calcifer doesn't know of them, and they're no other's. */
export const withFiles = (machine: Machine, files: readonly Operation[]): Machine =>
  machine.kind === "local" && files.length ? { ...machine, operations: [...(machine.operations ?? []), ...files] } : machine

/** Active (user-initiated / non-speculative) installs and downloads visible to `project`. */
export const activeActivity = (machine: Machine | undefined, project: string | null | undefined) =>
  ownActivity(machine, project).filter((operation) => !operation.speculative)

/** Active speculative preloads on `machine` (e.g. Qwen-4 auto-prefetch or draft guesses), deduplicated between `status.ahead`
 *  and speculative `status.activity` entries. Never counts as user activity against the idle timer. */
export function speculativeOf(machine: Machine | undefined, project: string | null | undefined, locked = false): SpeculativePreload[] {
  if (!machine?.status || machine.state === "ended") return []
  const speculativeOps = ownActivity(machine, locked ? null : project).filter((operation) => Boolean(operation.speculative))
  const aheadItems = (machine.status.ahead ?? []).filter(isActiveSpeculativeAhead)
  const matchedOps = new Set<string>()
  const out: SpeculativePreload[] = []

  for (const item of aheadItems) {
    const stage = item.readiness?.stage || "preparing"
    const model = item.model || ""
    const op = speculativeOps.find((candidate) => {
      if (matchedOps.has(candidate.id)) return false
      if (model && candidate.subject.toLowerCase() === model.toLowerCase()) return true
      if (stage === "downloading" && candidate.kind === "download" && !model) return true
      if (stage === "installing" && candidate.kind === "install") return true
      return false
    })
    if (op) matchedOps.add(op.id)
    const subject = op?.subject || model || item.display_label || item.label || ""
    const kind: "download" | "install" = op?.kind === "install" || stage === "installing" ? "install" : "download"
    const label =
      op?.display_label ||
      item.display_label ||
      item.label ||
      op?.label ||
      (op ? operationName(op) : subject ? (kind === "download" ? subject : packageWords(subject)) : "Model")
    const bytesDone = op ? op.bytes_done : (item.readiness?.done ?? 0)
    const bytesTotal = op ? op.bytes_total : (item.readiness?.total ?? 0)
    out.push({
      key: item.id,
      label,
      subject,
      stage: op && stage === "preparing" ? (op.kind === "install" ? "installing" : "downloading") : stage,
      bytesDone,
      bytesTotal,
      bytesPerS: op?.bytes_per_s,
      etaS: op?.eta_s,
      bytesHere: op?.bytes_here,
      reason: item.readiness?.reason || undefined,
      names: op?.names?.length ? op.names : undefined,
      gpus: item.readiness?.gpus?.length ? item.readiness.gpus : undefined,
    })
  }

  for (const op of speculativeOps) {
    if (matchedOps.has(op.id)) continue
    const kind: "download" | "install" = op.kind === "install" ? "install" : "download"
    const label = op.display_label || op.label || operationName(op)
    out.push({
      key: op.id,
      label,
      subject: op.subject,
      stage: kind === "install" ? "installing" : "downloading",
      bytesDone: op.bytes_done,
      bytesTotal: op.bytes_total,
      bytesPerS: op.bytes_per_s,
      etaS: op.eta_s,
      bytesHere: op.bytes_here,
      names: op.names?.length ? op.names : undefined,
    })
  }

  return out
}

export const speculativeFraction = (item: SpeculativePreload) => incompleteFraction(item.bytesDone, item.bytesTotal)

export function speculativePercent(item: SpeculativePreload): number | undefined {
  if (!item.bytesTotal || item.bytesTotal <= 0) return undefined
  return Math.min(99, Math.max(0, Math.round((item.bytesDone / item.bytesTotal) * 100)))
}

/** Detail line for a speculative preload row in the machine card dropdown or queue. */
export function speculativeWords(item: SpeculativePreload): string {
  const parts: string[] = []
  const pct = speculativePercent(item)
  if (item.stage === "downloading") {
    if (item.bytesTotal > 0) {
      if (pct !== undefined) parts.push(`${pct}%`)
      parts.push(byteProgress(item.bytesDone, item.bytesTotal))
    } else if (item.bytesDone > 0) {
      parts.push(`${size(item.bytesDone)} downloaded`)
    } else {
      parts.push("Downloading")
    }
    if (item.bytesPerS) parts.push(rateWords(item.bytesPerS))
    if (item.etaS != null) parts.push(leftWords(item.etaS))
  } else if (item.stage === "staging") {
    parts.push(pct !== undefined ? `Staging in RAM (${pct}%)` : "Staging in RAM")
    if (item.bytesTotal > 0) parts.push(byteProgress(item.bytesDone, item.bytesTotal))
  } else if (item.stage === "loading") {
    const named = item.label && item.label !== "Model" ? item.label : ""
    parts.push(
      item.reason && /ram/i.test(item.reason)
        ? (named ? `Preparing ${named} in RAM` : "Preparing in RAM")
        : (named ? `Loading ${named} onto GPU` : "Loading onto GPU"),
    )
  } else if (item.stage === "installing") {
    parts.push("Installing")
  } else if (item.stage === "planning") {
    parts.push("Planning")
  } else {
    parts.push("Preparing")
  }
  if (item.names?.length) parts.push(`for ${item.names.join(", ")}`)
  return parts.join(" · ")
}

/** Compact single-line summary for machine cards and tooltips. */
export function speculativeSummary(item: SpeculativePreload): string {
  const pct = speculativePercent(item)
  const detail =
    item.stage === "downloading"
      ? pct !== undefined
        ? `${pct}%`
        : "downloading"
      : item.stage === "staging"
        ? pct !== undefined
          ? `staging in RAM, ${pct}%`
          : "staging in RAM"
        : item.stage === "loading"
          ? item.reason && /ram/i.test(item.reason)
            ? "preparing in RAM"
            : "loading onto GPU"
          : item.stage
  return `Preloading ${item.label} (${detail})`
}

/** The downloads and installs `run` waits on there, as its progress names them, installs first (cl-1205, cl-1218; Paul, 11-17: "it
 *  should show the download occurring, and then it should also show the 3 jobs that are like 'waiting for download...'"): each its
 *  machine's one, shown once. */
export const waitedOf = (activity: Operation[], run: Run) => {
  const ids = run.progress?.waiting_on ?? []
  const named = ids.length ? activity.filter((operation) => ids.includes(operation.id) && (operation.project ?? null) === (run.project_id ?? null)) : []
  return named.sort((a, b) => Number(a.kind === "download") - Number(b.kind === "download"))
}

/** What `run` waits on there: its install (the one it builds or waits for) before its downloads. A project's operations name its runs
 *  by its own numbers, this computer's by its own. */
export const waitsOnOf = (activity: Operation[], run: Run) => {
  const its = activity.filter((operation) => (operation.project ?? null) === (run.project_id ?? null))
  return its.find((operation) => operation.kind === "install" && operation.runs.includes(run.number)) ?? waitedOf(its, run)[0]
}

/** Whether `run` is a job of this computer's own that only brings the model or package `on`: that has a row, which says all of it. */
export const onlyBrings = (run: Run, on: Operation | undefined) => run.kind === "warm" && !run.project_id && on !== undefined && !run.cancel_requested

/** What a run waiting on `on` names and leads to: that install alone, else every download its progress names. */
export const namedOf = (activity: Operation[], run: Run, on: Operation | undefined): Operation[] =>
  !on ? [] : on.kind === "install" ? [on] : waitedOf(activity, run).filter((operation) => operation.kind === "download")

/** A run waiting on these, in words: `Waiting for MiniMax H3 to download`, `Waiting for MiniMax H3 and Qwen3 VL to download`,
 *  `Waiting for sdxl to install`. */
export function waitingWords(on: Operation[]): string {
  const names = on.map((operation) => operationName(operation))
  const listed = names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}` : (names[0] ?? "")
  return `Waiting for ${listed} to ${on[0]?.kind === "install" ? "install" : "download"}`
}

/** A box or a take waiting on its machine's install or download says only that, never how far it is: that is the machine's, shown
 *  once there (cl-1205, cl-1218). */
export const boxWaitWords = (kind: string) => (kind === "install" ? "Waiting for install" : "Waiting for download")

/** A download's or an install's row, by its id, in a list that shows it: what a run waiting on it links to (`#install-…`). */
export const anchorOf = (id: string) => id.replace(/[^\w-]+/g, "-")

/** The row of download or install `id` in the list or segmented group holding `from`, scrolled to and lit a moment: where a waiting run's words lead. */
export function showRow(from: HTMLElement, id: string) {
  const scope = from.closest(".gpu-segments, .activity, .sect, ul")
  const row = scope?.querySelector<HTMLElement>(`[data-operation="${CSS.escape(id)}"]`)
  if (!row) return
  row.scrollIntoView({ block: "nearest" })
  row.classList.remove("lit")
  void row.offsetWidth
  row.classList.add("lit")
  setTimeout(() => row.classList.remove("lit"), 1400)
}

/** Who waits on it, as this reader may say (cl-1205): its runs by name, then how many it can't name (another project's, another
 *  client's): `run KEY-1`, `runs KEY-1, KEY-2 and 1 job more`, `3 jobs`. What it fetches is the machine's, shown to every reader. */
export function waitersWords(operation: Operation): string {
  const named = operation.names?.length ? operation.names : operation.runs.map(String)
  const others = operation.unnamed ?? 0
  const jobs = (n: number) => `${n} job${n === 1 ? "" : "s"}`
  if (!named.length) return jobs(others)
  // This computer's own jobs go by what they're of, a project's runs by their numbers.
  const runs = operation.project ? `${named.length === 1 ? "run" : "runs"} ${named.join(", ")}` : named.join(", ")
  return others ? `${runs} and ${jobs(others)} more` : runs
}

/** What a download fetches, for its row's title: its repository, release and components. */
export const fetchesWords = (operation: Operation) =>
  [operation.subject, operation.release, operation.components?.join(", ")].filter(Boolean).join(" · ")

/** Its own work under way: begun, waiting on nothing. */
export const working = (run: Run, on?: Operation) => run.started_at_ms != null && !waits(run) && !on

/** What a machine is doing now, as its status says, kept by the machines' stream: each install and download once, however many runs wait
 *  on it, then its runs, those going first. `project`'s runs and this computer's own by name; another project's by its state alone, and
 *  `project`'s too while it's `locked` (cl-1099), whose installs and downloads aren't shown. */
export function doingOf(machine: Machine, project: string | null, locked = false): Doing[] {
  const activity = activeActivity(machine, locked ? null : project)
  const booting: Doing[] =
    machine.state === "booting"
      ? [{ kind: "boot", key: "boot", name: "Starting up", words: fetchesToStart(machine) ? "" : (machine.boot ?? "booting") }]
      : machine.state === "ending" && machine.kind === "rental"
        ? [{ kind: "boot", key: "end", name: "Ending", words: endingWords(machine) }]
        : []
  const operations: Doing[] = [...activity]
    .sort((a, b) => Number(a.kind === "download") - Number(b.kind === "download"))
    .map((operation) => ({ kind: "operation", key: operation.id, operation }))
  const runs: Doing[] = (machine.status?.runs ?? []).flatMap(({ id = "", state, run, locked: sealed, gpus }, at): Doing[] => {
    const activeGpus = gpus?.length ? gpus : undefined
    if (sealed) return [{ kind: "other", key: `locked ${at}`, state, locked: true, gpus: activeGpus }]
    if (!run) return []
    if (run.project_id && (run.project_id !== project || locked)) return [{ kind: "other", key: id, state, own: run.project_id === project, gpus: activeGpus }]
    return [{ kind: "run", key: `run ${run.project_id ?? ""} ${run.number}`, run, on: waitsOnOf(activity, run), gpus: activeGpus }]
  })
  const going = (doing: Doing) => Number(doing.kind === "run" ? !working(doing.run, doing.on) : doing.kind === "other" && doing.state !== "running")
  const clients: Doing[] = [...(machine.status?.others ?? [])]
    .sort((a, b) => Number(Boolean(b.running)) - Number(Boolean(a.running)))
    .map((other, at) => ({ kind: "client", key: `client ${at}`, other }))
  const holds: Doing[] = holdWords(machine, Date.now()).map((words) => ({ kind: "hold", key: `hold ${words}`, words }))
  return [...booting, ...operations, ...runs.sort((a, b) => going(a) - going(b)), ...clients, ...holds]
}

/** Whether a machine works for `project` now, or the project prefers it (`chosen`): a run, an install or a download of it is that
 *  project's (Paul, 11-17: "machines that are working on our current project (the project I have opened) should be to the left and
 *  more visible (next to local)"). */
export function forProject(machine: Machine, project: string | null, chosen: string[]): boolean {
  if (chosen.includes(machine.name)) return true
  if (!project) return false
  return (machine.status?.runs ?? []).some((held) => held.run?.project_id === project) || (machine.status?.activity ?? []).some((operation) => !operation.speculative && operation.project === project)
}

/** The machines in Paul's order (11-17): `local`, then those working for the open project, then every other one of the account (other
 *  projects' runs, other computers', idle), with a deterministic name tie-breaker so machines never swap spots while booting or on SSE updates. */
export function byRelation(project: string | null, chosen: string[]) {
  const rank = (machine: Machine) => (machine.kind === "local" ? 0 : forProject(machine, project, chosen) ? 1 : 2)
  return (a: Machine, b: Machine) => rank(a) - rank(b) || a.name.localeCompare(b.name)
}

/** Another computer's run by what it runs (cl-1193): its function, or that it's an encrypted project's, which says nothing more. */
export const clientFunction = (other: ClientRun) => (other.function ? shown(other.function) : "An encrypted project's run")

/** Who sent it: the computer as it names itself. */
export const clientFrom = (other: ClientRun) => `From ${other.client || "another computer"}`

/** How far another computer's run is, as its machine says it: `Rendering, step 7 of 30 · 2m 10s`, its weights still to come, `Queued`. */
export function clientWords(other: ClientRun, now: number): string {
  if (!other.running) {
    if (!other.bytes_left) return "Queued"
    const models = other.display_label || (other.models ?? []).join(", ")
    return `Waiting for ${size(other.bytes_left)}${models ? ` of ${models}` : ""} to download`
  }
  const model = other.display_label || (other.models?.length ? other.models.join(", ") : undefined)
  const said = other.stage || other.steps ? stageLine({ stage: other.stage ?? "", completed: other.step, total: other.steps, bytes_done: 0, bytes_total: 0, step_ms: 0, step_steady_ms: 0, at_ms: 0 }, model) : "Running"
  return other.started_at_ms ? `${said} · ${span((now - other.started_at_ms) / 1000)}` : said
}

/** How far its steps are, for a bar; none before it says. */
export const clientFraction = (other: ClientRun) => (other.running && other.steps ? incompleteFraction(other.step, other.steps) : undefined)

/** What a run's row is called: its box, where the open project has it, else Calcifer's `display_label`, else what it runs. */
export const runName = (run: Run, boxes: Map<number, string>) => {
  const box = run.project_id ? boxes.get(run.number) : undefined
  if (box) return box
  return run.display_label || target(run)
}

/** One unsettled run that this client can cancel via Calcifer's run cancel API. */
export type CancelTarget =
  | { key: string; project: string; run: string | number; label: string }
  | { key: string; project: null; run: string; label: string }

/** Cancel target for a single unsettled run row; `null` once settled or lacking an address. */
export function runCancelTarget(run: Run): CancelTarget | null {
  if (settled(run)) return null
  const label = run.project_id ? `run ${runLabel(run)}` : target(run)
  if (run.project_id) {
    return { key: run.id || `${run.project_id}:${run.number}`, project: run.project_id, run: run.id || run.number, label }
  }
  if (!run.id) return null
  return { key: run.id, project: null, run: run.id, label }
}

/** Unsettled runs owned by `operation` that this client can cancel via Calcifer's run cancel API. */
export function operationCancelTargets(operation: Operation, doing: Doing[]): CancelTarget[] {
  // A result's run has ended.
  if (!operation.runs.length || (operation.kind !== "download" && operation.kind !== "install")) return []
  const targets: CancelTarget[] = []
  const seen = new Set<string>()
  const opProject = operation.project ?? null
  for (const item of doing) {
    if (item.kind !== "run") continue
    const { run } = item
    if ((run.project_id ?? null) !== opProject) continue
    if (!operation.runs.includes(run.number)) continue
    const cancel = runCancelTarget(run)
    if (!cancel || seen.has(cancel.key)) continue
    seen.add(cancel.key)
    targets.push(cancel)
  }
  if (opProject) {
    for (let i = 0; i < operation.runs.length; i++) {
      const number = operation.runs[i]
      const matched = doing.some(
        (item) => item.kind === "run" && item.run.project_id === opProject && item.run.number === number,
      )
      if (matched) continue
      const key = `${opProject}:${number}`
      if (seen.has(key)) continue
      seen.add(key)
      const name = operation.names[i] || String(number)
      targets.push({ key, project: opProject, run: number, label: `run ${name}` })
    }
  }
  return targets
}

/** Whether `cancelTarget` is already canceling, either optimistically or as confirmed on its run row. */
export function isTargetCanceling(cancelTarget: CancelTarget, doing: Doing[], cancelingKeys: ReadonlySet<string>): boolean {
  if (cancelingKeys.has(cancelTarget.key)) return true
  for (const item of doing) {
    if (item.kind !== "run") continue
    const candidate = runCancelTarget(item.run)
    if (candidate && candidate.key === cancelTarget.key) return Boolean(item.run.cancel_requested)
  }
  return false
}

/** How far a download is, as the run face says it (cl-1074): `6.6GB of 9.4GB · 29MB/s · 3 min left · 8.8GB already here`. */
export function fetchedWords(operation: Operation): string {
  const parts = [operation.bytes_total ? byteProgress(operation.bytes_done, operation.bytes_total) : size(operation.bytes_done)]
  if (operation.bytes_per_s) parts.push(rateWords(operation.bytes_per_s))
  if (operation.eta_s != null) parts.push(leftWords(operation.eta_s))
  if (operation.bytes_here) parts.push(`${size(operation.bytes_here)} already on this machine`)
  return parts.join(" · ")
}

export const fractionOf = (operation: Operation) => operation.share != null ? incompleteFraction(operation.share, 1) : incompleteFraction(operation.bytes_done, operation.bytes_total)

/** What `run` waits on, kept by the machines' stream: a box says it while it waits. */
export function useWaitsOn(run: Run | undefined): Operation | undefined {
  const { client } = useConnection()
  const { data } = useQuery({
    ...machinesQuery(client),
    select: (list) => (run ? waitsOnOf(ownActivity(list.machines.find((machine) => machine.name === run.machine), run.project_id), run) : undefined),
  })
  return data
}

/** Package `pkg` installing on a machine for a job this reader can name (its project's, or this computer's own): the install, and
 *  where. One only other projects' jobs wait on is the machine's to show, and no reason for this project's box to wait. */
export function installingOf(machines: Machine[], pkg: string | undefined, project: string | null | undefined): Installing | undefined {
  if (!pkg) return undefined
  for (const machine of machines) {
    const operation = ownActivity(machine, project).find((one) => one.kind === "install" && one.subject === pkg && one.names.length > 0)
    if (operation) return { machine: machine.name, operation }
  }
  return undefined
}

/** The model of the prompt rewriter that a rewrite of `project` waits for, coming to its machine. */
export function rewriterOf(machines: Machine[], project: string | null | undefined): Installing | undefined {
  for (const machine of machines) {
    const activity = ownActivity(machine, project)
    for (const { run } of machine.status?.runs ?? []) {
      if (!run?.project_id || run.project_id !== project || !/(^|\/)prompt-enhancer\//.test(run.target)) continue
      const operation = waitedOf(activity, run).find((one) => one.kind === "download")
      if (operation) return { machine: machine.name, operation }
    }
  }
  return undefined
}

export interface Installing {
  machine: string
  operation: Operation
}

/** The same, for a box whose prompt is being rewritten: nobody chose that model, so the box names it (cl-1754). */
export function useRewriter(rewriting: boolean, project: string | null): Installing | undefined {
  const { client } = useConnection()
  const { data } = useQuery({
    ...machinesQuery(client),
    select: (list) => (rewriting ? rewriterOf(list.machines, project) : undefined),
  })
  return data
}

/** Package `pkg` installing on any machine: a box whose render waits for it before its run is sent says so. */
export function useInstalling(pkg: string | undefined, project: string | null): Installing | undefined {
  const { client } = useConnection()
  const { data } = useQuery({
    ...machinesQuery(client),
    select: (list) => installingOf(list.machines, pkg, project),
  })
  return data
}
