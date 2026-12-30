import { useQuery } from "@tanstack/react-query"
import { useCallback, useEffect, useRef, useState } from "react"
import { Link, useLocation } from "react-router-dom"
import type { ClientRun, LiveRun, Machine, MachineStatus, Operation, Run } from "../../api/calcifer"
import { moving } from "../../api/moving"
import { projectQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import { useProjectId, useProjectReadable, useTo } from "../../app/project"
import { Icon } from "../../ui/Icon"
import { here } from "../../ui/inPlace"
import { useSignal } from "../../ui/signal"
import { Bar, Section, useNow } from "../common"
import { ago, diskBytes, ordinal, shown } from "../format"
import { downloadWait, runName as runLabel, settled, waitWords, workWords } from "../runs/words"
import { activeActivity, anchorOf, type CancelTarget, clientFraction, clientFrom, clientFunction, clientWords, fetchesWords, fractionOf, gpuLabel, KINDS, namedOf, onlyBrings, operationName, operationWords, resolvedRunGpus, runCancelTarget, runName, segmentByGpu, showRow, speculativeFraction, speculativeOf, type SpeculativePreload, speculativeWords, waitersWords, waitingWords, waitsOnOf, withFiles } from "./activity"
import { cleared, fetchAgain, stillGone } from "./removals"
import { Stop } from "./Stop"

const sentence = (text: string) => text.charAt(0).toUpperCase() + text.slice(1)

function GpuTag({ gpus }: { gpus?: readonly number[] | null }) {
  const label = gpuLabel(gpus)
  if (!label) return null
  return (
    <span className="gpu-tag" data-gpus={label}>
      {label}
    </span>
  )
}

type QueueItem =
  | { kind: "operation"; key: string; operation: Operation }
  | { kind: "run"; key: string; held: LiveRun }
  | { kind: "client"; key: string; other: ClientRun }

function queueItemGpus(item: QueueItem, machine: Machine): number[] {
  if (item.kind === "operation") return []
  if (item.kind === "client") {
    return resolvedRunGpus(item.other.gpus, item.other.width, Boolean(item.other.running), machine)
  }
  const { held } = item
  if (held.run?.status === "canceled") return []
  const active = held.state === "running" || held.state === "starting"
  return resolvedRunGpus(held.gpus, held.run?.gpu_width, active, machine)
}

/** Running first, then getting ready, then queued in line order. */
const STEP: Record<string, number> = { running: 0, preparing: 1, queued: 2 }
const order = (a: LiveRun, b: LiveRun) =>
  (STEP[a.state] ?? 1) - (STEP[b.state] ?? 1) || (a.run?.queue_position ?? Infinity) - (b.run?.queue_position ?? Infinity) || (a.run?.number ?? 0) - (b.run?.number ?? 0)

function OperationRow({ operation, boxes }: { operation: Operation; boxes: Map<number, string> }) {
  const fraction = fractionOf(operation)
  const { mark, word } = KINDS[operation.kind]
  const said = operationWords(operation)
  // A box's "Waiting for download" or "Waiting for install" leads here (`#download-…`, `#install-…`; cl-1205, cl-1218): the row is
  // shown and lit.
  const { hash } = useLocation()
  const row = useRef<HTMLLIElement>(null)
  const anchor = anchorOf(operation.id)
  useEffect(() => {
    if (row.current && hash === `#${anchor}`) showRow(row.current, operation.id)
  }, [hash, anchor, operation.id])
  return (
    <li className="qrow" data-queue={operation.kind} data-operation={operation.id} id={anchor} ref={row}>
      {mark === "work" ? (
        <span className="dot work" />
      ) : (
        <span className={`mark ${mark}`}>
          <Icon name={mark === "install" ? "package" : mark} />
        </span>
      )}
      <b title={fetchesWords(operation)}>{operationName(operation, boxes)}</b>
      <span className="row-end">
        <span className="kind">{word}</span>
        <Stop operation={operation} />
      </span>
      {fraction !== undefined && <Bar fraction={fraction} />}
      {said && <span className="said">{said}</span>}
    </li>
  )
}

function RunRow({
  held,
  activity,
  project,
  boxes,
  now,
  rowGpus,
  cancelingKeys,
  onCancel,
}: {
  held: LiveRun
  activity: Operation[]
  project: string | null
  boxes: Map<number, string>
  now: number
  rowGpus: number[]
  cancelingKeys: ReadonlySet<string>
  onCancel: (target: CancelTarget) => void
}) {
  const to = useTo()
  const run: Run | null | undefined = held.run
  const state = held.state
  const going = state === "running"
  if (held.locked || !run || (run.project_id && run.project_id !== project)) {
    return (
      <li className="qrow" data-queue="run" data-state={state}>
        <span className={`dot ${going ? "work" : "idle"}`} />
        <b>{held.locked ? "A locked project's run" : run ? "Another project's run" : "A run this computer has no record of"}</b>
        <span className="row-end">
          <GpuTag gpus={rowGpus} />
          <span className="kind">{sentence(state)}</span>
        </span>
      </li>
    )
  }
  const on = waitsOnOf(activity, run)
  // Waiting on an install or downloads, it says so and leads there, which alone shows how far it is (cl-1205, cl-1218).
  const waited = namedOf(activity, run, on)
  const fraction = run.progress?.done_fraction
  const waiting = held.waiting || run.waiting
  const cancelTarget = runCancelTarget(run)
  const canceling = Boolean(!settled(run) && (run.cancel_requested || (cancelTarget && cancelingKeys.has(cancelTarget.key))))
  const said = run.status === "canceled"
    ? "Canceled"
    : canceling
      ? "Canceling…"
      : waited.length
        ? waitingWords(waited)
        : going || downloadWait(run)
          ? workWords(run, now) || waitWords(waiting) || "Running"
          : state === "queued"
            ? run.queue_position
              ? `Queued, ${ordinal(run.queue_position)} in line`
              : waitWords(waiting) || "Queued"
            : waitWords(waiting) || "Getting ready"
  return (
    <li className="qrow" data-queue="run" data-run={run.number} data-state={state}>
      <span className={`dot ${going && !on && !canceling ? "work" : "idle"}`} />
      {run.project_id ? (
        <Link to={to(`runs/${run.number}`)} title={`Run ${runLabel(run)}: ${run.target}`}>
          <b>{runName(run, boxes)}</b>
        </Link>
      ) : (
        <b title={run.target}>{runName(run, boxes)}</b>
      )}
      <span className="row-end">
        <GpuTag gpus={!waited.length ? rowGpus : undefined} />
        <span className="kind">{run.project_id ? `Run ${runLabel(run)}` : "Job"}</span>
        {cancelTarget && !canceling && (
          <button
            type="button"
            className="row-cancel"
            aria-label="Cancel run"
            title="Cancel"
            onClick={(event) => {
              event.preventDefault()
              event.stopPropagation()
              onCancel(cancelTarget)
            }}
          >
            ×
          </button>
        )}
      </span>
      {going && !on && !canceling && fraction != null && <Bar fraction={fraction} />}
      {!canceling && run.status !== "canceled" && waited.length ? (
        <a className="said waits" href={`#${anchorOf(waited[0].id)}`} title={waited.map(fetchesWords).join("; ")} onClick={(event) => { event.preventDefault(); showRow(event.currentTarget, waited[0].id) }}>
          {said}
        </a>
      ) : (
        <span className="said">{said}</span>
      )}
    </li>
  )
}

/** A run another computer sent, as the machine says it (cl-1193): what it runs, from which computer, how far. */
function ClientRow({ other, now, rowGpus }: { other: ClientRun; now: number; rowGpus: number[] }) {
  const fraction = clientFraction(other)
  return (
    <li className="qrow" data-queue="client" data-state={other.running ? "running" : "queued"}>
      <span className={`dot ${other.running ? "work" : "idle"}`} />
      <b title={other.function}>{clientFunction(other)}</b>
      <span className="row-end">
        <GpuTag gpus={rowGpus} />
        <span className="kind">{clientFrom(other)}</span>
      </span>
      {fraction !== undefined && <Bar fraction={fraction} />}
      <span className="said">{clientWords(other, now)}</span>
    </li>
  )
}

function SpeculativeQueueRow({ item }: { item: SpeculativePreload }) {
  const fraction = speculativeFraction(item)
  return (
    <li className="qrow speculative" data-queue="speculative" data-preload={item.key}>
      <span className="mark preload">
        <Icon name={item.stage === "installing" ? "package" : "download"} />
      </span>
      <b title={item.subject || item.label}>{item.label}</b>
      <span className="row-end">
        <GpuTag gpus={item.stage === "loading" ? item.gpus : undefined} />
        <span className="kind">Preload</span>
      </span>
      {fraction !== undefined && <Bar fraction={fraction} />}
      <span className="said">{speculativeWords(item)}</span>
    </li>
  )
}

/** A model Cozy removed to make room for another (cl-1762), or the caches it cleared (cl-1761): over before anybody could see it going. */
function RemovedRow({ machine, operation }: { machine: string; operation: Operation }) {
  const { client } = useConnection()
  const model = operation.kind === "remove"
  return (
    <li className="qrow" data-queue={operation.kind} data-operation={operation.id}>
      <span className="mark">
        <Icon name="trash" />
      </span>
      <b title={shown(operation.subject)}>{operationName(operation)}</b>
      <span className="kind">{KINDS[operation.kind].word}</span>
      <span className="said">
        {diskBytes(operation.bytes_done)} freed {ago(Date.now() - (operation.ended_at_ms ?? operation.started_at_ms))}
        {model && ` · for ${waitersWords(operation)}`}
      </span>
      {model && (
        <button type="button" className="tb" onClick={() => void fetchAgain(client, machine, operation)}>
          Download again
        </button>
      )}
    </li>
  )
}

/** What it's doing and what waits (Paul 11-16, "it's run queue, list of jobs / operations queued up / in progress"): segmented by GPU
 *  (per-GPU, combined when a multi-GPU job spans them, plus general queue for non-GPU-specific jobs; Owner decision 2026-12-23). */
export function Queue({ machine: listed, status }: { machine: Machine; status?: MachineStatus }) {
  const machine = withFiles(listed, useSignal(moving))
  const { client, stream } = useConnection()
  const to = useTo()
  const project = useProjectId()
  const readable = useProjectReadable()
  const { data: openData } = useQuery({ ...projectQuery(client, stream, project ?? ""), enabled: Boolean(project) && readable })
  const open = readable ? openData : undefined
  const activeProject = readable ? project : null
  const boxes = new Map((open?.assets ?? []).flatMap((asset) => (asset.making ?? []).map((number) => [number, asset.name] as const)))
  const activity = activeActivity(machine, activeProject)
  const gone = [...stillGone(status), ...cleared(status)]
  const operations = [...activity].sort((a, b) => Number(a.kind === "download") - Number(b.kind === "download"))
  const runs = (status?.runs ?? []).filter(({ run }) => !run || !onlyBrings(run, waitsOnOf(activity, run))).sort(order)
  const others = [...(status?.others ?? [])].sort((a, b) => Number(Boolean(b.running)) - Number(Boolean(a.running)))
  const speculative = speculativeOf(machine, activeProject, !readable)
  const now = useNow(runs.some((held) => held.run && !settled(held.run)) || others.length > 0)
  const [cancelingKeys, setCancelingKeys] = useState<ReadonlySet<string>>(() => new Set())
  const inFlightCancels = useRef<Set<string>>(new Set())

  useEffect(() => {
    setCancelingKeys((prev) => {
      if (prev.size === 0) return prev
      const liveUncanceled = new Set<string>()
      for (const held of status?.runs ?? []) {
        const run = held.run
        if (!run || settled(run) || run.cancel_requested) continue
        const target = runCancelTarget(run)
        if (target) liveUncanceled.add(target.key)
      }
      let changed = false
      const next = new Set<string>()
      for (const key of prev) {
        if (inFlightCancels.current.has(key) || liveUncanceled.has(key)) next.add(key)
        else changed = true
      }
      return changed ? next : prev
    })
  }, [status?.runs])

  const cancelRun = useCallback(
    (cancelTarget: CancelTarget) => {
      if (inFlightCancels.current.has(cancelTarget.key)) return
      inFlightCancels.current.add(cancelTarget.key)
      setCancelingKeys((prev) => {
        const next = new Set(prev)
        next.add(cancelTarget.key)
        return next
      })
      const req =
        cancelTarget.project !== null
          ? client.cancelRun({ project: cancelTarget.project, run: cancelTarget.run })
          : client.cancelJob(cancelTarget.run)
      void req
        .catch((reason) => {
          here(`Couldn't cancel ${cancelTarget.label}`, reason)
          setCancelingKeys((prev) => {
            const next = new Set(prev)
            next.delete(cancelTarget.key)
            return next
          })
        })
        .finally(() => {
          inFlightCancels.current.delete(cancelTarget.key)
        })
    },
    [client],
  )

  const items: QueueItem[] = [
    ...operations.map((operation): QueueItem => ({ kind: "operation", key: operation.id, operation })),
    ...runs.map((held, at): QueueItem => ({ kind: "run", key: held.id || `locked ${at}`, held })),
    ...others.map((other, at): QueueItem => ({ kind: "client", key: `client ${at}`, other })),
  ]
  const segments = segmentByGpu(machine, items, (item) => queueItemGpus(item, machine))
  const hasGpuSegments = segments.some((segment) => segment.kind === "gpu")
  const renderItem = (item: QueueItem) => {
    if (item.kind === "operation") return <OperationRow key={item.key} operation={item.operation} boxes={boxes} />
    const rowGpus = queueItemGpus(item, machine)
    if (item.kind === "run")
      return (
        <RunRow
          key={item.key}
          held={item.held}
          activity={activity}
          project={activeProject}
          boxes={boxes}
          now={now}
          rowGpus={rowGpus}
          cancelingKeys={cancelingKeys}
          onCancel={cancelRun}
        />
      )
    return <ClientRow key={item.key} other={item.other} now={now} rowGpus={rowGpus} />
  }
  return (
    <Section title="Queue">
      {segments.length ? (
        hasGpuSegments ? (
          <div className="gpu-segments">
            {segments.map((segment) => (
              <div
                key={segment.key}
                className="gpu-segment"
                data-segment={segment.key}
                data-segment-kind={segment.kind}
              >
                <div className="gpu-segment-head">
                  <span className="gpu-segment-label">{segment.kind === "general" ? "General queue" : segment.label}</span>
                  {segment.detail && <span className="gpu-segment-detail">{segment.detail}</span>}
                </div>
                {segment.idle ? (
                  <p className="gpu-segment-idle">
                    <span className="dot idle" />
                    Idle
                  </p>
                ) : (
                  <ul className="queue">{segment.items.map(renderItem)}</ul>
                )}
              </div>
            ))}
          </div>
        ) : (
          <ul className="queue">{segments[0].items.map(renderItem)}</ul>
        )
      ) : (
        <p className="muted">Nothing running or queued.</p>
      )}
      {speculative.length > 0 && (
        <ul className="queue queue-speculative" aria-label="Preloads">
          {speculative.map((item) => (
            <SpeculativeQueueRow key={item.key} item={item} />
          ))}
        </ul>
      )}
      {gone.length > 0 && (
        <ul className="queue" aria-label="Done">
          {gone.map((operation) => (
            <RemovedRow key={operation.id} machine={machine.name} operation={operation} />
          ))}
        </ul>
      )}
      <p>
        <Link className="more" to={`${to("runs")}?all&machine=${encodeURIComponent(machine.name)}`}>
          All runs on this machine
        </Link>
      </p>
    </Section>
  )
}
