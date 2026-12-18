import { useQuery } from "@tanstack/react-query"
import { useEffect, useRef } from "react"
import { Link, useLocation } from "react-router-dom"
import type { ClientRun, LiveRun, Machine, MachineStatus, Operation, Run } from "../../api/calcifer"
import { projectQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import { useProjectId, useProjectReadable, useTo } from "../../app/project"
import { Icon } from "../../ui/Icon"
import { Bar, Section, useNow } from "../common"
import { ordinal } from "../format"
import { downloadWait, runName as runLabel, settled, waitWords, workWords } from "../runs/words"
import { activeActivity, anchorOf, clientFraction, clientFrom, clientFunction, clientWords, fetchedWords, fetchesWords, fractionOf, gpuLabel, isMultiGpu, namedOf, operationName, runName, showRow, speculativeFraction, speculativeOf, type SpeculativePreload, speculativeWords, waitersWords, waitingWords, waitsOnOf } from "./activity"

const sentence = (text: string) => text.charAt(0).toUpperCase() + text.slice(1)

function GpuTag({ gpus, multiGpu }: { gpus?: readonly number[] | null; multiGpu: boolean }) {
  const label = gpuLabel(gpus, multiGpu)
  if (!label) return null
  return (
    <span className="gpu-tag" data-gpus={label}>
      {label}
    </span>
  )
}

/** Running first, then getting ready, then queued in line order. */
const STEP: Record<string, number> = { running: 0, preparing: 1, queued: 2 }
const order = (a: LiveRun, b: LiveRun) =>
  (STEP[a.state] ?? 1) - (STEP[b.state] ?? 1) || (a.run?.queue_position ?? Infinity) - (b.run?.queue_position ?? Infinity) || (a.run?.number ?? 0) - (b.run?.number ?? 0)

function OperationRow({ operation }: { operation: Operation }) {
  const fraction = fractionOf(operation)
  const download = operation.kind === "download"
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
      <span className={`mark ${download ? "download" : "install"}`}>
        <Icon name={download ? "download" : "package"} />
      </span>
      <b title={fetchesWords(operation)}>{operationName(operation)}</b>
      <span className="kind">{download ? "Download" : "Install"}</span>
      {fraction !== undefined && <Bar fraction={fraction} />}
      <span className="said">
        {download ? fetchedWords(operation) : sentence(operation.stage || "installing")} · for {waitersWords(operation)}
      </span>
    </li>
  )
}

function RunRow({ held, activity, project, boxes, now, multiGpu }: { held: LiveRun; activity: Operation[]; project: string | null; boxes: Map<number, string>; now: number; multiGpu: boolean }) {
  const to = useTo()
  const run: Run | null | undefined = held.run
  const state = held.state
  const going = state === "running"
  const activeGpus = state === "running" || state === "starting" ? held.gpus : undefined
  if (held.locked || !run || (run.project_id && run.project_id !== project)) {
    return (
      <li className="qrow" data-queue="run" data-state={state}>
        <span className={`dot ${going ? "work" : "idle"}`} />
        <b>{held.locked ? "A locked project's run" : run ? "Another project's run" : "A run this computer has no record of"}</b>
        <span className="row-end">
          <GpuTag gpus={activeGpus} multiGpu={multiGpu} />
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
  const canceling = Boolean(run.cancel_requested && !settled(run))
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
        <GpuTag gpus={state !== "queued" && !waited.length && run.status !== "canceled" ? held.gpus : undefined} multiGpu={multiGpu} />
        <span className="kind">{run.project_id ? `Run ${runLabel(run)}` : "Job"}</span>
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
function ClientRow({ other, now, multiGpu }: { other: ClientRun; now: number; multiGpu: boolean }) {
  const fraction = clientFraction(other)
  return (
    <li className="qrow" data-queue="client" data-state={other.running ? "running" : "queued"}>
      <span className={`dot ${other.running ? "work" : "idle"}`} />
      <b title={other.function}>{clientFunction(other)}</b>
      <span className="row-end">
        <GpuTag gpus={other.running ? other.gpus : undefined} multiGpu={multiGpu} />
        <span className="kind">{clientFrom(other)}</span>
      </span>
      {fraction !== undefined && <Bar fraction={fraction} />}
      <span className="said">{clientWords(other, now)}</span>
    </li>
  )
}

function SpeculativeQueueRow({ item, multiGpu }: { item: SpeculativePreload; multiGpu: boolean }) {
  const fraction = speculativeFraction(item)
  return (
    <li className="qrow speculative" data-queue="speculative" data-preload={item.key}>
      <span className="mark preload">
        <Icon name={item.stage === "installing" ? "package" : "download"} />
      </span>
      <b title={item.subject || item.label}>{item.label}</b>
      <span className="row-end">
        <GpuTag gpus={item.stage === "loading" ? item.gpus : undefined} multiGpu={multiGpu} />
        <span className="kind">Preload</span>
      </span>
      {fraction !== undefined && <Bar fraction={fraction} />}
      <span className="said">{speculativeWords(item)}</span>
    </li>
  )
}

/** What it's doing and what waits (Paul 11-16, "it's run queue, list of jobs / operations queued up / in progress"): its downloads and
 *  installs with how far they are, then its runs in the order they go, each once. Kept by the machines' stream. */
export function Queue({ machine, status }: { machine: Machine; status: MachineStatus }) {
  const { client, stream } = useConnection()
  const to = useTo()
  const project = useProjectId()
  const readable = useProjectReadable()
  const { data: openData } = useQuery({ ...projectQuery(client, stream, project ?? ""), enabled: Boolean(project) && readable })
  const open = readable ? openData : undefined
  const activeProject = readable ? project : null
  const boxes = new Map((open?.assets ?? []).flatMap((asset) => (asset.making ?? []).map((number) => [number, asset.name] as const)))
  const activity = activeActivity(machine, activeProject)
  const operations = [...activity].sort((a, b) => Number(a.kind === "download") - Number(b.kind === "download"))
  const runs = [...(status.runs ?? [])].sort(order)
  const others = [...(status.others ?? [])].sort((a, b) => Number(Boolean(b.running)) - Number(Boolean(a.running)))
  const speculative = speculativeOf(machine, activeProject, !readable)
  const multiGpu = isMultiGpu(machine)
  const now = useNow(runs.some((held) => held.run && !settled(held.run)) || others.length > 0)
  return (
    <Section title="Queue">
      {operations.length || runs.length || others.length ? (
        <ul className="queue">
          {operations.map((operation) => (
            <OperationRow key={operation.id} operation={operation} />
          ))}
          {runs.map((held, at) => (
            <RunRow key={held.id || `locked ${at}`} held={held} activity={activity} project={activeProject} boxes={boxes} now={now} multiGpu={multiGpu} />
          ))}
          {others.map((other, at) => (
            <ClientRow key={`client ${at}`} other={other} now={now} multiGpu={multiGpu} />
          ))}
        </ul>
      ) : (
        <p className="muted">Nothing running or queued.</p>
      )}
      {speculative.length > 0 && (
        <ul className="queue queue-speculative" aria-label="Preloads">
          {speculative.map((item) => (
            <SpeculativeQueueRow key={item.key} item={item} multiGpu={multiGpu} />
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
