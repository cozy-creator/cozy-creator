import { useInfiniteQuery, useQuery } from "@tanstack/react-query"
import { useMemo } from "react"
import { Link, useSearchParams } from "react-router-dom"
import { machinesQuery, projectQuery, runsInfiniteQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import { useProjectId, useTo } from "../../app/Shell"
import type { Machine, Run } from "../../api/calcifer"
import type { Project } from "../../types"
import { Bar, Failure, useNow } from "../common"
import { DrawerFrame } from "../Drawer"
import { CameBack } from "../machines/End"
import { waitsForNew } from "../machines/words"
import { progressWords, runName, runTime, settled, stalledWords, statusClass, statusWord, target } from "./words"

const STATUSES = ["queued", "in_progress", "completed", "failed", "canceled"]
const PAGE = 50

/** Each run by the box it makes, as the open project lists it: what's making now, its takes asked for, and the run behind each version. */
function boxesOf(project: Project | undefined): Map<number, string> {
  const boxes = new Map<number, string>()
  for (const asset of project?.assets ?? []) {
    for (const version of asset.prefixes ?? []) if (version.run != null) boxes.set(version.run, asset.name)
    for (const take of asset.takes ?? []) if (take.run != null) boxes.set(take.run, asset.name)
    for (const number of asset.making ?? []) boxes.set(number, asset.name)
  }
  return boxes
}

function RunRow({ run, now, box, waitsFor }: { run: Run; now: number; box?: string; waitsFor?: Machine }) {
  const to = useTo()
  const live = !settled(run)
  const line = run.status === "failed"
    ? run.reason?.message
    : run.status === "canceled"
      ? run.reason?.message || "Canceled"
      : live
        ? progressWords(run, { now })
        : ""
  return (
    <li className={`runrow ${run.stalled ? "stalled" : ""}`}>
      <Link to={to(`runs/${run.number}`)}>
        <span className="line">
          <span className={`dot ${statusClass(run)}`} />
          <b>{runName(run)}</b>
          {/* Its box, the function under it (cl-958); a run of no box here, its function. */}
          {box ? <span className="nm">{box}</span> : <span className="nm">{target(run)}</span>}
          <span className="sp" />
          <small>{waitsFor ? "Waiting" : statusWord(run)}</small>
          {run.gpu_width != null && run.gpu_width > 0 && (
            <span className="gpu-tag" title={run.gpu ?? undefined}>
              {run.gpu_width}× GPU
            </span>
          )}
          {run.machine && <small>{run.machine}</small>}
          <small>{runTime(run, now)}</small>
        </span>
        {box && <small className="under fn">{target(run)}</small>}
        {line && !waitsFor && <small className="under">{line}</small>}
        {run.stalled && <small className="under warn">{stalledWords(run.stalled, now)}</small>}
        {live && !run.cancel_requested && !waitsFor && <Bar fraction={run.progress?.done_fraction} />}
      </Link>
      {waitsFor && <CameBack machine={waitsFor} />}
    </li>
  )
}

/** This project's runs, by machine and status. Every run is a project's (cl-1028): with none open there are none. */
export function Runs() {
  const { client, stream } = useConnection()
  const to = useTo()
  const id = useProjectId()
  const { data: project } = useQuery({ ...projectQuery(client, stream, id ?? ""), enabled: Boolean(id) })
  const boxes = boxesOf(project)
  const [params, setParams] = useSearchParams()
  const status = params.get("status") ?? ""
  const machine = params.get("machine") ?? ""
  const { data, error, hasNextPage, isFetchingNextPage, isPlaceholderData, fetchNextPage } = useInfiniteQuery({
    ...runsInfiniteQuery(client, id ?? "", { status, machine }, PAGE),
    enabled: Boolean(id),
    placeholderData: (previousData, previousQuery) =>
      previousQuery?.queryKey[1] === (id ?? "") ? previousData : undefined,
  })
  const { data: machines } = useQuery(machinesQuery(client))
  const runs = useMemo(() => {
    if (!data) return []
    const seen = new Set<string>()
    const out: Run[] = []
    for (const page of data.pages) {
      for (const run of page.runs) {
        if (seen.has(run.id)) continue
        seen.add(run.id)
        out.push(run)
      }
    }
    return out
  }, [data])
  const older = data?.pages.at(-1)?.older ?? 0
  const unreadable = useMemo(
    () => [...new Set(data?.pages.flatMap((page) => page.unreadable ?? []) ?? [])],
    [data],
  )
  const now = useNow(runs.some((run) => !settled(run)))

  const set = (name: string, value: string | null) => {
    const next = new URLSearchParams(params)
    if (value === null) next.delete(name)
    else next.set(name, value)
    setParams(next, { replace: true })
  }

  const names = new Set(machines?.machines.map((listed) => listed.name))
  if (machine) names.add(machine)

  if (!id)
    return (
      <DrawerFrame title="Runs">
        <p className="muted">
          Runs are kept in their projects.{" "}
          <Link className="more" to="/projects">
            Open a project
          </Link>
        </p>
      </DrawerFrame>
    )
  return (
    <DrawerFrame title="Runs">
      <div className="row filters">
        <span className="sp" />
        <select className="field" aria-label="Status" value={status} onChange={(event) => set("status", event.target.value || null)}>
          <option value="">Any status</option>
          {STATUSES.map((word) => (
            <option key={word} value={word}>
              {word === "in_progress" ? "Running" : word.charAt(0).toUpperCase() + word.slice(1)}
            </option>
          ))}
        </select>
        <select className="field" aria-label="Machine" value={machine} onChange={(event) => set("machine", event.target.value || null)}>
          <option value="">Any machine</option>
          {[...names].map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
      </div>
      <Failure error={error} lead="Couldn't load runs" />
      <ul className={isPlaceholderData ? "rows is-updating" : "rows"}>
        {runs.map((run) => (
          <RunRow key={run.id} run={run} now={now} box={run.project_id === id ? boxes.get(run.number) : undefined} waitsFor={waitsForNew(run, machines?.machines ?? [])} />
        ))}
      </ul>
      {data && !isPlaceholderData && !runs.length && (
        <p className="muted">
          {status || machine ? "No runs match these filters." : "No runs in this project yet."}
          {!status && !machine && (
            <>
              {" "}
              <Link className="more" to={to("new")}>
                Run a function
              </Link>
            </>
          )}
        </p>
      )}
      {unreadable.map((line) => (
        <p className="muted" key={line}>
          Couldn't read {line}
        </p>
      ))}
      {hasNextPage && older > 0 && (
        <button type="button" className="tb" disabled={isFetchingNextPage} onClick={() => void fetchNextPage()}>
          {isFetchingNextPage ? "Loading…" : `Show ${older} older`}
        </button>
      )}
    </DrawerFrame>
  )
}
