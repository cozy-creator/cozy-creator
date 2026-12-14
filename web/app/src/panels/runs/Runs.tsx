import { useQuery } from "@tanstack/react-query"
import { useState } from "react"
import { Link, useSearchParams } from "react-router-dom"
import { machinesQuery, projectQuery, runsQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import { useProjectId, useTo } from "../../app/Shell"
import type { Run } from "../../api/calcifer"
import type { Project } from "../../types"
import { Bar, Failure, useNow } from "../common"
import { DrawerFrame } from "../Drawer"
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

function RunRow({ run, now, box }: { run: Run; now: number; box?: string }) {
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
          <small>{statusWord(run)}</small>
          {run.machine && <small>{run.machine}</small>}
          <small>{runTime(run, now)}</small>
        </span>
        {box && <small className="under fn">{target(run)}</small>}
        {line && <small className="under">{line}</small>}
        {run.stalled && <small className="under warn">{stalledWords(run.stalled, now)}</small>}
        {live && !run.cancel_requested && <Bar fraction={run.progress?.done_fraction} />}
      </Link>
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
  const [limit, setLimit] = useState(PAGE)
  const status = params.get("status") ?? ""
  const machine = params.get("machine") ?? ""
  const { data, error } = useQuery({ ...runsQuery(client, id ?? "", { status, machine }, limit), enabled: Boolean(id) })
  const { data: machines } = useQuery(machinesQuery(client))
  const runs = data?.runs ?? []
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
      <ul className="rows">
        {runs.map((run) => (
          <RunRow key={run.id} run={run} now={now} box={run.project_id === id ? boxes.get(run.number) : undefined} />
        ))}
      </ul>
      {data && !runs.length && (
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
      {data?.unreadable?.map((line) => (
        <p className="muted" key={line}>
          Couldn't read {line}
        </p>
      ))}
      {Boolean(data?.older) && (
        <button type="button" className="tb" onClick={() => setLimit(Math.min(1000, limit + 200))}>
          Show {data?.older} older
        </button>
      )}
    </DrawerFrame>
  )
}
