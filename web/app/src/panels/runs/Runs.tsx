import { useInfiniteQuery, useQuery } from "@tanstack/react-query"
import { useMemo } from "react"
import { Link, useSearchParams } from "react-router-dom"
import { machinesQuery, projectQuery, runsInfiniteQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import { useProjectId, useTo } from "../../app/Shell"
import type { Queued, Run } from "../../api/calcifer"
import { focusedAssetPath } from "../../canvas/focusedRename"
import { Bar, Failure, useDevMode, useNow } from "../common"
import { DrawerFrame } from "../Drawer"
import { shownMachine } from "../machines/words"
import { boxesOf, progressWords, runName, runTime, settled, stalledWords, statusClass, statusWord, target, unsent, unsentWords } from "./words"

const STATUSES = ["queued", "in_progress", "completed", "failed", "canceled"]
const PAGE = 50

function RunRow({ run, now, box }: { run: Run; now: number; box?: string }) {
  const to = useTo()
  const live = !settled(run)
  const said = run.status === "failed"
    ? run.reason?.message
    : run.status === "canceled"
      ? run.reason?.message || "Canceled"
      : live
        ? progressWords(run)
        : ""
  // Its state and its time stand beside its name.
  const line = said === statusWord(run) ? "" : said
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
          {run.gpu_width != null && run.gpu_width > 1 && (
            <span className="gpu-tag" title={run.gpu ?? undefined}>
              {run.gpu_width}× GPU
            </span>
          )}
          {run.machine && <small>{shownMachine(run.machine)}</small>}
          <small>{runTime(run, now)}</small>
        </span>
        {box && <small className="under fn" title={run.target}>{target(run)}</small>}
        {line && <small className="under">{line}</small>}
        {run.stalled && <small className="under warn">{stalledWords(run.stalled, now)}</small>}
        {live && !run.cancel_requested && <Bar fraction={run.progress?.done_fraction} />}
      </Link>
    </li>
  )
}

/** A render that has no run yet: why, and its box, where it's canceled or helped on. */
function UnsentRow({ item }: { item: Queued }) {
  const to = useTo()
  const why = unsentWords(item)
  return (
    <li className="runrow" data-unsent={item.name}>
      <Link to={to(focusedAssetPath(item.name))}>
        <span className="line">
          <span className="dot s-queued" />
          <b>{item.name}</b>
          <span className="sp" />
          <small>{item.running ? "Starting" : "Waiting"}</small>
        </span>
        {why && <small className="under">{why}</small>}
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
  const dev = useDevMode()
  const [params, setParams] = useSearchParams()
  const status = params.get("status") ?? ""
  const machine = params.get("machine") ?? ""
  // They're on no machine yet.
  const waiting = !machine && (!status || status === "queued") ? unsent(project) : []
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
              {shownMachine(name)}
            </option>
          ))}
        </select>
      </div>
      <Failure error={error} lead="Couldn't load runs" />
      <ul className={isPlaceholderData ? "rows is-updating" : "rows"}>
        {waiting.map((item, at) => (
          <UnsentRow key={`${item.name} ${at}`} item={item} />
        ))}
        {runs.map((run) => (
          <RunRow key={run.id} run={run} now={now} box={run.project_id === id ? boxes.get(run.number) : undefined} />
        ))}
      </ul>
      {data && !isPlaceholderData && !runs.length && !waiting.length && (
        <p className="muted">
          {status || machine ? "No runs match these filters." : "No runs in this project yet."}
          {dev && !status && !machine && (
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
