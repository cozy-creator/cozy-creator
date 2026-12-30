import { useQuery, useQueryClient } from "@tanstack/react-query"
import type { Run } from "../../api/calcifer"
import { CopyError, runText } from "../../ui/CopyError"
import { Link, Navigate, useParams } from "react-router-dom"
import { applyRunsToLists, machinesQuery, newerRun, runFullQuery, runQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import { useTo } from "../../app/Shell"
import { useProjectHref, useProjectId } from "../../app/project"
import { Bar, Failure, KV, useAsk, useNow } from "../common"
import { DrawerFrame } from "../Drawer"
import { textOf, typedInput } from "../newrun/fields"
import { masked, when } from "../format"
import { Outputs } from "./Outputs"
import { Report } from "./Report"
import { RunLog } from "./RunLog"
import { CameBack } from "../machines/End"
import { waitsForNew } from "../machines/words"
import { attemptWords, eta, progressWords, runName, runTime, settled, stalledWords, statusClass, statusWord, target, waitLine } from "./words"

/** A run's name, `SE-5` (cl-987): a link from anywhere. */
const NAMED = /^[A-Za-z][A-Za-z0-9]{1,9}-\d+$/

/** One run, by its number here or by its name. */
export function RunDrawer() {
  const param = useParams().number ?? ""
  return NAMED.test(param) ? <NamedRun name={param.toUpperCase()} /> : <NumberedRun />
}

/** A run by its name: Calcifer finds its project, and the drawer goes where the run is. */
function NamedRun({ name }: { name: string }) {
  const { client } = useConnection()
  const to = useTo()
  const { data: run, error } = useQuery({ queryKey: ["named-run", name], queryFn: ({ signal }) => client.namedRun(name, signal) })
  const href = useProjectHref(run?.project_id, `runs/${run?.number}`)
  if (href) return <Navigate replace to={href} />
  return (
    <DrawerFrame title={`Run ${name}`} back={to("runs")}>
      <Failure error={error} lead="Couldn't find the run" />
    </DrawerFrame>
  )
}

/** One run: its state, progress, log, outputs, report, cancel, and running it again. */
function NumberedRun() {
  const { client } = useConnection()
  const queries = useQueryClient()
  const to = useTo()
  const number = Number(useParams().number)
  const project = useProjectId()
  // A run is a project's (cl-1028): outside one there is none to read.
  const { data: run, error } = useQuery({ ...runQuery(client, project ?? "", number), enabled: Boolean(project) && Number.isSafeInteger(number) })
  const { data: full } = useQuery({ ...runFullQuery(client, project ?? "", number, run?.settled_at_ms ?? (run?.status === "queued" ? 0 : 1)), enabled: Boolean(project && run) })
  const again = useProjectHref(run?.project_id, `new?again=${number}`)
  const live = Boolean(run && !settled(run))
  const now = useNow(live)
  const cancel = useAsk()
  const { data: machines } = useQuery(machinesQuery(client))

  if (!run) {
    return (
      <DrawerFrame title={`Run ${number}`} back={to("runs")}>
        <Failure error={error} lead="Couldn't load the run" />
      </DrawerFrame>
    )
  }

  const asked = full?.request
  const canceling = Boolean(live && (run.cancel_requested || cancel.busy))
  const waitsFor = waitsForNew(run, machines?.machines ?? [])
  const wait = waitsFor ? "" : waitLine(run)
  return (
    <DrawerFrame
      title={`Run ${runName(run)}`}
      back={to("runs")}
      actions={
        <>
          {live && (
            <button
              type="button"
              className="tb danger"
              disabled={canceling}
              title="Unfinished work is lost. The machine keeps running."
              onClick={() =>
                void cancel.run(async () => {
                  if (!project) return
                  const updated = await client.cancelRun({ project, run: run.id })
                  queries.setQueryData<Run>(["project-run", project, updated.number], (prev) => newerRun(prev, updated))
                  applyRunsToLists(queries, project, [updated])
                  return updated
                })
              }
            >
              {canceling ? "Canceling…" : "Cancel"}
            </button>
          )}
          {again && asked && (
            <Link className="tb" to={again}>
              Run again
            </Link>
          )}
        </>
      }
    >
      <div className="run-head">
        <span className={`dot ${statusClass(run)}`} />
        <b className="nm">{target(run)}</b>
        <span className="sp" />
        <small>{canceling ? "Canceling" : waitsFor ? "Waiting" : statusWord(run)}</small>
      </div>
      <Failure error={cancel.error} lead="Couldn't cancel the run" />
      {run.status === "canceled" && !run.reason && <p className="muted">This run was canceled.</p>}
      {run.stalled && (
        <p className="failure" role="alert">
          {stalledWords(run.stalled, now)}. Cozy won't cancel it on its own.
        </p>
      )}
      {run.reason && (
        <div className="failure error-text" role="alert">
          <span>{run.reason.message}</span>
          <CopyError text={runText(run, run.reason)} />
          {run.reason.detail && (
            <details>
              <summary>Details</summary>
              <pre className="log">{run.reason.detail}</pre>
            </details>
          )}
        </div>
      )}
      {waitsFor && <CameBack machine={waitsFor} />}
      {live && !canceling && !waitsFor && <Bar fraction={run.progress?.done_fraction} />}
      {live && !waitsFor && <p className="muted">{canceling ? "Canceling…" : progressWords(run, { includeEta: false })}</p>}
      <KV
        rows={[
          ["Machine", run.machine && <Link className="more" to={to(`machines/${encodeURIComponent(run.machine)}`)}>{run.machine}</Link>],
          [
            "GPU",
            run.gpu && run.gpu_width && run.gpu_width > 0
              ? `${run.gpu_width}× ${run.gpu}`
              : run.gpu
                ? run.gpu
                : run.gpu_width && run.gpu_width > 0
                  ? `${run.gpu_width}× GPU`
                  : null,
          ],
          ["Attempt", run.retry && attemptWords(run.retry).replace(/^attempt /, "")],
          ["Waiting", run.queue_position == null ? wait : `${run.queue_position === 1 ? "Next in line" : `${run.queue_position - 1} ahead of it`}${wait ? ` (${wait.charAt(0).toLowerCase()}${wait.slice(1)})` : ""}`],
          ["Time left", live && !canceling ? eta(run) : null],
          ["Run time", runTime(run, now)],
          ["Requested", when(run.created_at_ms)],
        ]}
      />
      {/* A mention or input its function can't use was left out (cl-944), or it ran from a dev home's packages checkout (xs-195): a note,
          nothing to act on. */}
      {run.warnings?.map((warning) => (
        <p className={warning.code === "mention_unused" || warning.code === "from_source" ? "muted" : "warn"} key={`${warning.code}:${warning.message}`}>
          {warning.message}
        </p>
      ))}
      {run.adjustments?.map((adjustment) =>
        adjustment.kind === "ignored" ? (
          <p className="muted" key={adjustment.field}>
            {adjustment.field} ({adjustment.requested}) wasn't used. {adjustment.reason}
          </p>
        ) : adjustment.kind === "warn" ? (
          <p className="warn" key={`${adjustment.field}:${adjustment.reason}`}>
            {adjustment.field}: {adjustment.reason}
          </p>
        ) : (
          <p className="warn" key={adjustment.field}>
            {adjustment.field} changed from {adjustment.requested} to {adjustment.applied}. {adjustment.reason}
          </p>
        ),
      )}
      <Outputs run={run} project={project} />
      {asked && (
        <details className="sect">
          <summary>Input</summary>
          <pre className="yaml">{masked(typedInput(asked))}</pre>
          {asked.seed !== undefined && <p className="muted">Seed {asked.seed}</p>}
        </details>
      )}
      {asked &&
        Object.keys(asked.prompt?.typed ?? {}).map((field) => (
          <details className="sect" key={field}>
            <summary>Rewritten {field.replaceAll("_", " ")}</summary>
            <p>{textOf(asked.input[field])}</p>
          </details>
        ))}
      <RunLog run={run} project={project} />
      {full?.report && Boolean(full.report.measured?.length) && (
        <details className="sect">
          <summary>Report</summary>
          <Report report={full.report} />
        </details>
      )}
      {settled(run) && run.result !== undefined && run.result !== null && (
        <details className="sect">
          <summary>Result</summary>
          <pre className="yaml">{masked(run.result)}</pre>
        </details>
      )}
    </DrawerFrame>
  )
}
