import { useQuery } from "@tanstack/react-query"
import { Link } from "react-router-dom"
import { projectQuery, runsQuery } from "../../api/queries"
import { useProjectId } from "../../app/project"
import { useConnection } from "../../app/Connection"
import type { RunList } from "../../api/calcifer"
import type { Project } from "../../types"
import { unsent } from "./words"

const unsentIn = (state: Project) => unsent(state).length
const going = (list?: RunList) => (list?.runs.length ?? 0) + (list?.older ?? 0)

/** Runs in the top bar, with how many are going or wait to be sent: read once, then kept by `run.updated`. Not counted while the open project isn't read
 *  (locked): they're its own. */
export function RunsLink({ to, counted = true, role, onClick }: { to: string; counted?: boolean; role?: string; onClick?: () => void }) {
  const { client, stream } = useConnection()
  const project = useProjectId()
  // Runs are a project's (cl-1028): with none open, none are counted.
  const running = useQuery({ ...runsQuery(client, project ?? "", { status: "in_progress" }, 100), enabled: Boolean(project) && counted })
  const queued = useQuery({ ...runsQuery(client, project ?? "", { status: "queued" }, 100), enabled: Boolean(project) && counted })
  const { data: waiting = 0 } = useQuery({ ...projectQuery(client, stream, project ?? ""), enabled: Boolean(project) && counted, select: unsentIn })
  const count = going(running.data) + going(queued.data) + waiting
  return (
    <Link className="tb" to={to} role={role} onClick={onClick}>
      Runs
      {counted && count > 0 && <span className="count">{count}</span>}
    </Link>
  )
}
