import { useQuery, useQueryClient } from "@tanstack/react-query"
import { useEffect, useState } from "react"
import { Link, useNavigate } from "react-router-dom"
import type { KnownProject } from "../api/calcifer"
import { projectsQuery } from "../api/queries"
import { projectPath } from "../app/project"
import { useByUse } from "../app/projectUse"
import { useConnection } from "../app/Connection"
import { here } from "../ui/inPlace"
import { Confirm, Failure, useAsk } from "./common"
import { DrawerFrame } from "./Drawer"

/** Past this many, a field searches them by name or folder. */
const FINDS = 8

/** One whose folder can't be seen now: where it was, and off the list if it won't be back. */
function Away({ project: { id, name, path } }: { project: KnownProject }) {
  const { client } = useConnection()
  const queries = useQueryClient()
  const ask = useAsk()
  const remove = () => void ask.run(async () => {
    try {
      await client.unlistProject(id)
    } finally {
      await queries.invalidateQueries({ queryKey: ["projects"] })
    }
  })
  return (
    <li className="away">
      <b>{name}</b>
      <small>Not reachable: {path}</small>
      <Confirm label="Remove from list" disabled={ask.busy} says="Only if it won't be back: Cozy then deletes what it has of its runs outside its folder. The folder itself stays as it is." yes="Remove from list" onYes={remove} />
      <Failure error={ask.error} plain />
    </li>
  )
}

/** Every project, most recently used first, and a search past a few (Paul, 11-16). The bar's + makes a new one. */
export function Projects() {
  const { client } = useConnection()
  const queries = useQueryClient()
  const navigate = useNavigate()
  const { data, error } = useQuery(projectsQuery(client))
  const [find, setFind] = useState("")

  useEffect(() => {
    void queries.invalidateQueries({ queryKey: ["projects"] })
  }, [queries])
  useEffect(() => {
    if (error) here("Couldn't list projects", error)
  }, [error])

  const all = useByUse(data?.projects ?? [])
  const finds = all.length > FINDS
  const words = finds ? find.trim().toLowerCase() : ""
  const listed = all.filter((project) => !words || project.name.toLowerCase().includes(words) || project.path.toLowerCase().includes(words))

  return (
    <DrawerFrame title="Projects">
      {finds && (
        <input
          className="field wide find"
          aria-label="Search projects"
          placeholder="Search by name or folder"
          spellCheck={false}
          autoFocus
          value={find}
          onChange={(event) => setFind(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Enter" && words && listed.length) navigate(projectPath(listed[0])) }}
        />
      )}
      <ul className="list">
        {listed.map((project) => project.away ? <Away key={project.id} project={project} /> : (
          <li key={project.id}>
            {/* Its name; its folder on hover (cl-958: no paths on screen until asked). */}
            <Link to={projectPath(project)} title={project.path}>
              <b>{project.name}</b>
            </Link>
          </li>
        ))}
      </ul>
      {data && !all.length && <p className="muted">No projects yet. Press + to make one, or drop a file on the canvas.</p>}
      {words && !listed.length && <p className="muted">No project matches that name or folder.</p>}
    </DrawerFrame>
  )
}
