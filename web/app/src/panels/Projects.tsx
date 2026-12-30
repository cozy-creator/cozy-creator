import { useQuery, useQueryClient } from "@tanstack/react-query"
import { type FormEvent, useEffect, useState } from "react"
import { Link, useNavigate } from "react-router-dom"
import { ApiError } from "../api/client"
import { projectsQuery } from "../api/queries"
import { projectPath, rememberProject } from "../app/project"
import { useByUse } from "../app/projectUse"
import { useConnection } from "../app/Connection"
import { here } from "../ui/inPlace"
import { Failure, useAsk } from "./common"
import { DrawerFrame } from "./Drawer"

/** Past this many, a field searches them by name or folder. */
const FINDS = 8

/** A project whose folder was moved, or came from another computer. */
function OpenFolder() {
  const { client } = useConnection()
  const queries = useQueryClient()
  const navigate = useNavigate()
  const ask = useAsk()
  const [folder, setFolder] = useState("")
  const open = (event: FormEvent) => {
    event.preventDefault()
    void ask.run(async () => {
      const project = await client.projectAddress(folder.trim())
      rememberProject(queries, project)
      void queries.invalidateQueries({ queryKey: ["projects"] })
      navigate(projectPath(project))
    })
  }
  return (
    <details className="sect">
      <summary>Open a folder</summary>
      <form className="row" onSubmit={open}>
        <input className="field" aria-label="Folder of a project" spellCheck={false} value={folder} onChange={(event) => { setFolder(event.target.value); ask.clear() }} />
        <button type="submit" className="tb" disabled={ask.busy || !folder.trim()}>Open</button>
      </form>
      <Failure error={ask.error instanceof ApiError && ask.error.body.code === "project_not_found" ? "There's no project in this folder." : ask.error} plain />
    </details>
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
        {listed.map((project) => (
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
      <OpenFolder />
    </DrawerFrame>
  )
}
