import { useQuery, useQueryClient } from "@tanstack/react-query"
import { type FormEvent, useEffect, useRef, useState } from "react"
import { ApiError } from "../api/client"
import type { Opened } from "../api/calcifer"
import { projectsQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { type Come, newFolder } from "../app/making"
import { useReloadHold } from "../app/reload"
import { Failure } from "./common"
import { NewPassphrase, PrivateWindow, Recovery, vaultKey } from "./ProjectVault"

/** There's a project in the folder already. */
const A_PROJECT = new Set(["project_exists", "project_locked"])
/** What a folder refusal is: said beside the Folder field, in Calcifer's words, never in a dialog. */
const OF_FOLDER = new Set([...A_PROJECT, "project_not_empty", "project_permission", "project_io", "project_path", "project_own_folder", "vault_nested_project"])

/** `<the most recently opened project's parent>/untitled-N`, the first N no project has; this person's home folder when there's none yet. */
export function defaultFolder(paths: string[], home: string): string {
  const last = paths[0]
  const near = last ?? home
  const sep = near.includes("\\") && !near.includes("/") ? "\\" : "/"
  const parent = (last ? last.slice(0, Math.max(last.lastIndexOf("/"), last.lastIndexOf("\\"))) : home).replace(/[\\/]+$/, "")
  const taken = new Set(paths)
  for (let n = 1; ; n++) {
    const folder = `${parent}${sep}untitled-${n}`
    if (!taken.has(folder)) return folder
  }
}

const sentence = (text: string) => text.charAt(0).toUpperCase() + text.slice(1)
export const baseName = (folder: string) => folder.split(/[\\/]/).filter(Boolean).pop() ?? ""

/** A new project, made in place: its name and folder, its encryption, and its recovery secret shown once. The
 *  strip's +, the Projects drawer and a first drop on an empty canvas all make one here, as `cozy new` does: `POST /v1/projects {path}`. */
export function ProjectCreate({ onCreated, onCancel, onHolding, autoFocus = false }: {
  onCreated(project: Come): void
  onCancel?(): void
  /** Whether it's making one, or showing its recovery secret: then nothing outside it may put it away. */
  onHolding?(holding: boolean): void
  autoFocus?: boolean
}) {
  const { client, status } = useConnection()
  const queries = useQueryClient()
  const { data: listed } = useQuery(projectsQuery(client))
  const suggested = listed ? defaultFolder(listed.projects.map((project) => project.path), status.home) : null
  const [typed, setTyped] = useState<string | null>(null)
  const [named, setNamed] = useState<string | null>(null)
  const base = typed ?? suggested ?? ""
  const name = named ?? baseName(base)
  const stem = base.replace(/[\\/]+$/, "")
  const parent = !stem || /^[A-Za-z]:$/.test(stem) ? base : stem.slice(0, Math.max(stem.lastIndexOf("/"), stem.lastIndexOf("\\")) + 1)
  const folder = named === null ? base : parent + named
  const invalidName = /[\\/]/.test(name)
  const [unencrypted, setUnencrypted] = useState(false)
  const [passphrase, setPassphrase] = useState("")
  const [confirmation, setConfirmation] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>()
  const [created, setCreated] = useState<Opened | null>(null)
  const [recovery, setRecovery] = useState<string | null>(null)
  const field = useRef<HTMLInputElement>(null)
  const mounted = useRef(false)
  useEffect(() => { mounted.current = true; return () => { mounted.current = false } }, [])
  useEffect(() => { newFolder.set(folder.trim()) }, [folder])
  useEffect(() => () => newFolder.set(""), [])
  useEffect(() => {
    if (autoFocus) { field.current?.focus(); field.current?.select() }
  }, [autoFocus])
  useEffect(() => { if (named === null && field.current === document.activeElement) field.current?.select() }, [suggested, named])
  useEffect(() => { onHolding?.(busy || Boolean(recovery)) }, [onHolding, busy, recovery])
  // What's typed here, or the recovery secret shown once, is no reload's to lose.
  useReloadHold(busy || Boolean(recovery) || typed !== null || named !== null || passphrase !== "" || confirmation !== "")

  // The recovery secret it was made with stays on screen until Done, whatever happens to the connection meanwhile: it is shown once. Its
  // lock is read here before it opens: a first drop's canvas stays mounted across the move only while its project's lock is known (Shell),
  // and without it the drop's draft was lost (web-engines vault, run 43841290809).
  const finish = async () => {
    if (!created) return
    setBusy(true)
    const status = await client.vault(created.id).catch(() => null)
    if (status) queries.setQueryData(vaultKey(created.id), status)
    if (!mounted.current) return
    setBusy(false)
    setRecovery(null)
    onCreated(created)
  }

  /** The project that's in the folder already. One the list has opens from it, also while it's locked. */
  const open = async () => {
    setBusy(true)
    const path = folder.trim()
    const known = listed?.projects.find((project) => project.path === path)
    try {
      const { id, code } = known ?? await client.projectAddress(path)
      if (mounted.current) onCreated({ id, code })
    } catch (failure) {
      if (mounted.current) setError(failure)
    } finally {
      if (mounted.current) setBusy(false)
    }
  }

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (busy || !folder.trim() || !name.trim() || invalidName || (!unencrypted && (!passphrase || passphrase !== confirmation))) return
    const body = { path: folder.trim(), unencrypted, ...(!unencrypted ? { passphrase } : {}) }
    setBusy(true); setError(undefined); setPassphrase(""); setConfirmation("")
    try {
      const answer = await client.newProject(body)
      const { recovery_secret, ...project } = answer
      delete answer.recovery_secret
      if (!mounted.current) return
      void queries.invalidateQueries({ queryKey: ["projects"] })
      if (unencrypted || !recovery_secret) onCreated(project)
      else { setCreated(project); setRecovery(recovery_secret) }
    } catch (failure) {
      if (mounted.current) setError(failure)
    } finally {
      if (mounted.current) setBusy(false)
    }
  }
  const code = error instanceof ApiError ? error.body.code : undefined
  const ofFolder = Boolean(code && OF_FOLDER.has(code))
  const said = (failure: unknown) => sentence(failure instanceof Error ? failure.message : String(failure))

  if (recovery && created) return <Recovery secret={recovery} disabled={busy} onDone={() => void finish()} />
  return (
    <form className="stack" onSubmit={(event) => void submit(event)}>
      <h2>New project</h2>
      <label className="said-beside">
        Name
        <input ref={field} className="field wide" aria-label="New project's name" spellCheck={false} value={name} disabled={busy} aria-invalid={invalidName || undefined}
          onChange={(event) => { setTyped(base || defaultFolder([], status.home)); setNamed(event.target.value); if (ofFolder) setError(undefined) }} />
        {invalidName && <span className="beside" role="alert">Use a name without slashes.</span>}
      </label>
      <label className="said-beside">
        Folder
        <input className="field wide" aria-label="New project's folder" spellCheck={false} value={folder} disabled={busy}
          onChange={(event) => { setTyped(event.target.value); setNamed(null); if (ofFolder) setError(undefined) }} />
        {ofFolder && <span className="beside" role="alert">{said(error)}{code && A_PROJECT.has(code) && <> <button type="button" className="more" disabled={busy} onClick={() => void open()}>Open it</button></>}</span>}
      </label>
      <label><input type="checkbox" checked={!unencrypted} disabled={busy} onChange={(event) => { setUnencrypted(!event.target.checked); setPassphrase(""); setConfirmation("") }} /> Encrypt this project</label>
      {!unencrypted && <NewPassphrase passphrase={passphrase} confirmation={confirmation} onPassphrase={setPassphrase} onConfirmation={setConfirmation} disabled={busy} />}
      {!unencrypted && <PrivateWindow />}
      {!ofFolder && <Failure error={error} plain />}
      <div className="row">
        <button type="submit" className="tb primary" disabled={busy || !folder.trim() || !name.trim() || invalidName || (!unencrypted && (!passphrase || passphrase !== confirmation))}>{busy ? "Creating…" : "Create project"}</button>
        {onCancel && <button type="button" className="tb" disabled={busy} onClick={onCancel}>Cancel</button>}
      </div>
    </form>
  )
}
