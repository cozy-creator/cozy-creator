import { type QueryClient, queryOptions, useQuery, useQueryClient } from "@tanstack/react-query"
import { type FormEvent, lazy, Suspense, useEffect, useRef, useState, type ReactNode } from "react"
import { ApiError, type Client, type VaultAsk, type VaultProgress, type VaultStatus } from "../api/client"
import { useConnection } from "../app/Connection"
import { CopyButton } from "../ui/Copyable"
import { signal, useSignal } from "../ui/signal"
import { useReloadHold } from "../app/reload"
import { Failure, useAsk } from "./common"
import { bytes } from "./format"

const QRCode = lazy(() => import("react-qr-code"))

export const vaultKey = (id: string) => ["project-vault", id] as const
/** Kept by the stream: `project.vault` says each change, and `hello` has it read again. A read Calcifer couldn't answer is asked again, later
 *  each time; a refusal isn't. */
export const vaultQuery = (client: Client, id: string) => queryOptions({
  queryKey: vaultKey(id),
  queryFn: ({ signal }) => client.vault(id, signal),
  staleTime: 0,
  refetchInterval: ({ state }) => {
    const lost = state.status === "error" && state.error instanceof ApiError && (state.error.status === 0 || state.error.status >= 500)
    return lost ? Math.min(30_000, 1000 * 2 ** state.fetchFailureCount) : false
  },
})

/** Projects currently running a vault lock request, shared across Shell's menu and ProjectVault to prevent duplicate concurrent locks across project switches and views. */
export const lockingProjects = signal<ReadonlySet<string>>(new Set())

export function isProjectLocking(id: string | null | undefined): boolean {
  return Boolean(id && lockingProjects.get().has(id))
}

export function beginProjectLock(id: string): boolean {
  const current = lockingProjects.get()
  if (current.has(id)) return false
  const next = new Set(current)
  next.add(id)
  lockingProjects.set(next)
  return true
}

export function endProjectLock(id: string): void {
  const current = lockingProjects.get()
  if (!current.has(id)) return
  const next = new Set(current)
  next.delete(id)
  lockingProjects.set(next)
}

/** The projects whose last lock from this page canceled runs: said while they're locked, and kept nowhere else. */
const endedByLock = signal<ReadonlySet<string>>(new Set())

export function sayEnded(id: string, runs: readonly number[] = []) {
  if (!runs.length && !endedByLock.get().has(id)) return
  const others = [...endedByLock.get()].filter((one) => one !== id)
  endedByLock.set(new Set(runs.length ? [...others, id] : others))
}

/** Whether the open project is an unlocked local encrypted vault that can be locked from the shell menu. */
export function canLockVault(vault: VaultStatus | undefined, options: { id: string | null; readable: boolean; remote: boolean }): boolean {
  return Boolean(options.id && options.readable && !options.remote && vault?.encrypted && vault.state === "unlocked")
}

/** Applies a completed lock response: unconditionally retires plaintext state for `id`, then updates/invalidates the vault & project queries. */
export async function applyVaultLock(
  queries: Pick<QueryClient, "invalidateQueries" | "setQueryData">,
  bridge: { projectEpoch(id: string): number },
  retireProject: (id: string) => void,
  id: string,
  epoch: number,
  { vault, ended }: { vault: VaultStatus; ended?: number[] },
): Promise<void> {
  const epochChanged = bridge.projectEpoch(id) !== epoch
  sayEnded(id, ended)
  retireProject(id)
  if (epochChanged) {
    await queries.invalidateQueries({ queryKey: vaultKey(id) })
  } else {
    queries.setQueryData(vaultKey(id), vault)
  }
  await queries.invalidateQueries({ queryKey: ["projects"] })
}

type Pending = { action: string; event: VaultProgress | null }

function pendingLine(pending: Pending | null): string {
  if (!pending) return "Working…"
  const action: Record<string, string> = {
    encrypt: "Encrypting the project", decrypt: "Decrypting the project", rotate: "Re-encrypting the project", unlock: "Unlocking the project",
    lock: "Locking the project", passphrase: "Changing the passphrase", recovery: "Making a new recovery secret",
  }
  if (!pending.event || pending.event.type === "accepted") return `${action[pending.action] ?? "Working"}…`
  const phase: Record<string, string> = {
    preparing: "Getting the project ready", validating: "Checking the project's files", mounting: "Opening the encrypted files",
    copying: pending.action === "decrypt" ? "Decrypting files" : "Encrypting files",
    verifying: "Checking the new copy", committing: "Saving the change", opening: "Opening the project",
    cleaning_up: "Cleaning up", waiting: "Waiting for the project's work to finish",
    protecting_history: "Encrypting the project's history", compacting_history: "Compacting the project's history",
    updating_project_storage: "Updating the project's files", finishing_storage_change: "Finishing up",
  }
  const event = pending.event
  const counts = [
    ...(event.files_total > 0 ? [`${event.files_done.toLocaleString()} of ${event.files_total.toLocaleString()} files`] : event.files_done > 0 ? [`${event.files_done.toLocaleString()} files so far`] : []),
    ...(event.bytes_total > 0
      ? [
          event.bytes_done < event.bytes_total && bytes(event.bytes_done) === bytes(event.bytes_total)
            ? `${bytes(event.bytes_done)} of ${bytes(event.bytes_total)} (${bytes(event.bytes_total - event.bytes_done)} left)`
            : `${bytes(event.bytes_done)} of ${bytes(event.bytes_total)}`,
        ]
      : event.bytes_done > 0
        ? [`${bytes(event.bytes_done)} so far`]
        : []),
  ]
  const said = phase[event.phase] ?? "Working"
  return counts.length ? `${said}, ${counts.join(", ")}` : `${said}…`
}

export function Recovery({ secret, onDone, disabled = false }: { secret: string; onDone: () => void; disabled?: boolean }) {
  const [saved, setSaved] = useState(false)
  const shown = useRef<HTMLElement>(null)
  // Shown once, so never out of sight, wherever in the drawer it was asked for.
  useEffect(() => shown.current?.scrollIntoView({ block: "nearest" }), [])
  const download = () => {
    const url = URL.createObjectURL(new Blob([`${secret}\n`], { type: "text/plain;charset=utf-8" }))
    const link = document.createElement("a")
    link.href = url
    link.download = "cozy-project-recovery.txt"
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 60_000)
  }
  const print = () => {
    const paper = window.open("", "_blank", "popup,width=520,height=360")
    if (!paper) return
    paper.document.title = "Cozy project recovery"
    const title = paper.document.createElement("h1")
    title.textContent = "Project recovery secret"
    const hint = paper.document.createElement("p")
    hint.textContent = "Keep this somewhere away from the computer your project is on."
    const code = paper.document.createElement("pre")
    code.style.whiteSpace = "pre-wrap"
    code.style.overflowWrap = "anywhere"
    code.textContent = secret
    paper.document.body.replaceChildren(title, hint, code)
    paper.addEventListener("afterprint", () => paper.close(), { once: true })
    paper.print()
  }
  return (
    <section ref={shown} className="sect recovery" aria-label="Save recovery secret">
      <h3>Save your recovery secret</h3>
      <p>Save this somewhere safe. It unlocks the project if you lose your passphrase, and this is the only time you'll see it. Keep it on your phone, in a password manager, or on paper, away from this computer.</p>
      <pre className="yaml" style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{secret}</pre>
      <Suspense fallback={null}>
        <QRCode value={secret} size={180} title="Scan to save the recovery secret on your phone or another device" />
      </Suspense>
      <div className="row">
        <CopyButton text={secret} title="Copy the recovery secret" />
        <button className="tb" type="button" onClick={download}>Download</button>
        <button className="tb" type="button" onClick={print}>Print</button>
      </div>
      <label><input type="checkbox" checked={saved} onChange={(event) => setSaved(event.target.checked)} /> I saved this somewhere away from this computer</label>
      <div className="row"><button className="tb primary" type="button" disabled={!saved || disabled} onClick={onDone}>Done</button></div>
    </section>
  )
}

const MINUTE = 60, HOUR = 60 * MINUTE
/** What a project is left unlocked for: with nothing done in it, and at most. */
const UNUSED: [seconds: number, words: string][] = [[5 * MINUTE, "5 minutes"], [30 * MINUTE, "30 minutes"], [2 * HOUR, "2 hours"], [8 * HOUR, "8 hours"], [0, "Never"]]
const AT_MOST: [seconds: number, words: string][] = [[HOUR, "1 hour"], [4 * HOUR, "4 hours"], [12 * HOUR, "12 hours"], [24 * HOUR, "1 day"], [0, "Never"]]

function LockAfter({ label, value, choices, onChange }: { label: string; value: number; choices: typeof UNUSED; onChange: (seconds: number) => void }) {
  return (
    <label>
      {label}
      <select className="field" value={value} onChange={(event) => onChange(Number(event.target.value))}>
        {choices.map(([seconds, words]) => <option key={seconds} value={seconds}>{words}</option>)}
      </select>
    </label>
  )
}

/** Said where a project is encrypted, before anything of it is shown: an ordinary window keeps what it showed. */
export const PrivateWindow = () => <p>Open an encrypted project only in the private window that <code>cozy open</code> opens.</p>

/** A new passphrase, typed twice. */
export function NewPassphrase({ label = "Passphrase", passphrase, confirmation, onPassphrase, onConfirmation, disabled = false }: { label?: string; passphrase: string; confirmation: string; onPassphrase: (value: string) => void; onConfirmation: (value: string) => void; disabled?: boolean }) {
  return (
    <>
      <label>{label}<input className="field" type="password" maxLength={4096} autoComplete="new-password" value={passphrase} disabled={disabled} onChange={(event) => onPassphrase(event.target.value)} /></label>
      <label className="said-beside">
        Again
        <input className="field" type="password" maxLength={4096} autoComplete="new-password" value={confirmation} disabled={disabled} onChange={(event) => onConfirmation(event.target.value)} />
        {confirmation !== "" && passphrase !== confirmation && <span className="beside" role="alert">The passphrases don't match.</span>}
      </label>
    </>
  )
}

/** A project's encryption: on and off, lock and unlock, its passphrase and recovery secret (in Project settings, cl-1097). */
export function VaultBody({ id, autoFocus = false }: { id: string; autoFocus?: boolean }) {
  const { client, outbox, bridge, retireProject } = useConnection()
  const queries = useQueryClient()
  const { data: status, error, refetch } = useQuery(vaultQuery(client, id))
  const pending = useSignal(outbox.owed)
  const lockingSet = useSignal(lockingProjects)
  const lockingHere = lockingSet.has(id)
  const ask = useAsk()
  const [operation, setOperation] = useState<Pending | null>(null)
  const [skipped, setSkipped] = useState<string[]>([])
  const [passphrase, setPassphrase] = useState("")
  const [confirmation, setConfirmation] = useState("")
  const [recovery, setRecovery] = useState("")
  const [credential, setCredential] = useState<"passphrase" | "recovery">("passphrase")
  // `locked`: the change that made it ended with the project locked, so it's shown all the same.
  const [newRecovery, setNewRecovery] = useState<{ secret: string; locked: boolean } | null>(null)
  const [unfinished, setUnfinished] = useState<string | null>(null)
  const [sourceRemoved, setSourceRemoved] = useState(false)
  const ended = useSignal(endedByLock).has(id)
  const [idle, setIdle] = useState(30 * MINUTE)
  const [maximum, setMaximum] = useState(0)
  /** Open since before Cozy restarted: a change to its keys needs the passphrase once more. */
  const [again, setAgain] = useState(false)
  const failed = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!ask.error) return
    if (ask.error instanceof ApiError && ask.error.body.code === "vault_reauth_required") setAgain(true)
    failed.current?.scrollIntoView({ block: "nearest" })
  }, [ask.error])
  const mounted = useRef(false)
  const request = useRef<AbortController | null>(null)
  // A passphrase or recovery secret typed, one shown once, or an operation going: no reload's to lose.
  useReloadHold(Boolean(operation) || passphrase !== "" || confirmation !== "" || recovery !== "" || newRecovery !== null)
  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false; request.current?.abort(); request.current = null }
  }, [])

  useEffect(() => {
    if (status?.state === "plain" || (status?.encrypted && status.state !== "unlocked")) {
      setPassphrase(""); setConfirmation(""); setRecovery(""); setNewRecovery((shown) => (shown?.locked ? shown : null))
    }
  }, [status?.encrypted, status?.state])
  useEffect(() => {
    if (!status || status.state === "plain") setSourceRemoved(false)
  }, [status?.encrypted, status?.state])
  useEffect(() => {
    if (!status || error || (status.encrypted && status.state !== "unlocked")) setSkipped([])
  }, [status?.encrypted, status?.state, error])

  const change = (action: string, fields: Partial<VaultAsk> = {}) => ask.run(async () => {
    if (action === "lock") {
      if (!beginProjectLock(id)) return undefined
    }
    if (action === "encrypt") setSourceRemoved(false)
    setPassphrase(""); setConfirmation(""); setRecovery("")
    setSkipped([]); setUnfinished(null)
    setOperation({ action, event: null })
    const stop = new AbortController()
    request.current = stop
    const epoch = bridge.projectEpoch(id)
    try {
      const answer = await client.vaultChange(id, { action, ...fields }, (event) => {
        if (mounted.current) setOperation({ action, event })
      }, stop.signal)
      if (action === "lock") {
        await applyVaultLock(queries, bridge, retireProject, id, epoch, answer)
        return answer.vault
      }
      if (!mounted.current) { delete answer.recovery_secret; return answer.vault }
      if (action === "unlock") setAgain(false)
      sayEnded(id, answer.ended)
      if (action === "decrypt") {
        // The mutation reply cannot reopen a view: a concurrent conversion or lock
        // may already have superseded it. The status query verifies current storage.
        setNewRecovery(null)
        delete answer.recovery_secret
        await queries.invalidateQueries({ queryKey: vaultKey(id) })
        await queries.invalidateQueries({ queryKey: ["projects"] })
        if (answer.skipped_files?.length) {
          const completed = bridge.projectEpoch(id)
          const current = await client.vault(id)
          if (mounted.current && !current.encrypted && current.state === "plain" && bridge.projectEpoch(id) === completed) setSkipped(answer.skipped_files)
        }
        return answer.vault
      }
      if (bridge.projectEpoch(id) !== epoch) {
        // Conversion/rekey can briefly close their own view. Recheck that completed
        // project before showing what it says; an unrelated lock suppresses late replies.
        // Not a recovery secret Calcifer still answers with: nothing shows it again.
        const completed = bridge.projectEpoch(id)
        const current = await client.vault(id)
        const late = !current.encrypted || current.state !== "unlocked" || bridge.projectEpoch(id) !== completed
        if (!mounted.current || !["encrypt", "rotate"].includes(action) || (late && !answer.recovery_secret)) {
          delete answer.recovery_secret
          await queries.invalidateQueries({ queryKey: vaultKey(id) })
          return current
        }
        answer.vault = current
      }
      queries.setQueryData(vaultKey(id), answer.vault)
      if (answer.recovery_secret) setNewRecovery({ secret: answer.recovery_secret, locked: answer.vault.state !== "unlocked" })
      setUnfinished(answer.unfinished ?? null)
      if (action === "encrypt") setSourceRemoved(!answer.unfinished)
      if (answer.skipped_files?.length) setSkipped(answer.skipped_files)
      delete answer.recovery_secret
      await queries.invalidateQueries({ queryKey: ["projects"] })
      return answer.vault
    } finally {
      if (action === "lock") endProjectLock(id)
      if (request.current === stop) request.current = null
      stop.abort()
      if (mounted.current) setOperation(null)
    }
  })
  // Open already, it keeps the times it was opened with.
  const timeout = () => (once ? {} : { idle_timeout_s: idle, max_duration_s: maximum })
  const submit = (event: FormEvent, action: string) => {
    event.preventDefault()
    const by = action === "unlock" && byRecovery ? { recovery_secret: recovery } : { passphrase }
    void change(action, action === "unlock" || action === "encrypt" ? { ...by, ...timeout() } : by)
  }
  const timeoutControls = (
    <details className="sect">
      <summary>When to lock again</summary>
      <LockAfter label="Not used for" value={idle} choices={UNUSED} onChange={setIdle} />
      <LockAfter label="Even in use, after" value={maximum} choices={AT_MOST} onChange={setMaximum} />
    </details>
  )
  const passwordControls = <NewPassphrase label={status?.encrypted ? "New passphrase" : undefined} passphrase={passphrase} confirmation={confirmation} onPassphrase={setPassphrase} onConfirmation={setConfirmation} />
  const byRecovery = credential === "recovery"
  const once = again && status?.state === "unlocked"

  const unlockForm = (
    <form className="stack" onSubmit={(event) => submit(event, "unlock")}>
      {!byRecovery
        ? <label>Passphrase<input className="field" type="password" autoFocus={autoFocus} maxLength={4096} autoComplete="current-password" value={passphrase} onChange={(event) => setPassphrase(event.target.value)} /></label>
        : <label>Recovery secret<input className="field" type="password" autoFocus maxLength={4096} autoComplete="off" spellCheck={false} value={recovery} onChange={(event) => setRecovery(event.target.value)} /></label>}
      {!once && timeoutControls}
      <div className="row center">
        <button className="tb primary" type="submit" disabled={ask.busy || !(byRecovery ? recovery : passphrase)}>{once ? "Continue" : "Unlock project"}</button>
        <button className="more" type="button" disabled={ask.busy} onClick={() => { setCredential(byRecovery ? "passphrase" : "recovery"); setPassphrase(""); setRecovery("") }}>{byRecovery ? "Use the passphrase" : "Lost the passphrase?"}</button>
      </div>
    </form>
  )

  if (client.transport.channel) return <p>You can only change a project's encryption on the computer it's on. Open the project there.</p>
  if (!status) return <><p>Checking whether this project is locked…</p><Failure error={error} /><button className="tb" type="button" onClick={() => void refetch()}>Try again</button></>
  const unlocked = status.state === "unlocked"
  return (
    <div className="stack" style={{ overflowWrap: "anywhere" }} data-vault-state={status.state}>
      <p>{!status.encrypted ? "This project isn't encrypted. Its files are ordinary files on this computer." : unlocked ? "This project is unlocked." : status.state === "locking" ? (status.holding === "runs" ? "Locking: a run is still finishing. The project locks once it ends." : status.holding === "view" ? "Locking: the project's files are still being closed. It's locked once that's done." : status.holding === "files" ? `Couldn't lock the project yet: ${status.held_by || "another app"} still has one of its files open. Close it, then try again.` : status.holding === "left" ? "The project isn't locked: its files are still open from before Cozy last started. Lock it to close them." : "The project isn't locked yet.") : status.state === "storage_update_required" ? "The project isn't locked: the last change to its encryption isn't finished, or its folder was copied with unencrypted files in it. If nothing is running, unlock the project and Cozy sees to it." : "This project is locked."}</p>
      <div ref={failed}>{once && <p className="warn" role="alert">Cozy has restarted since this project was unlocked. Enter its passphrase once more, then try again.</p>}{!(ask.error instanceof ApiError && ask.error.body.code === "vault_reauth_required") && <Failure error={ask.error} plain />}</div>
      {once && unlockForm}
      {status.kept?.map((line) => <p className="warn" key={line}>{line}</p>)}
      {sourceRemoved && !error && status.encrypted && unlocked && <p>The unencrypted copy of the project was removed. Special tools can still read it until the disk reuses its space. If the project was open in a normal browser window, clear that browser's cache and its data for this page too.</p>}
      {ended && !unlocked && <p className="muted">Locking the project stopped what was being made. Unlock it and render again.</p>}
      {skipped.length > 0 && !error && (!status.encrypted || unlocked) && <div className="warn">
        <p>Done, but these files were missing, so Cozy skipped them:</p>
        <ul>{skipped.map((file, at) => <li key={`${at}:${file}`}><code>{file}</code></li>)}</ul>
      </div>}
      {unfinished && <p className="warn">{unfinished}</p>}
      {newRecovery && (newRecovery.locked || (status.encrypted && unlocked)) && <Recovery secret={newRecovery.secret} onDone={() => setNewRecovery(null)} />}
      {!status.encrypted ? (
        <form className="stack" onSubmit={(event) => submit(event, "encrypt")}>
          <p className="warn">Once the encrypted copy is verified, Cozy removes the unencrypted project. Other unencrypted copies made earlier, backups and shared cache copies aren't erased. Remove or secure those yourself.</p>
          <PrivateWindow />
          {passwordControls}
          {timeoutControls}
          <button className="tb primary" type="submit" disabled={ask.busy || !passphrase || passphrase !== confirmation || pending.count > 0}>Encrypt project</button>
        </form>
      ) : status.state === "locking" ? (
        <>
          {status.holding !== "runs" && status.holding !== "view" && (
            <button className="tb" type="button" disabled={ask.busy || lockingHere} onClick={() => void change("lock")}>{status.holding === "left" ? "Lock" : "Try locking again"}</button>
          )}
          {status.holding !== "left" && unlockForm}
        </>
      ) : !unlocked ? (
        unlockForm
      ) : (
        <>
          {pending.count > 0 && <p className="muted">Wait for your edits and uploads to finish saving, then lock it.</p>}
          <button className="tb" type="button" disabled={ask.busy || lockingHere || pending.count > 0} onClick={() => void change("lock")}>Lock project</button>
          {!once && <>
            <details className="sect"><summary>Change passphrase</summary><form className="stack" onSubmit={(event) => submit(event, "passphrase")}>{passwordControls}<button className="tb" type="submit" disabled={ask.busy || !passphrase || passphrase !== confirmation}>Save passphrase</button></form></details>
            <details className="sect"><summary>Replace recovery secret</summary><p>The old recovery secret may still unlock copies of this project's keys made before you replace it.</p><button className="tb" type="button" disabled={ask.busy} onClick={() => void change("recovery")}>Make a new recovery secret</button></details>
            <details className="sect"><summary>Decrypt project</summary><p>This turns the project back into ordinary, unencrypted files. The project keeps all its files and history. First close any other app that has its files open.</p><button className="tb" type="button" disabled={ask.busy || pending.count > 0} onClick={() => void change("decrypt")}>Decrypt project</button></details>
            <details className="sect"><summary>Change the encryption key</summary><p>Cozy re-encrypts every file the project keeps, and its history, with a new key. This can take a while and needs some free disk space while it runs.</p><form className="stack" onSubmit={(event) => submit(event, "rotate")}>{passwordControls}<button className="tb" type="submit" disabled={ask.busy || !passphrase || passphrase !== confirmation || pending.count > 0}>Re-encrypt project</button></form></details>
          </>}
        </>
      )}
      {ask.busy && <p role="status">{pendingLine(operation)}</p>}
    </div>
  )
}

export function ProjectLocked({ id, children }: { id: string; children?: ReactNode }) {
  return <main className="gate"><section style={{ maxWidth: 520, width: "100%", textAlign: "left" }}><h1>Encrypted project</h1>{children}<VaultBody key={id} id={id} autoFocus /></section></main>
}
