import { useQuery, useQueryClient } from "@tanstack/react-query"
import { type FormEvent, useEffect, useRef, useState } from "react"
import { useParams } from "react-router-dom"
import { useShowGpus } from "../../api/gpus"
import { machineQuery, machinesQuery } from "../../api/queries"
import { useConnection } from "../../app/Connection"
import { useTo } from "../../app/Shell"
import type { Machine, MachineUpdate } from "../../api/calcifer"
import { Copyable } from "../../ui/Copyable"
import { Failure, KV, Section, useAsk, useNow } from "../common"
import { DrawerFrame } from "../Drawer"
import { span } from "../format"
import { Disk, FullDisk } from "./Disk"
import { End } from "./End"
import { Gpus } from "./Gpus"
import { Models, Packages } from "./Installed"
import { MachineLogs } from "./MachineLogs"
import { Queue } from "./Queue"
import { RenderCheck, Spec, useRenderMachines } from "./RenderHere"
import { settled, statusWord, target, waitWords, workWords } from "../runs/words"
import { brokenWords, called, endsWords, holdWords, isMachineBusy, kindWords, machineInWords, named, runCounts, shownMachine, spentWords } from "./words"
import "./MachineDrawer.css"

/** Its idle clock renewed (`cozy machine keepalive`), which only a person asks for: a rental ends 15 minutes after its last job. */
function KeepRunning({ machine }: { machine: Machine }) {
  const { client } = useConnection()
  const ask = useAsk()
  if (machine.kind !== "rental" || machine.state !== "ready") return null
  return (
    <>
      <button type="button" className="tb" title="Restart its 15-minute idle timer" disabled={ask.busy} onClick={() => void ask.run(() => client.keepAlive(machine.name))}>
        Keep running
      </button>
      <Failure error={ask.error} lead="Couldn't keep it running" />
    </>
  )
}

/** To a release, by version: dev builds stay in the CLI. Nothing named moves it to its Hub's target. */
function Update({ machine }: { machine: Machine }) {
  const { client } = useConnection()
  const ask = useAsk()
  const [engine, setEngine] = useState("")
  const [said, setSaid] = useState("")
  const asked = useRef<{ body: string; key: string } | null>(null)

  const status = machine.status

  const update = (event: FormEvent) => {
    event.preventDefault()
    const body: MachineUpdate = {}
    if (engine.trim()) body.engine = { version: engine.trim() }
    const text = JSON.stringify(body)
    if (asked.current?.body !== text) asked.current = { body: text, key: `update-${crypto.randomUUID()}` }
    const { key } = asked.current
    void ask.run(async () => {
      const updating = await client.updateMachine(machine.name, body, key)
      asked.current = null
      // Its update is a job of the machine's (cl-1028), listed under its jobs as it goes.
      if (updating.run) setSaid(`Updating to ${updating.target}: it shows under Its jobs.`)
      else setSaid(`Already up to date (${updating.target}).`)
    })
  }

  return (
    <details className="sect">
      <summary>Update</summary>
      <form className="stack" onSubmit={update}>
        <label>
          Cozy
          <input className="field" spellCheck={false} placeholder={status?.version || "The Hub's recommended version"} value={engine} onChange={(event) => setEngine(event.target.value)} />
        </label>
        <div className="row end">
          <button type="submit" className="tb" disabled={ask.busy}>
            {engine ? "Update" : "Update to the recommended version"}
          </button>
        </div>
      </form>
      {machine.kind === "local" && engine.trim() && <p className="muted">Cozy switches to that version the next time you use it from a terminal.</p>}
      {said && <p className="muted">{said}</p>}
      <Failure error={ask.error} lead={`Couldn't update ${machineInWords(called(machine))}`} />
    </details>
  )
}

/** All the rest it knows, shown when its Details is: versions, addresses and keys, updating it, its logs (Paul 11-12: its face is its
 *  spec, what it's doing, when it ends, and what to do with it; 11-16: then its GPUs, disk, packages and models; its queue stands before them). */
function Details({ machine, now }: { machine: Machine; now: number }) {
  const ended = machine.state === "ended"
  const status = machine.status
  const rental = machine.rental
  const peers = machine.peers ?? []
  const reachability = machine.kind === "local"
    ? machine.reach
      ? peers.length
        ? `Reachable at ${machine.reach} by ${peers.map((peer) => peer.name).join(", ")}`
        : `Reachable at ${machine.reach}`
      : "This computer only"
    : ""
  const pairingOpen = machine.pairing_open_until_ms && machine.pairing_open_until_ms > now
    ? `Pairing open until ${new Date(machine.pairing_open_until_ms).toLocaleTimeString()}`
    : ""
  return (
    <div className="sect machine-details">
      <KV
      rows={[
        ["Type", machine.kind !== "local" && kindWords(machine)],
        ["In the terminal", machine.kind === "local" && <code>{machine.name}</code>],
        ["Running for", rental ? span((now - rental.rented_at_ms) / 1000) : status && span((now - status.started_at_ms) / 1000)],
        ["Cozy", status && `${status.version}${status.dev ? " (dev)" : ""}`],
        ["Executor", status?.executor_backend],
        ["RC", machine.rc && `${machine.rc.rc} ${machine.rc.state}: ${machine.rc.detail}`],
        ["Update", status?.update],
        ["Disk", !status?.disk_total_bytes && rental?.disk_gb ? `${rental.disk_gb}GB` : ""],
        ["Address", machine.address],
        ["Fingerprint", machine.fingerprint],
        ["Reachability", reachability],
        ["Pairing", pairingOpen],
        ["Location", rental?.placement_note],
        ["Last attempt failed", machine.attempt?.replaced?.failure],
        ["Why it failed", rental?.failure],
        ["Why it ended", machine.reason],
        ["Couldn't end", machine.end_failed],
      ]}
      />
      {Boolean(peers.length) && (
        <Section title="Admitted peers">
          <ul className="rows">
            {peers.map((peer) => (
              <li className="heldrow" key={peer.public_key}>
                <span className="nm">{peer.name}</span>
                <small>{[peer.tier, new Date(peer.added_at_ms).toLocaleDateString()].join(" · ")}</small>
              </li>
            ))}
          </ul>
        </Section>
      )}
      {machine.ssh && (
        <Section title="SSH">
          <Copyable text={machine.ssh.line} />
        </Section>
      )}
      {Boolean(machine.jobs?.length) && (
        <Section title="Its jobs">
          <ul className="rows">
            {machine.jobs?.map((job) => {
              const detail = !settled(job) ? workWords(job, now) || waitWords(job.waiting) : ""
              return (
                <li className="heldrow" key={job.id} data-job={job.target}>
                  <span className="nm">{target(job)}</span>
                  <small>{[statusWord(job), detail, job.reason?.message].filter(Boolean).join(" · ")}</small>
                </li>
              )
            })}
          </ul>
        </Section>
      )}
      {machine.state === "ready" && machine.kind !== "peer" && <Update machine={machine} />}
      {!ended && machine.kind !== "peer" && <MachineLogs machine={machine} />}
    </div>
  )
}

/** What it's doing, in runs, every computer's, what it's cost so far, and when it ends. */
function Doing({ machine, now }: { machine: Machine; now: number }) {
  const { running, queued } = runCounts(machine)
  const jobs = running + queued ? `${running} running, ${queued} queued` : machine.state === "ready" ? "Nothing running" : ""
  const ends = [endsWords(machine, now), ...holdWords(machine, now)].filter(Boolean).join(" · ")
  const spent = machine.state === "booting" ? "" : spentWords(machine)
  if (!jobs && !spent && !ends) return null
  return (
    <p className="doing-now">
      {jobs && <span>{jobs}</span>}
      {spent && <span className="muted">{spent}</span>}
      {ends && <span className={machine.status?.idle_deadline_ms && !isMachineBusy(machine) ? "warn" : "muted"}>{ends}</span>}
    </p>
  )
}

/** One machine, read from the live list while it's in it: reading it alone would start `local`. */
export function MachineDrawer() {
  const { client, stream } = useConnection()
  useShowGpus(stream)
  const queries = useQueryClient()
  const to = useTo()
  const name = useParams().name ?? ""
  const { data: list } = useQuery(machinesQuery(client))
  const listed = list?.machines.find((machine) => named(machine, name))
  const { data: record, error } = useQuery({ ...machineQuery(client, name), enabled: Boolean(list && !listed) })
  // Its record is what the list last said: once it leaves the list (it ended), that shows until the record is read again.
  useEffect(() => {
    if (listed) queries.setQueryData(machineQuery(client, name).queryKey, listed)
  }, [queries, client, name, listed])
  const machine = listed ?? record
  const now = useNow(Boolean(machine && machine.state !== "ended"))
  const { chosen } = useRenderMachines()
  const [details, setDetails] = useState(false)

  if (!machine) {
    return (
      <DrawerFrame title={shownMachine(name)} back={to("machines")}>
        <Failure error={error} lead={`Couldn't read ${machineInWords(name)}`} />
      </DrawerFrame>
    )
  }

  const ended = machine.state === "ended"
  const here = chosen.includes(machine.name)
  return (
    <DrawerFrame title={called(machine)} back={to("machines")}>
      <div className={`machine-head ${here ? "render-here" : ""}`}>
        <Spec machine={machine} now={now} name={false} />
        <div className="checks">
          {((!ended && machine.state !== "ending") || here) && <RenderCheck name={machine.name} called={called(machine)} />}
          <button type="button" className="more" aria-expanded={details} onClick={() => setDetails(!details)}>
            Details
          </button>
        </div>
      </div>
      {ended && <p className="muted">Ended. It costs nothing more, and results already downloaded stay on this computer.</p>}
      {machine.state === "booting" && machine.kind === "rental" && (
        <p className="muted">
          You pay only once it's ready, and it keeps starting if you close this page.
          {machine.attempt?.replaced && ` The last one didn't start, so this is attempt ${machine.attempt.number}.`}
        </p>
      )}
      {machine.state === "ending" && machine.reason && (
        <p className="warn">It's ending ({machine.reason}), so it takes no runs. Its Hub destroys it, and it costs nothing after that.</p>
      )}
      {machine.needs_pairing && !ended && (
        <p className="warn">Pair again: on {machine.name} run <code>cozy machine share</code>, here <code>cozy machine join</code>.</p>
      )}
      {brokenWords(machine) && <p className="warn">{brokenWords(machine)}</p>}
      {machine.unreachable && !ended && <p className="muted">It didn't respond just now ({machine.unreachable}), so this is from its last report.</p>}
      {machine.disk_full && <FullDisk machine={machine} full={machine.disk_full} />}
      {!ended && <Doing machine={machine} now={now} />}
      <div className="machine-actions">
        <KeepRunning machine={machine} />
        <End machine={machine} />
      </div>
      {machine.status?.stuck?.map((stuck) => (
        <p className="warn" key={stuck.pid}>
          Process {stuck.pid} ({stuck.command}) was stopped but is stuck in the kernel{stuck.wchan ? ` (${stuck.wchan})` : ""}. What it's using stays in use until it exits.
        </p>
      ))}
      {details && <Details machine={machine} now={now} />}
      {!ended && machine.status && (
        <>
          <Queue machine={machine} status={machine.status} />
          <Gpus machine={machine} status={machine.status} />
          <Disk machine={machine} status={machine.status} />
          <Packages status={machine.status} />
          <Models status={machine.status} />
        </>
      )}
      {!ended && !machine.status && Boolean(machine.operations?.length) && <Queue machine={machine} />}
    </DrawerFrame>
  )
}
