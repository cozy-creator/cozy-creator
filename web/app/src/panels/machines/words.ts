import { ENDING_COSTS, type GpuHeat, type Machine } from "../../api/calcifer"
import { bytes, span, usd } from "../format"

/** A machine's name as people read it: this computer's is `local` in the terminal alone. */
export const shownMachine = (name: string) => (name === "local" ? "This computer" : name)

/** The same within a sentence. */
export const machineInWords = (name: string) => (name === "local" || name === "This computer" ? "this computer" : name)

/** What `name` in a route means: a machine's name, former name or rental id. */
export const named = (machine: Machine, name: string) => [machine.name, machine.alias, machine.rental_id].some((known) => known?.toLowerCase() === name.toLowerCase())

/** What people see it called: its name, or until its Hub names the host a rental is placed on, what's being rented (cl-888). */
export const called = (machine: Machine) => machine.placeholder ?? shownMachine(machine.name)

/** What a command names it by: its name, or while it has none, its rental id. */
export const handle = (machine: Machine) => (machine.placeholder ? (machine.rental_id ?? machine.name) : machine.name)

/** What it's called in a route that must survive a rename: its rental id, else its name. */
export const stableName = (machine: Machine) => machine.rental_id ?? machine.name

/** `gpus` cards `sku` as people read them, counted from two on: `RTX A4000`, `2× RTX 4090`. */
export const cards = (sku: string, gpus?: number | null) => `${(gpus ?? 1) > 1 ? `${gpus}× ` : ""}${sku.replaceAll(/[-_]/g, " ").toUpperCase()}`

/** `Renting an RTX 4090…`, as Calcifer says a rental that its Hub hasn't named yet (`Machine.placeholder`). */
export const rentingWords = (sku: string, gpus?: number | null) => {
  const what = cards(sku, gpus)
  return `Renting ${/^\d+×/.test(what) ? "" : /^[AEFHILMNORSX8]/.test(what) ? "an " : "a "}${what}…`
}

export const gpusWords = (machine: Machine) => {
  const gpus = machine.status?.gpus
  const many = (count: number) => (count > 1 ? `${count}× ` : "")
  if (gpus?.length) return `${many(gpus.length)}${gpus[0].name}${gpus[0].memory_bytes ? ` · ${bytes(gpus[0].memory_bytes)}` : ""}`
  const rental = machine.rental
  if (!rental || !rental.gpus || rental.accelerator.toLowerCase() === "cpu") return rental ? "CPU" : ""
  return `${many(rental.gpus)}${rental.accelerator}`
}

/** Whether `machine` downloads something to start with, whose row says how far that is. */
export const fetchesToStart = (machine: Machine) => (machine.operations ?? []).some((operation) => operation.kind === "download")

/** Its state in a word or two, with why where that's known: `Ready`, `Starting up (pulling the image)`, `Ending (vast stopped
 *  it)`. A rental is up, ending or ended, never offline in between (Paul 11-17). */
export function stateWords(machine: Machine, now: number): string {
  if (machine.broken && machine.state !== "ended") return `Not working (${machine.broken.message.replace(/\.$/, "")})`
  const unverified = machine.unverified ? " (may be out of date)" : ""
  switch (machine.state) {
    case "booting":
      return `Starting up${machine.boot && !fetchesToStart(machine) ? ` (${machine.boot})` : ""}${unverified}`
    case "ready": {
      const since = machine.rental?.unreachable_since_ms
      if (since) return `The Hub hasn't reached it for ${span((now - since) / 1000)}${unverified}`
      if (machine.unreachable_since_ms) return `Not responding for ${span((now - machine.unreachable_since_ms) / 1000)}${unverified}`
      return `Ready${unverified}`
    }
    case "ending":
      return machine.reason ? `Ending (${machine.reason})` : "Ending"
    case "ended":
      return "Ended"
    case "stopped":
      return machine.disk_full ? "Stopped, the disk is full" : "Stopped, starts when needed"
    default:
      return "State unknown"
  }
}

/** What a rental that's ending waits for, and what it costs. Whether its Hub has the request, only `end_unconfirmed` says. */
export const endingWords = (machine: Machine) =>
  machine.end_unconfirmed
    ? machine.end_unconfirmed
    : machine.ending
      ? `Ending once this finishes: ${machine.ending}`
      : ENDING_COSTS

/** Why nothing runs on it, and what becomes of it (cl-977). */
export function brokenWords(machine: Machine): string {
  const broken = machine.broken
  if (!broken || machine.state === "ended") return ""
  const then =
    machine.kind !== "rental"
      ? "Cozy won't send it work. It stops after 2 idle minutes, and checks itself again the next time it's needed."
      : machine.status?.phase === "releasing"
        ? "It's ending itself."
        : broken.code === "key_lost"
          ? "Nothing can be sent to it any more. End it: it costs money until then."
          : broken.code === "silent_after_update"
            ? "Cozy is ending it, since it costs money and can't do any work."
            : "Cozy won't send it work, and it ends itself once nothing is running on it."
  return `This machine can't run anything right now: ${broken.message.replace(/\.$/, "")}. ${then}`
}

/** How a GPU was held back, for heat (cl-913) or at a power limit its host set (cl-1161): `for 64% of its last run (89 °C, 1400 of
 * 2520 MHz)`, `to 160 W of its 450 W by its host for 98% of its last run (876 of 3105 MHz)`. */
export const heatWords = (hot: GpuHeat) => {
  const share = `for ${Math.round(hot.share * 100)}% of its last run`
  const replayed = hot.replayed ? " (replayed readings)" : ""
  return hot.power_limit_w
    ? `to ${hot.power_limit_w} W of its ${hot.power_default_w} W by its host ${share} (${hot.sm_mhz_mean} of ${hot.sm_mhz_limit} MHz)${replayed}`
    : `${share} (${hot.temperature_max_c} °C, ${hot.sm_mhz_mean} of ${hot.sm_mhz_limit} MHz)${replayed}`
}

/** What held a GPU back, as a sentence's start. */
const heldBy = (hot: GpuHeat) => (hot.power_limit_w ? `GPU ${hot.gpu} held` : `GPU ${hot.gpu} slowed down from heat`)

/** What makes its runs slow now (cl-913): a GPU throttled for heat or held to its host's power limit.
 * Red wherever it shows. */
export function slowWords(machine: Machine): string[] {
  const status = machine.status
  if (!status || machine.state === "ended") return []
  return (status.heat ?? []).map((hot) => `${heldBy(hot)} ${heatWords(hot)}`)
}

export const kindWords = (machine: Machine) =>
  machine.kind === "local" ? "This computer" : machine.kind === "peer" ? "Peer computer" : "Rental"

/** Whether `machine` currently has active user work (running/queued runs, other clients' runs, or non-speculative downloads/installs). */
export function isMachineBusy(machine: Machine): boolean {
  if (machine.running > 0 || machine.queued > 0) return true
  const status = machine.status
  if (!status) return false
  if ((status.runs ?? []).some((held) => held.state === "running" || held.state === "starting" || held.state === "preparing" || held.state === "queued")) return true
  if ((status.others ?? []).length > 0) return true
  if ((status.activity ?? []).some((operation) => !operation.speculative)) return true
  return false
}

/** Its runs, every computer's: Calcifer counts one it sent as running, but only the machine says which of those run and which wait (cl-1193). */
export function runCounts(machine: Machine): { running: number; queued: number } {
  const runs = machine.status?.runs
  const others = machine.status?.others ?? []
  const theirs = others.filter((other) => other.running).length
  const total = machine.running + machine.queued
  const running = (runs ? Math.min(total - others.length, runs.filter((held) => held.state === "running" && (!held.run || held.run.kind === "call")).length) : machine.running - theirs) + theirs
  return { running, queued: total - running }
}

/** When an idle machine ends itself; omitted while actively running user jobs (Owner decision 2026-12-18), and once it ends or is broken,
 *  which say themselves what becomes of it. */
export function endsWords(machine: Machine, now: number): string {
  if (machine.state !== "ready" || machine.broken || isMachineBusy(machine)) return ""
  const deadline = machine.status?.idle_deadline_ms
  if (deadline != null) return deadline > now ? `Ends in ${span((deadline - now) / 1000)} if it stays idle` : "Ending now"
  return machine.status && machine.kind === "rental" ? "Ends 15 minutes after its last run" : ""
}

/** What keeps it up that is no job, as it says (cl-1193): `An SSH session is open`, `Kept running 2m ago`. */
export function holdWords(machine: Machine, now: number): string[] {
  const status = machine.status
  if (!status || machine.state === "ended") return []
  const ssh = status.ssh_sessions ? [status.ssh_sessions === 1 ? "An SSH session is open" : `${status.ssh_sessions} SSH sessions are open`] : []
  const kept = status.kept_alive_ms != null ? [`Kept running ${span((now - status.kept_alive_ms) / 1000)} ago`] : []
  return [...ssh, ...kept]
}

/** What it has cost so far: `$1.20 so far`, `About $1.20 so far` while that's an estimate. */
export function spentWords(machine: Machine): string {
  const rental = machine.rental
  if (rental?.spend_usd_micros == null) return ""
  const spent = usd(rental.spend_usd_micros)
  return rental.spend_basis === "charged" ? `${spent} so far` : rental.spend_basis === "unmetered" ? `${spent} so far (not metered)` : `About ${spent} so far`
}
