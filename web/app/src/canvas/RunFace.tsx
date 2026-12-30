import { useQuery } from "@tanstack/react-query"
import { useEffect, useState } from "react"
import { Link } from "react-router-dom"
import type { Ahead, Machine, Operation, Run } from "../api/calcifer"
import { machinesQuery, runQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { useTo } from "../app/project"
import { useNow } from "../panels/common"
import { anchorOf, boxWaitWords, type Installing, useInstalling, useRewriter, useWaitsOn, waitingWords } from "../panels/machines/activity"
import { rentingWords, waitsForNew } from "../panels/machines/words"
import { ordinal } from "../panels/format"
import { attemptWords, byteProgress, bytesKind, phaseOf, rateWords, settled, size, stageParts, waitFor, waitReason, waitWords } from "../panels/runs/words"
import { useSignal } from "../ui/signal"
import { isRenderAsked, isRenderCanceling, type NodeRecord } from "./CanvasStore"
import { lookupTool } from "./autoRoute"
import { useCanvasStore, useElement } from "./context"
import { activeTakeOf, shownOf } from "./shown"

/**
 * A render on its way, as Paul wrote it (11-12), two plain lines and nothing else:
 *
 *     Jinhyeok - 3s / 2m 5s
 *     Denoising image - Step 7 / 8
 *
 * the machine, then once there's an estimate its time so far over the whole job's; then what it's doing in words, then how far within
 * that (step, frame, tokens, bytes), then its rate where there is one. No box, panel or bar. Cancel is a small control beside them.
 */
export interface Face {
  /** `queued`, `renting`, `install`, `download`, `work`, `result`, `canceling`, `canceled`, `failed`. */
  phase: string
  /** The machine, or what it's waiting to be placed on. */
  machine: string
  /** What it's doing: the words, which give way to a narrow box. */
  state: string
  /** How far within it and how fast (`frame 3 of 12`, `2GB of 7GB, 100MB/s`): never cut (cl-953). */
  count?: string
  /** The download or install it waits on, on its machine, which its words lead to: that alone shows how far it is (cl-1205, cl-1218). */
  leads?: { machine: string; on: string }
  /** Its machine paused it (cl-1707). */
  paused?: boolean
}

/** Where a box's "Waiting for download" or "Waiting for install" leads: its machine's drawer, at that one's row. */
export const leadsTo = (leads: NonNullable<Face["leads"]>) => `machines/${encodeURIComponent(leads.machine)}#${anchorOf(leads.on)}`

/** A span as Paul writes it: `3s`, `2m 5s`, `5m`, `1h 4m`. */
export function short(s: number): string {
  const all = Math.max(0, Math.round(s))
  if (all < 60) return `${all}s`
  if (all < 3600) return all % 60 ? `${Math.floor(all / 60)}m ${all % 60}s` : `${all / 60}m`
  const m = Math.floor((all % 3600) / 60)
  return m ? `${Math.floor(all / 3600)}h ${m}m` : `${Math.floor(all / 3600)}h`
}

const sentence = (said: string) => said.charAt(0).toUpperCase() + said.slice(1)

/** Bytes moving: `2.1GB of 7GB · 100MB/s`. */
const moving = (done: number, total: number, rate?: number | null) => `${total ? byteProgress(done, total) : size(done)}${rate ? ` · ${rateWords(rate)}` : ""}`

/** The whole job's time left, Calcifer's: once it ended, its result coming here. */
const leftOf = (run: Run) => (run.status === "completed" ? run.arriving?.eta_s : run.progress?.eta_s) ?? undefined

/** The run whose take is shown before its file is here, while that file comes: its box says so (Paul, 11-12: no take looks done before
 *  it's here). None for a file a machine keeps. */
export function useArriving(view: NodeRecord | undefined): number | undefined {
  const { client } = useConnection()
  const store = useCanvasStore()
  const shown = view ? shownOf(view) : null
  const number = shown?.absent ? shown.run : undefined
  const { data } = useQuery({ ...runQuery(client, store.projectId ?? "", number ?? 0), enabled: Boolean(store.projectId && number !== undefined) })
  return data && data.status === "completed" && owed(data) !== undefined ? number : undefined
}

/** Its results not here yet: their bytes. */
function owed(run: Run): number | undefined {
  const items = run.output.filter((item) => !item.stays && !item.checkpoint && !item.url)
  return items.length ? items.reduce((sum, item) => sum + item.length, 0) : undefined
}

export interface Seen {
  view: NodeRecord
  run?: Run
  machine?: Machine
  /** It waits for its person's word on a machine that came back as a new one. */
  cameBack?: boolean
  /** What its run waits on there: its package's install or its weights. */
  on?: Operation
  /** Its package installing before its run is sent, and on which machine. */
  installing?: Operation
  installingOn?: string
  /** Its prompt's rewriter coming to a machine first. */
  rewriter?: Installing
  /** The box it waits for: that one's render is that box's to show, not this one's (cl-905). */
  waits?: string
  /** What its machine prepares for it meanwhile: its code and weights, fetched ahead. */
  preparing?: Ahead
  /** The boxes ahead of it in its project's line. */
  ahead?: string[]
  canceling: boolean
  /** Someone waits for its answer (a chat's): it says what it waits for, whole, not its place in line. */
  whole?: boolean
  boxOf: (run: number) => string | undefined
  /** Which face this is, when it isn't its box's own (a take's run, in Focus): each is steadied by itself. */
  slot?: string
  /** Project scope for steady-state caching so different projects never share or leak across vault locks. */
  project?: string | null
}

/** How long a box's face waits before it says a new phase: one that comes and goes faster, weights already here, an environment already
 *  installed, a GPU free at once, never flashes by (cl-1197; Paul, 11-18: "those are just phases it's skipping"). 400 ms, as a spinner is
 *  held back: React reveals a fallback no sooner than 300 ms after the last (FALLBACK_THROTTLE_MS), and NN/g puts under a second as one
 *  moment, no indicator owed. A real download or install still shows, with its progress, within half a second. */
export const STEADY_MS = 400
const ENDS = ["canceling", "canceled", "failed", "result"]
/** What each face shows now, scoped by project and slot (`project\0slot`): the run it's of, and what would replace it once it has lasted. */
const steady = new Map<string, { face: Face; key: string; run?: number; next?: { key: string; since: number } }>()
const steadyKey = (slot: string, project?: string | null) => `${project ?? ""}\0${slot}`

/** The slot of a box's face; one that says its wait whole and a take's run have their own, as the board steadies the box's meanwhile. */
export const faceSlot = (name: string, whole = false, later?: number) => whole ? `${name}\0whole` : later === undefined ? name : `${name}\0${later}`

/** Clears all cached steady-face entries for a project (called on vault lock / project retirement). */
export function clearSteady(project: string) {
  const prefix = `${project}\0`
  for (const key of steady.keys()) if (key.startsWith(prefix)) steady.delete(key)
}

/** Its two lines' words, by what is known of it: the most specific first. Past its first attempt, line 1 says which and why (cl-1173). A
 *  new phase shows once it has lasted STEADY_MS; its own count, an end, and a pause's begin and end show at once, and so does what this page asked itself
 *  (queued, no run yet). The first this page sees of a run under way (it just opened, or the run came from elsewhere) has a phase
 *  whose age is its machine's to say: one it last saw move STEADY_MS ago or more shows at once, and any other waits as a new phase
 *  does, its machine and Cancel shown meanwhile, so a phase gone in a blink is never said first and left standing (e2e 44244383401
 *  read "Blinking once", 200 ms long, for 900 ms). */
export function faceOf(seen: Seen, now = Date.now()): Face {
  const said = faceNow(seen)
  const retry = seen.run?.retry
  const face = retry && !ENDS.includes(said.phase) ? { ...said, machine: `${said.machine} · ${attemptWords(retry)}` } : said
  const slot = steadyKey(seen.slot ?? seen.view.localName, seen.project)
  const run = seen.run?.number
  // Its words and where, not its count: a count moving is the same phase going on.
  const key = `${face.phase}\0${face.state}\0${face.machine}`
  const was = steady.get(slot)
  const show = () => {
    steady.set(slot, { face, key, run })
    return face
  }
  // Nothing of this render is shown yet: none here, the one before it ended, or what's here is another run's.
  const fresh = !was || ENDS.includes(was.face.phase) || (was.run !== undefined && was.run !== run)
  // A pause lasts, and says why nothing moves: it begins and ends here as its dot says it.
  if (ENDS.includes(face.phase) || (!fresh && (was.key === key || was.face.paused !== face.paused))) return show()
  const moved = seen.run?.progress?.at_ms
  if (run !== undefined && (fresh || was.run === undefined) && moved && now - moved >= STEADY_MS) return show()
  if (fresh) {
    if (run === undefined) return show()
    const held: Face = { phase: "queued", machine: face.machine, state: "" }
    steady.set(slot, { face: held, key: "", run, next: { key, since: now } })
    return held
  }
  was.run = run
  if (was.next?.key !== key) was.next = { key, since: now }
  if (now - was.next.since < STEADY_MS) return was.face
  return show()
}

/** When a face will say the phase it's holding back, if one: the moment to draw it again. */
export function faceSettles(slot: string, project?: string | null): number | null {
  const next = steady.get(steadyKey(slot, project))?.next
  return next ? next.since + STEADY_MS : null
}

function faceNow(seen: Seen): Face {
  const { view, run, machine, on, installing, installingOn, rewriter, waits, ahead, preparing } = seen
  const rented = machine?.kind === "rental" && machine.state === "booting"
  // Its box names a run that this page hasn't read yet: nothing is known of its machine.
  const unread = !run && !!view.asset?.making?.length
  const sku = machine?.rental?.sku
  // The sentence it began with, once it has a name too.
  const coming = rented && (machine.placeholder ?? (sku && `${rentingWords(sku, machine.rental?.gpus)} · ${run?.machine}`))
  const where = run?.machine ? coming || run.machine : unread ? "" : "Choosing a machine"
  const face = (phase: string, state: string, on = where, count?: string): Face => ({ phase, machine: on, state, ...(count ? { count } : {}) })
  // Waiting on its machine's install or download it says so, with nothing of how far that is: each is its machine's, shown once there,
  // where its words lead (cl-1205, cl-1218; Paul: "the 3 jobs that are like 'waiting for download...'"). Which package or models, its
  // machine's rows say: a box's line has no room for them.
  const waitingOn = (kind: string, at: string, id: string, line = where): Face => ({ ...face(kind, boxWaitWords(kind), line), leads: { machine: at, on: id } })
  if (run?.status === "canceled") return face("canceled", "Canceled")
  if (seen.canceling || run?.cancel_requested) return face("canceling", "Canceling…")
  if (run?.status === "failed") return face("failed", `Failed: ${run.reason?.message ?? "the run failed"}`)
  if (waits && !on) return prepared(`Waiting for <${waits}>`, preparing)
  if (unread) return face("queued", "")
  if (!run) {
    // None of its machines has room on its disk for its models (cl-1175): it waits, nothing of them downloaded.
    if (view.ui.noRoom) {
      const { short } = view.ui.noRoom
      return face("queued", short ? "Needs" : "After", "Waiting for disk space", short ? `${short} more` : "other downloads")
    }
    // Its machines lack a GPU or memory for it (cl-1279, cl-1585): it waits for a machine that can run it.
    if (view.ui.noMachine) return face("queued", "Needs", "Waiting for a machine", view.ui.noMachine.needs)
    if (view.ui.asks) return face("queued", "Asks before it downloads", "", view.ui.asks.size)
    if (view.ui.fetching) return face("download", `Downloading ${view.ui.fetching}`, "")
    // Its rewriter's model is another than the box's own, and may be 35 GB: named, with its size, where any other wait says "Waiting for download".
    if (view.ui.rewriting && rewriter) {
      const { machine: at, operation } = rewriter
      const total = operation.bytes_total ? size(operation.bytes_total) : undefined
      return { ...face("download", `${waitingWords([operation])}${total ? "," : ""}`, at, total), leads: { machine: at, on: operation.id } }
    }
    if (view.ui.rewriting) return face("queued", "Rewriting prompts", "")
    if (installing && installingOn) return waitingOn("install", installingOn, installing.id, "Choosing a machine")
    if (view.ui.queued && (preparing?.stage || preparing?.ready)) return prepared(`Queued, ${ordinal((ahead?.length ?? 0) + 1)} in line`, preparing)
    if (view.ui.queued) return face("queued", "Queued,", "Choosing a machine", `${ordinal((ahead?.length ?? 0) + 1)} in line`)
    return face("queued", "Queued", "Choosing a machine")
  }
  const waiting = waitReason(run.waiting, seen.boxOf, run.name)
  if (!run.machine) {
    if (seen.cameBack) return face("queued", waitFor(run.waiting))
    const renting = waiting?.match(/^renting (.+)$/)
    return renting ? face("renting", "Placing the order", `Renting ${renting[1]}`) : run.queue_position != null ? face("queued", "Queued,", where, `${ordinal(run.queue_position)} in line`) : face("queued", "Queued")
  }
  if (machine?.state === "booting") return face("renting", machine.boot ? sentence(machine.boot) : "Starting up")
  if (waiting?.startsWith("uploading ")) return face("uploading", `Uploading ${waiting.slice("uploading ".length)}`)
  if (on) return waitingOn(on.kind, run.machine, on.id)
  if (seen.whole && waiting && !run.progress?.waiting_on?.length) return face("queued", sentence(waiting))
  if (run.queue_position != null) return face("queued", "Queued,", where, `${ordinal(run.queue_position)} in line`)
  if (run.status === "completed") {
    const arriving = run.arriving
    if (arriving?.bytes_total) return face("result", "Downloading the result,", where, moving(arriving.bytes_done, arriving.bytes_total, arriving.bytes_per_s))
    return face("result", owed(run) ? "Downloading the result" : "Saving")
  }
  const progress = run.progress
  // Its machine's list not here yet, its own stage says which it is.
  if (progress?.waiting_on?.length) return waitingOn(phaseOf(progress.stage) === "installing" ? "install" : "download", run.machine, progress.waiting_on[0])
  // Waiting on anything else, it says what for, not the stage it waits in (cl-1197: "Preparing, time left unknown" read as stuck
  // through a 96 s wait for 2 GPUs): `Waiting for 2 GPUs`, whole on a box's line. Who holds them and about how long, its machine's rows
  // and its drawer say.
  if (waiting) return face("queued", waitFor(run.waiting))
  if (progress?.stage || progress?.total) {
    const { words, count } = stageParts(progress, run.display_label || undefined)
    // Paused, it waits for GPUs others have (cl-1707).
    const paused = phaseOf(progress.stage) === "paused"
    const phase = paused ? "queued" : bytesKind(progress) === "download" ? "download" : /install/i.test(progress.stage) ? "install" : "work"
    const numbers = [count, progress.bytes_per_s ? rateWords(progress.bytes_per_s) : ""].filter(Boolean).join(" · ")
    return { ...face(phase, count || !numbers ? words : `${words},`, where, numbers || undefined), ...(paused && { paused }) }
  }
  return face("work", run.machine_state === "preparing" ? "Preparing" : "Starting")
}

/** A box waiting its turn, by what its machine prepares for it meanwhile (cl-905): its own install and download, on the machine it will
 *  run on, never another box's render. */
function prepared(state: string, row?: Ahead): Face {
  if (!row) return { phase: "queued", machine: "Choosing a machine", state }
  if (row.held_back) return { phase: "queued", machine: row.machine, state: `${state}. Not prepared yet: ${row.held_back}` }
  if (row.ready) return { phase: "queued", machine: row.machine, state: `${state}. Ready to start` }
  if (!row.stage) return { phase: "queued", machine: "Choosing a machine", state }
  const counted = row.total > 0
  const phase = counted || /download/i.test(row.stage) ? "download" : /install/i.test(row.stage) ? "install" : "queued"
  // Its bytes are its count, which never gives way; with what it waits on after them, all of it is words, as it reads.
  if (counted && !row.waiting) return { phase, machine: row.machine, state: `${state}. Getting ready: ${row.stage},`, count: moving(row.done, row.total) }
  const ready = `Getting ready: ${row.stage}${counted ? `, ${moving(row.done, row.total)}` : ""}`
  return { phase, machine: row.machine, state: [state, ready, waitWords(row.waiting)].filter(Boolean).join(". ") }
}

/** A render on its way, two plain lines (Paul, 11-12): its machine and time, then what it's doing with how far and how fast; Cancel
 *  beside them. On the canvas at its box's text size; in Focus, between its name and its picture, the same two lines. */
export function RunFace({ view, name, number, whole = false, above = false }: { view: NodeRecord; name: string; number?: number; whole?: boolean; above?: boolean }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  useSignal(store.names)
  const asset = view.asset
  const making = asset?.standing === "making"
  const later = number !== undefined && number !== view.run?.number
  const { data } = useQuery({ ...runQuery(client, store.projectId ?? "", number ?? 0), enabled: Boolean(store.projectId && later) })
  const run = later ? data : view.run
  const on = useWaitsOn(run)
  const to = useTo()
  const { data: machines } = useQuery(machinesQuery(client))
  const machine = run?.machine ? machines?.machines.find((held) => held.name === run.machine) : undefined
  // Waiting for what it reads, it says that, and nothing of a machine's work for another box.
  const onItsWay = making || Boolean(view.ui.queued) || isRenderAsked(view)
  const waits = making || !onItsWay ? null : store.waitsFor(name)
  const installsOf = asset?.tool ? lookupTool(tools, asset.tool, asset.kind) : undefined
  const installing = useInstalling(run || waits ? undefined : installsOf && (installsOf.installs ?? installsOf.package), store.projectId)
  const rewriter = useRewriter(!run && Boolean(view.ui.rewriting), store.projectId)
  useElement(store.mentionOf(waits ?? name, "")?.name ?? name)
  useSignal(store.ahead)
  // Its clock ticks while it has an estimate or live elapsed time across any active phase.
  const now = useNow(run !== undefined && (leftOf(run) !== undefined || !settled(run) || run.status === "completed"))
  const slot = faceSlot(name, whole, later ? number : undefined)
  const face = faceOf({ view, run, machine, cameBack: Boolean(run && waitsForNew(run, machines?.machines ?? [])), on, installing: installing?.operation, installingOn: installing?.machine, rewriter, waits: waits && !on ? waits : undefined, ahead: store.aheadOf(name), preparing: store.preparing(name), canceling: isRenderCanceling(view), whole, boxOf: (n) => store.boxOfRun(n), slot, project: store.projectId })
  // A phase held back is drawn once it has lasted, though nothing else changes by then.
  const settles = faceSettles(slot, store.projectId)
  const [, wake] = useState(0)
  useEffect(() => {
    if (settles === null) return
    const timer = setTimeout(() => wake((n) => n + 1), Math.max(0, settles - Date.now()) + 1)
    return () => clearTimeout(timer)
  }, [settles])
  const since = run ? Math.max(0, (now - run.created_at_ms) / 1000) : undefined
  const left = run ? leftOf(run) : undefined
  const active = Boolean(run && !["canceling", "canceled", "failed"].includes(face.phase) && (!settled(run) || face.phase === "result"))
  const began = run ? (run.started_at_ms ?? run.accepted_at_ms ?? run.created_at_ms) : undefined
  const elapsed = active && began != null ? Math.max(0, (now - began) / 1000) : undefined
  const time = active && since !== undefined && left != null && left > 0 ? ` · ${short(since)} of ${short(since + left)}` : elapsed !== undefined ? ` · ${short(elapsed)}` : ""
  const cancel = !["canceling", "canceled", "failed", "result"].includes(face.phase)
  const indeterminate = active && (left == null || left <= 0)
  return (
    <div className={`prog run-face ${above ? "above" : "lines"} ${face.phase} ${indeterminate ? "indeterminate" : ""}`} role="status" aria-label={`${name}'s render`} data-phase={face.phase} data-run={number}>
      {/* Its words give way to a narrow box; its numbers never do (cl-953). */}
      <p className="face-machine">
        {indeterminate && <span className="face-live" aria-hidden="true" />}
        <span className="face-where" title={face.machine}>{face.machine}</span>
        {time && <span className="face-time">{time}</span>}
      </p>
      <p className="face-state">
        <b>
          {face.leads ? (
            <Link className="face-words face-leads" to={to(leadsTo(face.leads))} title={`See its ${face.phase === "install" ? "install" : "download"} on its machine`} onClick={(event) => event.stopPropagation()}>
              {face.count ? `${face.state} ` : face.state}
            </Link>
          ) : (
            <span className="face-words">{face.count ? `${face.state} ` : face.state}</span>
          )}
          {face.count && <span className="face-count">{face.count}</span>}
        </b>
        {cancel && (
          <button
            type="button"
            className="face-cancel canvas-control"
            aria-label={`Cancel ${name}'s render`}
            onClick={(event) => {
              // Its box isn't opened by it. Resolve the single target take by id, so concurrent takes keep going (cl-945).
              event.stopPropagation()
              const target = activeTakeOf(view, number)
              if (target) store.cancelTake(name, target)
              else store.cancelRender(name)
            }}
          >
            Cancel
          </button>
        )}
      </p>
    </div>
  )
}

/** In Focus, once its take has landed, its render's row stays and says so (Paul, 11-12): where it ran, then the take and how long the job
 *  took. The same two lines in the same place, so nothing under them moves. */
export function RunDone({ view, number }: { view: NodeRecord; number: number }) {
  const { client } = useConnection()
  const project = useCanvasStore().projectId
  const later = number !== view.run?.number
  const { data } = useQuery({ ...runQuery(client, project ?? "", number), enabled: Boolean(project && later) })
  const run = later ? data : view.run
  const made = view.asset?.prefixes?.find((version) => version.run === number && !version.failure)
  const ms = run?.settled_at_ms ? run.settled_at_ms - run.created_at_ms : made?.execution_ms
  return (
    <div className="prog run-face above done" data-phase="done" data-run={number}>
      <p className="face-machine">
        <span className="face-where">{run?.machine ?? ""}</span>
      </p>
      <p className="face-state">
        <b>
          <span className="face-words">{made ? `${sentence(view.asset?.noun ?? "take")} ${made.number} finished${ms ? ` in ${short(ms / 1000)}` : ""}` : ""}</span>
        </b>
      </p>
    </div>
  )
}
