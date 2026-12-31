import { useQuery } from "@tanstack/react-query"
import type { Machine, Operation, Run } from "../api/calcifer"
import { machinesQuery, runQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { incompleteFraction, percentOf } from "../panels/format"
import { boxWaitWords, useWaitsOn, waits } from "../panels/machines/activity"
import { called } from "../panels/machines/words"
import { bytesKind, countsOf, partOf, phaseOf, stageName } from "../panels/runs/words"
import { glimpseOf, type GlimpseFrame, type NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { useHeldMedia } from "./Media"
import "./Takes.css"

/** What a take on its way is doing, by name, and how far through that alone (Paul, 11-16, cl-1074): its download, then its render, each
 *  with its own share, never one number for both. Waiting, it has none. */
export type TakePhase = { phase: string; share?: number }

const share = incompleteFraction
/** Its machine is there and says nothing. */
export const NOT_RESPONDING = "Not responding"

export function takeNow(run: Run | undefined, on: Operation | undefined, machine: Machine | undefined): TakePhase {
  if (!run) return { phase: "Queued" }
  if (run.status === "canceled") return { phase: "Canceled" }
  if (run.cancel_requested) return { phase: "Canceling" }
  if (run.status === "completed") return { phase: "Saving", share: run.arriving ? share(run.arriving.bytes_done, run.arriving.bytes_total) : undefined }
  if (machine?.state === "booting") return { phase: "Starting up" }
  if (machine?.unreachable_since_ms) return { phase: NOT_RESPONDING }
  // Waiting on its machine's install or downloads it says so, with no share of its own: each is its machine's, shown once there
  // (cl-1205, cl-1218). Its machine's list not here yet, its own stage says which.
  if (on) return { phase: boxWaitWords(on.kind) }
  if (run.progress?.waiting_on?.length) return { phase: boxWaitWords(phaseOf(run.progress.stage) === "installing" ? "install" : "download") }
  if (!run.machine || waits(run) || run.queue_position != null) return { phase: "Queued" }
  const progress = run.progress
  if (!progress) return { phase: run.machine_state === "preparing" ? "Preparing" : "Starting" }
  const phase = phaseOf(progress.stage)
  const counts = countsOf(progress)
  const counted = counts === "token" ? undefined : share(progress.completed, progress.total)
  const bytes = share(progress.bytes_done, progress.bytes_total)
  const stage = progress.stage_fraction ?? undefined
  // Bytes arriving under a stage that doesn't say so (`preparing model adapters…`) are its download all the same.
  if (phase === "downloading" || bytesKind(progress) === "download") return { phase: "Downloading", share: bytes ?? counted ?? stage }
  if (phase === "installing") return { phase: "Installing", share: counted ?? stage }
  if (phase === "loading") return { phase: "Loading", share: bytes ?? counted ?? stage }
  if (phase === "saving" || phase === "result") return { phase: "Saving", share: bytes ?? counted }
  if (phase === "queued") return { phase: "Queued" }
  // Others have its GPUs for a moment (cl-1707): it has got this far, and goes on from there.
  if (phase === "paused") return { phase: "Paused", share: counted ?? stage }
  if (phase && phase !== "working") return { phase: "Preparing", share: counted ?? stage }
  // A count of anything but steps is its stage's alone: under one name for all of them it would fill several times over.
  const part = partOf(run)
  if (part) return { phase: part, share: counted ?? stage }
  if (counts === "share" || counts === "frame" || (progress.unit && counts !== "token")) return { phase: stageName(progress.stage), share: counted }
  return { phase: "Rendering", share: counted ?? stage ?? progress.fraction ?? progress.done_fraction ?? undefined }
}

/** What run `run` of box `view` is doing. None yet: queued. */
export function useTakeNow(view: NodeRecord, run: number | undefined) {
  const { client } = useConnection()
  const project = useCanvasStore().projectId
  const framed = run !== undefined && view.run?.number === run
  const { data } = useQuery({ ...runQuery(client, project ?? "", run ?? 0), enabled: Boolean(project) && run !== undefined && !framed })
  const mine = run === undefined ? undefined : framed ? view.run : data
  const on = useWaitsOn(mine)
  const { data: machines } = useQuery(machinesQuery(client))
  const machine = mine?.machine ? machines?.machines.find((held) => held.name === mine.machine) : undefined
  return { mine, machine, now: takeNow(mine, on, machine) }
}

/** A take on its way, on its tile: what it's doing and how far through that, over the machine it's on (Paul, 11-16). Its own run, each
 *  tile (cl-945): the box follows only the one its frame is on. */
export function TakeProgress({ view, run }: { view: NodeRecord; run?: number }) {
  const { mine, machine, now } = useTakeNow(view, run)
  const stopped = now.phase === "Canceled" || now.phase === "Canceling"
  const queued = stopped || now.phase === "Queued" || now.phase === "Paused" || now.phase === NOT_RESPONDING || now.phase === boxWaitWords("download") || now.phase === boxWaitWords("install")
  const where = machine ? called(machine) : (mine?.machine ?? undefined)
  // What it has made so far plays on its tile, silent (cl-907): a pick of the tile plays it with its sound.
  const heldGlimpse = glimpseOf(view)
  const glimpse = run !== undefined && heldGlimpse?.media === "video" && heldGlimpse.number === run ? heldGlimpse : undefined
  return (
    <>
      {glimpse && <TileGlimpse glimpse={glimpse} />}
      {/* Its state, as its words say it (cl-945): grey while it waits, its machine's line too; blue once it's under way. */}
      <span className={`state-dot ${queued ? "queued" : "running"}`} role="img" aria-label={queued ? now.phase : "Rendering"} />
      <span className="take-now">
        {now.share !== undefined && <b className="take-said">{percentOf(now.share)}%</b>}
        <span className="take-phase">{now.phase}</span>
      </span>
      {where && (
        <span className="take-where" title={`On ${where}`}>
          {where}
        </span>
      )}
    </>
  )
}

function TileGlimpse({ glimpse }: { glimpse: GlimpseFrame }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  // Looping on its tile, asked of Calcifer in pieces, holding no connection (cl-1220); let go, its element is emptied first (cl-1314).
  const held = useHeldMedia(store.projectId ? client.output({ project: store.projectId, run: glimpse.run }, glimpse.output, glimpse.index, glimpse.rev) : undefined)
  return held ? <video className="take-glimpse" ref={(el) => { if (el) held.show(el) }} src={held.url} muted loop autoPlay playsInline preload="metadata" /> : null
}
