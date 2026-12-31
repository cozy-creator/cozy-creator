import { useQuery } from "@tanstack/react-query"
import { type PointerEvent as ReactPointerEvent, useCallback, useEffect, useRef, useState } from "react"
import type { Pickup } from "../api/calcifer"
import { runResultQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { here } from "../ui/inPlace"
import { useSignal } from "../ui/signal"
import { glimpseOf, isRenderAsked, type NodeRecord } from "./CanvasStore"
import { isFramed } from "./cardViewModel"
import { useCanvasStore } from "./context"
import { useFullScreen } from "./FullScreen"
import { cutClock, FPS, framesIn, segmentAt, segmentsOf } from "./ranges"
import { makes, makingRun, orbitOf, shownOf } from "./shown"
import { useNodeTake } from "./TakeDetails"
import { canHaveTakeDetails } from "./takeDetailsData"
import { useTakeNow } from "./TakeProgress"
import { clockAt } from "./timeline/model"
import { Playhead, Ruler, Transport } from "./timeline/Player"

/** Where each of a take's segments after the first starts, in frames: `seams` in the result of the run that made it (se-130). None
 *  for a take its tool didn't say them of. */
export function useSeams(run: number | undefined): number[] | null {
  const { client } = useConnection()
  const project = useCanvasStore().projectId
  const { data: result } = useQuery({ ...runResultQuery(client, project ?? "", run ?? 0), enabled: Boolean(project && run) })
  const seams = result && typeof result === "object" && !Array.isArray(result) ? (result as Record<string, unknown>).seams : undefined
  return Array.isArray(seams) && seams.every((seam) => Number.isInteger(seam)) ? (seams as number[]) : null
}

/** A take's mention without its brackets, as the store reads one. */
export const bare = (take: string) => take.replace(/^<|>$/g, "")

/** A video being made, nothing of it landed yet: in Focus it has a finished take's player from the first, filled in as what it makes so far
 *  comes (Paul, 11-12), so the take lands in its place. */
export const beingMade = (view: NodeRecord) =>
  !shownOf(view) && view.asset?.kind === "video" && !view.asset.timeline && (view.asset.standing === "making" || Boolean(view.ui.queued) || isRenderAsked(view) || Boolean(glimpseOf(view)))

/** Calcifer measures a file a while after it has it, a big one later: until then a video is as long as its player says. */
const framesOf = (shown: ReturnType<typeof shownOf>, fps: number, playing: number) => (shown?.frames || shown?.duration_ms ? framesIn(shown, fps) : playing)

/** Under a video looked at in Focus: the one transport every video has (cl-965). Full screen, its track goes over the picture with it,
 *  above it (cl-1080). */
export function VideoTransport({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const shown = shownOf(view)
  const fps = shown?.fps ?? FPS
  const playback = store.playbackOf(name, fps)
  const length = useSignal(playback.length)
  const pictured = useSignal(playback.pictured)
  const full = Boolean(useFullScreen()?.full)
  useEffect(() => {
    playback.full.set(full)
    return () => playback.full.set(false)
  }, [playback, full])
  const framed = isFramed(view.asset)
  const track = full && !framed && <Segments name={name} view={view} inFrame />
  const seams = useSeams(shown?.run)
  const { now } = useTakeNow(view, framed ? makingRun(view) : undefined)
  // Made without a sound: only its words can bring one.
  const { data: made } = useNodeTake(store.projectId, store.servedName(name), shown?.number, framed && canHaveTakeDetails(view.asset, shown?.number))
  const silent = Boolean(made) && [made?.fields, made?.inferred_params].some((said) => (said as Record<string, unknown> | undefined)?.generate_audio === false) && !(made?.fields as Record<string, unknown>)?.hear_source_audio
  const remember = () => {
    const project = store.projectId
    if (!project || !store.active || store.focusedName.get() !== name) return
    const take = shown?.number === undefined ? "preview" : `take${shown.number}`
    try {
      const { png, frame, aspect } = playback.capture(shown?.fps, shown?.frames)
      const filename = `${name}_${take}_${frame == null ? "view" : "f" + frame}.png`
      const ready = png.then(blob => new File([blob], filename, { type: "image/png" }))
      store.ports.placeFiles({ name: filename, aspect, ready }, { saved: (saved) => here(`It's on the canvas as ${saved}`, undefined, { project, passing: true }) }, name)
    } catch (error) {
      if (store.active) here("Couldn't remember this view", error, { project })
    }
  }
  if (!beingMade(view) && (shown?.field !== "video" || orbitOf(shown))) return null
  const coming = framed && beingMade(view)
  const parts = coming ? view.run?.video_progress?.segments : undefined
  const line = framed ? { seams: parts?.slice(1).map((part) => part.from_frame) ?? seams ?? [], whole: parts?.at(-1)?.to_frame, share: now.share, said: clockAt, silent } : {}
  return <>{track}<Transport playback={playback} frames={parts ? Math.min(view.run!.video_progress!.completed_frames, length) : framesOf(shown, fps, length)} fps={fps} remember={remember} pictured={pictured} {...line} /></>
}

/** Its track (Paul, 11-12; cl-965): the take's segments as spans on the time ruler every video has, the one the playhead is in marked.
 *  A take its tool said no seams of is one span. Above it, what a historical continuation take went on from. */
export function Segments({ name, view, inFrame = false }: { name: string; view: NodeRecord; inFrame?: boolean }) {
  const store = useCanvasStore()
  const shown = shownOf(view)
  const seams = useSeams(shown?.run)
  const fps = shown?.fps ?? FPS
  const playback = store.playbackOf(name, fps)
  const frame = useSignal(playback.frame)
  const length = useSignal(playback.length)
  // Its player full screen, the track is in its frame (VideoTransport), not here under it.
  const away = useSignal(playback.full) && !inFrame
  const [room, setRoom] = useState(0)
  // Its width, measured whenever it's drawn: the track fits it.
  const watching = useRef<ResizeObserver | null>(null)
  const scroller = useCallback((held: HTMLDivElement | null) => {
    watching.current?.disconnect()
    watching.current = null
    if (!held) return
    const watch = new ResizeObserver(() => setRoom(held.clientWidth))
    watch.observe(held)
    watching.current = watch
    setRoom(held.clientWidth)
  }, [])
  if (away || (!makes(view) && !view.asset)) return null
  // Being made, what of it plays so far is one span, its seams said only once it lands.
  const making = beingMade(view)
  if (!making && (shown?.field !== "video" || shown.number === undefined || orbitOf(shown))) return null
  // What this take went on from: another box's take, or its own from a seam.
  const made: Pickup | null | undefined = making ? null : view.asset?.prefixes?.find((version) => version.number === shown?.number)?.pickup
  const of = made ? store.mentionOf(bare(made.take), name) : null
  const own = of?.name === name
  const last = framesOf(shown, fps, length)
  const spans = seams ?? []
  const blocks = last ? segmentsOf(spans, last) : []
  const at = blocks.length ? Math.min(blocks.length - 1, segmentAt(frame, spans)) : 0
  const scale = last && room ? room / last : 0
  const scrub = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!scale || event.button !== 0 || (event.target as Element).closest("button")) return
    const box = event.currentTarget.getBoundingClientRect()
    playback.seek(Math.round(Math.max(0, Math.min(last - 1, (event.clientX - box.left) / scale))))
  }
  return (
    <div className="tl tl-take canvas-control" aria-label="Timeline">
      {made && of && (
        <div className="tl-bar" role="toolbar" aria-label="Segments">
          <span className="continues" title={made.take}>
            {own ? `Redone from ${cutClock(made.out_frame / fps)}` : `Continues <${of.name}.${of.number}> from ${cutClock(made.out_frame / fps)}`}
          </span>
        </div>
      )}
      <div ref={scroller} className="tl-scroll">
        <div className="tl-track" style={{ width: room }}>
          <div className="tl-rail" onPointerDown={scrub}>
            {scale > 0 && <Ruler frames={last} scale={scale} width={room} fps={fps} from={0} to={room} />}
          </div>
          <div className="tl-clips tl-spans" onPointerDown={scrub}>
            {scale > 0 &&
              blocks.map(([start, end], i) => (
                <button
                  key={start}
                  type="button"
                  className={`tl-clip tl-span segment ${i === at ? "on here" : ""}`}
                  style={{ width: (end - start) * scale, transform: `translateX(${start * scale}px)` }}
                  aria-pressed={i === at}
                  aria-label={`Segment ${i + 1}, ${cutClock(start / fps)} to ${cutClock(end / fps)}`}
                  title={`Segment ${i + 1}: ${cutClock(start / fps)} to ${cutClock(end / fps)}`}
                  onClick={() => playback.seek(start)}
                >
                  {blocks.length > 1 ? i + 1 : ""}
                </button>
              ))}
          </div>
          {scale > 0 && <Playhead playback={playback} scale={scale} />}
        </div>
      </div>
    </div>
  )
}
