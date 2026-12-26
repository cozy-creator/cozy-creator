import { useQuery } from "@tanstack/react-query"
import { type CSSProperties, type PointerEvent as ReactPointerEvent, useCallback, useEffect, useRef, useState } from "react"
import type { Pickup } from "../api/calcifer"
import { machinesQuery, runResultQuery } from "../api/queries"
import { useConnection } from "../app/Connection"
import { say } from "../ui/notes"
import { useSignal } from "../ui/signal"
import { glimpseOf, isRenderAsked, type NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { useFullScreen } from "./FullScreen"
import { WalkedFrames } from "./Media"
import { cutClock, FPS, framesIn, pickupAt, segmentAt, segmentsOf, segmentWords } from "./ranges"
import { makes, orbitOf, type Shown, shownOf } from "./shown"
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

/** The machines still held, by name: a take's latents on any other went with it. */
function useHeld(): Set<string> | null {
  const { client } = useConnection()
  const { data } = useQuery(machinesQuery(client))
  return data ? new Set(data.machines.filter((machine) => machine.state !== "ended" && machine.state !== "ending").map((machine) => machine.name)) : null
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
  const track = full && <Segments name={name} view={view} inFrame />
  const remember = () => {
    const project = store.projectId
    if (!project || !store.active || store.focusedName.get() !== name) return
    const take = shown?.number === undefined ? "preview" : `take${shown.number}`
    try {
      const { png, frame, aspect } = playback.capture(shown?.fps, shown?.frames)
      const filename = `${name}_${take}_${frame == null ? "view" : "f" + frame}.png`
      const ready = png.then(blob => new File([blob], filename, { type: "image/png" }))
      store.ports.placeFiles({ name: filename, aspect, ready }, { saved: (saved) => {
        if (!store.active || store.projectId !== project) return
        const sha256 = store.get(saved)?.asset?.sha256
        say(`Remembered <${saved}>`, undefined, { project, picture: sha256 ? { project, sha256 } : undefined })
      } }, name)
    } catch (error) {
      if (store.active) say("Couldn't remember this view", error, { project })
    }
  }
  if (!beingMade(view) && (shown?.field !== "video" || orbitOf(shown))) return null
  return <>{track}<Transport playback={playback} frames={framesOf(shown, fps, length)} fps={fps} remember={remember} pictured={pictured} /></>
}

/** Its track (Paul, 11-12; cl-965): the take's segments as spans on the time ruler every video has, the one the playhead is in marked,
 *  and Redo from there. Only whole segments are redone, each continuing from the frames before it, so every later one goes again too.
 *  Segment 1 offers no redo: that's a new take. A take its tool said no seams of is one span, which `seamed` leaves out. Above it, what the
 *  take went on from. */
export function Segments({ name, view, inFrame = false, seamed = false }: { name: string; view: NodeRecord; inFrame?: boolean; seamed?: boolean }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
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
  const pickup = tools.get(view.asset?.tool ?? "")?.pickup
  // What this take went on from: another box's take, or its own from a seam.
  const made: Pickup | null | undefined = making ? null : view.asset?.prefixes?.find((version) => version.number === shown?.number)?.pickup
  const of = made ? store.mentionOf(bare(made.take), name) : null
  const own = of?.name === name
  const last = framesOf(shown, fps, length)
  const blocks = last ? segmentsOf(pickup && seams ? seams : [], last) : []
  if (seamed && blocks.length < 2 && !of) return null
  const at = blocks.length ? Math.min(blocks.length - 1, segmentAt(frame, pickup && seams ? seams : [])) : 0
  const scale = last && room ? room / last : 0
  const scrub = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!scale || event.button !== 0 || (event.target as Element).closest("button")) return
    const box = event.currentTarget.getBoundingClientRect()
    playback.seek(Math.round(Math.max(0, Math.min(last - 1, (event.clientX - box.left) / scale))))
  }
  return (
    <div className="tl tl-take canvas-control" aria-label="Timeline">
      <div className={`tl-bar ${pickup ? "redoes" : ""}`} role="toolbar" aria-label="Segments">
        {made && of && (
          <span className="continues" title={made.take}>
            {own ? `Redone from ${cutClock(made.out_frame / fps)}` : `Continues <${of.name}.${of.number}> from ${cutClock(made.out_frame / fps)}`}
          </span>
        )}
        <span className="sp" />
        {pickup && seams && at > 0 && (
          <button
            type="button"
            className="tb redo-segment"
            title={`Pick up from ${cutClock(blocks[at][0] / fps)}: keep ${segmentWords(1, at)} as ${at > 1 ? "they are" : "it is"} and render the rest again`}
            onClick={() => void store.beginVideoPickup(name, blocks[at][0])}
          >
            Redo {segmentWords(at + 1, blocks.length)}
          </button>
        )}
      </div>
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

/** In the frame of a draft that goes on from a take (cl-951): its kept part's last frame, what's kept and what's made again, the two
 *  on one line, and Cancel, back to a plain draft. */
export function LeadIn({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const held = useHeld()
  const going = view.ui.continuing
  const said = going ? store.mentionOf(bare(going.take), name) : null
  const source = said ? store.get(said.name) : undefined
  const version = source?.asset?.prefixes?.find((held) => held.number === said?.number)
  const seams = useSeams(version?.run ?? undefined)
  const file: Shown | null = going ? store.fileOf(bare(going.take), name) : null
  if (!going || !said || !(file?.frames || file?.duration_ms)) return null
  const fps = view.ui.continuingFps ?? file.fps ?? FPS
  const last = framesIn(file, fps)
  const own = said.name === name
  const take = `<${said.name}.${said.number}>`
  const end = pickupAt(last, last, tools.get(view.asset?.tool ?? "")?.pickup ?? undefined) ?? last
  const blocks = seams ? segmentsOf(seams, last) : null
  const at = blocks ? segmentAt(going.out_frame, seams!) : 0
  const words = own
    ? blocks && at > 0
      ? `Keeps ${segmentWords(1, at)} of ${take} · redoes ${at + 1 === blocks.length ? at + 1 : `${at + 1}–${blocks.length}`}`
      : `Redoes ${take} from ${cutClock(going.out_frame / fps)}`
    : going.out_frame >= end ? `Continues ${take} from its end · ${cutClock(going.out_frame / fps)}` : `Continues ${take} from ${cutClock(going.out_frame / fps)}`
  // The new part runs for the tool's configured duration (`duration_s` / `duration`).
  const durationField = tools
    .get(view.asset?.tool ?? "")
    ?.fields.find((field) => field.type === "number" && (field.field === "duration_s" || field.field === "duration"))
  const total = durationField ? Number(store.valueOf(name, durationField.field) ?? durationField.default) || 0 : 0
  const gone = version?.latents && held && !held.has(version.latents) ? version.latents : null
  const keptSeconds = going.out_frame / fps
  return (
    <div className="lead-in canvas-control" role="group" aria-label="Continues a video">
      <span className="lead-in-frame" style={{ aspectRatio: file.width && file.height ? file.width / file.height : 16 / 9 }}>
        <WalkedFrames sha256={file.sha256} cardWidth={160} at={Math.min(1, going.out_frame / last)} />
      </span>
      <span className="lead-in-words">
        <b>{words}</b>
        <span className="lead-in-line" style={{ "--kept": keptSeconds, "--new": total || 1 } as CSSProperties} aria-hidden>
          <span className="kept" />
          <span className="new" />
        </span>
      </span>
      <button type="button" className="tb canvas-control" onClick={() => store.stopContinuing(name)}>
        Cancel
      </button>
      {gone && <span className="lead-in-gone">Its latents went with {gone}: the join may show</span>}
    </div>
  )
}

/** On a draft that can go on from a video: pick one of the other boxes' takes to continue from its end (cl-951). A take let go on the
 *  box does the same. */
export function ContinueFrom({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  useSignal(store.names)
  if (view.ui.continuing || !tools.get(view.asset?.tool ?? "")?.pickup) return null
  const takes = store.videoTakes(name)
  if (!takes.length) return null
  return (
    <label className="slide continue-from">
      <span className="ctl-name">Continue</span>
      <select
        className="field canvas-control"
        aria-label="Continue a video from its end"
        value=""
        onChange={(event) => {
          const [from, number] = event.target.value.split("\n")
          if (from && number) store.continueFrom(name, from, Number(number))
        }}
      >
        <option value="">a video from its end…</option>
        {takes.map((take) => (
          <option key={`${take.name}.${take.number}`} value={`${take.name}\n${take.number}`}>
            {`<${take.name}.${take.number}>`}
          </option>
        ))}
      </select>
    </label>
  )
}
