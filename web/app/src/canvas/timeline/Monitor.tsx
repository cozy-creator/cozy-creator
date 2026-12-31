import { useLayoutEffect, useRef } from "react"
import { useConnection } from "../../app/Connection"
import { useAskedImage } from "../../app/media"
import { useSignal } from "../../ui/signal"
import { useCanvasStore } from "../context"
import { Thumb } from "../Media"
import { ROW_FRAMES, ROW_WIDTH } from "../media/Thumb"
import { onlyHere } from "../pageFiles"
import { displayAspect } from "../shown"
import type { ClipNow, Framing } from "../../api/calcifer"
import { isStill, type Layout, liesIn, named, plannedOf, type Placed } from "./model"
import { fileOf, type Preview } from "./Preview"
import { ShotSheet } from "./ShotSheet"

const PICTURE_HEIGHT = 66
/** How high the picture is in a clip `height` high (timeline.css): its sound has the rest. */
export const pictureIn = (height: number) => Math.round(height * 0.66)
/** More than this in one clip, zoomed far in, only the first are drawn. */
const MOST_TILES = 400

/** Its frames side by side, each in its own shape and as many as there's room for, where they fall in the source: a trim only moves the
 *  window on them. Zoomed in past a frame for each, one stands more than once. */
export function Strip({ place, scale, height = PICTURE_HEIGHT }: { place: Placed; scale: number; height?: number }) {
  const { clip } = place
  const sha256 = clip.sha256
  if (!sha256) return null
  const tile = height * (displayAspect(clip) ?? 16 / 9)
  // A video has its one picture until its frames are there.
  const tiles = (
    <div className="tl-tiles">
      {Array.from({ length: Math.min(32, Math.max(1, Math.ceil(place.w / tile))) }, (_, n) => (
        <div key={n} className="tl-tile" style={{ width: tile }}>
          <Thumb sha256={sha256} cardWidth={128} pulse />
        </div>
      ))}
    </div>
  )
  if (isStill(clip) || onlyHere(sha256)) return tiles
  const whole = (clip.holds ?? place.frames) * scale
  return (
    <>
      {tiles}
      <Frames sha256={sha256} left={-place.in * scale} whole={whole} tile={tile} />
    </>
  )
}

function Frames({ sha256, left, whole, tile }: { sha256: string; left: number; whole: number; tile: number }) {
  const { client } = useConnection()
  const { projectId } = useCanvasStore()
  const count = Math.min(MOST_TILES, Math.max(1, Math.ceil(whole / tile)))
  const image = useAskedImage(projectId, sha256, projectId ? client.thumb(projectId, sha256, ROW_WIDTH, ROW_FRAMES) : undefined)
  if (image.failed || !image.src) return null
  return (
    <div className="tl-frames" style={{ left, width: whole }}>
      {Array.from({ length: count }, (_, n) => {
        const frame = Math.min(ROW_FRAMES - 1, Math.floor((((n + 0.5) * tile) / whole) * ROW_FRAMES))
        return (
          <div key={n} className="tl-tile" style={{ width: tile }}>
            <img src={image.src} alt="" draggable={false} style={{ transform: `translateX(${(-frame * 100) / ROW_FRAMES}%)` }} onLoad={n ? undefined : image.onLoad} onError={n ? undefined : image.onError} />
          </div>
        )
      })}
    </div>
  )
}

/** `covers`: it lies over the film's own row, and is there only where it has something to show.
 *  What's at the playhead, lying in the frame as in the film (`framing`: cropped at the middle, or whole with black beside it), exact once it's been sought. A click plays or pauses it. Until a
 *  video clip's own frame is decoded, its poster stands in at no more than its own size (cl-1080). */
export function Monitor({ preview, layout, empty = false, covers = false, framing = "fill", aspect }: { preview: Preview; layout: Layout; empty?: boolean; covers?: boolean; framing?: Framing; aspect?: number }) {
  const store = useCanvasStore()
  const holder = useRef<HTMLDivElement>(null)
  const still = useRef<HTMLCanvasElement>(null)
  const showing = useSignal(preview.showing)
  const live = useSignal(preview.live)
  const ready = useSignal(preview.ready)
  const kept = useSignal(preview.kept)
  const failed = useSignal(preview.failed)
  useLayoutEffect(() => {
    preview.attach(holder.current, still.current)
    return () => preview.attach(null, null)
  }, [preview])
  const place = layout.placed[showing ?? -1]
  const clip = place?.clip
  const moving = clip && !isStill(clip) && clip.path
  const unmade = Boolean(clip && plannedOf(clip))
  const lies = (held?: ClipNow) => (aspect ? liesIn(held, framing, aspect) : "fill")
  // The frame kept can be of the clip before.
  const keptOf = clip && fileOf(clip) === kept?.path ? clip : layout.placed.find((held) => fileOf(held.clip) === kept?.path)?.clip
  // In a gap there's nothing to show.
  const drawn = Boolean(place && kept && (!live || !ready)) && !unmade
  const videoReady = moving && live && ready
  const pictureReady = () => {
    const image = holder.current?.parentElement?.querySelector("img")
    if (place && clip?.sha256 && image) preview.picture(place.index, clip.sha256, image)
  }
  return (
    <div className={`tl-monitor ${covers ? "covers" : ""} ${covers && !clip ? "off" : ""}`} data-framing={lies(clip)} data-clip={clip ? (clip.name ?? named(clip)) : undefined} data-live={live ? "" : undefined} onClick={() => !empty && !covers && preview.toggle()}>
      {clip?.sha256 && !clip.missing && (isStill(clip) || !(videoReady || drawn)) && store.projectId && (
        <Thumb sha256={clip.sha256} cardWidth={1024} className={moving ? "tl-stand-in" : undefined} pulse onSize={pictureReady} />
      )}
      <canvas ref={still} className={drawn ? "" : "off"} data-framing={lies(keptOf)} />
      {/* What it holds is there only while the box has its slot: the clip that plays, and the next one hidden behind it. */}
      <div ref={holder} className={`tl-video ${videoReady ? "" : "off"}`} />
      {empty && <p className="tl-empty tl-nothing">Drag a video or picture onto the timeline, or click one</p>}
      {unmade && clip && <ShotSheet clip={clip} />}
      {failed && <p className="tl-empty">{failed}</p>}
    </div>
  )
}
