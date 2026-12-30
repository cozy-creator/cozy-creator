// An Edit as the box holds it: clips end to end on one track, every point a whole frame at the edit's rate. No gaps and no overlaps
// can be written, since a clip has no place of its own: where it sits is the sum of what's before it. Time runs left to right at one scale.
import type { Asset, Clip, ClipNow } from "../../api/calcifer"
import type { CanvasStore } from "../CanvasStore"
import { baseOf, frameParts, frameRate, framesIn } from "../ranges"
import { shownOf, valueIn } from "../shown"

/** How long a still lasts until a handle says otherwise, as Calcifer reads one with no `frames`. */
export const STILL_S = 3

/** How long a video is asked for when its box doesn't say. */
const PLANNED_S = 5
const UNMADE = "no version yet"
export const GONE = "no longer in the project"

/** `planned`: a video that isn't made yet stands there for as long as its box asks for. The film goes on without it. */
type Planned = ClipNow & { planned?: number }
export const plannedOf = (clip: ClipNow): number => (clip.missing ? ((clip as Planned).planned ?? 0) : 0)

export const mention = (name: string) => `<${name}>`
export const named = (clip: Clip) => clip.clip.replace(/^<|>$/g, "")
/** The box a clip is of, whichever take of it is pinned. */
export const boxOf = (clip: Clip) => baseOf(named(clip)).replace(/\.\d+$/, "")

/** A clip, where it sits and what it shows. Offline, it has no frames, as a render goes on without it. */
export interface Placed {
  clip: ClipNow
  index: number
  at: number
  frames: number
  /** Its source's frames, counting from 0, `out` exclusive, as OTIO and an EDL count. A still's is 0 to its duration. */
  in: number
  out: number
  /** Left to right, in pixels: `at` and `frames` at the layout's scale. */
  x: number
  w: number
}

export interface Layout {
  placed: Placed[]
  frames: number
  /** Pixels a frame. */
  scale: number
  width: number
}

export const isStill = (clip: ClipNow) => clip.field === "image"

export function span(clip: ClipNow, fps: number): { in: number; out: number } {
  if (clip.missing) return { in: 0, out: plannedOf(clip) }
  if (isStill(clip)) return { in: 0, out: Math.max(1, clip.frames ?? Math.round(STILL_S * fps)) }
  const holds = clip.holds ?? Number.POSITIVE_INFINITY
  const first = Math.min(clip.in ?? 0, holds - 1)
  const whole = clip.holds ?? first + Math.round(STILL_S * fps)
  return { in: first, out: Math.max(first + 1, Math.min(clip.out ?? whole, holds)) }
}

export function lay(clips: ClipNow[], fps: number, scale: number): Layout {
  let at = 0
  const placed = clips.map((clip, index): Placed => {
    const held = span(clip, fps)
    const frames = held.out - held.in
    const place = { clip, index, at, frames, ...held, x: at * scale, w: frames * scale }
    at += frames
    return place
  })
  return { placed, frames: at, scale, width: at * scale }
}

/** The clip showing frame `frame`, the last for one past the end. */
export function clipAt(layout: Layout, frame: number): Placed | undefined {
  const showing = layout.placed.filter((place) => place.frames > 0)
  return showing.find((place) => frame < place.at + place.frames) ?? showing.at(-1)
}

export const xOf = (layout: Layout, frame: number): number => frame * layout.scale

export function frameAt(layout: Layout, x: number): number {
  if (!layout.frames || !layout.scale) return 0
  return Math.max(0, Math.min(layout.frames - 1, Math.floor(x / layout.scale)))
}

/** Where a clip dropped or dragged at `x` goes: before the first clip whose middle is past it. */
export function indexAt(layout: Layout, x: number): number {
  const after = layout.placed.find((place) => x < place.x + place.w / 2)
  return after ? after.index : layout.placed.length
}

export function moved<T>(items: T[], from: number, to: number): T[] {
  const held = [...items]
  const [item] = held.splice(from, 1)
  held.splice(to > from ? to - 1 : to, 0, item)
  return held
}

/** The in point moved by `by`, the out point staying. A still has no in point to pull, so its duration gives. */
export function trimmedIn(clip: ClipNow, fps: number, by: number): ClipNow {
  const held = span(clip, fps)
  if (isStill(clip)) return { ...clip, frames: Math.max(1, held.out - by) }
  return { ...clip, in: Math.max(0, Math.min(held.out - 1, held.in + by)), out: held.out }
}

/** The out point moved by `by`, within the source. Pulled all the way out, it's the whole source again. */
export function trimmedOut(clip: ClipNow, fps: number, by: number): ClipNow {
  const held = span(clip, fps)
  const to = Math.max(held.in + 1, held.out + by)
  if (isStill(clip)) return { ...clip, frames: to }
  return { ...clip, in: held.in, out: to >= (clip.holds ?? Number.POSITIVE_INFINITY) ? undefined : to }
}

/** The clip under frame `frame` cut in two there: the same source, the first piece ending where the second begins. Null on a cut already. */
export function split(clips: ClipNow[], fps: number, frame: number): { clips: ClipNow[]; index: number } | null {
  const place = lay(clips, fps, 1).placed.find((held) => !held.clip.missing && held.frames > 1 && frame > held.at && frame < held.at + held.frames)
  if (!place) return null
  const k = frame - place.at
  const { clip } = place
  const pieces: ClipNow[] = isStill(clip)
    ? [{ ...clip, frames: k }, { ...clip, frames: place.frames - k }]
    : [{ ...clip, in: place.in, out: place.in + k }, { ...clip, in: place.in + k, out: clip.out == null ? undefined : place.out }]
  return { clips: [...clips.slice(0, place.index), ...pieces, ...clips.slice(place.index + 1)], index: place.index + 1 }
}

/** What `PATCH` writes: `<name>`, and only what says which part of it. Its place in the list is its place on the track. */
export const wire = (clips: ClipNow[]) => ({
  tracks: [
    {
      clips: clips.map((clip): Clip => {
        if (isStill(clip)) return { clip: clip.clip, ...(clip.frames == null ? {} : { frames: clip.frames }) }
        return { clip: clip.clip, ...(clip.in ? { in: clip.in } : {}), ...(clip.out == null ? {} : { out: clip.out }) }
      }),
    },
  ],
})

/** SMPTE timecode, non-drop: `HH:MM:SS:FF`, where people read time. A trim is read in frames. */
export function timecode(frame: number, fps: number): string {
  const { hours, minutes, seconds, frames } = frameParts(frame, fps)
  const pad = (value: number) => String(value).padStart(2, "0")
  return `${pad(hours)}:${pad(minutes)}:${pad(seconds)}:${pad(frames)}`
}

/** A ruler's marks: a label every `major` frames, at least `room` pixels apart, and a tick every `minor`. */
export function marks(scale: number, fps: number, room = 96): { major: number; minor: number } {
  const rate = frameRate(fps)
  // Within a second, steps that land on it; past one, whole seconds.
  const within = Array.from({ length: rate - 1 }, (_, n) => n + 1).filter((step) => rate % step === 0)
  const steps = [...within, ...[1, 2, 5, 10, 15, 30, 60, 120, 300, 600].map((seconds) => seconds * rate)]
  const major = steps.find((step) => step * scale >= room) ?? steps.at(-1)!
  const minor = [...steps].reverse().find((step) => step < major && major % step === 0 && step * scale >= 8) ?? major
  return { major, minor }
}

/** A ruler's label: `m:ss` on a second, and `m:ss:ff` on a mark between seconds. */
export function rulerLabel(frame: number, fps: number): string {
  const { totalSeconds, seconds, frames } = frameParts(frame, fps)
  const said = `${Math.floor(totalSeconds / 60)}:${String(seconds).padStart(2, "0")}`
  return frames ? `${said}:${String(frames).padStart(2, "0")}` : said
}

/** What's known of an asset dropped in, until Calcifer has read the Edit that holds it. */
export function clipOf(store: CanvasStore, name: string, fps: number): ClipNow | null {
  const view = store.get(name)
  const shown = view && shownOf(view)
  const field = shown?.field ?? view?.asset?.kind
  if (field !== "video" && field !== "image") return null
  return {
    clip: mention(view?.localName ?? name),
    name: view?.localName ?? name,
    field,
    frames: field === "image" ? Math.round(STILL_S * fps) : undefined,
    sha256: shown?.sha256,
    path: shown?.path || store.files.get(shown?.sha256)?.plays,
    width: shown?.width,
    height: shown?.height,
    holds: field === "video" && (shown?.frames || shown?.duration_ms) ? framesIn(shown, fps) : undefined,
    missing: shown ? undefined : UNMADE,
  }
}

/** The files the film of `asset`'s cut would be put together from now, when its newest film is of others: a shot has got its take, a clip another one.
 *  Empty: that film is what the Timeline plays, or it's being made. */
export function filmOwed(asset: Asset | undefined): string {
  const files = (clips: ClipNow[] | undefined) => (clips ?? []).flatMap((clip) => (clip.missing ? [] : (clip.sha256 ?? []))).join(" ")
  const now = files(asset?.timeline?.tracks[0]?.clips)
  if (!now || asset?.standing === "making") return ""
  const newest = (asset?.prefixes ?? []).filter((version) => version.main).sort((a, b) => b.number - a.number)[0]
  const made = newest?.timeline?.tracks[0]?.clips
  // A file that couldn't be read then would be left out again.
  if (made?.some((clip) => clip.missing && clip.missing !== UNMADE && clip.missing !== GONE)) return ""
  return files(made) === now ? "" : now
}

/** `clips` as they're read, each that isn't made yet with the length its box asks for. */
export const withPlans = (store: CanvasStore, clips: ClipNow[], fps: number): ClipNow[] =>
  clips.map((clip) => {
    if (clip.missing !== UNMADE) return clip
    const box = store.get(boxOf(clip))
    if (!box) return { ...clip, missing: GONE }
    if (box.asset?.kind !== "video") return clip
    const seconds = Number(valueIn(box, "duration_s") ?? valueIn(box, "duration")) || PLANNED_S
    return { ...clip, planned: Math.max(1, Math.round(seconds * fps)) } as Planned
  })
