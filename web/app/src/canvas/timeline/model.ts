// An Edit as the box holds it: rows of clips, a higher one covering the lower, every point a whole frame at the edit's rate. In its row a clip
// follows the one before it or begins later, at a frame of its own, so none overlap. Time runs left to right at one scale.
import type { Asset, Clip, ClipNow, Framing, MainFile, TimelineNow, VersionPrefix } from "../../api/calcifer"
import type { CanvasStore } from "../CanvasStore"
import { lookupTool } from "../autoRoute"
import { nameKey } from "../names"
import { baseOf, frameParts, frameRate, framesIn } from "../ranges"
import { ratioWords } from "../ratios"
import { playsOf, versionIn } from "../versions"
import { displayAspect, isRatio, ratioOf, shownOf, valueIn } from "../shown"

/** How long a still lasts until a handle says otherwise, as Calcifer reads one with no `frames`. */
export const STILL_S = 3

/** How long a video is asked for when its box doesn't say. */
const PLANNED_S = 5
export const UNMADE = "no version yet"
export const GONE = "no longer in the project"

/** `planned`: a video that isn't made yet stands there for as long as its box asks for. The film goes on without it. */
type Planned = ClipNow & { planned?: number }
export const plannedOf = (clip: ClipNow): number => (clip.missing ? ((clip as Planned).planned ?? 0) : 0)
/** `clip`, a shot that isn't made yet, `frames` long. */
export const asPlanned = (clip: ClipNow, frames: number): ClipNow => ({ ...clip, planned: frames }) as Planned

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
  /** The black before it. */
  gap: number
  /** Its source's frames, counting from 0, `out` exclusive, as OTIO and an EDL count. A still's is 0 to its duration. */
  in: number
  out: number
  /** Left to right, in pixels: `at` and `frames` at the layout's scale. */
  x: number
  w: number
}

/** A row of clips. `main`: the film's own, which gives it its sound and its shape. Without it that's the lowest. */
export interface Row {
  main?: boolean
  clips: ClipNow[]
}
const EMPTY: Row[] = [{ clips: [] }]
/** The rows of a cut, from the lowest. */
export const rowsOf = (cut: { tracks: Row[] } | null | undefined): Row[] => (cut?.tracks.length ? cut.tracks : EMPTY)
/** Which of them is the film's own. */
export const ownOf = (rows: Row[]) => Math.max(0, rows.findIndex((row) => row.main))
export const ownClips = (rows: Row[]) => rows[ownOf(rows)].clips
/** All clips of a cut, those of the film's own row first. */
export const allClips = (rows: Row[]) => [...ownClips(rows), ...rows.filter((_, n) => n !== ownOf(rows)).flatMap(({ clips }) => clips)]

/** `rows` as they're kept: one that's empty goes, unless it's the film's own, and that says so only where another is below it. `row`: where the
 *  one that was at `row` is then, else the film's own. */
export function tidied(rows: Row[], row = 0): { rows: Row[]; row: number } {
  const own = ownOf(rows)
  const kept = rows.map((_, n) => n).filter((n) => n === own || rows[n].clips.length)
  return {
    rows: kept.map((n, at) => ({ ...(n === own && at > 0 ? { main: true } : {}), clips: rows[n].clips })),
    row: Math.max(0, kept.indexOf(kept.includes(row) ? row : own)),
  }
}

/** The first clip whose size is known: what a cut's own size is read from. */
const measured = (clips: ClipNow[]) => clips.find((clip) => displayAspect(clip) !== undefined)

/** An Edit's shape while it has none of its own: the standard ratio nearest its first clip's, 16:9 with none. */
export function cutShape(clips: ClipNow[]): string {
  const first = measured(clips)
  const own = displayAspect(first)
  return own ? ratioWords(own) : "16:9"
}

/** What's written as a cut goes from `before` to `after`. With no shape of its own yet (`shape`), its first clip gives it one, once:
 *  from then on clips come and go in it, and only the person changes it. */
export function cutFields(before: Row[], after: Row[], shape: unknown): { timeline: ReturnType<typeof wire>; aspect_ratio?: string } {
  const gives = isRatio(shape) ? undefined : [before, after].map(ownClips).find(measured)
  return { timeline: wire(after), ...(gives ? { aspect_ratio: cutShape(gives) } : {}) }
}

/** What a cut is made with beside its clips. */
export type CutSettings = Partial<Omit<TimelineNow, "tracks">>
const UNSET = { fps: 24, aspect_ratio: null, resolution: null, framing: "fill" } as const

/** Of what a version was cut with, what its box doesn't say `now`: an edit that carries on from the version brings it back. */
export const broughtBack = (from: CutSettings, now: Record<string, unknown>): Record<string, unknown> =>
  Object.fromEntries((Object.keys(UNSET) as (keyof typeof UNSET)[]).filter((field) => (from[field] ?? UNSET[field]) !== (now[field] ?? UNSET[field])).map((field) => [field, from[field] ?? null]))

/** How far a clip's shape may be from its frame's and still be it, as models round their sizes (Calcifer's `ROUNDED`). */
const ROUNDED = 0.03
const roundsTo = (clip: ClipNow, aspect: number) => {
  const own = displayAspect(clip)
  return own !== undefined && Math.abs(own / aspect - 1) <= ROUNDED
}

/** The film's own shape: its frame's, or its first clip's where that is of this shape and sets the size (Calcifer's `Canvas::edit_size`). */
export function filmAspect(shape: string, clips: ClipNow[], resolution: unknown): number {
  const aspect = ratioOf(shape) ?? 16 / 9
  const first = measured(clips)
  const own = displayAspect(first)
  if (!first || !first.width || !first.height || !own || resolution || !roundsTo(first, aspect) || first.width % 2 || first.height % 2) return aspect
  const coded = first.width / first.height
  if (Math.abs(coded / own - 1) > 1e-3) return aspect
  return coded
}

/** How `clip` lies in a frame of `aspect`: one of its shape fills it either way. */
export const liesIn = (clip: ClipNow | undefined, framing: Framing, aspect: number): Framing =>
  clip && !roundsTo(clip, aspect) ? (clip.framing ?? framing) : "fill"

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

/** Each clip behind the one before it, or later where it's put `at` a frame of its own. */
export function lay(clips: ClipNow[], fps: number, scale: number): Layout {
  let end = 0
  const placed = clips.map((clip, index): Placed => {
    const held = span(clip, fps)
    const frames = held.out - held.in
    const at = Math.max(end, clip.at ?? 0)
    const place = { clip, index, at, frames, gap: at - end, ...held, x: at * scale, w: frames * scale }
    end = at + frames
    return place
  })
  return { placed, frames: end, scale, width: end * scale }
}

/** The clip showing frame `frame`, the last for one past the end. None: it's in a gap, or in the black behind the last while another row goes on. */
export function clipAt(layout: Layout, frame: number): Placed | undefined {
  const showing = layout.placed.filter((place) => place.frames > 0)
  const place = showing.filter((held) => held.at <= frame).at(-1)
  return place && (frame < place.at + place.frames || (place === showing.at(-1) && frame >= layout.frames)) ? place : undefined
}

/** A clip, and the frame it's to begin at. */
interface Put {
  clip: ClipNow
  start: number
}
const lasts = (clip: ClipNow, fps: number) => {
  const held = span(clip, fps)
  return held.out - held.in
}
const standing = (clips: ClipNow[], fps: number): Put[] => lay(clips, fps, 1).placed.map(({ clip, at }) => ({ clip, start: at }))

/** Each where it's to begin, or behind the one before it while that isn't over. Only what stands apart says where. */
function inRow(puts: Put[], fps: number): ClipNow[] {
  let end = 0
  return puts.map(({ clip: { at: _, ...clip }, start }) => {
    const at = Math.max(start, end)
    const apart = at > end
    end = at + lasts(clip, fps)
    return apart ? { ...clip, at } : clip
  })
}

/** `clips` without the one at `index`. What's behind it moves up by its length, with the gaps it has. */
export function without(clips: ClipNow[], fps: number, index: number): ClipNow[] {
  const puts = standing(clips, fps)
  const long = lasts(puts.splice(index, 1)[0].clip, fps)
  return inRow(puts.map(({ clip, start }, n) => ({ clip, start: n < index ? start : start - long })), fps)
}

/** `clips` with the gap before the one at `index` closed. */
export function closed(clips: ClipNow[], fps: number, index: number): ClipNow[] {
  const gap = lay(clips, fps, 1).placed[index]?.gap ?? 0
  return inRow(standing(clips, fps).map(({ clip, start }, n) => ({ clip, start: n < index ? start : start - gap })), fps)
}

/** `clips` with the one at `index` as `change`, an end of it pulled. What touches it there goes along, with all that's behind that and its gaps.
 *  Across a gap the others stay, unless it needs their room; pulled at its start, it's the end that stays then, and also while a hand has hold of
 *  it (`held`), so its start stays under that. */
export function resized(clips: ClipNow[], fps: number, index: number, side: "in" | "out", change: ClipNow, held = false): ClipNow[] {
  const { placed } = lay(clips, fps, 1)
  const puts = standing(clips, fps)
  const { clip, start } = puts[index]
  const more = lasts(change, fps) - lasts(clip, fps)
  const apart = side === "in" && (placed[index].gap > 0 || (held && more < 0))
  puts[index] = { clip: change, start: apart ? start - more : start }
  if (!apart && placed[index + 1]?.gap === 0) puts.slice(index + 1).forEach((put) => { put.start += more })
  return inRow(puts, fps)
}

/** `clips` with the one at `index` let go so that it begins at frame `to`, the hand at frame `hand`, and where it is among them then: before the
 *  first whose middle is past the hand.
 *  In the open it stays there, and leaves the room it had. Put to another clip elsewhere in the row, or on one, which then makes room before or
 *  behind it, whichever is nearer, it has only changed places: the room it had closes. A gap of no more than `near` frames at its other side
 *  closes as well. */
export function letGo(clips: ClipNow[], fps: number, index: number, to: number, hand = to, near = 0): { clips: ClipNow[]; index: number } {
  const puts = standing(clips, fps)
  const [{ clip }] = puts.splice(index, 1)
  const long = lasts(clip, fps)
  const before = puts.findIndex((held) => hand < held.start + lasts(held.clip, fps) / 2)
  const among = before < 0 ? puts.length : before
  const next = puts.at(among)
  const free = () => (among ? puts[among - 1].start + lasts(puts[among - 1].clip, fps) : 0)
  const up = (from: number, by: number) => puts.slice(from).forEach((held) => { held.start -= by })
  let start = Math.max(free(), Math.min(to, next?.start ?? to))
  const follows = start === free()
  const meets = next !== undefined && start + long >= next.start
  if (among !== index && ((follows && among > 0) || meets)) {
    up(index, long)
    start = follows ? free() : Math.max(free(), next!.start - long)
  }
  const [ahead, behind] = [start - free(), next ? next.start - start - long : 0]
  if (follows && behind > 0 && behind <= near) up(among, behind)
  if (meets && ahead > 0 && ahead <= near) {
    start -= ahead
    up(among, ahead)
  }
  puts.splice(among, 0, { clip, start })
  return { clips: inRow(puts, fps), index: among }
}

/** `rows` without the clip at `index` of row `row`, which may be empty then. */
export const takenOut = (rows: Row[], fps: number, row: number, index: number): Row[] =>
  rows.map((held, n) => (n === row ? { ...held, clips: without(held.clips, fps, index) } : held))

/** `clip` let go in row `into` as `letGo` does it, and where it is then. Below the lowest (-1) or above the highest, that's a row of its own. */
export function putInto(rows: Row[], fps: number, into: number, clip: ClipNow, to: number, hand = to, near = 0): { rows: Row[]; row: number; index: number } {
  const own = ownOf(rows)
  const all = rows.map((row, n): Row => ({ main: n === own, clips: row.clips }))
  if (into < 0) all.unshift({ clips: [] })
  else if (into >= all.length) all.push({ clips: [] })
  const row = Math.max(0, Math.min(into, all.length - 1))
  const { at: _, ...free } = clip
  const { clips, index } = letGo([...all[row].clips, free], fps, all[row].clips.length, to, hand, near)
  all[row] = { ...all[row], clips }
  return { rows: all, row, index }
}

/** What's seen of `layouts`, the rows' from the lowest, but for the film's own at `own`: a piece of a clip wherever a higher row covers that, or a
 *  lower one shows in its gaps and behind its end. Where the film's own is seen there's a gap, and a shot that isn't made yet covers nothing. */
export function coverOf(layouts: Layout[], own: number, frames: number): Layout {
  const shows = (row: number, from: number) => layouts[row].placed.find((place) => (row === own || !place.clip.missing) && place.frames > 0 && from >= place.at && from < place.at + place.frames)
  const edges = [...new Set([0, frames, ...layouts.flatMap(({ placed }) => placed.flatMap(({ at, frames: long }) => (long ? [at, at + long] : [])))])].filter((at) => at <= frames).sort((a, b) => a - b)
  const placed: Placed[] = []
  let end = 0
  for (const [n, at] of edges.slice(0, -1).entries()) {
    const row = [...layouts.keys()].reverse().find((held) => shows(held, at))
    if (row === undefined || row === own) continue
    const place = shows(row, at)!
    const before = placed.at(-1)
    const long = edges[n + 1] - at
    const from = place.in + at - place.at
    if (before && before.clip === place.clip && end === at && before.out === from) {
      before.frames += long
      before.out += long
    } else placed.push({ clip: place.clip, index: placed.length, at, frames: long, gap: at - end, in: from, out: from + long, x: 0, w: 0 })
    end = at + long
  }
  return { placed, frames, scale: 1, width: frames }
}

/** Frame `to` for the clip at `index`, or, within `near` frames of that, where one of its ends meets another clip's, the film's start, the
 *  playhead or one of `others`, the ends in the other rows: at `line`. */
export function snapped(clips: ClipNow[], fps: number, index: number, to: number, playhead: number, near: number, others: number[] = []): { at: number; line?: number } {
  const placed = lay(clips, fps, 1).placed
  const long = placed[index].frames
  const ends = [0, playhead, ...others, ...placed.filter((held) => held.index !== index).flatMap(({ at, frames }) => [at, at + frames])]
  const best = ends.flatMap((line) => [{ at: line, line }, { at: line - long, line }]).filter(({ at }) => at >= 0).sort((a, b) => Math.abs(a.at - to) - Math.abs(b.at - to))[0]
  return best && Math.abs(best.at - to) <= near ? best : { at: Math.max(0, to) }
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
  // The second follows the first wherever that stands.
  const behind = { ...clip, at: undefined }
  const pieces: ClipNow[] = isStill(clip)
    ? [{ ...clip, frames: k }, { ...behind, frames: place.frames - k }]
    : [{ ...clip, in: place.in, out: place.in + k }, { ...behind, in: place.in + k, out: clip.out == null ? undefined : place.out }]
  return { clips: [...clips.slice(0, place.index), ...pieces, ...clips.slice(place.index + 1)], index: place.index + 1 }
}

const written = (clip: ClipNow): Clip => {
  const more = { ...(clip.framing ? { framing: clip.framing } : {}), ...(clip.at ? { at: clip.at } : {}) }
  if (isStill(clip)) return { clip: clip.clip, ...(clip.frames == null ? {} : { frames: clip.frames }), ...more }
  return { clip: clip.clip, ...(clip.in ? { in: clip.in } : {}), ...(clip.out == null ? {} : { out: clip.out }), ...more }
}

/** What `PATCH` writes of each clip: `<name>`, and only what says which part of it. Its place in the list is its place in the row. */
export const wire = (rows: Row[]) => ({ tracks: tidied(rows).rows.map(({ clips, ...row }) => ({ ...row, clips: clips.map(written) })) })

/** Whether two rows of clips are written alike. */
export const sameCut = (one: ClipNow[], other: ClipNow[]) => JSON.stringify(one.map(written)) === JSON.stringify(other.map(written))

export const sameRows = (one: Row[], other: Row[]) => JSON.stringify(wire(one)) === JSON.stringify(wire(other))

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

/** A frame's time as people read it: `0:10`. */
export function clockAt(frame: number, fps: number): string {
  const { totalSeconds, seconds } = frameParts(frame, fps)
  return `${Math.floor(totalSeconds / 60)}:${String(seconds).padStart(2, "0")}`
}

/** The same where it falls between two seconds, on a ruler's mark or at a cut: `0:10.5`. */
export function rulerLabel(frame: number, fps: number): string {
  const between = (frameParts(frame, fps).frames / frameRate(fps)).toFixed(2).slice(1).replace(/\.?0+$/, "")
  return clockAt(frame, fps) + between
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
    display_aspect: shown?.display_aspect,
    holds: field === "video" && (shown?.frames || shown?.duration_ms) ? framesIn(shown, fps) : undefined,
    missing: shown ? undefined : UNMADE,
  }
}

/** All that decides how a film of `cut` looks. */
export const lookOf = (cut: TimelineNow | null | undefined) =>
  JSON.stringify([
    cut?.fps, cut?.aspect_ratio ?? null, cut?.resolution ?? null, cut?.framing ?? "fill",
    tidied(rowsOf(cut)).rows.map(({ main, clips }) => [Boolean(main), clips.flatMap((clip) => (clip.missing ? [] : [[clip.sha256, clip.in || 0, clip.out ?? null, clip.frames ?? null, clip.framing ?? null, clip.at || 0]]))]),
  ])

/** Whether a film of `cut` is one of the Timeline as `asset` has it now. */
export const isCutNow = (cut: TimelineNow | null | undefined, asset: Asset | undefined) => Boolean(cut && lookOf(cut) === lookOf(asset?.timeline))

/** A version of a Timeline that has its film. */
export type Film = VersionPrefix & { main: MainFile }

/** The film of a cut that looks like `look`, if it's put together: one that's on this computer first. */
export function filmOf(asset: Asset, look: string): Film | undefined {
  const films = [...(asset.prefixes ?? [])].reverse().filter((version): version is Film => Boolean(version.main && version.timeline && lookOf(version.timeline) === look))
  return films.find((film) => !film.main.absent) ?? films[0]
}

/** The clips a film was put together without though each has a take, as one whose file can't be read: a sentence each. */
export function leftOut(film: VersionPrefix | undefined, asset: Asset): string[] {
  const missing = new Set(allClips(rowsOf(asset.timeline)).filter((clip) => clip.missing).map((clip) => nameKey(named(clip))))
  return (film?.without ?? []).map((line) => /^(.+?): (.+)$/s.exec(line)).flatMap((said) => (said && !missing.has(nameKey(said[1])) ? [`${said[1]} was left out: ${said[2]}`] : []))
}

/** `clips` of an older cut, each held to the take it was cut with where its box shows another by now; `gone`: those whose file no take plays
 *  any more, by name; `since`: those it was cut without, made by now. A clip can name a take but no size of it, so another size picked since is
 *  among the gone. */
export function heldToTakes(store: CanvasStore, clips: ClipNow[]): { clips: ClipNow[]; gone: string[]; since: string[] } {
  const gone = new Set<string>()
  const since = new Set<string>()
  const held = clips.map((clip) => {
    const box = store.get(boxOf(clip))
    if (box && clip.missing === UNMADE && shownOf(box, true)?.sha256) since.add(box.localName)
    if (!clip.sha256 || clip.missing || !box?.asset) return clip
    const pinned = named(clip) !== boxOf(clip)
    const picked = shownOf(box, true)
    if (!pinned && (picked?.sha256 === clip.sha256 || playsOf(versionIn(box.asset, picked?.number ?? 0))?.sha256 === clip.sha256)) return clip
    const take = box.asset.prefixes?.find((version) => playsOf(version)?.sha256 === clip.sha256)
    if (take) return pinned ? clip : { ...clip, clip: mention(`${box.localName}.${take.number}`) }
    gone.add(box.localName)
    return clip
  })
  return { clips: held, gone: [...gone], since: [...since] }
}

/** How long the film of a Timeline is, with the shots that aren't made yet as long as their boxes ask for: the one length it's said to have. */
export function filmMs(store: CanvasStore, asset: Asset): number {
  const fps = asset.timeline?.fps ?? 24
  return (Math.max(...rowsOf(asset.timeline).map(({ clips }) => lay(withPlans(store, clips, fps), fps, 1).frames)) / fps) * 1000
}

/** The files the film of `asset`'s cut would be put together from now, when its newest film is of others: a shot has got its take, a clip another one.
 *  Empty: that film is what the Timeline plays, or it's being made. */
export function filmOwed(asset: Asset | undefined): string {
  const files = (clips: ClipNow[]) => clips.flatMap((clip) => (clip.missing ? [] : (clip.sha256 ?? []))).join(" ")
  const now = files(allClips(rowsOf(asset?.timeline)))
  if (!now || asset?.standing === "making") return ""
  const newest = (asset?.prefixes ?? []).filter((version) => version.main).sort((a, b) => b.number - a.number)[0]
  const made = allClips(rowsOf(newest?.timeline))
  // A file that couldn't be read then would be left out again.
  if (made.some((clip) => clip.missing && clip.missing !== UNMADE && clip.missing !== GONE)) return ""
  return files(made) === now ? "" : now
}

/** What says how long a shot is to be made, where its model can be told, in seconds. */
export function lengthOf(store: CanvasStore, shot: string): { field: string; min: number; max: number; step: number } | undefined {
  const asset = store.get(shot)?.asset
  const field = lookupTool(store.tools.get(), asset?.tool, asset?.kind)?.fields.find(({ role }) => role === "duration")
  return field && { field: field.field, min: field.min ?? 1, max: field.longest ?? field.max ?? Number.POSITIVE_INFINITY, step: field.step || 1 }
}

/** A length in frames as its model takes it, in seconds. */
export const inSteps = (frames: number, fps: number, { min, max, step }: { min: number; max: number; step: number }) =>
  Math.max(min, Math.min(max, Math.round(frames / fps / step) * step))

/** A shot whose end is being pulled: how long it is under the pointer, in frames. */
export interface Pulled {
  shot: string
  frames: number
}

/** `clips` as they're read, each that isn't made yet with the length its box asks for, or that it's `pulled` to. */
export const withPlans = (store: CanvasStore, clips: ClipNow[], fps: number, pulled?: Pulled | null): ClipNow[] =>
  clips.map((clip) => {
    if (clip.missing !== UNMADE) return clip
    const box = store.get(boxOf(clip))
    if (!box) return { ...clip, missing: GONE }
    if (box.asset?.kind !== "video") return clip
    if (pulled?.shot === boxOf(clip)) return { ...clip, planned: pulled.frames } as Planned
    const seconds = Number(valueIn(box, "duration_s") ?? valueIn(box, "duration")) || PLANNED_S
    return { ...clip, planned: Math.max(1, Math.round(seconds * fps)) } as Planned
  })
