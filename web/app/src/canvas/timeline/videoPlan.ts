import type { MainFile, ShotFilm } from "../../api/calcifer"
import { FPS, framePointOf, framePointToken, framesIn, rolePrefixOf, stripRolePrefix } from "../ranges"
import { hexOf } from "../shown"

/** Canonical frame rate `{ num, den }`. */
export interface TimelineRate {
  num: number
  den: number
}

export type VideoTrack = "V1" | "V2"
export type CarriedFrames = 22 | 39 | 56
export type ClipAudioMode = "use_shot" | "mute" | "replace" | "mix"
/** `head_swap` is only read, in plans saved while there was one (cl-1901). */
export type ShotEditMode = "character_swap" | "head_swap" | "motion_transfer" | "style_transfer" | "vfx_edit"
export type ShotRefRole = "reference" | "voice" | "style" | "motion"
export type RefMediaKind = "image" | "video" | "audio"
export type ShotBuildStatus = "draft" | "waiting" | "queued" | "rendering" | "ready" | "stale" | "failed"

export type FrameSelector =
  | { by: "frame"; frame: number }
  | { by: "seconds"; at_s: number }
  | { by: "last" }

export type ShotRef =
  | { kind: "mention"; mention: string; label?: string | null; role?: ShotRefRole | null; voice_owner?: string | null }
  | { kind: "shot_frame"; shot_id: string; selector: FrameSelector; label?: string | null; subject?: string | null; place?: boolean }
  | { kind: "digest"; sha256: string; media: RefMediaKind; take_id?: string | null; label?: string | null }

export interface ShotKeyframe {
  image: string
  at_s: number
}

export interface ContinueFrom {
  shot_id: string
  carried_frames?: CarriedFrames
  out_frame?: number | null
}

/** One concrete <= 15 s generative video shot (`cl-1845`). Films live on `asset.films`, never inside the plan. */
export interface Shot {
  id: string
  label?: string | null
  color?: number | null
  frames: number
  prompt: string
  continue_from?: ContinueFrom | null
  refs?: ShotRef[]
  keyframes?: ShotKeyframe[]
  edit_mode?: ShotEditMode | null
  hear_source_audio?: boolean | null
  generate_audio?: boolean | null
  seed?: number | null
  quality?: string | null
  turbo?: boolean | null
}

/** One editorial placement of a slice `[in, out)` of a `Shot` on `V1` or `V2`. */
export interface TimelineClip {
  id: string
  shot_id: string
  track?: VideoTrack
  at: number
  in: number
  out: number
  audio_mode?: ClipAudioMode | null
  audio_gain_db?: number | null
}

/** Time-aligned Edit Source clip (`<Edit:Video1>`) frame-locked beneath edited shots and `Keep` windows. */
export interface EditSourceClip {
  id: string
  at: number
  in: number
  out: number
  take_id?: string | null
  sha256: string
  source_mention?: string | null
  retain_audio?: boolean
}

/** Time-aligned Audio track clip (music stem, dialogue, or guide track). */
export interface AudioTrackClip {
  id: string
  lane?: number
  at: number
  in_s: number
  out_s: number
  take_id?: string | null
  sha256: string
  source_mention?: string | null
  feed_to_model?: boolean
  gain_db?: number
  muted?: boolean
}

/** Canonical `video_timeline` v2 document (`cl-1845`). */
export interface VideoPlanV2 {
  version: 2
  fps: TimelineRate
  frames: number
  shots: Shot[]
  clips: TimelineClip[]
  edit_sources?: EditSourceClip[]
  audio_tracks?: AudioTrackClip[]
}

export interface SourceTake {
  name: string
  takeId?: string
  number?: number
  file: MainFile
}

export const MAX_SHOT_FRAMES = 362
export const MAX_DRAWN_SHOT_FRAMES = 360
export const MIN_RECOMMENDED_SHOT_FRAMES = 120
export const DEFAULT_SHOT_FRAMES = 120
export const MAX_KEYFRAMES_PER_SHOT = 16
export const MAX_AUDIO_LANES = 4
export const SHOT_PALETTE_SIZE = 8

export const RULER_HEIGHT = 30
export const ARC_LANE_HEIGHT = 44
export const V2_LANE_HEIGHT = 48
export const V1_LANE_HEIGHT = 76
export const EDIT_SOURCE_LANE_HEIGHT = 52
export const AUDIO_LANE_HEIGHT = 46

export interface LaneMetrics {
  readonly id: "ruler" | "arcs" | "V2" | "V1" | "edit_source" | "audio"
  readonly label: string
  readonly sublabel?: string
  readonly y: number
  readonly height: number
  readonly visible: boolean
}

export interface LaneLayout {
  readonly lanes: readonly LaneMetrics[]
  readonly byId: Readonly<Record<LaneMetrics["id"], LaneMetrics>>
  readonly totalHeight: number
}

const SHA256_RE = /^sha256:[a-f0-9]{64}$/
const SHOT_ID_RE = /^[A-Za-z0-9_-]+$/
const VALID_CARRIED = new Set([22, 39, 56])
const frame = (n: number) => Number.isInteger(n) && n >= 0 && n <= 2_147_483_647
export const shotNameKey = (s: string) => s.replace(/[_-]/g, " ").trim().split(/\s+/).join(" ").toLowerCase()
const isValidShotIdString = (id: string): boolean =>
  SHOT_ID_RE.test(id) && !/^[0-9]+$/.test(id) && id.toLowerCase() !== "self"
const validShotId = (id: unknown): id is string => typeof id === "string" && isValidShotIdString(id)

/** Whether `shot` has nothing of its own that one of more than 15 seconds can't have. */
export const plainShot = (shot: Shot): boolean =>
  !shot.continue_from && !shot.refs?.length && !shot.keyframes?.length && [shot.edit_mode, shot.hear_source_audio, shot.generate_audio, shot.seed, shot.quality, shot.turbo].every((own) => own == null)

/** Whether it's a plan the page can show. How long a shot may be is Calcifer's to say: an old plan's long shots come as they are. */
export function validPlanV2(input: unknown): input is VideoPlanV2 {
  if (!input || typeof input !== "object") return false
  const p = input as VideoPlanV2
  if (
    p.version !== 2 ||
    !frame(p.frames) ||
    !p.frames ||
    !frame(p.fps?.num) ||
    !p.fps.num ||
    !frame(p.fps?.den) ||
    !p.fps.den ||
    !Array.isArray(p.shots) ||
    !Array.isArray(p.clips)
  ) {
    return false
  }
  const shotsByKey = new Map<string, Shot>()
  for (const shot of p.shots) {
    if (
      !shot ||
      !validShotId(shot.id) ||
      !frame(shot.frames) ||
      shot.frames < 1 ||
      typeof shot.prompt !== "string"
    ) {
      return false
    }
    const key = shotNameKey(shot.id)
    if (shotsByKey.has(key)) return false
    if (shot.keyframes != null) {
      if (!Array.isArray(shot.keyframes) || shot.keyframes.length > MAX_KEYFRAMES_PER_SHOT) return false
      for (const kf of shot.keyframes) {
        if (
          !kf ||
          typeof kf.image !== "string" ||
          !kf.image.trim() ||
          typeof kf.at_s !== "number" ||
          !Number.isFinite(kf.at_s) ||
          kf.at_s < 0
        ) {
          return false
        }
      }
    }
    shotsByKey.set(key, shot)
  }
  for (const shot of p.shots) {
    if (shot.continue_from != null) {
      const cf = shot.continue_from
      const carried = cf.carried_frames ?? 22
      const prev = typeof cf.shot_id === "string" ? shotsByKey.get(shotNameKey(cf.shot_id)) : undefined
      if (!prev || !VALID_CARRIED.has(carried) || shot.frames > MAX_SHOT_FRAMES - carried) return false
      const out = cf.out_frame ?? prev.frames
      if (!frame(out) || out < carried || out > prev.frames) return false
    }
  }
  const clipIds = new Set<string>()
  const v1: TimelineClip[] = []
  const v2: TimelineClip[] = []
  for (const c of p.clips) {
    if (
      !c ||
      typeof c.id !== "string" ||
      !c.id.trim() ||
      clipIds.has(c.id) ||
      typeof c.shot_id !== "string" ||
      !frame(c.at) ||
      !frame(c.in) ||
      !frame(c.out) ||
      c.out <= c.in
    ) {
      return false
    }
    const shot = shotsByKey.get(shotNameKey(c.shot_id))
    if (!shot || c.out > shot.frames || c.at + (c.out - c.in) > p.frames) return false
    clipIds.add(c.id)
    const track = c.track ?? "V1"
    if (track === "V1") v1.push(c)
    else if (track === "V2") v2.push(c)
    else return false
  }
  for (const track of [v1, v2]) {
    let cursor = 0
    for (const c of [...track].sort((a, b) => a.at - b.at)) {
      if (c.at < cursor) return false
      cursor = c.at + (c.out - c.in)
    }
  }
  if (p.edit_sources != null) {
    if (!Array.isArray(p.edit_sources)) return false
    const esIds = new Set<string>()
    let cursor = 0
    for (const es of [...p.edit_sources].sort((a, b) => a.at - b.at)) {
      if (
        !es ||
        typeof es.id !== "string" ||
        !es.id.trim() ||
        esIds.has(es.id) ||
        !frame(es.at) ||
        !frame(es.in) ||
        !frame(es.out) ||
        es.out <= es.in ||
        es.at < cursor ||
        es.at + (es.out - es.in) > p.frames ||
        !SHA256_RE.test(es.sha256)
      ) {
        return false
      }
      esIds.add(es.id)
      cursor = es.at + (es.out - es.in)
    }
  }
  if (p.audio_tracks != null) {
    if (!Array.isArray(p.audio_tracks)) return false
    const aIds = new Set<string>()
    for (const a of p.audio_tracks) {
      const lane = a?.lane ?? 0
      if (
        !a ||
        typeof a.id !== "string" ||
        !a.id.trim() ||
        aIds.has(a.id) ||
        !Number.isInteger(lane) ||
        lane < 0 ||
        lane >= 4 ||
        !frame(a.at) ||
        a.at >= p.frames ||
        typeof a.in_s !== "number" ||
        typeof a.out_s !== "number" ||
        !Number.isFinite(a.in_s) ||
        !Number.isFinite(a.out_s) ||
        a.in_s < 0 ||
        a.out_s <= a.in_s ||
        !SHA256_RE.test(a.sha256)
      ) {
        return false
      }
      aIds.add(a.id)
    }
  }
  return true
}

function frameRate(measured?: number | null): TimelineRate {
  const fps = measured && Number.isFinite(measured) && measured > 0 ? measured : FPS
  for (const num of [24000, 30000, 60000, 120000]) {
    if (Math.abs(num / 1001 - fps) <= 0.001) return { num, den: 1001 }
  }
  return Number.isInteger(fps) ? { num: fps, den: 1 } : { num: Math.round(fps * 1000), den: 1000 }
}

export const digestOf = (file: MainFile) => "sha256:" + hexOf(file.sha256)
export const rateOf = (plan: Pick<VideoPlanV2, "fps">) => plan.fps.num / plan.fps.den

/** Resolve a video source's frame count via shared `framesIn`, preferring container frames when available. */
export function sourceFrames(take: SourceTake | undefined, seconds = 0): number {
  const file = take?.file
  const fps = frameRate(file?.fps)
  const rate = fps.num / fps.den
  if (!file) return framesIn(seconds * 1000, rate)
  return framesIn({ frames: file.frames, fps: file.fps, duration_ms: file.duration_ms ?? seconds * 1000 }, rate)
}

/** Tight timeline extent in frames matching actual covered clips / edit sources (0 when empty). */
export function timelineExtentFrames(
  plan: Pick<VideoPlanV2, "fps" | "clips" | "edit_sources" | "audio_tracks">,
): number {
  let videoEnd = 0
  for (const c of plan.clips) {
    videoEnd = Math.max(videoEnd, c.at + (c.out - c.in))
  }
  for (const es of plan.edit_sources ?? []) {
    videoEnd = Math.max(videoEnd, es.at + (es.out - es.in))
  }
  let maxAudioAt = -1
  for (const a of plan.audio_tracks ?? []) {
    maxAudioAt = Math.max(maxAudioAt, a.at)
  }
  if (videoEnd > 0) {
    return maxAudioAt >= 0 ? Math.max(videoEnd, maxAudioAt + 1) : videoEnd
  }
  const fps = rateOf(plan)
  let audioEnd = 0
  for (const a of plan.audio_tracks ?? []) {
    audioEnd = Math.max(audioEnd, a.at + Math.max(1, Math.ceil((a.out_s - a.in_s) * fps)))
  }
  return audioEnd
}

/** Return the first uncovered `[start, end)` video gap inside `[0, plan.frames)` or `null` if fully covered. */
export function findFirstUncoveredGap(plan: VideoPlanV2): readonly [number, number] | null {
  if (plan.frames <= 0) return null
  const cuts = new Set<number>([0, plan.frames])
  for (const c of plan.clips) {
    cuts.add(Math.max(0, Math.min(plan.frames, c.at)))
    cuts.add(Math.max(0, Math.min(plan.frames, c.at + (c.out - c.in))))
  }
  for (const es of plan.edit_sources ?? []) {
    cuts.add(Math.max(0, Math.min(plan.frames, es.at)))
    cuts.add(Math.max(0, Math.min(plan.frames, es.at + (es.out - es.in))))
  }
  const points = [...cuts].sort((a, b) => a - b)
  for (let i = 0; i + 1 < points.length; i++) {
    const a = points[i]!
    const b = points[i + 1]!
    if (a >= b) continue
    const coveredByClip = plan.clips.some((c) => c.at <= a && c.at + (c.out - c.in) >= b)
    const coveredByEs = (plan.edit_sources ?? []).some((es) => es.at <= a && es.at + (es.out - es.in) >= b)
    if (!coveredByClip && !coveredByEs) return [a, b]
  }
  return null
}

/** Canonical empty v2 draft for immediate Timeline entry (`frames: 0`, never written until the user edits). */
export function initialPlanV2(take?: SourceTake, _seconds = 15): VideoPlanV2 {
  const file = take?.file
  const fps = frameRate(file?.fps)
  return {
    version: 2,
    fps,
    frames: 0,
    shots: [],
    clips: [],
  }
}

export type ParsedVideoPlan =
  | { readonly invalid: true }
  | { readonly invalid: false; readonly plan: VideoPlanV2 }

/**
 * Parse a canonical `video_timeline` v2 document handed by Calcifer (`#6393` performs the sole
 * lossless v1 -> v2 upgrade on the server). Initializes an empty v2 workspace only when the field
 * is absent/null on a brand-new box, and returns `{ invalid: true }` for non-v2 or malformed
 * payloads without ever re-slicing or overwriting legacy v1 `segments`/`same`.
 */
export function parseVideoPlan(saved: unknown, take?: SourceTake, seconds = 15): ParsedVideoPlan {
  if (saved == null) {
    return { invalid: false, plan: initialPlanV2(take, seconds) }
  }
  if (!validPlanV2(saved)) return { invalid: true }
  return { invalid: false, plan: saved }
}

// ---------------------------------------------------------------------------
// Canonical v2 Multi-Track Operations (cl-1847)
// ---------------------------------------------------------------------------

export function shotById(plan: VideoPlanV2, shotId: string): Shot | undefined {
  const key = shotNameKey(shotId)
  return plan.shots.find((s) => shotNameKey(s.id) === key)
}

export function clipById(plan: VideoPlanV2, clipId: string): TimelineClip | undefined {
  return plan.clips.find((c) => c.id === clipId)
}

export function clipsForShot(plan: VideoPlanV2, shotId: string): TimelineClip[] {
  const key = shotNameKey(shotId)
  return plan.clips.filter((c) => shotNameKey(c.shot_id) === key).sort((a, b) => a.at - b.at)
}

export function shotColorIndex(plan: VideoPlanV2, shotId: string): number {
  const index = plan.shots.findIndex((s) => shotNameKey(s.id) === shotNameKey(shotId))
  if (index < 0) return 0
  const explicit = plan.shots[index]!.color
  if (typeof explicit === "number" && Number.isInteger(explicit) && explicit >= 0) {
    return explicit % SHOT_PALETTE_SIZE
  }
  return index % SHOT_PALETTE_SIZE
}

/** Format a duration in clean human seconds (e.g. `5 s`, `7.5 s`, never `5.0s (120f)`). */
export function formatDurationClean(seconds: number): string {
  const safe = Math.max(0, Number.isFinite(seconds) ? seconds : 0)
  const rounded = Math.round(safe * 10) / 10
  return `${Number.isInteger(rounded) ? rounded : rounded.toFixed(1)} s`
}

/** Canonical key-sorted JSON serialization ignoring `undefined` properties, for exact no-op commit checks. */
export function canonicalPlanJson(value: unknown): string {
  const normalize = (v: unknown): unknown => {
    if (v === null || v === undefined) return null
    if (Array.isArray(v)) return v.map(normalize)
    if (typeof v === "object") {
      const out: Record<string, unknown> = {}
      for (const key of Object.keys(v as Record<string, unknown>).sort()) {
        const child = (v as Record<string, unknown>)[key]
        if (child !== undefined) out[key] = normalize(child)
      }
      return out
    }
    return v
  }
  return JSON.stringify(normalize(value))
}

export function shotDisplayLabel(shot: Shot, index = 0): string {
  const trimmed = shot.label?.trim()
  if (trimmed) return trimmed
  const segMatch = /^seg(\d+)(?:_[a-z]+)?$/i.exec(shot.id)
  if (segMatch) return `Shot ${segMatch[1]}`
  const partMatch = /^.+__p(\d+)$/i.exec(shot.id)
  if (partMatch) return `Shot ${partMatch[1]}`
  const shotMatch = /^shot[_-]?(\d+)$/i.exec(shot.id)
  if (shotMatch) return `Shot ${shotMatch[1]}`
  return shot.id || `Shot ${index + 1}`
}

/** A few letters that no other page or computer makes up at the same moment, and that no removed shot had. */
function ownLetters(): string {
  const letters = "bcdfghjkmnpqrstvwxyz"
  return Array.from(crypto.getRandomValues(new Uint8Array(7)), (n) => letters[n % letters.length]).join("")
}

/** `seg3_kdqmwrt`: shown as Shot 3, and its own for good. */
export function nextShotId(plan: VideoPlanV2): string {
  const last = Math.max(0, ...plan.shots.map((s) => Number(/^seg(\d+)(?:_|$)/i.exec(s.id)?.[1] ?? 0)))
  return `seg${last + 1}_${ownLetters()}`
}

export function nextClipId(): string {
  return `clip_${ownLetters()}`
}

export function nextShotColor(plan: VideoPlanV2): number {
  const counts = Array.from({ length: SHOT_PALETTE_SIZE }, () => 0)
  for (const shot of plan.shots) {
    const idx = shotColorIndex(plan, shot.id)
    counts[idx] += 1
  }
  let best = 0
  for (let i = 1; i < SHOT_PALETTE_SIZE; i++) {
    if (counts[i] < counts[best]) best = i
  }
  return best
}

/** Resolve a `FrameSelector` to an editorial frame index `[0, shot.frames - 1]`. */
export function resolveSelectorFrame(shot: Shot, selector: FrameSelector, fps: number): number {
  const last = Math.max(0, shot.frames - 1)
  if (selector.by === "last") return last
  if (selector.by === "frame") return Math.max(0, Math.min(last, Math.round(selector.frame)))
  return Math.max(0, Math.min(last, Math.round(selector.at_s * fps)))
}

/** Format a canonical `<shot_id:selector>` mention string (with outer angle brackets). */
export function shotFrameMention(shotId: string, selector: FrameSelector): string {
  return `<${framePointToken(shotId, selector)}>`
}

/** Parse `<shot_id:selector>` or `<role:shot_id:selector>` (with or without outer angle brackets) against `plan.shots`. */
export function parseShotFrameRef(
  plan: VideoPlanV2,
  raw: string,
): { readonly shot: Shot; readonly selector: FrameSelector } | null {
  const trimmed = raw.trim()
  const inner = trimmed.startsWith("<") && trimmed.endsWith(">") ? trimmed.slice(1, -1) : trimmed
  const fp = framePointOf(inner)
  if (!fp) return null
  const shot = shotById(plan, stripRolePrefix(fp.base))
  if (!shot) return null
  return { shot, selector: fp.selector }
}

/** Whether `shotId` is an Edit Shot (has `edit_mode` set or a V1 clip overlapping an `EditSourceClip`). */
export function isEditShot(plan: VideoPlanV2, shotId: string): boolean {
  const shot = shotById(plan, shotId)
  if (!shot) return false
  if (shot.edit_mode != null) return true
  return clipsForShot(plan, shot.id).some(
    (c) => (c.track ?? "V1") === "V1" && editSourcesUnder(plan, c).length > 0,
  )
}

/** True when `film` carries a playable video file held by Calcifer. */
export function isPlayableShotFilm(film: ShotFilm | undefined): film is ShotFilm & { readonly main: MainFile } {
  return Boolean(film?.main && film.main.path && !film.main.absent && film.main.sha256)
}

/** Return all Calcifer `ShotFilm`s belonging to `shotId`, preserving server order (playing film first). */
export function filmsForShot(films: readonly ShotFilm[] | undefined, shotId: string): ShotFilm[] {
  if (!films?.length) return []
  const key = shotNameKey(shotId)
  return films.filter((film) => shotNameKey(film.shot) === key)
}

/** Return the playing `ShotFilm` for `shotId` (`plays === true` with a playable file), if any. */
export function playingFilmForShot(
  films: readonly ShotFilm[] | undefined,
  shotId: string,
): (ShotFilm & { readonly main: MainFile }) | undefined {
  const match = filmsForShot(films, shotId).find((film) => Boolean(film.plays))
  return isPlayableShotFilm(match) ? match : undefined
}

/** Films whose shot is no longer present in `plan.shots` (surfaced with Delete so rendered work is never hidden). */
export function orphanedFilms(plan: VideoPlanV2, films: readonly ShotFilm[] | undefined): ShotFilm[] {
  if (!films?.length) return []
  const liveKeys = new Set(plan.shots.map((s) => shotNameKey(s.id)))
  return films.filter((film) => !liveKeys.has(shotNameKey(film.shot)))
}

/** Shots that do NOT yet have a playing film matching what the shot currently says (`plays && suits`). */
export function shotsNeedingRender(plan: VideoPlanV2, films: readonly ShotFilm[] | undefined): Shot[] {
  return plan.shots.filter((shot) => {
    const playing = filmsForShot(films, shot.id).find((film) => Boolean(film.plays))
    return !(playing && playing.suits)
  })
}

/** Count of shots in `plan` with an up-to-date playing film (`plays && suits`). */
export function readyShotCount(plan: VideoPlanV2 | null | undefined, films: readonly ShotFilm[] | undefined): number {
  if (!plan) return 0
  return plan.shots.length - shotsNeedingRender(plan, films).length
}

/** Compute the strict 1:1 time-aligned multi-track lane stack (`cl-1847` §2.2). */
export function computeLaneLayout(
  plan: VideoPlanV2,
  options: { readonly draggingToV2?: boolean } = {},
): LaneLayout {
  const showV2 =
    Boolean(options.draggingToV2) || plan.clips.some((clip) => (clip.track ?? "V1") === "V2")
  const showEditSource = (plan.edit_sources?.length ?? 0) > 0
  const showAudio = (plan.audio_tracks?.length ?? 0) > 0

  const defs: Array<{ id: LaneMetrics["id"]; label: string; sublabel?: string; height: number; visible: boolean }> = [
    { id: "ruler", label: "", height: RULER_HEIGHT, visible: true },
    { id: "arcs", label: "", height: ARC_LANE_HEIGHT, visible: true },
    { id: "V2", label: "V2", sublabel: "Overlay", height: showV2 ? V2_LANE_HEIGHT : 0, visible: showV2 },
    { id: "V1", label: "Video", height: V1_LANE_HEIGHT, visible: true },
    {
      id: "edit_source",
      label: "Edit",
      sublabel: "Source",
      height: showEditSource ? EDIT_SOURCE_LANE_HEIGHT : 0,
      visible: showEditSource,
    },
    { id: "audio", label: "Audio", height: showAudio ? AUDIO_LANE_HEIGHT : 0, visible: showAudio },
  ]

  let y = 0
  const lanes: LaneMetrics[] = []
  const byId = {} as Record<LaneMetrics["id"], LaneMetrics>
  for (const def of defs) {
    const lane: LaneMetrics = { ...def, y }
    lanes.push(lane)
    byId[def.id] = lane
    y += lane.height
  }
  return { lanes, byId, totalHeight: y }
}

/** Snap `rawFrame` to the nearest target within `radiusPx` screen pixels (returns integer frame). */
export function findSnapFrame(
  rawFrame: number,
  scale: number,
  targets: readonly number[],
  radiusPx = 8,
): { readonly frame: number; readonly snapped: boolean } {
  const rounded = Math.max(0, Math.round(rawFrame))
  if (!(scale > 0) || !targets.length) return { frame: rounded, snapped: false }
  const maxDistFrames = radiusPx / scale
  let bestTarget: number | null = null
  let bestDist = maxDistFrames + 1e-9
  for (const target of targets) {
    if (!Number.isFinite(target) || target < 0) continue
    const dist = Math.abs(rawFrame - target)
    if (dist < bestDist) {
      bestDist = dist
      bestTarget = Math.round(target)
    }
  }
  return bestTarget !== null ? { frame: bestTarget, snapped: true } : { frame: rounded, snapped: false }
}

/** Find the first non-overlapping frame slot on `track` of length `len` at or after `preferredAt`. */
export function findFreeSlotOnTrack(
  plan: VideoPlanV2,
  track: VideoTrack,
  preferredAt: number,
  len: number,
  ignoreClipId?: string,
  avoidEditSources = false,
): number {
  const occupied: Array<{ at: number; end: number }> = plan.clips
    .filter((c) => (c.track ?? "V1") === track && c.id !== ignoreClipId)
    .map((c) => ({ at: c.at, end: c.at + (c.out - c.in) }))
  if (avoidEditSources && track === "V1") {
    for (const es of plan.edit_sources ?? []) {
      occupied.push({ at: es.at, end: es.at + (es.out - es.in) })
    }
  }
  occupied.sort((a, b) => a.at - b.at)
  let candidate = Math.max(0, Math.round(preferredAt))
  for (const span of occupied) {
    if (candidate + len <= span.at) break
    if (candidate < span.end) candidate = span.end
  }
  return candidate
}

/** Add a new `Shot` and its matching initial `TimelineClip` (auto-extending `plan.frames` if needed). */
export function addShotAndClip(
  plan: VideoPlanV2,
  opts: {
    readonly at?: number
    readonly frames?: number
    readonly track?: VideoTrack
    readonly prompt?: string
    readonly label?: string
    readonly continueFrom?: ContinueFrom | null
    readonly keyframes?: ShotKeyframe[]
    readonly refs?: ShotRef[]
    readonly editMode?: ShotEditMode | null
  } = {},
): { readonly plan: VideoPlanV2; readonly shotId: string; readonly clipId: string } {
  const track: VideoTrack = opts.track ?? "V1"
  const carried = opts.continueFrom?.carried_frames ?? 0
  const maxFrames = opts.continueFrom ? MAX_SHOT_FRAMES - (carried || 22) : MAX_DRAWN_SHOT_FRAMES
  const frames = Math.max(1, Math.min(maxFrames, Math.round(opts.frames ?? DEFAULT_SHOT_FRAMES)))
  const shotId = nextShotId(plan)
  const clipId = nextClipId()
  const color = nextShotColor(plan)
  const avoidEditSources = track === "V1" && !opts.editMode
  let defaultAt = plan.clips
    .filter((c) => (c.track ?? "V1") === track)
    .reduce((end, c) => Math.max(end, c.at + (c.out - c.in)), 0)
  if (avoidEditSources) {
    for (const es of plan.edit_sources ?? []) {
      defaultAt = Math.max(defaultAt, es.at + (es.out - es.in))
    }
  }
  const at = findFreeSlotOnTrack(plan, track, opts.at ?? defaultAt, frames, undefined, avoidEditSources)

  const shot: Shot = {
    id: shotId,
    label: opts.label?.trim() || `Shot ${plan.shots.length + 1}`,
    color,
    frames,
    prompt: opts.prompt ?? "",
    ...(opts.continueFrom ? { continue_from: opts.continueFrom } : {}),
    ...(opts.refs?.length ? { refs: [...opts.refs] } : {}),
    ...(opts.keyframes?.length ? { keyframes: [...opts.keyframes] } : {}),
    ...(opts.editMode ? { edit_mode: opts.editMode } : {}),
  }
  const clip: TimelineClip = {
    id: clipId,
    shot_id: shotId,
    track,
    at,
    in: 0,
    out: frames,
  }
  const nextClips = [...plan.clips, clip]
  const neededFrames = timelineExtentFrames({
    fps: plan.fps,
    clips: nextClips,
    edit_sources: plan.edit_sources,
    audio_tracks: plan.audio_tracks,
  })
  return {
    plan: {
      ...plan,
      frames: neededFrames,
      shots: [...plan.shots, shot],
      clips: nextClips,
    },
    shotId,
    clipId,
  }
}

/**
 * Razor-split a placed `clip` at timeline frame `splitFrame` into two linked slices pointing to the
 * exact same `shot_id` (zero re-render, shared color, label, prompt, refs, keyframes, and takes).
 * Refuses Edit Source shots to preserve Rust `Timeline::validate_detailed()` 1:1 frame-lock invariants.
 */
export function razorSplitClip(
  plan: VideoPlanV2,
  clipId: string,
  splitFrame: number,
): { readonly plan: VideoPlanV2; readonly leftClipId: string; readonly rightClipId: string } | null {
  const target = clipById(plan, clipId)
  if (!target) return null
  if (isEditShot(plan, target.shot_id)) return null
  const len = target.out - target.in
  const offset = Math.round(splitFrame) - target.at
  if (offset <= 0 || offset >= len) return null
  const rightClipId = nextClipId()
  const leftClip: TimelineClip = {
    ...target,
    out: target.in + offset,
  }
  const rightClip: TimelineClip = {
    ...target,
    id: rightClipId,
    at: target.at + offset,
    in: target.in + offset,
    out: target.out,
  }
  const clips = plan.clips.flatMap((c) => (c.id === clipId ? [leftClip, rightClip] : [c]))
  return {
    plan: { ...plan, clips },
    leftClipId: leftClip.id,
    rightClipId: rightClip.id,
  }
}

/** Razor-split whichever clip covers `frameNum` (preferring `preferredTrack`, then `V1`, then `V2`). */
export function razorSplitAtFrame(
  plan: VideoPlanV2,
  frameNum: number,
  preferredTrack?: VideoTrack,
): ReturnType<typeof razorSplitClip> {
  const tracks: VideoTrack[] = preferredTrack ? [preferredTrack] : ["V1", "V2"]
  for (const track of tracks) {
    const hit = plan.clips.find(
      (c) => (c.track ?? "V1") === track && frameNum > c.at && frameNum < c.at + (c.out - c.in),
    )
    if (hit) return razorSplitClip(plan, hit.id, frameNum)
  }
  return null
}

/** Floor `(frameCount - 1) / fps` to 3 decimals so `Math.round(at_s * fps) < frameCount` strictly matches Rust `timeline.rs`. */
export function maxKeyframeSeconds(frameCount: number, fps: number): number {
  const maxFrame = Math.max(0, frameCount - 1)
  const raw = maxFrame / fps
  const floored = Math.floor(raw * 1000) / 1000
  return Math.round(floored * fps) <= maxFrame ? floored : Math.max(0, Math.floor((raw - 1e-4) * 1000) / 1000)
}

/**
 * Detach one split slice (`clipId`) from a shared `Shot` into a brand-new independent `Shot`:
 * clones prompt/refs/settings with fresh `shot_id` + distinct color, sets `frames = clip.out - clip.in`,
 * keeps only keyframes inside `[clip.in, clip.out]` shifted by `-clip.in / fps` (clamped strictly to `(sliceFrames - 1) / fps`),
 * clears `edit_mode` on detached slices, and rebinds only `clipId`.
 */
export function makeIndependentShot(
  plan: VideoPlanV2,
  clipId: string,
): { readonly plan: VideoPlanV2; readonly newShotId: string } | null {
  const target = clipById(plan, clipId)
  if (!target) return null
  const parent = shotById(plan, target.shot_id)
  if (!parent) return null
  const siblings = clipsForShot(plan, parent.id)
  if (siblings.length <= 1) return null

  const fps = rateOf(plan)
  const sliceFrames = target.out - target.in
  const sliceInS = target.in / fps
  const sliceOutS = target.out / fps
  const maxAtS = maxKeyframeSeconds(sliceFrames, fps)
  const newShotId = nextShotId(plan)
  const parentColor = shotColorIndex(plan, parent.id)
  let newColor = nextShotColor(plan)
  if (newColor === parentColor) newColor = (parentColor + 1) % SHOT_PALETTE_SIZE

  const remappedKeyframes: ShotKeyframe[] = (parent.keyframes ?? [])
    .filter((kf) => kf.at_s >= sliceInS - 1e-6 && kf.at_s <= sliceOutS + 1e-6)
    .map((kf) => {
      const shifted = Math.max(0, Math.min(maxAtS, Math.round((kf.at_s - sliceInS) * 1000) / 1000))
      return { image: kf.image, at_s: shifted }
    })

  // Ensure shifted keyframes stay strictly within [0, sliceFrames - 1] without colliding on the same frame
  const dedupedKeyframes: ShotKeyframe[] = []
  const usedFrames = new Set<number>()
  for (const kf of remappedKeyframes.sort((a, b) => a.at_s - b.at_s)) {
    const qf = Math.round(kf.at_s * fps)
    if (qf < 0 || qf >= sliceFrames || usedFrames.has(qf)) continue
    usedFrames.add(qf)
    dedupedKeyframes.push(kf)
  }

  const baseLabel = shotDisplayLabel(parent)
  const { edit_mode: _droppedEditMode, ...parentRest } = parent
  const newShot: Shot = {
    ...parentRest,
    id: newShotId,
    label: `${baseLabel} (copy)`,
    color: newColor,
    frames: sliceFrames,
    // A mid-shot slice no longer starts at the continuation boundary
    continue_from: target.in === 0 ? parent.continue_from ?? null : null,
    refs: parent.refs ? parent.refs.map((r) => ({ ...r })) : undefined,
    keyframes: dedupedKeyframes.length ? dedupedKeyframes : undefined,
  }
  const newClip: TimelineClip = {
    ...target,
    shot_id: newShotId,
    in: 0,
    out: sliceFrames,
  }

  return {
    plan: {
      ...plan,
      shots: [...plan.shots, newShot],
      clips: plan.clips.map((c) => (c.id === clipId ? newClip : c)),
    },
    newShotId,
  }
}

/** Insert a pinned keyframe (`cr-757`) on `shotId` enforcing Edit Source exclusion, cap <= 16, bounds, continuation frame-0 rule, and distinct quantized frames. */
export function pinKeyframe(
  plan: VideoPlanV2,
  shotId: string,
  keyframe: ShotKeyframe,
): { readonly ok: true; readonly plan: VideoPlanV2 } | { readonly ok: false; readonly reason: string } {
  const shot = shotById(plan, shotId)
  if (!shot) return { ok: false, reason: `Shot ${shotId} not found.` }
  if (isEditShot(plan, shot.id)) {
    return { ok: false, reason: "Edit Source shots follow the source plate directly and cannot use pinned keyframes." }
  }
  const existing = shot.keyframes ?? []
  if (existing.length >= MAX_KEYFRAMES_PER_SHOT) {
    return { ok: false, reason: `A shot can have at most ${MAX_KEYFRAMES_PER_SHOT} pinned keyframes.` }
  }
  const fps = rateOf(plan)
  const maxAtS = maxKeyframeSeconds(shot.frames, fps)
  if (!Number.isFinite(keyframe.at_s) || keyframe.at_s < 0 || keyframe.at_s > shot.frames / fps + 1e-6) {
    return { ok: false, reason: `Keyframe timestamp ${keyframe.at_s}s is outside this shot (0–${(shot.frames / fps).toFixed(2)}s).` }
  }
  const clampedAtS = Math.min(maxAtS, Math.max(0, Math.round(keyframe.at_s * 1000) / 1000))
  const quantized = Math.round(clampedAtS * fps)
  if (quantized >= shot.frames) {
    return { ok: false, reason: `Keyframe timestamp ${keyframe.at_s}s exceeds shot length.` }
  }
  if (shot.continue_from && quantized === 0) {
    return { ok: false, reason: "Frame 0 is owned by Continue motion; pin keyframes at > 0.0s or switch to Hard Cut." }
  }
  for (const kf of existing) {
    if (Math.min(shot.frames - 1, Math.round(kf.at_s * fps)) === quantized) {
      return { ok: false, reason: `Another keyframe is already pinned at frame ${quantized} (${(quantized / fps).toFixed(2)}s).` }
    }
  }
  const nextKeyframes = [...existing, { image: keyframe.image.trim(), at_s: clampedAtS }].sort(
    (a, b) => a.at_s - b.at_s,
  )
  return {
    ok: true,
    plan: {
      ...plan,
      shots: plan.shots.map((s) => (s.id === shot.id ? { ...s, keyframes: nextKeyframes } : s)),
    },
  }
}

/** Slide an existing keyframe (`index`) on `shotId` to `newAtS`, enforcing >= 1 frame separation and continuation bounds. */
export function moveKeyframe(
  plan: VideoPlanV2,
  shotId: string,
  index: number,
  newAtS: number,
): { readonly ok: true; readonly plan: VideoPlanV2; readonly at_s: number } | { readonly ok: false; readonly reason: string } {
  const shot = shotById(plan, shotId)
  if (!shot) return { ok: false, reason: `Shot ${shotId} not found.` }
  const existing = shot.keyframes ?? []
  if (index < 0 || index >= existing.length) return { ok: false, reason: "Keyframe index out of range." }
  const fps = rateOf(plan)
  const minFrame = shot.continue_from ? 1 : 0
  const maxFrame = Math.max(minFrame, shot.frames - 1)
  const rawFrame = Math.max(minFrame, Math.min(maxFrame, Math.round(newAtS * fps)))
  const occupied = new Set(
    existing
      .map((kf, i) => (i === index ? -1 : Math.min(maxFrame, Math.round(kf.at_s * fps))))
      .filter((f) => f >= 0),
  )
  // Find nearest unoccupied frame if sliding over another keyframe
  let resolvedFrame = rawFrame
  if (occupied.has(resolvedFrame)) {
    let found = -1
    for (let delta = 1; delta <= shot.frames; delta++) {
      if (rawFrame + delta <= maxFrame && !occupied.has(rawFrame + delta)) {
        found = rawFrame + delta
        break
      }
      if (rawFrame - delta >= minFrame && !occupied.has(rawFrame - delta)) {
        found = rawFrame - delta
        break
      }
    }
    if (found < 0) return { ok: false, reason: "No free frame available for this keyframe." }
    resolvedFrame = found
  }
  const finalAtS = Math.round((resolvedFrame / fps) * 1000) / 1000
  const updated = existing
    .map((kf, i) => (i === index ? { ...kf, at_s: finalAtS } : kf))
    .sort((a, b) => a.at_s - b.at_s)
  return {
    ok: true,
    at_s: finalAtS,
    plan: {
      ...plan,
      shots: plan.shots.map((s) => (s.id === shot.id ? { ...s, keyframes: updated } : s)),
    },
  }
}

export function removeKeyframe(plan: VideoPlanV2, shotId: string, index: number): VideoPlanV2 {
  const shot = shotById(plan, shotId)
  if (!shot || !shot.keyframes) return plan
  const next = shot.keyframes.filter((_, i) => i !== index)
  return {
    ...plan,
    shots: plan.shots.map((s) => (s.id === shot.id ? { ...s, keyframes: next.length ? next : undefined } : s)),
  }
}

export function addShotRef(plan: VideoPlanV2, shotId: string, ref: ShotRef): VideoPlanV2 {
  const shot = shotById(plan, shotId)
  if (!shot) return plan
  const existing = shot.refs ?? []
  const dup = existing.some((r) => JSON.stringify(r) === JSON.stringify(ref))
  if (dup) return plan
  return {
    ...plan,
    shots: plan.shots.map((s) => (s.id === shot.id ? { ...s, refs: [...existing, ref] } : s)),
  }
}

export function removeShotRef(plan: VideoPlanV2, shotId: string, index: number): VideoPlanV2 {
  const shot = shotById(plan, shotId)
  if (!shot || !shot.refs) return plan
  const next = shot.refs.filter((_, i) => i !== index)
  return {
    ...plan,
    shots: plan.shots.map((s) => (s.id === shot.id ? { ...s, refs: next.length ? next : undefined } : s)),
  }
}

/** Normalize a `FrameSelector` against `maxFrames` so it stays strictly within `[0, maxFrames - 1]`. */
function normalizeSelectorForShot(selector: FrameSelector, maxFrames: number, fps: number): FrameSelector {
  if (selector.by === "last") return { by: "last" }
  const last = Math.max(0, maxFrames - 1)
  if (selector.by === "frame") {
    const safe = Number.isFinite(selector.frame) ? selector.frame : 0
    return { by: "frame", frame: Math.max(0, Math.min(last, Math.round(safe))) }
  }
  const safe = Number.isFinite(selector.at_s) ? Math.max(0, selector.at_s) : 0
  const maxS = maxKeyframeSeconds(maxFrames, fps)
  const rounded = Math.round(safe * 1000) / 1000
  return { by: "seconds", at_s: Math.min(maxS, rounded) }
}

/** Where `ref` stands among `shotId`'s references now; -1 once it was changed or taken out. A place noted earlier may be another one's by now. */
export function shotRefIndex(plan: VideoPlanV2, shotId: string, ref: ShotRef): number {
  const same = canonicalPlanJson(ref)
  return (shotById(plan, shotId)?.refs ?? []).findIndex((other) => canonicalPlanJson(other) === same)
}

/** Update the frame/timestamp selector on `shot.refs[index]` (either `ShotFrame` or inline `<shot:t>` `Mention`), preserving `label`/`subject`/`place`. */
export function updateShotRefSelector(
  plan: VideoPlanV2,
  shotId: string,
  index: number,
  selector: FrameSelector,
): VideoPlanV2 {
  const shot = shotById(plan, shotId)
  if (!shot?.refs || index < 0 || index >= shot.refs.length) return plan
  const current = shot.refs[index]!
  const fps = rateOf(plan)
  let updated: ShotRef
  if (current.kind === "shot_frame") {
    const target = shotById(plan, current.shot_id)
    const nextSelector = target ? normalizeSelectorForShot(selector, target.frames, fps) : selector
    updated = { ...current, selector: nextSelector }
  } else if (current.kind === "mention") {
    const parsed = parseShotFrameRef(plan, current.mention)
    if (!parsed) return plan
    const trimmed = current.mention.trim()
    const bracketed = trimmed.startsWith("<") && trimmed.endsWith(">")
    const inner = bracketed ? trimmed.slice(1, -1) : trimmed
    const prefix = rolePrefixOf(inner)
    const nextSelector = normalizeSelectorForShot(selector, parsed.shot.frames, fps)
    const token = `${prefix}${framePointToken(parsed.shot.id, nextSelector)}`
    updated = { ...current, mention: bracketed ? `<${token}>` : token }
  } else {
    return plan
  }
  const nextRefs = shot.refs.map((r, i) => (i === index ? updated : r))
  return {
    ...plan,
    shots: plan.shots.map((s) => (s.id === shot.id ? { ...s, refs: nextRefs } : s)),
  }
}

/**
 * Replace `shot.refs[index]` with a picture mention of the user's own (an existing project image/character box or newly uploaded image).
 * When replacing a continuity cutout (`subject` + `label`), also rewrites matching `<Label>` mentions in `shot.prompt` so no dangling
 * missing mention is left behind — all in one undoable edit.
 */
export function replaceShotRefWithPicture(
  plan: VideoPlanV2,
  shotId: string,
  index: number,
  pictureMention: string,
): VideoPlanV2 {
  const shot = shotById(plan, shotId)
  if (!shot?.refs || index < 0 || index >= shot.refs.length) return plan
  const trimmed = pictureMention.trim()
  if (!trimmed) return plan
  const bare = trimmed.startsWith("<") && trimmed.endsWith(">") ? trimmed.slice(1, -1).trim() : trimmed
  if (!bare) return plan
  const normalized = `<${bare}>`
  const previous = shot.refs[index]!
  const replacement: ShotRef = { kind: "mention", mention: normalized }

  const nextRefs: ShotRef[] = []
  const replacementKey = canonicalPlanJson(replacement)
  for (let i = 0; i < shot.refs.length; i++) {
    if (i === index) {
      if (!nextRefs.some((r) => canonicalPlanJson(r) === replacementKey)) nextRefs.push(replacement)
      continue
    }
    const other = shot.refs[i]!
    if (canonicalPlanJson(other) === replacementKey) continue
    nextRefs.push(other)
  }

  let nextPrompt = shot.prompt
  if (previous.kind === "shot_frame" && previous.subject?.trim() && previous.label?.trim()) {
    const oldKey = shotNameKey(previous.label)
    const stillOwned = nextRefs.some(
      (r) =>
        r.kind === "shot_frame" &&
        Boolean(r.subject?.trim()) &&
        Boolean(r.label?.trim()) &&
        shotNameKey(r.label!) === oldKey,
    )
    if (!stillOwned) {
      nextPrompt = shot.prompt.replace(/<([^<>\n]+)>/g, (full, inner: string) =>
        shotNameKey(inner) === oldKey ? normalized : full,
      )
    }
  }

  return {
    ...plan,
    shots: plan.shots.map((s) => (s.id === shot.id ? { ...s, prompt: nextPrompt, refs: nextRefs } : s)),
  }
}

/** Opaque 8-hex version tag for a shot-reference picture URL; returns `null` when the source shot has no playable film.
 *  Hashed via FNV-1a so private `subject`/`label` descriptions never appear in URL query strings. */
export function shotRefPictureVersion(
  ref: ShotRef,
  sourceFilm: ShotFilm | undefined,
  shotFilms: readonly ShotFilm[] | undefined,
  shotStatus?: ShotBuildStatus,
): string | null {
  if (!isPlayableShotFilm(sourceFilm)) return null
  const refSig =
    ref.kind === "shot_frame"
      ? `${ref.shot_id}|${framePointToken(ref.shot_id, ref.selector)}|${ref.label ?? ""}|${ref.subject ?? ""}|${ref.place ? "1" : "0"}`
      : ref.kind === "mention"
        ? ref.mention
        : ref.sha256
  const ownFilms = (shotFilms ?? []).map((f) => `${f.id}:${f.plays ? 1 : 0}:${f.suits ? 1 : 0}`).join(",")
  const raw = `${sourceFilm.id}|${sourceFilm.main.sha256}|${refSig}|${ownFilms}|${shotStatus ?? ""}`
  let hash = 0x811c9dc5
  for (let i = 0; i < raw.length; i++) {
    hash = Math.imul(hash ^ raw.charCodeAt(i), 0x01000193) >>> 0
  }
  return hash.toString(16).padStart(8, "0")
}

/** Return every adjoining seam on V1 between clips of distinct `shot_id`s where `next.in === 0`. */
export function adjoiningSeams(
  plan: VideoPlanV2,
): Array<{ readonly prev: TimelineClip; readonly next: TimelineClip; readonly at: number; readonly continuous: boolean }> {
  const v1 = plan.clips.filter((c) => (c.track ?? "V1") === "V1").sort((a, b) => a.at - b.at)
  const seams: Array<{ prev: TimelineClip; next: TimelineClip; at: number; continuous: boolean }> = []
  for (let i = 0; i + 1 < v1.length; i++) {
    const prev = v1[i]!
    const next = v1[i + 1]!
    const prevEnd = prev.at + (prev.out - prev.in)
    if (prevEnd !== next.at) continue
    if (shotNameKey(prev.shot_id) === shotNameKey(next.shot_id)) continue
    if (next.in !== 0) continue
    const nextShot = shotById(plan, next.shot_id)
    const continuous = Boolean(
      nextShot?.continue_from && shotNameKey(nextShot.continue_from.shot_id) === shotNameKey(prev.shot_id),
    )
    seams.push({ prev, next, at: next.at, continuous })
  }
  return seams
}

/** Edit Source clips overlapping a given timeline clip. */
export function editSourcesUnder(plan: VideoPlanV2, clip: TimelineClip): EditSourceClip[] {
  const start = clip.at
  const end = clip.at + (clip.out - clip.in)
  return (plan.edit_sources ?? []).filter((es) => {
    const esEnd = es.at + (es.out - es.in)
    return es.at < end && esEnd > start
  })
}

/** Time-aligned Audio track slices overlapping a given timeline clip. */
export function audioSlicesUnder(
  plan: VideoPlanV2,
  clip: TimelineClip,
): Array<{ readonly track: AudioTrackClip; readonly overlapStartFrame: number; readonly overlapEndFrame: number; readonly sourceStartS: number; readonly sourceEndS: number }> {
  const fps = rateOf(plan)
  const start = clip.at
  const end = clip.at + (clip.out - clip.in)
  const out: Array<{
    track: AudioTrackClip
    overlapStartFrame: number
    overlapEndFrame: number
    sourceStartS: number
    sourceEndS: number
  }> = []
  for (const track of plan.audio_tracks ?? []) {
    const trackLenFrames = Math.max(1, Math.round((track.out_s - track.in_s) * fps))
    const tEnd = track.at + trackLenFrames
    const oStart = Math.max(start, track.at)
    const oEnd = Math.min(end, tEnd)
    if (oEnd <= oStart) continue
    out.push({
      track,
      overlapStartFrame: oStart,
      overlapEndFrame: oEnd,
      sourceStartS: track.in_s + (oStart - track.at) / fps,
      sourceEndS: track.in_s + (oEnd - track.at) / fps,
    })
  }
  return out
}

/** Clamp a `FrameSelector` against `maxFrames` so `resolve_editorial_frame` stays within `[0, maxFrames - 1]`. */
function clampSelectorToFrames(selector: FrameSelector, maxFrames: number, fps: number): FrameSelector {
  if (selector.by === "last") return selector
  const last = Math.max(0, maxFrames - 1)
  if (selector.by === "frame") {
    return selector.frame <= last ? selector : { by: "frame", frame: last }
  }
  if (Math.round(selector.at_s * fps) <= last) return selector
  return { by: "seconds", at_s: maxKeyframeSeconds(maxFrames, fps) }
}

/** Rewrite any `<shot:selector>` or `<role:shot:selector>` token targeting `shotKey` so its selector stays within `maxFrames`. */
function clampMentionToShotFrames(mention: string, shotKey: string, maxFrames: number, fps: number): string {
  const trimmed = mention.trim()
  const bracketed = trimmed.startsWith("<") && trimmed.endsWith(">")
  const inner = bracketed ? trimmed.slice(1, -1) : trimmed
  const fp = framePointOf(inner)
  if (!fp) return mention
  const unprefixed = stripRolePrefix(fp.base)
  if (shotNameKey(unprefixed) !== shotKey) return mention
  const clamped = clampSelectorToFrames(fp.selector, maxFrames, fps)
  if (clamped === fp.selector) return mention
  const prefix = rolePrefixOf(fp.base)
  const rebuilt = `${prefix}${framePointToken(unprefixed, clamped)}`
  return bracketed ? `<${rebuilt}>` : rebuilt
}

/**
 * Trim a clip's start or end edge by `deltaFrames`, preserving ALL Rust `Timeline::validate_detailed()` invariants:
 * - V1 Edit Shots stay strictly inside their `EditSourceClip` 1:1; Generate Shots never cross Edit Source boundaries.
 * - Shrinking `shot.frames` prunes out-of-range `keyframes`, repairs/clears downstream `continue_from`, and clamps
 *   downstream cross-shot `<segN:t>` refs across `refs`, `keyframes`, and `prompt`.
 * - Never discards a shot's rendered films (films are owned by Calcifer on `asset.films`).
 * - Recomputes `plan.frames` tightly to actual timeline extent.
 */
export function trimClip(
  plan: VideoPlanV2,
  clipId: string,
  side: "start" | "end",
  deltaFrames: number,
): { readonly plan: VideoPlanV2; readonly edgeFrame: number } {
  const orig = clipById(plan, clipId)
  if (!orig) return { plan, edgeFrame: 0 }
  const shot = shotById(plan, orig.shot_id)
  if (!shot) return { plan, edgeFrame: side === "start" ? orig.at : orig.at + (orig.out - orig.in) }

  const fps = rateOf(plan)
  const track: VideoTrack = orig.track ?? "V1"
  const siblings = clipsForShot(plan, shot.id)
  const isSingleFullClip = siblings.length === 1 && orig.in === 0 && orig.out === shot.frames
  const carried = shot.continue_from?.carried_frames ?? 0
  // One shot alone may be of any length: it's divided as it's rendered. An old long one beside others may only get shorter.
  const alone = plan.shots.length === 1 && plan.clips.length === 1 && !plan.edit_sources?.length && plainShot(shot)
  const maxShotLen = alone ? Infinity : shot.frames > MAX_SHOT_FRAMES ? shot.frames : shot.continue_from ? MAX_SHOT_FRAMES - carried : MAX_DRAWN_SHOT_FRAMES
  const origEnd = orig.at + (orig.out - orig.in)

  const sameTrackOthers = plan.clips
    .filter((c) => c.id !== orig.id && (c.track ?? "V1") === track)
    .sort((a, b) => a.at - b.at)
  const prevClip = [...sameTrackOthers].reverse().find((c) => c.at + (c.out - c.in) <= orig.at)
  const nextClip = sameTrackOthers.find((c) => c.at >= origEnd)
  let minBound = prevClip ? prevClip.at + (prevClip.out - prevClip.in) : 0
  let maxBound = nextClip ? nextClip.at : Number.MAX_SAFE_INTEGER

  // Enforce V1 Edit Source boundaries (never cross an EditSourceClip edge)
  if (track === "V1" && (plan.edit_sources?.length ?? 0) > 0) {
    const overlappingEs = editSourcesUnder(plan, orig)
    if (overlappingEs.length > 0) {
      const es = overlappingEs[0]!
      minBound = Math.max(minBound, es.at)
      maxBound = Math.min(maxBound, es.at + (es.out - es.in))
    } else {
      for (const es of plan.edit_sources ?? []) {
        const esEnd = es.at + (es.out - es.in)
        if (esEnd <= orig.at) minBound = Math.max(minBound, esEnd)
        if (es.at >= origEnd) maxBound = Math.min(maxBound, es.at)
      }
    }
  }

  let nextClipObj = orig
  let nextShotObj = shot
  let edgeFrame = side === "start" ? orig.at : origEnd

  if (side === "end") {
    const maxLen = Math.min(isSingleFullClip ? maxShotLen : shot.frames - orig.in, maxBound - orig.at)
    const newLen = Math.max(1, Math.min(maxLen, orig.out - orig.in + deltaFrames))
    nextClipObj = { ...orig, out: orig.in + newLen }
    if (isSingleFullClip) nextShotObj = { ...shot, frames: newLen }
    edgeFrame = orig.at + newLen
  } else {
    if (isSingleFullClip) {
      const minAt = Math.max(minBound, origEnd - maxShotLen)
      const newAt = Math.max(minAt, Math.min(origEnd - 1, orig.at + deltaFrames))
      const newLen = origEnd - newAt
      nextClipObj = { ...orig, at: newAt, in: 0, out: newLen }
      nextShotObj = { ...shot, frames: newLen }
      edgeFrame = newAt
    } else {
      const minAt = Math.max(minBound, orig.at - orig.in)
      const newAt = Math.max(minAt, Math.min(origEnd - 1, orig.at + deltaFrames))
      const shift = newAt - orig.at
      nextClipObj = { ...orig, at: newAt, in: orig.in + shift }
      edgeFrame = newAt
    }
  }

  const targetKey = shotNameKey(shot.id)
  const newFrames = nextShotObj.frames
  if (isSingleFullClip && newFrames !== shot.frames) {
    // Prune keyframes past new shot duration (`keyframe_out_of_range`)
    if (nextShotObj.keyframes?.length) {
      const keptKfs = nextShotObj.keyframes.filter((kf) => Math.round(kf.at_s * fps) < newFrames)
      nextShotObj = { ...nextShotObj, keyframes: keptKfs.length ? keptKfs : undefined }
    }
  }

  const nextShots = plan.shots.map((s) => {
    if (s.id === nextShotObj.id) return nextShotObj
    if (!isSingleFullClip || newFrames >= shot.frames) return s

    let updated = s
    // Repair downstream `continue_from` (`invalid_continue_out_frame`)
    if (updated.continue_from && shotNameKey(updated.continue_from.shot_id) === targetKey) {
      const cFrames = updated.continue_from.carried_frames ?? 22
      if (newFrames < cFrames) {
        updated = { ...updated, continue_from: null }
      } else if (updated.continue_from.out_frame != null && updated.continue_from.out_frame > newFrames) {
        updated = { ...updated, continue_from: { ...updated.continue_from, out_frame: newFrames } }
      }
    }
    // Clamp downstream `refs` targeting this shot (`shot_frame_out_of_bounds`)
    if (updated.refs?.length) {
      let refsChanged = false
      const nextRefs = updated.refs.map((r) => {
        if (r.kind === "shot_frame" && shotNameKey(r.shot_id) === targetKey) {
          const clamped = clampSelectorToFrames(r.selector, newFrames, fps)
          if (clamped !== r.selector) {
            refsChanged = true
            return { ...r, selector: clamped }
          }
        } else if (r.kind === "mention") {
          const rewritten = clampMentionToShotFrames(r.mention, targetKey, newFrames, fps)
          if (rewritten !== r.mention) {
            refsChanged = true
            return { ...r, mention: rewritten }
          }
        }
        return r
      })
      if (refsChanged) updated = { ...updated, refs: nextRefs }
    }
    // Clamp downstream `keyframes` targeting this shot
    if (updated.keyframes?.length) {
      let kfChanged = false
      const nextKfs = updated.keyframes.map((kf) => {
        const rewritten = clampMentionToShotFrames(kf.image, targetKey, newFrames, fps)
        if (rewritten !== kf.image) {
          kfChanged = true
          return { ...kf, image: rewritten }
        }
        return kf
      })
      if (kfChanged) updated = { ...updated, keyframes: nextKfs }
    }
    // Clamp inline `<segN:t>` mentions inside downstream `prompt`
    const nextPrompt = updated.prompt.replace(/<([^<>\s]+)>/g, (full) =>
      clampMentionToShotFrames(full, targetKey, newFrames, fps),
    )
    if (nextPrompt !== updated.prompt) {
      updated = { ...updated, prompt: nextPrompt }
    }
    return updated
  })

  const nextClips = plan.clips.map((c) => (c.id === nextClipObj.id ? nextClipObj : c))
  const nextFrames = timelineExtentFrames({
    fps: plan.fps,
    clips: nextClips,
    edit_sources: plan.edit_sources,
    audio_tracks: plan.audio_tracks,
  })
  return {
    plan: {
      ...plan,
      frames: nextFrames,
      shots: nextShots,
      clips: nextClips,
    },
    edgeFrame,
  }
}

/**
 * Re-apply a finished trim drag (`clipId`, `side`, `deltaFrames`) against the latest live `latestPlan`
 * so any concurrent script/shot edits saved meanwhile by another tab, Director chat, or CLI survive intact.
 */
export function applyTrimOnLatest(
  latestPlan: VideoPlanV2,
  clipId: string,
  side: "start" | "end",
  deltaFrames: number,
): { readonly changed: boolean; readonly plan: VideoPlanV2; readonly edgeFrame: number } {
  if (deltaFrames === 0 || !clipById(latestPlan, clipId)) {
    return { changed: false, plan: latestPlan, edgeFrame: 0 }
  }
  const { plan: nextPlan, edgeFrame } = trimClip(latestPlan, clipId, side, deltaFrames)
  return {
    changed: canonicalPlanJson(nextPlan) !== canonicalPlanJson(latestPlan),
    plan: nextPlan,
    edgeFrame,
  }
}

/** Place a dropped video asset as a non-overlapping `EditSourceClip` + matching 1:1 V1 Edit Shot. */
export function addEditSourceDrop(
  plan: VideoPlanV2,
  opts: {
    readonly sha256: string
    readonly frames: number
    readonly sourceMention: string
    readonly takeId?: string
    readonly prompt?: string
  },
): { readonly plan: VideoPlanV2; readonly editSourceId: string; readonly shotId: string; readonly clipId: string } {
  const len = Math.max(1, Math.round(opts.frames))
  const editLen = Math.min(MAX_DRAWN_SHOT_FRAMES, len)
  const esEnd = (plan.edit_sources ?? []).reduce((m, e) => Math.max(m, e.at + (e.out - e.in)), 0)
  const v1End = plan.clips
    .filter((c) => (c.track ?? "V1") === "V1")
    .reduce((m, c) => Math.max(m, c.at + (c.out - c.in)), 0)
  const at = Math.max(esEnd, v1End)

  const usedEsIds = new Set((plan.edit_sources ?? []).map((e) => e.id))
  let editSourceId = "edit-src-1"
  for (let n = 1; ; n++) {
    const candidate = `edit-src-${n}`
    if (!usedEsIds.has(candidate)) {
      editSourceId = candidate
      break
    }
  }
  const es: EditSourceClip = {
    id: editSourceId,
    at,
    in: 0,
    out: len,
    ...(opts.takeId ? { take_id: opts.takeId } : {}),
    sha256: opts.sha256,
    source_mention: opts.sourceMention,
    retain_audio: true,
  }
  const withEs: VideoPlanV2 = {
    ...plan,
    edit_sources: [...(plan.edit_sources ?? []), es],
  }
  const added = addShotAndClip(withEs, {
    at,
    frames: editLen,
    prompt: opts.prompt ?? `Edit ${opts.sourceMention}`,
    editMode: "vfx_edit",
  })
  return {
    plan: added.plan,
    editSourceId,
    shotId: added.shotId,
    clipId: added.clipId,
  }
}

/** Place a dropped audio asset on the first non-overlapping audio lane (`0..3`), preventing `overlapping_audio_clips`. */
export function addAudioTrackDrop(
  plan: VideoPlanV2,
  opts: {
    readonly sha256: string
    readonly durationS: number
    readonly sourceMention?: string
    readonly takeId?: string
  },
): { readonly ok: true; readonly plan: VideoPlanV2; readonly audioId: string; readonly lane: number; readonly at: number } | { readonly ok: false; readonly reason: string } {
  const fps = rateOf(plan)
  const durS = Number.isFinite(opts.durationS) && opts.durationS > 0 ? opts.durationS : 15
  const existing = plan.audio_tracks ?? []

  // First try placing at `at = 0` on the lowest unoccupied lane `0..3`
  let chosenLane = -1
  let chosenAt = 0
  for (let lane = 0; lane < MAX_AUDIO_LANES; lane++) {
    const laneClips = existing.filter((a) => (a.lane ?? 0) === lane)
    if (laneClips.length === 0) {
      chosenLane = lane
      chosenAt = 0
      break
    }
  }

  // If all 4 lanes already have audio, append after the earliest-ending lane that starts before `plan.frames`
  if (chosenLane < 0) {
    let bestAt = Number.MAX_SAFE_INTEGER
    let bestLane = -1
    for (let lane = 0; lane < MAX_AUDIO_LANES; lane++) {
      const laneEnd = existing
        .filter((a) => (a.lane ?? 0) === lane)
        .reduce((m, a) => Math.max(m, a.at + Math.max(1, Math.ceil((a.out_s - a.in_s) * fps))), 0)
      if (laneEnd < bestAt) {
        bestAt = laneEnd
        bestLane = lane
      }
    }
    const videoExtent = timelineExtentFrames({ fps: plan.fps, clips: plan.clips, edit_sources: plan.edit_sources, audio_tracks: [] })
    if (bestLane < 0 || (videoExtent > 0 && bestAt >= videoExtent)) {
      return {
        ok: false,
        reason: `All ${MAX_AUDIO_LANES} audio lanes are occupied across the current timeline.`,
      }
    }
    chosenLane = bestLane
    chosenAt = bestAt
  }

  const usedIds = new Set(existing.map((a) => a.id))
  let audioId = "audio-1"
  for (let n = 1; ; n++) {
    const candidate = `audio-${n}`
    if (!usedIds.has(candidate)) {
      audioId = candidate
      break
    }
  }
  const audioClip: AudioTrackClip = {
    id: audioId,
    lane: chosenLane,
    at: chosenAt,
    in_s: 0,
    out_s: durS,
    ...(opts.takeId ? { take_id: opts.takeId } : {}),
    sha256: opts.sha256,
    ...(opts.sourceMention ? { source_mention: opts.sourceMention } : {}),
    feed_to_model: true,
  }
  const nextTracks = [...existing, audioClip]
  const nextFrames = timelineExtentFrames({
    fps: plan.fps,
    clips: plan.clips,
    edit_sources: plan.edit_sources,
    audio_tracks: nextTracks,
  })
  return {
    ok: true,
    audioId,
    lane: chosenLane,
    at: chosenAt,
    plan: {
      ...plan,
      frames: nextFrames,
      audio_tracks: nextTracks,
    },
  }
}

/** Remove a shot and every clip referencing it, cleaning all dangling refs/keyframes/mentions, and tighten `plan.frames`. */
export function removeShot(plan: VideoPlanV2, shotId: string): VideoPlanV2 {
  const goneKey = shotNameKey(shotId)
  const remainingClips = plan.clips.filter((c) => shotNameKey(c.shot_id) !== goneKey)
  const pointsToGone = (raw: string): boolean => {
    const trimmed = raw.trim()
    const inner = trimmed.startsWith("<") && trimmed.endsWith(">") ? trimmed.slice(1, -1) : trimmed
    const fp = framePointOf(inner)
    if (fp && shotNameKey(stripRolePrefix(fp.base)) === goneKey) return true
    return shotNameKey(stripRolePrefix(inner)) === goneKey
  }
  const remainingShots = plan.shots
    .filter((s) => shotNameKey(s.id) !== goneKey)
    .map((s) => {
      let next = s
      if (next.continue_from && shotNameKey(next.continue_from.shot_id) === goneKey) {
        next = { ...next, continue_from: null }
      }
      if (next.refs?.length) {
        const keptRefs = next.refs.filter((r) => {
          if (r.kind === "shot_frame") return shotNameKey(r.shot_id) !== goneKey
          if (r.kind === "mention") return !pointsToGone(r.mention)
          return true
        })
        if (keptRefs.length !== next.refs.length) {
          next = { ...next, refs: keptRefs.length ? keptRefs : undefined }
        }
      }
      if (next.keyframes?.length) {
        const keptKfs = next.keyframes.filter((kf) => !pointsToGone(kf.image))
        if (keptKfs.length !== next.keyframes.length) {
          next = { ...next, keyframes: keptKfs.length ? keptKfs : undefined }
        }
      }
      let removedMention = false
      const stripped = next.prompt.replace(/<([^<>\s]+)>/g, (full, inner: string) => {
        const fp = framePointOf(inner)
        if ((fp && shotNameKey(stripRolePrefix(fp.base)) === goneKey) || shotNameKey(stripRolePrefix(inner)) === goneKey) {
          removedMention = true
          return ""
        }
        return full
      })
      if (removedMention) {
        const cleanedPrompt = stripped.replace(/[ \t]{2,}/g, " ").trim()
        next = { ...next, prompt: cleanedPrompt }
      }
      return next
    })
  const nextFrames = timelineExtentFrames({
    fps: plan.fps,
    clips: remainingClips,
    edit_sources: plan.edit_sources,
    audio_tracks: plan.audio_tracks,
  })
  return {
    ...plan,
    frames: nextFrames,
    shots: remainingShots,
    clips: remainingClips,
  }
}

/** Remove a dropped `AudioTrackClip` by id and tighten `plan.frames`. */
export function removeAudioTrack(plan: VideoPlanV2, audioId: string): VideoPlanV2 {
  const existing = plan.audio_tracks ?? []
  const nextTracks = existing.filter((a) => a.id !== audioId)
  if (nextTracks.length === existing.length) return plan
  const nextFrames = timelineExtentFrames({
    fps: plan.fps,
    clips: plan.clips,
    edit_sources: plan.edit_sources,
    audio_tracks: nextTracks,
  })
  return {
    ...plan,
    frames: nextFrames,
    audio_tracks: nextTracks,
  }
}

/**
 * Remove a dropped `EditSourceClip` by id, clear `edit_mode` on any shot that no longer lies on
 * an Edit Source (preserving Rust `edit_mode_without_edit_source`), and tighten `plan.frames`.
 */
export function removeEditSource(plan: VideoPlanV2, editSourceId: string): VideoPlanV2 {
  const existing = plan.edit_sources ?? []
  const nextSources = existing.filter((e) => e.id !== editSourceId)
  if (nextSources.length === existing.length) return plan
  const partial: VideoPlanV2 = { ...plan, edit_sources: nextSources }
  const nextShots = plan.shots.map((shot) => {
    if (shot.edit_mode == null) return shot
    const slices = clipsForShot(partial, shot.id)
    const stillOnEditSource =
      slices.length === 1 &&
      (slices[0]!.track ?? "V1") === "V1" &&
      editSourcesUnder(partial, slices[0]!).some((es) => {
        const c = slices[0]!
        return c.at >= es.at && c.at + (c.out - c.in) <= es.at + (es.out - es.in)
      })
    if (stillOnEditSource) return shot
    const { edit_mode: _dropped, ...rest } = shot
    return rest
  })
  const nextFrames = timelineExtentFrames({
    fps: plan.fps,
    clips: plan.clips,
    edit_sources: nextSources,
    audio_tracks: plan.audio_tracks,
  })
  return {
    ...plan,
    frames: nextFrames,
    shots: nextShots,
    edit_sources: nextSources,
  }
}

/** Delete a clip (removing its parent shot and cleaning all dangling refs/keyframes/mentions if last clip) and tighten `plan.frames`. */
export function removeClip(plan: VideoPlanV2, clipId: string): VideoPlanV2 {
  const target = clipById(plan, clipId)
  if (!target) return plan
  const remainingClips = plan.clips.filter((c) => c.id !== clipId)
  const stillUsed = remainingClips.some((c) => shotNameKey(c.shot_id) === shotNameKey(target.shot_id))
  if (stillUsed) {
    return {
      ...plan,
      frames: timelineExtentFrames({
        fps: plan.fps,
        clips: remainingClips,
        edit_sources: plan.edit_sources,
        audio_tracks: plan.audio_tracks,
      }),
      clips: remainingClips,
    }
  }
  return removeShot(plan, target.shot_id)
}
