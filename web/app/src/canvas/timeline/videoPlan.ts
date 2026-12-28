import type { MainFile } from "../../api/calcifer"
import { FPS, framePointOf, framePointToken, framesIn } from "../ranges"
import { hexOf } from "../shown"

/** Canonical frame rate `{ num, den }`. */
export interface TimelineRate {
  num: number
  den: number
}

/** Legacy v1 half-open generation span (`version: 1`). */
export interface GenerationSpan {
  id: string
  start: number
  end: number
  cut: boolean
  prompt: string
}

/** Legacy v1 timeline (`version: 1`). */
export interface VideoPlanV1 {
  version: 1
  fps: TimelineRate
  frames: number
  source?: { at: number; in: number; out: number; take_id?: string; sha256: string }
  generate: GenerationSpan[]
}

export type VideoTrack = "V1" | "V2"
export type CarriedFrames = 22 | 39 | 56
export type ClipAudioMode = "use_shot" | "mute" | "replace" | "mix"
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
  | { kind: "shot_frame"; shot_id: string; selector: FrameSelector; label?: string | null; subject?: string | null }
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

export interface ShotTake {
  take_id: string
  run_id?: string | null
  video_sha256: string
  latents_sha256?: string | null
  model_frames: number
  content_offset_frames?: number
  latents_carry_frames?: 0 | 22 | 39 | 56
  input_digest: string
  seed?: number | null
}

/** One concrete <= 15 s MiniMax-H3 invocation (`cl-1845`). */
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
  take?: ShotTake | null
  take_history?: ShotTake[]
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
  beats_s?: number[]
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

/** Read-compatible union accepted by `validPlan`. */
export type AnyVideoPlan = VideoPlanV1 | VideoPlanV2

/** Back-compat alias kept for legacy consumers/tests. */
export type VideoPlan = VideoPlanV1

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
const nameKey = shotNameKey
const isValidShotIdString = (id: string): boolean =>
  SHOT_ID_RE.test(id) && !/^[0-9]+$/.test(id) && id.toLowerCase() !== "self"
const validShotId = (id: unknown): id is string => typeof id === "string" && isValidShotIdString(id)

export function validPlanV1(input: unknown): input is VideoPlanV1 {
  if (!input || typeof input !== "object") return false
  const p = input as VideoPlanV1
  if (
    p.version !== 1 ||
    !frame(p.frames) ||
    !p.frames ||
    !frame(p.fps?.num) ||
    !p.fps.num ||
    !frame(p.fps.den) ||
    !p.fps.den ||
    !Array.isArray(p.generate)
  ) {
    return false
  }
  const s = p.source
  if (
    s != null &&
    (!frame(s.in) ||
      !frame(s.out) ||
      !frame(s.at) ||
      s.out <= s.in ||
      s.at + s.out - s.in > p.frames ||
      !SHA256_RE.test(s.sha256))
  ) {
    return false
  }
  const ids = new Set<string>()
  let end = 0
  for (const span of [...p.generate].sort((a, b) => a?.start - b?.start)) {
    if (
      !span ||
      !frame(span.start) ||
      span.start < end ||
      !frame(span.end) ||
      span.end <= span.start ||
      span.end > p.frames ||
      typeof span.id !== "string" ||
      !span.id.trim() ||
      ids.has(span.id) ||
      typeof span.prompt !== "string" ||
      typeof span.cut !== "boolean"
    ) {
      return false
    }
    ids.add(span.id)
    end = span.end
  }
  return true
}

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
      shot.frames > MAX_SHOT_FRAMES ||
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

/** Preserve unsupported data instead of silently replacing it with an empty draft. Accepts v1 and v2. */
export function validPlan(input: unknown): input is AnyVideoPlan {
  return validPlanV2(input) || validPlanV1(input)
}

export type SavedPlanMode =
  | { kind: "empty" }
  | { kind: "invalid" }
  | { kind: "readonly_v2"; plan: VideoPlanV2 }
  | { kind: "editable_v1"; plan: VideoPlanV1 }

/**
 * Classify a saved `video_timeline` draft for the legacy v1 strip editor.
 * Canonical v2 timelines MUST stay read-only until `cl-1847` ships the multi-track v2 editor
 * so edits in the v1 strip can never overwrite v2 tracks, refs, keyframes, or shot takes.
 */
export function classifySavedPlan(saved: unknown): SavedPlanMode {
  if (saved == null) return { kind: "empty" }
  if (validPlanV2(saved)) return { kind: "readonly_v2", plan: saved }
  if (validPlanV1(saved)) return { kind: "editable_v1", plan: saved }
  return { kind: "invalid" }
}

/** Match Rust `H3_DEFAULT_GOES.ends(frames, continues)` (24 fps, `17n + 5`, max 362, carries 22). */
function h3Ends(frames: number, continues: boolean): number[] {
  const step = 17
  const offset = 5
  const maxFrames = 362
  const carries = 22
  const added = Math.floor((maxFrames - carries) / step) * step // 340
  const firstOffset = continues ? 0 : offset
  const firstMost = continues ? added : maxFrames
  const count = 1 + Math.ceil(Math.max(0, frames - firstMost) / added)
  const ends: number[] = []
  let end = 0
  for (let left = count; left >= 2; left -= 1) {
    const segOffset = end === 0 ? firstOffset : 0
    const segMost = end === 0 ? firstMost : added
    const rest = frames - end
    const least = Math.ceil(Math.max(0, rest - (left - 1) * added - segOffset) / step)
    const even = Math.floor((Math.max(0, Math.floor(rest / left) - segOffset) + Math.floor(step / 2)) / step)
    const maxSteps = Math.floor((segMost - segOffset) / step)
    end += Math.min(Math.max(even, least), maxSteps) * step + segOffset
    ends.push(end)
  }
  ends.push(frames)
  return ends
}

/** Upgrade a v1 plan to canonical v2 in memory (v2 plans pass through unchanged). */
export function upgradePlan(plan: AnyVideoPlan): VideoPlanV2 {
  if (plan.version === 2) return plan
  const edit_sources: EditSourceClip[] = plan.source
    ? [
        {
          id: "source-0",
          at: plan.source.at,
          in: plan.source.in,
          out: plan.source.out,
          take_id: plan.source.take_id,
          sha256: plan.source.sha256,
          retain_audio: true,
        },
      ]
    : []
  const srcStart = plan.source?.at ?? -1
  const srcEnd = plan.source ? plan.source.at + (plan.source.out - plan.source.in) : -1
  const sorted = [...plan.generate].sort((a, b) => a.start - b.start)

  const usedShotKeys = new Set<string>()
  const allocShotId = (raw: string): string => {
    const base = isValidShotIdString(raw) ? raw : `shot_${raw.replace(/[^A-Za-z0-9_-]/g, "_")}`
    let candidate = base
    let n = 2
    while (usedShotKeys.has(nameKey(candidate))) {
      candidate = `${base}_${n}`
      n += 1
    }
    usedShotKeys.add(nameKey(candidate))
    return candidate
  }

  const shots: Shot[] = []
  const clips: TimelineClip[] = []
  let prevGen: { id: string; end: number; frames: number } | undefined
  sorted.forEach((span) => {
    const len = span.end - span.start
    const insideSource = plan.source != null && span.start >= srcStart && span.end <= srcEnd
    const overlapsSource = plan.source != null && span.start < srcEnd && span.end > srcStart
    if (len <= 362) {
      const id = allocShotId(span.id)
      const continue_from: ContinueFrom | undefined =
        !span.cut && !overlapsSource && prevGen && prevGen.end === span.start && prevGen.frames >= 22 && len <= 340
          ? { shot_id: prevGen.id, carried_frames: 22 }
          : undefined
      shots.push({
        id,
        color: shots.length % SHOT_PALETTE_SIZE,
        frames: len,
        prompt: span.prompt,
        ...(continue_from ? { continue_from } : {}),
        ...(insideSource ? { edit_mode: "vfx_edit" as const } : {}),
      })
      clips.push({
        id: `clip-${id}`,
        shot_id: id,
        track: "V1",
        at: span.start,
        in: 0,
        out: len,
      })
      prevGen = overlapsSource ? undefined : { id, end: span.end, frames: len }
    } else if (overlapsSource) {
      let offset = 0
      let part = 1
      while (offset < len) {
        const chunkLen = Math.min(len - offset, 362)
        const chunkStart = span.start + offset
        const chunkEnd = chunkStart + chunkLen
        const chunkInside = plan.source != null && chunkStart >= srcStart && chunkEnd <= srcEnd
        const id = allocShotId(`${span.id}__p${part}`)
        shots.push({
          id,
          color: shots.length % SHOT_PALETTE_SIZE,
          frames: chunkLen,
          prompt: span.prompt,
          ...(chunkInside ? { edit_mode: "vfx_edit" as const } : {}),
        })
        clips.push({
          id: `clip-${id}`,
          shot_id: id,
          track: "V1",
          at: chunkStart,
          in: 0,
          out: chunkLen,
        })
        offset += chunkLen
        part += 1
      }
      prevGen = undefined
    } else {
      const continuesFirst = Boolean(!span.cut && prevGen && prevGen.end === span.start && prevGen.frames >= 22)
      const ends = h3Ends(len, continuesFirst)
      let from = 0
      let chainPrev = continuesFirst ? prevGen?.id : undefined
      for (let idx = 0; idx < ends.length; idx += 1) {
        const to = ends[idx]
        const chunkLen = to - from
        const id = allocShotId(`${span.id}__p${idx + 1}`)
        const continue_from: ContinueFrom | undefined = chainPrev ? { shot_id: chainPrev, carried_frames: 22 } : undefined
        shots.push({
          id,
          color: shots.length % SHOT_PALETTE_SIZE,
          frames: chunkLen,
          prompt: span.prompt,
          ...(continue_from ? { continue_from } : {}),
        })
        clips.push({
          id: `clip-${id}`,
          shot_id: id,
          track: "V1",
          at: span.start + from,
          in: 0,
          out: chunkLen,
        })
        chainPrev = id
        prevGen = { id, end: span.start + to, frames: chunkLen }
        from = to
      }
    }
  })
  return {
    version: 2,
    fps: { ...plan.fps },
    frames: plan.frames,
    shots,
    clips,
    ...(edit_sources.length ? { edit_sources } : {}),
  }
}

/** Project a v2 plan onto the legacy v1 view shape (read-only projection; kept for back-compat tests). */
export function planAsV1View(plan: AnyVideoPlan): VideoPlanV1 {
  if (plan.version === 1) {
    return { ...plan, generate: [...plan.generate].sort((a, b) => a.start - b.start) }
  }
  const shotMap = new Map(plan.shots.map((s) => [shotNameKey(s.id), s]))
  const firstSrc = plan.edit_sources?.[0]
  const source = firstSrc
    ? {
        at: firstSrc.at,
        in: firstSrc.in,
        out: firstSrc.out,
        ...(firstSrc.take_id ? { take_id: firstSrc.take_id } : {}),
        sha256: firstSrc.sha256,
      }
    : undefined
  const seenIds = new Set<string>()
  const generate: GenerationSpan[] = plan.clips
    .filter((c) => (c.track ?? "V1") === "V1")
    .sort((a, b) => a.at - b.at)
    .map((c) => {
      const shot = shotMap.get(shotNameKey(c.shot_id))
      const baseId = shot?.id ?? c.shot_id
      const id = seenIds.has(baseId) ? c.id : baseId
      seenIds.add(id)
      return {
        id,
        start: c.at,
        end: c.at + (c.out - c.in),
        cut: !shot?.continue_from,
        prompt: shot?.prompt ?? "",
      }
    })
  return { version: 1, fps: plan.fps, frames: plan.frames, source, generate }
}

function frameRate(measured?: number | null): TimelineRate {
  const fps = measured && Number.isFinite(measured) && measured > 0 ? measured : FPS
  for (const num of [24000, 30000, 60000, 120000]) {
    if (Math.abs(num / 1001 - fps) <= 0.001) return { num, den: 1001 }
  }
  return Number.isInteger(fps) ? { num: fps, den: 1 } : { num: Math.round(fps * 1000), den: 1000 }
}

export const digestOf = (file: MainFile) => "sha256:" + hexOf(file.sha256)
export const rateOf = (plan: Pick<AnyVideoPlan, "fps">) => plan.fps.num / plan.fps.den

/** Resolve a video source's frame count via shared `framesIn`, preferring container frames when available. */
export function sourceFrames(take: SourceTake | undefined, seconds = 0): number {
  const file = take?.file
  const fps = frameRate(file?.fps)
  const rate = fps.num / fps.den
  if (!file) return framesIn(seconds * 1000, rate)
  return framesIn({ frames: file.frames, fps: file.fps, duration_ms: file.duration_ms ?? seconds * 1000 }, rate)
}

/** Legacy v1 draft initializer (kept for v1 back-compat tests). */
export function initialPlan(take: SourceTake | undefined, seconds: number): VideoPlanV1 {
  const file = take?.file
  const fps = frameRate(file?.fps)
  const frames = sourceFrames(take, seconds)
  const source = file ? { at: 0, in: 0, out: frames, sha256: digestOf(file), take_id: take?.takeId } : undefined
  return { version: 1, fps, frames, source, generate: [] }
}

/** Canonical empty v2 draft for immediate Timeline entry (never written until the user edits). */
export function initialPlanV2(take?: SourceTake, seconds = 15): VideoPlanV2 {
  const file = take?.file
  const fps = frameRate(file?.fps)
  const measured = sourceFrames(take, seconds)
  const frames = Math.max(measured, Math.round(rateOf({ fps }) * Math.max(15, seconds)))
  return {
    version: 2,
    fps,
    frames,
    shots: [],
    clips: [],
  }
}

/** Validate and normalize any stored `video_timeline` payload to canonical v2 without mutating unsupported future versions. */
export function ensurePlanV2(
  saved: unknown,
  take?: SourceTake,
  seconds = 15,
): { readonly invalid: true } | { readonly invalid: false; readonly plan: VideoPlanV2; readonly migratedFromV1: boolean } {
  if (saved == null) {
    return { invalid: false, plan: initialPlanV2(take, seconds), migratedFromV1: false }
  }
  if (!validPlan(saved)) return { invalid: true }
  const migratedFromV1 = saved.version === 1
  const plan = upgradePlan(saved)
  return { invalid: false, plan, migratedFromV1 }
}

export function spanAt(plan: VideoPlanV1, frameNum: number): GenerationSpan | undefined {
  return plan.generate.find((s) => s.start <= frameNum && frameNum < s.end)
}

/** Legacy v1 split helper (kept for back-compat tests). */
export function splitAt(plan: VideoPlanV1, cursor: number, cut: boolean): { plan: VideoPlanV1; selected: string } {
  const old = spanAt(plan, cursor)
  if (old?.start === cursor) {
    const generate = plan.generate.map((span) => (span === old ? { ...span, cut } : span))
    return { plan: { ...plan, generate }, selected: old.id }
  }
  const next = plan.generate.find((span) => span.start > cursor)
  const id = crypto.randomUUID()
  const added = { id, start: cursor, end: old?.end ?? next?.start ?? plan.frames, cut, prompt: "" }
  const generate = plan.generate.map((span) => (span === old ? { ...span, end: cursor } : span))
  generate.splice(next ? plan.generate.indexOf(next) : generate.length, 0, added)
  return { plan: { ...plan, generate }, selected: id }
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

export function shotDisplayLabel(shot: Shot, index = 0): string {
  const trimmed = shot.label?.trim()
  if (trimmed) return trimmed
  const segMatch = /^seg(\d+)$/i.exec(shot.id)
  if (segMatch) return `Shot ${segMatch[1]}`
  return shot.id || `Shot ${index + 1}`
}

export function nextShotId(plan: VideoPlanV2): string {
  const used = new Set(plan.shots.map((s) => shotNameKey(s.id)))
  for (let n = 1; ; n++) {
    const candidate = `seg${n}`
    if (!used.has(shotNameKey(candidate))) return candidate
  }
}

export function nextClipId(plan: VideoPlanV2): string {
  const used = new Set(plan.clips.map((c) => c.id))
  for (let n = 1; ; n++) {
    const candidate = `clip-${n}`
    if (!used.has(candidate)) return candidate
  }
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

/** Parse `<shot_id:selector>` (with or without outer angle brackets) against `plan.shots`. */
export function parseShotFrameRef(
  plan: VideoPlanV2,
  raw: string,
): { readonly shot: Shot; readonly selector: FrameSelector } | null {
  const trimmed = raw.trim()
  const inner = trimmed.startsWith("<") && trimmed.endsWith(">") ? trimmed.slice(1, -1) : trimmed
  const fp = framePointOf(inner)
  if (!fp) return null
  const shot = shotById(plan, fp.base)
  if (!shot) return null
  return { shot, selector: fp.selector }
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
    { id: "V2", label: "V2", sublabel: "Cutaway", height: showV2 ? V2_LANE_HEIGHT : 0, visible: showV2 },
    { id: "V1", label: "V1", sublabel: "Generate", height: V1_LANE_HEIGHT, visible: true },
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
): number {
  const sorted = plan.clips
    .filter((c) => (c.track ?? "V1") === track && c.id !== ignoreClipId)
    .sort((a, b) => a.at - b.at)
  let candidate = Math.max(0, Math.round(preferredAt))
  for (const c of sorted) {
    const cEnd = c.at + (c.out - c.in)
    if (candidate + len <= c.at) break
    if (candidate < cEnd) candidate = cEnd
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
  const clipId = nextClipId(plan)
  const color = nextShotColor(plan)
  const defaultAt = plan.clips
    .filter((c) => (c.track ?? "V1") === track)
    .reduce((end, c) => Math.max(end, c.at + (c.out - c.in)), 0)
  const at = findFreeSlotOnTrack(plan, track, opts.at ?? defaultAt, frames)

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
  const neededFrames = Math.max(plan.frames, at + frames)
  return {
    plan: {
      ...plan,
      frames: neededFrames,
      shots: [...plan.shots, shot],
      clips: [...plan.clips, clip],
    },
    shotId,
    clipId,
  }
}

/**
 * Razor-split a placed `clip` at timeline frame `splitFrame` into two linked slices pointing to the
 * exact same `shot_id` (zero re-render, shared color, label, prompt, refs, keyframes, and takes).
 */
export function razorSplitClip(
  plan: VideoPlanV2,
  clipId: string,
  splitFrame: number,
): { readonly plan: VideoPlanV2; readonly leftClipId: string; readonly rightClipId: string } | null {
  const target = clipById(plan, clipId)
  if (!target) return null
  const len = target.out - target.in
  const offset = Math.round(splitFrame) - target.at
  if (offset <= 0 || offset >= len) return null
  const rightClipId = nextClipId(plan)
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

/**
 * Detach one split slice (`clipId`) from a shared `Shot` into a brand-new independent `Shot`:
 * clones prompt/refs/settings with fresh `shot_id` + distinct color, sets `frames = clip.out - clip.in`,
 * keeps only keyframes inside `[clip.in, clip.out]` shifted by `-clip.in / fps`, and rebinds only `clipId`.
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
  const sliceDurationS = sliceFrames / fps
  const newShotId = nextShotId(plan)
  const parentColor = shotColorIndex(plan, parent.id)
  let newColor = nextShotColor(plan)
  if (newColor === parentColor) newColor = (parentColor + 1) % SHOT_PALETTE_SIZE

  const remappedKeyframes: ShotKeyframe[] = (parent.keyframes ?? [])
    .filter((kf) => kf.at_s >= sliceInS - 1e-6 && kf.at_s <= sliceOutS + 1e-6)
    .map((kf) => {
      const shifted = Math.max(0, Math.min(sliceDurationS, Math.round((kf.at_s - sliceInS) * 1000) / 1000))
      return { image: kf.image, at_s: shifted }
    })

  // Ensure shifted keyframes stay within [0, sliceFrames - 1] without colliding on the same frame
  const dedupedKeyframes: ShotKeyframe[] = []
  const usedFrames = new Set<number>()
  for (const kf of remappedKeyframes.sort((a, b) => a.at_s - b.at_s)) {
    const qf = Math.min(sliceFrames - 1, Math.round(kf.at_s * fps))
    if (usedFrames.has(qf)) continue
    usedFrames.add(qf)
    dedupedKeyframes.push(kf)
  }

  const baseLabel = shotDisplayLabel(parent)
  const newShot: Shot = {
    ...parent,
    id: newShotId,
    label: `${baseLabel} (copy)`,
    color: newColor,
    frames: sliceFrames,
    // A mid-shot slice no longer starts at the continuation boundary
    continue_from: target.in === 0 ? parent.continue_from ?? null : null,
    refs: parent.refs ? parent.refs.map((r) => ({ ...r })) : undefined,
    keyframes: dedupedKeyframes.length ? dedupedKeyframes : undefined,
    take: null,
    take_history: undefined,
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

/** Insert a pinned keyframe (`cr-757`) on `shotId` enforcing cap <= 16, bounds, continuation frame-0 rule, and distinct quantized frames. */
export function pinKeyframe(
  plan: VideoPlanV2,
  shotId: string,
  keyframe: ShotKeyframe,
): { readonly ok: true; readonly plan: VideoPlanV2 } | { readonly ok: false; readonly reason: string } {
  const shot = shotById(plan, shotId)
  if (!shot) return { ok: false, reason: `Shot ${shotId} not found.` }
  const existing = shot.keyframes ?? []
  if (existing.length >= MAX_KEYFRAMES_PER_SHOT) {
    return { ok: false, reason: `A shot can have at most ${MAX_KEYFRAMES_PER_SHOT} pinned keyframes.` }
  }
  const fps = rateOf(plan)
  const maxAtS = (shot.frames - 1) / fps
  if (!Number.isFinite(keyframe.at_s) || keyframe.at_s < 0 || keyframe.at_s > shot.frames / fps + 1e-6) {
    return { ok: false, reason: `Keyframe timestamp ${keyframe.at_s}s is outside this shot (0–${(shot.frames / fps).toFixed(2)}s).` }
  }
  const clampedAtS = Math.round(Math.min(maxAtS, Math.max(0, keyframe.at_s)) * 1000) / 1000
  const quantized = Math.min(shot.frames - 1, Math.round(clampedAtS * fps))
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

/** Delete a clip (and optionally remove its parent shot if no other clips reference it). */
export function removeClip(plan: VideoPlanV2, clipId: string): VideoPlanV2 {
  const target = clipById(plan, clipId)
  if (!target) return plan
  const remainingClips = plan.clips.filter((c) => c.id !== clipId)
  const stillUsed = remainingClips.some((c) => shotNameKey(c.shot_id) === shotNameKey(target.shot_id))
  if (stillUsed) {
    return { ...plan, clips: remainingClips }
  }
  const goneKey = shotNameKey(target.shot_id)
  const remainingShots = plan.shots
    .filter((s) => shotNameKey(s.id) !== goneKey)
    .map((s) =>
      s.continue_from && shotNameKey(s.continue_from.shot_id) === goneKey
        ? { ...s, continue_from: null }
        : s,
    )
  return { ...plan, shots: remainingShots, clips: remainingClips }
}
