import type { MainFile } from "../../api/calcifer"
import { FPS, framesIn } from "../ranges"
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
export type ClipAudioMode = "use_shot" | "mute" | "replace" | "mix"
export type ShotEditMode = "character_swap" | "head_swap" | "motion_transfer" | "style_transfer" | "vfx_edit"
export type ShotRefRole = "reference" | "voice" | "style" | "motion"
export type RefMediaKind = "image" | "video" | "audio"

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
  carried_frames?: 22 | 39 | 56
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

/** Back-compat alias used by the existing v1 Timeline editor until `cl-1847` lands the multi-track UI. */
export type VideoPlan = VideoPlanV1

export interface SourceTake {
  name: string
  takeId?: string
  number?: number
  file: MainFile
}

const SHA256_RE = /^sha256:[a-f0-9]{64}$/
const SHOT_ID_RE = /^[A-Za-z0-9_-]+$/
const VALID_CARRIED = new Set([22, 39, 56])
const frame = (n: number) => Number.isInteger(n) && n >= 0 && n <= 2_147_483_647
const nameKey = (s: string) => s.replace(/[_-]/g, " ").trim().split(/\s+/).join(" ").toLowerCase()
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
    !frame(p.fps.den) ||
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
    const key = nameKey(shot.id)
    if (shotsByKey.has(key)) return false
    if (shot.keyframes != null) {
      if (!Array.isArray(shot.keyframes) || shot.keyframes.length > 16) return false
      for (const kf of shot.keyframes) {
        if (!kf || typeof kf.image !== "string" || !kf.image.trim() || typeof kf.at_s !== "number" || !Number.isFinite(kf.at_s) || kf.at_s < 0) {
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
      const prev = typeof cf.shot_id === "string" ? shotsByKey.get(nameKey(cf.shot_id)) : undefined
      if (!prev || !VALID_CARRIED.has(carried) || shot.frames > 362 - carried) return false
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
    const shot = shotsByKey.get(nameKey(c.shot_id))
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
  for (const shot of p.shots) {
    if (shot.frames <= 362) continue
    const key = nameKey(shot.id)
    const v1Clips = v1.filter((c) => nameKey(c.shot_id) === key)
    const hasV2 = v2.some((c) => nameKey(c.shot_id) === key)
    const overlapsSource =
      p.edit_sources != null &&
      v1Clips.some((c) =>
        p.edit_sources!.some((es) => {
          const esEnd = es.at + (es.out - es.in)
          const cEnd = c.at + (c.out - c.in)
          return c.at < esEnd && cEnd > es.at
        }),
      )
    const isPlainUndivided =
      !overlapsSource &&
      !hasV2 &&
      shot.frames <= p.frames &&
      shot.continue_from == null &&
      !shot.refs?.length &&
      !shot.keyframes?.length &&
      shot.edit_mode == null &&
      shot.hear_source_audio == null &&
      shot.generate_audio == null &&
      shot.seed == null &&
      shot.quality == null &&
      shot.turbo == null &&
      v1Clips.length === 1 &&
      v1Clips[0].in === 0 &&
      v1Clips[0].out === shot.frames &&
      v1Clips[0].audio_mode == null &&
      v1Clips[0].audio_gain_db == null
    if (!isPlainUndivided) return false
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

/** Project a v2 plan onto the legacy v1 view shape (read-only projection; never write back to v2). */
export function planAsV1View(plan: AnyVideoPlan): VideoPlanV1 {
  if (plan.version === 1) {
    return { ...plan, generate: [...plan.generate].sort((a, b) => a.start - b.start) }
  }
  const shotMap = new Map(plan.shots.map((s) => [nameKey(s.id), s]))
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
      const shot = shotMap.get(nameKey(c.shot_id))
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

/** The implied draft is never written merely because the user opened Timeline. */
export function initialPlan(take: SourceTake | undefined, seconds: number): VideoPlanV1 {
  const file = take?.file
  const fps = frameRate(file?.fps)
  const frames = sourceFrames(take, seconds)
  const source = file ? { at: 0, in: 0, out: frames, sha256: digestOf(file), take_id: take?.takeId } : undefined
  return { version: 1, fps, frames, source, generate: [] }
}

export function spanAt(plan: VideoPlanV1, frameNum: number): GenerationSpan | undefined {
  return plan.generate.find((s) => s.start <= frameNum && frameNum < s.end)
}

/** A cut or beat splits only Generate. In a gap the new span stops at the next edit. */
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
