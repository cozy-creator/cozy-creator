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
export type AuthorKind = "user" | "ai"
export type EntityKind = "character" | "animal" | "prop"
export type ScreenSide = "left" | "center" | "right" | "offscreen"
export type EntrySource = "vlm_observed" | "user_edited"
export type AnchorRole = "world_state" | "returns_subject" | "returns_setting" | "reference"
export type AnchorAuthor = "user" | "qwen4"

export type EntityOrigin =
  | { kind: "user_referenced"; mention: string }
  | { kind: "invented_in_shot"; shot_id: string; take_id: string }
  | { kind: "planned" }

export type AnchorTime =
  | { kind: "seconds"; at_s: number }
  | { kind: "frame"; frame: number }
  | { kind: "last" }
  | { kind: "auto"; from_s?: number | null; until_s?: number | null }

export type AnchorMode =
  | { mode: "frame" }
  | { mode: "subject_cutout"; subject: string }
  | { mode: "clean_background"; description: string }

export interface ShotAnchor {
  key: string
  from_shot: string
  take_id?: string | null
  at: AnchorTime
  mode: AnchorMode
  role: AnchorRole
  description?: string
  resolved_sha256?: string | null
  resolved_from_video_sha256?: string | null
  added_by: AnchorAuthor
}

export interface BlockingState {
  position?: string
  screen_side?: ScreenSide | null
  facing?: string
}

export interface PropState {
  id: string
  name: string
  position: string
  state: string
  last_updated_shot_id?: string | null
}

export interface SettingState {
  location?: string
  room_geometry?: string
  lighting?: string
  palette?: string
  audio_ambience?: string
  props?: PropState[]
  user_locked?: string[]
}

export interface EntityState {
  id: string
  name: string
  kind: EntityKind
  origin: EntityOrigin
  appearance?: string
  blocking?: BlockingState
  last_seen_shot_id?: string | null
  best_anchor_key?: string | null
  user_locked?: boolean
}

export interface StateLogEntry {
  shot_id: string
  take_id: string
  observed_at_ms: number
  summary: string
  deltas?: string[]
  visible_entities?: string[]
  ending_entities?: string[]
  setting_changed?: boolean
  source: EntrySource
}

export interface ContinuityLedger {
  version: number
  setting?: SettingState
  entities?: EntityState[]
  state_log?: StateLogEntry[]
  manual_notes?: string
  revision?: number
}

export type FrameSelector =
  | { by: "frame"; frame: number }
  | { by: "seconds"; at_s: number }
  | { by: "last" }

export type ShotRef =
  | { kind: "mention"; mention: string; label?: string | null; role?: ShotRefRole | null; voice_owner?: string | null }
  | { kind: "shot_frame"; shot_id: string; selector: FrameSelector; label?: string | null; subject?: string | null }
  | ({ kind: "shot_anchor" } & ShotAnchor)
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
  attempt?: number | null
  critique_summary?: string | null
  prompt_snapshot?: string | null
  created_at_ms?: number | null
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
  prompt_edited_by?: AuthorKind | null
  synced_ledger_rev?: number | null
  approved_take_id?: string | null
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

/** Canonical `video_timeline` v2 document (`cl-1845`, `cl-1848`). */
export interface VideoPlanV2 {
  version: 2
  fps: TimelineRate
  frames: number
  shots: Shot[]
  clips: TimelineClip[]
  edit_sources?: EditSourceClip[]
  audio_tracks?: AudioTrackClip[]
  continuity?: ContinuityLedger | null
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
const CONTINUITY_SLUG_RE = /^[a-z0-9_-]{1,48}$/
const VALID_CARRIED = new Set([22, 39, 56])
const VALID_ANCHOR_ROLES = new Set<AnchorRole>(["world_state", "returns_subject", "returns_setting", "reference"])
const VALID_ANCHOR_AUTHORS = new Set<AnchorAuthor>(["user", "qwen4"])
const VALID_ENTITY_KINDS = new Set(["character", "animal", "prop"])
const VALID_ENTRY_SOURCES = new Set(["vlm_observed", "user_edited"])
const frame = (n: number) => Number.isInteger(n) && n >= 0 && n <= 2_147_483_647
const nameKey = (s: string) => s.replace(/[_-]/g, " ").trim().split(/\s+/).join(" ").toLowerCase()
const isValidShotIdString = (id: string): boolean =>
  SHOT_ID_RE.test(id) && !/^[0-9]+$/.test(id) && id.toLowerCase() !== "self"
const validShotId = (id: unknown): id is string => typeof id === "string" && isValidShotIdString(id)

function validShotAnchor(a: unknown, shotsByKey: Map<string, Shot>): a is ShotAnchor {
  if (!a || typeof a !== "object") return false
  const anchor = a as ShotAnchor
  if (typeof anchor.key !== "string") return false
  const keyTrimmed = anchor.key.trim()
  if (!keyTrimmed || keyTrimmed.length > 64 || /[<>\n]/.test(keyTrimmed)) return false
  if (typeof anchor.from_shot !== "string" || !shotsByKey.has(nameKey(anchor.from_shot))) return false
  if (!VALID_ANCHOR_ROLES.has(anchor.role) || !VALID_ANCHOR_AUTHORS.has(anchor.added_by)) return false
  if (!anchor.mode || typeof anchor.mode !== "object") return false
  if (anchor.mode.mode === "subject_cutout") {
    if (typeof anchor.mode.subject !== "string" || !anchor.mode.subject.trim()) return false
  } else if (anchor.mode.mode === "clean_background") {
    if (typeof anchor.mode.description !== "string" || !anchor.mode.description.trim()) return false
  } else if (anchor.mode.mode !== "frame") {
    return false
  }
  if (!anchor.at || typeof anchor.at !== "object") return false
  if (anchor.at.kind === "frame") {
    if (!frame(anchor.at.frame)) return false
  } else if (anchor.at.kind === "seconds") {
    if (typeof anchor.at.at_s !== "number" || !Number.isFinite(anchor.at.at_s) || anchor.at.at_s < 0) return false
  } else if (anchor.at.kind === "auto") {
    if (anchor.mode.mode === "frame") return false
    const { from_s, until_s } = anchor.at
    if (from_s != null && (typeof from_s !== "number" || !Number.isFinite(from_s) || from_s < 0)) return false
    if (until_s != null && (typeof until_s !== "number" || !Number.isFinite(until_s) || until_s <= 0)) return false
    if (from_s != null && until_s != null && from_s >= until_s) return false
  } else if (anchor.at.kind !== "last") {
    return false
  }
  if (anchor.resolved_sha256 != null && !SHA256_RE.test(anchor.resolved_sha256)) return false
  if (anchor.resolved_from_video_sha256 != null && !SHA256_RE.test(anchor.resolved_from_video_sha256)) return false
  return true
}

function validEntityOrigin(origin: unknown): boolean {
  if (!origin || typeof origin !== "object") return false
  const o = origin as Record<string, unknown>
  if (o.kind === "planned") return true
  if (o.kind === "user_referenced") return typeof o.mention === "string"
  if (o.kind === "invented_in_shot") return typeof o.shot_id === "string" && typeof o.take_id === "string"
  return false
}

function validContinuityLedger(ledger: unknown, shotsByKey: Map<string, Shot>): ledger is ContinuityLedger {
  if (!ledger || typeof ledger !== "object") return false
  const c = ledger as ContinuityLedger
  if (c.version !== 1) return false
  if (c.entities != null) {
    if (!Array.isArray(c.entities) || c.entities.length > 32) return false
    const entityIds = new Set<string>()
    for (const e of c.entities) {
      if (!e || typeof e.id !== "string" || !CONTINUITY_SLUG_RE.test(e.id) || entityIds.has(e.id)) return false
      if (typeof e.name !== "string") return false
      if (!VALID_ENTITY_KINDS.has(e.kind)) return false
      if (!validEntityOrigin(e.origin)) return false
      entityIds.add(e.id)
    }
  }
  if (c.setting?.props != null) {
    if (!Array.isArray(c.setting.props) || c.setting.props.length > 32) return false
    const propIds = new Set<string>()
    for (const p of c.setting.props) {
      if (!p || typeof p.id !== "string" || !CONTINUITY_SLUG_RE.test(p.id) || propIds.has(p.id)) return false
      if (typeof p.name !== "string") return false
      if (typeof p.position !== "string" || typeof p.state !== "string") return false
      propIds.add(p.id)
    }
  }
  if (c.state_log != null) {
    if (!Array.isArray(c.state_log) || c.state_log.length > 128) return false
    for (const entry of c.state_log) {
      if (
        !entry ||
        typeof entry.shot_id !== "string" ||
        !shotsByKey.has(nameKey(entry.shot_id)) ||
        typeof entry.take_id !== "string" ||
        typeof entry.observed_at_ms !== "number" ||
        !Number.isInteger(entry.observed_at_ms) ||
        entry.observed_at_ms < 0 ||
        typeof entry.summary !== "string" ||
        !VALID_ENTRY_SOURCES.has(entry.source)
      ) {
        return false
      }
      if (entry.deltas != null) {
        if (!Array.isArray(entry.deltas) || entry.deltas.length > 12 || !entry.deltas.every((d) => typeof d === "string")) {
          return false
        }
      }
    }
  }
  return true
}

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
      shot.frames > 362 ||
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
    if (shot.refs != null) {
      if (!Array.isArray(shot.refs)) return false
      for (const ref of shot.refs) {
        if (!ref || typeof ref !== "object") return false
        if (ref.kind === "shot_anchor") {
          if (!validShotAnchor(ref, shotsByKey) || nameKey(ref.from_shot) === nameKey(shot.id)) return false
        }
      }
    }
  }
  if (p.continuity != null && !validContinuityLedger(p.continuity, shotsByKey)) return false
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
  for (const span of sorted) {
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
  }
  return {
    version: 2,
    fps: { ...plan.fps },
    frames: plan.frames,
    shots,
    clips,
    ...(edit_sources.length ? { edit_sources } : {}),
  }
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
