import type { MainFile } from "../../api/calcifer"
import { FPS, framesIn } from "../ranges"
import { hexOf } from "../shown"

/** The same half-open frame intervals as Calcifer's video_timeline field. */
export interface GenerationSpan {
  id: string
  start: number
  end: number
  cut: boolean
  prompt: string
  /** Qwen4's division of a shot that's longer than its model makes in one go (cl-1580): what holds in all of it, and what happens in each
   *  part. A line between two parts is no cut. Absent until it's divided. */
  same?: Same
  segments?: Part[]
}

export interface Same {
  people: string[]
  place: string
  light: string
  camera: string
  sound: string
}

/** Frames of the timeline, the end not included, as a span's. */
export interface Part {
  start: number
  end: number
  prompt: string
}

export interface VideoPlan {
  version: 1
  fps: { num: number; den: number }
  frames: number
  source?: { at: number; in: number; out: number; take_id?: string; sha256: string }
  generate: GenerationSpan[]
}

export interface SourceTake {
  name: string
  takeId?: string
  number?: number
  file: MainFile
}

const frame = (n: number) => Number.isInteger(n) && n >= 0 && n <= 2_147_483_647

/** Preserve unsupported data instead of silently replacing it with an empty draft. */
export function validPlan(input: unknown): input is VideoPlan {
  if (!input || typeof input !== "object") return false
  const p = input as VideoPlan
  if (p.version !== 1 || !frame(p.frames) || !p.frames || !frame(p.fps?.num) || !p.fps.num
    || !frame(p.fps.den) || !p.fps.den || !Array.isArray(p.generate)) return false
  const s = p.source
  if (s != null && (!frame(s.in) || !frame(s.out) || !frame(s.at) || s.out <= s.in
    || s.at + s.out - s.in > p.frames || !/^sha256:[a-f0-9]{64}$/.test(s.sha256))) return false
  const ids = new Set<string>()
  let end = 0
  for (const span of [...p.generate].sort((a, b) => a?.start - b?.start)) {
    if (!span || !frame(span.start) || span.start < end || !frame(span.end) || span.end <= span.start || span.end > p.frames
      || typeof span.id !== "string" || !span.id.trim() || ids.has(span.id) || typeof span.prompt !== "string" || typeof span.cut !== "boolean") return false
    ids.add(span.id)
    end = span.end
  }
  return true
}

function frameRate(measured?: number | null) {
  const fps = measured && Number.isFinite(measured) && measured > 0 ? measured : FPS
  for (const num of [24000, 30000, 60000, 120000]) {
    if (Math.abs(num / 1001 - fps) <= 0.001) return { num, den: 1001 }
  }
  return Number.isInteger(fps) ? { num: fps, den: 1 } : { num: Math.round(fps * 1000), den: 1000 }
}

export const digestOf = (file: MainFile) => "sha256:" + hexOf(file.sha256)
export const rateOf = (plan: VideoPlan) => plan.fps.num / plan.fps.den

/** Resolve a video source's frame count via shared `framesIn`, preferring container frames when available. */
export function sourceFrames(take: SourceTake | undefined, seconds = 0): number {
  const file = take?.file
  const fps = frameRate(file?.fps)
  const rate = fps.num / fps.den
  if (!file) return framesIn(seconds * 1000, rate)
  return framesIn({ frames: file.frames, fps: file.fps, duration_ms: file.duration_ms ?? seconds * 1000 }, rate)
}

/** The implied draft is never written merely because the user opened Timeline. */
export function initialPlan(take: SourceTake | undefined, seconds: number): VideoPlan {
  const file = take?.file
  const fps = frameRate(file?.fps)
  const frames = sourceFrames(take, seconds)
  const source = file ? { at: 0, in: 0, out: frames, sha256: digestOf(file), take_id: take?.takeId } : undefined
  return { version: 1, fps, frames, source, generate: [] }
}

export function spanAt(plan: VideoPlan, frame: number): GenerationSpan | undefined {
  return plan.generate.find((s) => s.start <= frame && frame < s.end)
}

/** A cut or beat splits only Generate. In a gap the new span stops at the next edit. */
export function splitAt(plan: VideoPlan, cursor: number, cut: boolean): { plan: VideoPlan; selected: string } {
  const old = spanAt(plan, cursor)
  if (old?.start === cursor) {
    const generate = plan.generate.map((span) => span === old ? { ...span, cut } : span)
    return { plan: { ...plan, generate }, selected: old.id }
  }
  const next = plan.generate.find((span) => span.start > cursor)
  const id = crypto.randomUUID()
  const added = { id, start: cursor, end: old?.end ?? next?.start ?? plan.frames, cut, prompt: "" }
  const generate = plan.generate.map((span) => span === old ? { ...span, end: cursor } : span)
  generate.splice(next ? plan.generate.indexOf(next) : generate.length, 0, added)
  return { plan: { ...plan, generate }, selected: id }
}
