// A video mentioned for a range of its frames, `<walk:48-120>` (Paul, 11-06): `in` to `out` in the source's own frames, `<walk.2:48-120>` of a
// version, and `<walk:48->` to its end. An orbit by angle (Paul, 11-11): `<cat:120deg>` the frame at 120° as a picture, `<cat:90deg-180deg>`
// that part of the turn as a clip. `:` is no name character, so the rest of a mention is what it names.

/** A video's frames a second when its file doesn't say. */
export const FPS = 24

export interface Ranged {
  base: string
  from: number
  to?: number
}

/** `walk.2:48-120` as what it names and its frames. */
export function rangeOf(mention: string): Ranged | null {
  const found = /^(.+):(\d+)-(\d*)$/.exec(mention)
  return found ? { base: found[1], from: Number(found[2]), to: found[3] ? Number(found[3]) : undefined } : null
}

export interface Angled {
  base: string
  from: number
  /** A turn's end; none: the frame at `from`, a picture. */
  to?: number
}

/** `cat.2:120deg`, `cat:90°`, `cat:90deg-180deg`, or `cat:90°-180°` as what it names and its angles. */
export function angleOf(mention: string): Angled | null {
  const found = /^(.+):(\d+(?:\.\d+)?)(?:deg|°)(?:-(\d+(?:\.\d+)?)(?:deg|°))?$/.exec(mention)
  return found ? { base: found[1], from: Number(found[2]), to: found[3] === undefined ? undefined : Number(found[3]) } : null
}

/** Normalizes `°` angle mentions (`cat:90°`, `cat:90°-180°`) into the wire `deg` form (`cat:90deg`, `cat:90deg-180deg`). */
export function normalizeAngleMention(mention: string): string {
  const angled = angleOf(mention)
  if (!angled) return mention
  return angled.to === undefined ? `${angled.base}:${angled.from}deg` : `${angled.base}:${angled.from}deg-${angled.to}deg`
}

/** An orbit's angles as a chip says them: `120°`, `90°–180°`. */
export const degrees = (angled: Angled) => (angled.to === undefined ? `${angled.from}°` : `${angled.from}°–${angled.to}°`)

export type FramePointSelector =
  | { readonly by: "seconds"; readonly at_s: number }
  | { readonly by: "frame"; readonly frame: number }
  | { readonly by: "last" }

export interface FramePoint {
  readonly base: string
  readonly selector: FramePointSelector
  readonly rawSelector: string
}

const EDIT_PREFIX = /^edit:/i
const ROLE_PREFIX = /^[a-z][a-z0-9_-]*$/i
const FRAME_SPAN = /^\d+-\d*$/
const FRAME_POINT = /^(?:\d+(?:\.\d+)?s|0|[1-9]\d*|last)$/i
const ANGLE_SPAN = /^\d+(?:\.\d+)?(?:deg|°)(?:-\d+(?:\.\d+)?(?:deg|°))?$/i
const ALL_DIGITS = /^\d+$/
const VALID_MENTION_NAME = /^[\p{L}\p{N}_-]+$/u
const KNOWN_MEDIA_SLOT_PREFIXES = new Set([
  "first_frame",
  "firstframe",
  "last_frame",
  "lastframe",
  "plate",
  "mask",
  "face",
])

function isKnownMediaSlotPrefix(head: string): boolean {
  return KNOWN_MEDIA_SLOT_PREFIXES.has(head.replace(/-/g, "_").toLowerCase())
}

/** Single-frame / timestamp selector (`seg1:7.2s`, `seg1:172`, `seg1:last`, `Video1:7.2s`, `first-frame:seg1:7.2s`).
 *  Mirrors Rust `strassen_media::timeline::parse_inline_frame_mention`: rejects all-digit bases (`16:9`, `3:00`),
 *  leading-zero frame indices (`0:07`, `seg1:07`), URLs (`https://...`), and media slot prefixes (`first-frame:last`). */
export function framePointOf(mention: string): FramePoint | null {
  if (rangeOf(mention) || angleOf(mention)) return null
  const { rest } = splitRolePrefix(mention)
  const prefix = mention.slice(0, mention.length - rest.length)
  const colon = rest.indexOf(":")
  if (colon <= 0) return null
  const restBase = rest.slice(0, colon)
  const rawSelector = rest.slice(colon + 1)
  if (!FRAME_POINT.test(rawSelector)) return null
  const namePart = restBase.split(".")[0] ?? ""
  if (!namePart || !VALID_MENTION_NAME.test(namePart) || ALL_DIGITS.test(namePart)) return null
  const base = prefix + restBase
  const lower = rawSelector.toLowerCase()
  if (lower === "last") {
    return { base, selector: { by: "last" }, rawSelector: "last" }
  }
  if (lower.endsWith("s")) {
    const at_s = Number(lower.slice(0, -1))
    if (!Number.isFinite(at_s) || at_s < 0) return null
    return { base, selector: { by: "seconds", at_s }, rawSelector }
  }
  const frame = Number(rawSelector)
  if (!Number.isInteger(frame) || frame < 0) return null
  return { base, selector: { by: "frame", frame }, rawSelector }
}

/** Human-readable selector label for a single-frame mention (`0:07.2`, `f172`, `last`). */
export function formatFramePoint(selector: FramePointSelector): string {
  if (selector.by === "last") return "last"
  if (selector.by === "frame") return `f${selector.frame}`
  const total = Math.max(0, selector.at_s)
  const mins = Math.floor(total / 60)
  const secs = total % 60
  return `${mins}:${secs.toFixed(1).padStart(4, "0")}`
}

/** Canonical token string (`seg1:7.2s`, `seg1:172`, `seg1:last`) without outer angle brackets. */
export function framePointToken(base: string, selector: FramePointSelector): string {
  if (selector.by === "last") return `${base}:last`
  if (selector.by === "frame") return `${base}:${Math.max(0, Math.round(selector.frame))}`
  const rounded = Math.round(Math.max(0, selector.at_s) * 100) / 100
  return `${base}:${rounded}s`
}

export type MentionRole =
  | { kind: "reference" }
  | { kind: "edit" }
  | { kind: "slot"; raw: string; key: string }

/** Keep the two established frame spellings as aliases for the same declared slots. */
export function slotFieldKey(name: string): string {
  const key = name.replace(/-/g, "_").toLowerCase()
  if (key === "firstframe") return "first_frame"
  if (key === "lastframe") return "last_frame"
  return key
}

/** Preferred spelling for new mentions only. */
export function slotPrefixOf(field: string): string {
  const key = slotFieldKey(field)
  if (key === "first_frame") return "FirstFrame"
  if (key === "last_frame") return "LastFrame"
  return key.replace(/_/g, "-")
}

/** Splits a leading role/slot prefix (`edit:` or `<slot-name>:`) from `mention`, keeping `<clip:48-120>` and `<orbit:90deg>` spans unambiguous. */
export function splitRolePrefix(mention: string): { role: MentionRole; rest: string } {
  const colon = mention.indexOf(":")
  if (colon <= 0) return { role: { kind: "reference" }, rest: mention }
  const head = mention.slice(0, colon)
  const tail = mention.slice(colon + 1)
  if (head.toLowerCase() === "edit") return { role: { kind: "edit" }, rest: tail }
  if (!ROLE_PREFIX.test(head) || tail.startsWith("//")) return { role: { kind: "reference" }, rest: mention }
  if (!tail.includes(":") && (FRAME_SPAN.test(tail) || FRAME_POINT.test(tail) || ANGLE_SPAN.test(tail))) {
    if (tail.toLowerCase() === "last" && isKnownMediaSlotPrefix(head)) {
      return { role: { kind: "slot", raw: head, key: slotFieldKey(head) }, rest: tail }
    }
    return { role: { kind: "reference" }, rest: mention }
  }
  return { role: { kind: "slot", raw: head, key: slotFieldKey(head) }, rest: tail }
}

/** The parsed role of a mention (`reference`, `edit`, or interface-driven `slot`). */
export const mentionRoleOf = (mention: string): MentionRole => splitRolePrefix(mention).role

/** Whether a mention carries the `<edit:...>` prefix (case-insensitive; colon required so a box named `edit` stays plain). */
export const isEditMention = (mention: string): boolean => EDIT_PREFIX.test(mention)

/** Removes any leading role/slot prefix when present (`first-frame:hero.2` -> `hero.2`, `edit:hero` -> `hero`, `first-frame` -> `first-frame`). */
export const stripRolePrefix = (mention: string): string => splitRolePrefix(mention).rest

/** Returns the leading role/slot prefix including `:` (`"edit:"`, `"first-frame:"`, or `""`). */
export const rolePrefixOf = (mention: string): string => {
  return mention.slice(0, mention.length - splitRolePrefix(mention).rest.length)
}

/** What a mention names without its range, frame point, or angle, preserving any role/slot prefix (`edit:clip:0-24` -> `edit:clip`, `seg1:7.2s` -> `seg1`). */
export const rawBaseOf = (mention: string): string => rangeOf(mention)?.base ?? angleOf(mention)?.base ?? framePointOf(mention)?.base ?? mention

/** What a mention names, without its role/slot prefix, range, or angle (`first-frame:orbit:90°` -> `orbit`, `edit:clip:0-24` -> `clip`). */
export const baseOf = (mention: string): string => stripRolePrefix(rawBaseOf(mention))

/** A mention of frames `from` to `to` of a video of `last` frames: the whole of it says no range. */
export function ranged(base: string, from: number, to: number, last: number): string {
  if (from <= 0 && to >= last) return base
  return `${base}:${Math.max(0, from)}-${to >= last ? "" : to}`
}

/** Source timing metadata used to resolve exact or duration-derived frame counts. */
export interface VideoFrameSource {
  readonly frames?: number | null
  readonly fps?: number | null
  readonly duration_ms?: number | null
}

/** Whole-frame rate used for non-drop frame/timecode labels (e.g. `30000/1001` -> `30`). */
export const frameRate = (fps: number): number => Math.max(1, Math.round(Number.isFinite(fps) && fps > 0 ? fps : FPS))

/** Decomposes a non-negative integer frame index into non-drop timecode components at `fps`. */
export function frameParts(
  frame: number,
  fps: number,
): { rate: number; totalSeconds: number; hours: number; minutes: number; seconds: number; frames: number } {
  const rate = frameRate(fps)
  const safe = Math.max(0, Math.floor(Number.isFinite(frame) ? frame : 0))
  const totalSeconds = Math.floor(safe / rate)
  const frames = safe % rate
  const hours = Math.floor(totalSeconds / 3600)
  const minutes = Math.floor(totalSeconds / 60) % 60
  const seconds = totalSeconds % 60
  return { rate, totalSeconds, hours, minutes, seconds, frames }
}

/** A frame as compact non-drop timecode: `m:ss.ff`. */
export function timecode(frame: number, fps: number): string {
  const { totalSeconds, seconds, frames } = frameParts(frame, fps)
  return `${Math.floor(totalSeconds / 60)}:${String(seconds).padStart(2, "0")}.${String(frames).padStart(2, "0")}`
}

/**
 * Resolves a video's integer frame count at `fps` (default `FPS`):
 * - Prefers explicit positive `source.frames` when `source.fps` is absent or matches `fps`.
 * - Converts explicitly via `(source.frames / source.fps) * fps` when a multi-clip timeline targets a different rate.
 * - Otherwise applies one documented duration-to-frame rule: `Math.max(1, Math.round((duration_ms / 1000) * fps))`.
 */
export function framesIn(source: VideoFrameSource | number | null | undefined, fps = FPS): number {
  const rate = Number.isFinite(fps) && fps > 0 ? fps : FPS
  if (source == null) return 1
  if (typeof source === "number") {
    return Math.max(1, Math.round((Math.max(0, Number.isFinite(source) ? source : 0) / 1000) * rate))
  }
  const explicitFrames = typeof source.frames === "number" && Number.isFinite(source.frames) && source.frames > 0 ? source.frames : null
  const sourceFps = typeof source.fps === "number" && Number.isFinite(source.fps) && source.fps > 0 ? source.fps : null
  if (explicitFrames !== null) {
    if (sourceFps === null || Math.abs(sourceFps - rate) <= 1e-4 * Math.max(1, rate)) {
      return Math.max(1, Math.round(explicitFrames))
    }
    return Math.max(1, Math.round((explicitFrames / sourceFps) * rate))
  }
  const ms = typeof source.duration_ms === "number" && Number.isFinite(source.duration_ms) && source.duration_ms > 0 ? source.duration_ms : 0
  return Math.max(1, Math.round((ms / 1000) * rate))
}

/** A take's segments as `[start, end)` frames, from its seams (where each after the first starts, se-130) and its length. */
export function segmentsOf(seams: readonly number[], last: number): Array<[number, number]> {
  const starts = [0, ...seams.filter((seam) => seam > 0 && seam < last)]
  return starts.map((start, at) => [start, starts[at + 1] ?? last])
}

/** The segment a frame is in, from 0. */
export const segmentAt = (frame: number, seams: readonly number[]) => seams.filter((seam) => seam <= frame).length

/** Seconds as "0:12.96", where a cut lands. */
export const cutClock = (seconds: number) => `${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(2).padStart(5, "0")}`

/** `<old>` written as `<now>` wherever the text says it. */
export const retext = (text: string, old: string, now: string) => text.split(`<${old}>`).join(`<${now}>`)
