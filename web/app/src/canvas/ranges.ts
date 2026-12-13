// A video mentioned for a range of its frames, `<walk:48-120>` (Paul, 11-06): `in` to `out` in the source's own frames, `<walk.2:48-120>` of a
// version, and `<walk:48->` to its end. An orbit by angle (Paul, 11-11): `<cat:120deg>` the frame at 120° as a picture, `<cat:90deg-180deg>`
// that part of the turn as a clip. `:` is no name character, so the rest of a mention is what it names.

import type { Snap } from "../api/calcifer"

/** A video's frames a second when its file doesn't say. */
export const FPS = 24

/** Where a continuation starts on the tool's frame grid: its last point at or before `frame`, never after what's shown (cl-950). */
export function pickupAt(frame: number, last: number, snap: Snap | undefined): number | null {
  if (!snap) return Math.min(frame, last)
  const at = Math.min(frame, last)
  return at < snap.first ? null : Math.max(snap.first, snap.offset + Math.floor((at - snap.offset) / snap.every) * snap.every)
}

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

const EDIT_PREFIX = /^edit:/i

/** Whether a mention carries the `<edit:...>` prefix (case-insensitive; colon required so a box named `edit` stays plain). */
export const isEditMention = (mention: string): boolean => EDIT_PREFIX.test(mention)

/** Removes a leading `edit:` prefix when present (`edit:hero.2:0-24` -> `hero.2:0-24`, `edit` -> `edit`). */
export const stripEditPrefix = (mention: string): string => (EDIT_PREFIX.test(mention) ? mention.slice(5) : mention)

/** Returns `"edit:"` (normalized) if `mention` has the edit prefix, otherwise `""`. */
export const editPrefixOf = (mention: string): string => (EDIT_PREFIX.test(mention) ? "edit:" : "")

/** What a mention names without its range or angle, preserving any `edit:` prefix (`edit:clip:0-24` -> `edit:clip`). */
export const rawBaseOf = (mention: string): string => rangeOf(mention)?.base ?? angleOf(mention)?.base ?? mention

/** What a mention names, without its `edit:` prefix, range, or angle (`edit:clip:0-24` -> `clip`). */
export const baseOf = (mention: string): string => stripEditPrefix(rawBaseOf(mention))

/** A mention of frames `from` to `to` of a video of `last` frames: the whole of it says no range. */
export function ranged(base: string, from: number, to: number, last: number): string {
  if (from <= 0 && to >= last) return base
  return `${base}:${Math.max(0, from)}-${to >= last ? "" : to}`
}

/** A frame as timecode: minutes, seconds and the frame within that second. */
export function timecode(frame: number, fps: number): string {
  const seconds = Math.floor(frame / fps)
  const within = Math.round(frame - seconds * fps)
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}.${String(within).padStart(2, "0")}`
}

/** How many frames a video of `ms` holds. */
export const framesIn = (ms: number | null | undefined, fps: number) => Math.max(1, Math.round(((ms ?? 0) / 1000) * fps))

/** A take's segments as `[start, end)` frames, from its seams (where each after the first starts, se-130) and its length. */
export function segmentsOf(seams: readonly number[], last: number): Array<[number, number]> {
  const starts = [0, ...seams.filter((seam) => seam > 0 && seam < last)]
  return starts.map((start, at) => [start, starts[at + 1] ?? last])
}

/** The segment a frame is in, from 0. */
export const segmentAt = (frame: number, seams: readonly number[]) => seams.filter((seam) => seam <= frame).length

/** Segments `from` to `to`, counted from 1: "segment 2", "segments 2–3". */
export const segmentWords = (from: number, to: number) => (from === to ? `segment ${from}` : `segments ${from}–${to}`)

/** Seconds as "0:12.96", where a cut lands. */
export const cutClock = (seconds: number) => `${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(2).padStart(5, "0")}`

/** `<old>` written as `<now>` wherever the text says it. */
export const retext = (text: string, old: string, now: string) => text.split(`<${old}>`).join(`<${now}>`)
