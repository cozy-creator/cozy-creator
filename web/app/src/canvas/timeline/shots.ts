// A video as the shots it's made of: what's typed for each, and how long it lasts. One after another, without gaps: a shot that grows moves
// those after it. Pure, so it's tested without a page.
import { FPS } from "../ranges"
import type { GenerationSpan, Part, Same, VideoPlan } from "./videoPlan"

/** How long a shot lasts while neither its words nor a person has said. */
export const USUAL_S = 5

const NUMBERS: Record<string, number> = {
  a: 1, an: 1, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, twelve: 12, fifteen: 15, twenty: 20,
  thirty: 30, forty: 40, "forty-five": 45, fifty: 50, sixty: 60, ninety: 90, half: 0.5,
}
const AMOUNT = `(\\d+(?:[.,]\\d+)?|${Object.keys(NUMBERS).join("|")})`
const UNIT = "(s|secs?|seconds?|mins?|minutes?)"
const LENGTH = `${AMOUNT}(?:\\s+an?)?[\\s-]*${UNIT}(?:\\s+(?:and\\s+)?${AMOUNT}[\\s-]*(s|secs?|seconds?))?`
const FILM = "(?:shot|video|clip|film|movie|scene|take|sequence)s?"
// Only what says how long all of it is: "after 3 seconds she turns" says when, not how long.
const SAID = [
  new RegExp(`^\\W*(?:an?\\s+)?${LENGTH}\\b(?!\\s+(?:later|after|in\\b|into|before))`, "i"),
  new RegExp(`\\b${LENGTH}(?:[\\s-]+long)?[\\s,-]+(?:[\\w-]+[\\s,]+){0,3}?${FILM}\\b`, "i"),
  new RegExp(`\\b${LENGTH}[\\s-]+long\\b`, "i"),
  new RegExp(`\\b(?:lasts?|lasting|length:?|runs?(?:\\s+for)?|make it)\\s+(?:about\\s+|around\\s+)?${LENGTH}\\b`, "i"),
  new RegExp(`[,.;:(–-]\\s*(?:about\\s+)?${LENGTH}\\W*$`, "i"),
]

const amount = (said: string) => NUMBERS[said.toLowerCase()] ?? Number(said.replace(",", "."))
const seconds = (n: string, unit: string) => amount(n) * (/^m/i.test(unit) ? 60 : 1)

/** The length that `words` give the whole shot, in seconds. A model reads them properly later; this is what a person sees as they type. */
export function lengthIn(words: string): number | undefined {
  for (const said of SAID) {
    const found = said.exec(words)
    if (!found) continue
    const [, n, unit, more, small] = found
    const total = seconds(n, unit) + (more && small ? seconds(more, small) : 0)
    if (Number.isFinite(total) && total >= 1) return Math.round(total)
  }
  return undefined
}

const rate = (plan: VideoPlan) => plan.fps.num / plan.fps.den
export const lasts = (span: { start: number; end: number }) => span.end - span.start
export const secondsOf = (plan: VideoPlan, span: { start: number; end: number } = { start: 0, end: plan.frames }) => lasts(span) / rate(plan)

/** A box that has one shot, as its prompt and its length say it. */
export function oneShot(prompt: string, seconds: number): VideoPlan {
  const end = Math.max(1, Math.round(seconds * FPS))
  return { version: 1, fps: { num: FPS, den: 1 }, frames: end, generate: [{ id: "shot-1", start: 0, end, cut: true, prompt }] }
}

const moved = <T extends { start: number; end: number }>(held: T, by: number): T => ({ ...held, start: held.start + by, end: held.end + by })

function movedShot(shot: GenerationSpan, by: number): GenerationSpan {
  if (!by) return shot
  return { ...moved(shot, by), ...(shot.segments && { segments: shot.segments.map((part) => moved(part, by)) }) }
}

/** What Qwen4 made of a shot goes with the words and the length it was made of. */
export const undivided = ({ same: _same, segments: _segments, ...shot }: GenerationSpan): GenerationSpan => shot

/** End to end from the start, in this order. */
function closed(plan: VideoPlan, shots: GenerationSpan[]): VideoPlan {
  let at = 0
  const generate = shots.map((shot) => {
    const place = movedShot(shot, at - shot.start)
    at = place.end
    return place
  })
  return { ...plan, generate, frames: Math.max(1, at) }
}

export function resized(plan: VideoPlan, id: string, frames: number): VideoPlan {
  const shots = plan.generate.map((shot) => (shot.id === id && lasts(shot) !== frames ? { ...undivided(shot), end: shot.start + Math.max(1, frames) } : shot))
  return closed(plan, shots)
}

/** `prompt` typed for shot `id`. A length it names is the shot's; one it no longer names is nobody's again, and it lasts `usual` seconds. None
 *  is shorter than `least`. */
export function retold(plan: VideoPlan, id: string, prompt: string, usual = USUAL_S, least = 1): VideoPlan {
  const shot = plan.generate.find((held) => held.id === id)
  if (!shot || shot.prompt === prompt) return plan
  const next = { ...plan, generate: plan.generate.map((held) => (held === shot ? { ...undivided(held), prompt } : held)) }
  const [was, is] = [lengthIn(shot.prompt), lengthIn(prompt)]
  return is === was ? next : resized(next, id, Math.round(Math.max(least, is ?? usual) * rate(plan)))
}

export function withShot(plan: VideoPlan, id: string, frames: number): VideoPlan {
  const start = plan.generate.at(-1)?.end ?? 0
  return closed(plan, [...plan.generate, { id, start, end: start + Math.max(1, frames), cut: true, prompt: "" }])
}

/** Without shot `id`: those after it move up. */
export const withoutShot = (plan: VideoPlan, id: string): VideoPlan => closed(plan, plan.generate.filter((shot) => shot.id !== id))

/** What Qwen4 answers for a shot asked about while it began at `from`: its parts, and how long it is if nobody had named a length. */
export interface Division {
  end?: number
  same?: Same
  segments?: Part[]
  /** What a person should know of it, as a spoken line that got lost. */
  warnings?: string[]
}

export function dividedAs(plan: VideoPlan, id: string, answer: Division, from: number): VideoPlan {
  const shot = plan.generate.find((held) => held.id === id)
  if (!shot) return plan
  const by = shot.start - from
  const sized = answer.end === undefined ? plan : resized(plan, id, answer.end - from)
  if (!answer.segments?.length) return sized
  const segments = answer.segments.map((part) => moved(part, by))
  return { ...sized, generate: sized.generate.map((held) => (held.id === id ? { ...held, same: answer.same, segments } : held)) }
}

/** A part's words changed by hand. The rest of the division stays. */
export function partSaid(plan: VideoPlan, id: string, at: number, prompt: string): VideoPlan {
  return { ...plan, generate: plan.generate.map((shot) => (shot.id === id && shot.segments ? { ...shot, segments: shot.segments.map((part, i) => (i === at ? { ...part, prompt } : part)) } : shot)) }
}

/** `m:ss`, as the ruler says it. */
export function clock(frames: number, fps: number): string {
  const all = Math.round(frames / fps)
  return `${Math.floor(all / 60)}:${String(all % 60).padStart(2, "0")}`
}
