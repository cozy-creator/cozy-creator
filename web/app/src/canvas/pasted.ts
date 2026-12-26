import type { Question } from "../api/calcifer"

/** The parts of a message its person didn't write, each `[from, to)` in the text's own units, in order. A model is told that those aren't their
 *  words (cl-1745). */
export type Pasted = readonly (readonly [number, number])[]

/** What comes into a text other than by typing: where, if that's known, in place of how much of it, and which of it its person didn't write. No
 *  `parts`: all. */
export interface Coming {
  readonly at?: number
  readonly cut: number
  readonly parts?: Pasted
}

const there = ([from, to]: readonly [number, number]) => from < to
const inOrder = (pasted: Pasted) => [...pasted].sort((a, b) => a[0] - b[0])

/** What of the piece `[from, to)` is `pasted`, by its place in the piece. */
export const pastedIn = (pasted: Pasted, from: number, to: number): Pasted =>
  pasted.map((part) => [Math.max(part[0], from) - from, Math.min(part[1], to) - from] as const).filter(there)

/** `pasted` of `was` once that is `now`. What's typed into a part stays part of it, what's typed beside it doesn't. What's `coming` says itself
 *  what it is, wherever it goes. */
export function pastedAfter(pasted: Pasted, was: string, now: string, coming?: Coming): Pasted {
  if (was === now) return pasted
  if (coming?.at !== undefined) {
    const { at, cut } = coming
    const end = now.length - (was.length - at - cut)
    if (end >= at && now.startsWith(was.slice(0, at)) && now.endsWith(was.slice(at + cut))) {
      const beside = pasted.flatMap(([from, to]) => [[from, Math.min(to, at)] as const, [Math.max(from, at + cut) + end - at - cut, to + end - at - cut] as const])
      const own = (coming.parts ?? [[0, end - at]]).map(([from, to]) => [at + from, Math.min(at + to, end)] as const)
      return inOrder([...beside, ...own].filter(there))
    }
  }
  const short = Math.min(was.length, now.length)
  let at = 0
  while (at < short && was[at] === now[at]) at++
  let end = 0
  while (end < short - at && was[was.length - 1 - end] === now[now.length - 1 - end]) end++
  const cut = was.length - end - at
  const put = now.length - end - at
  // Words only put in may stand in several places alike, as an "a" before "and".
  let first = at
  while (!cut && first > 0 && now[first - 1] === now[first - 1 + put]) first--
  // Typed, beside a part rather than in it.
  const place = cut ? at : (pasted.flat().find((edge) => edge >= first && edge <= at) ?? at)
  const moved = pasted
    .map(([from, to]) => {
      if (place + cut <= from) return [from + put - cut, to + put - cut] as const
      if (place >= to) return [from, to] as const
      return [from < place ? from : place + put, to > place + cut ? to + put - cut : place] as const
    })
    .filter(there)
  // Where it went isn't known: all that it can be.
  return coming ? inOrder([...moved, [first, at + put] as const].filter(there)) : moved
}

/** Where each part of `text` begins as Calcifer counts them, and where it ends: by whole characters, a `<…>` as one, so a rename of what it
 *  mentions moves none. */
function placesOf(text: string): number[] {
  const places = Array.from(text.matchAll(/<[^<>\n]+>|[^]/gu), (part) => part.index)
  return [...places, text.length]
}

/** Those parts of `text` as Calcifer counts them. */
export function counted(pasted: Pasted, text: string): [number, number][] {
  if (!pasted.length) return []
  const places = placesOf(text)
  // One that begins or ends within a `<…>` has all of it.
  return pasted.map(([from, to]) => [places.findIndex((place, i) => from < (places[i + 1] ?? Number.POSITIVE_INFINITY) && place <= from), places.findIndex((place) => place >= to)])
}

/** What of a question's text was pasted, as `counted` said it. */
export function pastedOf({ text, pasted }: Pick<Question, "text" | "pasted">): Pasted {
  if (!pasted?.length) return []
  const places = placesOf(text)
  return pasted.map(([from, to]) => [places[from] ?? text.length, places[to] ?? text.length] as const).filter(there)
}
