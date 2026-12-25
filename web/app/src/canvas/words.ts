import type { Splice, ToolField } from "../api/calcifer"

/** With more words than this put in or taken out, one text is not a change of the other. */
const ANOTHER = 2000

/** Where each word of a text is. In a script written without spaces each letter is one. */
const WORDS = /(?:(?![\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u2e80-\ua4cf\uf900-\ufaff\u{20000}-\u{10ffff}])[\p{Alphabetic}\p{N}])+|[\p{Alphabetic}\p{N}]/gu

const SPACE = /\p{White_Space}/u

/** The words `was` and `is` have in common, by their places in each: as many as there are (Myers), or none if one isn't a change of the other. */
function shared(was: string[], is: string[]): [number, number][] {
  // How far into `was` so many changes get, by how many of them take a word out; the others put one in.
  const rows: number[][] = []
  // Where a row's entry starts from: the entry of the row before that got further, and a change.
  const start = (before: number[], out: number): [number, number] => {
    const [taken, put] = [out ? before[out - 1] + 1 : 0, before[out] ?? 0]
    return put >= taken ? [put, out] : [taken, out - 1]
  }
  while (rows.length <= ANOTHER) {
    const changes = rows.length
    const row: number[] = []
    rows.push(row)
    for (let out = 0; out <= changes; out++) {
      const moved = changes - 2 * out
      let [at] = start(rows[changes - 1] ?? [], out)
      while (at < was.length && at + moved < is.length && was[at] === is[at + moved]) at++
      row.push(at)
      if (at < was.length || at + moved < is.length) continue
      const found: [number, number][] = []
      for (let changes = rows.length - 1; changes >= 0; changes--) {
        const [first, less] = start(rows[changes - 1] ?? [], out)
        for (let at = rows[changes][out] - 1; at >= first; at--) found.push([at, at + changes - 2 * out])
        out = less
      }
      return found.reverse()
    }
  }
  return []
}

/** What turns `from` into `to`, in Unicode code points, whole words staying whole words where they're the same: the last first, so each one's
 *  place is as `from` has it. As Calcifer works it out (`edits.rs`); its `edits.json` holds for both. */
export function edits(from: string, to: string): Splice[] {
  const [was, is] = [from, to].map((text) => Array.from(text.matchAll(WORDS), ({ 0: word, index }) => ({ word, at: index, end: index + word.length })))
  const kept = shared(was.map(({ word }) => word), is.map(({ word }) => word))
  // Words kept between two longer changes go with them: two rewrites of a text read better one after the other than mixed.
  const gone: { at: number; end: number }[] = []
  let next = 0
  for (const [word] of [...kept, [was.length]]) {
    if (next < word) gone.push({ at: next, end: word })
    next = word + 1
    for (let [one, other] = gone.slice(-2); other && other.at - one.end < Math.min(one.end - one.at, other.end - other.at); [one, other] = gone.slice(-2)) gone.splice(-2, 2, { at: one.at, end: other.end })
  }
  const found: Splice[] = []
  let [at, counted, here, there] = [0, 0, 0, 0]
  const stay = kept.filter(([word]) => !gone.some((gone) => gone.at <= word && word < gone.end)).map(([old, now]) => [was[old], is[now]])
  for (const [old, now] of [...stay, [from, to].map(({ length }) => ({ at: length, end: length }))]) {
    const [a, b] = [from.slice(here, old.at), to.slice(there, now.at)]
    if (a !== b) {
      at += Array.from(from.slice(counted, here)).length
      counted = here
      const { at: first, ...change } = differing(a, b)
      found.push({ at: at + first, ...change })
    }
    ;[here, there] = [old.end, now.end]
  }
  return found.reverse()
}

/** The one replacement that turns `from` into `to`, in code points. It cuts a word only where that's all the change is: `fox` to `foxes`.
 *  Other words it puts in bring the space on each side with them: they'd run into the next word if another took out one beside them, space and all. */
function differing(from: string, to: string): Splice {
  const [was, is] = [Array.from(from), Array.from(to)]
  const letter = (held?: string) => !!held?.match(WORDS)
  const same = (cut: (held: string) => boolean): [number, number] => {
    let start = 0
    while (start < was.length && start < is.length && was[start] === is[start] && cut(was[start])) start++
    let end = 0
    while (end < was.length - start && end < is.length - start && was[was.length - 1 - end] === is[is.length - 1 - end] && cut(was[was.length - 1 - end])) end++
    return [start, end]
  }
  let [start, end] = same(() => true)
  if (start + end < Math.min(was.length, is.length) && (from.match(WORDS)?.length ?? 0) > 1) [start, end] = same((held) => !letter(held))
  const put = is.slice(start, is.length - end)
  const [first, last] = [letter(put[0]), letter(put[put.length - 1])]
  const [before, after] = [was[start - 1], was[was.length - end]]
  if (!(first && letter(before)) && !(last && letter(after))) {
    if (first && SPACE.test(before ?? "")) start--
    if (last && SPACE.test(after ?? "")) end--
  }
  return { at: start, delete: was.length - start - end, insert: is.slice(start, is.length - end).join("") }
}

/** `ours` and `theirs`, each made from `base`, as one: what either took out is gone and what each put in is there, as Automerge merges text. */
export function merge(base: string, ours: string, theirs: string): string {
  if (ours === base) return theirs
  if (theirs === base || theirs === ours) return ours
  const points = Array.from(base)
  const before = Array.from({ length: points.length + 1 }, () => "")
  for (const { at, delete: cut, insert } of [...edits(base, theirs), ...edits(base, ours)]) {
    points.fill("", at, at + cut)
    before[at] = insert + before[at]
  }
  return before.map((put, at) => put + (points[at] ?? "")).join("")
}

const isMap = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value)

/** What Rust's `trim_end` cuts: Unicode White_Space (JavaScript's `trimEnd` also cuts U+FEFF and keeps U+0085). */
const TRAILING = /[\t\n\v\f\r \u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+$/u

/** `value` as Calcifer keeps it: each text with nothing after its last word, in lists and maps too (written.rs `end_trimmed`, the one change
 *  its write makes to words). */
export function endTrimmed(value: unknown): unknown {
  if (typeof value === "string") return value.replace(TRAILING, "")
  if (Array.isArray(value)) return value.map(endTrimmed)
  if (isMap(value)) return Object.fromEntries(Object.entries(value).map(([key, held]) => [key, endTrimmed(held)]))
  return value
}

/** The same value however its keys were ordered. */
export function same(a: unknown, b: unknown): boolean {
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((held, i) => same(held, b[i]))
  if (isMap(a) && isMap(b)) {
    const keys = Object.keys(a)
    return keys.length === Object.keys(b).length && keys.every((key) => key in b && same(a[key], b[key]))
  }
  return (a ?? null) === (b ?? null)
}

/** Which keys of a box's fields, at any depth, hold what a person writes, as Calcifer has it (crdt.rs `Prose`): its own words, a prompt, and
 *  what the box's tool marks. Only that merges by character. Half of each of two choices is neither. */
export function proseIn(fields: ToolField[]): (key: string) => boolean {
  const found = new Set(["prompt", "negative_prompt", "description", "text", "thinking"])
  const look = (fields: ToolField[]) => {
    for (const field of fields) {
      if (field.prose || field.type === "prompt") found.add(field.field)
      if (field.members) look(field.members)
    }
  }
  look(fields)
  return (key) => found.has(key)
}

/** Whether `is` can be `was` with a change in it. Another `id` or `ref` is another item. */
const alike = (was: unknown, is: unknown): boolean =>
  isMap(was) && isMap(is) ? ["id", "ref"].every((key) => same(was[key], is[key])) : Array.isArray(was) === Array.isArray(is) && typeof was === typeof is

/** For each of `items`, the place in `held` of the one it was, else -1, as Calcifer pairs them (crdt.rs `same_items`): an equal one, else,
 *  between two such, one it can have been made from. */
export function sameItems(held: unknown[], items: unknown[]): number[] {
  const found = items.map(() => -1)
  const pair = (from: number, stop: number, start: number, end: number, like: (was: unknown, is: unknown) => boolean) => {
    const longest = Array.from({ length: stop - from + 1 }, () => new Array<number>(end - start + 1).fill(0))
    for (let was = stop - from - 1; was >= 0; was--) {
      for (let is = end - start - 1; is >= 0; is--) {
        longest[was][is] = like(held[from + was], items[start + is]) ? longest[was + 1][is + 1] + 1 : Math.max(longest[was + 1][is], longest[was][is + 1])
      }
    }
    for (let was = 0, is = 0; was < stop - from && is < end - start; ) {
      if (like(held[from + was], items[start + is])) found[start + is++] = from + was++
      else if (longest[was + 1][is] >= longest[was][is + 1]) was++
      else is++
    }
  }
  pair(0, held.length, 0, items.length, same)
  for (let end = 0, start = 0, from = 0; end <= items.length; end++) {
    if (end < items.length && found[end] < 0) continue
    const stop = end < items.length ? found[end] : held.length
    pair(from, stop, start, end, alike)
    start = end + 1
    from = stop + 1
  }
  return found
}

/** Each place `to`'s prose differs from `from`'s in the field `key`, by path (`0.description`, "" for the field itself), when only prose
 *  differs; else null. */
export function wordsChanged(prose: (key: string) => boolean, key: string, from: unknown, to: unknown, at = ""): { path: string; from: string; to: string }[] | null {
  const under = (key: string | number) => (at ? `${at}.${key}` : String(key))
  if (prose(key) && typeof from === "string" && typeof to === "string") return from === to ? [] : [{ path: at, from, to }]
  if (Array.isArray(from) && Array.isArray(to)) {
    if (from.length !== to.length) return null
    const each = from.map((held, i) => wordsChanged(prose, "", held, to[i], under(i)))
    return each.some((one) => one === null) ? null : each.flatMap((one) => one!)
  }
  if (isMap(from) && isMap(to)) {
    if (!same(Object.keys(from).sort(), Object.keys(to).sort())) return null
    if (Object.keys(from).some((key) => key.includes("."))) return null
    const each = Object.keys(from).map((key) => wordsChanged(prose, key, from[key], to[key], under(key)))
    return each.some((one) => one === null) ? null : each.flatMap((one) => one!)
  }
  return same(from, to) ? [] : null
}

/** `ours` and `theirs`, each made from `base` in the field `key`, as one: prose merged by character, and each item of a list with itself;
 *  elsewhere ours, unless ours is still `base`. */
export function mergeValue(prose: (key: string) => boolean, key: string, base: unknown, ours: unknown, theirs: unknown): unknown {
  if (same(ours, base)) return theirs
  if (same(theirs, base) || same(theirs, ours)) return ours
  if (prose(key) && typeof base === "string" && typeof ours === "string" && typeof theirs === "string") return merge(base, ours, theirs)
  if (Array.isArray(base) && Array.isArray(ours) && Array.isArray(theirs)) {
    // Where one side only changed what's in the items, each change goes to its item, wherever the other side has it now.
    const [edited, moved] = ours.length === base.length ? [ours, theirs] : [theirs, ours]
    if (edited.length !== base.length) return ours
    const was = sameItems(base, moved)
    const items = moved.map((held, i) => {
      if (was[i] < 0) return held
      const [mine, other] = edited === ours ? [ours[was[i]], held] : [held, theirs[was[i]]]
      return mergeValue(prose, "", base[was[i]], mine, other)
    })
    // What was typed in an item that's gone keeps it, after the one it was after.
    if (edited === ours) {
      base.forEach((held, i) => {
        if (!was.includes(i) && !same(held, ours[i])) items.splice(i ? was.indexOf(i - 1) + 1 : 0, 0, ours[i])
      })
    }
    return items
  }
  if (isMap(base) && isMap(ours) && isMap(theirs)) {
    const keys = [...new Set([...Object.keys(ours), ...Object.keys(theirs)])]
    return Object.fromEntries(keys.flatMap((key) => {
      const merged = mergeValue(prose, key, base[key], ours[key], theirs[key])
      return merged === undefined ? [] : [[key, merged]]
    }))
  }
  return ours
}
