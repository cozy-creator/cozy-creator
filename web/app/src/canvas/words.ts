import type { Splice, ToolField } from "../api/calcifer"

/** With more words than this put in or taken out, one text is not a change of the other. */
const ANOTHER = 2000

/** Where each word of a text is. In a script written without spaces each letter is one. */
const WORDS = /(?:(?![\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u2e80-\ua4cf\uf900-\ufaff\u{20000}-\u{10ffff}])[\p{Alphabetic}\p{N}])+|[\p{Alphabetic}\p{N}]/gu

/** What takes no space before or after it: a space, and a letter that is a word by itself. */
const APART = /[\p{White_Space}\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u2e80-\ua4cf\uf900-\ufaff\u{20000}-\u{10ffff}]/u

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

interface Word { word: string; at: number; end: number }
const wordsIn = (text: string): Word[] => Array.from(text.matchAll(WORDS), ({ 0: word, index }) => ({ word, at: index, end: index + word.length }))

/** The words of `was` that `is` still has, by their places in each. */
function keptOf(was: Word[], is: Word[]): [number, number][] {
  const kept = shared(was.map(({ word }) => word), is.map(({ word }) => word))
  // Words kept between two longer changes go with them: two rewrites of a text read better one after the other than mixed.
  const gone: { at: number; end: number }[] = []
  let next = 0
  for (const [word] of [...kept, [was.length]]) {
    if (next < word) gone.push({ at: next, end: word })
    next = word + 1
    for (let [one, other] = gone.slice(-2); other && other.at - one.end < Math.min(one.end - one.at, other.end - other.at); [one, other] = gone.slice(-2)) gone.splice(-2, 2, { at: one.at, end: other.end })
  }
  return kept.filter(([word]) => !gone.some((gone) => gone.at <= word && word < gone.end))
}

/** What becomes of a text that said `was` when two sides parted, and says `one` and `other` now (edits.rs `merged`, by the same table): one side's,
 *  both `letters` merged, or it's `two` texts by now, and says which side wrote its own anew. */
export function mergedOf(was: string, one: string, other: string): "one" | "other" | "letters" | { one: boolean; other: boolean } {
  if (one === other || other === was) return "one"
  if (one === was) return "other"
  if (!other.trim()) return "one"
  if (!one.trim()) return "other"
  const held = wordsIn(was)
  const [mine, theirs] = [one, other].map((to) => {
    const is = wordsIn(to), kept = keptOf(held, is)
    // Each change: the words it took out, and whether it put any in.
    const changes: { at: number; end: number; puts: boolean }[] = []
    let [here, there] = [0, 0]
    for (const [old, now] of [...kept, [held.length, is.length]]) {
      if (here < old || there < now) changes.push({ at: here, end: old, puts: there < now })
      ;[here, there] = [old + 1, now + 1]
    }
    return { changes, anew: kept.length * 2 < held.length || !held.length }
  })
  type Change = (typeof mine.changes)[number]
  const beside = (out: Change, put: Change) => put.puts && out.at < out.end && put.at <= out.end && out.at <= put.end
  const same = (a: Change, b: Change) => Math.max(a.at, b.at) < Math.min(a.end, b.end) || beside(a, b) || beside(b, a)
  const meet = !held.length || mine.changes.some((a) => theirs.changes.some((b) => same(a, b)))
  return meet && (mine.anew || theirs.anew) ? { one: mine.anew, other: theirs.anew } : "letters"
}

/** What turns `from` into `to`, in Unicode code points, whole words staying whole words where they're the same: the last first, so each one's
 *  place is as `from` has it. As Calcifer works it out (`edits.rs`); its `edits.json` holds for both. */
export function edits(from: string, to: string): Splice[] {
  const [was, is] = [from, to].map(wordsIn)
  const found: Splice[] = []
  let [at, counted, here, there] = [0, 0, 0, 0]
  const stay = keptOf(was, is).map(([old, now]) => [was[old], is[now]])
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

/** The one replacement that turns `from` into `to`, in code points. It cuts a word only where that's all the change is: `fox` to `foxes`. */
function differing(from: string, to: string): Splice {
  const [a, b] = [Array.from(from), Array.from(to)]
  const trimmed = (cut: (letter: string) => boolean): Splice => {
    let start = 0
    while (start < a.length && start < b.length && a[start] === b[start] && cut(a[start])) start++
    let end = 0
    while (end < a.length - start && end < b.length - start && a[a.length - 1 - end] === b[b.length - 1 - end] && cut(a[a.length - 1 - end])) end++
    return { at: start, delete: a.length - start - end, insert: b.slice(start, b.length - end).join("") }
  }
  const small = trimmed(() => true)
  return small.delete && small.insert && (from.match(WORDS)?.length ?? 0) > 1 ? trimmed((letter) => !letter.match(WORDS)) : small
}

/** Where `at`, in `from`, falls in `to`: moved by what changed before it, and to the end of a change it was in, unless that starts as the
 *  words before it did. */
export function carried(from: string, to: string, at: number): number {
  const before = Array.from(from.slice(0, at))
  let place = before.length
  for (const { at, delete: cut, insert } of edits(from, to)) {
    const put = Array.from(insert).length
    if (before.length >= at + cut && before.length > at) place += put - cut
    else if (before.length > at && !insert.startsWith(before.slice(at).join(""))) place += at + put - before.length
  }
  return Array.from(to).slice(0, place).join("").length
}

/** Where what's selected in `from` falls in `to`. All of it selected, it's all of `to`: what's typed takes the place of all there is. */
export function selectedIn(from: string, to: string, { anchor, focus }: { anchor: number; focus: number }): { anchor: number; focus: number } {
  const whole = anchor !== focus && Math.min(anchor, focus) === 0 && Math.max(anchor, focus) >= from.trimEnd().length
  const at = (place: number) => (whole ? (place ? to.length : 0) : carried(from, to, place))
  return { anchor: at(anchor), focus: at(focus) }
}

/** `ours` and `theirs`, each made from `base`, as one: what either took out is gone and what each put in is there, as Automerge merges text.
 *  A word that ended where the next one began, on each side that has them, gets a space, as Calcifer puts it (crdt.rs `joined`); a sign only
 *  if there was one before it. */
export function merge(base: string, ours: string, theirs: string): string {
  if (ours === base) return theirs
  if (theirs === base || theirs === ours) return ours
  const sides = [ours, theirs].map((text) => ({ text: Array.from(text), next: 0, edits: edits(base, text).reverse() }))
  // Each letter that's there, with its place on each side that has it.
  const found: { letter: string; on: (number | undefined)[] }[] = []
  Array.from(`${base}\n`).forEach((letter, at, { length }) => {
    sides.forEach((side, which) => {
      const put = Array.from(side.edits.find((edit) => edit.at === at)?.insert ?? "")
      found.push(...put.map((letter) => ({ letter, on: sides.map((_, one) => (one === which ? side.next++ : undefined)) })))
    })
    if (at === length - 1) return
    const on = sides.map((side) => (side.edits.some((edit) => edit.at <= at && at < edit.at + edit.delete) ? undefined : side.next++))
    if (!on.includes(undefined)) found.push({ letter, on })
  })
  const beside = (side: number, at: number | undefined, step: number) => (at === undefined ? undefined : sides[side].text[at + step]) ?? " "
  return found.map(({ letter, on }, at) => {
    const last = found[at - 1]
    if (!last || APART.test(last.letter) || APART.test(letter)) return letter
    const starts = (before: string) => (letter.match(WORDS) ? !before.match(WORDS) : /\p{White_Space}/u.test(before))
    const joined = sides.every((_, side) => !beside(side, last.on[side], 1).match(WORDS) && starts(beside(side, on[side], -1)))
    return joined ? ` ${letter}` : letter
  }).join("")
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

/** Whether `is` can be `was` with a change in it. Another `id`, `ref` or `clip` is another item. */
const alike = (was: unknown, is: unknown): boolean =>
  isMap(was) && isMap(is) ? ["id", "ref", "clip"].every((key) => same(was[key], is[key])) : Array.isArray(was) === Array.isArray(is) && typeof was === typeof is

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

const nameOf = (item: unknown) => (isMap(item) ? ["id", "ref", "clip"].map((key) => item[key]) : [])

/** `sameItems`, each with whether it was moved, as Calcifer pairs them (crdt.rs `same_or_moved`): what that leaves over is the same item by
 *  itself, or else by its `id`, `ref` or `clip`, if either side has it over once. A plain value that differs is another item, so of two that
 *  each replaced one, both stay. */
function sameOrMoved(held: unknown[], items: unknown[]): { at: number; moved: boolean }[] {
  const found = sameItems(held, items).map((at, i) => ({ at: at >= 0 && typeof items[i] !== "object" && !same(held[at], items[i]) ? -1 : at, moved: false }))
  for (const like of [same, (a: unknown, b: unknown) => nameOf(a).some((name) => name != null) && same(nameOf(a), nameOf(b))]) {
    const was = held.flatMap((_, at) => (found.some((one) => one.at === at) ? [] : [at]))
    const is = items.flatMap((_, i) => (found[i].at < 0 ? [i] : []))
    for (const i of is) {
      const [at, another] = was.filter((at) => like(held[at], items[i]))
      if (at !== undefined && another === undefined && is.filter((i) => like(held[at], items[i])).length === 1) found[i] = { at, moved: true }
    }
  }
  return found
}

/** A Character with each photo and its pin as one item, and back in two lists, so that a merge keeps them together (character.rs `paired`). */
const paired = (character: unknown) => {
  if (!isMap(character) || !Array.isArray(character.raws)) return character
  const { raws, rawPins, ...rest } = character
  const pins = Array.isArray(rawPins) && rawPins.length === (raws as unknown[]).length ? rawPins : []
  return { ...rest, raws: (raws as unknown[]).map((ref, i) => ({ ref, pin: pins[i] ?? null })) }
}
const unpaired = (character: unknown) => {
  if (!isMap(character) || !Array.isArray(character.raws) || character.rawPins != null) return character
  const photos = character.raws as unknown[]
  return listed({ ...character, raws: photos.map((photo) => (isMap(photo) ? photo.ref : photo)), rawPins: photos.map((photo) => (isMap(photo) ? (photo.pin ?? null) : null)) })
}
/** A Character as Calcifer has it: no list of pins if no photo has one (character.rs `listed`). */
export function listed<T extends { rawPins: unknown[] }>(character: T): Omit<T, "rawPins"> & Partial<Pick<T, "rawPins">> {
  const { rawPins, ...rest } = character
  return rawPins.some((pin) => pin !== null) ? character : rest
}

/** `ours` and `theirs`, each made from `base` in the field `key`, as one, as Calcifer saves it (crdt.rs `saved_over`): prose by its words (`merge`),
 *  a list by its items, what either took out gone and what either added there; elsewhere ours, unless ours is still `base`. */
export function mergeValue(prose: (key: string) => boolean, key: string, base: unknown, ours: unknown, theirs: unknown, texts = merge): unknown {
  if (same(ours, base)) return theirs
  if (same(theirs, base) || same(theirs, ours)) return ours
  if (key === "character") return unpaired(mergeValue(prose, "", paired(base), paired(ours), paired(theirs), texts))
  if (prose(key) && typeof base === "string" && typeof ours === "string" && typeof theirs === "string") return texts(base, ours, theirs)
  const lists = [base, ours, theirs].map((value) => (value == null ? [] : value))
  if (lists.every(Array.isArray) && (ours != null || theirs != null)) {
    const [was, mine, held] = lists as unknown[][]
    const made = sameOrMoved(mine, was)
    const there = sameOrMoved(was, held)
    const is: [number, unknown][] = []
    // What this side moved goes where it put it, as it is now.
    const moved = new Map<number, unknown>()
    held.forEach((item, i) => {
      const from = there[i].at
      if (from < 0) return void is.push([-1, item])
      const { at, moved: goes } = made[from]
      if (at < 0) return
      const merged = mergeValue(prose, "", was[from], mine[at], item, texts)
      if (goes) moved.set(at, merged)
      else is.push([at, merged])
    })
    mine.forEach((item, at) => {
      const from = made.findIndex((one) => one.at === at)
      let put = item
      if (moved.has(at)) put = moved.get(at)
      else if (from >= 0) {
        // Changed here, and taken out there: the change keeps it.
        if (there.some((one) => one.at === from) || same(item, was[from])) return
      } else {
        const both = is.find(([place, other]) => place < 0 && (same(other, item) || (isMap(item) && (item.id ?? item.ref) != null && alike(other, item))))
        if (both) return void both.splice(0, 2, at, mergeValue(prose, "", null, item, both[1], texts))
      }
      const after = is.reduce((last, [place], n) => (place >= 0 && place < at && (last < 0 || place > is[last][0]) ? n : last), -1)
      is.splice(after + 1, 0, [at, put])
    })
    return ours == null && !is.length ? null : is.map(([, item]) => item)
  }
  if ((base == null || isMap(base)) && isMap(ours) && isMap(theirs)) {
    const was = base ?? {}
    // Where a clip begins and ends is one value: of two people, each can have set one end past the other's.
    const ends = (of: Record<string, unknown>) => ["in", "out", "frames"].map((key) => of[key])
    const cut = theirs.clip != null && !same(ends(was), ends(ours))
    const keys = [...new Set([...Object.keys(ours), ...Object.keys(theirs)])]
    return Object.fromEntries(keys.flatMap((key) => {
      const merged = cut && ["in", "out", "frames"].includes(key) ? ours[key] : mergeValue(prose, key, was[key], ours[key], theirs[key], texts)
      return merged == null ? [] : [[key, merged]]
    }))
  }
  return ours
}
