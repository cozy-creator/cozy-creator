// What the page reads of an asset's words. `text` is whatever a person or a pod wrote, so each read takes only the shape it wants and
// nothing here is more than text.

import type { ToolField } from "../api/calcifer"
import { nameKey } from "./names"
import { rolePrefixOf, slotFieldKey, slotPrefixOf, splitRolePrefix } from "./ranges"

export type Row = Record<string, unknown>

const string = (value: unknown): string | null => (typeof value === "string" && value.trim() ? value : null)

/** What a group holds: only its rows. */
export const rowsIn = (value: unknown): Row[] => (Array.isArray(value) ? value.filter((row): row is Row => typeof row === "object" && row !== null) : [])

/** What an Edit holds, in order, as its `timeline` says: the names in `<>`. */
export function piecesOf(text?: Record<string, unknown>): string[] {
  const tracks = (text?.timeline as { tracks?: { clips?: { clip?: unknown }[] }[] } | undefined)?.tracks
  if (!Array.isArray(tracks)) return []
  return tracks.flatMap((track) => (Array.isArray(track?.clips) ? track.clips : [])).flatMap((clip) => {
    const held = string(clip?.clip)?.match(/<([^<>\s]+)>/)
    return held ? [held[1]] : []
  })
}

/** The words a card shows when it has nothing else to show: its first prompt's, at the top or in its rows. Never its description, which is off
 *  for now (cl-900). */
export function lineOf(text: Record<string, unknown> | undefined, fields: ToolField[]): string | null {
  return lineAt(text, fields)?.words ?? null
}

/** `lineOf`'s words and where they are, as Calcifer names a place (`prompt`). */
export function lineAt(text: Record<string, unknown> | undefined, fields: ToolField[]): { words: string; at: string } | null {
  const isText = (field: ToolField) => field.type === "prompt" || field.type === "words"
  const said = fields.flatMap((field) =>
    field.type === "group"
      ? rowsIn(text?.[field.field]).flatMap((row, index) => (field.members ?? []).filter(isText).map((member) => ({ value: row[member.field], at: `${field.field}.${index}.${member.field}` })))
      : isText(field) ? [{ value: text?.[field.field], at: field.field }] : [],
  )
  for (const { value, at } of said) {
    const words = string(value)
    if (words !== null) return { words, at }
  }
  return null
}

/** Text with its mentions told apart, for showing, never as HTML. */
export function withMentions(text: string): { text: string; mention: boolean }[] {
  const parts: { text: string; mention: boolean }[] = []
  let at = 0
  for (const found of text.matchAll(/<[^<>\s]+>/g)) {
    if (found.index > at) parts.push({ text: text.slice(at, found.index), mention: false })
    parts.push({ text: found[0], mention: true })
    at = found.index + found[0].length
  }
  if (at < text.length) parts.push({ text: text.slice(at), mention: false })
  return parts
}

/** Declared media slots of a tool (`type === "slot"`), in interface order. */
export function toolSlotsOf(fields?: readonly ToolField[]): ToolField[] {
  return (fields ?? []).filter((field) => field.type === "slot")
}

/** Finds a tool's declared slot field matching a prefix or field name (`first-frame` or `first_frame`). */
export function slotFieldFor(fields: readonly ToolField[] | undefined, keyOrPrefix: string): ToolField | undefined {
  const key = slotFieldKey(keyOrPrefix)
  return toolSlotsOf(fields).find((field) => slotFieldKey(field.field) === key)
}

/** Only a required, single video plate also accepts an Edit mention. */
export const isEditPlate = (f: ToolField): boolean =>
  f.type === "slot" && f.field === "plate" && f.accept === "video" && !!f.required && !f.multiple && !f.list

export const slotMentionPrefix = (field: ToolField) => isEditPlate(field) ? "Edit" : slotPrefixOf(field.field)

/** Human-readable slot label derived from the tool's declared `ToolField.label`, falling back to title-casing the slot key (`first_frame` -> `First frame`). */
export function slotDisplayLabel(rawOrKey: string, fields?: readonly ToolField[]): string {
  const declared = slotFieldFor(fields, rawOrKey)
  if (declared && isEditPlate(declared)) return "Edit"
  if (!declared && slotFieldKey(rawOrKey) === "face") return "Face"
  const key = slotFieldKey(rawOrKey)
  if (key === "first_frame" || key === "last_frame") return slotPrefixOf(key)
  if (declared?.label) return declared.label
  const words = rawOrKey.replace(/[_-]+/g, " ").trim()
  return words ? `${words.charAt(0).toUpperCase()}${words.slice(1).toLowerCase()}` : rawOrKey
}

/** A name after a keyword: `Pier`, and the box's own take 2 as `v2`, as its row calls it. */
const takeWords = (name: string) => (/^self\.\d/i.test(name) ? `v${name.slice("self.".length)}` : `${name.charAt(0).toUpperCase()}${name.slice(1)}`)

/** A mention as a chip shows it: `<Self.2>` for references, `Edit · Name` for `<edit:name>` (`Edit · v2` for the box's own take 2), and `<Slot label> · Name` for interface-driven slot mentions. The file keeps the name as typed. */
export const chipWords = (name: string, fields?: readonly ToolField[]) => {
  const { role, rest } = splitRolePrefix(name)
  if (role.kind === "edit") {
    return `Edit · ${takeWords(rest)}`
  }
  if (role.kind === "slot") {
    const label = slotDisplayLabel(role.key, fields)
    return `${label} · ${takeWords(rest)}`
  }
  return `<${name.charAt(0).toUpperCase()}${name.slice(1)}>`
}

/** The names `<like this>` in `text`, once each, in order. */
export const mentionsIn = (text: string): string[] => [...new Set(withMentions(text).filter((part) => part.mention).map((part) => part.text.slice(1, -1)))]

/** `value` with each of its mentions as `to` says it. Null leaves it out: with the space before it, its place in a list, its clip. */
export function mentionsSaid(value: unknown, to: (mention: string) => string | null): unknown {
  if (typeof value === "string") {
    let text = ""
    let left = false
    for (const part of withMentions(value)) {
      const said = part.mention ? to(part.text.slice(1, -1)) : part.text
      if (said === null) {
        left = true
        text = text.replace(/ $/, "")
      } else text += part.mention ? `<${said}>` : left && !text ? said.trimStart() : said
    }
    return left && !text ? null : text
  }
  const clip = (item: unknown) => (item as { clip?: unknown } | null)?.clip
  if (Array.isArray(value)) {
    return value.flatMap((item) => {
      const said = mentionsSaid(item, to)
      return (said === null && item !== null) || (clip(item) && clip(said) === null) ? [] : [said]
    })
  }
  if (!value || typeof value !== "object") return value
  const { raws, rawPins } = value as { raws?: unknown; rawPins?: unknown }
  return Object.fromEntries(
    Object.entries(value).map(([field, item]) => {
      // A Character's photos and their pins are two lists in step.
      if (field === "rawPins" && Array.isArray(raws) && Array.isArray(rawPins)) return [field, rawPins.filter((_, i) => mentionsSaid(raws[i], to) !== null)]
      const said = mentionsSaid(item, to)
      return [field, field === "prompt" && said === null && item !== null ? "" : said]
    }),
  )
}

/** Every text under `value`, where Calcifer finds mentions. */
export const textsIn = (value: unknown): string[] => (typeof value === "string" ? [value] : typeof value === "object" && value !== null ? Object.values(value).flatMap(textsIn) : [])

/** `a`, `a and b`, `a, b and c`. */
export const listed = (all: string[]): string => (all.length > 1 ? `${all.slice(0, -1).join(", ")} and ${all.at(-1)}` : (all[0] ?? ""))

/** `a` or `an` before a word or label (handles vowel-initial words and acronyms like `LLM`). */
export function indefiniteArticle(label: string): "a" | "an" {
  const word = label.trim()
  if (/^[aeiou]/i.test(word)) return "an"
  if (/^[FHLMNRSX](?:[A-Z0-9]|$)/.test(word)) return "an"
  return "a"
}

/** What Calcifer said, for a page that never shows a hash. */
export const noHash = (said: string) => said.replace(/\b(?:sha256:)?[0-9a-f]{12,64}\b/g, "a file")

export function clock(ms: number): string {
  const seconds = Math.max(0, Math.round(ms / 1000))
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`
}

export function took(ms: number): string {
  const seconds = Math.round(ms / 1000)
  if (seconds < 90) return `${seconds} s`
  const minutes = Math.round(seconds / 60)
  return minutes < 90 ? `${minutes} min` : `${(minutes / 60).toFixed(1)} h`
}

/** `value` with each mention in it of a name `to` holds, by its key, naming what it holds instead: `<hei.2>` is `<hei_2.2>`, `<edit:hei.2>` is `<edit:hei_2.2>`, `<first-frame:hei.2>` is `<first-frame:hei_2.2>`, as Calcifer writes a copy. */
export function mentionsMoved(value: unknown, to: Map<string, string>): unknown {
  if (typeof value === "string") {
    return value.replace(/<([^<>\s]+)>/g, (said, inner: string) => {
      const { rest } = splitRolePrefix(inner)
      const match = /^([\p{L}\p{N}_-]+)((?:[.:][^<>\s]*)?)$/u.exec(rest)
      if (!match) return said
      const [, name, suffix] = match
      const next = to.get(nameKey(name))
      if (!next) return said
      const prefix = rolePrefixOf(inner)
      return `<${prefix}${next}${suffix}>`
    })
  }
  if (Array.isArray(value)) return value.map((item) => mentionsMoved(item, to))
  if (value && typeof value === "object") {
    // A generated label in Enhanced must keep its spelling when a same-named box is copied.
    return Object.fromEntries(Object.entries(value).map(([field, item]) => [field, field === "enhanced" ? item : mentionsMoved(item, to)]))
  }
  return value
}
