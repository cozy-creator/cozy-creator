import type { ToolField } from "../api/calcifer"
import { optionWord } from "./controls"
import { formatMegapixelsValue, isPromotedMegapixelsField } from "./megapixelsBar"
import { stripRolePrefix } from "./ranges"
import { ratioWords } from "./ratios"
import { ratioOf } from "./shown"
import { holds } from "./When"
import { mentionsIn } from "./text"

/** A field's value in words, with its unit. */
export function wordOf(field: ToolField, value: unknown): string {
  if (typeof value === "boolean") return value ? "On" : "Off"
  if (field.type === "shape") return typeof value === "string" && ratioOf(value) ? ratioWords(value) : String(value)
  if (field.type === "choice" && (field.words?.[String(value)] || typeof value !== "number")) return optionWord(field, value)
  const said = typeof value === "number" ? formatMegapixelsValue(value) : String(value)
  const unit = field.unit || (isPromotedMegapixelsField(field) ? "MP" : "")
  return unit ? `${said} ${unit}` : said
}

/** A part of the prompt a model gets, as it's read. */
export interface CallSection {
  heading?: string
  /** What one wants to read first. */
  main?: boolean
  text: string
  /** It can be copied by itself. */
  copies?: boolean
}

/** One parameter of the call. */
export interface CallRow {
  name: string
  label: string
  shown: string
  /** Who set it: a person, or whoever wrote the call. Neither: its tool's own. */
  by?: "person" | "expander"
  /** What a click keeps it at. */
  keep?: unknown
}

const HEADINGS: Readonly<Record<string, string>> = {
  subject_definitions: "Who's in it",
  summary: "In short",
  retention_analysis: "What stays",
  detailed_description: "What happens",
  integrated_multimodal_description: "What happens",
  overall_soundscape: "What's heard",
  non_diegetic_music: "Music",
  high_level_description: "In one sentence",
  background: "Background",
}
const HEADED = new RegExp(`^[ \\t]*(${Object.keys(HEADINGS).join("|")}):[ \\t]*`, "gm")

const plain = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value)
const spoken = (key: string) => HEADINGS[key] ?? key[0].toUpperCase() + key.slice(1).replaceAll("_", " ")

/** The names behind a prompt's `<Subject 1>`, by the pictures its definitions show each in: only where that's one, and no other subject's. */
function subjectsIn(prompt: string): Map<string, string> {
  const names = new Map<string, Set<string>>()
  for (const line of prompt.split(/\n|(?=<Subject \d+> is )/)) {
    const number = /^[\s*-]*<Subject (\d+)>/.exec(line)?.[1]
    if (!number) continue
    const of = names.get(number) ?? new Set()
    names.set(number, of)
    for (const mention of mentionsIn(line)) if (!/^(Subject|Picture|Video|Audio) \d+$/i.test(mention)) of.add(mention.replace(/\.(face|body)$/i, ""))
  }
  const all = [...names.values()].flatMap((of) => [...of])
  return new Map([...names].flatMap(([number, of]): [string, string][] => {
    const [only] = of
    return of.size === 1 && all.filter((name) => name === only).length === 1 ? [[number, only]] : []
  }))
}

/** A model's own marks as a person reads them: names for its subjects, quotation marks for what's said. What isn't known for certain stays. */
function readable(text: string, subjects: ReadonlyMap<string, string>): string {
  const shots = new Set(text.match(/\[Shot \d+\]/g)).size
  return text
    .replace(/<([^<>]+)\.face>(?:,? and) <\1\.body>/gi, "the face and body of <$1>")
    .replace(/<([^<>]+)\.(face|body)>/gi, "the $2 of <$1>")
    .replace(/<Subject (\d+)>/g, (whole, number: string) => (subjects.has(number) ? `<${subjects.get(number)}>` : whole))
    .replace(/ ?\(S\d+\)/g, "")
    .replace(/<d>\s*(?:\[[^\]]*\]\s*)?(.*?)\s*<\/d>/gs, "“$1”")
    .replace(/\[Shot 1\] ?/g, (whole) => (shots > 1 ? whole : ""))
    .trim()
}

/** An element of a described picture: `{type: "text", text: "OPEN", desc: "…"}`. */
function elementOf(held: unknown): CallSection[] {
  if (!plain(held)) return [{ heading: "In the picture", text: String(held) }]
  const says = typeof held.text === "string" ? held.text : ""
  const text = String(held.desc ?? held.description ?? "")
  return text || says ? [{ heading: says ? `Lettering “${says}”` : "In the picture", text: text || says }] : []
}

function described(held: Record<string, unknown>): CallSection[] {
  return Object.entries(held).flatMap(([key, value]): CallSection[] => {
    if (value === null || value === "") return []
    if (Array.isArray(value)) return key === "elements" ? value.flatMap(elementOf) : [{ heading: spoken(key), text: value.map((one) => (plain(one) ? Object.values(one).join(", ") : String(one))).join("\n") }]
    if (plain(value)) return described(value)
    return [{ heading: spoken(key), text: String(value) }]
  })
}

/** The prompt that a model gets, in the parts of its own form: H3's sections, Ideogram's description, else as one. */
export function sectionsOf(prompt: string): CallSection[] {
  const words = prompt.trim()
  if (!words) return []
  if (words.startsWith("{")) {
    try {
      const held: unknown = JSON.parse(words)
      if (plain(held)) return described(held)
    } catch {
      // Not a description after all.
    }
  }
  const heads = [...words.matchAll(HEADED)]
  if (!heads.length) return [{ text: words }]
  const subjects = subjectsIn(words)
  const before = words.slice(0, heads[0].index).trim()
  return [
    ...(before ? [{ text: readable(before, subjects) }] : []),
    ...heads.flatMap((head, i): CallSection[] => {
      const text = readable(words.slice(head.index + head[0].length, heads[i + 1]?.index), subjects).replace(/^\[[a-z ]+\] /, "")
      const heading = spoken(head[1])
      return text ? [{ heading, text: text === "N/A" ? "None" : text, ...(heading === "What happens" ? { main: true } : {}) }] : []
    }),
  ]
}

/** What a take was really asked with: its prompt as it was sent, in `field`, and each setting that went out. */
export function askedIn(request: Readonly<Record<string, unknown>> | null | undefined, field: string): { prompt?: string; settings: Record<string, unknown> } {
  const { [field]: said, ...rest } = request ?? {}
  const prompt = plain(said) ? said.text : said
  const settings = Object.fromEntries(Object.entries(rest).filter(([, value]) => ["string", "number", "boolean"].includes(typeof value)))
  return { ...(typeof prompt === "string" && prompt.trim() ? { prompt } : {}), settings }
}

/** Which video it goes on from, and where in it. */
export function goesOnRow(on: { called: string; film?: { out_frame: number; fps: number } } | null): CallRow[] {
  if (!on) return []
  return [{ name: "pickup", label: "Goes on from", shown: on.film ? `${on.called}, at ${Math.round((on.film.out_frame / on.film.fps) * 10) / 10} s` : `${on.called}, which is gone` }]
}

const SETTABLE = ["toggle", "number", "choice", "shape"]
const empty = (value: unknown) => value === undefined || value === null || value === ""

/** Every parameter that counts in a call, in its tool's order: as a person set it, else as whoever wrote the call chose it, else as its tool has it.
 *  `chosen`: undefined until it's written. `asWritten`: nobody chooses any more. `hears`: it's given a sound, or a video that may have one.
 *  `sent`: what went out, which isn't always what somebody set.
 *  `auto`: its model is still to be chosen, and all of it with that. */
export function rowsOf(fields: readonly ToolField[], values: Readonly<Record<string, unknown>>, { chosen, sent, asWritten = false, hears = true, auto = false }: { chosen?: Readonly<Record<string, unknown>>; sent?: Readonly<Record<string, unknown>>; asWritten?: boolean; hears?: boolean; auto?: boolean } = {}): CallRow[] {
  const open = !chosen && !asWritten
  const kept = values.keep_size ?? chosen?.keep_size
  return fields.flatMap((field): CallRow[] => {
    const set = values[field.field]
    if (field.type === "slot" && /^(first|last)_frame$/.test(field.field)) {
      const mention = typeof set === "string" ? mentionsIn(set)[0] : undefined
      return mention ? [{ name: field.field, label: field.label, shown: stripRolePrefix(mention), by: "person" }] : []
    }
    // The first is said by its size, the other has a row of its own.
    if (!SETTABLE.includes(field.type) || ["keep_size", "seed"].includes(field.field)) return []
    const label = /^duration(_s)?$/.test(field.field) ? "Length" : field.type === "shape" ? "Shape" : isPromotedMegapixelsField(field) ? "Size" : field.field === "generate_audio" ? "Sound" : field.label
    const said = (value: unknown) => (field.field === "generate_audio" ? (value ? "Made with the picture" : hears && (values.hear_source_audio ?? chosen?.hear_source_audio) ? "The source's" : "None") : wordOf(field, value))
    const went = sent?.[field.field]
    if (!empty(set)) return [{ name: field.field, label, shown: empty(went) || said(went) === said(set) ? said(set) : `${said(went)} (set: ${said(set)})`, by: "person" }]
    // What has no effect here says nothing.
    if ((field.when && !holds(field.when, values[field.when.field] ?? fields.find((one) => one.field === field.when!.field)?.default)) || (field.field === "hear_source_audio" && !hears)) return []
    if (kept === true && isPromotedMegapixelsField(field)) return [{ name: field.field, label, shown: "As the original", by: values.keep_size === true ? "person" : "expander" }]
    const read = chosen?.[field.field]
    if (!empty(read)) return [{ name: field.field, label, shown: said(read), by: "expander", keep: read }]
    // One that nobody sets and nothing chose says nothing.
    if (field.hidden && !field.inferable) return []
    if (open && (field.inferable || field.auto || auto)) return field.advanced ? [] : [{ name: field.field, label, shown: "From your words" }]
    // As written, on Auto: its model's own, whichever that will be.
    return auto || empty(field.default) ? [] : [{ name: field.field, label, shown: said(field.default), keep: field.default }]
  })
}
