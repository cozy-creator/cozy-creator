import type { Asset, ToolField, Tool } from "../api/calcifer"
import type { Media } from "../types"
import { lookupTool } from "./autoRoute"
import { PLATFORM_FIELDS } from "./platformFields"
import { ratioWords } from "./ratios"
import { ratioOf, valueIn } from "./shown"
import type { NodeRecord } from "./state"
import { type Row, rowsIn, textsIn } from "./text"

/** Words with a name, which whatever mentions them reads: in the tool list, and no function of any package. */
export const TEXT_TOOL: Tool = { id: "text", package: "cozy", package_title: "Cozy", function: "", release: "", name: "text", label: "Text", makes: "text", fields: [] }
export const CHARACTER_TOOL: Tool = { ...TEXT_TOOL, id: "character", name: "Character", label: "Character", makes: "image" }
/** The Video Timeline, Calcifer's own tool: its list says what it asks for (`tool::edit`). */
export const EDIT = "cozy/edit"
/** A Timeline has no model, and nothing on it makes it another box. */
export const isEdit = (asset: Asset | undefined) => Boolean(asset?.timeline) || asset?.tool === EDIT

/** A row's members, from what rows hold: what says the most, and each number, the first adding up. What else a row holds stays, unseen. */
function membersOf(rows: Row[]): ToolField[] {
  const held = new Map(rows.flatMap((row) => Object.entries(row)))
  const said = (field: string) => Math.max(...rows.map((row) => String(row[field] ?? "").length))
  const [words = "description"] = [...held.keys()].filter((field) => typeof held.get(field) === "string").sort((a, b) => said(b) - said(a))
  const numbers = [...held.keys()].filter((field) => typeof held.get(field) === "number")
  return [
    { field: words, type: "prompt", label: fieldWords(words) },
    ...numbers.map((field, at): ToolField => ({ field, type: "number", label: fieldWords(field), min: 0, max: Math.max(30, ...rows.map((row) => Number(row[field]) || 0)), step: 1, total: at === 0, default: rows[0][field] })),
  ]
}

/** A box from whatever its fields hold, for a tool the list doesn't know: what it holds is what can be edited, and text is always there to type. */
export function fromFields(fields: Record<string, unknown>): ToolField[] {
  const held = Object.entries(fields).flatMap(([field, value]): ToolField[] => {
    if (OWN.includes(field)) return []
    if (rowsIn(value).length) return [{ field, type: "group", list: true, label: fieldWords(field), min_items: 1, members: membersOf(rowsIn(value)) }]
    if (field === "aspect_ratio") return [{ field, type: "shape", label: "Shape" }]
    if (typeof value === "boolean") return [{ field, type: "toggle", label: fieldWords(field) }]
    if (typeof value === "number") return [{ field, type: "number", label: fieldWords(field), min: 0, max: Math.max(10, value * 2), step: Number.isInteger(value) ? 1 : 0.1 }]
    if (typeof value === "string") return [{ field, type: "words", label: fieldWords(field) }]
    return []
  })
  // What says the most is its prompt, whatever the alphabet makes of the fields, unless it's a negative prompt; other words are only words.
  const said = (field: ToolField) => (field.type === "words" && !negative(field) ? String(fields[field.field]).length : -1)
  const [first] = [...held].sort((a, b) => said(b) - said(a))
  if (first?.type === "words") return [{ ...first, type: "prompt" }, ...held.filter((field) => field !== first)]
  if (!held.some((field) => field.type === "group")) return [{ field: "prompt", type: "prompt", label: "Prompt" }, ...held]
  return held
}

const NEGATIVE = /^neg(ative)?(_|$)/i
const negative = (field: ToolField) => field.role === "negative_prompt" || NEGATIVE.test(field.field)

/** A box's timed list: a list of rows with a member that adds up its length (`Total()`). */
export const timedList = (field: ToolField) => field.type === "group" && Boolean(field.list) && Boolean(field.members?.some((member) => member.total))

/** A box's main text, where it's written and a LoRA's triggers go: its first prompt, else its first words (SDXL's and Ideogram 4's `str`);
 *  never a negative prompt. */
export function mainText(fields: ToolField[]): ToolField | undefined {
  const own = fields.filter((field) => !negative(field))
  return own.find((field) => field.type === "prompt") ?? own.find((field) => field.type === "words")
}

/** The platform's words on any box, whatever made it: no tool asks for them. */
export const OWN: readonly string[] = [...PLATFORM_FIELDS, "models", "lora", "enhanced", "rewriter"]

/** What a box asks for: its tool's fields, or what its fields hold. Nothing here knows any function. */
export function fieldsOf(asset: Asset, tools: Map<string, Tool>): ToolField[] {
  const tool = lookupTool(tools, asset.tool, asset.kind)
  const visible = (fields: ToolField[]): ToolField[] => fields.filter((field) => field.type !== "seed" && field.field !== "seed" && field.field !== "face_identity").map((field) => {
    const single = field.type === "shape" && field.ratios?.length === 1 ? field.ratios[0] : field.options?.length === 1 ? field.options[0] : field.type === "number" && field.min != null && field.min === field.max ? field.min : undefined
    const value = field.default ?? single
    const fixed = value != null && !(typeof value === "string" && value.toLowerCase() === "auto")
    return { ...field, default: value, auto: Boolean(field.auto && !fixed), ...(field.members ? { members: visible(field.members) } : {}) }
  })
  return visible(tool ? asked(tool, asset, tools) : fromFields(asset.fields ?? {}))
}

/** Whether box `node` has words to write and nothing in them, nor a picture or anything else to make something from. */
export function asksNothing(node: NodeRecord, tools: Map<string, Tool>): boolean {
  if (!node.asset || node.asset.timeline) return false
  const fields = fieldsOf(node.asset, tools)
  const main = mainText(fields)
  const holds = (field: ToolField) => textsIn(valueIn(node, field.field) ?? field.default).some((text) => text.trim())
  return Boolean(main) && !fields.some((field) => (field === main || field.type === "slot" || field.type === "group") && holds(field))
}

/** Of a model, what the function takes that its box's words ask for now (`asset.runs`), its words always; the file they mention for it is in them. */
function asked(model: Tool, asset: Asset, tools: Map<string, Tool>): ToolField[] {
  const runs = !model.function && asset.runs?.tool ? tools.get(asset.runs.tool) : undefined
  if (!runs) return model.fields
  const from = new Set(runs.workflows?.map((flow) => flow.field))
  // What comes with the word stands for what the function would do by itself.
  const sets = runs.workflows?.find((flow) => flow.keyword === asset.runs?.keyword)?.sets ?? {}
  const fields = runs.fields.filter((field) => field.type === "prompt" || !from.has(field.field)).map((field) => (field.field in sets ? { ...field, default: sets[field.field] as ToolField["default"] } : field))
  const words = mainText(model.fields)
  return words && !fields.some((field) => field.field === words.field) ? [words, ...fields] : fields
}

export const empty = (value: unknown) => value === undefined || value === null || value === "" || (Array.isArray(value) && !value.length)

/** Unset, or set to just what it would be unset. */
export const atDefault = (field: ToolField, value: unknown) => empty(value) || JSON.stringify(value) === JSON.stringify(field.default)

/** A row of a list group as it starts: its members' defaults, and as many rows as each of its own lists must have. */
export function newRow(group: ToolField): Row {
  return Object.fromEntries(
    (group.members ?? []).flatMap((member): [string, unknown][] => {
      if (member.type === "group" && member.list && member.min_items) return [[member.field, fullRows(member, [])]]
      if (member.type === "group" && !member.list && member.required) return [[member.field, newRow(member)]]
      return member.default === undefined || member.default === null || member.default === "" ? [] : [[member.field, member.default]]
    }),
  )
}

/** What a list group holds once it has as many rows as it must. */
export const fullRows = (group: ToolField, held: Row[]): Row[] => [...held, ...Array.from({ length: Math.max(0, (group.min_items ?? 0) - held.length) }, () => newRow(group))]

/** What a tool's box holds the moment it's dropped: as many rows as each list must have. */
export const startingFields = (tool: Tool) => Object.fromEntries(tool.fields.flatMap((field) => (field.type === "group" && field.list && field.min_items ? [[field.field, fullRows(field, [])]] : [])))

/** A choice's option in its own words. */
export const optionWord = (field: ToolField, option: unknown) => field.words?.[String(option)] ?? String(option)

/** A field no tool names, in words. */
export const fieldWords = (field: string) => field[0].toUpperCase() + field.slice(1).replaceAll("_", " ")

/** What it holds that no field declares, such as a hand-written key: it reaches a render all the same. Its description is its own line, and a LoRA or a fine-tune is an add-on. */
export const heldBeyond = (fields: Record<string, unknown> | undefined, declared: ToolField[]) =>
  Object.entries(fields ?? {}).filter(([field, value]) => field !== "seed" && !OWN.includes(field) && !empty(value) && !declared.some((held) => held.field === field))

/** What a slot or a prompt's mention can hold, in words. */
export const WANTED: Record<Media, string> = { image: "an image", video: "a video", audio: "audio" }

/** The sum a list group shows, of its member marked `total`. */
export function totalOf(group: ToolField, rows: Row[]): { member: ToolField; sum: number } | null {
  const member = group.members?.find((held) => held.total)
  if (!member) return null
  return { member, sum: Math.round(rows.reduce((all, row) => all + (Number(row[member.field] ?? member.default) || 0), 0) * 100) / 100 }
}

const parts = (shape: string) => shape.split(":").map(Number)

/** The ratios a shape allows that are shapes. */
const ratiosOf = (field: ToolField) => ((field.ratios ?? []) as string[]).filter((ratio) => ratioOf(ratio) !== undefined)

/** Of `shapes`, what's closest to `ratio`, as eyes judge it: by how many times over. */
function snapped(ratio: number, shapes: string[]): string {
  const off = (shape: string) => {
    const [w, h] = parts(shape)
    return Math.abs(Math.log(ratio / (w / h)))
  }
  return shapes.reduce((best, shape) => (off(shape) < off(best) ? shape : best))
}

/** The shape a pulled corner sets: the nearest its tool lists; else, within its bounds, the nearest clean standard ratio. */
export function shapeNear(field: ToolField, ratio: number): string {
  const ratios = ratiosOf(field)
  if (ratios.length) return snapped(ratio, ratios)
  const [low, high] = [field.min ?? 0, field.max ?? Infinity]
  return ratioWords(Math.min(high, Math.max(low, ratio)), (shape) => shape >= low && shape <= high)
}

/** `ratio` as its tool can make it: the nearest of its ratios, else held to its bounds. */
export function heldTo(field: ToolField, ratio: number): number {
  const ratios = ratiosOf(field)
  if (ratios.length) return ratioOf(snapped(ratio, ratios))!
  return Math.min(field.max ?? Infinity, Math.max(field.min ?? 0, ratio))
}
