import type { Tool, ToolField } from "../api/calcifer"
import { empty, fieldsOf, mainText, optionWord } from "./controls"
import { ratioWords } from "./ratios"
import { ratioOf, valueIn } from "./shown"
import type { NodeRecord } from "./state"

/** A setting as a person reads it: `15 s`, `4 MP`, `16:9`, `Audio: Mute`. */
export function settingWords(field: ToolField, value: unknown): string {
  if (field.type === "shape" && ratioOf(value)) return ratioWords(value as string)
  if (typeof value === "number" && (field.unit || field.field === "megapixels")) return `${Math.round(value * 100) / 100} ${field.unit ?? "MP"}`
  return `${field.label}: ${typeof value === "boolean" ? (value ? "on" : "off") : optionWord(field, value)}`
}

/** A setting that the rewriter may choose, as a render would send it now, and who says so: `said` are the person's words it was read from. */
export interface Setting {
  field: ToolField
  value: unknown
  by: "person" | "words" | "rewriter" | "default"
  said?: string
}

interface Rewrite {
  basis?: string
  chosen?: Record<string, { value: unknown; said?: string }>
}

/** Whether the saved prompt is what's typed: until it is, a rewrite of it says nothing about the words now. */
export function promptSaved(view: NodeRecord, tools: Map<string, Tool>): boolean {
  const field = view.asset && mainText(fieldsOf(view.asset, tools))?.field
  return !field || String(valueIn(view, field) ?? "").trim() === String(view.asset?.fields?.[field] ?? "").trim()
}

/** What the box's rewrite chose for the prompt as it stands. None: no rewrite of these words. */
export function chosenOf(view: NodeRecord): Rewrite["chosen"] | undefined {
  const basis = view.asset?.basis
  const held = basis ? Object.values((valueIn(view, "enhanced") ?? {}) as Record<string, Rewrite>).find((rewrite) => rewrite.basis === basis) : undefined
  return held && (held.chosen ?? {})
}

export function settingsOf(view: NodeRecord, tools: Map<string, Tool>): Setting[] {
  if (!view.asset) return []
  const chosen = promptSaved(view, tools) ? chosenOf(view) : undefined
  return fieldsOf(view.asset, tools).flatMap((field): Setting[] => {
    if (!field.inferable) return []
    const value = valueIn(view, field.field)
    if (!empty(value)) return [{ field, value, by: "person" }]
    const read = chosen?.[field.field]
    if (read) return [{ field, value: read.value, by: read.said ? "words" : "rewriter", said: read.said }]
    return empty(field.usual) ? [] : [{ field, value: field.usual, by: "default" }]
  })
}
