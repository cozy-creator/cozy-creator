import type { Tool, ToolField } from "../api/calcifer"
import { empty, fieldsOf, optionWord } from "./controls"
import { ratioWords } from "./ratios"
import { ratioOf, valueIn } from "./shown"
import type { NodeRecord } from "./state"

/** A setting as a person reads it: `15 s`, `4 MP`, `16:9`, `Audio: Mute`. */
export function settingWords(field: ToolField, value: unknown): string {
  if (field.type === "shape" && ratioOf(value)) return ratioWords(value as string)
  if (typeof value === "number") return `${Math.round(value * 100) / 100} ${field.unit ?? (field.field === "megapixels" ? "MP" : "")}`.trim()
  return `${field.label}: ${typeof value === "boolean" ? (value ? "on" : "off") : optionWord(field, value)}`
}

/** The settings that the rewriter read from the prompt as it stands, of those nobody set by hand: what a render sends (xs-291). */
export function chosenIn(view: NodeRecord, tools: Map<string, Tool>): { field: ToolField; value: unknown }[] {
  const basis = view.asset?.basis
  const rewrites = Object.values((valueIn(view, "enhanced") ?? {}) as Record<string, { basis?: string; inferred_params?: Record<string, unknown> }>)
  const chosen = basis && view.asset ? rewrites.find((held) => held.basis === basis)?.inferred_params : undefined
  if (!chosen || !view.asset) return []
  return fieldsOf(view.asset, tools).flatMap((field) => (field.inferable && field.field in chosen && empty(valueIn(view, field.field)) ? [{ field, value: chosen[field.field] }] : []))
}
