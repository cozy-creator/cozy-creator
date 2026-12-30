import type { ToolField } from "../api/calcifer"
import { optionWord } from "./controls"
import { formatMegapixelsValue, isPromotedMegapixelsField } from "./megapixelsBar"
import { ratioWords } from "./ratios"
import { ratioOf } from "./shown"

export interface TakeFact {
  key: string
  label: string
  value: string
}

const isEmpty = (value: unknown) => value === undefined || value === null || value === ""

/** What a take was set to, a line for each setting its draft shows, in the same order (cl-1927). What was left to the words says what
 *  they made of it (`inferred`). */
export function takeFacts(fields: readonly ToolField[], values: Readonly<Record<string, unknown>>, inferred: Readonly<Record<string, unknown>> = {}): TakeFact[] {
  const word = (field: ToolField, value: unknown): string => {
    if (typeof value === "boolean") return value ? "On" : "Off"
    if (field.type === "shape") return typeof value === "string" && ratioOf(value) ? ratioWords(value) : String(value)
    if (field.type === "choice" && (field.words?.[String(value)] || typeof value !== "number")) return optionWord(field, value)
    const said = typeof value === "number" ? formatMegapixelsValue(value) : String(value)
    const unit = field.unit || (isPromotedMegapixelsField(field) ? "MP" : "")
    return unit ? `${said} ${unit}` : said
  }
  const facts = fields.flatMap((field): (TakeFact & { at: number })[] => {
    if (field.hidden || !["toggle", "number", "choice", "shape"].includes(field.type)) return []
    const [set, read] = [values[field.field], inferred[field.field]]
    if (isEmpty(set) && isEmpty(read) && (field.advanced || (isEmpty(field.default) && !field.auto && !field.inferable))) return []
    const size = isPromotedMegapixelsField(field)
    const usual = field.auto || field.inferable || isEmpty(field.default) ? "Auto" : word(field, field.default)
    const value = !isEmpty(set) ? word(field, set) : !isEmpty(read) ? `Auto · ${word(field, read)}` : usual
    return [{ key: field.field, label: field.type === "shape" ? "Shape" : size ? "Size" : field.label, value, at: field.type === "shape" ? 0 : size ? 1 : 2 }]
  })
  return facts.sort((a, b) => a.at - b.at).map(({ at: _, ...fact }) => fact)
}
