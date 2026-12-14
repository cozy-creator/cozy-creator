import type { ToolField } from "../api/calcifer"
import { mentionRoleOf, stripRolePrefix } from "./ranges"
import { mentionsIn, type Row, rowsIn, textsIn } from "./text"

const NUMERIC_WITH_UNIT = /^([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*([a-zA-Z°%]*)$/

function parseNumericOption(option: unknown): { value: number; suffix: string } | null {
  if (typeof option === "number") {
    return Number.isFinite(option) ? { value: option, suffix: "" } : null
  }
  if (typeof option === "string") {
    const match = NUMERIC_WITH_UNIT.exec(option.trim())
    if (!match) return null
    const value = Number(match[1])
    if (!Number.isFinite(value)) return null
    return { value, suffix: match[2].toLowerCase() }
  }
  return null
}

/** Sorts choice options ascending by numeric value when every option parses as a finite number
 *  or a leading number with the same unit suffix (e.g. `1, 4, 8, 16` or `720p, 1080p`).
 *  Preserves declared order untouched for semantic/non-numeric or mixed-unit lists. */
export function sortChoiceOptions<T>(options: readonly T[]): T[] {
  if (options.length <= 1) return [...options]
  const parsed: { option: T; value: number }[] = []
  let unit: string | null = null
  for (const option of options) {
    const one = parseNumericOption(option)
    if (!one) return [...options]
    if (unit === null) unit = one.suffix
    else if (one.suffix !== unit) return [...options]
    parsed.push({ option, value: one.value })
  }
  parsed.sort((a, b) => a.value - b.value)
  return parsed.map((entry) => entry.option)
}

function hasNonEmptyValue(value: unknown): boolean {
  if (value === undefined || value === null) return false
  if (typeof value === "string") return value.trim().length > 0
  if (Array.isArray(value)) return value.some(hasNonEmptyValue)
  if (typeof value === "object") return Object.keys(value).length > 0
  return true
}

function hasExplicitNonDefault(field: ToolField, values: Record<string, unknown>): boolean {
  const current = values[field.field]
  return current !== undefined && current !== null && current !== "" && current !== field.default
}

function promptMentions(fields: readonly ToolField[], values: Record<string, unknown>): string[] {
  const texts: string[] = []
  for (const field of fields) {
    if (field.type === "prompt") {
      texts.push(...textsIn(values[field.field]))
    } else if (field.type === "group" && field.members?.length) {
      const promptMembers = field.members.filter((member) => member.type === "prompt")
      if (!promptMembers.length) continue
      const rows: Row[] = field.list
        ? rowsIn(values[field.field])
        : typeof values[field.field] === "object" && values[field.field] !== null && !Array.isArray(values[field.field])
          ? [values[field.field] as Row]
          : []
      for (const row of rows) {
        for (const member of promptMembers) {
          texts.push(...textsIn(row[member.field]))
        }
      }
    }
  }
  return texts.flatMap(mentionsIn)
}

/** Whether a top-level tool field applies to the box's current inputs:
 *  - Img2img `strength` only applies when a base `image` slot is filled, an `<edit:...>` mention is present,
 *    or the user explicitly set a non-default value (never hides required-media upscale or control-row strength).
 *  - `reference_strength` only applies when a prompt contains at least one plain (non-`edit:`) reference
 *    mention or the user explicitly set a non-default value. */
export function isFieldRelevant(field: ToolField, fields: readonly ToolField[], values: Record<string, unknown>): boolean {
  if (field.field === "strength") {
    const hasOptionalImageSlot = fields.some((f) => f.field === "image" && f.type === "slot" && !f.required)
    const hasRequiredSlot = fields.some((f) => f.type === "slot" && Boolean(f.required))
    const hasPrompt = fields.some((f) => f.type === "prompt")
    if (hasOptionalImageSlot || (hasPrompt && !hasRequiredSlot)) {
      if (hasExplicitNonDefault(field, values)) return true
      if (hasNonEmptyValue(values.image)) return true
      return promptMentions(fields, values).some((mention) => {
        const role = mentionRoleOf(mention)
        return (role.kind === "edit" || (role.kind === "slot" && role.key === "image")) && stripRolePrefix(mention).length > 0
      })
    }
    return true
  }
  if (field.field === "reference_strength") {
    if (hasExplicitNonDefault(field, values)) return true
    return promptMentions(fields, values).some((mention) => mentionRoleOf(mention).kind === "reference")
  }
  return true
}
