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

function hasPromptField(fields: readonly ToolField[]): boolean {
  return fields.some(
    (field) => field.type === "prompt" || (field.type === "group" && Boolean(field.members?.length) && hasPromptField(field.members!)),
  )
}

export interface VisibilityContext {
  hasImageRefs?: boolean
  hasEditRef?: boolean
  hasRefs?: boolean
  values?: Record<string, unknown>
}

/** Evaluates a declarative `visible_when` predicate from `cozy.package/1` (`ToolField.visible_when` / `ToolModel.visible_when`). */
export function matchesVisibleWhen(predicate: string | null | undefined, ctx: VisibilityContext): boolean {
  const expr = predicate?.trim()
  if (!expr) return true
  const negated = expr.startsWith("!")
  const body = (negated ? expr.slice(1) : expr).trim()
  if (!body) return true

  let result: boolean
  const eq = body.indexOf("==")
  const neq = body.indexOf("!=")
  if (eq > 0) {
    const key = body.slice(0, eq).trim()
    const want = body.slice(eq + 2).trim()
    result = String(ctx.values?.[key] ?? "") === want
  } else if (neq > 0) {
    const key = body.slice(0, neq).trim()
    const want = body.slice(neq + 2).trim()
    result = String(ctx.values?.[key] ?? "") !== want
  } else if (body === "has_image_refs") {
    result = Boolean(ctx.hasImageRefs)
  } else if (body === "has_edit_ref") {
    result = Boolean(ctx.hasEditRef)
  } else if (body === "has_refs") {
    result = Boolean(ctx.hasRefs)
  } else if (ctx.values) {
    const val = ctx.values[body]
    result = typeof val === "boolean" ? val : hasNonEmptyValue(val)
  } else {
    result = true
  }
  return negated ? !result : result
}

/** Whether a top-level tool field applies to the box's current inputs:
 *  - Fields declared `hidden` (e.g. `prompt_upsampling` / `magic_prompt` on builtin image models)
 *    stay out of the Focus UI while remaining callable via API/CLI.
 *  - Declarative `visible_when` predicates are evaluated against current mentions and field values.
 *  - Redundant single-asset `slot` drop-boxes on prompt-bearing tools (where inline `<slot-name:asset>`
 *    mentions work) stay hidden when empty, while remaining visible on promptless tools (e.g. BiRefNet,
 *    upscalers), on plain-`words` tools without inline slot mentions, or whenever a legacy saved asset
 *    already stores an explicit non-empty value in that slot field so the user can inspect or clear it.
 *  - Img2img `denoise` only applies when a base `image` slot is filled, an `<edit:...>` mention is present,
 *    or the user explicitly set a non-default value (never hides required-media upscale `denoise` or control-row strength).
 *  - `reference_strength` only applies when a prompt contains at least one plain (non-`edit:`) reference
 *    mention or the user explicitly set a non-default value. */
export function isFieldRelevant(field: ToolField, fields: readonly ToolField[], values: Record<string, unknown>): boolean {
  if (field.hidden) return false
  if (field.visible_when) {
    const mentions = promptMentions(fields, values)
    const hasRefs = mentions.length > 0 || hasNonEmptyValue(values.image)
    const hasEditRef = mentions.some((m) => mentionRoleOf(m).kind === "edit")
    const effectiveValues: Record<string, unknown> = { ...values }
    for (const candidate of fields) {
      if (effectiveValues[candidate.field] == null && candidate.default !== undefined) {
        effectiveValues[candidate.field] = candidate.default
      }
    }
    if (!matchesVisibleWhen(field.visible_when, { hasImageRefs: hasRefs, hasEditRef, hasRefs, values: effectiveValues })) {
      return hasExplicitNonDefault(field, values)
    }
  }
  if (field.type === "slot" && !field.multiple && hasPromptField(fields)) {
    return hasNonEmptyValue(values[field.field])
  }
  if (field.field === "denoise") {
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
