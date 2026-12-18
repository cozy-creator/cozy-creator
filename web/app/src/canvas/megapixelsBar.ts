import type { ToolField } from "../api/calcifer"
import { heldBeyond, mainText, optionWord } from "./controls"
import { getEnhancedEntry, hasAnyEnhanced } from "./enhancedPrompts"
import { isFieldRelevant, sortChoiceOptions } from "./fieldOptions"
import { enhancedModelKey } from "./rewrite"

import { placingOf, sentFieldsOf, type NodeOverlay, type NodeUiState } from "./state"

export type FocusPromotionView = {
  ui: Pick<NodeUiState, "here" | "hereWords">
  overlay: NodeOverlay
  asset?: { tool?: string | null; fields?: Record<string, unknown> }
}

export type DiscreteMegapixelsSpec = {
  mode: "discrete"
  field: ToolField
  options: unknown[]
  labels: string[]
  activeIndex: number
  showTrailingUnit: boolean
  unit: string
  unsetChoice: boolean
  unsetLabel: string
}

export type ContinuousMegapixelsSpec = {
  mode: "continuous"
  field: ToolField
  held: number | undefined
  fallback: number
  shown: number
  isAuto: boolean
  min: number
  max: number
  step: number | "any"
  stepDelta: number
  unit: string
  pillLabel: string
  triggerAriaLabel: string
}

export type MegapixelsBarSpec = DiscreteMegapixelsSpec | ContinuousMegapixelsSpec

const SMALL_FIELD = (field: ToolField) =>
  field.type === "toggle" || field.type === "number" || (field.type === "choice" && !field.descriptions)

/** Formats a megapixel value cleanly without binary floating-point noise (e.g. `1.5`, `2.25`, `4`). */
export function formatMegapixelsValue(value: number): string {
  return String(Math.round(value * 100) / 100)
}

/** Whether a tool field is a non-hidden `megapixels` control eligible for promotion into the Focus model bar. */
export function isPromotedMegapixelsField(field: ToolField): boolean {
  if (field.field !== "megapixels" || field.hidden) return false
  if (field.type === "choice") return !field.descriptions && (field.options?.length ?? 0) > 0
  return field.type === "number"
}

/** Finds the promoted `megapixels` field declared by a tool, if any. */
export function megapixelsFieldOf(fields: readonly ToolField[]): ToolField | null {
  return fields.find(isPromotedMegapixelsField) ?? null
}

/** Whether `field` is promoted into the Focus model bar for the given view state.
 *  Shared by `MegapixelsBarControl` and `AssetEdit` so `megapixels` never duplicates or vanishes. */
export function shouldPromoteMegapixels(view: FocusPromotionView, field: ToolField): boolean {
  return Boolean(view.ui.here && view.ui.hereWords && !placingOf(view as never) && isPromotedMegapixelsField(field))
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
}

/** Resolves a promoted `megapixels` field and its current stored value into a discrete or continuous bar spec. */
export function resolveMegapixelsBarSpec(field: ToolField, value: unknown): MegapixelsBarSpec | null {
  if (!isPromotedMegapixelsField(field)) return null
  const unit = field.unit?.trim() || "MP"

  if (field.type === "choice") {
    const listed = field.options ?? []
    const automatic = listed.find((option) => typeof option === "string" && option.toLowerCase() === "auto")
    const held = value ?? field.default ?? (field.auto ? automatic : undefined)
    const sorted = sortChoiceOptions(listed)
    const options =
      held == null || sorted.some((option) => JSON.stringify(option) === JSON.stringify(held))
        ? sorted
        : sortChoiceOptions([...sorted, held])
    const activeIndex = options.findIndex((option) => JSON.stringify(option) === JSON.stringify(held))
    const labels = options.map((option) => optionWord(field, option))
    const unitPattern = new RegExp(`\\b${escapeRegExp(unit)}$`, "i")
    const showTrailingUnit = labels.length > 0 && !labels.every((label) => unitPattern.test(label.trim()))
    const unsetChoice = Boolean(field.auto && automatic === undefined)
    return {
      mode: "discrete",
      field,
      options,
      labels,
      activeIndex,
      showTrailingUnit,
      unit,
      unsetChoice,
      unsetLabel: field.placeholder ?? "Auto",
    }
  }

  const held = typeof value === "number" && Number.isFinite(value) ? value : undefined
  const hasExplicitDefault = typeof field.default === "number" && Number.isFinite(field.default)
  const hasMin = typeof field.min === "number" && Number.isFinite(field.min)
  const hasMax = typeof field.max === "number" && Number.isFinite(field.max)
  const min = hasMin ? (field.min as number) : 0.25
  const rawMax = hasMax ? (field.max as number) : 16
  // Owner decision (2026-12-18): all image generation/edit models default to 4 MP when unset.
  const DEFAULT_IMAGE_MEGAPIXELS = 4
  const fallback = hasExplicitDefault
    ? (field.default as number)
    : Math.min(rawMax, Math.max(min, DEFAULT_IMAGE_MEGAPIXELS))
  const shown = held ?? fallback
  const isAuto = Boolean(field.auto && held === undefined)
  const max = Math.max(rawMax, shown)
  const step: number | "any" = field.step ?? (field.integer ? 1 : "any")
  const stepDelta = typeof field.step === "number" && field.step > 0 ? field.step : field.integer ? 1 : 0.5
  const pillLabel = isAuto
    ? hasExplicitDefault || hasMin
      ? `Auto · ${formatMegapixelsValue(fallback)} ${unit}`
      : "Auto"
    : `${formatMegapixelsValue(shown)} ${unit}`

  return {
    mode: "continuous",
    field,
    held,
    fallback,
    shown,
    isAuto,
    min,
    max,
    step,
    stepDelta,
    unit,
    pillLabel,
    triggerAriaLabel: `${field.label}: ${pillLabel}`,
  }
}

/** Clamps and snaps a stepped megapixel value to the field's bounds without float drift. */
export function stepMegapixelsValue(spec: ContinuousMegapixelsSpec, current: number, direction: -1 | 1): number {
  const next = current + direction * spec.stepDelta
  const clamped = Math.min(spec.max, Math.max(spec.min, next))
  return Math.round(clamped * 1000) / 1000
}

const hasNonEmptyString = (value: unknown): boolean => typeof value === "string" && value.trim().length > 0

/**
 * Whether the standalone `negative_prompt` field below the frame should be suppressed:
 * - Always suppressed when an Enhanced entry exists for the active `modelKey` (so negative prompt is never duplicated).
 * - Also hidden by default when empty (single-box intent UX: enhancement splits into positive + negative).
 * - Preserved when a legacy box already holds a non-empty manual `negative_prompt` (current draft or persisted/sent
 *   value so backspacing to replace it never unmounts the input mid-keystroke) and has no Enhanced entry yet.
 */
export function shouldHideStandaloneNegativePrompt(
  field: ToolField,
  fields: readonly ToolField[],
  values: Record<string, unknown>,
  modelKey: string,
  persistedNegative?: unknown,
): boolean {
  if (field.field !== "negative_prompt") return false
  if (!mainText([...fields])) return false
  const entry = modelKey ? getEnhancedEntry(values.enhanced, modelKey) : undefined
  if (hasAnyEnhanced(entry)) return true
  return !hasNonEmptyString(values.negative_prompt) && !hasNonEmptyString(persistedNegative)
}

/** Computes the remaining bottom-card fields for `AssetEdit` after excluding in-frame, timeline, shape,
 *  irrelevant, Focus-bar-promoted `megapixels`, and suppressed standalone `negative_prompt` fields. */
export function partitionAssetEditFields(
  view: FocusPromotionView,
  fields: readonly ToolField[],
  inFrame: readonly ToolField[],
  values: Record<string, unknown>,
  editing: boolean,
  modelKey?: string,
) {
  const activeModelKey = modelKey ?? enhancedModelKey(view.asset?.tool, values.models) ?? ""
  const sent = sentFieldsOf(view as never)
  const persistedNegative =
    sent && "negative_prompt" in sent ? sent.negative_prompt : view.asset?.fields?.negative_prompt
  const rest = fields.filter(
    (field) =>
      !inFrame.includes(field) &&
      field.type !== "timeline" &&
      field.type !== "shape" &&
      field.field !== "face_identity" &&
      isFieldRelevant(field, fields, values) &&
      !shouldPromoteMegapixels(view, field) &&
      !shouldHideStandaloneNegativePrompt(field, fields, values, activeModelKey, persistedNegative),
  )
  const faced = editing ? rest : []
  const beyond = heldBeyond(values, [...fields])
  const folded = rest.filter((field) => !faced.includes(field))
  const expert = folded.filter((field) => field.advanced)
  const parameters = [...faced.filter(SMALL_FIELD), ...expert.filter(SMALL_FIELD)]
  const shown = faced.filter((field) => !SMALL_FIELD(field))
  const hasContent = (editing && shown.length > 0) || parameters.length > 0 || beyond.length > 0
  return { rest, faced, beyond, folded, expert, parameters, shown, hasContent }
}
