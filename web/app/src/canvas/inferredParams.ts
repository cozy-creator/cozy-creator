import type { ToolField } from "../api/calcifer"
import { fieldWords, optionWord } from "./controls"

/** Compact read-only chip representing one inferred or manually overridden hidden parameter. */
export interface InferredParamChip {
  readonly key: string
  readonly label: string
  readonly title: string
}

const PARAM_ORDER: Readonly<Record<string, number>> = {
  duration_s: 0,
  duration: 1,
  aspect_ratio: 2,
  megapixels: 2,
  keep_size: 2,
  edit: 3,
  generate_audio: 4,
  hear_source_audio: 5,
  carried_frames: 6,
}

const EDIT_MODE_LABELS: Readonly<Record<string, string>> = {
  character_swap: "Character swap",
  head_swap: "Head swap",
  motion_transfer: "Motion transfer",
  previs: "Previs",
  style_transfer: "Style transfer",
  vfx_edit: "VFX edit",
}

const isPlainObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)

function formatNumber(value: number): string {
  return String(Math.round(value * 100) / 100)
}

function formatEditMode(value: string, field?: ToolField): string {
  if (field?.words?.[value]) return field.words[value]
  if (EDIT_MODE_LABELS[value]) return EDIT_MODE_LABELS[value]
  return fieldWords(value)
}

function formatParamLabel(key: string, value: unknown, field?: ToolField): string | null {
  if (value === undefined || value === null) return null
  if (typeof value === "string" && value.trim() === "") return null

  if ((key === "duration_s" || key === "duration") && typeof value === "number" && Number.isFinite(value)) {
    return `${formatNumber(value)} s`
  }
  if (key === "generate_audio" && typeof value === "boolean") {
    return value ? "Audio on" : "Audio off"
  }
  if (key === "hear_source_audio" && typeof value === "boolean") {
    return value ? "Source audio" : "Source audio off"
  }
  if (key === "carried_frames" && typeof value === "number" && Number.isFinite(value)) {
    return `${formatNumber(value)} carried frames`
  }
  if (key === "edit" && typeof value === "string") {
    return formatEditMode(value.trim(), field)
  }
  if (key === "aspect_ratio" && typeof value === "string") {
    return value.trim()
  }
  if (key === "megapixels" && typeof value === "number") {
    // 3840 × 2160 are 7.91, which everybody calls 8.
    return `${Math.abs(value - Math.round(value)) < 0.1 ? Math.round(value) : formatNumber(value)} MP`
  }
  if (key === "keep_size" && typeof value === "boolean") {
    return value ? "Same size as the original" : "Another size than the original"
  }

  const name = field?.label ?? fieldWords(key)
  if (typeof value === "boolean") {
    return `${name} ${value ? "on" : "off"}`
  }
  if (typeof value === "number" && Number.isFinite(value)) {
    return field?.unit ? `${formatNumber(value)} ${field.unit}` : `${name}: ${formatNumber(value)}`
  }
  if (typeof value === "string") {
    const trimmed = value.trim()
    if (field?.words?.[trimmed]) return optionWord(field, trimmed)
    if (field?.type === "choice") return fieldWords(trimmed)
    return `${name}: ${trimmed}`
  }
  return `${name}: ${JSON.stringify(value)}`
}

function compareParamKeys(a: string, b: string): number {
  const rankA = PARAM_ORDER[a] ?? 100
  const rankB = PARAM_ORDER[b] ?? 100
  if (rankA !== rankB) return rankA - rankB
  return a < b ? -1 : a > b ? 1 : 0
}

/** Whether `field` is hidden from Focus parameter controls and eligible for Qwen-4 auto inference. */
export function isHiddenInferableField(field: ToolField): boolean {
  return Boolean(field.hidden && field.inferable)
}

const LENGTH = /^duration(_s)?$/

/** What the box, else its tool, has for a hidden field that Qwen4 chooses otherwise; undefined for a field it doesn't have. */
function unwritten(fields: readonly ToolField[], values: Readonly<Record<string, unknown>>, name: string): unknown {
  const field = fields.find((field) => field.field === name)
  return field && isHiddenInferableField(field) ? (values[name] ?? field.default) : undefined
}

/** What a prompt sent as it's written is made with, as nobody reads a length or a sound out of it: "5 s long, with sound" (cl-1844). Empty where
 *  the tool hides nothing. */
export function madeAsWritten(fields: readonly ToolField[], values: Readonly<Record<string, unknown>>): string {
  const of = (name: string) => unwritten(fields, values, name)
  // Shots on a timeline have lengths of their own.
  const [length, kind, sound, source] = [values.video_timeline ? undefined : of("duration_s") ?? of("duration"), of("edit"), of("generate_audio"), of("hear_source_audio")]
  return [
    typeof kind === "string" ? formatEditMode(kind) : "",
    typeof length === "number" ? `${formatNumber(length)} s long` : "",
    typeof sound !== "boolean" ? "" : sound ? "with sound" : source ? "with the source's sound" : "without sound",
  ].filter(Boolean).join(", ")
}

/** How long a video is asked to be, and by whom: set on its line, read out of its words (`chosen`), or its tool's own where nobody reads
 *  them (`asWritten`). None: they aren't read yet. */
export function lengthAsked(fields: readonly ToolField[], values: Readonly<Record<string, unknown>>, chosen: unknown, asWritten: boolean): { field: ToolField; seconds?: number; by?: "set" | "words" | "tool" } | undefined {
  const field = fields.find((held) => LENGTH.test(held.field) && held.type === "number")
  if (!field) return undefined
  const { [field.field]: set } = values
  if (typeof set === "number") return { field, seconds: set, by: "set" }
  // An edit is as long as its clip.
  if (field.hidden && !isHiddenInferableField(field)) return undefined
  const read = isPlainObject(chosen) ? chosen[field.field] : undefined
  if (typeof read === "number" && !asWritten) return { field, seconds: read, by: "words" }
  return typeof field.default === "number" && (asWritten || !isHiddenInferableField(field)) ? { field, seconds: field.default, by: "tool" } : { field }
}

/** Whether `name` is a video's length, which its line in Focus has. */
export const isLength = (name: string) => LENGTH.test(name)

/** The length in seconds that the box's time is reckoned for while Qwen4 hasn't chosen one; undefined once it has, or somebody else did. */
export function lengthNotChosen(fields: readonly ToolField[], values: Readonly<Record<string, unknown>>, chosen: unknown): number | undefined {
  const name = fields.find((field) => LENGTH.test(field.field) && isHiddenInferableField(field))?.field
  if (!name || values.video_timeline || typeof values[name] === "number" || (isPlainObject(chosen) && typeof chosen[name] === "number")) return undefined
  const length = unwritten(fields, values, name)
  return typeof length === "number" ? length : undefined
}

/**
 * Formats an `inferred_params` map (`EnhancedPrompt.inferred_params` or `Version.inferred_params`)
 * into compact read-only display chips (e.g. `10 s`, `Audio on`, `Audio off`, `Source audio`).
 */
export function formatInferredParamChips(
  params: unknown,
  fields?: readonly ToolField[],
): InferredParamChip[] {
  if (!isPlainObject(params)) return []
  const byName = new Map<string, ToolField>()
  for (const field of fields ?? []) byName.set(field.field, field)

  const keys = Object.keys(params).sort(compareParamKeys)
  const hasGenerateAudio = typeof params.generate_audio === "boolean"
  const chips: InferredParamChip[] = []

  for (const key of keys) {
    const value = params[key]
    if (value === undefined || value === null) continue
    const field = byName.get(key)
    // As large as the original says it all.
    if (key === "megapixels" && params.keep_size === true) continue
    // On tools where source audio defaults to off (e.g. minimax-h3/generate), omit redundant
    // `hear_source_audio: false` when `generate_audio` already conveys the audio state.
    if (key === "hear_source_audio" && value === false && field?.default !== true && hasGenerateAudio) {
      continue
    }
    const label = formatParamLabel(key, value, field)
    if (!label) continue
    const fieldName = field?.label ?? fieldWords(key)
    chips.push({
      key,
      label,
      title: `${fieldName}: ${String(value)}`,
    })
  }
  return chips
}

/**
 * Finds non-null draft values currently stored on hidden-inferable fields so `AssetEdit`
 * can surface a single compact read-only escape-hatch pill (`Manual overrides: ... [Reset to Auto]`)
 * without exposing manual toggles (`cl-1844` §5.4).
 */
export function collectHiddenInferableOverrides(
  fields: readonly ToolField[],
  values: Readonly<Record<string, unknown>>,
): InferredParamChip[] {
  // A length that was set counts where nobody chooses one, too: an edit is as long as its clip otherwise.
  const hiddenInferable = fields
    .filter((field) => isHiddenInferableField(field) || (field.hidden && LENGTH.test(field.field)))
    .sort((a, b) => compareParamKeys(a.field, b.field))
  const overrides: InferredParamChip[] = []
  for (const field of hiddenInferable) {
    const value = values[field.field]
    if (value === undefined || value === null || (typeof value === "string" && value.trim() === "")) {
      continue
    }
    const label = formatParamLabel(field.field, value, field)
    if (!label) continue
    overrides.push({
      key: field.field,
      label,
      title: `${field.label}: ${String(value)}`,
    })
  }
  return overrides
}
