/**
 * Pure state and CRDT helpers for the Original <-> Enhanced prompt accordion (#4502).
 *
 * What the box shows is what Render sends (xs-261): an Enhanced draft runs only while it is shown (`active`) and was written from
 * the box's current Original and references (`basis`). Calcifer applies the same rule (`Doc::enhanced_in_force`).
 */
import type { EnhancedEntry, EnhancedMap } from "./rewrite"

export type { EnhancedEntry, EnhancedMap } from "./rewrite"
export type PromptViewMode = "original" | "enhanced"

const isPlainObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)

/** Reads a sanitized shallow copy of a box's `fields.enhanced` map. */
export function readEnhancedMap(raw: unknown): EnhancedMap {
  if (!isPlainObject(raw)) return {}
  const out: EnhancedMap = {}
  for (const [key, value] of Object.entries(raw)) {
    if (!key || !isPlainObject(value)) continue
    const entry: EnhancedEntry = {}
    if (typeof value.prompt === "string") entry.prompt = value.prompt
    if (typeof value.negative_prompt === "string") entry.negative_prompt = value.negative_prompt
    if (value.active === true) entry.active = true
    if (typeof value.basis === "string" && value.basis) entry.basis = value.basis
    if (Array.isArray(value.beats)) {
      const beats = value.beats.filter((item): item is string => typeof item === "string")
      if (beats.length > 0) entry.beats = beats
    }
    if (typeof value.rewriter === "string" && value.rewriter) entry.rewriter = value.rewriter
    if (typeof value.rewriter_label === "string" && value.rewriter_label) entry.rewriter_label = value.rewriter_label
    if (typeof value.checkpoint === "string" && value.checkpoint) entry.checkpoint = value.checkpoint
    if (typeof value.reused === "boolean") entry.reused = value.reused
    if (typeof value.timing_ms === "number" && Number.isFinite(value.timing_ms)) entry.timing_ms = value.timing_ms
    if (value.manual === true) entry.manual = true
    if (
      entry.prompt !== undefined ||
      entry.negative_prompt !== undefined ||
      entry.active ||
      (entry.beats && entry.beats.length > 0)
    ) {
      out[key] = entry
    }
  }
  return out
}

/** Returns the saved `EnhancedEntry` for `modelKey`, if present. */
export function getEnhancedEntry(enhancedRaw: unknown, modelKey: string): EnhancedEntry | undefined {
  if (!modelKey) return undefined
  const map = readEnhancedMap(enhancedRaw)
  return map[modelKey]
}

/** Whether `entry` has a non-empty Enhanced positive prompt. */
export function hasEnhancedPrompt(entry: EnhancedEntry | undefined): boolean {
  return Boolean(entry?.prompt?.trim())
}

/** Whether the box shows `entry` instead of Original. */
export function isShownEnhanced(entry: EnhancedEntry | undefined): boolean {
  return Boolean(entry?.active)
}

/** Whether `entry` was written from another Original or other references than the box has now (`basis`, the box's). */
export function isStaleEnhanced(entry: EnhancedEntry | undefined, basis: string | null | undefined): boolean {
  return hasAnyEnhanced(entry) && (!entry?.basis || entry.basis !== basis)
}

/** Whether Render sends `entry`'s positive prompt: shown, non-empty and not stale. */
export function hasActiveEnhanced(entry: EnhancedEntry | undefined, basis: string | null | undefined): boolean {
  return isShownEnhanced(entry) && hasEnhancedPrompt(entry) && !isStaleEnhanced(entry, basis)
}

/** Whether `entry` holds any non-empty Enhanced positive or negative prompt text. */
export function hasAnyEnhanced(entry: EnhancedEntry | undefined): boolean {
  return Boolean(entry?.prompt?.trim() || entry?.negative_prompt?.trim())
}

/** Whether `entry` holds a non-empty Enhanced negative prompt. */
export function hasEnhancedNegative(entry: EnhancedEntry | undefined): boolean {
  return Boolean(entry?.negative_prompt?.trim())
}

/** The accordion's view: Enhanced while a rewrite streams or while the box shows its draft, else Original. */
export function promptViewMode(entry: EnhancedEntry | undefined, streaming: boolean): PromptViewMode {
  return streaming || isShownEnhanced(entry) ? "enhanced" : "original"
}

/** Whether to show the inline fallback cue telling the user Original will run because Enhanced positive is blank. */
export function showEnhancedFallbackCue(
  viewMode: PromptViewMode,
  entry: EnhancedEntry | undefined,
  streaming: boolean,
): boolean {
  return viewMode === "enhanced" && !streaming && !hasEnhancedPrompt(entry)
}

/** Matches `Cmd/Ctrl+Shift+E` for triggering live prompt rewrite / regenerate from inside a prompt box. */
export function isRewriteShortcut(event: {
  key: string
  metaKey: boolean
  ctrlKey: boolean
  altKey: boolean
  shiftKey: boolean
  repeat?: boolean
}): boolean {
  return (
    (event.metaKey || event.ctrlKey) &&
    event.shiftKey &&
    !event.altKey &&
    !event.repeat &&
    event.key.toLowerCase() === "e"
  )
}

/** Whether the Enhanced view should render its inline Negative prompt textarea. */
export function shouldShowEnhancedNegative(
  supportsNegative: boolean,
  entry: EnhancedEntry | undefined,
  receivedNegativeDelta: boolean,
): boolean {
  return supportsNegative || hasEnhancedNegative(entry) || receivedNegativeDelta
}

/** Whether a tool's declared fields include `negative_prompt`. */
export function toolSupportsNegativePrompt(fields: ReadonlyArray<{ field: string }>): boolean {
  return fields.some((field) => field.field === "negative_prompt")
}

export interface EnhancedEntryPatch {
  prompt?: string
  negative_prompt?: string | undefined
  active?: boolean
  basis?: string | null
  beats?: string[] | null
  rewriter?: string | null
  rewriter_label?: string | null
  checkpoint?: string | null
  reused?: boolean | null
  timing_ms?: number | null
  manual?: boolean
}

export interface EnhancedEntryFinalMeta {
  /** Whether to mark the Enhanced side active/shown (default `true` for foreground, `false` for background speculative prep). */
  active?: boolean
  beats?: string[] | null
  rewriter?: string | null
  rewriter_label?: string | null
  checkpoint?: string | null
  reused?: boolean
  timing_ms?: number
  manual?: boolean
}

/**
 * Returns an updated `EnhancedMap` with `patch` merged into `modelKey`, preserving all other model keys
 * and any existing provenance fields not overridden by `patch`.
 * Pass `negative_prompt: undefined` to omit/remove `negative_prompt` on that entry.
 */
export function withEnhancedEntry(
  enhancedRaw: unknown,
  modelKey: string,
  patch: EnhancedEntryPatch,
): EnhancedMap {
  const map = readEnhancedMap(enhancedRaw)
  if (!modelKey) return map
  const prev = map[modelKey] ?? {}
  const next: EnhancedEntry = { ...prev }
  if ("prompt" in patch) {
    if (patch.prompt === undefined) delete next.prompt
    else next.prompt = patch.prompt
  }
  if ("negative_prompt" in patch) {
    if (patch.negative_prompt === undefined) delete next.negative_prompt
    else next.negative_prompt = patch.negative_prompt
  }
  if ("active" in patch) {
    if (patch.active) next.active = true
    else delete next.active
  }
  if ("basis" in patch) {
    if (patch.basis) next.basis = patch.basis
    else delete next.basis
  }
  if ("beats" in patch) {
    if (Array.isArray(patch.beats) && patch.beats.length > 0) next.beats = [...patch.beats]
    else delete next.beats
  }
  if ("rewriter" in patch) {
    if (patch.rewriter) next.rewriter = patch.rewriter
    else delete next.rewriter
  }
  if ("rewriter_label" in patch) {
    if (patch.rewriter_label) next.rewriter_label = patch.rewriter_label
    else delete next.rewriter_label
  }
  if ("checkpoint" in patch) {
    if (patch.checkpoint) next.checkpoint = patch.checkpoint
    else delete next.checkpoint
  }
  if ("reused" in patch) {
    if (typeof patch.reused === "boolean") next.reused = patch.reused
    else delete next.reused
  }
  if ("timing_ms" in patch) {
    if (typeof patch.timing_ms === "number" && Number.isFinite(patch.timing_ms)) next.timing_ms = patch.timing_ms
    else delete next.timing_ms
  }
  if ("manual" in patch) {
    if (patch.manual) next.manual = true
    else delete next.manual
  }
  return { ...map, [modelKey]: next }
}

/** Returns an updated `EnhancedMap` storing a finished draft for `modelKey`, stamped with its basis and optional provenance. */
export function withFinalEnhancedEntry(
  enhancedRaw: unknown,
  modelKey: string,
  prompt: string,
  negativePrompt: string | null | undefined,
  basis: string | null | undefined,
  meta?: EnhancedEntryFinalMeta,
): EnhancedMap {
  const map = readEnhancedMap(enhancedRaw)
  if (!modelKey) return map
  const entry: EnhancedEntry = { prompt }
  if (meta?.active !== false) entry.active = true
  const cleanNeg = typeof negativePrompt === "string" ? negativePrompt.trim() : ""
  if (cleanNeg) entry.negative_prompt = cleanNeg
  if (basis) entry.basis = basis
  if (Array.isArray(meta?.beats) && meta.beats.length > 0) entry.beats = [...meta.beats]
  if (meta?.rewriter) entry.rewriter = meta.rewriter
  if (meta?.rewriter_label) entry.rewriter_label = meta.rewriter_label
  if (meta?.checkpoint) entry.checkpoint = meta.checkpoint
  if (typeof meta?.reused === "boolean") entry.reused = meta.reused
  if (typeof meta?.timing_ms === "number" && Number.isFinite(meta.timing_ms)) entry.timing_ms = meta.timing_ms
  if (meta?.manual) entry.manual = true
  return { ...map, [modelKey]: entry }
}

/**
 * Removes `modelKey` from `fields.enhanced`, preserving all other model keys.
 * Returns `null` when the resulting map is empty so the CRDT field is cleanly unset.
 */
export function withoutEnhancedEntry(enhancedRaw: unknown, modelKey: string): EnhancedMap | null {
  const map = readEnhancedMap(enhancedRaw)
  if (!modelKey || !(modelKey in map)) {
    return Object.keys(map).length > 0 ? map : null
  }
  const next: EnhancedMap = {}
  for (const [key, entry] of Object.entries(map)) {
    if (key !== modelKey) next[key] = entry
  }
  return Object.keys(next).length > 0 ? next : null
}

/** Collapses whitespace and truncates prompt text for collapsed accordion header previews. */
export function truncatePromptPreview(text: string | undefined, maxChars = 72): string {
  if (!text) return ""
  const collapsed = text.replace(/\s+/g, " ").trim()
  if (!collapsed) return ""
  if (collapsed.length <= maxChars) return collapsed
  return `${collapsed.slice(0, Math.max(1, maxChars - 1)).trimEnd()}…`
}

/** What Render sends: the shown, current Enhanced positive prompt, else `original`. `basis` is the box's (`Asset.basis`). */
export function effectivePromptText(
  original: string,
  enhancedRaw: unknown,
  modelKey: string,
  basis: string | null | undefined,
): string {
  const entry = getEnhancedEntry(enhancedRaw, modelKey)
  return hasActiveEnhanced(entry, basis) ? (entry!.prompt as string) : original
}
