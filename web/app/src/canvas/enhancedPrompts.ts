/**
 * Pure state and CRDT helpers for the Original <-> Enhanced prompt accordion (#4502).
 *
 * Zero DOM or React dependencies so every invariant can be unit-tested directly under Node 24.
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
    if (entry.prompt !== undefined || entry.negative_prompt !== undefined) {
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

/** Whether `entry` has a non-empty Enhanced positive prompt (which runs on Generate instead of Original). */
export function hasActiveEnhanced(entry: EnhancedEntry | undefined): boolean {
  return Boolean(entry?.prompt?.trim())
}

/** Whether `entry` holds any non-empty Enhanced positive or negative prompt text. */
export function hasAnyEnhanced(entry: EnhancedEntry | undefined): boolean {
  return Boolean(entry?.prompt?.trim() || entry?.negative_prompt?.trim())
}

/** Whether `entry` holds a non-empty Enhanced negative prompt. */
export function hasEnhancedNegative(entry: EnhancedEntry | undefined): boolean {
  return Boolean(entry?.negative_prompt?.trim())
}

/** Initial accordion view mode on mount or `(name, place, modelKey)` change. */
export function initialPromptViewMode(entry: EnhancedEntry | undefined): PromptViewMode {
  return hasActiveEnhanced(entry) ? "enhanced" : "original"
}

/**
 * Whether an open Enhanced view should reset back to Original because the CRDT entry was
 * deleted externally (Undo or remote CRDT clear). Keeps Enhanced open while streaming or
 * while focus remains inside the Enhanced editor (so auto-saving a manually emptied prompt
 * never yanks the user out mid-edit).
 */
export function shouldResetToOriginal(
  accordionEnabled: boolean,
  streaming: boolean,
  viewMode: PromptViewMode,
  savedEntry: EnhancedEntry | undefined,
  editorFocused = false,
): boolean {
  return accordionEnabled && !streaming && !editorFocused && viewMode === "enhanced" && savedEntry === undefined
}

/** Whether to show the inline fallback cue telling the user Original will run because Enhanced positive is blank. */
export function showEnhancedFallbackCue(
  viewMode: PromptViewMode,
  entry: EnhancedEntry | undefined,
  streaming: boolean,
): boolean {
  return viewMode === "enhanced" && !streaming && !hasActiveEnhanced(entry)
}

/**
 * Whether to show the subtle `"Using original prompt"` hint while viewing Original:
 * true whenever Original has non-empty text, no active Enhanced positive prompt will override it,
 * and a rewrite is not actively streaming.
 */
export function showUsingOriginalHint(
  viewMode: PromptViewMode,
  entry: EnhancedEntry | undefined,
  originalPrompt: string,
  streaming: boolean,
): boolean {
  return viewMode === "original" && !streaming && originalPrompt.trim().length > 0 && !hasActiveEnhanced(entry)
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

/**
 * Returns an updated `EnhancedMap` with `patch` merged into `modelKey`, preserving all other model keys.
 * Pass `negative_prompt: undefined` to omit/remove `negative_prompt` on that entry.
 */
export function withEnhancedEntry(
  enhancedRaw: unknown,
  modelKey: string,
  patch: { prompt?: string; negative_prompt?: string | undefined },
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
  return { ...map, [modelKey]: next }
}

/** Returns an updated `EnhancedMap` storing the finalized positive + optional negative prompt for `modelKey`. */
export function withFinalEnhancedEntry(
  enhancedRaw: unknown,
  modelKey: string,
  prompt: string,
  negativePrompt?: string | null,
): EnhancedMap {
  const map = readEnhancedMap(enhancedRaw)
  if (!modelKey) return map
  const entry: EnhancedEntry = { prompt }
  const cleanNeg = typeof negativePrompt === "string" ? negativePrompt.trim() : ""
  if (cleanNeg) entry.negative_prompt = cleanNeg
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

/** Returns the active Enhanced positive prompt when non-empty, else falls back to `original`. */
export function effectivePromptText(original: string, enhancedRaw: unknown, modelKey: string): string {
  const entry = getEnhancedEntry(enhancedRaw, modelKey)
  return hasActiveEnhanced(entry) ? (entry!.prompt as string) : original
}
