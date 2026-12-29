import { isAuxiliaryModelSlot, PRIMARY_MODEL_SLOTS, slotLeaf, stripRelease } from "./autoRoute"

export interface EnhancedEntry {
  prompt?: string | null
  negative_prompt?: string | null
  active?: boolean
  basis?: string | null
  rewriter?: string | null
  rewriter_label?: string | null
  checkpoint?: string | null
  reused?: boolean | null
  timing_ms?: number | null
  inferred_params?: Record<string, unknown> | null
}

export function readEnhancedMap(raw: unknown): Record<string, EnhancedEntry> {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {}
  return raw as Record<string, EnhancedEntry>
}

function modelRefOf(entry: unknown): string | null {
  if (typeof entry === "string") {
    const trimmed = entry.trim()
    return trimmed ? trimmed : null
  }
  if (entry && typeof entry === "object" && !Array.isArray(entry)) {
    const ref = (entry as Record<string, unknown>).ref
    if (typeof ref === "string") {
      const trimmed = ref.trim()
      return trimmed ? trimmed : null
    }
  }
  return null
}

function primaryModelRefOf(models: unknown): string | null {
  const direct = modelRefOf(models)
  if (direct) return direct
  if (!models || typeof models !== "object" || Array.isArray(models)) return null
  const entries = Object.entries(models as Record<string, unknown>)
    .map(([slot, entry]) => ({ slot, ref: modelRefOf(entry) }))
    .filter((item): item is { slot: string; ref: string } => item.ref !== null)
    .sort((a, b) => (a.slot < b.slot ? -1 : a.slot > b.slot ? 1 : 0))
  for (const preferred of PRIMARY_MODEL_SLOTS) {
    const found = entries.find((item) => slotLeaf(item.slot).toLowerCase() === preferred)
    if (found) return found.ref
  }
  return entries.find((item) => !isAuxiliaryModelSlot(item.slot))?.ref ?? null
}

export function stripKeyPrefix(raw: string): string {
  const trimmed = raw.trim()
  if (trimmed.startsWith("_/")) return trimmed.slice(2).trim()
  if (trimmed.startsWith("local/")) return trimmed.slice(6).trim()
  return trimmed
}

/** Deterministic per-model key matching Rust `crates/calcifer/src/project/format.rs::model_key`. */
export function activeEnhancedModelKey(tool: string | null | undefined, models: unknown): string | null {
  if (!tool) return null
  const plain = stripKeyPrefix(stripRelease(tool))
  if (!plain) return null
  const rawModel = primaryModelRefOf(models)
  if (rawModel) {
    const slug = stripRelease(rawModel)
    if (slug) return `${plain}@${slug}`
  }
  return plain
}

export function lookupEnhancedForModelKey(
  enhancedMap: Record<string, EnhancedEntry>,
  modelKey: string | null,
): EnhancedEntry | undefined {
  if (!modelKey) return undefined
  if (Object.prototype.hasOwnProperty.call(enhancedMap, modelKey)) {
    return enhancedMap[modelKey]
  }
  const match = Object.entries(enhancedMap).find(([k]) => stripKeyPrefix(k) === modelKey)
  return match?.[1]
}

/**
 * Selects ONLY the active model's enhanced entry (never leaking an entry written for a different
 * model such as `minimax-h3-image` after switching the card to `qwen-image-2`, `cl-1740`).
 */
export function selectActiveEnhancedEntry(
  enhancedMap: Record<string, EnhancedEntry>,
  modelKey: string | null,
  basis: string | null | undefined,
  enhancerMode: string,
): EnhancedEntry | undefined {
  if (!modelKey || !basis || enhancerMode === "off") return undefined
  const held = lookupEnhancedForModelKey(enhancedMap, modelKey)
  if (!held || held.active !== true) return undefined
  if (held.rewriter !== enhancerMode) return undefined
  // One saved without a length and sound stands for any, and one written before the megapixels were set by hand stands (`basis_holds`).
  const plus = basis.indexOf("+")
  const legacyBasis = plus > 0 ? basis.slice(0, plus) : null
  if (!held.basis || (held.basis !== basis && held.basis !== legacyBasis && held.basis !== basis.replace(/\+sized$/, ""))) return undefined
  return held
}

/** Matches `api::canonical_prompt::is_valid_custom_target` (`<org>/<pkg>/<fn>[@rel]`). */
function isCustomEnhancerTarget(raw: string): boolean {
  if (!raw || raw.length > 256 || raw.includes("..")) return false
  const at = raw.indexOf("@")
  const base = at >= 0 ? raw.slice(0, at) : raw
  const rel = at >= 0 ? raw.slice(at + 1) : null
  if (rel !== null && !/^[A-Za-z0-9._+-]+$/.test(rel)) return false
  const parts = base.split("/")
  return (
    parts.length === 3 &&
    parts.every((seg) => seg.length > 0 && !/^\.+$/.test(seg) && /^[A-Za-z0-9._-]+$/.test(seg))
  )
}

/** What rewrites a box's prompt: its own choice, as a render reads it (`EnhancerMode::parse_lenient`), else the one in Settings. */
export function enhancerModeOf(own: string, setting: string): string {
  const lower = own.toLowerCase()
  if (/^(off|raw|none)$/.test(lower)) return "off"
  if (/^(native|official)$/.test(lower)) return "official"
  if (/^(qwen-?4|auto|default|(_\/)?prompt-enhancer\/enhance)$/.test(lower)) return "qwen4"
  return isCustomEnhancerTarget(own) ? own : setting
}
