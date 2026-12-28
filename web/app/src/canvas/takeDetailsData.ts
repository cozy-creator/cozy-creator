/**
 * Pure provenance extraction for Focus mode's Take Details bar and inspector (cl-1411, cl-1629).
 *
 * Reads a landed take snapshot from `GET /v1/projects/{id}/nodes?names=<name>.<version>&full=true`
 * and extracts what actually generated that take:
 * - resolved model (including Auto-routed tool/checkpoint overrides)
 * - attached LoRA(s) with strength when present
 * - original prompt (primary prompt field)
 * - enhanced prompt + rewriter label (from `fields.enhanced[model_key]` when distinct from original)
 * - negative prompt (when set)
 * - client-specified seed (ONLY from `fields.seed`, never auto-generated `take.seed`)
 * Returns `null` for imported takes or takes with no generation metadata.
 */
import type { Asset, AutoRouteProvenance, Tool, ToolModel } from "../api/calcifer"
import type { NodeTakeSnapshot } from "../api/client"
import {
  isAutoTool,
  isAuxiliaryModelSlot,
  lookupTool,
  PRIMARY_MODEL_SLOTS,
  resolvePrimaryModelSlot,
  resolveToolLabel,
  slotLeaf,
  stripRelease,
} from "./autoRoute"
import { formatInferredParamChips, type InferredParamChip } from "./inferredParams"

export interface TakeLoraDetail {
  ref: string
  label: string
  strength?: number
}

export interface TakeModelDetail {
  toolLabel: string
  toolId: string
  routedViaAuto: boolean
  checkpoint: { ref: string; label: string } | null
  extraModels: Array<{ slot: string; ref: string; label: string }>
}

export interface TakeEnhancedPromptDetail {
  text: string
  rewriterLabel: string | null
}

export interface TakeDetailsData {
  model: TakeModelDetail | null
  loras: TakeLoraDetail[]
  originalPrompt: string | null
  enhancedPrompt: TakeEnhancedPromptDetail | null
  negativePrompt: string | null
  seed: string | null
  selectedReferences: string[]
  omittedReferences: string[]
  routed: AutoRouteProvenance | null
  inferredParams: InferredParamChip[]
}

const isPlainObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)

const PRIMARY_PROMPT_KEYS = ["prompt", "text", "caption"] as const
const NEGATIVE_FIELD = /^neg(ative)?(_|$)/i

/** Whether a focused take can plausibly have generation details (hides the pill on pure imported assets). */
export function canHaveTakeDetails(
  asset: Pick<Asset, "tool" | "timeline" | "prefixes"> | undefined,
  versionNumber: number | undefined,
): boolean {
  if (!asset || asset.timeline || versionNumber === undefined) return false
  const prefix = asset.prefixes?.find((held) => held.number === versionNumber)
  return Boolean(asset.tool || prefix?.run != null || prefix?.failure != null)
}

/**
 * Keeps the previously loaded take snapshot as placeholder data ONLY when switching takes
 * on the same `(projectId, servedName)` node (cl-1429). Prevents Focus mode's ~220px left
 * References column from collapsing and jerking the image horizontally while the newly
 * selected take fetches, without ever bleeding references across two different nodes.
 */
export function sameNodeTakePlaceholder<T>(
  projectId: string | null | undefined,
  servedName: string,
  previousData: T | undefined,
  previousQueryKey: readonly unknown[] | undefined,
): T | undefined {
  if (previousData === undefined || !previousQueryKey) return undefined
  if (
    previousQueryKey[0] === "node-take-details" &&
    previousQueryKey[1] === projectId &&
    previousQueryKey[2] === servedName
  ) {
    return previousData
  }
  return undefined
}

/** Human-friendly label for a model or LoRA ref (strips `@release` and leading `_/`). */
export function formatModelRefLabel(ref: string): string {
  const withoutRelease = stripRelease(ref)
  const clean = withoutRelease.startsWith("_/") ? withoutRelease.slice(2) : withoutRelease
  const parts = clean.split("/").filter(Boolean)
  if (parts.length > 1) {
    return `${parts.at(-2)} / ${parts.at(-1)}`
  }
  return parts[0] ?? clean
}

function takeKind(take: NodeTakeSnapshot, fields: Record<string, unknown>): string {
  if (typeof fields.node_kind === "string" && fields.node_kind.trim()) return fields.node_kind.trim()
  if (take.fps != null) return "video"
  if (take.duration_ms != null && take.width == null) return "audio"
  return "image"
}

function toolSlots(tool: Tool | undefined): ToolModel[] {
  if (!tool) return []
  return tool.models?.length ? tool.models : tool.model ? [tool.model] : []
}

function isSameDefaultRef(ref: string, declaredDefault?: string | null): boolean {
  if (!declaredDefault) return false
  if (ref === declaredDefault) return true
  return !ref.includes("@") && ref === declaredDefault.split("@")[0]
}

function parseLoraEntries(raw: unknown, out: TakeLoraDetail[]): void {
  if (!Array.isArray(raw)) return
  for (const item of raw) {
    if (typeof item === "string") {
      const ref = item.trim()
      if (ref) out.push({ ref, label: formatModelRefLabel(ref) })
      continue
    }
    if (!isPlainObject(item)) continue
    const rawRef = typeof item.ref === "string" ? item.ref : typeof item.model === "string" ? item.model : ""
    const ref = rawRef.trim()
    if (!ref) continue
    const strength =
      typeof item.strength === "number" && Number.isFinite(item.strength) ? item.strength : undefined
    out.push({
      ref,
      label: formatModelRefLabel(ref),
      ...(strength !== undefined ? { strength } : {}),
    })
  }
}

function dedupeLoras(entries: TakeLoraDetail[]): TakeLoraDetail[] {
  const byKey = new Map<string, TakeLoraDetail>()
  for (const entry of entries) {
    const key = stripRelease(entry.ref).toLowerCase()
    const existing = byKey.get(key)
    if (!existing) {
      byKey.set(key, entry)
    } else if (existing.strength === undefined && entry.strength !== undefined) {
      byKey.set(key, entry)
    }
  }
  return [...byKey.values()]
}

function extractModelAndLoras(
  take: NodeTakeSnapshot,
  fields: Record<string, unknown>,
  tools?: Map<string, Tool> | ReadonlyArray<Tool>,
): { model: TakeModelDetail | null; loras: TakeLoraDetail[] } {
  const loras: TakeLoraDetail[] = []
  const routed = take.routed ?? null

  if (routed?.tool?.trim()) {
    const toolId = routed.tool.trim()
    const checkpointRef = routed.checkpoint?.trim() || null
    for (const lora of routed.loras ?? []) {
      const ref = typeof lora?.model === "string" ? lora.model.trim() : ""
      if (!ref) continue
      const strength =
        typeof lora.strength === "number" && Number.isFinite(lora.strength) ? lora.strength : undefined
      loras.push({
        ref,
        label: formatModelRefLabel(ref),
        ...(strength !== undefined ? { strength } : {}),
      })
    }
    // Also collect any LoRAs present in authoring fields as fallback if routed.loras was empty.
    if (loras.length === 0) {
      if (isPlainObject(fields.models)) {
        for (const entry of Object.values(fields.models)) {
          if (isPlainObject(entry)) parseLoraEntries(entry.lora, loras)
        }
      }
      parseLoraEntries(fields.lora, loras)
      parseLoraEntries(fields.loras, loras)
    }
    return {
      model: {
        toolLabel: resolveToolLabel(toolId, tools),
        toolId,
        routedViaAuto: true,
        checkpoint: checkpointRef ? { ref: checkpointRef, label: formatModelRefLabel(checkpointRef) } : null,
        extraModels: [],
      },
      loras: dedupeLoras(loras),
    }
  }

  const rawToolId = take.tool?.trim() || ""
  const toolObj = lookupTool(tools, rawToolId, takeKind(take, fields))
  const slots = toolSlots(toolObj)
  const slotByLeaf = new Map<string, ToolModel>()
  for (const slot of slots) {
    slotByLeaf.set(slot.slot, slot)
    slotByLeaf.set(slotLeaf(slot.slot), slot)
  }
  const primarySlot = resolvePrimaryModelSlot(toolObj)

  let checkpoint: { ref: string; label: string } | null = null
  const extraModels: Array<{ slot: string; ref: string; label: string }> = []

  if (isPlainObject(fields.models)) {
    for (const [slotName, value] of Object.entries(fields.models)) {
      const leaf = slotLeaf(slotName)
      const declared = slotByLeaf.get(slotName) ?? slotByLeaf.get(leaf)
      if (typeof value === "string") {
        const ref = value.trim()
        if (!ref) continue
        if (declared?.kind === "lora") {
          loras.push({ ref, label: formatModelRefLabel(ref) })
        } else if (!isSameDefaultRef(ref, declared?.default)) {
          const item = { ref, label: formatModelRefLabel(ref) }
          if (!checkpoint && (leaf === primarySlot || !isAuxiliaryModelSlot(leaf))) {
            checkpoint = item
          } else {
            extraModels.push({ slot: leaf, ...item })
          }
        }
        continue
      }
      if (!isPlainObject(value)) continue
      parseLoraEntries(value.lora, loras)
      const ref = typeof value.ref === "string" ? value.ref.trim() : ""
      if (!ref) continue
      if (declared?.kind === "lora") {
        const strength =
          typeof value.strength === "number" && Number.isFinite(value.strength) ? value.strength : undefined
        loras.push({
          ref,
          label: formatModelRefLabel(ref),
          ...(strength !== undefined ? { strength } : {}),
        })
      } else if (!isSameDefaultRef(ref, declared?.default)) {
        const item = { ref, label: formatModelRefLabel(ref) }
        if (!checkpoint && (leaf === primarySlot || !isAuxiliaryModelSlot(leaf))) {
          checkpoint = item
        } else {
          extraModels.push({ slot: leaf, ...item })
        }
      }
    }
  }

  parseLoraEntries(fields.lora, loras)
  parseLoraEntries(fields.loras, loras)

  const model: TakeModelDetail | null = rawToolId
    ? {
        toolLabel: resolveToolLabel(rawToolId, tools),
        toolId: rawToolId,
        routedViaAuto: isAutoTool(rawToolId),
        checkpoint,
        extraModels,
      }
    : checkpoint
      ? {
          toolLabel: checkpoint.label,
          toolId: checkpoint.ref,
          routedViaAuto: false,
          checkpoint: null,
          extraModels,
        }
      : null

  return { model, loras: dedupeLoras(loras) }
}

function extractOriginalPrompt(
  fields: Record<string, unknown>,
  toolObj: Tool | undefined,
): string | null {
  // 1. Check the tool's declared primary text/prompt field first.
  if (toolObj?.fields?.length) {
    const primary =
      toolObj.fields.find((field) => field.type === "prompt" && !NEGATIVE_FIELD.test(field.field)) ??
      toolObj.fields.find((field) => field.type === "words" && !NEGATIVE_FIELD.test(field.field))
    if (primary) {
      const value = fields[primary.field]
      if (typeof value === "string" && value.trim()) return value.trim()
    }
  }

  // 2. Fallback to standard prompt field names.
  for (const key of PRIMARY_PROMPT_KEYS) {
    const value = fields[key]
    if (typeof value === "string" && value.trim()) return value.trim()
  }

  return null
}

function extractNegativePrompt(fields: Record<string, unknown>): string | null {
  const value = fields.negative_prompt
  return typeof value === "string" && value.trim() ? value.trim() : null
}

function stripToolPrefix(raw: string): string {
  const trimmed = raw.trim()
  if (trimmed.startsWith("_/")) return trimmed.slice(2).trim()
  if (trimmed.startsWith("local/")) return trimmed.slice(6).trim()
  return trimmed
}

function normalizeEnhancedKey(raw: string): string {
  return stripToolPrefix(raw).toLowerCase()
}

function normalizeToolIdForEnhanced(raw?: string | null): string {
  if (typeof raw !== "string") return ""
  return normalizeEnhancedKey(stripRelease(raw))
}

function matchesToolKey(normKey: string, normTool: string): boolean {
  if (!normTool) return false
  return normKey === normTool || normKey.startsWith(`${normTool}@`)
}

function formatRewriterLabel(entry: Record<string, unknown>): string | null {
  const explicit = typeof entry.rewriter_label === "string" ? entry.rewriter_label.trim() : ""
  if (explicit) return explicit
  const raw = typeof entry.rewriter === "string" ? entry.rewriter.trim() : ""
  if (!raw) return null
  const withoutRelease = stripRelease(raw)
  const lower = withoutRelease.toLowerCase()
  if (
    lower === "qwen4" ||
    lower === "qwen-4" ||
    lower === "auto" ||
    lower === "default" ||
    lower === "_/prompt-enhancer/enhance" ||
    lower === "prompt-enhancer/enhance"
  ) {
    return "Qwen-4"
  }
  if (lower === "official" || lower === "native") {
    return "Official"
  }
  if (lower === "off" || lower === "raw" || lower === "none") {
    return null
  }
  const clean = stripToolPrefix(withoutRelease)
  return clean || null
}

function extractPrimaryModelRefFromFields(fields: Record<string, unknown>): string | null {
  if (!isPlainObject(fields.models)) return null
  const entries = Object.entries(fields.models)
    .map(([slot, value]) => {
      const ref =
        typeof value === "string"
          ? value.trim()
          : isPlainObject(value) && typeof value.ref === "string"
            ? value.ref.trim()
            : ""
      return { slot: slotLeaf(slot), ref }
    })
    .filter((item) => item.ref.length > 0 && !isAuxiliaryModelSlot(item.slot))
    .sort((a, b) => a.slot.localeCompare(b.slot))
  for (const preferred of PRIMARY_MODEL_SLOTS) {
    const found = entries.find((item) => item.slot.toLowerCase() === preferred)
    if (found) return found.ref
  }
  return entries[0]?.ref ?? null
}

function normalizeStringList(raw: unknown): string[] {
  if (!Array.isArray(raw)) return []
  const out: string[] = []
  const seen = new Set<string>()
  for (const item of raw) {
    if (typeof item !== "string") continue
    const trimmed = item.trim()
    const key = trimmed.toLowerCase()
    if (trimmed && !seen.has(key)) {
      seen.add(key)
      out.push(trimmed)
    }
  }
  return out
}

function selectMatchedEnhancedEntry(
  take: NodeTakeSnapshot,
  fields: Record<string, unknown>,
  effectiveToolId?: string | null,
): { entry: Record<string, unknown>; text: string } | null {
  if (typeof fields.rewriter === "string" && /^(off|raw|none)$/i.test(fields.rewriter.trim())) {
    return null
  }
  const rawEnhanced = fields.enhanced
  if (!isPlainObject(rawEnhanced)) return null

  const candidates: Array<{
    normKey: string
    entry: Record<string, unknown>
    text: string
    active: boolean
  }> = []

  for (const [key, value] of Object.entries(rawEnhanced)) {
    if (!isPlainObject(value) || value.active === false) continue
    const text = typeof value.prompt === "string" ? value.prompt.trim() : ""
    if (!text) continue
    candidates.push({
      normKey: normalizeEnhancedKey(key),
      entry: value,
      text,
      active: value.active === true,
    })
  }

  if (candidates.length === 0) return null

  const normTool = normalizeToolIdForEnhanced(effectiveToolId ?? take.routed?.tool ?? take.tool)
  const rawCheckpoint = take.routed?.checkpoint?.trim() || extractPrimaryModelRefFromFields(fields) || ""
  const normCheckpoint = rawCheckpoint ? stripRelease(rawCheckpoint).trim().toLowerCase() : ""
  const plainCheckpoint = normCheckpoint ? normalizeEnhancedKey(normCheckpoint) : ""

  let selected: (typeof candidates)[number] | undefined

  if (normTool) {
    // 1. When the take's concrete tool is known, strictly match that tool only (never cross-contaminate across models).
    const toolMatches = candidates.filter((candidate) => matchesToolKey(candidate.normKey, normTool))
    if (toolMatches.length === 0) return null

    if (normCheckpoint) {
      // With a known checkpoint, accept only the exact checkpoint key or bare tool key (never a different @checkpoint).
      const checkpointKeys = new Set([
        `${normTool}@${normCheckpoint}`,
        `${normTool}@${plainCheckpoint}`,
      ])
      selected =
        toolMatches.find((candidate) => candidate.active && checkpointKeys.has(candidate.normKey)) ??
        toolMatches.find((candidate) => checkpointKeys.has(candidate.normKey)) ??
        toolMatches.find((candidate) => candidate.active && candidate.normKey === normTool) ??
        toolMatches.find((candidate) => candidate.normKey === normTool)
    } else {
      // Without a checkpoint override, strictly prefer exact `<tool>` over `<tool>@<checkpoint>`.
      selected =
        toolMatches.find((candidate) => candidate.active && candidate.normKey === normTool) ??
        toolMatches.find((candidate) => candidate.normKey === normTool) ??
        toolMatches.find((candidate) => candidate.active) ??
        (toolMatches.length === 1 ? toolMatches[0] : undefined)
    }
  } else {
    // 2. Only when tool provenance is absent: fall back to an active entry, else sole non-empty entry.
    selected = candidates.find((candidate) => candidate.active)
    if (!selected && candidates.length === 1) {
      selected = candidates[0]
    }
  }

  return selected ? { entry: selected.entry, text: selected.text } : null
}

/**
 * Extracts the enhanced prompt provenance entry that actually generated `take` from `fields.enhanced`.
 * Returns `null` when absent, explicitly disabled (`fields.rewriter` is off/raw/none), empty,
 * or identical (trimmed) to `originalPrompt`.
 */
export function extractEnhancedPrompt(
  take: NodeTakeSnapshot,
  fields: Record<string, unknown>,
  effectiveToolId?: string | null,
  originalPrompt?: string | null,
): TakeEnhancedPromptDetail | null {
  const selected = selectMatchedEnhancedEntry(take, fields, effectiveToolId)
  if (!selected) return null

  const trimmedOriginal = originalPrompt?.trim() ?? ""
  if (trimmedOriginal && selected.text === trimmedOriginal) {
    return null
  }

  return {
    text: selected.text,
    rewriterLabel: formatRewriterLabel(selected.entry),
  }
}

/**
 * Extracts ONLY a client-specified seed from `take.fields.seed`.
 * Never reads `take.seed`, which Calcifer populates with an auto-generated random seed when the user left Seed unset.
 */
function extractClientSeed(fields: Record<string, unknown>): string | null {
  const raw = fields.seed
  if (typeof raw === "number" && Number.isFinite(raw)) {
    return String(Math.trunc(raw))
  }
  if (typeof raw === "string") {
    const trimmed = raw.trim()
    if (/^\d+$/.test(trimmed)) return trimmed
  }
  return null
}

/**
 * Extracts structured Take Details from a `NodeTakeSnapshot`.
 * Returns `null` for imported takes or takes without any displayable generation provenance.
 */
export function extractTakeDetails(
  take: NodeTakeSnapshot | null | undefined,
  tools?: Map<string, Tool> | ReadonlyArray<Tool>,
): TakeDetailsData | null {
  if (!take || take.origin === "imported") return null
  const fields = isPlainObject(take.fields) ? take.fields : {}
  const effectiveToolId = take.routed?.tool ?? take.tool
  const toolObj = lookupTool(tools, effectiveToolId, takeKind(take, fields))
  const { model, loras } = extractModelAndLoras(take, fields, tools)
  const originalPrompt = extractOriginalPrompt(fields, toolObj)
  const matchedEnhanced = selectMatchedEnhancedEntry(take, fields, effectiveToolId)
  const enhancedPrompt = extractEnhancedPrompt(take, fields, effectiveToolId, originalPrompt)
  const negativePrompt = extractNegativePrompt(fields)
  const seed = extractClientSeed(fields)
  const inferredParams = formatInferredParamChips(take.inferred_params, toolObj?.fields)
  const takeSelected = normalizeStringList(take.selected_references)
  const takeOmitted = normalizeStringList(take.omitted_references)
  const hasTakeRefRecord = takeSelected.length > 0 || takeOmitted.length > 0
  const selectedReferences = hasTakeRefRecord
    ? takeSelected
    : normalizeStringList(matchedEnhanced?.entry.selected_references)
  const omittedReferences = hasTakeRefRecord
    ? takeOmitted
    : normalizeStringList(matchedEnhanced?.entry.omitted_references)

  if (
    !model &&
    loras.length === 0 &&
    !originalPrompt &&
    !enhancedPrompt &&
    !negativePrompt &&
    !seed &&
    inferredParams.length === 0 &&
    selectedReferences.length === 0 &&
    omittedReferences.length === 0
  ) {
    return null
  }

  return {
    model,
    loras,
    originalPrompt,
    enhancedPrompt,
    negativePrompt,
    seed,
    selectedReferences,
    omittedReferences,
    routed: take.routed ?? null,
    inferredParams,
  }
}
