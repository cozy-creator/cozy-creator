/**
 * Pure provenance extraction for Focus mode's expandable Take Details inspector (cl-1411).
 *
 * Reads a landed take snapshot from `GET /v1/projects/{id}/nodes?names=<name>.<version>&full=true`
 * and extracts what actually generated that take:
 * - resolved model (including Auto-routed tool/checkpoint overrides)
 * - attached LoRA(s) with strength when present
 * - original prompt (primary prompt field or beat descriptions)
 * - enhanced prompt (ONLY when active/used for that take)
 * - client-specified seed (ONLY from `fields.seed`, never auto-generated `take.seed`)
 * Returns `null` for imported takes or takes with no generation metadata.
 */
import type { Asset, AutoRouteProvenance, Tool, ToolModel } from "../api/calcifer"
import type { NodeTakeSnapshot } from "../api/client"
import {
  isAutoTool,
  isAuxiliaryModelSlot,
  resolvePrimaryModelSlot,
  resolveToolLabel,
  shortModelName,
  slotLeaf,
  stripRelease,
} from "./autoRoute"
import { readEnhancedMap } from "./enhancedPrompts"
import { DEFAULT_REWRITER_LABEL, enhancedModelKey, resolveEnhancementChoice } from "./rewrite"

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

export interface TakeEnhancedDetail {
  prompt: string
  negativePrompt: string | null
  label: string | null
}

export interface TakeDetailsData {
  model: TakeModelDetail | null
  loras: TakeLoraDetail[]
  originalPrompt: string | null
  enhancedPrompt: TakeEnhancedDetail | null
  seed: string | null
  routed: AutoRouteProvenance | null
}

const isPlainObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)

const PRIMARY_PROMPT_KEYS = ["prompt", "text", "instructions", "caption"] as const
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

function canonicalTool(toolId: string): string {
  const plain = stripRelease(toolId)
  if (plain.startsWith("_/")) return plain.slice(2)
  if (plain.startsWith("local/")) return plain.slice(6)
  return plain
}

function lookupTool(
  toolId: string | null | undefined,
  tools?: Map<string, Tool> | ReadonlyArray<Tool>,
): Tool | undefined {
  if (!toolId || !tools) return undefined
  const trimmed = toolId.trim()
  if (!trimmed) return undefined
  const list = tools instanceof Map ? [...tools.values()] : tools
  if (tools instanceof Map) {
    const exact = tools.get(trimmed)
    if (exact) return exact
  }
  const want = canonicalTool(trimmed).toLowerCase()
  return list.find((tool) => {
    const id = canonicalTool(tool.id).toLowerCase()
    const fn = canonicalTool(tool.function).toLowerCase()
    const pkg = canonicalTool(tool.package).toLowerCase()
    return id === want || fn === want || (pkg && `${pkg}/${tool.name}`.toLowerCase() === want)
  })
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
  const toolObj = lookupTool(rawToolId, tools)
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

  // 3. Multi-beat video prompts (e.g. MiniMax-H3 `beats: [{ description, ... }]`).
  if (Array.isArray(fields.beats)) {
    const beatTexts: string[] = []
    for (const beat of fields.beats) {
      if (!isPlainObject(beat)) continue
      const text =
        typeof beat.description === "string"
          ? beat.description.trim()
          : typeof beat.prompt === "string"
            ? beat.prompt.trim()
            : ""
      if (text) beatTexts.push(text)
    }
    if (beatTexts.length === 1) return beatTexts[0]
    if (beatTexts.length > 1) {
      return beatTexts.map((text, index) => `Beat ${index + 1}: ${text}`).join("\n")
    }
  }

  return null
}

function extractEnhancedPrompt(
  take: NodeTakeSnapshot,
  fields: Record<string, unknown>,
  toolObj: Tool | undefined,
  originalPrompt: string | null,
): TakeEnhancedDetail | null {
  // Auto-routed take: router compiled the enhanced prompt into `take.routed.prompt`.
  if (take.routed) {
    const routedPrompt = typeof take.routed.prompt === "string" ? take.routed.prompt.trim() : ""
    const routedNeg = typeof take.routed.negative_prompt === "string" ? take.routed.negative_prompt.trim() : ""
    if (!routedPrompt && !routedNeg) return null
    // If Auto kept the exact same prompt verbatim without a negative prompt, don't duplicate Original
    // (still check `fields.enhanced` below in case the user explicitly clicked Enhance on Auto).
    if (!(routedPrompt && originalPrompt && routedPrompt === originalPrompt && !routedNeg)) {
      const routerLabel = take.routed.router_model?.trim()
        ? shortModelName(take.routed.router_model.trim())
        : "Auto"
      return {
        prompt: routedPrompt,
        negativePrompt: routedNeg || null,
        label: routerLabel,
      }
    }
  }

  // Explicit tool: check `fields.enhanced[modelKey]` ONLY when `active === true` and non-empty.
  const modelKey = enhancedModelKey(take.tool, fields.models)
  if (!modelKey) return null
  const map = readEnhancedMap(fields.enhanced)
  const entry = map[modelKey]
  if (!entry || entry.active !== true) return null
  const prompt = entry.prompt?.trim() ?? ""
  if (!prompt) return null

  const negativePrompt = entry.negative_prompt?.trim() || null
  let label: string = entry.rewriter_label?.trim() || ""
  if (!label) {
    const choice = resolveEnhancementChoice(fields.rewriter, toolObj)
    label = choice.mode !== "off" ? choice.label : DEFAULT_REWRITER_LABEL
    if (typeof fields.rewriter === "string") {
      const raw = fields.rewriter.trim()
      const lower = raw.toLowerCase()
      if (
        raw &&
        lower !== "default" &&
        lower !== "auto" &&
        lower !== "native" &&
        lower !== "qwen4" &&
        lower !== "qwen-4" &&
        lower !== "off" &&
        lower !== "raw" &&
        lower !== "none" &&
        (!toolObj?.native_rewriter || lower !== toolObj.native_rewriter.id.toLowerCase())
      ) {
        label = raw.replace(/[_-]+/g, " ").replace(/\b\w/g, (ch) => ch.toUpperCase())
      }
    }
  }

  return { prompt, negativePrompt, label }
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
  const toolObj = lookupTool(effectiveToolId, tools)
  const { model, loras } = extractModelAndLoras(take, fields, tools)
  const originalPrompt = extractOriginalPrompt(fields, toolObj)
  const enhancedPrompt = extractEnhancedPrompt(take, fields, toolObj, originalPrompt)
  const seed = extractClientSeed(fields)

  if (!model && loras.length === 0 && !originalPrompt && !enhancedPrompt && !seed) {
    return null
  }

  return {
    model,
    loras,
    originalPrompt,
    enhancedPrompt,
    seed,
    routed: take.routed ?? null,
  }
}
