import type { AutoRouteProvenance, FullText, JsonValue, Tool, ToolField, ToolModel } from "../api/calcifer"
import { PLATFORM_FIELDS } from "./platformFields"

/** Canonical tool ID for the built-in opt-in Qwen4-35B Auto router. */
export const AUTO_TOOL = "cozy/auto"
/** Short display label for the Auto router in selectors and chips. */
export const AUTO_TOOL_LABEL = "Auto"
/** Subtitle shown under the Auto option in the model selector dropdown. */
export const AUTO_TOOL_HINT = "Picks the best model for your words"
/** Tooltip shown on the active Auto chip in the Focus tool bar. */
export const AUTO_TOOL_TOOLTIP = AUTO_TOOL_HINT

export const PRIMARY_MODEL_SLOTS = [
  "checkpoint",
  "model",
  "base",
  "unet",
  "dit",
  "transformer",
  "full",
] as const
export const AUXILIARY_MODEL_SLOTS = [
  "lora",
  "adapter",
  "controlnet",
  "vae",
  "clip",
  "text_encoder",
  "encoder",
  "upscaler",
  "refiner",
  "mmproj",
  "drafter",
  "expander",
  "upsampler",
] as const

/** Platform / prompt fields that `buildPinSetupPatch` must never copy from `routed.params`. */
const DISALLOWED_PIN_PARAM_KEYS = new Set<string>([
  ...PLATFORM_FIELDS,
  "prompt",
  "text",
  "negative_prompt",
  "neg_prompt",
  "enhanced",
  "rewriter",
  "models",
  "lora",
  "loras",
  "tool",
  "approved",
])

export function stripRelease(raw: string): string {
  const trimmed = raw.trim()
  const at = trimmed.indexOf("@")
  return (at >= 0 ? trimmed.slice(0, at) : trimmed).trim()
}

export function canonicalToolId(raw: string): string {
  let plain = stripRelease(raw)
  if (plain.startsWith("_/")) plain = plain.slice(2)
  else if (plain.startsWith("local/")) plain = plain.slice(6)
  return plain.trim()
}

/** Whether `tool` names the built-in opt-in Auto router (`cozy/auto`), matching Rust `tool::is_auto`. */
export function isAutoTool(tool?: string | null): boolean {
  if (typeof tool !== "string") return false
  return canonicalToolId(tool) === AUTO_TOOL
}

/** Media node kinds that support opt-in `cozy/auto` routing. */
export function isAutoEligibleKind(kind?: string | null): kind is "image" | "video" | "audio" {
  return kind === "image" || kind === "video" || kind === "audio"
}

/** Map key used by `CanvasStore.tools` (every tool in `GET /v1/tools` has a unique `id`). */
export function toolMapKey(tool: Tool): string {
  return tool.id
}

/** Minimal defensive `cozy/auto` descriptor used ONLY while `/v1/tools` is loading/offline or
 *  when talking to an older Calcifer that lacks `kind_fields` for video/audio Auto nodes. */
function fallbackAutoFields(makes: "image" | "video" | "audio"): ToolField[] {
  const fields: ToolField[] = [
    {
      field: "prompt",
      type: "prompt",
      label: "Prompt",
      required: true,
      placeholder: "Describe what you want to create...",
      role: "prompt",
    },
  ]
  if (makes === "image") {
    fields.push(
      { field: "aspect_ratio", type: "shape", label: "Aspect ratio", auto: true, role: "shape" },
      {
        field: "megapixels",
        type: "number",
        label: "Megapixels",
        auto: true,
        min: 1,
        max: 4,
        step: 0.25,
        unit: "MP",
        role: "resolution",
        promoted: true,
      },
    )
  } else if (makes === "video") {
    fields.push(
      { field: "aspect_ratio", type: "shape", label: "Aspect ratio", auto: true, role: "shape" },
      {
        field: "duration",
        type: "number",
        label: "Duration",
        auto: true,
        hidden: true,
        inferable: true,
        min: 1,
        max: 20,
        step: 1,
        unit: "s",
        role: "duration",
      },
    )
  } else {
    fields.push({
      field: "duration",
      type: "number",
      label: "Duration",
      auto: true,
      hidden: true,
      inferable: true,
      min: 1,
      max: 120,
      step: 1,
      unit: "s",
      role: "duration",
    })
  }
  fields.push({ field: "seed", type: "seed", label: "Seed", auto: true, advanced: true, role: "seed" })
  return fields
}

function fallbackAutoTool(makes: "image" | "video" | "audio", base?: Tool): Tool {
  const name = makes === "video" ? "shot_1" : makes === "audio" ? "audio_1" : "image_1"
  return {
    id: AUTO_TOOL,
    package: "cozy",
    function: "auto",
    release: "",
    label: AUTO_TOOL_LABEL,
    package_title: "Cozy",
    description:
      "Automatically choose the best model, checkpoint, LoRAs, and prompt for your intent at render time.",
    hidden_in_palette: true,
    no_enhance: true,
    supports_edit: true,
    ...base,
    name,
    makes,
    fields: fallbackAutoFields(makes),
  }
}

/** Resolves the Calcifer-served `cozy/auto` descriptor scoped to `kind` (`"image"`, `"video"`, `"audio"`),
 *  with a defensive loading/offline/older-Calcifer fallback so Auto controls never vanish or receive wrong-kind fields. */
export function findAutoTool(
  tools: Map<string, Tool> | Iterable<Tool> | undefined,
  kind?: string | null,
): Tool {
  const normalized = kind?.trim().toLowerCase()
  const makes: "image" | "video" | "audio" =
    normalized === "video" ? "video" : normalized === "audio" ? "audio" : "image"
  let base: Tool | undefined
  if (tools instanceof Map) {
    base = tools.get(AUTO_TOOL)
  } else if (tools) {
    for (const tool of tools) {
      if (isAutoTool(tool.id)) {
        base = tool
        break
      }
    }
  }
  if (base) {
    const scoped = base.kind_fields?.[makes]
    if (scoped?.length) {
      const name = makes === "video" ? "shot_1" : makes === "audio" ? "audio_1" : "image_1"
      return { ...base, makes, name, fields: scoped }
    }
    if (!base.kind_fields && base.makes === makes) {
      return base
    }
    // Older Calcifer returned an image-only `cozy/auto` without `kind_fields`:
    // never serve image fields (`megapixels`, no `duration`) for video/audio boxes.
    return fallbackAutoTool(makes, base)
  }
  return fallbackAutoTool(makes)
}

/** Looks up a tool descriptor from Calcifer's `/v1/tools` catalog, scoping `cozy/auto` by media `kind`
 *  and falling back to release-stripped canonical ID / function matching. */
export function lookupTool(
  tools: Map<string, Tool> | Iterable<Tool> | undefined,
  toolId?: string | null,
  kind?: string | null,
): Tool | undefined {
  const trimmed = toolId?.trim()
  if (!trimmed) return undefined
  if (isAutoTool(trimmed)) return findAutoTool(tools, kind)
  if (!tools) return undefined
  if (tools instanceof Map) {
    const exact = tools.get(trimmed)
    if (exact) return exact
  }
  const list = tools instanceof Map ? [...tools.values()] : [...tools]
  const exact = list.find((candidate) => candidate.id === trimmed)
  if (exact) return exact
  const want = canonicalToolId(trimmed).toLowerCase()
  return list.find((candidate) => {
    const id = canonicalToolId(candidate.id).toLowerCase()
    if (id === want) return true
    const fn = candidate.function ? canonicalToolId(candidate.function).toLowerCase() : ""
    if (fn && fn === want) return true
    const pkg = candidate.package ? canonicalToolId(candidate.package).toLowerCase() : ""
    return Boolean(pkg && candidate.name && `${pkg}/${candidate.name}`.toLowerCase() === want)
  })
}

const GENERIC_TOOL_LABELS = new Set(["image", "video", "audio", "shot", "generate"])

export const namesItsPackage = (tool: Tool): boolean =>
  Boolean(tool.package_title) && tool.label.toLowerCase().includes(tool.package_title.toLowerCase())

/** Human-readable display label for a tool descriptor. */
export function toolName(tool: Tool): string {
  if (isAutoTool(tool.id)) return AUTO_TOOL_LABEL
  if (namesItsPackage(tool) || !tool.package_title) return tool.label
  const lower = tool.label.trim().toLowerCase()
  if (!lower || lower === tool.makes.toLowerCase() || GENERIC_TOOL_LABELS.has(lower)) return tool.package_title
  return `${tool.package_title} · ${tool.label}`
}

/** Formats a routed concrete tool ID using installed `tools` metadata when available. */
export function resolveToolLabel(toolId: string, tools?: Map<string, Tool> | ReadonlyArray<Tool>): string {
  const matched = lookupTool(tools, toolId)
  if (matched) return toolName(matched)
  return canonicalToolId(toolId) || toolId.trim()
}

export function slotLeaf(slot: string): string {
  const idx = slot.lastIndexOf(".models.")
  return idx >= 0 ? slot.slice(idx + ".models.".length) : slot
}

export function isAuxiliaryModelSlot(slot: string): boolean {
  const lower = slotLeaf(slot).toLowerCase().replaceAll("-", "_")
  return AUXILIARY_MODEL_SLOTS.some((aux) => lower.includes(aux))
}

/** Resolves the primary checkpoint slot name for a concrete tool, matching Rust `router::primary_slot_name`. */
export function resolvePrimaryModelSlot(tool?: Tool): string | undefined {
  if (!tool) return undefined
  const slots: ToolModel[] = tool.models?.length ? tool.models : tool.model ? [tool.model] : []
  if (!slots.length) return undefined
  const declaredPrimary = slots.find((slot) => slot.primary && !isAuxiliaryModelSlot(slot.slot))
  if (declaredPrimary) return slotLeaf(declaredPrimary.slot)
  for (const preferred of PRIMARY_MODEL_SLOTS) {
    const found = slots.find((slot) => slotLeaf(slot.slot).toLowerCase() === preferred)
    if (found) return slotLeaf(found.slot)
  }
  const nonAux = slots.find((slot) => !isAuxiliaryModelSlot(slot.slot))
  if (nonAux) return slotLeaf(nonAux.slot)
  return slotLeaf(slots[0].slot)
}

export interface PinSetupPatch {
  tool: string
  fields: Record<string, JsonValue>
}

/**
 * Builds an atomic patch to pin an Auto-routed take's concrete setup onto the node,
 * mirroring Rust `crates/calcifer/src/router.rs`:
 * - switches `tool` to the concrete `routed.tool`
 * - when a primary model slot exists on the concrete tool, places `ref` (checkpoint) and/or `lora`
 *   inside `fields.models[primarySlot]` and omits top-level `fields.lora`
 * - when no primary model slot exists, places checkpoint under `fields.models.model` and LoRAs under
 *   top-level `fields.lora`
 * - copies safe non-prompt parameters from `routed.params`
 * Never touches the user's Original `prompt` field.
 */
export function buildPinSetupPatch(
  routed: AutoRouteProvenance,
  tools?: Map<string, Tool> | ReadonlyArray<Tool>,
): PinSetupPatch {
  const matched = lookupTool(tools, routed.tool)
  const tool = matched?.id ?? routed.tool.trim()
  const fields: Record<string, JsonValue> = {}

  if (routed.params && typeof routed.params === "object" && !Array.isArray(routed.params)) {
    for (const [key, value] of Object.entries(routed.params)) {
      const trimmedKey = key.trim()
      if (!trimmedKey || DISALLOWED_PIN_PARAM_KEYS.has(trimmedKey.toLowerCase())) continue
      if (value === undefined || value === null) continue
      fields[trimmedKey] = value
    }
  }

  const checkpoint = routed.checkpoint?.trim() || ""
  const primarySlot = resolvePrimaryModelSlot(matched)

  const loraEntries: Array<Record<string, JsonValue>> = []
  for (const lora of routed.loras ?? []) {
    const model = lora?.model?.trim()
    if (!model) continue
    const entry: Record<string, JsonValue> = { ref: model }
    if (typeof lora.strength === "number" && Number.isFinite(lora.strength)) {
      entry.strength = lora.strength
    }
    loraEntries.push(entry)
  }

  if (primarySlot) {
    if (checkpoint || loraEntries.length > 0) {
      const slotEntry: Record<string, JsonValue> = {}
      if (checkpoint) slotEntry.ref = checkpoint
      if (loraEntries.length > 0) slotEntry.lora = loraEntries
      fields.models = { [primarySlot]: slotEntry }
    }
  } else {
    if (checkpoint) {
      fields.models = { model: { ref: checkpoint } }
    }
    if (loraEntries.length > 0) {
      fields.lora = loraEntries
    }
  }

  return { tool, fields }
}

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
  selected_references?: string[]
  omitted_references?: string[]
  pinned_references?: string[]
}

function modelRefOfEntry(entry: unknown): string | null {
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

function primaryModelRefOfMap(models: unknown): string | null {
  const direct = modelRefOfEntry(models)
  if (direct) return direct
  if (!models || typeof models !== "object" || Array.isArray(models)) return null
  const entries = Object.entries(models as Record<string, unknown>)
    .map(([slot, entry]) => ({ slot, ref: modelRefOfEntry(entry) }))
    .filter((item): item is { slot: string; ref: string } => item.ref !== null)
    .sort((a, b) => (a.slot < b.slot ? -1 : a.slot > b.slot ? 1 : 0))
  for (const preferred of PRIMARY_MODEL_SLOTS) {
    const found = entries.find((item) => slotLeaf(item.slot).toLowerCase() === preferred)
    if (found) return found.ref
  }
  return entries.find((item) => !isAuxiliaryModelSlot(item.slot))?.ref ?? null
}

function stripKeyPrefix(raw: string): string {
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
  const rawModel = primaryModelRefOfMap(models)
  if (rawModel) {
    const slug = stripRelease(rawModel)
    if (slug) return `${plain}@${slug}`
  }
  return plain
}

/** Matches `api::canonical_prompt::is_valid_custom_target` (`<org>/<pkg>/<fn>[@rel]`). */
export function isCustomEnhancerTarget(raw: string): boolean {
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

/** Effective enhancer mode for a box, matching Rust `EnhancerMode::parse_lenient` and falling back to Settings'. */
export function resolveEnhancerMode(ownRewriter: unknown, settingRewriter: string): string {
  const own = String(ownRewriter ?? "").trim()
  const ownLower = own.toLowerCase()
  if (/^(off|raw|none)$/.test(ownLower)) return "off"
  if (/^(native|official)$/.test(ownLower)) return "official"
  if (/^(qwen-?4|auto|default|(_\/)?prompt-enhancer\/enhance)$/.test(ownLower)) return "qwen4"
  if (isCustomEnhancerTarget(own)) return own
  return settingRewriter || "qwen4"
}

export function readEnhancedMap(raw: unknown): Record<string, EnhancedEntry> {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {}
  return raw as Record<string, EnhancedEntry>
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

/** The full text of a box's active model, if a render would send it. Whether it holds is Calcifer's to say (`Asset.full`): what it was written from isn't all here. */
export function selectActiveEnhancedEntry(
  enhancedMap: Record<string, EnhancedEntry>,
  modelKey: string | null,
  full: FullText | null | undefined,
  enhancerMode: string,
): EnhancedEntry | undefined {
  if (!modelKey || !full?.holds || stripKeyPrefix(full.model) !== modelKey || enhancerMode === "off") return undefined
  const held = lookupEnhancedForModelKey(enhancedMap, modelKey)
  return held?.active === true && held.rewriter === enhancerMode ? held : undefined
}

/** Who wrote the full text of `modelKey`, as a person calls them. None where that isn't known, as of a draft that isn't the open one. */
export function writerOf(entry: EnhancedEntry | undefined, modelKey: string | null, full: FullText | null | undefined): string | undefined {
  if (!entry?.prompt || !full || stripKeyPrefix(full.model) !== modelKey) return undefined
  if (full.by === "assistant") return "the assistant"
  return entry.rewriter === "qwen4" ? "Qwen4" : (entry.rewriter_label ?? undefined)
}
