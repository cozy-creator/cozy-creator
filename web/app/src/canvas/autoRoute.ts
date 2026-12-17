import type { AutoRouteProvenance, JsonValue, Tool, ToolField, ToolModel } from "../api/calcifer"

/** Canonical tool ID for the built-in opt-in Qwen4-35B Auto router. */
export const AUTO_TOOL = "cozy/auto"
/** Short display label for the Auto router in selectors and chips. */
export const AUTO_TOOL_LABEL = "Auto"
/** Subtitle shown under the Auto option in the model selector dropdown. */
export const AUTO_TOOL_HINT = "Picks best model, checkpoint, LoRAs & prompt"
/** Tooltip shown on the active Auto chip in the Focus tool bar. */
export const AUTO_TOOL_TOOLTIP = "Auto — picks best model, checkpoint, LoRAs & prompt"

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
const DISALLOWED_PIN_PARAM_KEYS = new Set([
  "instructions",
  "prompt",
  "summary",
  "text",
  "negative_prompt",
  "neg_prompt",
  "enhanced",
  "rewriter",
  "models",
  "lora",
  "loras",
  "tool",
  "node_kind",
  "asset_type",
  "description",
  "approved",
  "selected_version",
  "starred",
])

export function stripRelease(raw: string): string {
  const trimmed = raw.trim()
  const at = trimmed.indexOf("@")
  return (at >= 0 ? trimmed.slice(0, at) : trimmed).trim()
}

function canonicalToolId(raw: string): string {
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

/** Synthetic `Tool` descriptor for `cozy/auto` scoped to `"image"`, `"video"`, or `"audio"`, matching Rust `tool::auto_tool`. */
export function autoToolForKind(kind?: string | null): Tool {
  const normalized = kind?.trim().toLowerCase()
  const makes: "image" | "video" | "audio" =
    normalized === "video" ? "video" : normalized === "audio" ? "audio" : "image"
  const name = makes === "video" ? "shot_1" : makes === "audio" ? "audio_1" : "image_1"
  const fields: ToolField[] = [
    {
      field: "instructions",
      type: "prompt",
      label: "Prompt",
      required: true,
      placeholder: "Describe what you want to create...",
    },
  ]
  if (makes === "image") {
    fields.push(
      { field: "aspect_ratio", type: "shape", label: "Aspect ratio", auto: true },
      {
        field: "megapixels",
        type: "number",
        label: "Megapixels",
        auto: true,
        min: 1,
        max: 4,
        step: 0.25,
        unit: "MP",
      },
      {
        field: "face_identity",
        type: "choice",
        label: "Face identity",
        auto: true,
        advanced: true,
        options: ["off", "refine", "lock"],
      },
    )
  } else if (makes === "video") {
    fields.push(
      { field: "aspect_ratio", type: "shape", label: "Aspect ratio", auto: true },
      { field: "duration", type: "number", label: "Duration", auto: true, min: 1, max: 20, step: 1, unit: "s" },
      {
        field: "face_identity",
        type: "choice",
        label: "Face identity",
        auto: true,
        advanced: true,
        options: ["off", "refine", "lock"],
      },
    )
  } else {
    fields.push({
      field: "duration",
      type: "number",
      label: "Duration",
      auto: true,
      min: 1,
      max: 120,
      step: 1,
      unit: "s",
    })
  }
  fields.push({ field: "seed", type: "seed", label: "Seed", auto: true, advanced: true })
  return {
    id: AUTO_TOOL,
    package: "cozy",
    function: "auto",
    release: "",
    name,
    label: AUTO_TOOL_LABEL,
    package_title: "Cozy",
    makes,
    description: "Automatically choose the best model, checkpoint, LoRAs, and prompt for your intent at render time.",
    local: false,
    models: [],
    fields,
  }
}

/** Short human-readable model leaf name: `org/nova-anime-xl@1.0` -> `nova-anime-xl`. */
export function shortModelName(ref: string): string {
  const withoutScheme = ref.split("://").pop() ?? ref
  const withoutRelease = stripRelease(withoutScheme)
  const leaf = withoutRelease.split("/").filter(Boolean).pop() ?? withoutRelease
  return leaf.replace(/\.safetensors$/i, "")
}

function findTool(toolId: string, tools?: Map<string, Tool> | ReadonlyArray<Tool>): Tool | undefined {
  if (!tools || !toolId.trim()) return undefined
  if (tools instanceof Map) {
    const exact = tools.get(toolId)
    if (exact) return exact
    const target = canonicalToolId(toolId)
    for (const candidate of tools.values()) {
      if (canonicalToolId(candidate.id) === target) return candidate
    }
    return undefined
  }
  const exact = tools.find((candidate) => candidate.id === toolId)
  if (exact) return exact
  const target = canonicalToolId(toolId)
  return tools.find((candidate) => canonicalToolId(candidate.id) === target)
}

const GENERIC_DISPLAY_LABELS = new Set(["image", "video", "audio", "shot", "generate"])

function formatToolDisplayName(tool: Tool): string {
  if (isAutoTool(tool.id)) return AUTO_TOOL_LABEL
  const namesPackage = Boolean(tool.package_title) && tool.label.toLowerCase().includes(tool.package_title.toLowerCase())
  if (namesPackage || !tool.package_title) return tool.label
  const lower = tool.label.trim().toLowerCase()
  if (!lower || lower === tool.makes.toLowerCase() || GENERIC_DISPLAY_LABELS.has(lower)) return tool.package_title
  return `${tool.package_title} · ${tool.label}`
}

/** Formats a routed concrete tool ID using installed `tools` metadata when available. */
export function resolveToolLabel(toolId: string, tools?: Map<string, Tool> | ReadonlyArray<Tool>): string {
  const matched = findTool(toolId, tools)
  if (matched) return formatToolDisplayName(matched)
  return canonicalToolId(toolId) || toolId.trim()
}

export interface AutoRouteSummary {
  toolLabel: string
  checkpointShort: string | null
  loraCount: number
  text: string
}

/** Formats the compact collapsed Focus provenance pill text:
 *  `Auto chose: <Tool label>` plus `· <short checkpoint name>` and `· +N LoRA(s)` when present. */
export function formatAutoRouteSummary(
  routed: AutoRouteProvenance,
  tools?: Map<string, Tool> | ReadonlyArray<Tool>,
): AutoRouteSummary {
  const toolLabel = resolveToolLabel(routed.tool, tools)
  const checkpointShort = routed.checkpoint?.trim() ? shortModelName(routed.checkpoint.trim()) : null
  const loraCount = (routed.loras ?? []).filter(
    (lora) => Boolean(lora && typeof lora.model === "string" && lora.model.trim().length > 0),
  ).length
  const parts = [`Auto chose: ${toolLabel}`]
  if (checkpointShort) parts.push(checkpointShort)
  if (loraCount > 0) parts.push(`+${loraCount} ${loraCount === 1 ? "LoRA" : "LoRAs"}`)
  return {
    toolLabel,
    checkpointShort,
    loraCount,
    text: parts.join(" · "),
  }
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
 * Never touches the user's Original `instructions` / `prompt` fields.
 */
export function buildPinSetupPatch(
  routed: AutoRouteProvenance,
  tools?: Map<string, Tool> | ReadonlyArray<Tool>,
): PinSetupPatch {
  const matched = findTool(routed.tool, tools)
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

/** Formats a single routed parameter value cleanly for key=value pills in the provenance drawer. */
export function formatParamValue(value: JsonValue): string {
  if (typeof value === "string") return value
  if (typeof value === "number" || typeof value === "boolean") return String(value)
  if (value === null) return "null"
  return JSON.stringify(value)
}
