/**
 * Universal Live Prompt Rewriter (`POST /v1/projects/{id}/rewrite` SSE) and
 * Asset Auto-Description (`POST /v1/projects/{id}/assets/{name}/caption`) helpers.
 */
import type { Tool, ToolRewriter } from "../api/calcifer"
import { readEvents } from "../api/events"
import { isAuxiliaryModelSlot, PRIMARY_MODEL_SLOTS, slotLeaf, stripRelease } from "./autoRoute"

export type RewriteMode = "auto" | "expand" | "polish" | "shorten"

export const DEFAULT_REWRITER_LABEL = "Qwen-4"

export interface RewriteBeatInput {
  duration?: number
  description: string
}

/** Matches `RewriteHttpRequest` in `crates/calcifer/src/project/vlm_routes.rs`. */
export interface RewritePromptRequest {
  tool?: string
  asset?: string
  model?: string
  model_tags?: string[]
  field?: string
  prompt: string
  mode?: RewriteMode
  aspect_ratio?: string
  include_images?: boolean
  supports_negative?: boolean
  rewriter?: string
  /** When `true`, runs at `RequestPriority::Speculative` (below active renders, never rents, skips busy GPUs). */
  speculative?: boolean
  /** When `true`, bypasses warm `EnhancePrep` cache (explicit Retry / Regenerate). */
  force?: boolean
  /** Optional ordered beats for multi-beat video tools (`minimax-h3/generate` / `minimax-h3/edit`). */
  beats?: RewriteBeatInput[]
}

export interface EnhancedEntry {
  prompt?: string
  negative_prompt?: string
  /** The box shows this draft instead of Original, so Render sends it (while `basis` still holds). */
  active?: boolean
  /** What it was written from: the box's `basis` then. */
  basis?: string
  /** Enhanced per-beat descriptions for multi-beat video tools. */
  beats?: string[]
  /** Rewriter identifier that produced this entry (`"native"`, `"qwen4"`, etc.). */
  rewriter?: string
  /** Human-readable rewriter label (e.g. `"H3 Prompt Upsampler"`, `"Qwen-4"`). */
  rewriter_label?: string
  /** Primary checkpoint slug this draft was tailored for. */
  checkpoint?: string
  /** Whether this draft came from a warm `EnhancePrep` cache hit. */
  reused?: boolean
  /** End-to-end enhancement duration in milliseconds. */
  timing_ms?: number
  /** True when the user manually edited or locked this Enhanced draft (blocks automatic overwrite). */
  manual?: boolean
}

export type EnhancedMap = Record<string, EnhancedEntry>

export interface RewriteDoneEvent {
  text: string
  prompt?: string
  negative_prompt?: string | null
  profile: string
  profile_label: string
  model_key?: string
  supports_negative?: boolean
  rewriter?: string
  rewriter_label?: string
  /** What the draft was written from (the box's `basis`); null: the prompt asked wasn't the box's saved Original. */
  basis?: string | null
  /** How many pictures the enhancer saw, of at most `picture_limit`. */
  pictures?: number
  picture_limit?: number | null
  /** Optional `"W:H"` aspect ratio suggested by the enhancer when `aspect_ratio` is unset and not editing. */
  aspect_ratio?: string | null
  /** Optional enhanced beat descriptions for multi-beat video tools. */
  beats?: string[] | null
  /** Primary checkpoint slug used during enhancement. */
  checkpoint?: string
  /** Whether Calcifer served this response from a warm `EnhancePrep` entry. */
  reused?: boolean
  /** Whether this call joined an already in-flight `EnhancePrep` request. */
  joined?: boolean
  /** End-to-end enhancement duration in milliseconds. */
  timing_ms?: number
  warnings: string[]
}

export interface RewriteErrorEvent {
  code: string
  message: string
}

type RewriteSseEvent =
  | { type: "delta"; text: string }
  | { type: "negative_delta"; text: string }
  | { type: "done"; done: RewriteDoneEvent }
  | { type: "error"; error: RewriteErrorEvent }

export interface RewriteStreamHandlers {
  onDelta?: (text: string) => void
  onNegativeDelta?: (text: string) => void
  onDone?: (done: RewriteDoneEvent) => void
  onError?: (error: RewriteErrorEvent) => void
  signal?: AbortSignal
}

/** Matches `CaptionAssetRequest` in `crates/calcifer/src/project/vlm_routes.rs`. */
export interface CaptionAssetRequest {
  version?: number
  dry_run?: boolean
}

export interface CaptionAssetResponse {
  description: string
}

function dispatchRewriteEvent(eventName: string, raw: string): RewriteSseEvent | null {
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return {
      type: "error",
      error: {
        code: "rewrite_stream_invalid",
        message: "Couldn't read Cozy's prompt enhancer stream.",
      },
    }
  }
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    return {
      type: "error",
      error: {
        code: "rewrite_stream_invalid",
        message: "Couldn't read Cozy's prompt enhancer stream.",
      },
    }
  }
  const obj = parsed as Record<string, unknown>

  if (eventName === "delta") {
    if (typeof obj.negative_delta === "string") {
      return { type: "negative_delta", text: obj.negative_delta }
    }
    return typeof obj.delta === "string" ? { type: "delta", text: obj.delta } : null
  }

  if (eventName === "done") {
    const text = typeof obj.text === "string" ? obj.text : typeof obj.prompt === "string" ? obj.prompt : ""
    const profile = typeof obj.profile === "string" ? obj.profile : ""
    const profile_label = typeof obj.profile_label === "string" && obj.profile_label ? obj.profile_label : profile
    const warnings = Array.isArray(obj.warnings)
      ? obj.warnings.filter((item): item is string => typeof item === "string" && item.trim().length > 0)
      : []
    const done: RewriteDoneEvent = { text, profile, profile_label, warnings }
    if (typeof obj.prompt === "string") done.prompt = obj.prompt
    if (typeof obj.negative_prompt === "string" || obj.negative_prompt === null) {
      done.negative_prompt = obj.negative_prompt
    }
    if (typeof obj.model_key === "string") done.model_key = obj.model_key
    if (typeof obj.supports_negative === "boolean") done.supports_negative = obj.supports_negative
    if (typeof obj.rewriter === "string") done.rewriter = obj.rewriter
    if (typeof obj.rewriter_label === "string") done.rewriter_label = obj.rewriter_label
    if (typeof obj.basis === "string" || obj.basis === null) done.basis = obj.basis
    if (typeof obj.pictures === "number") done.pictures = obj.pictures
    if (typeof obj.picture_limit === "number" || obj.picture_limit === null) done.picture_limit = obj.picture_limit
    if (typeof obj.aspect_ratio === "string" && /^\d+(?:\.\d+)?:\d+(?:\.\d+)?$/.test(obj.aspect_ratio.trim())) {
      done.aspect_ratio = obj.aspect_ratio.trim()
    }
    if (obj.beats === null) {
      done.beats = null
    } else if (Array.isArray(obj.beats)) {
      done.beats = obj.beats.filter((item): item is string => typeof item === "string")
    }
    if (typeof obj.checkpoint === "string") done.checkpoint = obj.checkpoint
    if (typeof obj.reused === "boolean") done.reused = obj.reused
    if (typeof obj.joined === "boolean") done.joined = obj.joined
    if (typeof obj.timing_ms === "number" && Number.isFinite(obj.timing_ms)) done.timing_ms = obj.timing_ms
    return { type: "done", done }
  }

  if (eventName === "error") {
    const code = typeof obj.code === "string" && obj.code ? obj.code : "rewrite_failed"
    const message = typeof obj.message === "string" && obj.message ? obj.message : "Prompt enhancement failed."
    return { type: "error", error: { code, message } }
  }

  return null
}

/** Consumes a `ReadableStream<Uint8Array<ArrayBuffer>>` from `POST /v1/projects/{id}/rewrite` via `readEvents`. */
export async function consumeRewriteStream(
  body: ReadableStream<Uint8Array<ArrayBuffer>>,
  handlers: RewriteStreamHandlers,
): Promise<RewriteDoneEvent | null> {
  let doneEvent: RewriteDoneEvent | null = null
  let errorSeen = false

  await readEvents(
    body,
    (raw, eventName) => {
      if (handlers.signal?.aborted || doneEvent !== null || errorSeen) return false
      const event = dispatchRewriteEvent(eventName, raw)
      if (!event) return true
      if (event.type === "delta") {
        handlers.onDelta?.(event.text)
        return true
      }
      if (event.type === "negative_delta") {
        handlers.onNegativeDelta?.(event.text)
        return true
      }
      if (event.type === "done") {
        doneEvent = event.done
        handlers.onDone?.(event.done)
        return false
      }
      errorSeen = true
      handlers.onError?.(event.error)
      return false
    },
    undefined,
    handlers.signal,
  )

  if (!doneEvent && !errorSeen && !handlers.signal?.aborted) {
    handlers.onError?.({
      code: "rewrite_stream_incomplete",
      message: "The prompt enhancer stream ended before finishing.",
    })
  }
  return doneEvent
}

function modelRefOf(entry: unknown): string | undefined {
  if (typeof entry === "string") {
    const trimmed = entry.trim()
    return trimmed || undefined
  }
  if (typeof entry === "object" && entry !== null && !Array.isArray(entry)) {
    const ref = (entry as Record<string, unknown>).ref
    if (typeof ref === "string") {
      const trimmed = ref.trim()
      return trimmed || undefined
    }
  }
  return undefined
}

function primaryModelRef(modelsField: unknown): string | undefined {
  if (typeof modelsField === "string") {
    return modelRefOf(modelsField)
  }
  if (typeof modelsField === "object" && modelsField !== null && !Array.isArray(modelsField)) {
    const entries = Object.entries(modelsField as Record<string, unknown>).sort(([a], [b]) =>
      a < b ? -1 : a > b ? 1 : 0,
    )
    for (const preferred of PRIMARY_MODEL_SLOTS) {
      const match = entries.find(([slot]) => slotLeaf(slot).toLowerCase() === preferred)
      const found = match ? modelRefOf(match[1]) : undefined
      if (found) return found
    }
    for (const [slot, entry] of entries) {
      if (isAuxiliaryModelSlot(slot)) continue
      const found = modelRefOf(entry)
      if (found) return found
    }
  }
  return undefined
}

/**
 * Deterministic CRDT map key for `fields.enhanced`, matching Rust `rewrite::model_key` and `Asset::active_model_key`:
 * 1. Strip `@release` and leading `_/` or `local/` from `tool` -> `plainTool`.
 * 2. Extract the explicit primary checkpoint override from `modelsField` via `primaryModelRef`
 *    (supporting bare strings, sorted map keys, `.models.` leaf suffixes, `PRIMARY_MODEL_SLOTS` priority,
 *    and non-auxiliary fallback for slots such as `full` / `base_model`), stripping `@release` -> `checkpointSlug`.
 * 3. Return `checkpointSlug ? `${plainTool}@${checkpointSlug}` : plainTool`.
 */
export function enhancedModelKey(tool: string | null | undefined, modelsField?: unknown): string | undefined {
  if (typeof tool !== "string") return ""
  let plainTool = stripRelease(tool)
  if (plainTool.startsWith("_/")) plainTool = plainTool.slice(2)
  else if (plainTool.startsWith("local/")) plainTool = plainTool.slice(6)
  plainTool = plainTool.trim()
  if (!plainTool) return ""

  const rawModel = primaryModelRef(modelsField)
  if (rawModel) {
    const slug = stripRelease(rawModel)
    if (slug) return `${plainTool}@${slug}`
  }

  return plainTool
}

/**
 * Extracts the active primary model/checkpoint identifier from an asset's `models` field
 * (supporting both `{ slot: { ref } }` UI overrides and plain strings) or `chosen` slots.
 */
export function inferModelForRewrite(
  modelsField: unknown,
  chosen?: ReadonlyArray<{ slot: string; model: string }> | null,
): string | undefined {
  const explicit = primaryModelRef(modelsField)
  if (explicit) return explicit
  if (chosen?.length) {
    for (const preferred of PRIMARY_MODEL_SLOTS) {
      const found = chosen.find((item) => slotLeaf(item.slot).toLowerCase() === preferred && item.model.trim())
      if (found) return found.model.trim()
    }
    const nonAux = chosen.find((item) => !isAuxiliaryModelSlot(item.slot) && item.model.trim())
    if (nonAux) return nonAux.model.trim()
  }
  return undefined
}

/** Extracts an aspect ratio hint (`"W:H"`) from asset field values if set. */
export function inferAspectRatioForRewrite(
  values: Record<string, unknown>,
  shapeField?: string,
): string | undefined {
  const candidates = shapeField ? [values[shapeField], values.aspect_ratio] : [values.aspect_ratio]
  for (const raw of candidates) {
    if (typeof raw !== "string") continue
    const trimmed = raw.trim()
    if (/^\d+(?:\.\d+)?:\d+(?:\.\d+)?$/.test(trimmed)) return trimmed
  }
  return undefined
}

/** Formats a VLM/rewriter/caption refusal into a concise, actionable single-line message. */
export function formatVlmError(error: { code?: string; message?: string; remedy?: string | null }): string {
  const message = error.message?.trim()
  const remedy = error.remedy?.trim()
  if (message && remedy && !message.includes(remedy)) return `${message} ${remedy}`
  if (message) return message
  if (error.code === "vlm_unavailable") return "No VLM backend is ready. Connect a machine or configure a VLM endpoint."
  return "Couldn't complete VLM request."
}

export interface DescribableAsset {
  kind: string
  sha256?: string | null
  absent?: boolean
  prefixes?: ReadonlyArray<{ main?: { field?: string; absent?: boolean } | null }>
}

/** Whether `POST /v1/projects/{id}/assets/{name}/caption` has a local image to describe. */
export function canAutoDescribeAsset(asset: DescribableAsset | undefined): boolean {
  if (!asset || asset.kind !== "image") return false
  if (asset.sha256 && !asset.absent) return true
  return Boolean(asset.prefixes?.some((version) => version.main && !version.main.absent && version.main.field === "image"))
}

/** Whether the compact Asset Description control should appear in Focus view. */
export function showAssetDescription(asset: DescribableAsset | undefined, description: unknown): boolean {
  if (!asset || asset.kind !== "image") return false
  return canAutoDescribeAsset(asset) || (typeof description === "string" && description.trim().length > 0)
}

const NEGATIVE_FIELD = /^neg(ative)?(_|$)/i

/**
 * Whether a tool field should expose the Live Prompt Rewriter:
 * any `"prompt"` field, or the tool's main non-negative `"words"` field (e.g. SDXL and Ideogram 4.6
 * declare their primary prompt as `"str"` / `"words"`). Never matches negative prompts.
 */
export function isRewritablePromptField(
  field: { field: string; type: string },
  mainTextFieldName?: string,
): boolean {
  if (NEGATIVE_FIELD.test(field.field)) return false
  if (field.type === "prompt") return true
  return field.type === "words" && Boolean(mainTextFieldName) && field.field === mainTextFieldName
}

export type EnhancementChoice =
  | { mode: "off"; resolved: "off"; label: "Off (Raw)"; native: null }
  | { mode: "qwen4"; resolved: "qwen4"; label: typeof DEFAULT_REWRITER_LABEL; native: null }
  | { mode: "native"; resolved: "native"; label: string; native: ToolRewriter }
  | { mode: "auto"; resolved: "native"; label: string; native: ToolRewriter }
  | { mode: "auto"; resolved: "qwen4"; label: typeof DEFAULT_REWRITER_LABEL; native: null }

/** Whether a raw `Asset.rewriter` value opts out of automatic prompt enhancement. */
export function isRewriterOff(rawRewriter: unknown): boolean {
  if (typeof rawRewriter !== "string") return false
  const normalized = rawRewriter.trim().toLowerCase()
  return normalized === "off" || normalized === "raw" || normalized === "none"
}

/**
 * Resolves `Asset.rewriter` + `activeTool` into the effective enhancement mode and label (Owner decision 2026-12-18):
 * - `"off" | "raw" | "none"` -> Off (Raw)
 * - `"qwen4" | "qwen-4"` -> explicit generic Qwen-4 (even on tools with a native enhancer)
 * - `"native"` or `tool.native_rewriter.id` -> explicit native enhancer (when declared)
 * - `null | "" | "auto" | "default"` -> Auto: uses `tool.native_rewriter` when declared, otherwise Qwen-4.
 */
export function resolveEnhancementChoice(
  rawRewriter: unknown,
  activeTool: Pick<Tool, "native_rewriter"> | undefined,
): EnhancementChoice {
  const native = activeTool?.native_rewriter ?? null
  const normalized = typeof rawRewriter === "string" ? rawRewriter.trim().toLowerCase() : ""

  if (normalized === "off" || normalized === "raw" || normalized === "none") {
    return { mode: "off", resolved: "off", label: "Off (Raw)", native: null }
  }
  if (normalized === "qwen4" || normalized === "qwen-4") {
    return { mode: "qwen4", resolved: "qwen4", label: DEFAULT_REWRITER_LABEL, native: null }
  }
  if (native && (normalized === "native" || normalized === native.id.toLowerCase())) {
    return { mode: "native", resolved: "native", label: native.label, native }
  }
  if (native) {
    return { mode: "auto", resolved: "native", label: native.label, native }
  }
  return { mode: "auto", resolved: "qwen4", label: DEFAULT_REWRITER_LABEL, native: null }
}

/** Wire value to send as `RewritePromptRequest.rewriter` for a resolved choice (`undefined` lets Calcifer run Auto). */
export function rewriterRequestValue(choice: EnhancementChoice): string | undefined {
  if (choice.mode === "qwen4") return "qwen4"
  if (choice.mode === "native") return "native"
  if (choice.mode === "off") return "off"
  return undefined
}

/** Whether a saved `EnhancedEntry` was produced by a rewriter compatible with the currently selected `choice`. */
export function isEnhancedMatchingChoice(
  entry: EnhancedEntry | undefined,
  choice: EnhancementChoice,
): boolean {
  if (!entry) return false
  if (choice.mode === "off") return false
  const raw = entry.rewriter?.trim().toLowerCase()
  if (!raw) return true
  if (choice.resolved === "qwen4") return raw === "qwen4" || raw === "qwen-4"
  return raw === "native" || raw === choice.native.id.toLowerCase()
}

/**
 * Returns the active native rewriter metadata when the resolved choice uses `tool`'s declared
 * `native_rewriter` (either via Auto default or explicit `"native"` / `native.id`), or `null`
 * when using Qwen-4 or Off (Raw).
 */
export function activeRewriterOverride(
  rewriterField: unknown,
  tool: Pick<Tool, "native_rewriter"> | undefined,
): ToolRewriter | null {
  return resolveEnhancementChoice(rewriterField, tool).native
}

/** Human-readable label for a node's active prompt enhancer selection. */
export function rewriterDisplayLabel(
  rewriterField: unknown,
  tool: Pick<Tool, "native_rewriter"> | undefined,
): string {
  const choice = resolveEnhancementChoice(rewriterField, tool)
  if (choice.mode === "off") return choice.label
  if (choice.mode === "auto") return `Auto (${choice.label})`
  return choice.label
}

/** Whether an error event from a speculative `/rewrite` call is a quiet deferral rather than a user-facing failure. */
export function isSpeculativeDeferredError(error: { code?: string } | null | undefined): boolean {
  return error?.code === "speculative_deferred" || error?.code === "speculative_throttled"
}

const EXCLUDED_EXACT_TOOLS = new Set(["cozy/auto", "cozy/edit", "cozy/frame", "cozy/cut"])
const EXCLUDED_ENHANCE_SEGMENTS = new Set([
  "upscale",
  "upscale_image",
  "quantize",
  "think",
  "retake",
  "birefnet",
  "rmbg-3",
  "rmbg3",
  "face-identity",
  "relayvsr",
  "orbit",
  "upscale-models",
])

/**
 * Whether `tool` is eligible for automatic / speculative prompt enhancement, matching Calcifer's
 * `enhancement_eligible` policy. Excludes built-in routers/editors (`cozy/auto`, `cozy/edit`, `cozy/frame`),
 * VLM/text tools (`qwen*` except `qwen-image*`, `gemma*`), and non-generative utilities/post-processors
 * (`upscale`, `quantize`, `think`, `retake`, `birefnet`, `rmbg-3`, `face-identity`, `relayvsr`, `orbit`, `upscale-models`).
 */
export function isToolEnhancementEligible(
  tool: Pick<Tool, "id" | "package" | "function" | "makes" | "native_rewriter"> | string | null | undefined,
): boolean {
  if (!tool) return false
  const rawId = typeof tool === "string" ? tool : tool.id
  let plain = stripRelease(rawId).toLowerCase()
  if (plain.startsWith("_/")) plain = plain.slice(2)
  else if (plain.startsWith("local/")) plain = plain.slice(6)
  plain = plain.trim()
  if (!plain) return false

  if (EXCLUDED_EXACT_TOOLS.has(plain)) return false
  if (typeof tool !== "string" && tool.makes === "text") return false

  const segments = plain.split("/").filter(Boolean)
  for (const seg of segments) {
    if (EXCLUDED_ENHANCE_SEGMENTS.has(seg)) return false
  }

  const pkgCandidates: string[] = []
  if (segments.length > 0) {
    pkgCandidates.push(segments[0] === "cozy" && segments.length > 1 ? segments[1] : segments[0])
  }
  if (typeof tool !== "string") {
    if (tool.package) {
      const pkgLeaf = stripRelease(tool.package).toLowerCase().split("/").filter(Boolean).at(-1)
      if (pkgLeaf) pkgCandidates.push(pkgLeaf)
    }
    if (tool.function) {
      for (const seg of stripRelease(tool.function).toLowerCase().split("/").filter(Boolean)) {
        if (EXCLUDED_ENHANCE_SEGMENTS.has(seg)) return false
      }
    }
  }

  for (const pkg of pkgCandidates) {
    if (EXCLUDED_ENHANCE_SEGMENTS.has(pkg)) return false
    if (/^gemma/i.test(pkg)) return false
    if (/^qwen/i.test(pkg) && !/^qwen[-_]?image/i.test(pkg)) return false
  }

  return true
}

/**
 * Whether speculative background draft preparation should wait rather than fire:
 * skips during active IME composition, on empty / <3-char drafts, or when ending in an incomplete `<...` mention.
 */
export function shouldSkipSpeculativeDraft(text: string, isComposing = false): boolean {
  if (isComposing) return true
  if (text.trim().length < 3) return true
  return /<[^>]*$/.test(text)
}
