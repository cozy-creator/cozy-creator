/**
 * Universal Live Prompt Rewriter (`POST /v1/projects/{id}/rewrite` SSE) and
 * Asset Auto-Description (`POST /v1/projects/{id}/assets/{name}/caption`) helpers.
 *
 * Pure module with zero DOM or React dependencies so it can be unit-tested directly under Node 24.
 */
import type { Tool, ToolRewriter } from "../api/calcifer"
import { isAutoTool, isAuxiliaryModelSlot, PRIMARY_MODEL_SLOTS, slotLeaf, stripRelease } from "./autoRoute"

export type RewriteMode = "auto" | "expand" | "polish" | "shorten"

export const DEFAULT_REWRITER_LABEL = "Qwen-4"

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
  rewriter?: string
}

export interface EnhancedEntry {
  prompt?: string
  negative_prompt?: string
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
  warnings: string[]
}

export interface RewriteErrorEvent {
  code: string
  message: string
}

export type RewriteSseEvent =
  | { type: "delta"; text: string }
  | { type: "negative_delta"; text: string }
  | { type: "done"; done: RewriteDoneEvent }
  | { type: "error"; error: RewriteErrorEvent }

export interface RewriteSseState {
  buffer: string
  event: string
  data: string[]
}

export interface RewriteStreamHandlers {
  onDelta?: (text: string) => void
  onNegativeDelta?: (text: string) => void
  onDone?: (done: RewriteDoneEvent) => void
  onError?: (error: RewriteErrorEvent) => void
  signal?: AbortSignal
}

export interface CaptionAssetRequest {
  version?: number
  dry_run?: boolean
}

export interface CaptionAssetResponse {
  description: string
}

export function createRewriteSseState(): RewriteSseState {
  return { buffer: "", event: "", data: [] }
}

function dispatchFrame(eventName: string, dataLines: string[]): RewriteSseEvent | null {
  if (!dataLines.length) return null
  const raw = dataLines.join("\n")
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

  if (eventName === "negative_delta") {
    const text =
      typeof obj.negative_delta === "string"
        ? obj.negative_delta
        : typeof obj.delta === "string"
          ? obj.delta
          : typeof obj.text === "string"
            ? obj.text
            : null
    return text !== null ? { type: "negative_delta", text } : null
  }

  if (
    eventName === "delta" ||
    (eventName === "" && (typeof obj.delta === "string" || typeof obj.negative_delta === "string"))
  ) {
    if (typeof obj.negative_delta === "string") {
      return { type: "negative_delta", text: obj.negative_delta }
    }
    const text = typeof obj.delta === "string" ? obj.delta : typeof obj.text === "string" ? obj.text : null
    return text !== null ? { type: "delta", text } : null
  }

  if (
    eventName === "done" ||
    (eventName === "" && (typeof obj.text === "string" || typeof obj.prompt === "string") && typeof obj.profile === "string")
  ) {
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
    return { type: "done", done }
  }

  if (eventName === "error") {
    const code = typeof obj.code === "string" && obj.code ? obj.code : "rewrite_failed"
    const message = typeof obj.message === "string" && obj.message ? obj.message : "Prompt enhancement failed."
    return { type: "error", error: { code, message } }
  }

  return null
}

function processLine(state: RewriteSseState, rawLine: string, out: RewriteSseEvent[]) {
  const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine
  if (line === "") {
    const event = dispatchFrame(state.event, state.data)
    if (event) out.push(event)
    state.event = ""
    state.data = []
    return
  }
  if (line.startsWith(":")) return
  const colon = line.indexOf(":")
  const field = colon < 0 ? line : line.slice(0, colon)
  let value = colon < 0 ? "" : line.slice(colon + 1)
  if (value.startsWith(" ")) value = value.slice(1)
  if (field === "event") state.event = value
  else if (field === "data") state.data.push(value)
}

/**
 * Incrementally parses text chunks from `POST /v1/projects/{id}/rewrite` (`text/event-stream`).
 * Handles split lines, `\r\n` endings, multi-line `data:` payloads, keepalive comments (`: ...`),
 * malformed JSON safety, and trailing buffer flushing when `flush` is true.
 */
export function parseRewriteSseChunk(state: RewriteSseState, chunk: string, flush = false): RewriteSseEvent[] {
  const events: RewriteSseEvent[] = []
  state.buffer += chunk

  for (let end = state.buffer.indexOf("\n"); end >= 0; end = state.buffer.indexOf("\n")) {
    const line = state.buffer.slice(0, end)
    state.buffer = state.buffer.slice(end + 1)
    processLine(state, line, events)
  }

  if (flush) {
    if (state.buffer.length > 0) {
      const tail = state.buffer
      state.buffer = ""
      processLine(state, tail, events)
    }
    if (state.data.length > 0) {
      const event = dispatchFrame(state.event, state.data)
      if (event) events.push(event)
    }
    state.event = ""
    state.data = []
  }

  return events
}

/** Consumes a `ReadableStream<Uint8Array<ArrayBuffer>>` from `POST /v1/projects/{id}/rewrite` and dispatches SSE callbacks. */
export async function consumeRewriteStream(
  body: ReadableStream<Uint8Array<ArrayBuffer>>,
  handlers: RewriteStreamHandlers,
): Promise<RewriteDoneEvent | null> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  const state = createRewriteSseState()
  let doneEvent: RewriteDoneEvent | null = null
  let errorSeen = false

  const emit = (events: RewriteSseEvent[]): boolean => {
    for (const event of events) {
      if (handlers.signal?.aborted || doneEvent !== null || errorSeen) return true
      if (event.type === "delta") {
        handlers.onDelta?.(event.text)
      } else if (event.type === "negative_delta") {
        handlers.onNegativeDelta?.(event.text)
      } else if (event.type === "done") {
        doneEvent = event.done
        handlers.onDone?.(event.done)
        return true
      } else {
        errorSeen = true
        handlers.onError?.(event.error)
        return true
      }
    }
    return false
  }

  const onAbort = () => {
    void reader.cancel(handlers.signal?.reason).catch(() => {})
  }
  if (handlers.signal) {
    if (handlers.signal.aborted) {
      onAbort()
      throw handlers.signal.reason ?? new DOMException("The operation was aborted.", "AbortError")
    }
    handlers.signal.addEventListener("abort", onAbort, { once: true })
  }

  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (handlers.signal?.aborted) {
        throw handlers.signal.reason ?? new DOMException("The operation was aborted.", "AbortError")
      }
      if (done) {
        const tail = decoder.decode()
        emit(parseRewriteSseChunk(state, tail, true))
        break
      }
      if (value) {
        const terminal = emit(parseRewriteSseChunk(state, decoder.decode(value, { stream: true }), false))
        if (terminal) {
          if (handlers.signal?.aborted) {
            throw handlers.signal.reason ?? new DOMException("The operation was aborted.", "AbortError")
          }
          void reader.cancel().catch(() => {})
          break
        }
      }
    }
    if (!doneEvent && !errorSeen && !handlers.signal?.aborted) {
      handlers.onError?.({
        code: "rewrite_stream_incomplete",
        message: "The prompt enhancer stream ended before finishing.",
      })
    }
    return doneEvent
  } finally {
    handlers.signal?.removeEventListener("abort", onAbort)
    reader.releaseLock()
  }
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
 * 2. Return `undefined` for `cozy/auto` (Auto routes & compiles into the chosen concrete model's slot at render time).
 * 3. Extract the explicit primary checkpoint override from `modelsField` via `primaryModelRef`
 *    (supporting bare strings, sorted map keys, `.models.` leaf suffixes, `PRIMARY_MODEL_SLOTS` priority,
 *    and non-auxiliary fallback for slots such as `full` / `base_model`), stripping `@release` -> `checkpointSlug`.
 * 4. Return `checkpointSlug ? `${plainTool}@${checkpointSlug}` : plainTool`.
 */
export function enhancedModelKey(tool: string | null | undefined, modelsField?: unknown): string | undefined {
  if (typeof tool !== "string") return ""
  let plainTool = stripRelease(tool)
  if (plainTool.startsWith("_/")) plainTool = plainTool.slice(2)
  else if (plainTool.startsWith("local/")) plainTool = plainTool.slice(6)
  plainTool = plainTool.trim()
  if (!plainTool) return ""
  if (isAutoTool(plainTool)) return undefined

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

/**
 * Returns the active native rewriter metadata when `rewriterField` selects `tool`'s declared
 * `native_rewriter`, or `null` when using Cozy's default Qwen-4 rewriter (or when `tool`
 * declares no native rewriter).
 */
export function activeRewriterOverride(
  rewriterField: unknown,
  tool: Pick<Tool, "native_rewriter"> | undefined,
): ToolRewriter | null {
  const native = tool?.native_rewriter ?? null
  if (!native || typeof rewriterField !== "string") return null
  const normalized = rewriterField.trim().toLowerCase()
  if (!normalized || normalized === "default" || normalized === "qwen4" || normalized === "qwen-4") {
    return null
  }
  return normalized === native.id.toLowerCase() || normalized === "native" ? native : null
}

/** Human-readable label for a node's active prompt rewriter (defaulting to `Qwen-4 (default)`). */
export function rewriterDisplayLabel(
  rewriterField: unknown,
  tool: Pick<Tool, "native_rewriter"> | undefined,
): string {
  const active = activeRewriterOverride(rewriterField, tool)
  return active ? active.label : `${DEFAULT_REWRITER_LABEL} (default)`
}
