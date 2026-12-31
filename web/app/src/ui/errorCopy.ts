import type { ErrorBody } from "../api/calcifer"
import { ApiError } from "../api/client"
import { bodyDiagnostics, bodyText, errorText } from "./CopyError"

export type FailureCategory =
  | "machine_lost"
  | "machine_silent"
  | "missing_weights"
  | "out_of_memory"
  | "out_of_ram"
  | "download_failed"
  | "disk_full"
  | "disk_failed"
  | "access_denied"
  | "execution_failed"
  | "human"

export interface FormattedFailure {
  category: FailureCategory
  /** Concise, human-readable headline safe to show directly in a toast (no SHA-256 hashes or internal tensor/module keys). */
  headline: string
  /** Optional user-facing remedy. */
  remedy?: string
  /** Full raw diagnostic block for the collapsible "Details" drawer (present whenever the raw error was translated or has traceback detail). */
  technical?: string
  /** Complete diagnostic text for one-click clipboard copy. */
  copy: string
  /** Whether a Retry action should be offered on the notification. */
  retryable: boolean
}

const MISSING_WEIGHTS_CODES = new Set(["missing_weights"])
const OOM_CODES = new Set(["device_out_of_memory", "cuda_out_of_memory", "out_of_memory"])
const RAM_CODES = new Set(["host_out_of_memory", "ram_taken"])
/** What these failed of is said in the run's own words, with what helps. */
const SAID_CODES = new Set(["device_out_of_memory", "host_out_of_memory", "ram_taken", "gpu_handover_failed"])
const DISK_FULL_CODES = new Set(["machine_disk_full", "capacity_exhausted", "disk_full"])
/** The machine's, or this computer's as it keeps a person's file. */
const DISK_FAILED_CODES = new Set(["machine_disk_failed", "disk_failed"])
const DOWNLOAD_CODES = new Set([
  "model_download_failed",
  "model_fetch_failed",
  "package_file_download_failed",
  "transfer_failed",
  "hub_unreachable",
])
const ACCESS_DENIED_CODES = new Set([
  "unauthorized",
  "forbidden",
  "access_denied",
  "permission_denied",
  "auth_required",
  "credential_invalid",
])
const EXECUTION_CODES = new Set([
  "execution_failed",
  "runtime_error",
  "text_encoder_failed",
  "media_failed",
  "cuda_kernels_unavailable",
])
/** A render that wasn't sent: its prompt couldn't be rewritten into its model's form (`calcifer::enhance::UNWRITTEN`). */
export const UNWRITTEN = "prompt_unwritten"
export const AS_WRITTEN = "Send my prompt as I wrote it"
const NON_RETRYABLE_KINDS = new Set(["usage", "validation", "not_found", "credential", "forbidden", "conflict"])

const MISSING_WEIGHTS_RE =
  /tensorfs\s+object\s+[0-9a-f]{16,}\s+is\s+(?:absent|not downloaded)|\bnot downloaded locally\b|\bmissing weight(?:s|\s+chunk)?\b|\bweight resolution failed\b/i
const OOM_RE =
  /CUDA_ERROR_OUT_OF_MEMORY|hipErrorOutOfMemory|device_out_of_memory|\bcuda\s+out of memory\b|\bout of vram\b|\bran out of vram\b|\bout of memory\b/i
const DISK_FULL_RE =
  /no space left on device|machine_disk_full|disk is full|out of disk space|doesn't have room for/i
const HTTP_AUTH_STATUS_RE =
  /\b(?:http(?:\s+status)?|status(?:\s+code)?)\s*[:=]?\s*(?:401|403)\b|\b(?:401\s+unauthorized|403\s+forbidden)\b/i
const ACCESS_DENIED_RE =
  /\b(?:http(?:\s+status)?|status(?:\s+code)?)\s*[:=]?\s*(?:401|403)\b|\b(?:401\s+unauthorized|403\s+forbidden)\b|access denied|\bunauthorized\b|\bforbidden\b|permission denied|not authorized/i
const DOWNLOAD_RE =
  /TRANSFER_FAILED|model_download_failed|model_fetch_failed|failed to download|couldn't download|connection refused|connection reset|unexpected eof|name resolution|dns error|timed out/i
const MODEL_CONTEXT_CODES = new Set([
  "missing_weights",
  "model_download_failed",
  "model_fetch_failed",
  "package_file_download_failed",
  "device_out_of_memory",
  "host_out_of_memory",
  "gpu_handover_failed",
  "cuda_out_of_memory",
  "version_failed",
  "execution_failed",
  "text_encoder_failed",
  "media_failed",
  "cuda_kernels_unavailable",
])
const MODEL_CONTEXT_RE = /\b(?:tensorhub|tensorfs|weights?|checkpoint|model|render(?:ing)?)\b/i

const TECHNICAL_PATTERNS = [
  /\b[0-9a-f]{32,}\b/i,
  /\bsha256:[0-9a-f]{12,}/i,
  /\bexecution failed:/i,
  /\bpanicked at\b/i,
  /Traceback \(most recent call last\)/i,
  /\bstack backtrace\b/i,
  /\bTensorFS\b/i,
  /\bCUDA_ERROR_[A-Z0-9_]+/,
  /\bcu[A-Z][A-Za-z0-9_]+\s+failed\b/,
  /\b(?:crates|src)\/[^\s:]+\.(?:rs|py|cpp|cu):\d+/,
  /\b[a-z_][a-z0-9_]*\.(?:[a-z_][a-z0-9_]*_)?(?:blocks|layers|resnets|attentions|encoders|decoders|stages|experts|heads|embeddings|transformer|unet|vae|model)\.[0-9]+\.[a-z_][a-z0-9_.]*/i,
  /\b[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*\.[0-9]+\.[a-z0-9_.]*\b(?:weight|bias|table|scale|scales|proj|norm|lora_[ab])\b/i,
  /\b[a-z_][a-z0-9_]*::[a-z_][a-z0-9_]*/,
  /\b(?:SIGSEGV|SIGKILL|SIGABRT|OOMKilled|exit status \d+)\b/,
]

function hasTechnicalMarker(text: string): boolean {
  return Boolean(text) && TECHNICAL_PATTERNS.some((pattern) => pattern.test(text))
}

/** Returns true when `text` contains hashes, internal tensor/module keys, traces, or verbose internal diagnostics that should not be dumped directly into a toast headline. */
export function looksTechnical(text: string): boolean {
  if (!text) return false
  if (hasTechnicalMarker(text)) return true
  if (text.includes("\n")) return true
  if (text.length > 180) return true
  const colonChains = text.match(/:\s+/g)?.length ?? 0
  return colonChains >= 3 && text.length > 90
}

function stripAssetPrefix(name: string, message: string): string {
  const prefix = `${name}: `
  return message.startsWith(prefix) ? message.slice(prefix.length).trim() : message.trim()
}

function codeSet(body?: ErrorBody): Set<string> {
  const set = new Set<string>()
  if (body?.cause) set.add(body.cause.toLowerCase())
  if (body?.code) set.add(body.code.toLowerCase())
  return set
}

function hasAny(set: Set<string>, candidates: Set<string>): boolean {
  for (const code of candidates) if (set.has(code)) return true
  return false
}

function classify(body: ErrorBody | undefined, rawMessage: string, mode: "render" | "notice"): FailureCategory {
  const codes = codeSet(body)
  const meta = body ? bodyDiagnostics(body.metadata) : {}
  const haystack = meta.detail ? `${rawMessage}\n${meta.detail}` : rawMessage
  const isUserValidation = body?.kind === "validation" || body?.kind === "usage"

  // A function's own no, written for the person: whatever words are in it, they stay.
  if (codes.has("request_refused")) return "human"
  if (codes.has("machine_lost")) return "machine_lost"
  // Whatever refused the connection: its words would read as a download's.
  if (codes.has("machine_unreachable")) return "machine_silent"
  if (hasAny(codes, MISSING_WEIGHTS_CODES) || MISSING_WEIGHTS_RE.test(haystack)) return "missing_weights"
  if (codes.has("gpu_handover_failed")) return "execution_failed"
  if (hasAny(codes, RAM_CODES)) return "out_of_ram"
  if (hasAny(codes, OOM_CODES) || OOM_RE.test(haystack)) return "out_of_memory"
  if (hasAny(codes, DISK_FULL_CODES) || DISK_FULL_RE.test(haystack)) return "disk_full"
  if (hasAny(codes, DISK_FAILED_CODES)) return "disk_failed"
  if (
    mode === "render" &&
    (body?.kind === "credential" || body?.kind === "forbidden" || hasAny(codes, ACCESS_DENIED_CODES) || ACCESS_DENIED_RE.test(haystack))
  ) {
    return "access_denied"
  }
  if (
    mode === "notice" &&
    (hasAny(codes, ACCESS_DENIED_CODES) || (ACCESS_DENIED_RE.test(haystack) && (hasTechnicalMarker(rawMessage) || HTTP_AUTH_STATUS_RE.test(haystack))))
  ) {
    return "access_denied"
  }
  if (hasAny(codes, DOWNLOAD_CODES) || DOWNLOAD_RE.test(haystack)) return "download_failed"
  if (
    (isUserValidation ? hasTechnicalMarker(rawMessage) : looksTechnical(rawMessage)) ||
    (!isUserValidation && hasAny(codes, EXECUTION_CODES)) ||
    (body?.kind === "internal" && mode === "render")
  ) {
    return "execution_failed"
  }
  return "human"
}

/** Which machine didn't answer, as Calcifer names it before the addresses it tried. */
function silent(message: string): string {
  const name = /^(\S+?)(?: hasn't answered\b| isn't answering\b|: )/.exec(message)?.[1]
  return `${name === "local" ? "this computer's machine" : name ?? "the machine"} didn't answer.`
}

/** The run's own words, unless they are technical. */
function said(codes: Set<string>, message: string, otherwise: string): string {
  return hasAny(codes, SAID_CODES) && message && !looksTechnical(message) ? message : otherwise
}

/** Translates a render failure (`asset.failure`) into a clean user-facing headline while preserving the complete raw diagnostic text for the collapsible Details drawer and Copy button. */
export function formatRenderFailure(name: string, failure: ErrorBody): FormattedFailure {
  const stripped = stripAssetPrefix(name, failure.message)
  const category = classify(failure, stripped, "render")
  const rawHeadline = stripped ? `${name} didn't render: ${stripped}` : `${name} didn't render`
  const copy = bodyText({ ...failure, message: rawHeadline })
  const meta = bodyDiagnostics(failure.metadata)
  const remedy = failure.remedy ?? undefined

  switch (category) {
    case "machine_lost": {
      const clean = !looksTechnical(failure.message) && failure.message.trim().length > 0
      const headline = clean ? failure.message.trim() : `${name} didn't render — the machine disconnected during the run.`
      const technical = clean && !meta.detail ? undefined : copy
      return { category, headline, remedy, technical, copy, retryable: true }
    }
    case "machine_silent":
      return { category, headline: `${name} didn't render — ${silent(stripped)}`, remedy, technical: copy, copy, retryable: true }
    case "missing_weights":
      return {
        category,
        headline: `${name} didn't render — model weights weren't fully downloaded on the machine.`,
        remedy,
        technical: copy,
        copy,
        retryable: true,
      }
    case "out_of_memory":
    case "out_of_ram":
      return {
        category,
        headline: `${name} didn't render — ${said(codeSet(failure), stripped, category === "out_of_ram" ? "the machine ran out of RAM." : "the GPU ran out of memory.")}`,
        remedy,
        technical: copy,
        copy,
        retryable: true,
      }
    case "download_failed":
      return {
        category,
        headline: `${name} didn't render — couldn't download model weights.`,
        remedy,
        technical: copy,
        copy,
        retryable: true,
      }
    case "disk_full":
      return {
        category,
        headline: `${name} didn't render — the machine ran out of disk space.`,
        remedy,
        technical: copy,
        copy,
        retryable: false,
      }
    case "disk_failed":
      return {
        category,
        headline: `${name} didn't render — the machine's disk failed.`,
        remedy,
        technical: copy,
        copy,
        retryable: true,
      }
    case "access_denied":
      return {
        category,
        headline: `${name} didn't render — access denied to a private model on TensorHub.`,
        remedy,
        technical: copy,
        copy,
        retryable: false,
      }
    case "execution_failed":
      return {
        category,
        headline: `${name} didn't render — ${said(codeSet(failure), stripped, "the model failed while generating.")}`,
        remedy,
        technical: copy,
        copy,
        retryable: true,
      }
    case "human": {
      const headline = stripped ? `${name} didn't render: ${stripped}` : `${name} didn't render.`
      return {
        category,
        headline,
        remedy,
        technical: meta.detail ? copy : undefined,
        copy,
        retryable: failure.code === UNWRITTEN || !NON_RETRYABLE_KINDS.has(failure.kind) && failure.code !== "version_canceled" && failure.code !== "version_failed",
      }
    }
  }
}

/** Sanitizes a general notification `say(lead, error)` so cryptic runtime/storage/OOM/SHA errors never leak directly into toast headlines while keeping short, human-readable messages untouched. */
export function formatErrorNotice(lead: string, error: unknown): FormattedFailure {
  const body = error instanceof ApiError ? error.body : undefined
  const reason = error instanceof Error ? error.message : typeof error === "string" ? error : undefined
  // A box's own refusal begins with its name, which the lead just said.
  const [whose, ...rest] = reason?.split(": ") ?? []
  const why = rest.length && lead.endsWith(` ${whose}`) ? rest.join(": ") : reason
  const rawCombined = reason && reason !== lead ? `${lead}: ${why}` : lead
  const copy = body ? bodyText({ ...body, message: rawCombined }) : errorText({ message: rawCombined })
  const meta = body ? bodyDiagnostics(body.metadata) : {}
  const remedy = body?.remedy ?? undefined

  // Only inspect `reason` (or `lead` if no separate reason) for technical patterns so clean leads stay intact.
  const inspect = reason ?? lead
  const category = classify(body, inspect, "notice")

  // Keep short, already-human errors verbatim (e.g., "This file isn't an image, video or sound file.").
  if (category === "human" || category === "machine_lost") {
    return {
      category,
      headline: rawCombined,
      remedy,
      technical: meta.detail ? copy : undefined,
      copy,
      retryable: category === "machine_lost",
    }
  }

  // If the lead itself is already the raw cryptic message (e.g. `say(failure.message, new ApiError(0, failure))`), use a clean subject.
  const cleanLead = looksTechnical(lead) || (reason && lead === reason) ? "Operation failed" : lead
  const codes = codeSet(body)
  const modelContext = hasAny(codes, MODEL_CONTEXT_CODES) || MODEL_CONTEXT_RE.test(inspect) || MODEL_CONTEXT_RE.test(lead)

  switch (category) {
    case "machine_silent":
      return { category, headline: `${cleanLead} — ${silent(inspect)}`, remedy, technical: copy, copy, retryable: true }
    case "missing_weights":
      return {
        category,
        headline: `${cleanLead} — model weights weren't fully downloaded on the machine.`,
        remedy,
        technical: copy,
        copy,
        retryable: true,
      }
    case "out_of_memory":
    case "out_of_ram":
      return {
        category,
        headline: `${cleanLead} — ${said(codes, inspect, category === "out_of_ram" ? "the machine ran out of RAM." : "the GPU ran out of memory.")}`,
        remedy,
        technical: copy,
        copy,
        retryable: true,
      }
    case "download_failed":
      return {
        category,
        headline: modelContext
          ? `${cleanLead} — couldn't download model weights.`
          : `${cleanLead} — a network error occurred.`,
        remedy,
        technical: copy,
        copy,
        retryable: true,
      }
    case "disk_full":
      return {
        category,
        headline: `${cleanLead} — the machine ran out of disk space.`,
        remedy,
        technical: copy,
        copy,
        retryable: false,
      }
    case "disk_failed":
      return {
        category,
        headline: `${cleanLead} — ${codes.has("disk_failed") ? "this computer's" : "the machine's"} disk failed.`,
        remedy,
        technical: copy,
        copy,
        retryable: true,
      }
    case "access_denied":
      return {
        category,
        headline: modelContext
          ? `${cleanLead} — access denied to a private model on TensorHub.`
          : `${cleanLead} — permission was denied.`,
        remedy,
        technical: copy,
        copy,
        retryable: false,
      }
    case "execution_failed":
      return {
        category,
        headline: modelContext
          ? `${cleanLead} — ${said(codes, inspect, "the model failed while generating.")}`
          : `${cleanLead} — something went wrong.`,
        remedy,
        technical: copy,
        copy,
        retryable: modelContext,
      }
  }
}
