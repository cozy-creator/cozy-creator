/**
 * Typed error classes for Cozy Creator's HTTP/SSE API.
 */

import type { JsonValue, RunReason, RunRecord } from "./types.ts";

export interface CozyErrorOptions {
  kind?: string;
  code?: string;
  status?: number;
  remedy?: string;
  next?: string[];
  cause?: string;
  retryAfterS?: number;
  metadata?: JsonValue;
}

export class CozyError extends Error {
  readonly kind?: string;
  readonly code?: string;
  readonly status?: number;
  readonly remedy?: string;
  readonly next: string[];
  readonly errorCause?: string;
  readonly retryAfterS?: number;
  readonly metadata?: JsonValue;

  constructor(message: string, options: CozyErrorOptions = {}) {
    super(message);
    this.name = "CozyError";
    this.kind = options.kind;
    this.code = options.code;
    this.status = options.status;
    this.remedy = options.remedy;
    this.next = options.next ? [...options.next] : [];
    this.errorCause = options.cause;
    this.retryAfterS = options.retryAfterS;
    this.metadata = options.metadata;
  }
}

export class CozyAuthError extends CozyError {
  constructor(message: string, options: CozyErrorOptions = {}) {
    super(message, options);
    this.name = "CozyAuthError";
  }
}

export class CozyUnavailableError extends CozyError {
  constructor(message: string, options: CozyErrorOptions = {}) {
    super(message, options);
    this.name = "CozyUnavailableError";
  }
}

export class CozyRunFailedError extends CozyError {
  readonly run: RunRecord;
  readonly reason?: RunReason;
  readonly traceback?: string;

  constructor(message: string, run: RunRecord, reason?: RunReason) {
    super(message, {
      kind: "run_failed",
      code: reason?.code ?? "run_failed",
      remedy: reason?.remedy,
    });
    this.name = "CozyRunFailedError";
    this.run = run;
    this.reason = reason;
    this.traceback = reason?.traceback;
  }
}

export class CozyRunCanceledError extends CozyRunFailedError {
  constructor(message: string, run: RunRecord, reason?: RunReason) {
    super(message, run, reason);
    this.name = "CozyRunCanceledError";
  }
}

function asNonEmptyString(value: unknown): string | undefined {
  return typeof value === "string" && value.length > 0 ? value : undefined;
}

function asInteger(value: unknown): number | undefined {
  return typeof value === "number" && Number.isInteger(value) ? value : undefined;
}

function asStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) {
    return [];
  }
  return value.filter((item): item is string => typeof item === "string");
}

export function errorFromResponse(
  status: number,
  bodyText: string,
  fallbackMessage: string,
): CozyError {
  let kind: string | undefined;
  let code: string | undefined;
  let message = fallbackMessage;
  let remedy: string | undefined;
  let next: string[] = [];
  let cause: string | undefined;
  let retryAfterS: number | undefined;
  let metadata: JsonValue | undefined;

  if (bodyText.trim().length > 0) {
    try {
      const parsed: unknown = JSON.parse(bodyText);
      if (parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) {
        const record = parsed as Record<string, unknown>;
        const nested = record.error;
        const payload =
          nested !== null && typeof nested === "object" && !Array.isArray(nested)
            ? (nested as Record<string, unknown>)
            : record;
        kind = asNonEmptyString(payload.kind);
        code = asNonEmptyString(payload.code);
        message = asNonEmptyString(payload.message) ?? message;
        remedy = asNonEmptyString(payload.remedy);
        next = asStringArray(payload.next);
        cause = asNonEmptyString(payload.cause);
        retryAfterS = asInteger(payload.retry_after_s);
        if (payload.metadata !== undefined) {
          metadata = payload.metadata as JsonValue;
        }
      }
    } catch {
      // Non-JSON error body; keep fallback message.
    }
  }

  const opts: CozyErrorOptions = {
    kind,
    code,
    status,
    remedy,
    next,
    cause,
    retryAfterS,
    metadata,
  };

  if (status === 401 || status === 403 || kind === "credential" || kind === "forbidden") {
    return new CozyAuthError(message, opts);
  }
  if (
    status === 429 ||
    status === 502 ||
    status === 503 ||
    status === 504 ||
    kind === "unavailable" ||
    kind === "capacity"
  ) {
    return new CozyUnavailableError(message, opts);
  }
  return new CozyError(message, opts);
}
