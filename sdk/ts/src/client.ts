/**
 * Zero-dependency HTTP/SSE client for Cozy Creator's local Calcifer API and TensorHub discovery API.
 */

import {
  CozyAuthError,
  CozyError,
  CozyRunCanceledError,
  CozyRunFailedError,
  CozyUnavailableError,
  errorFromResponse,
} from "./errors.ts";
import {
  currentOsUser,
  defaultHolderPath,
  getEnv,
  getProcessTag,
  guessMediaType,
  isProcessAlive,
  openByteSource,
  openFileWriter,
  randomUuid,
  readBinaryFile,
  readTextFile,
  resolveLocalPath,
  sha256Hex,
  sha256StreamFile,
  startCalciferViaCozy,
} from "./runtime.ts";
import { parseSseStream } from "./sse.ts";
import {
  parseHeldMap,
  uploadRanges,
  type ByteSource,
} from "./upload.ts";
import {
  ArtifactRef,
  LocalFile,
  RunResult,
  ScopedArtifact,
  extractStructuredJson,
  normalizeTarget,
  type CallSpec,
  type DiscoverResult,
  type GuideRegistry,
  type HolderInfo,
  type InputValue,
  type JsonObject,
  type JsonValue,
  type OutputItem,
  type PrefetchResult,
  type ProjectInfo,
  type RewriteResult,
  type RouteResult,
  type RunEvent,
  type RunNote,
  type RunRecord,
  type UploadedFile,
  type WorkflowEvent,
  type WorkflowList,
  type WorkflowState,
} from "./types.ts";
import { createModels, type CozyModels, type ModelMediaInput } from "./models.gen.ts";

const MAX_PREPARE_RETRIES = 5;
const MAX_RETRY_ATTEMPTS = 5;
const BACKOFF_FIRST_MS = 1_000;
const BACKOFF_MAX_MS = 16_000;
const BACKOFF_WINDOW_MS = 60_000;
const BACKOFF_MAX_STATED_MS = 60_000;
const WEATHER_STATUSES = new Set([408, 429, 502, 503, 504]);
const TRANSIENT_CODES = new Set([
  "calcifer_unavailable",
  "machine_unreachable",
  "hub_unreachable",
  "hub_slow",
  "file_held",
]);
const CONNECT_ERROR_CODES = new Set([
  "ECONNREFUSED",
  "UND_ERR_CONNECT_TIMEOUT",
  "EHOSTUNREACH",
  "ENETUNREACH",
  "ENOTFOUND",
  "EAI_AGAIN",
]);
const TIMEOUT_ERROR_CODES = new Set([
  "UND_ERR_HEADERS_TIMEOUT",
  "UND_ERR_BODY_TIMEOUT",
  "ETIMEDOUT",
]);
const UNRETRIED_REMEDY =
  "Not retried; check whether the operation completed before repeating it.";
const SCHEME_RE = /^[A-Za-z][A-Za-z0-9+.-]*:/;

type TransportFailurePhase = "connect" | "timeout" | "transport";

class TransportFailure extends Error {
  readonly error: CozyUnavailableError;
  readonly phase: TransportFailurePhase;

  constructor(error: CozyUnavailableError, phase: TransportFailurePhase) {
    super(error.message);
    this.name = "TransportFailure";
    this.error = error;
    this.phase = phase;
  }
}

/** What a run's text outputs have said: each word once, and all of them one attempt's, for a later one starts them over. */
class Said {
  private attempt = 0;
  private readonly items = new Map<string, { index: number; text: string; bytes: number }>();

  hear(event: RunEvent): void {
    const { attempt, delta } = event;
    if (attempt === undefined || delta === undefined || attempt < this.attempt) {
      return;
    }
    if (attempt > this.attempt) {
      this.attempt = attempt;
      this.items.clear();
    }
    if (event.type !== "output_text.delta") {
      return;
    }
    const index = event.output_index ?? 0;
    const key = `${index}/${event.item_id ?? ""}`;
    const item = this.items.get(key) ?? { index, text: "", bytes: 0 };
    const known = item.bytes - (event.byte_offset ?? item.bytes);
    if (known >= 0) {
      const added = new TextEncoder().encode(delta).subarray(known);
      item.text += new TextDecoder().decode(added);
      item.bytes += added.length;
    }
    this.items.set(key, item);
  }

  text(): string {
    const items = [...this.items.values()].sort((a, b) => a.index - b.index);
    return items.map((item) => item.text).join("");
  }
}

class CallBackoff {
  private made = 1;
  private nextDelayMs = BACKOFF_FIRST_MS;
  private readonly beganMs = Date.now();

  consumeImmediate(): boolean {
    if (this.made >= MAX_RETRY_ATTEMPTS) {
      return false;
    }
    this.made += 1;
    return true;
  }

  nextWaitMs(statedS?: number): number | undefined {
    if (this.made >= MAX_RETRY_ATTEMPTS) {
      return undefined;
    }
    let pauseMs: number;
    if (statedS !== undefined && Number.isFinite(statedS) && statedS >= 0) {
      pauseMs = Math.min(statedS * 1_000, BACKOFF_MAX_STATED_MS);
    } else {
      pauseMs = Math.min(
        this.nextDelayMs + this.nextDelayMs * Math.random(),
        BACKOFF_MAX_MS,
      );
    }
    if (Date.now() - this.beganMs + pauseMs >= BACKOFF_WINDOW_MS) {
      return undefined;
    }
    this.made += 1;
    this.nextDelayMs = Math.min(this.nextDelayMs * 2, BACKOFF_MAX_MS);
    return pauseMs;
  }
}

function isRepeatable(
  method: string,
  headers?: Record<string, string>,
  idempotent = false,
): boolean {
  if (idempotent) {
    return true;
  }
  const upper = method.toUpperCase();
  if (upper === "GET" || upper === "HEAD" || upper === "PUT" || upper === "DELETE") {
    return true;
  }
  if (headers) {
    for (const [key, value] of Object.entries(headers)) {
      if (key.toLowerCase() === "idempotency-key" && value.trim().length > 0) {
        return true;
      }
    }
  }
  return false;
}

function isTransientHttpError(err: CozyError): boolean {
  if (err.status === undefined || !WEATHER_STATUSES.has(err.status)) {
    return false;
  }
  if (!err.code || TRANSIENT_CODES.has(err.code)) {
    return true;
  }
  return err.kind === "unavailable" && err.errorCause !== undefined && err.errorCause === err.code;
}

function parseRetryAfterHeader(value: string | null): number | undefined {
  if (!value) {
    return undefined;
  }
  const trimmed = value.trim();
  if (!/^\d+(\.\d+)?$/.test(trimmed)) {
    return undefined;
  }
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : undefined;
}

function withUnretriedRemedy(err: CozyError): CozyError {
  if (err.remedy) {
    return err;
  }
  const opts = {
    kind: err.kind,
    code: err.code,
    status: err.status,
    remedy: UNRETRIED_REMEDY,
    next: err.next,
    cause: err.errorCause,
    retryAfterS: err.retryAfterS,
    metadata: err.metadata,
  };
  if (err instanceof CozyUnavailableError) {
    return new CozyUnavailableError(err.message, opts);
  }
  if (err instanceof CozyAuthError) {
    return new CozyAuthError(err.message, opts);
  }
  return new CozyError(err.message, opts);
}

function withRetryAfterS(err: CozyError, retryAfterS: number): CozyError {
  if (err.retryAfterS !== undefined) {
    return err;
  }
  const opts = {
    kind: err.kind,
    code: err.code,
    status: err.status,
    remedy: err.remedy,
    next: err.next,
    cause: err.errorCause,
    retryAfterS,
    metadata: err.metadata,
  };
  if (err instanceof CozyUnavailableError) {
    return new CozyUnavailableError(err.message, opts);
  }
  if (err instanceof CozyAuthError) {
    return new CozyAuthError(err.message, opts);
  }
  return new CozyError(err.message, opts);
}

function classifyFetchError(err: unknown): TransportFailurePhase {
  const queue: unknown[] = [err];
  const seen = new Set<unknown>();
  const codes: string[] = [];
  const names: string[] = [];
  const messages: string[] = [];

  while (queue.length > 0 && seen.size < 16) {
    const current = queue.shift();
    if (current === null || current === undefined || seen.has(current)) {
      continue;
    }
    seen.add(current);
    if (typeof current === "object") {
      const rec = current as Record<string, unknown>;
      if (typeof rec.code === "string" && rec.code.length > 0) {
        codes.push(rec.code);
      }
      if (typeof rec.name === "string" && rec.name.length > 0) {
        names.push(rec.name);
      }
      if (typeof rec.message === "string" && rec.message.length > 0) {
        messages.push(rec.message);
      }
      if (rec.cause !== undefined) {
        queue.push(rec.cause);
      }
      if (Array.isArray(rec.errors)) {
        for (const nested of rec.errors) {
          queue.push(nested);
        }
      }
    }
  }

  for (const code of codes) {
    if (CONNECT_ERROR_CODES.has(code)) {
      return "connect";
    }
  }
  for (const code of codes) {
    if (TIMEOUT_ERROR_CODES.has(code)) {
      return "timeout";
    }
  }
  for (const name of names) {
    if (name === "TimeoutError") {
      return "timeout";
    }
  }
  for (const msg of messages) {
    if (/ECONNREFUSED|connection refused/i.test(msg)) {
      return "connect";
    }
  }
  return "transport";
}

export interface CozyClientOptions {
  baseUrl?: string;
  token?: string;
  holderPath?: string;
  project?: string;
  projectDir?: string;
  processName?: string;
  fetch?: typeof globalThis.fetch;
}

export interface RunOptions {
  input?: Record<string, InputValue>;
  inputs?: Record<string, InputValue>;
  project?: string;
  on?: string | string[];
  hub?: string;
  schema?: JsonObject;
  loras?: string[];
  gpus?: number;
  lane?: string;
  warm?: string;
  idempotencyKey?: string;
  wait?: boolean;
  onEvent?: (event: RunEvent) => void;
  signal?: AbortSignal;
}

export interface JoinAllOptions {
  maxConcurrency?: number;
  signal?: AbortSignal;
}

export interface AskJsonOptions {
  prompt: string;
  model?: string;
  system?: string;
  images?: ModelMediaInput[];
  schema?: JsonObject;
  maxTokens?: number;
  temperature?: number;
  project?: string;
  on?: string | string[];
  signal?: AbortSignal;
}

export interface WorkflowLaunchOptions {
  wasm: Uint8Array | LocalFile | string;
  id?: string;
  name?: string;
  params?: JsonObject;
  inputs?: Record<string, ScopedArtifact | ArtifactRef | LocalFile | Uint8Array | string>;
  timeoutS?: number;
  machine?: string;
  signal?: AbortSignal;
}

export interface WorkflowQueryOptions {
  machine?: string;
  signal?: AbortSignal;
}

export interface WorkflowWatchOptions {
  machine?: string;
  after?: number;
  onEvent?: (event: WorkflowEvent) => void;
  signal?: AbortSignal;
}

export interface WorkflowOutputOptions {
  machine?: string;
  dest?: string;
  signal?: AbortSignal;
}

export interface RewriteOptions {
  tool?: string;
  model?: string;
  mode?: string;
  aspectRatio?: string;
  project?: string;
  modelTags?: string[];
  field?: string;
  includeImages?: boolean;
  supportsNegative?: boolean;
  onDelta?: (delta: JsonObject) => void;
  signal?: AbortSignal;
}

export interface RouteOptions {
  kind?: string;
  capability?: string;
  style?: string;
  model?: string;
  project?: string;
  hub?: string;
  maxVramGb?: number;
  params?: JsonObject;
  references?: JsonObject[];
  refreshCatalog?: boolean;
  signal?: AbortSignal;
}

export interface GuideOptions {
  lineage?: string;
  family?: string;
  signal?: AbortSignal;
}

export interface DiscoverOptions {
  q?: string;
  capability?: string;
  style?: string;
  kind?: string;
  lineage?: string;
  nsfw?: string;
  limit?: number;
  signal?: AbortSignal;
}

export interface PrefetchOptions {
  on?: string;
  machine?: string;
  hub?: string;
  lane?: string;
  signal?: AbortSignal;
}

interface ResolvedConnection {
  baseUrl: string;
  token?: string;
}

export function normalizeBaseUrl(raw: string, allowImplicitHttp = false): string {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    throw new CozyError("URL cannot be empty.", { kind: "usage", code: "invalid_url" });
  }
  const candidate =
    allowImplicitHttp && !SCHEME_RE.test(trimmed) ? `http://${trimmed}` : trimmed;
  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    throw new CozyError(
      `Invalid HTTP(S) URL: ${JSON.stringify(raw)}. Only http:// and https:// URLs are allowed.`,
      { kind: "usage", code: "invalid_url" },
    );
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new CozyError(
      `Invalid HTTP(S) URL scheme ${JSON.stringify(parsed.protocol)} in ${JSON.stringify(raw)}. Only http:// and https:// URLs are allowed.`,
      { kind: "usage", code: "invalid_url" },
    );
  }
  if (!parsed.hostname) {
    throw new CozyError(`Invalid HTTP(S) URL: ${JSON.stringify(raw)}.`, {
      kind: "usage",
      code: "invalid_url",
    });
  }
  return `${parsed.origin}${parsed.pathname}`.replace(/\/+$/, "");
}

function encodeSegment(segment: string): string {
  return encodeURIComponent(segment);
}

function isMaintenanceTarget(target: string): boolean {
  return target.startsWith("cozy/");
}

function mergeOutputs(existing: OutputItem[], updated: OutputItem): OutputItem[] {
  const next = [...existing];
  const idx = next.findIndex(
    (item) => item.id === updated.id || (item.name === updated.name && item.index === updated.index),
  );
  if (idx >= 0) {
    next[idx] = updated;
  } else {
    next.push(updated);
  }
  return next;
}

function sleepWithSignal(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    const onAbort = () => {
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export async function readHolder(holderPath?: string): Promise<HolderInfo> {
  const resolvedPath = holderPath ?? (await defaultHolderPath());
  if (!resolvedPath) {
    throw new CozyUnavailableError(
      "Cannot auto-discover Calcifer lock holder in this runtime; pass `baseUrl` or set COZY_API_URL.",
      { kind: "unavailable", code: "calcifer_not_running" },
    );
  }
  let raw: string;
  try {
    raw = (await readTextFile(resolvedPath)).trim();
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new CozyUnavailableError(
      `Calcifer is not running (cannot read lock holder at ${resolvedPath}: ${detail}).`,
      {
        kind: "unavailable",
        code: "calcifer_not_running",
        remedy: "Start Cozy / Calcifer or set COZY_API_URL.",
      },
    );
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new CozyUnavailableError(
      `Calcifer lock holder at ${resolvedPath} is not valid JSON: ${detail}`,
      { kind: "unavailable", code: "calcifer_holder_invalid" },
    );
  }

  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new CozyUnavailableError(
      `Calcifer lock holder at ${resolvedPath} must be a JSON object.`,
      { kind: "unavailable", code: "calcifer_holder_invalid" },
    );
  }
  const obj = parsed as Record<string, unknown>;
  if (typeof obj.address !== "string" || obj.address.trim().length === 0) {
    throw new CozyUnavailableError(
      `Calcifer lock holder at ${resolvedPath} is missing \`address\`.`,
      { kind: "unavailable", code: "calcifer_holder_invalid" },
    );
  }
  return {
    address: obj.address.trim(),
    token: typeof obj.token === "string" ? obj.token : "",
    pid: typeof obj.pid === "number" ? obj.pid : 0,
    version: typeof obj.version === "string" ? obj.version : "",
    started_at_ms: typeof obj.started_at_ms === "number" ? obj.started_at_ms : 0,
  };
}

export class CozyClient {
  private readonly explicitBaseUrl?: string;
  private readonly explicitToken?: string;
  private readonly holderPath?: string;
  private readonly defaultProject?: string;
  private readonly projectDir?: string;
  private resolvedProjectCache?: string;
  private readonly processHeader: string;
  private readonly fetchImpl: typeof globalThis.fetch;
  private cachedConnection?: ResolvedConnection & { pid?: number; fromHolder: boolean };
  private triedStart = false;
  private readonly memoStore = new Map<string, JsonValue>();
  private cachedModels?: CozyModels;
  private cachedWorkflows?: WorkflowsClient;

  constructor(options: CozyClientOptions = {}) {
    if (options.baseUrl !== undefined && options.baseUrl.trim().length > 0) {
      this.explicitBaseUrl = normalizeBaseUrl(options.baseUrl, false);
    }
    this.explicitToken = options.token?.trim() || undefined;
    this.holderPath = options.holderPath;
    this.defaultProject = options.project?.trim() || getEnv("COZY_PROJECT");
    this.projectDir = options.projectDir?.trim() || undefined;
    this.processHeader = options.processName ?? getProcessTag();
    this.fetchImpl = options.fetch ?? globalThis.fetch;
  }

  private usesHolder(): boolean {
    return !this.explicitBaseUrl && !getEnv("COZY_API_URL");
  }

  invalidateConnection(): void {
    this.cachedConnection = undefined;
  }

  async resolveConnection(fresh = false): Promise<ResolvedConnection> {
    if (!fresh && this.cachedConnection) {
      return this.cachedConnection;
    }
    const envUrl = getEnv("COZY_API_URL");
    const envToken = getEnv("COZY_API_TOKEN");
    const url = this.explicitBaseUrl ?? (envUrl ? normalizeBaseUrl(envUrl, false) : undefined);
    const token = this.explicitToken ?? envToken;
    if (url) {
      this.cachedConnection = { baseUrl: url, token, fromHolder: false };
      return this.cachedConnection;
    }
    const holder = await readHolder(this.holderPath);
    this.cachedConnection = {
      baseUrl: normalizeBaseUrl(holder.address, true),
      token: token ?? (holder.token || undefined),
      pid: holder.pid,
      fromHolder: true,
    };
    return this.cachedConnection;
  }

  private async requestTo(
    baseUrl: string,
    token: string | undefined,
    method: string,
    path: string,
    options: {
      query?: Record<string, string | undefined>;
      body?: string | Uint8Array;
      contentType?: string;
      accept?: string;
      headers?: Record<string, string>;
      signal?: AbortSignal;
    } = {},
  ): Promise<Response> {
    const url = new URL(`${baseUrl}${path}`);
    if (options.query) {
      for (const [k, v] of Object.entries(options.query)) {
        if (v !== undefined && v.length > 0) {
          url.searchParams.set(k, v);
        }
      }
    }

    const headers = new Headers();
    headers.set("Accept", options.accept ?? "application/json");
    headers.set("Cozy-Process", this.processHeader);
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }
    if (options.contentType) {
      headers.set("Content-Type", options.contentType);
    }
    if (options.headers) {
      for (const [k, v] of Object.entries(options.headers)) {
        headers.set(k, v);
      }
    }

    let requestBody: BodyInit | undefined;
    if (typeof options.body === "string") {
      requestBody = options.body;
    } else if (options.body instanceof Uint8Array) {
      const copy = new Uint8Array(options.body.byteLength);
      copy.set(options.body);
      requestBody = copy;
    }

    let response: Response;
    try {
      response = await this.fetchImpl(url.toString(), {
        method,
        headers,
        body: requestBody,
        redirect: "error",
        signal: options.signal,
      });
    } catch (err) {
      if (options.signal?.aborted) {
        throw err;
      }
      const detail = err instanceof Error ? err.message : String(err);
      const phase = classifyFetchError(err);
      if (phase === "timeout") {
        throw new TransportFailure(
          new CozyUnavailableError(`Request ${method} ${path} to ${baseUrl} timed out: ${detail}`, {
            kind: "unavailable",
            code: "request_timeout",
          }),
          "timeout",
        );
      }
      throw new TransportFailure(
        new CozyUnavailableError(`Could not reach API at ${baseUrl}: ${detail}`, {
          kind: "unavailable",
          code: "calcifer_unreachable",
          remedy: "Check that Calcifer is running or verify COZY_API_URL.",
        }),
        phase,
      );
    }

    if (!response.ok) {
      const bodyText = await response.text().catch(() => "");
      let err = errorFromResponse(
        response.status,
        bodyText,
        `${method} ${path} failed: HTTP ${response.status} ${response.statusText}`,
      );
      if (err.retryAfterS === undefined) {
        const retryAfter = parseRetryAfterHeader(response.headers.get("retry-after"));
        if (retryAfter !== undefined) {
          err = withRetryAfterS(err, retryAfter);
        }
      }
      throw err;
    }
    return response;
  }

  /**
   * Bounded retry/start helper matching CLI's `Backoff::call()` and `calcifer_client.rs`:
   * - If the lock holder is missing or its pid exited, asks installed `cozy config list --json --yes`
   *   once; if auto-start fails or no live Calcifer exists, stops immediately (never looping on stale holders).
   * - If a live Calcifer is restarting, backs off within a bounded 5-attempt / 60s budget.
   * - Never retries `403 not_own_page` / `other_user` or caller abort.
   */
  private async waitForCalcifer(
    backoff: CallBackoff,
    signal?: AbortSignal,
    options: { allowStart?: boolean; forceStart?: boolean; statedS?: number } = {},
  ): Promise<boolean> {
    if (signal?.aborted) {
      return false;
    }
    this.invalidateConnection();
    if (!this.usesHolder()) {
      return false;
    }
    const allowStart = options.allowStart ?? true;
    let holderAlive = false;
    try {
      const holder = await readHolder(this.holderPath);
      holderAlive = holder.pid > 0 && isProcessAlive(holder.pid);
    } catch {
      holderAlive = false;
    }
    if (!holderAlive) {
      if (allowStart && !this.triedStart && this.holderPath === undefined) {
        this.triedStart = true;
        const started = await startCalciferViaCozy();
        if (!started || signal?.aborted) {
          return false;
        }
        return backoff.consumeImmediate();
      }
      return false;
    }
    if (options.forceStart && allowStart && !this.triedStart && this.holderPath === undefined) {
      // Recycled-PID safeguard: let `cozy` check the real kernel lock and start Calcifer if free.
      this.triedStart = true;
      const started = await startCalciferViaCozy();
      if (started && !signal?.aborted) {
        return backoff.consumeImmediate();
      }
    }
    const delayMs = backoff.nextWaitMs(options.statedS);
    if (delayMs === undefined) {
      return false;
    }
    await sleepWithSignal(delayMs, signal);
    return !signal?.aborted;
  }

  private async request(
    method: string,
    path: string,
    options: {
      query?: Record<string, string | undefined>;
      body?: string | Uint8Array;
      contentType?: string;
      accept?: string;
      headers?: Record<string, string>;
      signal?: AbortSignal;
      idempotent?: boolean;
    } = {},
  ): Promise<Response> {
    const repeatable = isRepeatable(method, options.headers, options.idempotent ?? false);
    let refetchedAuth = false;
    let connectFailures = 0;
    const backoff = new CallBackoff();
    for (let attempt = 0; ; attempt += 1) {
      let conn: ResolvedConnection;
      try {
        conn = await this.resolveConnection(attempt > 0);
      } catch (err) {
        if (await this.waitForCalcifer(backoff, options.signal, { allowStart: true })) {
          continue;
        }
        throw err;
      }
      try {
        const res = await this.requestTo(conn.baseUrl, conn.token, method, path, options);
        this.triedStart = false;
        return res;
      } catch (err) {
        if (options.signal?.aborted) {
          throw err instanceof TransportFailure ? err.error : err;
        }
        if (
          err instanceof CozyAuthError &&
          err.status === 401 &&
          !refetchedAuth &&
          this.usesHolder() &&
          !this.explicitToken
        ) {
          // Calcifer restarted with a new bearer token: re-read holder and retry at once (cl-1362).
          refetchedAuth = true;
          this.invalidateConnection();
          continue;
        }
        if (
          err instanceof CozyError &&
          err.status === 403 &&
          (err.code === "not_own_page" || err.code === "other_user")
        ) {
          throw err;
        }
        if (err instanceof TransportFailure) {
          if (err.phase === "connect") {
            connectFailures += 1;
            const canRetry = await this.waitForCalcifer(backoff, options.signal, {
              allowStart: true,
              forceStart: connectFailures >= 2,
            });
            if (canRetry) {
              continue;
            }
            throw err.error;
          }
          if (!repeatable) {
            throw withUnretriedRemedy(err.error);
          }
          if (err.phase === "timeout") {
            const delayMs = backoff.nextWaitMs();
            if (delayMs === undefined) {
              throw err.error;
            }
            await sleepWithSignal(delayMs, options.signal);
            if (options.signal?.aborted) {
              throw err.error;
            }
            if (this.usesHolder()) {
              this.invalidateConnection();
            }
            continue;
          }
          if (this.usesHolder()) {
            const canRetry = await this.waitForCalcifer(backoff, options.signal, {
              allowStart: true,
            });
            if (canRetry) {
              continue;
            }
            throw err.error;
          }
          const delayMs = backoff.nextWaitMs();
          if (delayMs === undefined) {
            throw err.error;
          }
          await sleepWithSignal(delayMs, options.signal);
          if (options.signal?.aborted) {
            throw err.error;
          }
          continue;
        }
        if (err instanceof CozyError && err.status !== undefined && WEATHER_STATUSES.has(err.status)) {
          const restarting = err.code === "calcifer_stopping";
          const transient = isTransientHttpError(err);
          if (!(restarting || (repeatable && transient))) {
            throw transient && !repeatable ? withUnretriedRemedy(err) : err;
          }
          const delayMs = backoff.nextWaitMs(err.retryAfterS);
          if (delayMs === undefined) {
            throw err;
          }
          await sleepWithSignal(delayMs, options.signal);
          if (options.signal?.aborted) {
            throw err;
          }
          if (this.usesHolder()) {
            this.invalidateConnection();
          }
          continue;
        }
        throw err;
      }
    }
  }

  private async requestJson<T>(
    method: string,
    path: string,
    options: {
      query?: Record<string, string | undefined>;
      payload?: JsonValue;
      headers?: Record<string, string>;
      signal?: AbortSignal;
      idempotent?: boolean;
    } = {},
  ): Promise<T> {
    const body = options.payload !== undefined ? JSON.stringify(options.payload) : undefined;
    const response = await this.request(method, path, {
      query: options.query,
      body,
      contentType: body !== undefined ? "application/json" : undefined,
      headers: options.headers,
      signal: options.signal,
      idempotent: options.idempotent,
    });
    const text = await response.text();
    if (text.trim().length === 0) {
      return {} as T;
    }
    try {
      return JSON.parse(text) as T;
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      throw new CozyError(`${method} ${path} returned non-JSON body: ${detail}`, {
        kind: "internal",
        code: "invalid_response",
      });
    }
  }

  async status(signal?: AbortSignal): Promise<JsonObject> {
    return this.requestJson<JsonObject>("GET", "/v1/status", { signal });
  }

  async listProjects(options: { limit?: number; signal?: AbortSignal } = {}): Promise<ProjectInfo[]> {
    const data = await this.requestJson<{ projects?: ProjectInfo[] }>("GET", "/v1/projects", {
      query: options.limit && options.limit > 0 ? { limit: String(options.limit) } : undefined,
      signal: options.signal,
    });
    return Array.isArray(data.projects) ? data.projects : [];
  }

  /** Verifies `/v1/status` reports this OS account before sending any secret (CL-15). */
  private async verifyOwnAccount(signal?: AbortSignal): Promise<void> {
    const status = await this.requestJson<{ os_user?: string }>("GET", "/v1/status", { signal });
    const ownUser = await currentOsUser();
    if (!ownUser || typeof status.os_user !== "string" || status.os_user !== ownUser) {
      throw new CozyAuthError(
        "The Cozy answering here runs as another account on this computer, so nothing secret was sent to it.",
        {
          kind: "forbidden",
          code: "secret_other_account",
        },
      );
    }
  }

  async ensureProject(
    projectPath: string,
    options: { unencrypted?: boolean; passphrase?: string; signal?: AbortSignal } = {},
  ): Promise<string> {
    const unencrypted = options.unencrypted ?? true;
    const payload: JsonObject = {
      path: projectPath,
      unencrypted,
    };
    if (options.passphrase !== undefined) {
      await this.verifyOwnAccount(options.signal);
      payload.passphrase = options.passphrase;
    }
    // Calcifer refuses Idempotency-Key on encrypted project creation (`vault_idempotency`).
    const headers = unencrypted ? { "Idempotency-Key": randomUuid() } : undefined;
    try {
      const created = await this.requestJson<{ id?: string }>("POST", "/v1/projects", {
        payload,
        headers,
        signal: options.signal,
      });
      return typeof created.id === "string" && created.id.length > 0 ? created.id : projectPath;
    } catch (err) {
      if (err instanceof CozyError && err.code === "project_exists") {
        return projectPath;
      }
      throw err;
    }
  }

  private async resolveProject(
    project: string | undefined,
    autoDiscover: boolean,
    signal?: AbortSignal,
  ): Promise<string | undefined> {
    if (project && project.trim().length > 0) {
      return project.trim();
    }
    if (this.defaultProject) {
      return this.defaultProject;
    }
    if (this.resolvedProjectCache) {
      return this.resolvedProjectCache;
    }
    if (this.projectDir) {
      const absoluteDir = await resolveLocalPath(this.projectDir);
      const resolved = await this.ensureProject(absoluteDir, { signal });
      this.resolvedProjectCache = resolved;
      return resolved;
    }
    if (autoDiscover) {
      const projects = await this.listProjects({ limit: 1, signal });
      if (projects.length > 0 && projects[0].id) {
        this.resolvedProjectCache = projects[0].id;
        return projects[0].id;
      }
    }
    return undefined;
  }

  /** Queries Calcifer for held byte ranges across a batch of digests (`POST /v1/{project-}files/held`). */
  async heldRanges(
    digests: string[],
    options: { project?: string; signal?: AbortSignal } = {},
  ): Promise<Map<string, [number, number][]>> {
    if (digests.length === 0) {
      return new Map();
    }
    const effectiveProject = await this.resolveProject(options.project, false, options.signal);
    const path = effectiveProject ? "/v1/project-files/held" : "/v1/files/held";
    const query = effectiveProject ? { project: effectiveProject } : undefined;
    try {
      const raw = await this.requestJson<JsonValue>("POST", path, {
        query,
        payload: { digests },
        signal: options.signal,
        idempotent: true,
      });
      return parseHeldMap(raw);
    } catch (err) {
      // Back-compat with lightweight test servers that don't serve `/held`.
      if (err instanceof CozyError && (err.status === 404 || err.status === 405)) {
        return new Map();
      }
      throw err;
    }
  }

  /**
   * Streams a local file or byte buffer to Calcifer by SHA-256 content address (cl-1362):
   * hashes incrementally from disk (no 2 GiB buffer limit), checks `held` first so already-held
   * files transfer zero bytes, and PUTs only missing 64 MiB `Content-Range` parts.
   */
  async uploadFile(
    source: string | LocalFile | Uint8Array,
    options: {
      project?: string;
      mediaType?: string;
      signal?: AbortSignal;
      initialHeld?: [number, number][];
    } = {},
  ): Promise<UploadedFile> {
    const effectiveProject = await this.resolveProject(options.project, false, options.signal);
    let mediaType: string;
    let digest: string;
    let size: number;
    let byteSource: ByteSource;
    let closeSource: (() => Promise<void>) | undefined;

    if (source instanceof Uint8Array) {
      const bytes = source;
      mediaType = options.mediaType ?? "application/octet-stream";
      digest = `sha256:${await sha256Hex(bytes)}`;
      size = bytes.byteLength;
      byteSource = {
        size,
        async slice(start: number, end: number): Promise<Uint8Array> {
          return bytes.subarray(start, end);
        },
      };
    } else {
      const filePath = source instanceof LocalFile ? source.path : source;
      mediaType =
        options.mediaType ??
        (source instanceof LocalFile ? source.mediaType : undefined) ??
        guessMediaType(filePath);
      try {
        const hashed = await sha256StreamFile(filePath);
        digest = hashed.digest;
        size = hashed.size;
        const opened = await openByteSource(filePath);
        byteSource = opened.source;
        closeSource = opened.close;
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        throw new CozyError(`Cannot read input file ${filePath}: ${detail}`, {
          kind: "validation",
          code: "input_unreadable",
        });
      }
    }

    const path = effectiveProject
      ? `/v1/project-files/${encodeSegment(digest)}`
      : `/v1/files/${encodeSegment(digest)}`;
    const query = effectiveProject ? { project: effectiveProject } : undefined;
    let uploaded: UploadedFile = { digest, length: size, media_type: mediaType };

    try {
      await uploadRanges({
        source: byteSource,
        partBytes: 64 * 1024 * 1024,
        signal: options.signal,
        initialHeld: options.initialHeld,
        held: async () => (await this.heldRanges([digest], { project: effectiveProject, signal: options.signal })).get(digest) ?? [],
        put: async (chunk, offset, total) => {
          const headers: Record<string, string> = {};
          if (total > 0) {
            headers["Content-Range"] = `bytes ${offset}-${offset + chunk.byteLength - 1}/${total}`;
          }
          const response = await this.request("PUT", path, {
            query,
            body: chunk,
            contentType: mediaType,
            headers,
            signal: options.signal,
          });
          if (response.status === 204) {
            return false;
          }
          const text = await response.text();
          if (text.trim().length > 0) {
            try {
              const parsed = JSON.parse(text) as Partial<UploadedFile>;
              uploaded = {
                digest: typeof parsed.digest === "string" ? parsed.digest : digest,
                length: typeof parsed.length === "number" ? parsed.length : size,
                media_type: typeof parsed.media_type === "string" ? parsed.media_type : mediaType,
              };
            } catch {
              // Keep local metadata.
            }
          }
          return true;
        },
      });
    } finally {
      if (closeSource) {
        await closeSource().catch(() => {});
      }
    }
    return uploaded;
  }

  /** Typed endpoint helpers generated from `cozy-model-catalog` (`models.gen.ts`). */
  get models(): CozyModels {
    if (!this.cachedModels) {
      this.cachedModels = createModels(this);
    }
    return this.cachedModels;
  }

  /** Client for Calcifer / Engine's detached sandboxed `.wasm` workflow API (`/v1/workflows`). */
  get workflows(): WorkflowsClient {
    if (!this.cachedWorkflows) {
      this.cachedWorkflows = new WorkflowsClient(this);
    }
    return this.cachedWorkflows;
  }

  private collectUploadSources(
    value: InputValue,
    out: (LocalFile | Uint8Array)[],
  ): void {
    if (value instanceof LocalFile || value instanceof Uint8Array) {
      out.push(value);
      return;
    }
    if (
      value === null ||
      typeof value !== "object" ||
      value instanceof ArtifactRef ||
      value instanceof ScopedArtifact
    ) {
      return;
    }
    if (Array.isArray(value)) {
      for (const item of value) {
        this.collectUploadSources(item, out);
      }
      return;
    }
    for (const v of Object.values(value)) {
      this.collectUploadSources(v, out);
    }
  }

  private async prepareValue(
    value: InputValue,
    project: string | undefined,
    signal: AbortSignal | undefined,
    preheld?: Map<LocalFile | Uint8Array, { digest: string; held: [number, number][] }>,
  ): Promise<JsonValue> {
    if (value instanceof ScopedArtifact) {
      return value.toWire();
    }
    if (value instanceof ArtifactRef) {
      return value.toWire();
    }
    if (value instanceof LocalFile || value instanceof Uint8Array) {
      const info = preheld?.get(value);
      const uploaded = await this.uploadFile(value, {
        project,
        signal,
        initialHeld: info?.held,
      });
      return uploaded.digest;
    }
    if (value === null || typeof value !== "object") {
      return value;
    }
    if (Array.isArray(value)) {
      const out: JsonValue[] = [];
      for (const item of value) {
        out.push(await this.prepareValue(item, project, signal, preheld));
      }
      return out;
    }
    const out: JsonObject = {};
    for (const [k, v] of Object.entries(value)) {
      out[k] = await this.prepareValue(v, project, signal, preheld);
    }
    return out;
  }

  async run<TJson = JsonValue>(
    target: string,
    options: RunOptions = {},
  ): Promise<RunResult<TJson>> {
    const canonicalTarget = normalizeTarget(target);
    const needsProject = options.warm === undefined && !isMaintenanceTarget(canonicalTarget);
    const effectiveProject = await this.resolveProject(
      options.project,
      needsProject,
      options.signal,
    );
    if (needsProject && !effectiveProject) {
      throw new CozyError("Running a package function requires a Cozy project.", {
        kind: "usage",
        code: "project_required",
        remedy:
          "Pass `project`, set COZY_PROJECT, configure `projectDir`, or create a project with `cozy new`.",
      });
    }

    const rawInputs = options.input ?? options.inputs;
    const preparedInput: JsonObject = {};
    if (rawInputs) {
      // Batch-query `held` once for all input files in this run (cl-1362).
      const sources: (LocalFile | Uint8Array)[] = [];
      for (const v of Object.values(rawInputs)) {
        this.collectUploadSources(v, sources);
      }
      const preheld = new Map<LocalFile | Uint8Array, { digest: string; held: [number, number][] }>();
      if (sources.length > 0) {
        const digests: string[] = [];
        const bySource = new Map<LocalFile | Uint8Array, string>();
        for (const src of sources) {
          let d: string;
          if (src instanceof Uint8Array) {
            d = `sha256:${await sha256Hex(src)}`;
          } else {
            try {
              d = (await sha256StreamFile(src.path)).digest;
            } catch (err) {
              const detail = err instanceof Error ? err.message : String(err);
              throw new CozyError(`Cannot read input file ${src.path}: ${detail}`, {
                kind: "validation",
                code: "input_unreadable",
              });
            }
          }
          bySource.set(src, d);
          if (!digests.includes(d)) {
            digests.push(d);
          }
        }
        const heldMap = await this.heldRanges(digests, {
          project: effectiveProject,
          signal: options.signal,
        });
        for (const [src, d] of bySource.entries()) {
          preheld.set(src, { digest: d, held: heldMap.get(d) ?? [] });
        }
      }
      for (const [k, v] of Object.entries(rawInputs)) {
        preparedInput[k] = await this.prepareValue(v, effectiveProject, options.signal, preheld);
      }
    }
    if (options.schema !== undefined) {
      preparedInput.schema = { ...options.schema };
    }

    const body: JsonObject = { target: canonicalTarget };
    if (Object.keys(preparedInput).length > 0) {
      body.input = preparedInput;
    }
    if (options.on !== undefined) {
      body.on = typeof options.on === "string" ? [options.on] : [...options.on];
    }
    if (options.hub) {
      body.hub = options.hub;
    }
    if (options.loras && options.loras.length > 0) {
      body.loras = [...options.loras];
    }
    if (options.gpus !== undefined) {
      body.gpus = options.gpus;
    }
    if (options.lane !== undefined) {
      body.lane = options.lane;
    }
    if (options.warm !== undefined) {
      body.warm = options.warm;
    }

    const idempotencyKey = options.idempotencyKey ?? randomUuid();
    const submitPath = effectiveProject
      ? `/v1/projects/${encodeSegment(effectiveProject)}/runs/submit`
      : "/v1/runs";

    const releaseFn = async (ref: ArtifactRef): Promise<void> => {
      await this.releaseArtifactBestEffort(ref, effectiveProject);
    };

    const downloadFn = async (
      runId: string,
      name: string,
      index: number,
      destPath?: string,
    ): Promise<Uint8Array> => {
      if (destPath) {
        const { bytesWritten } = await this.downloadOutputToFile(runId, name, destPath, {
          project: effectiveProject,
          index,
          signal: options.signal,
        });
        // Avoid buffering huge multi-GB outputs in RAM while preserving return bytes for small files.
        return bytesWritten <= 64 * 1024 * 1024 ? readBinaryFile(destPath) : new Uint8Array(0);
      }
      return this.downloadOutput(runId, name, {
        project: effectiveProject,
        index,
        signal: options.signal,
      });
    };

    const wait = options.wait ?? true;
    const accumulatedNotes: RunNote[] = [];
    let prepares = 0;

    while (true) {
      const submitted = await this.requestJson<{
        run: RunRecord;
        replay?: boolean;
        notes?: RunNote[];
        preparing?: boolean;
      }>("POST", submitPath, {
        payload: body,
        headers: { "Idempotency-Key": idempotencyKey },
        signal: options.signal,
      });

      const initialRun = submitted.run;
      if (Array.isArray(submitted.notes)) {
        accumulatedNotes.push(...submitted.notes);
      }
      const replay = Boolean(submitted.replay);
      const preparing = Boolean(submitted.preparing);

      if (preparing && wait) {
        prepares += 1;
        if (prepares > MAX_PREPARE_RETRIES) {
          throw new CozyError(
            `Exceeded maximum prepare retries (${MAX_PREPARE_RETRIES}) for ${JSON.stringify(canonicalTarget)}.`,
            { kind: "internal", code: "prepare_loop_exceeded" },
          );
        }
        const prepFinal =
          initialRun.status === "completed" ||
          initialRun.status === "failed" ||
          initialRun.status === "canceled"
            ? initialRun
            : (
                await this.followRun(initialRun, {
                  project: effectiveProject,
                  onEvent: options.onEvent,
                  signal: options.signal,
                })
              ).run;
        this.throwIfTerminalFailure(prepFinal);
        continue;
      }

      if (
        !wait ||
        initialRun.status === "completed" ||
        initialRun.status === "failed" ||
        initialRun.status === "canceled"
      ) {
        this.throwIfTerminalFailure(initialRun);
        const hasParsedJson = options.schema !== undefined && initialRun.status === "completed";
        const parsedJson = hasParsedJson
          ? extractStructuredJson(initialRun.result, "", options.schema)
          : undefined;
        return new RunResult<TJson>({
          run: initialRun,
          notes: accumulatedNotes,
          replay,
          preparing,
          schema: options.schema,
          parsedJson,
          hasParsedJson,
          downloadFn,
          releaseFn,
        });
      }

      const { run: finalRun, streamedText } = await this.followRun(initialRun, {
        project: effectiveProject,
        onEvent: options.onEvent,
        signal: options.signal,
      });
      this.throwIfTerminalFailure(finalRun);

      const hasParsedJson = options.schema !== undefined;
      const parsedJson = hasParsedJson
        ? extractStructuredJson(finalRun.result, streamedText, options.schema)
        : undefined;

      return new RunResult<TJson>({
        run: finalRun,
        notes: accumulatedNotes,
        replay,
        preparing: false,
        streamedText,
        schema: options.schema,
        parsedJson,
        hasParsedJson,
        downloadFn,
        releaseFn,
      });
    }
  }

  private throwIfTerminalFailure(run: RunRecord): void {
    if (run.status === "failed") {
      const reason = run.reason ?? undefined;
      const msg = reason?.message ?? `Run ${run.id} failed.`;
      throw new CozyRunFailedError(msg, run, reason);
    }
    if (run.status === "canceled") {
      const reason = run.reason ?? undefined;
      const msg = reason?.message ?? `Run ${run.id} was canceled.`;
      throw new CozyRunCanceledError(msg, run, reason);
    }
  }

  async *streamRunEvents(
    runId: string,
    options: { project?: string; startingAfter?: number; signal?: AbortSignal } = {},
  ): AsyncGenerator<RunEvent, void, void> {
    const effectiveProject = await this.resolveProject(options.project, false, options.signal);
    const path = effectiveProject
      ? `/v1/projects/${encodeSegment(effectiveProject)}/runs/${encodeSegment(runId)}/events`
      : `/v1/runs/${encodeSegment(runId)}/events`;
    const startingAfter = options.startingAfter ?? 0;
    const silenceMs = 30_000;
    const attemptController = new AbortController();
    const onCallerAbort = () => attemptController.abort(options.signal?.reason);
    options.signal?.addEventListener("abort", onCallerAbort, { once: true });
    let silenceTimer: ReturnType<typeof setTimeout> | undefined;
    const bumpSilence = () => {
      if (silenceTimer !== undefined) {
        clearTimeout(silenceTimer);
      }
      silenceTimer = setTimeout(() => {
        attemptController.abort(
          new CozyUnavailableError("Run event stream went silent for 30s; reconnecting.", {
            kind: "unavailable",
            code: "stream_silent",
          }),
        );
      }, silenceMs);
      (silenceTimer as unknown as { unref?: () => void }).unref?.();
    };
    bumpSilence();
    try {
      const response = await this.request("GET", path, {
        query: startingAfter > 0 ? { starting_after: String(startingAfter) } : undefined,
        accept: "text/event-stream",
        headers: startingAfter > 0 ? { "Last-Event-ID": String(startingAfter) } : undefined,
        signal: attemptController.signal,
      });
      if (!response.body) {
        return;
      }
      for await (const frame of parseSseStream(response.body, { onBytes: bumpSilence })) {
        if (frame.data.length === 0) {
          continue;
        }
        let parsed: unknown;
        try {
          parsed = JSON.parse(frame.data);
        } catch (err) {
          const detail = err instanceof Error ? err.message : String(err);
          throw new CozyError(`Malformed SSE event JSON on ${path}: ${detail}`, {
            kind: "internal",
            code: "invalid_sse_event",
          });
        }
        if (parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) {
          yield parsed as RunEvent;
        }
      }
    } catch (err) {
      if (
        !options.signal?.aborted &&
        attemptController.signal.aborted &&
        attemptController.signal.reason instanceof CozyUnavailableError
      ) {
        throw attemptController.signal.reason;
      }
      throw err;
    } finally {
      if (silenceTimer !== undefined) {
        clearTimeout(silenceTimer);
      }
      options.signal?.removeEventListener("abort", onCallerAbort);
    }
  }

  private async followRun(
    initial: RunRecord,
    options: {
      project?: string;
      onEvent?: (event: RunEvent) => void;
      signal?: AbortSignal;
    },
  ): Promise<{ run: RunRecord; streamedText: string }> {
    let current: RunRecord = initial;
    let outputs: OutputItem[] = [...(initial.output ?? [])];
    const said = new Said();
    let lastSeq = 0;
    let terminalSeen = false;
    let consecutiveDrops = 0;
    let streamBackoff = new CallBackoff();

    while (true) {
      const iter = this.streamRunEvents(current.id, {
        project: options.project,
        startingAfter: lastSeq,
        signal: options.signal,
      })[Symbol.asyncIterator]();

      let interrupted = false;
      try {
        while (true) {
          let step: IteratorResult<RunEvent, void>;
          try {
            step = await iter.next();
          } catch (err) {
            if (options.signal?.aborted) {
              throw err;
            }
            if (
              err instanceof CozyAuthError &&
              err.status === 401 &&
              this.usesHolder() &&
              !this.explicitToken
            ) {
              // Calcifer restarted with a new bearer: re-read holder and resume immediately (cl-1362).
              this.invalidateConnection();
              interrupted = true;
              break;
            }
            if (err instanceof CozyAuthError) {
              throw err;
            }
            // Only retry transient network / CozyUnavailableError / silence failures; never retry 4xx, malformed SSE, or callback errors.
            const isTransient = err instanceof CozyUnavailableError;
            if (!isTransient || terminalSeen) {
              throw err;
            }
            if (this.usesHolder()) {
              const canRetry = await this.waitForCalcifer(streamBackoff, options.signal, {
                allowStart: true,
              });
              if (!canRetry) {
                throw err;
              }
            } else {
              if (consecutiveDrops >= 3) {
                throw err;
              }
              await sleepWithSignal(Math.min(5_000, 250 * 2 ** consecutiveDrops), options.signal);
            }
            consecutiveDrops += 1;
            interrupted = true;
            break;
          }
          if (step.done) {
            break;
          }
          // Reset retry backoff whenever real progress arrives (cl-1362).
          consecutiveDrops = 0;
          streamBackoff = new CallBackoff();
          const event = step.value;
          if (typeof event.sequence_number === "number" && event.sequence_number > lastSeq) {
            lastSeq = event.sequence_number;
          }
          if (event.run) {
            const nextRun = { ...event.run };
            if ((!nextRun.output || nextRun.output.length === 0) && outputs.length > 0) {
              nextRun.output = outputs;
            } else if (nextRun.output) {
              outputs = [...nextRun.output];
            }
            current = nextRun;
          }
          if (event.item) {
            outputs = mergeOutputs(outputs, event.item);
            current = { ...current, output: outputs };
          }
          said.hear(event);
          // Invoke user callback outside transient retry catch so callback exceptions propagate immediately.
          options.onEvent?.(event);
          if (
            event.type === "run.completed" ||
            event.type === "run.failed" ||
            event.type === "run.canceled"
          ) {
            terminalSeen = true;
          }
        }
      } finally {
        await iter.return?.().catch(() => {});
      }

      if (interrupted) {
        continue;
      }

      if (
        terminalSeen ||
        current.status === "completed" ||
        current.status === "failed" ||
        current.status === "canceled"
      ) {
        return { run: current, streamedText: said.text() };
      }

      consecutiveDrops += 1;
      if (!this.usesHolder() && consecutiveDrops > 3) {
        const polled = await this.getRun(current.id, {
          project: options.project,
          signal: options.signal,
        });
        if (
          polled.status === "completed" ||
          polled.status === "failed" ||
          polled.status === "canceled"
        ) {
          return { run: polled, streamedText: said.text() };
        }
        throw new CozyUnavailableError(
          `Event stream for run ${JSON.stringify(current.id)} closed before reaching a terminal state.`,
          { kind: "unavailable", code: "stream_ended_early" },
        );
      }
      if (this.usesHolder()) {
        const canRetry = await this.waitForCalcifer(streamBackoff, options.signal, {
          allowStart: true,
        });
        if (!canRetry) {
          const polled = await this.getRun(current.id, {
            project: options.project,
            signal: options.signal,
          });
          if (
            polled.status === "completed" ||
            polled.status === "failed" ||
            polled.status === "canceled"
          ) {
            return { run: polled, streamedText: said.text() };
          }
          throw new CozyUnavailableError(
            `Event stream for run ${JSON.stringify(current.id)} closed before reaching a terminal state.`,
            { kind: "unavailable", code: "stream_ended_early" },
          );
        }
      } else {
        await sleepWithSignal(Math.min(5_000, 250 * 2 ** (consecutiveDrops - 1)), options.signal);
      }
    }
  }

  async getRun(
    runId: string,
    options: { project?: string; detail?: string; signal?: AbortSignal } = {},
  ): Promise<RunRecord> {
    const effectiveProject = await this.resolveProject(options.project, false, options.signal);
    const path = effectiveProject
      ? `/v1/projects/${encodeSegment(effectiveProject)}/runs/${encodeSegment(runId)}`
      : `/v1/runs/${encodeSegment(runId)}`;
    return this.requestJson<RunRecord>("GET", path, {
      query: options.detail ? { detail: options.detail } : undefined,
      signal: options.signal,
    });
  }

  async cancelRun(
    runId: string,
    options: { project?: string; signal?: AbortSignal } = {},
  ): Promise<RunRecord> {
    const effectiveProject = await this.resolveProject(options.project, false, options.signal);
    const path = effectiveProject
      ? `/v1/projects/${encodeSegment(effectiveProject)}/runs/${encodeSegment(runId)}/cancel`
      : `/v1/runs/${encodeSegment(runId)}/cancel`;
    return this.requestJson<RunRecord>("POST", path, {
      signal: options.signal,
      idempotent: true,
    });
  }

  /**
   * Streams a landed output directly into `destPath` using resumable ranged `GET` requests
   * (`Range: bytes=start-end`) without buffering the whole file in memory (cl-1362).
   */
  async downloadOutputToFile(
    runId: string,
    name: string,
    destPath: string,
    options: { project?: string; index?: number; chunkBytes?: number; signal?: AbortSignal } = {},
  ): Promise<{ bytesWritten: number }> {
    const effectiveProject = await this.resolveProject(options.project, false, options.signal);
    const path = effectiveProject
      ? `/v1/projects/${encodeSegment(effectiveProject)}/runs/${encodeSegment(runId)}/outputs/${encodeSegment(name)}`
      : `/v1/runs/${encodeSegment(runId)}/outputs/${encodeSegment(name)}`;
    const index = options.index ?? 0;
    const chunkBytes = options.chunkBytes ?? 16 * 1024 * 1024;
    const writer = await openFileWriter(destPath);
    let offset = 0;
    let total: number | undefined;
    try {
      while (true) {
        const rangeEnd = total !== undefined ? Math.min(total - 1, offset + chunkBytes - 1) : offset + chunkBytes - 1;
        const response = await this.request("GET", path, {
          query: index > 0 ? { index: String(index) } : undefined,
          accept: "*/*",
          headers: { Range: `bytes=${offset}-${rangeEnd}` },
          signal: options.signal,
        });
        const contentRange = response.headers.get("content-range");
        if (response.status === 206 && contentRange) {
          const match = /^bytes\s+(\d+)-(\d+)\/(\d+)$/i.exec(contentRange.trim());
          if (match) {
            total = Number.parseInt(match[3], 10);
          }
        }
        if (response.body) {
          const reader = response.body.getReader();
          while (true) {
            const { value, done } = await reader.read();
            if (done) {
              break;
            }
            if (value && value.byteLength > 0) {
              await writer.write(value);
              offset += value.byteLength;
            }
          }
        } else {
          const buf = new Uint8Array(await response.arrayBuffer());
          if (buf.byteLength > 0) {
            await writer.write(buf);
            offset += buf.byteLength;
          }
        }
        if (response.status !== 206 || total === undefined || offset >= total) {
          break;
        }
      }
      return { bytesWritten: offset };
    } finally {
      await writer.close();
    }
  }

  async downloadOutput(
    runId: string,
    name: string,
    options: { project?: string; index?: number; dest?: string; signal?: AbortSignal } = {},
  ): Promise<Uint8Array> {
    if (options.dest) {
      const { bytesWritten } = await this.downloadOutputToFile(runId, name, options.dest, options);
      return bytesWritten <= 64 * 1024 * 1024 ? readBinaryFile(options.dest) : new Uint8Array(0);
    }
    const effectiveProject = await this.resolveProject(options.project, false, options.signal);
    const path = effectiveProject
      ? `/v1/projects/${encodeSegment(effectiveProject)}/runs/${encodeSegment(runId)}/outputs/${encodeSegment(name)}`
      : `/v1/runs/${encodeSegment(runId)}/outputs/${encodeSegment(name)}`;
    const index = options.index ?? 0;
    const response = await this.request("GET", path, {
      query: index > 0 ? { index: String(index) } : undefined,
      accept: "*/*",
      signal: options.signal,
    });
    if (!response.body) {
      return new Uint8Array(await response.arrayBuffer());
    }
    const chunks: Uint8Array[] = [];
    let total = 0;
    const reader = response.body.getReader();
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      if (value && value.byteLength > 0) {
        chunks.push(value);
        total += value.byteLength;
      }
    }
    const out = new Uint8Array(total);
    let pos = 0;
    for (const chunk of chunks) {
      out.set(chunk, pos);
      pos += chunk.byteLength;
    }
    return out;
  }

  async rewrite(prompt: string, options: RewriteOptions = {}): Promise<RewriteResult> {
    const effectiveProject = await this.resolveProject(options.project, true, options.signal);
    if (!effectiveProject) {
      throw new CozyError("Prompt rewriting requires a Cozy project.", {
        kind: "usage",
        code: "project_required",
        remedy:
          "Pass `project`, set COZY_PROJECT, configure `projectDir`, or create a project with `cozy new`.",
      });
    }

    const payload: JsonObject = { prompt };
    if (options.tool !== undefined) {
      payload.tool = normalizeTarget(options.tool);
    }
    if (options.model !== undefined) {
      payload.model = options.model;
    }
    if (options.mode !== undefined) {
      payload.mode = options.mode;
    }
    if (options.aspectRatio !== undefined) {
      payload.aspect_ratio = options.aspectRatio;
    }
    if (options.modelTags && options.modelTags.length > 0) {
      payload.model_tags = [...options.modelTags];
    }
    if (options.field !== undefined) {
      payload.field = options.field;
    }
    if (options.includeImages !== undefined) {
      payload.include_images = options.includeImages;
    }
    if (options.supportsNegative !== undefined) {
      payload.supports_negative = options.supportsNegative;
    }

    const path = `/v1/projects/${encodeSegment(effectiveProject)}/rewrite`;
    const response = await this.request("POST", path, {
      body: JSON.stringify(payload),
      contentType: "application/json",
      accept: "text/event-stream, application/json",
      signal: options.signal,
    });

    const contentType = (response.headers.get("content-type") ?? "").toLowerCase();
    if (contentType.includes("text/event-stream") && response.body) {
      const posParts: string[] = [];
      const negParts: string[] = [];
      let donePayload: JsonObject | undefined;
      for await (const frame of parseSseStream(response.body)) {
        if (frame.data.length === 0) {
          continue;
        }
        let parsed: unknown;
        try {
          parsed = JSON.parse(frame.data);
        } catch (err) {
          const detail = err instanceof Error ? err.message : String(err);
          throw new CozyError(`Malformed SSE event JSON on ${path}: ${detail}`, {
            kind: "internal",
            code: "invalid_sse_event",
          });
        }
        if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
          throw new CozyError(`Expected JSON object in SSE frame on ${path}.`, {
            kind: "internal",
            code: "invalid_sse_event",
          });
        }
        const data = parsed as JsonObject;
        if (frame.event === "error") {
          const msg = typeof data.message === "string" ? data.message : "Prompt rewrite failed.";
          const code = typeof data.code === "string" ? data.code : "rewrite_failed";
          throw new CozyError(msg, { kind: "internal", code });
        }
        if (frame.event === "done") {
          donePayload = data;
        } else {
          if (typeof data.delta === "string") {
            posParts.push(data.delta);
          }
          if (typeof data.negative_delta === "string") {
            negParts.push(data.negative_delta);
          }
          options.onDelta?.(data);
        }
      }
      if (donePayload) {
        return toRewriteResult(donePayload);
      }
      return {
        prompt: posParts.join(""),
        negative_prompt: negParts.length > 0 ? negParts.join("") : null,
        warnings: [],
        raw: {},
      };
    }

    const rawText = await response.text();
    let raw: JsonObject = {};
    if (rawText.trim().length > 0) {
      try {
        raw = JSON.parse(rawText) as JsonObject;
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        throw new CozyError(`POST ${path} returned non-JSON body: ${detail}`, {
          kind: "internal",
          code: "invalid_response",
        });
      }
    }
    return toRewriteResult(raw);
  }

  async route(prompt: string, options: RouteOptions = {}): Promise<RouteResult> {
    const effectiveProject = await this.resolveProject(options.project, false, options.signal);
    const payload: JsonObject = { prompt };
    if (options.kind !== undefined) payload.kind = options.kind;
    if (options.capability !== undefined) payload.capability = options.capability;
    if (options.style !== undefined) payload.style = options.style;
    payload.model = options.model ?? "auto";
    if (effectiveProject !== undefined) payload.project = effectiveProject;
    if (options.hub !== undefined) payload.hub = options.hub;
    if (options.maxVramGb !== undefined) payload.max_vram_gb = options.maxVramGb;
    if (options.params) payload.params = { ...options.params };
    if (options.references && options.references.length > 0) {
      payload.references = options.references.map((r) => ({ ...r }));
    }
    if (options.refreshCatalog) payload.refresh_catalog = true;

    const raw = await this.requestJson<JsonObject>("POST", "/v1/prompts/route", {
      payload,
      signal: options.signal,
    });
    return {
      model: typeof raw.model === "string" ? raw.model : "",
      tool: typeof raw.tool === "string" ? raw.tool : "",
      model_key: typeof raw.model_key === "string" ? raw.model_key : "",
      positive_prompt: typeof raw.positive_prompt === "string" ? raw.positive_prompt : "",
      negative_prompt:
        typeof raw.negative_prompt === "string" ? raw.negative_prompt : null,
      checkpoint: typeof raw.checkpoint === "string" ? raw.checkpoint : null,
      loras: Array.isArray(raw.loras) ? (raw.loras as unknown as RouteResult["loras"]) : [],
      params:
        raw.params && typeof raw.params === "object" && !Array.isArray(raw.params)
          ? (raw.params as JsonObject)
          : {},
      rationale: typeof raw.rationale === "string" ? raw.rationale : null,
      router_model: typeof raw.router_model === "string" ? raw.router_model : null,
      warnings: Array.isArray(raw.warnings)
        ? raw.warnings.filter((w): w is string => typeof w === "string")
        : [],
      raw,
    };
  }

  async guide(lineageOrOptions?: string | GuideOptions): Promise<GuideRegistry> {
    const opts: GuideOptions =
      typeof lineageOrOptions === "string" ? { lineage: lineageOrOptions } : (lineageOrOptions ?? {});
    const data = await this.requestJson<GuideRegistry>("GET", "/v1/guides", {
      query: { lineage: opts.lineage?.trim(), family: opts.family?.trim() },
      signal: opts.signal,
    });
    const guides = Array.isArray(data.guides) ? data.guides : [];
    return {
      schema: data.schema ?? "",
      version: data.version ?? 0,
      guides,
      guide: guides[0],
    };
  }

  async discover(queryOrOptions?: string | DiscoverOptions): Promise<DiscoverResult> {
    const opts: DiscoverOptions =
      typeof queryOrOptions === "string" ? { q: queryOrOptions } : (queryOrOptions ?? {});
    return this.requestJson<DiscoverResult>("GET", "/v1/discover", {
      query: {
        q: opts.q?.trim(),
        capability: opts.capability?.trim(),
        style: opts.style?.trim(),
        kind: opts.kind?.trim(),
        lineage: opts.lineage?.trim(),
        nsfw: opts.nsfw?.trim(),
        limit: opts.limit && opts.limit > 0 ? String(opts.limit) : undefined,
      },
      signal: opts.signal,
    });
  }

  /**
   * Internal early-release optimization called automatically by `ScopedArtifact[Symbol.asyncDispose]`.
   * Host (Engine / Calcifer) always owns final cleanup on crashes, cancels, or traps.
   */
  private async releaseArtifactBestEffort(ref: ArtifactRef, project?: string): Promise<void> {
    const wire = (ref.leaseId ?? ref.toWire()).trim();
    if (wire.length === 0) {
      return;
    }
    const payload: JsonObject = { reference: wire };
    if (ref.machine) {
      payload.machine = ref.machine;
    }
    if (project) {
      payload.project = project;
    }
    try {
      await this.requestJson<JsonObject>("POST", "/v1/artifacts/release", {
        payload,
        idempotent: true,
      });
    } catch {
      // Early-release optimization only; host owns final cleanup.
    }
  }

  /**
   * Execute an array of async workflow tasks in parallel with bounded concurrency (default 8),
   * preserving exact input order.
   */
  async joinAll<T>(
    tasks: readonly (() => Promise<T>)[],
    options: JoinAllOptions = {},
  ): Promise<T[]> {
    if (tasks.length === 0) {
      return [];
    }
    const maxConcurrency = Math.max(1, Math.min(32, Math.floor(options.maxConcurrency ?? 8)));
    const results = new Array<T>(tasks.length);
    let nextIdx = 0;

    const worker = async (): Promise<void> => {
      while (true) {
        if (options.signal?.aborted) {
          throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
        }
        const idx = nextIdx;
        nextIdx += 1;
        if (idx >= tasks.length) {
          return;
        }
        results[idx] = await tasks[idx]();
      }
    };

    const workers = Array.from(
      { length: Math.min(maxConcurrency, tasks.length) },
      () => worker(),
    );
    await Promise.all(workers);
    return results;
  }

  /** Execute a bounded batch of Cozy tool `CallSpec`s in parallel, preserving input order. */
  async callBatch<TJson = JsonValue>(
    specs: readonly CallSpec[],
    options: JoinAllOptions & { project?: string; on?: string | string[] } = {},
  ): Promise<RunResult<TJson>[]> {
    const tasks = specs.map((spec) => async () => {
      return this.run<TJson>(spec.target, {
        input: spec.input,
        project: options.project,
        on: options.on,
        signal: options.signal,
      });
    });
    return this.joinAll(tasks, options);
  }

  /** Read a memoized JSON value by key from this client's scoped memo store. */
  memoGet<T extends JsonValue = JsonValue>(key: string): T | undefined {
    validateMemoKey(key);
    return this.memoStore.get(key) as T | undefined;
  }

  /** Store a memoized JSON value by key in this client's scoped memo store. */
  memoPut(key: string, value: JsonValue): void {
    validateMemoKey(key);
    this.memoStore.set(key, value);
  }

  /** Memoize an async computation under `key`, returning the cached value on subsequent calls. */
  async memo<T extends JsonValue>(key: string, compute: () => Promise<T>): Promise<T> {
    validateMemoKey(key);
    if (this.memoStore.has(key)) {
      return this.memoStore.get(key) as T;
    }
    const value = await compute();
    this.memoStore.set(key, value);
    return value;
  }

  /**
   * Ask a local Cozy LLM/VLM model a single-turn question and decode its structured JSON output
   * into `T` (defaults to `qwen3.5/ask`).
   */
  async askJson<T = JsonValue>(options: AskJsonOptions): Promise<T> {
    const target = options.model
      ? normalizeTarget(options.model.includes("/") ? options.model : `${options.model}/ask`)
      : "qwen3.5/ask";
    const input: Record<string, InputValue> = { prompt: options.prompt };
    if (options.images && options.images.length > 0) {
      input.images = options.images as InputValue[];
    }
    if (options.system !== undefined) {
      input.system = options.system;
    }
    if (options.maxTokens !== undefined) {
      input.max_tokens = options.maxTokens;
    }
    if (options.temperature !== undefined) {
      input.temperature = options.temperature;
    }
    const result = await this.run<T>(target, {
      input,
      schema: options.schema ?? { type: "object" },
      project: options.project,
      on: options.on,
      signal: options.signal,
    });
    return result.json;
  }

  /** @internal */
  async _workflowRequestJson<T>(
    method: string,
    path: string,
    options: {
      query?: Record<string, string | undefined>;
      payload?: JsonValue;
      signal?: AbortSignal;
      idempotent?: boolean;
    } = {},
  ): Promise<T> {
    return this.requestJson<T>(method, path, options);
  }

  /** @internal */
  async _workflowRequestRaw(
    method: string,
    path: string,
    options: {
      query?: Record<string, string | undefined>;
      accept?: string;
      headers?: Record<string, string>;
      signal?: AbortSignal;
    } = {},
  ): Promise<Response> {
    return this.request(method, path, options);
  }

  async prefetch(models: string[], options: PrefetchOptions = {}): Promise<PrefetchResult> {
    const normalized: JsonValue[] = models.map((item) => normalizeTarget(item));
    const payload: JsonObject = { models: normalized };
    const effectiveOn = options.on ?? options.machine;
    if (effectiveOn) {
      payload.on = effectiveOn;
    }
    if (options.hub) {
      payload.hub = options.hub;
    }
    if (options.lane) {
      payload.lane = options.lane;
    }
    const raw = await this.requestJson<JsonObject>("PUT", "/v1/upcoming", {
      payload,
      signal: options.signal,
    });
    return {
      machine: typeof raw.machine === "string" ? raw.machine : "",
      queued: Array.isArray(raw.queued)
        ? raw.queued.filter((q): q is string => typeof q === "string")
        : [],
      raw,
    };
  }
}

const MAX_WORKFLOW_WASM_BYTES = 32 * 1024 * 1024;

function validateMemoKey(key: string): void {
  if (key.length === 0 || key.length > 256 || /[\s\x00-\x1f\x7f]/.test(key)) {
    throw new CozyError(`Invalid memo key ${JSON.stringify(key)}.`, {
      kind: "usage",
      code: "invalid_memo_key",
      remedy: "Use a non-empty key up to 256 bytes without whitespace or control characters.",
    });
  }
}

function validateWasmBytes(bytes: Uint8Array): void {
  if (bytes.byteLength < 8) {
    throw new CozyError(
      "Workflow payload is smaller than the 8-byte WebAssembly header; only compiled .wasm modules are accepted.",
      { kind: "validation", code: "wasm_module_invalid" },
    );
  }
  if (bytes.byteLength > MAX_WORKFLOW_WASM_BYTES) {
    throw new CozyError(
      `Workflow .wasm size ${bytes.byteLength} bytes exceeds ${MAX_WORKFLOW_WASM_BYTES / (1024 * 1024)} MiB limit.`,
      { kind: "validation", code: "wasm_module_invalid" },
    );
  }
  if (bytes[0] !== 0x00 || bytes[1] !== 0x61 || bytes[2] !== 0x73 || bytes[3] !== 0x6d) {
    throw new CozyError(
      "Missing WebAssembly magic header (\\0asm): only compiled sandboxed .wasm workflows are accepted.",
      { kind: "validation", code: "wasm_module_invalid" },
    );
  }
}

function bytesToBase64(bytes: Uint8Array): string {
  const chunkSize = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.byteLength; i += chunkSize) {
    const sub = bytes.subarray(i, Math.min(i + chunkSize, bytes.byteLength));
    let part = "";
    for (let j = 0; j < sub.byteLength; j += 1) {
      part += String.fromCharCode(sub[j]);
    }
    binary += part;
  }
  return btoa(binary);
}

/** Client for Calcifer / Engine's detached sandboxed `.wasm` workflow endpoints (`/v1/workflows`). */
export class WorkflowsClient {
  private readonly client: CozyClient;

  constructor(client: CozyClient) {
    this.client = client;
  }

  /** Validate `\0asm`, stage local inputs, and launch a detached `.wasm` workflow (`POST /v1/workflows`). */
  async launch(options: WorkflowLaunchOptions): Promise<WorkflowState> {
    let bytes: Uint8Array;
    let inferredName = options.name;
    if (options.wasm instanceof Uint8Array) {
      bytes = options.wasm;
    } else {
      const filePath = options.wasm instanceof LocalFile ? options.wasm.path : options.wasm;
      bytes = await readBinaryFile(filePath);
      if (!inferredName) {
        const segs = filePath.split(/[\\/]/);
        inferredName = segs[segs.length - 1] || "workflow.wasm";
      }
    }
    validateWasmBytes(bytes);
    const wasmSha256 = await sha256Hex(bytes);

    const wireInputs: JsonObject = {};
    if (options.inputs) {
      for (const [k, v] of Object.entries(options.inputs)) {
        if (v instanceof ScopedArtifact) {
          wireInputs[k] = v.toWire();
        } else if (v instanceof ArtifactRef) {
          wireInputs[k] = v.toWire();
        } else if (v instanceof LocalFile || v instanceof Uint8Array) {
          const uploaded = await this.client.uploadFile(v, { signal: options.signal });
          wireInputs[k] = `staged:${uploaded.digest}`;
        } else {
          wireInputs[k] = v;
        }
      }
    }

    const payload: JsonObject = {
      wasm_base64: bytesToBase64(bytes),
      wasm_sha256: wasmSha256,
    };
    if (options.id) payload.id = options.id;
    if (inferredName) payload.name = inferredName;
    if (options.params && Object.keys(options.params).length > 0) payload.params = options.params;
    if (Object.keys(wireInputs).length > 0) payload.inputs = wireInputs;
    if (options.timeoutS !== undefined) payload.timeout_s = options.timeoutS;
    if (options.machine) payload.machine = options.machine;

    return this.client._workflowRequestJson<WorkflowState>("POST", "/v1/workflows", {
      payload,
      signal: options.signal,
    });
  }

  /** List active and recent detached workflows (`GET /v1/workflows`). */
  async list(options: WorkflowQueryOptions = {}): Promise<WorkflowState[]> {
    const data = await this.client._workflowRequestJson<WorkflowList>("GET", "/v1/workflows", {
      query: options.machine ? { machine: options.machine } : undefined,
      signal: options.signal,
    });
    return Array.isArray(data.workflows) ? data.workflows : [];
  }

  /** Fetch the current snapshot of a detached workflow (`GET /v1/workflows/{id}`). */
  async get(id: string, options: WorkflowQueryOptions = {}): Promise<WorkflowState> {
    return this.client._workflowRequestJson<WorkflowState>(
      "GET",
      `/v1/workflows/${encodeSegment(id)}`,
      {
        query: options.machine ? { machine: options.machine } : undefined,
        signal: options.signal,
      },
    );
  }

  /** Stream live RAM-only SSE events for workflow `id` (`GET /v1/workflows/{id}`). */
  async *streamEvents(
    id: string,
    options: { machine?: string; after?: number; signal?: AbortSignal } = {},
  ): AsyncGenerator<WorkflowEvent, void, void> {
    const path = `/v1/workflows/${encodeSegment(id)}`;
    const after = options.after ?? 0;
    const response = await this.client._workflowRequestRaw("GET", path, {
      query: {
        machine: options.machine,
        after: after > 0 ? String(after) : undefined,
      },
      accept: "text/event-stream",
      headers: after > 0 ? { "Last-Event-ID": String(after) } : undefined,
      signal: options.signal,
    });
    if (!response.body) {
      return;
    }
    for await (const frame of parseSseStream(response.body)) {
      if (frame.data.trim().length === 0) {
        continue;
      }
      let parsed: unknown;
      try {
        parsed = JSON.parse(frame.data);
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        throw new CozyError(`Malformed workflow SSE event JSON on ${path}: ${detail}`, {
          kind: "internal",
          code: "invalid_sse_event",
        });
      }
      if (parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) {
        yield parsed as WorkflowEvent;
      }
    }
  }

  /** Follow workflow `id` over SSE until its terminal `done` event and return its final state. */
  async watch(id: string, options: WorkflowWatchOptions = {}): Promise<WorkflowState> {
    let finalState: WorkflowState | undefined;
    for await (const ev of this.streamEvents(id, {
      machine: options.machine,
      after: options.after,
      signal: options.signal,
    })) {
      options.onEvent?.(ev);
      if (ev.event === "done" && ev.state) {
        finalState = ev.state;
      }
    }
    if (finalState) {
      return finalState;
    }
    return this.get(id, { machine: options.machine, signal: options.signal });
  }

  /** Cancel workflow `id` and propagate cancellation to active child runs (`DELETE /v1/workflows/{id}`). */
  async cancel(id: string, options: WorkflowQueryOptions = {}): Promise<WorkflowState> {
    return this.client._workflowRequestJson<WorkflowState>(
      "DELETE",
      `/v1/workflows/${encodeSegment(id)}`,
      {
        query: options.machine ? { machine: options.machine } : undefined,
        signal: options.signal,
        idempotent: true,
      },
    );
  }

  /** Download an emitted workflow output's bytes (`GET /v1/workflows/{id}/outputs/{name}`). */
  async downloadOutput(
    id: string,
    name: string,
    options: WorkflowOutputOptions = {},
  ): Promise<Uint8Array> {
    const path = `/v1/workflows/${encodeSegment(id)}/outputs/${encodeSegment(name)}`;
    const response = await this.client._workflowRequestRaw("GET", path, {
      query: options.machine ? { machine: options.machine } : undefined,
      accept: "*/*",
      signal: options.signal,
    });
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (options.dest) {
      const writer = await openFileWriter(options.dest);
      try {
        await writer.write(bytes);
      } finally {
        await writer.close();
      }
    }
    return bytes;
  }
}

function toRewriteResult(raw: JsonObject): RewriteResult {
  const prompt =
    typeof raw.prompt === "string"
      ? raw.prompt
      : typeof raw.text === "string"
        ? raw.text
        : "";
  return {
    prompt,
    negative_prompt: typeof raw.negative_prompt === "string" ? raw.negative_prompt : null,
    profile: typeof raw.profile === "string" ? raw.profile : undefined,
    profile_label: typeof raw.profile_label === "string" ? raw.profile_label : undefined,
    model_key: typeof raw.model_key === "string" ? raw.model_key : undefined,
    supports_negative:
      typeof raw.supports_negative === "boolean" ? raw.supports_negative : undefined,
    warnings: Array.isArray(raw.warnings)
      ? raw.warnings.filter((w): w is string => typeof w === "string")
      : [],
    raw,
  };
}
