/**
 * Typed data models, target normalization, ArtifactRef, and RunResult for @cozy-creator/sdk.
 */

import { CozyError } from "./errors.ts";

export type JsonScalar = null | boolean | number | string;
export type JsonValue = JsonScalar | JsonValue[] | { [key: string]: JsonValue };
export type JsonObject = { [key: string]: JsonValue };

export interface ParsedTarget {
  readonly org: string | null;
  readonly package: string;
  readonly function: string | null;
  readonly release: string | null;
  readonly canonical: string;
}

const SEGMENT_RE = /^[A-Za-z0-9._-]+$/;
const FENCE_RE = /^```(?:json|JSON)?\s*\n([\s\S]*?)\n```\s*$/;

function isPassthroughTarget(raw: string): boolean {
  if (
    raw.startsWith("./") ||
    raw.startsWith("../") ||
    raw.startsWith("/") ||
    raw.startsWith("~") ||
    raw.startsWith("https://") ||
    raw.startsWith("git+https://")
  ) {
    return true;
  }
  if (raw === "." || raw === ".." || raw === "~") {
    return true;
  }
  if (raw.endsWith(".py") || raw.endsWith(".wasm") || raw.includes(".wasm/")) {
    return true;
  }
  return false;
}

/**
 * Parse and validate a canonical Cozy package target.
 *
 * Canonical syntax (Owner decision 2026-12-15):
 * - Third-party: `org/package-name/function[@release]`
 * - First-party (silent org): `package-name/function[@release]` (or `_/package-name/function[@release]`)
 */
export function parseTarget(raw: string): ParsedTarget {
  const text = raw.trim();
  if (text.length === 0) {
    throw new CozyError("Target cannot be empty.", {
      kind: "usage",
      code: "target_malformed",
      remedy: "Pass `[org/]package/function[@release]` (for example `qwen-image-2/image`).",
    });
  }
  if (isPassthroughTarget(text)) {
    return { org: null, package: text, function: null, release: null, canonical: text };
  }

  let pathPart = text;
  let release: string | null = null;
  const atIdx = text.indexOf("@");
  if (atIdx >= 0) {
    pathPart = text.slice(0, atIdx);
    const rel = text.slice(atIdx + 1).trim();
    if (!rel || !SEGMENT_RE.test(rel)) {
      throw new CozyError(`${JSON.stringify(raw)} has an invalid release qualifier.`, {
        kind: "usage",
        code: "target_malformed",
      });
    }
    release = rel.toLowerCase() === "latest" ? null : rel;
  }

  const parts = pathPart.split("/");
  if (parts.length > 3 || parts.some((p) => p.length === 0 || !SEGMENT_RE.test(p))) {
    throw new CozyError(`${JSON.stringify(raw)} is not \`[org/]package[/function][@release]\`.`, {
      kind: "usage",
      code: "target_malformed",
      remedy:
        "Use `package/function` for first-party packages or `org/package/function` for third-party packages.",
    });
  }

  let org: string | null = null;
  let pkg: string;
  let fn: string | null = null;

  if (parts.length === 1) {
    pkg = parts[0].toLowerCase();
  } else if (parts.length === 2) {
    if (parts[0] === "_") {
      pkg = parts[1].toLowerCase();
    } else {
      pkg = parts[0].toLowerCase();
      fn = parts[1];
    }
  } else {
    if (parts[0] === "_") {
      pkg = parts[1].toLowerCase();
      fn = parts[2];
    } else {
      org = parts[0].toLowerCase();
      pkg = parts[1].toLowerCase();
      fn = parts[2];
    }
  }

  const base =
    org !== null
      ? fn !== null
        ? `${org}/${pkg}/${fn}`
        : `${org}/${pkg}`
      : fn !== null
        ? `${pkg}/${fn}`
        : pkg;
  const canonical = release !== null ? `${base}@${release}` : base;

  return { org, package: pkg, function: fn, release, canonical };
}

export function normalizeTarget(target: string): string {
  return parseTarget(target).canonical;
}

export interface ArtifactRefOptions {
  runId?: string;
  output?: string;
  index?: number;
  sha256?: string;
  runRef?: string;
  leaseId?: string;
  leaseExpiresAtMs?: number;
  mediaType?: string;
  machine?: string;
  stays?: boolean;
  url?: string;
  length?: number;
  width?: number;
  height?: number;
  durationMs?: number;
}

/**
 * Reference to a run output artifact that can be chained across runs with zero round-trips.
 *
 * Wire forms:
 * - `artifact:sha256:<hex>`
 * - `run:<run_id>/<output>` (or `run:<run_id>/<output>/<index>`)
 * - `sha256:<hex>`
 */
export class ArtifactRef {
  readonly ref: string;
  readonly runId?: string;
  readonly output?: string;
  readonly index: number;
  readonly sha256?: string;
  readonly runRef?: string;
  readonly leaseId?: string;
  readonly leaseExpiresAtMs?: number;
  readonly mediaType?: string;
  readonly machine?: string;
  readonly stays: boolean;
  readonly url?: string;
  readonly length?: number;
  readonly width?: number;
  readonly height?: number;
  readonly durationMs?: number;

  constructor(ref: string, options: ArtifactRefOptions = {}) {
    this.ref = ref;
    this.runId = options.runId;
    this.output = options.output;
    this.index = options.index ?? 0;
    this.sha256 = options.sha256;
    this.runRef = options.runRef;
    this.leaseId = options.leaseId;
    this.leaseExpiresAtMs = options.leaseExpiresAtMs;
    this.mediaType = options.mediaType;
    this.machine = options.machine;
    this.stays = options.stays ?? false;
    this.url = options.url;
    this.length = options.length;
    this.width = options.width;
    this.height = options.height;
    this.durationMs = options.durationMs;
  }

  static fromSha256(digest: string, options: ArtifactRefOptions = {}): ArtifactRef {
    const clean = digest.trim();
    let ref: string;
    let sha: string;
    if (clean.startsWith("artifact:")) {
      ref = clean;
      sha = clean.slice("artifact:".length);
    } else if (clean.startsWith("sha256:")) {
      ref = `artifact:${clean}`;
      sha = clean;
    } else {
      ref = `artifact:sha256:${clean}`;
      sha = `sha256:${clean}`;
    }
    return new ArtifactRef(ref, { ...options, sha256: sha, stays: options.stays ?? true });
  }

  static fromRun(runId: string, output: string, options: ArtifactRefOptions = {}): ArtifactRef {
    const index = options.index ?? 0;
    const ref = index === 0 ? `run:${runId}/${output}` : `run:${runId}/${output}/${index}`;
    return new ArtifactRef(ref, {
      ...options,
      runId,
      output,
      index,
      stays: options.stays ?? true,
    });
  }

  static parse(raw: string): ArtifactRef {
    const text = raw.trim();
    if (text.startsWith("artifact:sha256:")) {
      return new ArtifactRef(text, { sha256: text.slice("artifact:".length), stays: true });
    }
    if (text.startsWith("sha256:")) {
      return new ArtifactRef(text, { sha256: text, stays: false });
    }
    if (text.startsWith("run:")) {
      const parts = text.slice("run:".length).split("/");
      if (parts.length === 2 && parts[0] && parts[1]) {
        return new ArtifactRef(text, {
          runId: parts[0],
          output: parts[1],
          index: 0,
          stays: true,
        });
      }
      if (parts.length === 3 && parts[0] && parts[1] && /^\d+$/.test(parts[2])) {
        return new ArtifactRef(text, {
          runId: parts[0],
          output: parts[1],
          index: Number.parseInt(parts[2], 10),
          stays: true,
        });
      }
    }
    throw new CozyError(`Invalid artifact reference: ${JSON.stringify(raw)}.`, {
      kind: "usage",
      code: "artifact_ref_invalid",
      remedy: "Use `artifact:sha256:<hex>`, `run:<run_id>/<output>`, or `sha256:<hex>`.",
    });
  }

  toWire(): string {
    return this.ref;
  }

  toString(): string {
    return this.ref;
  }

  toJSON(): string {
    return this.ref;
  }
}

/**
 * Marker wrapper indicating a local filesystem path to upload automatically before run submission.
 */
export class LocalFile {
  readonly path: string;
  readonly mediaType?: string;

  constructor(path: string, mediaType?: string) {
    this.path = path;
    this.mediaType = mediaType;
  }
}

export function fromFile(path: string, mediaType?: string): LocalFile {
  return new LocalFile(path, mediaType);
}

export type InputValue =
  | JsonValue
  | ArtifactRef
  | LocalFile
  | Uint8Array
  | InputValue[]
  | { [key: string]: InputValue };

export interface HolderInfo {
  address: string;
  token: string;
  pid: number;
  version: string;
  started_at_ms: number;
}

export interface ProjectInfo {
  id: string;
  name: string;
  path?: string;
  code?: string;
  key?: string;
  busy?: boolean;
  used_at_ms?: number;
}

export interface UploadedFile {
  digest: string;
  length: number;
  media_type: string;
}

export interface RunNote {
  level: string;
  message: string;
}

export interface RunReason {
  code: string;
  message: string;
  remedy?: string;
  traceback?: string;
}

export interface Progress {
  stage: string;
  fraction?: number;
  stage_fraction?: number;
  done_fraction?: number;
  completed?: number;
  total?: number;
  unit?: string;
  bytes_done?: number;
  bytes_total?: number;
  eta_s?: number;
}

export interface OutputItem {
  id: string;
  name: string;
  index: number;
  rev: number;
  length: number;
  media_type: string;
  status: string;
  label?: string;
  sha256?: string;
  url?: string;
  width?: number;
  height?: number;
  duration_ms?: number;
  export_error?: string;
  stays?: boolean;
  artifact?: string;
  run_ref?: string;
  lease_id?: string;
  lease_expires_at_ms?: number;
}

export interface RunRecord {
  id: string;
  status: string;
  target: string;
  kind?: string;
  number?: number;
  name?: string;
  hub?: string;
  machine?: string | null;
  project?: string | null;
  project_id?: string | null;
  cancel_requested?: boolean;
  machine_state?: string | null;
  reason?: RunReason | null;
  output?: OutputItem[];
  result?: JsonValue;
  execution_ms?: number | null;
  gpu?: string | null;
  progress?: Progress | null;
  waiting?: string | null;
}

export interface RunEvent {
  type: string;
  sequence_number?: number;
  run?: RunRecord;
  item?: OutputItem;
  output_index?: number;
  item_id?: string;
  delta?: string;
  progress?: Progress;
  reason?: string;
  level?: string;
  text?: string;
}

export interface RewriteResult {
  prompt: string;
  negative_prompt?: string | null;
  profile?: string;
  profile_label?: string;
  model_key?: string;
  supports_negative?: boolean;
  warnings: string[];
  raw: JsonObject;
}

export interface RouteLora {
  model: string;
  strength?: number;
  triggers?: string[];
}

export interface RouteResult {
  model: string;
  tool: string;
  model_key: string;
  positive_prompt: string;
  negative_prompt?: string | null;
  checkpoint?: string | null;
  loras: RouteLora[];
  params: JsonObject;
  rationale?: string | null;
  router_model?: string | null;
  warnings: string[];
  raw: JsonObject;
}

export interface LineagePrompting {
  dialect: string;
  rules: string;
  supports_negative_prompt: boolean;
  default_negative_prompt?: string;
  avoid?: string[];
  json_schema_hint?: string;
}

export interface LineageRecommended {
  cfg?: number;
  steps?: number;
  megapixels?: number;
  aspect_ratios?: string[];
}

export interface LineageGuide {
  lineage: string;
  family: string;
  summary: string;
  capabilities?: string[];
  styles?: string[];
  prompting: LineagePrompting;
  recommended: LineageRecommended;
}

export interface GuideRegistry {
  schema: string;
  version: number;
  guides: LineageGuide[];
  guide?: LineageGuide;
}

export interface DiscoverModel {
  org: string;
  name: string;
  model: string;
  kind: string;
  family?: string;
  lineage?: string;
  summary?: string;
  capabilities?: string[];
  styles?: string[];
  tags?: string[];
  triggers?: string[];
  strength?: number;
  score?: number;
  private?: boolean;
  created_at?: string;
}

export interface DiscoverResult {
  models: DiscoverModel[];
  total: number;
  limit: number;
  query?: string;
}

export interface RoutingScore {
  capability: string;
  style: string;
  model_ref: string;
  score: number;
  checkpoint?: string;
  tool?: string;
  lineage?: string;
  min_vram_gb?: number;
  eval_run?: string;
  notes?: string;
  updated_at?: string;
}

export interface RoutingResult {
  scores: RoutingScore[];
  total: number;
  limit: number;
}

export interface ReleasedLease {
  lease_id: string;
  machine: string;
  artifact?: string;
}

export interface ReleaseResult {
  ref: string;
  released: ReleasedLease[];
  raw: JsonObject;
}

export interface PrefetchResult {
  machine: string;
  queued: string[];
  raw: JsonObject;
}

export function outputItemToArtifactRef(
  item: OutputItem,
  runId: string,
  machine?: string | null,
): ArtifactRef {
  const opts: ArtifactRefOptions = {
    runId,
    output: item.name,
    index: item.index,
    runRef: item.run_ref,
    leaseId: item.lease_id,
    leaseExpiresAtMs: item.lease_expires_at_ms,
    mediaType: item.media_type || undefined,
    machine: machine ?? undefined,
    stays: Boolean(item.stays),
    url: item.url,
    length: item.length,
    width: item.width,
    height: item.height,
    durationMs: item.duration_ms,
  };
  if (item.artifact) {
    const sha =
      item.sha256 ??
      (item.artifact.startsWith("artifact:") ? item.artifact.slice("artifact:".length) : undefined);
    return new ArtifactRef(item.artifact, { ...opts, sha256: sha });
  }
  if (item.sha256) {
    return ArtifactRef.fromSha256(item.sha256, opts);
  }
  if (item.run_ref) {
    return new ArtifactRef(item.run_ref, opts);
  }
  return ArtifactRef.fromRun(runId, item.name, opts);
}

export function parseJsonPayload(rawText: string): JsonValue {
  let cleaned = rawText.trim();
  const fence = FENCE_RE.exec(cleaned);
  if (fence !== null) {
    cleaned = fence[1].trim();
  }
  try {
    return JSON.parse(cleaned) as JsonValue;
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new CozyError(`Run returned invalid JSON output: ${detail}`, {
      kind: "validation",
      code: "invalid_json_output",
    });
  }
}

export function extractTextResult(result: JsonValue | undefined, streamedText = ""): string | null {
  if (typeof result === "string") {
    return result;
  }
  if (result !== null && typeof result === "object" && !Array.isArray(result)) {
    for (const key of ["text", "response", "output", "content", "answer"]) {
      const candidate = result[key];
      if (typeof candidate === "string") {
        return candidate;
      }
    }
  }
  return streamedText.length > 0 ? streamedText : null;
}

export function extractStructuredJson(
  result: JsonValue | undefined,
  streamedText = "",
  schema?: JsonObject,
): JsonValue | undefined {
  if (result !== null && typeof result === "object" && !Array.isArray(result)) {
    if (result.json !== undefined && result.json !== null) {
      return typeof result.json === "string" ? parseJsonPayload(result.json) : result.json;
    }
    if (schema && schema.properties && typeof schema.properties === "object" && !Array.isArray(schema.properties)) {
      const propKeys = Object.keys(schema.properties);
      if (propKeys.some((k) => Object.prototype.hasOwnProperty.call(result, k))) {
        return result;
      }
    }
    for (const key of ["text", "response", "output", "content", "answer"]) {
      const candidate = result[key];
      if (typeof candidate === "string") {
        return parseJsonPayload(candidate);
      }
    }
    return result;
  }
  if (Array.isArray(result)) {
    return result;
  }
  if (typeof result === "string") {
    return parseJsonPayload(result);
  }
  if (streamedText.length > 0) {
    return parseJsonPayload(streamedText);
  }
  if (schema !== undefined) {
    throw new CozyError("Run completed without structured JSON output.", {
      kind: "validation",
      code: "invalid_json_output",
    });
  }
  return undefined;
}

export type DownloadFn = (
  runId: string,
  name: string,
  index: number,
  destPath?: string,
) => Promise<Uint8Array>;

export class RunResult<TJson = JsonValue> {
  readonly run: RunRecord;
  readonly notes: RunNote[];
  readonly replay: boolean;
  readonly preparing: boolean;
  readonly streamedText: string;
  readonly schema?: JsonObject;
  private readonly parsedJson?: JsonValue;
  private readonly hasParsedJson: boolean;
  private readonly downloadFn?: DownloadFn;

  constructor(params: {
    run: RunRecord;
    notes?: RunNote[];
    replay?: boolean;
    preparing?: boolean;
    streamedText?: string;
    schema?: JsonObject;
    parsedJson?: JsonValue;
    hasParsedJson?: boolean;
    downloadFn?: DownloadFn;
  }) {
    this.run = params.run;
    this.notes = params.notes ?? [];
    this.replay = params.replay ?? false;
    this.preparing = params.preparing ?? false;
    this.streamedText = params.streamedText ?? "";
    this.schema = params.schema;
    this.parsedJson = params.parsedJson;
    this.hasParsedJson = params.hasParsedJson ?? false;
    this.downloadFn = params.downloadFn;
  }

  get id(): string {
    return this.run.id;
  }

  get status(): string {
    return this.run.status;
  }

  get target(): string {
    return this.run.target;
  }

  get result(): JsonValue | undefined {
    return this.run.result;
  }

  get text(): string | null {
    return extractTextResult(this.run.result, this.streamedText);
  }

  get json(): TJson {
    if (this.hasParsedJson) {
      return this.parsedJson as TJson;
    }
    return extractStructuredJson(this.run.result, this.streamedText, this.schema) as TJson;
  }

  get outputs(): OutputItem[] {
    return this.run.output ?? [];
  }

  get artifacts(): ArtifactRef[] {
    return this.outputs.map((item) =>
      outputItemToArtifactRef(item, this.run.id, this.run.machine),
    );
  }

  get artifact(): ArtifactRef {
    const first = this.outputs[0];
    if (!first) {
      throw new CozyError(`Run ${JSON.stringify(this.run.id)} produced no output artifacts.`, {
        kind: "not_found",
        code: "output_not_found",
      });
    }
    return outputItemToArtifactRef(first, this.run.id, this.run.machine);
  }

  output(name: string, index = 0): ArtifactRef {
    const found = this.outputs.find((item) => item.name === name && item.index === index);
    if (!found) {
      throw new CozyError(
        `Run ${JSON.stringify(this.run.id)} has no output ${JSON.stringify(name)} at index ${index}.`,
        { kind: "not_found", code: "output_not_found" },
      );
    }
    return outputItemToArtifactRef(found, this.run.id, this.run.machine);
  }

  async download(options?: { name?: string; index?: number; dest?: string }): Promise<Uint8Array> {
    if (!this.downloadFn) {
      throw new CozyError("RunResult is not attached to a CozyClient.", {
        kind: "usage",
        code: "client_detached",
      });
    }
    let name = options?.name;
    let index = options?.index ?? 0;
    if (!name) {
      const first = this.outputs[0];
      if (!first) {
        throw new CozyError(`Run ${JSON.stringify(this.run.id)} has no outputs to download.`, {
          kind: "not_found",
          code: "output_not_found",
        });
      }
      name = first.name;
      index = first.index;
    }
    return this.downloadFn(this.run.id, name, index, options?.dest);
  }
}
