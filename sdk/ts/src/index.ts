/**
 * Zero-dependency TypeScript workflow SDK for Cozy Creator's local HTTP/SSE API (`cr-405`).
 */

import {
  CozyClient,
  normalizeBaseUrl,
  readHolder,
  type AskJsonOptions,
  type CozyClientOptions,
  type DiscoverOptions,
  type GuideOptions,
  type JoinAllOptions,
  type PrefetchOptions,
  type RewriteOptions,
  type RouteOptions,
  type RunOptions,
  type WasmRunOptions,
} from "./client.ts";
import {
  CozyAuthError,
  CozyError,
  CozyRunCanceledError,
  CozyRunFailedError,
  CozyUnavailableError,
  errorFromResponse,
  type CozyErrorOptions,
} from "./errors.ts";
import {
  createModels,
  runModelWith,
  type CozyModels,
  type ModelTarget,
  type TypedRunOptions,
} from "./models.gen.ts";
import { parseSseStream, type SseFrame } from "./sse.ts";
import {
  missingRanges,
  parseHeldMap,
  parseHeldRanges,
  uploadRanges,
  type ByteSource,
  type UploadRangesOptions,
} from "./upload.ts";
import {
  ASYNC_DISPOSE,
  ArtifactRef,
  LocalFile,
  RunResult,
  ScopedArtifact,
  fromFile,
  normalizeTarget,
  parseTarget,
  type ArtifactRefOptions,
  type ArtifactReleaseFn,
  type CallSpec,
  type DiscoverModel,
  type DiscoverResult,
  type GuideRegistry,
  type HolderInfo,
  type InputValue,
  type JsonObject,
  type JsonScalar,
  type JsonValue,
  type LineageGuide,
  type LineagePrompting,
  type LineageRecommended,
  type LocalCodeRef,
  type OutputItem,
  type ParsedTarget,
  type PrefetchResult,
  type Progress,
  type ProjectInfo,
  type RewriteResult,
  type RouteLora,
  type RouteResult,
  type RunEvent,
  type RunNote,
  type RunReason,
  type RunRecord,
  type UploadedFile,
} from "./types.ts";

let cachedDefaultClient: CozyClient | undefined;

export function configure(options: CozyClientOptions = {}): CozyClient {
  cachedDefaultClient = new CozyClient(options);
  return cachedDefaultClient;
}

export function resetDefaultClient(): void {
  cachedDefaultClient = undefined;
}

export function defaultClient(): CozyClient {
  if (!cachedDefaultClient) {
    cachedDefaultClient = new CozyClient();
  }
  return cachedDefaultClient;
}

export function run<TJson = JsonValue>(
  target: string,
  options?: RunOptions,
): Promise<RunResult<TJson>> {
  return defaultClient().run<TJson>(target, options);
}

export function runModel<T extends ModelTarget, TJson = JsonValue>(
  target: T,
  options: TypedRunOptions<T>,
): Promise<RunResult<TJson>> {
  return runModelWith<T, TJson>(defaultClient(), target, options);
}

export function models(client: CozyClient = defaultClient()): CozyModels {
  return createModels(client);
}

export function runWasm<TJson = JsonValue>(
  options: WasmRunOptions,
): Promise<RunResult<TJson>> {
  return defaultClient().runWasm<TJson>(options);
}

export function joinAll<T>(
  tasks: readonly (() => Promise<T>)[],
  options?: JoinAllOptions,
): Promise<T[]> {
  return defaultClient().joinAll(tasks, options);
}

export function callBatch<TJson = JsonValue>(
  specs: readonly CallSpec[],
  options?: JoinAllOptions & { project?: string; on?: string | string[] },
): Promise<RunResult<TJson>[]> {
  return defaultClient().callBatch<TJson>(specs, options);
}

export function memo<T extends JsonValue>(key: string, compute: () => Promise<T>): Promise<T> {
  return defaultClient().memo<T>(key, compute);
}

export function askJson<T = JsonValue>(options: AskJsonOptions): Promise<T> {
  return defaultClient().askJson<T>(options);
}

export function rewrite(prompt: string, options?: RewriteOptions): Promise<RewriteResult> {
  return defaultClient().rewrite(prompt, options);
}

export function route(prompt: string, options?: RouteOptions): Promise<RouteResult> {
  return defaultClient().route(prompt, options);
}

export function guide(lineageOrOptions?: string | GuideOptions): Promise<GuideRegistry> {
  return defaultClient().guide(lineageOrOptions);
}

export function discover(queryOrOptions?: string | DiscoverOptions): Promise<DiscoverResult> {
  return defaultClient().discover(queryOrOptions);
}

export function prefetch(modelsList: string[], options?: PrefetchOptions): Promise<PrefetchResult> {
  return defaultClient().prefetch(modelsList, options);
}

export {
  ASYNC_DISPOSE,
  ArtifactRef,
  CozyAuthError,
  CozyClient,
  CozyError,
  CozyRunCanceledError,
  CozyRunFailedError,
  CozyUnavailableError,
  LocalFile,
  RunResult,
  ScopedArtifact,
  errorFromResponse,
  fromFile,
  missingRanges,
  normalizeBaseUrl,
  normalizeTarget,
  parseHeldMap,
  parseHeldRanges,
  parseSseStream,
  parseTarget,
  readHolder,
  uploadRanges,
};

export type {
  ArtifactRefOptions,
  ArtifactReleaseFn,
  AskJsonOptions,
  ByteSource,
  CallSpec,
  CozyClientOptions,
  CozyErrorOptions,
  DiscoverModel,
  DiscoverOptions,
  DiscoverResult,
  GuideOptions,
  GuideRegistry,
  HolderInfo,
  InputValue,
  JoinAllOptions,
  JsonObject,
  JsonScalar,
  JsonValue,
  LineageGuide,
  LineagePrompting,
  LineageRecommended,
  LocalCodeRef,
  OutputItem,
  ParsedTarget,
  PrefetchOptions,
  PrefetchResult,
  Progress,
  ProjectInfo,
  RewriteOptions,
  RewriteResult,
  RouteLora,
  RouteOptions,
  RouteResult,
  RunEvent,
  RunNote,
  RunOptions,
  RunReason,
  RunRecord,
  SseFrame,
  UploadRangesOptions,
  UploadedFile,
  WasmRunOptions,
};

export * from "./models.gen.ts";
