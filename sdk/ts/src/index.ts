/**
 * Zero-dependency TypeScript workflow SDK for Cozy Creator's local HTTP/SSE API.
 */

import {
  CozyClient,
  normalizeBaseUrl,
  readHolder,
  type CozyClientOptions,
  type DiscoverOptions,
  type GuideOptions,
  type PrefetchOptions,
  type ReleaseOptions,
  type RewriteOptions,
  type RouteOptions,
  type RunOptions,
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
  ArtifactRef,
  LocalFile,
  RunResult,
  fromFile,
  normalizeTarget,
  parseTarget,
  type ArtifactRefOptions,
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
  type OutputItem,
  type ParsedTarget,
  type PrefetchResult,
  type Progress,
  type ProjectInfo,
  type ReleaseResult,
  type ReleasedLease,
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

export function release(
  ref: ArtifactRef | string,
  optionsOrSignal?: ReleaseOptions | AbortSignal,
): Promise<ReleaseResult> {
  return defaultClient().release(ref, optionsOrSignal);
}

export function prefetch(models: string[], options?: PrefetchOptions): Promise<PrefetchResult> {
  return defaultClient().prefetch(models, options);
}

export {
  ArtifactRef,
  CozyAuthError,
  CozyClient,
  CozyError,
  CozyRunCanceledError,
  CozyRunFailedError,
  CozyUnavailableError,
  LocalFile,
  RunResult,
  errorFromResponse,
  fromFile,
  normalizeBaseUrl,
  normalizeTarget,
  parseSseStream,
  missingRanges,
  parseHeldMap,
  parseHeldRanges,
  parseTarget,
  readHolder,
  uploadRanges,
};

export type {
  ArtifactRefOptions,
  ByteSource,
  CozyClientOptions,
  CozyErrorOptions,
  DiscoverModel,
  DiscoverOptions,
  DiscoverResult,
  GuideOptions,
  GuideRegistry,
  HolderInfo,
  InputValue,
  JsonObject,
  JsonScalar,
  JsonValue,
  LineageGuide,
  LineagePrompting,
  LineageRecommended,
  OutputItem,
  ParsedTarget,
  PrefetchOptions,
  PrefetchResult,
  Progress,
  ProjectInfo,
  ReleaseOptions,
  ReleaseResult,
  ReleasedLease,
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
};

export * from "./models.gen.ts";
