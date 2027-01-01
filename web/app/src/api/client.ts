import type { AssistantNow } from "../canvas/assistant"
import type {
  Asks,
  Account,
  Appearance,
  Agreed,
  Approved,
  Asked,
  AssetDeleted,
  AssetMade,
  AssetPatch,
  AssetPatched,
  AssetVersions,
  AssetsRead,
  AutoRouteProvenance,
  ReadAssets,
  Browsed,
  CalciferStatus,
  Canvas,
  CanvasPatched,
  Card,
  Code,
  Copied,
  Copies,
  DirectorCleared,
  DirectorLoopResume,
  DirectorLoopStart,
  DirectorLoopToggle,
  DirectorLoopToggled,
  DirectorLoopView,
  DirectorSend,
  DirectorSendReply,
  DirectorStopped,
  DirectorThread,
  Draft,
  DraftPatch,
  DraftPatched,
  Drafts,
  Ended,
  ErrorBody,
  Families,
  Fit,
  HeldAnswer,
  HeldFile,
  HeldRequest,
  History,
  HistoryStep,
  HistoryStepped,
  Import,
  Imported,
  InstallPackageRequest,
  InstallAnswer,
  InstalledPackages,
  JsonValue,
  Keepalive,
  Leftovers,
  Machine,
  MachineList,
  MachineUpdate,
  MessageChange,
  MessageNow,
  MessageSay,
  ModelDetail,
  ModelEdit,
  ModelEdited,
  ModelReleased,
  ModelUnpublished,
  ModelSearch,
  NewAsset,
  Open,
  Opened,
  OrgClaim,
  PackageSearch,
  Play,
  ProjectAddress,
  ProjectMachines,
  ProjectMoved,
  ProjectState,
  ProjectView,
  ProjectViewPatch,
  ProjectShowReply,
  SceneFilm,
  Projects,
  Proven,
  Quote,
  Renamed,
  RentalSku,
  RemovedModel,
  RentalSkus,
  Rented,
  Run,
  RunList,
  RunQuote,
  RunRequest,
  Runs,
  Settings,
  SignedOut,
  Submitted,
  Target,
  Tools,
  UninstalledPackage,
  Unpinned,
  Updating,
  VersionMoved,
  VaultAsk,
  VaultStatus,
  VaultChanged,
  VaultEvent,
  With,
  WorkNow,
  WorkSay,
  Deleted,
  Restored,
} from "./calcifer"
import { readEvents } from "./events"
import type { MachineLogName, Rent } from "../types"
import type { Heard, InTurn } from "./outbox"
import type { Transport } from "./transport"

export type { VaultAsk, VaultStatus, VaultChanged } from "./calcifer"
/** Only non-secret acknowledgement/progress events may leave the vault request reader. */
export type VaultProgress = Extract<VaultEvent, { type: "accepted" | "progress" }>

/** Request payload for `POST /v1/projects/{id}/assets/{name}/caption`. */
export interface CaptionAssetRequest {
  version?: number
  dry_run?: boolean
}

/** Response returned when an image asset is auto-described via VLM. */
export interface CaptionAssetResponse {
  description: string
}

/** Request payload for `POST /v1/projects/{id}/assets/{name}/enhance`. */
export interface EnhanceAssetRequest {
  mode?: string
  speculative?: boolean
  force?: boolean
  /** Semantic reference IDs explicitly pinned by the user (`locked_include: true`, `cl-1851`). */
  pinned_references?: string[]
}

/** Response returned from `POST /v1/projects/{id}/assets/{name}/enhance`. */
export interface EnhanceAssetResponse {
  status: "enhanced" | "cached" | "skipped" | "off" | "superseded" | "canceled"
  model_key?: string
  prompt?: string
  rewriter?: string | null
  rewriter_label?: string | null
  reused?: boolean
  timing_ms?: number
  note?: string
  inferred_params?: Record<string, JsonValue>
  selected_references?: string[]
  omitted_references?: string[]
  pinned_references?: string[]
}

/** Normalized `[0..1]` source-image crop payload for `POST /v1/projects/{id}/assets/{name}/crop`. */
export interface CropAssetRequest {
  version?: number
  /** The upscale of that version that's cut, by its id; none: the version's own picture. */
  upscale?: string
  x: number
  y: number
  w: number
  h: number
}

/** Response returned when a cropped image version is created. */
export interface CropAssetResponse {
  version: number
  width: number
  height: number
  sha256: string
}

/** One take's persisted provenance returned by `GET /v1/projects/{id}/nodes?names=<name>.<version>&full=true`. */
export interface NodeTakeSnapshot {
  number?: number
  state: "done" | "failed" | "running" | "queued" | string
  origin?: "generated" | "imported" | "composed" | "unknown" | string
  id?: string
  run?: number
  run_id?: string
  tool?: string
  routed?: AutoRouteProvenance | null
  seed?: number
  fields?: Record<string, JsonValue> | null
  inferred_params?: Record<string, JsonValue> | null
  selected_references?: string[]
  omitted_references?: string[]
  /** All that its function was asked with. A take from before that was kept has none. */
  request?: Record<string, JsonValue> | null
  /** The prompt as its model read it. None where that isn't known, as for a take that came by a sync, without its run. */
  prompt_read?: string | null
  /** What it went on from, where that was asked beside its fields. */
  pickup?: JsonValue
  error?: ErrorBody | null
  execution_ms?: number
  warnings?: string[]
  width?: number
  height?: number
  duration_ms?: number
  fps?: number
}

export interface NodeSnapshot {
  kind?: string
  takes?: NodeTakeSnapshot[]
  rev?: string
}

export interface NodesSnapshotResponse {
  nodes: Record<string, NodeSnapshot>
  rev: string
  warnings?: string[]
}

export const TRIES = 5

export class ApiError extends Error {
  readonly body: ErrorBody
  readonly status: number

  constructor(status: number, body: ErrorBody) {
    super(body.message)
    this.status = status
    this.body = body
  }
}

const failureStatus: Record<ErrorBody["kind"], number> = {
  usage: 400, validation: 400, credential: 401, forbidden: 403, not_found: 404,
  conflict: 409, capacity: 507, unavailable: 503, internal: 500,
}

const unreachable = () =>
  new ApiError(0, { kind: "unavailable", code: "calcifer_unreachable", message: "Cozy isn't responding", remedy: "If it doesn't come back, start Cozy again on this computer." })

/** Calcifer won't answer this page: it isn't Calcifer's own page, or not its account's (design/calcifer-access.md). Any other 401
 *  or 403 is a Hub's word on a code or a key, which belongs where it happened. */
export const notAnswered = (error: ApiError) => error.status === 403 && ["not_own_page", "other_user"].includes(error.body.code)

async function refusal(response: Response): Promise<ApiError> {
  const body = await response.json().catch(() => null)
  const error = body?.error
  if (typeof error?.message === "string") return new ApiError(response.status, error)
  return new ApiError(response.status, { kind: "internal", code: `http_${response.status}`, message: `Cozy returned an error (HTTP ${response.status})` })
}

const aborted = (error: unknown) => error instanceof DOMException && error.name === "AbortError"

export function pause(ms: number, signal?: AbortSignal | null): Promise<void> {
  return new Promise((done, fail) => {
    if (signal?.aborted) { fail(signal.reason); return }
    const onAbort = () => {
      clearTimeout(timer)
      fail(signal?.reason)
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort)
      done()
    }, ms)
    signal?.addEventListener("abort", onAbort, { once: true })
  })
}

export interface Options {
  /** Answers other than 2xx that are still answers. */
  accept?: number[]
  /** Said for each try after the first; 0 when it is over. */
  onAttempt?: (attempt: number) => void
  /** One try, which this ends: its retries are the outbox's. */
  once?: AbortSignal
  /** What a person did that this write is of (`Cozy-Edit`): the project's history keeps the writes of one as one entry. */
  edit?: string
  /** The outbox action this try is of: every try of one ask goes under one `Idempotency-Key`, so Calcifer does it once. */
  action?: string
  /** It goes on as the page goes (`fetch`'s `keepalive`). */
  keepalive?: boolean
  heard?: Heard
}

/** One try of a write, the edit it's of, and its action. */
export type Write = Pick<Options, "once" | "edit" | "action" | "keepalive" | "heard">

/** A write in its turn behind every file dropped before it (`Action.uses`). What starts a run of the project takes only this. */
export type WriteInTurn = Write & { readonly once: InTurn }

/** The `Idempotency-Key` of a write: the one it names, else one per action and ask, so each try of the same ask is the same key and a try
 * that asks something else (a batch grown since) is another. FNV-1a: tries of one action are all it tells apart. */
function keyOf(method: string, path: string, body: string, key?: string, action?: string): string | undefined {
  if (key || !action) return key
  let hash = 0x811c9dc5
  for (const char of `${method} ${path}\n${body}`) hash = Math.imul(hash ^ char.charCodeAt(0), 0x01000193) >>> 0
  return `${action}-${hash.toString(16)}`
}

export interface Hooks {
  signedOut(): void
  attempt(attempt: number): void
}

const project = (id: string) => `/v1/projects/${encodeURIComponent(id)}`
const asset = (id: string, name: string) => `${project(id)}/assets/${encodeURIComponent(name)}`
const draftOf = (id: string, name: string, draft: string) => `/v1/projects/${encodeURIComponent(id)}/assets/${encodeURIComponent(name)}/drafts/${encodeURIComponent(draft)}`
/** The key `patchAsset` or `patchDraft` of `body` goes under, as `action`. */
export const saveKey = (id: string, name: string, draft: string | null, body: AssetPatch, action: string) =>
  (draft === null ? keyOf("PATCH", asset(id, name), JSON.stringify(body), undefined, action) : keyOf("PATCH", draftOf(id, name, draft), JSON.stringify(body), undefined, action))!
/** A file's thumbnail and preview path, one spelling for one file (Calcifer reads either): one URL, so one cache entry and one asking. */
const fileOf = (sha256: string) => sha256.replace(/^sha256:/i, "").toLowerCase()
const vaultOperation = (id: string, operation: string) => `/v1/projects/${encodeURIComponent(id)}/vault/operations/${operation}`
const namedRun = (name: string) => `/v1/runs/${encodeURIComponent(name)}`
export type ProjectRun = { project: string; run: string | number }
const run = (address: ProjectRun) => `/v1/projects/${encodeURIComponent(address.project)}/runs/${encodeURIComponent(address.run)}`
const machine = (name: string) => `/v1/machines/${encodeURIComponent(name)}`
// `org/name` on the wire; a first-party name has no owner, and its org is `_`.
const orgOf = (name: string) => encodeURIComponent(name.includes("/") ? name.slice(0, name.indexOf("/")) : "_")
const baseOf = (name: string) => encodeURIComponent(name.slice(name.indexOf("/") + 1))
const model = (name: string) => `/v1/models/${orgOf(name)}/${baseOf(name)}`
const dataset = (name: string) => `/v1/datasets/${orgOf(name)}/${baseOf(name)}`

export interface DatasetSummary {
  org: string
  name: string
  description: string
  license: string
  tags: string[]
  private: boolean
  releases: number
  snapshots: number
  created_at: string
}

export interface DatasetSearch {
  datasets: DatasetSummary[]
  search: { total: number; limit: number; capped: boolean }
}

export interface DatasetRelease {
  version: string
  visibility: string
  snapshot: { sha256: string; length: number }
  file_count: number
  total_bytes: number
  created_at: string
  warnings?: string[]
}

export interface DatasetSnapshot {
  id: string
  length: number
  file_count: number
  total_bytes: number
  source?: unknown
  splits?: unknown
  metadata?: unknown
  releases: string[]
  created_at: string
}

export interface DatasetCard {
  dataset: DatasetSummary
  releases: DatasetRelease[]
  snapshots: DatasetSnapshot[]
}

export interface RunFilter {
  status?: string
  machine?: string
}

/** A `POST` that only asks what Calcifer holds (`…/held`): a read, tried again as one, and no write of the page's. */
const asks = (path: string) => path.split("?")[0].endsWith("/held")

export class Client {
  readonly transport: Transport
  private hooks: Hooks

  constructor(transport: Transport, hooks: Hooks) {
    this.transport = transport
    this.hooks = hooks
  }

  retireProject(id: string) { this.transport.retireProject(id) }
  allowProject(id: string) { this.transport.allowProject(id) }

  /** What can't reach Calcifer tries again where that's safe, saying each attempt, then gives up. */
  private async send(path: string, init: RequestInit = {}, options: Options = {}): Promise<Response> {
    const safe = init.method !== "POST" || asks(path) || new Headers(init.headers).has("Idempotency-Key")
    const say = (attempt: number) => {
      this.hooks.attempt(attempt)
      options.onAttempt?.(attempt)
    }
    if (options.edit) init = { ...init, headers: { ...Object.fromEntries(new Headers(init.headers)), "Cozy-Edit": options.edit } }
    if (options.keepalive) init = { ...init, keepalive: true }
    for (let attempt = 1; ; attempt++) {
      let failure: ApiError
      try {
        const response = await this.transport.fetch(path, options.once ? { ...init, signal: options.once } : init)
        const revision = Number(response.headers.get("Cozy-Revision"))
        if (revision) options.heard?.(revision)
        if (response.ok || options.accept?.includes(response.status)) {
          if (attempt > 1) say(0)
          return response
        }
        failure = await refusal(response)
        if (notAnswered(failure)) this.hooks.signedOut()
        if (response.status !== 503 || options.once) {
          if (attempt > 1) say(0)
          throw failure
        }
      } catch (error) {
        if (!(error instanceof TypeError)) {
          if (attempt > 1 && aborted(error)) say(0)
          throw error
        }
        failure = unreachable()
      }
      if (!safe || options.once || attempt >= TRIES) {
        if (attempt > 1) say(0)
        throw failure
      }
      say(attempt + 1)
      // Cancelled while it waits to try again, as when cancelled in flight: nothing is being tried any more (cl-1110).
      try { await pause(500 * 2 ** (attempt - 1), init.signal) } catch (error) { say(0); throw error }
    }
  }

  private async json<T>(path: string, init?: RequestInit, options?: Options): Promise<T> {
    return (await this.send(path, init, options)).json()
  }

  /** A stream, opened once: its reader does its own reconnecting. */
  private async opened(path: string, signal: AbortSignal): Promise<Response> {
    const response = await this.transport.fetch(path, { signal, headers: { Accept: "text/event-stream" } })
    if (response.ok) return response
    const failure = await refusal(response)
    if (notAnswered(failure)) this.hooks.signedOut()
    throw failure
  }

  write<T>(method: string, path: string, body: unknown, key?: string, options?: Options): Promise<T> {
    const headers: Record<string, string> = { "Content-Type": "application/json" }
    const text = JSON.stringify(body)
    const asked = keyOf(method, path, text, key, options?.action)
    if (asked) headers["Idempotency-Key"] = asked
    return this.send(path, { method, headers, body: text }, options).then((res) =>
      res.status === 204 ? (undefined as T) : (res.json() as Promise<T>),
    )
  }

  status(): Promise<CalciferStatus> {
    return this.json("/v1/status")
  }

  settings(signal?: AbortSignal): Promise<Settings> {
    return this.json("/v1/settings", { signal })
  }

  /** Changes one of this computer's settings and answers all: the others stay as they are, whatever this page read before. */
  async changeSetting(key: string, value: string): Promise<Settings> {
    await this.write("PATCH", "/v1/settings", { key, value })
    return this.settings()
  }

  /** How the page looks everywhere (cl-1097); none: never set here. */
  appearance(signal?: AbortSignal): Promise<Appearance | null> {
    return this.json("/v1/appearance", { signal })
  }

  setAppearance(appearance: Appearance): Promise<Appearance> {
    return this.write("PUT", "/v1/appearance", appearance)
  }

  /** The one stream, opened once: `EventStream` does its own reconnecting. */
  events(signal: AbortSignal): Promise<Response> {
    return this.transport.fetch("/v1/events", { signal, headers: { Accept: "text/event-stream" } })
  }

  /** The page on `stream` sent what it typed of `project`, as `project.saving` asked before it closes. */
  async saved(stream: string, project: string): Promise<void> {
    await this.send(`/v1/events/${encodeURIComponent(stream)}/saved`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ project }) })
  }

  /** The projects the tabs on `stream` show, which Calcifer holds open while it lasts, and whether one shows a machine's view: the stream
   *  hears runs only of these. Optional `have` carries the lowest cached cursor per project for SSE replay (cl-1360). */
  async show(
    stream: string,
    projects: string[],
    machines: boolean,
    gpus: boolean,
    signal: AbortSignal,
    have?: Record<string, import("./calcifer").ProjectEventCursor>,
  ): Promise<ProjectShowReply> {
    const payload: Record<string, unknown> = { projects, machines, gpus }
    if (have && Object.keys(have).length > 0) payload.have = have
    const body = JSON.stringify(payload)
    const response = await this.send(`/v1/events/${encodeURIComponent(stream)}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body }, { once: signal })
    return response.json()
  }

  // Files

  /** The ranges of the file `digest` Calcifer holds, `[start, end)`; `[0, length)` once it holds it whole. Asked as an answer either way
   *  (`POST …/held`), never a `HEAD`'s 404, which a browser logs as an error. */
  async held(digest: string, signal: AbortSignal, onAttempt?: (attempt: number) => void, projectId?: string): Promise<[number, number][]> {
    const asked = { headers: { "Content-Type": "application/json" }, body: JSON.stringify({ digests: [digest] } satisfies HeldRequest), signal }
    const response = projectId === undefined
      ? await this.send("/v1/files/held", { ...asked, method: "POST" }, { onAttempt })
      : await this.send(`/v1/project-files/held?project=${encodeURIComponent(projectId)}`, { ...asked, method: "POST" }, { onAttempt })
    const answer = (await response.json()) as HeldAnswer
    // A pod's answer is hostile too: read as numbers, and a nonsense range is no range.
    const ranges: [number, number][] = []
    for (const [start, end] of answer.held?.find((row) => row.digest === digest)?.ranges ?? []) {
      if (Number.isSafeInteger(start) && Number.isSafeInteger(end) && start >= 0 && end > start) ranges.push([start, end])
    }
    return ranges
  }

  /** One part of a file: the file's `Held` once it is whole, else null. */
  async put(
    digest: string,
    part: Blob,
    start: number,
    total: number,
    signal: AbortSignal,
    onAttempt?: (attempt: number) => void,
    projectId?: string,
  ): Promise<HeldFile | null> {
    const headers: Record<string, string> = { "Content-Type": "application/octet-stream" }
    if (total > 0) headers["Content-Range"] = `bytes ${start}-${start + part.size - 1}/${total}`
    const response = projectId === undefined
      ? await this.send(`/v1/files/${digest}`, { method: "PUT", headers, body: part, signal }, { onAttempt })
      : await this.send(`/v1/project-files/${digest}?project=${encodeURIComponent(projectId)}`, { method: "PUT", headers, body: part, signal }, { onAttempt })
    return response.status === 204 ? null : response.json()
  }

  // Projects

  projects(limit = 200): Promise<Projects> {
    return this.json(`/v1/projects?limit=${limit}`)
  }

  projectView(id: string, signal?: AbortSignal): Promise<ProjectView> {
    return this.json(`${project(id)}/view`, { signal, cache: "no-store" })
  }

  patchProjectView(id: string, patch: ProjectViewPatch, write: Write = {}): Promise<ProjectView> {
    return this.write("PATCH", `${project(id)}/view`, patch, undefined, write)
  }

  async newProject(body: Open): Promise<Opened> {
    if (body.unencrypted) return this.write("POST", "/v1/projects", body, `project-${crypto.randomUUID()}`)
    if (this.transport.channel) return Promise.reject(new ApiError(403, { kind: "forbidden", code: "vault_local_only", message: "To make an encrypted project, open Cozy on the computer the project will be on" }))
    return this.json("/v1/projects", { method: "POST", headers: { "Content-Type": "application/json", "Cache-Control": "no-store" }, body: JSON.stringify(body), cache: "no-store" })
  }

  vault(id: string, signal?: AbortSignal): Promise<VaultStatus> {
    return this.json(`${project(id)}/vault`, { signal, cache: "no-store" })
  }

  /** One operation ID survives connection loss; credentials and final secrets stay in this caller's memory. */
  async vaultChange(id: string, body: Partial<VaultAsk> & Pick<VaultAsk, "action">, onProgress?: (event: VaultProgress) => void, signal?: AbortSignal): Promise<VaultChanged> {
    if (this.transport.channel) throw new ApiError(403, { kind: "forbidden", code: "vault_local_only", message: "To enter a passphrase or recovery secret, open this project on the computer it's on" })
    signal?.throwIfAborted()
    // Activity is a frequent, best-effort clock update, not a durable operation.
    if (body.action === "activity") {
      return this.json(`${project(id)}/vault`, { method: "POST", headers: { "Content-Type": "application/json", "Cache-Control": "no-store" }, body: JSON.stringify(body), cache: "no-store", signal })
    }
    const operation = `p3_${crypto.randomUUID()}`
    const serialized = JSON.stringify(body)
    const incomplete = () => new ApiError(0, {
      kind: "unavailable", code: "vault_stream_incomplete",
      message: "The connection dropped before the change finished, and it may still be running. Check the project's encryption before you try again.",
    })
    const invalid = () => new ApiError(502, { kind: "internal", code: "vault_stream_invalid", message: "Couldn't read Cozy's reply about the change. Check the project's encryption before you try again." })
    const terminal: { changed?: VaultChanged; failure?: ApiError } = {}
    let attempt = 0
    let acknowledged = false
    let progress = ""
    try {
      for (;;) {
        signal?.throwIfAborted()
        attempt++
        const stop = new AbortController()
        const cancel = () => stop.abort(signal?.reason)
        signal?.addEventListener("abort", cancel, { once: true })
        let silent = false
        let quiet: ReturnType<typeof setTimeout> | undefined
        // Same 45-second silence rule as the shared event stream. Comments are health, not progress.
        const heard = () => {
          clearTimeout(quiet)
          quiet = setTimeout(() => {
            silent = true
            stop.abort()
          }, 45_000)
        }
        heard()
        try {
          const init: RequestInit = {
            headers: { "Content-Type": "application/json", Accept: "text/event-stream", "Cache-Control": "no-store" },
            body: serialized, cache: "no-store", signal: stop.signal,
          }
          const response = await this.send(vaultOperation(id, operation), { ...init, method: "PUT" }, { once: stop.signal })
          this.hooks.attempt(0)
          heard()
          if (!response.headers.get("Content-Type")?.toLowerCase().startsWith("text/event-stream")) throw invalid()
          {
            if (!response.body) throw incomplete()
            try {
              await readEvents(response.body, (data) => {
                if (terminal.changed || terminal.failure) return
                let event: VaultEvent
                try { event = JSON.parse(data) as VaultEvent } catch { throw invalid() }
                switch (event?.type) {
                  case "accepted":
                    if (typeof event.action !== "string") throw invalid()
                    if (!acknowledged) onProgress?.({ type: "accepted", action: event.action })
                    acknowledged = true
                    break
                  case "progress": {
                    if (typeof event.phase !== "string" || !Number.isFinite(event.files_done) || event.files_done < 0 || !Number.isFinite(event.bytes_done) || event.bytes_done < 0) throw invalid()
                    const files_total = event.files_total ?? 0, bytes_total = event.bytes_total ?? 0
                    if (!Number.isFinite(files_total) || files_total < 0 || !Number.isFinite(bytes_total) || bytes_total < 0) throw invalid()
                    const update: VaultProgress = { type: "progress", phase: event.phase, files_done: event.files_done, bytes_done: event.bytes_done, files_total, bytes_total }
                    const current = JSON.stringify(update)
                    if (current !== progress) onProgress?.(update)
                    progress = current
                    acknowledged = true
                    break
                  }
                  case "completed":
                    if (!event.changed?.vault) throw invalid()
                    terminal.changed = event.changed
                    stop.abort()
                    break
                  case "failed":
                    if (typeof event.error?.message !== "string" || typeof event.error.code !== "string" || typeof event.error.kind !== "string") throw invalid()
                    terminal.failure = new ApiError(failureStatus[event.error.kind] ?? 500, event.error)
                    stop.abort()
                    break
                  default: throw invalid()
                }
              }, heard)
            } catch (error) {
              if (!terminal.changed && !terminal.failure) throw error
            }
          }
          if (terminal.failure) throw terminal.failure
          if (!terminal.changed) throw incomplete()
          return terminal.changed
        } catch (error) {
          signal?.throwIfAborted()
          if (terminal.failure || terminal.changed) throw error
          const lost = silent || error instanceof TypeError || (error instanceof ApiError && error.status === 0)
          if (!lost) throw error
        } finally {
          clearTimeout(quiet)
          signal?.removeEventListener("abort", cancel)
          stop.abort()
        }
        this.hooks.attempt(attempt + 1)
        await pause(Math.min(5000, 500 * 2 ** Math.min(attempt - 1, 4)), signal)
      }
    } finally {
      this.hooks.attempt(0)
      if (terminal.changed || terminal.failure) {
        // No secret in this cleanup request; losing it leaves expiry to the server.
        void this.transport.fetch(vaultOperation(id, operation), { method: "DELETE", cache: "no-store", headers: { "Cache-Control": "no-store" } })
          .then((response) => response.body?.cancel()).catch(() => {})
      }
    }
  }

  project(id: string, signal?: AbortSignal): Promise<ProjectState> {
    return this.json(project(id), { signal })
  }

  /** One asset as it is now: what a change of it costs, whatever else the project holds. */
  asset(id: string, name: string, signal?: AbortSignal): Promise<AssetVersions> {
    return this.json(`${project(id)}/assets/${encodeURIComponent(name)}`, { signal })
  }

  /** One take's full persisted provenance (tool, routed setup, fields, origin) via `GET /v1/projects/{id}/nodes?names=<name>.<version>&full=true`. */
  async nodeTake(id: string, name: string, version: number, signal?: AbortSignal): Promise<NodeTakeSnapshot | null> {
    const query = encodeURIComponent(`${name}.${version}`)
    const reply = await this.json<NodesSnapshotResponse>(`${project(id)}/nodes?names=${query}&full=true`, { signal })
    const entry = reply.nodes[name] ?? Object.values(reply.nodes)[0]
    const takes = entry?.takes
    if (!Array.isArray(takes) || !takes.length) return null
    return takes.find((take) => take.number === version) ?? takes[0] ?? null
  }

  /** These boxes as they stand, at once: those gone said as gone, an answer, never a 404 a browser logs. */
  readAssets(id: string, names: string[], signal?: AbortSignal): Promise<AssetsRead> {
    return this.json(`${project(id)}/read`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ names } satisfies ReadAssets), signal })
  }

  projectAddress(reference: string): Promise<ProjectAddress> {
    return this.json(`${project(reference)}/address`)
  }

  /** What's said of the project besides its assets. */
  projectHead(id: string): Promise<ProjectState> {
    return this.json(`${project(id)}?assets=false`)
  }

  import(id: string, key: string, body: Import, write: Write = {}): Promise<Imported> {
    return this.write("POST", `${project(id)}/imports`, body, key, write)
  }

  /** Pins `name` to `version`: a short run of digits is its version, anything else a hash prefix of a file of the project. */
  approve(id: string, name: string, version: string, write: Write = {}): Promise<Approved> {
    return this.write("POST", `${project(id)}/approve`, { name, version }, undefined, write)
  }

  /** Its pin's line gone, so its state follows its inputs again. */
  unpin(id: string, name: string, write: Write = {}): Promise<Unpinned> {
    return this.write("POST", `${project(id)}/unpin`, { name }, undefined, write)
  }

  /** A new version of each of `names`, on these machines; none: Calcifer's to say (cl-894). A `pickup` goes with this one render of one box.
   *  On `new:<card>`, `gpus` of it, `agreed` is the price agreed to (`renderQuote`): Calcifer orders that one rental and renders there (cl-1066). */
  render(
    id: string,
    names: string[],
    on: string[],
    key: string,
    also: Pick<Runs, "character_look" | "video_shot" | "video_span" | "video_makes" | "with" | "pickup" | "takes" | "gpus" | "no_enhance" | "agreed" | "question" | "pasted" | "returned" | "join" | "draft">,
    write: WriteInTurn,
  ): Promise<Asked> {
    return this.write("POST", `${project(id)}/runs`, { names, on, ...also }, key, write)
  }

  /** A run that ended without its result, asked again as it was. */
  retryRun(id: string, run: number, key: string): Promise<unknown> {
    return this.write("POST", `${project(id)}/runs/${run}/retry`, {}, key)
  }

  /** Which of take `number`'s upscales stands for it; null: its own file. */
  pickUpscale(id: string, name: string, number: number, upscale: string | null): Promise<unknown> {
    return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/versions/${number}/upscale`, { id: upscale })
  }

  /** An upscale discarded, or with `back` beside its take again. */
  moveUpscale(id: string, name: string, upscale: string, back = false): Promise<unknown> {
    if (back) return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/upscales/${encodeURIComponent(upscale)}`, {})
    return this.write("DELETE", `${project(id)}/assets/${encodeURIComponent(name)}/upscales/${encodeURIComponent(upscale)}`, undefined)
  }

  /** What a render of `names` on `new:<card>` would rent, one rental for all it sends, and its price; `null`: it sends nothing to a machine (cl-1066). */
  renderQuote(id: string, names: string[], on: string, also: Partial<Pick<Runs, "character_look" | "video_shot" | "video_span" | "video_makes" | "with" | "gpus" | "n" | "pickup" | "question" | "returned">> = {}): Promise<RunQuote | null> {
    return this.write("POST", `${project(id)}/render-quotes`, { names, on: [on], ...also })
  }

  /** Has chat `name` go on working on the project, answered with what it's doing then (cl-1486). */
  chatWork(id: string, name: string, said: Exclude<WorkSay, { say: "refuse" }>, write: WriteInTurn): Promise<WorkNow[]> {
    return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/work`, said, undefined, write)
  }

  /** A person's no to what chat `name` asks. */
  refuseWork(id: string, name: string, said: Extract<WorkSay, { say: "refuse" }>): Promise<WorkNow[]> {
    return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/work`, said)
  }

  /** Puts a message in line in chat `name` (cl-1743). */
  lineUp(id: string, name: string, said: MessageSay, write: WriteInTurn): Promise<MessageNow[]> {
    return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/messages`, said, undefined, write)
  }

  assistant(id: string, signal?: AbortSignal): Promise<AssistantNow> {
    return this.json(`${project(id)}/assistant`, { signal })
  }

  /** Says something to the project's assistant, which answers it once it's done with what was said before. */
  tellAssistant(id: string, said: object, write: WriteInTurn): Promise<MessageNow[]> {
    return this.write("POST", `${project(id)}/assistant`, said, undefined, write)
  }

  /** All of a message in line. */
  message(id: string, name: string, take: string): Promise<MessageNow> {
    return this.json(`${project(id)}/assets/${encodeURIComponent(name)}/messages/${take}`)
  }

  /** Changes a message in line, or sends it. */
  changeMessage(id: string, name: string, take: string, change: MessageChange, write: WriteInTurn): Promise<MessageNow[]> {
    return this.write("PATCH", `${project(id)}/assets/${encodeURIComponent(name)}/messages/${take}`, change, undefined, write)
  }

  /** Reads the focused video node's Qwen-4 Director Chat thread (cl-1846). */
  directorThread(id: string, name: string): Promise<DirectorThread> {
    return this.json(`${project(id)}/assets/${encodeURIComponent(name)}/director`)
  }

  /** Sends one user message to the focused video node's Qwen-4 Director Chat (cl-1846). */
  sendDirectorMessage(id: string, name: string, body: DirectorSend, write: Write = {}): Promise<DirectorSendReply> {
    return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/director`, body, undefined, write)
  }

  /** Stops any active Qwen-4 Director Chat turn on the focused video node (cl-1846). */
  stopDirector(id: string, name: string, write: Write = {}): Promise<DirectorStopped> {
    return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/director/stop`, {}, undefined, write)
  }

  /** Clears the focused video node's Director Chat thread (cl-1846). */
  clearDirectorThread(id: string, name: string, write: Write = {}): Promise<DirectorCleared> {
    return this.write("DELETE", `${project(id)}/assets/${encodeURIComponent(name)}/director`, undefined, undefined, write)
  }

  /** Explicitly approves and starts a proposed autonomous director loop with an Idempotency-Key (cl-1848). */
  startDirectorLoop(id: string, name: string, body: DirectorLoopStart, key?: string, write: Write = {}): Promise<DirectorLoopView> {
    const idempotencyKey = key ?? (write.action ? undefined : `director-loop-start-${crypto.randomUUID()}`)
    return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/director/loop/start`, body, idempotencyKey, write)
  }

  /** Pauses an active autonomous director loop cleanly after the current shot finishes (cl-1848). */
  pauseDirectorLoop(id: string, name: string, write: Write = {}): Promise<DirectorLoopView> {
    return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/director/loop/pause`, {}, undefined, write)
  }

  /** Resumes a paused autonomous director loop ("Go on"), preserving its counters (cl-1848). */
  resumeDirectorLoop(id: string, name: string, body: DirectorLoopResume = {}, write: Write = {}): Promise<DirectorLoopView> {
    return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/director/loop/resume`, body, undefined, write)
  }

  /** Enables or disables the per-video opt-in Autonomous Director Loop toggle (default OFF; cl-1848). */
  toggleDirectorLoop(id: string, name: string, body: DirectorLoopToggle, write: Write = {}): Promise<DirectorLoopToggled> {
    return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/director/loop/toggle`, body, undefined, write)
  }

  /** The machines the project's runs and renders go to, each to whichever finishes first; none: any. */
  setMachines(id: string, machines: string[]): Promise<ProjectMachines> {
    return this.write("PUT", `${project(id)}/machines`, { machines })
  }

  /** How the page looks with this project open; null: as everywhere (cl-1097). */
  setProjectAppearance(id: string, appearance: Appearance | null): Promise<{ appearance: Appearance | null }> {
    return this.write("PUT", `${project(id)}/appearance`, { appearance })
  }

  /** A warning its person has seen, by its `id`. No file goes with it. */
  dismissWarning(id: string, warning: string): Promise<unknown> {
    return this.write("DELETE", `${project(id)}/warnings/${encodeURIComponent(warning)}`, {})
  }

  /** The project called `name`: its folder renamed where it is (cl-1097). */
  renameProject(id: string, name: string): Promise<ProjectMoved> {
    return this.write("PUT", `${project(id)}/name`, { name })
  }

  /** Files its renders made and nothing in it uses any more (cl-1841). */
  leftovers(id: string, signal?: AbortSignal): Promise<Leftovers> {
    return this.json(`${project(id)}/leftovers`, { signal })
  }

  /** Its folder moved to the trash (cl-1097). */
  deleteProject(id: string): Promise<ProjectMoved> {
    return this.write("DELETE", project(id), undefined)
  }

  /** One that isn't reachable now goes from the list; its folder is left as it is. */
  unlistProject(id: string): Promise<ProjectMoved> {
    return this.write("DELETE", `${project(id)}/listing`, undefined)
  }

  /** What a render of `names` on this computer alone would do poorly, a line a tool. */
  fit(id: string, names: string[], made?: With, draft?: string): Promise<Fit> {
    return this.write("POST", `${project(id)}/fit`, { names, with: made, draft })
  }

  /** A tool dropped on the canvas. */
  newAsset(id: string, key: string, body: NewAsset, write: Write = {}): Promise<AssetMade> {
    return this.write("POST", `${project(id)}/assets`, body, key, write)
  }

  /** Boxes copied, each with its versions: one step of the history. */
  copies(id: string, key: string, body: Copies, write: Write = {}): Promise<Copied> {
    return this.write("POST", `${project(id)}/copies`, body, key, write)
  }

  /** These inputs set. With `read`, only if its own lines are still what that read. */
  /** The fields it names, over whatever they hold: the rest stay as anyone left them. */
  patchAsset(id: string, name: string, body: AssetPatch, write: Write = {}): Promise<AssetPatched> {
    return this.write("PATCH", asset(id, name), body, undefined, write)
  }

  /** The same of one draft of the box, whichever it says. `active` opens it: the box says this one from now. */
  patchDraft(id: string, name: string, draft: string, body: DraftPatch, write: Write = {}): Promise<DraftPatched> {
    return this.write("PATCH", draftOf(id, name, draft), body, undefined, write)
  }

  deleteAsset(id: string, name: string, write: Write = {}): Promise<AssetDeleted> {
    return this.write("DELETE", `${project(id)}/assets/${encodeURIComponent(name)}`, {}, undefined, write)
  }

  /** A file joins a box as its next version. */
  addVersion(id: string, name: string, source: string, write: Write = {}): Promise<VersionMoved> {
    return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/versions`, { source }, undefined, write)
  }

  /** One take or version off its box. Its number is kept, and its file until `reclaim`. */
  discardVersion(id: string, name: string, number: number, write: Write = {}): Promise<VersionMoved> {
    return this.write("DELETE", `${project(id)}/assets/${encodeURIComponent(name)}/versions/${number}`, {}, undefined, write)
  }

  /** Plays `film` for its timeline shot from now on until the shot changes or gets a newer film (cl-1845). */
  chooseShotFilm(id: string, name: string, film: string, write: Write = {}): Promise<void> {
    return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/films/${encodeURIComponent(film)}`, {}, undefined, write)
  }

  /** Discards one timeline shot film (undoable via project history, cl-1845). */
  discardShotFilm(id: string, name: string, film: string, write: Write = {}): Promise<void> {
    return this.write("DELETE", `${project(id)}/assets/${encodeURIComponent(name)}/films/${encodeURIComponent(film)}`, {}, undefined, write)
  }

  /** Picture of one of a timeline shot's references: its cached cutout when found, else the referenced frame (cl-1848). */
  shotRefPicture(id: string, name: string, shot: string, index: number, v?: string): string {
    const query = v ? `?v=${encodeURIComponent(v)}` : ""
    return `${project(id)}/assets/${encodeURIComponent(name)}/shots/${encodeURIComponent(shot)}/refs/${index}/picture${query}`
  }

  /** A Scene as its box plays it (cl-1959). */
  sceneFilm(id: string, name: string, signal?: AbortSignal): Promise<SceneFilm> {
    return this.json(`${project(id)}/assets/${encodeURIComponent(name)}/scene`, { signal })
  }

  /** Shot `number`'s grey clip or its still, as the Scene was at `rev`. */
  sceneFile(id: string, name: string, number: number, as: "mp4" | "png", rev: string): string {
    return `${project(id)}/assets/${encodeURIComponent(name)}/scene/${number}.${as}?rev=${rev}`
  }

  /** This version was looked at: it leaves the box's `unseen` in its project-owned activity journal (cl-928). No key: saying it twice is saying it once. */
  async seen(id: string, name: string, number: number, write: Write = {}): Promise<void> {
    await this.send(`${project(id)}/assets/${encodeURIComponent(name)}/versions/${number}/seen`, { method: "POST" }, { once: write.once })
  }

  /** A draft of a box, whole; null: it's gone. No key: saying it twice is saying it once. */
  putDraft(id: string, name: string, draft: string, body: Draft | null, { once, keepalive }: Write = {}): Promise<Drafts> {
    return body
      ? this.json(`${project(id)}/assets/${encodeURIComponent(name)}/drafts/${encodeURIComponent(draft)}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }, { once, keepalive })
      : this.json(`${project(id)}/assets/${encodeURIComponent(name)}/drafts/${encodeURIComponent(draft)}`, { method: "DELETE" }, { once, keepalive })
  }

  /** The box currently focused in `id` (or `null` on the canvas overview): Calcifer prefetches only this box when it has a tool attached. */
  async focus(id: string, name: string | null, signal?: AbortSignal): Promise<void> {
    await this.send(`${project(id)}/focus`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) }, { once: signal })
  }

  /** Auto-describes an image asset via VLM (`POST /v1/projects/{id}/assets/{name}/caption`) and persists its description unless `dry_run` is set. */
  captionAsset(
    id: string,
    name: string,
    body: CaptionAssetRequest = {},
    signal?: AbortSignal,
  ): Promise<CaptionAssetResponse> {
    return this.write(
      "POST",
      `${project(id)}/assets/${encodeURIComponent(name)}/caption`,
      body,
      undefined,
      { once: signal },
    )
  }

  /** Runs memoized Layer 2 prompt enhancement (`POST /v1/projects/{id}/assets/{name}/enhance`) and persists the result into project CRDT state. */
  enhanceAsset(
    id: string,
    name: string,
    body: EnhanceAssetRequest = {},
    signal?: AbortSignal,
  ): Promise<EnhanceAssetResponse> {
    return this.write(
      "POST",
      `${project(id)}/assets/${encodeURIComponent(name)}/enhance`,
      body,
      undefined,
      { once: signal },
    )
  }

  /** Cancels any active queued or running speculative prompt enhancement for this box (`cl-1855`). */
  async cancelEnhanceAsset(id: string, name: string, once?: AbortSignal): Promise<void> {
    await this.send(`${project(id)}/assets/${encodeURIComponent(name)}/enhance`, { method: "DELETE" }, { once })
  }

  /** Crops an image asset (`POST /v1/projects/{id}/assets/{name}/crop`) to normalized `[0..1]` source coordinates and creates a new version. */
  cropAsset(
    id: string,
    name: string,
    body: CropAssetRequest,
    write: Write = {},
  ): Promise<CropAssetResponse> {
    return this.write("POST", `${project(id)}/assets/${encodeURIComponent(name)}/crop`, body, undefined, write)
  }

  /** The project's history, newest first (optionally filtered to a scope: `"canvas"` or `"node:<box_id>"`). */
  history(id: string, limit: number, scope?: string): Promise<History> {
    const query = new URLSearchParams({ limit: String(limit) })
    if (scope) query.set("scope", scope)
    return this.json(`${project(id)}/history?${query}`)
  }

  /** An entry taken back: by its id, or the edit this page called it. */
  undo(id: string, target: HistoryStep, write: Write = {}): Promise<HistoryStepped> {
    return this.write("POST", `${project(id)}/history/undo`, target, undefined, write)
  }

  /** What undo took back, done again. */
  redo(id: string, target: HistoryStep, write: Write = {}): Promise<HistoryStepped> {
    return this.write("POST", `${project(id)}/history/redo`, target, undefined, write)
  }

  /** What was deleted and can still come back, newest first. */
  deleted(id: string): Promise<Deleted> {
    return this.json(`${project(id)}/deleted`)
  }

  restoreDeleted(id: string, item: string, write: Write = {}): Promise<Restored> {
    return this.write("POST", `${project(id)}/deleted/${encodeURIComponent(item)}`, {}, undefined, write)
  }

  /** One of them gone for good now, if it's still as it was listed. */
  async forgetDeleted(id: string, item: string): Promise<void> {
    await this.send(`${project(id)}/deleted/${encodeURIComponent(item)}`, { method: "DELETE" })
  }

  /** What can be dropped on a canvas: installed tools only (`cozy/edit`, local code, built-in Strassen/LLM packages, and installed `.wasm` packages). */
  tools(q: string, project: string | null, signal?: AbortSignal): Promise<Tools> {
    const asked = new URLSearchParams()
    if (q) asked.set("q", q)
    if (project) asked.set("project", project)
    return this.json(`/v1/tools?${asked}`, { signal })
  }

  /** The Hub's packages that make media, for the separate Browse & Install menu. */
  browseTools(q: string, limit: number, signal?: AbortSignal, offset?: number): Promise<Browsed> {
    const asked = new URLSearchParams({ limit: String(limit) })
    if (q) asked.set("q", q)
    if (offset) asked.set("offset", String(offset))
    return this.json(`/v1/tools/browse?${asked}`, { signal })
  }

  /** Every built-in Strassen/LLM package and locally installed `.wasm` package. */
  installedPackages(signal?: AbortSignal): Promise<InstalledPackages> {
    return this.json("/v1/packages/installed", { signal })
  }

  /** Install a `.wasm` package from TensorHub or a local `.wasm` path into `~/.cozy/packages/<sha256>/`, or, answered with a run, update
   *  Cozy first. */
  installPackage(request: InstallPackageRequest, once?: AbortSignal): Promise<InstallAnswer> {
    return this.write("POST", "/v1/packages/install", request, undefined, { once })
  }

  /** Uninstall a locally installed `.wasm` package from `~/.cozy/packages/` (built-ins are refused with 409). */
  uninstallPackage(name: string, once?: AbortSignal): Promise<UninstalledPackage> {
    return this.write("DELETE", `/v1/packages/installed/${orgOf(name)}/${baseOf(name)}`, undefined, undefined, { once })
  }

  /** These assets' queued work dropped and their runs canceled. */
  cancelRender(id: string, names: string[], once?: AbortSignal): Promise<unknown> {
    return this.write("POST", `${project(id)}/cancel`, { names }, undefined, { once })
  }

  /** Asset `name`'s renders that wait for room for their prompt's rewriter go with the prompt as it was written (cl-1762). */
  async asWritten(id: string, name: string, once?: AbortSignal): Promise<void> {
    await this.send(`${project(id)}/assets/${encodeURIComponent(name)}/as-written`, { method: "POST" }, { once })
  }

  /** Asset `name`'s renders that wait for a person's word may download what they were `shown`, and no more, to this computer; with `budget`,
   *  the models there may take that much. */
  async agreeToDownloads(id: string, name: string, shown?: Pick<Asks, "bytes" | "models">, budget?: number, once?: AbortSignal): Promise<void> {
    const said = { bytes: shown?.bytes ?? 0, models: shown?.models ?? [], budget_bytes: budget }
    await this.send(`${project(id)}/assets/${encodeURIComponent(name)}/downloads`, { method: "POST", body: JSON.stringify(said), headers: { "Content-Type": "application/json" } }, { once })
  }

  /** These takes, by id, dropped from the queue or their runs canceled (cl-945). */
  cancelTakes(id: string, takes: string[], once?: AbortSignal): Promise<unknown> {
    return this.write("POST", `${project(id)}/cancel`, { names: [], takes }, undefined, { once })
  }

  rename(id: string, from: string, to: string, write: Write = {}): Promise<Renamed> {
    return this.write("POST", `${project(id)}/rename`, { from, to }, undefined, write)
  }

  canvas(id: string, signal?: AbortSignal): Promise<Canvas> {
    return this.json(`${project(id)}/canvas`, { signal })
  }

  /** Rows set; one in `placed`, this page's own working, only if no other client wrote it after the revision it was worked out from, else answered in `kept` as it is. */
  moveCards(id: string, cards: Record<string, Card | null>, placed: Record<string, number>, write: Write = {}): Promise<CanvasPatched> {
    return this.write("PATCH", `${project(id)}/canvas`, { cards, ...(Object.keys(placed).length ? { placed } : {}) }, undefined, write)
  }

  /** A picture or a poster as the canvas and every list draw it, kept in the project as its file landed (cl-982); with `w`, a strip of
   *  `strip` frames or a waveform (a sound's, or with `wave` a video's) that wide. */
  thumb(id: string, sha256: string, w?: number, strip?: number, wave?: boolean): string {
    const asked = [w ? `w=${w}` : "", strip ? `strip=${strip}` : "", wave ? "wave=true" : ""].filter(Boolean).join("&")
    return `${project(id)}/thumbs/${fileOf(sha256)}?${asked}`
  }

  /** A short, silent video preview or a playable copy of an audio file. */
  preview(id: string, sha256: string): string {
    return `${project(id)}/thumbs/${fileOf(sha256)}?preview=true`
  }

  /** What the Timeline plays in place of a video that a browser plays badly; `204`: it plays well itself (cl-1948). */
  light(id: string, sha256: string): string {
    return `${project(id)}/thumbs/${fileOf(sha256)}?light=true`
  }

  /** A video's own picture at second `at`, as large as the video. */
  picture(id: string, sha256: string, at: number): string {
    return `${project(id)}/thumbs/${fileOf(sha256)}?at=${at}`
  }

  file(id: string, file: string): string {
    return `${project(id)}/${file.split("/").map(encodeURIComponent).join("/")}`
  }

  /** A file route's file downloaded as `name`, its extension Calcifer's: `hei.2` saves `hei.2.png`. */
  download(path: string, name: string): void {
    this.transport.save(`${path}${path.includes("?") ? "&" : "?"}download=${encodeURIComponent(name)}`)
  }

  // Runs

  runs(id: string, filter: RunFilter, limit: number, signal?: AbortSignal, before?: number): Promise<RunList> {
    const query = new URLSearchParams({ limit: String(limit) })
    for (const [name, value] of Object.entries(filter)) if (value) query.set(name, value)
    if (before !== undefined) query.set("before", String(before))
    return this.json(`${project(id)}/runs?${query}`, { signal })
  }

  run(address: ProjectRun, signal?: AbortSignal): Promise<Run> {
    return this.json(run(address), { signal })
  }

  /** With its measurements, calls, report and what it was asked. */
  runFull(address: ProjectRun, signal?: AbortSignal): Promise<Run> {
    return this.json(`${run(address)}?detail=full`, { signal })
  }

  cancelRun(address: ProjectRun, once?: AbortSignal): Promise<Run> {
    return this.write("POST", `${run(address)}/cancel`, {}, undefined, { once })
  }

  /** Stops what Calcifer itself does, an operation that `stops`. */
  stopOperation(id: string): Promise<null> {
    return this.json(`/v1/operations/${encodeURIComponent(id)}`, { method: "DELETE" })
  }

  /** A Calcifer maintenance job, by its run id. */
  jobRun(id: string, signal?: AbortSignal): Promise<Run> {
    return this.json(namedRun(id), { signal })
  }

  /** Cancels a Calcifer maintenance job (or named run) by its run id or name (`POST /v1/runs/{id}/cancel`). */
  cancelJob(id: string, once?: AbortSignal): Promise<Run> {
    return this.write("POST", `${namedRun(id)}/cancel`, {}, undefined, { once })
  }

  /** A run's log and events after a place in them, opened once: its reader resumes it. */
  runEvents(address: ProjectRun, after: number, signal: AbortSignal): Promise<Response> {
    return this.opened(`${run(address)}/events${after ? `?starting_after=${after}` : ""}`, signal)
  }

  /** Where an output's bytes are served, once they landed here. With `rev`, that revision's own address: a player loads a newer one afresh. */
  output(address: ProjectRun, name: string, index: number, rev?: number): string {
    const query = new URLSearchParams([...(index ? [["index", String(index)]] : []), ...(rev ? [["rev", String(rev)]] : [])]).toString()
    return `${run(address)}/outputs/${encodeURIComponent(name)}${query ? `?${query}` : ""}`
  }

  /** A running run's newest picture of what it's making, from its machine (cr-282): asking is what keeps it making them. */
  runPreview(address: ProjectRun): string {
    return `${run(address)}/preview`
  }

  /** How to play an output straight from its machine. */
  play(address: ProjectRun, name: string, index: number): Promise<Play> {
    const output = encodeURIComponent(index ? `${name}/${index}` : name)
    return this.json(`${run(address)}/play?output=${output}`)
  }

  /** A run by its name, `SE-5`, from any scope (cl-987): Calcifer finds its project. */
  namedRun(name: string, signal?: AbortSignal): Promise<Run> {
    return this.json(namedRun(name), { signal })
  }

  /** What a run of `target` would call: a package's functions, and a named function's request. Runs nothing. */
  target(target: string, signal?: AbortSignal): Promise<Target> {
    return this.json(`/v1/targets?target=${encodeURIComponent(target)}`, { signal })
  }

  /** `null`: it rents nothing, as what Calcifer does itself. */
  runQuote(request: RunRequest, key?: string): Promise<RunQuote | null> {
    return this.write("POST", "/v1/run-quotes", request, key)
  }

  /** One of Calcifer's own jobs (`cozy/…`) as the run request it is: `asked` is its fields, but for where it goes. */
  private jobRequest(target: string, { on, agreed, gpus, ...input }: Record<string, unknown>): RunRequest {
    return { target, input, ...(on ? { on } : {}), ...(agreed ? { agreed } : {}), ...(gpus ? { gpus } : {}) } as RunRequest
  }

  jobQuote(target: string, asked: object): Promise<RunQuote | null> {
    return this.runQuote(this.jobRequest(target, asked as Record<string, unknown>))
  }

  job(target: string, asked: object, key: string): Promise<Submitted> {
    return this.submitJob(this.jobRequest(target, asked as Record<string, unknown>), key)
  }

  submit(id: string, request: RunRequest, key: string): Promise<Submitted> {
    if (request.project != null && request.project !== id) throw new Error("The run belongs to another project")
    return this.write("POST", `${project(id)}/runs/submit`, { ...request, project: id }, key)
  }

  /** One of Calcifer's jobs (an install, a download, an upload, a quantization: cl-1028), no project's run. */
  submitJob(request: RunRequest, key: string): Promise<Submitted> {
    if (request.project != null) throw new Error("Project runs require their project's route")
    return this.write("POST", "/v1/runs", request, key)
  }

  // Machines

  /** `refresh` lists every Hub again first, which takes as long as they do. */
  machines(refresh = false): Promise<MachineList> {
    return this.json(`/v1/machines${refresh ? "?refresh=true" : ""}`)
  }

  machine(name: string, signal?: AbortSignal): Promise<Machine> {
    return this.json(machine(name), { signal })
  }

  addMachine(name: string, address: string, fingerprint: string): Promise<Machine> {
    return this.write("POST", "/v1/machines", { kind: "add", name, address, fingerprint })
  }

  endMachine(name: string, force: boolean): Promise<Ended> {
    return this.json(`${machine(name)}${force ? "?force=true" : ""}`, { method: "DELETE" })
  }

  keepAlive(name: string): Promise<Keepalive> {
    return this.write("POST", `${machine(name)}/keepalive`, {})
  }

  updateMachine(name: string, update: MachineUpdate, key: string): Promise<Updating> {
    return this.write("POST", `${machine(name)}/update`, update, key)
  }

  machineLogEvents(name: string, log: MachineLogName, lines: number, after: string | null, signal: AbortSignal): Promise<Response> {
    const place = after ? `&after=${encodeURIComponent(after)}` : ""
    return this.opened(`${machine(name)}/logs/${log}?lines=${lines}${place}`, signal)
  }

  // Packages

  packages(q: string, limit: number, signal?: AbortSignal): Promise<PackageSearch> {
    return this.json(`/v1/packages?limit=${limit}${q ? `&q=${encodeURIComponent(q)}` : ""}`, { signal })
  }

  // Models

  /** The Hub's models: of `family` and `role` only when said, and with no `noTag` (`nsfw` leaves out models that make sexual or nude images). */
  models(q: string, limit: number, signal?: AbortSignal, only: { family?: string; role?: "model" | "lora"; noTag?: string; offset?: number } = {}): Promise<ModelSearch> {
    const asked = new URLSearchParams({ limit: String(limit) })
    if (q) asked.set("q", q)
    if (only.family) asked.set("family", only.family)
    if (only.role) asked.set("role", only.role)
    if (only.noTag) asked.set("no_tag", only.noTag)
    if (only.offset) asked.set("offset", String(only.offset))
    return this.json(`/v1/models?${asked}`, { signal })
  }

  model(name: string, signal?: AbortSignal): Promise<ModelDetail> {
    return this.json(model(name), { signal })
  }

  /** What a box shows of a model: its triggers, strength, tags and family, as this computer keeps them; without its releases. */
  keptModel(name: string, signal?: AbortSignal): Promise<ModelDetail> {
    return this.json(`${model(name)}?kept=true`, { signal })
  }

  /** The families a model's weights can verify as, for its owner to pick from. */
  families(signal?: AbortSignal): Promise<Families> {
    return this.json("/v1/families", { signal })
  }

  editModel(name: string, edit: ModelEdit): Promise<ModelEdited> {
    return this.write("PATCH", model(name), edit)
  }

  // Datasets

  datasets(q: string, limit: number, signal?: AbortSignal, offset?: number): Promise<DatasetSearch> {
    const asked = new URLSearchParams({ limit: String(limit) })
    if (q) asked.set("q", q)
    if (offset) asked.set("offset", String(offset))
    return this.json(`/v1/datasets?${asked}`, { signal })
  }

  dataset(name: string, signal?: AbortSignal): Promise<DatasetCard> {
    return this.json(dataset(name), { signal })
  }

  /** The Hub never reuses a version, so asking again is safe and takes no key. */
  modelPublish(name: string, version: string, checkpoints: string[]): Promise<ModelReleased> {
    return this.write("POST", `${model(name)}/releases`, { version, checkpoints })
  }

  modelUnpublish(name: string, version: string): Promise<ModelUnpublished> {
    return this.write("POST", `${model(name)}/releases/${encodeURIComponent(version)}/unpublish`, {})
  }

  deleteModel(name: string): Promise<unknown> {
    return this.json(model(name), { method: "DELETE" })
  }

  deleteModelRelease(name: string, version: string): Promise<unknown> {
    return this.json(`${model(name)}/releases/${encodeURIComponent(version)}`, { method: "DELETE" })
  }

  deleteModelCheckpoint(name: string, checkpoint: string): Promise<unknown> {
    return this.json(`${model(name)}/checkpoints/${encodeURIComponent(checkpoint)}`, { method: "DELETE" })
  }

  // Account

  account(signal?: AbortSignal): Promise<Account> {
    return this.json("/v1/account", { signal })
  }

  sendCode(purpose: "sign_in" | "sign_out_everywhere", email?: string): Promise<Code> {
    return this.write("POST", "/v1/account/codes", { purpose, ...(email ? { email } : {}) })
  }

  proveCode(id: string, code: string): Promise<Proven> {
    return this.write("POST", `/v1/account/codes/${encodeURIComponent(id)}`, { code })
  }

  /** The step the Hub's AuthKit named, refusing `id`'s code: `path` under its mount, with `body`. */
  stepCode(id: string, path: string, body: unknown): Promise<Proven> {
    return this.write("POST", `/v1/account/codes/${encodeURIComponent(id)}/step`, { path, body })
  }

  nameAccount(name: string): Promise<Account> {
    return this.write("PUT", "/v1/account/name", { name })
  }

  signOut(): Promise<SignedOut> {
    return this.json("/v1/account", { method: "DELETE" })
  }

  claimOrg(org: string): Promise<OrgClaim> {
    return this.write("POST", `/v1/orgs/${encodeURIComponent(org)}/claim`, {})
  }

  // Rentals: nothing here rents but `rent`, under a key that names one order forever.

  async rentalSkus(signal?: AbortSignal): Promise<RentalSku[]> {
    return (await this.json<RentalSkus>("/v1/rental-skus", { signal })).rental_skus
  }

  rentalQuote(order: Rent): Promise<Quote> {
    return this.write("POST", "/v1/rental-quotes", { kind: "rent", ...order })
  }

  /** A model's downloaded copies leave a machine, never the Hub. One a run there reads is refused. */
  removeModel(machine: string, model: string): Promise<RemovedModel> {
    return this.write("POST", `/v1/machines/${encodeURIComponent(machine)}/models/remove`, { model })
  }

  rent(order: Rent, agreed: Agreed, key: string): Promise<Rented> {
    return this.write("POST", "/v1/machines", { kind: "rent", ...order, agreed }, key)
  }
}
