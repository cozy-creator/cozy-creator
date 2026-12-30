// Typed node-scoped Qwen-4 Director API client aligned with `cl-1846` (#6406)
// HTTP routes (`GET/POST/DELETE /v1/projects/{id}/assets/{name}/director` and `POST .../director/stop`),
// degrading gracefully on 404/405/501 when `cl-1846` routes are not yet active.
import type { Agreed, Asks, Called, DirectorLoopView, JsonValue, On } from "../../api/calcifer"
import { ApiError, type Client } from "../../api/client"
import { rateOf, shotById, shotDisplayLabel, type VideoPlanV2 } from "./videoPlan"

export type TimelineDiffKind = "added" | "updated" | "split" | "moved" | "removed" | "seam"

export interface TimelineDiffChip {
  readonly id: string
  readonly kind: TimelineDiffKind
  readonly shotId?: string
  readonly label: string
}

/** Exact `cl-1846` wire struct (`crates/api/src/calcifer/project.rs`). */
export interface TimelineSyncCursor {
  readonly last_seen_op_id: number
  readonly last_seen_undone_uids?: Record<string, number>
  readonly last_seen_timeline?: JsonValue | null
  readonly last_seen_etag: string
}

/** Exact `cl-1846` wire struct (`DirectorTurnView`). */
export interface DirectorTurnView {
  readonly turn_id: string
  readonly ord: number
  readonly after_id?: string | null
  readonly at_ms: number
  readonly user_text: string
  readonly answer_text: string
  readonly calls?: readonly Called[]
  readonly ended?: string
  readonly timeline_committed: boolean
  /** Shared Project History edit key for all timeline edits in this user message exchange. */
  readonly undo_tag?: string | null
}

/** Exact `cl-1846` wire struct (`DirectorThread` from `GET .../director`). */
export interface DirectorThread {
  readonly box_id: string
  readonly box_name: string
  readonly turns: readonly DirectorTurnView[]
  readonly sync_cursor?: TimelineSyncCursor | null
  readonly running: boolean
  readonly active_turn_id?: string | null
  /** What the message under way waits for the person's word on; it goes on by itself once they agree. */
  readonly asks?: Asks | null
  readonly timeline_etag: string
  readonly loop_enabled?: boolean
  readonly loop_state?: DirectorLoopView | null
}

/** Exact `cl-1846` wire struct (`DirectorSend` for `POST .../director`). */
export interface DirectorSend {
  readonly message: string
  readonly pasted?: Array<[number, number]>
  readonly on: On[]
  readonly hub: string
  readonly agreed?: Agreed | null
}

/** Exact `cl-1846` wire struct (`DirectorSendReply` from `POST .../director`). */
export interface DirectorSendReply {
  readonly box_id: string
  readonly box_name: string
  readonly turn: DirectorTurnView
  readonly turns_added: readonly DirectorTurnView[]
  readonly timeline_committed: boolean
  readonly retry_exhausted: boolean
  readonly timeline_etag: string
  readonly sync_cursor: TimelineSyncCursor
  readonly loop_enabled?: boolean
  readonly loop_state?: DirectorLoopView | null
}

/** Response from `POST .../director/stop`. */
export interface DirectorStopped {
  readonly box_id?: string
  readonly stopped?: boolean
  readonly active_turn_id?: string | null
}

/** Exact `cl-1846` wire struct (`DirectorCleared` from `DELETE .../director`). */
export interface DirectorCleared {
  readonly box_id: string
  readonly cleared: number
}

export interface DirectorMessageGroup<T extends DirectorTurnView = DirectorTurnView> {
  readonly id: string
  readonly userText: string
  readonly steps: readonly T[]
  readonly timelineCommitted: boolean
  /** Single Project History undo key for the whole user message reply (never duplicated on intermediate steps). */
  readonly undoKey?: string
}

export interface DirectorClient {
  readThread(projectId: string, assetName: string, signal?: AbortSignal): Promise<DirectorThread | null>
  sendMessage(
    projectId: string,
    assetName: string,
    body: DirectorSend,
    idempotencyKey?: string,
  ): Promise<DirectorSendReply | null>
  stopRun(
    projectId: string,
    assetName: string,
    idempotencyKey?: string,
  ): Promise<DirectorStopped | null>
  clearThread(
    projectId: string,
    assetName: string,
    idempotencyKey?: string,
  ): Promise<DirectorCleared | null>
}

const isUnavailableRoute = (status: number) => status === 404 || status === 405 || status === 501

export function directorEndpoint(projectId: string, assetName: string): string {
  return `/v1/projects/${encodeURIComponent(projectId)}/assets/${encodeURIComponent(assetName)}/director`
}

export function directorStopEndpoint(projectId: string, assetName: string): string {
  return `${directorEndpoint(projectId, assetName)}/stop`
}

/** Canonical Calcifer Project History edit key recorded by `cl-1846` `history::as_director`. */
export function directorEditKey(
  turn: Pick<DirectorTurnView, "turn_id" | "timeline_committed" | "undo_tag">,
): string | undefined {
  if (!turn.timeline_committed) return undefined
  const explicit = turn.undo_tag?.trim()
  if (explicit) return explicit
  return `director_chat:${turn.turn_id}`
}

/**
 * Group consecutive multi-step tool turns belonging to a single user message into one exchange
 * so UI renders ONE single Undo button at the end of the assistant's reply (using the shared `undo_tag`).
 */
export function groupDirectorMessages<T extends DirectorTurnView>(
  turns: readonly T[],
): DirectorMessageGroup<T>[] {
  const buckets: T[][] = []
  for (const turn of turns) {
    const startsNewMessage = buckets.length === 0 || turn.user_text.trim().length > 0
    if (startsNewMessage) {
      buckets.push([turn])
    } else {
      buckets[buckets.length - 1]!.push(turn)
    }
  }
  return buckets.map((steps) => {
    const first = steps[0]!
    const timelineCommitted = steps.some((s) => s.timeline_committed)
    const explicitTag =
      steps.find((s) => s.timeline_committed && s.undo_tag?.trim())?.undo_tag?.trim() ??
      steps.find((s) => s.undo_tag?.trim())?.undo_tag?.trim()
    const lastCommitted = [...steps].reverse().find((s) => s.timeline_committed)
    const undoKey = timelineCommitted
      ? (explicitTag ?? (lastCommitted ? directorEditKey(lastCommitted) : undefined))
      : undefined
    return {
      id: first.turn_id,
      userText: first.user_text,
      steps,
      timelineCommitted,
      ...(undoKey ? { undoKey } : {}),
    }
  })
}

/** Create a typed Director client backed by `Client.write` (with `Idempotency-Key`) that degrades gracefully on 404/405/501. */
export function createDirectorClient(client: Client): DirectorClient {
  async function writeOrUnavailable<T>(
    method: string,
    path: string,
    body: unknown,
    key: string,
  ): Promise<T | null> {
    try {
      const res = await client.write<T>(method, path, body, key)
      return res === undefined ? ({} as T) : res
    } catch (error) {
      if (error instanceof ApiError && isUnavailableRoute(error.status)) return null
      throw error
    }
  }

  return {
    async readThread(projectId, assetName, signal) {
      const res = await client.transport.fetch(directorEndpoint(projectId, assetName), {
        method: "GET",
        cache: "no-store",
        signal,
      })
      if (isUnavailableRoute(res.status)) return null
      if (!res.ok) {
        const body = await res.json().catch(() => null)
        const err = body?.error
        throw new ApiError(
          res.status,
          typeof err?.message === "string"
            ? err
            : { kind: "internal", code: `http_${res.status}`, message: `Director request failed (HTTP ${res.status})` },
        )
      }
      if (res.status === 204) return null
      return (await res.json()) as DirectorThread
    },
    async sendMessage(projectId, assetName, body, idempotencyKey) {
      const key = idempotencyKey ?? `director-send-${crypto.randomUUID()}`
      return writeOrUnavailable<DirectorSendReply>(
        "POST",
        directorEndpoint(projectId, assetName),
        body,
        key,
      )
    },
    async stopRun(projectId, assetName, idempotencyKey) {
      const key = idempotencyKey ?? `director-stop-${crypto.randomUUID()}`
      return writeOrUnavailable<DirectorStopped>(
        "POST",
        directorStopEndpoint(projectId, assetName),
        {},
        key,
      )
    },
    async clearThread(projectId, assetName, idempotencyKey) {
      const key = idempotencyKey ?? `director-clear-${crypto.randomUUID()}`
      return writeOrUnavailable<DirectorCleared>(
        "DELETE",
        directorEndpoint(projectId, assetName),
        {},
        key,
      )
    },
  }
}

/** Compute compact clickable diff chips comparing two `VideoPlanV2` snapshots (`cl-1847` §5.1). */
export function computeTimelineDiffChips(
  before: VideoPlanV2 | null | undefined,
  after: VideoPlanV2,
): TimelineDiffChip[] {
  const chips: TimelineDiffChip[] = []
  const fps = rateOf(after)
  const prevShots = new Map((before?.shots ?? []).map((s) => [s.id, s]))
  const nextShots = new Map(after.shots.map((s) => [s.id, s]))

  for (const shot of after.shots) {
    const prev = prevShots.get(shot.id)
    const label = shotDisplayLabel(shot)
    const secs = (shot.frames / fps).toFixed(1)
    if (!prev) {
      const cont = shot.continue_from ? ", Continue →" : ""
      chips.push({
        id: `add:${shot.id}`,
        kind: "added",
        shotId: shot.id,
        label: `+ Added ${label} (${secs}s${cont})`,
      })
      continue
    }
    const changed: string[] = []
    if (prev.prompt !== shot.prompt) changed.push("script")
    if (prev.frames !== shot.frames) changed.push(`${secs}s`)
    if (JSON.stringify(prev.keyframes ?? []) !== JSON.stringify(shot.keyframes ?? [])) changed.push("keyframes")
    if (JSON.stringify(prev.refs ?? []) !== JSON.stringify(shot.refs ?? [])) changed.push("refs")
    if (JSON.stringify(prev.continue_from ?? null) !== JSON.stringify(shot.continue_from ?? null)) {
      changed.push(shot.continue_from ? "Continue →" : "Hard Cut")
    }
    if (changed.length > 0) {
      chips.push({
        id: `upd:${shot.id}`,
        kind: "updated",
        shotId: shot.id,
        label: `✎ Updated ${label} (${changed.join(", ")})`,
      })
    }
  }

  for (const prev of before?.shots ?? []) {
    if (!nextShots.has(prev.id)) {
      chips.push({
        id: `rem:${prev.id}`,
        kind: "removed",
        label: `− Removed ${shotDisplayLabel(prev)}`,
      })
    }
  }

  // Detect splits and V2 moves on clips
  const prevClipsByShot = new Map<string, number>()
  for (const c of before?.clips ?? []) {
    prevClipsByShot.set(c.shot_id, (prevClipsByShot.get(c.shot_id) ?? 0) + 1)
  }
  const nextClipsByShot = new Map<string, number>()
  for (const c of after.clips) {
    nextClipsByShot.set(c.shot_id, (nextClipsByShot.get(c.shot_id) ?? 0) + 1)
  }
  for (const [shotId, count] of nextClipsByShot) {
    const prevCount = prevClipsByShot.get(shotId) ?? 0
    if (prevCount > 0 && count > prevCount) {
      const shot = shotById(after, shotId)
      chips.push({
        id: `split:${shotId}`,
        kind: "split",
        shotId,
        label: `✂ Split ${shot ? shotDisplayLabel(shot) : shotId} (${count} slices)`,
      })
    }
  }
  for (const c of after.clips) {
    const prev = (before?.clips ?? []).find((pc) => pc.id === c.id)
    if (prev && (prev.track ?? "V1") !== (c.track ?? "V1")) {
      const shot = shotById(after, c.shot_id)
      chips.push({
        id: `move:${c.id}`,
        kind: "moved",
        shotId: c.shot_id,
        label: `⇅ Moved ${shot ? shotDisplayLabel(shot) : c.shot_id} to ${c.track ?? "V1"}`,
      })
    }
  }

  return chips
}

/** True when `error` is a pre-acceptance HTTP 4xx refusal before Calcifer stored the user turn. */
export function isPreAcceptanceRefusal(error: unknown): boolean {
  return error instanceof ApiError && error.status >= 400 && error.status < 500
}

/**
 * True when `thread` read back from `GET .../director` shows Calcifer already accepted the sent message
 * (either the director is currently running or a new turn matching `sentText` was persisted).
 */
export function threadAcceptedMessage(
  thread: Pick<DirectorThread, "running" | "turns">,
  beforeTurnIds: ReadonlySet<string>,
  sentText: string,
): boolean {
  if (thread.running) return true
  const trimmed = sentText.trim()
  return thread.turns.some(
    (t) => !beforeTurnIds.has(t.turn_id) && t.user_text.trim() === trimmed,
  )
}

/** Plain-language label for a Director tool step (prefers Calcifer's `call.did` over raw function names). */
export function humanizeDirectorCall(call: { readonly name: string; readonly did?: string }): string {
  const did = call.did?.trim()
  if (did) return did
  switch (call.name) {
    case "edit_video_timeline":
      return "Updated timeline"
    case "read_video_timeline":
      return "Read timeline"
    case "list_boxes":
      return "Checked project boxes"
    case "read_box":
      return "Checked box details"
    case "propose_director_loop":
      return "Proposed director loop"
    case "render_shot":
      return "Rendered shot"
    case "watch_shot":
      return "Watched rendered shot"
    case "accept_shot":
      return "Accepted shot take"
    case "extract_subject_anchor":
      return "Extracted subject reference"
    default:
      return call.name
        .replace(/[_-]+/g, " ")
        .trim()
        .replace(/^\w/, (c) => c.toUpperCase())
  }
}
