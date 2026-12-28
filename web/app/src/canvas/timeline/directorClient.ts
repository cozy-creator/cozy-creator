// Typed node-scoped Qwen-4 Director API client aligned 100% with `cl-1846` (#6406)
// HTTP routes (`GET/POST/DELETE /v1/projects/{id}/assets/{name}/director`) and wire types,
// degrading gracefully on 404/405/501 when `cl-1846` routes are not yet active.
import type { Agreed, Called, JsonValue, On } from "../../api/calcifer"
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
}

/** Exact `cl-1846` wire struct (`DirectorThread` from `GET .../director`). */
export interface DirectorThread {
  readonly box_id: string
  readonly box_name: string
  readonly turns: readonly DirectorTurnView[]
  readonly sync_cursor?: TimelineSyncCursor | null
  readonly running: boolean
  readonly timeline_etag: string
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
}

/** Exact `cl-1846` wire struct (`DirectorCleared` from `DELETE .../director`). */
export interface DirectorCleared {
  readonly box_id: string
  readonly cleared: number
}

export interface DirectorClient {
  readThread(projectId: string, assetName: string, signal?: AbortSignal): Promise<DirectorThread | null>
  sendMessage(
    projectId: string,
    assetName: string,
    body: DirectorSend,
    signal?: AbortSignal,
  ): Promise<DirectorSendReply | null>
  clearThread(projectId: string, assetName: string, signal?: AbortSignal): Promise<DirectorCleared | null>
}

const isUnavailableRoute = (status: number) => status === 404 || status === 405 || status === 501

export function directorEndpoint(projectId: string, assetName: string): string {
  return `/v1/projects/${encodeURIComponent(projectId)}/assets/${encodeURIComponent(assetName)}/director`
}

/** Canonical Calcifer Project History edit key recorded by `cl-1846` `history::as_director`. */
export function directorEditKey(turn: Pick<DirectorTurnView, "turn_id" | "timeline_committed">): string | undefined {
  return turn.timeline_committed ? `director_chat:${turn.turn_id}` : undefined
}

/** Create a typed Director client backed by `Client.transport.fetch` (preserving auth headers) that degrades gracefully on 404/405/501. */
export function createDirectorClient(client: Client): DirectorClient {
  async function requestJson<T>(path: string, init?: RequestInit): Promise<T | null> {
    const res = await client.transport.fetch(path, init)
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
    return (await res.json()) as T
  }

  return {
    async readThread(projectId, assetName, signal) {
      return requestJson<DirectorThread>(directorEndpoint(projectId, assetName), {
        method: "GET",
        signal,
      })
    },
    async sendMessage(projectId, assetName, body, signal) {
      return requestJson<DirectorSendReply>(directorEndpoint(projectId, assetName), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal,
      })
    },
    async clearThread(projectId, assetName, signal) {
      return requestJson<DirectorCleared>(directorEndpoint(projectId, assetName), {
        method: "DELETE",
        signal,
      })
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
