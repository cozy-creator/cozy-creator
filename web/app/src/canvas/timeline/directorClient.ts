// Typed node-scoped Qwen-4 Director API client (`cl-1846` compatible) + graceful fallback
// when director routes are not yet served by the active Calcifer build.
import type { WorkAsks } from "../../api/calcifer"
import { ApiError, type Client } from "../../api/client"
import { framePointToken, type FramePointSelector } from "../ranges"
import { rateOf, shotById, shotDisplayLabel, type VideoPlanV2 } from "./videoPlan"

export type TimelineDiffKind = "added" | "updated" | "split" | "moved" | "removed" | "seam"

export interface TimelineDiffChip {
  readonly id: string
  readonly kind: TimelineDiffKind
  readonly shotId?: string
  readonly label: string
}

export interface DirectorClarifyingChoice {
  readonly label: string
  readonly reply: string
}

export interface DirectorTurnRecord {
  readonly turn_id: string
  readonly ord: number
  readonly asked_text: string
  readonly answer_text?: string
  readonly thinking?: string
  readonly status: "streaming" | "working" | "done" | "failed" | "stopped"
  readonly error?: string
  readonly edit_id?: string
  readonly edit_summary?: string
  readonly diffs?: readonly TimelineDiffChip[]
  readonly choices?: readonly DirectorClarifyingChoice[]
  readonly asks?: WorkAsks | null
}

export interface AutonomousLoopStatus {
  readonly active: boolean
  readonly shot_id?: string
  readonly phase?: "rendering" | "watching" | "revising"
  readonly attempt?: number
  readonly max_attempts?: number
  readonly summary?: string
}

export interface SceneLedgerEntry {
  readonly category: "blocking" | "props" | "wardrobe" | "lighting" | "state"
  readonly note: string
}

export interface DirectorThreadResponse {
  readonly box_id: string
  readonly turns: readonly DirectorTurnRecord[]
  readonly autonomous?: AutonomousLoopStatus | null
  readonly ledger?: string
  readonly ledger_entries?: readonly SceneLedgerEntry[]
}

export interface SendDirectorTurnRequest {
  readonly text: string
  readonly mode?: "plan" | "autonomous"
}

export interface DirectorClient {
  listTurns(projectId: string, assetName: string, signal?: AbortSignal): Promise<DirectorThreadResponse | null>
  sendTurn(
    projectId: string,
    assetName: string,
    body: SendDirectorTurnRequest,
    signal?: AbortSignal,
  ): Promise<DirectorTurnRecord | null>
  stop(projectId: string, assetName: string): Promise<boolean>
  updateLedger(projectId: string, assetName: string, ledger: string): Promise<boolean>
}

const isUnavailableRoute = (status: number) => status === 404 || status === 405 || status === 501

function directorBase(projectId: string, assetName: string): string {
  return `/v1/projects/${encodeURIComponent(projectId)}/assets/${encodeURIComponent(assetName)}/director`
}

/** Frame-ref micro-thumbnail URL served by Calcifer (`cl-1844`/`cl-1845` zero-stray-PNG frame extractor). */
export function frameRefThumbUrl(
  projectId: string | null | undefined,
  assetName: string,
  targetBase: string,
  selector: FramePointSelector,
  width = 160,
): string | null {
  if (!projectId) return null
  const token = `<${framePointToken(targetBase, selector)}>`
  return `/v1/projects/${encodeURIComponent(projectId)}/assets/${encodeURIComponent(assetName)}/frame-ref?ref=${encodeURIComponent(token)}&w=${width}`
}

/** Create a typed Director client backed by `Client.transport.fetch` that degrades gracefully on 404/501. */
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
    async listTurns(projectId, assetName, signal) {
      return requestJson<DirectorThreadResponse>(`${directorBase(projectId, assetName)}/turns`, { signal })
    },
    async sendTurn(projectId, assetName, body, signal) {
      return requestJson<DirectorTurnRecord>(`${directorBase(projectId, assetName)}/turns`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal,
      })
    },
    async stop(projectId, assetName) {
      const res = await client.transport.fetch(`${directorBase(projectId, assetName)}/stop`, { method: "POST" })
      if (isUnavailableRoute(res.status)) return false
      return res.ok
    },
    async updateLedger(projectId, assetName, ledger) {
      const res = await client.transport.fetch(`${directorBase(projectId, assetName)}/ledger`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ledger }),
      })
      if (isUnavailableRoute(res.status)) return false
      return res.ok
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
