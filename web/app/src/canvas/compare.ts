import type { Asset, MainFile } from "../api/calcifer"
import { characterOf } from "./character/model"
import { upscaleName } from "./versions"

export interface Pin {
  id: string
  sha256: string
}

export const candidateKey = (pin: Pick<Pin, "id" | "sha256">): string => `${pin.id}:${pin.sha256}`

export interface Candidate extends Pin {
  label: string
  file: MainFile
  approved: boolean
  elapsed?: number | null
  sheet?: "body" | "face"
  look?: string
}

/** Only project-owned, local, completed files. No live references or remote playback requests. */
export function candidates(assets: Asset[]): Candidate[] {
  return assets.flatMap((asset) => {
    const character = asset.fields?.character ? characterOf(asset.fields.character) : undefined
    return (asset.prefixes ?? []).flatMap((take) => {
      const file = take.main
      if (!take.id || !file?.path || !file.sha256 || file.absent || !["image", "video"].includes(file.field)) return []
      const look = character?.looks.find((l) => l.takes.some((t) => t.id === take.id))
      const approved = character ? Boolean(look && look.approved === take.id) : asset.approved === take.number
      const list: Candidate[] = [{
        id: take.id,
        sha256: file.sha256,
        label: `${asset.name}.${take.number}`,
        file,
        approved,
        elapsed: take.execution_ms,
        ...(character ? { sheet: "body" as const, look: look?.id ?? take.character_look ?? undefined } : {}),
      }]
      // Each upscale beside its take, as they come out a little different.
      for (const upscale of take.upscales ?? []) {
        if (!upscale.main?.path || !upscale.main.sha256 || upscale.main.absent) continue
        list.push({ id: take.id, sha256: upscale.main.sha256, label: `${asset.name}.${take.number} · ${upscaleName(upscale)}`, file: upscale.main, approved, elapsed: upscale.execution_ms })
      }
      if (character && take.face?.path && take.face.sha256 && !take.face.absent && take.face.sha256 !== file.sha256) {
        list.push({
          id: take.id,
          sha256: take.face.sha256,
          label: `${asset.name}.${take.number} · face`,
          file: take.face,
          approved,
          elapsed: take.execution_ms,
          sheet: "face",
          look: look?.id ?? take.character_look ?? undefined,
        })
      }
      return list
    })
  })
}

export interface Comparison {
  pins: Pin[]
  times: number[]
  at: number
}

/** Same wire format as cozy compare. Resolve ids only against the open project. A link
 * cannot supply media URLs, and a discarded take or changed file never silently moves. */
export function readComparison(query: URLSearchParams): Comparison | null {
  const ids = query.getAll("compare")
  const hashes = query.getAll("sha256")
  const samples = query.getAll("at")
  if (!ids.length || ids.length > 3 || ids.length !== hashes.length || samples.length > 64) return null
  const pins = ids.map((id, i) => ({ id, sha256: hashes[i] }))
  if (pins.some((pin) => !pin.id || !pin.sha256)) return null
  if (new Set(pins.map(candidateKey)).size !== pins.length) return null
  const cursor = query.get("cursor") ?? samples[0] ?? "0"
  if ([cursor, ...samples].some((s) => !s.trim() || !Number.isFinite(Number(s)) || Number(s) < 0)) return null
  return { pins, times: samples.map(Number), at: Number(cursor) }
}

export function comparisonQuery({ pins, times, at }: Comparison): URLSearchParams {
  const query = new URLSearchParams()
  for (const pin of pins) {
    query.append("compare", pin.id)
    query.append("sha256", pin.sha256)
  }
  for (const time of times) query.append("at", String(time))
  query.set("cursor", String(at))
  return query
}

export function resolvePins(all: Candidate[], pins: Pin[]): Candidate[] | null {
  const result: Candidate[] = []
  for (const pin of pins) {
    const candidate = all.find((item) => item.id === pin.id && item.sha256 === pin.sha256)
    if (!candidate) return null
    result.push(candidate)
  }
  return result
}

/** Match compare.rs on measured files. A browser can also measure an unprobed import. */
export function endOf(file: MainFile, decoded?: number): number | undefined {
  if (file.field !== "video") return undefined
  if (file.duration_ms) return file.duration_ms / 1000
  if (file.frames && file.fps) return file.frames / file.fps
  return decoded && Number.isFinite(decoded) && decoded > 0 ? decoded : undefined
}

export function nominalFrame(file: MainFile, at: number): number | undefined {
  const end = endOf(file)
  if (!file.fps || !end || at >= end) return undefined
  const frame = Math.floor(at * file.fps + 1e-8)
  return file.frames && frame >= file.frames ? undefined : frame
}

export function stepTime(at: number, fps: number, by: number): number {
  return Math.max(0, Math.floor(at * fps + 1e-8) + by) / fps
}
