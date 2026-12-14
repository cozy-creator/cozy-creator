import type { Asset, MainFile } from "../api/calcifer"

export interface Pin {
  id: string
  sha256: string
}

export interface Candidate extends Pin {
  label: string
  file: MainFile
  approved: boolean
  elapsed?: number | null
}

/** Only project-owned, local, completed files. No live references or remote playback requests. */
export function candidates(assets: Asset[]): Candidate[] {
  return assets.flatMap((asset) => (asset.prefixes ?? []).flatMap((take) => {
    const file = take.main
    if (!take.id || !file?.path || !file.sha256 || file.absent || !["image", "video"].includes(file.field)) return []
    return [{ id: take.id, sha256: file.sha256, label: `${asset.name}.${take.number}`, file,
      approved: asset.approved === take.number, elapsed: take.execution_ms }]
  }))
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
  if (!ids.length || ids.length > 3 || new Set(ids).size !== ids.length || ids.length !== hashes.length || samples.length > 64) return null
  const pins = ids.map((id, i) => ({ id, sha256: hashes[i] }))
  if (pins.some((pin) => !pin.id || !pin.sha256)) return null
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
