import type { ClipNow } from "../../api/calcifer"
import { endOf, type Candidate } from "../compare"
import { FPS } from "../ranges"
import { valueIn } from "../shown"
import type { NodeRecord } from "../state"
import { lay } from "../timeline/model"

// A placement belongs to a shot. A project take may appear any number of times, even in one shot.
// Persist neither a path nor a thumbnail URL. Both must resolve from this project's exact take.
export interface Panel {
  id: string
  takeId: string
  sha256: string
}

export interface Shot {
  id: string
  scene: string
  notes: string
  frames: number
  panels: Panel[]
}

export interface Story {
  shots: Shot[]
}

const record = (value: unknown): value is Record<string, unknown> => !!value && typeof value === "object" && !Array.isArray(value)

function valid(story: unknown): story is Story {
  if (!record(story) || !Array.isArray(story.shots)) return false
  const ids = new Set<string>()
  function fresh(id: unknown) {
    if (!id || typeof id !== "string" || ids.has(id)) return false
    ids.add(id)
    return true
  }
  let total = 0
  for (const shot of story.shots) {
    if (!record(shot) || !fresh(shot.id) || typeof shot.scene !== "string" || typeof shot.notes !== "string") return false
    if (!Array.isArray(shot.panels) || typeof shot.frames !== "number" || !Number.isSafeInteger(shot.frames)
      || shot.frames < Math.max(1, shot.panels.length)) return false
    total += shot.frames
    for (const panel of shot.panels) {
      if (!record(panel) || !fresh(panel.id) || typeof panel.takeId !== "string" || !panel.takeId
        || typeof panel.sha256 !== "string" || !/^sha256:[a-f0-9]{64}$/.test(panel.sha256)) return false
    }
  }
  return Number.isSafeInteger(total)
}

export function readBoard(view: NodeRecord): Story | null {
  const value = valueIn(view, "storyboard")
  return valid(value) ? value : null
}

export function storyboardCover(view: NodeRecord): string | undefined {
  return readBoard(view)?.shots.find(shot => shot.panels.length)?.panels[0].sha256
}

export function resolvePanel(panel: Panel, sources: ReadonlyMap<string, Candidate>) {
  const source = sources.get(panel.takeId)
  return source?.sha256 === panel.sha256 ? source : undefined
}

/** Partition a shot across its panels. Each boundary rounds once, so uneven holds always add
 * up to the shot's original duration. The Edit player skips missing clips, so give every gap
 * an explicit timed slate. A new take of the same asset never fills a gap automatically. */
export function animatic(shots: Shot[], sources: ReadonlyMap<string, Candidate>) {
  const captions: { shot: Shot; number: number; gap?: string }[] = []
  const clips: ClipNow[] = []
  shots.forEach((shot, index) => {
    const add = (clip: Partial<ClipNow>, gap?: string) => {
      clips.push({ name: shot.scene, clip: shot.id, ...clip })
      captions.push({ shot, number: index + 1, gap })
    }
    const slate = (frames: number, gap?: string) => add({ field: "image", frames }, gap)
    const count = shot.panels.length
    if (!count) return slate(shot.frames)
    const boundary = (i: number) => Math.round(i * shot.frames / count)
    shot.panels.forEach((panel, i) => {
      const frames = boundary(i + 1) - boundary(i)
      const source = resolvePanel(panel, sources)
      if (!source) return slate(frames, "Missing take")
      const { field, path, sha256 } = source.file
      if (field === "image") return add({ field, path, sha256, frames })
      const seconds = endOf(source.file)
      if (!seconds) return slate(frames, "Unknown video duration")
      const out = Math.min(frames, Math.round(seconds * FPS))
      if (out > 0) add({ field, path, sha256, out })
      if (out < frames) slate(frames - out, "Video ended")
    })
  })
  return { layout: lay(clips, FPS, 1), captions }
}
