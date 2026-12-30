import { playsOf } from "./versions"
import type { Asset, ErrorBody, MainFile, Tool, VersionPrefix, With } from "../api/calcifer"
import { characterOf } from "./character/model"
import { COLLAPSED_BODY_HEIGHT } from "./attach"
import { isAutoTool, namesItsPackage, toolName } from "./autoRoute"
import type { Box } from "./graph"
import {
  draftsOf,
  isRenderAsked,
  optimisticTakesOf,
  sentFieldsOf,
  suppressedTakesOf,
  watchTakeOf,
  type NodeRecord,
} from "./state"

export { namesItsPackage, toolName }

/** What a file's `orbit` metadata says (design/file-metadata.md): how far one pass turns, which way, and whether its last frame meets its first. */
export interface Orbit {
  readonly degrees: number
  readonly direction: "cw" | "ccw"
  readonly loops: boolean
}

const DEFAULT_ORBIT: Orbit = { degrees: 360, direction: "cw", loops: true }

/** A video's `orbit`, read as found: what's missing or malformed takes the whole turn's. None: it plays. */
export function orbitOf(shown: { metadata?: Record<string, unknown> } | null | undefined): Orbit | null {
  const said = shown?.metadata?.orbit
  if (!said || typeof said !== "object") return null
  const held = said as Record<string, unknown>
  const degrees = typeof held.degrees === "number" && held.degrees > 0 ? held.degrees : DEFAULT_ORBIT.degrees
  return { degrees, direction: held.direction === "ccw" ? "ccw" : "cw", loops: held.loops !== false }
}

/** The file a card shows, and where it came from. */
export interface Shown extends MainFile {
  /** The version it is, when it's one. */
  number?: number
  /** The run that made it, for a file only its machine has. */
  run?: number
}

/** Whether a version prefix records a failed run rather than a landed output. */
export const isFailedVersion = (version?: Pick<VersionPrefix, "failure"> | null): boolean => Boolean(version?.failure)

/** Succeeded versions of an asset, in chronological order (skipping failed attempts). */
export const succeededVersionsOf = (asset?: Pick<Asset, "prefixes"> | null): VersionPrefix[] =>
  (asset?.prefixes ?? []).filter((version) => !isFailedVersion(version))

/** The newest succeeded version of an asset, skipping failed attempts. */
export const latestSucceededVersion = (asset?: Pick<Asset, "prefixes"> | null): VersionPrefix | undefined =>
  [...(asset?.prefixes ?? [])].reverse().find((version) => !isFailedVersion(version))

/** Whether a focused node is actively editing a draft (prompt or Character Look draft) rather than inspecting a take. */
export const isDraftMode = (node: NodeRecord | undefined): boolean =>
  Boolean(node?.ui.hereWords || node?.ui.characterDraft)

/** The last failed take of a box that has nothing else to show, nor anything on its way: Focus opens on it, as it says why, with the ways out. None once the
 *  box says a newer reason, such as a retry that no machine took, which is no take. A timeline shows itself. */
export function onlyFailed(node: NodeRecord): (VersionPrefix & { failure: ErrorBody }) | null {
  const { asset } = node
  if (!asset || asset.timeline || asset.fields?.character || valueIn(node, "video_timeline") != null) return null
  if (asset.standing === "making" || node.ui.queued || isRenderAsked(node) || shownOf(node)) return null
  const last = asset.prefixes?.at(-1)
  if (asset.failure && asset.failure.message !== last?.failure?.message) return null
  return last?.failure ? (last as VersionPrefix & { failure: ErrorBody }) : null
}

/** The failed version inspected in Focus: the one chosen in its row, else the last where nothing else is there to show. */
export function viewedFailedVersion(node: NodeRecord): (VersionPrefix & { failure: ErrorBody }) | null {
  if (isDraftMode(node) || watched(node)) return null
  if (node.ui.viewed === undefined) return node.ui.here ? onlyFailed(node) : null
  const found = takeScope(node).versions.find((held) => held.number === node.ui.viewed)
  return found?.failure ? (found as VersionPrefix & { failure: ErrorBody }) : null
}

/** Why `node`'s last render failed, as long as that's so: not once it's asked again, whoever asked. Other words alone change nothing about it. */
export function whyFailed(node: NodeRecord): ErrorBody | null {
  const { asset } = node
  return !asset?.failure || asset.standing === "making" || node.ui.queued || isRenderAsked(node) ? null : asset.failure
}

/** What a Character's view opens on: the failure somebody chose, or with no sheets to show the last one, which says why there are none. */
export function failureInView(node: NodeRecord, sheets: boolean): (VersionPrefix & { failure: ErrorBody }) | null {
  if (sheets || isDraftMode(node) || watched(node)) return viewedFailedVersion(node)
  return viewedFailedVersion(node) ?? (takeScope(node).versions.filter(isFailedVersion).at(-1) as (VersionPrefix & { failure: ErrorBody }) | undefined) ?? null
}

/** Use the same take IDs for the rail, shortcuts and preview. A Look selects a pair
 * of files. Its approved take is independent of any other Look's approval, while failed
 * attempts stay attributed to their originating Look via `character_look`. */
export function takeScope(node: NodeRecord, selectedOnly = false) {
  const versions = node.asset?.prefixes ?? []
  if (!node.asset?.fields?.character) return { versions }
  const character = characterOf(valueIn(node, "character"))
  const focused = !selectedOnly && node.ui.here
  const look = character?.looks.find(l => l.id === (focused ? node.ui.characterLook : "default")) ?? character?.looks[0]
  if (!look) return { versions: [] }
  const matching = versions.filter(v =>
    v.failure
      ? (v.character_look ?? "default") === look.id
      : look.takes.some(t => t.id === v.id),
  )
  const viewedRow = focused && node.ui.viewed !== undefined ? matching.find(v => v.number === node.ui.viewed) : undefined
  const failed = viewedRow?.failure ? (viewedRow as VersionPrefix & { failure: ErrorBody }) : null
  const selected = look.takes.find(t => t.id === look.approved)
  const previewId = focused && !failed && (viewedRow?.id ?? node.ui.characterPreview)
  const take = look.takes.find(t => t.id === previewId) ?? selected ?? look.takes.at(-1)
  return { versions: matching, look, selected, take, failed }
}

/**
 * What a card shows: the version being looked at, else its state (its approved version, else its newest), else its newest.
 * Failed versions are never returned as media output: selecting a failed version yields `null` here so Focus displays
 * the Failed Take Error Panel, while `selectedOnly` (and unselected views) always fall back to the newest succeeded version.
 */
export function shownOf(node: NodeRecord, selectedOnly = false): Shown | null {
  const asset = node.asset
  if (!asset) return null
  const watch = selectedOnly ? undefined : watched(node)
  if (watch && watch.number === undefined) return null
  if (asset.fields?.character) {
    if (!selectedOnly && node.ui.here && node.ui.characterDraft) return null
    const { versions, take, failed } = takeScope(node, selectedOnly)
    if (!selectedOnly && failed) return null
    const row = versions.find(v => take && v.id === take.id)
    if (!row || !take) return null
    const sheet = !selectedOnly && node.ui.here && node.ui.characterSheet === "face" ? "face" : "body"
    if (sheet === "face") {
      const face =
        (row.face && row.face.sha256 === take.face ? row.face : undefined) ??
        (asset.prefixes ?? []).find(v => v.face?.sha256 === take.face)?.face
      return face ? { ...face, number: row.number, run: row.run ?? undefined } : null
    }
    if (!row.main || row.main.sha256 !== take.body) return null
    return { ...row.main, number: row.number, run: row.run ?? undefined }
  }
  const versions = asset.prefixes ?? []
  const version = (number?: number | null) => versions.find((held) => held.number === number)
  if (!selectedOnly) {
    const explicit = version(watch?.number) ?? version(node.ui.viewed)
    if (explicit) {
      if (explicit.failure) return null
      const plays = playsOf(explicit)
      if (plays) return { ...plays, number: explicit.number, run: explicit.run ?? undefined }
    }
  }
  const held = version(asset.version)
  const plays = selectedOnly ? held?.main : playsOf(held)
  if (held && !held.failure && plays) return { ...plays, number: held.number, run: held.run ?? undefined }
  if (asset.sha256 && asset.path != null && asset.field) {
    const { path, sha256, field, width, height, display_aspect, duration_ms, alpha, absent, machine } = asset
    return {
      output: field,
      path,
      sha256,
      field,
      width,
      height,
      display_aspect,
      duration_ms,
      alpha,
      absent,
      machine,
      ...(asset.kind === "image" ? { number: 1 } : {}),
    }
  }
  const newest = [...versions].reverse().find((v) => !v.failure && Boolean(v.main))
  const last = selectedOnly ? newest?.main : playsOf(newest)
  return newest && last ? { ...last, number: newest.number, run: newest.run ?? undefined } : null
}

/** Inputs use the completed selected state, independently of a displayed pending run. */
export const selectedOf = (node: NodeRecord): Shown | null => shownOf(node, true)

export const HEAD = 32
export const BODY = 12.5 * 1.35
export const TITLE = 15.5 * 1.35
export const SMALL = BODY
export const FAR = 0.45
export const bandOf = (zoom: number): 0 | 1 | 2 => (zoom < 0.2 ? 2 : zoom < FAR ? 1 : 0)
export const nameTopOf = (size: number) => HEAD - 10 - size * 1.2
export const TRASH_TOP = HEAD - 38

const NAME_MOST = 36.8
export const nameZoomOf = (zoom: number) =>
  Math.min(2 ** Math.max(0, Math.ceil(-Math.log2(zoom || 1) * 4) / 4), NAME_MOST / BODY)

export const UNDER = { gap: 6, line: SMALL * 1.35 + 2, machine: SMALL * 1.35 + 4, cancel: 28 }

function hangOf(node: NodeRecord): number {
  if (makes(node)) return UNDER.gap + UNDER.line + UNDER.machine + UNDER.cancel
  if (node.asset?.tool) return UNDER.gap + SMALL * 1.35
  const kind = node.asset?.kind
  return kind && kind !== "text" ? UNDER.gap + SMALL * 1.35 : 0
}

export const GAP = 16
const RISE = Math.max(-nameTopOf(NAME_MOST), -TRASH_TOP)
const CLEAR = 8

export function underOf(node: NodeRecord): number {
  return Math.ceil(hangOf(node) + RISE + CLEAR - GAP)
}

const ENTITY_DESC = 60
const ENTITY_SLOTS = 72
export const SUB_ROW = 136

export const makes = (node: NodeRecord | undefined) =>
  Boolean(node?.asset?.tool) && (!madeHere(node?.asset?.tool) || Boolean(node?.asset?.timeline))

export const madeHere = (tool?: string | null) =>
  !isAutoTool(tool) && (tool === "cozy" || Boolean(tool?.startsWith("cozy/")))

export const faceOf = (node: NodeRecord): "edit" | "media" =>
  node.asset?.kind === "image"
    ? node.ui.hereWords
      ? "edit"
      : "media"
    : makes(node) && (node.ui.hereWords || !node.asset?.pinned)
      ? "edit"
      : "media"

export const NARROWEST = 160
export const WIDEST = 1600
export const LOWEST = 90

export function sentPictures(input: unknown): string[] | undefined {
  const found = new Set<string>()
  let said = false
  const walk = (value: unknown) => {
    if (Array.isArray(value)) return value.forEach(walk)
    if (!value || typeof value !== "object") return
    const references = (value as { references?: unknown }).references
    if (Array.isArray(references)) {
      said = true
      for (const reference of references as ({ type?: unknown; file?: unknown } | null)[]) {
        if (
          (reference?.type === "image" || reference?.type === "video") &&
          typeof reference.file === "string" &&
          /^(sha256:)?[0-9a-f]{64}$/i.test(reference.file)
        ) {
          found.add(reference.file)
        }
      }
    }
    Object.values(value).forEach(walk)
  }
  walk(input)
  return said ? [...found] : undefined
}

export const widthFor = (node: NodeRecord | undefined): number =>
  node?.entity ? 240 : node?.asset?.kind === "video" ? 360 : makes(node) ? 300 : 240

export function ratioOf(value: unknown): number | undefined {
  const parts = typeof value === "string" ? value.split(":").map(Number) : []
  return parts.length === 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1]) && parts[0] > 0 && parts[1] > 0
    ? parts[0] / parts[1]
    : undefined
}

export const isRatio = (value: unknown): value is string => typeof value === "string" && ratioOf(value) !== undefined

export const valuesOf = (node: NodeRecord | undefined): Record<string, unknown> => ({
  ...node?.asset?.fields,
  ...sentFieldsOf(node),
  ...draftsOf(node),
})

export function valueIn(node: NodeRecord | undefined, field: string): unknown {
  const drafts = draftsOf(node)
  if (drafts && field in drafts) return drafts[field]
  const sent = sentFieldsOf(node)
  if (sent && field in sent) return sent[field]
  return node?.asset?.fields?.[field]
}

/** The take a card shows because a person looked at it, not because it stands. A Character's card shows its Look's own, and an Edit at an
 *  earlier version is one to go back to: the next change would go onto that one. */
export function viewedTake(node: NodeRecord): string | undefined {
  if (node.ui.viewed === undefined || node.asset?.timeline || node.asset?.fields?.character) return undefined
  const take = node.asset?.prefixes?.find((held) => held.number === node.ui.viewed)
  return take?.failure ? undefined : (take?.id ?? undefined)
}

export function watched(node: NodeRecord): { id: string; run?: number; number?: number } | undefined {
  const id = watchTakeOf(node)
  if (id === undefined || !node.ui.here) return undefined
  const version = node.asset?.prefixes?.find((held) => held.id === id)
  const take = node.asset?.takes?.find((held) => held.id === id)
  return { id, run: take?.run ?? version?.run ?? undefined, number: version?.number }
}

export interface Taking {
  id: string
  run?: number
  queued?: boolean
  /** The number it lands with, assigned by Calcifer when asked. */
  number?: number
  /** Creation timestamp in epoch milliseconds (`TakeNow.created_at_ms` or optimistic click time). */
  createdAt?: number
  /** Destination Character Look id, when rendering a Character take. */
  characterLook?: string
  /** What makes it in place of its box's own tool and fields. */
  with?: With
}

export function takingOf(node: NodeRecord): Taking[] {
  const landed = new Set([
    ...(node.asset?.prefixes ?? []).map((held) => held.id).filter(Boolean),
    ...suppressedTakesOf(node),
  ])
  const optimisticById = new Map(optimisticTakesOf(node).map((take) => [take.id, take]))
  const listed = (node.asset?.takes ?? [])
    .filter((take) => !landed.has(take.id))
    .map((take) => {
      const createdAt = take.created_at_ms ?? optimisticById.get(take.id)?.createdAt
      return {
        id: take.id,
        run: take.run ?? undefined,
        queued: take.queued,
        number: take.number ?? undefined,
        ...(createdAt != null ? { createdAt } : {}),
        ...(take.character_look ? { characterLook: take.character_look } : {}),
        ...(take.with ? { with: take.with } : {}),
      }
    })
  const known = new Set(listed.map((take) => take.id))
  return [
    ...listed,
    ...optimisticTakesOf(node)
      .filter((take) => !known.has(take.id) && !landed.has(take.id))
      .map((take) => ({
        id: take.id,
        queued: true,
        ...(take.createdAt != null ? { createdAt: take.createdAt } : {}),
        ...(take.characterLook ? { characterLook: take.characterLook } : {}),
        ...(take.with ? { with: take.with } : {}),
      })),
  ]
}

/** Single-authority cancellation target for an active run/header: watched in-flight take first,
 *  else the take backing `runNumber`, else the sole pending take. */
export function activeTakeOf(node: NodeRecord, runNumber?: number): Taking | undefined {
  const pending = takingOf(node)
  const watch = watched(node)
  if (watch && watch.number === undefined) {
    return pending.find((take) => take.id === watch.id) ?? { id: watch.id, run: watch.run }
  }
  if (runNumber !== undefined) {
    return pending.find((take) => take.run === runNumber) ?? { id: "", run: runNumber }
  }
  return pending.length === 1 ? pending[0] : undefined
}

export const isTakeId = (id: string): boolean => /^project-[0-9a-f]{32}$/.test(id)

export function newTakeId(): string {
  return `project-${Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("")}`
}

export function makingRun(node: NodeRecord): number | undefined {
  const watch = watched(node)
  const making = node.asset?.making ?? []
  return watch && watch.number === undefined ? watch.run : making.length ? Math.min(...making) : undefined
}

export const paints = (node: NodeRecord, tools: Map<string, Tool>) => {
  if (!makes(node) || node.asset?.timeline) return false
  if (isAutoTool(node.asset?.tool)) return node.asset?.kind === "image"
  return tools.get(node.asset?.tool ?? "")?.makes === "image"
}

export const reshapes = (node: NodeRecord) => makes(node) && (Boolean(node.ui.hereWords) || (!shownOf(node) && !viewedFailedVersion(node)))

const madeShape = (node: NodeRecord) => ratioOf(valueIn(node, "aspect_ratio")) ?? node.ui.auto

export const makingShape = (node: NodeRecord) => ratioOf(node.ui.shape) ?? madeShape(node)

export function sentShape(node: NodeRecord, number?: number): number | undefined {
  const asset = node.asset
  const main = asset?.prefixes?.find((held) => held.number === (number ?? asset.version))?.main
  if (main?.width && main.height) return main.width / main.height
  if (number !== undefined) return undefined
  if (asset?.width && asset.height) return asset.width / asset.height
  return makes(node) ? madeShape(node) : node.ui.aspect
}

export function displayAspect(file?: Pick<MainFile, "width" | "height" | "display_aspect"> | null): number | undefined {
  return file?.display_aspect ?? (file?.width && file?.height ? file.width / file.height : undefined)
}

export function aspectOf(node: NodeRecord): number {
  const made = reshapes(node) ? makingShape(node) : undefined
  if (made) return made
  const shown = shownOf(node, Boolean(node.asset?.fields?.character))
  const before = [...(node.asset?.prefixes ?? [])].reverse().find((held) => displayAspect(held.main))?.main
  return (
    displayAspect(shown) ??
    node.ui.aspect ??
    displayAspect(before) ??
    ((shown?.field ?? node.asset?.kind) === "audio" ? 3 : 16 / 9)
  )
}

/** The least of its width that a box of pictures is drawn with. */
const NARROW = 2 / 3

function imageViewHeight(node: NodeRecord, canonicalWidth: number): number | undefined {
  if (node.asset?.kind !== "image" || node.ui.hereWords || !shownOf(node, Boolean(node.asset?.fields?.character))) return undefined
  const versions = succeededVersionsOf(node.asset)
  const original = versions.find((version) => version.number === 1)?.main ?? versions[0]?.main
  const first = original?.width && original.height ? original.width / original.height : undefined
  const lone = !versions.length && node.asset.width && node.asset.height ? node.asset.width / node.asset.height : undefined
  // As tall as its first, so that its takes change in place; but one far narrower keeps room for the box's name.
  return Math.max(canonicalWidth / (first ?? lone ?? node.ui.aspect ?? 16 / 9), (canonicalWidth * NARROW) / aspectOf(node))
}

export function bodyWidth(node: NodeRecord, canonicalWidth: number): number {
  const height = imageViewHeight(node, canonicalWidth)
  return height === undefined ? canonicalWidth : height * aspectOf(node)
}

export function bodyBox(node: NodeRecord, canonical: Box): Box {
  const width = bodyWidth(node, canonical.w)
  if (imageViewHeight(node, canonical.w) === undefined) return canonical
  return { ...canonical, x: canonical.x + (canonical.w - width) / 2, w: width, h: heightFor(node, canonical.w) }
}

export function canvasBox(node: NodeRecord, displayed: Box): Box {
  const width = displayed.w / bodyWidth(node, 1)
  if (imageViewHeight(node, 1) === undefined) return displayed
  return { ...displayed, x: displayed.x + (displayed.w - width) / 2, w: width, h: heightFor(node, width) }
}

const hasSlots = (links?: Record<string, string>) => Object.keys(links ?? {}).length > 0

export function heightFor(node: NodeRecord, width: number): number {
  if (node.entity) {
    const subs = node.entity.subs ?? []
    return HEAD + ENTITY_DESC + (hasSlots(node.entity.links) ? ENTITY_SLOTS : 0) + subs.length * SUB_ROW
  }
  if (node.ui.collapsed && node.asset?.kind === "text") {
    return HEAD + COLLAPSED_BODY_HEIGHT
  }
  return HEAD + Math.round(imageViewHeight(node, width) ?? width / aspectOf(node))
}

export const hexOf = (sha256: string) => sha256.replace(/^sha256:/, "").toLowerCase()
