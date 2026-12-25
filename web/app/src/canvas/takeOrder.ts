import type { Asset, ErrorBody, VersionPrefix } from "../api/calcifer"
import { madeHere, takeScope, takingOf, viewedFailedVersion, watched, type Taking } from "./shown"
import { isRenderAsked, type NodeRecord } from "./state"

export function canDraftNewTake(asset: Pick<Asset, "tool" | "timeline"> | undefined): boolean {
  return Boolean(asset && asset.tool && !asset.timeline && !madeHere(asset.tool))
}

/**
 * Whether the Focus `Render` button (and its estimated `RenderTime`) should be shown
 * (Owner decision 2026-12-18):
 * - ONLY visible while actively editing an unrendered draft take slot (`ui.hereWords` with
 *   no watched rendering take and no viewed failed take).
 * - Hidden when viewing an already-rendered take, a currently rendering/queued take, or a
 *   failed take (users click `+ New Take` to open a new draft slot before rendering).
 */
export function shouldShowRenderButton(view: NodeRecord): boolean {
  const asset = view.asset
  if (!asset?.tool || asset.rendering !== undefined) return false
  if (watched(view) || viewedFailedVersion(view)) return false
  if (canDraftNewTake(asset)) return Boolean(view.ui.hereWords)
  return Boolean(view.ui.hereWords) || !(asset.prefixes?.some((version) => !version.failure) || asset.sha256)
}

export interface NodeTakesProjection<D extends TakeDraftLike = TakeDraftLike> {
  readonly pending: Taking[]
  readonly making: number[]
  readonly waiting: boolean
  readonly minNumber: number
  readonly items: OrderedTake<VersionPrefix, D>[]
  readonly highestNumber: number
  readonly hasTakes: boolean
}

/**
 * Single projection of a node's Focus takes rail (`pending`, `making`, `waiting`, `minNumber`,
 * `items`, `highestNumber`, and rail visibility `hasTakes`). Shared by `CanvasStore`, `TakesRail`,
 * and `cardViewModel` so numbering and rail visibility never drift.
 */
export function projectNodeTakes<D extends TakeDraftLike = TakeDraftLike>(
  view: NodeRecord,
  drafts: readonly D[] = [],
  draftCount = drafts.length,
): NodeTakesProjection<D> {
  const asset = view.asset
  if (!asset) {
    return { pending: [], making: [], waiting: false, minNumber: 0, items: [], highestNumber: 0, hasTakes: false }
  }
  const { versions, look } = takeScope(view)
  const allPending = takingOf(view)
  const pending = look ? allPending.filter((take) => (take.characterLook ?? "default") === look.id) : allPending
  const making = (asset.making ?? []).filter((run) => !allPending.some((take) => take.run === run))
  const waiting = !allPending.length && !making.length && Boolean(view.ui.queued || isRenderAsked(view))
  const minNumber = Math.max(
    view.ui.maxVersionSeen ?? 0,
    asset.version ?? 0,
    asset.approved ?? 0,
    ...(asset.prefixes ?? []).map((v) => v.number),
  )
  const items = orderTakes({ waiting, pending, making, versions, minNumber, drafts: look ? [] : drafts })
  let highestNumber = minNumber
  for (const item of items) {
    if (typeof item.number === "number" && item.number > highestNumber) highestNumber = item.number
  }
  const hasTakes = Boolean(
    view.ui.here &&
      !(asset.kind === "text" && !asset.tool) &&
      (look
        ? items.length > 0
        : versions.length ||
          view.ui.joining ||
          pending.length ||
          making.length ||
          waiting ||
          draftCount > 0 ||
          canDraftNewTake(asset)),
  )
  return { pending, making, waiting, minNumber, items, highestNumber, hasTakes }
}

/**
 * Whether Focus renders the right-hand Takes rail for `view`.
 * - Shown for any draft-capable tool node (`canDraftNewTake(asset)`) so users can click
 *   `+ New Take` and manage multiple drafts even before rendering the first take (`cl-1406`).
 * - Also shown whenever takes exist, are in-flight, or open draft slots exist.
 * - Hidden on plain tool-less text notes and tool-less empty media boxes so Focus reclaims
 *   the 280px rail width.
 */
export function shouldShowTakesRail(view: NodeRecord, draftCount = 0): boolean {
  return projectNodeTakes(view, [], draftCount).hasTakes
}

export interface TakeVersionLike {
  number: number
  id?: string
  run?: number | null
  failure?: ErrorBody | null
}

export interface TakeDraftLike {
  id: string
  number: number
  createdAt?: number
}

export type OrderedTake<
  V extends TakeVersionLike = TakeVersionLike,
  D extends TakeDraftLike = TakeDraftLike,
> =
  | { kind: "draft"; draft: D; number: number }
  | { kind: "waiting"; number?: number }
  | { kind: "pending"; take: Taking; number?: number }
  | { kind: "making"; run: number; number?: number }
  | { kind: "version"; version: V; number: number }

export interface OrderTakesInput<
  V extends TakeVersionLike,
  D extends TakeDraftLike = TakeDraftLike,
> {
  waiting?: boolean
  pending?: readonly Taking[]
  making?: readonly number[]
  versions?: readonly V[]
  /** Open unrendered draft takes interleaved in chronological `vN` position (`cl-1407`). */
  drafts?: readonly D[]
  /** Highest version number already allocated for this asset (including discarded takes in this session). */
  minNumber?: number
}

interface SortKey {
  /**
   * 2 = optimistic `waiting` placeholder (before Calcifer lists takes/runs)
   * 1 = unnumbered queued/optimistic `pending` take after all run-assigned takes (LIFO click order)
   * 0 = run-anchored take (`pending` with run, unnumbered `pending` preceding a later run-assigned `pending`,
   *     raw `making` run, `version` with run, or run-less `version` anchored after its preceding run)
   * -1 = run-less `version` before any run-backed version (e.g. initial dropped/imported files)
   */
  tier: number
  run: number
  sub: number
  tie: number
}

const isFiniteNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value)

function compareKeysDesc(a: SortKey, b: SortKey): number {
  return (b.tier - a.tier) || (b.run - a.run) || (b.sub - a.sub) || (b.tie - a.tie)
}

/**
 * Merges `waiting`, `pending`, `making`, and completed `versions` into a single
 * Focus takes strip strictly ordered newest-queued at the top, never re-shuffling
 * entries when their status transitions between queued, running, and completed
 * (including out-of-order completions across multiple GPUs).
 */
export function orderTakes<
  V extends TakeVersionLike,
  D extends TakeDraftLike = TakeDraftLike,
>({
  waiting = false,
  pending = [],
  making = [],
  versions = [],
  drafts = [],
  minNumber = 0,
}: OrderTakesInput<V, D>): OrderedTake<V, D>[] {
  const entries: { item: OrderedTake<V, D>; key: SortKey }[] = []

  if (waiting) {
    entries.push({ item: { kind: "waiting" }, key: { tier: 2, run: 0, sub: 0, tie: 0 } })
  }

  const landedIds = new Set<string>()
  const landedRuns = new Set<number>()
  for (const version of versions) {
    if (version.id) landedIds.add(version.id)
    if (isFiniteNumber(version.run)) landedRuns.add(version.run)
  }

  // Deduplicate `pending` by id and omit takes that already landed in `versions` (by id or run).
  // Separate slot-anchored pending takes (converted from a specific draft slot `vN`) from
  // unanchored takes (e.g. CLI runs) so a rendering take NEVER jumps above higher-numbered takes
  // or drafts (Owner decision 2026-12-18).
  const unanchoredPending: Taking[] = []
  const anchoredPending: Array<Taking & { slotNumber: number }> = []
  const seenPendingIds = new Set<string>()
  const pendingRuns = new Set<number>()
  for (const take of pending) {
    if (landedIds.has(take.id) || (isFiniteNumber(take.run) && landedRuns.has(take.run)) || seenPendingIds.has(take.id)) continue
    seenPendingIds.add(take.id)
    if (isFiniteNumber(take.run)) pendingRuns.add(take.run)
    if (isFiniteNumber(take.slotNumber) && take.slotNumber > 0) {
      anchoredPending.push({ ...take, slotNumber: Math.floor(take.slotNumber) })
    } else {
      unanchoredPending.push(take)
    }
  }

  // `unanchoredPending` arrives oldest-queued first (index 0 = oldest, last = newest click).
  // Scan right-to-left so any unnumbered take queued BEFORE a later run-assigned take
  // stays anchored below that later take, while unnumbered takes at the head of the
  // queue stay at the very top in LIFO click order.
  let nextRun: number | null = null
  let beforeNextRun = 0
  for (let i = unanchoredPending.length - 1; i >= 0; i--) {
    const take = unanchoredPending[i]
    let key: SortKey
    if (isFiniteNumber(take.run)) {
      if (nextRun === null || take.run < nextRun) {
        nextRun = take.run
        beforeNextRun = 0
      }
      key = { tier: 0, run: take.run, sub: 0, tie: i }
    } else if (nextRun !== null) {
      beforeNextRun += 1
      key = { tier: 0, run: nextRun, sub: -beforeNextRun, tie: i }
    } else {
      key = { tier: 1, run: 0, sub: i, tie: 0 }
    }
    entries.push({ item: { kind: "pending", take }, key })
  }

  // Raw `making` runs not already represented by a `pending` take or landed `version`.
  const seenMakingRuns = new Set<number>()
  for (let i = 0; i < making.length; i++) {
    const run = making[i]
    if (!isFiniteNumber(run) || pendingRuns.has(run) || landedRuns.has(run) || seenMakingRuns.has(run)) continue
    seenMakingRuns.add(run)
    entries.push({ item: { kind: "making", run }, key: { tier: 0, run, sub: 0, tie: i } })
  }

  // Walk completed versions oldest-first (`number` ascending) so run-less versions
  // (dropped/imported files, `cozy/cut`, `cozy/frame`) stay anchored in chronological
  // order relative to surrounding run-backed takes.
  const sortedVersions = [...versions].sort((a, b) => a.number - b.number)
  let lastRun: number | null = null
  let afterLastRun = 0
  for (let i = 0; i < sortedVersions.length; i++) {
    const version = sortedVersions[i]
    let key: SortKey
    if (isFiniteNumber(version.run)) {
      if (lastRun === null || version.run > lastRun) {
        lastRun = version.run
        afterLastRun = 0
      }
      key = { tier: 0, run: version.run, sub: 0, tie: version.number }
    } else if (lastRun !== null) {
      afterLastRun += 1
      key = { tier: 0, run: lastRun, sub: afterLastRun, tie: version.number }
    } else {
      key = { tier: -1, run: 0, sub: version.number, tie: i }
    }
    entries.push({ item: { kind: "version", version, number: version.number }, key })
  }

  entries.sort((a, b) => compareKeysDesc(a.key, b.key))
  const ordered = entries.map((entry) => entry.item)

  // Assign each in-progress take its reserved/upcoming vN right away so the Takes rail shows
  // vN on the left immediately rather than waiting for generation to finish.
  const nextHigher: (number | undefined)[] = new Array(ordered.length)
  let upper: number | undefined
  let topVersionIndex = ordered.length
  for (let i = 0; i < ordered.length; i++) {
    const item = ordered[i]
    if (item.kind === "version") {
      upper = item.version.number
      if (topVersionIndex === ordered.length) topVersionIndex = i
    } else {
      nextHigher[i] = upper
    }
  }

  const baseFloor = isFiniteNumber(minNumber) && minNumber > 0 ? Math.floor(minNumber) : 0
  let last = 0
  for (let i = ordered.length - 1; i >= 0; i--) {
    const item = ordered[i]
    if (item.kind === "version") {
      last = Math.max(last, item.version.number)
      item.number = item.version.number
      continue
    }
    if (i < topVersionIndex) {
      last = Math.max(last, baseFloor)
    }
    const candidate = last + 1
    const ceiling = nextHigher[i]
    if (ceiling !== undefined && candidate >= ceiling) {
      item.number = undefined
    } else {
      last = candidate
      item.number = candidate
    }
  }

  if (!drafts.length && !anchoredPending.length) return ordered

  // Interleave both unrendered drafts and slot-anchored rendering takes strictly in logical
  // descending `vN` position alongside rendered/making/queued takes (Owner decision 2026-12-18):
  // neither drafts nor rendering shots float above higher-numbered takes. Non-slot-anchored takes
  // keep their exact relative order; each slot-anchored item sits immediately above the first
  // non-slot-anchored take whose floor number is strictly lower.
  const floorNumbers = new Array<number>(ordered.length)
  let runningMax = 0
  for (let i = ordered.length - 1; i >= 0; i--) {
    const num = ordered[i].number
    if (isFiniteNumber(num) && num > runningMax) runningMax = num
    floorNumbers[i] = runningMax
  }

  type SlottedItem =
    | { item: OrderedTake<V, D>; number: number; kindRank: number; createdAt: number }
  const slotted: SlottedItem[] = [
    ...anchoredPending.map((take, idx) => ({
      item: { kind: "pending" as const, take, number: take.slotNumber },
      number: take.slotNumber,
      kindRank: 1,
      createdAt: idx,
    })),
    ...drafts.map((draft) => ({
      item: { kind: "draft" as const, draft, number: draft.number },
      number: draft.number,
      kindRank: 0,
      createdAt: draft.createdAt ?? 0,
    })),
  ].sort((a, b) => (b.number - a.number) || (b.kindRank - a.kindRank) || (b.createdAt - a.createdAt))

  const merged: OrderedTake<V, D>[] = []
  let slotIdx = 0
  for (let i = 0; i < ordered.length; i++) {
    const floor = floorNumbers[i]
    while (slotIdx < slotted.length && slotted[slotIdx].number > floor) {
      merged.push(slotted[slotIdx++].item)
    }
    merged.push(ordered[i])
  }
  while (slotIdx < slotted.length) {
    merged.push(slotted[slotIdx++].item)
  }

  return merged
}
