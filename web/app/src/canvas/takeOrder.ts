import type { ErrorBody } from "../api/calcifer"
import type { Taking } from "./shown"

export interface TakeVersionLike {
  number: number
  id?: string
  run?: number | null
  failure?: ErrorBody | null
}

export type OrderedTake<V extends TakeVersionLike = TakeVersionLike> =
  | { kind: "waiting" }
  | { kind: "pending"; take: Taking }
  | { kind: "making"; run: number }
  | { kind: "version"; version: V }

export interface OrderTakesInput<V extends TakeVersionLike> {
  waiting?: boolean
  pending?: readonly Taking[]
  making?: readonly number[]
  versions?: readonly V[]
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
export function orderTakes<V extends TakeVersionLike>({
  waiting = false,
  pending = [],
  making = [],
  versions = [],
}: OrderTakesInput<V>): OrderedTake<V>[] {
  const entries: { item: OrderedTake<V>; key: SortKey }[] = []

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
  const activePending: Taking[] = []
  const seenPendingIds = new Set<string>()
  const pendingRuns = new Set<number>()
  for (const take of pending) {
    if (landedIds.has(take.id) || (isFiniteNumber(take.run) && landedRuns.has(take.run)) || seenPendingIds.has(take.id)) continue
    seenPendingIds.add(take.id)
    activePending.push(take)
    if (isFiniteNumber(take.run)) pendingRuns.add(take.run)
  }

  // `pending` arrives oldest-queued first (index 0 = oldest, last = newest click).
  // Scan right-to-left so any unnumbered take queued BEFORE a later run-assigned take
  // stays anchored below that later take, while unnumbered takes at the head of the
  // queue stay at the very top in LIFO click order.
  let nextRun: number | null = null
  let beforeNextRun = 0
  for (let i = activePending.length - 1; i >= 0; i--) {
    const take = activePending[i]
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
    entries.push({ item: { kind: "version", version }, key })
  }

  entries.sort((a, b) => compareKeysDesc(a.key, b.key))
  return entries.map((entry) => entry.item)
}
