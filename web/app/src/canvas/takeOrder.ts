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
  readonly items: OrderedTake<VersionPrefix, D>[]
  readonly highestNumber: number
  readonly hasTakes: boolean
}

/**
 * Single projection of a node's Focus takes rail (`pending`, `making`, `waiting`,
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
    return { pending: [], making: [], waiting: false, items: [], highestNumber: 0, hasTakes: false }
  }
  const { versions, look } = takeScope(view)
  const allPending = takingOf(view)
  const pending = look ? allPending.filter((take) => (take.characterLook ?? "default") === look.id) : allPending
  const making = (asset.making ?? []).filter((run) => !allPending.some((take) => take.run === run))
  const waiting = !allPending.length && !making.length && Boolean(view.ui.queued || isRenderAsked(view))
  const items = orderTakes({ waiting, pending, making, versions, lastNumber: asset.last_number, drafts: look ? [] : drafts })
  const highestNumber = Math.max(asset.last_number, ...items.map((item) => item.number))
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
  return { pending, making, waiting, items, highestNumber, hasTakes }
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
> = { number: number } & (
  | { kind: "draft"; draft: D }
  | { kind: "waiting" }
  | { kind: "pending"; take: Taking }
  | { kind: "making"; run: number }
  | { kind: "version"; version: V }
)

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
  /** The highest number the asset gave (`Asset.last_number`). */
  lastNumber?: number
}

/**
 * The Focus takes strip, the highest number on top: takes made, on their way and drafted (Owner decision 2026-12-18). Calcifer numbers a take
 * as it's asked (cl-1573), so none moves when it's sent or lands, whichever does first. One with no number yet takes the next here.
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
  lastNumber = 0,
}: OrderTakesInput<V, D>): OrderedTake<V, D>[] {
  const landed = new Set<string | number>(versions.flatMap((version) => [version.id, version.run]).filter((held) => held != null))
  const coming = pending.filter((take) => !landed.has(take.id) && !(take.run !== undefined && landed.has(take.run)))
  const runs = new Set(coming.map((take) => take.run))
  let last = Math.max(lastNumber, ...versions.map((version) => version.number), ...coming.map((take) => take.number ?? 0))

  const takes: OrderedTake<V, D>[] = versions.map((version) => ({ kind: "version", version, number: version.number }))
  for (const run of [...new Set(making)].sort((a, b) => a - b)) {
    if (!runs.has(run) && !landed.has(run)) takes.push({ kind: "making", run, number: ++last })
  }
  for (const take of coming) takes.push({ kind: "pending", take, number: take.number ?? ++last })
  if (waiting) takes.push({ kind: "waiting", number: ++last })
  // A draft is under the take that has its number.
  const drafted = [...drafts].sort((a, b) => (b.createdAt ?? 0) - (a.createdAt ?? 0))
  takes.push(...drafted.map((draft) => ({ kind: "draft" as const, draft, number: draft.number })))
  return takes.sort((a, b) => b.number - a.number)
}
