import type { Asset } from "../api/calcifer"
import { phaseOf } from "../panels/runs/words"
import { isRenderAsked, type NodeRecord } from "./CanvasStore"

/** What a node is doing, as its dot says it (Paul, 11-12): grey queued or paused, blue running, green made and not looked at, red failed. */
export type NodeState = "queued" | "paused" | "running" | "unseen" | "failed"

/** A node's state: its render waiting its turn (`waiting`: asked and not running yet, by this page or in its project's or machine's line), then
 *  running, then why its last one failed, then a take not looked at; else none. */
export function nodeState(asset: Asset | undefined, { waiting = false }: { waiting?: boolean } = {}): NodeState | null {
  if (waiting) return "queued"
  if (!asset) return null
  if (asset.standing === "making") return "running"
  if (asset.failure) return "failed"
  if (asset.unseen?.length) return "unseen"
  return null
}

/** A box's state on this page: asked and not answered, in its project's line, or on its machine and not started is waiting. */
export function viewState(view: NodeRecord): NodeState | null {
  const asset = view.asset
  const run = view.run
  // One rendered here (an Edit's cut) has no machine to wait for.
  const notStarted = asset?.standing === "making" && asset.rendering == null && (!run?.machine || run.queue_position != null || run.machine_state === "queued")
  const state = nodeState(asset, { waiting: Boolean(view.ui.queued) || isRenderAsked(view) || notStarted })
  return state === "running" && phaseOf(run?.progress?.stage ?? "") === "paused" ? "paused" : state
}

export const SAID: Record<NodeState, string> = { queued: "Queued", paused: "Paused", running: "Rendering", unseen: "New, not looked at", failed: "Failed" }
/** What its green dot says on hover: "2 new versions, not looked at". */
export const unseenSaid = (count: number, noun: string) => `${count} new ${noun}${count === 1 ? "" : "s"}, not looked at`

/** A node's state, left of its name, wherever it's shown: its tile, its Focus header, a list of them. Nothing when there's nothing to say. */
export function StateDot({ state, unseen = 0, noun = "take" }: { state: NodeState | null; unseen?: number; noun?: string }) {
  if (!state) return null
  const said = state === "unseen" ? unseenSaid(unseen, noun) : SAID[state]
  return <span className={`state-dot ${state}`} data-state={state} role="img" aria-label={said} title={said} />
}
