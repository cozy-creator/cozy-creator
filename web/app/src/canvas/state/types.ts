import type { ChatUi } from "../chat"
import type { Agreed, Asset, Card, JsonValue, NoMachine, NoRoom, Pickup, Returned, Run, Standing } from "../../api/calcifer"
import type { Entity } from "../../types"

/** Stable per-store canonical node identity, invariant across renames and name reuse. */
export type NodeId = string & { readonly __brand: "NodeId" }

export const asNodeId = (raw: string): NodeId => raw as NodeId

/** Monotonic project order counter (`nextProjectOrder()`), never wall-clock `performance.now()`. */
export type MutationSeq = number

export const NOT_YET: MutationSeq = Number.POSITIVE_INFINITY

export type MediaKind = "image" | "video" | "audio" | "file"
export type PlacingStage = "waiting" | "reading" | "sending" | "adding"

/** An import under way: from the drop until the project holds it. */
export interface Placing {
  readonly media: MediaKind
  readonly stage: PlacingStage
  /** The name with nothing typed. */
  readonly stem: string
  readonly abort: AbortController
}

/** Latest streaming preview revision landed for a run. */
export interface GlimpseFrame {
  readonly run: string
  readonly number: number
  readonly output: string
  readonly index: number
  readonly rev: number
  readonly media: string
  readonly label?: string
  readonly sha256?: string
}

/** What goes with one render: a pickup, its take's id, and optional new rental: its card, count and agreed price. */
export interface Also {
  readonly characterLook?: string
  readonly videoSpan?: string
  readonly pickup?: Pickup
  readonly take?: string
  readonly on?: string
  readonly gpus?: number
  readonly agreed?: Agreed
  /** What a chat is asked: its prompt field is only the composer. */
  readonly question?: string
  /** What the calls of the answer in `pickup` returned. */
  readonly returned?: Returned[]
}

/** One optimistic row-level overlay patch (tool switch, approve/unpin, discardTake, joinVersion, Undo). */
export interface OverlayPatch {
  readonly id: number
  readonly row: Readonly<Partial<Asset>>
  readonly seq: MutationSeq
  /** The take it adds (a crop): the patch stays until the box's row holds that take or was itself read after the answer, not until any later event. */
  readonly adds?: number
}

/** Optimistic take tile created immediately on Render click until Calcifer lists it. */
export interface OptimisticTake {
  readonly id: string
  readonly ackSeq: MutationSeq | null
  readonly characterLook?: string
}

/** In-flight/draft write payload carried inside `writing` (and preserved across concurrent `creating`/`renaming`). */
export interface PendingWriteState {
  readonly patches: ReadonlyArray<OverlayPatch>
  readonly fieldDrafts: Readonly<Record<string, unknown>>
  readonly sentFields: Readonly<Record<string, unknown>>
  readonly inFlightCount: number
  readonly baseRev: string | null
  readonly ownEtags: ReadonlySet<string>
  readonly lastOwnEtag: string | null
  /** `NOT_YET` while `inFlightCount > 0`; finite `ackSeq` once drained; `-1` when no sent write awaits readback. */
  readonly seq: MutationSeq
}

/** Snapshot captured on delete so refusal or Undo restores the exact record and detached notes. */
export interface GoneSnapshot {
  readonly localName: string
  readonly serverName: string
  readonly record: NodeRecord
  readonly detachedNotes: ReadonlyArray<{ readonly noteId: NodeId; readonly prevCard: Card }>
}

/**
 * Primary per-node lifecycle & mutation FSM (5 mutually exclusive states).
 * Replaces all legacy optimistic flags/maps: `deleting`, `deletingFrom`, `heldBack`, `renames`, `renamedAt`,
 * `pending`, `over`, `writing`, `sentUntil`, `own`, `known`, `landed`, and `adding`.
 */
export type NodeOverlay =
  | {
      readonly kind: "idle"
    }
  | {
      readonly kind: "creating"
      readonly tempId: NodeId
      readonly stage: "placing" | "submitting" | "acked"
      readonly seq: MutationSeq
      readonly initialAsset?: Asset
      readonly ackEtag?: string
      readonly landedFile?: { readonly sha256: string; readonly field: string }
      readonly placing?: Placing
      readonly pendingWrite?: PendingWriteState
      readonly pendingRename?: {
        readonly draftName: string
        readonly inFlightCount: number
        readonly intermediateNames: ReadonlySet<string>
      }
    }
  | {
      readonly kind: "renaming"
      readonly fromServerName: string
      readonly intermediateNames: ReadonlySet<string>
      readonly draftName: string
      readonly baseRev: string | null
      readonly stage: "in_flight" | "acked"
      readonly inFlightCount: number
      readonly seq: MutationSeq
      /** Preserved across chained renames (`A->B` acked, `B->C` refused) so partial reads still settle cleanly. */
      readonly priorAckSeq?: MutationSeq
      readonly pendingWrite?: PendingWriteState
    }
  | ({
      readonly kind: "writing"
    } & PendingWriteState)
  | {
      readonly kind: "deleting"
      readonly serverName: string
      readonly snapshot: GoneSnapshot
      readonly startedSeq: MutationSeq
      readonly ackSeq: MutationSeq | null
      readonly sawConcurrentRecreate: boolean
      readonly baseRev: string | null
    }

/** Orthogonal 3-state geometry/drag FSM. Replaces `masks`, `movedAt`, `moving`, `movingFrom`, `movingSince`, `movingEdits`. */
export type PoseOverlay =
  | { readonly kind: "synced"; readonly card: Card }
  | { readonly kind: "dragging"; readonly origin: Card; readonly current: Card }
  | {
      readonly kind: "moving"
      readonly target: Card
      /** `undefined` = user drag/resize (always wins); `null` = auto-layout with no prior server card; `Card` = auto-layout prior server card. */
      readonly from: Card | null | undefined
      readonly baseCanvasSeq: number
      readonly edits: ReadonlySet<string>
      readonly stage: "queued" | "in_flight" | "acked"
      readonly ackSeq: MutationSeq | null
      readonly ackAt?: number
      readonly ackCanvasSeq?: number
    }

/** Orthogonal 4-state render/take/glimpse FSM. Replaces `asked`, `taking`, `gone`, `watch`, `glimpse`, `canceling`. */
export type RenderOverlay =
  | {
      readonly kind: "quiet"
      readonly suppressedTakes: ReadonlySet<string>
    }
  | {
      readonly kind: "queued"
      readonly takes: ReadonlyArray<OptimisticTake>
      readonly watchTakeId?: string
      readonly askSeq: MutationSeq | null
      readonly canceling: boolean
      readonly suppressedTakes: ReadonlySet<string>
    }
  | {
      readonly kind: "streaming"
      readonly runNumber: number
      readonly takes: ReadonlyArray<OptimisticTake>
      readonly watchTakeId?: string
      readonly glimpse?: GlimpseFrame
      readonly canceling: boolean
      readonly suppressedTakes: ReadonlySet<string>
    }
  | {
      readonly kind: "arriving"
      readonly runNumber: number
      readonly glimpse?: GlimpseFrame
      readonly suppressedTakes: ReadonlySet<string>
    }

/** Purely local UI flags and non-optimistic server status metadata for a card. */
export interface NodeUiState {
  readonly linked?: Standing | "failed"
  readonly queued?: boolean
  readonly noRoom?: NoRoom
  readonly noMachine?: NoMachine
  readonly warnings?: string[]
  readonly viewed?: number
  readonly characterLook?: string
  readonly characterDraft?: boolean
  readonly characterPreview?: string
  readonly characterSheet?: "body" | "face"
  readonly seek?: { readonly at: number; readonly ask: number }
  /** The expanded timeline is a local view of this node, never an authored edit. */
  readonly timelineOpen?: boolean
  readonly preview?: { readonly url: string; readonly sha256?: string }
  readonly draftName?: string
  readonly aspect?: number
  readonly here?: boolean
  readonly hereWords?: boolean
  readonly chat?: ChatUi
  /** A chat's `tools` as they were when it was last kept from working on the project (cl-1486). */
  readonly hadTools?: { readonly [setting: string]: JsonValue }
  readonly continuing?: Pickup
  readonly continuingFps?: number
  readonly waiting?: Also
  readonly slowOpen?: boolean
  readonly newOpen?: boolean
  readonly scrub?: number
  readonly shape?: string
  readonly auto?: number
  readonly autoFrom?: string
  /** `auto` is only how the box is drawn: the rewriter may still choose another ratio. */
  readonly autoOpen?: boolean
  /** The rewriter is reading the prompt for this box's settings, does so once it renders, or couldn't. */
  readonly reading?: "now" | "later" | "failed"
  readonly warned?: boolean
  readonly hot?: boolean
  readonly refused?: string
  readonly joining?: number
  readonly landing?: boolean
  readonly slid?: number
  readonly attachedHostId?: NodeId
  readonly attachedTo?: string
  readonly collapsed?: boolean
  /** The number a draft had, by the take it was sent as, until Calcifer says that one's own. */
  readonly takeSlots?: Readonly<Record<string, number>>
}

/** Single canonical per-node state record stored in `CanvasStore`'s `Map<NodeId, NodeRecord>`. */
export interface NodeRecord {
  readonly id: NodeId
  readonly localName: string
  readonly serverName: string | null
  readonly serverAsset?: Asset
  readonly serverEntity?: Entity
  readonly serverCard?: Card
  /** Effective asset (`serverAsset` or `creating.initialAsset` merged with active overlay patches, named `localName`). */
  readonly asset?: Asset
  /** Effective entity (named `localName`). */
  readonly entity?: Entity
  /** Active, arriving, or terminal run associated with this node's frame. */
  readonly run?: Run
  readonly overlay: NodeOverlay
  readonly pose: PoseOverlay
  readonly render: RenderOverlay
  readonly ui: NodeUiState
}

export const EMPTY_SET: ReadonlySet<string> = new Set()

export const EMPTY_WRITE: PendingWriteState = {
  patches: [],
  fieldDrafts: {},
  sentFields: {},
  inFlightCount: 0,
  baseRev: null,
  ownEtags: EMPTY_SET,
  lastOwnEtag: null,
  seq: -1,
}

export const QUIET_RENDER: RenderOverlay = { kind: "quiet", suppressedTakes: EMPTY_SET }

export function hasKeys(record: Readonly<Record<string, unknown>> | undefined): boolean {
  if (!record) return false
  for (const _ in record) return true
  return false
}

export function isWriteStateEmpty(w: PendingWriteState | undefined): boolean {
  if (!w) return true
  return (
    w.patches.length === 0 &&
    !hasKeys(w.fieldDrafts) &&
    !hasKeys(w.sentFields) &&
    w.inFlightCount === 0 &&
    w.ownEtags.size === 0 &&
    w.lastOwnEtag === null
  )
}

export function writeStateOf(overlay: NodeOverlay): PendingWriteState | undefined {
  switch (overlay.kind) {
    case "writing":
      return overlay
    case "creating":
    case "renaming":
      return overlay.pendingWrite
    case "idle":
    case "deleting":
      return undefined
  }
}

export function applyOverlayPatches(base: Asset, patches: ReadonlyArray<OverlayPatch>): Asset {
  if (!patches.length) return base
  return patches.reduce<Asset>((acc, p) => ({ ...acc, ...p.row }), base)
}

export function deriveEffectiveAsset(
  serverAsset: Asset | undefined,
  overlay: NodeOverlay,
  localName: string,
): Asset | undefined {
  const base = serverAsset ?? (overlay.kind === "creating" ? overlay.initialAsset : undefined)
  if (!base) return undefined
  const patches = writeStateOf(overlay)?.patches
  const merged = patches?.length ? applyOverlayPatches(base, patches) : base
  return merged.name === localName ? merged : { ...merged, name: localName }
}

export function deriveEffectiveEntity(serverEntity: Entity | undefined, localName: string): Entity | undefined {
  if (!serverEntity) return undefined
  return serverEntity.name === localName ? serverEntity : { ...serverEntity, name: localName }
}

/** Pure FSM selectors for UI components and layout helpers. */
export const placingOf = (record: NodeRecord | undefined): Placing | undefined =>
  record?.overlay.kind === "creating" ? record.overlay.placing : undefined

export const landedOf = (record: NodeRecord | undefined): { readonly sha256: string; readonly field: string } | undefined =>
  record?.overlay.kind === "creating" ? record.overlay.landedFile : undefined

export const isCreatingUnacked = (record: NodeRecord | undefined): boolean =>
  record?.overlay.kind === "creating" && record.overlay.stage !== "acked"

export const draftsOf = (record: NodeRecord | undefined): Readonly<Record<string, unknown>> | undefined => {
  const drafts = record ? writeStateOf(record.overlay)?.fieldDrafts : undefined
  return hasKeys(drafts) ? drafts : undefined
}

export const sentFieldsOf = (record: NodeRecord | undefined): Readonly<Record<string, unknown>> | undefined => {
  const sent = record ? writeStateOf(record.overlay)?.sentFields : undefined
  return hasKeys(sent) ? sent : undefined
}

export const writingCountOf = (record: NodeRecord | undefined): number =>
  record ? (writeStateOf(record.overlay)?.inFlightCount ?? 0) : 0

export const isRenderAsked = (record: NodeRecord | undefined): boolean =>
  record?.render.kind === "queued" && record.render.askSeq !== null

export const isRenderCanceling = (record: NodeRecord | undefined): boolean =>
  record?.render.kind === "streaming"
    ? record.render.canceling
    : record?.render.kind === "queued"
      ? record.render.canceling
      : false

export const glimpseOf = (record: NodeRecord | undefined): GlimpseFrame | undefined =>
  record?.render.kind === "streaming" || record?.render.kind === "arriving" ? record.render.glimpse : undefined

export const watchTakeOf = (record: NodeRecord | undefined): string | undefined =>
  record?.render.kind === "queued" || record?.render.kind === "streaming" ? record.render.watchTakeId : undefined

export const optimisticTakesOf = (record: NodeRecord | undefined): ReadonlyArray<OptimisticTake> =>
  record?.render.kind === "queued" || record?.render.kind === "streaming" ? record.render.takes : []

export const suppressedTakesOf = (record: NodeRecord | undefined): ReadonlySet<string> =>
  record?.render.suppressedTakes ?? EMPTY_SET

export const isOnItsWay = (record: NodeRecord | undefined): boolean =>
  Boolean(record?.asset?.standing === "making" || record?.ui.queued || isRenderAsked(record))
