import type { ChatUi } from "../chat"
import type { Pasted } from "../pasted"
import { same } from "../words"
import type { Agreed, Asks, Asset, Card, NoMachine, NoRoom, Pickup, Returned, Run, Standing, With } from "../../api/calcifer"
import type { Entity } from "../../types"

/** Stable per-store canonical node identity, invariant across renames and name reuse. */
export type NodeId = string & { readonly __brand: "NodeId" }

export const asNodeId = (raw: string): NodeId => raw as NodeId

/** A revision of the project: one more with each commit, whoever made it (cl-1704). */
export type MutationSeq = number

export const NOT_YET: MutationSeq = Number.POSITIVE_INFINITY

export type MediaKind = "image" | "video" | "audio" | "file"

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
  /** The draft it's made of. */
  readonly draft?: string
  readonly characterLook?: string
  readonly videoShot?: string
  readonly videoSpan?: string
  /** The shots the person was told it makes. */
  readonly videoMakes?: string[]
  readonly pickup?: Pickup
  readonly take?: string
  readonly on?: string
  readonly gpus?: number
  readonly agreed?: Agreed
  /** Made with this tool and these fields in place of the box's own. */
  readonly with?: With
  /** Where what was typed for it is kept till Calcifer has it (`CanvasStore.asking`). */
  readonly asking?: string
  /** Its prompt isn't rewritten first. */
  readonly asWritten?: boolean
  /** What a chat is asked: its prompt field is only the composer. */
  readonly question?: string
  /** What of it was pasted. */
  readonly pasted?: Pasted
  /** What the calls of the answer in `pickup` returned. */
  readonly returned?: Returned[]
}

/** What an edit makes of an asset: these fields, or what they are given what else has come to it since. */
export type RowEdit = Readonly<Partial<Asset>> | ((now: Asset) => Partial<Asset>)

/** One optimistic row-level overlay patch (tool switch, approve/unpin, discardTake, joinVersion, Undo). */

export interface OverlayPatch {
  readonly id: number
  readonly row: RowEdit
  readonly seq: MutationSeq
  /** The take it adds (a crop, a dropped file): a row that holds it has the change, whenever it was read. */
  readonly adds?: number
  /** Its answer named no revision: a row of which it changes nothing has it. */
  readonly unnamed?: boolean
}

/** Optimistic take tile created immediately on Render click until Calcifer lists it. */
export interface OptimisticTake {
  readonly id: string
  readonly ackSeq: MutationSeq | null
  readonly characterLook?: string
  readonly createdAt?: number
  /** Another tool than its box's makes it. */
  readonly with?: With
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
  /** `NOT_YET` while `inFlightCount > 0`; `acked` once drained; `-1` when no sent write awaits readback. */
  readonly seq: MutationSeq
  /** The revision that has every write of it answered so far. */
  readonly acked?: MutationSeq
}

/** Snapshot captured on delete so refusal or Undo restores the exact record. */
export interface GoneSnapshot {
  readonly localName: string
  readonly serverName: string
  readonly record: NodeRecord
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
      readonly stage: "submitting" | "acked"
      readonly seq: MutationSeq
      readonly initialAsset?: Asset
      readonly ackEtag?: string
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
      readonly ackSeq: MutationSeq | null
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

export interface TimelinePlace {
  readonly clip: number | null
  /** The row that clip is in, from the lowest. */
  readonly row: number | null
  readonly frame: number
  readonly zoom: number
  readonly left: number
}

/** Purely local UI flags and non-optimistic server status metadata for a card. */
export interface NodeUiState {
  readonly linked?: Standing | "failed"
  readonly queued?: boolean
  readonly noRoom?: NoRoom
  readonly noMachine?: NoMachine
  /** It waits for the person's word before it downloads anything to this computer. */
  readonly asks?: Asks
  readonly rewriting?: boolean
  /** What it downloads before it begins, and from where. */
  readonly fetching?: string
  readonly warnings?: string[]
  readonly viewed?: number
  /** A take was made while that one was looked at in Focus: the card shows the newer one afterwards. */
  readonly newer?: boolean
  readonly characterLook?: string
  readonly characterDraft?: boolean
  readonly characterPreview?: string
  readonly characterSheet?: "body" | "face"
  readonly seek?: { readonly at: number; readonly ask: number }
  /** Active Focus tab for generative video nodes (`cl-1847`: defaults to `"video"`). */
  readonly focusTab?: "video" | "chat"
  /** Its timeline shows, empty: a person asked for one in an empty H3 box, or took its last shot out. */
  readonly newTimeline?: boolean
  /** Subtle live status pills rendered on the inactive Video/Chat Focus tab. */
  readonly tabBadge?: {
    readonly video?: "working" | "updated"
    readonly chat?: "working" | "updated" | "asks"
  }
  /** Preserved composer handoff between the empty-timeline quick-prompt bar and the `Chat` tab. */
  readonly directorDraft?: string
  /** Tracked pasted ranges for `directorDraft`. */
  readonly directorDraftPasted?: Pasted
  /** Target shot ID requested when jumping from a `Chat` diff chip back to the `Video` tab. */
  readonly focusedShotId?: string
  /** A Timeline's: the clip picked, the playhead, the zoom and how far it was scrolled as Focus left it. */
  readonly leftAt?: TimelinePlace
  readonly preview?: { readonly url: string; readonly sha256?: string }
  readonly draftName?: string
  readonly aspect?: number
  readonly here?: boolean
  readonly hereWords?: boolean
  readonly chat?: ChatUi
  /** The answer of a chat's that a person has just said yes or no to, or go on, until Calcifer has heard it. */
  readonly saying?: string
  /** What a chat asks again after a yes, by its call: it would come to something else by now, and nothing was done. */
  readonly asksAgain?: string
  readonly waiting?: Also
  readonly slowOpen?: boolean
  readonly newOpen?: boolean
  readonly scrub?: number
  readonly shape?: string
  readonly auto?: number
  readonly autoFrom?: string
  /** The prompt's words may still ask for another shape than `auto`: nobody has read them yet. */
  readonly autoUnread?: boolean
  readonly warned?: boolean
  readonly hot?: boolean
  readonly landing?: boolean
  readonly slid?: number
  readonly collapsed?: boolean
}

/** Single canonical per-node state record stored in `CanvasStore`'s `Map<NodeId, NodeRecord>`. */
export interface NodeRecord {
  readonly id: NodeId
  readonly localName: string
  readonly serverName: string | null
  /** Its row, as the draft says that's written in here. */
  readonly serverAsset?: Asset
  /** The draft whose words it shows: the one written in here, or else the one the box says. */
  readonly says?: string
  /** The one written in here. */
  readonly draft?: string
  /** The project document's heads `serverAsset` was read at. */
  readonly serverHeads?: string[]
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

const edited = ({ row }: OverlayPatch, asset: Asset) => (typeof row === "function" ? row(asset) : row)

export function applyOverlayPatches(base: Asset, patches: ReadonlyArray<OverlayPatch>): Asset {
  if (!patches.length) return base
  return patches.reduce<Asset>((acc, p) => ({ ...acc, ...edited(p, acc) }), base)
}

/** Whether `asset`, a row of revision `at`, has the change `patch` makes. */
export function hasPatch(patch: OverlayPatch, asset: Asset, at: MutationSeq): boolean {
  if (patch.seq === NOT_YET) return false
  if (patch.adds !== undefined && asset.prefixes?.some((held) => held.number === patch.adds)) return true
  return patch.unnamed ? Object.entries(edited(patch, asset)).every(([field, value]) => same(asset[field as keyof Asset], value)) : at >= patch.seq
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
