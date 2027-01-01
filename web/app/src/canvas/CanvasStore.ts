import type { Step } from "../app/trail"
import { onTimeline } from "./timeline/opens"
import type { Board, CanvasNode } from "./board/Board"
import type { CropRect } from "./cropMath"
import { clampCardBox, type Viewport } from "./board/Camera"
import { ApiError, type Client, type CropAssetResponse, saveKey, type Write, type WriteInTurn } from "../api/client"
import { type Action, type Doing, FILE_NOT_SAVED, type Heard, keepLastWord, type LastWord, lastWordsOf, lost, type OutboxPort } from "../api/outbox"
import { newerRun, seqAt } from "../api/queries"
import { isProjectRetired, projectRetired } from "../api/transport"
import { tookBack } from "../api/moving"
import { raceAbort } from "../api/upload"
import type {
  Ahead,
  Asset,
  AssetDeleted,
  AssetPatch,
  AssetPatched,
  BoxEstimate,
  Card,
  Draft,
  DraftPatch,
  DraftPatched,
  Drafts,
  ErrorBody,
  HistoryStep,
  HistoryStepped,
  JsonValue,
  MainFile,
  ModelDetail,
  NoMachine,
  Asks,
  NoRoom,
  Returned,
  Run,
  RunQuote,
  Splice,
  Standing,
  Tool,
  ToolField as BoxField,
  VersionMoved,
  VersionPrefix,
  With,
  Pickup,
  MessageNow,
  WorkNow,
  WorkSay,
} from "../api/calcifer"
import type { Entity, Project } from "../types"
import { bodyDiagnostics } from "../ui/CopyError"
import { formatErrorNotice, formatRenderFailure } from "../ui/errorCopy"
import { here } from "../ui/inPlace"
import { happened, type Place } from "../ui/notes"
import { VideoPlayback } from "./timeline/Player"
import { type Signal, signal } from "../ui/signal"
import { carriedFile } from "./carry"
import { activeEnhancedModelKey, isAutoTool, lookupTool, type PinSetupPatch, readEnhancedMap, resolveEnhancerMode, selectActiveEnhancedEntry } from "./autoRoute"
import { type Acting, type TakeAction, takeActions, takeIn } from "./finished"
import { asKind, modelFor, paletteEntries, toolFitsNode } from "./palette"
import { Field, fit, fitGroup, type Give, GLIDE_MS, pushAside } from "./clear"
import { type Box, readsOf, warningsOf } from "./graph"
import { homesFor } from "./homes"
import { seen as clearNow } from "./room"
import { counted, pastedAfter, type Pasted, pastedOf } from "./pasted"
import { type At, heard, isAssistant, madeByAssistant, tellAssistant, type Telling } from "./assistant"
import { chatField, type Turn, turnsOf, wentOn } from "./chat"
import { fieldsOf, fullRows, heldTo, isEdit, mainText, startingFields } from "./controls"
import {
  angleOf,
  baseOf,
  FPS,
  framePointOf,
  framesIn,
  isEditMention,
  mentionRoleOf,
  rolePrefixOf,
  slotFieldKey,
  splitRolePrefix,
  stripRolePrefix,
} from "./ranges"
import { isLength } from "./inferredParams"
import { addPhotos, editLook, update as updateCharacter } from "./character/edit"
import { characterOf, resolveLook } from "./character/model"
import { asName, freeName, nameKey } from "./names"
import {
  bodyBox,
  bodyWidth,
  canvasBox,
  heightFor,
  hexOf,
  latestSucceededVersion,
  madeHere,
  makes,
  NARROWEST,
  orbitOf,
  paints,
  ratioOf,
  reshapes,
  selectedOf,
  sentShape,
  type Shown,
  shownOf,
  takeScope,
  toolName,
  newTakeId,
  type Taking,
  takingOf,
  underOf,
  valueIn,
  valuesOf,
  viewedFailedVersion,
  viewedTake,
  watched,
  widthFor,
} from "./shown"
import {
  asksSame,
  BOX_LEVEL_FIELDS,
  asDraft,
  createDraftTake,
  draftOfSaid,
  type DraftSeed,
  type DraftTake,
  EMPTY_NODE_DRAFTS,
  ensureActiveDraft,
  forgetProjectDraftTakes,
  loadProjectDraftTakes,
  type NodeDraftState,
  removeDraftTake,
  resolveInheritedVersionState,
  selectDraftTake as selectDraftInState,
  snapshotDraftFields,
  saysSame,
  updateDraftTake,
} from "./draftTakes"
import { canDraftNewTake, projectNodeTakes } from "./takeOrder"
import { indefiniteArticle, isEditPlate, mentionsIn, mentionsMoved, mentionsSaid, rowsIn, slotFieldFor, slotMentionPrefix, textsIn, toolSlotsOf } from "./text"
import { clipOf, cutFields, cutShape, ownClips, ownOf, rowsOf } from "./timeline/model"
import { PageHistory, SCOPE_CANVAS, type Target } from "./history"
import { onlyHere, type PageFile, PageFiles, type Read } from "./pageFiles"
import {
  addOnsOn,
  goingOn,
  hiddenFieldsClearedOnSwitch,
  holdsPictures,
  migratePromptField,
  readsFrom,
  type ToolStep,
} from "./toolchange"
import { isSelf, mentionFrom, numbersOf, SELF, versionIn, versionOf, pickedUpscale } from "./versions"
import { edits, endTrimmed, merge, mergedOf, mergeValue, proseIn, same, wordsChanged } from "./words"
import { chose, forgetTriggers, renameTriggers } from "./triggers"
import { loadAssistantShut, loadAssistantWidth, loadRetaken, loadTakesShut, plainProject, saveAssistantShut, saveRetaken, saveViewed } from "../app/view"
import { settled } from "../panels/runs/words"
import {
  EMPTY_SET,
  NOT_YET,
  QUIET_RENDER,
  ackMovePose,
  ackRenderOverlay,
  addOptimisticTake,
  asNodeId,
  cancelDragPose,
  cancelRenderOptimistic,
  cancelTakeOptimistic,
  cardOfPose,
  clearAckedPoseMask,
  clearCancelingOverlay,
  clearWatchOverlay,
  deriveEffectiveAsset,
  hasPatch,
  deriveEffectiveEntity,
  draftsOf,
  failMovePose,
  glimpseOf,
  isCreatingUnacked,
  isOnItsWay,
  isPoseDragging,
  isPoseQueuedOrInFlight,
  isRenderAsked,
  isRenderCanceling,
  markMoveInFlightPose,
  optimisticTakesOf,
  queueMovePose,
  reconcilePoseFromCanvas,
  reconcilePoseFromRow,
  reconcileRenderFromRun,
  reconcileRenderFromSnapshot,
  reconcileSnapshot,
  revertCancelTakeOverlay,
  sameCard,
  samePlace,
  sentFieldsOf,
  startDragPose,
  startRenderOverlay,
  suppressedTakesOf,
  transitionOverlay,
  watchTakeOf,
  watchTakeOverlay,
  type PendingWriteState,
  writeStateOf,
  writingCountOf,
  type Also,
  type GlimpseFrame,
  type GoneSnapshot,
  type MediaKind,
  type MutationSeq,
  type NodeId,
  type NodeOverlay,
  type NodeRecord,
  type NodeUiState,
  type TimelinePlace,
  type OptimisticTake,
  type OverlayEffect,
  type OverlayEvent,
  type PoseOverlay,
  type ProjectSnapshot,
  type RenderOverlay,
  type RowEdit,
} from "./state"
import { stands } from "./stands"

export {
  asNodeId,
  draftsOf,
  glimpseOf,
  isCreatingUnacked,
  isOnItsWay,
  isRenderAsked,
  isRenderCanceling,
  optimisticTakesOf,
  sentFieldsOf,
  suppressedTakesOf,
  watchTakeOf,
  writingCountOf,
  type Also,
  type GlimpseFrame,
  type MediaKind,
  type MutationSeq,
  type NodeId,
  type NodeOverlay,
  type NodeRecord,
  type NodeUiState,
  type OptimisticTake,
  type PoseOverlay,
  type RenderOverlay,
}

export type ElementNode = CanvasNode

/** A box that takes elements dragged onto it, at a point: a text at its caret, a slot. */
/** A take or version carried out of its box. */
export interface CarriedFile {
  sha256: string
  field: string
  name: string
  description?: string
  from?: string
  number?: number
  copy?: boolean
}

/** Rows an edit pushed aside, sent with the box it makes. */
export interface Pushes {
  moves: Record<string, Card>
  ids: Map<NodeId, Card>
  placed: Record<string, number>
}

/** A captured picture can be placed as soon as its pixels are latched, before encoding finishes. */
export type PendingImage = { name: string; aspect: number; ready: Promise<File> }

/** Whoever drops files as boxes: with neither, a file alone asks for its name. */
export interface Dropper {
  /** Told their names once their boxes are there, which is at once: in words or a slot they stand for the files from then on. */
  placed?(names: string[]): void
  /** Told each one's name as Calcifer has its file. */
  saved?(name: string): void
}

/** Brings a file's bytes to Calcifer: its `sha256:`. `again`: what it held of them has gone since. */
export type Bytes = (signal: AbortSignal, again: boolean) => Promise<string>

/** Typed host/UI integration ports replacing legacy mutable callback-bag fields. */
export interface CanvasPorts {
  enterFocus: (room: { x: number; y: number; width: number; height: number } | null) => void
  focusZoomBy?: (direction: number) => void
  focusZoomTo?: (scale: number) => void
  focusFit?: () => void
  canvasAt: (x: number, y: number) => string | null
  readAgain: (names: string[], fresh?: boolean) => void
  forget: (names: string[]) => void
  forgotten: (names: string[]) => void
  askMachine: () => void
  rent: () => void
  showWaited: (machine: string, on: string) => void
  leaveHere: () => void
  openHere: (name: string) => void
  duplicate: (names: string[]) => void
  placeFiles: (files: File[] | PendingImage, dropper: Dropper, near?: string) => void
  hereRenamed: (name: string) => void
  machines: () => string[]
  /** A model's card: asked once, however many want it. */
  modelDetail?: (name: string) => Promise<ModelDetail>
  onFirstRead?: (held: boolean) => void
  onPlaced?: () => void
}

const DEFAULT_PORTS: CanvasPorts = {
  enterFocus: () => {},
  canvasAt: () => null,
  readAgain: () => {},
  forget: () => {},
  forgotten: () => {},
  askMachine: () => {},
  rent: () => {},
  showWaited: () => {},
  leaveHere: () => {},
  openHere: () => {},
  duplicate: () => {},
  placeFiles: () => {},
  hereRenamed: () => {},
  machines: () => [],
}

/** A box as a history step found it. */
interface Snap {
  name: string
  node?: NodeId
  record?: NodeRecord
  row?: Card
}

/** Initial spec passed to `place()` / `placeAll()`. */
export interface PlaceSpec {
  asset: Asset
  /** Its name is asked for, and it's saved once that's given. */
  naming?: boolean
  aspect?: number
  viewed?: number
}

/** What more there is to placing a box. */
export interface Placement<T> {
  done?(name: string, answer: Partial<T>, edit: string): void
  /** The edit it's part of; none, it's its own. */
  edit?: string
  /** Its file's, which Calcifer has to have first. */
  bytes?: Bytes
  /** The boxes it's copied from. */
  copied?: NodeId[]
}

const ROWED = ["tool", "fields", "timeline", "pinned", "approved", "version", "versions", "prefixes", "sha256"] as const
const rowOf = (asset: Asset): Partial<Asset> => Object.fromEntries(ROWED.map((field) => [field, asset[field]]))

/** `main` as a box's next take, and its row with it, before Calcifer has it. */
function nextTake(rec: NodeRecord & { asset: Asset }, main: MainFile): { number: number; row: (now: Asset) => Partial<Asset> } {
  const { asset } = rec
  const only = asset.prefixes?.length ? null : shownOf(rec, true)
  const alone = only ? [{ number: 1, prefix: "", main: only }] : []
  const number = Math.max(projectNodeTakes(rec).highestNumber, alone.length) + 1
  const created_at_ms = Date.now()
  const row = (now: Asset) => {
    const prefixes = [...(now.prefixes?.length ? now.prefixes : alone).filter((held) => held.number !== number), { number, prefix: "", main, created_at_ms }]
    return { prefixes, versions: prefixes.length, last_number: Math.max(now.last_number, number) }
  }
  return { number, row }
}

export const CARD_WIDTH = 240
const GAP_BESIDE = 48
const NOT_THERE = Symbol("the box went before its turn came")
/** What's done to one box, sent by the name it has then. */
type BoxAction<T, W extends Write> = Doing<T> & { send: (served: string, write: W) => Promise<T>; gone?(): void }
const TYPING_PAUSE_MS = 300
const KEPT_THOUGHTS = 32
const lasts = (body: AssetPatch | Draft | null) => JSON.stringify(body).length < 48_000
/** `body` without what it says of the save before it: those fields go whole. */
const alone = ({ after, made_on, ...body }: AssetPatch): AssetPatch => {
  const heads = Object.fromEntries(Object.entries(made_on ?? {}).filter(([field]) => !after || !(field in after.fields)))
  return { ...body, ...(Object.keys(heads).length ? { made_on: heads } : {}) }
}
const CLEAR_OF_FRAME = 24

/** A picture its words mention, faded behind them. */
export interface Ghost {
  mention: string
  sha256?: string
  shape?: number
  making?: boolean
}

/** Box `id`'s takes and which it shows, among what a change touches (`Action.changes`): its words and settings go by `id` itself. */
const takesOf = (id: NodeId) => `${id} takes`
const bothOf = (id: NodeId) => [id, takesOf(id)]
/** What a box says that couldn't go whole: `full`, and what went, `sent`, which Calcifer has once it's `there`. */
interface LeftOut {
  full: unknown
  sent: unknown
  there?: boolean
}
/** Fields of a box's on their way in the queue: what they name can still be called otherwise, or never come (`sayOtherwise`). */
interface Saying {
  id: NodeId
  fields: Record<string, unknown>
  /** What the person changed each of them from, where it isn't what's kept here (`patchInTurn`). */
  drawn: Record<string, unknown>
}
/** Whether `body` changes any field. */
const saysAny = (body: AssetPatch) => Object.keys({ ...body.fields, ...body.typed?.fields }).length > 0

/** A render its person canceled before it was sent: nothing went wrong. */
const CANCELED = new ApiError(409, { kind: "conflict", code: "canceled", message: "Canceled before it was sent" })
/** How often a file goes again because Calcifer, started anew say, had let it go before its box was made. */
const UPLOADS_AGAIN = 3
/** What was held of a file went since it was looked for: moved by another import, or dropped after a day. */
const notHeld = (error: unknown) => error instanceof ApiError && error.body.code === "file_not_held"

function linksOf(entity: Entity): string[] {
  return [...Object.values(entity.links ?? {}), ...(entity.subs ?? []).flatMap(linksOf)]
}

const WORST = ["making", "failed", "missing", "current"] as const
const worst = (standings: (Standing | "failed" | undefined)[]) =>
  WORST.find((standing) => standings.includes(standing)) ?? "current"

function failedTakeKeys(version: VersionPrefix): string[] {
  const keys: string[] = []
  if (version.run != null) keys.push(`run:${version.run}`)
  if (version.id) keys.push(`id:${version.id}`)
  keys.push(`v:${version.number}`)
  return keys
}

/** An upscale that failed is its take's to say, and no failed take. */
const failedUpscaleKey = (version: VersionPrefix) => (version.upscale_failed ? `upscale:${version.upscale_failed.id}` : undefined)

function assetFailureKey(failure: ErrorBody): string {
  const meta = bodyDiagnostics(failure.metadata)
  if (meta.run !== undefined) return `run:${meta.run}`
  return `asset:${failure.code}:${failure.message}`
}

/** A box's drafts between this page and Calcifer: what it `heard` last, at `rev`; the writes `owed`, a draft or null for one that's gone; and
 *  what Calcifer has once those are answered. */
interface HeldDrafts {
  rev: number
  /** As Calcifer said them last. */
  heard: Draft[]
  /** How many changes of each aren't answered yet: until then it says here what was written here. */
  owed: Map<string, number>
  /** Those a take was asked of, in any window: they go once it's there. */
  rendered: Set<string>
  /** Deleted here, whatever Calcifer still says. */
  deleted: Set<string>
  /** Left since the box's row was read: here they say more than that row, until one of this revision comes. */
  ahead: Map<string, MutationSeq>
}

/** What a write to a box or to one of its drafts answers. */
type Patched = Omit<AssetPatched, "name"> & Partial<Pick<DraftPatched, "drafts">>

const isDraftUnknown = (error: unknown) => error instanceof ApiError && error.body.code === "draft_unknown"
/** What was typed, to copy where it can't be saved. */
const copyOf = (fields: Readonly<Record<string, unknown>>) => Object.entries(fields).map(([field, value]) => `${field}: ${typeof value === "string" ? value : JSON.stringify(value)}`).join("\n")
const snapshotOf = ({ tool, fields }: DraftSeed): DraftSeed => ({ tool, fields: snapshotDraftFields(fields) })
const asKept = ({ id, number, createdAt, tool, fields }: DraftTake, active: boolean): Draft => ({ id, number, at_ms: createdAt, active, tool, fields: fields as Draft["fields"] })

/** The number of a box's newest take. */
const newestOf = (rec: NodeRecord) => Math.max(0, ...(rec.asset?.prefixes ?? []).map(({ number }) => number))

/** A film that's gone on from at `out_frame`; no `path` where another machine keeps it. */
export interface GoesOnFrom {
  sha256: string
  path?: string
  fps: number
  frames: number
  out_frame: number
}

/**
 * Single `NodeId`-keyed project card store backed by pure `NodeOverlay`, `PoseOverlay`, and `RenderOverlay` FSMs.
 */
export class CanvasStore {
  private retired = false
  projectId: string | null
  private client: Client
  private viewport: Board | null = null

  /** Canonical single source of truth for every tracked node (including deleting tombstones). */
  private records = new Map<NodeId, NodeRecord>()
  /** Derived O(1) index for active (non-deleting) UI local names. */
  private byLocalName = new Map<string, NodeId>()
  /** Derived O(1) index for active (non-deleting) Calcifer-confirmed server names. */
  private byServerName = new Map<string, NodeId>()
  /** Active node ids currently showing an inline rename field (`ui.draftName !== undefined`). */
  private draftNameIds = new Set<NodeId>()

  /** Typed ports wired by CanvasHost / Stage / FocusFrame / tests. */
  readonly ports: CanvasPorts

  private subscribers = new Map<string, Set<() => void>>()
  readonly sceneRevision = signal(0)
  readonly tools = signal<Map<string, Tool>>(new Map())
  readonly names = signal(0)
  readonly ahead = signal<Map<number, Ahead>>(new Map())
  readonly menu = signal<{ name: string; x: number; y: number; number?: number } | null>(null)
  /** What's being asked for of one finished take, before it's rendered. */
  readonly acting = signal<Acting | null>(null)
  /** What's typed for a finished take's action, by box, take and tool, till Calcifer has it: here alone, as the project may be encrypted. */
  readonly asking = signal<ReadonlyMap<string, Saying>>(new Map())
  readonly focusedName = signal<string | null>(null)
  readonly servedRevision = signal(0)
  readonly focusEntering = signal(false)
  readonly drawn = signal(false)
  readonly estimates = signal<ReadonlyMap<string, BoxEstimate>>(new Map())
  readonly machineSet = signal("")
  /** What the project's assistant is called among its boxes: "" until somebody has written to it. */
  readonly assistantName = signal("")
  /** What's typed to it and not sent. */
  readonly toAssistant = signal<{ readonly text: string; readonly pasted: Pasted }>({ text: "", pasted: [] })
  readonly telling = signal<readonly Telling[]>([])
  /** The box of the clip that's picked on the Timeline in Focus. */
  readonly clipPicked = signal<string | null>(null)
  /** Whether the chat with it is open: on the canvas and in Focus alike. */
  readonly assistantOpen: Signal<boolean>
  /** Takes of the assistant's that were stopped, each with the one its card asked for instead and now shows. */
  readonly retaken: Signal<ReadonlyMap<string, string>>
  /** The caret goes to its field as that's shown next. */
  readonly assistantCaret = signal(false)
  /** In Focus: the room that its left column has for the chat, on the screen. */
  readonly chatRoom = signal<{ readonly top: number; readonly height: number; readonly width: number } | null>(null)
  /** How wide somebody has pulled the chat. */
  readonly chatWidth = signal<number | undefined>(loadAssistantWidth())
  /** How high somebody pulls the chat there, as they do. */
  readonly chatPulled = signal<number | undefined>(undefined)
  /** Whether the takes beside a box in Focus are folded away. */
  readonly takesShut = signal(loadTakesShut())
  /** In Focus: how many things hold the picture still, a film that plays, a clip that's dragged. */
  readonly still = signal(0)
  /** Until what it returns is called. */
  holdStill(): () => void {
    this.still.set(this.still.get() + 1)
    return () => this.still.set(this.still.get() - 1)
  }
  /** "In full" is open below the frame, whichever box or take is in it. */
  readonly callOpen = signal(false)

  readonly outbox: OutboxPort
  readonly history: PageHistory<Snap[]>

  inPlace: { name: string; fitted?: Viewport; moved?: boolean; pulled?: boolean } | null = null
  restZoom: number | null = null
  writeOnOpen: string | null = null
  focusing: string | null = null

  // Per-NodeId ancillary runtime state (survives renames automatically with zero key-shuffling!)
  private playbacks = new Map<NodeId, VideoPlayback>()
  private pauses = new Map<NodeId, ReturnType<typeof setTimeout>>()
  private gliding = new Map<NodeId, ReturnType<typeof setTimeout>>()
  private shapes = new Map<NodeId, string>()
  private notifiedFailedTakes = new Map<NodeId, Set<string>>()
  private unsettled = new Map<NodeId, "placed" | "grown">()
  private estimating = new Map<NodeId, number>()
  /** What each field was typed or changed from. `sent`, by the save of that key: on its way. */
  private typedFrom = new Map<NodeId, Map<string, { value: unknown; heads: string[]; sent?: unknown; by?: string; whole?: boolean }>>()
  private lastWords = new Map<NodeId, LastWord>()
  /** The same of drafts that were left meanwhile. */
  private leftWords = new Set<LastWord>()
  /** What was typed in a box and is on its way: the ask as it went, and what the fields said then. */
  private going = new Map<NodeId, { name: string; body: AssetPatch; action: string; said: Record<string, unknown> }>()
  /** Each field's newest write that isn't answered yet, by what reads it: a refused one gives back only the fields no later one carries. */
  private newest = new Map<NodeId, Record<string, object>>()
  private aims = new Map<NodeId, string>()
  /** The takes this page asked for. */
  private askedHere = new Set<string>()
  private draftTakes = new Map<NodeId, NodeDraftState>()
  /** What each take on its way was asked with, by its id. */
  private askedWith = new Map<string, { box: NodeId; draft: DraftTake }>()
  /** Each box's drafts at Calcifer. */
  private draftsHeld = new Map<NodeId, HeldDrafts>()
  /** A box's row as one of its drafts says it, and which row that was made of. */
  private asDrafts = new WeakMap<DraftTake | Draft, { raw: Asset; asset: Asset }>()
  private rawOf = new WeakMap<Asset, Asset>()
  /** How often another draft came to show in a box: what's answered for an earlier one says nothing of what's typed now. */
  private visits = new Map<NodeId, number>()
  /** Writes that aren't answered yet, each told by a call that its draft is left: it stays as it is now, and is kept till it's answered. */
  private unanswered = new Map<NodeId, Set<() => void>>()
  /** Which draft was written in before and after a step that opened one. */
  private switched = new Map<string, { id: NodeId; from: string | null; to: string }>()
  private versionInputsCache = new Map<
    NodeId,
    { versionsCount: number; byNumber: Map<number, { made_by?: string | null; fields?: Record<string, unknown> | null }> }
  >()
  private versionFetchInFlight = new Map<
    NodeId,
    Promise<Map<number, { made_by?: string | null; fields?: Record<string, unknown> | null }>>
  >()
  private selectedIds = new Set<NodeId>()
  private initialSelection: Set<string>
  /** The takes that cards showed as the project was left. */
  private initialViewed: Set<string>
  private typing: { id: NodeId; fields: string; edit: string } | null = null
  private pulling: { id: NodeId; was?: Box; field?: Field; shown: Set<NodeId> } | null = null

  // Project-level coordination state
  private runs = new Map<number, Run>()
  private owners = new Map<number, NodeId>()
  /** Secondary index from watched/glimpse/current run number to record ids for O(1) `applyRun` lookup (cl-1399 WL-4). */
  private byRun = new Map<number, Set<NodeId>>()
  private asked = new Set<number>()
  private unsentSaid = new Set<string>()
  private stoodSaid = new Set<string>()
  private landings = new Set<string>()
  private early = new Map<string, Snap[]>()
  private carets = new Map<string, (name: string) => void>()
  private hearing = new Set<() => void>()
  /** The files this page has itself. */
  readonly files = new PageFiles()
  /** Goes up when there's more, or less, to draw one of them from. */
  readonly filesChanged = signal(0)
  /** The files on their way to Calcifer, each by its page name: until it has all of one, what it's for can still be taken back. */
  private uploads = new Map<string, { stop: AbortController; edit: string }>()
  /** The same files once they're there, by their hash, until Calcifer says what it called their boxes. */
  private arriving = new Set<string>()
  /** By box and field, what went without the names of boxes and takes Calcifer didn't have. */
  private unsaid = new Map<NodeId, Map<string, LeftOut>>()
  /** What boxes' changes in the queue say, until they go. */
  private sayings = new Set<Saying>()
  /** What says it once that's there, by box and what it waits for: whether it was saved. */
  private owed = new Map<string, Promise<boolean>>()
  /** In-flight field PATCH promises per box so `ready(name)` waits for writes already flushed out of `drafts` (e.g. `onBlur` -> `onSave()` -> `enhanceAsset`). */
  private pendingWrites = new Map<NodeId, Set<Promise<boolean>>>()
  /** The edits of which nothing went yet, all of it left out. */
  private silent = new Set<string>()
  /** The boxes whose first name is still being typed, each with who waits for it. */
  private naming = new Map<NodeId, (name: string) => void>()
  private gesture: string | null = null
  private nextId = 0
  private nextPatchId = 0
  private state: Project | null = null
  private cardsRead?: Record<string, Card>
  private serverRows: Map<string, Card> | null = null
  private canvasSeq = 0
  private movesSoon = false
  private movesOwed = false
  private seen = false
  private gone = false
  private readonly lifecycle = new AbortController()
  /** What each answer of its chats was thought from, by turn, as this page heard it: it's only ever live, so nothing else keeps it. */
  private thoughts = new Map<string, string>()

  constructor(
    client: Client,
    outbox: OutboxPort,
    projectId: string | null = null,
    selected: Iterable<string> = [],
    viewed: Iterable<string> = [],
    ports?: Partial<CanvasPorts>,
  ) {
    this.client = client
    this.outbox = outbox
    this.projectId = projectId
    this.assistantOpen = signal(!loadAssistantShut(projectId))
    this.retaken = signal<ReadonlyMap<string, string>>(loadRetaken(projectId))
    this.ports = { ...DEFAULT_PORTS, ...ports }
    this.history = new PageHistory(client, () => this.projectId, () => outbox.edits(), (id) => Boolean(this.getById(id as NodeId)))
    this.focusedName.subscribe(() => {
      if (!this.retired) this.history.setScope(this.activeHistoryScope())
    })
    this.initialSelection = new Set(selected)
    this.initialViewed = new Set(viewed)
    const { signal: abortSignal } = this.lifecycle
    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", () => document.visibilityState === "hidden" && this.flush(true), {
        signal: abortSignal,
      })
    }
    if (typeof addEventListener === "function") {
      addEventListener("beforeunload", () => this.flush(true), { signal: abortSignal })
      addEventListener("pagehide", () => this.leaving(), { signal: abortSignal })
      addEventListener(
        "pageshow",
        (event) => {
          if ((event as PageTransitionEvent).persisted) this.gone = false
        },
        { signal: abortSignal },
      )
    }
  }

  /** Binds one or more host/controller ports and returns a disposer restoring only bindings still owned by this call. */
  bindPorts(patch: Partial<CanvasPorts>): () => void {
    const keys = Object.keys(patch) as (keyof CanvasPorts)[]
    for (const key of keys) {
      ;(this.ports as unknown as Record<string, unknown>)[key] = patch[key]
    }
    return () => {
      for (const key of keys) {
        if (this.ports[key] === patch[key]) {
          ;(this.ports as unknown as Record<string, unknown>)[key] = DEFAULT_PORTS[key]
        }
      }
    }
  }

  get active() {
    return !this.retired
  }

  /** Aborted when this project view retires (e.g. on lock). */
  get signal(): AbortSignal {
    return this.lifecycle.signal
  }

  /** Whether this store is detached and idle, so the session LRU can retire it without losing drafts or imports (cl-1399 WL-8). */
  get evictable(): boolean {
    if (this.retired) return true
    if (this.viewport !== null) return false
    for (const held of this.draftsHeld.values()) if (held.owed.size) return false
    for (const rec of this.activeRecords()) {
      if (rec.overlay.kind !== "idle") return false
    }
    return true
  }

  get hasRead() {
    return this.seen
  }

  /** What a person asked of a box and can't be, said at that box; with none, where they asked. */
  private here(message: string, error?: unknown, box?: string, copy?: string): void {
    if (this.retired || isProjectRetired(error)) return
    here(message, error, { box: this.focusedName.get() === box ? undefined : box, project: this.projectId ?? undefined, copy })
  }

  private warn(box: string | undefined, lines: string[] | null | undefined): void {
    if (lines?.length) this.here(lines.join(" "), undefined, box)
  }

  private isAssistants(id: NodeId, take: string): boolean {
    if ([...this.retaken.get().values()].includes(take)) return true
    if (this.askedHere.has(take)) return false
    const rec = this.getById(id)
    return Boolean(rec?.asset?.id && madeByAssistant(this.state?.assets.find(isAssistant), rec.asset.id, rec.localName, take))
  }

  /** Box `id`, as a notice points at it: open while it's in Focus. Opened, it shows take `number`. */
  private placeOf(id: NodeId, number?: number, take?: string): Place {
    const name = this.getById(id)?.localName ?? ""
    const now = () => this.getById(id)?.localName ?? name
    return {
      project: this.projectId ?? undefined,
      name: now,
      // In the open chat a take the assistant makes shows by itself, done or failed: `take` is given where it's the take that is.
      isOpen: () => this.focusedName.get() === now() || Boolean(take && this.assistantOpen.get() && this.isAssistants(id, take)),
      open: () => {
        const rec = this.getById(id)
        if (!rec) return
        this.ports.openHere(rec.localName)
        const take = rec.asset?.prefixes?.find((held) => held.number === number)
        if (!take) return
        if (this.chatOf(rec.localName)) this.patchUi(rec.localName, { chat: { ...rec.ui.chat, fresh: undefined, end: take.id } })
        else this.pickTake(rec.localName, take.number)
      },
    }
  }

  get empty() {
    return this.activeRecords().next().done === true && !this.state?.assets.some((asset) => !isAssistant(asset)) && !this.state?.entities?.length
  }

  /** Node ids whose inline rename overlay (`ui.draftName`) is active. */
  get draftIds(): ReadonlySet<NodeId> {
    return this.draftNameIds
  }

  // ─── Core NodeId Index & Mutation Helpers ─────────────────────────────────

  private allocId(): NodeId {
    return asNodeId(`e${++this.nextId}`)
  }

  private runNumbersOf(rec: NodeRecord): number[] {
    if (rec.overlay.kind === "deleting") return []
    const nums: number[] = []
    const w = watched(rec)?.run
    if (w !== undefined) nums.push(w)
    const g = glimpseOf(rec)?.number
    if (g !== undefined && g !== w) nums.push(g)
    const r = rec.run?.number
    if (r !== undefined && r !== w && r !== g) nums.push(r)
    return nums
  }

  private unindexRuns(rec: NodeRecord) {
    for (const num of this.runNumbersOf(rec)) {
      const ids = this.byRun.get(num)
      if (!ids) continue
      ids.delete(rec.id)
      if (!ids.size) this.byRun.delete(num)
    }
  }

  private indexRuns(rec: NodeRecord) {
    for (const num of this.runNumbersOf(rec)) {
      let ids = this.byRun.get(num)
      if (!ids) this.byRun.set(num, (ids = new Set()))
      ids.add(rec.id)
    }
  }

  private commitRecord(next: NodeRecord) {
    const prev = this.records.get(next.id)
    const record = this.inItsDraft(prev, next)
    if (prev) {
      if (this.byLocalName.get(prev.localName) === record.id) this.byLocalName.delete(prev.localName)
      if (prev.serverName && this.byServerName.get(prev.serverName) === record.id) {
        this.byServerName.delete(prev.serverName)
      }
      this.unindexRuns(prev)
    }
    this.records.set(record.id, record)
    if (record.overlay.kind !== "deleting") {
      this.byLocalName.set(record.localName, record.id)
      if (record.serverName) this.byServerName.set(record.serverName, record.id)
      this.indexRuns(record)
      if (record.ui.draftName !== undefined) this.draftNameIds.add(record.id)
      else this.draftNameIds.delete(record.id)
    } else {
      this.draftNameIds.delete(record.id)
    }
    if (prev && prev.serverName !== record.serverName) {
      this.servedRevision.set(this.servedRevision.get() + 1)
    }
    const prevBoxId = prev?.serverAsset?.id || prev?.asset?.id
    const nextBoxId = record.serverAsset?.id || record.asset?.id
    if (!prevBoxId && nextBoxId) {
      const prevName = prev?.serverName ?? prev?.localName ?? record.localName
      this.history.rekeyScope(`node_name:${nameKey(prevName)}`, `node:${nextBoxId}`, record.id)
      if (prev && prev.localName !== prevName) {
        this.history.rekeyScope(`node_name:${nameKey(prev.localName)}`, `node:${nextBoxId}`, record.id)
      }
    }
    if (prev && (prev.ui.viewed !== record.ui.viewed || prev.asset !== record.asset) && viewedTake(prev)?.id !== viewedTake(record)?.id) this.keepViewed()
  }

  /** A reload finds each card as it was looked at last (cl-1711). */
  private keepViewed() {
    const project = this.projectId
    const viewed = [...this.records.values()].flatMap((rec) => viewedTake(rec)?.id ?? [])
    if (!project || !saveViewed(project, viewed)) return
    this.outbox.add({ view: `${project} viewed`, send: (once, action) => this.client.patchProjectView(project, { viewed }, { once, action }) })
  }

  private updateRecord(id: NodeId, fn: (record: NodeRecord) => NodeRecord, notify = true): NodeRecord | undefined {
    if (this.retired) return undefined
    const prev = this.records.get(id)
    if (!prev) return undefined
    const next = fn(prev)
    if (next === prev) return prev
    this.commitRecord(next)
    if (notify) {
      this.notify(next.localName)
      if (prev.localName !== next.localName) this.notify(prev.localName)
    }
    return next
  }

  private applyOverlayEvent(id: NodeId, event: OverlayEvent): ReadonlyArray<OverlayEffect> {
    const prev = this.records.get(id)
    if (!prev) return []
    const res = transitionOverlay(id, prev.overlay, event)
    if (res.dropRecord) {
      this.purgeRecord(id)
      return res.effects
    }
    let nextServerName = prev.serverName
    let nextServerAsset = prev.serverAsset
    for (const effect of res.effects) {
      if (effect.type === "commit_server_name") nextServerName = effect.serverName
      if (effect.type === "reconcile_asset") nextServerAsset = effect.asset
    }
    // Preserve initial optimistic asset if transitioning out of `creating` (e.g. rename/write before first snapshot).
    if (prev.overlay.kind === "creating" && res.overlay.kind !== "creating" && !nextServerAsset) {
      const seed = prev.overlay.initialAsset ?? prev.asset
      nextServerAsset =
        seed && event.type === "server_ack" && "etag" in event && event.etag
          ? { ...seed, etag: event.etag }
          : seed
    }
    const nextAsset = deriveEffectiveAsset(nextServerAsset, res.overlay, prev.localName)
    const nextRecord: NodeRecord = {
      ...prev,
      serverName: nextServerName,
      serverAsset: nextServerAsset,
      asset: nextAsset,
      overlay: res.overlay,
    }
    this.commitRecord(nextRecord)
    this.notify(nextRecord.localName)
    this.followIfShapingChanged(id, prev, nextRecord)
    return res.effects
  }

  /** The boxes of the canvas: the assistant is none. */
  private activeRecords(): IterableIterator<NodeRecord> {
    const out: NodeRecord[] = []
    for (const id of this.byLocalName.values()) {
      const rec = this.records.get(id)
      if (rec && rec.overlay.kind !== "deleting" && !isAssistant(rec.asset)) out.push(rec)
    }
    return out[Symbol.iterator]()
  }

  /** The project's boxes, the newest last. */
  boxes(): Asset[] {
    return [...this.records.values()].flatMap((rec) => (rec.overlay.kind !== "deleting" && !isAssistant(rec.asset) && rec.asset) || [])
  }

  private activeRecordByName(name: string): NodeRecord | undefined {
    const id = this.byLocalName.get(name)
    return id ? this.records.get(id) : undefined
  }

  private activeRecordByServerName(name: string): NodeRecord | undefined {
    const id = this.byServerName.get(name)
    return id ? this.records.get(id) : undefined
  }

  // ─── Lifecycle: attach / detach / prepareClose / retire ───────────────────

  attach(viewport: Board) {
    if (this.retired) return
    this.viewport = viewport
    this.rehydrateViewport()
    if (this.state && this.serverRows) this.reconcile()
  }

  private rehydrateViewport() {
    const viewport = this.viewport
    if (!viewport || !this.byLocalName.size) return
    const nodes: ElementNode[] = []
    for (const rec of this.activeRecords()) {
      const row = this.positionById(rec.id)
      if (!row) continue
      nodes.push(this.buildBoardNode(rec, row, this.selectedIds.has(rec.id)))
    }
    viewport.replaceNodes(nodes)
  }

  detach() {
    this.viewport = null
    if (this.inPlace) {
      const id = this.byLocalName.get(this.inPlace.name)
      if (id) {
        this.patchUiById(id, {
          here: undefined,
          hereWords: undefined,
          focusTab: undefined,
          newTimeline: undefined,
          tabBadge: undefined,
          focusedShotId: undefined,
          characterLook: undefined,
          characterDraft: undefined,
          characterPreview: undefined,
          characterSheet: undefined,
        })
      }
    }
    this.inPlace = null
    this.restZoom = null
    this.focusEntering.set(false)
    this.focusedName.set(null)
    // Reset only ephemeral per-mount dragging & hover state; keep NodeOverlay & RenderOverlay intact!
    for (const rec of this.activeRecords()) {
      if (rec.pose.kind === "dragging") {
        const { pose } = cancelDragPose(rec.pose)
        this.commitRecord({ ...rec, pose })
      }
    }
    this.pulling = null
    for (const timer of this.gliding.values()) clearTimeout(timer)
    this.gliding.clear()
    this.menu.set(null)
    for (const told of [...this.hearing]) told()
  }

  revokePrivateView() {
    this.retire()
  }

  async prepareClose() {
    if (this.retired) return
    // A file may take longer than the project stays open: what waits for it isn't sent, and what was typed since goes now.
    this.outbox.giveUp(new ApiError(409, { kind: "conflict", code: FILE_NOT_SAVED, message: "The project closed before its files were saved" }))
    const saved = await Promise.all([...this.byLocalName.keys()].map((name) => this.save(name)))
    this.sendMoves()
    if (saved.some((ok) => !ok)) throw new Error("A canvas edit still needs attention")
  }

  retire() {
    if (this.retired) return
    this.retired = true
    this.lifecycle.abort(projectRetired())
    for (const pause of this.pauses.values()) clearTimeout(pause)
    this.pauses.clear()
    for (const timer of this.gliding.values()) clearTimeout(timer)
    this.gliding.clear()
    for (const playback of this.playbacks.values()) playback.attach(null)
    this.playbacks.clear()
    this.ahead.set(new Map())
    this.viewport?.replaceNodes([])
    this.detach()
    this.projectId = null
    this.state = null
    this.serverRows = null
    this.cardsRead = undefined
    this.typing = null
    this.gesture = null
    this.pulling = null
    this.history.retire()
    // Single canonical map teardown!
    this.records.clear()
    this.byLocalName.clear()
    this.byServerName.clear()
    this.draftNameIds.clear()
    this.shapes.clear()
    this.asked.clear()
    this.unsentSaid.clear()
    this.stoodSaid.clear()
    this.runs.clear()
    this.byRun.clear()
    this.early.clear()
    this.carets.clear()
    this.owners.clear()
    this.landings.clear()
    this.unsettled.clear()
    this.notifiedFailedTakes.clear()
    this.acting.set(null)
    this.asking.set(new Map())
    this.estimating.clear()
    this.estimates.set(new Map())
    this.typedFrom.clear()
    this.lastWords.clear()
    this.going.clear()
    this.newest.clear()
    this.thoughts.clear()
    this.aims.clear()
    this.draftTakes.clear()
    this.askedWith.clear()
    this.visits.clear()
    this.unanswered.clear()
    this.switched.clear()
    this.draftsHeld.clear()
    this.versionInputsCache.clear()
    this.versionFetchInFlight.clear()
    this.selectedIds.clear()
    this.initialSelection.clear()
    this.initialViewed.clear()
    this.assistantName.set("")
    this.toAssistant.set({ text: "", pasted: [] })
    this.telling.set([])
    this.tools.set(new Map())
    for (const listeners of this.subscribers.values()) for (const listener of listeners) listener()
    for (const told of [...this.hearing]) told()
    this.subscribers.clear()
    this.uploads.clear()
    this.arriving.clear()
    this.unsaid.clear()
    this.sayings.clear()
    this.owed.clear()
    this.pendingWrites.clear()
    this.silent.clear()
    this.naming.clear()
    this.files.clear()
    this.hearing.clear()
    this.menu.set(null)
    this.inPlace = null
    this.restZoom = null
    this.focusEntering.set(false)
    this.focusedName.set(null)
  }

  // ─── Reading & Subscribing ────────────────────────────────────────────────

  /** What Calcifer calls this box: a rename in flight keeps its server name until acked. */
  servedName(name: string): string {
    const rec = this.activeRecordByName(name)
    return rec?.serverName ?? rec?.localName ?? name
  }

  get = (name: string): NodeRecord | undefined => this.activeRecordByName(name)

  getById(id: NodeId): NodeRecord | undefined {
    const rec = this.records.get(id)
    return rec && rec.overlay.kind !== "deleting" ? rec : undefined
  }

  idOf(name: string): NodeId | undefined {
    return this.byLocalName.get(name)
  }

  /** What the box with Calcifer's id `box` is called by now. None: it's gone. */
  nameOfBox(box: string): string | undefined {
    for (const rec of this.activeRecords()) if (rec.asset?.id === box) return rec.localName
    return undefined
  }

  nameOfId(id: string): string | undefined {
    const rec = this.records.get(asNodeId(id))
    return rec && rec.overlay.kind !== "deleting" ? rec.localName : undefined
  }

  subscribe(name: string, listener: () => void): () => void {
    let listeners = this.subscribers.get(name)
    if (!listeners) this.subscribers.set(name, (listeners = new Set()))
    listeners.add(listener)
    return () => listeners.delete(listener)
  }

  private notify(name: string) {
    this.sceneRevision.set(this.sceneRevision.get() + 1)
    this.subscribers.get(name)?.forEach((listener) => listener())
  }

  private notifyMany(names: Iterable<string>) {
    let any = false
    for (const name of names) {
      any = true
      this.subscribers.get(name)?.forEach((listener) => listener())
    }
    if (any) this.sceneRevision.set(this.sceneRevision.get() + 1)
  }

  /** Patches purely local UI flags on a node (`here`, `viewed`, `draftName`, `slowOpen`, `newOpen`, `warned`, `scrub`, `seek`, `shape`, etc.). */
  patchUi(name: string, change: Partial<NodeUiState>) {
    const id = this.byLocalName.get(name)
    if (id) this.patchUiById(id, change)
  }

  private patchUiById(id: NodeId, change: Partial<NodeUiState>) {
    if (this.retired) return
    const prev = this.records.get(id)
    if (!prev || prev.overlay.kind === "deleting") return
    const nextRecord: NodeRecord = { ...prev, ui: { ...prev.ui, ...change } }
    this.commitRecord(nextRecord)
    this.notify(nextRecord.localName)
    if ("aspect" in change) this.followIfShapingChanged(id, prev, nextRecord)
  }

  /** Updates an optimistic initial asset (e.g. rewriting mentions inside copied boxes before create ack). */
  patchCreatingAsset(name: string, asset: Asset) {
    const id = this.byLocalName.get(name)
    if (!id) return
    this.updateRecord(id, (rec) => {
      if (rec.overlay.kind !== "creating") return rec
      const nextOverlay: NodeOverlay = { ...rec.overlay, initialAsset: asset }
      return { ...rec, overlay: nextOverlay, asset: deriveEffectiveAsset(rec.serverAsset, nextOverlay, rec.localName) }
    })
  }

  private followIfShapingChanged(id: NodeId, was: NodeRecord, now: NodeRecord) {
    if (
      was.asset !== now.asset ||
      draftsOf(was) !== draftsOf(now) ||
      sentFieldsOf(was) !== sentFieldsOf(now) ||
      was.ui.aspect !== now.ui.aspect
    ) {
      this.follow(id, was)
    }
  }

  private follow(id: NodeId, was: NodeRecord, depth = 0) {
    const rec = this.getById(id)
    if (!rec || depth > 8) return
    if (sentShape(was) === sentShape(this.reauto(rec))) return
    for (const readerId of this.readersOf(rec.localName)) {
      const reader = this.getById(readerId)
      if (reader) this.follow(readerId, reader, depth + 1)
    }
  }

  private followAll() {
    for (let pass = 0; pass < 4; pass++) {
      let moved = false
      for (const rec of this.activeRecords()) {
        if (this.reauto(rec) !== rec) moved = true
      }
      if (!moved) return
    }
  }

  private reauto(rec: NodeRecord): NodeRecord {
    const { ratio: auto, from: autoFrom, unread: autoUnread } = this.autoOf(rec)
    if (auto === rec.ui.auto && autoFrom === rec.ui.autoFrom && autoUnread === rec.ui.autoUnread) return rec
    const now: NodeRecord = { ...rec, ui: { ...rec.ui, auto, autoFrom, autoUnread } }
    this.commitRecord(now)
    if (reshapes(now)) {
      this.notify(now.localName)
      this.reshape(now.localName)
    }
    return now
  }

  /** What rewrites a prompt whose box doesn't say, by Settings. */
  private rewriter = "qwen4"

  setRewriter(setting: string) {
    if (setting === this.rewriter) return
    this.rewriter = setting
    this.followAll()
  }

  /** The shape a render makes while none is set: the one the words ask for, else its own. */
  private autoOf(rec: NodeRecord): { ratio?: number; from?: string; unread?: boolean } {
    const usual = this.usualShapeOf(rec)
    const fields = rec.asset ? fieldsOf(rec.asset, this.tools.get()) : []
    const control = fields.find((held) => held.type === "shape")
    const mode = resolveEnhancerMode(valueIn(rec, "rewriter"), this.rewriter)
    if (!usual.ratio || !control?.inferable || mode === "off") return usual
    const key = activeEnhancedModelKey(rec.asset?.tool, valueIn(rec, "models"))
    const rewrite = selectActiveEnhancedEntry(readEnhancedMap(valueIn(rec, "enhanced")), key, rec.asset?.basis, mode)
    if (!rewrite) {
      // While what's typed is unread, the frame stays as the words before it had it, and the prompt where it is.
      const typing = !usual.from && rec.ui.autoFrom === "your words" && textsIn(valueIn(rec, mainText(fields)?.field ?? "")).some((text) => text.trim())
      return typing && rec.ui.auto ? { ratio: heldTo(control, rec.ui.auto), from: rec.ui.autoFrom, unread: true } : { ...usual, unread: true }
    }
    const read = ratioOf(rewrite.inferred_params?.[control.field])
    return read ? { ratio: heldTo(control, read), from: "your words" } : usual
  }

  private usualShapeOf(rec: NodeRecord): { ratio?: number; from?: string } {
    const asset = rec.asset
    const tools = this.tools.get()
    const fields = asset && makes(rec) ? fieldsOf(asset, tools) : []
    const control = fields.find((held) => held.type === "shape")
    if (!asset || !control) return {}
    if (isEdit(asset)) return { ratio: ratioOf(cutShape(ownClips(rowsOf(asset.timeline)))) }
    if (!control.auto) return { ratio: heldTo(control, ratioOf(control.default) ?? 1) }
    const kind = lookupTool(tools, asset.tool, asset.kind)?.makes ?? asset.kind
    const shapeOf = (mention: string, media: string[]) => {
      const read = this.mentionOf(mention, rec.localName)
      const of = read ? this.get(read.name) : undefined
      return read && of?.asset && media.includes(of.asset.kind) ? sentShape(of, read.number) : undefined
    }
    if (kind === "video") {
      const slotTargets = this.slotTargetsOf(rec.localName)
      for (const slot of fields.filter((held) => held.type === "slot")) {
        const explicit = textsIn(valueIn(rec, slot.field)).flatMap(mentionsIn)
        const bound = slotTargets.get(slotFieldKey(slot.field))
        const candidates = explicit.length ? explicit : bound ? [bound] : []
        for (const mention of candidates) {
          if (asset.unused?.some((one) => one.mention === mention)) continue
          const ratio = shapeOf(mention, ["image", "video"])
          if (ratio) return { ratio: heldTo(control, ratio), from: slot.label.toLowerCase() }
        }
      }
      return { ratio: heldTo(control, ratioOf(control.default) ?? 16 / 9) }
    }
    // Inherit aspect ratio on explicit slot inputs (e.g. upscale / remove_background) or `<edit:name>`
    // targets only; plain `<name>` references stay neutral 1:1 (Owner decision 2026-12-17).
    const slotTargets = this.slotTargetsOf(rec.localName)
    for (const slot of fields.filter((held) => held.type === "slot")) {
      const explicit = textsIn(valueIn(rec, slot.field)).flatMap(mentionsIn)
      const bound = slotTargets.get(slotFieldKey(slot.field))
      const candidates = explicit.length ? explicit : bound ? [bound] : []
      for (const mention of candidates) {
        if (asset.unused?.some((one) => one.mention === mention)) continue
        const ratio = shapeOf(mention, [kind])
        if (ratio) return { ratio: heldTo(control, ratio), from: slot.label.toLowerCase() }
      }
    }
    const editMentions = this.mentionsOf(rec).filter(isEditMention)
    for (const mention of editMentions) {
      if (asset.unused?.some((one) => one.mention === mention)) continue
      const ratio = shapeOf(mention, [kind])
      if (ratio) return { ratio: heldTo(control, ratio), from: `<${mention}>` }
    }
    return { ratio: heldTo(control, ratioOf(control.default) ?? 1) }
  }

  mentionedPictures(name: string, mentions?: string[]): Ghost[] {
    const rec = this.get(name)
    if (!rec) return []
    const seen = new Set<string>()
    return (mentions ?? this.mentionsOf(rec)).flatMap((mention): Ghost[] => {
      const read = this.mentionOf(mention, rec.localName)
      const of = read ? this.get(read.name) : undefined
      const seenKey = nameKey(stripRolePrefix(mention))
      if (!of?.asset || of.asset.kind !== "image" || rec.asset?.unused?.some((one) => one.mention === mention) || seen.has(seenKey)) {
        return []
      }
      seen.add(seenKey)
      const file =
        read?.number !== undefined
          ? of.asset.prefixes?.find((held) => held.number === read.number)?.main
          : selectedOf(of)
      if (file && !file.absent && file.field === "image") {
        return [{ mention, sha256: file.sha256, shape: file.width && file.height ? file.width / file.height : undefined }]
      }
      return [
        {
          mention,
          shape: sentShape(of) ?? 1,
          making:
            read?.number === undefined &&
            !file &&
            Boolean(of.asset.making?.length || of.ui.queued || isRenderAsked(of)),
        },
      ]
    })
  }

  waitsFor(name: string): string | null {
    const asset = this.get(name)?.asset
    for (const read of asset?.reads ?? []) {
      const of = this.get(this.mentionOf(read.name, name)?.name ?? "")
      if (
        of?.asset &&
        (read.version !== undefined && read.version !== null ? versionIn(of.asset, read.version)?.main : selectedOf(of))
      ) {
        continue
      }
      if (
        of?.asset?.tool &&
        (of.asset.making?.length ||
          of.ui.queued ||
          isRenderAsked(of) ||
          (!of.asset.prefixes?.some((version) => !version.failure) && !of.asset.sha256))
      ) {
        return read.name
      }
    }
    return null
  }

  // ─── Multi-Draft Takes (cl-1406) ──────────────────────────────────────────

  /** Whether it has takes, or some on their way: without any, its one draft is what the box itself says, made again whenever it's opened. */
  private hasTakes(rec: NodeRecord): boolean {
    const asset = rec.asset
    return Boolean(asset?.prefixes?.length || takingOf(rec).length || asset?.making?.length || asset?.sha256 || rec.ui.queued || isRenderAsked(rec))
  }

  private heldDrafts(id: NodeId): HeldDrafts {
    const held = this.draftsHeld.get(id) ?? { rev: 0, heard: [], owed: new Map(), rendered: new Set(), deleted: new Set(), ahead: new Map() }
    this.draftsHeld.set(id, held)
    return held
  }

  /** The draft of `rec` that's written in here, whichever one the box says. None: nobody writes, or Calcifer doesn't have it, as a box's only one. */
  private openIn(rec: NodeRecord | undefined): string | null {
    if (!rec?.ui.hereWords || rec.asset?.timeline || watched(rec)) return null
    const open = this.draftTakes.get(rec.id)?.activeDraftId
    const held = this.draftsHeld.get(rec.id)
    return open && held && (held.owed.has(open) || held.heard.some((draft) => draft.id === open)) ? open : null
  }

  /** Box `raw`, as Calcifer has it, saying the draft that's `open` here: another window may have the box say another one. `own`: by the page's own
   *  words of it, which are ahead of Calcifer's. */
  private shownRow(raw: Asset, id: NodeId, open: string | null): { asset: Asset; own: boolean } {
    const said = raw.drafts?.takes
    const ahead = open !== null && this.isAhead(id, open)
    if (open === null || (!ahead && said?.some((draft) => draft.active && draft.id === open))) return { asset: raw, own: false }
    const there = ahead ? undefined : said?.find((draft) => draft.id === open)
    const draft = there ?? this.draftTakes.get(id)?.drafts.find((draft) => draft.id === open)
    if (!draft) return { asset: raw, own: false }
    const was = this.asDrafts.get(draft)
    if (was?.raw === raw) return { asset: was.asset, own: !there }
    const asset = asDraft(raw, there ? draftOfSaid(there) : draft)
    this.asDrafts.set(draft, { raw, asset })
    this.rawOf.set(asset, raw)
    return { asset, own: !there }
  }

  /** Whether draft `draft` says more here than the box's row has. */
  private isAhead(id: NodeId, draft: string): boolean {
    const rec = this.records.get(id)
    return seqAt(this.state, rec?.serverName ?? rec?.localName ?? "") < (this.draftsHeld.get(id)?.ahead.get(draft) ?? -1)
  }

  /** `next` with its box's row as the draft shows that's written in here. As another one comes to show, what was typed goes to the one before. */
  private inItsDraft(prev: NodeRecord | undefined, next: NodeRecord): NodeRecord {
    const raw = next.serverAsset && (this.rawOf.get(next.serverAsset) ?? next.serverAsset)
    if (!raw) return next
    const open = this.openIn(next)
    const says = open ?? raw.drafts?.takes.find((draft) => draft.active)?.id
    const { asset } = this.shownRow(raw, next.id, open)
    const left = prev && prev.says !== says
    const draft = open ?? undefined
    if (!left && asset === next.serverAsset && next.says === says && next.draft === draft) return next
    const overlay = left && next.overlay.kind !== "deleting" ? transitionOverlay(next.id, next.overlay, { type: "user_leave_draft" }).overlay : next.overlay
    if (left) this.leaveDraft(prev)
    return { ...next, says, draft, serverAsset: asset, overlay, asset: deriveEffectiveAsset(asset, overlay, next.localName) }
  }

  /** What was changed in the draft that `rec` says goes to that one, as it is now. */
  private leaveDraft(rec: NodeRecord) {
    const { id, says } = rec
    clearTimeout(this.pauses.get(id))
    this.pauses.delete(id)
    for (const leave of this.unanswered.get(id) ?? []) leave()
    this.unanswered.delete(id)
    const to = rec.draft ?? says ?? null
    const held = this.draftsHeld.get(id)
    const written = held?.owed.has(says ?? "") ? Infinity : (writeStateOf(rec.overlay)?.seq ?? -1)
    if (says && held && written >= 0) held.ahead.set(says, Math.max(written, held.ahead.get(says) ?? -1))
    const typed = draftsOf(rec)
    // One that's deleted takes its words with it, or they are in a new one.
    if (typed && (to === null || this.draftTakes.get(id)?.drafts.some((draft) => draft.id === to))) this.sendLeft(rec, to, typed)
    const late = [...(this.unsaid.get(id) ?? [])].flatMap(([field, { full, sent }]) => (same(full, sent) ? [] : [field]))
    if (says && late.length) this.sayLater(id, says, late)
    for (const kept of [this.typedFrom, this.unsaid, this.newest, this.going]) kept.delete(id)
    if (this.typing?.id === id) this.typing = null
    this.visits.set(id, (this.visits.get(id) ?? 0) + 1)
  }

  /** Words that weren't on their way yet as another draft came to show. */
  private sendLeft(rec: NodeRecord, to: string | null, typed: Readonly<Record<string, unknown>>) {
    const { id, localName } = rec
    const fields = Object.fromEntries(Object.entries(typed).map(([field, value]) => [field, this.sayable(id, value)])) as AssetPatch["fields"]
    this.owe(id, to)
    this.act<Patched>(id, {
      send: (served, write) => this.sendWords(served, to, { fields }, write),
      done: (answer, at) => this.answered(id, to, answer, at),
      refused: (error) => {
        this.answered(id, to)
        if (!this.isGone(id, to, error)) this.here(`Couldn't save what you typed in ${localName}`, error, localName, copyOf(typed))
      },
      gone: () => this.answered(id, to),
    })
  }

  /** `body` to what box `served` says, or to its draft `to`. */
  private sendWords(served: string, to: string | null, body: AssetPatch, write: Write): Promise<Patched> {
    return to === null ? this.client.patchAsset(this.projectId!, served, body, write) : this.client.patchDraft(this.projectId!, served, to, body, write)
  }

  private owe(id: NodeId, to: string | null) {
    if (to === null) return
    const { owed } = this.heldDrafts(id)
    owed.set(to, (owed.get(to) ?? 0) + 1)
  }

  /** A change of draft `to` was answered. With none left on its way, the draft says here what Calcifer says of it. */
  private answered(id: NodeId, to: string | null, answer?: Partial<Pick<DraftPatched, "drafts">> | null, at?: number) {
    if (to === null) return
    const held = this.heldDrafts(id)
    const left = (held.owed.get(to) ?? 1) - 1
    if (left > 0) held.owed.set(to, left)
    else {
      held.owed.delete(to)
      if (held.ahead.has(to)) held.ahead.set(to, this.since(id, at))
      held.deleted.delete(to)
    }
    this.hearDrafts(id, answer?.drafts)
  }

  /** A box's drafts as Calcifer says them: the later of two answers stands. */
  private hearDrafts(id: NodeId, said: Drafts | undefined) {
    const held = this.heldDrafts(id)
    if (said && said.rev > held.rev) {
      held.rev = said.rev
      held.heard = said.takes
    }
    this.takeDrafts(id)
  }

  /** The box's drafts are what Calcifer said last, but for what's on its way to it from here. The one that shows says what's shown. */
  private takeDrafts(id: NodeId) {
    const rec = this.getById(id)
    if (!rec?.asset) return
    const held = this.heldDrafts(id)
    const cur = this.draftTakes.get(id) ?? EMPTY_NODE_DRAFTS
    const writes = Boolean(rec.ui.hereWords) && !watched(rec) && !rec.asset.timeline
    if (!held.heard.length && !held.owed.size) {
      if (!this.hasTakes(rec)) return
      // Its only draft was what the box says: with a take there, it's one of its own.
      const only = writes && canDraftNewTake(rec.asset) && cur.drafts.find((draft) => draft.id === cur.activeDraftId)
      if (only) return void this.putDraft(id, { ...only, ...snapshotOf(this.liveSeedFor(rec)) }, true)
    }
    const open = writes ? cur.activeDraftId : null
    const going = new Set([...takingOf(rec).flatMap((take) => take.draft ?? []), ...[...this.askedWith].flatMap(([take, asked]) => (asked.box === id && this.isGoing(rec, take) ? [asked.draft.id] : []))])
    for (const draft of going) held.rendered.add(draft)
    const own = new Map(cur.drafts.map((draft) => [draft.id, draft]))
    const shown = rec.says
    const row = rec.serverAsset && (this.rawOf.get(rec.serverAsset) ?? rec.serverAsset)
    const said = held.heard.filter((draft) => !held.deleted.has(draft.id) && (draft.id === open || !(draft.made || going.has(draft.id))))
    const drafts = said.map((draft): DraftTake => {
      const mine = held.owed.has(draft.id) ? own.get(draft.id) : undefined
      // What the box says is in its row; the draft's own words are from when it was last left.
      const ahead = this.isAhead(id, draft.id) && own.get(draft.id)
      const box = row?.drafts?.takes.some((one) => one.active && one.id === draft.id) ? { ...draftOfSaid(draft), ...snapshotOf({ tool: row.tool ?? null, fields: row.fields ?? {} }) } : undefined
      const took = mine ?? (ahead || box) ?? draftOfSaid(draft)
      const now = draft.id === shown ? { ...took, ...snapshotOf(this.liveSeedFor(rec)) } : took
      const was = own.get(draft.id)
      return was && was.number === now.number && saysSame(was, now) ? was : now
    })
    drafts.push(...cur.drafts.filter((draft) => held.owed.has(draft.id) && !held.deleted.has(draft.id) && !going.has(draft.id) && !held.heard.some(({ id }) => id === draft.id)))
    drafts.sort((a, b) => b.createdAt - a.createdAt || b.number - a.number)
    if (open && own.has(open) && !drafts.some((draft) => draft.id === open)) return this.goneHere(id, open, drafts)
    const active = open ?? held.heard.find((draft) => draft.active)?.id ?? null
    this.showDrafts(id, { drafts, activeDraftId: drafts.some((draft) => draft.id === active) ? active : null, nextNumber: drafts.reduce((max, draft) => Math.max(max, draft.number), 0) + 1 })
  }

  private showDrafts(id: NodeId, next: NodeDraftState) {
    const cur = this.draftTakes.get(id) ?? EMPTY_NODE_DRAFTS
    const same = cur.activeDraftId === next.activeDraftId && cur.drafts.length === next.drafts.length && cur.drafts.every((draft, at) => draft === next.drafts[at])
    if (same) return
    if (next.drafts.length) this.draftTakes.set(id, next)
    else this.draftTakes.delete(id)
    // Its record says what the one that's open does.
    this.updateRecord(id, (rec) => ({ ...rec }))
  }

  private isGoing(rec: NodeRecord, take: string): boolean {
    return takingOf(rec).some((held) => held.id === take)
  }

  /** Draft `open`, written in here, isn't at Calcifer any more. Its take has landed, or another window deleted it: then what's typed here stays. */
  private goneHere(id: NodeId, open: string, drafts: DraftTake[]) {
    const rec = this.getById(id)!
    const was = this.draftTakes.get(id)!.drafts.find((draft) => draft.id === open)!
    if (draftsOf(rec) || writingCountOf(rec)) return this.keepAsNew(id, open)
    const { heard, rendered } = this.heldDrafts(id)
    const active = heard.find((draft) => draft.active)?.id
    const next = drafts.find((draft) => draft.id === active) ?? drafts.find((draft) => draft.number < was.number) ?? drafts[0]
    this.draftTakes.set(id, { drafts, activeDraftId: null, nextNumber: was.number + 1 })
    if (next) this.switchTo(id, { drafts, activeDraftId: next.id, nextNumber: was.number + 1 })
    else {
      this.showDrafts(id, { ...EMPTY_NODE_DRAFTS, drafts })
      if (this.hasTakes(rec)) this.updateRecord(id, (cur) => ({ ...cur, render: clearWatchOverlay(cur.render), ui: { ...cur.ui, hereWords: undefined, viewed: undefined } }))
      else this.ensureDraftForId(id)
    }
    if (!rendered.has(open)) this.here(`${rec.localName} v${was.number} was deleted in another window.`, undefined, rec.localName)
  }

  /** What's typed in draft `was`, deleted in another window meanwhile, is a draft of its own from now. `asked`: as a take was asked of it here. */
  private keepAsNew(id: NodeId, was: string, asked?: DraftTake) {
    if (this.activeDraftIdOf(this.getById(id)?.localName ?? "") === was) this.syncActiveDraftFromLive(id)
    const rec = this.getById(id)
    const cur = this.draftTakes.get(id) ?? EMPTY_NODE_DRAFTS
    const own = cur.drafts.find((draft) => draft.id === was) ?? asked
    // An earlier answer said so already.
    if (!rec?.asset || !own) return
    const held = this.heldDrafts(id)
    held.heard = held.heard.filter((draft) => draft.id !== was)
    const { state, draft } = createDraftTake({ ...cur, drafts: cur.drafts.filter((draft) => draft.id !== was) }, own, undefined, undefined, this.highestTakeNumberOf(rec))
    // Who writes in another one by now stays there.
    const writes = this.isEditingDraft(rec.localName) ? cur.activeDraftId === was : rec.says === was
    this.putDraft(id, draft)
    this.draftTakes.set(id, writes ? state : { ...state, activeDraftId: cur.activeDraftId })
    if (writes) this.openThere(id, draft.id)
    this.updateRecord(id, (rec) => ({ ...rec }))
    this.here(`${rec.localName} v${own.number} was ${held.rendered.has(was) && !asked ? "rendered" : "deleted"} in another window. What you typed is in a new draft, v${draft.number}.`, undefined, rec.localName)
  }

  /** Whether `error` says that draft `to` isn't there: then what was meant for it is a new one. */
  private isGone(id: NodeId, to: string | null, error: unknown, asked?: DraftTake | null): boolean {
    if (to === null || !isDraftUnknown(error)) return false
    this.keepAsNew(id, to, asked ?? undefined)
    return true
  }

  /** What take `take` of box `name` was asked with, model and all, as it was typed, while it's on its way. */
  sentTake(name: string, take: string): DraftTake | undefined {
    const rec = this.get(name)
    if (!rec) return undefined
    const of = takingOf(rec).find((held) => held.id === take)?.draft
    const said = of ? this.draftsHeld.get(rec.id)?.heard.find((draft) => draft.id === of) : undefined
    return this.askedWith.get(take)?.draft ?? (said && draftOfSaid(said))
  }

  /** A draft whose take was canceled or never came is there again; where the box still says its words, it's open again as it was. */
  private settleDrafts(id: NodeId) {
    const rec = this.getById(id)
    if (!rec?.asset) return
    let back: DraftTake | undefined
    for (const [take, asked] of this.askedWith) {
      if (asked.box !== id || this.isGoing(rec, take)) continue
      this.askedWith.delete(take)
      if (!rec.asset.prefixes?.some((version) => version.id === take)) back = asked.draft
    }
    if (this.draftsHeld.has(id) || rec.asset.drafts) this.takeDrafts(id)
    if (back && this.inPlace?.name === rec.localName && !watched(rec) && rec.ui.viewed === undefined && !rec.ui.hereWords && asksSame(back, this.liveSeedFor(rec))) this.openDraft(rec.localName)
  }

  /** A draft as it's here, whole, to Calcifer: one that's new, or that a rename changed. By its id alone: it's deleted. `active`: it's what the box
   *  says, so what's typed there is saved first. Else the box would say it's open with the words from before, and those would show and be typed on. */
  private putDraft(id: NodeId, draft: DraftTake | string, active = false): Promise<boolean> {
    const to = typeof draft === "string" ? draft : draft.id
    const held = this.heldDrafts(id)
    const name = () => this.getById(id)?.localName ?? ""
    if (active) void this.save(name())
    this.owe(id, to)
    if (typeof draft === "string") held.deleted.add(to)
    const sent = new Promise<boolean>((ended) => {
      this.act<Drafts>(id, {
        send: (served, { once }) => this.client.putDraft(this.projectId!, served, to, typeof draft === "string" ? null : this.sayableDraft(id, asKept(draft, active)), { once }),
        done: (drafts, at) => {
          this.answered(id, to, { drafts }, at)
          ended(true)
        },
        refused: (error) => {
          this.answered(id, to)
          if (this.getById(id)) this.here(typeof draft === "string" ? `Couldn't delete a draft of ${name()}` : `Couldn't save a draft of ${name()}`, error, name(), typeof draft === "string" ? undefined : copyOf(draft.fields))
          ended(false)
        },
        gone: () => {
          this.answered(id, to)
          ended(true)
        },
      })
    })
    const late = typeof draft === "string" ? [] : Object.keys(draft.fields).filter((field) => this.comingIn(draft.fields[field], id).length)
    if (late.length) this.sayLater(id, to, late)
    return sent
  }

  /** What draft `to` says in `fields`, said again once each box or take it names there is at Calcifer. */
  private sayLater(id: NodeId, to: string, fields: string[]) {
    const saysNow = () => this.draftTakes.get(id)?.drafts.find((draft) => draft.id === to)?.fields
    for (const thing of new Set(this.comingIn(fields.map((field) => saysNow()?.[field]), id))) {
      this.owe(id, to)
      this.act<DraftPatched | null>(id, {
        changes: [],
        after: [id, thing],
        send: async (served, write) => {
          const now = saysNow()
          if (!now) return null
          return this.client.patchDraft(this.projectId!, served, to, { fields: Object.fromEntries(fields.map((field) => [field, this.sayable(id, now[field] ?? null)])) as DraftPatch["fields"] }, write)
        },
        done: (answer, at) => this.answered(id, to, answer, at),
        refused: () => this.answered(id, to),
        gone: () => this.answered(id, to),
      })
    }
  }

  /** The box says draft `to` from now, in every window that nobody writes another one in. */
  private openThere(id: NodeId, to: string, edit?: string) {
    this.owe(id, to)
    this.act<DraftPatched>(id, {
      send: (served, write) => this.client.patchDraft(this.projectId!, served, to, { active: true }, write),
      edit,
      done: (answer, at) => {
        if (edit && answer.etag === answer.was) this.history.unmade(edit)
        this.answered(id, to, answer, at)
        this.readAfter([id])
      },
      refused: (error) => {
        this.answered(id, to)
        if (edit) this.history.unmade(edit)
        const rec = this.getById(id)
        if (rec && !this.isGone(id, to, error)) this.here(`Couldn't open v${this.draftTakes.get(id)?.drafts.find((draft) => draft.id === to)?.number ?? ""} of ${rec.localName}`, error, rec.localName)
      },
      gone: () => this.answered(id, to),
    })
  }

  /** Draft `next.activeDraftId` is written in here from now. What was typed in the one before goes to that one. */
  private switchTo(id: NodeId, next: NodeDraftState, { write = true } = {}) {
    const rec = this.getById(id)
    const to = next.drafts.find((draft) => draft.id === next.activeDraftId)
    if (!rec || !to) return
    const key = rec.localName
    this.syncActiveDraftFromLive(id)
    void this.save(key)
    const was = this.draftTakes.get(id)?.activeDraftId
    const own = new Map((this.draftTakes.get(id)?.drafts ?? []).map((draft) => [draft.id, draft]))
    const edit = this.stepNode(key, `Switched ${key} draft`)
    this.switched.set(edit, { id, from: rec.says ?? null, to: to.id })
    // Its own words are the ones just typed, not those of when the list was read.
    this.draftTakes.set(id, { ...next, drafts: next.drafts.map((draft) => own.get(draft.id) ?? draft) })
    const held = this.heldDrafts(id)
    const known = (draft: string) => held.owed.has(draft) || held.heard.some(({ id }) => id === draft)
    // The one before may have been the box's only one: Calcifer has its words as the box's alone, and is told that they're this draft's.
    const before = own.get(was ?? "")
    if (before && !known(before.id)) void this.putDraft(id, before, true)
    // Words of the box that no draft has are this one's, if it says the same: they'd become another one as it's opened.
    const boxs = !before && !rec.says && saysSame(to, { ...to, ...snapshotOf(this.liveSeedFor(rec)) })
    if (!known(to.id)) void this.putDraft(id, to, boxs)
    this.openThere(id, to.id, edit)
    if (write && this.inPlace?.name === key) this.ports.focusFit?.()
    if (write) this.focusing = key
    this.updateRecord(id, (cur) => (write ? { ...cur, render: clearWatchOverlay(cur.render), ui: { ...cur.ui, hereWords: true } } : { ...cur }))
    this.reshape(key)
  }

  /** What an earlier build kept of this project's drafts in the browser goes into the project, and out of the browser once it's there. */
  private async takeOverDrafts() {
    const project = this.projectId
    const stored = Object.entries(loadProjectDraftTakes(project))
    const left: { name: string; words: string }[] = []
    const kept = stored.map(async ([name, state]) => {
      const rec = this.get(name)
      // Its card isn't laid out yet: the next time, then.
      if (!rec && this.state?.assets.some((asset) => asset.name === name)) return [false]
      if (!rec?.asset || !canDraftNewTake(rec.asset)) {
        left.push(...state.drafts.map(({ number, fields }) => ({ name, words: [`${name} v${number}`, copyOf(fields)].join("\n") })))
        return []
      }
      const cur = this.draftTakes.get(rec.id) ?? EMPTY_NODE_DRAFTS
      const more = state.drafts.filter((draft) => !cur.drafts.some((has) => has.id === draft.id))
      const drafts = [...cur.drafts, ...more].sort((a, b) => b.createdAt - a.createdAt || b.number - a.number)
      this.draftTakes.set(rec.id, { ...cur, drafts, nextNumber: drafts.reduce((max, draft) => Math.max(max, draft.number), 0) + 1 })
      const sent = more.map((draft) => this.putDraft(rec.id, draft))
      this.notify(rec.localName)
      return Promise.all(sent)
    })
    if (!(await Promise.all(kept)).flat().every(Boolean)) return
    forgetProjectDraftTakes(project)
    if (!left.length) return
    const [drafts, it, are] = left.length === 1 ? ["1 draft", "it", "is"] : [`${left.length} drafts`, "them", "are"]
    const boxes = [...new Set(left.map(({ name }) => name))].join(", ")
    this.here(`${drafts} kept in this browser couldn't move into the project, as no box there can hold ${it}, and ${are} gone: ${boxes}. Their words can be copied here.`, undefined, undefined, left.map(({ words }) => words).join("\n\n"))
  }

  draftStateOf(name: string): NodeDraftState {
    const id = this.byLocalName.get(name)
    if (!id) return EMPTY_NODE_DRAFTS
    return this.draftTakes.get(id) ?? EMPTY_NODE_DRAFTS
  }

  draftTakesOf(name: string): readonly DraftTake[] {
    return this.draftStateOf(name).drafts
  }

  activeDraftIdOf(name: string): string | null {
    return this.draftStateOf(name).activeDraftId
  }

  activeDraftOf(name: string): DraftTake | null {
    const held = this.draftStateOf(name)
    if (!held.activeDraftId) return null
    return held.drafts.find((draft) => draft.id === held.activeDraftId) ?? null
  }

  draftTakeById(name: string, draftId: string): DraftTake | null {
    const id = this.byLocalName.get(name)
    if (!id) return null
    return this.draftTakes.get(id)?.drafts.find((draft) => draft.id === draftId) ?? null
  }

  isEditingDraft(name: string): boolean {
    const rec = this.get(name)
    return Boolean(rec?.ui.hereWords && !watched(rec) && !rec.asset?.timeline)
  }

  /** Whether box `name` shows another draft here than the one it says: what Calcifer does with the box's words isn't for these. */
  writesAside(name: string): boolean {
    const rec = this.get(name)
    const open = this.openIn(rec)
    return open !== null && !this.draftsHeld.get(rec!.id)?.heard.some((draft) => draft.id === open && draft.active)
  }

  private liveSeedFor(rec: NodeRecord): DraftSeed {
    return {
      tool: rec.asset?.tool ?? null,
      fields: snapshotDraftFields(valuesOf(rec)),
    }
  }

  private orderedRailFor(rec: NodeRecord) {
    return projectNodeTakes(rec, this.draftTakes.get(rec.id)?.drafts ?? []).items
  }

  /** A sent draft's number too: it's that draft's again if its take is canceled. */
  private highestTakeNumberOf(rec: NodeRecord): number {
    const asked = [...this.askedWith.values()].flatMap(({ box, draft }) => (box === rec.id ? [draft.number] : []))
    return Math.max(projectNodeTakes(rec).highestNumber, ...asked)
  }

  /** The draft that its words are written in from now: the one the box says, or one that says the same. With none, what it says is a new one. */
  private ensureDraftForId(id: NodeId): DraftTake | null {
    const rec = this.getById(id)
    if (!rec?.asset || !canDraftNewTake(rec.asset)) return null
    const cur = this.draftTakes.get(id) ?? EMPTY_NODE_DRAFTS
    const ensured = ensureActiveDraft(cur, this.liveSeedFor(rec), undefined, undefined, this.highestTakeNumberOf(rec))
    if (ensured.state === cur) return ensured.draft
    if (!ensured.created) this.openThere(id, ensured.draft.id)
    // Active as it's put: the box says these words already, or will by then.
    else if (this.hasTakes(rec)) void this.putDraft(id, ensured.draft, true)
    this.draftTakes.set(id, ensured.state)
    this.updateRecord(id, (cur) => ({ ...cur }))
    return ensured.draft
  }

  ensureDraftForLive(name: string): DraftTake | null {
    const id = this.byLocalName.get(name)
    return id ? this.ensureDraftForId(id) : null
  }

  /** The draft that's written in here says what's shown. */
  private syncActiveDraftFromLive(id: NodeId): DraftTake | null {
    const rec = this.getById(id)
    if (!rec?.asset || !canDraftNewTake(rec.asset)) return null
    if (!rec.ui.hereWords || watched(rec)) return null
    const cur = this.draftTakes.get(id)
    if (!cur?.activeDraftId) return null
    const updated = updateDraftTake(cur, cur.activeDraftId, this.liveSeedFor(rec))
    if (updated !== cur) this.draftTakes.set(id, updated)
    return updated.drafts.find((draft) => draft.id === updated.activeDraftId) ?? null
  }

  snapshotActiveDraft(name: string) {
    const id = this.byLocalName.get(name)
    if (id) this.syncActiveDraftFromLive(id)
  }

  private fetchVersionInputs(
    id: NodeId,
  ): Promise<Map<number, { made_by?: string | null; fields?: Record<string, unknown> | null }>> {
    const rec = this.getById(id)
    const asset = rec?.asset
    const versionsCount = asset?.versions ?? asset?.prefixes?.length ?? 0
    const cached = this.versionInputsCache.get(id)
    if (cached && cached.versionsCount === versionsCount) {
      return Promise.resolve(cached.byNumber)
    }
    const existing = this.versionFetchInFlight.get(id)
    if (existing) return existing
    const projectId = this.projectId
    if (!rec?.serverName || !asset || !projectId) return Promise.resolve(new Map())
    const served = rec.serverName
    const task = this.client
      .asset(projectId, served)
      .then((detail) => {
        const byNumber = new Map<number, { made_by?: string | null; fields?: Record<string, unknown> | null }>()
        // Another tool's take says nothing of what the box makes.
        const apart = new Set(asset.prefixes?.filter((take) => take.with).map((take) => take.number))
        for (const version of detail.versions ?? []) {
          if (!apart.has(version.number)) byNumber.set(version.number, { made_by: version.made_by, fields: version.fields })
        }
        if (this.active && this.getById(id)) {
          this.versionInputsCache.set(id, { versionsCount, byNumber })
        }
        return byNumber
      })
      .catch(() => new Map<number, { made_by?: string | null; fields?: Record<string, unknown> | null }>())
      .finally(() => {
        if (this.versionFetchInFlight.get(id) === task) this.versionFetchInFlight.delete(id)
      })
    this.versionFetchInFlight.set(id, task)
    return task
  }

  prefetchVersionInputs(name: string) {
    const rec = this.get(name)
    if (!rec?.asset?.prefixes?.length || !this.projectId) return
    void this.fetchVersionInputs(rec.id)
  }

  /**
   * Creates a new independent draft take slot (`+ New Take`, cl-1406 / Owner decision 2026-12-18)
   * assigned the next unified `vN` take number and cloning the newest / top-most take directly
   * beneath `+ New Take` in the takes rail (never whichever older take the user happened to inspect),
   * prepends it to the draft list, and selects it.
   */
  async newDraftTake(name: string): Promise<DraftTake | null> {
    const rec = this.get(name)
    const asset = rec?.asset
    if (!rec || !asset || !canDraftNewTake(asset)) return null
    const id = rec.id
    const watch = watched(rec)
    const onDraft = Boolean(rec.ui.hereWords) && !watch

    if (onDraft) {
      this.ensureDraftForId(id)
      this.syncActiveDraftFromLive(id)
    }

    const refreshed = this.getById(id)
    if (!refreshed?.asset || !canDraftNewTake(refreshed.asset)) return null
    const rail = this.orderedRailFor(refreshed)
    const topItem = rail[0]
    const curStateBefore = this.draftTakes.get(id) ?? EMPTY_NODE_DRAFTS

    if (topItem?.kind === "draft") {
      const topDraft = topItem.draft
      const source: DraftSeed = { tool: topDraft.tool, fields: topDraft.fields }
      const created = createDraftTake(curStateBefore, source, undefined, undefined, this.highestTakeNumberOf(refreshed))
      this.switchTo(id, created.state)
      return created.draft
    }

    let source: DraftSeed = this.liveSeedFor(refreshed)
    if (topItem?.kind === "version") {
      const byNumber = await this.fetchVersionInputs(id)
      if (!this.active) return null
      const latest = this.getById(id)
      if (!latest?.asset || !canDraftNewTake(latest.asset)) return null
      source = resolveInheritedVersionState(
        byNumber.get(topItem.number),
        this.liveSeedFor(latest),
        this.tools.get(),
      )
    }

    const latest = this.getById(id)
    if (!latest?.asset || !canDraftNewTake(latest.asset)) return null
    const created = createDraftTake(this.draftTakes.get(id) ?? EMPTY_NODE_DRAFTS, source, undefined, undefined, this.highestTakeNumberOf(latest))
    this.switchTo(id, created.state)
    return created.draft
  }

  /** Switches Focus to an existing draft take slot, snapshotting any outgoing draft edits first. */
  selectDraftTake(name: string, draftId: string) {
    const rec = this.get(name)
    const asset = rec?.asset
    if (!rec || !asset || !canDraftNewTake(asset)) return
    const id = rec.id
    const key = rec.localName
    const curState = this.draftTakes.get(id)
    if (!curState) return
    const target = curState.drafts.find((draft) => draft.id === draftId)
    if (!target) return
    const onDraft = Boolean(rec.ui.hereWords) && !watched(rec)
    if (onDraft && curState.activeDraftId === draftId) {
      this.focusing = key
      return
    }
    this.switchTo(id, selectDraftInState(curState, draftId))
  }

  /** Discards a draft take slot cleanly, switching to the next draft or newest rendered take if active. */
  discardDraftTake(name: string, draftId: string) {
    const rec = this.get(name)
    const asset = rec?.asset
    if (!rec || !asset) return
    const id = rec.id
    const key = rec.localName
    const curState = this.draftTakes.get(id)
    if (!curState || !curState.drafts.some((draft) => draft.id === draftId)) return

    if (curState.drafts.length <= 1 && !this.hasTakes(rec)) return

    const onDraft = Boolean(rec.ui.hereWords) && !watched(rec)
    const result = removeDraftTake(curState, draftId)
    // What's typed in it goes with it.
    if (result.wasActive && onDraft) for (const field of Object.keys(draftsOf(rec) ?? {})) if (!BOX_LEVEL_FIELDS.has(field)) this.applyOverlayEvent(id, { type: "user_discard_draft", field })
    if (result.nextDraft) this.switchTo(id, result.state, { write: onDraft })
    else {
      if (result.state.drafts.length) this.draftTakes.set(id, result.state)
      else this.draftTakes.delete(id)
      // None is left: the newest take shows.
      this.updateRecord(id, (cur) => (result.wasActive && onDraft ? { ...cur, render: clearWatchOverlay(cur.render), ui: { ...cur.ui, hereWords: undefined, viewed: undefined } } : { ...cur }))
      this.keepWords(id)
    }
    void this.putDraft(id, draftId)
    this.notify(key)
  }

  openDraft(name: string) {
    const rec = this.get(name)
    if (!rec?.asset?.tool) return
    if (canDraftNewTake(rec.asset)) {
      this.ensureDraftForId(rec.id)
    }
    if (this.inPlace?.name === rec.localName) this.ports.focusFit?.()
    this.focusing = rec.localName
    this.updateRecord(rec.id, (cur) => ({
      ...cur,
      render: clearWatchOverlay(cur.render),
      ui: {
        ...cur.ui,
        hereWords: true,
      },
    }))
  }

  editFrom(name: string, number: number) {
    const rec = this.get(name)
    const asset = rec?.asset
    if (!rec || !asset?.tool) return
    const { field, slot } = this.selfOf(asset)
    const held = this.valueOf(rec.localName, field)
    const words = typeof held === "string" ? held : ""
    let next: string
    if (slot) {
      next = `<${SELF}.${number}>`
    } else {
      const hasEditTarget = this.editTargetOf(rec.localName) != null
      const editMention = `<edit:${SELF}.${number}>`
      // Typed by its own name it's the box itself too, whichever way that's spelled.
      const own = mentionsIn(words).filter((mention) => [SELF, nameKey(rec.localName)].includes(nameKey(baseOf(mention).replace(/\.\d+$/, ""))))
      const edits = own.find(isEditMention)
      const plain = own.find((mention) => mentionRoleOf(mention).kind === "reference")
      const said = (mention: string, now: string) => (words.trim() === `<${mention}>` ? `${now} ` : words.replace(`<${mention}>`, now))
      const freshSelf = hasEditTarget ? `<${SELF}.${number}>` : editMention
      if (!words.trim()) {
        next = `${freshSelf} `
      } else if (edits) {
        next = said(edits, editMention)
      } else if (plain) {
        next = said(plain, freshSelf)
      } else {
        next = `${freshSelf} ${words}`
      }
    }
    if (next !== words) this.setDraft(rec.localName, field, next)
    // It's changed itself, and not gone on from.
    if (this.valueOf(rec.localName, "pickup") != null) this.setDraft(rec.localName, "pickup", null)
    this.openDraft(rec.localName)
    this.syncActiveDraftFromLive(rec.id)
  }

  mentionsOf(rec: NodeRecord): string[] {
    if (!rec.asset?.tool) return []
    const fields = fieldsOf(rec.asset, this.tools.get())
    // Enhanced may contain model labels that happen to be real asset names.
    // Resolve media in the original field order, including version and role prefixes.
    return fields.flatMap((field) => textsIn(valueIn(rec, field.field)).flatMap(mentionsIn))
  }

  editTargetOf(name: string): string | null {
    const rec = this.get(name)
    if (!rec) return null
    return this.mentionsOf(rec).find(isEditMention) ?? null
  }

  editTargetImage(
    name: string,
  ): { targetName: string; version?: number; sha256: string; width: number; height: number } | null {
    return this.get(name)?.asset?.tool ? this.pictureOf(name, this.editTargetOf(name)) : null
  }

  /** The picture that fills the frame of a tool that asks for nothing else, Upscale or Remove background: the frame takes its shape. */
  pictureInFrame(name: string) {
    const fields = this.toolFieldsOf(name)
    if (mainText(fields) || fields.some((field) => field.type === "shape")) return null
    const slot = fields.find((field) => field.type === "slot" && !field.hidden)
    const said = slot && this.valueOf(name, slot.field)
    return typeof said === "string" ? this.pictureOf(name, mentionsIn(said)[0] ?? null) : null
  }

  /** What a video's words edit: its first frame lies pale behind them. */
  editedVideo(name: string) {
    return this.get(name)?.asset?.tool ? this.pictureOf(name, this.editTargetOf(name), "video") : null
  }

  private pictureOf(name: string, mention: string | null, kind: "image" | "video" = "image") {
    const rec = this.get(name)
    if (!rec || !mention) return null
    const read = this.mentionOf(mention, rec.localName)
    const of = read ? this.get(read.name) : undefined
    if (!of?.asset || of.asset.kind !== kind) return null
    const file =
      read?.number !== undefined
        ? of.asset.prefixes?.find((held) => held.number === read.number)?.main
        : selectedOf(of)
    if (!file || file.absent || file.field !== kind || !file.width || !file.height) return null
    const version = read?.number ?? of.asset.prefixes?.find((held) => held.main?.sha256 === file.sha256)?.number
    return { targetName: of.localName, version, sha256: file.sha256, width: file.width, height: file.height }
  }

  toolFieldsOf(name: string): BoxField[] {
    const asset = this.get(name)?.asset
    if (!asset?.tool) return []
    return lookupTool(this.tools.get(), asset.tool, asset.kind)?.fields ?? []
  }

  slotTargetsOf(name: string): Map<string, string> {
    const rec = this.get(name)
    const bound = new Map<string, string>()
    if (!rec?.asset?.tool) return bound
    const slots = toolSlotsOf(this.toolFieldsOf(name))
    for (const slot of slots) {
      if (slot.multiple) continue
      const key = slotFieldKey(slot.field)
      const val = valueIn(rec, slot.field)
      if (typeof val === "string" && val.trim()) {
        bound.set(key, mentionsIn(val)[0] ?? val.trim())
      }
    }
    const plate = slots.find(isEditPlate)
    for (const mention of this.mentionsOf(rec)) {
      const role = mentionRoleOf(mention)
      if (role.kind === "slot" && !bound.has(role.key)) bound.set(role.key, mention)
      if (plate && role.kind === "edit" && !bound.has(plate.field) && this.kindOf(mention, name) === "video") {
        bound.set(plate.field, mention)
      }
    }
    return bound
  }

  private promptOf(tool: string, kind?: string): string {
    return mainText(lookupTool(this.tools.get(), tool, kind)?.fields ?? [])?.field ?? "prompt"
  }

  private selfOf(asset: Asset): { field: string; slot: boolean } {
    const tool = lookupTool(this.tools.get(), asset.tool, asset.kind)
    const read = tool ? readsFrom(tool, asset.kind) : undefined
    return read?.type === "slot" ? { field: read.field, slot: true } : { field: this.promptOf(asset.tool ?? "", asset.kind), slot: false }
  }

  private readersOf(localName: string): NodeId[] {
    const out: NodeId[] = []
    for (const rec of this.activeRecords()) {
      if (rec.localName !== localName && this.mentionsOf(rec).some((m) => this.mentionOf(m, rec.localName)?.name === localName)) {
        out.push(rec.id)
      }
    }
    return out
  }

  takenBesides(name: string): string[] {
    const out: string[] = [this.assistantName.get()]
    for (const rec of this.activeRecords()) {
      if (rec.localName !== name) out.push(rec.localName)
    }
    return out
  }

  // ─── Geometry & Pose ──────────────────────────────────────────────────────

  private positionById(id: NodeId): Card | null {
    const rec = this.getById(id)
    if (!rec) return null
    return { ...cardOfPose(rec.pose) }
  }

  position(name: string): Card | null {
    const id = this.byLocalName.get(name)
    if (id) return this.positionById(id)
    const row = this.serverRows?.get(name)
    return row ? { ...row } : null
  }

  private withMeta(
    base: { x: number; y: number; w?: number | null },
    meta?: Partial<Pick<Card, "collapsed">> | null,
  ): Card {
    const collapsed = Boolean(meta?.collapsed)
    return {
      x: base.x,
      y: base.y,
      ...(base.w != null ? { w: base.w } : {}),
      ...(collapsed ? { collapsed: true } : {}),
    }
  }

  private syncPoseCard(id: NodeId, row: Card, updateSyncedOnly = false): Card | null {
    const rec = this.getById(id)
    if (!rec) return null
    const cur = cardOfPose(rec.pose)
    const w = row.w ?? cur.w ?? widthFor(rec)
    const collapsed = Boolean(row.collapsed && (!rec.asset || rec.asset.kind === "text"))
    const canonical: Card = {
      x: row.x,
      y: row.y,
      w,
      ...(collapsed ? { collapsed: true } : {}),
    }
    const nextPose: PoseOverlay =
      updateSyncedOnly && rec.pose.kind === "moving"
        ? { ...rec.pose, target: canonical }
        : rec.pose.kind === "dragging"
          ? { ...rec.pose, current: canonical }
          : rec.pose.kind === "moving"
            ? { ...rec.pose, target: canonical }
            : { kind: "synced", card: canonical }

    const uiChanged = Boolean(rec.ui.collapsed) !== collapsed
    const nextRecord: NodeRecord = {
      ...rec,
      pose: nextPose,
      ui: uiChanged
        ? { ...rec.ui, collapsed: collapsed || undefined }
        : rec.ui,
    }
    this.commitRecord(nextRecord)
    if (uiChanged) this.notify(nextRecord.localName)
    return canonical
  }

  poseOf(name: string): Box | null {
    const rec = this.get(name)
    if (!rec) return null
    const row = cardOfPose(rec.pose)
    const w = row.w ?? widthFor(rec)
    const at = isPoseDragging(rec.pose) ? this.viewport?.getNode(rec.id)?.position : undefined
    return { x: at?.x ?? row.x, y: at?.y ?? row.y, w, h: heightFor(rec, w) }
  }

  private draggedRow(node: ElementNode): Card {
    const rec = this.get(node.data.name)
    const row = rec ? cardOfPose(rec.pose) : null
    const w = row?.w ?? this.poseOf(node.data.name)?.w ?? CARD_WIDTH
    const h = node.bounds.h > 0 ? node.bounds.h : rec ? heightFor(rec, w) : undefined
    const bounded = clampCardBox({ x: Math.round(node.position.x), y: Math.round(node.position.y), w }, h)
    return this.withMeta(bounded, row)
  }

  private paintPose(id: NodeId) {
    const rec = this.getById(id)
    if (!rec) return
    const pose = this.poseOf(rec.localName)
    if (!pose) return
    const drawn = bodyBox(rec, pose)
    this.viewport?.updateNode(id, (queued) => ({
      data: { ...queued.data, width: pose.w },
      position: { x: pose.x, y: pose.y },
      bounds: drawn,
    }))
  }

  runName(number: number): string {
    const key = this.state?.key
    return key ? `${key}-${number}` : this.runs.get(number)?.name || String(number)
  }

  // ─── From Calcifer (SSE / Queries) ────────────────────────────────────────

  applyState(state: Project) {
    if (this.retired) return
    this.state = state
    const ahead = state.board?.ahead ?? []
    if (ahead.length || this.ahead.get().size) this.ahead.set(new Map(ahead.map((row) => [row.run, row])))
    if (this.serverRows && this.viewport) this.reconcile()
  }

  applyCanvas(cards: Record<string, Card>, began = 0, seq?: number) {
    if (this.retired) return
    this.heard(seq)
    if (cards === this.cardsRead) return
    this.cardsRead = cards
    const first = !this.serverRows
    const rows = new Map(Object.entries(cards).map(([name, card]) => [name, card]))
    this.serverRows = rows
    if (first) {
      if (this.state && this.viewport) this.reconcile()
      return
    }
    for (const rec of this.activeRecords()) {
      const incoming = this.incomingCardFor(rec, rows)
      const { pose, applyCard } = reconcilePoseFromCanvas(rec.pose, incoming, began)
      if (pose !== rec.pose || incoming !== rec.serverCard) {
        this.commitRecord({ ...rec, serverCard: incoming ?? rec.serverCard, pose })
      }
      if (applyCard) this.applyRowById(rec.id, applyCard)
    }
  }

  private incomingCardFor(rec: NodeRecord, rows: Map<string, Card>): Card | undefined {
    if (rec.overlay.kind === "renaming") {
      // Once another local node reuses `fromServerName`, never steal its row onto `rec`.
      if (this.byLocalName.has(rec.overlay.fromServerName)) {
        return rows.get(rec.localName)
      }
      return rows.get(rec.overlay.fromServerName) ?? rows.get(rec.localName)
    }
    return rows.get(rec.serverName ?? rec.localName) ?? rows.get(rec.localName)
  }

  heard(seq?: number) {
    if (seq !== undefined && seq > this.canvasSeq) this.canvasSeq = seq
  }

  applyRows(cards: Record<string, Card | null>, seq?: number) {
    if (this.retired) return
    this.heard(seq)
    if (!this.serverRows) return
    for (const [served, row] of Object.entries(cards)) {
      const target = this.recordForCanvasRowEvent(served)
      if (!target) {
        if (row) this.serverRows.set(served, row)
        else this.serverRows.delete(served)
        continue
      }
      if (row) {
        this.serverRows.set(target.localName, row)
        const { pose, applyCard, masked } = reconcilePoseFromRow(target.pose, row, seq)
        this.commitRecord({ ...target, serverCard: row, pose })
        if (applyCard) {
          this.applyRowById(target.id, applyCard)
          this.unsettle(target.id, "placed")
        } else if (!masked && pose !== target.pose) {
          this.paintPose(target.id)
        }
      } else {
        // Stale delete row event `{ image_3: null }` from an earlier rename must not drop a pending creating node reusing `served`.
        if (target.overlay.kind === "creating" && target.localName === served) continue
        this.serverRows.delete(served)
      }
    }
  }

  private recordForCanvasRowEvent(served: string): NodeRecord | undefined {
    // 1. Direct active local node match (e.g. a brand-new box reusing an old name!)
    const byLocal = this.activeRecordByName(served)
    if (byLocal) {
      // If `byLocal` is still mid-rename to `served` and hasn't acked yet, ignore unacked `to` rows unless another node reused `from`.
      if (byLocal.overlay.kind === "renaming" && byLocal.overlay.stage !== "acked" && byLocal.overlay.draftName === served && byLocal.serverName !== served) {
        return undefined
      }
      return byLocal
    }
    // 2. Active node whose serverName or renaming.fromServerName matches `served`.
    const byServer = this.activeRecordByServerName(served)
    if (byServer) return byServer
    for (const rec of this.activeRecords()) {
      if (rec.overlay.kind === "renaming" && rec.overlay.fromServerName === served) return rec
    }
    return undefined
  }

  private applyRowById(id: NodeId, row: Card) {
    const rec = this.getById(id)
    if (!rec || isPoseDragging(rec.pose)) return
    const wasCollapsed = Boolean(rec.ui.collapsed)
    this.syncPoseCard(id, row)
    this.paintPose(id)
    if (row.w || wasCollapsed !== Boolean(row.collapsed)) this.reshape(rec.localName, true)
  }

  fellBehind() {
    for (const rec of this.activeRecords()) {
      const cleared = clearAckedPoseMask(rec.pose)
      if (cleared !== rec.pose) this.commitRecord({ ...rec, pose: cleared })
    }
    this.asked.clear()
  }

  addTools(tools: Tool[]) {
    if (this.retired) return
    const known = this.tools.get()
    const fresh = tools.filter((tool) => JSON.stringify(known.get(tool.id)) !== JSON.stringify(tool))
    if (!fresh.length) return
    this.tools.set(new Map([...known, ...fresh.map((tool): [string, Tool] => [tool.id, tool])]))
    this.followAll()
  }

  applyRun(run: Run) {
    if (this.retired) return
    if (!this.projectId || run.project_id !== this.projectId) return
    const prev = this.runs.get(run.number)
    const next = newerRun(prev, run)
    if (next === prev) return
    const ownerId = this.owners.get(next.number) ?? this.byRun.get(next.number)?.values().next().value
    if (!ownerId) {
      // Prune settled unowned runs so `runs` does not grow without bound over long sessions (cl-1399 WL-8).
      if (settled(next)) this.runs.delete(next.number)
      else this.runs.set(next.number, next)
      return
    }
    this.runs.set(next.number, next)
    const rec = this.getById(ownerId)
    if (!rec) return

    const res = reconcileRenderFromRun(rec.render, next, {
      making: rec.asset?.making ?? [],
      watchedRun: watched(rec)?.run,
      shownAbsent: Boolean(shownOf(rec)?.absent),
      currentRunNumber: rec.run?.number,
    })
    if (res.render !== rec.render || res.updateRun) {
      this.updateRecord(ownerId, (cur) => ({
        ...cur,
        render: res.render,
        ...(res.updateRun ? { run: res.nextRun } : {}),
      }))
    }
    if (settled(next) && !this.owners.has(next.number) && !this.byRun.has(next.number)) {
      this.runs.delete(next.number)
    }
  }

  private buildSnapshot(state: Project): ProjectSnapshot {
    const entities = state.entities ?? []
    const assetsByName = new Map(state.assets.map((a) => [a.name, a]))
    const entitiesByName = new Map(entities.map((e) => [e.name, e]))
    const presentNames = new Set([...assetsByName.keys(), ...entitiesByName.keys()])
    const queued = new Set([
      ...(state.queue ?? []).filter((item) => !item.running).map((item) => item.name),
      ...state.assets.filter((asset) => asset.takes?.some((take) => take.queued)).map((asset) => asset.name),
    ])
    const noRoom = new Map((state.queue ?? []).flatMap((item) => (item.no_room ? [[item.name, item.no_room] as const] : [])))
    const rewriting = new Set((state.queue ?? []).filter((item) => item.rewriting).map((item) => item.name))
    const fetching = new Map((state.queue ?? []).flatMap((item) => (item.fetching ? [[item.name, item.fetching] as const] : [])))
    const noMachine = new Map((state.queue ?? []).flatMap((item) => (item.no_machine ? [[item.name, item.no_machine] as const] : [])))
    const asks = new Map((state.queue ?? []).flatMap((item) => (item.asks ? [[item.name, item.asks] as const] : [])))
    const warnings = warningsOf(state).byElement
    const standing = new Map(state.assets.map((asset) => [asset.name, asset.failure ? ("failed" as const) : asset.standing]))
    const entityLinked = new Map(entities.map((entity) => [entity.name, worst(linksOf(entity).map((n) => standing.get(n)))]))
    return {
      assets: state.assets,
      entities,
      assetsByName,
      entitiesByName,
      presentNames,
      queued,
      noRoom,
      noMachine,
      asks,
      rewriting,
      fetching,
      warnings,
      entityLinked,
      seqAt: (name) => seqAt(state, name),
      headsOf: (name) => this.headsOf(name),
    }
  }

  /** Detects an external writer's rename when a new server asset sits on the exact spot of a vanished idle or writing box. */
  private detectExternalRenames(snapshot: ProjectSnapshot, rows: Map<string, Card>) {
    for (const asset of snapshot.assets) {
      const row = rows.get(asset.name)
      if (this.byLocalName.has(asset.name) || this.byServerName.has(asset.name) || !row) continue
      const match = [...this.activeRecords()].find(
        (rec) =>
          (rec.overlay.kind === "idle" || rec.overlay.kind === "writing") &&
          !snapshot.presentNames.has(rec.localName) &&
          samePlace(cardOfPose(rec.pose), row),
      )
      if (match) this.renameLocalRecord(match.id, asset.name, false)
    }
  }

  private reconcile() {
    if (!this.drawn.get() && typeof requestAnimationFrame === "function") {
      requestAnimationFrame(() => setTimeout(() => this.drawn.set(true)))
    }
    const state = this.state!
    const rows = this.serverRows!
    const snapshot = this.buildSnapshot(state)
    const wasSeen = this.seen
    const namesRevisionBefore = this.names.get()
    const beforeNames = new Set(this.byLocalName.keys())
    const beforeIds = new Set(this.byLocalName.values())

    this.detectExternalRenames(snapshot, rows)
    this.notifyProjectMessages(state)

    const prevRecords = new Map(this.records)
    const result = reconcileSnapshot(this.records, snapshot)

    // Recompute active run owners & ask for unknown live runs.
    this.owners.clear()
    for (const [runNumber, id] of result.activeRunOwners) {
      this.owners.set(runNumber, id)
      this.askRun(runNumber)
    }

    // Apply nextRecords & rebuild derived indexes atomically.
    const removedIds: NodeId[] = []
    for (const id of prevRecords.keys()) {
      if (!result.nextRecords.has(id)) removedIds.push(id)
    }
    for (const nextRec of result.nextRecords.values()) {
      if (nextRec !== prevRecords.get(nextRec.id)) this.commitRecord(nextRec)
    }

    // Execute pure effects emitted by transitionOverlay().
    const reconcileEffects = new Map<NodeId, Extract<OverlayEffect, { type: "reconcile_asset" }>>()
    for (const effect of result.effects) {
      if (effect.type === "reconcile_asset") reconcileEffects.set(effect.id, effect)
    }
    for (const id of removedIds) {
      const was = prevRecords.get(id)
      if (was && was.overlay.kind !== "deleting") {
        const unsaved: Record<string, unknown> = { ...sentFieldsOf(was), ...draftsOf(was) }
        const typed = [...(this.typedFrom.get(id) ?? [])].some(([field, { value }]) => field in unsaved && !same(endTrimmed(value), endTrimmed(unsaved[field])))
        if (typed && !this.retired) {
          const { localName } = was
          happened({ what: "deleted", why: `${localName} was deleted, and what you typed in it is lost`, at: { project: this.projectId ?? undefined, name: () => localName, isOpen: () => false, open: () => {} } })
        }
        this.removeRecord(id, was)
      } else this.purgeRecord(id)
    }

    // Finalize asset/entity presentation, render FSM, typedOver, failure toasts, and landing notifications.
    for (const [id, eff] of reconcileEffects) {
      this.applyReconciledAsset(id, prevRecords.get(id), eff.asset, eff.mine, eff.runTypedOver, snapshot)
    }
    for (const [id, rec] of result.nextRecords) {
      if (rec.entity) {
        const prev = prevRecords.get(id)
        if (prev && (prev.entity !== rec.entity || prev.ui.linked !== rec.ui.linked || prev.ui.warnings !== rec.ui.warnings)) {
          this.notify(rec.localName)
          this.reshape(rec.localName)
        }
      }
    }

    // Spawn genuinely fresh server assets & entities.
    const freshItems: Array<{ name: string; asset?: Asset; entity?: Entity; linked?: Standing | "failed"; queued?: boolean; noRoom?: NoRoom; noMachine?: NoMachine; asks?: Asks; rewriting?: boolean; fetching?: string; warnings?: string[] }> = [
      // One whose file has just come from here is a box of this page's, whatever Calcifer called it: the answer says which.
      ...result.freshAssets.filter((asset) => !this.arriving.has(hexOf(asset.sha256 ?? ""))).map((asset) => ({
        name: asset.name,
        asset,
        queued: snapshot.queued.has(asset.name),
        noRoom: snapshot.noRoom.get(asset.name),
        noMachine: snapshot.noMachine.get(asset.name),
        asks: snapshot.asks.get(asset.name),
        rewriting: snapshot.rewriting.has(asset.name),
        fetching: snapshot.fetching.get(asset.name),
        warnings: snapshot.warnings.get(asset.name),
      })),
      ...result.freshEntities.map((entity) => ({
        name: entity.name,
        entity,
        linked: snapshot.entityLinked.get(entity.name),
        warnings: snapshot.warnings.get(entity.name),
      })),
    ]
    if (this.seen) for (const item of freshItems) this.landings.add(item.name)
    this.addNodes(freshItems.filter((item) => rows.has(item.name) || isAssistant(item.asset)).map((item) => ({ item, row: rows.get(item.name) ?? { x: 0, y: 0 } })))
    const homeless = freshItems.filter((item) => !rows.has(item.name) && !isAssistant(item.asset))
    if (homeless.length) void this.findHomes(homeless)

    if ([...beforeIds].some((id) => !this.getById(id))) this.followAll()
    if (!this.seen) {
      this.seen = true
      this.ports.onFirstRead?.(!this.empty)
      this.separate()
      this.sendLastWords()
      void this.takeOverDrafts()
    } else {
      for (const item of freshItems) {
        const id = this.byLocalName.get(item.name)
        if (id) this.unsettle(id, "placed")
      }
    }
    // Prune settled runs that are no longer referenced by any active record (cl-1399 WL-8).
    for (const [number, run] of this.runs) {
      if (settled(run) && !this.owners.has(number) && !this.byRun.has(number)) {
        this.runs.delete(number)
      }
    }
    let namesChanged = !wasSeen || beforeNames.size !== this.byLocalName.size
    if (!namesChanged) {
      for (const name of beforeNames) {
        if (!this.byLocalName.has(name)) {
          namesChanged = true
          break
        }
      }
    }
    if (namesChanged && this.names.get() === namesRevisionBefore) {
      this.names.set(this.names.get() + 1)
    }
    const assistant = state.assets.find(isAssistant)
    this.assistantName.set(assistant?.name ?? "")
    const telling = this.telling.get()
    if (assistant && telling.some(({ take }) => heard(assistant, take))) this.telling.set(telling.filter(({ take }) => !heard(assistant, take)))
    for (const told of [...this.hearing]) told()
  }

  private notifyProjectMessages(state: Project) {
    if (!state.unsent?.length) this.unsentSaid.clear()
    for (const failure of state.unsent ?? []) {
      if (this.unsentSaid.has(failure.message)) continue
      this.unsentSaid.add(failure.message)
      if (!this.retired) happened({ what: "unsent", why: [failure.message, failure.remedy].filter(Boolean).join(" "), at: { project: this.projectId ?? undefined, name: () => "", isOpen: () => false, open: this.ports.askMachine } })
    }
    for (const job of state.board?.jobs ?? []) {
      const said = stands(job)
      if (!said || this.stoodSaid.has(job.id)) continue
      this.stoodSaid.add(job.id)
      if (this.seen) this.here(said, undefined, job.asset)
    }
  }

  private applyReconciledAsset(
    id: NodeId,
    prev: NodeRecord | undefined,
    row: Asset,
    mine: boolean,
    runTypedOver: boolean,
    snapshot: ProjectSnapshot,
  ) {
    const cur = this.getById(id)
    if (!cur || !prev) return
    const { asset } = this.shownRow(row, id, this.openIn(cur))
    for (const sha256 of [asset.sha256, ...(asset.prefixes ?? []).map((held) => held.main?.sha256)]) {
      if (sha256 && this.files.onlyInMemory(sha256)) queueMicrotask(() => this.lostFile(sha256))
    }
    const prevAsset = prev.serverAsset ?? prev.asset
    const assetChanged = prevAsset !== asset
    if (assetChanged) {
      chose(this, cur.localName, prevAsset?.chosen, asset.chosen, mine)
    }

    const latest = latestSucceededVersion(asset)
    const prevLatest = latestSucceededVersion(prevAsset)
    const latestRun =
      latest?.run != null
        ? (this.runs.get(latest.run) ?? (cur.run?.number === latest.run ? cur.run : undefined))
        : undefined
    const renderRes = reconcileRenderFromSnapshot(cur.render, asset, {
      rowSeq: Math.min(snapshot.seqAt(asset.name), this.state?.headSeq ?? this.state?.seq ?? 0),
      queued: snapshot.queued.has(asset.name),
      here: Boolean(cur.ui.here),
      madeHere: madeHere(asset.tool),
      prevAsset,
      prevRun: cur.run,
      latestRun,
      makingRun: asset.making?.length ? this.runs.get(Math.min(...asset.making)) : undefined,
    })

    // What the assistant couldn't do stands in its thread.
    if (!this.hasRead || isAssistant(asset)) {
      this.seedNotifiedFailures(id, asset)
    } else {
      let seen = this.notifiedFailedTakes.get(id)
      let notifiedPrefixFailure = false
      const failedPrefixes = (asset.prefixes ?? []).filter(
        (version): version is VersionPrefix & { failure: ErrorBody } => Boolean(version.failure),
      )
      for (const version of failedPrefixes) {
        const keys = failedTakeKeys(version)
        const alreadyNotified = seen ? keys.some((key) => seen!.has(key)) : false
        if (!seen) this.notifiedFailedTakes.set(id, (seen = new Set()))
        for (const key of keys) seen.add(key)
        if (!alreadyNotified) {
          seen.add(assetFailureKey(version.failure))
          notifiedPrefixFailure = true
          this.failed(id, cur.localName, version.failure, version)
        }
      }
      for (const version of asset.prefixes ?? []) {
        const upscale = failedUpscaleKey(version)
        if (!upscale || seen?.has(upscale)) continue
        if (!seen) this.notifiedFailedTakes.set(id, (seen = new Set()))
        seen.add(upscale)
        const { headline } = formatErrorNotice(`Couldn't upscale ${cur.localName} v${version.number}`, new ApiError(0, version.upscale_failed!.error))
        happened({ what: "failed", why: headline, at: this.placeOf(id, version.number) })
      }
      // An upscale that was on its way beside its take and is there now.
      for (const { number, upscales } of asset.prefixes ?? []) {
        const going = prevAsset?.prefixes?.find((held) => held.number === number)?.upscaling?.map((take) => take.id)
        const made = !this.retired && upscales?.find((one) => going?.includes(one.id))
        if (made) happened({ what: "done", kind: asset.kind, sha256: asset.kind === "audio" ? undefined : made.main?.sha256, at: this.placeOf(id, number) })
      }
      if (asset.failure) {
        const key = assetFailureKey(asset.failure)
        const alreadyNotified = seen?.has(key) ?? false
        const matchedJustNotified =
          notifiedPrefixFailure &&
          failedPrefixes.some((version) => version.failure.message === asset.failure!.message)
        if (!seen) this.notifiedFailedTakes.set(id, (seen = new Set()))
        seen.add(key)
        if (!alreadyNotified && !matchedJustNotified) {
          const matchingVersion = [...failedPrefixes]
            .reverse()
            .find((version) => version.failure.message === asset.failure!.message)
          this.failed(id, cur.localName, asset.failure, matchingVersion)
        }
      } else {
        this.clearAssetLevelFailures(id, asset)
      }
    }

    let nextOverlay = cur.overlay
    if (assetChanged && runTypedOver) {
      const mergedDrafts = this.typedOver(id, cur, asset)
      if (mergedDrafts !== undefined) {
        for (const [field, value] of Object.entries(mergedDrafts)) {
          nextOverlay = transitionOverlay(id, nextOverlay, {
            type: "user_draft",
            field,
            value,
            baseRev: asset.etag ?? null,
          }).overlay
        }
      }
    }

    const nextWarnings = snapshot.warnings.get(asset.name)
    const warningsChanged = (cur.ui.warnings ?? []).join("\n") !== (nextWarnings ?? []).join("\n")
    const nextAsset =
      asset === cur.serverAsset && nextOverlay === cur.overlay
        ? cur.asset
        : deriveEffectiveAsset(asset, nextOverlay, cur.localName)
    let nextViewed = renderRes.viewedChange ? renderRes.viewedChange.value : cur.ui.viewed
    // A take made since it was looked at is the newer thing to see: at once on the canvas, and in Focus once it's left.
    let nextNewer = nextViewed === cur.ui.viewed && cur.ui.newer
    if (nextViewed !== undefined && nextViewed < (latest?.number ?? 0) && (prevLatest?.number ?? 0) < (latest?.number ?? 0)) {
      if (cur.ui.here) nextNewer = true
      else nextViewed = undefined
    }
    if (
      nextViewed !== undefined &&
      ((!asset.fields?.character && nextViewed === asset.version) ||
        !nextAsset?.prefixes?.some((held) => held.number === nextViewed))
    ) {
      nextViewed = undefined
    }

    let nextHereWords = cur.ui.hereWords
    if (renderRes.clearVideoDraftMode) {
      nextHereWords = undefined
    }
    const newest = latest?.number
    if (
      assetChanged &&
      newest &&
      !prevLatest &&
      cur.ui.here &&
      nextHereWords &&
      !draftsOf(cur) &&
      !asset.timeline &&
      !paints(cur, this.tools.get())
    ) {
      nextHereWords = undefined
    }

    const nextQueued = snapshot.queued.has(asset.name)
    const nextNoRoom = snapshot.noRoom.get(asset.name)
    const nextNoMachine = snapshot.noMachine.get(asset.name)
    const nextAsks = snapshot.asks.get(asset.name)
    const nextRewriting = snapshot.rewriting.has(asset.name)
    const nextFetching = snapshot.fetching.get(asset.name)
    // A take this page showed before Calcifer had it (a crop) is there already.
    const nextSlid = renderRes.slid !== undefined && !prev.asset?.prefixes?.some((held) => held.number === renderRes.slid) ? renderRes.slid : cur.ui.slid
    let nextTabBadge = cur.ui.tabBadge
    if (cur.ui.here && cur.ui.focusTab) {
      const currentTab = cur.ui.focusTab ?? "video"
      let videoBadge = nextTabBadge?.video
      let chatBadge = nextTabBadge?.chat
      if (currentTab === "chat") {
        if (asset.standing === "making" || nextQueued) {
          videoBadge = "working"
        } else if (
          assetChanged &&
          (JSON.stringify(prevAsset?.fields?.video_timeline) !== JSON.stringify(asset.fields?.video_timeline) ||
            prevLatest?.number !== latest?.number)
        ) {
          videoBadge = "updated"
        } else if (videoBadge === "working") {
          videoBadge = undefined
        }
      } else {
        if (asset.work?.some((w) => Boolean(w.asks))) {
          chatBadge = "asks"
        } else if (asset.work?.length) {
          chatBadge = "working"
        } else if (chatBadge === "working") {
          chatBadge = undefined
        }
      }
      if (videoBadge !== nextTabBadge?.video || chatBadge !== nextTabBadge?.chat) {
        nextTabBadge = videoBadge || chatBadge ? { ...(videoBadge ? { video: videoBadge } : {}), ...(chatBadge ? { chat: chatBadge } : {}) } : undefined
      }
    }
    const uiChanged =
      Boolean(cur.ui.queued) !== nextQueued ||
      cur.ui.noRoom !== nextNoRoom ||
      cur.ui.noMachine !== nextNoMachine ||
      cur.ui.asks !== nextAsks ||
      Boolean(cur.ui.rewriting) !== nextRewriting ||
      cur.ui.fetching !== nextFetching ||
      warningsChanged ||
      cur.ui.viewed !== nextViewed ||
      Boolean(cur.ui.newer) !== Boolean(nextNewer) ||
      cur.ui.hereWords !== nextHereWords ||
      cur.ui.slid !== nextSlid ||
      cur.ui.tabBadge !== nextTabBadge
    const nextRun = renderRes.updateRun ? renderRes.nextRun : cur.run
    const recordChanged =
      uiChanged ||
      asset !== cur.serverAsset ||
      nextAsset !== cur.asset ||
      nextOverlay !== cur.overlay ||
      renderRes.render !== cur.render ||
      nextRun !== cur.run
    if (recordChanged) {
      const nextUi: NodeUiState = uiChanged
        ? {
            ...cur.ui,
            queued: nextQueued,
            noRoom: nextNoRoom,
            noMachine: nextNoMachine,
            asks: nextAsks,
            rewriting: nextRewriting,
            fetching: nextFetching,
            ...(warningsChanged ? { warnings: nextWarnings } : {}),
            viewed: nextViewed,
            newer: nextNewer || undefined,
            hereWords: nextHereWords,
            slid: nextSlid,
            tabBadge: nextTabBadge,
          }
        : cur.ui

      const nextRecord: NodeRecord = {
        ...cur,
        serverAsset: asset,
        asset: nextAsset,
        overlay: nextOverlay,
        render: renderRes.render,
        run: nextRun,
        ui: nextUi,
      }
      this.commitRecord(nextRecord)
      this.notify(nextRecord.localName)
      this.followIfShapingChanged(id, prev, nextRecord)
      this.reshape(nextRecord.localName)
    } else if (cur !== prev) {
      this.notify(cur.localName)
      this.followIfShapingChanged(id, prev, cur)
      this.reshape(cur.localName)
    }

    if (row.drafts) this.hearDrafts(id, row.drafts)
    this.settleDrafts(id)

    // Landing notification for newly produced successful take (failed takes notify via `this.failed`).
    if (assetChanged && this.hasRead && !isAssistant(asset) && latest && newest !== prevLatest?.number) {
      const wasMaking = Boolean(
        (latest.id && takingOf(prev).some((t) => t.id === latest.id)) ||
          (latest.run != null && prevAsset?.making?.includes(latest.run)),
      )
      if (wasMaking && !this.retired) {
        const pictured = latest.main && ["image", "video"].includes(latest.main.field) ? latest.main.sha256 : undefined
        happened({ what: "done", kind: asset.kind, sha256: pictured, at: this.placeOf(id, latest.number, latest.id) })
      }
    }
  }

  private askRun(number: number) {
    if (this.asked.has(number)) return
    this.asked.add(number)
    if (this.projectId) {
      this.client.run({ project: this.projectId, run: number }).then(
        (run) => this.applyRun(run),
        // The next read of the project asks again.
        () => this.asked.delete(number),
      )
    }
  }

  private async findHomes(
    elements: Array<{
      name: string
      asset?: Asset
      entity?: Entity
      linked?: Standing | "failed"
      queued?: boolean
      noRoom?: NoRoom
      noMachine?: NoMachine
      asks?: Asks
      rewriting?: boolean
      fetching?: string
      warnings?: string[]
    }>,
  ) {
    if (!this.projectId) return
    let cards: Record<string, Card> = {}
    let readSeq = this.canvasSeq
    try {
      const read = await this.client.canvas(this.projectId)
      this.heard(read.seq)
      readSeq = read.seq
      cards = read.cards
    } catch (error) {
      if (!this.retired && !lost(error) && !isProjectRetired(error)) this.here("Couldn't load where the boxes are", error)
    }
    const rows = this.serverRows
    const state = this.state
    if (!rows || !state) return
    const named = new Set([...state.assets, ...(state.entities ?? [])].map((e) => e.name))
    const wanted = elements.filter(({ name }) => !this.byLocalName.has(name) && named.has(name))
    const found = wanted.filter(({ name }) => cards[name])
    for (const { name } of found) rows.set(name, cards[name])
    this.addNodes(found.map((item) => ({ item, row: cards[item.name] })))
    const left = wanted.filter(({ name }) => !cards[name])
    if (!left.length) return
    const nothingYet = this.activeRecords().next().done === true
    const homes = this.homes(left)
    for (const [name, row] of homes) rows.set(name, row)
    this.addNodes(left.map((item) => ({ item, row: homes.get(item.name)! })))
    for (const [name, row] of homes) this.move(name, row, null, this.gesture, readSeq)
    if (nothingYet) this.ports.onPlaced?.()
  }

  private homes(
    left: Array<{ name: string; asset?: Asset; entity?: Entity }>,
  ): Map<string, Card> {
    const boxes = new Map<string, Box>()
    for (const rec of this.activeRecords()) {
      const pose = this.poseOf(rec.localName)
      if (pose) boxes.set(rec.localName, this.laid(rec.localName, pose))
    }
    const tempRecords = new Map<string, NodeRecord>(
      left.map((item) => [
        item.name,
        {
          id: asNodeId(`tmp:${item.name}`),
          localName: item.name,
          serverName: item.name,
          serverAsset: item.asset,
          serverEntity: item.entity,
          asset: item.asset,
          entity: item.entity,
          overlay: { kind: "idle" },
          pose: { kind: "synced", card: { x: 0, y: 0 } },
          render: QUIET_RENDER,
          ui: {},
        },
      ]),
    )
    const sizes = new Map(
      left.map((item) => {
        const rec = tempRecords.get(item.name)!
        const w = widthFor(rec)
        return [item.name, { w: bodyWidth(rec, w), h: heightFor(rec, w) + underOf(rec) }]
      }),
    )
    const placed = homesFor(
      left.map((item) => item.name),
      boxes,
      (name) => sizes.get(name)!,
      (name) => readsOf(this.state!, name),
      this.onScreen(),
    )
    return new Map(
      [...placed].map(([name, row]) => {
        const rec = tempRecords.get(name)!
        const box = canvasBox(rec, { x: row.x, y: row.y, w: row.w ?? sizes.get(name)!.w, h: sizes.get(name)!.h })
        const bounded = clampCardBox({ x: box.x, y: box.y, w: box.w }, box.h)
        return [name, { x: bounded.x, y: bounded.y, w: bounded.w }]
      }),
    )
  }

  private onScreen(): Box | undefined {
    const seen = this.viewport?.getViewport()
    if (!seen || typeof document === "undefined") return undefined
    const clear = clearNow()
    const [left, top] = [clear.left + CLEAR_OF_FRAME, clear.top + CLEAR_OF_FRAME]
    return {
      x: (left - seen.x) / seen.zoom,
      y: (top - seen.y) / seen.zoom,
      w: (clear.right - left) / seen.zoom,
      h: (innerHeight - top) / seen.zoom,
    }
  }

  private addNodes(
    items: Array<{
      item: {
        name: string
        asset?: Asset
        entity?: Entity
        linked?: Standing | "failed"
        queued?: boolean
        noRoom?: NoRoom
        noMachine?: NoMachine
        asks?: Asks
        rewriting?: boolean
        fetching?: string
        warnings?: string[]
      }
      row: Card
    }>,
  ) {
    if (!items.length) return
    const nodes: ElementNode[] = []
    const addedIds: NodeId[] = []
    for (const { item, row } of items) {
      const id = this.allocId()
      const making = item.asset?.making ?? []
      if (this.estimates.get().has(item.name)) {
        const next = new Map(this.estimates.get())
        next.delete(item.name)
        this.estimates.set(next)
      }
      forgetTriggers(this, item.name)

      const collapsed = Boolean(row.collapsed && item.asset?.kind === "text") || undefined
      const looked = item.asset?.prefixes?.find((take) => take.id && this.initialViewed.delete(take.id))?.number
      const render: RenderOverlay = making.length
        ? {
            kind: "streaming",
            runNumber: Math.min(...making),
            takes: [],
            canceling: false,
            suppressedTakes: EMPTY_SET,
          }
        : QUIET_RENDER
      const record: NodeRecord = {
        id,
        localName: item.name,
        serverName: item.name,
        serverAsset: item.asset,
        serverHeads: item.asset && this.headsOf(item.name),
        serverEntity: item.entity,
        serverCard: row,
        asset: item.asset,
        entity: item.entity,
        run: making.length ? this.runs.get(Math.min(...making)) : undefined,
        overlay: { kind: "idle" },
        pose: { kind: "synced", card: { ...row, w: row.w ?? widthFor({ asset: item.asset, entity: item.entity } as NodeRecord) } },
        render,
        ui: {
          linked: item.linked,
          queued: item.queued,
          noRoom: item.noRoom,
          noMachine: item.noMachine,
          asks: item.asks,
          rewriting: item.rewriting,
          fetching: item.fetching,
          warnings: item.warnings,
          landing: this.landings.delete(item.name) || undefined,
          viewed: looked === item.asset?.version ? undefined : looked,
          collapsed,
        },
      }
      this.commitRecord(record)
      this.hearDrafts(id, item.asset?.drafts ?? undefined)
      this.seedNotifiedFailures(id, item.asset)
      if (this.initialSelection.delete(item.name)) this.selectedIds.add(id)
      for (const num of making) {
        this.owners.set(num, id)
        this.askRun(num)
      }
      if (isAssistant(item.asset)) continue
      nodes.push(this.buildBoardNode(record, row, this.selectedIds.has(id)))
      addedIds.push(id)
    }

    this.viewport?.upsertNodes(nodes)
    this.followAll()
    this.notifyMany(items.map(({ item }) => item.name))
    this.names.set(this.names.get() + 1)
  }

  private buildBoardNode(rec: NodeRecord, row: Card, selected = false): ElementNode {
    const width = row.w ?? widthFor(rec)
    const canonical = this.syncPoseCard(rec.id, { ...row, w: width }) ?? { ...row, w: width }
    const latest = this.getById(rec.id) ?? rec
    const height = heightFor(latest, width)
    const drawn = bodyBox(latest, { x: canonical.x, y: canonical.y, w: width, h: height })
    this.shapes.set(rec.id, this.shapeOf(latest, width, height))
    return {
      id: rec.id,
      type: latest.entity ? "entity" : "element",
      position: { x: canonical.x, y: canonical.y },
      data: { name: latest.localName, width },
      bounds: drawn,
      selected,
    }
  }

  modelDetail(name: string) {
    return this.ports.modelDetail?.(name) ?? this.client.model(name)
  }

  putOn(name: string, fields: Record<string, unknown>, edit?: string) {
    void this.setFields(name, fields, edit)
    this.reshape(name)
  }

  private reshape(name: string, quiet = false) {
    const rec = this.get(name)
    if (!rec) return
    const node = this.viewport?.getNode(rec.id)
    if (!node) return
    const width = this.poseOf(rec.localName)?.w ?? widthFor(rec)
    const height = heightFor(rec, width)
    const shape = this.shapeOf(rec, width, height)
    const before = this.shapes.get(rec.id)
    if (before === shape) return
    this.shapes.set(rec.id, shape)
    this.paintPose(rec.id)
    if (quiet) return
    const picture = rec.asset?.kind === "image" && !rec.ui.hereWords && shownOf(rec)
    const resized = before?.slice(before.indexOf(":")) !== shape.slice(shape.indexOf(":"))
    if (!picture || resized) this.unsettle(rec.id, "grown")
  }

  // ─── Layout & Collision Avoidance ─────────────────────────────────────────

  private shapeOf(rec: NodeRecord, width: number, height: number) {
    return `${bodyWidth(rec, width)}:${height}:${underOf(rec)}`
  }

  private laid(name: string, box: Box): Box {
    const rec = this.get(name)
    if (!rec) return box
    const drawn = bodyBox(rec, box)
    return { ...drawn, h: drawn.h + underOf(rec) }
  }

  clearFor(box: Box, edit: string): { x: number; y: number } {
    const field = this.field()
    const fitted = fit(clampCardBox(box, box.h), field, { pushes: this.pushable(new Set()) })
    this.gesture = edit
    this.push(field, fitted.pushed)
    this.gesture = null
    return clampCardBox({ x: fitted.x, y: fitted.y, w: fitted.w }, box.h)
  }

  boxOf(name: string, bare = false): Box | null {
    const rec = this.get(name)
    if (!rec) return null
    const box = this.poseOf(name)
    if (!box) return null
    return bare ? bodyBox(rec, box) : this.laid(name, box)
  }

  private field(besides?: Set<string>, bare = false): Field {
    const field = new Field()
    for (const rec of this.activeRecords()) {
      const box = besides?.has(rec.localName) ? null : this.boxOf(rec.localName, bare)
      if (box) field.add(rec.localName, box)
    }
    return field
  }

  private tallOf(name: string): ((w: number) => number) | undefined {
    const rec = this.get(name)
    if (!rec) return undefined
    const per = bodyWidth(rec, 1)
    const tall = (w: number) => this.laid(name, { x: 0, y: 0, w: w / per, h: heightFor(rec, w / per) }).h
    return tall(NARROWEST) < tall(NARROWEST * 2) ? tall : undefined
  }

  private pushable(besides: Set<string>) {
    return (name: string) => {
      const rec = this.get(name)
      if (!rec) return false
      return (
        !besides.has(name) &&
        !isPoseDragging(rec.pose) &&
        rec.id !== this.pulling?.id &&
        name !== this.inPlace?.name &&
        !isCreatingUnacked(rec)
      )
    }
  }

  private glide(
    name: string,
    at: { x: number; y: number; w?: number | null; collapsed?: boolean },
  ) {
    const rec = this.get(name)
    if (!rec) return
    const was = cardOfPose(rec.pose)
    const next: Card = this.withMeta({ x: at.x, y: at.y, w: at.w ?? was.w }, "collapsed" in at ? at : was)
    const nodePos = this.viewport?.getNode(rec.id)?.position
    if (sameCard(was, next) && (!nodePos || samePlace(nodePos, next))) return
    this.syncPoseCard(rec.id, next)
    clearTimeout(this.gliding.get(rec.id))
    this.viewport?.updateNode(rec.id, { gliding: true })
    this.paintPose(rec.id)
    this.gliding.set(rec.id, setTimeout(() => this.viewport?.updateNode(rec.id, { gliding: false }), GLIDE_MS))
  }

  private slide(name: string, to: Box) {
    const rec = this.get(name)
    if (!rec) return
    const canonical = canvasBox(rec, to)
    const bounded = clampCardBox(
      { x: Math.round(canonical.x), y: Math.round(canonical.y), w: Math.round(canonical.w) },
      to.h,
    )
    const before = cardOfPose(rec.pose)
    const row = this.withMeta(bounded, before)
    const resized = this.poseOf(name)?.w !== row.w
    this.glide(name, resized ? row : { x: row.x, y: row.y })
    if (resized) this.reshape(name, true)
    this.move(name, row, this.serverRows?.get(name) ?? null)
  }

  private push(field: Field, pushed: Map<string, Box>, bare?: Field) {
    for (const [name, to] of pushed) {
      this.slide(name, to)
      field.add(name, this.boxOf(name) ?? to)
      if (bare) {
        const itself = this.boxOf(name, true)
        if (itself) bare.add(name, itself)
      }
    }
  }

  private giveWay(name: string, field: Field, box: Box, give: Give, bare?: Field): Box {
    const { pushed, beside, ...fitted } = fit(box, field, give)
    const itself = beside && bare ? this.boxOf(name, true) : null
    if (itself && !bare!.under(itself).size) return box
    this.push(field, pushed, bare)
    if (fitted.x === box.x && fitted.y === box.y && fitted.w === box.w) return box
    this.slide(name, fitted)
    return this.boxOf(name) ?? fitted
  }

  private unsettle(id: NodeId, why: "placed" | "grown") {
    if (!this.seen) return
    if (!this.unsettled.size) queueMicrotask(() => this.settle())
    if (this.unsettled.get(id) !== "placed") this.unsettled.set(id, why)
  }

  private settle() {
    const batch = [...this.unsettled]
      .flatMap(([id, why]) => {
        const rec = this.getById(id)
        if (!rec || isPoseDragging(rec.pose) || id === this.pulling?.id) return []
        return [[rec.localName, why] as const]
      })
      .sort(([a, why], [b, other]) => (why === other ? (a < b ? -1 : 1) : why === "placed" ? -1 : 1))
      .map(([name]) => name)
    this.unsettled.clear()
    if (!batch.length) return
    const [field, bare] = [this.field(), this.field(undefined, true)]
    for (const name of batch) {
      const box = this.boxOf(name)
      if (!box) continue
      field.remove(name)
      bare.remove(name)
      const placed = this.giveWay(name, field, box, { pushes: this.pushable(new Set([name])) }, bare)
      field.add(name, placed)
      const itself = this.boxOf(name, true)
      if (itself) bare.add(name, itself)
    }
  }

  private separate() {
    const field = this.field(undefined, true)
    for (const name of [...this.activeRecords()].map((rec) => rec.localName).sort()) {
      const rec = this.get(name)
      if (!rec) continue
      const box = this.boxOf(name, true)
      if (!box) continue
      const pose = this.poseOf(name)
      field.remove(name)
      const widerImage = Boolean(
        rec.asset?.kind === "image" && !rec.ui.hereWords && shownOf(rec) && pose && box.w > pose.w + 0.5,
      )
      const probe = widerImage && pose ? pose : box
      if ([...field.under(probe).keys()].some((other) => other < name)) field.add(name, this.giveWay(name, field, box, {}))
      else field.add(name, box)
    }
  }

  select(names: string[]) {
    this.selectedIds.clear()
    this.initialSelection.clear()
    for (const name of names) {
      const id = this.byLocalName.get(name)
      if (id) this.selectedIds.add(id)
      else this.initialSelection.add(name)
    }
  }

  // ─── Versions, Renders, & Cancel ──────────────────────────────────────────

  private looked(name: string) {
    const id = this.byLocalName.get(name)
    if (id) this.aims.delete(id)
  }

  view(name: string, number?: number) {
    this.patchUi(name, { viewed: number, newer: undefined })
    this.reshape(name)
  }

  pickTake(name: string, number: number) {
    const rec = this.get(name)
    const asset = rec?.asset
    if (!rec || !asset) return
    if (rec.ui.hereWords && !watched(rec)) {
      this.syncActiveDraftFromLive(rec.id)
      void this.save(rec.localName)
    }
    this.looked(name)
    const clearDraftMode = Boolean((asset.tool && !asset.timeline) || ["image", "video"].includes(asset.kind))
    this.updateRecord(rec.id, (cur) => ({
      ...cur,
      render: clearWatchOverlay(cur.render),
      ui: {
        ...cur.ui,
        ...(clearDraftMode ? { hereWords: undefined } : {}),
      },
    }))
    if (asset.fields?.character) {
      this.patchUi(rec.localName, { viewed: number, characterDraft: false, characterPreview: undefined })
      return
    }
    this.view(rec.localName, number === asset.version ? undefined : number)
  }

  selectVersion(name: string, number: number) {
    const rec = this.get(name)
    const asset = rec?.asset
    if (!rec || !asset || !numbersOf(asset).includes(number)) return
    const key = rec.localName
    if (asset.kind === "image" && this.inPlace?.name === key) this.inPlace.moved = true
    void this.save(key)
    this.looked(key)
    this.updateRecord(rec.id, (cur) => ({
      ...cur,
      render: clearWatchOverlay(cur.render),
      ui: { ...cur.ui, viewed: undefined, ...(asset.kind === "image" ? { hereWords: undefined } : {}) },
    }))
    if (asset.pinned && asset.approved === number) return
    const edit = this.stepNode(key, `Selected version ${number} of ${key}`)
    const saved = this.numberOf(rec, number)
    this.over(
      key,
      { pinned: true, approved: number, version: number },
      (served, write) => this.client.approve(this.projectId!, served, String(saved()), write),
      "select that version of",
      edit,
    )
  }

  /** What's inside `rect` of picture `number` (none: the one it shows), as the box's next take: on the screen at once, `size` large, and saved behind it. */
  cropTake(name: string, number: number | undefined, rect: CropRect, size: { width: number; height: number }, saved?: () => void) {
    const rec = this.get(name)
    const asset = rec?.asset
    if (!rec || !asset) return
    // What's cut is what's shown: its take's picked upscale, but while a prompt is written the take itself, which that changes.
    const take = versionIn(asset, number ?? shownOf(rec)?.number ?? -1)
    const larger = rec.ui.hereWords ? undefined : pickedUpscale(take)
    const from = larger?.main ?? take?.main ?? shownOf(rec)
    if (!from) return
    const key = rec.localName
    const { viewed } = rec.ui
    const version = number === undefined ? undefined : this.numberOf(rec, number)
    const cut: PageFile = { of: { sha256: from.sha256, path: from.path, number: number ?? shownOf(rec)?.number ?? 1 }, rect }
    const here = this.files.add(cut)
    const { number: next, row } = nextTake({ ...rec, asset }, { ...from, ...size, sha256: here, path: "", display_aspect: undefined })
    const edit = this.stepNode(key, `Cropped ${key}`)
    this.over<CropAssetResponse>(
      key,
      (now) => ({ ...row(now), version: next, approved: next, pinned: true }),
      (served, write) => this.client.cropAsset(this.projectId!, served, { ...(version && { version: version() }), ...(larger && { version: take!.number, upscale: larger.id }), ...rect }, write),
      "crop",
      edit,
      {
        brings: () => `The crop of ${key}`,
        adds: next,
        done: (answer) => {
          this.takeSaved(rec.id, next, cut, answer.version)
          saved?.()
        },
        refused: () => {
          this.takeLost(rec.id, next, here)
          this.view(key, viewed)
        },
      },
    )
    this.pickTake(key, next)
  }

  beginImageEdit(name: string, number?: number) {
    const rec = this.get(name)
    if (!rec?.asset?.tool) return
    const key = rec.localName
    if (rec.asset.kind === "image" && this.inPlace?.name === key) this.inPlace.moved = true
    if (rec.ui.here) {
      const target = number ?? shownOf(rec)?.number
      if (target !== undefined) this.editFrom(key, target)
      else this.openDraft(key)
    } else {
      this.writeOnOpen = key
      this.ports.openHere(key)
    }
  }

  playbackOf(name: string, fps: number): VideoPlayback {
    const id = this.byLocalName.get(name) ?? asNodeId(`orphan:${name}`)
    let held = this.playbacks.get(id)
    if (!held) this.playbacks.set(id, (held = new VideoPlayback(fps)))
    held.fps = fps
    return held
  }

  /** Switch Focus tab between `Video` and `Chat`, clearing the newly active tab's badge (`cl-1847`). */
  setFocusTab(name: string, tab: "video" | "chat", shotId?: string) {
    const rec = this.get(name)
    if (!rec) return
    const curBadge = rec.ui.tabBadge
    const nextVideo = tab === "video" ? undefined : curBadge?.video
    const nextChat = tab === "chat" ? undefined : curBadge?.chat
    const nextBadge = nextVideo || nextChat ? { ...(nextVideo ? { video: nextVideo } : {}), ...(nextChat ? { chat: nextChat } : {}) } : undefined
    this.patchUiById(rec.id, {
      focusTab: tab,
      tabBadge: nextBadge,
      ...(shotId !== undefined ? { focusedShotId: shotId } : {}),
    })
  }

  /** Set or clear live inactive-tab status pills on a video node. */
  setTabBadge(name: string, patch: Partial<NonNullable<NodeUiState["tabBadge"]>>) {
    const rec = this.get(name)
    if (!rec) return
    const merged = { ...rec.ui.tabBadge, ...patch }
    const cleaned =
      merged.video || merged.chat
        ? { ...(merged.video ? { video: merged.video } : {}), ...(merged.chat ? { chat: merged.chat } : {}) }
        : undefined
    this.patchUiById(rec.id, { tabBadge: cleaned })
  }

  /** Persist composer draft and tracked pasted ranges across empty-timeline quick-prompt bar and the `Chat` tab. */
  setDirectorDraft(name: string, text: string, pasted?: Pasted) {
    const rec = this.get(name)
    const was = rec?.ui.directorDraft ?? ""
    const prevPasted = rec?.ui.directorDraftPasted ?? []
    const nextPasted = !text
      ? undefined
      : pasted !== undefined
        ? pasted.length
          ? pasted
          : undefined
        : prevPasted.length
          ? (() => {
              const updated = pastedAfter(prevPasted, was, text)
              return updated.length ? updated : undefined
            })()
          : undefined
    this.patchUi(name, { directorDraft: text || undefined, directorDraftPasted: nextPasted })
  }
  videoTakes(besides: string): Array<{ name: string; number: number }> {
    const out: Array<{ name: string; number: number }> = []
    for (const rec of this.activeRecords()) {
      if (rec.localName === besides || rec.asset?.kind !== "video" || rec.asset.timeline) continue
      for (const held of rec.asset.prefixes ?? []) {
        if (held.main?.field === "video") out.push({ name: rec.localName, number: held.number })
      }
    }
    return out
  }

  watchTake(name: string, take: string, words = false, skipDraftSync = false) {
    const rec = this.get(name)
    const asset = rec?.asset
    if (!rec || !asset) return
    if (!skipDraftSync && !words && rec.ui.hereWords && !watched(rec)) {
      this.syncActiveDraftFromLive(rec.id)
    }
    this.looked(name)
    const runNumber = asset.takes?.find((held) => held.id === take)?.run ?? undefined
    this.updateRecord(rec.id, (cur) => ({
      ...cur,
      render: watchTakeOverlay(cur.render, take, runNumber),
      run: runNumber !== undefined && this.runs.has(runNumber) ? this.runs.get(runNumber) : cur.run,
      ui: {
        ...cur.ui,
        hereWords: words || undefined,
        viewed: undefined,
        ...(asset.fields?.character ? { characterDraft: false } : {}),
      },
    }))
  }

  clearWatch(name: string) {
    const rec = this.get(name)
    if (!rec) return
    const nextRender = clearWatchOverlay(rec.render)
    if (nextRender === rec.render) return
    this.updateRecord(rec.id, (cur) => ({ ...cur, render: clearWatchOverlay(cur.render) }))
  }

  seek(name: string, at: number) {
    const rec = this.get(name)
    if (rec) this.patchUiById(rec.id, { seek: { at, ask: (rec.ui.seek?.ask ?? 0) + 1 } })
  }

  /** The question field of a box that holds a conversation. */
  chatOf(name: string): BoxField | undefined {
    const asset = this.get(name)?.asset
    return chatField(lookupTool(this.tools.get(), asset?.tool, asset?.kind))
  }

  thoughtOf(turn: string): string | undefined {
    return this.thoughts.get(turn)
  }

  /** Keeps what `turn` was thought from, the newest few turns'. Nothing once retired: a locked project's words leave the page. */
  keepThought(turn: string, text: string) {
    if (this.retired) return
    this.thoughts.delete(turn)
    this.thoughts.set(turn, text)
    for (const old of this.thoughts.keys()) {
      if (this.thoughts.size <= KEPT_THOUGHTS) break
      this.thoughts.delete(old)
    }
  }

  openAssistant(open: boolean) {
    this.assistantOpen.set(open)
    const project = this.projectId
    if (!project || !saveAssistantShut(project, !open)) return
    this.outbox.add({ view: `${project} assistant`, send: (once, action) => this.client.patchProjectView(project, { assistant_shut: !open }, { once, action }) })
  }

  /** Says to the project's assistant what's typed to it, and where its person is. */
  tellAssistant(at?: At) {
    const project = this.projectId
    const { text, pasted } = this.toAssistant.get()
    if (!project || !text.trim()) return
    this.acceptNames()
    this.toAssistant.set({ text: "", pasted: [] })
    this.tells(project, { take: newTakeId(), text, pasted: counted(pasted, text), at })
  }

  /** Tells the assistant what `turn` said once more: it had no answer. */
  async tellAgain(turn: Turn) {
    const project = this.projectId
    const text = await this.wordsOf(this.assistantName.get(), turn)
    if (!project || !text?.trim() || this.projectId !== project) return
    const { box, take, selected } = turn.asked?.at ?? {}
    const at = turn.asked?.at ? { box: box ?? undefined, take: take ?? undefined, selected } : undefined
    this.tells(project, { take: newTakeId(), text, pasted: turn.asked?.pasted ?? [], at })
  }

  private tells(project: string, said: Telling) {
    this.telling.set([...this.telling.get(), said])
    const saved = Promise.all([...this.activeRecords()].map((rec) => this.ready(rec.localName)))
    this.outbox.add<MessageNow[]>({
      uses: [said.take],
      // It reads the boxes: what's typed in them goes first.
      send: (once: WriteInTurn["once"], action: string) => saved.then(() => tellAssistant(this.client, project, said, { once, action })),
      refused: (error) => {
        this.telling.set(this.telling.get().filter((one) => one !== said))
        this.backToAssistant(said.text, pastedOf(said))
        this.here("Couldn't send that", error)
      },
    })
  }

  /** `words` go back where they were typed to the assistant, before what was typed since. */
  private backToAssistant(words: string, pasted: Pasted) {
    const since = this.toAssistant.get()
    if (!since.text.trim()) return this.toAssistant.set({ text: words, pasted })
    const before = words.length + 2
    this.toAssistant.set({ text: `${words}\n\n${since.text}`, pasted: [...pasted, ...since.pasted.map(([from, to]) => [from + before, to + before] as const)] })
  }

  /** Takes a message in line out of it, back to where it was typed. */
  async takeBackFromAssistant(message: MessageNow) {
    const name = this.assistantName.get()
    const whole = await this.messageOf(name, message)
    if (!whole) return
    this.backToAssistant(whole.text, pastedOf(whole))
    await this.unline(name, message.take)
  }

  /** Asks chat `name` `words` after `answer`, or, with none, as a conversation of its own. `instead`: the unanswered turn it asks again.
   *  `returned`: what the functions `answer` called returned, with or without words. `pasted`: what of the words was. */
  ask(name: string, words: string, answer: Turn | undefined, instead?: Turn, returned?: Returned[], pasted: Pasted = []) {
    const rec = this.get(name)
    if (!rec) return
    const take = newTakeId()
    const at = Math.max(0, ...(rec.asset?.prefixes ?? []).map((version) => version.number))
    const sent = (rec.ui.chat?.sent ?? []).filter((one) => one.take !== instead?.id)
    this.patchUi(name, { chat: { ...rec.ui.chat, fresh: undefined, end: take, sent: [...sent, { take, asked: { text: words, pasted: counted(pasted, words), returned }, after: answer?.id, at }] } })
    const pickup = answer?.number === undefined ? undefined : { take: `<${rec.localName}.${answer.number}>`, out_frame: 0 }
    this.run(name, { take, pickup, question: words, pasted, returned })
  }

  /** Asks chat `name`'s `turn` again, where it was asked. */
  async askAgain(name: string, turn: Turn, words?: string, pasted?: Pasted) {
    const said = words ?? (turn.asked?.cut ? await this.wordsOf(name, turn) : turn.asked?.text)
    const rec = this.get(name)
    if (!rec || said === undefined) return
    this.ask(name, said, turnsOf(rec).find((held) => held.id === turn.after), turn, turn.asked?.returned, pasted ?? pastedOf({ text: said, pasted: turn.asked?.pasted }))
  }

  /** All of what `turn` asked: a read of the project holds only how a long question begins. */
  async wordsOf(name: string, turn: Turn): Promise<string | undefined> {
    const field = this.chatOf(name)?.field
    if (!turn.asked?.cut || !field || !this.projectId) return turn.asked?.text
    try {
      const { versions } = await this.client.asset(this.projectId, this.servedName(name))
      const fields = versions.find((version) => version.number === turn.number)?.fields as Record<string, unknown> | null | undefined
      if (typeof fields?.[field] === "string") return fields[field]
      this.here("That question isn't kept any more")
    } catch (error) {
      this.here("Couldn't read the whole question", error)
    }
  }

  /** Stops `turn` being answered. What it said stays; with nothing said yet, its question does, if someone asked one. */
  stopAsking(name: string, turn: Turn) {
    const rec = this.get(name)
    if (!rec) return
    if (wentOn(turn)) {
      this.patchUi(name, { chat: { ...rec.ui.chat, end: turn.after } })
    } else if (!rec.ui.chat?.sent?.some((one) => one.take === turn.id) && turn.asked) {
      const at = Math.max(0, ...(rec.asset?.prefixes ?? []).map((version) => version.number))
      this.patchUi(name, { chat: { ...rec.ui.chat, sent: [...(rec.ui.chat?.sent ?? []), { take: turn.id, asked: turn.asked, after: turn.after, at }] } })
    }
    if (turn.waits) this.patchUi(name, { waiting: undefined, newOpen: undefined })
    else this.cancelTake(name, { id: turn.id, run: turn.run })
  }

  /** Puts `words` in line in chat `name`: Calcifer asks them once the turn or message `after` is done (cl-1743). `pasted`: what of them was. */
  lineUp(name: string, words: string, after: string | undefined, pasted: Pasted = []) {
    this.acceptNames()
    const id = this.idOf(name)
    const project = this.projectId
    if (!id || !project) return
    const take = newTakeId()
    const line = (change: (line: readonly MessageNow[]) => MessageNow[]) => {
      const chat = this.getById(id)?.ui.chat
      if (this.getById(id)) this.patchUiById(id, { chat: { ...chat, line: change(chat?.line ?? []) } })
    }
    const gone = () => line((all) => all.filter((one) => one.take !== take))
    const said = { take, text: words, pasted: counted(pasted, words), after }
    line((all) => [...all, said])
    this.start<MessageNow[]>(id, [id, take], {
      send: (served, write) => this.client.lineUp(project, served, { ...said, on: [] }, write),
      gone,
      refused: (error) => {
        gone()
        if (error === CANCELED) return
        this.writeAgain(id, words, pasted)
        this.here(`Couldn't send that to ${name}`, error, name)
      },
    })
  }

  /** Changes message `take`, in line in chat `name`, or sends it on from turn `send.after`. */
  changeMessage(name: string, take: string, change: { text?: string; pasted?: Pasted; send?: { after?: string } }) {
    this.acceptNames()
    const rec = this.get(name)
    const project = this.projectId
    if (!rec || !project) return
    const id = rec.id
    if (change.send) {
      // Where it's asked is what's shown from here.
      const { after } = change.send
      const end = after === undefined ? take : turnsOf(rec).some((turn) => turn.id === after) ? after : rec.ui.chat?.end
      this.patchUi(name, { chat: { ...rec.ui.chat, fresh: undefined, end } })
    }
    this.start<MessageNow[]>(id, [id, take], {
      send: (served, write) => this.client.changeMessage(project, served, take, { text: change.text, pasted: counted(change.pasted ?? [], change.text ?? ""), send: change.send && { ...change.send, on: [] } }, write),
      refused: (error) => {
        if (error === CANCELED) return
        if (change.text) this.writeAgain(id, change.text, change.pasted)
        this.here(change.text ? "Couldn't change that message" : "Couldn't send that message", error)
      },
    })
  }

  /** Takes message `take` out of the line of chat `name`. */
  async unline(name: string, take: string) {
    const id = this.idOf(name)
    if (!id) return
    const back = (change: (back: readonly string[]) => string[]) => {
      const chat = this.getById(id)?.ui.chat
      this.patchUiById(id, { chat: { ...chat, back: change(chat?.back ?? []) } })
    }
    back((all) => [...all, take])
    if (!(await this.stopWork(take))) back((all) => all.filter((one) => one !== take))
  }

  /** All of message `take`: a read of the project holds only how a long one begins. */
  async messageOf(name: string, message: MessageNow): Promise<MessageNow | undefined> {
    if (!message.cut || !this.projectId) return message
    try {
      return await this.client.message(this.projectId, this.servedName(name), message.take)
    } catch (error) {
      this.here("Couldn't read the whole message", error)
    }
  }

  /** `words` that weren't sent are back where they were written, before what was written since, and what of them was `pasted` with them. */
  private writeAgain(id: NodeId, words: string, pasted: Pasted = []) {
    const rec = this.getById(id)
    const field = rec && this.chatOf(rec.localName)?.field
    if (!field) return
    const { chat } = rec.ui
    const back = (since: string) => [words, since].filter((some) => some.trim()).join("\n\n")
    const before = words.trim() ? words.length + 2 : 0
    const both = (since: Pasted = []): Pasted => [...pasted, ...since.map(([from, to]) => [from + before, to + before] as const)]
    if (chat?.editing) {
      this.patchUiById(id, { chat: { ...chat, editing: { ...chat.editing, typed: back(chat.editing.typed), pasted: both(chat.editing.pasted) } } })
      return
    }
    this.patchUiById(id, { chat: { ...chat, pasted: both(chat?.pasted) } })
    this.setDraft(rec.localName, field, back(String(valueIn(rec, field) ?? "")))
  }

  /** Says `said` to chat `name` as it works on the project. A refusal is said. */
  async sayToChat(name: string, said: WorkSay): Promise<void> {
    this.acceptNames()
    const id = this.idOf(name)
    const project = this.projectId
    if (!id || !project) return
    this.patchUiById(id, { saying: said.answer, asksAgain: undefined })
    try {
      if (said.say === "refuse") return void (await this.client.refuseWork(project, this.servedName(name), said))
      const now = await new Promise<WorkNow[]>((done, refused) =>
        this.start<WorkNow[]>(id, [id, said.answer], { send: (served, write) => this.client.chatWork(project, served, said, write), done, gone: () => done([]), refused }))
      if (said.say === "agree" && now.some((work) => work.answer === said.answer && work.asks?.call === said.asked.call)) this.patchUiById(id, { asksAgain: said.asked.call })
    } catch (error) {
      if (error !== CANCELED) this.here(said.say === "agree" ? "Couldn't do it" : said.say === "go_on" ? "Couldn't go on" : "Couldn't say no", error)
    } finally {
      if (this.records.get(id)?.ui.saying === said.answer) this.patchUiById(id, { saying: undefined })
    }
  }

  /** Stops a chat working on the project from its answer `turn`, and whatever it has asked its model since. */
  async stopWork(turn: string): Promise<boolean> {
    const project = this.projectId
    this.outbox.giveUp(CANCELED, turn)
    if (!project) return false
    // After what's being sent, or a yes on its way would go on past this.
    return new Promise<unknown>((done, refused) => this.outbox.add({ atOnce: true, send: (once) => this.client.cancelTakes(project, [turn], once), done, refused }))
      .then(() => true, (error) => {
        this.here("Couldn't stop it", error)
        return false
      })
  }

  /** The question `take` asked wasn't sent, as a file isn't there: it's back where it was written, before what was written since. */
  private unasked(id: NodeId, take: string, question: string, error: ApiError) {
    const rec = this.getById(id)
    if (!rec || !this.chatOf(rec.localName)) return
    const { chat } = rec.ui
    const asked = chat?.sent?.find((one) => one.take === take)
    this.patchUiById(id, { chat: { ...chat, sent: chat?.sent?.filter((one) => one !== asked), ...(chat?.end === take && { end: asked?.after }) } })
    this.writeAgain(id, question, asked && pastedOf({ ...asked.asked, text: question }))
    this.here(`Couldn't ask ${rec.localName}`, error, rec.localName)
  }

  /** Keeps why the question `take` asked wasn't sent, with it. */
  private notAsked(id: NodeId, take: string, failure: ErrorBody) {
    const chat = this.getById(id)?.ui.chat
    if (chat) this.patchUiById(id, { chat: { ...chat, sent: chat.sent?.map((one) => (one.take === take ? { ...one, failure } : one)) } })
  }

  /** Whether box `name`'s words are with Calcifer, and every name that waited for a box or take. */
  ready(name: string): Promise<boolean> {
    const rec = this.get(name)
    const flush = this.save(name)
    const inflight = rec ? [...(this.pendingWrites.get(rec.id) ?? [])] : []
    return Promise.all([flush, ...inflight, ...this.owed.values()]).then((all) => all.every(Boolean))
  }

  /** Where what's typed for take `number` of box `name` with `tool` is kept. */
  askingOf(name: string, number: number, tool: string): string {
    return `${this.get(name)?.id} ${number} ${tool}`
  }

  /** Keeps `fields` as what's typed there; none: it's done with. */
  setAsking(key: string, name: string, fields?: Record<string, unknown>) {
    const id = this.get(name)?.id
    const next = new Map(this.asking.get())
    const held = next.get(key)
    if (held) this.sayings.delete(held)
    if (fields && id) next.set(key, this.saying(id, fields))
    else next.delete(key)
    this.asking.set(next)
  }

  /** The panel that take `version`, made by another tool than its box's, was asked for in, with what was typed there. */
  async askAnew(name: string, version: VersionPrefix, at: { x: number; y: number }) {
    const rec = this.get(name)
    if (!rec?.asset || !rec.serverName || !this.projectId || !version.with) return
    const detail = await this.client.asset(this.projectId, rec.serverName).catch(() => null)
    const asked = this.typeAgain(rec, version.with, detail?.versions?.find((held) => held.number === version.number)?.fields)
    if (!asked) return this.here(`${name}'s take isn't here any more, so this can't be asked again`, undefined, name)
    this.acting.set({ name: rec.localName, ...asked, ...at })
  }

  /** What `tool` was asked with, `made`, stands typed in its panel again, for the take that it was asked of. */
  private typeAgain(rec: NodeRecord, toolId: string, made: Record<string, unknown> | null | undefined): Pick<Acting, "number" | "action"> | undefined {
    const tool = this.tools.get().get(toolId)
    const action = tool && rec.asset ? takeActions(rec.asset.kind, [tool])[0] : undefined
    const of = action && mentionsIn(String(made?.[action.field] ?? ""))[0]
    const number = of && versionOf(of)?.number
    if (!action || !made || !number || !versionIn(rec.asset, number)) return
    const key = this.askingOf(rec.localName, number, action.tool.id)
    // What was typed for that take since is newer than what failed.
    if (!Object.keys(this.asking.get().get(key)?.fields ?? {}).length) {
      const own = new Set(action.tool.fields.map((field) => field.field).filter((field) => field !== action.field && field !== "seed"))
      const words = String(made[action.field]).replace(`<${of}>`, "").trim()
      this.setAsking(key, rec.localName, { ...Object.fromEntries(Object.entries(made).filter(([field]) => own.has(field))), ...(words && { [action.field]: words }) })
    }
    return { number, action }
  }

  /** What a person pressed Render for. */
  run(name: string, also: Also = {}) {
    this.acceptNames()
    this.render(name, also)
  }

  private render(name: string, also: Also) {
    const rec = this.get(name)
    const asset = rec?.asset
    if (!rec || !asset) return
    if (also.with?.of) return this.upscale(rec, { ...also, with: also.with })
    const key = rec.localName
    const id = rec.id
    // A timeline render owns the selected shot/interval, and another tool's take its own fields, independently of a draft prompt or pickup.
    const targetedTimeline = Boolean(also.videoShot || also.videoSpan || also.with)
    const wasEditingDraft = !targetedTimeline && Boolean(rec.ui.hereWords) && !watched(rec)
    if (wasEditingDraft) this.syncActiveDraftFromLive(id)
    const submittingDraftId = wasEditingDraft ? this.activeDraftIdOf(key) : null

    const take = also.take ?? newTakeId()
    this.askedHere.add(take)
    if (!targetedTimeline && !also.take) this.aims.set(id, take)
    also = { ...also, take }

    const local = !targetedTimeline && madeHere(asset.tool)
    const on = also.on ? [also.on] : local ? ["local"] : this.ports.machines()
    const saved = this.ready(key)
    if (!on.length) {
      this.updateRecord(id, (cur) => ({
        ...cur,
        render: clearCancelingOverlay(cur.render),
        ui: { ...cur.ui, waiting: also },
      }))
      this.ports.askMachine()
      return
    }

    // Its take is made of this draft, whichever the box says by then. Out of the drafts before the take shows in its place (`cl-1854`).
    const own = submittingDraftId ? this.activeDraftOf(key) : null
    if (own) {
      if (!this.openIn(rec)) void this.putDraft(id, own, true)
      also = { ...also, draft: own.id }
      this.askedWith.set(take, { box: id, draft: own })
    }

    const askedAt = Date.now()
    this.updateRecord(id, (cur) => ({
      ...cur,
      render: addOptimisticTake(cur.render, take, also.characterLook, askedAt, also.with),
    }))

    const aimed = this.aims.get(id) === take
    if (aimed) this.aims.delete(id)
    if (aimed || wasEditingDraft || Boolean(also.characterLook) || also.with) {
      this.watchTake(key, take, false, !also.with)
    }
    this.clearAssetLevelFailures(id, asset)
    this.updateRecord(id, (cur) => ({
      ...cur,
      render: startRenderOverlay(cur.render, { takeId: take, characterLook: also.characterLook, createdAt: askedAt }),
      ui: {
        ...cur.ui,
        waiting: undefined,
        scrub: undefined,
        ...(wasEditingDraft ? { hereWords: undefined } : {}),
        ...(also.characterLook ? { characterDraft: false, characterPreview: take, viewed: undefined } : {}),
      },
    }))

    if (own) this.takeDrafts(id)

    const settle = (ackSeq?: MutationSeq) => {
      this.updateRecord(id, (cur) => ({
        ...cur,
        render: ackRenderOverlay(cur.render, { takeId: take, ackSeq }),
      }))
      this.settleDrafts(id)
    }
    const once = `take-${crypto.randomUUID()}`
    const saying = this.saying(id, { pickup: also.pickup, question: also.question, with: also.with })
    const typed = also.asking === undefined ? undefined : this.asking.get().get(also.asking)
    let asks: Pick<Also, "pickup" | "question" | "with"> | undefined
    this.start(id, [id, take], {
      send: (served, write) => {
        asks ??= this.goingOut(saying)
        return this.client.render(
          this.projectId!,
          [served],
          local || also.on ? on : [],
          once,
          {
            pickup: asks.pickup,
            takes: [take],
            character_look: also.characterLook,
            video_shot: also.videoShot,
            video_span: also.videoSpan,
            video_makes: also.videoMakes,
            with: asks.with,
            gpus: also.gpus,
            ...(also.asWritten ? { no_enhance: true } : {}),
            ...(also.agreed ? { agreed: also.agreed } : {}),
            question: asks.question,
            ...(asks.question && also.pasted?.length ? { pasted: counted(pastedAfter(also.pasted, also.question!, asks.question), asks.question) } : {}),
            returned: also.returned,
            ...(also.draft ? { draft: also.draft } : {}),
          },
          write,
        )
      },
      done: (_, at) => {
        settle(this.since(id, at))
        this.readAfter([id])
        if (typed && this.asking.get().get(also.asking!) === typed) this.setAsking(also.asking!, name)
      },
      refused: (error) => {
        settle()
        if (this.getById(id)?.ui.characterPreview === take) this.patchUiById(id, { characterPreview: undefined })
        asks ??= this.goingOut(saying)
        if (error === CANCELED || this.isGone(id, also.draft ?? null, error, own)) return
        if (also.question === undefined) return this.here(`Couldn't render ${name}`, error, name)
        if (asks.question && error instanceof ApiError && error.body.code === FILE_NOT_SAVED) return this.unasked(id, take, asks.question, error)
        this.notAsked(id, take, error instanceof ApiError ? error.body : { kind: "unavailable", code: "not_sent", message: "Cozy couldn't be reached, so the question wasn't sent." })
      },
    }, saved)
  }

  /** What of `name` Calcifer holds till a machine can run it: another tool's take or an upscale is made with its own, not the box's. */
  held(name: string): Also {
    const { takes, prefixes } = this.get(name)?.asset ?? {}
    const going = [...(takes ?? []), ...(prefixes ?? []).flatMap((take) => take.upscaling ?? [])].filter((take) => !take.run)
    return { with: (going.find((take) => take.why) ?? going[0])?.with ?? undefined }
  }

  async renderQuote(name: string, { on, gpus }: { on: string; gpus?: number }, also: Also = {}): Promise<RunQuote | null> {
    const rec = this.get(name)
    if (!rec || !this.projectId || !(await this.ready(rec.localName))) throw new Error(`${name} isn't saved yet`)
    return this.client.renderQuote(this.projectId, [this.servedName(rec.localName)], on, { gpus, character_look: also.characterLook, video_shot: also.videoShot, video_span: also.videoSpan, video_makes: also.videoMakes, with: also.with, question: also.question, ...(also.returned && { pickup: also.pickup, returned: also.returned }) })
  }

  private seedNotifiedFailures(id: NodeId, asset?: Asset) {
    if (!asset) return
    let seen = this.notifiedFailedTakes.get(id)
    for (const version of asset.prefixes ?? []) {
      const upscale = failedUpscaleKey(version)
      if (!version.failure && !upscale) continue
      if (!seen) this.notifiedFailedTakes.set(id, (seen = new Set()))
      if (upscale) seen.add(upscale)
      if (!version.failure) continue
      for (const key of failedTakeKeys(version)) seen.add(key)
    }
    if (asset.failure) {
      if (!seen) this.notifiedFailedTakes.set(id, (seen = new Set()))
      seen.add(assetFailureKey(asset.failure))
    }
  }

  /** But for what its newest take says: the box can say that one later, and until a render asked again is taken. */
  private clearAssetLevelFailures(id: NodeId, asset: Asset) {
    const seen = this.notifiedFailedTakes.get(id)
    if (!seen) return
    const last = asset.prefixes?.at(-1)?.failure
    const kept = last && assetFailureKey(last)
    for (const key of [...seen]) {
      if (key.startsWith("asset:") && key !== kept) seen.delete(key)
    }
  }

  private failed(id: NodeId, name: string, failure: ErrorBody, version?: VersionPrefix) {
    if (this.retired) return
    const { headline } = formatRenderFailure(name, failure)
    const why = this.chatOf(name) ? headline.replace(`${name} didn't render`, `${name} didn't answer`) : headline
    happened({ what: "failed", why, at: this.placeOf(id, version?.number, version?.id) })
  }

  /** Makes the assistant's take `stopped` of box `name` after all. */
  retake(name: string, stopped: string) {
    const take = newTakeId()
    const retaken = new Map(this.retaken.get()).set(stopped, take)
    this.retaken.set(retaken)
    const project = this.projectId
    const patch = { retaken: Object.fromEntries(retaken) }
    if (project && saveRetaken(project, patch.retaken)) this.outbox.add({ view: `${project} retaken`, send: (once, action) => this.client.patchProjectView(project, patch, { once, action }) })
    this.run(name, { take })
  }

  retry(name: string, how: Pick<Also, "asWritten" | "videoMakes"> = {}) {
    const rec = this.get(name)
    if (!rec?.asset) return
    const failed = viewedFailedVersion(rec)
    // Asked again by its run, which holds what it was made with.
    if (failed?.with && failed.run != null) return this.retryRun(rec.id, name, failed.run)
    // Nothing says whether its timeline failed, one shot of it, or the box's own render: what's made next is the timeline's button to say.
    if (rec.asset.will_make && !how.videoMakes) return this.ports.openHere(rec.localName)
    if (this.chatOf(name)) {
      const failed = turnsOf(rec).filter((turn) => turn.failure && turn.asked).at(-1)
      return failed ? this.askAgain(name, failed) : undefined
    }
    const also: Also = rec.asset.fields?.character
      ? {
          characterLook: viewedFailedVersion(rec)?.character_look ?? takeScope(rec).look?.id ?? "default",
          take: newTakeId(),
        }
      : how
    if (!this.ports.machines().length) {
      this.patchUiById(rec.id, { waiting: also })
      return this.ports.askMachine()
    }
    this.run(rec.localName, also)
  }

  /** An upscale of the take `made.of`, a new run each time: beside that take, and no take of its own. */
  private upscale(rec: NodeRecord, also: Also & { with: With }) {
    const waits = !also.on && !this.ports.machines().length
    this.patchUiById(rec.id, { waiting: waits ? also : undefined })
    if (waits) return this.ports.askMachine()
    const [key, take] = [`take-${crypto.randomUUID()}`, newTakeId()]
    const typed = also.asking === undefined ? undefined : this.asking.get().get(also.asking)
    const saying = this.saying(rec.id, { with: also.with })
    let made: With | undefined
    this.start(rec.id, [rec.id], {
      send: (served, write) => this.client.render(this.projectId!, [served], also.on ? [also.on] : [], key, { takes: [take], with: (made ??= this.goingOut(saying).with as With), gpus: also.gpus, ...(also.agreed && { agreed: also.agreed }) }, write),
      done: () => {
        this.readAfter([rec.id])
        if (typed && this.asking.get().get(also.asking!) === typed) this.setAsking(also.asking!, this.getById(rec.id)?.localName ?? rec.localName)
      },
      refused: (error) => {
        this.sayings.delete(saying)
        this.here(`Couldn't upscale ${this.getById(rec.id)?.localName ?? rec.localName}`, error, this.getById(rec.id)?.localName)
      },
    })
  }

  /** Shows take `number` as `upscale` has it, which stands for it from now on; null: as it was made. */
  pickUpscale(name: string, number: number, upscale: string | null) {
    this.pickTake(name, number)
    this.onUpscale(name, "Couldn't choose that size", (served) => this.client.pickUpscale(this.projectId!, served, number, upscale))
  }

  dropUpscale(name: string, upscale: string, called: string) {
    this.onUpscale(name, `Couldn't delete ${called}`, (served) => this.client.moveUpscale(this.projectId!, served, upscale))
  }

  /** One that failed, asked for again as it was. */
  retryUpscale(name: string, run: number) {
    const id = this.get(name)?.id
    if (id) this.retryRun(id, name, run)
  }

  cancelUpscale(name: string, take: string) {
    this.onUpscale(name, "Couldn't cancel the upscale", () => this.client.cancelTakes(this.projectId!, [take]))
  }

  private onUpscale(name: string, failed: string, send: (served: string) => Promise<unknown>, then?: () => void) {
    const rec = this.get(name)
    if (!rec) return
    this.act(rec.id, {
      changes: [],
      atOnce: true,
      send,
      done: () => {
        this.readAfter([rec.id])
        then?.()
      },
      refused: (error) => this.here(failed, error, name),
    })
  }

  private retryRun(id: NodeId, name: string, run: number) {
    const key = `retry-${crypto.randomUUID()}`
    this.act(id, {
      changes: [],
      atOnce: true,
      send: () => this.client.retryRun(this.projectId!, run, key),
      done: () => this.readAfter([id]),
      refused: (error) => this.here(`Couldn't render ${name}`, error, name),
    })
  }

  /** Puts the film of Timeline `name` together, or joins what does that already. `refused`: who is told why it wasn't begun, instead of the person here. */
  join(name: string, refused?: (error: unknown) => void) {
    const rec = this.get(name)
    if (!rec?.asset?.timeline || !this.projectId) return
    const id = rec.id
    this.clearAssetLevelFailures(id, rec.asset)
    this.updateRecord(id, (cur) => ({ ...cur, render: startRenderOverlay(cur.render, {}) }))
    const settle = (ackSeq?: MutationSeq) =>
      this.updateRecord(id, (cur) => ({ ...cur, render: ackRenderOverlay(cur.render, { ackSeq }) }))
    const once = `join-${crypto.randomUUID()}`
    this.start(id, [id], {
      send: (served, write) => this.client.render(this.projectId!, [served], ["local"], once, { join: true }, write),
      done: (_, at) => {
        settle(this.since(id, at))
        this.readAfter([id])
      },
      refused: (error) => {
        settle()
        if (refused) refused(error)
        else if (error !== CANCELED) this.here(`Couldn't put ${name}'s video together`, error, name)
      },
    })
  }

  async estimate(name: string) {
    const rec = this.get(name)
    const project = this.projectId
    if (!rec || !project) return
    const id = rec.id
    const asked = (this.estimating.get(id) ?? 0) + 1
    this.estimating.set(id, asked)
    // One that's still on its way there is asked of as the box, whose words it was made of.
    const open = this.openIn(rec)
    const draft = this.draftsHeld.get(id)?.heard.find((one) => one.id === open && !one.active)?.id
    const fit = await this.client.fit(project, [rec.serverName ?? rec.localName], undefined, draft).catch(() => null)
    const current = this.getById(id)
    if (!current || this.estimating.get(id) !== asked || this.projectId !== project) return
    const found = fit?.estimates?.[0]
    const next = new Map(this.estimates.get())
    if (found) next.set(current.localName, found)
    else next.delete(current.localName)
    this.estimates.set(next)
  }

  machineUp() {
    for (const rec of this.activeRecords()) {
      if (rec.ui.waiting) this.render(rec.localName, rec.ui.waiting)
    }
  }

  private readAfter(ids: (NodeId | undefined)[], fresh = false) {
    const names = [
      ...new Set(
        ids.flatMap((id) => {
          if (!id) return []
          const rec = this.getById(id)
          if (!rec) return []
          return [rec.serverName ?? rec.localName]
        }),
      ),
    ]
    if (!names.length) return
    this.caughtUp()
    this.ports.readAgain(names, fresh)
  }

  // ─── Optimistic Row Patches (`over`) ──────────────────────────────────────

  private overlayPatch(id: NodeId, row: RowEdit, adds?: number): { patchId: number; ack(seq: MutationSeq, etag?: string, unnamed?: boolean): void; drop(): void } {
    const patchId = ++this.nextPatchId
    const rec = this.getById(id)
    if (rec) {
      this.applyOverlayEvent(id, {
        type: "user_overlay_patch",
        patchId,
        row,
        adds,
        baseRev: rec.serverAsset?.etag ?? null,
      })
    }
    return {
      patchId,
      ack: (ackSeq, etag, unnamed) => {
        this.applyOverlayEvent(id, { type: "server_ack", op: "patch", patchId, ackSeq, etag, unnamed })
      },
      drop: () => {
        this.applyOverlayEvent(id, { type: "server_error", op: "patch", patchId, error: null })
        const cur = this.getById(id)
        if (cur) this.reshape(cur.localName)
      },
    }
  }

  /** A change of a box's tool or settings: `row` as it shows meanwhile, `body` as it goes. */
  private patch(
    name: string,
    row: RowEdit,
    body: AssetPatch,
    what: string,
    edit: string,
    then?: { done?(answer: Patched): void; refused?(at?: number): void },
  ) {
    const id = this.get(name)?.id
    if (!id) return
    const saying = this.saying(id, body.fields ?? {})
    let asked: AssetPatch | undefined
    // A star is the box's, whichever draft it says.
    const to = body.tool === undefined && Object.keys(body.fields ?? {}).every((field) => BOX_LEVEL_FIELDS.has(field)) ? null : this.openIn(this.getById(id))
    this.owe(id, to)
    this.over<Patched>(
      name,
      row,
      (served, write) => this.sendWords(served, to, (asked ??= body.fields ? { ...body, fields: this.goAll(id, this.goingOut(saying)) } : body), write),
      what,
      edit,
      {
        ...then,
        changes: [id],
        done: (answer) => {
          this.answered(id, to, answer)
          this.went(id, saying.fields)
          then?.done?.(answer)
        },
        refused: (error, at) => {
          this.isGone(id, to, error)
          this.answered(id, to)
          this.disown(id, this.goingOut(saying))
          then?.refused?.(at)
        },
        gone: () => this.answered(id, to),
      },
    )
    this.oweNames(id, saying.fields, edit)
  }

  private over<T extends object>(
    name: string,
    row: RowEdit | null,
    send: (served: string, write: Write, show: (row: Partial<Asset>) => void) => Promise<T | null>,
    what: string,
    edit: string | undefined,
    then?: Pick<Action, "until" | "changes" | "brings" | "atOnce"> & { adds?: number; done?(answer: T): void; refused?(error: unknown, at?: number): void; gone?(): void },
  ) {
    const rec = this.get(name)
    if (!rec?.asset) return
    const id = rec.id
    let shown = row ? this.overlayPatch(id, row, then?.adds) : undefined
    const show = (later: Partial<Asset>) => {
      if (!shown && this.getById(id)) shown = this.overlayPatch(id, later)
    }
    this.act<T | null>(id, {
      changes: then?.changes ?? [takesOf(id)],
      send: (served, write) => send(served, write, show),
      until: then?.until,
      brings: then?.brings,
      atOnce: then?.atOnce,
      edit,
      done: (answer, at) => {
        if (!answer) return void (edit && this.history.forget(edit))
        const etag = "etag" in answer && typeof answer.etag === "string" ? answer.etag : undefined
        const ackSeq = this.since(id, at)
        if (shown) shown.ack(ackSeq, etag, at === undefined)
        else if (etag) this.applyOverlayEvent(id, { type: "server_ack", op: "patch", ackSeq, etag })
        this.readAfter([id])
        then?.done?.(answer)
      },
      refused: (error, at) => {
        shown?.drop()
        if (edit) this.history.forget(edit)
        if (!tookBack(error) && !isDraftUnknown(error)) this.here(`Couldn't ${what} ${name}`, error, name)
        then?.refused?.(error, at)
      },
      gone: () => {
        shown?.drop()
        if (edit) this.history.forget(edit)
        then?.gone?.()
      },
    })
  }

  /** What Calcifer calls take `number`, once it's asked: one of the page's own is numbered when it's saved. */
  private numberOf(rec: NodeRecord, number: number): () => number {
    const file = this.files.get(rec.asset?.prefixes?.find((held) => held.number === number)?.main?.sha256)
    return () => file?.take ?? number
  }

  discardTake(name: string, number: number) {
    const rec = this.get(name)
    const asset = rec?.asset
    if (!rec || !asset?.prefixes?.some((held) => held.number === number)) return
    const key = rec.localName
    const targetVersion = asset.prefixes.find((held) => held.number === number)
    if (this.takeBack(targetVersion?.main?.sha256)) return
    const succeededCount = asset.prefixes.filter((held) => !held.failure).length
    if (
      !asset.tool &&
      !asset.fields?.character &&
      asset.kind !== "text" &&
      !targetVersion?.failure &&
      succeededCount === 1 &&
      !asset.making?.length
    ) {
      const open = this.inPlace?.name === key
      this.remove([key])
      if (open) this.ports.leaveHere()
      return
    }
    const edit = this.stepNode(key, `Discarded ${asset.noun} ${number} of ${key}`)
    this.dropTake(key, number, edit)
  }

  private dropTake(key: string, number: number, edit: string) {
    const rec = this.get(key)
    const asset = rec?.asset
    const targetVersion = asset?.prefixes?.find((held) => held.number === number)
    const left = asset?.prefixes?.filter((held) => held.number !== number)
    if (!rec || !asset || !left) return
    const approved = asset.approved === number
    const nextStanding = [...left].reverse().find((held) => !held.failure)?.number
    let nextFields: Asset["fields"] | undefined
    if (asset.fields?.character && targetVersion?.id) {
      const currentChar = characterOf(valueIn(rec, "character"))
      if (currentChar?.looks.some((look) => look.takes.some((take) => take.id === targetVersion.id))) {
        nextFields = {
          ...asset.fields,
          character: {
            ...currentChar,
            looks: currentChar.looks.map((look) => {
              if (!look.takes.some((take) => take.id === targetVersion.id)) return look
              const takes = look.takes.filter((take) => take.id !== targetVersion.id)
              if (look.approved === targetVersion.id) {
                const { approved: _a, description: _d, ...rest } = look
                return { ...rest, takes }
              }
              return { ...look, takes }
            }),
          } as unknown as NonNullable<Asset["fields"]>[string],
        }
      }
    }
    const gone: Partial<Asset> = {
      prefixes: left,
      versions: left.length,
      version: asset.version === number ? nextStanding : asset.version,
      ...(approved ? { approved: undefined, pinned: false } : {}),
      ...(nextFields ? { fields: nextFields } : {}),
    }
    const wasViewed = rec.ui.viewed === number
    const wasPreview = Boolean(targetVersion?.id && rec.ui.characterPreview === targetVersion.id)
    const backToDraft = wasViewed && !nextStanding && !asset.sha256 && Boolean(asset.tool) && !asset.timeline
    this.patchUiById(rec.id, {
      viewed: wasViewed ? undefined : rec.ui.viewed,
      ...(wasPreview ? { characterPreview: undefined } : {}),
      ...(backToDraft && !onTimeline(rec) ? { hereWords: true } : {}),
    })
    if (backToDraft && canDraftNewTake(asset)) {
      this.ensureDraftForId(rec.id)
    }
    const saved = this.numberOf(rec, number)
    this.over(
      key,
      gone,
      (served, write) => this.client.discardVersion(this.projectId!, served, saved(), write),
      `discard ${asset.noun} ${number} of`,
      edit,
    )
  }

  movedOut(from: string, number: number, to: string, edit: string) {
    const rec = this.get(from)
    const asset = rec?.asset
    if (!rec || !asset?.prefixes?.some((held) => held.number === number)) return
    const key = rec.localName
    const named = (mention: string, reader: string) => {
      const version = versionOf(mention)
      return version?.number === number && (nameKey(version.name) === nameKey(key) || (reader === key && isSelf(version.name)))
    }
    const renamed = (value: unknown, reader: string): unknown =>
      typeof value === "string"
        ? value.replace(/<([^<>\s]+)>/g, (whole, mention: string) =>
            named(mention, reader) ? `<${rolePrefixOf(mention)}${to}>` : whole,
          )
        : Array.isArray(value)
          ? value.map((item) => renamed(item, reader))
          : value && typeof value === "object"
            ? Object.fromEntries(Object.entries(value).map(([field, item]) => [field, renamed(item, reader)]))
            : value
    const readers: { name: string; next: Record<string, unknown> }[] = []
    for (const cur of this.activeRecords()) {
      if (!cur.asset || cur.localName === to) continue
      const fields = valuesOf(cur)
      const next = Object.fromEntries(
        Object.entries(fields).flatMap(([field, value]) =>
          JSON.stringify(renamed(value, cur.localName)) === JSON.stringify(value)
            ? []
            : [[field, renamed(value, cur.localName)]],
        ),
      )
      if (Object.keys(next).length) readers.push({ name: cur.localName, next })
    }
    this.joinStep(edit, [key, ...readers.map((one) => one.name)])
    this.dropTake(key, number, edit)
    for (const one of readers) void this.write(one.name, one.next, `update the prompt in ${one.name}`, { edit })
  }

  joins(name: string): boolean {
    const asset = this.get(name)?.asset
    return Boolean(asset && !asset.tool && !asset.timeline && !asset.fields?.character && ["image", "video", "audio"].includes(asset.kind))
  }

  joinVersion(name: string, main: MainFile, source: string, what: string, merged?: string): boolean {
    const rec = this.get(name)
    const asset = rec?.asset
    if (!rec || !asset) return false
    const key = rec.localName
    if ([asset.sha256, ...(asset.prefixes ?? []).map((held) => held.main?.sha256)].includes(main.sha256)) {
      this.here(`${name} already has that ${main.field}`, undefined, name)
      return false
    }
    const { number, row } = nextTake({ ...rec, asset }, main)
    const edit = merged ?? this.stepNode(key, `Added ${what} to ${key}`)
    this.over<VersionMoved>(
      key,
      row,
      (served, write) => this.client.addVersion(this.projectId!, served, source, write),
      "add to",
      edit,
      {
        done: (answer) => {
          const cur = this.getById(rec.id)
          if (!answer.already && cur) this.view(cur.localName, answer.number)
        },
        adds: number,
      },
    )
    this.view(key, number)
    return true
  }

  /** A file dropped on a box: its next take, on the screen at once, and saved once `bytes` has it with Calcifer. */
  dropVersion(id: NodeId, what: string, main: Omit<MainFile, "sha256" | "path">, read: Read, bytes: Bytes) {
    const rec = this.getById(id)
    if (!rec?.asset) return
    const key = rec.localName
    const { viewed } = rec.ui
    const here = this.files.add(read.file)
    const { number, row } = nextTake({ ...rec, asset: rec.asset }, { ...main, sha256: here, path: "" })
    const edit = this.stepNode(key, `Added ${what} to ${key}`)
    let source = ""
    const undo = () => {
      this.takeLost(id, number, here)
      const now = this.getById(id)
      if (now?.ui.viewed === number) this.view(now.localName, viewed)
    }
    this.over<VersionMoved>(
      key,
      row,
      (served, write) => this.client.addVersion(this.projectId!, served, source, write),
      "add to",
      edit,
      {
        until: this.uploading(here, edit, async (signal, again) => { source = await bytes(signal, again) }),
        brings: () => what,
        adds: number,
        done: (answer) => {
          this.files.saved(here, source)
          this.takeSaved(id, number, read.file, answer.number)
          const now = this.getById(id)
          if (now?.ui.viewed === number) this.view(now.localName, answer.number)
          if (!answer.already) return
          this.history.forget(edit)
          this.here(`${now?.localName ?? key} already has that ${main.field}`, undefined, now?.localName ?? key)
        },
        refused: undo,
        gone: undo,
      },
    )
    this.pickTake(key, number)
    void read.picturing?.then(() => this.redraw([here, source]))
  }

  /** Take `number` of the page's own is Calcifer's now, as take `as`: what boxes say of it that hasn't gone yet says so. */
  private takeSaved(id: NodeId, number: number, file: PageFile, as: number) {
    file.take = as
    if (as !== number) this.sayOtherwise((mention, said) => (said?.id === id && said.number === number ? mention.replace(`.${number}`, `.${as}`) : mention))
  }

  /** Take `number` won't be: no box says it. */
  private takeLost(id: NodeId, number: number, here: string) {
    this.sayOtherwise((mention, said) => (said?.id === id && said.number === number ? null : mention))
    this.files.drop(here)
  }

  /** What `bytes` brings to Calcifer for `edit`, shown from here meanwhile. It can be taken back until it's all there. */
  private uploading(here: string, edit: string, bytes: (...of: Parameters<Bytes>) => Promise<unknown>): Action["until"] {
    let tries = 0
    return (refusal) => {
      if (refusal && (!notHeld(refusal) || ++tries > UPLOADS_AGAIN)) return
      const stop = new AbortController()
      const signal = AbortSignal.any([stop.signal, this.signal])
      this.uploads.set(here, { stop, edit })
      return raceAbort(bytes(signal, Boolean(refusal)), signal).finally(() => this.uploads.delete(here))
    }
  }

  /** Stops the upload of a file only this page has, and takes back what it was for. Whether it was in time: later, it's a change like any other. */
  private takeBack(here: string | null | undefined): boolean {
    const upload = here && this.uploads.get(here)
    if (upload) upload.stop.abort()
    return Boolean(upload)
  }

  /** Calcifer has a dropped box's file too, as `digest`. */
  private fileSaved(id: NodeId, here: string, digest: string) {
    this.files.saved(here, digest)
    const rec = this.getById(id)
    const asset = rec?.asset
    const sha256 = hexOf(digest)
    if (!asset) return
    this.patchCreatingAsset(rec.localName, { ...asset, sha256, prefixes: asset.prefixes?.map((held) => (held.main?.sha256 === here ? { ...held, main: { ...held.main, sha256 } } : held)) })
  }

  /** What this page draws of a file itself is let go, or can't be read (any more): from now on it's as Calcifer draws it. */
  lostFile(sha256: string) {
    const of = this.files.get(sha256)?.of?.sha256 ?? sha256
    const names = this.files.drop(of)
    if (names.length) queueMicrotask(() => this.redraw([...names, sha256]))
  }

  /** Draws the boxes again that show any of `files`: there's more, or less, to draw them from. */
  redraw(files: string[]) {
    this.filesChanged.set(this.filesChanged.get() + 1)
    const names = files.map(hexOf)
    for (const rec of [...this.activeRecords()]) {
      if ([rec.asset?.sha256, ...(rec.asset?.prefixes ?? []).map((held) => held.main?.sha256)].some((sha256) => sha256 && names.includes(sha256))) {
        this.updateRecord(rec.id, (cur) => ({ ...cur }))
      }
    }
  }

  takePicture(name: string, file: CarriedFile): boolean {
    const rec = this.get(name)
    const asset = rec?.asset
    if (!rec || !asset || asset.timeline || madeHere(asset.tool)) return false
    const key = rec.localName
    if (asset.fields?.character) {
      const source = file.from && this.get(file.from)
      const version = source
        ? file.number
          ? versionIn(source.asset, file.number)
          : source.asset?.prefixes?.find((held) => !held.failure && held.main?.sha256 === file.sha256)
        : undefined
      if (source && version?.main && version.main.sha256 === file.sha256) addPhotos(this, rec.id, [`${source.localName}.${version.number}`])
      else this.here("Choose a saved photo.")
      return true
    }
    if (!asset.tool && asset.kind !== file.field) {
      this.here(`${key} is ${indefiniteArticle(asset.kind)} ${asset.kind} box, so it can't take ${indefiniteArticle(file.field)} ${file.field}`)
      return true
    }
    const own = file.from !== undefined && nameKey(file.from) === nameKey(key)
    if (this.joins(key)) {
      if (!own) this.joinVersion(key, { output: file.field, sha256: file.sha256, field: file.field, path: "" }, file.sha256, file.name)
      return true
    }
    this.takeInto(key, [file.from && file.number ? mentionFrom(key, file.from, file.number) : file.name])
    return true
  }

  // ─── Tools, Pinning, & Starring ───────────────────────────────────────────

  /** Whether a take of box `name` can be begun: it has a model, or it's a file and there's one for it. */
  startsTakes(name: string): boolean {
    const asset = this.get(name)?.asset
    return canDraftNewTake(asset) || Boolean(asset && !asset.tool && !asset.fields?.character && holdsPictures(asset) && this.modelOf(asset.kind))
  }

  /** A new take of box `name`. A file gets the model that the project's newest box of its kind has, and its words begin with it as the one to change. */
  startTake(name: string) {
    const asset = this.get(name)?.asset
    const model = asset && !asset.tool ? this.modelOf(asset.kind) : undefined
    if (model) this.putTool(name, model)
    void this.newDraftTake(name)
  }

  private modelOf(kind: string): Tool | undefined {
    const entry = paletteEntries([...this.tools.get().values()]).find((held) => held.key === kind)
    return entry && modelFor(entry, this.boxes())
  }

  /** `model` on box `name`, as what makes a box of its kind. */
  putTool(name: string, model: Tool) {
    const rec = this.get(name)
    if (!rec?.asset || rec.asset.tool === model.id || !toolFitsNode(model, rec.asset)) return
    const key = rec.localName
    const tool = asKind(model, rec.asset.kind)
    void this.save(key)
    const step = goingOn(rec.asset, valuesOf(rec), lookupTool(this.tools.get(), rec.asset.tool, rec.asset.kind), tool, rec.ui.viewed)
    this.retool(rec.id, key, step, `Switched ${key} to ${toolName(tool)}`)
    if (step.lost.length) this.here(`${toolName(tool)} doesn't take ${step.lost.join(" or ")}`, undefined, key)
    this.syncActiveDraftFromLive(rec.id)
    if (tool.makes === "image" && holdsPictures(rec.asset)) this.patchUiById(rec.id, { hereWords: undefined })
  }

  /** One more of take `number`: its own words, model and settings, whatever the box says by now, with a new seed. A file nobody rendered has
   *  none, so its next take is written first. */
  async again(name: string, number: number) {
    const id = this.idOf(name)
    if (!id) return
    const inputs = (await this.fetchVersionInputs(id)).get(number)
    const rec = this.getById(id)
    if (!this.active || !rec?.asset || !canDraftNewTake(rec.asset)) return
    // Somebody has begun to write meanwhile: that's what they want now.
    if (rec.ui.hereWords) return
    if (!inputs?.fields) return void this.newDraftTake(rec.localName)
    const { seed: _, ...fields } = inputs.fields
    const source = resolveInheritedVersionState({ ...inputs, fields }, this.liveSeedFor(rec), this.tools.get())
    const created = createDraftTake(this.draftTakes.get(id) ?? EMPTY_NODE_DRAFTS, source, undefined, undefined, this.highestTakeNumberOf(rec))
    this.switchTo(id, created.state)
    this.run(rec.localName)
  }

  /** A draft that goes on from the end of take `number`, with its model and settings: what happens next is still to be written. */
  async goOn(name: string, number: number) {
    const id = this.idOf(name)
    if (!id) return
    const writing = Boolean(this.getById(id)?.ui.hereWords)
    const inputs = (await this.fetchVersionInputs(id)).get(number)
    const rec = this.getById(id)
    const film = versionIn(rec?.asset, number)?.main
    if (!this.active || !rec?.asset || !film || !canDraftNewTake(rec.asset) || (rec.ui.hereWords && !writing)) return
    if (writing && !watched(rec)) this.ensureDraftForId(id)
    // Made by what can't go on from a take, it's gone on from by the box's own model.
    const made = resolveInheritedVersionState(inputs, this.liveSeedFor(rec), this.tools.get())
    const { tool, fields } = lookupTool(this.tools.get(), made.tool, rec.asset.kind)?.pickup ? made : this.liveSeedFor(rec)
    const settings = Object.entries(fields).filter(([field, value]) => field !== "seed" && field !== "enhanced" && !isLength(field) && !textsIn(value).some((text) => mentionsIn(text).length))
    const said = mainText(lookupTool(this.tools.get(), tool, rec.asset.kind)?.fields ?? [])?.field ?? "prompt"
    const pickup = { take: `<${rec.localName}.${number}>`, out_frame: framesIn(film, FPS) }
    const created = createDraftTake(this.draftTakes.get(id) ?? EMPTY_NODE_DRAFTS, { tool, fields: { ...Object.fromEntries(settings), [said]: "", pickup } }, undefined, undefined, this.highestTakeNumberOf(rec))
    this.switchTo(id, created.state)
  }

  /** What the draft of box `name` goes on from, and at which of its frames; only what it's `called` where that isn't there any more. */
  goesOnFrom(name: string, takes?: unknown): { called: string; film?: GoesOnFrom } | null {
    const rec = this.get(name)
    const goes = rec?.asset?.tool && lookupTool(this.tools.get(), rec.asset.tool, rec.asset.kind)?.pickup
    const pickup = takes ?? (goes ? this.valueOf(name, "pickup") : undefined)
    if (!rec || !pickup || typeof pickup !== "object") return null
    const { take, out_frame } = pickup as Partial<Pickup>
    const mention = mentionsIn(String(take ?? ""))[0]
    const file = mention && this.fileOf(mention, name)
    const from = mention && this.mentionOf(mention, name)
    if (!from || !file || file.field !== "video" || typeof out_frame !== "number") {
      const [of, number] = String(take ?? "").replace(/^<|>$/g, "").split(/\.(?=\d+$)/)
      return { called: nameKey(of) === nameKey(rec!.localName) ? `v${number}` : of }
    }
    const fps = file.fps ?? FPS
    const frames = framesIn(file, fps)
    const called = from.name === rec!.localName ? `v${from.number}` : from.name
    return { called, film: { sha256: file.sha256, path: file.absent ? undefined : file.path, fps, frames, out_frame: Math.min(out_frame, frames) } }
  }

  /** At another of its frames, or not at all. */
  goOnAt(name: string, out_frame: number | null) {
    if (out_frame === null) return void this.setFields(name, { pickup: null })
    const pickup = this.valueOf(name, "pickup")
    if (pickup && typeof pickup === "object") void this.setFields(name, { pickup: { ...pickup, out_frame } })
  }

  /** The words before a mention that box `name` can say: its model's, and what works on something finished, of any package, each once. */
  keywordsOf(name: string): NonNullable<Tool["workflows"]> {
    const asset = this.get(name)?.asset
    const own = asset?.tool ? lookupTool(this.tools.get(), asset.tool, asset.kind) : undefined
    if (!asset || !own || own.function || isAutoTool(own.id) || valuesOf(this.get(name)!).video_timeline != null) return []
    const finishing = [...this.tools.get().values()].flatMap((tool) => {
      // One that asks for more than the file is a button's: Retake needs its seconds.
      const asksMore = (flow: { field: string }) => tool.fields.some((field) => field.required && field.field !== flow.field)
      return tool.function ? (tool.workflows ?? []).filter((flow) => flow.on_take && !asksMore(flow)) : []
    })
    const all = [...(own.workflows ?? []), ...finishing].filter((flow) => flow.makes === asset.kind)
    return all.filter((flow, i) => all.findIndex((other) => other.keyword === flow.keyword && other.kinds.join() === flow.kinds.join()) === i)
  }

  /** What a box's mention is to a keyword (`Workflow.kinds`). */
  private wordKindOf(mention: string, name: string): string | undefined {
    const said = this.mentionOf(mention, name)
    return said && characterOf(this.valueOf(said.name, "character")) ? "character" : this.kindOf(mention, name)
  }

  /** The clips that the words of box `name` only mention, which a new video is made with, and the word that has the one clip itself changed. */
  wordsTakenFor(name: string): { clips: string[]; change?: string } | null {
    const rec = this.get(name)
    const flows = this.keywordsOf(name)
    if (!rec?.asset?.tool || !flows.length) return null
    const said = mentionsIn(String(textsIn(valuesOf(rec)[this.promptOf(rec.asset.tool, rec.asset.kind)]).join(" ")))
    if (rec.asset.runs?.by === "keyword") return null
    const reads = mainText(this.toolFieldsOf(name))
    if (rec.asset.kind !== "video" || (reads?.takes && !reads.takes.includes("video"))) return null
    const clips = said.filter((mention) => mentionRoleOf(mention).kind === "reference" && !framePointOf(mention) && this.wordKindOf(mention, name) === "video")
    const names = new Set(clips.map(baseOf))
    const change = names.size === 1 ? flows.find((flow) => flow.bare && flow.kinds.includes("video"))?.keyword : undefined
    return clips.length ? { clips: [...names], change } : null
  }

  /** The word that box `name` runs another package by, and whose it is, as Calcifer says it. */
  runsElsewhere(name: string): { keyword: string; by: string } | null {
    const asset = this.get(name)?.asset
    const { tool, keyword } = asset?.runs ?? {}
    if (!asset?.tool || !tool || !keyword) return null
    const runs = lookupTool(this.tools.get(), tool, asset.kind)
    const by = runs?.package || tool.split("/").slice(0, -1).join("/")
    return by === (lookupTool(this.tools.get(), asset.tool, asset.kind)?.package ?? asset.tool) ? null : { keyword, by: runs?.package_title || by }
  }

  /** The one clip that box `name` mentions is what it changes from now on, trim and all: `<Edit:Clip>`. */
  changeClip(name: string) {
    const taken = this.wordsTakenFor(name)
    const rec = this.get(name)
    if (!taken?.change || !rec?.asset?.tool) return
    const field = this.promptOf(rec.asset.tool, rec.asset.kind)
    let first: string | undefined
    const words = mentionsSaid(valuesOf(rec)[field], (mention) => {
      const its = mentionRoleOf(mention).kind === "reference" && baseOf(mention) === taken.clips[0] && !framePointOf(mention)
      return its && (first ??= mention) === mention ? `${taken.change}:${mention}` : mention
    })
    void this.save(rec.localName)
    this.setFields(rec.localName, { [field]: words })
  }

  /** A box of `action`'s tool beside `name`, on its take `number` alone: filled in, nothing rendered, one step to undo. It opens, as it's what comes next. */
  makeFromTake(name: string, number: number | undefined, action: TakeAction) {
    const rec = this.get(name)
    if (!rec?.asset) return
    const from = rec.localName
    // A Character is meant by its name, whichever of its sheets is shown.
    const take = number === undefined || rec.asset.fields?.character ? `<${from}>` : `<${from}.${number}>`
    const made = this.placeBeside(from, action.tool, asName(`${from} ${action.label.toLowerCase()}`), takeIn(action.tool, action.field, take, action.sets))
    if (made) this.ports.openHere(made)
  }

  /** A new video beside the Timeline `name`, with the model the newest video has, `seconds` long. Its name. */
  addShot(name: string, seconds?: number): string | undefined {
    const model = this.modelOf("video")
    if (!model) return void this.here("No model for videos is installed")
    const tool = asKind(model, "video")
    const lasts = tool.fields.find((field) => field.role === "duration")
    return this.placeBeside(name, tool, "Shot", seconds && lasts ? { [lasts.field]: seconds } : {})
  }

  /** What the box of a step back is called now; none if it's gone. */
  nameAt({ path, box }: Step): string | undefined {
    const known = box && this.getById(box as NodeId)?.localName
    if (known && this.idOf(known) === box) return known
    const called = decodeURIComponent(path.split("/nodes/")[1] ?? "")
    return called && this.get(called) ? called : undefined
  }

  /** Where the Timeline that's open is now. */
  timelineAt: (() => TimelinePlace) | undefined
  /** How each box was as Focus left it: gone back to, it's so again. */
  private leftIn = new Map<NodeId, { ui: Partial<NodeUiState>; viewed?: number; newer?: boolean; draft?: string; newest: number }>()

  /** Focus leaves box `name`: how it is, for whoever comes back. */
  leaves(name: string) {
    const rec = this.get(name)
    if (!rec) return
    const { viewed, newer, hereWords, focusTab, characterLook, characterDraft, characterPreview, characterSheet } = rec.ui
    const writing = Boolean(hereWords) && !watched(rec)
    this.leftIn.set(rec.id, { ui: { focusTab, characterLook, characterDraft, characterPreview, characterSheet }, viewed, newer, newest: newestOf(rec), draft: writing ? (this.draftTakes.get(rec.id)?.activeDraftId ?? "") : undefined })
    if (isEdit(rec.asset) && this.timelineAt) this.patchUiById(rec.id, { leftAt: this.timelineAt() })
  }

  /** Box `name`, just opened, is as it was left: the take that was looked at, or the draft that was written. A take made since is the newer thing to see. */
  asLeft(name: string) {
    const rec = this.get(name)
    const left = rec && this.leftIn.get(rec.id)
    if (!rec || !left) return
    const since = newestOf(rec) > left.newest
    const { focusTab, characterLook } = left.ui
    this.patchUiById(rec.id, since ? { focusTab, characterLook } : left.ui)
    if (since) return
    if (left.draft !== undefined) {
      if (left.draft && this.draftTakes.get(rec.id)?.drafts.some(({ id }) => id === left.draft)) this.selectDraftTake(rec.localName, left.draft)
      else this.openDraft(rec.localName)
    } else if (left.viewed !== undefined && rec.asset?.prefixes?.some(({ number }) => number === left.viewed)) {
      this.view(rec.localName, left.viewed)
      if (left.newer) this.patchUiById(rec.id, { newer: true })
    }
  }

  /** A box of `tool` beside box `from`, called `called` or near it: its name. */
  private placeBeside(from: string, tool: Tool, called: string, fields: Record<string, unknown> = {}): string | undefined {
    const pose = this.poseOf(from)
    const project = this.projectId
    if (!pose || !project) return
    const row: Asset = {
      name: "",
      standing: "missing",
      kind: tool.makes,
      noun: tool.makes === "video" ? "take" : "version",
      tool: tool.id,
      versions: 0,
      last_number: 0,
      status: "",
      fields: { ...startingFields(tool), ...fields, node_kind: tool.makes },
      chosen: [],
    }
    const bounded = clampCardBox({ x: Math.round(pose.x + pose.w + GAP_BESIDE), y: Math.round(pose.y), w: widthFor({ asset: row } as NodeRecord) })
    const once = `asset-${crypto.randomUUID()}`
    return this.place(
      called,
      { asset: row },
      { x: bounded.x, y: bounded.y },
      (clear, write, pushes, fields) =>
        this.client.newAsset(project, once, { tool: tool.id, name: called, fields, kind: tool.makes, at: clear, moves: pushes.moves, placed: pushes.placed }, write),
      (error) => this.here(`Couldn't make a box from ${from}`, error, from),
    )
  }

  private retool(id: NodeId, key: string, step: ToolStep, words: string): void {
    const edit = this.stepNode(key, words)
    const touched = new Set([...Object.keys(step.fields), ...Object.keys(step.row.fields ?? {})])
    const pruneTyped = this.pruneTouchedFields(id, touched)
    this.patch(
      key,
      step.row,
      { tool: step.tool, fields: step.fields },
      "change the tool on",
      edit,
      {
        done: (answer) => {
          pruneTyped()
          this.warn(key, answer.warnings)
        },
      },
    )
    this.reshape(key)
  }

  pin(name: string, number: number, edit?: string) {
    const rec = this.get(name)
    if (!rec) return
    const key = rec.localName
    this.patchUiById(rec.id, { hereWords: undefined, viewed: undefined })
    const noun = rec.asset?.noun ?? "version"
    const by = edit ?? this.stepNode(key, `Approved ${noun} ${number} of ${key}`)
    const saved = this.numberOf(rec, number)
    this.over(
      key,
      { pinned: true, approved: number, version: number },
      (served, write) => this.client.approve(this.projectId!, served, String(saved()), write),
      "approve",
      by,
    )
  }

  star(name: string, on: boolean) {
    const rec = this.get(name)
    if (!rec) return
    const key = rec.localName
    const edit = this.stepNode(key, `${on ? "Starred" : "Unstarred"} ${key}`)
    this.patch(
      key,
      { starred: on },
      { fields: { starred: on || null } },
      on ? "star" : "unstar",
      edit,
    )
  }

  toggleApproved(name: string, number: number) {
    this.looked(name)
    const rec = this.get(name)
    const asset = rec?.asset
    if (rec && asset?.fields?.character) {
      const { versions, look } = takeScope(rec)
      const id = versions.find(v => v.number === number)?.id
      if (id && look && look.approved !== id) {
        void updateCharacter(this, rec.id, editLook(look.id, current =>
          current.takes.some(t => t.id === id) ? { ...current, approved: id, description: undefined } : current))
      }
      return
    }
    if (asset?.prefixes?.find((held) => held.number === number)?.failure) return
    if (asset?.pinned && asset.approved === number) {
      this.unpin(name)
      this.view(name, number)
      return
    }
    if (asset?.kind === "image") return this.selectVersion(name, number)
    this.pin(name, number)
  }

  unpin(name: string) {
    const rec = this.get(name)
    if (!rec) return
    const key = rec.localName
    const edit = this.stepNode(key, `Unapproved ${key}`)
    this.over(
      key,
      { pinned: false, approved: undefined },
      (served, write) => this.client.unpin(this.projectId!, served, write),
      "unapprove",
      edit,
    )
  }

  markSeen(name: string, number: number) {
    const asset = this.get(name)?.asset
    if (!asset?.unseen?.includes(number)) return
    this.over(
      name,
      ({ unseen }) => ({ unseen: unseen?.filter((held) => held !== number) }),
      (served, write) => this.client.seen(this.projectId!, served, number, write).then(() => ({})),
      `mark ${asset.noun} ${number} as seen on`,
      undefined,
    )
  }

  /** Cancels are never held up by an upload, and a render that waits for one is never sent. */
  cancelTake(name: string, take: Taking) {
    const rec = this.get(name)
    const asset = rec?.asset
    const project = this.projectId
    if (!rec || !asset || !project) return
    if (take.id && (suppressedTakesOf(rec).has(take.id) || this.outbox.giveUp(CANCELED, take.id))) return
    const id = rec.id
    // A chat's answer by its take: that also stops what it calls for, and offers to go on (cl-1486).
    const run = take.id && this.chatOf(name) ? undefined : take.run
    const priorRun = run !== undefined ? (this.runs.get(run) ?? (rec.run?.number === run ? rec.run : undefined)) : undefined
    if (priorRun && (priorRun.cancel_requested || settled(priorRun))) return

    const wasWatch = watched(rec)?.id === take.id ? watchTakeOf(rec) : undefined
    const removedTaking = optimisticTakesOf(rec).find((held) => held.id === take.id)
    const priorCanceling = isRenderCanceling(rec)

    const remainingOptimistic = optimisticTakesOf(rec).filter((held) => held.id !== take.id)
    const suppressed = suppressedTakesOf(rec)
    const otherTakes =
      (asset.takes ?? []).some((held) => held.id !== take.id && !suppressed.has(held.id)) ||
      remainingOptimistic.length > 0
    const isSoleWork =
      run !== undefined
        ? (asset.making ?? []).every((num) => num === run) && !otherTakes
        : !asset.making?.length && !otherTakes

    let optimistic: Run | undefined
    if (run !== undefined && priorRun) {
      optimistic = { ...priorRun, cancel_requested: true }
      this.runs.set(run, optimistic)
    }

    this.updateRecord(id, (cur) => ({
      ...cur,
      render: cancelTakeOptimistic(cur.render, {
        takeId: take.id,
        clearWatch: wasWatch !== undefined,
        isSoleWork,
        runNumber: run,
      }),
      ...(optimistic && cur.run?.number === run ? { run: optimistic } : {}),
      ...(take.id && cur.ui.characterPreview === take.id ? { ui: { ...cur.ui, characterPreview: undefined } } : {}),
    }))
    this.settleDrafts(id)

    const making = take.id ? null : ({ making }: Asset) => ({ making: making?.filter((num) => num !== take.run) })
    const send =
      run !== undefined
        ? (_: string, write: Write) => this.client.cancelRun({ project, run }, write.once)
        : (_: string, write: Write) => this.client.cancelTakes(project, [take.id], write.once).then((): Partial<Run> => ({}))
    this.over<Partial<Run>>(
      rec.localName,
      making,
      send,
      run !== undefined ? `cancel run ${this.runName(run)} of` : "cancel a take of",
      undefined,
      {
        changes: [],
        atOnce: true,
        done: (answer) => {
          if (answer.id && typeof answer.number === "number" && answer.status) this.applyRun(answer as Run)
        },
        refused: () => {
          const current = this.getById(id)
          if (!current) return
          const latestRun = run !== undefined ? this.runs.get(run) : undefined
          const runSettled = Boolean(latestRun && settled(latestRun))
          let restoreRun = false
          if (run !== undefined && priorRun && optimistic) {
            if (this.runs.get(run) === optimistic) this.runs.set(run, priorRun)
            if (current.run === optimistic) restoreRun = true
          }
          this.updateRecord(id, (cur) => ({
            ...cur,
            render: revertCancelTakeOverlay(cur.render, {
              takeId: take.id,
              wasWatch,
              removedTake: removedTaking,
              priorCanceling,
              runSettled,
            }),
            ...(restoreRun && priorRun ? { run: priorRun } : {}),
          }))
        },
      },
    )
  }

  /** Box `name`'s waiting render goes without its prompt's rewriter, which has no room. The next one asks for it again. */
  sendAsWritten(name: string) {
    const rec = this.get(name)
    if (!rec) return
    this.act(rec.id, {
      changes: [],
      atOnce: true,
      send: (served, write) => this.client.asWritten(this.projectId!, served, write.once),
      refused: (error) => this.here(`Couldn't render ${name}`, error, name),
    })
  }

  /** Box `name`'s waiting render may download what the person was `shown` to this computer; with `budget`, Cozy's models may take that many
   *  bytes of it from now on. If something else is asked for by now, that's refused, and its box asks anew. */
  agreeToDownloads(name: string, shown?: Pick<Asks, "bytes" | "models">, budget?: number) {
    const rec = this.get(name)
    if (!rec) return
    this.act(rec.id, {
      changes: [],
      atOnce: true,
      send: (served, write) => this.client.agreeToDownloads(this.projectId!, served, shown, budget, write.once),
      refused: (error) => this.here(`Couldn't go on with ${name}`, error, name),
    })
  }

  cancelRender(name: string) {
    const rec = this.get(name)
    if (!rec || isRenderCanceling(rec)) return
    const id = rec.id
    const busy = Boolean(
      rec.asset?.making?.length ||
        rec.asset?.takes?.length ||
        rec.asset?.standing === "making" ||
        rec.ui.queued ||
        isRenderAsked(rec) ||
        (rec.run && !settled(rec.run)),
    )
    const going = [...takingOf(rec), ...(rec.asset?.prefixes ?? []).flatMap((take) => take.upscaling ?? [])]
    const priorRun = rec.run && !settled(rec.run) && !rec.run.cancel_requested ? rec.run : undefined
    const optimisticRun = priorRun ? { ...priorRun, cancel_requested: true } : undefined
    if (optimisticRun) this.runs.set(optimisticRun.number, optimisticRun)

    this.updateRecord(id, (cur) => ({
      ...cur,
      render: cancelRenderOptimistic(cur.render, {
        busy,
        clearWatch: cur.asset?.kind === "image",
        runNumber: optimisticRun?.number ?? cur.run?.number,
      }),
      ...(optimisticRun ? { run: optimisticRun } : {}),
    }))

    this.outbox.giveUp(CANCELED, id)
    this.act(id, {
      changes: [],
      atOnce: true,
      send: (served, write) => this.client.cancelRender(this.projectId!, [served], write.once),
      done: (answer) => {
        const canceled =
          answer &&
          typeof answer === "object" &&
          "canceled" in answer &&
          Array.isArray((answer as { canceled?: unknown }).canceled)
            ? (answer as { canceled: number[] }).canceled
            : []
        const anyLive = canceled.some((num) => {
          const held = this.runs.get(num)
          return !held || !settled(held)
        })
        if (!anyLive) {
          this.updateRecord(id, (cur) => ({ ...cur, render: clearCancelingOverlay(cur.render) }))
        }
        this.readAfter([id])
        // The box's own render is asked for again by its button, another tool's in its panel, as it was typed.
        const now = this.getById(id)
        if (now) for (const { with: made } of going) if (made) this.typeAgain(now, made.tool, made.fields)
      },
      refused: (error) => {
        const current = this.getById(id)
        let restoreRun = false
        if (priorRun && optimisticRun) {
          if (this.runs.get(priorRun.number) === optimisticRun) this.runs.set(priorRun.number, priorRun)
          if (current?.run === optimisticRun) restoreRun = true
        }
        this.updateRecord(id, (cur) => ({
          ...cur,
          render: clearCancelingOverlay(cur.render),
          ...(restoreRun && priorRun ? { run: priorRun } : {}),
        }))
        this.here(`Couldn't cancel ${name}`, error, name)
      },
    })
  }

  applyAhead(row: Ahead) {
    this.ahead.set(new Map([...this.ahead.get(), [row.run, row]]))
  }

  preparing(name: string): Ahead | undefined {
    const key = nameKey(name)
    let newest: Ahead | undefined
    for (const row of this.ahead.get().values()) {
      if (row.names?.some((held) => nameKey(held) === key) && (!newest || row.run > newest.run)) newest = row
    }
    return newest
  }

  boxOfRun(number: number): string | undefined {
    const id = this.owners.get(number)
    return id ? this.getById(id)?.localName : undefined
  }

  aheadOf(name: string): string[] | undefined {
    const queue = this.state?.queue ?? []
    const at = queue.findIndex((item) => item.name === name)
    return at < 0 ? undefined : queue.slice(0, at).map((item) => item.name)
  }

  // ─── Record Removal & Local Rename (Zero Map Shuffling!) ──────────────────

  private purgeRecord(id: NodeId) {
    const rec = this.records.get(id)
    if (!rec) return
    if (this.byLocalName.get(rec.localName) === id) this.byLocalName.delete(rec.localName)
    if (rec.serverName && this.byServerName.get(rec.serverName) === id) this.byServerName.delete(rec.serverName)
    this.unindexRuns(rec)
    this.draftNameIds.delete(id)
    this.records.delete(id)
  }

  private clearRuntimeForId(id: NodeId, localName: string) {
    this.unsettled.delete(id)
    this.estimating.delete(id)
    this.typedFrom.delete(id)
    this.unsaid.delete(id)
    for (const saying of this.sayings) if (saying.id === id) this.sayings.delete(saying)
    this.asking.set(new Map([...this.asking.get()].filter(([, saying]) => saying.id !== id)))
    for (const key of this.owed.keys()) if (key.startsWith(`${id} `)) this.owed.delete(key)
    this.aims.delete(id)
    this.draftTakes.delete(id)
    for (const [take, asked] of this.askedWith) if (asked.box === id) this.askedWith.delete(take)
    this.visits.delete(id)
    this.unanswered.delete(id)
    this.versionInputsCache.delete(id)
    this.versionFetchInFlight.delete(id)
    this.draftsHeld.delete(id)
    this.notifiedFailedTakes.delete(id)
    this.shapes.delete(id)
    this.selectedIds.delete(id)
    this.pulling?.shown.delete(id)
    if (this.pulling?.id === id) this.pulling = null
    if (this.typing?.id === id) this.typing = null
    clearTimeout(this.gliding.get(id))
    this.gliding.delete(id)
    clearTimeout(this.pauses.get(id))
    this.pauses.delete(id)
    this.playbacks.get(id)?.attach(null)
    this.playbacks.delete(id)
    this.going.delete(id)
    this.newest.delete(id)
    const word = this.lastWords.get(id)
    if (word) {
      this.lastWords.delete(id)
      if (this.projectId) keepLastWord(this.projectId, null, word.action)
    }
    for (const [run, owner] of [...this.owners]) if (owner === id) this.owners.delete(run)
    if (this.estimates.get().has(localName)) {
      const next = new Map(this.estimates.get())
      next.delete(localName)
      this.estimates.set(next)
    }
    forgetTriggers(this, localName)
    this.landings.delete(localName)
    if (this.menu.get()?.name === localName) this.menu.set(null)
    if (this.focusing === localName) this.focusing = null
    if (this.writeOnOpen === localName) this.writeOnOpen = null
  }

  private removeRecord(id: NodeId, snapshotRecord?: NodeRecord, keepDeletingTombstone = false) {
    const rec = snapshotRecord ?? this.records.get(id)
    if (!rec) return
    const localName = rec.localName
    const focused = this.inPlace?.name === localName || this.focusedName.get() === localName
    if (!keepDeletingTombstone) this.purgeRecord(id)
    this.clearRuntimeForId(id, localName)
    this.notify(localName)
    this.viewport?.removeNodes([id])
    if (focused) {
      this.ports.leaveHere()
      if (this.inPlace?.name === localName) this.inPlace = null
      if (this.focusedName.get() === localName) {
        this.focusEntering.set(false)
        this.focusedName.set(null)
      }
    }
  }

  /**
   * Renames a node's `localName` in place under its stable `NodeId`.
   * Replaces legacy 141-LOC `moveName()`: all per-node runtime maps are keyed by `NodeId`, so zero map shuffling is needed!
   */
  private renameLocalRecord(id: NodeId, to: string, ours = false) {
    const rec = this.getById(id)
    if (!rec || rec.localName === to) return
    const collidingId = this.byLocalName.get(to)
    if (collidingId && collidingId !== id) {
      this.renameLocalRecord(collidingId, this.nameFor(to), true)
    }
    const freshRec = this.getById(id)
    if (!freshRec || freshRec.localName === to) return
    const from = freshRec.localName
    const nextServerName = ours ? freshRec.serverName : to
    const nextRecord: NodeRecord = {
      ...freshRec,
      localName: to,
      serverName: nextServerName,
      asset: deriveEffectiveAsset(freshRec.serverAsset, freshRec.overlay, to),
      entity: deriveEffectiveEntity(freshRec.serverEntity, to),
    }
    this.commitRecord(nextRecord)

    // Sync small name-addressed UI signals & trigger cache
    const est = this.estimates.get()
    if (est.has(from)) {
      const next = new Map(est)
      const held = next.get(from)!
      next.delete(from)
      next.set(to, held)
      this.estimates.set(next)
    }
    renameTriggers(this, from, to)
    const menu = this.menu.get()
    if (menu?.name === from) this.menu.set({ ...menu, name: to })
    if (this.focusing === from) this.focusing = to
    if (this.writeOnOpen === from) this.writeOnOpen = to
    if (this.landings.delete(from)) this.landings.add(to)

    const row = this.serverRows?.get(from)
    if (row) {
      this.serverRows!.delete(from)
      this.serverRows!.set(to, row)
    }


    if (this.inPlace?.name === from) {
      this.inPlace.name = to
      this.ports.hereRenamed(to)
    }
    if (this.focusedName.get() === from) this.focusedName.set(to)
    this.keepWords(id)
    this.notify(from)
    this.notify(to)
    this.viewport?.updateNode(id, (node) => ({ data: { ...node.data, name: to } }))
  }

  // ─── Node Inputs & Typing Merge ───────────────────────────────────────────

  valueOf(name: string, field: string): unknown {
    return valueIn(this.get(name), field)
  }

  private headsOf(name: string): string[] {
    return this.state?.headsOf?.[name] ?? this.state?.heads ?? []
  }

  private begin(id: NodeId, field: string, whole = false) {
    const rec = this.getById(id)
    if (!rec) return
    const sent = sentFieldsOf(rec)
    if (this.typedFrom.get(id)?.has(field)) {
      // With nothing typed in it, a field starts again from what's shown: its last start is behind news that came while a save was on its way.
      if (field in { ...draftsOf(rec), ...sent } || !same(rec.asset?.fields?.[field], rec.serverAsset?.fields?.[field])) return
    }
    if (rec.overlay.kind === "creating" || (sent && field in sent)) return
    const raw = rec.serverAsset && (this.rawOf.get(rec.serverAsset) ?? rec.serverAsset)
    if (raw && this.shownRow(raw, id, this.openIn(rec)).own) return
    // Those of the row that's shown: newer ones may have come with a row that's held back, as during a rename.
    const heads = rec.serverHeads
    if (!heads?.length) return
    this.typedFrom.set(
      id,
      (this.typedFrom.get(id) ?? new Map()).set(field, { value: rec.asset?.fields?.[field] ?? null, heads, whole }),
    )
  }

  private proseOf(id: NodeId) {
    const asset = this.getById(id)?.asset
    return proseIn(lookupTool(this.tools.get(), asset?.tool, asset?.kind)?.fields ?? [])
  }

  private body(id: NodeId, fields: Record<string, unknown>, rec?: NodeRecord, asking = true): AssetPatch {
    const from = this.typedFrom.get(id)
    const sent = sentFieldsOf(rec)
    const plain: Record<string, unknown> = {}
    const typed: Record<string, Splice[]> = {}
    const to: Record<string, string> = {}
    const madeOn: Record<string, string[]> = {}
    let heads: string[] | undefined
    let after: AssetPatch["after"]
    const goes = (field: string, value: unknown) => (asking ? this.goes(id, field, value) : this.sayable(id, value))
    for (const [field, whole] of Object.entries(fields)) {
      const base = from?.get(field)
      const value = goes(field, base && sent && field in sent ? sent[field] : whole)
      // With a save of it on its way, its heads are from before that one: as the page goes, the newest goes whole, and names that save.
      const first = base?.sent === undefined
      const changed =
        base && first && !base.whole && (!heads || heads.join() === base.heads.join())
          ? wordsChanged(this.proseOf(id), field, base.value, value)
          : null
      if (base && asking) base.sent = value
      if (!base || !changed) {
        // What's typed goes with what the page heard since: a list as it was would take out a row that another window added. What it didn't hear
        // yet, Calcifer merges, by the heads this was made on (cl-1684).
        plain[field] = value
        if (base && first) madeOn[field] = base.heads
        else if (base?.by && !asking) {
          madeOn[field] = base.heads
          after = { key: base.by, fields: { ...after?.fields, [field]: base.sent as JsonValue } }
        }
        continue
      }
      heads = base.heads
      for (const words of changed) {
        const path = words.path ? `${field}.${words.path}` : field
        typed[path] = edits(words.from, words.to)
        to[path] = words.to
      }
    }
    return { fields: plain, ...(Object.keys(madeOn).length ? { made_on: madeOn } : {}), ...(after ? { after } : {}), ...(heads ? { typed: { heads, fields: typed, to } } : {}) } as AssetPatch
  }

  /** What `mention` says in box `id`, where Calcifer doesn't have it yet: another box, or a take, still being saved. */
  private comingOf(mention: string, id: NodeId): string | undefined {
    const said = this.mentionOf(mention, this.getById(id)?.localName ?? "")
    const rec = said && this.get(said.name)
    if (!rec) return undefined
    if (isCreatingUnacked(rec)) return rec.id === id ? undefined : rec.id
    const file = said.number === undefined ? undefined : this.files.get(versionIn(rec.asset, said.number)?.main?.sha256)
    return file && file.take === undefined && onlyHere(versionIn(rec.asset, said.number!)?.main?.sha256) ? takesOf(rec.id) : undefined
  }

  private comingIn(value: unknown, id: NodeId): string[] {
    return textsIn(value).flatMap(mentionsIn).flatMap((mention) => this.comingOf(mention, id) ?? [])
  }

  /** `value` of box `id` without the names Calcifer doesn't have yet: the words never wait for a file, and no box there names one that may not come. */
  private sayable(id: NodeId, value: unknown): unknown {
    if (!this.comingIn(value, id).length) return value
    const said = mentionsSaid(value, (mention) => (this.comingOf(mention, id) ? null : mention))
    return Array.isArray(said) && !said.length ? null : said
  }

  private sayableDraft(id: NodeId, draft: Draft): Draft {
    return { ...draft, fields: Object.fromEntries(Object.entries(draft.fields).map(([field, value]) => [field, this.sayable(id, value)])) as Draft["fields"] }
  }

  /** `sayable`, as it goes: what that leaves out is kept, to be said once it can be. */
  private goes(id: NodeId, field: string, full: unknown): unknown {
    const sent = this.sayable(id, full)
    const left = this.unsaid.get(id) ?? new Map<string, LeftOut>()
    if (sent === full) left.delete(field)
    else this.unsaid.set(id, left.set(field, { full, sent }))
    return sent
  }

  private saying(id: NodeId, fields: Record<string, unknown>, drawn: Record<string, unknown> = {}): Saying {
    const saying = { id, fields, drawn }
    this.sayings.add(saying)
    return saying
  }

  /** What `saying` says now that it goes. */
  private goingOut(saying: Saying): Record<string, unknown> {
    this.sayings.delete(saying)
    return saying.fields
  }

  private goAll(id: NodeId, fields: Record<string, unknown>): AssetPatch["fields"] {
    return Object.fromEntries(Object.entries(fields).map(([field, value]) => [field, this.goes(id, field, value)])) as AssetPatch["fields"]
  }

  /** What was left out of `fields` as they went is said once each box or take it names is there. */
  oweNames(id: NodeId, fields: Record<string, unknown>, edit: string) {
    for (const thing of new Set(this.comingIn(fields, id))) {
      const key = `${id} ${thing}`
      const naming = Object.fromEntries(Object.entries(fields).filter(([, value]) => this.comingIn(value, id).includes(thing)))
      if (this.owed.has(key)) {
        this.changeWords(id, ({ sentFields }) => ({ sentFields: { ...sentFields, ...naming } }))
        continue
      }
      this.applyOverlayEvent(id, { type: "user_write", fields: naming, baseRev: this.getById(id)?.serverAsset?.etag ?? null })
      const left = () =>
        Object.fromEntries([...(this.unsaid.get(id) ?? [])].flatMap(([field, { full, sent }]) => (same(full, sent) ? [] : [[field, full]])))
      const said = this.sendFields(id, left, edit, { changes: [], after: [id, thing] })
      this.owed.set(key, said)
      void said.then(() => {
        if (this.owed.get(key) === said) this.owed.delete(key)
      })
    }
  }

  /** Calcifer has called box `from` `to` since the words still owed were written: what isn't merged with what it has says so too. */
  private owedAs(from: string, to: string) {
    for (const [id, fields] of this.unsaid) {
      for (const [field, left] of fields) {
        const typed = this.typedFrom.get(id)
        if (typeof left.full === "string" && typed?.has(field)) continue
        left.full = mentionsMoved(left.full, new Map([[nameKey(from), to]]))
        typed?.delete(field)
      }
    }
  }

  /** Calcifer has box `id` saying `fields`, but for the names it doesn't have yet: those are owed. */
  private owes(id: NodeId, fields: Record<string, unknown>, edit: string) {
    const late = Object.fromEntries(Object.entries(fields).filter(([, value]) => this.comingIn(value, id).length))
    this.oweNames(id, late, edit)
    this.goAll(id, late)
    this.went(id, late)
  }

  /** Calcifer has what went of `fields`: only the names left out are still to be said. */
  private went(id: NodeId, fields: Record<string, unknown>) {
    const left = this.unsaid.get(id)
    for (const field of Object.keys(fields)) if (left?.has(field)) left.get(field)!.there = true
  }

  /** `fields` were refused: nothing of them is owed. */
  private disown(id: NodeId, fields: Record<string, unknown>) {
    const left = this.unsaid.get(id)
    this.pruneTouchedFields(id, new Set(Object.keys(fields).filter((field) => left?.delete(field))))
  }

  /** Box `to` is a copy of box `from` as Calcifer has it: what that lacks still is said of both. */
  copied(from: NodeId, to: NodeId, edit: string) {
    const fields: Record<string, unknown> = this.getById(to)?.asset?.fields ?? {}
    const late = Object.entries(valuesOf(this.getById(from))).filter(([, value]) => this.comingIn(value, from).length)
    this.owes(to, Object.fromEntries(late.map(([field]) => [field, fields[field]])), edit)
  }

  /** Box `id`'s words that aren't with Calcifer yet, changed. */
  private changeWords(id: NodeId, change: (words: PendingWriteState) => Partial<PendingWriteState>) {
    this.updateRecord(id, (cur) => {
      const words = writeStateOf(cur.overlay)
      if (!words) return cur
      const next = { ...words, ...change(words) }
      if (cur.overlay.kind === "writing") return { ...cur, overlay: { ...cur.overlay, ...next } }
      if (cur.overlay.kind === "creating" || cur.overlay.kind === "renaming") return { ...cur, overlay: { ...cur.overlay, pendingWrite: next } }
      return cur
    })
  }

  /** What boxes say that Calcifer hasn't heard yet, with each mention as `to` says it: null, and it's gone. `renamed` makes it so, before any of it
   *  is kept. */
  private sayOtherwise(to: (mention: string, said: ReturnType<CanvasStore["mentionOf"]> & { id?: NodeId } | null) => string | null, renamed = () => {}) {
    const then: (() => void)[] = []
    for (const { id, localName } of [...this.activeRecords()]) {
      const change = (value: unknown) =>
        mentionsSaid(value, (mention) => {
          const said = this.mentionOf(mention, localName)
          return to(mention, said && { ...said, id: this.byLocalName.get(said.name) })
        })
      const all = (fields: Readonly<Record<string, unknown>>) => Object.fromEntries(Object.entries(fields).map(([field, value]) => [field, change(value)]))
      const words = writeStateOf(this.getById(id)!.overlay)
      if (words && !(same(all(words.sentFields), words.sentFields) && same(all(words.fieldDrafts), words.fieldDrafts))) {
        this.changeWords(id, ({ sentFields, fieldDrafts }) => ({ sentFields: all(sentFields), fieldDrafts: all(fieldDrafts) }))
        this.syncActiveDraftFromLive(id)
        then.push(() => {
          this.keepWords(id)
          this.reshape(this.getById(id)!.localName)
        })
      }
      const drafts = this.draftTakes.get(id)
      const changed = drafts?.drafts.filter(({ fields }) => !same(all(fields), fields)).map((draft) => ({ ...draft, fields: all(draft.fields) }))
      if (drafts && changed?.length) {
        this.draftTakes.set(id, { ...drafts, drafts: drafts.drafts.map((draft) => changed.find((one) => one.id === draft.id) ?? draft) })
        then.push(() => {
          // The one that shows is said with its box's words.
          for (const draft of changed) if (draft.id !== this.getById(id)?.says) void this.putDraft(id, draft)
          this.updateRecord(id, (cur) => ({ ...cur }))
        })
      }
      for (const [take, asked] of this.askedWith) if (asked.box === id) this.askedWith.set(take, { ...asked, draft: { ...asked.draft, fields: all(asked.draft.fields) } })
      const { waiting, chat } = this.getById(id)!.ui
      const asked = chat?.sent?.map((one) => ({ ...one, asked: { ...one.asked, text: one.asked.text && String(change(one.asked.text) ?? "") } }))
      const line = chat?.line?.map((one) => ({ ...one, text: String(change(one.text) ?? "") }))
      if (chat && !(same(asked, chat.sent) && same(line, chat.line))) this.patchUiById(id, { chat: { ...chat, sent: asked, line } })
      if (waiting && !same(change(waiting), waiting)) {
        // It waits for a computer to be picked: a question goes back where it was written if a file it names won't come.
        const { question, ...rest } = change(waiting) as Also
        const lost = waiting.question !== undefined && mentionsIn(question ?? "").length < mentionsIn(waiting.question).length
        this.patchUiById(id, lost ? { waiting: undefined, newOpen: undefined } : { waiting: { ...rest, question, ...(waiting.pasted && { pasted: pastedAfter(waiting.pasted, waiting.question!, question!) }) } })
        if (lost) then.push(() => this.unasked(id, rest.take!, question ?? "", new ApiError(409, { kind: "conflict", code: FILE_NOT_SAVED, message: "A file it names wasn't saved" })))
      }
      for (const left of this.unsaid.get(id)?.values() ?? []) left.full = change(left.full)
      for (const saying of this.sayings) if (saying.id === id) Object.assign(saying, { fields: all(saying.fields), drawn: all(saying.drawn) })
      if ([...this.asking.get().values()].some((saying) => saying.id === id)) this.asking.set(new Map(this.asking.get()))
    }
    renamed()
    for (const keep of then) keep()
  }

  /** Box `id`, which Calcifer may not have yet, is called `to`: so say the others that name it. */
  private callOtherwise(id: NodeId, to: string, ours: boolean) {
    const was = this.byLocalName.get(to)
    if (was && was !== id && isCreatingUnacked(this.getById(was))) this.callOtherwise(was, this.nameFor(to), true)
    const renamed = new Map([[nameKey(this.getById(id)!.localName), to]])
    this.sayOtherwise((mention, said) => (said?.id === id ? String(mentionsMoved(`<${mention}>`, renamed)).slice(1, -1) : mention), () => this.renameLocalRecord(id, to, ours))
  }

  /** `fields` of box `id` are on their way as `body`: a page that closes names that save. */
  private sentAs(id: NodeId, served: string, to: string | null, body: AssetPatch, fields: AssetPatch["fields"], action?: string) {
    const from = this.typedFrom.get(id)
    const by = action && saveKey(this.projectId!, served, to, body, action)
    for (const field of Object.keys(fields ?? {})) if (from?.has(field)) from.get(field)!.by = by
  }

  private typedAnswered(
    id: NodeId,
    answer: Pick<AssetPatched, "fields" | "heads">,
    sentFields?: Record<string, unknown>,
    typed = false,
  ) {
    const from = this.typedFrom.get(id) ?? new Map<string, { value: unknown; heads: string[]; sent?: unknown }>()
    const keys = new Set([...Object.keys(answer.fields ?? {}), ...Object.keys(sentFields ?? {})])
    if (!answer.heads?.length) {
      for (const field of keys) {
        const base = from.get(field)
        if (base) base.sent = undefined
      }
      return
    }
    for (const field of keys) {
      const merged = answer.fields && field in answer.fields ? answer.fields[field] : null
      if (!from.has(field) && typed && sentFields && field in sentFields) {
        from.set(field, { value: sentFields[field], heads: answer.heads, sent: sentFields[field] })
      }
      const base = from.get(field)
      if (!base || base.sent === undefined) continue
      const rec = this.getById(id)
      const kept = endTrimmed(base.sent)
      if (rec && !same(merged, kept)) {
        const onto = (local: unknown) => mergeValue(this.proseOf(id), field, kept, local, merged)
        this.changeWords(id, ({ sentFields, fieldDrafts }) => ({
          sentFields: field in sentFields ? { ...sentFields, [field]: onto(sentFields[field]) } : sentFields,
          fieldDrafts: field in fieldDrafts ? { ...fieldDrafts, [field]: onto(fieldDrafts[field]) } : fieldDrafts,
        }))
        const left = this.unsaid.get(id)?.get(field)
        if (left) Object.assign(left, { full: onto(left.full), sent: merged })
      }
      Object.assign(base, { value: merged, heads: answer.heads, sent: undefined, whole: false })
    }
    if (from.size) this.typedFrom.set(id, from)
  }

  private typedOver(id: NodeId, rec: NodeRecord, asset: Asset): Record<string, unknown> | undefined {
    const from = this.typedFrom.get(id)
    if (!from || writingCountOf(rec) > 0) return undefined
    const heads = this.headsOf(asset.name)
    const curDrafts = draftsOf(rec)
    let nextDrafts: Record<string, unknown> | undefined
    for (const [field, base] of from) {
      const said = asset.fields?.[field] ?? null
      if (same(said, base.value) || !heads.length) continue
      if (curDrafts && field in curDrafts) {
        nextDrafts ??= { ...curDrafts }
        let two = false
        nextDrafts[field] = mergeValue(this.proseOf(id), field, base.value, nextDrafts[field], said, (was, ours, theirs) => {
          const made = mergedOf(was, ours, theirs)
          two ||= typeof made === "object"
          return made === "letters" ? merge(was, ours, theirs) : made === "other" ? theirs : ours
        })
        // Of two texts, what's typed stays, and goes on the heads it was written on: only so can Calcifer tell that another one came (crdt.rs `typed`).
        if (two) continue
      }
      Object.assign(base, { value: said, heads })
    }
    return nextDrafts
  }

  setDraft(name: string, field: string, value: unknown) {
    const rec = this.get(name)
    if (!rec) return
    const id = rec.id
    this.begin(id, field)
    this.applyOverlayEvent(id, {
      type: "user_draft",
      field,
      value,
      baseRev: rec.serverAsset?.etag ?? null,
    })
    if (!BOX_LEVEL_FIELDS.has(field)) {
      this.syncActiveDraftFromLive(id)
    }
    this.keepWords(id)
    clearTimeout(this.pauses.get(id))
    this.pauses.set(
      id,
      setTimeout(() => {
        const cur = this.getById(id)
        if (cur) void this.save(cur.localName)
      }, TYPING_PAUSE_MS),
    )
  }

  flush(going = false) {
    for (const rec of this.activeRecords()) {
      if (draftsOf(rec)) void this.save(rec.localName, going)
    }
  }

  private wordsNow(id: NodeId): AssetPatch | null {
    const rec = this.getById(id)
    if (!rec?.asset || !(draftsOf(rec) || writingCountOf(rec) > 0)) return null
    const left = this.unsaid.get(id)
    const words = Object.entries({ ...sentFieldsOf(rec), ...draftsOf(rec) }).filter(([field, value]) => !(left?.get(field)?.there && same(left.get(field)!.sent, this.sayable(id, value))))
    return words.length ? this.body(id, Object.fromEntries(words), undefined, false) : null
  }

  private keepWords(id: NodeId | undefined) {
    const project = this.projectId
    if (!project || !id) return
    const rec = this.getById(id)
    const words = this.wordsNow(id)
    const now = { ...sentFieldsOf(rec), ...draftsOf(rec) }
    // On their way and nothing typed since: the same ask under its own key, which Calcifer does once, whether or not it got there.
    const on = words ? this.going.get(id) : undefined
    const again = on && Object.keys(now).every((field) => same(now[field], on.said[field])) ? on : undefined
    // As it goes when the page does, so a reload that sends it again sends the same.
    const body = again?.body ?? (words?.after && !lasts(words) ? alone(words) : words)
    const was = this.lastWords.get(id)
    const name = again?.name ?? rec?.serverName ?? rec?.localName
    if (body && name && was?.name === name && (was.draft ?? null) === this.openIn(rec) && (!again || was.action === again.action) && JSON.stringify(was.body) === JSON.stringify(body)) return
    const draft = this.openIn(rec)
    const word: LastWord | null = body && name ? { box: id, name, ...(draft !== null && { draft }), body, action: again?.action ?? crypto.randomUUID(), at: Date.now() } : null
    if (word) this.lastWords.set(id, word)
    else this.lastWords.delete(id)
    if (word || was) keepLastWord(project, word && plainProject(project) ? word : null, was?.action)
  }

  private leaving() {
    const project = this.projectId
    if (!project || this.gone) return
    this.gone = true
    for (const id of new Set([...this.lastWords.keys(), ...this.byLocalName.values()])) this.keepWords(id)
    for (const word of [...this.leftWords, ...this.lastWords.values()]) {
      void this.sendWords(word.name, word.draft ?? null, word.body, { keepalive: lasts(word.body), action: word.action }).catch(() => {})
    }
    for (const [id, held] of this.draftsHeld) {
      const name = this.getById(id)?.serverName
      if (!name) continue
      // One that Calcifer hasn't heard of goes whole, as it is by now.
      for (const draft of this.draftTakes.get(id)?.drafts ?? []) {
        if (!held.owed.has(draft.id) || held.heard.some((said) => said.id === draft.id)) continue
        const body = this.sayableDraft(id, asKept(draft, false))
        void this.client.putDraft(project, name, draft.id, body, { keepalive: lasts(body) }).catch(() => {})
      }
      for (const draft of held.deleted) void this.client.putDraft(project, name, draft, null, { keepalive: true }).catch(() => {})
    }
  }

  /** What was typed in a draft that was left goes on being kept until it's answered. */
  private keepLeft(word: LastWord, on: boolean) {
    if (on) this.leftWords.add(word)
    else if (!this.leftWords.delete(word)) return
    if (this.projectId) keepLastWord(this.projectId, on && plainProject(this.projectId) ? word : null, word.action)
  }

  private sendLastWords() {
    const project = this.projectId
    if (!project) return
    for (const word of lastWordsOf(project)) {
      this.outbox.add({
        send: (once) => this.sendWords(word.name, word.draft ?? null, word.body, { once, action: word.action }),
        done: () => keepLastWord(project, null, word.action),
        refused: (error) => {
          keepLastWord(project, null, word.action)
          // Its Copy has the words: nothing else does any more.
          this.here(`Couldn't save what you typed in ${word.name}`, error, word.name, Object.values(word.body.typed?.to ?? {}).join("\n") || undefined)
        },
      })
    }
  }

  save(name: string, going = false): Promise<boolean> {
    const rec = this.get(name)
    if (!rec) return Promise.resolve(true)
    clearTimeout(this.pauses.get(rec.id))
    this.pauses.delete(rec.id)
    if (this.gone) return Promise.resolve(true)
    const drafts = draftsOf(rec)
    if (!drafts) return Promise.resolve(true)
    return this.write(rec.localName, { ...drafts }, `save ${rec.localName}`, { typed: true, going })
  }

  private fieldLabels(fields: Record<string, unknown>): string {
    return Object.keys(fields).join(", ")
  }

  private writeStep(id: NodeId, key: string, fields: Record<string, unknown>, typed?: boolean): string {
    const said = Object.keys(fields).sort().join()
    const scope = this.nodeScopeFor(key)
    if (typed && this.typing?.id === id && this.typing.fields === said && this.history.latest(scope)?.edit === this.typing.edit) {
      return this.typing.edit
    }
    const edit = this.stepNode(key, `Set ${this.fieldLabels(fields)} on ${key}`, undefined, typed)
    this.typing = typed ? { id, fields: said, edit } : null
    return edit
  }

  private write(
    key: string,
    fields: Record<string, unknown>,
    what: string,
    opts: { edit?: string; typed?: boolean; going?: boolean; refused?(at?: number): void } = {},
  ): Promise<boolean> {
    const rec = this.get(key)
    if (!rec?.asset) return Promise.resolve(true)
    const id = rec.id
    const before = this.history.latest(this.nodeScopeFor(key))?.edit
    const edit = opts.edit ?? this.writeStep(id, key, fields, opts.typed)
    for (const field of Object.keys(fields)) this.begin(id, field, !opts.typed)
    this.applyOverlayEvent(id, {
      type: "user_write",
      fields,
      baseRev: rec.serverAsset?.etag ?? null,
    })
    if (Object.keys(fields).some((field) => !BOX_LEVEL_FIELDS.has(field))) {
      this.syncActiveDraftFromLive(id)
    }
    this.keepWords(id)
    const saying = this.saying(id, fields)
    const read = () => this.goingOut(saying)
    this.newest.set(id, { ...this.newest.get(id), ...Object.fromEntries(Object.keys(fields).map((field) => [field, read])) })
    const saved = this.sendFields(id, read, edit, { changes: [id] }, what, { ...opts, first: edit !== opts.edit && edit !== before })
    this.oweNames(id, fields, edit)
    return saved
  }

  /** Sends what `read` says of box `id`'s fields once it's its turn, but for the names Calcifer doesn't have yet: nothing, and nothing goes.
   *  Whether it's saved. */
  private sendFields(
    id: NodeId,
    read: () => Record<string, unknown>,
    edit: string,
    turn: Pick<Action, "changes" | "after">,
    what?: string,
    opts: { typed?: boolean; going?: boolean; first?: boolean; refused?(at?: number): void } = {},
  ): Promise<boolean> {
    let fields: Record<string, unknown> | undefined
    let asked: AssetPatch
    let sent: Record<string, unknown>
    let went = false
    let now: Pick<AssetPatched, "fields" | "heads"> | undefined
    // Where it was typed: another draft may show by the time it goes, or is answered.
    const to = this.openIn(this.getById(id))
    const visit = this.visits.get(id)
    const left = () => this.visits.get(id) !== visit
    const make = () => {
      if (fields) return
      const cur = this.getById(id)
      fields = read()
      asked = this.body(id, fields, what === undefined ? undefined : cur)
      const unsaid = this.unsaid.get(id)
      sent = Object.fromEntries(Object.entries(fields).map(([field, value]) => [field, unsaid?.has(field) ? unsaid.get(field)!.sent : value]))
    }
    let word: LastWord | undefined
    const leave = () => {
      make()
      const rec = this.getById(id)
      if (!opts.typed || !rec || !saysAny(asked)) return
      word ??= { box: id, name: rec.serverName ?? rec.localName, ...(to !== null && { draft: to }), body: asked, action: crypto.randomUUID(), at: Date.now() }
      this.keepLeft(word, true)
    }
    const open = this.unanswered.get(id) ?? new Set()
    this.unanswered.set(id, open.add(leave))
    this.owe(id, to)
    const answered = (answer?: Patched | null, at?: number) => {
      open.delete(leave)
      this.answered(id, to, answer, at)
      if (word) this.keepLeft(word, false)
      if (left()) return
      this.going.delete(id)
      this.newest.set(id, Object.fromEntries(Object.entries(this.newest.get(id) ?? {}).filter(([, by]) => by !== read)))
    }
    const promise = new Promise<boolean>((settledPromise) => {
      this.act<Patched | null>(id, {
        ...turn,
        send: async (served, write) => {
          const cur = this.getById(id)
          make()
          if (!left() && !went) {
            this.sentAs(id, served, to, asked, sent, write.action)
            if (opts.typed && write.action && saysAny(asked)) this.going.set(id, { name: served, body: asked, action: write.action, said: { ...fields, ...sentFieldsOf(cur) } })
            this.keepWords(id)
          }
          went = true
          if (!saysAny(asked)) return null
          if (opts.typed && write.action) word = { box: id, name: served, ...(to !== null && { draft: to }), body: asked, action: write.action, at: Date.now() }
          try {
            return await this.sendWords(served, to, asked, opts.going ? { ...write, keepalive: lasts(asked) } : write)
          } catch (error) {
            // One write goes at a time, so the box as it is now has all that was saved. What's typed goes onto that: what it was typed on may be gone.
            if (asked.typed && error instanceof ApiError && error.status === 409 && !left()) {
              now = await this.client.readAssets(this.projectId!, [served], write.once).then(({ found, heads }) => found[0] && { fields: this.shownRow(found[0], id, to).asset.fields, heads }, () => undefined)
            }
            throw error
          }
        },
        edit,
        done: (answer, at) => {
          answered(answer, at)
          if (left()) {
            if (!answer || answer.etag === answer.was) this.history.unmade(edit)
            this.readAfter([id])
            return settledPromise(true)
          }
          const unsaid = this.unsaid.get(id)
          const leaves = Object.keys(sent).some((field) => unsaid?.has(field))
          if (answer) this.typedAnswered(id, answer, sent, Boolean(opts.typed) || leaves)
          else for (const field of Object.keys(sent)) delete this.typedFrom.get(id)?.get(field)?.sent
          this.went(id, sent)
          if (!answer || answer.etag === answer.was) {
            if (leaves && opts.first) this.silent.add(edit)
            else if (what === undefined ? this.silent.delete(edit) : !answer) this.history.unmade(edit)
          } else this.silent.delete(edit)
          // With nothing to say nothing was sent: only the writes before it are to be read back.
          this.applyOverlayEvent(id, { type: "server_ack", op: "write", ackSeq: answer ? this.since(id, at) : -1, etag: answer?.etag })
          this.warn(this.getById(id)?.localName, answer?.warnings)
          this.readAfter([id])
          this.keepWords(id)
          settledPromise(true)
        },
        refused: (error, at) => {
          const failed = fields ?? read()
          const gone = this.isGone(id, to, error)
          answered()
          if (gone || left()) {
            const cur = this.getById(id)
            if (!gone && cur) this.here(`Couldn't ${what ?? `save ${cur.localName}`}`, error, cur.localName, copyOf(failed))
            this.history.unmade(edit)
            return settledPromise(gone)
          }
          for (const field of Object.keys(failed)) this.unsaid.get(id)?.delete(field)
          const from = this.typedFrom.get(id)
          const cur = this.getById(id)
          // The page still shows the old words of a field with nothing typed in it, until its news comes.
          const typed = { ...draftsOf(cur), ...sentFieldsOf(cur) }
          for (const [field, base] of from ?? []) if (field in failed || (now && field in typed)) base.sent = now ? base.value : undefined
          if (cur) {
            this.applyOverlayEvent(id, {
              type: "server_error",
              op: "write",
              error,
              // As they are by now: what others changed since is in them.
              failedFields: Object.fromEntries(Object.entries({ ...failed, ...sentFieldsOf(cur) }).filter(([field]) => field in failed && !this.newest.get(id)?.[field])),
              fallbackSeq: this.since(id, at),
            })
            if (now) this.typedAnswered(id, now, Object.fromEntries(from ?? []))
            this.here(`Couldn't ${what ?? `save ${cur.localName}`}`, error, cur.localName)
          }
          this.keepWords(id)
          this.history.unmade(edit)
          opts.refused?.(at)
          settledPromise(false)
        },
        gone: () => {
          answered()
          this.history.forget(edit)
          settledPromise(true)
        },
      })
    })
    let set = this.pendingWrites.get(id)
    if (!set) {
      set = new Set()
      this.pendingWrites.set(id, set)
    }
    set.add(promise)
    void promise.finally(() => {
      set?.delete(promise)
      if (set?.size === 0) this.pendingWrites.delete(id)
    })
    return promise
  }

  setField(name: string, field: string, value: unknown, edit?: string) {
    return this.setFields(name, { [field]: value }, edit)
  }

  /** What `field` of box `name` says as a draft of it is begun: what's drawn on (`patchInTurn`). */
  drawnFrom(name: string, field: string): unknown {
    const rec = this.get(name)
    if (rec) this.begin(rec.id, field, true)
    return rec?.asset?.fields?.[field] ?? null
  }

  /** Saves `fields` of box `name`, in its turn. What each was `drawn` from is what this changed: that goes onto the newest there is of it here by
   *  then, a save of what it names (`oweNames`) included. One without goes whole. It's part of `step`, if that's given. */
  patchInTurn(name: string, fields: Record<string, unknown>, drawn: Record<string, unknown> = {}, step?: string): Promise<AssetPatched> {
    const rec = this.get(name)
    if (!rec) return Promise.reject(new Error(`Unknown box ${name}`))
    const { id } = rec
    const edit = step ?? this.stepNode(rec.localName, `Set ${this.fieldLabels(fields)} on ${rec.localName}`)
    const saying = this.saying(id, fields, drawn)
    let asked: AssetPatch | undefined
    const drawnOn = (field: string) => {
      const base = this.typedFrom.get(id)?.get(field)
      return base?.heads.length && field in saying.drawn ? base : undefined
    }
    /** What this changed of `said`, put onto what's `shown` of it here, or else onto the newest Calcifer said. */
    const onto = (said: Record<string, unknown>, shown: Readonly<Record<string, unknown>> = {}) =>
      Object.fromEntries(Object.entries(said).map(([field, value]) => {
        const base = drawnOn(field)
        return [field, base ? mergeValue(this.proseOf(id), field, saying.drawn[field], value, shown[field] ?? this.unsaid.get(id)?.get(field)?.full ?? base.value) : value]
      }))
    const body = (): AssetPatch => {
      const from = this.typedFrom.get(id)
      const said = onto(this.goingOut(saying))
      const madeOn = Object.fromEntries(Object.keys(said).flatMap((field) => { const base = drawnOn(field); return base ? [[field, base.heads]] : [] }))
      const goes = this.goAll(id, said)
      for (const [field, sent] of Object.entries(goes ?? {})) if (from?.has(field)) from.get(field)!.sent = sent
      return { fields: goes, ...(Object.keys(madeOn).length ? { made_on: madeOn } : {}) }
    }
    return new Promise((done, refused) => {
      this.act(id, {
        send: (served, write) => {
          asked ??= body()
          this.sentAs(id, served, null, asked, asked.fields, write.action)
          return this.client.patchAsset(this.projectId!, served, asked, write)
        },
        edit,
        done: (answer, at) => {
          this.typedAnswered(id, answer, asked!.fields, true)
          this.went(id, saying.fields)
          if (sentFieldsOf(this.getById(id))) {
            // They're shown until a row that has this save too.
            const has = this.since(id, at)
            this.changeWords(id, ({ seq, acked }) => ({ seq: Math.max(seq, has), acked: Math.max(acked ?? -1, has) }))
            this.readAfter([id])
          }
          done(answer)
        },
        refused: (error) => {
          this.disown(id, this.goingOut(saying))
          for (const field of Object.keys(fields)) delete this.typedFrom.get(id)?.get(field)?.sent
          refused(error)
        },
        gone: () => refused(new Error(`Box ${name} was deleted`)),
      })
      const now = onto(fields, sentFieldsOf(this.getById(id)))
      this.changeWords(id, ({ sentFields }) => ({ sentFields: Object.fromEntries(Object.entries(sentFields).map(([field, value]) => [field, field in now ? now[field] : value])) }))
      this.oweNames(id, now, edit)
    })
  }

  setFields(name: string, fields: Record<string, unknown>, edit?: string) {
    return this.write(name, fields, `set ${name}'s ${this.fieldLabels(fields)}`, { edit })
  }

  discard(name: string, field: string) {
    const rec = this.get(name)
    if (!rec || !draftsOf(rec)) return
    this.applyOverlayEvent(rec.id, { type: "user_discard_draft", field })
    this.keepWords(rec.id)
  }

  private pruneTouchedFields(id: NodeId, touched: Set<string>): () => void {
    if (touched.size) this.applyOverlayEvent(id, { type: "user_prune_fields", fields: touched })
    const pruneTyped = () => {
      const from = this.typedFrom.get(id)
      if (!from) return
      for (const field of touched) from.delete(field)
      if (!from.size) this.typedFrom.delete(id)
    }
    pruneTyped()
    return pruneTyped
  }

  /** Puts `tool` on box `name`: the step it is, none if it has it already. */
  setTool(name: string, tool: string): string | undefined {
    const rec = this.get(name)
    if (!rec?.asset) return
    const key = rec.localName
    if (rec.asset.tool === tool || (isAutoTool(tool) && isAutoTool(rec.asset.tool))) return
    void this.save(key)
    const fromTool = lookupTool(this.tools.get(), rec.asset.tool, rec.asset.kind)
    const toTool = lookupTool(this.tools.get(), tool, rec.asset.kind)
    const label = toTool ? toolName(toTool) : isAutoTool(tool) ? "Auto" : tool.split(/[/\\]/).at(-1)
    const edit = this.stepNode(key, `Switched ${key} to ${label}`)
    const currentFields: Record<string, unknown> = valuesOf(rec)
    const sendFields: Record<string, JsonValue> = {
      ...hiddenFieldsClearedOnSwitch(currentFields, fromTool, toTool),
    }
    if (toTool) {
      for (const [field, value] of Object.entries(startingFields(toTool))) {
        if (currentFields[field] == null) sendFields[field] = value as JsonValue
      }
      const moved = migratePromptField(currentFields, fromTool, toTool)
      for (const [field, value] of Object.entries(moved)) {
        sendFields[field] = value as JsonValue
      }
      if (!isAutoTool(tool)) {
        const { kept: addOns } = addOnsOn(currentFields, fromTool, toTool)
        if (JSON.stringify(addOns.lora ?? undefined) !== JSON.stringify(currentFields.lora)) {
          sendFields.lora = (addOns.lora ?? null) as JsonValue
        }
        if (JSON.stringify(addOns.models ?? undefined) !== JSON.stringify(currentFields.models)) {
          sendFields.models = (addOns.models ?? null) as JsonValue
        }
      }
    }
    const nextFields: Record<string, JsonValue> = {}
    for (const [field, value] of Object.entries({ ...currentFields, ...sendFields })) {
      if (value !== null && value !== undefined) nextFields[field] = value as JsonValue
    }
    const pruneTyped = this.pruneTouchedFields(rec.id, new Set(Object.keys(sendFields)))
    const changed = Object.keys(sendFields).length > 0
    this.patch(
      key,
      { tool, ...(changed ? { fields: nextFields } : {}) },
      { tool, ...(changed ? { fields: sendFields } : {}) },
      "change the tool on",
      edit,
      {
        done: (answer) => {
          pruneTyped()
          this.warn(key, answer.warnings)
        },
      },
    )
    this.syncActiveDraftFromLive(rec.id)
    this.reshape(key)
    return edit
  }

  pinAutoSetup(name: string, patch: PinSetupPatch) {
    const rec = this.get(name)
    if (!rec?.asset || !patch.tool) return
    const key = rec.localName
    void this.save(key)
    const fromTool = lookupTool(this.tools.get(), rec.asset.tool, rec.asset.kind)
    const toTool = lookupTool(this.tools.get(), patch.tool, rec.asset.kind)
    const label = toTool ? toolName(toTool) : patch.tool.split(/[/\\]/).at(-1) ?? patch.tool
    const edit = this.stepNode(key, `Pinned ${key} to ${label}`)
    const currentFields: Record<string, unknown> = valuesOf(rec)
    const sendFields: Record<string, JsonValue> = {}
    if (toTool) {
      for (const [field, value] of Object.entries(startingFields(toTool))) {
        if (currentFields[field] == null && !(field in patch.fields)) sendFields[field] = value as JsonValue
      }
      for (const [field, value] of Object.entries(migratePromptField(currentFields, fromTool, toTool))) {
        sendFields[field] = value as JsonValue
      }
    }
    Object.assign(sendFields, patch.fields)
    if (!("models" in sendFields) && currentFields.models != null) sendFields.models = null
    if (!("lora" in sendFields) && currentFields.lora != null) sendFields.lora = null
    if (!("rewriter" in sendFields) && currentFields.rewriter != null) sendFields.rewriter = null
    const nextFields: Record<string, JsonValue> = {}
    for (const [field, value] of Object.entries({ ...currentFields, ...sendFields })) {
      if (value !== null && value !== undefined) nextFields[field] = value as JsonValue
    }
    const pruneTyped = this.pruneTouchedFields(rec.id, new Set(Object.keys(sendFields)))
    this.patch(
      key,
      { tool: patch.tool, fields: nextFields },
      { tool: patch.tool, ...(Object.keys(sendFields).length ? { fields: sendFields } : {}) },
      "pin the Auto setup on",
      edit,
      {
        done: (answer) => {
          pruneTyped()
          this.warn(key, answer.warnings)
        },
      },
    )
    this.syncActiveDraftFromLive(rec.id)
    this.reshape(key)
  }

  // ─── Names & Mentions ─────────────────────────────────────────────────────

  /** `tool`: the field is this one's, and not the box's model's. */
  namesLike(typed: string, besides: string, tool?: Tool): string[] {
    return this.mentionable(typed, besides, tool)
  }

  private mentionable(typed: string, besides: string, tool?: Tool): string[] {
    const slots = toolSlotsOf(tool?.fields ?? this.toolFieldsOf(besides))
    const { role, rest } = splitRolePrefix(typed)
    const editMode = role.kind === "edit"
    const plate = slots.find(isEditPlate)
    const slotMode = role.kind === "slot" ? slotFieldFor(slots, role.key) : editMode ? plate : undefined
    const faceMode = role.kind === "slot" && role.key === "face" && !slotMode
    const plainOrbit =
      role.kind === "slot" &&
      !slotMode &&
      !rest.includes(":") &&
      (() => {
        const file = this.fileOf(role.raw, besides)
        return Boolean(file?.field === "video" && orbitOf(file))
      })()
    const keywords = tool ? [] : this.keywordsOf(besides)
    const asked = role.kind === "reference" || slotMode ? [] : keywords.filter((flow) => flow.keyword.toLowerCase() === (role.kind === "edit" ? "edit" : role.raw.toLowerCase()))
    // `<Motion:last>` is a frame of a box called Motion.
    const takes = (flow: (typeof keywords)[number], name: string) => flow.kinds.includes(this.wordKindOf(name, besides) ?? "") && mentionRoleOf(`${flow.keyword}:${name}`).kind !== "reference"
    if (asked.length && !rest.includes(".") && !rest.includes(":")) {
      const boxes = this.boxesLike(nameKey(rest), besides)
      const own = !rest || SELF.startsWith(nameKey(rest)) ? numbersOf(this.get(besides)?.asset).slice(-1).map((number) => `${SELF}.${number}`) : []
      const fit = asked.flatMap((flow) => [...boxes, ...own].filter((name) => takes(flow, name)).map((name) => `${flow.keyword}:${name}`))
      // A picture marked to edit is no keyword, but any model reads it.
      if (role.kind !== "edit" || fit.length) return fit
    }
    if (role.kind === "slot" && !slotMode && !faceMode && !plainOrbit) return []
    const query = role.kind === "reference" || plainOrbit ? typed : rest
    const prefix = slotMode ? `${slotMentionPrefix(slotMode)}:` : editMode ? "Edit:" : ""
    const isTextAsset = (name: string) => this.kindOf(name, besides) === "text"
    const matchesSlot = (slot: BoxField, candidate: string) => {
      const kind = this.kindOf(candidate, besides)
      if (!kind || kind === "text") return false
      return !slot.accept || slot.accept === "file" || kind === slot.accept
    }

    const angle = /^(.+):([^:]*)$/.exec(query)
    if (angle) {
      const base = angle[1]
      const file = this.fileOf(base, besides)
      const orbit = file?.field === "video" ? orbitOf(file) : null
      if (orbit && (!slotMode || !slotMode.accept || slotMode.accept === "image" || slotMode.accept === "file")) {
        const suffixPrefix = angle[2].replace(/°/g, "deg").toLowerCase()
        const angles: number[] = []
        for (let deg = 0; deg < orbit.degrees; deg += 45) angles.push(deg)
        if (!orbit.loops) angles.push(orbit.degrees)
        return angles
          .map((deg) => `${deg}deg`)
          .filter((suffix) => suffix.startsWith(suffixPrefix))
          .map((suffix) => `${prefix}${base}:${suffix}`)
      }
    }
    // Dotted look selectors share the prompt editor with ordinary file versions.
    const selector = /^([^.]+)\.([^.]*)$/.exec(query)
    if (selector && !prefix) {
      const base = this.nameOf(selector[1])
      const character = base && characterOf(this.valueOf(base, "character"))
      if (character) {
        return character.looks.filter((look) => look.approved && nameKey(look.name).startsWith(nameKey(selector[2])))
          .map((look) => (faceMode ? "Face:" : "") + base + "." + look.name)
      }
    }
    const facesOf = (names: string[]) => names
      .filter((name) => characterOf(this.valueOf(name, "character"))?.looks[0]?.approved)
      .map((name) => "Face:" + name)
    if (faceMode) return facesOf(this.boxesLike(nameKey(query), besides))
    const version = /^(.+)\.(\d*)$/.exec(query)
    if (version) {
      const of = isSelf(version[1]) ? besides : this.nameOf(version[1])
      if (editMode && of && this.get(of)?.asset?.kind === "text") return []
      const numbers = numbersOf(this.get(of ?? "")?.asset)
        .filter((number) => String(number).startsWith(version[2]))
        .filter((number) => !slotMode || matchesSlot(slotMode, `${version[1]}.${number}`))
      const boxes = this.boxesLike(nameKey(query), besides).filter((name) =>
        slotMode ? matchesSlot(slotMode, name) : !editMode || !isTextAsset(name),
      )
      return [...boxes.map((name) => `${prefix}${name}`), ...numbers.reverse().map((number) => `${prefix}${version[1]}.${number}`)]
    }
    const key = nameKey(query)
    const selfAsset = this.get(besides)?.asset
    const selfVersions = numbersOf(selfAsset)
    const canEditSelf = selfAsset?.kind !== "text"
    if (slotMode) {
      const boxes = this.boxesLike(key, besides).filter((name) => matchesSlot(slotMode, name))
      const own =
        !key || SELF.startsWith(key)
          ? selfVersions
              .slice(-1)
              .map((number) => `${SELF}.${number}`)
              .filter((cand) => matchesSlot(slotMode, cand))
              .map((cand) => `${prefix}${cand}`)
          : []
      return [...boxes.map((name) => `${prefix}${name}`), ...own]
    }
    if (editMode) {
      const boxes = this.boxesLike(key, besides).filter((name) => !isTextAsset(name))
      const own =
        canEditSelf && (!key || SELF.startsWith(key))
          ? selfVersions.slice(-1).map((number) => `${prefix}${SELF}.${number}`)
          : []
      return [...boxes.map((name) => `${prefix}${name}`), ...own]
    }
    const boxes = this.boxesLike(key, besides)
    const own = key && SELF.startsWith(key) ? selfVersions.slice(-1).map((number) => `${SELF}.${number}`) : []
    const plain = [...boxes, ...own]
    const lowered = query.toLowerCase()
    const allBoxes = lowered ? this.boxesLike("", besides) : boxes
    const prefixMatched: string[] = []
    const secondary: string[] = []
    if (!slotFieldFor(slots, "face")) {
      if (lowered && "face:".startsWith(lowered)) prefixMatched.push(...facesOf(allBoxes))
      else prefixMatched.push(...facesOf(boxes))
    }
    const editPrefixMatch = Boolean(lowered && "edit:".startsWith(lowered))
    const editCandidates = plate ? [] : editPrefixMatch
      ? [
          ...allBoxes.filter((name) => !isTextAsset(name)).map((name) => `Edit:${name}`),
          ...(canEditSelf ? selfVersions.slice(-1).map((number) => `Edit:${SELF}.${number}`) : []),
        ]
      : [
          ...boxes.filter((name) => !isTextAsset(name)).map((name) => `Edit:${name}`),
          ...(canEditSelf && own.length ? own.map((name) => `Edit:${name}`) : []),
        ]
    if (editPrefixMatch) prefixMatched.push(...editCandidates)
    else secondary.push(...editCandidates)

    for (const slot of slots) {
      const slotPref = `${slotMentionPrefix(slot)}:`
      const slotPrefixMatch = Boolean(lowered && (slotPref.toLowerCase().startsWith(lowered)
        || slotFieldKey(slot.field).startsWith(slotFieldKey(lowered))))
      const sourceBoxes = slotPrefixMatch ? allBoxes : boxes
      const matched = sourceBoxes.filter((name) => matchesSlot(slot, name)).map((name) => `${slotPref}${name}`)
      const ownMatched =
        slotPrefixMatch || own.length > 0
          ? selfVersions
              .slice(-1)
              .map((number) => `${SELF}.${number}`)
              .filter((cand) => matchesSlot(slot, cand))
              .map((cand) => `${slotPref}${cand}`)
          : []
      if (slotPrefixMatch) prefixMatched.push(...matched, ...ownMatched)
      else secondary.push(...matched, ...ownMatched)
    }
    for (const flow of keywords) {
      const typed = Boolean(lowered && `${flow.keyword.toLowerCase()}:`.startsWith(lowered))
      const fit = (typed ? allBoxes : boxes).filter((name) => takes(flow, name)).map((name) => `${flow.keyword}:${name}`)
      if (typed) prefixMatched.unshift(...fit)
      else secondary.unshift(...fit)
    }
    return [...new Set([...plain, ...prefixMatched, ...secondary])]
  }

  private boxesLike(key: string, besides: string): string[] {
    const names: string[] = []
    for (const rec of this.activeRecords()) {
      if (rec.localName !== besides && !rec.entity && nameKey(rec.localName).startsWith(key)) {
        names.push(rec.localName)
      }
    }
    return names.sort()
  }

  nameOf(mention: string): string | null {
    const exact = this.get(mention)
    if (exact) return exact.localName
    const key = nameKey(mention)
    for (const rec of this.activeRecords()) {
      if (nameKey(rec.localName) === key) return rec.localName
    }
    return null
  }

  mentionOf(said: string, asset: string): { name: string; number?: number; gone?: boolean; look?: string } | null {
    const mention = baseOf(said)
    const name = this.nameOf(mention)
    if (name) return { name }
    const version = versionOf(mention)
    const of = version && (this.nameOf(version.name) ?? (isSelf(version.name) ? asset : null))
    if (of && version) return { name: of, number: version.number, gone: !numbersOf(this.get(of)?.asset).includes(version.number) }
    const dotted = mention.includes(".") ? this.nameOf(asName(mention)) : null
    const selector = /^([^.]+)\.([^.]+)$/.exec(mention)
    const base = selector && this.nameOf(selector[1])
    const character = base && characterOf(this.valueOf(base, "character"))
    // A literal name was checked first. An underscore-normalized filename
    // must not steal a Look from an explicitly named Character.
    if (!character || !selector || !base) return dotted ? { name: dotted } : null
    const look = resolveLook(character, selector[2])
    return { name: base, look: selector[2], gone: !look?.approved }
  }

  fileOf(mention: string, asset: string): Shown | null {
    const said = this.mentionOf(mention, asset)
    const rec = said && this.get(said.name)
    if (!rec) return null
    const role = mentionRoleOf(mention)
    if (role.kind === "slot" && role.key === "face") {
      const character = characterOf(valueIn(rec, "character"))
      if (character) {
        const look = said.look ? resolveLook(character, said.look) : character.looks[0]
        const take = look?.takes.find((t) => t.id === look.approved)
        return take ? { output: "face", field: "image", path: "", sha256: take.face } : null
      }
    }
    if (said.number === undefined) return selectedOf(rec)
    const main = versionIn(rec.asset, said.number)?.main
    return main ? { ...main, number: said.number } : null
  }

  kindOf(mention: string, asset: string): string | undefined {
    const said = this.mentionOf(mention, asset)
    const rec = said && this.get(said.name)
    if (!rec) return undefined
    const angled = angleOf(mention)
    if (angled && angled.to === undefined) return "image"
    return this.fileOf(mention, asset)?.field ?? rec.asset?.kind
  }

  carriedVersion(asset?: string): string | null {
    const held = carriedFile.get()
    if (!held?.from || !held.number) return null
    return asset === undefined ? held.from : mentionFrom(asset, held.from, held.number)
  }

  openCaret(node: string, place: string, insert: (name: string) => void): () => void {
    const key = `${node}:${place}`
    this.carets.set(key, insert)
    return () => void this.carets.delete(key)
  }

  /** Names each of `names` in text `place` of `node`, where its caret last was. */
  nameIn(node: string, place: string, names: string[]) {
    for (const name of names) this.carets.get(`${node}:${place}`)?.(name)
  }

  // ─── Drag Drop Targets ────────────────────────────────────────────────────

  /** The boxes that show a picture, by name. */
  pictures(): string[] {
    return [...this.activeRecords()].filter((rec) => rec.asset?.kind === "image" && !rec.asset.fields?.character && shownOf(rec)?.field === "image").map((rec) => rec.localName).sort()
  }

  takeInto(target: string, names: string[]) {
    const rec = this.get(target)
    const asset = rec?.asset
    const given = [...new Set(names)].filter((name) => name !== target)
    if (!rec || !asset || !given.length) return
    if (asset.fields?.character) return addPhotos(this, rec.id, given)
    const tags = given.map((name) => `<${name}>`)
    const asText = (held: unknown) => [typeof held === "string" ? held.trimEnd() : "", ...tags].filter(Boolean).join(" ")
    const fields = fieldsOf(asset, this.tools.get())
    if (asset.timeline) {
      const rows = rowsOf(asset.timeline)
      const taken = given.flatMap((name) => clipOf(this, name, asset.timeline?.fps ?? 24) ?? [])
      if (taken.length < given.length) this.here("Only videos and images can go on a Timeline")
      if (!taken.length) return
      void this.setFields(target, cutFields(rows, rows.map((row, n) => (n === ownOf(rows) ? { ...row, clips: [...row.clips, ...taken] } : row)), this.valueOf(target, "aspect_ratio")))
      this.join(target)
      return
    }
    const isText = (field: { type: string }) => field.type === "prompt" || field.type === "words"
    const text = fields.find(isText)
    if (text) return void this.setFields(target, { [text.field]: asText(this.valueOf(target, text.field)) })
    const group = fields.find((field) => field.type === "group" && field.list && field.members?.some(isText))
    if (group) {
      const words = group.members!.find(isText)!
      const rows = fullRows(group, rowsIn(this.valueOf(target, group.field)))
      return void this.setFields(target, {
        [group.field]: rows.map((row, i) => (i ? row : { ...row, [words.field]: asText(row[words.field]) })),
      })
    }
    const slot = fields.find((field) => field.type === "slot" && (field.multiple || !this.valueOf(target, field.field)))
    if (!slot) return
    const wrong = given.find((name) => slot.accept && this.kindOf(name, target) !== slot.accept)
    if (wrong) {
      return void this.here(
        `${slot.label} takes ${slot.accept === "image" ? "an image" : slot.accept === "video" ? "a video" : "audio"}, and ${wrong} isn't ${slot.accept === "audio" ? "audio" : "one"}`,
      )
    }
    const held = this.valueOf(target, slot.field)
    void this.setFields(target, {
      [slot.field]: slot.multiple ? [...(Array.isArray(held) ? held : []), ...tags] : tags.at(-1),
    })
  }

  // ─── Deleting ─────────────────────────────────────────────────────────────

  remove(names: string[]) {
    const going = names
      .flatMap((name) => {
        const rec = this.get(name)
        if (!rec?.asset) return []
        for (const held of rec.asset.prefixes ?? []) this.takeBack(held.main?.sha256)
        return this.takeBack(rec.asset.sha256) ? [] : [rec]
      })
    if (!going.length) return
    const goingNames = going.map((r) => r.localName)
    const what = going.length === 1 ? goingNames[0] : `${going.length} boxes`
    const edit = this.step(`Deleted ${what}`, goingNames)

    for (const rec of going) {
      const id = rec.id
      const name = rec.localName
      const serverName = rec.serverName ?? name
      const snapshot: GoneSnapshot = {
        localName: name,
        serverName,
        record: rec,
      }
      this.applyOverlayEvent(id, {
        type: "user_delete",
        serverName,
        snapshot,
        baseRev: rec.serverAsset?.etag ?? null,
      })
      this.serverRows?.delete(name)
      this.removeRecord(id, rec, true)
      this.ports.forget([serverName])

      const currentServerName = () => {
        const cur = this.records.get(id)
        return (cur?.overlay.kind === "deleting" ? cur.overlay.serverName : cur?.serverName) ?? serverName
      }
      this.outbox.add<AssetDeleted>({
        changes: bothOf(id),
        edit,
        send: (once, action, heard) => this.client.deleteAsset(this.projectId!, currentServerName(), { once, edit, action, heard }),
        done: (_, at) => {
          const targetName = currentServerName()
          this.applyOverlayEvent(id, { type: "server_ack", op: "delete", ackSeq: this.since(id, at) })
          this.ports.forgotten([targetName])
          this.caughtUp()
        },
        landed: (error) => (error.status === 404 ? { name: currentServerName() } : undefined),
        refused: (error) => {
          const targetName = currentServerName()
          const effects = this.applyOverlayEvent(id, {
            type: "server_error",
            op: "delete",
            error,
          })
          for (const eff of effects) {
            if (eff.type === "restore_node") this.restoreSnapshot(eff.snapshot)
          }
          this.ports.readAgain([targetName], true)
          this.history.forget(edit)
          this.here(`Couldn't delete ${name}`, error, name)
        },
      })
    }
  }

  private restoreSnapshot(snapshot: GoneSnapshot, asCreating = false) {
    const { record, localName, serverName } = snapshot
    const row = cardOfPose(record.pose)
    const collidingId = this.byLocalName.get(localName)
    if (collidingId && collidingId !== record.id) {
      this.renameLocalRecord(collidingId, this.nameFor(localName), true)
    }
    const overlay: NodeOverlay = asCreating
      ? {
          kind: "creating",
          tempId: record.id,
          stage: "submitting",
          seq: NOT_YET,
          initialAsset: record.serverAsset ?? record.asset,
        }
      : { kind: "idle" }
    const restored: NodeRecord = {
      ...record,
      localName,
      serverName,
      overlay,
      pose: { kind: "synced", card: row },
    }
    this.serverRows?.set(localName, row)
    this.commitRecord(restored)
    this.viewport?.upsertNodes(this.buildBoardNode(restored, row))
    this.notify(localName)
  }

  // ─── Undo & Redo ──────────────────────────────────────────────────────────

  /** History scope for single-node internal edits on `name`: `"node:<box_id>"`, falling back to `"node_name:<key>"` while unacked. */
  nodeScopeFor(name: string): string {
    const rec = this.get(name)
    const boxId = rec?.serverAsset?.id || rec?.asset?.id
    if (boxId) return `node:${boxId}`
    return `node_name:${nameKey(rec?.serverName ?? rec?.localName ?? name)}`
  }

  /** Active history scope: `"canvas"` in free-roam mode, or `"node:<box_id>"` when focused on a node. */
  activeHistoryScope(): string {
    const focused = this.focusedName.get()
    return focused ? this.nodeScopeFor(focused) : SCOPE_CANVAS
  }

  private step(
    words: string,
    names: string[],
    edit: string = crypto.randomUUID(),
    scope: string = SCOPE_CANVAS,
    nodeId?: NodeId,
    touchesAsset: boolean = scope !== SCOPE_CANVAS,
    onCanvas = scope !== SCOPE_CANVAS && !this.focusedName.get(),
  ): string {
    const before = this.early.get(edit) ?? []
    this.early.delete(edit)
    this.history.did({
      edit,
      scope,
      nodeId,
      onCanvas,
      touchesAsset,
      words,
      before: [
        ...before,
        ...names.map((name) => this.snap(name)).filter((snap) => !before.some((held) => held.name === snap.name)),
      ],
    })
    return edit
  }

  /** A step inside box `name`. What was typed in Focus may be saved only once that's shut: it's no step of the canvas. */
  private stepNode(name: string, words: string, edit?: string, typed?: boolean): string {
    return this.step(words, [name], edit, this.nodeScopeFor(name), this.idOf(name), true, !typed && !this.focusedName.get())
  }

  newStep(words: string, names: string[] = [], edit?: string, scope: string = SCOPE_CANVAS, nodeId?: NodeId, touchesAsset: boolean = scope !== SCOPE_CANVAS): string {
    return this.step(words, names, edit, scope, nodeId, touchesAsset)
  }

  /** A step of box `name`'s page that changes `others` too, or them alone: Undo there takes it back. */
  stepOn(name: string, others: string[], words: string): string {
    const edit = this.step(words, [name, ...others], undefined, this.nodeScopeFor(name), this.idOf(name), true)
    this.history.stepOf({ edit })!.apart = true
    return edit
  }

  joinStep(edit: string, names: string[]) {
    const before = this.history.stepOf({ edit })?.before ?? this.early.get(edit) ?? []
    if (!this.history.stepOf({ edit })) this.early.set(edit, before)
    for (const name of names) {
      if (!before.some((held) => held.name === name)) before.push(this.snap(name))
    }
  }

  private snap(name: string): Snap {
    const rec = this.get(name)
    return {
      name,
      node: rec?.id,
      record: rec,
      row: rec ? { ...cardOfPose(rec.pose) } : (this.serverRows?.get(name) ?? undefined),
    }
  }

  undo(target?: Target) {
    const resolved = target ?? this.history.nextUndo(this.activeHistoryScope())?.target
    if (resolved) this.historyStep(resolved, true)
  }

  redo(target?: Target) {
    const resolved = target ?? this.history.nextRedo(this.activeHistoryScope())?.target
    if (resolved) this.historyStep(resolved, false)
  }

  private historyStep(target: Target, back: boolean) {
    const id = this.projectId
    if (!id) return
    const words = this.history.wordsOf(target)
    this.typing = null
    if (back && (this.takeAllBack(target) || this.unsay(target))) return
    for (const edit of this.history.editsOf(target)) this.showSwitched(edit, back)
    const shown = this.showStep(target, back)
    this.history.mark(target, back)
    const verb = back ? "undo" : "redo"
    const body: HistoryStep = {
      ...(target.entry !== undefined ? { entry: target.entry } : {}),
      ...(target.edit !== undefined ? { edit: target.edit } : {}),
      ...(target.scope !== undefined ? { scope: target.scope } : {}),
    }
    const refreshScope = target.scope ?? this.history.scopeOf(target)
    this.outbox.add<HistoryStepped>({
      changes: this.changedBy(target),
      send: (once, action, heard) => this.client[verb](id, body, { once, action, heard }),
      done: (answer, at) => {
        shown.settle(at)
        if (answer.lost?.length) this.here(answer.lost.map((said) => `${said}.`).join(" "))
        this.history.read(refreshScope)
      },
      refused: (error) => {
        shown.release()
        this.history.unmark(target)
        if (error instanceof ApiError && error.body.code === "history_unknown" && target.edit) {
          this.history.forget(target.edit)
        } else if (error instanceof ApiError && error.body.code === "history_conflict") {
          this.here(error.message, error)
        } else {
          this.here(`Couldn't ${verb} ${words}`, error)
        }
        this.history.read(refreshScope)
      },
    })
  }

  /** A step that opened a draft, undone or done again: the one before shows, or that one, where somebody writes. */
  private showSwitched(edit: string, back: boolean) {
    const step = this.switched.get(edit)
    const to = step && (back ? step.from : step.to)
    const cur = step && this.draftTakes.get(step.id)
    if (!to || !cur?.drafts.some((draft) => draft.id === to)) return
    void this.save(this.getById(step.id)!.localName)
    this.draftTakes.set(step.id, { ...cur, activeDraftId: to })
    this.updateRecord(step.id, (rec) => ({ ...rec }))
  }

  /** What `target` changed: its boxes. */
  private changedBy(target: Target): string[] {
    const step = this.history.stepOf(target)
    return (step?.before ?? []).flatMap((held) => held.node ?? this.byLocalName.get(held.name) ?? []).flatMap(bothOf)
  }

  /** Stops the uploads `target` is made of. Whether that's all of it, none of it saved: then there's nothing to undo at Calcifer. */
  private takeAllBack(target: Target): boolean {
    const edits = this.history.editsOf(target)
    const files = [...this.uploads].flatMap(([here, upload]) => (edits.includes(upload.edit) ? [here] : []))
    const all = files.length > 0 && edits.flatMap((edit) => this.madeBy(edit)).every((id) => files.includes(this.getById(id)?.asset?.sha256 ?? ""))
    for (const here of files) this.takeBack(here)
    return all
  }

  /** Takes back an edit of which nothing went yet: it only named what isn't there. Whether it was one. */
  private unsay(target: Target): boolean {
    const edits = this.history.editsOf(target)
    if (!edits.length || !edits.every((edit) => this.silent.has(edit))) return false
    this.showStep(target, true).settle()
    for (const edit of edits) {
      this.silent.delete(edit)
      this.history.forget(edit)
    }
    return true
  }

  private showStep(target: Target, back: boolean): { settle(at?: number): void; release(): void } {
    const step = this.history.stepOf(target)
    if (!step) return { settle: () => {}, release: () => {} }
    if (back) {
      step.after = step.before.map((held) => this.snap((held.node && this.nameOfId(held.node)) || held.name))
    }
    const touchesAsset = step.touchesAsset ?? step.scope !== SCOPE_CANVAS
    return step.after && !back
      ? this.showAs(step.after, step.edit, step.scope, touchesAsset)
      : back
        ? this.showAs(step.before, step.edit, step.scope, touchesAsset)
        : { settle: () => {}, release: () => {} }
  }

  private showAs(snaps: Snap[], edit: string, scope: string = SCOPE_CANVAS, touchesAsset: boolean = scope !== SCOPE_CANVAS): { settle(at?: number): void; release(): void } {
    const touchesCanvas = scope === SCOPE_CANVAS
    const overlays: Array<{ id: NodeId } & ReturnType<CanvasStore["overlayPatch"]>> = []
    const backIds: NodeId[] = []
    const hidden: Array<{ id: NodeId; serverName: string }> = []
    const movedIds: NodeId[] = []
    const renamed: Array<{ id: NodeId; from: string; to: string }> = []

    for (const snap of snaps) {
      const existing = (snap.node ? this.getById(snap.node) : undefined) ?? this.get(snap.name)
      if (!snap.record) {
        if (!touchesCanvas || !existing) continue
        const serverName = existing.serverName ?? existing.localName
        this.applyOverlayEvent(existing.id, {
          type: "user_delete",
          serverName,
          snapshot: { localName: existing.localName, serverName, record: existing },
          baseRev: existing.serverAsset?.etag ?? null,
        })
        this.serverRows?.delete(existing.localName)
        this.removeRecord(existing.id, existing, true)
        this.ports.forget([serverName])
        hidden.push({ id: existing.id, serverName })
        continue
      }
      if (!existing) {
        if (!touchesCanvas) continue
        const restoreId = snap.node ?? this.allocId()
        const restoreRow = snap.row ?? cardOfPose(snap.record.pose)
        this.restoreSnapshot(
          {
            localName: snap.name,
            serverName: snap.name,
            record: { ...snap.record, id: restoreId, pose: { kind: "synced", card: restoreRow } },
          },
          true,
        )
        this.owes(restoreId, valuesOf(snap.record), edit)
        backIds.push(restoreId)
        continue
      }
      if (touchesCanvas && existing.localName !== snap.name) {
        const from = existing.localName
        this.applyOverlayEvent(existing.id, {
          type: "user_rename",
          fromName: from,
          toName: snap.name,
          currentServerName: existing.serverName,
          baseRev: existing.serverAsset?.etag ?? null,
        })
        this.renameLocalRecord(existing.id, snap.name, true)
        renamed.push({ id: existing.id, from, to: snap.name })
      }
      const cur = this.getById(existing.id)!
      if (touchesAsset && snap.record.asset && cur.asset) {
        clearTimeout(this.pauses.get(cur.id))
        this.pauses.delete(cur.id)
        this.typedFrom.delete(cur.id)
        this.applyOverlayEvent(cur.id, { type: "user_clear_write" })
        this.unsaid.delete(cur.id)
        overlays.push({ id: cur.id, ...this.overlayPatch(cur.id, rowOf(snap.record.asset)) })
        this.owes(cur.id, valuesOf(snap.record), edit)
        this.reshape(cur.localName)
        this.keepWords(cur.id)
      }
      if (touchesCanvas && snap.row && !sameCard(snap.row, cardOfPose(cur.pose))) {
        this.serverRows?.set(cur.localName, snap.row)
        const latest = this.getById(cur.id)!
        const collapsed = Boolean(snap.row.collapsed && (!latest.asset || latest.asset.kind === "text"))
        this.commitRecord({
          ...latest,
          pose: {
            kind: "moving",
            target: snap.row,
            from: undefined,
            baseCanvasSeq: this.canvasSeq,
            edits: EMPTY_SET,
            stage: "acked",
            ackAt: performance.now(),
          },
          ui: {
            ...latest.ui,
            collapsed: collapsed || undefined,
          },
        })
        this.glide(cur.localName, snap.row)
        this.reshape(cur.localName, true)
        movedIds.push(cur.id)
      }
    }

    const hiddenNames = hidden.map((h) => h.serverName)
    const names = [...new Set([...snaps.map((s) => s.name), ...hiddenNames])]
    return {
      settle: (at) => {
        for (const { id, ack } of overlays) ack(this.since(id, at), undefined, at === undefined)
        for (const { id } of hidden) this.applyOverlayEvent(id, { type: "server_ack", op: "delete", ackSeq: this.since(id, at) })
        this.ports.forgotten(hiddenNames)
        for (const id of backIds) {
          const cur = this.getById(id)
          if (cur) this.applyOverlayEvent(id, { type: "server_ack", op: "create", ackSeq: this.since(id, at), serverName: cur.localName })
        }
        for (const { id, to } of renamed) {
          this.applyOverlayEvent(id, { type: "server_ack", op: "rename", ackSeq: this.since(id, at), serverName: to })
        }
        this.caughtUp()
        const there = names.filter((n) => !hiddenNames.includes(n))
        if (there.length) this.ports.readAgain(there, backIds.length > 0)
      },
      release: () => {
        for (const o of overlays) o.drop()
        for (const id of backIds) {
          this.applyOverlayEvent(id, { type: "server_ack", op: "create", ackSeq: this.since(id) })
        }
        for (const { id } of hidden) {
          const effects = this.applyOverlayEvent(id, { type: "server_error", op: "delete", error: null })
          for (const eff of effects) if (eff.type === "restore_node") this.restoreSnapshot(eff.snapshot)
        }
        for (const id of movedIds) {
          const cur = this.getById(id)
          if (cur) this.commitRecord({ ...cur, pose: clearAckedPoseMask(cur.pose) })
        }
        for (const { id, from } of renamed) {
          this.applyOverlayEvent(id, { type: "server_error", op: "rename", error: null, revertedToServerName: from })
          const cur = this.getById(id)
          if (cur && cur.localName !== from) this.renameLocalRecord(id, from, true)
        }
        if (renamed.length && this.state && this.serverRows && this.viewport) this.reconcile()
        this.ports.readAgain(names)
        if (this.projectId) {
          void this.client.canvas(this.projectId).then(({ cards, seq }) => this.applyCanvas(cards, 0, seq), () => {})
        }
      },
    }
  }

  // ─── File Imports & Placement ─────────────────────────────────────────────

  holdsFile(sha256: string): boolean {
    for (const rec of this.activeRecords()) {
      if (rec.asset?.sha256 === sha256) return true
    }
    return Boolean(
      this.state?.assets.some(
        (asset) => asset.sha256 === sha256 || Object.values(asset.files ?? {}).some((file) => file.sha256 === sha256),
      ),
    )
  }

  private clearOf(key: string, at: Card, edit: string): Card {
    const rec = this.get(key)
    if (!rec) return at
    const w = at.w ?? widthFor(rec)
    const h = heightFor(rec, w)
    const start = clampCardBox({ x: at.x, y: at.y, w }, h + underOf(rec))
    const field = this.field(new Set([key]))
    const { pushed, ...fitted } = fit(this.laid(key, { x: start.x, y: start.y, w, h }), field, {
      tall: this.tallOf(key),
      pushes: this.pushable(new Set([key])),
    })
    this.gesture = edit
    this.push(field, pushed)
    this.gesture = null
    const canonical = canvasBox(rec, fitted)
    return clampCardBox({ x: Math.round(canonical.x), y: Math.round(canonical.y), w: Math.round(canonical.w) }, fitted.h)
  }

  nameWillBe(name: string): string | null {
    const rec = this.get(name)
    if (rec?.ui.draftName === undefined) return null
    const typed = asName(rec.ui.draftName)
    const will = freeName(typed, this.takenBesides(rec.localName))
    return typed && will !== typed ? will : null
  }

  setAspect(name: string, aspect: number) {
    const rec = this.get(name)
    if (!rec || rec.ui.aspect === aspect) return
    this.patchUiById(rec.id, { aspect })
    this.reshape(rec.localName)
  }

  toggleCollapsed(noteName: string) {
    const rec = this.get(noteName)
    if (!rec || rec.asset?.kind !== "text") return
    const before = cardOfPose(rec.pose)
    const nextCollapsed = !rec.ui.collapsed
    const edit = this.step(`${nextCollapsed ? "Collapsed" : "Expanded"} ${noteName}`, [noteName])
    const nextRow = this.withMeta(before, { collapsed: nextCollapsed })
    this.syncPoseCard(rec.id, nextRow)
    this.paintPose(rec.id)
    this.move(noteName, nextRow, undefined, edit)
    this.reshape(noteName, true)
  }

  // ─── Dragging & Resizing ──────────────────────────────────────────────────

  dragStarted(nodes: ElementNode[]) {
    for (const node of nodes) {
      const rec = this.get(node.data.name)
      if (!rec) continue
      const cur = cardOfPose(rec.pose)
      const origin: Card = { ...cur, x: node.position.x, y: node.position.y }
      this.commitRecord({ ...rec, pose: startDragPose(rec.pose, origin) })
    }
  }

  isDragging(name: string): boolean {
    const rec = this.get(name)
    return Boolean(rec && isPoseDragging(rec.pose))
  }

  dragStopped(nodes: ElementNode[]) {
    const ordered = [...nodes].sort((a, b) => (a.data.name < b.data.name ? -1 : 1))
    const names = ordered.map((node) => node.data.name)
    const moved = new Map(ordered.map((node) => [node.data.name, this.draggedRow(node)]))

    for (const name of names) {
      const rec = this.get(name)
      if (rec?.pose.kind === "dragging") {
        this.commitRecord({ ...rec, pose: { kind: "synced", card: rec.pose.origin } })
      }
    }

    const held = new Set(names)
    const field = this.field(held)
    const boxes = names.filter((name) => {
      const rec = this.get(name)
      const next = moved.get(name)!
      const prev = this.serverRows?.get(name)
      return Boolean(rec && (!prev || !sameCard(next, prev)))
    })
    this.gesture = boxes.length
      ? this.step(`Moved ${boxes.length > 3 ? `${boxes.length} boxes` : boxes.join(", ")}`, boxes)
      : null

    if (ordered.length === 1) {
      const name = ordered[0].data.name
      const rec = this.get(name)
      if (rec) {
        const row = moved.get(name)!
        const box = this.laid(name, { x: row.x, y: row.y, w: row.w ?? CARD_WIDTH, h: heightFor(rec, row.w ?? CARD_WIDTH) })
        this.syncPoseCard(rec.id, row)
        this.paintPose(rec.id)
        this.move(name, row)
        field.add(name, this.giveWay(name, field, box, { tall: this.tallOf(name), pushes: this.pushable(held) }))
      }
    } else if (ordered.length > 1) {
      const anchors = new Map<string, Box>()
      for (const name of names) {
        const rec = this.get(name)
        if (!rec) continue
        const row = moved.get(name)!
        anchors.set(name, this.laid(name, { x: row.x, y: row.y, w: row.w ?? CARD_WIDTH, h: heightFor(rec, row.w ?? CARD_WIDTH) }))
      }
      if (anchors.size) {
        const fitted = fitGroup(anchors, field, this.pushable(held))
        this.push(field, fitted.pushed)
        for (const [name, box] of fitted.anchors) {
          const rec = this.get(name)
          if (!rec) continue
          const orig = anchors.get(name)!
          const row = moved.get(name)!
          if (box.x === orig.x && box.y === orig.y && box.w === orig.w) {
            this.syncPoseCard(rec.id, row)
            this.paintPose(rec.id)
            this.move(name, row)
          } else {
            this.syncPoseCard(rec.id, row)
            this.slide(name, box)
          }
          field.add(name, this.boxOf(name) ?? box)
        }
      }
    }
    this.gesture = null
  }

  dragDropped(nodes: ElementNode[]) {
    for (const node of nodes) {
      const rec = this.get(node.data.name)
      if (!rec) continue
      const { pose, origin } = cancelDragPose(rec.pose)
      this.commitRecord({ ...rec, pose })
      if (origin) this.glide(rec.localName, origin)
    }
  }

  setWidth(name: string, width: number, keep = true, edit?: string) {
    const rec = this.get(name)
    if (!rec) return
    const id = rec.id
    const node = this.viewport?.getNode(id)
    if (!node) return
    if (this.pulling?.id !== id) this.pulling = { id, was: this.boxOf(name) ?? undefined, shown: new Set() }
    const pulling = this.pulling
    const before = cardOfPose(rec.pose)
    this.syncPoseCard(id, { ...before, w: width })
    this.paintPose(id)
    const row = this.withMeta({ x: Math.round(before.x), y: Math.round(before.y), w: Math.round(width) }, before)
    const latest = this.getById(id)!
    const box = this.laid(name, { x: row.x, y: row.y, w: row.w!, h: heightFor(latest, row.w!) })
    const beside = new Set([name])
    const may = this.pushable(beside)
    if (!keep) {
      pulling.field ??= this.field(beside)
      const pushed = pushAside(box, pulling.field, may, pulling.was)
      this.letBack(pushed)
      const nextShown = new Set<NodeId>()
      for (const [other, to] of pushed) {
        const otherRec = this.get(other)
        if (!otherRec) continue
        nextShown.add(otherRec.id)
        const canonical = canvasBox(otherRec, to)
        this.glide(other, { x: Math.round(canonical.x), y: Math.round(canonical.y) })
      }
      pulling.shown = nextShown
      return
    }
    this.letBack(new Map())
    const field = this.field(beside)
    const fitted = fit(box, field, { pushes: may, was: pulling.was })
    this.letBack(fitted.pushed)
    this.pulling = null
    this.gesture = edit ?? this.step(`Resized ${name}`, [name])
    this.move(name, row)
    this.push(field, fitted.pushed)
    if (fitted.x !== box.x || fitted.y !== box.y || fitted.w !== box.w) this.slide(name, fitted)
    this.gesture = null
    this.reshape(name, true)
  }

  cancelPull(name: string, width: number) {
    const rec = this.get(name)
    if (!rec) return
    this.patchUiById(rec.id, { shape: undefined })
    const before = cardOfPose(rec.pose)
    this.syncPoseCard(rec.id, { ...before, w: width })
    this.paintPose(rec.id)
    this.letBack(new Map())
    if (this.pulling?.id === rec.id) this.pulling = null
    this.reshape(name)
  }

  private letBack(pushed: Map<string, Box>) {
    for (const otherId of this.pulling?.shown ?? []) {
      const other = this.getById(otherId)
      if (!other) continue
      const row = this.serverRows?.get(other.localName)
      if (!pushed.has(other.localName) && row) this.glide(other.localName, row)
    }
  }

  drawShape(name: string, width: number, height: number) {
    this.patchUi(name, { shape: `${width}:${height}` })
    this.setWidth(name, width, false)
    this.reshape(name)
  }

  setShape(name: string, control: BoxField, width: number | undefined, shape: string) {
    const held = this.valueOf(name, control.field)
    if (held === shape && width === undefined) {
      this.patchUi(name, { shape: undefined })
      this.reshape(name)
      return
    }
    const edit = width !== undefined ? this.step(`Reshaped ${name}`, [name], undefined, SCOPE_CANVAS, undefined, true) : this.stepNode(name, `Reshaped ${name}`)
    if (held !== shape) void this.setField(name, control.field, shape, edit)
    this.patchUi(name, { shape: undefined })
    if (width !== undefined) this.setWidth(name, width, true, edit)
    else this.reshape(name)
  }

  unshape(name: string, field: string) {
    void this.setField(name, field, null)
    this.reshape(name)
  }

  // ─── Serial Outbox Action Dispatch (by NodeId!) ───────────────────────────

  /** It changes its box's words or settings, unless it says otherwise. */
  private act<T>(id: NodeId, action: BoxAction<T, Write>) {
    this.outbox.add({ changes: [id], ...this.ofBox(id, action) })
  }

  /** The one way to start a run, whatever was pressed for it: behind every file dropped before it, once box `id`'s words are `saved`. By `uses` it can be
   *  taken back. */
  private start<T>(id: NodeId, uses: string[], action: BoxAction<T, WriteInTurn>, saved = this.ready(this.getById(id)!.localName)) {
    const send = async (served: string, write: WriteInTurn) => {
      if (!(await saved)) throw new ApiError(409, { kind: "conflict", code: "not_saved", message: "What it uses couldn't be saved, so it wasn't sent" })
      return action.send(served, write)
    }
    this.outbox.add({ ...this.ofBox(id, { ...action, send }), uses })
  }

  /** `action`, by whatever its box is called as its turn comes. */
  private ofBox<T, S extends AbortSignal>(id: NodeId, action: BoxAction<T, Write & { once: S }>) {
    return {
      ...action,
      send: async (once: S, outboxed: string, heard: Heard) => {
        let refusedAs: string | undefined, at: number | undefined
        for (;;) {
          const rec = this.getById(id)
          const served = rec?.serverName ?? rec?.localName
          if (!rec || !served) return NOT_THERE
          try {
            return await action.send(served, { once, edit: action.edit, action: outboxed, heard: (revision) => heard((at = revision)) })
          } catch (error) {
            const unknown = error instanceof ApiError && error.status === 404 && error.body.code === "asset_unknown"
            if (!unknown) throw error
            const now = this.getById(id)
            if (!now || (now.serverName ?? now.localName) !== served) continue
            if (refusedAs === served || now.localName !== served) throw error
            refusedAs = served
            await this.heardOf(id, served, once, error, at)
          }
        }
      },
      done: (answer: T | typeof NOT_THERE, at?: number) => {
        if (answer !== NOT_THERE) action.done?.(answer as T, at)
        else action.gone?.()
      },
    }
  }

  /** The revision that has a write to box `id` whose answer named `at`. If it named none, it's newer than what's here. */
  private since(id: NodeId, at?: number): number {
    const rec = this.records.get(id)
    const name = rec?.overlay.kind === "deleting" ? rec.overlay.serverName : (rec?.serverName ?? rec?.localName)
    return at ?? seqAt(this.state, name ?? "") + 1
  }

  /** A write was answered: what came of its box before that answer, and has the write in it, is taken now. */
  private caughtUp() {
    const has = ({ overlay, serverName, localName }: NodeRecord) => {
      if (overlay.kind === "idle") return false
      const name = serverName ?? localName
      const at = seqAt(this.state, name)
      if (overlay.kind === "deleting") return overlay.ackSeq !== null && at > overlay.ackSeq
      if (overlay.seq >= 0 && at >= overlay.seq) return true
      const patches = writeStateOf(overlay)?.patches ?? []
      const row = patches.length ? this.state?.assets.find((asset) => asset.name === name) : undefined
      return Boolean(row && patches.some((patch) => hasPatch(patch, row, at)))
    }
    if (this.serverRows && this.viewport && [...this.records.values()].some(has)) this.reconcile()
  }

  private heardOf(id: NodeId, served: string, signal: AbortSignal, refusal: unknown, at?: number): Promise<void> {
    const cur = this.getById(id)
    if (!cur || (cur.serverName ?? cur.localName) !== served) return Promise.resolve()
    const refused = this.since(id, at)
    this.ports.readAgain([served])
    return new Promise((done, failed) => {
      const look = () => {
        if (signal.aborted) return end(() => failed(signal.reason))
        const now = this.getById(id)
        if (!now || (now.serverName ?? now.localName) !== served || seqAt(this.state, served) >= refused) return end(done)
        if (this.retired || !this.viewport) end(() => failed(refusal))
      }
      const end = (then: () => void) => {
        this.hearing.delete(look)
        signal.removeEventListener("abort", look)
        then()
      }
      this.hearing.add(look)
      signal.addEventListener("abort", look, { once: true })
      look()
    })
  }

  // ─── Creating & Placing Boxes ─────────────────────────────────────────────

  private nameFor(wanted: string): string {
    const taken: string[] = [this.assistantName.get()]
    for (const rec of this.activeRecords()) {
      taken.push(rec.localName)
      if (rec.overlay.kind === "renaming") taken.push(rec.overlay.draftName)
    }
    return freeName(wanted, taken)
  }

  deletedName(mention: string): boolean {
    const key = nameKey(baseOf(mention))
    return (this.state?.orphans ?? []).some((orphan) => nameKey(orphan.name) === key)
  }

  place<T extends { name: string; id?: string; etag?: string; kept?: Record<string, Card | null> }>(
    wanted: string,
    spec: PlaceSpec,
    dropped: Card,
    ask: (at: Card, write: Write, pushes: Pushes, fields: AssetPatch["fields"], name: string) => Promise<T>,
    refused: (error: unknown) => void,
    more?: Placement<T>,
  ): string {
    const one = async ([at]: Card[], write: Write, pushes: Pushes, [fields]: AssetPatch["fields"][], [name]: string[]) => {
      const answer = await ask(at, write, pushes, fields, name)
      return { made: [answer], kept: answer.kept }
    }
    return this.placeAll([{ wanted, spec, dropped }], one, refused, more)[0]
  }

  placeAll<T extends { name: string; id?: string; etag?: string }>(
    boxes: { wanted: string; spec: PlaceSpec; dropped: Card }[],
    ask: (at: Card[], write: Write, pushes: Pushes, fields: AssetPatch["fields"][], names: string[]) => Promise<{ made: T[]; kept?: Record<string, Card | null> }>,
    refused: (error: unknown) => void,
    { done, edit, bytes, copied = [] }: Placement<T> = {},
  ): string[] {
    const by = edit ?? this.step(`Added ${this.nameFor(boxes[0].wanted)}`, [])
    const reusedTargetIds: NodeId[] = []
    const placed = boxes.map(({ wanted, spec, dropped }) => {
      const name = this.nameFor(wanted)
      const id = this.allocId()
      // If `name` was recently renamed away onto another node, read that node too once creation acks!
      for (const rec of this.activeRecords()) {
        if (rec.overlay.kind === "renaming" && rec.overlay.fromServerName === name) {
          reusedTargetIds.push(rec.id)
        }
      }
      if (this.estimates.get().has(name)) {
        const next = new Map(this.estimates.get())
        next.delete(name)
        this.estimates.set(next)
      }
      forgetTriggers(this, name)

      const asset = { ...spec.asset, name }
      const overlay: NodeOverlay = {
        kind: "creating",
        tempId: id,
        stage: "submitting",
        seq: NOT_YET,
        initialAsset: asset,
      }
      const initial: NodeRecord = {
        id,
        localName: name,
        serverName: null,
        asset,
        overlay,
        pose: { kind: "synced", card: dropped },
        render: QUIET_RENDER,
        ui: { aspect: spec.aspect, viewed: spec.viewed, landing: true, draftName: spec.naming ? name : undefined },
      }
      this.commitRecord(initial)
      this.reauto(initial)
      const at = this.clearOf(name, dropped, by)
      const afterClear = this.getById(id)!
      this.commitRecord({
        ...afterClear,
        pose: {
          kind: "moving",
          target: at,
          from: undefined,
          baseCanvasSeq: this.canvasSeq,
          edits: EMPTY_SET,
          stage: "acked",
          ackAt: performance.now(),
        },
      })
      this.serverRows?.set(name, at)
      const node = this.buildBoardNode(this.getById(id)!, at)
      this.viewport?.upsertNodes(node)
      this.history.stepOf({ edit: by })?.before.push({ name, node: id })
      return { id, name, at }
    })

    // Copies are made at Calcifer: their fields aren't sent.
    const sayings = copied.length ? [] : placed.map(({ id }, i) => this.saying(id, boxes[i].spec.asset.fields ?? {}))
    let fields: AssetPatch["fields"][] | undefined
    let pushes: Pushes | undefined
    let names = placed.map(({ name }) => name)
    const here = boxes[0].spec.asset.sha256 ?? ""
    let digest = ""
    const named = boxes[0].spec.naming && new Promise<string>((done) => this.naming.set(placed[0].id, done))
    this.outbox.add<{ made: T[]; kept?: Record<string, Card | null> }>({
      changes: [...placed.map(({ id }) => id), ...copied].flatMap(bothOf),
      brings: () => this.getById(placed[0].id)?.localName ?? placed[0].name,
      edit: by,
      until: bytes && this.uploading(here, by, async (signal, again) => {
        const [sent, name] = await Promise.all([bytes(signal, again), named])
        digest = sent
        this.arriving.add(hexOf(digest))
        if (name) names = [name]
      }),
      send: (once, action, heard) => {
        pushes ??= this.pushesFor(by)
        fields ??= sayings.map((saying) => this.goAll(saying.id, this.goingOut(saying)))
        return ask(
          placed.map(({ at }) => at),
          { once, edit: by, action, heard },
          pushes,
          fields,
          names,
        )
      },
      done: (answer, revision) => {
        if (pushes) this.pushesSent(pushes, answer.kept)
        this.arriving.delete(hexOf(digest))
        if (bytes) this.fileSaved(placed[0].id, here, digest)
        placed.forEach(({ id, at }, i) => {
          const made: Partial<T> | undefined = answer.made ? answer.made[i] : {}
          if (!made) return
          const cur = this.getById(id)
          if (!cur) return
          this.went(id, cur.asset?.fields ?? {})
          const serverName = made.name ?? cur.localName
          this.applyOverlayEvent(id, {
            type: "server_ack",
            op: "create",
            ackSeq: this.since(id, revision),
            serverName,
            etag: made.etag,
          })
          // If server assigned a different name (e.g. another writer took it or rename refusal shifted it), adopt it unless user renamed it!
          const updated = this.getById(id)
          if (
            updated &&
            made.name &&
            made.name !== updated.localName &&
            updated.overlay.kind !== "renaming" &&
            !(updated.overlay.kind === "creating" && updated.overlay.pendingRename)
          ) {
            this.callOtherwise(id, made.name, false)
          }
          const final = this.getById(id)
          if (!final) return
          if ((made.etag || made.id) && final.asset) {
            const withMeta = {
              ...final.asset,
              ...(made.etag ? { etag: made.etag } : {}),
              ...(made.id ? { id: made.id } : {}),
            }
            this.commitRecord({
              ...final,
              asset: withMeta,
              overlay:
                final.overlay.kind === "creating"
                  ? { ...final.overlay, initialAsset: withMeta }
                  : final.overlay,
            })
          }
          if (this.pushedFor(by)) this.move(final.localName, this.serverRows?.get(final.localName) ?? at, undefined, by)
          done?.(final.localName, made, by)
        })
        this.readAfter([...placed.map(({ id }) => id), ...reusedTargetIds], true)
        this.sendMoves()
      },
      refused: (error) => {
        this.arriving.delete(hexOf(digest))
        if (bytes) this.files.drop(here)
        for (const { id } of placed) {
          this.naming.delete(id)
          const cur = this.getById(id)
          this.sayOtherwise((mention, said) => (said?.id === id ? null : mention))
          if (!cur) continue
          this.serverRows?.delete(cur.localName)
          this.removeRecord(id, cur)
        }
        // Boxes placed together, each saved by itself, are one edit: it's there while any of them is.
        if (!this.alive(by)) {
          this.unpush(by)
          this.history.forget(by)
        }
        if (!tookBack(error)) refused(error)
        this.sendMoves()
      },
    })
    if (!copied.length) placed.forEach(({ id }, i) => this.oweNames(id, boxes[i].spec.asset.fields ?? {}, by))
    return placed.map(({ name }) => name)
  }

  // ─── Moving & Batched Canvas Writes ───────────────────────────────────────

  private move(name: string, row: Card, from?: Card | null, edit = this.gesture, since?: number) {
    if (!Number.isFinite(row.x) || !Number.isFinite(row.y)) return
    const rec = this.get(name)
    if (!rec) return
    if (edit) this.joinStep(edit, [name])
    const nextPose = queueMovePose(rec.pose, row, {
      from,
      baseCanvasSeq: since ?? this.canvasSeq,
      edit,
    })
    const collapsed = Boolean(row.collapsed && (!rec.asset || rec.asset.kind === "text"))
    this.commitRecord({
      ...rec,
      pose: nextPose,
      ui: {
        ...rec.ui,
        collapsed: collapsed || undefined,
      },
    })
    this.serverRows?.set(name, row)
    if (this.movesSoon) return
    this.movesSoon = true
    queueMicrotask(() => {
      this.movesSoon = false
      this.sendMoves()
    })
  }

  private coming(edit: string): boolean {
    return this.madeBy(edit).some((id) => {
      const rec = this.getById(id)
      return Boolean(rec && isCreatingUnacked(rec))
    })
  }

  private alive(edit: string): boolean {
    return this.madeBy(edit).some((id) => Boolean(this.getById(id)))
  }

  private madeBy(edit: string): NodeId[] {
    const before = this.history.stepOf({ edit })?.before ?? this.early.get(edit) ?? []
    return before.flatMap((held) => (!held.record && held.node ? [held.node] : []))
  }

  pushesFor(edit: string): Pushes {
    const ids = new Map<NodeId, Card>()
    const placed: Record<string, number> = {}
    const moves: Record<string, Card> = {}
    for (const rec of this.activeRecords()) {
      if (rec.pose.kind !== "moving" || !isPoseQueuedOrInFlight(rec.pose)) continue
      if (!rec.pose.edits.has(edit) || rec.pose.from === undefined || !rec.serverName) continue
      ids.set(rec.id, rec.pose.target)
      moves[rec.serverName] = rec.pose.target
      placed[rec.serverName] = rec.pose.baseCanvasSeq
    }
    return { moves, ids, placed }
  }

  pushesSent(pushes: Pushes, kept: Record<string, Card | null> = {}) {
    const ackAt = performance.now()
    for (const [id, sentTarget] of pushes.ids) {
      const rec = this.getById(id)
      if (!rec || rec.pose.kind !== "moving") continue
      const serverName = rec.serverName ?? rec.localName
      const keptRow = serverName in kept ? kept[serverName] : undefined
      const { pose } = ackMovePose(rec.pose, { sentTarget, sentEdits: rec.pose.edits, ackAt, ackCanvasSeq: this.canvasSeq, keptRow })
      this.commitRecord({ ...rec, pose })
    }
    for (const [served, row] of Object.entries(kept)) {
      const target = this.recordForCanvasRowEvent(served)
      if (target) {
        this.commitRecord({ ...target, pose: { kind: "synced", card: row ?? cardOfPose(target.pose) } })
        if (row) this.applyRows({ [target.localName]: row })
      }
    }
  }

  private pushedFor(edit?: string): boolean {
    if (edit === undefined) return false
    for (const rec of this.activeRecords()) {
      if (rec.pose.kind === "moving" && isPoseQueuedOrInFlight(rec.pose) && rec.pose.edits.has(edit)) return true
    }
    return false
  }

  private unpush(edit: string) {
    for (const rec of this.activeRecords()) {
      if (rec.pose.kind !== "moving" || !isPoseQueuedOrInFlight(rec.pose)) continue
      if (!rec.pose.from || rec.pose.edits.size !== 1 || !rec.pose.edits.has(edit)) continue
      const from = rec.pose.from
      this.commitRecord({ ...rec, pose: { kind: "synced", card: from } })
      this.serverRows?.set(rec.localName, from)
      this.glide(rec.localName, from)
    }
    this.early.delete(edit)
  }

  private sendMoves() {
    if (this.movesOwed) return
    const queued = [...this.activeRecords()].filter((rec) => rec.pose.kind === "moving" && rec.pose.stage === "queued")
    if (!queued.length) return
    this.movesOwed = true
    const ready = (rec: NodeRecord) =>
      !isCreatingUnacked(rec) &&
      // What a box pushed aside as it came goes with it. Moved by its person since, it goes now.
      !(rec.pose.kind === "moving" && rec.pose.from !== undefined && [...rec.pose.edits].some((edit) => this.coming(edit)))
    let sent = new Map<NodeId, { target: Card; edits: ReadonlySet<string> }>()
    this.outbox.add({
      send: (once, action) => {
        sent = new Map()
        const cards: Array<[string, Card, Card | null | undefined, number]> = []
        const allEdits = new Set<string>()
        for (const rec of this.activeRecords()) {
          if (rec.pose.kind !== "moving" || rec.pose.stage !== "queued" || !ready(rec)) continue
          const serverName = rec.serverName
          if (!serverName) continue
          const edits = new Set(rec.pose.edits)
          sent.set(rec.id, { target: rec.pose.target, edits })
          for (const e of edits) if (!this.coming(e)) allEdits.add(e)
          cards.push([serverName, rec.pose.target, rec.pose.from, rec.pose.baseCanvasSeq])
          this.commitRecord({ ...rec, pose: markMoveInFlightPose(rec.pose) })
        }
        const edit = [...allEdits].join(",") || undefined
        const placed = Object.fromEntries(
          cards.flatMap(([name, , from, baseSeq]) => (from === undefined ? [] : [[name, baseSeq]])),
        )
        return cards.length && this.projectId
          ? this.client.moveCards(
              this.projectId,
              Object.fromEntries(cards.map(([name, row]) => [name, row])),
              placed,
              { once, edit, action },
            )
          : Promise.resolve(null)
      },
      done: (answer) => {
        this.movesOwed = false
        if (answer?.seq !== undefined) this.heard(answer.seq)
        const ackAt = performance.now()
        const kept = answer?.kept ?? {}
        for (const [id, { target, edits }] of sent) {
          const rec = this.getById(id)
          if (!rec) continue
          const serverName = rec.serverName ?? rec.localName
          const keptRow = serverName in kept ? kept[serverName] : undefined
          const { pose } = ackMovePose(rec.pose, {
            sentTarget: target,
            sentEdits: edits,
            ackAt,
            ackCanvasSeq: answer?.seq ?? this.canvasSeq,
            keptRow,
          })
          this.commitRecord({ ...rec, pose })
        }
        for (const [served, row] of Object.entries(kept)) {
          const target = this.recordForCanvasRowEvent(served)
          if (target) {
            this.commitRecord({ ...target, pose: { kind: "synced", card: row ?? cardOfPose(target.pose) } })
            if (row) this.applyRows({ [target.localName]: row })
          }
        }
        if ([...this.activeRecords()].some((r) => r.pose.kind === "moving" && r.pose.stage === "queued" && ready(r))) {
          this.sendMoves()
        }
      },
      refused: (error) => {
        this.movesOwed = false
        this.here("Couldn't save that move", error)
        for (const [id, { target }] of sent) {
          const rec = this.getById(id)
          if (!rec) continue
          const fallback = rec.serverCard ?? cardOfPose(rec.pose)
          this.commitRecord({ ...rec, pose: failMovePose(rec.pose, target, fallback) })
        }
        if (this.projectId) {
          void this.client.canvas(this.projectId).then(({ cards, seq }) => this.applyCanvas(cards, 0, seq), () => {})
        }
      },
    })
  }

  // ─── Naming & Renaming ────────────────────────────────────────────────────

  openName(name: string) {
    const rec = this.get(name)
    if (rec) this.patchUiById(rec.id, { draftName: rec.ui.draftName ?? rec.localName })
  }

  draft(name: string, draft: string) {
    this.patchUi(name, { draftName: draft })
  }

  acceptName(name: string, text: string) {
    const rec = this.get(name)
    if (!rec || rec.ui.draftName === undefined) return
    const chosen = asName(text)
    this.patchUiById(rec.id, { draftName: undefined })
    const named = this.naming.get(rec.id)
    if (!named) return this.rename(rec.id, chosen)
    this.naming.delete(rec.id)
    if (chosen) this.callOtherwise(rec.id, freeName(chosen, this.takenBesides(rec.localName)), true)
    named(this.getById(rec.id)?.localName ?? rec.localName)
  }

  /** What a person sends waits for every file, and none of them for a name in a field its person has left: each is called what the field says. */
  private acceptNames() {
    for (const { localName, ui } of [...this.naming.keys()].flatMap((id) => this.getById(id) ?? [])) this.acceptName(localName, ui.draftName ?? localName)
  }

  /** Esc in a name's field: a rename is let go of, and so is a dropped file that had no name yet. */
  cancelName(name: string) {
    const rec = this.get(name)
    if (!rec) return
    if (this.naming.has(rec.id)) this.remove([rec.localName])
    else this.patchUiById(rec.id, { draftName: undefined })
  }

  private rename(id: NodeId, to: string) {
    const rec = this.getById(id)
    if (!rec) return
    const from = rec.localName
    const free = to ? freeName(to, this.takenBesides(from)) : from
    if (free === from) return
    const edit = this.step(`Renamed ${from} to ${free}`, [from])
    this.applyOverlayEvent(id, {
      type: "user_rename",
      fromName: from,
      toName: free,
      currentServerName: rec.serverName,
      baseRev: rec.serverAsset?.etag ?? null,
    })
    // Calcifer changes what it has of the others; it has none that name a box it doesn't have.
    const naming = isCreatingUnacked(rec)
    if (naming) this.callOtherwise(id, free, true)
    else this.renameLocalRecord(id, free, true)

    this.act(id, {
      naming,
      send: (served, write) => this.client.rename(this.projectId!, served, free, write),
      edit,
      done: (_, at) => {
        this.applyOverlayEvent(id, {
          type: "server_ack",
          op: "rename",
          ackSeq: this.since(id, at),
          serverName: free,
        })
        this.caughtUp()
        this.keepWords(id)
        if (!naming) this.owedAs(from, free)
      },
      landed: (error) => (error.status === 404 ? { from, to: free, versions: 0 } : undefined),
      refused: (error, at) => {
        this.history.forget(edit)
        this.here(`Couldn't rename ${from}`, error, from)
        const cur = this.getById(id)
        const revertTo = cur?.serverName ?? from
        const effects = this.applyOverlayEvent(id, {
          type: "server_error",
          op: "rename",
          error,
          revertedToServerName: revertTo,
          fallbackSeq: this.since(id, at),
        })
        const revertEffect = effects.find(
          (eff): eff is Extract<OverlayEffect, { type: "revert_local_name" }> => eff.type === "revert_local_name",
        )
        const after = this.getById(id)
        if (revertEffect && after && after.localName !== revertEffect.toName) this.callOtherwise(id, revertEffect.toName, true)
        if (this.state && this.serverRows && this.viewport) this.reconcile()
      },
    })
  }
}
