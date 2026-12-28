import { isAutoTool } from "./autoRoute"
import { BOX_METADATA_FIELDS } from "./platformFields"
import { madeHere } from "./shown"

/**
 * Box-level metadata fields stored alongside tool inputs on Calcifer's `asset.fields`
 * that belong to the asset as a whole rather than to an individual draft take.
 */
export const BOX_LEVEL_FIELDS: ReadonlySet<string> = new Set(BOX_METADATA_FIELDS)

/** One independent, non-rendering draft take slot in the Focus takes rail (`cl-1406`). */
export interface DraftTake {
  /** Stable unique identifier for this draft take slot. */
  readonly id: string
  /** Sequential 1-based draft number assigned on this node (`Draft 1`, `Draft 2`, ...). */
  readonly number: number
  /** Tool ID active in this draft (e.g. `qwen-image-2/image` or `cozy/auto`), or null. */
  readonly tool: string | null
  /** Deep-cloned snapshot of editable fields (prompt, parameters, models, lora, etc.). */
  readonly fields: Readonly<Record<string, unknown>>
  /** Creation timestamp in epoch milliseconds. Its editor is known by it: the id changes once if it's written on after a cancel. */
  readonly createdAt: number
}

/** Per-node collection of open draft takes and active selection. */
export interface NodeDraftState {
  /** Open draft takes ordered newest-first (index 0 = most recently created). */
  readonly drafts: readonly DraftTake[]
  /** Next monotonic sequential draft number to allocate on this node. */
  readonly nextNumber: number
  /** Currently selected draft take ID, or null when no draft is active. */
  readonly activeDraftId: string | null
}

export const EMPTY_NODE_DRAFTS: NodeDraftState = {
  drafts: [],
  nextNumber: 1,
  activeDraftId: null,
}

export interface DraftSeed {
  readonly tool: string | null
  readonly fields: Readonly<Record<string, unknown>>
}

const STORAGE_PREFIX = "cozy:draft-takes:v1:"

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

export function cloneDraftValue<T>(value: T): T {
  if (value === null || value === undefined || typeof value !== "object") return value
  if (typeof structuredClone === "function") {
    try {
      return structuredClone(value)
    } catch {
      // Fall through to JSON clone if a non-cloneable value is present.
    }
  }
  try {
    return JSON.parse(JSON.stringify(value)) as T
  } catch {
    return value
  }
}

export function deepEqualDraftValue(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true
  if (typeof a !== typeof b || a === null || b === null || typeof a !== "object") return false
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false
    for (let i = 0; i < a.length; i++) {
      if (!deepEqualDraftValue(a[i], b[i])) return false
    }
    return true
  }
  const objA = a as Record<string, unknown>
  const objB = b as Record<string, unknown>
  const keysA = Object.keys(objA).filter((k) => objA[k] !== undefined)
  const keysB = Object.keys(objB).filter((k) => objB[k] !== undefined)
  if (keysA.length !== keysB.length) return false
  for (const key of keysA) {
    if (!Object.prototype.hasOwnProperty.call(objB, key)) return false
    if (!deepEqualDraftValue(objA[key], objB[key])) return false
  }
  return true
}

/** Captures a clean, deep-cloned snapshot of per-draft editable fields (excluding box-level metadata and null/undefined). */
export function snapshotDraftFields(
  raw: Readonly<Record<string, unknown>> | null | undefined,
): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  if (!raw || !isPlainObject(raw)) return out
  for (const [key, value] of Object.entries(raw)) {
    if (BOX_LEVEL_FIELDS.has(key)) continue
    if (value === undefined || value === null) continue
    out[key] = cloneDraftValue(value)
  }
  return out
}

/**
 * Computes the minimal field patch needed to transform `currentValues` into `targetFields`,
 * leaving box-level metadata (`BOX_LEVEL_FIELDS`) untouched and setting removed keys to `null`.
 */
export function buildDraftFieldPatch(
  currentValues: Readonly<Record<string, unknown>> | null | undefined,
  targetFields: Readonly<Record<string, unknown>>,
): Record<string, unknown> {
  const cur = currentValues && isPlainObject(currentValues) ? currentValues : {}
  const target = snapshotDraftFields(targetFields)
  const patch: Record<string, unknown> = {}

  for (const [key, value] of Object.entries(target)) {
    if (!deepEqualDraftValue(cur[key], value)) {
      patch[key] = cloneDraftValue(value)
    }
  }
  for (const [key, value] of Object.entries(cur)) {
    if (BOX_LEVEL_FIELDS.has(key)) continue
    if (value === undefined || value === null) continue
    if (!(key in target)) {
      patch[key] = null
    }
  }
  return patch
}

export function saysSame(draft: DraftSeed, seed: DraftSeed): boolean {
  return draft.tool === seed.tool && deepEqualDraftValue(draft.fields, snapshotDraftFields(seed.fields))
}

/** As `saysSame`, whatever Calcifer rewrote the prompt to: it writes that into the box while a take is on its way. */
export function asksSame(draft: DraftSeed, seed: DraftSeed): boolean {
  const asked = ({ tool, fields }: DraftSeed): DraftSeed => ({ tool, fields: { ...fields, enhanced: undefined } })
  return saysSame(asked(draft), asked(seed))
}

export function newDraftId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `draft-${crypto.randomUUID()}`
  }
  return `draft-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`
}

/** Ensures a node has an active draft slot; creates the next unified `vN` draft from `seed` if none exist yet. */
export function ensureActiveDraft(
  state: NodeDraftState,
  seed: DraftSeed,
  createId: () => string = newDraftId,
  now: number = Date.now(),
  minNumber = 0,
): { state: NodeDraftState; draft: DraftTake; created: boolean } {
  if (state.activeDraftId) {
    const active = state.drafts.find((draft) => draft.id === state.activeDraftId)
    if (active) return { state, draft: active, created: false }
  }
  // None of them is what the box says now, unless its words are the same: making another active would lose that one's.
  const same = state.drafts.find((draft) => saysSame(draft, seed)) ?? state.drafts.find((draft) => asksSame(draft, seed))
  if (same) return { state: { ...state, activeDraftId: same.id }, draft: same, created: false }
  const created = createDraftTake(state, seed, createId, now, minNumber)
  return { ...created, created: true }
}

/**
 * Prepends a new independent draft take slot inheriting `source`, assigned the next draft
 * number (`max(1, maxExistingDraft + 1, minNumber + 1)`) without ratcheting past discarded
 * drafts, and selects it as active.
 */
export function createDraftTake(
  state: NodeDraftState,
  source: DraftSeed,
  createId: () => string = newDraftId,
  now: number = Date.now(),
  minNumber = 0,
): { state: NodeDraftState; draft: DraftTake } {
  const maxExisting = state.drafts.reduce((max, draft) => Math.max(max, draft.number), 0)
  const floor = Number.isFinite(minNumber) && minNumber > 0 ? Math.floor(minNumber) : 0
  const number = Math.max(1, maxExisting + 1, floor + 1)
  const createdAt = Number.isFinite(now) ? Math.trunc(now) : 0
  const draft: DraftTake = {
    id: createId(),
    number,
    tool: source.tool ?? null,
    fields: snapshotDraftFields(source.fields),
    createdAt,
  }
  return {
    draft,
    state: {
      drafts: [draft, ...state.drafts],
      nextNumber: number + 1,
      activeDraftId: draft.id,
    },
  }
}

/** Updates a draft take's snapshotted tool and fields; returns the same reference if unchanged. */
export function updateDraftTake(
  state: NodeDraftState,
  draftId: string,
  snapshot: DraftSeed,
): NodeDraftState {
  const index = state.drafts.findIndex((draft) => draft.id === draftId)
  if (index < 0) return state
  const existing = state.drafts[index]
  const nextTool = snapshot.tool ?? null
  const nextFields = snapshotDraftFields(snapshot.fields)
  if (existing.tool === nextTool && deepEqualDraftValue(existing.fields, nextFields)) {
    return state
  }
  const updated: DraftTake = {
    ...existing,
    tool: nextTool,
    fields: nextFields,
  }
  const drafts = state.drafts.slice()
  drafts[index] = updated
  return { ...state, drafts }
}

/**
 * The active draft says what the box does (`live`), whoever wrote that. If those are another one's words, and not what the active one
 * was `kept` as, the box went back to that other one (an Undo of the switch): then it's the active one, and this one keeps its own.
 */
export function followBox(state: NodeDraftState, live: DraftSeed, kept?: DraftSeed): NodeDraftState {
  const active = state.drafts.find((draft) => draft.id === state.activeDraftId)
  if (!active || saysSame(active, live)) return state
  const back = kept && saysSame(kept, live) ? undefined : state.drafts.find((draft) => saysSame(draft, live))
  return back ? { ...state, activeDraftId: back.id } : updateDraftTake(state, active.id, live)
}

/** Selects `draftId` as active if it exists in `state.drafts`. */
export function selectDraftTake(state: NodeDraftState, draftId: string): NodeDraftState {
  if (state.activeDraftId === draftId) return state
  if (!state.drafts.some((draft) => draft.id === draftId)) return state
  return { ...state, activeDraftId: draftId }
}

/**
 * Removes `draftId` from `state.drafts`.
 * If the removed draft was active and other drafts remain, selects the adjacent remaining draft
 * (unless `clearActiveOnRemove` is true, e.g., when promoting a draft to a live render).
 */
export function removeDraftTake(
  state: NodeDraftState,
  draftId: string,
  options: { clearActiveOnRemove?: boolean } = {},
): { state: NodeDraftState; removed: DraftTake | null; wasActive: boolean; nextDraft: DraftTake | null } {
  const index = state.drafts.findIndex((draft) => draft.id === draftId)
  if (index < 0) {
    return { state, removed: null, wasActive: false, nextDraft: null }
  }
  const removed = state.drafts[index]
  const remaining = state.drafts.filter((draft) => draft.id !== draftId)
  const wasActive = state.activeDraftId === draftId

  if (remaining.length === 0) {
    return {
      state: EMPTY_NODE_DRAFTS,
      removed,
      wasActive,
      nextDraft: null,
    }
  }

  // Recompute `nextNumber` from remaining drafts so discarding a draft never inflates later drafts (`cl-1854`).
  const nextNumber = remaining.reduce((max, draft) => Math.max(max, draft.number), 0) + 1

  if (!wasActive) {
    return {
      state: { ...state, drafts: remaining, nextNumber },
      removed,
      wasActive: false,
      nextDraft: null,
    }
  }

  if (options.clearActiveOnRemove) {
    return {
      state: { ...state, drafts: remaining, nextNumber, activeDraftId: null },
      removed,
      wasActive: true,
      nextDraft: null,
    }
  }

  const nextDraft = remaining[Math.min(index, remaining.length - 1)]
  return {
    state: { ...state, drafts: remaining, nextNumber, activeDraftId: nextDraft.id },
    removed,
    wasActive: true,
    nextDraft,
  }
}

/**
 * A draft sent to render is kept under its take's id, among `sent`: while that take is on its way (`going`) it's no draft, and once it's there
 * (`landed`, a failed one too) it's gone. Whose take is neither was canceled or never came, and is a draft again: `back`.
 */
export function settleSent(state: NodeDraftState, sent: readonly DraftTake[], going: ReadonlySet<string>, landed: ReadonlySet<string>): { state: NodeDraftState; sent: DraftTake[]; back: DraftTake[] } {
  const isOne = (draft: DraftTake) => !going.has(draft.id) && !landed.has(draft.id)
  const stay = state.drafts.filter(isOne)
  const back = sent.filter((draft) => isOne(draft) && !stay.some((one) => one.id === draft.id))
  if (!back.length && stay.length === state.drafts.length && !sent.some((draft) => !going.has(draft.id))) return { state, sent: [...sent], back }
  const drafts = [...stay, ...back].sort((a, b) => (b.createdAt - a.createdAt) || (b.number - a.number))
  return {
    state: {
      drafts,
      nextNumber: drafts.reduce((max, draft) => Math.max(max, draft.number), 0) + 1,
      activeDraftId: stay.some((draft) => draft.id === state.activeDraftId) ? state.activeDraftId : null,
    },
    sent: [...sent, ...state.drafts].filter((draft, at, all) => going.has(draft.id) && all.findIndex((one) => one.id === draft.id) === at),
    back,
  }
}

/**
 * Normalizes a Calcifer `Version.made_by` string (which may include a release suffix like
 * `org/package/function@1.2.0`) back to a known tool ID.
 */
export function normalizeVersionTool(
  madeBy: string | null | undefined,
  knownTools?: ReadonlyMap<string, unknown>,
): string | null {
  const raw = typeof madeBy === "string" ? madeBy.trim() : ""
  if (!raw || madeHere(raw)) return null
  if (isAutoTool(raw)) return raw
  if (knownTools?.has(raw)) return raw
  const unversioned = raw.replace(/@[^/]*$/, "")
  if (!unversioned || madeHere(unversioned)) return null
  if (isAutoTool(unversioned)) return unversioned
  if (knownTools?.has(unversioned)) return unversioned
  if (knownTools) {
    for (const id of knownTools.keys()) {
      if (id === unversioned || unversioned.endsWith(`/${id}`) || id.endsWith(`/${unversioned}`)) {
        return id
      }
    }
  }
  return unversioned
}

/**
 * Resolves the state inherited by `+ New Take` when viewing a rendered or failed take:
 * uses that take's recorded `fields` and `made_by` tool when available, falling back
 * gracefully to `fallback` (the box's current live state) for uploaded/imported versions
 * or takes without saved input snapshots.
 */
export function resolveInheritedVersionState(
  version: { made_by?: string | null; fields?: Record<string, unknown> | null } | null | undefined,
  fallback: DraftSeed,
  knownTools?: ReadonlyMap<string, unknown>,
): DraftSeed {
  const fallbackFields = snapshotDraftFields(fallback.fields)
  const fallbackTool = fallback.tool ?? null
  if (!version) {
    return { tool: fallbackTool, fields: fallbackFields }
  }
  const versionFields = isPlainObject(version.fields) ? snapshotDraftFields(version.fields) : null
  const hasVersionFields = Boolean(versionFields && Object.keys(versionFields).length > 0)
  if (!hasVersionFields) {
    return { tool: fallbackTool, fields: fallbackFields }
  }
  const versionTool = normalizeVersionTool(version.made_by, knownTools) ?? fallbackTool
  return {
    tool: versionTool,
    fields: versionFields!,
  }
}

function sanitizeNodeDraftState(raw: unknown): NodeDraftState | null {
  if (!isPlainObject(raw) || !Array.isArray(raw.drafts)) return null
  const drafts: DraftTake[] = []
  const seenIds = new Set<string>()
  for (const item of raw.drafts) {
    if (!isPlainObject(item)) continue
    const id = typeof item.id === "string" && item.id.trim() ? item.id : null
    const number = typeof item.number === "number" && Number.isInteger(item.number) && item.number >= 1 ? item.number : null
    if (!id || !number || seenIds.has(id)) continue
    seenIds.add(id)
    const tool = typeof item.tool === "string" && item.tool.trim() ? item.tool : null
    const fields = snapshotDraftFields(isPlainObject(item.fields) ? item.fields : {})
    const createdAt = typeof item.createdAt === "number" && Number.isFinite(item.createdAt) ? Math.trunc(item.createdAt) : 0
    drafts.push({ id, number, tool, fields, createdAt })
  }
  if (!drafts.length) return null
  drafts.sort((a, b) => (b.createdAt - a.createdAt) || (b.number - a.number))
  const maxNumber = drafts.reduce((max, draft) => Math.max(max, draft.number), 0)
  const nextNumber = maxNumber + 1
  const activeDraftId =
    typeof raw.activeDraftId === "string" && seenIds.has(raw.activeDraftId) ? raw.activeDraftId : null
  return { drafts, nextNumber, activeDraftId }
}

/** The drafts of `projectId` that an earlier build kept in the browser, by box name. */
export function loadProjectDraftTakes(
  projectId: string | null | undefined,
  storage?: Pick<Storage, "getItem"> | null,
): Record<string, NodeDraftState> {
  if (!projectId) return {}
  const store = storage ?? (typeof localStorage !== "undefined" ? localStorage : null)
  if (!store) return {}
  try {
    const raw = store.getItem(`${STORAGE_PREFIX}${projectId}`)
    if (!raw) return {}
    const parsed: unknown = JSON.parse(raw)
    if (!isPlainObject(parsed)) return {}
    const out: Record<string, NodeDraftState> = {}
    for (const [name, value] of Object.entries(parsed)) {
      if (!name) continue
      const sanitized = sanitizeNodeDraftState(value)
      if (sanitized) out[name] = sanitized
    }
    return out
  } catch {
    return {}
  }
}

/** What it loads is in the project now. */
export function forgetProjectDraftTakes(projectId: string | null | undefined) {
  try {
    if (projectId) localStorage.removeItem(`${STORAGE_PREFIX}${projectId}`)
  } catch {
    // No storage, so nothing in it.
  }
}
