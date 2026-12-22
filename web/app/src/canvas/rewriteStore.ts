import type { Client } from "../api/client"
import { ApiError } from "../api/client"
import { say } from "../ui/notes"
import { type EnhancedMap, getEnhancedEntry, withFinalEnhancedEntry } from "./enhancedPrompts"
import {
  formatVlmError,
  isEnhancerUnavailableError,
  isRewriterOff,
  isSpeculativeDeferredError,
  type RewriteDoneEvent,
  type RewritePromptRequest,
} from "./rewrite"

export const SPECULATIVE_DEBOUNCE_MS = 900

export type RewriteStatus = "idle" | "rewriting"

export type RewritePrepStatus =
  | "idle"
  | "preparing"
  | "ready"
  | "stale"
  | "failed"
  | "canceled"
  | "deferred"
  | "unavailable"

export type RewriteSettledOutcome = "completed" | "failed" | "canceled" | "deferred" | "unavailable"

export interface RewriteSettledEvent {
  readonly projectId: string
  readonly nodeId: string
  readonly draftId: string
  readonly place: string
  readonly outcome: RewriteSettledOutcome
}

export interface RewriteFieldState {
  projectId: string
  nodeId: string
  /** Optional draft take ID this rewrite targets (`cl-1406`); empty string for legacy/non-draft rewrites. */
  draftId: string
  place: string
  mode: "accordion" | "inline"
  status: RewriteStatus
  /** Richer preparation status for automatic / speculative enhancement (`cl-1426`). */
  prepStatus: RewritePrepStatus
  /** Whether the currently active request is a quiet background speculative draft prep. */
  speculative: boolean
  /** Last user-facing failure from an enhancement attempt (cleared on retry, edit, or opt-out). */
  lastError: { code: string; message: string } | null
  /** The box's `basis` captured when this enhancement snapshot was scheduled/started. */
  snapshotBasis: string | null
  /** The Original prompt text captured when this enhancement snapshot was scheduled/started. */
  snapshotText: string | null
  /** Target enhanced modelKey when `mode === "accordion"`, else `""`. */
  modelKey: string
  streamPrompt: string
  streamNegative: string
  receivedDelta: boolean
  receivedNegativeDelta: boolean
  preRewrite: string | null
  done: RewriteDoneEvent | null
}

export interface RewriteTargetAdapter {
  readValue: (field: string) => unknown
  /** The box's `basis` now: what a draft stopped part-way was written from. */
  readBasis: () => string | null | undefined
  /** Optional reader for the box's current Original prompt text (for speculative staleness checks). */
  readPrompt?: () => string | undefined
  /** Optional reader for the box's current `rewriter` field (for immediate opt-out checks). */
  readRewriter?: () => unknown
  commitEnhanced: (nextMap: EnhancedMap, suggestedAspectRatio?: string | null) => void
  commitInlineDraft: (text: string, flush: boolean) => void
}

export type RewriteStartOptions =
  | {
      mode: "accordion"
      projectId: string
      nodeId: string
      draftId?: string | null
      place: string
      modelKey: string
      client: Pick<Client, "rewritePromptStream">
      request: RewritePromptRequest
      target: RewriteTargetAdapter
      speculative?: boolean
      snapshotBasis?: string | null
      snapshotText?: string | null
      rewriterKey?: string | null
    }
  | {
      mode: "inline"
      projectId: string
      nodeId: string
      draftId?: string | null
      place: string
      original: string
      client: Pick<Client, "rewritePromptStream">
      request: RewritePromptRequest
      target: RewriteTargetAdapter
    }

export interface SpeculativeScheduleOptions {
  projectId: string
  nodeId: string
  draftId?: string | null
  place: string
  modelKey: string
  rewriterKey?: string
  snapshotText: string
  snapshotBasis: string | null
  debounceMs?: number
  client: Pick<Client, "rewritePromptStream">
  buildRequest: () => RewritePromptRequest
  beforeSend?: () => Promise<void>
  target: RewriteTargetAdapter
}

interface InternalEntry {
  state: RewriteFieldState
  requestId: number
  controller: AbortController | null
  target: RewriteTargetAdapter | null
  timer: ReturnType<typeof setTimeout> | null
  rewriterKey: string | null
}

const normDraftId = (draftId?: string | null) => draftId ?? ""

const fieldKey = (projectId: string, nodeId: string, place: string, draftId?: string | null) =>
  `${projectId}\0${nodeId}\0${normDraftId(draftId)}\0${place}`

const draftPrefix = (projectId: string, nodeId: string, draftId?: string | null) =>
  `${projectId}\0${nodeId}\0${normDraftId(draftId)}\0`

const nodePrefix = (projectId: string, nodeId: string) => `${projectId}\0${nodeId}\0`

const projectPrefix = (projectId: string) => `${projectId}\0`

function readTargetPrompt(target: RewriteTargetAdapter | null, place: string): string | undefined {
  if (!target) return undefined
  if (target.readPrompt) return target.readPrompt()
  const raw = target.readValue(place)
  return typeof raw === "string" ? raw : undefined
}

function readTargetRewriter(target: RewriteTargetAdapter | null): unknown {
  if (!target) return undefined
  return target.readRewriter ? target.readRewriter() : target.readValue("rewriter")
}

/**
 * Persistent controller store for in-flight, speculative, and completed prompt rewrites keyed by
 * `(projectId, nodeId, draftId, place)`.
 *
 * Streams and debounce timers live outside React component lifecycles so switching takes, tabs, or
 * leaving Focus mode never aborts an active or background draft preparation; explicit Cancel/Stop,
 * opting out to `Off (Raw)`, starting a new rewrite on the same draft, manual edits to the rewriting
 * text, node removal, or switching projects clean up cleanly.
 */
export class RewriteStore {
  private entries = new Map<string, InternalEntry>()
  private listeners = new Set<() => void>()
  private settledListeners = new Set<(event: RewriteSettledEvent) => void>()
  private revision = 0

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  /** Subscribes to terminal rewrite outcomes (`completed`, `failed`, `canceled`, `deferred`, `unavailable`) for render-after-enhance orchestration (`cl-1407`). */
  onSettled = (listener: (event: RewriteSettledEvent) => void): (() => void) => {
    this.settledListeners.add(listener)
    return () => {
      this.settledListeners.delete(listener)
    }
  }

  private emitSettled(
    state: Pick<RewriteFieldState, "projectId" | "nodeId" | "draftId" | "place">,
    outcome: RewriteSettledOutcome,
  ) {
    const event: RewriteSettledEvent = {
      projectId: state.projectId,
      nodeId: state.nodeId,
      draftId: state.draftId,
      place: state.place,
      outcome,
    }
    for (const listener of [...this.settledListeners]) listener(event)
  }

  getRevision = (): number => this.revision

  private emit() {
    this.revision += 1
    for (const listener of [...this.listeners]) listener()
  }

  private getEntry(
    projectId: string | null | undefined,
    nodeId: string | null | undefined,
    place: string,
    draftId?: string | null,
  ): InternalEntry | undefined {
    if (!projectId || !nodeId) return undefined
    return this.entries.get(fieldKey(projectId, nodeId, place, draftId))
  }

  private entriesForNode(projectId: string, nodeId: string): Array<[string, InternalEntry]> {
    const prefix = nodePrefix(projectId, nodeId)
    const out: Array<[string, InternalEntry]> = []
    for (const [key, entry] of this.entries) {
      if (key.startsWith(prefix)) out.push([key, entry])
    }
    return out
  }

  private entriesForDraft(projectId: string, nodeId: string, draftId?: string | null): Array<[string, InternalEntry]> {
    const prefix = draftPrefix(projectId, nodeId, draftId)
    const out: Array<[string, InternalEntry]> = []
    for (const [key, entry] of this.entries) {
      if (key.startsWith(prefix)) out.push([key, entry])
    }
    return out
  }

  getField(
    projectId: string | null | undefined,
    nodeId: string | null | undefined,
    place: string,
    draftId?: string | null,
  ): RewriteFieldState | undefined {
    return this.getEntry(projectId, nodeId, place, draftId)?.state
  }

  private matchesModel(state: RewriteFieldState, activeModelKey?: string): boolean {
    if (state.mode === "inline") return true
    if (activeModelKey === undefined) return true
    return state.modelKey === activeModelKey
  }

  isNodeRewriting(
    projectId: string | null | undefined,
    nodeId: string | null | undefined,
    activeModelKey?: string,
  ): boolean {
    if (!projectId || !nodeId) return false
    const prefix = nodePrefix(projectId, nodeId)
    for (const [key, entry] of this.entries) {
      if (key.startsWith(prefix) && entry.state.status === "rewriting" && this.matchesModel(entry.state, activeModelKey)) {
        return true
      }
    }
    return false
  }

  isDraftRewriting(
    projectId: string | null | undefined,
    nodeId: string | null | undefined,
    draftId: string | null | undefined,
    activeModelKey?: string,
    options?: { includeSpeculative?: boolean },
  ): boolean {
    if (!projectId || !nodeId) return false
    const includeSpeculative = options?.includeSpeculative ?? true
    const prefix = draftPrefix(projectId, nodeId, draftId)
    for (const [key, entry] of this.entries) {
      if (
        key.startsWith(prefix) &&
        entry.state.status === "rewriting" &&
        (includeSpeculative || !entry.state.speculative) &&
        this.matchesModel(entry.state, activeModelKey)
      ) {
        return true
      }
    }
    return false
  }

  private clearTimer(entry: InternalEntry): boolean {
    if (entry.timer === null) return false
    clearTimeout(entry.timer)
    entry.timer = null
    return true
  }

  private updateState(entry: InternalEntry, patch: Partial<RewriteFieldState>) {
    entry.state = { ...entry.state, ...patch }
    this.emit()
  }

  private abortEntry(entry: InternalEntry, patch: Partial<RewriteFieldState>): boolean {
    const hadTimer = this.clearTimer(entry)
    const hadController = entry.controller !== null
    entry.requestId += 1
    const controller = entry.controller
    entry.controller = null
    entry.target = null
    if (controller) controller.abort()
    const changed =
      hadTimer ||
      hadController ||
      Object.entries(patch).some(([k, v]) => entry.state[k as keyof RewriteFieldState] !== v)
    if (changed) {
      entry.state = { ...entry.state, ...patch }
    }
    return changed
  }

  /** Aborts any active rewrites on `(nodeId, draftId)` (except optionally `keepPlace`) before starting another on the same draft. */
  private abortOtherActiveOnDraft(
    projectId: string,
    nodeId: string,
    draftId?: string | null,
    exceptPlace?: string,
    onlySpeculative = false,
  ) {
    let changed = false
    for (const [, entry] of this.entriesForDraft(projectId, nodeId, draftId)) {
      if (exceptPlace !== undefined && entry.state.place === exceptPlace) continue
      if (onlySpeculative && !entry.state.speculative && entry.timer === null) continue
      if (entry.state.status === "rewriting" || entry.controller || entry.timer !== null) {
        if (
          this.abortEntry(entry, {
            status: "idle",
            prepStatus: "canceled",
            speculative: false,
            streamPrompt: "",
            streamNegative: "",
            receivedDelta: false,
            receivedNegativeDelta: false,
          })
        ) {
          changed = true
        }
      }
    }
    if (changed) this.emit()
  }

  /**
   * Schedules a debounced background speculative draft preparation (`cl-1426`).
   * Coalesces rapid typing, aborts obsolete speculative requests when text/basis/model/rewriter changes,
   * never interrupts a foreground rewrite, and never overwrites a `manual: true` edit.
   */
  scheduleSpeculativeRewrite(options: SpeculativeScheduleOptions): void {
    const {
      projectId,
      nodeId,
      place,
      modelKey,
      snapshotText,
      snapshotBasis,
      client,
      buildRequest,
      beforeSend,
      target,
    } = options
    const draftId = normDraftId(options.draftId)
    const rewriterKey = options.rewriterKey ?? ""
    const debounceMs = options.debounceMs ?? SPECULATIVE_DEBOUNCE_MS
    if (!projectId || !nodeId || !modelKey) return

    const key = fieldKey(projectId, nodeId, place, draftId)
    const prev = this.entries.get(key)

    // Never disturb an active foreground rewrite.
    if (prev && prev.state.status === "rewriting" && !prev.state.speculative) {
      return
    }

    const sameSnapshot =
      prev !== undefined &&
      prev.state.mode === "accordion" &&
      prev.state.modelKey === modelKey &&
      prev.state.snapshotText === snapshotText &&
      prev.state.snapshotBasis === snapshotBasis &&
      prev.rewriterKey === rewriterKey

    if (
      sameSnapshot &&
      (prev.timer !== null ||
        prev.state.status === "rewriting" ||
        prev.state.prepStatus === "ready" ||
        prev.state.prepStatus === "deferred" ||
        prev.state.prepStatus === "unavailable" ||
        prev.state.prepStatus === "failed")
    ) {
      return
    }

    // Cancel any obsolete timer or in-flight speculative request for this field.
    let nextReqId = 1
    if (prev) {
      this.clearTimer(prev)
      prev.requestId += 1
      nextReqId = prev.requestId
      if (prev.controller) {
        prev.controller.abort()
        prev.controller = null
      }
      prev.target = null
    }

    const entry: InternalEntry = prev ?? {
      state: {
        projectId,
        nodeId,
        draftId,
        place,
        mode: "accordion",
        status: "idle",
        prepStatus: "idle",
        speculative: false,
        lastError: null,
        snapshotBasis,
        snapshotText,
        modelKey,
        streamPrompt: "",
        streamNegative: "",
        receivedDelta: false,
        receivedNegativeDelta: false,
        preRewrite: null,
        done: null,
      },
      requestId: nextReqId,
      controller: null,
      target: null,
      timer: null,
      rewriterKey,
    }

    entry.requestId = nextReqId
    entry.rewriterKey = rewriterKey
    entry.state = {
      ...entry.state,
      mode: "accordion",
      status: "idle",
      prepStatus: "idle",
      speculative: false,
      lastError: null,
      modelKey,
      snapshotBasis,
      snapshotText,
      streamPrompt: "",
      streamNegative: "",
      receivedDelta: false,
      receivedNegativeDelta: false,
    }
    this.entries.set(key, entry)

    const scheduledReqId = nextReqId
    entry.timer = setTimeout(() => {
      void this.fireSpeculativeTimer(
        key,
        entry,
        scheduledReqId,
        rewriterKey,
        modelKey,
        snapshotText,
        snapshotBasis,
        client,
        buildRequest,
        beforeSend,
        target,
      )
    }, Math.max(0, debounceMs))
  }

  private async fireSpeculativeTimer(
    key: string,
    entry: InternalEntry,
    scheduledReqId: number,
    rewriterKey: string,
    modelKey: string,
    snapshotText: string,
    snapshotBasis: string | null,
    client: Pick<Client, "rewritePromptStream">,
    buildRequest: () => RewritePromptRequest,
    beforeSend: (() => Promise<void>) | undefined,
    target: RewriteTargetAdapter,
  ): Promise<void> {
    entry.timer = null
    if (this.entries.get(key) !== entry || entry.requestId !== scheduledReqId) return

    const canProceed = (): boolean => {
      if (this.entries.get(key) !== entry || entry.requestId !== scheduledReqId) return false
      if (isRewriterOff(readTargetRewriter(target))) return false
      const currentEnhanced = getEnhancedEntry(target.readValue("enhanced"), modelKey)
      if (currentEnhanced?.manual === true) return false
      const currentText = readTargetPrompt(target, entry.state.place)
      if (currentText !== undefined && currentText !== snapshotText) return false
      return true
    }

    if (!canProceed()) return

    if (beforeSend) {
      try {
        await beforeSend()
      } catch {
        return
      }
      if (!canProceed()) return
    }

    const latestBasis = target.readBasis() ?? snapshotBasis
    const request: RewritePromptRequest = {
      ...buildRequest(),
      speculative: true,
    }
    await this.startRewrite({
      mode: "accordion",
      projectId: entry.state.projectId,
      nodeId: entry.state.nodeId,
      draftId: entry.state.draftId,
      place: entry.state.place,
      modelKey,
      client,
      request,
      target,
      speculative: true,
      snapshotBasis: latestBasis,
      snapshotText,
      rewriterKey,
    })
  }

  /** Cancels any pending speculative debounce timer for a field without disturbing a foreground rewrite. */
  cancelSpeculativeTimer(
    projectId: string | null | undefined,
    nodeId: string | null | undefined,
    place: string,
    draftId?: string | null,
  ): void {
    const entry = this.getEntry(projectId, nodeId, place, draftId)
    if (!entry) return
    if (this.clearTimer(entry)) {
      entry.requestId += 1
    }
  }

  /** Cancels any pending speculative timer AND aborts any in-flight speculative request for a field. */
  cancelSpeculativeField(
    projectId: string | null | undefined,
    nodeId: string | null | undefined,
    place: string,
    draftId?: string | null,
  ): void {
    const entry = this.getEntry(projectId, nodeId, place, draftId)
    if (!entry) return
    const hadTimer = this.clearTimer(entry)
    if (entry.state.speculative && (entry.state.status === "rewriting" || entry.controller)) {
      this.abortEntry(entry, {
        status: "idle",
        prepStatus: "canceled",
        speculative: false,
        streamPrompt: "",
        streamNegative: "",
        receivedDelta: false,
        receivedNegativeDelta: false,
      })
      this.emit()
      return
    }
    if (hadTimer) {
      entry.requestId += 1
    }
  }

  /**
   * Immediately opts a draft out of enhancement (e.g. clicking `Off (Raw)`):
   * cancels pending debounce timers, aborts any in-flight rewrite (speculative or foreground),
   * detaches late responses, and notifies settled listeners if a rewrite was active.
   */
  optOutDraft(
    projectId: string | null | undefined,
    nodeId: string | null | undefined,
    draftId?: string | null,
  ): void {
    this.cancelDraft(projectId, nodeId, draftId)
  }

  /**
   * Promotes an active in-flight speculative rewrite on `(projectId, nodeId, draftId)` to foreground
   * when the user clicks Render. Cancels any un-fired debounce timer so Render is never delayed waiting
   * on a debounce pause. Returns `true` if an in-flight rewrite is active to join; `false` if Render
   * should submit directly to Calcifer.
   */
  promoteSpeculativeToForeground(
    projectId: string | null | undefined,
    nodeId: string | null | undefined,
    draftId: string | null | undefined,
    activeModelKey?: string,
  ): boolean {
    if (!projectId || !nodeId) return false
    let promoted = false
    let hasActiveRewrite = false
    for (const [, entry] of this.entriesForDraft(projectId, nodeId, draftId)) {
      if (this.clearTimer(entry)) {
        entry.requestId += 1
      }
      if (entry.state.status === "rewriting" && this.matchesModel(entry.state, activeModelKey)) {
        hasActiveRewrite = true
        if (entry.state.speculative) {
          entry.state = { ...entry.state, speculative: false }
          promoted = true
        }
      }
    }
    if (promoted) this.emit()
    return hasActiveRewrite
  }

  /** Cancels all pending timers and in-flight rewrites on a draft (and notifies listeners to cancel any queued render). */
  cancelDraft(
    projectId: string | null | undefined,
    nodeId: string | null | undefined,
    draftId?: string | null,
  ): void {
    if (!projectId || !nodeId) return
    let changed = false
    const canceled: Array<Pick<RewriteFieldState, "projectId" | "nodeId" | "draftId" | "place">> = []
    for (const [, entry] of this.entriesForDraft(projectId, nodeId, draftId)) {
      if (entry.state.status === "rewriting" || entry.controller) canceled.push(entry.state)
      if (
        this.abortEntry(entry, {
          status: "idle",
          prepStatus: "canceled",
          speculative: false,
          lastError: null,
          streamPrompt: "",
          streamNegative: "",
          receivedDelta: false,
          receivedNegativeDelta: false,
        })
      ) {
        changed = true
      }
    }
    if (changed) this.emit()
    for (const state of canceled) this.emitSettled(state, "canceled")
  }

  /** Cancels all pending timers and in-flight rewrites on a node (and notifies listeners to cancel any queued renders). */
  cancelNode(projectId: string | null | undefined, nodeId: string | null | undefined): void {
    if (!projectId || !nodeId) return
    let changed = false
    const canceled: Array<Pick<RewriteFieldState, "projectId" | "nodeId" | "draftId" | "place">> = []
    for (const [, entry] of this.entriesForNode(projectId, nodeId)) {
      if (entry.state.status === "rewriting" || entry.controller) canceled.push(entry.state)
      if (
        this.abortEntry(entry, {
          status: "idle",
          prepStatus: "canceled",
          speculative: false,
          lastError: null,
          streamPrompt: "",
          streamNegative: "",
          receivedDelta: false,
          receivedNegativeDelta: false,
        })
      ) {
        changed = true
      }
    }
    if (changed) this.emit()
    for (const state of canceled) this.emitSettled(state, "canceled")
  }

  async startAccordionRewrite(
    params: Omit<Extract<RewriteStartOptions, { mode: "accordion" }>, "mode">,
  ): Promise<void> {
    return this.startRewrite({ ...params, mode: "accordion" })
  }

  async startInlineRewrite(
    params: Omit<Extract<RewriteStartOptions, { mode: "inline" }>, "mode">,
  ): Promise<void> {
    return this.startRewrite({ ...params, mode: "inline" })
  }

  async startRewrite(options: RewriteStartOptions): Promise<void> {
    const { mode, projectId, nodeId, place, client, request, target } = options
    const draftId = normDraftId(options.draftId)
    const isAccordion = mode === "accordion"
    const modelKey = isAccordion ? options.modelKey : ""
    const isSpeculative = isAccordion && Boolean(options.speculative || request.speculative)
    const snapshotBasis = isAccordion
      ? (options.snapshotBasis !== undefined ? options.snapshotBasis : (target.readBasis() ?? null))
      : null
    const snapshotText = isAccordion
      ? (options.snapshotText !== undefined ? options.snapshotText : request.prompt)
      : options.original
    const rewriterKey = isAccordion ? (options.rewriterKey ?? null) : null

    if (!projectId || !nodeId || (isAccordion ? !modelKey : !options.original.trim())) return
    this.abortOtherActiveOnDraft(projectId, nodeId, draftId, place, isSpeculative)

    const key = fieldKey(projectId, nodeId, place, draftId)
    const prev = this.entries.get(key)
    if (prev) {
      this.clearTimer(prev)
      prev.requestId += 1
      prev.controller?.abort()
      prev.controller = null
      prev.target = null
    }

    const reqId = (prev?.requestId ?? 0) + 1
    const controller = new AbortController()
    const entry: InternalEntry = {
      state: {
        projectId,
        nodeId,
        draftId,
        place,
        mode,
        status: "rewriting",
        prepStatus: "preparing",
        speculative: isSpeculative,
        lastError: null,
        snapshotBasis,
        snapshotText,
        modelKey,
        streamPrompt: "",
        streamNegative: "",
        receivedDelta: false,
        receivedNegativeDelta: false,
        preRewrite: isAccordion ? null : options.original,
        done: null,
      },
      requestId: reqId,
      controller,
      target,
      timer: null,
      rewriterKey,
    }
    this.entries.set(key, entry)
    this.emit()

    let accumulatedPos = ""
    let accumulatedNeg = ""
    const isCurrent = () => !controller.signal.aborted && entry.requestId === reqId
    const clearHandle = () => {
      entry.controller = null
      entry.target = null
    }
    const failPatch = (): Partial<RewriteFieldState> =>
      isAccordion
        ? { streamPrompt: "", streamNegative: "" }
        : !entry.state.receivedDelta
          ? { preRewrite: null }
          : {}

    try {
      await client.rewritePromptStream(projectId, request, {
        signal: controller.signal,
        onDelta: (chunk) => {
          if (!isCurrent() || !chunk) return
          accumulatedPos += chunk
          this.updateState(entry, { streamPrompt: accumulatedPos, receivedDelta: true })
          if (!isAccordion) entry.target?.commitInlineDraft(accumulatedPos, false)
        },
        ...(isAccordion
          ? {
              onNegativeDelta: (chunk: string) => {
                if (!isCurrent() || !chunk) return
                accumulatedNeg += chunk
                this.updateState(entry, {
                  streamNegative: accumulatedNeg,
                  receivedDelta: true,
                  receivedNegativeDelta: true,
                })
              },
            }
          : {}),
        onDone: (result) => {
          if (!isCurrent()) return
          const activeTarget = entry.target
          const stillSpeculative = entry.state.speculative

          // Immediate opt-out check: never commit a late response if user opted out to Off (Raw).
          if (isAccordion && isRewriterOff(readTargetRewriter(activeTarget))) {
            clearHandle()
            this.updateState(entry, {
              status: "idle",
              prepStatus: "canceled",
              speculative: false,
              lastError: null,
              ...failPatch(),
            })
            this.emitSettled(entry.state, "canceled")
            return
          }

          // Speculative freshness & manual-edit protection: silently discard stale/superseded drafts.
          if (isAccordion && stillSpeculative) {
            const existing = getEnhancedEntry(activeTarget?.readValue("enhanced"), modelKey)
            if (existing?.manual === true) {
              clearHandle()
              this.updateState(entry, {
                status: "idle",
                prepStatus: "idle",
                speculative: false,
                lastError: null,
                ...failPatch(),
              })
              return
            }
            const currentText = readTargetPrompt(activeTarget, place)
            if (entry.state.snapshotText !== null && currentText !== undefined && currentText !== entry.state.snapshotText) {
              clearHandle()
              this.updateState(entry, {
                status: "idle",
                prepStatus: "stale",
                speculative: false,
                lastError: null,
                ...failPatch(),
              })
              return
            }
            const currentBasis = activeTarget?.readBasis()
            if (
              entry.state.snapshotBasis !== null &&
              currentBasis != null &&
              currentBasis !== entry.state.snapshotBasis &&
              result.basis !== currentBasis
            ) {
              clearHandle()
              this.updateState(entry, {
                status: "idle",
                prepStatus: "stale",
                speculative: false,
                lastError: null,
                ...failPatch(),
              })
              return
            }
          }

          const finalPrompt = (result.prompt ?? result.text ?? "").trim() || accumulatedPos.trim()
          const finalNeg =
            result.negative_prompt !== undefined
              ? (result.negative_prompt ?? "").trim()
              : accumulatedNeg.trim()
          if (!finalPrompt) {
            clearHandle()
            this.updateState(entry, {
              status: "idle",
              prepStatus: "failed",
              speculative: false,
              lastError: {
                code: "rewrite_empty",
                message: "Prompt Enhancer returned an empty prompt.",
              },
              done: null,
              ...failPatch(),
            })
            if (!stillSpeculative) {
              say("Prompt Enhancer returned an empty prompt.", undefined, { project: projectId })
            }
            this.emitSettled(entry.state, "failed")
            return
          }

          try {
            if (isAccordion) {
              const existing = getEnhancedEntry(activeTarget?.readValue("enhanced"), modelKey)
              const keepActive = !stillSpeculative || Boolean(existing?.active)
              const resolvedBasis = result.basis ?? activeTarget?.readBasis() ?? entry.state.snapshotBasis
              const nextMap = withFinalEnhancedEntry(
                activeTarget?.readValue("enhanced"),
                modelKey,
                finalPrompt,
                finalNeg,
                resolvedBasis,
                {
                  active: keepActive,
                  rewriter: result.rewriter,
                  rewriter_label: result.rewriter_label,
                  checkpoint: result.checkpoint,
                  reused: result.reused,
                  timing_ms: result.timing_ms,
                },
              )
              activeTarget?.commitEnhanced(nextMap, stillSpeculative ? undefined : result.aspect_ratio)
            }
          } finally {
            clearHandle()
            this.updateState(entry, {
              status: "idle",
              prepStatus: "ready",
              speculative: false,
              lastError: null,
              streamPrompt: "",
              receivedDelta: true,
              done: result,
              ...(isAccordion
                ? {
                    streamNegative: "",
                    ...(finalNeg ? { receivedNegativeDelta: true } : {}),
                  }
                : {}),
            })
          }
          if (!isAccordion) activeTarget?.commitInlineDraft(finalPrompt, true)
          this.emitSettled(entry.state, "completed")
        },
        onError: (err) => {
          if (!isCurrent()) return
          const stillSpeculative = entry.state.speculative
          clearHandle()
          if (isSpeculativeDeferredError(err)) {
            this.updateState(entry, {
              status: "idle",
              prepStatus: "deferred",
              speculative: false,
              lastError: null,
              ...failPatch(),
            })
            this.emitSettled(entry.state, "deferred")
            return
          }
          // Only a pressed Enhance says it: background preparation stays quiet, even once Render joined it.
          if (isSpeculative && isEnhancerUnavailableError(err)) {
            this.updateState(entry, {
              status: "idle",
              prepStatus: "unavailable",
              speculative: false,
              lastError: null,
              ...failPatch(),
            })
            this.emitSettled(entry.state, "unavailable")
            return
          }
          this.updateState(entry, {
            status: "idle",
            prepStatus: "failed",
            speculative: false,
            lastError: { code: err.code, message: err.message },
            ...failPatch(),
          })
          if (!stillSpeculative) {
            say(formatVlmError(err), err, { project: projectId })
          }
          this.emitSettled(entry.state, isEnhancerUnavailableError(err) ? "unavailable" : "failed")
        },
      })
    } catch (caught) {
      if (entry.requestId !== reqId) return
      const stillSpeculative = entry.state.speculative
      clearHandle()
      if (caught instanceof DOMException && caught.name === "AbortError") {
        this.updateState(entry, {
          status: "idle",
          prepStatus: "canceled",
          speculative: false,
          ...failPatch(),
        })
        this.emitSettled(entry.state, "canceled")
      } else if (caught instanceof ApiError && isSpeculativeDeferredError(caught.body)) {
        this.updateState(entry, {
          status: "idle",
          prepStatus: "deferred",
          speculative: false,
          lastError: null,
          ...failPatch(),
        })
        this.emitSettled(entry.state, "deferred")
      } else {
        const code = caught instanceof ApiError && caught.body.code ? caught.body.code : "rewrite_failed"
        const message =
          caught instanceof ApiError
            ? formatVlmError(caught.body)
            : caught instanceof Error
              ? caught.message
              : "Prompt enhancement failed."
        this.updateState(entry, {
          status: "idle",
          prepStatus: "failed",
          speculative: false,
          lastError: { code, message },
          ...failPatch(),
        })
        if (!stillSpeculative) {
          say(message, caught, { project: projectId })
        }
        this.emitSettled(entry.state, "failed")
      }
    } finally {
      if (entry.requestId === reqId && (entry.controller === controller || entry.state.status === "rewriting")) {
        clearHandle()
        if (entry.state.status === "rewriting") {
          this.updateState(entry, {
            status: "idle",
            prepStatus: "failed",
            speculative: false,
            ...(isAccordion ? { streamPrompt: "", streamNegative: "" } : {}),
          })
          this.emitSettled(entry.state, "failed")
        }
      }
    }
  }

  /** Explicit Stop button: aborts active stream, preserving partial accordion text if foreground deltas arrived. */
  stopRewrite(
    projectId: string,
    nodeId: string,
    place: string,
    target?: RewriteTargetAdapter,
    draftId?: string | null,
  ) {
    const entry = this.getEntry(projectId, nodeId, place, draftId)
    if (!entry) return
    const wasRewriting = entry.state.status === "rewriting" || entry.controller !== null
    const wasSpeculative = entry.state.speculative
    const { mode, modelKey, receivedDelta, streamPrompt, streamNegative } = entry.state
    const activeTarget = target ?? entry.target
    this.abortEntry(entry, {
      status: "idle",
      prepStatus: "canceled",
      speculative: false,
      lastError: null,
      streamPrompt: "",
      streamNegative: "",
      receivedDelta: false,
      receivedNegativeDelta: false,
      ...(mode === "inline" && !receivedDelta ? { preRewrite: null } : {}),
    })
    if (
      mode === "accordion" &&
      !wasSpeculative &&
      activeTarget &&
      receivedDelta &&
      (streamPrompt.trim() || streamNegative.trim())
    ) {
      const nextMap = withFinalEnhancedEntry(
        activeTarget.readValue("enhanced"),
        modelKey,
        streamPrompt.trim(),
        streamNegative.trim() || null,
        activeTarget.readBasis(),
      )
      activeTarget.commitEnhanced(nextMap)
    }
    this.emit()
    if (wasRewriting) this.emitSettled(entry.state, "canceled")
  }

  /** Aborts an in-flight stream when the user types manually into the rewriting prompt, returning partial text. */
  cancelForManualEdit(
    projectId: string,
    nodeId: string,
    place: string,
    draftId?: string | null,
  ): { streamPrompt: string; streamNegative: string } | null {
    const entry = this.getEntry(projectId, nodeId, place, draftId)
    if (!entry) return null
    const wasRewriting = entry.state.status === "rewriting" || entry.controller !== null
    const snapshot = {
      streamPrompt: entry.state.streamPrompt,
      streamNegative: entry.state.streamNegative,
    }
    const changed = this.abortEntry(entry, {
      status: "idle",
      prepStatus: "canceled",
      speculative: false,
      lastError: null,
      streamPrompt: "",
      streamNegative: "",
      receivedDelta: false,
      receivedNegativeDelta: false,
      done: null,
      ...(entry.state.mode === "inline" ? { preRewrite: null } : {}),
    })
    if (changed) this.emit()
    if (wasRewriting) this.emitSettled(entry.state, "canceled")
    return snapshot
  }

  clearAccordion(projectId: string, nodeId: string, place: string, modelKey: string, draftId?: string | null) {
    const entry = this.getEntry(projectId, nodeId, place, draftId)
    if (!entry) return
    const wasRewriting = entry.state.status === "rewriting" || entry.controller !== null
    this.abortEntry(entry, {
      status: "idle",
      prepStatus: "idle",
      speculative: false,
      lastError: null,
      snapshotBasis: null,
      snapshotText: null,
      modelKey,
      streamPrompt: "",
      streamNegative: "",
      receivedDelta: false,
      receivedNegativeDelta: false,
      done: null,
    })
    this.emit()
    if (wasRewriting) this.emitSettled(entry.state, "canceled")
  }

  revertInline(
    projectId: string,
    nodeId: string,
    place: string,
    target?: RewriteTargetAdapter,
    draftId?: string | null,
  ): string | null {
    const entry = this.getEntry(projectId, nodeId, place, draftId)
    const restore = entry?.state.preRewrite ?? null
    if (!entry || restore === null) return null
    const activeTarget = target ?? entry.target
    this.abortEntry(entry, {
      status: "idle",
      prepStatus: "idle",
      speculative: false,
      lastError: null,
      streamPrompt: "",
      streamNegative: "",
      receivedDelta: false,
      receivedNegativeDelta: false,
      preRewrite: null,
      done: null,
    })
    this.emit()
    activeTarget?.commitInlineDraft(restore, true)
    return restore
  }

  /** Resets transient rewrite state on one draft slot (e.g. when rendering that draft), leaving other drafts enhancing untouched. */
  resetDraft(
    projectId: string | null | undefined,
    nodeId: string | null | undefined,
    draftId: string | null | undefined,
  ) {
    if (!projectId || !nodeId) return
    let changed = false
    for (const [, entry] of this.entriesForDraft(projectId, nodeId, draftId)) {
      if (
        this.abortEntry(entry, {
          status: "idle",
          prepStatus: "idle",
          speculative: false,
          lastError: null,
          streamPrompt: "",
          streamNegative: "",
          receivedDelta: false,
          receivedNegativeDelta: false,
          preRewrite: null,
          done: null,
        })
      ) {
        changed = true
      }
    }
    if (changed) this.emit()
  }

  /** Aborts and removes all rewrite entries belonging to a specific draft slot (on draft discard or tool change on that draft). */
  abortDraft(
    projectId: string | null | undefined,
    nodeId: string | null | undefined,
    draftId: string | null | undefined,
  ) {
    if (!projectId || !nodeId) return
    let changed = false
    const canceled: Array<Pick<RewriteFieldState, "projectId" | "nodeId" | "draftId" | "place">> = []
    for (const [key, entry] of this.entriesForDraft(projectId, nodeId, draftId)) {
      if (entry.state.status === "rewriting" || entry.controller) canceled.push(entry.state)
      this.abortEntry(entry, { status: "idle", prepStatus: "canceled", speculative: false })
      this.entries.delete(key)
      changed = true
    }
    if (changed) this.emit()
    for (const state of canceled) this.emitSettled(state, "canceled")
  }

  /** Resets transient rewrite state on a node (e.g. when submitting/rendering from the New tile). */
  resetNode(projectId: string | null | undefined, nodeId: string | null | undefined) {
    if (!projectId || !nodeId) return
    let changed = false
    for (const [, entry] of this.entriesForNode(projectId, nodeId)) {
      if (
        this.abortEntry(entry, {
          status: "idle",
          prepStatus: "idle",
          speculative: false,
          lastError: null,
          streamPrompt: "",
          streamNegative: "",
          receivedDelta: false,
          receivedNegativeDelta: false,
          preRewrite: null,
          done: null,
        })
      ) {
        changed = true
      }
    }
    if (changed) this.emit()
  }

  /** Aborts and removes all rewrite entries for a node (on delete or tool replacement). */
  abortNode(projectId: string | null | undefined, nodeId: string | null | undefined) {
    if (!projectId || !nodeId) return
    let changed = false
    const canceled: Array<Pick<RewriteFieldState, "projectId" | "nodeId" | "draftId" | "place">> = []
    for (const [key, entry] of this.entriesForNode(projectId, nodeId)) {
      if (entry.state.status === "rewriting" || entry.controller) canceled.push(entry.state)
      this.abortEntry(entry, { status: "idle", prepStatus: "canceled", speculative: false })
      this.entries.delete(key)
      changed = true
    }
    if (changed) this.emit()
    for (const state of canceled) this.emitSettled(state, "canceled")
  }

  /** Aborts and clears all rewrite entries for a project (on project switch or retire). */
  abortProject(projectId: string | null | undefined) {
    if (!projectId) return
    const prefix = projectPrefix(projectId)
    let changed = false
    for (const [key, entry] of [...this.entries]) {
      if (!key.startsWith(prefix)) continue
      this.abortEntry(entry, { status: "idle", prepStatus: "canceled", speculative: false })
      this.entries.delete(key)
      changed = true
    }
    if (changed) this.emit()
  }
}

export const rewriteStore = new RewriteStore()
