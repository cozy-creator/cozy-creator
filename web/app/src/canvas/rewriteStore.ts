import type { Client } from "../api/client"
import { ApiError } from "../api/client"
import { say } from "../ui/notes"
import { type EnhancedMap, withFinalEnhancedEntry } from "./enhancedPrompts"
import {
  formatVlmError,
  type RewriteDoneEvent,
  type RewritePromptRequest,
} from "./rewrite"

export type RewriteStatus = "idle" | "rewriting"

export type RewriteSettledOutcome = "completed" | "failed" | "canceled"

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

interface InternalEntry {
  state: RewriteFieldState
  requestId: number
  controller: AbortController | null
  target: RewriteTargetAdapter | null
}

const normDraftId = (draftId?: string | null) => draftId ?? ""

const fieldKey = (projectId: string, nodeId: string, place: string, draftId?: string | null) =>
  `${projectId}\0${nodeId}\0${normDraftId(draftId)}\0${place}`

const draftPrefix = (projectId: string, nodeId: string, draftId?: string | null) =>
  `${projectId}\0${nodeId}\0${normDraftId(draftId)}\0`

const nodePrefix = (projectId: string, nodeId: string) => `${projectId}\0${nodeId}\0`

const projectPrefix = (projectId: string) => `${projectId}\0`

/**
 * Persistent controller store for in-flight and completed prompt rewrites keyed by `(projectId, nodeId, place)`.
 *
 * Streams live outside React component lifecycles so switching takes or leaving Focus mode never aborts an
 * active rewrite or loses its completed output; explicit Cancel/Stop, starting a new rewrite on the same node,
 * manual edits to the rewriting text, submitting a render, node removal, or switching projects clean up cleanly.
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

  /** Subscribes to terminal rewrite outcomes (`completed`, `failed`, `canceled`) for render-after-enhance orchestration (`cl-1407`). */
  onSettled = (listener: (event: RewriteSettledEvent) => void): (() => void) => {
    this.settledListeners.add(listener)
    return () => {
      this.settledListeners.delete(listener)
    }
  }

  private emitSettled(state: Pick<RewriteFieldState, "projectId" | "nodeId" | "draftId" | "place">, outcome: RewriteSettledOutcome) {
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
  ): boolean {
    if (!projectId || !nodeId) return false
    const prefix = draftPrefix(projectId, nodeId, draftId)
    for (const [key, entry] of this.entries) {
      if (key.startsWith(prefix) && entry.state.status === "rewriting" && this.matchesModel(entry.state, activeModelKey)) {
        return true
      }
    }
    return false
  }

  private updateState(entry: InternalEntry, patch: Partial<RewriteFieldState>) {
    entry.state = { ...entry.state, ...patch }
    this.emit()
  }

  private abortEntry(entry: InternalEntry, patch: Partial<RewriteFieldState>): boolean {
    const hadController = entry.controller !== null
    entry.requestId += 1
    const controller = entry.controller
    entry.controller = null
    entry.target = null
    if (controller) controller.abort()
    const changed =
      hadController ||
      Object.entries(patch).some(([k, v]) => entry.state[k as keyof RewriteFieldState] !== v)
    if (changed) {
      entry.state = { ...entry.state, ...patch }
    }
    return changed
  }

  /** Aborts any active rewrites on `(nodeId, draftId)` (except optionally `keepPlace`) before starting another on the same draft. */
  private abortOtherActiveOnDraft(projectId: string, nodeId: string, draftId?: string | null, exceptPlace?: string) {
    let changed = false
    for (const [, entry] of this.entriesForDraft(projectId, nodeId, draftId)) {
      if (exceptPlace !== undefined && entry.state.place === exceptPlace) continue
      if (entry.state.status === "rewriting" || entry.controller) {
        if (
          this.abortEntry(entry, {
            status: "idle",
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
    if (!projectId || !nodeId || (isAccordion ? !modelKey : !options.original.trim())) return
    this.abortOtherActiveOnDraft(projectId, nodeId, draftId)

    const key = fieldKey(projectId, nodeId, place, draftId)
    const prev = this.entries.get(key)
    if (prev) {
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
          const finalPrompt = (result.prompt ?? result.text ?? "").trim() || accumulatedPos.trim()
          const finalNeg =
            result.negative_prompt !== undefined
              ? (result.negative_prompt ?? "").trim()
              : accumulatedNeg.trim()
          if (!finalPrompt) {
            clearHandle()
            this.updateState(entry, {
              status: "idle",
              done: null,
              ...failPatch(),
            })
            say("Prompt Enhancer returned an empty prompt.", undefined, { project: projectId })
            this.emitSettled(entry.state, "failed")
            return
          }
          const activeTarget = entry.target
          try {
            if (isAccordion) {
              const nextMap = withFinalEnhancedEntry(
                activeTarget?.readValue("enhanced"),
                modelKey,
                finalPrompt,
                finalNeg,
                result.basis,
              )
              activeTarget?.commitEnhanced(nextMap, result.aspect_ratio)
            }
          } finally {
            clearHandle()
            this.updateState(entry, {
              status: "idle",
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
          clearHandle()
          this.updateState(entry, {
            status: "idle",
            ...failPatch(),
          })
          say(formatVlmError(err), err, { project: projectId })
          this.emitSettled(entry.state, "failed")
        },
      })
    } catch (caught) {
      if (entry.requestId !== reqId) return
      clearHandle()
      if (caught instanceof DOMException && caught.name === "AbortError") {
        this.updateState(entry, { status: "idle", ...failPatch() })
        this.emitSettled(entry.state, "canceled")
      } else {
        const message =
          caught instanceof ApiError
            ? formatVlmError(caught.body)
            : caught instanceof Error
              ? caught.message
              : "Prompt enhancement failed."
        this.updateState(entry, { status: "idle", ...failPatch() })
        say(message, caught, { project: projectId })
        this.emitSettled(entry.state, "failed")
      }
    } finally {
      if (entry.requestId === reqId && (entry.controller === controller || entry.state.status === "rewriting")) {
        clearHandle()
        if (entry.state.status === "rewriting") {
          this.updateState(entry, {
            status: "idle",
            ...(isAccordion ? { streamPrompt: "", streamNegative: "" } : {}),
          })
          this.emitSettled(entry.state, "failed")
        }
      }
    }
  }

  /** Explicit Stop button: aborts active stream, preserving partial accordion text if deltas arrived. */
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
    const { mode, modelKey, receivedDelta, streamPrompt, streamNegative } = entry.state
    const activeTarget = target ?? entry.target
    this.abortEntry(entry, {
      status: "idle",
      streamPrompt: "",
      streamNegative: "",
      receivedDelta: false,
      receivedNegativeDelta: false,
      ...(mode === "inline" && !receivedDelta ? { preRewrite: null } : {}),
    })
    if (mode === "accordion" && activeTarget && receivedDelta && (streamPrompt.trim() || streamNegative.trim())) {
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
      this.abortEntry(entry, { status: "idle" })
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
    for (const [key, entry] of this.entriesForNode(projectId, nodeId)) {
      this.abortEntry(entry, { status: "idle" })
      this.entries.delete(key)
      changed = true
    }
    if (changed) this.emit()
  }

  /** Aborts and clears all rewrite entries for a project (on project switch or retire). */
  abortProject(projectId: string | null | undefined) {
    if (!projectId) return
    const prefix = projectPrefix(projectId)
    let changed = false
    for (const [key, entry] of [...this.entries]) {
      if (!key.startsWith(prefix)) continue
      this.abortEntry(entry, { status: "idle" })
      this.entries.delete(key)
      changed = true
    }
    if (changed) this.emit()
  }
}

export const rewriteStore = new RewriteStore()
