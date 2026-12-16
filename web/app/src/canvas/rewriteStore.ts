import type { Client } from "../api/client"
import { ApiError } from "../api/client"
import {
  type EnhancedMap,
  getEnhancedEntry,
  hasAnyEnhanced,
  type PromptViewMode,
  withFinalEnhancedEntry,
} from "./enhancedPrompts"
import {
  formatVlmError,
  type RewriteDoneEvent,
  type RewritePromptRequest,
} from "./rewrite"

export type RewriteStatus = "idle" | "rewriting" | "error"

export interface RewriteFieldState {
  projectId: string
  nodeId: string
  place: string
  mode: "accordion" | "inline"
  status: RewriteStatus
  /** Target enhanced modelKey when `mode === "accordion"`, else `""`. */
  modelKey: string
  /** Remembered accordion view preference for this field + modelKey across Focus navigation. */
  viewMode?: PromptViewMode
  streamPrompt: string
  streamNegative: string
  receivedDelta: boolean
  receivedNegativeDelta: boolean
  preRewrite: string | null
  done: RewriteDoneEvent | null
  error: string | null
}

export interface RewriteTargetAdapter {
  readValue: (field: string) => unknown
  commitEnhanced: (nextMap: EnhancedMap) => void
  commitInlineDraft: (text: string, flush: boolean) => void
}

interface InternalEntry {
  state: RewriteFieldState
  requestId: number
  controller: AbortController | null
  hadPriorEntry: boolean
  target: RewriteTargetAdapter | null
}

const fieldKey = (projectId: string, nodeId: string, place: string) =>
  `${projectId}\0${nodeId}\0${place}`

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
  private revision = 0

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  getRevision = (): number => this.revision

  private emit() {
    this.revision += 1
    for (const listener of [...this.listeners]) listener()
  }

  private getEntry(projectId: string | null | undefined, nodeId: string | null | undefined, place: string): InternalEntry | undefined {
    if (!projectId || !nodeId) return undefined
    return this.entries.get(fieldKey(projectId, nodeId, place))
  }

  private entriesForNode(projectId: string, nodeId: string): Array<[string, InternalEntry]> {
    const prefix = nodePrefix(projectId, nodeId)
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
  ): RewriteFieldState | undefined {
    return this.getEntry(projectId, nodeId, place)?.state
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

  nodeRewriteError(
    projectId: string | null | undefined,
    nodeId: string | null | undefined,
    activeModelKey?: string,
  ): string | null {
    if (!projectId || !nodeId) return null
    const prefix = nodePrefix(projectId, nodeId)
    for (const [key, entry] of this.entries) {
      if (
        key.startsWith(prefix) &&
        entry.state.status === "error" &&
        entry.state.error &&
        this.matchesModel(entry.state, activeModelKey)
      ) {
        return entry.state.error
      }
    }
    return null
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

  /** Aborts any active rewrites on `nodeId` (except optionally `keepPlace`) before starting another. */
  private abortOtherActiveOnNode(projectId: string, nodeId: string, exceptPlace?: string) {
    let changed = false
    for (const [, entry] of this.entriesForNode(projectId, nodeId)) {
      if (exceptPlace !== undefined && entry.state.place === exceptPlace) continue
      if (entry.state.status === "rewriting" || entry.controller) {
        if (
          this.abortEntry(entry, {
            status: "idle",
            streamPrompt: "",
            streamNegative: "",
            receivedDelta: false,
            receivedNegativeDelta: false,
            ...(entry.state.mode === "accordion" && !entry.hadPriorEntry
              ? { viewMode: "original" as const }
              : {}),
          })
        ) {
          changed = true
        }
      }
    }
    if (changed) this.emit()
  }

  setViewMode(
    projectId: string,
    nodeId: string,
    place: string,
    modelKey: string,
    viewMode: PromptViewMode,
  ) {
    if (!projectId || !nodeId) return
    const key = fieldKey(projectId, nodeId, place)
    const existing = this.entries.get(key)
    if (!existing) {
      this.entries.set(key, {
        state: {
          projectId,
          nodeId,
          place,
          mode: "accordion",
          status: "idle",
          modelKey,
          viewMode,
          streamPrompt: "",
          streamNegative: "",
          receivedDelta: false,
          receivedNegativeDelta: false,
          preRewrite: null,
          done: null,
          error: null,
        },
        requestId: 0,
        controller: null,
        hadPriorEntry: false,
        target: null,
      })
      this.emit()
      return
    }
    if (existing.state.modelKey === modelKey && existing.state.viewMode === viewMode) return
    this.updateState(existing, { modelKey, viewMode })
  }

  clearError(projectId: string, nodeId: string, place: string) {
    const entry = this.getEntry(projectId, nodeId, place)
    if (!entry || (entry.state.status !== "error" && entry.state.error === null)) return
    this.updateState(entry, {
      status: entry.controller ? "rewriting" : "idle",
      error: null,
    })
  }

  clearFeedback(projectId: string, nodeId: string, place: string) {
    const entry = this.getEntry(projectId, nodeId, place)
    if (!entry || (entry.state.done === null && entry.state.error === null && entry.state.preRewrite === null)) {
      return
    }
    this.updateState(entry, {
      status: entry.controller ? "rewriting" : "idle",
      done: null,
      error: null,
      preRewrite: null,
    })
  }

  async startAccordionRewrite({
    projectId,
    nodeId,
    place,
    modelKey,
    hadPriorEntry,
    client,
    request,
    target,
  }: {
    projectId: string
    nodeId: string
    place: string
    modelKey: string
    hadPriorEntry: boolean
    client: Pick<Client, "rewritePromptStream">
    request: RewritePromptRequest
    target: RewriteTargetAdapter
  }): Promise<void> {
    if (!projectId || !nodeId || !modelKey) return
    this.abortOtherActiveOnNode(projectId, nodeId)

    const key = fieldKey(projectId, nodeId, place)
    const prev = this.entries.get(key)
    if (prev) {
      prev.requestId += 1
      if (prev.controller) prev.controller.abort()
      prev.controller = null
      prev.target = null
    }

    const reqId = (prev?.requestId ?? 0) + 1
    const controller = new AbortController()
    const entry: InternalEntry = {
      state: {
        projectId,
        nodeId,
        place,
        mode: "accordion",
        status: "rewriting",
        modelKey,
        viewMode: "enhanced",
        streamPrompt: "",
        streamNegative: "",
        receivedDelta: false,
        receivedNegativeDelta: false,
        preRewrite: null,
        done: null,
        error: null,
      },
      requestId: reqId,
      controller,
      hadPriorEntry,
      target,
    }
    this.entries.set(key, entry)
    this.emit()

    let accumulatedPos = ""
    let accumulatedNeg = ""

    try {
      await client.rewritePromptStream(projectId, request, {
        signal: controller.signal,
        onDelta: (chunk) => {
          if (controller.signal.aborted || entry.requestId !== reqId) return
          if (!chunk) return
          accumulatedPos += chunk
          this.updateState(entry, {
            streamPrompt: accumulatedPos,
            receivedDelta: true,
          })
        },
        onNegativeDelta: (chunk) => {
          if (controller.signal.aborted || entry.requestId !== reqId) return
          if (!chunk) return
          accumulatedNeg += chunk
          this.updateState(entry, {
            streamNegative: accumulatedNeg,
            receivedDelta: true,
            receivedNegativeDelta: true,
          })
        },
        onDone: (result) => {
          if (controller.signal.aborted || entry.requestId !== reqId) return
          const finalPrompt = (result.prompt ?? result.text ?? "").trim() || accumulatedPos.trim()
          const finalNeg =
            result.negative_prompt !== undefined
              ? (result.negative_prompt ?? "").trim()
              : accumulatedNeg.trim()
          if (!finalPrompt) {
            entry.controller = null
            entry.target = null
            this.updateState(entry, {
              status: "error",
              streamPrompt: "",
              streamNegative: "",
              done: null,
              error: "Rewriter returned an empty prompt.",
              ...(!hadPriorEntry ? { viewMode: "original" } : {}),
            })
            return
          }
          const nextMap = withFinalEnhancedEntry(
            entry.target?.readValue("enhanced"),
            modelKey,
            finalPrompt,
            finalNeg,
          )
          entry.target?.commitEnhanced(nextMap)
          entry.controller = null
          entry.target = null
          this.updateState(entry, {
            status: "idle",
            viewMode: "enhanced",
            streamPrompt: "",
            streamNegative: "",
            receivedDelta: true,
            ...(finalNeg ? { receivedNegativeDelta: true } : {}),
            done: result,
            error: null,
          })
        },
        onError: (err) => {
          if (controller.signal.aborted || entry.requestId !== reqId) return
          entry.controller = null
          entry.target = null
          this.updateState(entry, {
            status: "error",
            streamPrompt: "",
            streamNegative: "",
            error: formatVlmError(err),
            ...(!hadPriorEntry ? { viewMode: "original" } : {}),
          })
        },
      })
    } catch (caught) {
      if (entry.requestId !== reqId) return
      entry.controller = null
      entry.target = null
      if (caught instanceof DOMException && caught.name === "AbortError") {
        this.updateState(entry, {
          status: "idle",
          streamPrompt: "",
          streamNegative: "",
          ...(!hadPriorEntry ? { viewMode: "original" } : {}),
        })
      } else {
        const message =
          caught instanceof ApiError
            ? formatVlmError(caught.body)
            : caught instanceof Error
              ? caught.message
              : "Prompt rewrite failed."
        this.updateState(entry, {
          status: "error",
          streamPrompt: "",
          streamNegative: "",
          error: message,
          ...(!hadPriorEntry ? { viewMode: "original" } : {}),
        })
      }
    } finally {
      if (entry.requestId === reqId && entry.controller === controller) {
        entry.controller = null
        entry.target = null
        if (entry.state.status === "rewriting") {
          this.updateState(entry, {
            status: "idle",
            streamPrompt: "",
            streamNegative: "",
          })
        }
      }
    }
  }

  async startInlineRewrite({
    projectId,
    nodeId,
    place,
    original,
    client,
    request,
    target,
  }: {
    projectId: string
    nodeId: string
    place: string
    original: string
    client: Pick<Client, "rewritePromptStream">
    request: RewritePromptRequest
    target: RewriteTargetAdapter
  }): Promise<void> {
    if (!projectId || !nodeId || !original.trim()) return
    this.abortOtherActiveOnNode(projectId, nodeId)

    const key = fieldKey(projectId, nodeId, place)
    const prev = this.entries.get(key)
    if (prev) {
      prev.requestId += 1
      if (prev.controller) prev.controller.abort()
      prev.controller = null
      prev.target = null
    }

    const reqId = (prev?.requestId ?? 0) + 1
    const controller = new AbortController()
    const entry: InternalEntry = {
      state: {
        projectId,
        nodeId,
        place,
        mode: "inline",
        status: "rewriting",
        modelKey: "",
        streamPrompt: "",
        streamNegative: "",
        receivedDelta: false,
        receivedNegativeDelta: false,
        preRewrite: original,
        done: null,
        error: null,
      },
      requestId: reqId,
      controller,
      hadPriorEntry: false,
      target,
    }
    this.entries.set(key, entry)
    this.emit()

    let accumulated = ""

    try {
      await client.rewritePromptStream(projectId, request, {
        signal: controller.signal,
        onDelta: (chunk) => {
          if (controller.signal.aborted || entry.requestId !== reqId) return
          if (!chunk) return
          accumulated += chunk
          this.updateState(entry, {
            streamPrompt: accumulated,
            receivedDelta: true,
          })
          entry.target?.commitInlineDraft(accumulated, false)
        },
        onDone: (result) => {
          if (controller.signal.aborted || entry.requestId !== reqId) return
          const finalText = (result.prompt ?? result.text ?? "").trim() || accumulated.trim()
          if (!finalText) {
            entry.controller = null
            entry.target = null
            this.updateState(entry, {
              status: "error",
              done: null,
              error: "Rewriter returned an empty prompt.",
              ...(!entry.state.receivedDelta ? { preRewrite: null } : {}),
            })
            return
          }
          const activeTarget = entry.target
          entry.controller = null
          entry.target = null
          this.updateState(entry, {
            status: "idle",
            streamPrompt: "",
            receivedDelta: true,
            done: result,
            error: null,
          })
          activeTarget?.commitInlineDraft(finalText, true)
        },
        onError: (err) => {
          if (controller.signal.aborted || entry.requestId !== reqId) return
          entry.controller = null
          entry.target = null
          this.updateState(entry, {
            status: "error",
            error: formatVlmError(err),
            ...(!entry.state.receivedDelta ? { preRewrite: null } : {}),
          })
        },
      })
    } catch (caught) {
      if (entry.requestId !== reqId) return
      entry.controller = null
      entry.target = null
      if (caught instanceof DOMException && caught.name === "AbortError") {
        this.updateState(entry, {
          status: "idle",
          ...(!entry.state.receivedDelta ? { preRewrite: null } : {}),
        })
      } else {
        const message =
          caught instanceof ApiError
            ? formatVlmError(caught.body)
            : caught instanceof Error
              ? caught.message
              : "Prompt rewrite failed."
        this.updateState(entry, {
          status: "error",
          error: message,
          ...(!entry.state.receivedDelta ? { preRewrite: null } : {}),
        })
      }
    } finally {
      if (entry.requestId === reqId && entry.controller === controller) {
        entry.controller = null
        entry.target = null
        if (entry.state.status === "rewriting") {
          this.updateState(entry, { status: "idle" })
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
  ) {
    const entry = this.getEntry(projectId, nodeId, place)
    if (!entry) return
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
    if (mode === "accordion" && activeTarget) {
      if (receivedDelta && (streamPrompt.trim() || streamNegative.trim())) {
        const nextMap = withFinalEnhancedEntry(
          activeTarget.readValue("enhanced"),
          modelKey,
          streamPrompt.trim(),
          streamNegative.trim() || null,
        )
        activeTarget.commitEnhanced(nextMap)
      } else if (!hasAnyEnhanced(getEnhancedEntry(activeTarget.readValue("enhanced"), modelKey))) {
        entry.state = { ...entry.state, viewMode: "original" }
      }
    }
    this.emit()
  }

  /** Aborts an in-flight stream when the user types manually into the rewriting prompt, returning partial text. */
  cancelForManualEdit(
    projectId: string,
    nodeId: string,
    place: string,
  ): { streamPrompt: string; streamNegative: string } | null {
    const entry = this.getEntry(projectId, nodeId, place)
    if (!entry) return null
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
      error: null,
      ...(entry.state.mode === "inline" ? { preRewrite: null } : {}),
    })
    if (changed) this.emit()
    return snapshot
  }

  clearAccordion(projectId: string, nodeId: string, place: string, modelKey: string) {
    const entry = this.getEntry(projectId, nodeId, place)
    if (!entry) return
    this.abortEntry(entry, {
      status: "idle",
      modelKey,
      viewMode: "original",
      streamPrompt: "",
      streamNegative: "",
      receivedDelta: false,
      receivedNegativeDelta: false,
      done: null,
      error: null,
    })
    this.emit()
  }

  revertInline(
    projectId: string,
    nodeId: string,
    place: string,
    target?: RewriteTargetAdapter,
  ): string | null {
    const entry = this.getEntry(projectId, nodeId, place)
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
      error: null,
    })
    this.emit()
    activeTarget?.commitInlineDraft(restore, true)
    return restore
  }

  /** Resets transient rewrite state on a node (e.g. when submitting/rendering from the New tile). */
  resetNode(projectId: string | null | undefined, nodeId: string | null | undefined) {
    if (!projectId || !nodeId) return
    let changed = false
    for (const [, entry] of this.entriesForNode(projectId, nodeId)) {
      const wasActive = entry.state.status === "rewriting" || entry.controller !== null
      if (
        this.abortEntry(entry, {
          status: "idle",
          streamPrompt: "",
          streamNegative: "",
          receivedDelta: false,
          receivedNegativeDelta: false,
          preRewrite: null,
          done: null,
          error: null,
          ...(wasActive && entry.state.mode === "accordion" && !entry.hadPriorEntry
            ? { viewMode: "original" as const }
            : {}),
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
