import { type KeyboardEvent, type ReactNode, useEffect, useId, useRef, useState, useSyncExternalStore } from "react"
import type { ToolRewriter } from "../api/calcifer"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import type { CanvasStore, NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { CopyPromptButton } from "./CopyPromptButton"
import { fieldsOf, fullRows, shapeNear } from "./controls"
import { parseEditFrame } from "./cropMath"
import {
  getEnhancedEntry,
  hasAnyEnhanced,
  hasEnhancedNegative,
  hasEnhancedPrompt,
  isRewriteShortcut,
  isStaleEnhanced,
  type PromptViewMode,
  promptViewMode,
  shouldShowEnhancedNegative,
  showEnhancedFallbackCue,
  truncatePromptPreview,
  withEnhancedEntry,
  withoutEnhancedEntry,
} from "./enhancedPrompts"
import {
  DEFAULT_REWRITER_LABEL,
  type EnhancementChoice,
  enhancedModelKey,
  formatVlmError,
  inferAspectRatioForRewrite,
  inferModelForRewrite,
  isEnhancedMatchingChoice,
  isToolEnhancementEligible,
  resolveEnhancementChoice,
  type RewriteBeatInput,
  type RewriteDoneEvent,
  type RewritePromptRequest,
  rewriterRequestValue,
  shouldSkipSpeculativeDraft,
} from "./rewrite"
import { rewriteStore, type RewriteTargetAdapter } from "./rewriteStore"
import { isEditMention } from "./ranges"
import { ratioOf, valuesOf } from "./shown"
import { mentionsIn, rowsIn, textsIn } from "./text"

export function resolveTargetName(store: CanvasStore, nodeId: string, fallbackName: string): string | null {
  if (!store.projectId) return null
  const byId = store.nameOfId(nodeId)
  if (byId) return store.get(byId) ? byId : null
  if (nodeId !== fallbackName) return null
  return store.get(fallbackName) ? fallbackName : null
}

function applyInlineFieldToRecord(
  store: CanvasStore,
  name: string,
  record: Record<string, unknown>,
  place: string,
  text: string,
): Record<string, unknown> {
  const view = store.get(name)
  const fields = view?.asset?.tool ? fieldsOf(view.asset, store.tools.get()) : []
  const direct = fields.find((field) => field.field === place)
  if (direct || !place.includes(".")) {
    return { ...record, [place]: text }
  }
  const parts = place.split(".")
  const rootField = fields.find((field) => field.field === parts[0])
  if (parts.length === 3 && rootField?.list && /^\d+$/.test(parts[1])) {
    const idx = Number(parts[1])
    const member = parts[2]
    const rows = fullRows(rootField, rowsIn(record[rootField.field]))
    if (idx >= 0 && idx < rows.length) {
      return {
        ...record,
        [rootField.field]: rows.map((row, at) => (at === idx ? { ...row, [member]: text } : row)),
      }
    }
    return record
  }
  if (parts.length === 2 && rootField && !rootField.list) {
    const current = record[rootField.field]
    const row =
      typeof current === "object" && current !== null && !Array.isArray(current)
        ? (current as Record<string, unknown>)
        : {}
    return { ...record, [rootField.field]: { ...row, [parts[1]]: text } }
  }
  return record
}

function readFieldValueFromRecord(
  record: Readonly<Record<string, unknown>> | undefined,
  place: string,
): unknown {
  if (!record) return undefined
  if (!place.includes(".")) return record[place]
  const parts = place.split(".")
  const root = record[parts[0]]
  if (parts.length === 3 && /^\d+$/.test(parts[1]) && Array.isArray(root)) {
    const row = root[Number(parts[1])]
    return typeof row === "object" && row !== null && !Array.isArray(row)
      ? (row as Record<string, unknown>)[parts[2]]
      : undefined
  }
  if (parts.length === 2 && typeof root === "object" && root !== null && !Array.isArray(root)) {
    return (root as Record<string, unknown>)[parts[1]]
  }
  return undefined
}

function writeFieldDraftByPlace(
  store: CanvasStore,
  name: string,
  place: string,
  text: string,
  flush: boolean,
): void {
  const view = store.get(name)
  if (!view?.asset) return
  const fields = view.asset.tool ? fieldsOf(view.asset, store.tools.get()) : []
  const direct = fields.find((field) => field.field === place)
  if (direct || !place.includes(".")) {
    store.setDraft(name, place, text)
    if (flush) void store.save(name)
    return
  }
  const parts = place.split(".")
  const rootField = fields.find((field) => field.field === parts[0])
  if (parts.length === 3 && rootField?.list && /^\d+$/.test(parts[1])) {
    const idx = Number(parts[1])
    const member = parts[2]
    const rows = fullRows(rootField, rowsIn(store.valueOf(name, rootField.field)))
    if (idx >= 0 && idx < rows.length) {
      store.setDraft(
        name,
        rootField.field,
        rows.map((row, at) => (at === idx ? { ...row, [member]: text } : row)),
      )
      if (flush) void store.save(name)
    }
    return
  }
  if (parts.length === 2 && rootField && !rootField.list) {
    const current = store.valueOf(name, rootField.field)
    const row =
      typeof current === "object" && current !== null && !Array.isArray(current)
        ? (current as Record<string, unknown>)
        : {}
    store.setDraft(name, rootField.field, { ...row, [parts[1]]: text })
    if (flush) void store.save(name)
  }
}

function extractBeatsForRewrite(values: Record<string, unknown>): RewriteBeatInput[] {
  const raw = values.beats
  if (!Array.isArray(raw)) return []
  const beats: RewriteBeatInput[] = []
  for (const row of raw) {
    if (typeof row !== "object" || row === null || Array.isArray(row)) continue
    const rec = row as Record<string, unknown>
    const description = typeof rec.description === "string" ? rec.description.trim() : ""
    if (!description) continue
    const duration = typeof rec.duration === "number" && Number.isFinite(rec.duration) ? rec.duration : undefined
    beats.push(duration !== undefined ? { duration, description } : { description })
  }
  return beats
}

export interface PromptEditorHooks {
  editorKey: string
  value: string
  label: string
  placeholder?: string
  onUserDraft: (next: string) => void
  onUserSave: () => void
  onUserSubmit: (() => void) | undefined
  onCompositionChange: (composing: boolean) => void
}

export interface PromptRewriteFieldProps {
  name: string
  place: string
  label: string
  view: NodeRecord
  value: string
  framed?: boolean
  /** True only for the primary prompt field (`place === mainField`). Sub-fields keep inline Rewrite. */
  isPrimary?: boolean
  /** Whether the active tool declares `negative_prompt`. */
  supportsNegative?: boolean
  onDraft: (next: string) => void
  onSave: () => void
  onSubmit?: () => void
  children: (hooks: PromptEditorHooks) => ReactNode
}

/**
 * Compact prompt enhancer selector (`cl-1425`, Owner decision 2026-12-18):
 * - Tools with a native enhancer: `Auto (<Native label>)`, `Qwen-4`, `Off (Raw)`
 * - Tools without a native enhancer (e.g. MiniMax H3 video, SDXL): `Auto (Qwen-4)`, `Off (Raw)`
 */
function EnhancerChoice({
  native,
  choice,
  onSelectAuto,
  onSelectQwen4,
  onSelectOff,
}: {
  native: ToolRewriter | null
  choice: EnhancementChoice
  onSelectAuto: () => void
  onSelectQwen4: () => void
  onSelectOff: () => void
}) {
  const autoSelected = native
    ? choice.mode === "auto" || choice.mode === "native"
    : choice.mode === "auto" || choice.mode === "qwen4"
  const qwenSelected = Boolean(native) && choice.mode === "qwen4"
  const offSelected = choice.mode === "off"

  return (
    <span className="prompt-enhancer-choice" role="group" aria-label="Prompt enhancer">
      <button
        type="button"
        className={`prompt-rewrite-btn canvas-control ${autoSelected ? "selected" : ""}`}
        aria-pressed={autoSelected}
        title={
          native
            ? `Auto default: enhance with ${native.label}${native.description ? ` (${native.description})` : ""}`
            : `Auto default: enhance with ${DEFAULT_REWRITER_LABEL}`
        }
        onMouseDown={(event) => event.preventDefault()}
        onClick={(event) => {
          event.stopPropagation()
          onSelectAuto()
        }}
      >
        {native ? `Auto (${native.label})` : `Auto (${DEFAULT_REWRITER_LABEL})`}
      </button>
      {native && (
        <button
          type="button"
          className={`prompt-rewrite-btn canvas-control ${qwenSelected ? "selected" : ""}`}
          aria-pressed={qwenSelected}
          title={`Override with Cozy universal ${DEFAULT_REWRITER_LABEL} enhancer`}
          onMouseDown={(event) => event.preventDefault()}
          onClick={(event) => {
            event.stopPropagation()
            onSelectQwen4()
          }}
        >
          {DEFAULT_REWRITER_LABEL}
        </button>
      )}
      <button
        type="button"
        className={`prompt-rewrite-btn canvas-control ${offSelected ? "selected" : ""}`}
        aria-pressed={offSelected}
        title="Opt out of automatic enhancement and send your Original prompt verbatim"
        onMouseDown={(event) => event.preventDefault()}
        onClick={(event) => {
          event.stopPropagation()
          onSelectOff()
        }}
      >
        Off (Raw)
      </button>
    </span>
  )
}

/** What the last Enhance read: its pictures, of at most what its enhancer takes. */
function picturesRead(done: RewriteDoneEvent | null, enhancer: string): string | null {
  if (!done?.pictures) return null
  const limit = done.picture_limit ? ` (${enhancer} takes up to ${done.picture_limit})` : ""
  return `Read ${done.pictures} ${done.pictures === 1 ? "picture" : "pictures"}${limit}`
}

/**
 * Wraps a prompt field with Automatic Prompt Enhancement & Background Draft Preparation (`cl-1425`, `cl-1426`, `cl-1428`):
 * - For the primary prompt field (`isPrimary`) on eligible generative tools, prepares an Enhanced draft in the background
 *   after a ~900ms typing pause without stealing focus/caret from Original, never overwriting manual edits, and offers an
 *   immediate `Auto / Qwen-4 / Off (Raw)` selector plus inline failure recovery (`Retry` / `Render Original`).
 * - For sub-fields (e.g. MiniMax-H3 `beats.N.description`), keeps the quiet inline Rewrite + Revert bar.
 */
export function PromptRewriteField({
  name,
  place,
  label,
  view,
  value,
  framed,
  isPrimary = false,
  supportsNegative = false,
  onDraft,
  onSave,
  onSubmit,
  children,
}: PromptRewriteFieldProps) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const negativeInputId = useId()
  const [isComposing, setIsComposing] = useState(false)

  const projectId = store.projectId ?? ""
  const nodeId = store.idOf(name) ?? name
  const activeDraftId = store.activeDraftIdOf(name)
  const draftScope = activeDraftId ?? "live"
  const modelsField = store.valueOf(name, "models")
  const tools = useSignal(store.tools)
  const activeTool = view.asset?.tool ? tools.get(view.asset.tool) : undefined
  const nativeRewriter = activeTool?.native_rewriter ?? null
  const rawRewriter = store.valueOf(name, "rewriter")
  const choice = resolveEnhancementChoice(rawRewriter, activeTool)
  const eligible = isToolEnhancementEligible(activeTool ?? view.asset?.tool)
  const enhancerLabel = choice.mode === "off" ? DEFAULT_REWRITER_LABEL : choice.label
  const modelKey = isPrimary ? (enhancedModelKey(view.asset?.tool, modelsField) ?? "") : ""
  const accordionEnabled = Boolean(isPrimary && modelKey)
  const enhancedRaw = accordionEnabled ? store.valueOf(name, "enhanced") : undefined
  const savedEntry = accordionEnabled ? getEnhancedEntry(enhancedRaw, modelKey) : undefined
  const anyEnhanced = hasAnyEnhanced(savedEntry)
  const basis = view.asset?.basis ?? null
  const stale = isStaleEnhanced(savedEntry, basis)
  const enhancedPrompt = savedEntry?.prompt ?? ""
  const enhancedNegative = savedEntry?.negative_prompt ?? ""

  const rewriteState = useSyncExternalStore(
    rewriteStore.subscribe,
    () => (projectId ? rewriteStore.getField(projectId, nodeId, place, activeDraftId) : undefined),
  )
  const matchingAccordion =
    accordionEnabled && rewriteState?.mode === "accordion" && rewriteState.modelKey === modelKey
      ? rewriteState
      : undefined
  const matchingInline = !accordionEnabled && rewriteState?.mode === "inline" ? rewriteState : undefined

  const foregroundStreaming = accordionEnabled
    ? Boolean(matchingAccordion?.status === "rewriting" && !matchingAccordion.speculative)
    : matchingInline?.status === "rewriting"
  const speculativePreparing = Boolean(
    accordionEnabled &&
      matchingAccordion &&
      matchingAccordion.status === "rewriting" &&
      matchingAccordion.speculative,
  )
  const prepStatus = matchingAccordion?.prepStatus ?? "idle"
  const lastError = matchingAccordion?.lastError ?? null

  // Speculative background prep NEVER flips the editor away from Original while typing!
  const viewMode: PromptViewMode = accordionEnabled ? promptViewMode(savedEntry, foregroundStreaming) : "original"
  const streamPreview =
    foregroundStreaming && matchingAccordion
      ? { prompt: matchingAccordion.streamPrompt, negative_prompt: matchingAccordion.streamNegative }
      : null
  const receivedNegativeDelta = Boolean(matchingAccordion?.receivedNegativeDelta)
  const preRewrite = matchingInline?.preRewrite ?? null
  const done = accordionEnabled ? (matchingAccordion?.done ?? null) : (matchingInline?.done ?? null)

  const mountedRef = useRef(true)
  const boundRef = useRef({ onDraft, onSave })
  boundRef.current = { onDraft, onSave }

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  const createTargetAdapter = (targetDraftId: string | null = activeDraftId): RewriteTargetAdapter => {
    const isTargetLive = (current: string) =>
      !targetDraftId || (store.activeDraftIdOf(current) === targetDraftId && store.isEditingDraft(current))
    const readFromTarget = (field: string): unknown => {
      const current = resolveTargetName(store, nodeId, name)
      if (!current) return undefined
      if (targetDraftId && !isTargetLive(current)) {
        return readFieldValueFromRecord(store.draftTakeById(current, targetDraftId)?.fields, field)
      }
      return store.valueOf(current, field)
    }
    return {
      readValue: readFromTarget,
      readBasis: () => {
        const current = resolveTargetName(store, nodeId, name)
        return current && isTargetLive(current) ? store.get(current)?.asset?.basis : undefined
      },
      readPrompt: () => {
        const raw = readFromTarget(place)
        return typeof raw === "string" ? raw : undefined
      },
      readRewriter: () => readFromTarget("rewriter"),
      commitEnhanced: (nextMap, suggestedAspectRatio) => {
        const current = resolveTargetName(store, nodeId, name)
        if (!current) return
        const rec = store.get(current)
        if (targetDraftId && !isTargetLive(current)) {
          store.commitBackgroundDraftFields(current, targetDraftId, (fields) => {
            const next: Record<string, unknown> = { ...fields, enhanced: nextMap }
            // Apply an enhancer-suggested aspect ratio ONLY when the draft's shape is unset
            // and it is not editing (`<edit:name>` or `edit_frame`) — Owner decision (2026-12-17).
            if (suggestedAspectRatio && rec?.asset && parseEditFrame(fields.edit_frame) == null) {
              const draftTool = store.draftTakeById(current, targetDraftId)?.tool ?? rec.asset.tool
              const toolFields = draftTool ? fieldsOf({ ...rec.asset, tool: draftTool }, store.tools.get()) : []
              const hasEditTarget = toolFields.some((f) => textsIn(fields[f.field]).flatMap(mentionsIn).some(isEditMention))
              const shapeField = toolFields.find((field) => field.type === "shape")
              if (!hasEditTarget && shapeField && !inferAspectRatioForRewrite(fields, shapeField.field)) {
                const parsed = ratioOf(suggestedAspectRatio)
                if (parsed) next[shapeField.field] = shapeNear(shapeField, parsed)
              }
            }
            return next
          })
          return
        }
        // Apply an enhancer-suggested aspect ratio ONLY when the box's shape is currently unset
        // and it is not editing (`<edit:name>` or `edit_frame`) — Owner decision (2026-12-17).
        if (
          suggestedAspectRatio &&
          rec?.asset &&
          store.editTargetOf(current) == null &&
          parseEditFrame(store.valueOf(current, "edit_frame")) == null
        ) {
          const fields = fieldsOf(rec.asset, store.tools.get())
          const shapeField = fields.find((field) => field.type === "shape")
          if (shapeField && !inferAspectRatioForRewrite(valuesOf(rec), shapeField.field)) {
            const parsed = ratioOf(suggestedAspectRatio)
            if (parsed) {
              store.putOn(current, {
                enhanced: nextMap,
                [shapeField.field]: shapeNear(shapeField, parsed),
              })
              return
            }
          }
        }
        void store.setField(current, "enhanced", nextMap)
      },
      commitInlineDraft: (text, flush) => {
        const current = resolveTargetName(store, nodeId, name)
        if (!current) return
        if (targetDraftId && !isTargetLive(current)) {
          store.commitBackgroundDraftFields(current, targetDraftId, (fields) =>
            applyInlineFieldToRecord(store, current, fields, place, text),
          )
          return
        }
        if (mountedRef.current && current === name) {
          boundRef.current.onDraft(text)
          if (flush) boundRef.current.onSave()
        } else {
          writeFieldDraftByPlace(store, current, place, text, flush)
        }
      },
    }
  }

  const buildRewriteRequest = (
    inputPrompt: string,
    opts?: { speculative?: boolean; force?: boolean },
  ): RewritePromptRequest => {
    const latestTools = store.tools.get()
    const currentView = store.get(name) ?? view
    const fields = currentView.asset ? fieldsOf(currentView.asset, latestTools) : []
    const shapeField = fields.find((field) => field.type === "shape")?.field
    const values = valuesOf(currentView)
    const model = inferModelForRewrite(store.valueOf(name, "models"), currentView.asset?.chosen)
    const aspectRatio = inferAspectRatioForRewrite(values, shapeField)
    const currentChoice = resolveEnhancementChoice(
      store.valueOf(name, "rewriter"),
      currentView.asset?.tool ? latestTools.get(currentView.asset.tool) : undefined,
    )
    const rewriterWire = rewriterRequestValue(currentChoice)
    const beats = extractBeatsForRewrite(values)
    return {
      asset: store.servedName(name),
      ...(currentView.asset?.tool ? { tool: currentView.asset.tool } : {}),
      ...(model ? { model } : {}),
      field: place,
      prompt: inputPrompt,
      mode: "auto",
      ...(aspectRatio ? { aspect_ratio: aspectRatio } : {}),
      include_images: true,
      ...(rewriterWire && rewriterWire !== "off" ? { rewriter: rewriterWire } : {}),
      ...(opts?.speculative ? { speculative: true } : {}),
      ...(opts?.force ? { force: true } : {}),
      ...(beats.length > 0 ? { beats } : {}),
    }
  }

  // Keep latest helpers in a ref so the speculative effect never churns timers on unrelated re-renders.
  const specHelpersRef = useRef({ buildRewriteRequest, createTargetAdapter, store, client, name })
  specHelpersRef.current = { buildRewriteRequest, createTargetAdapter, store, client, name }

  const serverPromptVal = readFieldValueFromRecord(view.serverAsset?.fields, place)
  const hasUnsavedPromptDelta = typeof serverPromptVal === "string" && serverPromptVal !== value
  const rewriterKey = `${choice.mode}:${choice.resolved}:${choice.label}`
  const hasFreshSavedForChoice =
    hasEnhancedPrompt(savedEntry) &&
    !stale &&
    !hasUnsavedPromptDelta &&
    isEnhancedMatchingChoice(savedEntry, choice)

  // Debounced background draft preparation (`cl-1426`):
  // Runs only on eligible primary prompt fields when rewriter !== "off", not viewing/editing Enhanced,
  // not a manual override, not IME composing, and prompt is non-empty without an unclosed `<...` mention.
  // Never cancels an unrelated draft's preparation on unmount / tab switch.
  useEffect(() => {
    if (!accordionEnabled || !projectId) return
    if (!eligible || choice.mode === "off") {
      rewriteStore.cancelSpeculativeField(projectId, nodeId, place, activeDraftId)
      return
    }
    if (viewMode === "enhanced" || savedEntry?.manual === true || foregroundStreaming) {
      rewriteStore.cancelSpeculativeTimer(projectId, nodeId, place, activeDraftId)
      return
    }
    if (isComposing || shouldSkipSpeculativeDraft(value, isComposing)) {
      if (isComposing) {
        rewriteStore.cancelSpeculativeTimer(projectId, nodeId, place, activeDraftId)
      } else {
        rewriteStore.cancelSpeculativeField(projectId, nodeId, place, activeDraftId)
      }
      return
    }
    if (hasFreshSavedForChoice) {
      rewriteStore.cancelSpeculativeTimer(projectId, nodeId, place, activeDraftId)
      return
    }

    rewriteStore.scheduleSpeculativeRewrite({
      projectId,
      nodeId,
      draftId: activeDraftId,
      place,
      modelKey,
      rewriterKey,
      snapshotText: value,
      snapshotBasis: basis,
      client: specHelpersRef.current.client,
      beforeSend: async () => {
        await specHelpersRef.current.store.save(specHelpersRef.current.name)
      },
      buildRequest: () => specHelpersRef.current.buildRewriteRequest(value, { speculative: true }),
      target: specHelpersRef.current.createTargetAdapter(activeDraftId),
    })
  }, [
    accordionEnabled,
    eligible,
    projectId,
    nodeId,
    activeDraftId,
    place,
    modelKey,
    rewriterKey,
    choice.mode,
    value,
    basis,
    viewMode,
    isComposing,
    foregroundStreaming,
    savedEntry?.manual,
    hasFreshSavedForChoice,
  ])

  const onCompositionChange = (composing: boolean) => {
    setIsComposing(composing)
    if (composing && projectId) {
      rewriteStore.cancelSpeculativeTimer(projectId, nodeId, place, activeDraftId)
    }
  }

  const selectAutoEnhancer = () => {
    if (projectId) rewriteStore.cancelSpeculativeField(projectId, nodeId, place, activeDraftId)
    store.putOn(name, { rewriter: null })
  }

  const selectQwen4Enhancer = () => {
    if (projectId) rewriteStore.cancelSpeculativeField(projectId, nodeId, place, activeDraftId)
    store.putOn(name, { rewriter: "qwen4" })
  }

  const selectOffEnhancer = () => {
    if (projectId) rewriteStore.optOutDraft(projectId, nodeId, activeDraftId)
    if (accordionEnabled && savedEntry?.active) {
      const nextEnhanced = withEnhancedEntry(store.valueOf(name, "enhanced"), modelKey, { active: false })
      store.putOn(name, { rewriter: "off", enhanced: nextEnhanced })
    } else {
      store.putOn(name, { rewriter: "off" })
    }
  }

  const stopRewrite = () => {
    if (!projectId) return
    rewriteStore.stopRewrite(projectId, nodeId, place, createTargetAdapter(activeDraftId), activeDraftId)
  }

  const startAccordionRewrite = async (opts?: { force?: boolean }) => {
    if (foregroundStreaming || !accordionEnabled || !eligible || choice.mode === "off") return
    if (!projectId || !value.trim()) return

    const targetDraftId = activeDraftId ?? store.ensureDraftForLive(name)?.id ?? null
    const request = buildRewriteRequest(value, { force: opts?.force })
    // Save the Original first: the draft is stamped with what Calcifer has saved, and Undo keeps typing apart from Enhance.
    await store.save(name)

    await rewriteStore.startAccordionRewrite({
      projectId,
      nodeId,
      draftId: targetDraftId,
      place,
      modelKey,
      client,
      request,
      target: createTargetAdapter(targetDraftId),
      rewriterKey,
    })
  }

  const renderOriginal = () => {
    if (projectId) rewriteStore.cancelDraft(projectId, nodeId, activeDraftId)
    if (accordionEnabled && savedEntry?.active) {
      void store.setField(name, "enhanced", withEnhancedEntry(store.valueOf(name, "enhanced"), modelKey, { active: false }))
    }
    store.run(name, { no_enhance: true })
  }

  const clearEnhanced = () => {
    if (!accordionEnabled) return
    if (projectId) rewriteStore.clearAccordion(projectId, nodeId, place, modelKey, activeDraftId)
    const next = withoutEnhancedEntry(store.valueOf(name, "enhanced"), modelKey)
    void store.setField(name, "enhanced", next)
  }

  /** Saves which side the box shows: that one is what Render sends. */
  const setShown = (active: boolean) => {
    void store.setField(name, "enhanced", withEnhancedEntry(store.valueOf(name, "enhanced"), modelKey, { active }))
  }

  /** Keeps a stale draft as it reads: it's stamped with the box's Original and references now, and locked as manual. */
  const keepStale = () => {
    if (!basis) return
    void store.setField(
      name,
      "enhanced",
      withEnhancedEntry(store.valueOf(name, "enhanced"), modelKey, { basis, manual: true }),
    )
  }

  const onEnhancedPromptDraft = (next: string) => {
    let streamedNeg: string | undefined
    if (foregroundStreaming && projectId) {
      streamedNeg = rewriteStore.cancelForManualEdit(projectId, nodeId, place, activeDraftId)?.streamNegative || undefined
    } else if (projectId) {
      rewriteStore.cancelSpeculativeField(projectId, nodeId, place, activeDraftId)
    }
    const nextMap = withEnhancedEntry(store.valueOf(name, "enhanced"), modelKey, {
      prompt: next,
      manual: true,
      ...(streamedNeg !== undefined ? { negative_prompt: streamedNeg } : {}),
    })
    store.setDraft(name, "enhanced", nextMap)
  }

  const onEnhancedNegativeDraft = (next: string) => {
    let streamedPos: string | undefined
    if (foregroundStreaming && projectId) {
      streamedPos = rewriteStore.cancelForManualEdit(projectId, nodeId, place, activeDraftId)?.streamPrompt
    } else if (projectId) {
      rewriteStore.cancelSpeculativeField(projectId, nodeId, place, activeDraftId)
    }
    const nextMap = withEnhancedEntry(store.valueOf(name, "enhanced"), modelKey, {
      ...(streamedPos !== undefined ? { prompt: streamedPos } : {}),
      negative_prompt: next,
      manual: true,
    })
    store.setDraft(name, "enhanced", nextMap)
  }

  const onEnhancedSave = () => {
    void store.save(name)
  }

  const openOriginalView = () => setShown(false)

  const openEnhancedView = () => {
    onSave()
    setShown(true)
  }

  const onPromptKeyDownCapture = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!isRewriteShortcut(event)) return
    if (foregroundStreaming || !store.projectId || !value.trim()) return
    if (accordionEnabled && (!eligible || choice.mode === "off")) return
    event.preventDefault()
    event.stopPropagation()
    if (accordionEnabled) {
      void startAccordionRewrite({ force: true })
    } else {
      void startInlineRewrite()
    }
  }

  // Legacy inline rewrite for non-primary sub-fields (e.g. MiniMax-H3 `beats.N.description`).
  const startInlineRewrite = async () => {
    if (foregroundStreaming) return
    const original = value
    if (!projectId || !original.trim()) return

    const targetDraftId = activeDraftId ?? store.ensureDraftForLive(name)?.id ?? null
    await rewriteStore.startInlineRewrite({
      projectId,
      nodeId,
      draftId: targetDraftId,
      place,
      original,
      client,
      request: buildRewriteRequest(original),
      target: createTargetAdapter(targetDraftId),
    })
  }

  const revertRewrite = () => {
    if (!projectId || preRewrite === null) return
    rewriteStore.revertInline(projectId, nodeId, place, createTargetAdapter(activeDraftId), activeDraftId)
  }

  const onInlineUserDraft = (next: string) => {
    if (projectId) rewriteStore.cancelForManualEdit(projectId, nodeId, place, activeDraftId)
    onDraft(next)
  }

  const onUserSubmit = onSubmit
    ? () => {
        onSubmit()
      }
    : undefined

  const empty = !value.trim()
  const displayedEnhancedPrompt = foregroundStreaming && streamPreview !== null ? streamPreview.prompt : enhancedPrompt
  const displayedEnhancedNegative = foregroundStreaming && streamPreview !== null ? streamPreview.negative_prompt : enhancedNegative
  const displayedEntry =
    foregroundStreaming && streamPreview !== null
      ? {
          prompt: streamPreview.prompt,
          ...(streamPreview.negative_prompt ? { negative_prompt: streamPreview.negative_prompt } : {}),
        }
      : savedEntry
  const readyEnhancerLabel = savedEntry?.rewriter_label?.trim() || done?.rewriter_label?.trim() || enhancerLabel

  if (accordionEnabled) {
    // State 2: Viewing Enhanced (positive + optional negative), Original collapsed at top.
    if (viewMode === "enhanced") {
      const originalPreview = truncatePromptPreview(value)
      const fallbackCue = showEnhancedFallbackCue(viewMode, displayedEntry, foregroundStreaming)
      const showNegative = shouldShowEnhancedNegative(
        supportsNegative || Boolean(done?.supports_negative),
        displayedEntry,
        receivedNegativeDelta,
      )
      return (
        <div
          className={`prompt-field prompt-accordion-enhanced ${framed ? "framed" : ""} ${foregroundStreaming ? "rewriting" : ""}`}
          onKeyDownCapture={onPromptKeyDownCapture}
        >
          <div className="prompt-accordion-bar prompt-accordion-top canvas-control">
            <button
              type="button"
              className="prompt-accordion-toggle canvas-control"
              disabled={foregroundStreaming}
              aria-expanded={false}
              aria-label={`Show original ${label}`}
              title={
                foregroundStreaming
                  ? "Wait for enhancement to finish or click Stop"
                  : value.trim()
                    ? `Show original: ${value.trim()}`
                    : "Show original prompt"
              }
              onMouseDown={(event) => event.preventDefault()}
              onClick={openOriginalView}
            >
              <Icon name="forward" />
              <span className="prompt-accordion-label">Original</span>
              {originalPreview ? (
                <span className="prompt-accordion-preview">· “{originalPreview}”</span>
              ) : (
                <span className="prompt-accordion-preview muted">· Empty</span>
              )}
            </button>
            {!empty && <CopyPromptButton text={value} label={`original ${label}`} />}
          </div>
          {children({
            editorKey: `enhanced:${modelKey}:${draftScope}`,
            value: displayedEnhancedPrompt,
            label: `Enhanced ${label}`,
            placeholder: foregroundStreaming ? "Enhancing…" : undefined,
            onUserDraft: onEnhancedPromptDraft,
            onUserSave: onEnhancedSave,
            onUserSubmit,
            onCompositionChange,
          })}
          {fallbackCue && (
            <div className="prompt-fallback-cue" role="status">
              Empty — the Original runs on Render
            </div>
          )}
          {!foregroundStreaming && !fallbackCue && stale && (
            <div className="prompt-stale-cue canvas-control" role="status">
              <Icon name="warning" />
              <span>Written for an earlier Original or other pictures, so the Original runs.</span>
              <button
                type="button"
                className="prompt-rewrite-btn canvas-control"
                disabled={!basis}
                aria-label={`Keep enhanced ${label} as it reads`}
                title="Send this Enhanced prompt as it reads"
                onMouseDown={(event) => event.preventDefault()}
                onClick={keepStale}
              >
                Keep
              </button>
            </div>
          )}
          {showNegative && (
            <div className="prompt-negative-wrap canvas-control">
              <label className="prompt-negative-label" htmlFor={negativeInputId}>
                Negative prompt
              </label>
              <textarea
                id={negativeInputId}
                className="prompt-negative-input canvas-control"
                rows={2}
                aria-label={`Enhanced negative prompt for ${label}`}
                placeholder={foregroundStreaming ? "Generating negative prompt…" : undefined}
                value={displayedEnhancedNegative}
                onChange={(event) => onEnhancedNegativeDraft(event.target.value)}
                onBlur={onEnhancedSave}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && (event.metaKey || event.ctrlKey) && onUserSubmit) {
                    event.preventDefault()
                    event.stopPropagation()
                    onUserSubmit()
                  }
                }}
              />
            </div>
          )}
          <div className="prompt-rewrite-bar canvas-control" role="group" aria-label={`Enhanced ${label} controls`}>
            {foregroundStreaming ? (
              <button
                type="button"
                className="prompt-rewrite-btn stopping canvas-control"
                aria-label={`Stop enhancing ${label}`}
                title="Stop enhancing"
                onMouseDown={(event) => event.preventDefault()}
                onClick={stopRewrite}
              >
                <Icon name="stop" />
                Stop
              </button>
            ) : (
              <>
                {eligible && (
                  <EnhancerChoice
                    native={nativeRewriter}
                    choice={choice}
                    onSelectAuto={selectAutoEnhancer}
                    onSelectQwen4={selectQwen4Enhancer}
                    onSelectOff={selectOffEnhancer}
                  />
                )}
                {eligible && choice.mode !== "off" && (
                  <button
                    type="button"
                    className="prompt-rewrite-btn canvas-control"
                    disabled={empty || !store.projectId}
                    aria-label={`Regenerate enhanced ${label} from original`}
                    title={empty ? "Write an original prompt first to regenerate" : `Regenerate from the Original with ${enhancerLabel} (Cmd/Ctrl+Shift+E)`}
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={() => void startAccordionRewrite({ force: true })}
                  >
                    <Icon name="orbit" />
                    Regenerate
                  </button>
                )}
              </>
            )}
            <button
              type="button"
              className="prompt-rewrite-btn prompt-clear-btn canvas-control"
              aria-label={`Clear enhanced ${label}`}
              title="Clear enhanced prompt for this model and use original"
              onMouseDown={(event) => event.preventDefault()}
              onClick={clearEnhanced}
            >
              <Icon name="trash" />
              Clear
            </button>
            {foregroundStreaming && (
              <span className="prompt-rewrite-status" role="status">
                Enhancing…
              </span>
            )}
            {!foregroundStreaming && prepStatus === "failed" && lastError && (
              <span className="prompt-prep-failure canvas-control" role="alert">
                <span className="prompt-prep-pill failed" title={formatVlmError(lastError)}>
                  <Icon name="warning" />
                  <span className="prompt-prep-pill-text">{formatVlmError(lastError)}</span>
                </span>
                <button
                  type="button"
                  className="prompt-rewrite-btn canvas-control"
                  disabled={empty || !store.projectId}
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={() => void startAccordionRewrite({ force: true })}
                >
                  Retry
                </button>
                <button
                  type="button"
                  className="prompt-rewrite-btn canvas-control"
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={renderOriginal}
                >
                  Render Original
                </button>
              </span>
            )}
            {!foregroundStreaming && done && done.warnings.length > 0 && (
              <span className="prompt-rewrite-warn" role="status" title={done.warnings.join("\n")}>
                <Icon name="warning" />
                {done.warnings.join(" ")}
              </span>
            )}
            {!foregroundStreaming && picturesRead(done, readyEnhancerLabel) && (
              <span className="prompt-rewrite-status" role="status">
                {picturesRead(done, readyEnhancerLabel)}
              </span>
            )}
            {!foregroundStreaming && displayedEnhancedPrompt.trim() && (
              <CopyPromptButton
                text={displayedEnhancedPrompt}
                label={`enhanced ${label}`}
                className="prompt-copy-bar-end"
              />
            )}
          </div>
        </div>
      )
    }

    // Unified Original view (States 1 & 3): keeping a single JSX tree guarantees `<MentionText>` never
    // unmounts/remounts or loses caret/undo history when background speculative prep updates status.
    const enhancedPreview = truncatePromptPreview(enhancedPrompt)
    const hasNeg = hasEnhancedNegative(savedEntry)
    const showFailure = eligible && choice.mode !== "off" && !speculativePreparing && prepStatus === "failed" && lastError !== null
    const showDeferred = eligible && choice.mode !== "off" && !speculativePreparing && prepStatus === "deferred" && !hasFreshSavedForChoice
    const showReadyPill = eligible && choice.mode !== "off" && anyEnhanced && !speculativePreparing && !showFailure
    return (
      <div
        className={`prompt-field prompt-accordion-original ${framed ? "framed" : ""} ${!empty ? "has-copy-corner" : ""}`}
        onKeyDownCapture={onPromptKeyDownCapture}
      >
        {children({
          editorKey: `original:${draftScope}`,
          value,
          label,
          onUserDraft: onDraft,
          onUserSave: onSave,
          onUserSubmit,
          onCompositionChange,
        })}
        {!empty && <CopyPromptButton text={value} label={`original ${label}`} className="prompt-copy-corner" />}
        {eligible && (
          <div
            className="prompt-accordion-bar prompt-accordion-bottom prompt-auto-bar canvas-control"
            role="group"
            aria-label={`${label} enhancer controls`}
          >
            <div className="prompt-auto-status">
              {choice.mode === "off" ? (
                <span className="prompt-prep-pill raw" role="status" data-prep-status="off">
                  Raw (Off)
                </span>
              ) : speculativePreparing ? (
                <span className="prompt-prep-pill preparing" role="status" data-prep-status="preparing">
                  <span className="prompt-prep-spinner" aria-hidden="true" />
                  Preparing with {enhancerLabel}…
                </span>
              ) : showFailure ? (
                <span className="prompt-prep-failure" role="alert" data-prep-status="failed">
                  <span className="prompt-prep-pill failed" title={formatVlmError(lastError)}>
                    <Icon name="warning" />
                    <span className="prompt-prep-pill-text">{formatVlmError(lastError)}</span>
                  </span>
                  <button
                    type="button"
                    className="prompt-rewrite-btn canvas-control"
                    disabled={empty || !store.projectId}
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={() => void startAccordionRewrite({ force: true })}
                  >
                    Retry
                  </button>
                  <button
                    type="button"
                    className="prompt-rewrite-btn canvas-control"
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={renderOriginal}
                  >
                    Render Original
                  </button>
                </span>
              ) : showDeferred ? (
                <span className="prompt-prep-pill deferred" role="status" data-prep-status="deferred">
                  Will enhance on Render · {enhancerLabel}
                </span>
              ) : showReadyPill ? (
                <button
                  type="button"
                  className="prompt-accordion-toggle canvas-control"
                  aria-expanded={false}
                  aria-label={`Inspect enhanced ${label}`}
                  data-prep-status={stale ? "stale" : "ready"}
                  title={`Inspect or edit the enhanced prompt${enhancedPrompt.trim() ? `: ${enhancedPrompt.trim()}` : ""}`}
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={openEnhancedView}
                >
                  <Icon name="forward" />
                  <span className={`prompt-active-badge ${stale ? "inactive stale" : "ready"}`}>
                    {stale ? "Stale" : `Enhanced · ${readyEnhancerLabel}`}
                  </span>
                  {enhancedPreview && <span className="prompt-accordion-preview">· “{enhancedPreview}”</span>}
                  {hasNeg && (
                    <span className="prompt-neg-tag" title="Includes enhanced negative prompt">
                      · +neg
                    </span>
                  )}
                </button>
              ) : null}
            </div>
            <span className="prompt-accordion-actions">
              {showReadyPill && enhancedPrompt.trim() && (
                <CopyPromptButton text={enhancedPrompt} label={`enhanced ${label}`} />
              )}
              <EnhancerChoice
                native={nativeRewriter}
                choice={choice}
                onSelectAuto={selectAutoEnhancer}
                onSelectQwen4={selectQwen4Enhancer}
                onSelectOff={selectOffEnhancer}
              />
              {choice.mode !== "off" && !speculativePreparing && (
                <button
                  type="button"
                  className="prompt-rewrite-btn canvas-control"
                  disabled={empty || !store.projectId}
                  aria-label={anyEnhanced ? `Regenerate enhanced ${label}` : `Expand ${label}`}
                  title={
                    empty
                      ? "Write a prompt first to enhance it"
                      : `${anyEnhanced ? "Regenerate" : "Expand"} with ${enhancerLabel} (Cmd/Ctrl+Shift+E)`
                  }
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={(event) => {
                    event.stopPropagation()
                    void startAccordionRewrite({ force: anyEnhanced })
                  }}
                >
                  <Icon name={anyEnhanced ? "orbit" : "touch"} />
                  {anyEnhanced ? "Regenerate" : "Expand"}
                </button>
              )}
              {anyEnhanced && choice.mode !== "off" && !speculativePreparing && (
                <button
                  type="button"
                  className="prompt-rewrite-btn prompt-clear-btn canvas-control"
                  aria-label={`Clear enhanced ${label}`}
                  title="Clear enhanced prompt for this model"
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={(event) => {
                    event.stopPropagation()
                    clearEnhanced()
                  }}
                >
                  Clear
                </button>
              )}
            </span>
          </div>
        )}
      </div>
    )
  }

  // Non-primary sub-fields (e.g. beats.N.description): legacy inline Rewrite + Revert behavior.
  return (
    <div
      className={`prompt-field ${framed ? "framed" : ""} ${foregroundStreaming ? "rewriting" : ""}`}
      onKeyDownCapture={onPromptKeyDownCapture}
    >
      {children({
        editorKey: `inline:${draftScope}`,
        value,
        label,
        onUserDraft: onInlineUserDraft,
        onUserSave: onSave,
        onUserSubmit,
        onCompositionChange,
      })}
      <div className="prompt-rewrite-bar canvas-control" role="group" aria-label={`${label} enhancer controls`}>
        {foregroundStreaming ? (
          <button
            type="button"
            className="prompt-rewrite-btn stopping canvas-control"
            aria-label={`Stop enhancing ${label}`}
            title="Stop enhancing"
            onMouseDown={(event) => event.preventDefault()}
            onClick={stopRewrite}
          >
            <Icon name="stop" />
            Stop
          </button>
        ) : (
          <button
            type="button"
            className="prompt-rewrite-btn canvas-control"
            disabled={empty || !store.projectId || choice.mode === "off"}
            aria-label={`Expand ${label}`}
            title={
              empty
                ? "Write a draft prompt first to expand it"
                : choice.mode === "off"
                  ? "Enhancer is Off (Raw)"
                  : `Expand prompt with ${enhancerLabel}`
            }
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => void startInlineRewrite()}
          >
            <Icon name="touch" />
            Expand prompt
          </button>
        )}
        {!foregroundStreaming && preRewrite !== null && (
          <button
            type="button"
            className="prompt-rewrite-btn prompt-revert canvas-control"
            aria-label={`Revert ${label}`}
            title="Restore prompt before expanding"
            onMouseDown={(event) => event.preventDefault()}
            onClick={revertRewrite}
          >
            <Icon name="undo" />
            Revert
          </button>
        )}
        {foregroundStreaming && (
          <span className="prompt-rewrite-status" role="status">
            Enhancing…
          </span>
        )}
        {!foregroundStreaming && done && done.warnings.length > 0 && (
          <span className="prompt-rewrite-warn" role="status" title={done.warnings.join("\n")}>
            <Icon name="warning" />
            {done.warnings.join(" ")}
          </span>
        )}
        {!foregroundStreaming && !empty && (
          <CopyPromptButton text={value} label={label} className="prompt-copy-bar-end" />
        )}
      </div>
    </div>
  )
}
