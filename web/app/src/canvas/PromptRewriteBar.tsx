import { type KeyboardEvent, type ReactNode, useEffect, useId, useRef, useSyncExternalStore } from "react"
import type { ToolRewriter } from "../api/calcifer"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { isAutoTool } from "./autoRoute"
import type { CanvasStore, NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { CopyPromptButton } from "./CopyPromptButton"
import { fieldsOf, fullRows, shapeNear } from "./controls"
import { parseEditFrame } from "./cropMath"
import {
  getEnhancedEntry,
  hasAnyEnhanced,
  hasEnhancedNegative,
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
  activeRewriterOverride,
  DEFAULT_REWRITER_LABEL,
  enhancedModelKey,
  inferAspectRatioForRewrite,
  inferModelForRewrite,
  type RewriteDoneEvent,
  type RewritePromptRequest,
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

export interface PromptEditorHooks {
  editorKey: string
  value: string
  label: string
  placeholder?: string
  onUserDraft: (next: string) => void
  onUserSave: () => void
  onUserSubmit: (() => void) | undefined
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

/** The enhancer a box's Enhance runs: Qwen-4, or its tool's official one (the box's `rewriter`). Shown only when the tool has one. */
function EnhancerChoice({ name, native, official }: { name: string; native: ToolRewriter; official: boolean }) {
  const store = useCanvasStore()
  return (
    <span className="prompt-enhancer-choice" role="group" aria-label="Prompt enhancer">
      <button
        type="button"
        className={`prompt-rewrite-btn canvas-control ${official ? "" : "selected"}`}
        aria-pressed={!official}
        title="Enhance with Qwen-4"
        onMouseDown={(event) => event.preventDefault()}
        onClick={() => store.putOn(name, { rewriter: null })}
      >
        {DEFAULT_REWRITER_LABEL}
      </button>
      <button
        type="button"
        className={`prompt-rewrite-btn canvas-control ${official ? "selected" : ""}`}
        aria-pressed={official}
        title={`Enhance with the model's own enhancer: ${native.description ?? native.label}`}
        onMouseDown={(event) => event.preventDefault()}
        onClick={() => store.putOn(name, { rewriter: native.id })}
      >
        {native.label}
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
 * Wraps a prompt field with the Live Prompt Rewriter:
 * - For the primary prompt field (`isPrimary`), renders a single-box Original <-> Enhanced accordion
 *   backed by `fields.enhanced[modelKey]` (positive + optional negative prompt), never overwriting Original.
 *   What the box shows is what Render sends: the open side is saved (`active`), and a draft written for another Original or
 *   other references is stale, said so, and never sent.
 * - For sub-fields (e.g. MiniMax-H3 `beats.N.description`), keeps the quiet inline Rewrite + Revert bar.
 * Never rewrites on Render.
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

  const projectId = store.projectId ?? ""
  const nodeId = store.idOf(name) ?? name
  const activeDraftId = store.activeDraftIdOf(name)
  const draftScope = activeDraftId ?? "live"
  const modelsField = store.valueOf(name, "models")
  const tools = useSignal(store.tools)
  const activeTool = view.asset?.tool ? tools.get(view.asset.tool) : undefined
  const nativeRewriter = activeTool?.native_rewriter ?? null
  const activeRewriter = activeRewriterOverride(store.valueOf(name, "rewriter"), activeTool)
  const enhancerLabel = activeRewriter?.label ?? DEFAULT_REWRITER_LABEL
  const autoTool = isAutoTool(view.asset?.tool)
  const modelKey = isPrimary && !autoTool ? (enhancedModelKey(view.asset?.tool, modelsField) ?? "") : ""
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

  const streaming = accordionEnabled
    ? matchingAccordion?.status === "rewriting"
    : matchingInline?.status === "rewriting"
  const viewMode: PromptViewMode = accordionEnabled ? promptViewMode(savedEntry, streaming) : "original"
  const streamPreview =
    streaming && matchingAccordion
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
    return {
      readValue: (field) => {
        const current = resolveTargetName(store, nodeId, name)
        if (!current) return undefined
        if (targetDraftId && !isTargetLive(current)) {
          return readFieldValueFromRecord(store.draftTakeById(current, targetDraftId)?.fields, field)
        }
        return store.valueOf(current, field)
      },
      readBasis: () => {
        const current = resolveTargetName(store, nodeId, name)
        return current && isTargetLive(current) ? store.get(current)?.asset?.basis : undefined
      },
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

  const buildRewriteRequest = (inputPrompt: string): RewritePromptRequest => {
    const tools = store.tools.get()
    const fields = view.asset ? fieldsOf(view.asset, tools) : []
    const shapeField = fields.find((field) => field.type === "shape")?.field
    const values = valuesOf(view)
    const model = inferModelForRewrite(store.valueOf(name, "models"), view.asset?.chosen)
    const aspectRatio = inferAspectRatioForRewrite(values, shapeField)
    const rewriter = activeRewriterOverride(
      store.valueOf(name, "rewriter"),
      view.asset?.tool ? tools.get(view.asset.tool) : undefined,
    )
    return {
      asset: store.servedName(name),
      ...(view.asset?.tool ? { tool: view.asset.tool } : {}),
      ...(model ? { model } : {}),
      field: place,
      prompt: inputPrompt,
      mode: "auto",
      ...(aspectRatio ? { aspect_ratio: aspectRatio } : {}),
      include_images: true,
      ...(rewriter ? { rewriter: rewriter.id } : {}),
    }
  }

  const stopRewrite = () => {
    if (!projectId) return
    rewriteStore.stopRewrite(projectId, nodeId, place, createTargetAdapter(activeDraftId), activeDraftId)
  }

  const startAccordionRewrite = async () => {
    if (streaming || !accordionEnabled) return
    if (!projectId || !value.trim()) return

    const targetDraftId = activeDraftId ?? store.ensureDraftForLive(name)?.id ?? null
    const request = buildRewriteRequest(value)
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
    })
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

  /** Keeps a stale draft as it reads: it's stamped with the box's Original and references now, so it runs again. */
  const keepStale = () => {
    if (!basis) return
    void store.setField(name, "enhanced", withEnhancedEntry(store.valueOf(name, "enhanced"), modelKey, { basis }))
  }

  const onEnhancedPromptDraft = (next: string) => {
    let streamedNeg: string | undefined
    if (streaming && projectId) {
      streamedNeg = rewriteStore.cancelForManualEdit(projectId, nodeId, place, activeDraftId)?.streamNegative || undefined
    }
    const nextMap = withEnhancedEntry(store.valueOf(name, "enhanced"), modelKey, {
      prompt: next,
      ...(streamedNeg !== undefined ? { negative_prompt: streamedNeg } : {}),
    })
    store.setDraft(name, "enhanced", nextMap)
  }

  const onEnhancedNegativeDraft = (next: string) => {
    let streamedPos: string | undefined
    if (streaming && projectId) {
      streamedPos = rewriteStore.cancelForManualEdit(projectId, nodeId, place, activeDraftId)?.streamPrompt
    }
    const nextMap = withEnhancedEntry(store.valueOf(name, "enhanced"), modelKey, {
      ...(streamedPos !== undefined ? { prompt: streamedPos } : {}),
      negative_prompt: next,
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
    if (streaming || !store.projectId || !value.trim()) return
    event.preventDefault()
    event.stopPropagation()
    if (accordionEnabled) {
      void startAccordionRewrite()
    } else if (!autoTool) {
      void startInlineRewrite()
    }
  }

  // Legacy inline rewrite for non-primary sub-fields (e.g. MiniMax-H3 `beats.N.description`).
  const startInlineRewrite = async () => {
    if (streaming) return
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
  const displayedEnhancedPrompt = streaming && streamPreview !== null ? streamPreview.prompt : enhancedPrompt
  const displayedEnhancedNegative = streaming && streamPreview !== null ? streamPreview.negative_prompt : enhancedNegative
  const displayedEntry =
    streaming && streamPreview !== null
      ? {
          prompt: streamPreview.prompt,
          ...(streamPreview.negative_prompt ? { negative_prompt: streamPreview.negative_prompt } : {}),
        }
      : savedEntry

  if (autoTool) {
    return (
      <div className={`prompt-field ${framed ? "framed" : ""} ${!empty ? "has-copy-corner" : ""}`}>
        {children({
          editorKey: `original:${draftScope}`,
          value,
          label,
          onUserDraft: onDraft,
          onUserSave: onSave,
          onUserSubmit,
        })}
        {!empty && <CopyPromptButton text={value} label={label} className="prompt-copy-corner" />}
      </div>
    )
  }

  if (accordionEnabled) {
    // State 2: Viewing Enhanced (positive + optional negative), Original collapsed at top.
    if (viewMode === "enhanced") {
      const originalPreview = truncatePromptPreview(value)
      const fallbackCue = showEnhancedFallbackCue(viewMode, displayedEntry, streaming)
      const showNegative = shouldShowEnhancedNegative(
        supportsNegative || Boolean(done?.supports_negative),
        displayedEntry,
        receivedNegativeDelta,
      )
      return (
        <div
          className={`prompt-field prompt-accordion-enhanced ${framed ? "framed" : ""} ${streaming ? "rewriting" : ""}`}
          onKeyDownCapture={onPromptKeyDownCapture}
        >
          <div className="prompt-accordion-bar prompt-accordion-top canvas-control">
            <button
              type="button"
              className="prompt-accordion-toggle canvas-control"
              disabled={streaming}
              aria-expanded={false}
              aria-label={`Show original ${label}`}
              title={
                streaming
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
            placeholder: streaming ? "Enhancing…" : undefined,
            onUserDraft: onEnhancedPromptDraft,
            onUserSave: onEnhancedSave,
            onUserSubmit,
          })}
          {fallbackCue && (
            <div className="prompt-fallback-cue" role="status">
              Empty — the Original runs on Render
            </div>
          )}
          {!streaming && !fallbackCue && stale && (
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
                placeholder={streaming ? "Generating negative prompt…" : undefined}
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
            {streaming ? (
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
                {nativeRewriter && <EnhancerChoice name={name} native={nativeRewriter} official={Boolean(activeRewriter)} />}
                <button
                  type="button"
                  className="prompt-rewrite-btn canvas-control"
                  disabled={empty || !store.projectId}
                  aria-label={`Regenerate enhanced ${label} from original`}
                  title={empty ? "Write an original prompt first to regenerate" : `Regenerate from the Original with ${enhancerLabel} (Cmd/Ctrl+Shift+E)`}
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={() => void startAccordionRewrite()}
                >
                  <Icon name="orbit" />
                  Regenerate
                </button>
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
            {streaming && (
              <span className="prompt-rewrite-status" role="status">
                Enhancing…
              </span>
            )}
            {!streaming && done && done.warnings.length > 0 && (
              <span className="prompt-rewrite-warn" role="status" title={done.warnings.join("\n")}>
                <Icon name="warning" />
                {done.warnings.join(" ")}
              </span>
            )}
            {!streaming && picturesRead(done, done?.rewriter_label ?? enhancerLabel) && (
              <span className="prompt-rewrite-status" role="status">
                {picturesRead(done, done?.rewriter_label ?? enhancerLabel)}
              </span>
            )}
            {!streaming && displayedEnhancedPrompt.trim() && (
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

    // State 3: Viewing Original while an Enhanced entry exists for this modelKey.
    if (anyEnhanced) {
      const enhancedPreview = truncatePromptPreview(enhancedPrompt)
      const hasNeg = hasEnhancedNegative(savedEntry)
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
          })}
          {!empty && <CopyPromptButton text={value} label={`original ${label}`} className="prompt-copy-corner" />}
          <div className="prompt-accordion-bar prompt-accordion-bottom canvas-control">
            <button
              type="button"
              className="prompt-accordion-toggle canvas-control"
              aria-expanded={false}
              aria-label={`Show enhanced ${label}`}
              title={`Show the enhanced prompt; Render then sends it${enhancedPrompt.trim() ? `: ${enhancedPrompt.trim()}` : ""}`}
              onMouseDown={(event) => event.preventDefault()}
              onClick={openEnhancedView}
            >
              <Icon name="forward" />
              <span className={`prompt-active-badge inactive ${stale ? "stale" : ""}`}>{stale ? "Enhanced · stale" : "Enhanced"}</span>
              {enhancedPreview && <span className="prompt-accordion-preview">· “{enhancedPreview}”</span>}
              {hasNeg && (
                <span className="prompt-neg-tag" title="Includes enhanced negative prompt">
                  · +neg
                </span>
              )}
            </button>
            <span className="prompt-accordion-actions">
              {streaming ? (
                <>
                  <button
                    type="button"
                    className="prompt-rewrite-btn stopping canvas-control"
                    aria-label={`Stop enhancing ${label}`}
                    title="Stop enhancing"
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={(event) => {
                      event.stopPropagation()
                      stopRewrite()
                    }}
                  >
                    <Icon name="stop" />
                    Stop
                  </button>
                  <span className="prompt-rewrite-status" role="status">
                    Enhancing…
                  </span>
                </>
              ) : (
                <>
                  {enhancedPrompt.trim() && (
                    <CopyPromptButton text={enhancedPrompt} label={`enhanced ${label}`} />
                  )}
                  {nativeRewriter && <EnhancerChoice name={name} native={nativeRewriter} official={Boolean(activeRewriter)} />}
                  <button
                    type="button"
                    className="prompt-rewrite-btn canvas-control"
                    disabled={empty || !store.projectId}
                    aria-label={`Regenerate enhanced ${label}`}
                    title={empty ? "Write an original prompt first to regenerate" : `Regenerate from the Original with ${enhancerLabel} (Cmd/Ctrl+Shift+E)`}
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={(event) => {
                      event.stopPropagation()
                      void startAccordionRewrite()
                    }}
                  >
                    Regenerate
                  </button>
                  <button
                    type="button"
                    className="prompt-rewrite-btn prompt-clear-btn canvas-control"
                    aria-label={`Clear enhanced ${label}`}
                    title="Clear enhanced prompt for this model so original runs"
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={(event) => {
                      event.stopPropagation()
                      clearEnhanced()
                    }}
                  >
                    Clear
                  </button>
                </>
              )}
            </span>
          </div>
        </div>
      )
    }

    // State 1: No Enhanced entry for this modelKey yet — normal single Original editor + [Rewrite] + subtle cue.
    return (
      <div
        className={`prompt-field ${framed ? "framed" : ""} ${streaming ? "rewriting" : ""}`}
        onKeyDownCapture={onPromptKeyDownCapture}
      >
        {children({
          editorKey: `original:${draftScope}`,
          value,
          label,
          onUserDraft: onDraft,
          onUserSave: onSave,
          onUserSubmit,
        })}
        <div className="prompt-rewrite-bar canvas-control" role="group" aria-label={`${label} enhancer controls`}>
          {streaming ? (
            <>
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
              <span className="prompt-rewrite-status" role="status">
                Enhancing…
              </span>
            </>
          ) : (
            <>
              {nativeRewriter && <EnhancerChoice name={name} native={nativeRewriter} official={Boolean(activeRewriter)} />}
              <button
                type="button"
                className="prompt-rewrite-btn canvas-control"
                disabled={streaming || empty || !store.projectId}
                aria-label={`Expand ${label}`}
                title={empty ? "Write a draft prompt first to expand it" : `Expand prompt with ${enhancerLabel} (Cmd/Ctrl+Shift+E)`}
                onMouseDown={(event) => event.preventDefault()}
                onClick={() => void startAccordionRewrite()}
              >
                <Icon name="touch" />
                Expand prompt
              </button>
              {!empty && (
                <CopyPromptButton text={value} label={label} className="prompt-copy-bar-end" />
              )}
            </>
          )}
        </div>
      </div>
    )
  }

  // Non-primary sub-fields (e.g. beats.N.description): legacy inline Rewrite + Revert behavior.
  return (
    <div
      className={`prompt-field ${framed ? "framed" : ""} ${streaming ? "rewriting" : ""}`}
      onKeyDownCapture={onPromptKeyDownCapture}
    >
      {children({
        editorKey: `inline:${draftScope}`,
        value,
        label,
        onUserDraft: onInlineUserDraft,
        onUserSave: onSave,
        onUserSubmit,
      })}
      <div className="prompt-rewrite-bar canvas-control" role="group" aria-label={`${label} enhancer controls`}>
        {streaming ? (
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
            disabled={empty || !store.projectId}
            aria-label={`Expand ${label}`}
            title={
            empty
              ? "Write a draft prompt first to expand it"
              : activeRewriter
                ? `Expand prompt with ${activeRewriter.label}`
                : "Expand prompt for this tool"
          }
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => void startInlineRewrite()}
          >
            <Icon name="touch" />
            Expand prompt
          </button>
        )}
        {!streaming && preRewrite !== null && (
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
        {streaming && (
          <span className="prompt-rewrite-status" role="status">
            Enhancing…
          </span>
        )}
        {!streaming && done && done.warnings.length > 0 && (
          <span className="prompt-rewrite-warn" role="status" title={done.warnings.join("\n")}>
            <Icon name="warning" />
            {done.warnings.join(" ")}
          </span>
        )}
        {!streaming && !empty && (
          <CopyPromptButton text={value} label={label} className="prompt-copy-bar-end" />
        )}
      </div>
    </div>
  )
}
