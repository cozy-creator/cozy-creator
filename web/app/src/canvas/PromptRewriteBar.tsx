import { type FocusEvent, type KeyboardEvent, type ReactNode, useEffect, useId, useRef, useState } from "react"
import { ApiError } from "../api/client"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import { isAutoTool } from "./autoRoute"
import type { ElementView } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { fieldsOf } from "./controls"
import {
  getEnhancedEntry,
  hasActiveEnhanced,
  hasAnyEnhanced,
  hasEnhancedNegative,
  initialPromptViewMode,
  isRewriteShortcut,
  type PromptViewMode,
  shouldResetToOriginal,
  shouldShowEnhancedNegative,
  showEnhancedFallbackCue,
  showUsingOriginalHint,
  truncatePromptPreview,
  withEnhancedEntry,
  withFinalEnhancedEntry,
  withoutEnhancedEntry,
} from "./enhancedPrompts"
import {
  enhancedModelKey,
  formatVlmError,
  inferAspectRatioForRewrite,
  inferModelForRewrite,
  type RewriteDoneEvent,
  type RewritePromptRequest,
} from "./rewrite"
import { valuesOf } from "./shown"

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
  view: ElementView
  value: string
  framed?: boolean
  /** True only for the primary prompt field (`place === mainField`). Sub-fields keep inline Rewrite. */
  isPrimary?: boolean
  /** Whether the active tool declares `negative_prompt`. */
  supportsNegative?: boolean
  onDraft: (next: string) => void
  onSave: () => void
  onSubmit?: () => void
  onInsertExample?: () => void
  children: (hooks: PromptEditorHooks) => ReactNode
}

/**
 * Wraps a prompt field with the Live Prompt Rewriter:
 * - For the primary prompt field (`isPrimary`), renders a single-box Original <-> Enhanced accordion
 *   backed by `fields.enhanced[modelKey]` (positive + optional negative prompt), never overwriting Original.
 * - For sub-fields (e.g. MiniMax-H3 `beats.N.description`), keeps the quiet inline Rewrite + Revert bar.
 * Never rewrites silently on Render.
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
  onInsertExample,
  children,
}: PromptRewriteFieldProps) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const negativeInputId = useId()

  const modelsField = store.valueOf(name, "models")
  const autoTool = isAutoTool(view.asset?.tool)
  const modelKey = isPrimary && !autoTool ? (enhancedModelKey(view.asset?.tool, modelsField) ?? "") : ""
  const accordionEnabled = Boolean(isPrimary && modelKey)
  const enhancedRaw = accordionEnabled ? store.valueOf(name, "enhanced") : undefined
  const savedEntry = accordionEnabled ? getEnhancedEntry(enhancedRaw, modelKey) : undefined
  const activeEnhanced = hasActiveEnhanced(savedEntry)
  const anyEnhanced = hasAnyEnhanced(savedEntry)
  const enhancedPrompt = savedEntry?.prompt ?? ""
  const enhancedNegative = savedEntry?.negative_prompt ?? ""

  const [viewMode, setViewMode] = useState<PromptViewMode>(() =>
    accordionEnabled ? initialPromptViewMode(savedEntry) : "original",
  )
  const [streaming, setStreaming] = useState(false)
  const [streamPreview, setStreamPreview] = useState<{ prompt: string; negative_prompt: string } | null>(null)
  const [enhancedFocused, setEnhancedFocused] = useState(false)
  const [receivedNegativeDelta, setReceivedNegativeDelta] = useState(false)
  const [preRewrite, setPreRewrite] = useState<string | null>(null)
  const [done, setDone] = useState<RewriteDoneEvent | null>(null)
  const [error, setError] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const requestIdRef = useRef(0)
  const receivedDeltaRef = useRef(false)
  const streamPreviewRef = useRef<{ prompt: string; negative_prompt: string } | null>(null)
  const mountedRef = useRef(true)
  const boundRef = useRef({ onDraft, onSave })
  boundRef.current = { onDraft, onSave }

  const updateStreamPreview = (next: { prompt: string; negative_prompt: string } | null) => {
    streamPreviewRef.current = next
    setStreamPreview(next)
  }

  const rendering = Boolean(view.asset?.making?.length || view.queued || view.asked !== undefined)
  const prevRendering = useRef(rendering)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      requestIdRef.current++
      receivedDeltaRef.current = false
      streamPreviewRef.current = null
      abortRef.current?.abort()
      abortRef.current = null
    }
  }, [])

  // Reset transient stream state and sync accordion view mode whenever the target asset, field, or active model changes.
  useEffect(() => {
    requestIdRef.current++
    receivedDeltaRef.current = false
    streamPreviewRef.current = null
    abortRef.current?.abort()
    abortRef.current = null
    setStreaming(false)
    setStreamPreview(null)
    setEnhancedFocused(false)
    setReceivedNegativeDelta(false)
    setPreRewrite(null)
    setDone(null)
    setError(null)
    if (accordionEnabled) {
      const currentEntry = getEnhancedEntry(store.valueOf(name, "enhanced"), modelKey)
      setViewMode(initialPromptViewMode(currentEntry))
    } else {
      setViewMode("original")
    }
  }, [name, place, modelKey, accordionEnabled, store])

  // Flip back to Original if Undo or a remote CRDT update deletes `enhanced[modelKey]` while viewing Enhanced.
  // Never yank focus away while the user is actively editing inside the Enhanced editor.
  useEffect(() => {
    if (shouldResetToOriginal(accordionEnabled, streaming, viewMode, savedEntry, enhancedFocused)) {
      setViewMode("original")
    }
  }, [accordionEnabled, streaming, viewMode, savedEntry, enhancedFocused])

  // Clear transient rewrite indicators once a render is committed from the Render button.
  useEffect(() => {
    const started = !prevRendering.current && rendering
    prevRendering.current = rendering
    if (!started) return
    if (abortRef.current) {
      requestIdRef.current++
      receivedDeltaRef.current = false
      streamPreviewRef.current = null
      abortRef.current.abort()
      abortRef.current = null
      setStreaming(false)
      setStreamPreview(null)
    }
    setPreRewrite(null)
    setDone(null)
  }, [rendering])

  const buildRewriteRequest = (inputPrompt: string, mode: "auto" | "polish"): RewritePromptRequest => {
    const tools = store.tools.get()
    const fields = view.asset ? fieldsOf(view.asset, tools) : []
    const shapeField = fields.find((field) => field.type === "shape")?.field
    const values = valuesOf(view)
    const model = inferModelForRewrite(store.valueOf(name, "models"), view.asset?.chosen)
    const aspectRatio = inferAspectRatioForRewrite(values, shapeField)
    return {
      asset: store.servedName(name),
      ...(view.asset?.tool ? { tool: view.asset.tool } : {}),
      ...(model ? { model } : {}),
      field: place,
      prompt: inputPrompt,
      mode,
      ...(aspectRatio ? { aspect_ratio: aspectRatio } : {}),
      include_images: true,
    }
  }

  const stopRewrite = () => {
    const received = receivedDeltaRef.current
    const partial = streamPreviewRef.current
    requestIdRef.current++
    receivedDeltaRef.current = false
    abortRef.current?.abort()
    abortRef.current = null
    setStreaming(false)
    updateStreamPreview(null)
    if (accordionEnabled) {
      if (received && partial && (partial.prompt.trim() || partial.negative_prompt.trim())) {
        const nextMap = withFinalEnhancedEntry(
          store.valueOf(name, "enhanced"),
          modelKey,
          partial.prompt.trim(),
          partial.negative_prompt.trim() || null,
        )
        void store.setField(name, "enhanced", nextMap)
      } else if (!hasAnyEnhanced(getEnhancedEntry(store.valueOf(name, "enhanced"), modelKey))) {
        setViewMode("original")
      }
    } else if (!received) {
      setPreRewrite(null)
    }
  }

  const startAccordionRewrite = async (source: "original" | "enhanced") => {
    if (streaming || !accordionEnabled) return
    const projectId = store.projectId
    const inputPrompt = source === "original" ? value : enhancedPrompt
    if (!projectId || !inputPrompt.trim()) return

    // Flush any pending typing step before starting the rewrite so CRDT Undo cleanly separates typing from Rewrite.
    if (source === "original") boundRef.current.onSave()
    else void store.save(name)

    const mode = source === "original" ? "auto" : "polish"
    const hadPriorEntry = hasAnyEnhanced(savedEntry)
    const targetKey = modelKey

    const reqId = ++requestIdRef.current
    receivedDeltaRef.current = false
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller

    setViewMode("enhanced")
    setStreaming(true)
    updateStreamPreview({ prompt: "", negative_prompt: "" })
    setReceivedNegativeDelta(false)
    setError(null)
    setDone(null)

    const req = buildRewriteRequest(inputPrompt, mode)
    let accumulatedPos = ""
    let accumulatedNeg = ""

    try {
      await client.rewritePromptStream(projectId, req, {
        signal: controller.signal,
        onDelta: (chunk) => {
          if (!mountedRef.current || controller.signal.aborted || requestIdRef.current !== reqId) return
          if (!chunk) return
          accumulatedPos += chunk
          receivedDeltaRef.current = true
          updateStreamPreview({ prompt: accumulatedPos, negative_prompt: accumulatedNeg })
        },
        onNegativeDelta: (chunk) => {
          if (!mountedRef.current || controller.signal.aborted || requestIdRef.current !== reqId) return
          if (!chunk) return
          accumulatedNeg += chunk
          receivedDeltaRef.current = true
          setReceivedNegativeDelta(true)
          updateStreamPreview({ prompt: accumulatedPos, negative_prompt: accumulatedNeg })
        },
        onDone: (result) => {
          if (!mountedRef.current || controller.signal.aborted || requestIdRef.current !== reqId) return
          const finalPrompt = (result.prompt ?? result.text ?? "").trim() || accumulatedPos.trim()
          const finalNeg =
            result.negative_prompt !== undefined ? (result.negative_prompt ?? "").trim() : accumulatedNeg.trim()
          if (!finalPrompt) {
            updateStreamPreview(null)
            setDone(null)
            setError("Rewriter returned an empty prompt.")
            if (!hadPriorEntry) setViewMode("original")
            return
          }
          receivedDeltaRef.current = true
          if (finalNeg) setReceivedNegativeDelta(true)
          const nextMap = withFinalEnhancedEntry(store.valueOf(name, "enhanced"), targetKey, finalPrompt, finalNeg)
          updateStreamPreview(null)
          void store.setField(name, "enhanced", nextMap)
          setDone(result)
        },
        onError: (err) => {
          if (!mountedRef.current || controller.signal.aborted || requestIdRef.current !== reqId) return
          updateStreamPreview(null)
          setError(formatVlmError(err))
          if (!hadPriorEntry) setViewMode("original")
        },
      })
    } catch (caught) {
      if (!mountedRef.current || requestIdRef.current !== reqId) return
      updateStreamPreview(null)
      if (caught instanceof DOMException && caught.name === "AbortError") {
        if (!hadPriorEntry) setViewMode("original")
      } else {
        const message =
          caught instanceof ApiError
            ? formatVlmError(caught.body)
            : caught instanceof Error
              ? caught.message
              : "Prompt rewrite failed."
        setError(message)
        if (!hadPriorEntry) setViewMode("original")
      }
    } finally {
      if (mountedRef.current && requestIdRef.current === reqId) {
        abortRef.current = null
        updateStreamPreview(null)
        setStreaming(false)
      }
    }
  }

  const clearEnhanced = () => {
    if (!accordionEnabled) return
    requestIdRef.current++
    receivedDeltaRef.current = false
    abortRef.current?.abort()
    abortRef.current = null
    setStreaming(false)
    updateStreamPreview(null)
    setEnhancedFocused(false)
    setReceivedNegativeDelta(false)
    setDone(null)
    setError(null)
    setViewMode("original")
    const next = withoutEnhancedEntry(store.valueOf(name, "enhanced"), modelKey)
    void store.setField(name, "enhanced", next)
  }

  const onEnhancedPromptDraft = (next: string) => {
    let streamedNeg: string | undefined
    if (abortRef.current) {
      streamedNeg = streamPreviewRef.current?.negative_prompt || undefined
      requestIdRef.current++
      receivedDeltaRef.current = false
      abortRef.current.abort()
      abortRef.current = null
      setStreaming(false)
      updateStreamPreview(null)
    }
    if (done !== null || error !== null) {
      setDone(null)
      setError(null)
    }
    const nextMap = withEnhancedEntry(store.valueOf(name, "enhanced"), modelKey, {
      prompt: next,
      ...(streamedNeg !== undefined ? { negative_prompt: streamedNeg } : {}),
    })
    store.setDraft(name, "enhanced", nextMap)
  }

  const onEnhancedNegativeDraft = (next: string) => {
    let streamedPos: string | undefined
    if (abortRef.current) {
      streamedPos = streamPreviewRef.current?.prompt
      requestIdRef.current++
      receivedDeltaRef.current = false
      abortRef.current.abort()
      abortRef.current = null
      setStreaming(false)
      updateStreamPreview(null)
    }
    if (done !== null || error !== null) {
      setDone(null)
      setError(null)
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

  const openOriginalView = () => {
    onEnhancedSave()
    setEnhancedFocused(false)
    setViewMode("original")
  }

  const openEnhancedView = () => {
    onSave()
    setViewMode("enhanced")
  }

  const onEnhancedFocus = () => {
    setEnhancedFocused(true)
  }

  const onEnhancedBlur = (event: FocusEvent<HTMLDivElement>) => {
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
      setEnhancedFocused(false)
    }
  }

  const onPromptKeyDownCapture = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!isRewriteShortcut(event)) return
    if (streaming || !store.projectId || !value.trim()) return
    event.preventDefault()
    event.stopPropagation()
    if (accordionEnabled) {
      void startAccordionRewrite("original")
    } else if (!autoTool) {
      void startInlineRewrite()
    }
  }

  const onOriginalAccordionDraft = (next: string) => {
    if (error !== null) setError(null)
    onDraft(next)
  }

  // Legacy inline rewrite for non-primary sub-fields (e.g. MiniMax-H3 `beats.N.description`).
  const startInlineRewrite = async () => {
    if (streaming) return
    const projectId = store.projectId
    const original = value
    if (!projectId || !original.trim()) return

    const reqId = ++requestIdRef.current
    receivedDeltaRef.current = false
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller

    setStreaming(true)
    setError(null)
    setDone(null)
    setPreRewrite(original)

    const req = buildRewriteRequest(original, "auto")
    let accumulated = ""

    try {
      await client.rewritePromptStream(projectId, req, {
        signal: controller.signal,
        onDelta: (chunk) => {
          if (!mountedRef.current || controller.signal.aborted || requestIdRef.current !== reqId) return
          if (!chunk) return
          accumulated += chunk
          receivedDeltaRef.current = true
          boundRef.current.onDraft(accumulated)
        },
        onDone: (result) => {
          if (!mountedRef.current || controller.signal.aborted || requestIdRef.current !== reqId) return
          const finalText = (result.prompt ?? result.text ?? "").trim() || accumulated.trim()
          if (!finalText) {
            if (!receivedDeltaRef.current) setPreRewrite(null)
            setDone(null)
            setError("Rewriter returned an empty prompt.")
            return
          }
          receivedDeltaRef.current = true
          boundRef.current.onDraft(finalText)
          boundRef.current.onSave()
          setDone(result)
        },
        onError: (err) => {
          if (!mountedRef.current || controller.signal.aborted || requestIdRef.current !== reqId) return
          setError(formatVlmError(err))
          if (!receivedDeltaRef.current) setPreRewrite(null)
        },
      })
    } catch (caught) {
      if (!mountedRef.current || requestIdRef.current !== reqId) return
      if (caught instanceof DOMException && caught.name === "AbortError") {
        if (!receivedDeltaRef.current) setPreRewrite(null)
      } else {
        const message =
          caught instanceof ApiError
            ? formatVlmError(caught.body)
            : caught instanceof Error
              ? caught.message
              : "Prompt rewrite failed."
        setError(message)
        if (!receivedDeltaRef.current) setPreRewrite(null)
      }
    } finally {
      if (mountedRef.current && requestIdRef.current === reqId) {
        abortRef.current = null
        setStreaming(false)
      }
    }
  }

  const revertRewrite = () => {
    if (preRewrite === null) return
    requestIdRef.current++
    receivedDeltaRef.current = false
    abortRef.current?.abort()
    abortRef.current = null
    const restore = preRewrite
    setStreaming(false)
    setPreRewrite(null)
    setDone(null)
    setError(null)
    boundRef.current.onDraft(restore)
    boundRef.current.onSave()
  }

  const onInlineUserDraft = (next: string) => {
    if (abortRef.current) {
      requestIdRef.current++
      receivedDeltaRef.current = false
      abortRef.current.abort()
      abortRef.current = null
      setStreaming(false)
    }
    if (preRewrite !== null || done !== null || error !== null) {
      receivedDeltaRef.current = false
      setPreRewrite(null)
      setDone(null)
      setError(null)
    }
    onDraft(next)
  }

  const onUserSubmit = onSubmit
    ? () => {
        if (abortRef.current) {
          requestIdRef.current++
          receivedDeltaRef.current = false
          abortRef.current.abort()
          abortRef.current = null
          setStreaming(false)
          updateStreamPreview(null)
        }
        receivedDeltaRef.current = false
        setPreRewrite(null)
        setDone(null)
        setError(null)
        onSubmit()
      }
    : undefined

  const empty = !value.trim()
  const profileLabel = done ? done.profile_label || done.profile : ""
  const displayedEnhancedPrompt = streaming && streamPreview !== null ? streamPreview.prompt : enhancedPrompt
  const displayedEnhancedNegative = streaming && streamPreview !== null ? streamPreview.negative_prompt : enhancedNegative
  const displayedEntry =
    streaming && streamPreview !== null
      ? {
          prompt: streamPreview.prompt,
          ...(streamPreview.negative_prompt ? { negative_prompt: streamPreview.negative_prompt } : {}),
        }
      : savedEntry
  const usingOriginalHint = accordionEnabled && showUsingOriginalHint(viewMode, savedEntry, value, streaming)

  if (autoTool) {
    return (
      <div className={`prompt-field ${framed ? "framed" : ""}`}>
        {children({
          editorKey: "original",
          value,
          label,
          onUserDraft: onOriginalAccordionDraft,
          onUserSave: onSave,
          onUserSubmit,
        })}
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
          onFocus={onEnhancedFocus}
          onBlur={onEnhancedBlur}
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
                  ? "Wait for rewrite to finish or click Stop"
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
          </div>
          {children({
            editorKey: `enhanced:${modelKey}`,
            value: displayedEnhancedPrompt,
            label: `Enhanced ${label}`,
            placeholder: streaming ? "Rewriting…" : "Enhanced prompt…",
            onUserDraft: onEnhancedPromptDraft,
            onUserSave: onEnhancedSave,
            onUserSubmit,
          })}
          {fallbackCue && (
            <div className="prompt-fallback-cue" role="status">
              Empty — Original prompt will run on Generate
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
                placeholder={
                  streaming
                    ? "Generating negative prompt…"
                    : "Things to avoid (e.g. blurry, watermark, distorted hands)"
                }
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
                aria-label={`Stop rewriting ${label}`}
                title="Stop rewriting"
                onMouseDown={(event) => event.preventDefault()}
                onClick={stopRewrite}
              >
                <Icon name="stop" />
                Stop
              </button>
            ) : (
              <>
                <button
                  type="button"
                  className="prompt-rewrite-btn canvas-control"
                  disabled={empty || !store.projectId}
                  aria-label={`Regenerate enhanced ${label} from original`}
                  title={
                    empty
                      ? "Write an original prompt first to regenerate"
                      : "Regenerate enhanced prompt from original (Cmd/Ctrl+Shift+E)"
                  }
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={() => void startAccordionRewrite("original")}
                >
                  <Icon name="orbit" />
                  Regenerate
                </button>
                <button
                  type="button"
                  className="prompt-rewrite-btn canvas-control"
                  disabled={!enhancedPrompt.trim() || !store.projectId}
                  aria-label={`Polish enhanced ${label}`}
                  title={
                    !enhancedPrompt.trim()
                      ? "Write or generate an enhanced prompt first"
                      : "Polish current enhanced prompt"
                  }
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={() => void startAccordionRewrite("enhanced")}
                >
                  <Icon name="touch" />
                  Polish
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
                Rewriting…
              </span>
            )}
            {!streaming && profileLabel && (
              <span className="prompt-rewrite-pill" title={done?.profile || profileLabel}>
                Rewritten with {profileLabel}
              </span>
            )}
            {!streaming && done && done.warnings.length > 0 && (
              <span className="prompt-rewrite-warn" role="status" title={done.warnings.join("\n")}>
                <Icon name="warning" />
                {done.warnings.join(" ")}
              </span>
            )}
            {!streaming && error && (
              <span className="prompt-rewrite-error" role="alert">
                <span>{error}</span>
                <button
                  type="button"
                  className="prompt-rewrite-dismiss canvas-control"
                  aria-label="Dismiss rewrite error"
                  title="Dismiss"
                  onClick={() => setError(null)}
                >
                  <Icon name="close" />
                </button>
              </span>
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
          className={`prompt-field prompt-accordion-original ${framed ? "framed" : ""}`}
          onKeyDownCapture={onPromptKeyDownCapture}
        >
          {children({
            editorKey: "original",
            value,
            label,
            onUserDraft: onOriginalAccordionDraft,
            onUserSave: onSave,
            onUserSubmit,
          })}
          {usingOriginalHint && (
            <div
              className="prompt-original-hint prompt-original-hint-block"
              role="status"
              title="Enhanced prompt is blank — the original prompt will run on Render"
            >
              Using original prompt
            </div>
          )}
          {((empty && onInsertExample) || error) && (
            <div className="prompt-rewrite-bar canvas-control" role="group" aria-label={`${label} rewrite controls`}>
              {empty && onInsertExample && (
                <button
                  type="button"
                  className="prompt-rewrite-btn prompt-example-btn canvas-control"
                  aria-label={`Insert example for ${label}`}
                  title="Insert an example prompt"
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={onInsertExample}
                >
                  Insert example
                </button>
              )}
              {error && (
                <span className="prompt-rewrite-error" role="alert">
                  <span>{error}</span>
                  <button
                    type="button"
                    className="prompt-rewrite-dismiss canvas-control"
                    aria-label="Dismiss rewrite error"
                    title="Dismiss"
                    onClick={() => setError(null)}
                  >
                    <Icon name="close" />
                  </button>
                </span>
              )}
            </div>
          )}
          <div className="prompt-accordion-bar prompt-accordion-bottom canvas-control">
            <button
              type="button"
              className="prompt-accordion-toggle canvas-control"
              aria-expanded={false}
              aria-label={`Show enhanced ${label}`}
              title={enhancedPrompt.trim() ? `Show enhanced: ${enhancedPrompt.trim()}` : "Show enhanced prompt"}
              onMouseDown={(event) => event.preventDefault()}
              onClick={openEnhancedView}
            >
              <Icon name="forward" />
              <span className={`prompt-active-badge ${activeEnhanced ? "" : "inactive"}`}>
                {activeEnhanced ? "Enhanced (active)" : "Enhanced"}
              </span>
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
                    aria-label={`Stop rewriting ${label}`}
                    title="Stop rewriting"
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
                    Rewriting…
                  </span>
                </>
              ) : (
                <>
                  <button
                    type="button"
                    className="prompt-rewrite-btn canvas-control"
                    disabled={empty || !store.projectId}
                    aria-label={`Regenerate enhanced ${label}`}
                    title={
                      empty
                        ? "Write an original prompt first to regenerate"
                        : "Regenerate enhanced prompt from original (Cmd/Ctrl+Shift+E)"
                    }
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={(event) => {
                      event.stopPropagation()
                      void startAccordionRewrite("original")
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
          editorKey: "original",
          value,
          label,
          onUserDraft: onOriginalAccordionDraft,
          onUserSave: onSave,
          onUserSubmit,
        })}
        <div className="prompt-rewrite-bar canvas-control" role="group" aria-label={`${label} rewrite controls`}>
          {streaming ? (
            <>
              <button
                type="button"
                className="prompt-rewrite-btn stopping canvas-control"
                aria-label={`Stop rewriting ${label}`}
                title="Stop rewriting"
                onMouseDown={(event) => event.preventDefault()}
                onClick={stopRewrite}
              >
                <Icon name="stop" />
                Stop
              </button>
              <span className="prompt-rewrite-status" role="status">
                Rewriting…
              </span>
            </>
          ) : (
            <button
              type="button"
              className="prompt-rewrite-btn canvas-control"
              disabled={streaming || empty || !store.projectId}
              aria-label={`Rewrite ${label}`}
              title={
                empty
                  ? "Write a draft prompt first to rewrite it"
                  : "Rewrite prompt for this tool (Cmd/Ctrl+Shift+E)"
              }
              onMouseDown={(event) => event.preventDefault()}
              onClick={() => void startAccordionRewrite("original")}
            >
              <Icon name="touch" />
              Rewrite
            </button>
          )}
          {!streaming && empty && onInsertExample && (
            <button
              type="button"
              className="prompt-rewrite-btn prompt-example-btn canvas-control"
              aria-label={`Insert example for ${label}`}
              title="Insert an example prompt"
              onMouseDown={(event) => event.preventDefault()}
              onClick={onInsertExample}
            >
              Insert example
            </button>
          )}
          {usingOriginalHint && (
            <span
              className="prompt-original-hint"
              role="status"
              title="No enhanced prompt for this model — the original prompt will run on Render"
            >
              Using original prompt
            </span>
          )}
          {error && (
            <span className="prompt-rewrite-error" role="alert">
              <span>{error}</span>
              <button
                type="button"
                className="prompt-rewrite-dismiss canvas-control"
                aria-label="Dismiss rewrite error"
                title="Dismiss"
                onClick={() => setError(null)}
              >
                <Icon name="close" />
              </button>
            </span>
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
        editorKey: "inline",
        value,
        label,
        onUserDraft: onInlineUserDraft,
        onUserSave: onSave,
        onUserSubmit,
      })}
      <div className="prompt-rewrite-bar canvas-control" role="group" aria-label={`${label} rewrite controls`}>
        {streaming ? (
          <button
            type="button"
            className="prompt-rewrite-btn stopping canvas-control"
            aria-label={`Stop rewriting ${label}`}
            title="Stop rewriting"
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
            aria-label={`Rewrite ${label}`}
            title={empty ? "Write a draft prompt first to rewrite it" : "Rewrite prompt for this tool"}
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => void startInlineRewrite()}
          >
            <Icon name="touch" />
            Rewrite
          </button>
        )}
        {!streaming && empty && onInsertExample && (
          <button
            type="button"
            className="prompt-rewrite-btn prompt-example-btn canvas-control"
            aria-label={`Insert example for ${label}`}
            title="Insert an example prompt"
            onMouseDown={(event) => event.preventDefault()}
            onClick={onInsertExample}
          >
            Insert example
          </button>
        )}
        {!streaming && preRewrite !== null && (
          <button
            type="button"
            className="prompt-rewrite-btn prompt-revert canvas-control"
            aria-label={`Revert ${label}`}
            title="Restore prompt before rewrite"
            onMouseDown={(event) => event.preventDefault()}
            onClick={revertRewrite}
          >
            <Icon name="undo" />
            Revert
          </button>
        )}
        {streaming && (
          <span className="prompt-rewrite-status" role="status">
            Rewriting…
          </span>
        )}
        {!streaming && profileLabel && (
          <span className="prompt-rewrite-pill" title={done?.profile || profileLabel}>
            Rewritten with {profileLabel}
          </span>
        )}
        {!streaming && done && done.warnings.length > 0 && (
          <span className="prompt-rewrite-warn" role="status" title={done.warnings.join("\n")}>
            <Icon name="warning" />
            {done.warnings.join(" ")}
          </span>
        )}
        {!streaming && error && (
          <span className="prompt-rewrite-error" role="alert">
            <span>{error}</span>
            <button
              type="button"
              className="prompt-rewrite-dismiss canvas-control"
              aria-label="Dismiss rewrite error"
              title="Dismiss"
              onClick={() => setError(null)}
            >
              <Icon name="close" />
            </button>
          </span>
        )}
      </div>
    </div>
  )
}
