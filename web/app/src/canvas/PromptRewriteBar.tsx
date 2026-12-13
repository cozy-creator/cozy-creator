import { type ReactNode, useEffect, useRef, useState } from "react"
import { ApiError } from "../api/client"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import type { ElementView } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { fieldsOf } from "./controls"
import {
  formatVlmError,
  inferAspectRatioForRewrite,
  inferModelForRewrite,
  type RewriteDoneEvent,
  type RewritePromptRequest,
} from "./rewrite"
import { valuesOf } from "./shown"

export interface PromptRewriteFieldProps {
  name: string
  place: string
  label: string
  view: ElementView
  value: string
  framed?: boolean
  onDraft: (next: string) => void
  onSave: () => void
  onSubmit?: () => void
  children: (hooks: { onUserDraft: (next: string) => void; onUserSubmit: (() => void) | undefined }) => ReactNode
}

/**
 * Wraps a prompt field with an explicit, quiet inline Live Prompt Rewriter bar:
 * Rewrite -> Stop while streaming, one-click Revert back to the pre-rewrite draft,
 * and a subtle status pill showing the matched Prompt Profile, warnings, or errors.
 * Never rewrites silently on Render.
 */
export function PromptRewriteField({
  name,
  place,
  label,
  view,
  value,
  framed,
  onDraft,
  onSave,
  onSubmit,
  children,
}: PromptRewriteFieldProps) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const [streaming, setStreaming] = useState(false)
  const [preRewrite, setPreRewrite] = useState<string | null>(null)
  const [done, setDone] = useState<RewriteDoneEvent | null>(null)
  const [error, setError] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const mountedRef = useRef(true)
  const boundRef = useRef({ onDraft, onSave })
  boundRef.current = { onDraft, onSave }

  const rendering = Boolean(view.asset?.making?.length || view.queued || view.asked !== undefined)
  const prevRendering = useRef(rendering)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      abortRef.current?.abort()
      abortRef.current = null
    }
  }, [])

  useEffect(() => {
    abortRef.current?.abort()
    abortRef.current = null
    setStreaming(false)
    setPreRewrite(null)
    setDone(null)
    setError(null)
  }, [name, place])

  // Clear Revert once a render is committed from the top-right Render button.
  useEffect(() => {
    const started = !prevRendering.current && rendering
    prevRendering.current = rendering
    if (!started) return
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
      setStreaming(false)
    }
    setPreRewrite(null)
    setDone(null)
  }, [rendering])

  const stopRewrite = () => {
    abortRef.current?.abort()
    abortRef.current = null
    setStreaming(false)
  }

  const startRewrite = async () => {
    if (streaming) return
    const projectId = store.projectId
    const original = value
    if (!projectId || !original.trim()) return

    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller

    setStreaming(true)
    setError(null)
    setDone(null)
    setPreRewrite(original)

    const tools = store.tools.get()
    const fields = view.asset ? fieldsOf(view.asset, tools) : []
    const shapeField = fields.find((field) => field.type === "shape")?.field
    const values = valuesOf(view)
    const model = inferModelForRewrite(store.valueOf(name, "models"), view.asset?.chosen)
    const aspectRatio = inferAspectRatioForRewrite(values, shapeField)

    const req: RewritePromptRequest = {
      asset: store.servedName(name),
      ...(view.asset?.tool ? { tool: view.asset.tool } : {}),
      ...(model ? { model } : {}),
      field: place,
      prompt: original,
      mode: "auto",
      ...(aspectRatio ? { aspect_ratio: aspectRatio } : {}),
      include_images: true,
    }

    let accumulated = ""
    let receivedDelta = false

    try {
      await client.rewritePromptStream(projectId, req, {
        signal: controller.signal,
        onDelta: (chunk) => {
          if (!mountedRef.current || controller.signal.aborted || abortRef.current !== controller) return
          if (!chunk) return
          accumulated += chunk
          receivedDelta = true
          boundRef.current.onDraft(accumulated)
        },
        onDone: (result) => {
          if (!mountedRef.current || controller.signal.aborted || abortRef.current !== controller) return
          const finalText = result.text || accumulated.trim()
          if (finalText) {
            receivedDelta = true
            boundRef.current.onDraft(finalText)
            boundRef.current.onSave()
          }
          setDone(result)
        },
        onError: (err) => {
          if (!mountedRef.current || controller.signal.aborted || abortRef.current !== controller) return
          setError(formatVlmError(err))
          if (!receivedDelta) setPreRewrite(null)
        },
      })
    } catch (caught) {
      if (!mountedRef.current) return
      if (caught instanceof DOMException && caught.name === "AbortError") {
        if (!receivedDelta) setPreRewrite(null)
      } else {
        const message = caught instanceof ApiError
          ? formatVlmError(caught.body)
          : caught instanceof Error
            ? caught.message
            : "Prompt rewrite failed."
        setError(message)
        if (!receivedDelta) setPreRewrite(null)
      }
    } finally {
      if (mountedRef.current && abortRef.current === controller) {
        abortRef.current = null
        setStreaming(false)
      }
    }
  }

  const revertRewrite = () => {
    if (preRewrite === null) return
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

  const onUserDraft = (next: string) => {
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
      setStreaming(false)
    }
    if (preRewrite !== null || done !== null || error !== null) {
      setPreRewrite(null)
      setDone(null)
      setError(null)
    }
    onDraft(next)
  }

  const onUserSubmit = onSubmit
    ? () => {
        if (abortRef.current) {
          abortRef.current.abort()
          abortRef.current = null
          setStreaming(false)
        }
        setPreRewrite(null)
        setDone(null)
        setError(null)
        onSubmit()
      }
    : undefined

  const empty = !value.trim()
  const profileLabel = done ? (done.profile_label || done.profile) : ""

  return (
    <div className={`prompt-field ${framed ? "framed" : ""} ${streaming ? "rewriting" : ""}`}>
      {children({ onUserDraft, onUserSubmit })}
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
            onClick={() => void startRewrite()}
          >
            <Icon name="touch" />
            Rewrite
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
        {streaming && <span className="prompt-rewrite-status" role="status">Rewriting…</span>}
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
