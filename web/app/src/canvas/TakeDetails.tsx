import { useQuery } from "@tanstack/react-query"
import { useEffect, useId, useRef, useState } from "react"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { buildPinSetupPatch } from "./autoRoute"
import type { NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { CopyPromptButton } from "./CopyPromptButton"
import { useClosesInPlace } from "./RenderOnNew"
import { canHaveTakeDetails, extractTakeDetails, sameNodeTakePlaceholder } from "./takeDetailsData"
import "./TakeDetails.css"

/**
 * Shared cached React Query hook for reading a landed take's full persisted provenance
 * (`GET /v1/projects/{id}/nodes?names=<name>.<version>&full=true`).
 * Shared between Focus mode's left References rail and bottom-middle Take Details inspector
 * so switching takes hits one cached request per `(projectId, name, version)`.
 */
export function useNodeTake(
  projectId: string | null | undefined,
  servedName: string,
  versionNumber: number | undefined,
  enabled: boolean,
) {
  const { client } = useConnection()
  return useQuery({
    queryKey: ["node-take-details", projectId, servedName, versionNumber],
    queryFn: ({ signal }) => client.nodeTake(projectId!, servedName, versionNumber!, signal),
    enabled: Boolean(enabled && projectId && versionNumber !== undefined),
    staleTime: 60_000,
    retry: false,
    placeholderData: (previousData, previousQuery) =>
      sameNodeTakePlaceholder(projectId, servedName, previousData, previousQuery?.queryKey),
  })
}

/**
 * Compact, collapsed-by-default Take Details inspector for Focus mode (cl-1411).
 *
 * Replaces `ToolLine` when viewing a rendered or failed take (outside draft editing).
 * Shares the cached `useNodeTake` query keyed by `(projectId, name, version)`.
 */
export function TakeDetails({
  name,
  view,
  versionNumber,
}: {
  name: string
  view: NodeRecord
  versionNumber: number | undefined
}) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const [open, setOpen] = useState(false)
  const wrapRef = useRef<HTMLDivElement>(null)
  const panelId = useId()

  const eligible = canHaveTakeDetails(view.asset, versionNumber)
  const projectId = store.projectId
  const servedName = store.servedName(name)

  useEffect(() => {
    setOpen(false)
  }, [name, versionNumber])

  useClosesInPlace(
    open,
    (element) => Boolean(wrapRef.current?.contains(element)),
    () => setOpen(false),
  )

  const { data: take, isLoading, isPlaceholderData, isError } = useNodeTake(projectId, servedName, versionNumber, eligible && open)

  if (!eligible || versionNumber === undefined) return null

  const details = take ? extractTakeDetails(take, tools) : null
  const isImported = take?.origin === "imported"

  const pinAutoSetup = () => {
    if (!details?.routed) return
    const patch = buildPinSetupPatch(details.routed, tools)
    store.pinAutoSetup(name, patch)
    setOpen(false)
  }

  return (
    <div
      ref={wrapRef}
      className="image-controls take-details canvas-control"
      data-take-details="true"
      data-open={open ? "true" : undefined}
    >
      <button
        type="button"
        className="take-details-toggle canvas-control"
        aria-expanded={open}
        aria-controls={panelId}
        title={open ? "Hide take details" : "Inspect model, LoRAs, prompts, and seed for this take"}
        onClick={() => setOpen((was) => !was)}
      >
        <span className="take-details-chevron" aria-hidden="true">
          <Icon name="forward" />
        </span>
        <span>Take details</span>
      </button>

      {open && (
        <div
          id={panelId}
          className="take-details-panel canvas-control"
          role="region"
          aria-label={`Take v${versionNumber} details`}
          onPointerDown={(event) => event.stopPropagation()}
          onClick={(event) => event.stopPropagation()}
        >
          <div className="take-details-head">
            <div className="take-details-title">
              <span>Take details</span>
              <span className="take-details-version">v{versionNumber}</span>
            </div>
            <div className="take-details-head-actions">
              {details?.routed && (
                <button
                  type="button"
                  className="take-details-pin canvas-control"
                  title="Switch this node to the Auto-chosen model, checkpoint, and LoRAs"
                  onClick={pinAutoSetup}
                >
                  Pin setup
                </button>
              )}
              <button
                type="button"
                className="iconb take-details-close canvas-control"
                aria-label="Close take details"
                title="Close"
                onClick={() => setOpen(false)}
              >
                <Icon name="close" />
              </button>
            </div>
          </div>

          {isLoading || isPlaceholderData ? (
            <p className="take-details-empty" role="status">
              Loading take details…
            </p>
          ) : isError ? (
            <p className="take-details-empty" role="status">
              Couldn’t load details for this take.
            </p>
          ) : !details ? (
            <p className="take-details-empty" role="status">
              {isImported ? "Imported file — no generation details." : "No generation details recorded for this take."}
            </p>
          ) : (
            <>
              {(details.model || details.loras.length > 0 || details.seed !== null) && (
                <dl className="take-details-meta">
                  {details.model && (
                    <div className="take-details-row" data-detail-row="model">
                      <dt>Model</dt>
                      <dd>
                        <span className="take-details-model-label" title={details.model.toolId}>
                          {details.model.toolLabel}
                        </span>
                        {details.model.routedViaAuto && (
                          <span className="take-details-badge is-auto">via Auto</span>
                        )}
                        {details.model.checkpoint && (
                          <span className="take-details-checkpoint" title={details.model.checkpoint.ref}>
                            · {details.model.checkpoint.label}
                          </span>
                        )}
                        {details.model.extraModels.map((extra) => (
                          <span
                            key={`${extra.slot}:${extra.ref}`}
                            className="take-details-checkpoint"
                            title={`${extra.slot}: ${extra.ref}`}
                          >
                            · {extra.label}
                          </span>
                        ))}
                      </dd>
                    </div>
                  )}

                  {details.loras.length > 0 && (
                    <div className="take-details-row" data-detail-row="lora">
                      <dt>{details.loras.length === 1 ? "LoRA" : "LoRAs"}</dt>
                      <dd>
                        <ul className="take-details-loras">
                          {details.loras.map((lora) => (
                            <li key={lora.ref}>
                              <span title={lora.ref}>{lora.label}</span>
                              {lora.strength !== undefined && (
                                <span className="take-details-strength">{lora.strength}</span>
                              )}
                            </li>
                          ))}
                        </ul>
                      </dd>
                    </div>
                  )}

                  {details.seed !== null && (
                    <div className="take-details-row" data-detail-row="seed">
                      <dt>Seed</dt>
                      <dd>
                        <code className="take-details-seed">{details.seed}</code>
                      </dd>
                    </div>
                  )}
                </dl>
              )}

              {details.originalPrompt && (
                <section className="take-details-prompt-section" data-detail-section="original-prompt">
                  <div className="take-details-section-head">
                    <span className="take-details-section-label">Original prompt</span>
                    <CopyPromptButton text={details.originalPrompt} label="original prompt" />
                  </div>
                  <p className="take-details-prompt">{details.originalPrompt}</p>
                </section>
              )}

              {details.enhancedPrompt && details.enhancedPrompt.prompt && (
                <section className="take-details-prompt-section" data-detail-section="enhanced-prompt">
                  <div className="take-details-section-head">
                    <span className="take-details-section-title">
                      <span className="take-details-section-label">Enhanced prompt</span>
                      {details.enhancedPrompt.label && (
                        <span className="take-details-badge">{details.enhancedPrompt.label}</span>
                      )}
                    </span>
                    <CopyPromptButton text={details.enhancedPrompt.prompt} label="enhanced prompt" />
                  </div>
                  <p className="take-details-prompt is-enhanced">{details.enhancedPrompt.prompt}</p>
                </section>
              )}

              {details.enhancedPrompt?.negativePrompt && (
                <section className="take-details-prompt-section" data-detail-section="negative-prompt">
                  <div className="take-details-section-head">
                    <span className="take-details-section-label">Negative prompt</span>
                    <CopyPromptButton
                      text={details.enhancedPrompt.negativePrompt}
                      label="negative prompt"
                    />
                  </div>
                  <p className="take-details-prompt is-negative">
                    {details.enhancedPrompt.negativePrompt}
                  </p>
                </section>
              )}
            </>
          )}
        </div>
      )}
    </div>
  )
}
