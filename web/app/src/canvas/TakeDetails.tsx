import { useQuery } from "@tanstack/react-query"
import { type RefObject, type SyntheticEvent, useEffect, useId, useRef, useState } from "react"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { buildPinSetupPatch } from "./autoRoute"
import type { NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { CopyPromptButton } from "./CopyPromptButton"
import { useClosesInPlace } from "./RenderOnNew"
import {
  canHaveTakeDetails,
  extractTakeDetails,
  sameNodeTakePlaceholder,
  type TakeDetailsData,
} from "./takeDetailsData"
import "./TakeDetails.css"

const LONG_ORIGINAL_PROMPT_CHARS = 90

/** The one panel open over the picture: the whole original prompt, its rewrite, or the take's details. */
export type TakeDetailsPanel = "original" | "expanded" | "details"

export interface TakeDetailsUiState {
  readonly scope: string
  readonly panel: TakeDetailsPanel | null
}

export type TakeDetailsUiAction =
  | { readonly type: "sync_scope"; readonly scope: string }
  | { readonly type: "toggle"; readonly panel: TakeDetailsPanel; readonly scope: string }
  | { readonly type: "close"; readonly scope: string }

/** Initial collapsed UI state scoped to `(name, versionNumber)`. */
export function createTakeDetailsUiState(scope: string): TakeDetailsUiState {
  return { scope, panel: null }
}

/**
 * Resolves UI state for the current `(name, versionNumber)` scope, synchronously resetting
 * open/expanded states whenever the inspected take changes without needing an effect round-trip.
 */
export function resolveTakeDetailsUiState(
  state: TakeDetailsUiState,
  scope: string,
): TakeDetailsUiState {
  return state.scope === scope ? state : createTakeDetailsUiState(scope)
}

/** Pure state transition for Take Details / Expanded prompt / long Original prompt disclosures. */
export function reduceTakeDetailsUiState(
  state: TakeDetailsUiState,
  action: TakeDetailsUiAction,
): TakeDetailsUiState {
  const current = resolveTakeDetailsUiState(state, action.scope)
  switch (action.type) {
    case "sync_scope":
      return current
    case "toggle":
      return { ...current, panel: current.panel === action.panel ? null : action.panel }
    case "close":
      return current.panel === null ? current : { ...current, panel: null }
  }
}

/** SSR / pre-measurement heuristic for whether an original prompt may wrap past 2 lines. */
export function isLongOriginalPrompt(prompt: string): boolean {
  return prompt.length > LONG_ORIGINAL_PROMPT_CHARS || prompt.includes("\n")
}

const stopEvent = (event: SyntheticEvent) => {
  event.stopPropagation()
}

/**
 * Shared cached React Query hook for reading a landed take's full persisted provenance
 * (`GET /v1/projects/{id}/nodes?names=<name>.<version>&full=true`).
 * Shared between Focus mode's left References rail and bottom-middle Take Details bar/inspector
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

export interface TakeDetailsViewProps {
  versionNumber: number
  details: TakeDetailsData | null
  isLoading: boolean
  isPlaceholderData: boolean
  isError: boolean
  isImported: boolean
  uiState: TakeDetailsUiState
  panelId: string
  expandedPanelId: string
  wrapRef?: RefObject<HTMLDivElement | null>
  onToggle: (panel: TakeDetailsPanel) => void
  onClose: () => void
  onPinAutoSetup?: () => void
}

/**
 * Pure presentational view for Focus mode's post-generation prompt bar, collapsed-by-default
 * Expanded prompt disclosure, and Take Details inspector (cl-1411, cl-1629).
 */
export function TakeDetailsView({
  versionNumber,
  details,
  isLoading,
  isPlaceholderData,
  isError,
  isImported,
  uiState,
  panelId,
  expandedPanelId,
  wrapRef,
  onToggle,
  onClose,
  onPinAutoSetup,
}: TakeDetailsViewProps) {
  const open = uiState.panel === "details"
  const expandedOpen = uiState.panel === "expanded"
  const originalOpen = uiState.panel === "original"

  const originalPrompt = details?.originalPrompt ?? null
  const enhancedPrompt = details?.enhancedPrompt ?? null
  const hasOriginalBar = Boolean(originalPrompt)
  const originalTextRef = useRef<HTMLParagraphElement>(null)
  const [measuredOverflow, setMeasuredOverflow] = useState<{
    text: string
    overflows: boolean
  } | null>(null)

  useEffect(() => {
    const el = originalTextRef.current
    if (!el || !originalPrompt) return
    const measure = () => {
      const overflows = el.scrollHeight > el.clientHeight + 1
      setMeasuredOverflow((prev) =>
        prev && prev.text === originalPrompt && prev.overflows === overflows
          ? prev
          : { text: originalPrompt, overflows },
      )
    }
    measure()
    if (typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(measure)
    observer.observe(el)
    return () => observer.disconnect()
  }, [originalPrompt])

  const hasMeasured = Boolean(
    originalPrompt && measuredOverflow && measuredOverflow.text === originalPrompt,
  )
  const isLongOriginal = Boolean(
    originalPrompt &&
      (originalOpen ||
        (hasMeasured ? measuredOverflow!.overflows : isLongOriginalPrompt(originalPrompt))),
  )
  const inferredParams = details?.inferredParams ?? []
  const hasReferences = Boolean(
    details && (details.selectedReferences.length > 0 || details.omittedReferences.length > 0),
  )
  const hasDetailsBody = Boolean(
    details &&
      (details.model ||
        details.loras.length > 0 ||
        details.seed !== null ||
        details.negativePrompt ||
        inferredParams.length > 0 ||
        hasReferences),
  )

  const expandedToggleButton = enhancedPrompt ? (
    <button
      type="button"
      className="take-details-toggle take-expanded-toggle canvas-control"
      aria-expanded={expandedOpen}
      aria-controls={expandedPanelId}
      data-expanded-prompt-toggle="true"
      title={
        expandedOpen
          ? "Hide expanded prompt"
          : "View the full enhanced prompt used for this take"
      }
      onClick={() => onToggle("expanded")}
    >
      <span className="take-details-chevron" aria-hidden="true">
        <Icon name="forward" />
      </span>
      <span>Expanded prompt</span>
      {enhancedPrompt.rewriterLabel && (
        <span className="take-details-badge">{enhancedPrompt.rewriterLabel}</span>
      )}
    </button>
  ) : null

  const detailsToggleButton = (
    <button
      type="button"
      className="take-details-toggle take-details-info-toggle canvas-control"
      aria-expanded={open}
      aria-controls={panelId}
      title={open ? "Hide take details" : "Inspect model, LoRAs, negative prompt, and seed for this take"}
      onClick={() => onToggle("details")}
    >
      <span className="take-details-chevron" aria-hidden="true">
        <Icon name="forward" />
      </span>
      <span>Take details</span>
    </button>
  )

  return (
    <div
      ref={wrapRef}
      className={`image-controls take-details canvas-control${hasOriginalBar ? " has-prompt-bar" : ""}`}
      data-take-details="true"
    >
      {hasOriginalBar && originalPrompt ? (
        <div
          className={`take-prompt-bar canvas-control${isPlaceholderData ? " is-pending" : ""}`}
          onPointerDown={stopEvent}
          onClick={stopEvent}
          onWheel={stopEvent}
        >
          <section className="take-prompt-original" data-detail-section="original-prompt">
            <div className="take-prompt-original-head">
              <span className="take-details-section-label">
                {enhancedPrompt ? "Original prompt" : "Prompt"}
              </span>
              <div className="take-prompt-original-actions">
                {isLongOriginal && (
                  <button
                    type="button"
                    className="take-prompt-more canvas-control"
                    aria-expanded={originalOpen}
                    onClick={() => onToggle("original")}
                  >
                    {originalOpen ? "Show less" : "Show more"}
                  </button>
                )}
                <CopyPromptButton text={originalPrompt} label="original prompt" />
              </div>
            </div>
            <p ref={originalTextRef} className="take-prompt-original-text">
              {originalPrompt}
            </p>
          </section>

          <div className="take-details-bar-controls">
            {expandedToggleButton}
            {detailsToggleButton}
          </div>
        </div>
      ) : expandedToggleButton ? (
        <div
          className="take-details-pill-row canvas-control"
          onPointerDown={stopEvent}
          onClick={stopEvent}
          onWheel={stopEvent}
        >
          {expandedToggleButton}
          {detailsToggleButton}
        </div>
      ) : (
        detailsToggleButton
      )}

      {uiState.panel && (
        <div className="take-details-room">
          {originalOpen && originalPrompt && (
            <div
              className="take-details-panel take-expanded-panel canvas-control"
              role="region"
              aria-label={`Take v${versionNumber} whole prompt`}
              data-detail-section="whole-prompt"
              onPointerDown={stopEvent}
              onClick={stopEvent}
              onWheel={stopEvent}
            >
              <p className="take-details-prompt">{originalPrompt}</p>
            </div>
          )}

          {expandedOpen && (
            <div
              id={expandedPanelId}
              className="take-details-panel take-expanded-panel canvas-control"
              role="region"
              aria-label={`Take v${versionNumber} expanded prompt`}
              data-detail-section="enhanced-prompt"
              onPointerDown={stopEvent}
              onClick={stopEvent}
              onWheel={stopEvent}
            >
              <div className="take-details-head">
                <div className="take-details-title">
                  <span>Expanded prompt</span>
                  {!isLoading && !isPlaceholderData && enhancedPrompt?.rewriterLabel && (
                    <span className="take-details-badge">{enhancedPrompt.rewriterLabel}</span>
                  )}
                </div>
                <div className="take-details-head-actions">
                  {!isLoading && !isPlaceholderData && enhancedPrompt && (
                    <CopyPromptButton text={enhancedPrompt.text} label="expanded prompt" />
                  )}
                  <button
                    type="button"
                    className="iconb take-details-close canvas-control"
                    aria-label="Close expanded prompt"
                    title="Close"
                    onClick={onClose}
                  >
                    <Icon name="close" />
                  </button>
                </div>
              </div>

              {isLoading || isPlaceholderData ? (
                <p className="take-details-empty" role="status">
                  Loading expanded prompt…
                </p>
              ) : enhancedPrompt ? (
                <>
                  {inferredParams.length > 0 && (
                    <div className="inferred-params-chips" role="list" aria-label="Inferred parameters" data-inferred-params="true">
                      {inferredParams.map((chip) => (
                        <span key={chip.key} role="listitem" className="inferred-param-chip" data-inferred-param={chip.key} title={chip.title}>
                          {chip.label}
                        </span>
                      ))}
                    </div>
                  )}
                  <p className="take-details-prompt is-enhanced">{enhancedPrompt.text}</p>
                </>
              ) : (
                <p className="take-details-empty" role="status">
                  No expanded prompt recorded for this take.
                </p>
              )}
            </div>
          )}

          {open && (
            <div
              id={panelId}
              className="take-details-panel canvas-control"
              role="region"
              aria-label={`Take v${versionNumber} details`}
              onPointerDown={stopEvent}
              onClick={stopEvent}
              onWheel={stopEvent}
            >
              <div className="take-details-head">
                <div className="take-details-title">
                  <span>Take details</span>
                  <span className="take-details-version">v{versionNumber}</span>
                </div>
                <div className="take-details-head-actions">
                  {details?.routed && onPinAutoSetup && (
                    <button
                      type="button"
                      className="take-details-pin canvas-control"
                      title="Switch this node to the Auto-chosen model, checkpoint, and LoRAs"
                      onClick={onPinAutoSetup}
                    >
                      Pin setup
                    </button>
                  )}
                  <button
                    type="button"
                    className="iconb take-details-close canvas-control"
                    aria-label="Close take details"
                    title="Close"
                    onClick={onClose}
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
                  {isImported
                    ? "Imported file — no generation details."
                    : "No generation details recorded for this take."}
                </p>
              ) : !hasDetailsBody ? (
                <p className="take-details-empty" role="status">
                  No additional model, LoRA, or seed details recorded for this take.
                </p>
              ) : (
                <>
                  {(details.model || details.loras.length > 0 || details.seed !== null || inferredParams.length > 0 || hasReferences) && (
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
                              <span
                                className="take-details-checkpoint"
                                title={details.model.checkpoint.ref}
                              >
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

                      {inferredParams.length > 0 && (
                        <div className="take-details-row" data-detail-row="inferred-params">
                          <dt>Auto</dt>
                          <dd>
                            <div className="inferred-params-chips" role="list" aria-label="Inferred parameters" data-inferred-params="true">
                              {inferredParams.map((chip) => (
                                <span key={chip.key} role="listitem" className="inferred-param-chip" data-inferred-param={chip.key} title={chip.title}>
                                  {chip.label}
                                </span>
                              ))}
                            </div>
                          </dd>
                        </div>
                      )}

                      {hasReferences && (
                        <div className="take-details-row" data-detail-row="references">
                          <dt>References</dt>
                          <dd className="take-details-refs">
                            <span className="take-details-refs-used">
                              {details.selectedReferences.length > 0
                                ? `Used: ${details.selectedReferences.join(", ")}`
                                : "Used: none"}
                            </span>
                            {details.omittedReferences.length > 0 && (
                              <span className="take-details-refs-skipped">
                                {`Skipped: ${details.omittedReferences.join(", ")}`}
                              </span>
                            )}
                          </dd>
                        </div>
                      )}
                    </dl>
                  )}

                  {details.negativePrompt && (
                    <section
                      className="take-details-prompt-section"
                      data-detail-section="negative-prompt"
                    >
                      <div className="take-details-section-head">
                        <span className="take-details-section-label">Negative prompt</span>
                        <CopyPromptButton text={details.negativePrompt} label="negative prompt" />
                      </div>
                      <p className="take-details-prompt is-negative">{details.negativePrompt}</p>
                    </section>
                  )}
                </>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

/**
 * Post-generation Focus prompt bar & collapsed-by-default Take Details / Expanded prompt inspector
 * (cl-1411, cl-1629).
 *
 * Replaces `ToolLine` when viewing a rendered or failed take (outside draft editing).
 * Shares the cached `useNodeTake` query keyed by `(projectId, name, version)` with `Card.tsx`,
 * causing zero extra HTTP requests.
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
  const scope = `${name}:${versionNumber ?? ""}`
  const [rawUiState, setRawUiState] = useState<TakeDetailsUiState>(() =>
    createTakeDetailsUiState(scope),
  )
  // Persist scope reset in state (not just derived) so round-tripping vA -> vB -> vA never resurrects vA's old open state.
  if (rawUiState.scope !== scope) {
    setRawUiState(createTakeDetailsUiState(scope))
  }
  const uiState = resolveTakeDetailsUiState(rawUiState, scope)
  const wrapRef = useRef<HTMLDivElement>(null)
  const panelId = useId()
  const expandedPanelId = useId()

  const eligible = canHaveTakeDetails(view.asset, versionNumber)
  const projectId = store.projectId
  const servedName = store.servedName(name)

  const closePanels = () =>
    setRawUiState((prev) => reduceTakeDetailsUiState(prev, { type: "close", scope }))

  useClosesInPlace(
    uiState.panel !== null,
    // A video plays on with the text open, and is stopped and searched with it.
    (element) => Boolean(wrapRef.current?.contains(element) || element.closest(".focus-under, .tl")),
    closePanels,
  )

  const { data: take, isLoading, isPlaceholderData, isError } = useNodeTake(
    projectId,
    servedName,
    versionNumber,
    eligible,
  )

  if (!eligible || versionNumber === undefined) return null

  const details = take ? extractTakeDetails(take, tools) : null
  const isImported = take?.origin === "imported"

  const pinAutoSetup = () => {
    if (!details?.routed) return
    const patch = buildPinSetupPatch(details.routed, tools)
    store.pinAutoSetup(name, patch)
    closePanels()
  }

  return (
    <TakeDetailsView
      versionNumber={versionNumber}
      details={details}
      isLoading={isLoading}
      isPlaceholderData={isPlaceholderData}
      isError={isError}
      isImported={isImported}
      uiState={uiState}
      panelId={panelId}
      expandedPanelId={expandedPanelId}
      wrapRef={wrapRef}
      onToggle={(panel) =>
        setRawUiState((prev) => reduceTakeDetailsUiState(prev, { type: "toggle", panel, scope }))
      }
      onClose={closePanels}
      onPinAutoSetup={pinAutoSetup}
    />
  )
}
