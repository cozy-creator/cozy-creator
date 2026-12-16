import { useQuery } from "@tanstack/react-query"
import { useEffect, useId, useRef, useState } from "react"
import { useConnection } from "../app/Connection"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import {
  buildPinSetupPatch,
  formatAutoRouteSummary,
  formatParamValue,
} from "./autoRoute"
import { placingOf, type NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { useClosesInPlace } from "./RenderOnNew"
import { shownOf } from "./shown"
import "./FocusParameters.css"

/**
 * Compact collapsible Focus take provenance inspector for `cozy/auto` renders.
 * Reads the shown take's `Version.routed` provenance and offers a 1-click "Pin this setup" action.
 */
export function AutoRouteBadge({ name, view }: { name: string; view: NodeRecord }) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const tools = useSignal(store.tools)
  const [open, setOpen] = useState(false)
  const wrapRef = useRef<HTMLDivElement>(null)
  const drawerId = useId()

  const shown = shownOf(view)
  const versionNumber = shown?.number
  const servedName = store.servedName(name)
  const enabled = Boolean(store.projectId && view.ui.here && !placingOf(view) && versionNumber !== undefined)

  const { data } = useQuery({
    queryKey: [
      "asset-versions",
      store.projectId,
      servedName,
      view.asset?.versions ?? 0,
      view.asset?.version ?? 0,
      shown?.sha256 ?? "",
    ],
    queryFn: ({ signal }) => client.asset(store.projectId!, servedName, signal),
    enabled,
    staleTime: 30_000,
    retry: false,
  })

  useEffect(() => {
    setOpen(false)
  }, [name, versionNumber])

  useClosesInPlace(
    open,
    (element) => Boolean(wrapRef.current?.contains(element)),
    () => setOpen(false),
  )

  const version =
    versionNumber !== undefined
      ? data?.versions.find((held) => held.number === versionNumber)
      : undefined
  const routed = version?.routed ?? null
  if (!routed) return null

  const summary = formatAutoRouteSummary(routed, tools)
  const loras = (routed.loras ?? []).filter(
    (lora) => Boolean(lora && typeof lora.model === "string" && lora.model.trim().length > 0),
  )
  const params = Object.entries(routed.params ?? {}).filter(
    ([key, value]) => key.trim().length > 0 && value !== undefined && value !== null,
  )
  const warnings = (routed.warnings ?? []).filter((warning) => warning.trim().length > 0)
  const negativePrompt = routed.negative_prompt?.trim() ?? ""
  const rationale = routed.rationale?.trim() ?? ""

  const pinSetup = () => {
    const patch = buildPinSetupPatch(routed, tools)
    store.pinAutoSetup(name, patch)
    setOpen(false)
  }

  return (
    <div ref={wrapRef} className="auto-route-badge canvas-control" data-auto-routed="true">
      <button
        type="button"
        className="auto-route-pill canvas-control"
        aria-expanded={open}
        aria-controls={drawerId}
        title={open ? "Hide Auto routing details" : `Inspect Auto routing details (${summary.text})`}
        onClick={() => setOpen((was) => !was)}
      >
        <Icon name="touch" />
        <span className="auto-route-pill-text">{summary.text}</span>
        <span className="auto-route-chevron" aria-hidden="true">
          <Icon name="forward" />
        </span>
      </button>
      {open && (
        <div
          id={drawerId}
          className="auto-route-drawer canvas-control"
          role="region"
          aria-label="Auto routing provenance"
          onPointerDown={(event) => event.stopPropagation()}
          onClick={(event) => event.stopPropagation()}
        >
          <div className="auto-route-drawer-head">
            <div className="auto-route-drawer-title">
              <span>Auto routing details</span>
              {routed.router_model && (
                <span className="auto-route-router-tag">{routed.router_model}</span>
              )}
            </div>
            <button
              type="button"
              className="iconb auto-route-close canvas-control"
              aria-label="Close Auto routing details"
              title="Close"
              onClick={() => setOpen(false)}
            >
              <Icon name="close" />
            </button>
          </div>
          <dl className="auto-route-meta">
            <div className="auto-route-row">
              <dt>Model / Tool</dt>
              <dd>
                <span className="auto-route-tool-label">{summary.toolLabel}</span>
                <code className="auto-route-code">{routed.tool}</code>
              </dd>
            </div>
            <div className="auto-route-row">
              <dt>Checkpoint</dt>
              <dd>
                {routed.checkpoint?.trim() ? (
                  <code className="auto-route-code">{routed.checkpoint.trim()}</code>
                ) : (
                  <span className="muted">Default</span>
                )}
              </dd>
            </div>
            {loras.length > 0 && (
              <div className="auto-route-row">
                <dt>LoRAs</dt>
                <dd>
                  <ul className="auto-route-loras">
                    {loras.map((lora, index) => (
                      <li key={`${lora.model}:${index}`}>
                        <code className="auto-route-code">{lora.model}</code>
                        {typeof lora.strength === "number" && Number.isFinite(lora.strength) && (
                          <span className="auto-route-strength">{lora.strength}</span>
                        )}
                      </li>
                    ))}
                  </ul>
                </dd>
              </div>
            )}
            {params.length > 0 && (
              <div className="auto-route-row">
                <dt>Parameters</dt>
                <dd className="auto-route-params">
                  {params.map(([key, value]) => (
                    <span key={key} className="auto-route-param-pill">
                      {key}={formatParamValue(value)}
                    </span>
                  ))}
                </dd>
              </div>
            )}
          </dl>
          {routed.prompt?.trim() && (
            <div className="auto-route-section">
              <div className="auto-route-section-label">Compiled Prompt</div>
              <p className="auto-route-prompt">{routed.prompt}</p>
            </div>
          )}
          {negativePrompt && (
            <div className="auto-route-section">
              <div className="auto-route-section-label">Negative prompt</div>
              <p className="auto-route-prompt auto-route-negative">{negativePrompt}</p>
            </div>
          )}
          {rationale && (
            <div className="auto-route-section">
              <div className="auto-route-section-label">Rationale</div>
              <p className="auto-route-rationale">{rationale}</p>
            </div>
          )}
          {warnings.length > 0 && (
            <ul className="auto-route-warnings" role="status">
              {warnings.map((warning, index) => (
                <li key={index}>
                  <Icon name="warning" />
                  <span>{warning}</span>
                </li>
              ))}
            </ul>
          )}
          <div className="auto-route-drawer-foot">
            <button
              type="button"
              className="auto-route-pin canvas-control"
              title="Switch this node to the chosen model, checkpoint, LoRAs, and parameters without changing your Original prompt"
              onClick={pinSetup}
            >
              Pin this setup
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
