import { useState } from "react"
import type { Asset, ErrorBody, VersionPrefix } from "../api/calcifer"
import { bodyDiagnostics } from "../ui/CopyError"
import { AS_WRITTEN, UNWRITTEN, formatRenderFailure } from "../ui/errorCopy"
import { Icon } from "../ui/Icon"
import { here } from "../ui/inPlace"
import type { NodeRecord } from "./CanvasStore"
import { useCanvasStore } from "./context"
import { isEdit } from "./controls"
import { whyFailed } from "./shown"
import { took } from "./text"
import { videoButton } from "./timeline/renderButtons"
import { parseVideoPlan } from "./timeline/videoPlan"

export type FailedVersionPrefix = VersionPrefix & { failure: ErrorBody }

/** Concise one-line summary for a failed take tile in the right-hand Takes rail. */
export function shortFailureSummary(name: string, failure: ErrorBody): string {
  const formatted = formatRenderFailure(name, failure)
  const stripped = formatted.headline
    .replace(new RegExp(`^${name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s+didn't render\\s*(?:—|:)?\\s*`, "i"), "")
    .replace(/\.$/, "")
    .trim()
  if (stripped) return stripped.charAt(0).toUpperCase() + stripped.slice(1)
  return failure.code || "Render failed"
}

/** Focused viewer panel rendered when the user selects a failed take in the right-hand Takes rail. */
export function FailedTakePanel(props: { name: string; asset: Asset; version: FailedVersionPrefix; onEditDraft?: () => void; editLabel?: string }) {
  const { asset, version } = props
  return (
    <div
      className="failed-take-panel canvas-control"
      role="region"
      aria-label={`Failed ${asset.noun} ${version.number}`}
      data-failed-take={version.number}
      data-run={version.run ?? undefined}
    >
      <FailureCard {...props} failure={version.failure} />
    </div>
  )
}

/** Reasons that lie with a box's machines: where they're chosen is one of the ways out. */
const OF_MACHINES = new Set(["machine_unreachable", "machine_ended", "machine_name_ended", "machine_ending", "machine_lost", "quote_unavailable", "not_sent"])

/** Why a box's last render failed before it made a take, over the box (cl-1858): the note in the corner said it only as it happened. A run's failure is
 *  a take of its own, and says it there. */
export function WhyItFailed({ view, name }: { view: NodeRecord; name: string }) {
  const failure = whyFailed(view)
  const { asset } = view
  // A failed take says it itself where the takes stand. A Timeline shows none, so it's said here.
  if (!failure || !asset || (!isEdit(asset) && asset.prefixes?.at(-1)?.failure?.message === failure.message)) return null
  return (
    <div className="failed-take-panel of-box canvas-control" role="region" aria-label={`Why ${name} didn't render`}>
      <FailureCard name={name} asset={asset} failure={failure} />
    </div>
  )
}

function FailureCard({
  name,
  asset,
  version,
  failure,
  onEditDraft,
  editLabel = "Edit prompt",
}: {
  name: string
  asset: Asset
  version?: FailedVersionPrefix
  failure: ErrorBody
  onEditDraft?: () => void
  editLabel?: string
}) {
  const store = useCanvasStore()
  const [detailsOpen, setDetailsOpen] = useState(false)
  const [copied, setCopied] = useState(false)
  const formatted = formatRenderFailure(name, failure)
  // On a timeline that's made shot by shot, its own button: how many shots it makes, and those alone.
  const plan = parseVideoPlan(asset.fields?.video_timeline)
  // Another tool's take is asked again as itself.
  const apart = Boolean(version?.with)
  const whole = !apart && asset.will_make && !plan.invalid ? videoButton(plan.plan, asset.will_make) : undefined
  const again = { videoMakes: whole?.makes }
  const meta = bodyDiagnostics(failure.metadata)
  const runLabel = version?.run != null ? store.runName(version.run) : meta.run !== undefined ? String(meta.run) : undefined
  const showCause = Boolean(failure.cause && failure.cause !== failure.code)
  const hasExtraDetails = Boolean(formatted.technical || (version && (failure.code || showCause || meta.machine || meta.detail || failure.message)))

  const copyError = () => {
    void navigator.clipboard?.writeText(formatted.copy).then(
      () => {
        setCopied(true)
        setTimeout(() => setCopied(false), 1600)
      },
      () => here("Couldn't copy error details"),
    )
  }

  return (
    <div className="failed-take-card">
      <header className="failed-take-header">
        <span className="failed-take-icon" aria-hidden="true">
          <Icon name="warning" />
        </span>
        {(runLabel || version?.execution_ms) && (
          <div className="failed-take-badges">
            {runLabel && <span className="failed-take-badge run">Run {runLabel}</span>}
            {version?.execution_ms ? <span className="failed-take-badge meta">{took(version.execution_ms)}</span> : null}
          </div>
        )}
      </header>

      <h2 className="failed-take-headline">{formatted.headline}</h2>
      {formatted.remedy && <p className="failed-take-remedy">{formatted.remedy}</p>}

      <div className="failed-take-actions">
        {Boolean(apart || asset.tool || asset.fields?.character) && formatted.retryable && (
          <button type="button" className="tb primary" disabled={Boolean(whole?.refused)} title={whole?.title} onClick={() => store.retry(name, again)}>
            {whole?.label ?? "Retry"}
          </button>
        )}
        {failure.code === UNWRITTEN && (
          <button type="button" className="tb" disabled={Boolean(whole?.refused)} title={whole?.title} onClick={() => store.retry(name, { ...again, asWritten: true })}>
            {AS_WRITTEN}
          </button>
        )}
        {apart ? (
          <button
            type="button"
            className="tb"
            onClick={(event) => {
              const at = event.currentTarget.getBoundingClientRect()
              void store.askAnew(name, version!, { x: at.left, y: at.bottom + 6 })
            }}
          >
            Edit prompt
          </button>
        ) : onEditDraft && (
          <button type="button" className="tb" onClick={onEditDraft}>
            {editLabel}
          </button>
        )}
        {version && (
          <button
            type="button"
            className="tb failed-take-discard"
            onClick={() => store.discardTake(name, version.number)}
          >
            <Icon name="trash" />
            Discard
          </button>
        )}
        {!version && OF_MACHINES.has(failure.code) && (
          <button type="button" className="tb" onClick={store.ports.askMachine}>
            Machines
          </button>
        )}
        <button type="button" className="tb" onClick={copyError} aria-label="Copy full error">
          <Icon name={copied ? "check" : "copy"} />
          {copied ? "Copied" : "Copy error"}
        </button>
      </div>

      {hasExtraDetails && (
        <div className="failed-take-details">
          <button
            type="button"
            className="failed-take-details-toggle"
            aria-expanded={detailsOpen}
            onClick={() => setDetailsOpen((was) => !was)}
          >
            <span>{detailsOpen ? "Hide raw error details" : "Show raw error details"}</span>
          </button>
          {detailsOpen && (
            <>
              {(failure.code || showCause || meta.machine) && (
                <dl className="failed-take-facts">
                  {failure.code && (
                    <div className="failed-take-fact">
                      <dt>Code</dt>
                      <dd>{failure.code}</dd>
                    </div>
                  )}
                  {showCause && (
                    <div className="failed-take-fact">
                      <dt>Cause</dt>
                      <dd>{failure.cause}</dd>
                    </div>
                  )}
                  {meta.machine && (
                    <div className="failed-take-fact">
                      <dt>Machine</dt>
                      <dd>{meta.machine}</dd>
                    </div>
                  )}
                </dl>
              )}
              <pre className="failed-take-raw">{formatted.copy}</pre>
            </>
          )}
        </div>
      )}
    </div>
  )
}
