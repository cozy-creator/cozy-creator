import { type CSSProperties, useId, useMemo, useState } from "react"
import { Icon } from "../../ui/Icon"
import { Thumb } from "../Media"
import { computeCausalLayout, type CausalEdgeLayout } from "./causalLayout"
import {
  describeDependencyEdge,
  downstreamShots,
  upstreamShots,
  type CycleDiagnostics,
  type DepEdge,
  type DependencyGraph,
} from "./timelineGraph"
import {
  digestOf,
  isEditShot,
  MIN_RECOMMENDED_SHOT_FRAMES,
  rateOf,
  shotById,
  shotColorIndex,
  shotDisplayLabel,
  type ShotBuildStatus,
  type SourceTake,
  type VideoPlanV2,
} from "./videoPlan"

export interface CausalGraphViewProps {
  readonly plan: VideoPlanV2
  readonly graph: DependencyGraph
  readonly cycle: CycleDiagnostics | null
  readonly available: readonly SourceTake[]
  readonly statusByShot: ReadonlyMap<string, ShotBuildStatus>
  readonly waitingMap: ReadonlyMap<string, readonly string[]>
  readonly selectedShotId: string | null
  readonly hoveredShotId: string | null
  readonly blastRadiusMode: boolean
  readonly canRender: boolean
  readonly onSelectShot: (shotId: string | null) => void
  readonly onHoverShot: (shotId: string | null) => void
  readonly onHoverRender: (hovering: boolean) => void
  readonly onJumpToSlice: (shotId: string, clipId: string, atFrame: number) => void
  readonly onContinueShot: (shotId: string) => void
  readonly onRenderShot: (shotId: string) => void
  readonly onAddFirstShot: () => void
  readonly onBreakEdge: (edge: DepEdge) => void
}

function statusPillLabel(status: ShotBuildStatus, blockers: readonly string[], plan: VideoPlanV2): string {
  if (blockers.length > 0) {
    if (blockers.length === 1) {
      const target = shotById(plan, blockers[0]!)
      return `Waiting on ${target ? shotDisplayLabel(target) : blockers[0]}`
    }
    return `Waiting on ${blockers.length} shots`
  }
  switch (status) {
    case "ready":
      return "Ready"
    case "stale":
      return "Stale"
    case "rendering":
      return "Rendering"
    case "queued":
      return "Queued"
    case "failed":
      return "Failed"
    case "waiting":
      return "Waiting"
    case "draft":
    default:
      return "Unrendered"
  }
}

/**
 * Causal / Generation-Order View (`cl-1847`, Owner decision 2026-12-28):
 * - Strictly 1 card per Shot (collapsed across Razor-split slices with clickable editorial slice pills).
 * - Deterministic Wave columns left-to-right (`Wave 0`, `Wave 1`, ..., plus highlighted `⚠ Cycle` fallback).
 * - Directed SVG Bezier edges (solid teal `continue_from`, dashed blue/cyan frame refs & pinned keyframes,
 *   red clickable cycle edges) with upstream-chain / downstream-blast-radius hover & select highlighting.
 */
export function CausalGraphView({
  plan,
  graph,
  cycle,
  available,
  statusByShot,
  waitingMap,
  selectedShotId,
  hoveredShotId,
  blastRadiusMode,
  canRender,
  onSelectShot,
  onHoverShot,
  onHoverRender,
  onJumpToSlice,
  onContinueShot,
  onRenderShot,
  onAddFirstShot,
  onBreakEdge,
}: CausalGraphViewProps) {
  const [hoveredEdgeId, setHoveredEdgeId] = useState<string | null>(null)
  const [cycleMenuEdge, setCycleMenuEdge] = useState<CausalEdgeLayout | null>(null)
  const markerUid = useId()
  const continueMarkerId = `${markerUid}-continue`
  const refMarkerId = `${markerUid}-ref`
  const upstreamMarkerId = `${markerUid}-up`
  const downstreamMarkerId = `${markerUid}-down`
  const cycleMarkerId = `${markerUid}-cycle`

  const fps = rateOf(plan)
  const layout = useMemo(() => computeCausalLayout(plan, graph), [plan, graph])

  const takeByDigest = useMemo(() => {
    const map = new Map<string, SourceTake>()
    for (const src of available) map.set(digestOf(src.file), src)
    return map
  }, [available])

  const activeShotId = hoveredShotId ?? selectedShotId

  // Full upstream chain (teal) and full downstream blast radius (amber) around `activeShotId`
  const highlight = useMemo(() => {
    if (!activeShotId) return null
    const up = upstreamShots(graph, activeShotId)
    const down = downstreamShots(graph, activeShotId)
    const upAll = new Set<string>([...up.direct, ...up.transitive])
    const downAll = new Set<string>([...down.direct, ...down.transitive])
    const related = new Set<string>([activeShotId, ...upAll, ...downAll])
    const hasChain = upAll.size > 0 || downAll.size > 0
    return { activeShotId, upAll, downAll, related, hasChain }
  }, [activeShotId, graph])

  if (plan.shots.length === 0) {
    return (
      <div className="causal-view causal-empty" role="region" aria-label="Causal generation order view">
        <div className="causal-empty-card">
          <p className="causal-empty-title">No shots in Causal graph yet</p>
          <p className="causal-empty-sub">
            Shots organize here into parallel generation waves (Wave 0, Wave 1, …), collapsed across split timeline slices.
          </p>
          <button type="button" className="tb primary" onClick={onAddFirstShot}>
            <Icon name="plus" />
            Add first shot
          </button>
        </div>
      </div>
    )
  }

  return (
    <div
      className="causal-view"
      role="region"
      aria-label="Causal generation order view"
      onClick={() => {
        setCycleMenuEdge(null)
        onSelectShot(null)
      }}
    >
      {cycle && (
        <div
          className="causal-cycle-banner"
          role="alert"
          onClick={(e) => e.stopPropagation()}
        >
          <div className="causal-cycle-summary">
            <strong>⚠ Dependency cycle:</strong>{" "}
            <span>
              {cycle.cycleShots
                .map((id) => shotDisplayLabel(shotById(plan, id) ?? { id, frames: 1, prompt: "" }))
                .join(" → ")}
            </span>
          </div>
          <div className="causal-cycle-actions">
            {cycle.participatingEdges.map((edge) => (
              <button
                key={edge.id}
                type="button"
                className="tb causal-break-btn"
                onClick={() => {
                  onBreakEdge(edge)
                  setCycleMenuEdge(null)
                }}
              >
                Unlink: {describeDependencyEdge(plan, edge)}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="causal-canvas-scroll">
        <div
          className="causal-stage"
          style={{ width: layout.width, height: layout.height }}
        >
          {/* Wave column backgrounds + headers */}
          {layout.columns.map((col) => (
            <div
              key={`${col.index}:${col.title}`}
              className={`causal-wave-col${col.isCycle ? " is-cycle" : ""}`}
              style={{ left: col.x - 10, width: col.width + 20, height: layout.height - 12 }}
              data-wave-index={col.index}
              data-cycle-col={col.isCycle || undefined}
            >
              <div className="causal-wave-head">
                <strong>{col.title}</strong>
                <span>{col.subtitle}</span>
              </div>
            </div>
          ))}

          {/* Directed SVG Bezier edges */}
          <svg
            className="causal-edges-svg"
            width={layout.width}
            height={layout.height}
            viewBox={`0 0 ${layout.width} ${layout.height}`}
            aria-label="Shot dependency edges"
          >
            <defs>
              <marker
                id={continueMarkerId}
                viewBox="0 0 8 8"
                refX="7"
                refY="4"
                markerWidth="6"
                markerHeight="6"
                orient="auto"
              >
                <path d="M 1 1 L 7 4 L 1 7 Z" fill="var(--dep-upstream)" />
              </marker>
              <marker
                id={refMarkerId}
                viewBox="0 0 8 8"
                refX="7"
                refY="4"
                markerWidth="6"
                markerHeight="6"
                orient="auto"
              >
                <path d="M 1.5 1.5 L 6.5 4 L 1.5 6.5" fill="none" stroke="var(--select)" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
              </marker>
              <marker
                id={upstreamMarkerId}
                viewBox="0 0 8 8"
                refX="7"
                refY="4"
                markerWidth="6"
                markerHeight="6"
                orient="auto"
              >
                <path d="M 1 1 L 7 4 L 1 7 Z" fill="var(--dep-upstream)" />
              </marker>
              <marker
                id={downstreamMarkerId}
                viewBox="0 0 8 8"
                refX="7"
                refY="4"
                markerWidth="6"
                markerHeight="6"
                orient="auto"
              >
                <path d="M 1 1 L 7 4 L 1 7 Z" fill="var(--dep-downstream)" />
              </marker>
              <marker
                id={cycleMarkerId}
                viewBox="0 0 8 8"
                refX="7"
                refY="4"
                markerWidth="6"
                markerHeight="6"
                orient="auto"
              >
                <path d="M 1 1 L 7 4 L 1 7 Z" fill="var(--bad)" />
              </marker>
            </defs>

            {layout.edges.map((e) => {
              const isHovered = hoveredEdgeId === e.id
              const isUpstreamEdge = Boolean(
                highlight &&
                  (e.toShot === highlight.activeShotId || highlight.upAll.has(e.toShot)) &&
                  highlight.upAll.has(e.fromShot),
              )
              const isDownstreamEdge = Boolean(
                highlight &&
                  (e.fromShot === highlight.activeShotId || highlight.downAll.has(e.fromShot)) &&
                  highlight.downAll.has(e.toShot),
              )
              const isDimmed = Boolean(
                highlight?.hasChain && !e.isCycle && !isUpstreamEdge && !isDownstreamEdge,
              )

              const stroke = e.isCycle
                ? "var(--bad)"
                : isDownstreamEdge
                  ? "var(--dep-downstream)"
                  : isUpstreamEdge
                    ? "var(--dep-upstream)"
                    : e.kind === "continue_from"
                      ? "var(--dep-upstream)"
                      : "var(--select)"
              const markerEnd = e.isCycle
                ? `url(#${cycleMarkerId})`
                : isDownstreamEdge
                  ? `url(#${downstreamMarkerId})`
                  : isUpstreamEdge
                    ? `url(#${upstreamMarkerId})`
                    : e.kind === "continue_from"
                      ? `url(#${continueMarkerId})`
                      : `url(#${refMarkerId})`
              const strokeDasharray = e.kind === "frame_ref" && !e.isCycle ? "6 4" : undefined
              const strokeWidth = e.isCycle
                ? 2.6
                : isHovered || isUpstreamEdge || isDownstreamEdge
                  ? 2.5
                  : 2

              return (
                <g
                  key={e.id}
                  className={[
                    "causal-edge",
                    `causal-edge-${e.kind}`,
                    e.isCycle && "is-cycle",
                    isUpstreamEdge && "is-upstream",
                    isDownstreamEdge && "is-downstream",
                    isDimmed && "dimmed",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  data-edge-kind={e.kind}
                  data-edge-cycle={e.isCycle || undefined}
                  onPointerEnter={() => setHoveredEdgeId(e.id)}
                  onPointerLeave={() => setHoveredEdgeId((cur) => (cur === e.id ? null : cur))}
                  onClick={(ev) => {
                    ev.stopPropagation()
                    if (e.isCycle) {
                      setCycleMenuEdge((cur) => (cur?.id === e.id ? null : e))
                    } else {
                      onSelectShot(e.fromShot)
                    }
                  }}
                >
                  <path d={e.d} fill="none" stroke="transparent" strokeWidth={14} className="causal-edge-hit" />
                  <path
                    d={e.d}
                    fill="none"
                    stroke={stroke}
                    strokeWidth={strokeWidth}
                    strokeDasharray={strokeDasharray}
                    markerEnd={markerEnd}
                    className="causal-edge-path"
                  />
                  <circle cx={e.x1} cy={e.y1} r={3} fill={stroke} />
                </g>
              )
            })}
          </svg>

          {/* Edge badges */}
          {layout.edges.map((e) => {
            const isUpstreamEdge = Boolean(
              highlight &&
                (e.toShot === highlight.activeShotId || highlight.upAll.has(e.toShot)) &&
                highlight.upAll.has(e.fromShot),
            )
            const isDownstreamEdge = Boolean(
              highlight &&
                (e.fromShot === highlight.activeShotId || highlight.downAll.has(e.fromShot)) &&
                highlight.downAll.has(e.toShot),
            )
            const isDimmed = Boolean(
              highlight?.hasChain && !e.isCycle && !isUpstreamEdge && !isDownstreamEdge,
            )
            const toneClass = e.isCycle
              ? "is-cycle"
              : isDownstreamEdge
                ? "is-downstream"
                : isUpstreamEdge
                  ? "is-upstream"
                  : e.kind === "continue_from"
                    ? "is-continue"
                    : "is-ref"
            return (
              <button
                key={`badge:${e.id}`}
                type="button"
                className={`causal-edge-badge ${toneClass}${isDimmed ? " dimmed" : ""}`}
                style={{ left: e.midX, top: e.midY }}
                title={e.isCycle ? `Cycle edge — click to unlink` : describeDependencyEdge(plan, e.edge)}
                onPointerEnter={() => setHoveredEdgeId(e.id)}
                onPointerLeave={() => setHoveredEdgeId((cur) => (cur === e.id ? null : cur))}
                onClick={(ev) => {
                  ev.stopPropagation()
                  if (e.isCycle) {
                    setCycleMenuEdge((cur) => (cur?.id === e.id ? null : e))
                  } else {
                    onSelectShot(e.fromShot)
                  }
                }}
              >
                {e.isCycle ? `⚠ ${e.badge}` : e.badge}
              </button>
            )
          })}

          {/* Inline Break-Cycle Popover when clicking a red cycle edge */}
          {cycleMenuEdge && (
            <div
              className="dep-cycle-popover causal-cycle-popover canvas-control"
              role="dialog"
              aria-label="Break dependency cycle edge"
              style={{
                left: Math.max(8, Math.min(Math.max(8, layout.width - 308), cycleMenuEdge.midX - 144)),
                top: Math.max(8, Math.min(Math.max(8, layout.height - 140), cycleMenuEdge.midY + 14)),
              }}
              onClick={(ev) => ev.stopPropagation()}
            >
              <div className="dep-cycle-head">
                <strong>Break cycle edge</strong>
                <button type="button" className="iconb" aria-label="Close" onClick={() => setCycleMenuEdge(null)}>
                  ×
                </button>
              </div>
              <button
                type="button"
                className="tb causal-break-btn"
                onClick={() => {
                  onBreakEdge(cycleMenuEdge.edge)
                  setCycleMenuEdge(null)
                }}
              >
                {describeDependencyEdge(plan, cycleMenuEdge.edge)}
              </button>
            </div>
          )}

          {/* Compact Shot Cards (1 node per Shot across all Razor splits) */}
          {layout.nodes.map((node) => {
            const { shot, slices } = node
            const colorIdx = shotColorIndex(plan, shot.id)
            const status = statusByShot.get(shot.id) ?? "draft"
            const blockers = waitingMap.get(shot.id) ?? []
            const isSelected = selectedShotId === shot.id
            const isHovered = hoveredShotId === shot.id
            const isUpstream = Boolean(highlight?.upAll.has(shot.id))
            const isDownstream = Boolean(highlight?.downAll.has(shot.id))
            const isDimmed = Boolean(
              highlight?.hasChain && !node.inCycle && !highlight.related.has(shot.id),
            )
            const isShort = shot.frames < MIN_RECOMMENDED_SHOT_FRAMES
            const durationS = (shot.frames / fps).toFixed(1)
            const takeSrc = shot.take ? takeByDigest.get(shot.take.video_sha256) : undefined
            const editLocked = isEditShot(plan, shot.id)
            const canContinue = shot.frames >= 22 && !editLocked
            const continueTitle = editLocked
              ? "Edit Source shots cannot be continued directly"
              : shot.frames < 22
                ? "Shot must be at least 22 frames to continue motion"
                : `Add a new shot continuing motion from ${shotDisplayLabel(shot)}`

            return (
              <article
                key={shot.id}
                className={[
                  "causal-card",
                  isSelected && "selected",
                  isHovered && "hovered",
                  isUpstream && "is-upstream",
                  isDownstream && (blastRadiusMode ? "is-blast" : "is-downstream"),
                  node.inCycle && "in-cycle",
                  isDimmed && "dimmed",
                ]
                  .filter(Boolean)
                  .join(" ")}
                style={
                  {
                    left: node.x,
                    top: node.y,
                    width: node.width,
                    height: node.height,
                    "--shot-color": `var(--shot-${colorIdx})`,
                  } as CSSProperties
                }
                data-shot-id={shot.id}
                data-wave-index={node.waveIndex}
                onPointerEnter={() => onHoverShot(shot.id)}
                onPointerLeave={() => onHoverShot(null)}
                onClick={(ev) => {
                  ev.stopPropagation()
                  onSelectShot(shot.id)
                }}
              >
                <div className="causal-card-head">
                  <span className="causal-card-title" title={shotDisplayLabel(shot)}>
                    {shotDisplayLabel(shot)}
                  </span>
                  <span className={`causal-card-dur${isShort ? " warn" : ""}`}>
                    {durationS}s
                  </span>
                  <span
                    className={`causal-status-pill status-${blockers.length > 0 ? "waiting" : status}`}
                    title={statusPillLabel(status, blockers, plan)}
                  >
                    {statusPillLabel(status, blockers, plan)}
                  </span>
                </div>

                <div className="causal-card-body">
                  {takeSrc && (
                    <div className="causal-card-thumb" aria-hidden>
                      <Thumb sha256={takeSrc.file.sha256} cardWidth={112} exact />
                    </div>
                  )}
                  <p className={`causal-card-prompt${shot.prompt.trim() ? "" : " empty"}`}>
                    {shot.prompt.trim() || "No script yet — click to write prompt…"}
                  </p>
                </div>

                <div className="causal-card-slices" title={node.sliceHeaderSummary}>
                  {slices.length > 1 && (
                    <span className="causal-slice-count">{slices.length} clips</span>
                  )}
                  {slices.length === 0 ? (
                    <span className="causal-slice-unplaced">Unplaced</span>
                  ) : (
                    slices.map((slice) => (
                      <button
                        key={slice.clipId}
                        type="button"
                        className="causal-slice-pill"
                        title={`Switch to Timeline at ${slice.pillLabel}`}
                        onClick={(ev) => {
                          ev.stopPropagation()
                          onJumpToSlice(shot.id, slice.clipId, slice.at)
                        }}
                      >
                        {slice.pillLabel}
                      </button>
                    ))
                  )}
                </div>

                <div className="causal-card-actions">
                  <button
                    type="button"
                    className="tb causal-action-btn"
                    disabled={!canContinue}
                    title={continueTitle}
                    onClick={(ev) => {
                      ev.stopPropagation()
                      onContinueShot(shot.id)
                    }}
                  >
                    + Continue
                  </button>
                  <button
                    type="button"
                    className="tb causal-action-btn"
                    disabled={!canRender || !shot.prompt.trim()}
                    title={
                      !shot.prompt.trim()
                        ? "Add a script before rendering"
                        : shot.take
                          ? `Regenerate ${shotDisplayLabel(shot)} (highlights downstream blast radius)`
                          : `Render ${shotDisplayLabel(shot)}`
                    }
                    onMouseEnter={() => {
                      onHoverShot(shot.id)
                      onHoverRender(true)
                    }}
                    onMouseLeave={() => onHoverRender(false)}
                    onClick={(ev) => {
                      ev.stopPropagation()
                      onRenderShot(shot.id)
                    }}
                  >
                    {shot.take ? "↻ Regenerate" : "▶ Render"}
                  </button>
                </div>
              </article>
            )
          })}
        </div>
      </div>
    </div>
  )
}
