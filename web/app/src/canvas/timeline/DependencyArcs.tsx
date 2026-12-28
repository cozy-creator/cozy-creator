import { useId, useState } from "react"
import { ARC_LANE_HEIGHT, shotById, shotDisplayLabel, type VideoPlanV2 } from "./videoPlan"
import type { ArcGeometry, CycleDiagnostics, DepEdge } from "./timelineGraph"

export interface DependencyArcsProps {
  readonly plan: VideoPlanV2
  readonly width: number
  readonly arcs: readonly ArcGeometry[]
  readonly cycle: CycleDiagnostics | null
  readonly onBreakEdge?: (edge: DepEdge) => void
  readonly onSelectShot?: (shotId: string) => void
}

function edgeDescription(plan: VideoPlanV2, edge: DepEdge): string {
  const from = shotById(plan, edge.fromShot)
  const to = shotById(plan, edge.toShot)
  const fromLabel = from ? shotDisplayLabel(from) : edge.fromShot
  const toLabel = to ? shotDisplayLabel(to) : edge.toShot
  if (edge.kind === "continue_from") {
    return `Switch ${toLabel} seam from Continue (${fromLabel}) to Hard Cut`
  }
  const sel = edge.selector
    ? edge.selector.by === "last"
      ? "last"
      : edge.selector.by === "frame"
        ? `f${edge.selector.frame}`
        : `${edge.selector.at_s}s`
    : "frame"
  if (edge.sourceKind === "keyframe") {
    return `Remove <${edge.fromShot}:${sel}> keyframe from ${toLabel}`
  }
  if (edge.sourceKind === "prompt") {
    return `Remove <${edge.fromShot}:${sel}> mention from ${toLabel} script`
  }
  return `Remove <${edge.fromShot}:${sel}> from ${toLabel} Reference Tray`
}

/**
 * Option 2 hover/select curved SVG dependency arcs (`cl-1847` §4).
 * Reserves a fixed `44px` band directly above `V2`/`V1` so showing or hiding arcs causes exact `0px` layout shift.
 * Renders zero arcs when idle unless a cycle error exists.
 */
export function DependencyArcs({
  plan,
  width,
  arcs,
  cycle,
  onBreakEdge,
  onSelectShot,
}: DependencyArcsProps) {
  const [hoveredArcId, setHoveredArcId] = useState<string | null>(null)
  const [cycleMenuOpen, setCycleMenuOpen] = useState(false)
  const markerUid = useId()
  const upstreamMarkerId = `${markerUid}-upstream`
  const downstreamMarkerId = `${markerUid}-downstream`
  const cycleMarkerId = `${markerUid}-cycle`

  const cycleArc = arcs.find((a) => a.role === "cycle")

  return (
    <div
      className="dep-arc-lane"
      style={{ width, height: ARC_LANE_HEIGHT }}
      data-arc-count={arcs.length}
      data-has-cycle={cycle ? "true" : undefined}
    >
      <svg
        className="dep-arc-svg"
        width={Math.max(1, width)}
        height={ARC_LANE_HEIGHT}
        viewBox={`0 0 ${Math.max(1, width)} ${ARC_LANE_HEIGHT}`}
        aria-hidden={arcs.length === 0}
      >
        <defs>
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
            <path d="M 1.5 1.5 L 6.5 4 L 1.5 6.5" fill="none" stroke="var(--dep-downstream)" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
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
        {arcs.map((arc) => {
          const isHovered = hoveredArcId === arc.id
          const isCycle = arc.role === "cycle"
          const isUpstream = arc.role === "upstream"
          const isDownstream = arc.role === "downstream" || arc.role === "downstream_transitive"
          const isLinked = arc.role === "linked"
          const stroke = isCycle
            ? "var(--bad)"
            : isUpstream
              ? "var(--dep-upstream)"
              : isDownstream
                ? "var(--dep-downstream)"
                : "var(--dep-linked)"
          const strokeWidth = isCycle ? 2.5 : arc.role === "downstream_transitive" ? 1.5 : isHovered ? 2.6 : 2
          const dash =
            isDownstream
              ? "5 3"
              : isLinked
                ? "3 3"
                : undefined
          const markerEnd = isCycle
            ? `url(#${cycleMarkerId})`
            : isUpstream
              ? `url(#${upstreamMarkerId})`
              : isDownstream
                ? `url(#${downstreamMarkerId})`
                : undefined
          const opacity = arc.role === "downstream_transitive" ? 0.65 : 1

          return (
            <g
              key={arc.id}
              className={`dep-arc dep-arc-${arc.role} dep-arc-kind-${arc.kind}${isHovered ? " hovered" : ""}`}
              data-arc-role={arc.role}
              data-arc-kind={arc.kind}
              opacity={opacity}
              onPointerEnter={() => setHoveredArcId(arc.id)}
              onPointerLeave={() => setHoveredArcId((cur) => (cur === arc.id ? null : cur))}
              onClick={(e) => {
                e.stopPropagation()
                if (isCycle) setCycleMenuOpen((open) => !open)
                else if (isUpstream) onSelectShot?.(arc.fromShot)
                else if (isDownstream) onSelectShot?.(arc.toShot)
              }}
            >
              <path d={arc.d} fill="none" stroke="transparent" strokeWidth={12} className="dep-arc-hit" />
              <path
                d={arc.d}
                fill="none"
                stroke={stroke}
                strokeWidth={strokeWidth}
                strokeDasharray={dash}
                markerEnd={markerEnd}
                className="dep-arc-path"
              />
              <circle cx={arc.x1} cy={arc.y1 - 2} r={3} fill={stroke} />
              {isLinked && <circle cx={arc.x2} cy={arc.y2 - 2} r={3} fill={stroke} />}
            </g>
          )
        })}
      </svg>

      {arcs.map((arc) => {
        const show = arc.showLabel || hoveredArcId === arc.id
        if (!show) return null
        if (arc.role === "cycle" && arc !== cycleArc) return null
        return (
          <button
            key={`pill:${arc.id}`}
            type="button"
            className={`dep-arc-pill dep-arc-pill-${arc.role}`}
            style={{ left: arc.midX, top: Math.max(2, Math.min(ARC_LANE_HEIGHT - 20, arc.midY - 9)) }}
            onPointerDown={(e) => e.stopPropagation()}
            onClick={(e) => {
              e.stopPropagation()
              if (arc.role === "cycle") setCycleMenuOpen((open) => !open)
              else if (arc.role === "upstream") onSelectShot?.(arc.fromShot)
              else if (arc.role === "downstream" || arc.role === "downstream_transitive") onSelectShot?.(arc.toShot)
            }}
          >
            {arc.role === "cycle" ? "⚠ Cycle — Unlink" : arc.label}
          </button>
        )
      })}

      {cycle && cycleMenuOpen && onBreakEdge && (
        <div
          className="dep-cycle-popover canvas-control"
          role="dialog"
          aria-label="Break dependency cycle"
          style={{ left: Math.max(8, Math.min(Math.max(8, width - 300), (cycleArc?.midX ?? 120) - 140)) }}
          onPointerDown={(e) => e.stopPropagation()}
        >
          <div className="dep-cycle-head">
            <strong>Dependency cycle detected</strong>
            <button type="button" className="iconb" aria-label="Close" onClick={() => setCycleMenuOpen(false)}>
              ×
            </button>
          </div>
          <p className="dep-cycle-chain">
            {cycle.cycleShots
              .map((id) => shotDisplayLabel(shotById(plan, id) ?? { id, frames: 1, prompt: "" }))
              .join(" → ")}
          </p>
          <ul className="dep-cycle-edges">
            {cycle.participatingEdges.map((edge) => (
              <li key={edge.id}>
                <button
                  type="button"
                  className="tb"
                  onClick={() => {
                    onBreakEdge(edge)
                    setCycleMenuOpen(false)
                  }}
                >
                  {edgeDescription(plan, edge)}
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
