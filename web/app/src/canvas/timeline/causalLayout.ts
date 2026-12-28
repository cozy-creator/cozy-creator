// Pure deterministic Wave layout, editorial slice summaries, and SVG Bezier edge derivation
// for the Causal / Generation-Order View (`cl-1847` Owner decision 2026-12-28).
import {
  buildDependencyGraph,
  topoSchedule,
  type CycleDiagnostics,
  type DepEdge,
  type DepEdgeKind,
  type DependencyGraph,
} from "./timelineGraph"
import {
  clipsForShot,
  rateOf,
  shotById,
  shotNameKey,
  type Shot,
  type VideoPlanV2,
  type VideoTrack,
} from "./videoPlan"

export const CAUSAL_CARD_WIDTH = 256
export const CAUSAL_CARD_HEIGHT = 156
export const CAUSAL_COL_GAP = 88
export const CAUSAL_ROW_GAP = 20
export const CAUSAL_PAD_X = 24
export const CAUSAL_PAD_Y = 48

export interface EditorialSliceSummary {
  readonly clipId: string
  readonly track: VideoTrack
  readonly at: number
  readonly end: number
  readonly inFrame: number
  readonly outFrame: number
  readonly timeRange: string
  readonly pillLabel: string
}

export interface CausalNodeLayout {
  readonly shotId: string
  readonly shot: Shot
  readonly waveIndex: number
  readonly rowIndex: number
  readonly inCycle: boolean
  readonly x: number
  readonly y: number
  readonly width: number
  readonly height: number
  readonly slices: readonly EditorialSliceSummary[]
  readonly sliceHeaderSummary: string
}

export interface CausalWaveColumn {
  readonly index: number
  readonly title: string
  readonly subtitle: string
  readonly isCycle: boolean
  readonly x: number
  readonly width: number
  readonly shotIds: readonly string[]
}

export interface CausalEdgeLayout {
  readonly id: string
  readonly edge: DepEdge
  readonly fromShot: string
  readonly toShot: string
  readonly kind: DepEdgeKind
  readonly isCycle: boolean
  readonly badge: string
  readonly x1: number
  readonly y1: number
  readonly x2: number
  readonly y2: number
  readonly d: string
  readonly midX: number
  readonly midY: number
}

export interface CausalGraphLayout {
  readonly columns: readonly CausalWaveColumn[]
  readonly nodes: readonly CausalNodeLayout[]
  readonly nodeByShotId: ReadonlyMap<string, CausalNodeLayout>
  readonly edges: readonly CausalEdgeLayout[]
  readonly cycle: CycleDiagnostics | null
  readonly width: number
  readonly height: number
}

function formatShortTime(frame: number, fps: number): string {
  const safeSeconds = Math.max(0, frame / Math.max(1, fps))
  const mins = Math.floor(safeSeconds / 60)
  const secs = Math.floor(safeSeconds % 60)
  return `${mins}:${String(secs).padStart(2, "0")}`
}

/** Build clickable editorial slice pills and summary string for one Shot (collapsed across Razor splits). */
export function summarizeEditorialSlices(
  plan: VideoPlanV2,
  shotId: string,
): { readonly slices: readonly EditorialSliceSummary[]; readonly headerSummary: string } {
  const fps = rateOf(plan)
  const rawClips = clipsForShot(plan, shotId)
  const slices: EditorialSliceSummary[] = rawClips.map((c) => {
    const track: VideoTrack = c.track ?? "V1"
    const end = c.at + (c.out - c.in)
    const startStr = formatShortTime(c.at, fps)
    const endStr = formatShortTime(end, fps)
    const timeRange = `${startStr}–${endStr}`
    return {
      clipId: c.id,
      track,
      at: c.at,
      end,
      inFrame: c.in,
      outFrame: c.out,
      timeRange,
      pillLabel: `${track} ${timeRange}`,
    }
  })

  if (slices.length === 0) {
    return { slices, headerSummary: "Unplaced" }
  }
  const starts = slices.map((s) => formatShortTime(s.at, fps)).join(", ")
  const noun = slices.length === 1 ? "clip" : "clips"
  return { slices, headerSummary: `${slices.length} ${noun} · ${starts}` }
}

/** Concise badge label for a directed edge in the Causal graph (`Continue · 22f`, `@ 2.0s`, `Pin @ 4.0s`). */
export function formatCausalEdgeBadge(edge: DepEdge): string {
  if (edge.kind === "continue_from") {
    return `Continue · ${edge.carriedFrames ?? 22}f`
  }
  if (edge.sourceKind === "keyframe" && edge.keyframeAtS !== undefined) {
    return `Pin @ ${edge.keyframeAtS.toFixed(1)}s`
  }
  if (edge.selector) {
    if (edge.selector.by === "last") return "@ last"
    if (edge.selector.by === "frame") return `@ f${edge.selector.frame}`
    return `@ ${edge.selector.at_s.toFixed(1)}s`
  }
  return "Frame ref"
}

function shotEditorialSortKey(plan: VideoPlanV2): Map<string, readonly [number, string]> {
  const earliest = new Map<string, number>()
  for (const clip of plan.clips) {
    const key = shotNameKey(clip.shot_id)
    const prev = earliest.get(key)
    earliest.set(key, prev === undefined ? clip.at : Math.min(prev, clip.at))
  }
  const map = new Map<string, readonly [number, string]>()
  for (const shot of plan.shots) {
    map.set(shot.id, [earliest.get(shotNameKey(shot.id)) ?? Number.MAX_SAFE_INTEGER, shot.id])
  }
  return map
}

function compareKeys(a: readonly [number, string], b: readonly [number, string]): number {
  return a[0] - b[0] || a[1].localeCompare(b[1])
}

/**
 * Compute deterministic left-to-right Wave columns + Shot card coordinates + SVG Bezier edge
 * geometry for the Causal / Generation-Order View.
 * - Strictly 1 node per `Shot` (Razor-split clips collapse into slice pills on the Shot card).
 * - Parallelizable shots share a wave column (`Wave 0`, `Wave 1`, ...).
 * - If a cycle exists, acyclic upstream waves stay intact, cycle shots group in a highlighted
 *   `⚠ Cycle` column, and any downstream-of-cycle shots follow cleanly to the right.
 */
export function computeCausalLayout(
  plan: VideoPlanV2,
  prebuiltGraph?: DependencyGraph,
): CausalGraphLayout {
  const graph = prebuiltGraph ?? buildDependencyGraph(plan)
  if (plan.shots.length === 0) {
    return {
      columns: [],
      nodes: [],
      nodeByShotId: new Map(),
      edges: [],
      cycle: null,
      width: 0,
      height: 0,
    }
  }

  const schedule = topoSchedule(plan, graph)
  const sortKeys = shotEditorialSortKey(plan)
  const cmp = (a: string, b: string) =>
    compareKeys(sortKeys.get(a) ?? [Number.MAX_SAFE_INTEGER, a], sortKeys.get(b) ?? [Number.MAX_SAFE_INTEGER, b])

  const rawColumns: Array<{ shotIds: string[]; isCycle: boolean; title: string; subtitle: string }> = []
  const cycleShotSet = new Set<string>()
  const cycleEdgeIds = new Set<string>()
  const cycle: CycleDiagnostics | null = schedule.ok ? null : schedule.cycle

  if (schedule.ok) {
    schedule.waves.forEach((waveIds, idx) => {
      rawColumns.push({
        shotIds: [...waveIds],
        isCycle: false,
        title: `Wave ${idx}`,
        subtitle: waveIds.length > 1 ? `${waveIds.length} parallel` : "1 shot",
      })
    })
  } else {
    for (const id of schedule.cycle.cycleShots) cycleShotSet.add(id)
    for (const edge of schedule.cycle.participatingEdges) cycleEdgeIds.add(edge.id)

    // Peel all acyclic leading waves via Kahn's algorithm
    const inDegree = new Map<string, number>()
    const downstream = new Map<string, Set<string>>()
    const uniqueArcs = new Set<string>()
    for (const id of graph.shotIds) {
      inDegree.set(id, 0)
      downstream.set(id, new Set())
    }
    for (const edge of graph.edges) {
      const arcKey = `${edge.fromShot}\u0000${edge.toShot}`
      if (uniqueArcs.has(arcKey)) continue
      uniqueArcs.add(arcKey)
      inDegree.set(edge.toShot, (inDegree.get(edge.toShot) ?? 0) + 1)
      downstream.get(edge.fromShot)?.add(edge.toShot)
    }

    const placed = new Set<string>()
    let wave = [...inDegree.entries()]
      .filter(([, deg]) => deg === 0)
      .map(([id]) => id)
      .sort(cmp)
    let waveNum = 0
    while (wave.length > 0) {
      const nextWave: string[] = []
      for (const u of wave) placed.add(u)
      for (const u of wave) {
        for (const v of downstream.get(u) ?? []) {
          const nextDeg = Math.max(0, (inDegree.get(v) ?? 0) - 1)
          inDegree.set(v, nextDeg)
          if (nextDeg === 0) nextWave.push(v)
        }
      }
      rawColumns.push({
        shotIds: wave,
        isCycle: false,
        title: `Wave ${waveNum}`,
        subtitle: wave.length > 1 ? `${wave.length} parallel` : "1 shot",
      })
      waveNum += 1
      nextWave.sort(cmp)
      wave = nextWave
    }

    // Group participating cycle shots into the highlighted `⚠ Cycle` fallback column
    const cycleGroup = [...cycleShotSet].filter((id) => !placed.has(id)).sort(cmp)
    const cycleColIndex = rawColumns.length
    rawColumns.push({
      shotIds: cycleGroup,
      isCycle: true,
      title: "⚠ Cycle",
      subtitle: `${cycleGroup.length} in cycle`,
    })
    for (const u of cycleGroup) {
      placed.add(u)
      for (const v of downstream.get(u) ?? []) {
        inDegree.set(v, Math.max(0, (inDegree.get(v) ?? 0) - 1))
      }
    }

    // Peel any acyclic shots strictly downstream of the cycle into trailing columns
    let trailingWave = graph.shotIds
      .filter((id) => !placed.has(id) && (inDegree.get(id) ?? 0) === 0)
      .sort(cmp)
    while (trailingWave.length > 0) {
      const nextWave: string[] = []
      for (const u of trailingWave) placed.add(u)
      for (const u of trailingWave) {
        for (const v of downstream.get(u) ?? []) {
          const nextDeg = Math.max(0, (inDegree.get(v) ?? 0) - 1)
          inDegree.set(v, nextDeg)
          if (nextDeg === 0 && !placed.has(v)) nextWave.push(v)
        }
      }
      rawColumns.push({
        shotIds: trailingWave,
        isCycle: false,
        title: `Wave ${waveNum + 1}`,
        subtitle: trailingWave.length > 1 ? `${trailingWave.length} blocked` : "Blocked by cycle",
      })
      waveNum += 1
      nextWave.sort(cmp)
      trailingWave = nextWave
    }

    // If a second disjoint cycle also exists, place remaining unplaced shots inside the `⚠ Cycle` column
    const leftover = graph.shotIds.filter((id) => !placed.has(id)).sort(cmp)
    if (leftover.length > 0) {
      const cycleCol = rawColumns[cycleColIndex]!
      for (const id of leftover) {
        cycleShotSet.add(id)
        cycleCol.shotIds.push(id)
      }
      cycleCol.shotIds.sort(cmp)
      cycleCol.subtitle = `${cycleCol.shotIds.length} in cycle`
    }
  }

  // Assign deterministic coordinates for every column and every Shot node
  const columns: CausalWaveColumn[] = []
  const nodes: CausalNodeLayout[] = []
  const nodeByShotId = new Map<string, CausalNodeLayout>()
  let maxBottom = 0

  rawColumns.forEach((col, colIndex) => {
    const x = CAUSAL_PAD_X + colIndex * (CAUSAL_CARD_WIDTH + CAUSAL_COL_GAP)
    columns.push({
      index: colIndex,
      title: col.title,
      subtitle: col.subtitle,
      isCycle: col.isCycle,
      x,
      width: CAUSAL_CARD_WIDTH,
      shotIds: col.shotIds,
    })

    col.shotIds.forEach((shotId, rowIndex) => {
      const shot = shotById(plan, shotId)
      if (!shot) return
      const y = CAUSAL_PAD_Y + rowIndex * (CAUSAL_CARD_HEIGHT + CAUSAL_ROW_GAP)
      const { slices, headerSummary } = summarizeEditorialSlices(plan, shot.id)
      const node: CausalNodeLayout = {
        shotId: shot.id,
        shot,
        waveIndex: colIndex,
        rowIndex,
        inCycle: cycleShotSet.has(shot.id),
        x,
        y,
        width: CAUSAL_CARD_WIDTH,
        height: CAUSAL_CARD_HEIGHT,
        slices,
        sliceHeaderSummary: headerSummary,
      }
      nodes.push(node)
      nodeByShotId.set(shot.id, node)
      maxBottom = Math.max(maxBottom, y + CAUSAL_CARD_HEIGHT)
    })
  })

  // Stagger vertical ports cleanly when multiple edges leave or enter the same card
  const outEdgesByShot = new Map<string, DepEdge[]>()
  const inEdgesByShot = new Map<string, DepEdge[]>()
  for (const edge of graph.edges) {
    if (!nodeByShotId.has(edge.fromShot) || !nodeByShotId.has(edge.toShot)) continue
    const outList = outEdgesByShot.get(edge.fromShot) ?? []
    outList.push(edge)
    outEdgesByShot.set(edge.fromShot, outList)
    const inList = inEdgesByShot.get(edge.toShot) ?? []
    inList.push(edge)
    inEdgesByShot.set(edge.toShot, inList)
  }

  const portY = (node: CausalNodeLayout, idx: number, total: number): number => {
    const center = node.y + node.height / 2
    if (total <= 1) return center
    const spread = Math.min(node.height - 44, (total - 1) * 18)
    const start = center - spread / 2
    return start + (spread * idx) / (total - 1)
  }

  const edges: CausalEdgeLayout[] = []
  let maxRight =
    CAUSAL_PAD_X +
    columns.length * CAUSAL_CARD_WIDTH +
    Math.max(0, columns.length - 1) * CAUSAL_COL_GAP +
    CAUSAL_PAD_X
  let sameColCounter = 0
  let backEdgeCounter = 0

  for (const edge of graph.edges) {
    const fromNode = nodeByShotId.get(edge.fromShot)
    const toNode = nodeByShotId.get(edge.toShot)
    if (!fromNode || !toNode) continue

    const outList = outEdgesByShot.get(edge.fromShot) ?? [edge]
    const inList = inEdgesByShot.get(edge.toShot) ?? [edge]
    const outIdx = Math.max(0, outList.indexOf(edge))
    const inIdx = Math.max(0, inList.indexOf(edge))

    const y1 = portY(fromNode, outIdx, outList.length)
    const y2 = portY(toNode, inIdx, inList.length)
    const isCycle = cycleEdgeIds.has(edge.id) || (fromNode.inCycle && toNode.inCycle)
    const badge = formatCausalEdgeBadge(edge)

    let x1: number
    let x2: number
    let d: string
    let midX: number
    let midY: number

    if (fromNode.waveIndex < toNode.waveIndex) {
      // Standard left-to-right causal edge
      x1 = fromNode.x + fromNode.width
      x2 = toNode.x
      const dx = Math.max(40, (x2 - x1) * 0.44)
      const skipsColumns = toNode.waveIndex - fromNode.waveIndex > 1
      const blockedMiddle =
        skipsColumns &&
        nodes.some(
          (n) =>
            n.waveIndex > fromNode.waveIndex &&
            n.waveIndex < toNode.waveIndex &&
            Math.min(y1, y2) < n.y + n.height + 6 &&
            Math.max(y1, y2) > n.y - 6,
        )
      if (blockedMiddle) {
        const arcOffset = y1 <= CAUSAL_PAD_Y + CAUSAL_CARD_HEIGHT ? -46 : 46
        const c1y = y1 + arcOffset
        const c2y = y2 + arcOffset
        d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)} ${c1y.toFixed(1)}, ${(x2 - dx).toFixed(1)} ${c2y.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`
        midX = (x1 + x2) / 2
        midY = 0.125 * y1 + 0.375 * c1y + 0.375 * c2y + 0.125 * y2
      } else {
        d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`
        midX = (x1 + x2) / 2
        midY = (y1 + y2) / 2
      }
    } else if (fromNode.waveIndex === toNode.waveIndex) {
      // Same-column edge (cycle members or self-loop): route cleanly along right gutter
      x1 = fromNode.x + fromNode.width
      x2 = toNode.x + toNode.width
      const loopX = x1 + 48 + sameColCounter * 18
      sameColCounter += 1
      maxRight = Math.max(maxRight, loopX + 40)
      if (fromNode.shotId === toNode.shotId) {
        const topY = y1 - 24
        const botY = y1 + 24
        d = `M ${x1.toFixed(1)} ${topY.toFixed(1)} C ${loopX.toFixed(1)} ${(topY - 12).toFixed(1)}, ${loopX.toFixed(1)} ${(botY + 12).toFixed(1)}, ${x2.toFixed(1)} ${botY.toFixed(1)}`
        midX = 0.25 * x1 + 0.75 * loopX
        midY = y1
      } else {
        d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${loopX.toFixed(1)} ${y1.toFixed(1)}, ${loopX.toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`
        midX = 0.25 * x1 + 0.75 * loopX
        midY = (y1 + y2) / 2
      }
    } else {
      // Right-to-left cycle back-edge: arch cleanly over the top channel
      x1 = fromNode.x
      x2 = toNode.x + toNode.width
      const archY = Math.max(16, Math.min(y1, y2) - 44 - backEdgeCounter * 16)
      backEdgeCounter += 1
      d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 - 44).toFixed(1)} ${archY.toFixed(1)}, ${(x2 + 44).toFixed(1)} ${archY.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`
      midX = (x1 + x2) / 2
      midY = 0.25 * ((y1 + y2) / 2) + 0.75 * archY
    }

    edges.push({
      id: edge.id,
      edge,
      fromShot: edge.fromShot,
      toShot: edge.toShot,
      kind: edge.kind,
      isCycle,
      badge,
      x1,
      y1,
      x2,
      y2,
      d,
      midX,
      midY,
    })
  }

  return {
    columns,
    nodes,
    nodeByShotId,
    edges,
    cycle,
    width: Math.max(360, Math.ceil(maxRight)),
    height: Math.max(220, Math.ceil(maxBottom + CAUSAL_PAD_X + 12)),
  }
}
