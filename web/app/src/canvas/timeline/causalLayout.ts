// Pure deterministic Wave layout, Tarjan SCC loop grouping, editorial slice summaries, and SVG
// Bezier edge derivation for the Causal / Generation-Order View (`cl-1847`).
import {
  buildDependencyGraph,
  findCyclicSccs,
  topoSchedule,
  type CycleDiagnostics,
  type CyclicScc,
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
  /** True iff this shot can reach itself (belongs to a cyclic SCC of size >= 2 or has a self-loop). */
  readonly inCycle: boolean
  /** 1-based loop group index when `inCycle` is true, else `null`. */
  readonly loopIndex: number | null
  /** True iff acyclic and waiting downstream of a cyclic SCC. */
  readonly blockedByCycle: boolean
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
  readonly isBlocked?: boolean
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
  /** True iff BOTH `fromShot` and `toShot` belong to the SAME cyclic SCC. */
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
  /** Every distinct cyclic strongly connected component (`Loop 1`, `Loop 2`, ...). */
  readonly loops: readonly CyclicScc[]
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
 * geometry for the Causal / Generation-Order View using exact Tarjan Strongly Connected Components:
 * - Strictly 1 node per `Shot` (Razor-split clips collapse into slice pills on the Shot card).
 * - Parallelizable acyclic shots share a wave column (`Wave 0`, `Wave 1`, ...).
 * - A shot has `inCycle === true` iff it can reach itself (SCC size >= 2 or self-loop).
 * - Each distinct cyclic SCC gets its own loop column (`Loop 1`, `Loop 2`, ...).
 * - An edge has `isCycle === true` iff BOTH `fromShot` and `toShot` belong to the SAME cyclic SCC.
 * - Acyclic shots that only wait downstream of a cyclic SCC are NOT `inCycle`, their incoming
 *   edges are NOT red, and they appear to the right in a dedicated `"Blocked"` column.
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
      loops: [],
      cycle: null,
      width: 0,
      height: 0,
    }
  }

  const schedule = topoSchedule(plan, graph)
  const scc = findCyclicSccs(plan, graph)
  const sortKeys = shotEditorialSortKey(plan)
  const cmp = (a: string, b: string) =>
    compareKeys(sortKeys.get(a) ?? [Number.MAX_SAFE_INTEGER, a], sortKeys.get(b) ?? [Number.MAX_SAFE_INTEGER, b])

  const rawColumns: Array<{
    shotIds: string[]
    isCycle: boolean
    isBlocked?: boolean
    title: string
    subtitle: string
  }> = []

  const loopIndexByShot = new Map<string, number>()
  const blockedShotSet = new Set<string>()

  if (scc.cyclicSccs.length === 0 && schedule.ok) {
    schedule.waves.forEach((waveIds, idx) => {
      rawColumns.push({
        shotIds: [...waveIds],
        isCycle: false,
        title: `Step ${idx + 1}`,
        subtitle: waveIds.length > 1 ? `${waveIds.length} at once` : "1 shot",
      })
    })
  } else {
    // 1. Place all unblocked acyclic SCCs into their exact topological Step columns (`Step 1`, `Step 2`, ...)
    const waveDepthByScc = new Map<number, number>()
    const wavesByDepth = new Map<number, string[]>()

    for (let i = 0; i < scc.sccs.length; i++) {
      if (scc.isCyclicScc[i] || scc.blockedByCycle[i]) continue
      let depth = 0
      for (const pred of scc.predecessors[i]!) {
        const predDepth = waveDepthByScc.get(pred)
        if (predDepth !== undefined) depth = Math.max(depth, predDepth + 1)
      }
      waveDepthByScc.set(i, depth)
      const list = wavesByDepth.get(depth) ?? []
      for (const id of scc.sccs[i]!) list.push(id)
      wavesByDepth.set(depth, list)
    }

    const sortedDepths = [...wavesByDepth.keys()].sort((a, b) => a - b)
    for (const depth of sortedDepths) {
      const waveIds = wavesByDepth.get(depth)!.sort(cmp)
      rawColumns.push({
        shotIds: waveIds,
        isCycle: false,
        title: `Step ${depth + 1}`,
        subtitle: waveIds.length > 1 ? `${waveIds.length} at once` : "1 shot",
      })
    }

    // 2. Place each distinct cyclic SCC in its own dedicated loop column (`Loop 1`, `Loop 2`, ...)
    for (const loop of scc.cyclicSccs) {
      for (const id of loop.shotIds) loopIndexByShot.set(id, loop.index)
      rawColumns.push({
        shotIds: [...loop.shotIds],
        isCycle: true,
        title: `Loop ${loop.index}`,
        subtitle: `${loop.shotIds.length} ${loop.shotIds.length === 1 ? "self-loop" : "in loop"}`,
      })
    }

    // 3. Place all acyclic shots waiting downstream of a cyclic SCC in a dedicated `"Blocked"` column
    const blockedDepthByScc = new Map<number, number>()
    const blockedShotPairs: Array<{ readonly id: string; readonly depth: number }> = []
    for (let i = 0; i < scc.sccs.length; i++) {
      if (!scc.blockedByCycle[i]) continue
      let depth = 0
      for (const pred of scc.predecessors[i]!) {
        if (scc.blockedByCycle[pred]) {
          depth = Math.max(depth, (blockedDepthByScc.get(pred) ?? 0) + 1)
        }
      }
      blockedDepthByScc.set(i, depth)
      for (const id of scc.sccs[i]!) {
        blockedShotSet.add(id)
        blockedShotPairs.push({ id, depth })
      }
    }
    if (blockedShotPairs.length > 0) {
      blockedShotPairs.sort((a, b) => a.depth - b.depth || cmp(a.id, b.id))
      const blockedIds = blockedShotPairs.map((p) => p.id)
      rawColumns.push({
        shotIds: blockedIds,
        isCycle: false,
        isBlocked: true,
        title: "Blocked",
        subtitle: blockedIds.length === 1 ? "Waits on loop" : `${blockedIds.length} waiting on loop`,
      })
    }
  }

  // Build CycleDiagnostics covering all cyclic SCCs when any loop exists
  const cycle: CycleDiagnostics | null =
    scc.cyclicSccs.length > 0
      ? {
          cycleShots: scc.cyclicSccs.flatMap((l) => l.shotIds),
          participatingEdges: scc.cyclicSccs.flatMap((l) => l.edges),
        }
      : null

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
      ...(col.isBlocked ? { isBlocked: true } : {}),
      x,
      width: CAUSAL_CARD_WIDTH,
      shotIds: col.shotIds,
    })

    col.shotIds.forEach((shotId, rowIndex) => {
      const shot = shotById(plan, shotId)
      if (!shot) return
      const y = CAUSAL_PAD_Y + rowIndex * (CAUSAL_CARD_HEIGHT + CAUSAL_ROW_GAP)
      const { slices, headerSummary } = summarizeEditorialSlices(plan, shot.id)
      const loopIndex = loopIndexByShot.get(shot.id) ?? null
      const node: CausalNodeLayout = {
        shotId: shot.id,
        shot,
        waveIndex: colIndex,
        rowIndex,
        inCycle: loopIndex !== null,
        loopIndex,
        blockedByCycle: blockedShotSet.has(shot.id),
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
  const sameColCounters = new Map<number, number>()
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
    const fromScc = scc.sccOf.get(edge.fromShot)
    const toScc = scc.sccOf.get(edge.toShot)
    // Red iff BOTH ends belong to the SAME cyclic SCC!
    const isCycle = fromScc !== undefined && fromScc === toScc && Boolean(scc.isCyclicScc[fromScc])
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
      // Same-column edge (cycle members, self-loop, or blocked chain inside Blocked column): route cleanly along right gutter
      const colCounter = sameColCounters.get(fromNode.waveIndex) ?? 0
      sameColCounters.set(fromNode.waveIndex, colCounter + 1)
      x1 = fromNode.x + fromNode.width
      x2 = toNode.x + toNode.width
      const loopX = x1 + 40 + colCounter * 16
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
    loops: scc.cyclicSccs,
    cycle,
    width: Math.max(360, Math.ceil(maxRight)),
    height: Math.max(220, Math.ceil(maxBottom + CAUSAL_PAD_X + 12)),
  }
}
