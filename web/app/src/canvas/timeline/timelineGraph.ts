// Pure dependency DAG, topological generation schedule, DFS/Kahn cycle detection,
// drag-reorder seam repair, and Option 2 SVG Bezier arc geometry (`cl-1847` §2.6 & §4).
import { formatFramePoint, framePointOf, stripRolePrefix } from "../ranges"
import { mentionsIn } from "../text"
import {
  ARC_LANE_HEIGHT,
  clipsForShot,
  editSourcesUnder,
  MAX_SHOT_FRAMES,
  parseShotFrameRef,
  plainShot,
  rateOf,
  resolveSelectorFrame,
  shotById,
  shotDisplayLabel,
  shotNameKey,
  timelineExtentFrames,
  type ContinueFrom,
  type FrameSelector,
  type Shot,
  type ShotBuildStatus,
  type ShotKeyframe,
  type TimelineClip,
  type VideoPlanV2,
  type VideoTrack,
} from "./videoPlan"

export type DepEdgeKind = "continue_from" | "frame_ref"
export type FrameRefSource = "keyframe" | "ref" | "prompt"

export interface DepEdge {
  /** Stable key identifying this exact dependency edge. */
  readonly id: string
  /** Upstream shot that must finish first. */
  readonly fromShot: string
  /** Downstream shot consuming `fromShot`. */
  readonly toShot: string
  readonly kind: DepEdgeKind
  readonly carriedFrames?: number
  readonly sourceKind?: FrameRefSource
  readonly selector?: FrameSelector
  readonly refIndex?: number
  readonly keyframeIndex?: number
  readonly keyframeAtS?: number
  /** Canonical JSON field path matching Rust `dag.rs` diagnostics. */
  readonly fieldPath: string
}

export interface DependencyGraph {
  readonly shotIds: readonly string[]
  readonly edges: readonly DepEdge[]
  readonly upstreamByShot: ReadonlyMap<string, readonly DepEdge[]>
  readonly downstreamByShot: ReadonlyMap<string, readonly DepEdge[]>
  /** Shots placed as 2+ split clip slices on the timeline (`Razor` linked clips). */
  readonly linkedClipGroups: ReadonlyMap<string, readonly TimelineClip[]>
}

export interface CycleDiagnostics {
  /** Elementary cycle `[s_0, s_1, ..., s_0]`. */
  readonly cycleShots: readonly string[]
  /** Every dependency edge connecting consecutive shots in `cycleShots`. */
  readonly participatingEdges: readonly DepEdge[]
}

export interface CyclicScc {
  /** 1-based loop group number (`1`, `2`, ...). */
  readonly index: number
  /** Deterministic sorted shot IDs belonging to this strongly connected loop. */
  readonly shotIds: readonly string[]
  /** Every dependency edge whose `fromShot` AND `toShot` both belong to this cyclic SCC. */
  readonly edges: readonly DepEdge[]
}

export interface TarjanSccAnalysis {
  /** All SCCs in topological condensation order (each component's members sorted deterministically). */
  readonly sccs: readonly (readonly string[])[]
  /** Map from `shotId` -> SCC index into `sccs`. */
  readonly sccOf: ReadonlyMap<string, number>
  /** Whether `sccs[i]` is cyclic (size >= 2 or has a self-loop `u -> u`). */
  readonly isCyclicScc: readonly boolean[]
  /** Distinct cyclic SCCs ordered deterministically (`Loop 1`, `Loop 2`, ...). */
  readonly cyclicSccs: readonly CyclicScc[]
  /** Acyclic SCCs strictly downstream of at least one cyclic SCC (blocked waiting on a loop). */
  readonly blockedByCycle: readonly boolean[]
  /** Condensed DAG predecessor SCC indices for each SCC `i`. */
  readonly predecessors: readonly (readonly number[])[]
  /** Condensed DAG successor SCC indices for each SCC `i`. */
  readonly successors: readonly (readonly number[])[]
}

export type ScheduleResult =
  | {
      readonly ok: true
      readonly waves: readonly (readonly string[])[]
      readonly order: readonly string[]
      readonly edges: readonly DepEdge[]
    }
  | {
      readonly ok: false
      readonly cycle: CycleDiagnostics
      readonly edges: readonly DepEdge[]
    }

export type ArcRole = "upstream" | "downstream" | "downstream_transitive" | "linked" | "cycle"
export type ArcKind = "continue_from" | "frame_ref" | "linked_clip"

export interface ArcGeometry {
  readonly id: string
  readonly role: ArcRole
  readonly kind: ArcKind
  readonly fromShot: string
  readonly toShot: string
  readonly x1: number
  readonly y1: number
  readonly x2: number
  readonly y2: number
  readonly cy: number
  readonly d: string
  readonly midX: number
  readonly midY: number
  readonly label: string
  readonly showLabel: boolean
  /** Underlying dependency edge (absent for `linked_clip` sibling arcs). */
  readonly edge?: DepEdge
}

/** Deterministic sort key `(earliest_clip_at, shot_id)` matching Rust `dag.rs`. */
function shotSortKeys(plan: VideoPlanV2): Map<string, readonly [number, string]> {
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

function compareSortKeys(a: readonly [number, string], b: readonly [number, string]): number {
  return a[0] - b[0] || a[1].localeCompare(b[1])
}

/** A shot of more than 15 seconds with something it can't have, by Calcifer's rule (`is_plain_undivided`): it stands whole on V1 once, over no source,
 * nothing reads it, and it has nothing of its own. */
export function tooLong(plan: VideoPlanV2): Shot | undefined {
  const long = plan.shots.filter((shot) => shot.frames > MAX_SHOT_FRAMES)
  if (!long.length) return undefined
  const read = new Set(buildDependencyGraph(plan).edges.map((edge) => shotNameKey(edge.fromShot)))
  return long.find((shot) => {
    const [clip, ...more] = clipsForShot(plan, shot.id)
    const whole = clip && !more.length && (clip.track ?? "V1") === "V1" && clip.in === 0 && clip.out === shot.frames && clip.audio_mode == null && clip.audio_gain_db == null
    return !(whole && plainShot(shot) && !editSourcesUnder(plan, clip).length && !read.has(shotNameKey(shot.id)))
  })
}

/** Extract all intra-timeline shot dependency edges (`continue_from`, `refs`, `keyframes`, `prompt`) plus linked clip groups. */
export function buildDependencyGraph(plan: VideoPlanV2): DependencyGraph {
  const canonicalByKey = new Map<string, string>()
  for (const shot of plan.shots) {
    canonicalByKey.set(shotNameKey(shot.id), shot.id)
  }

  const edges: DepEdge[] = []
  const upstreamByShot = new Map<string, DepEdge[]>()
  const downstreamByShot = new Map<string, DepEdge[]>()
  for (const shot of plan.shots) {
    upstreamByShot.set(shot.id, [])
    downstreamByShot.set(shot.id, [])
  }

  const pushEdge = (edge: DepEdge) => {
    edges.push(edge)
    upstreamByShot.get(edge.toShot)?.push(edge)
    downstreamByShot.get(edge.fromShot)?.push(edge)
  }

  plan.shots.forEach((shot, si) => {
    if (shot.continue_from) {
      const fromShot = canonicalByKey.get(shotNameKey(shot.continue_from.shot_id))
      if (fromShot) {
        pushEdge({
          id: `continue:${fromShot}->${shot.id}`,
          fromShot,
          toShot: shot.id,
          kind: "continue_from",
          carriedFrames: shot.continue_from.carried_frames ?? 22,
          fieldPath: `shots[${si}].continue_from`,
        })
      }
    }

    ;(shot.refs ?? []).forEach((ref, ri) => {
      if (ref.kind === "shot_frame") {
        const fromShot = canonicalByKey.get(shotNameKey(ref.shot_id))
        if (fromShot) {
          pushEdge({
            id: `ref:${ri}:${fromShot}->${shot.id}`,
            fromShot,
            toShot: shot.id,
            kind: "frame_ref",
            sourceKind: "ref",
            selector: ref.selector,
            refIndex: ri,
            fieldPath: `shots[${si}].refs[${ri}]`,
          })
        }
      } else if (ref.kind === "mention") {
        const parsed = parseShotFrameRef(plan, ref.mention)
        if (parsed) {
          pushEdge({
            id: `ref-mention:${ri}:${parsed.shot.id}->${shot.id}`,
            fromShot: parsed.shot.id,
            toShot: shot.id,
            kind: "frame_ref",
            sourceKind: "ref",
            selector: parsed.selector,
            refIndex: ri,
            fieldPath: `shots[${si}].refs[${ri}].mention`,
          })
        }
      }
    })

    ;(shot.keyframes ?? []).forEach((kf, ki) => {
      const parsed = parseShotFrameRef(plan, kf.image)
      if (parsed) {
        pushEdge({
          id: `kf:${ki}:${parsed.shot.id}->${shot.id}`,
          fromShot: parsed.shot.id,
          toShot: shot.id,
          kind: "frame_ref",
          sourceKind: "keyframe",
          selector: parsed.selector,
          keyframeIndex: ki,
          keyframeAtS: kf.at_s,
          fieldPath: `shots[${si}].keyframes[${ki}].image`,
        })
      }
    })

    const promptSeen = new Set<string>()
    for (const mention of mentionsIn(shot.prompt)) {
      const fp = framePointOf(mention)
      if (!fp) continue
      const fromShot = canonicalByKey.get(shotNameKey(stripRolePrefix(fp.base)))
      if (!fromShot) continue
      const dedupeKey = `${fromShot}:${fp.rawSelector}`
      if (promptSeen.has(dedupeKey)) continue
      promptSeen.add(dedupeKey)
      pushEdge({
        id: `prompt:${dedupeKey}->${shot.id}`,
        fromShot,
        toShot: shot.id,
        kind: "frame_ref",
        sourceKind: "prompt",
        selector: fp.selector,
        fieldPath: `shots[${si}].prompt`,
      })
    }
  })

  const linkedClipGroups = new Map<string, TimelineClip[]>()
  for (const shot of plan.shots) {
    const slices = clipsForShot(plan, shot.id)
    if (slices.length > 1) {
      linkedClipGroups.set(shot.id, slices)
    }
  }

  return {
    shotIds: plan.shots.map((s) => s.id),
    edges,
    upstreamByShot,
    downstreamByShot,
    linkedClipGroups,
  }
}

/**
 * Compute deterministic topological generation waves via Kahn's algorithm, decoupled from editorial
 * playback order. Returns exact elementary `CycleDiagnostics` whenever a cycle exists.
 */
export function topoSchedule(plan: VideoPlanV2, prebuilt?: DependencyGraph): ScheduleResult {
  const graph = prebuilt ?? buildDependencyGraph(plan)
  const sortKeys = shotSortKeys(plan)
  const cmp = (a: string, b: string) =>
    compareSortKeys(sortKeys.get(a) ?? [Number.MAX_SAFE_INTEGER, a], sortKeys.get(b) ?? [Number.MAX_SAFE_INTEGER, b])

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

  let wave = [...inDegree.entries()]
    .filter(([, deg]) => deg === 0)
    .map(([id]) => id)
    .sort(cmp)

  const waves: string[][] = []
  const order: string[] = []
  const placed = new Set<string>()

  while (wave.length > 0) {
    const nextWave: string[] = []
    for (const u of wave) {
      placed.add(u)
      order.push(u)
    }
    for (const u of wave) {
      for (const v of downstream.get(u) ?? []) {
        const nextDeg = Math.max(0, (inDegree.get(v) ?? 0) - 1)
        inDegree.set(v, nextDeg)
        if (nextDeg === 0) nextWave.push(v)
      }
    }
    waves.push(wave)
    nextWave.sort(cmp)
    wave = nextWave
  }

  if (order.length === inDegree.size) {
    return { ok: true, waves, order, edges: graph.edges }
  }

  // Exact elementary cycle extraction among unplaced nodes (walking upstream inside the Kahn remainder
  // guarantees we always hit a cycle and never a dead-end sink downstream of a cycle).
  const unplaced = new Set(graph.shotIds.filter((id) => !placed.has(id)))
  const upstreamUnplaced = new Map<string, string[]>()
  for (const arcKey of uniqueArcs) {
    const [u, v] = arcKey.split("\u0000")
    if (unplaced.has(u!) && unplaced.has(v!)) {
      const list = upstreamUnplaced.get(v!) ?? []
      list.push(u!)
      upstreamUnplaced.set(v!, list)
    }
  }
  for (const preds of upstreamUnplaced.values()) preds.sort(cmp)

  const start = [...unplaced].sort(cmp)[0]!
  const stack: string[] = [start]
  let cycleShots: string[] = []
  while (true) {
    const cur = stack[stack.length - 1]!
    const prev = upstreamUnplaced.get(cur)?.[0]
    if (!prev) break
    const pos = stack.indexOf(prev)
    if (pos >= 0) {
      // Fix forward order: stack walked backwards (to -> from), so reversing gives `from -> to -> ... -> from`.
      const forward = stack.slice(pos).reverse()
      cycleShots = [...forward, forward[0]!]
      break
    }
    stack.push(prev)
  }

  const cycleArcSet = new Set<string>()
  for (let i = 0; i + 1 < cycleShots.length; i++) {
    cycleArcSet.add(`${cycleShots[i]}\u0000${cycleShots[i + 1]}`)
  }
  const participatingEdges = graph.edges.filter((e) => cycleArcSet.has(`${e.fromShot}\u0000${e.toShot}`))

  return {
    ok: false,
    cycle: { cycleShots, participatingEdges },
    edges: graph.edges,
  }
}

/**
 * Exact Tarjan's Strongly Connected Components analysis over `graph`.
 * - A shot is in a loop iff its SCC has size >= 2 OR has a self-loop edge `u -> u`.
 * - An edge is a loop edge iff BOTH `fromShot` and `toShot` belong to the SAME cyclic SCC.
 * - Acyclic shots reachable downstream of any cyclic SCC are flagged `blockedByCycle` (NOT `inCycle`).
 */
export function findCyclicSccs(plan: VideoPlanV2, prebuilt?: DependencyGraph): TarjanSccAnalysis {
  const graph = prebuilt ?? buildDependencyGraph(plan)
  const sortKeys = shotSortKeys(plan)
  const cmp = (a: string, b: string) =>
    compareSortKeys(sortKeys.get(a) ?? [Number.MAX_SAFE_INTEGER, a], sortKeys.get(b) ?? [Number.MAX_SAFE_INTEGER, b])

  const orderedIds = [...graph.shotIds].sort(cmp)
  const adj = new Map<string, string[]>()
  const selfLoops = new Set<string>()
  for (const id of orderedIds) adj.set(id, [])

  const uniqueArcs = new Set<string>()
  for (const edge of graph.edges) {
    if (edge.fromShot === edge.toShot) {
      selfLoops.add(edge.fromShot)
      continue
    }
    const arcKey = `${edge.fromShot}\u0000${edge.toShot}`
    if (uniqueArcs.has(arcKey)) continue
    uniqueArcs.add(arcKey)
    adj.get(edge.fromShot)?.push(edge.toShot)
  }
  for (const list of adj.values()) list.sort(cmp)

  // Tarjan's algorithm (produces SCCs in reverse topological order)
  let nextIndex = 0
  const indexOf = new Map<string, number>()
  const lowlink = new Map<string, number>()
  const onStack = new Set<string>()
  const stack: string[] = []
  const rawSccs: string[][] = []

  const strongConnect = (v: string) => {
    indexOf.set(v, nextIndex)
    lowlink.set(v, nextIndex)
    nextIndex += 1
    stack.push(v)
    onStack.add(v)

    for (const w of adj.get(v) ?? []) {
      if (!indexOf.has(w)) {
        strongConnect(w)
        lowlink.set(v, Math.min(lowlink.get(v)!, lowlink.get(w)!))
      } else if (onStack.has(w)) {
        lowlink.set(v, Math.min(lowlink.get(v)!, indexOf.get(w)!))
      }
    }

    if (lowlink.get(v) === indexOf.get(v)) {
      const comp: string[] = []
      while (true) {
        const w = stack.pop()!
        onStack.delete(w)
        comp.push(w)
        if (w === v) break
      }
      comp.sort(cmp)
      rawSccs.push(comp)
    }
  }

  for (const id of orderedIds) {
    if (!indexOf.has(id)) strongConnect(id)
  }

  // Reverse so SCCs are in forward topological condensation order (sources before sinks)
  rawSccs.reverse()
  const sccOf = new Map<string, number>()
  rawSccs.forEach((comp, idx) => {
    for (const id of comp) sccOf.set(id, idx)
  })

  const predSets: Set<number>[] = rawSccs.map(() => new Set())
  const succSets: Set<number>[] = rawSccs.map(() => new Set())
  for (const edge of graph.edges) {
    const u = sccOf.get(edge.fromShot)
    const v = sccOf.get(edge.toShot)
    if (u === undefined || v === undefined || u === v) continue
    succSets[u]!.add(v)
    predSets[v]!.add(u)
  }

  const isCyclicScc = rawSccs.map((comp) => comp.length >= 2 || (comp.length === 1 && selfLoops.has(comp[0]!)))

  // Propagate blocked-by-cycle status strictly downstream along the acyclic condensation DAG
  const reachesCycleFromUpstream = new Array<boolean>(rawSccs.length).fill(false)
  const blockedByCycle = new Array<boolean>(rawSccs.length).fill(false)
  for (let i = 0; i < rawSccs.length; i++) {
    let hasCyclicAncestor = false
    for (const p of predSets[i]!) {
      if (isCyclicScc[p] || reachesCycleFromUpstream[p]) {
        hasCyclicAncestor = true
        break
      }
    }
    if (hasCyclicAncestor) {
      reachesCycleFromUpstream[i] = true
      if (!isCyclicScc[i]) blockedByCycle[i] = true
    }
  }

  // Group cyclic SCCs deterministically by earliest shot key
  const cyclicIndices = rawSccs
    .map((_, idx) => idx)
    .filter((idx) => isCyclicScc[idx])
    .sort((a, b) => cmp(rawSccs[a]![0]!, rawSccs[b]![0]!))

  const cyclicSccs: CyclicScc[] = cyclicIndices.map((sccIdx, pos) => {
    const shotIds = rawSccs[sccIdx]!
    const edges = graph.edges.filter(
      (e) => sccOf.get(e.fromShot) === sccIdx && sccOf.get(e.toShot) === sccIdx,
    )
    return {
      index: pos + 1,
      shotIds,
      edges,
    }
  })

  return {
    sccs: rawSccs,
    sccOf,
    isCyclicScc,
    cyclicSccs,
    blockedByCycle,
    predecessors: predSets.map((s) => [...s]),
    successors: succSets.map((s) => [...s]),
  }
}

/** Convenience wrapper returning `CycleDiagnostics` if `plan` has a cycle, else `null`. */
export function findCycles(plan: VideoPlanV2, prebuilt?: DependencyGraph): CycleDiagnostics | null {
  const result = topoSchedule(plan, prebuilt)
  return result.ok ? null : result.cycle
}

/** Check whether adding a directed dependency `fromShot -> toShot` would introduce a cycle. */
export function wouldCreateCycle(
  plan: VideoPlanV2,
  candidate: { readonly fromShot: string; readonly toShot: string },
): CycleDiagnostics | null {
  const from = shotById(plan, candidate.fromShot)
  const to = shotById(plan, candidate.toShot)
  if (!from || !to) return null
  if (from.id === to.id) {
    return {
      cycleShots: [from.id, from.id],
      participatingEdges: [],
    }
  }
  const graph = buildDependencyGraph(plan)
  const syntheticEdge: DepEdge = {
    id: `candidate:${from.id}->${to.id}`,
    fromShot: from.id,
    toShot: to.id,
    kind: "frame_ref",
    fieldPath: "candidate",
  }
  const upstreamByShot = new Map(graph.upstreamByShot)
  upstreamByShot.set(to.id, [...(upstreamByShot.get(to.id) ?? []), syntheticEdge])
  const downstreamByShot = new Map(graph.downstreamByShot)
  downstreamByShot.set(from.id, [...(downstreamByShot.get(from.id) ?? []), syntheticEdge])
  return findCycles(plan, {
    ...graph,
    edges: [...graph.edges, syntheticEdge],
    upstreamByShot,
    downstreamByShot,
  })
}

/** Direct and transitive downstream blast radius for `shotId` (excluding `shotId` itself). */
export function downstreamShots(
  graph: DependencyGraph,
  shotId: string,
): { readonly direct: ReadonlySet<string>; readonly transitive: ReadonlySet<string> } {
  const direct = new Set<string>()
  const transitive = new Set<string>()
  for (const edge of graph.downstreamByShot.get(shotId) ?? []) {
    if (edge.toShot !== shotId) direct.add(edge.toShot)
  }
  const queue = [...direct]
  const visited = new Set<string>([shotId, ...direct])
  while (queue.length > 0) {
    const cur = queue.shift()!
    for (const edge of graph.downstreamByShot.get(cur) ?? []) {
      if (!visited.has(edge.toShot)) {
        visited.add(edge.toShot)
        transitive.add(edge.toShot)
        queue.push(edge.toShot)
      }
    }
  }
  return { direct, transitive }
}

/** Direct and transitive upstream inputs for `shotId` (excluding `shotId` itself). */
export function upstreamShots(
  graph: DependencyGraph,
  shotId: string,
): { readonly direct: ReadonlySet<string>; readonly transitive: ReadonlySet<string> } {
  const direct = new Set<string>()
  const transitive = new Set<string>()
  for (const edge of graph.upstreamByShot.get(shotId) ?? []) {
    if (edge.fromShot !== shotId) direct.add(edge.fromShot)
  }
  const queue = [...direct]
  const visited = new Set<string>([shotId, ...direct])
  while (queue.length > 0) {
    const cur = queue.shift()!
    for (const edge of graph.upstreamByShot.get(cur) ?? []) {
      if (!visited.has(edge.fromShot)) {
        visited.add(edge.fromShot)
        transitive.add(edge.fromShot)
        queue.push(edge.fromShot)
      }
    }
  }
  return { direct, transitive }
}

/** Compute live `waitingOn` blocking upstream shot IDs for every shot in `plan`. */
export function waitingOnShots(
  plan: VideoPlanV2,
  graph: DependencyGraph,
  statusByShot: ReadonlyMap<string, ShotBuildStatus>,
): Map<string, string[]> {
  const map = new Map<string, string[]>()
  for (const shot of plan.shots) {
    const blockers: string[] = []
    const seen = new Set<string>()
    for (const edge of graph.upstreamByShot.get(shot.id) ?? []) {
      if (edge.fromShot === shot.id || seen.has(edge.fromShot)) continue
      const st = statusByShot.get(edge.fromShot) ?? "draft"
      if (st !== "ready") {
        seen.add(edge.fromShot)
        blockers.push(edge.fromShot)
      }
    }
    if (blockers.length > 0) map.set(shot.id, blockers)
  }
  return map
}

/** True when `u` and `v` have adjoining clips on the same track (`clipU.end === clipV.at`). */
function areAdjoiningOnSameTrack(plan: VideoPlanV2, u: string, v: string): boolean {
  const uKey = shotNameKey(u)
  const vKey = shotNameKey(v)
  for (const cu of plan.clips) {
    if (shotNameKey(cu.shot_id) !== uKey) continue
    const end = cu.at + (cu.out - cu.in)
    if (
      plan.clips.some(
        (cv) => shotNameKey(cv.shot_id) === vKey && (cv.track ?? "V1") === (cu.track ?? "V1") && cv.at === end,
      )
    ) {
      return true
    }
  }
  return false
}

/** Return the shot's keyframe pinned at frame 0 (`0:00`), if any. */
export function startKeyframeOf(plan: VideoPlanV2, shotId: string): ShotKeyframe | null {
  const shot = shotById(plan, shotId)
  if (!shot?.keyframes?.length) return null
  const fps = rateOf(plan)
  return shot.keyframes.find((kf) => Math.round(kf.at_s * fps) === 0) ?? null
}

/** Toggle `Hard Cut` <-> `Continue from <Prev>` at an adjoining V1 seam, running instant cycle & edit-source checks. */
export function toggleSeamContinuity(
  plan: VideoPlanV2,
  prevClipId: string,
  nextClipId: string,
): {
  readonly ok: boolean
  readonly plan: VideoPlanV2
  readonly enabled: boolean
  readonly message?: string
  readonly droppedStartKeyframe?: ShotKeyframe
} {
  const prevClip = plan.clips.find((c) => c.id === prevClipId)
  const nextClip = plan.clips.find((c) => c.id === nextClipId)
  if (!prevClip || !nextClip) return { ok: false, plan, enabled: false, message: "Seam clips not found." }
  const prevShot = shotById(plan, prevClip.shot_id)
  const nextShot = shotById(plan, nextClip.shot_id)
  if (!prevShot || !nextShot) return { ok: false, plan, enabled: false, message: "Shot not found." }

  const currentlyOn = Boolean(
    nextShot.continue_from && shotNameKey(nextShot.continue_from.shot_id) === shotNameKey(prevShot.id),
  )
  if (currentlyOn) {
    return {
      ok: true,
      enabled: false,
      plan: {
        ...plan,
        shots: plan.shots.map((s) => (s.id === nextShot.id ? { ...s, continue_from: null } : s)),
      },
    }
  }

  if (nextClip.in !== 0) {
    return { ok: false, plan, enabled: false, message: "Continue motion requires a clip starting at frame 0." }
  }
  if (editSourcesUnder(plan, nextClip).length > 0) {
    return { ok: false, plan, enabled: false, message: "Continue motion cannot be used on an Edit Source shot." }
  }
  if (prevShot.frames < 22) {
    return { ok: false, plan, enabled: false, message: "Previous shot must be at least 22 frames to continue motion." }
  }

  const cycle = wouldCreateCycle(plan, { fromShot: prevShot.id, toShot: nextShot.id })
  if (cycle) {
    const chain = cycle.cycleShots.map((id) => shotDisplayLabel(shotById(plan, id) ?? { id, frames: 1, prompt: "" })).join(" → ")
    return {
      ok: false,
      plan,
      enabled: false,
      message: `Can't continue from ${shotDisplayLabel(prevShot)}: would create a cycle (${chain}).`,
    }
  }

  const carried = 22 as const
  const maxFrames = MAX_SHOT_FRAMES - carried
  const clampedFrames = Math.min(nextShot.frames, maxFrames)
  const fps = rateOf(plan)
  const droppedStartKeyframe = startKeyframeOf(plan, nextShot.id) ?? undefined
  const continueFrom: ContinueFrom = { shot_id: prevShot.id, carried_frames: carried }
  const nextClips = plan.clips.map((c) =>
    shotNameKey(c.shot_id) === shotNameKey(nextShot.id) && c.out > clampedFrames
      ? { ...c, out: clampedFrames }
      : c,
  )
  const nextPlan: VideoPlanV2 = {
    ...plan,
    frames: timelineExtentFrames({
      fps: plan.fps,
      clips: nextClips,
      edit_sources: plan.edit_sources,
      audio_tracks: plan.audio_tracks,
    }),
    shots: plan.shots.map((s) => {
      if (s.id !== nextShot.id) return s
      const keptKfs = s.keyframes?.filter((kf) => {
        const qf = Math.round(kf.at_s * fps)
        return qf > 0 && qf < clampedFrames
      })
      return {
        ...s,
        frames: clampedFrames,
        continue_from: continueFrom,
        keyframes: keptKfs?.length ? keptKfs : undefined,
      }
    }),
    clips: nextClips,
  }
  return {
    ok: true,
    enabled: true,
    plan: nextPlan,
    ...(droppedStartKeyframe
      ? {
          droppedStartKeyframe,
          message: `Switched to Continue — dropped picture pinned at 0:00 (${droppedStartKeyframe.image}) because ${shotDisplayLabel(prevShot)} supplies the opening frames (Ctrl+Z to undo).`,
        }
      : {}),
  }
}

/**
 * Reorder/move `clipId` to `(targetAt, targetTrack)` without overlaps, preserving ALL Calcifer
 * `Timeline::validate_detailed()` invariants:
 * - Enforces Edit Source boundary containment on V1 (never lets a V1 clip cross an `EditSourceClip`,
 *   never places a shot with `continue_from`/keyframes/split-slices inside an `EditSourceClip`, and
 *   clears `edit_mode` whenever an Edit Shot moves off its `EditSourceClip` or onto `V2`).
 * - Auto-clears `continue_from` on any shot whose previously adjoining `(A -> B)` pair is separated.
 * - If a cycle involves a `continue_from` seam, auto-clears that seam to Hard Cut and reports it for toast + Undo.
 * - Recomputes `plan.frames` tightly to the actual timeline extent.
 */
export function reorderClipWithSeamRepair(
  plan: VideoPlanV2,
  clipId: string,
  targetAt: number,
  targetTrack: VideoTrack,
): {
  readonly plan: VideoPlanV2
  readonly clearedSeams: readonly { readonly shotId: string; readonly prevShotId: string; readonly reason: string }[]
  readonly remainingCycle: CycleDiagnostics | null
} {
  const moving = plan.clips.find((c) => c.id === clipId)
  if (!moving) return { plan, clearedSeams: [], remainingCycle: findCycles(plan) }

  const movingLen = moving.out - moving.in
  const clampedAt = Math.max(0, Math.round(targetAt))
  const sortedEditSources = [...(plan.edit_sources ?? [])].sort((a, b) => a.at - b.at)

  // Whether `clip` is legally allowed to sit completely inside an EditSourceClip on V1
  const canSitInsideEditSource = (clip: TimelineClip): boolean => {
    const shot = shotById(plan, clip.shot_id)
    if (!shot) return false
    const siblings = clipsForShot(plan, shot.id)
    return (
      siblings.length === 1 &&
      clip.in === 0 &&
      clip.out === shot.frames &&
      !shot.continue_from &&
      !(shot.keyframes?.length)
    )
  }

  // Adjust a V1 placement `[at, at + len)` so it NEVER crosses an EditSourceClip boundary
  // (and never places an ineligible Generate shot inside an EditSourceClip).
  const snapValidV1At = (clip: TimelineClip, desiredAt: number, minAt: number, isMovingClip: boolean): number => {
    const len = clip.out - clip.in
    let at = Math.max(minAt, desiredAt)
    if (sortedEditSources.length === 0) return at
    const allowedInside = canSitInsideEditSource(clip)
    const shot = shotById(plan, clip.shot_id)
    const wantsEditLock = isMovingClip && Boolean(shot?.edit_mode)

    for (let guard = 0; guard <= sortedEditSources.length * 2; guard++) {
      let adjusted = false
      for (const es of sortedEditSources) {
        const esStart = es.at
        const esEnd = es.at + (es.out - es.in)
        const cEnd = at + len
        if (cEnd <= esStart || at >= esEnd) continue
        const fullyInside = at >= esStart && cEnd <= esEnd
        if (fullyInside && allowedInside) break
        if (allowedInside && wantsEditLock && len <= esEnd - esStart && at >= minAt) {
          // Keep an Edit Shot snapped cleanly inside the Edit Source it overlaps
          const clampedInside = Math.max(esStart, Math.min(esEnd - len, at))
          if (clampedInside >= minAt) {
            at = clampedInside
            adjusted = false
            break
          }
        }
        // Otherwise push past this Edit Source so we never cross its boundary
        at = Math.max(at, esEnd)
        adjusted = true
        break
      }
      if (!adjusted) break
    }
    return at
  }

  // Reposition clips on `targetTrack` cleanly without overlaps:
  // Any clip starting at or overlapping the drop point shifts right to keep editorial timeline non-overlapping.
  const othersOnTarget = plan.clips
    .filter((c) => c.id !== clipId && (c.track ?? "V1") === targetTrack)
    .sort((a, b) => a.at - b.at)

  const before: TimelineClip[] = []
  const after: TimelineClip[] = []
  for (const c of othersOnTarget) {
    const mid = c.at + (c.out - c.in) / 2
    if (mid < clampedAt + movingLen / 2 && c.at < clampedAt) {
      before.push(c)
    } else {
      after.push(c)
    }
  }

  let cursor = 0
  const placedOnTarget: TimelineClip[] = []
  for (const c of before) {
    const at = targetTrack === "V1" ? snapValidV1At(c, c.at, cursor, false) : Math.max(cursor, c.at)
    placedOnTarget.push({ ...c, at })
    cursor = at + (c.out - c.in)
  }
  const movedAt =
    targetTrack === "V1"
      ? snapValidV1At(moving, clampedAt, cursor, true)
      : Math.max(cursor, clampedAt)
  const placedMoving: TimelineClip = { ...moving, track: targetTrack, at: movedAt }
  placedOnTarget.push(placedMoving)
  cursor = movedAt + movingLen
  for (const c of after) {
    const at = targetTrack === "V1" ? snapValidV1At(c, c.at, cursor, false) : Math.max(cursor, c.at)
    placedOnTarget.push({ ...c, at })
    cursor = at + (c.out - c.in)
  }

  const otherTrackClips = plan.clips.filter((c) => c.id !== clipId && (c.track ?? "V1") !== targetTrack)
  const nextClips = [...otherTrackClips, ...placedOnTarget]
  const nextFrames = timelineExtentFrames({
    fps: plan.fps,
    clips: nextClips,
    edit_sources: plan.edit_sources,
    audio_tracks: plan.audio_tracks,
  })
  let nextPlan: VideoPlanV2 = {
    ...plan,
    frames: nextFrames,
    clips: nextClips,
  }

  const clearedSeams: Array<{ shotId: string; prevShotId: string; reason: string }> = []
  const nextShots: Shot[] = nextPlan.shots.map((shot) => {
    let updated = shot

    // Enforce `edit_mode_without_edit_source` and `edit_shot_on_v2`:
    // Clear `edit_mode` if this shot is no longer exclusively on V1 inside an Edit Source.
    if (updated.edit_mode != null) {
      const slices = clipsForShot(nextPlan, updated.id)
      const hasV2 = slices.some((c) => (c.track ?? "V1") === "V2")
      const allV1InsideEs =
        slices.length === 1 &&
        !hasV2 &&
        slices.every((c) =>
          sortedEditSources.some((es) => c.at >= es.at && c.at + (c.out - c.in) <= es.at + (es.out - es.in)),
        )
      if (!allV1InsideEs) {
        clearedSeams.push({
          shotId: updated.id,
          prevShotId: updated.id,
          reason: `Cleared Edit Source lock on ${shotDisplayLabel(updated)} after moving it ${hasV2 ? "to V2" : "off its Edit Source"}.`,
        })
        updated = { ...updated, edit_mode: null }
      }
    }

    if (!updated.continue_from) return updated
    const prevId = updated.continue_from.shot_id
    const prevShot = shotById(nextPlan, prevId)
    const stillAdjoining = areAdjoiningOnSameTrack(nextPlan, prevId, updated.id)
    const onV2Only = clipsForShot(nextPlan, updated.id).every((c) => (c.track ?? "V1") === "V2")
    const onEditSource = clipsForShot(nextPlan, updated.id).some(
      (c) => (c.track ?? "V1") === "V1" && editSourcesUnder(nextPlan, c).length > 0,
    )
    if (!stillAdjoining || onV2Only || onEditSource) {
      const prevLabel = prevShot ? shotDisplayLabel(prevShot) : prevId
      const curLabel = shotDisplayLabel(updated)
      clearedSeams.push({
        shotId: updated.id,
        prevShotId: prevId,
        reason: `Cleared 'Continue from ${prevLabel}' on ${curLabel} after moving it.`,
      })
      return { ...updated, continue_from: null }
    }
    return updated
  })
  nextPlan = { ...nextPlan, shots: nextShots }

  // If a cycle remains and includes a continue_from edge, auto-clear that seam to Hard Cut.
  let cycle = findCycles(nextPlan)
  let guard = 0
  while (cycle && guard++ < 8) {
    const contEdge = cycle.participatingEdges.find((e) => e.kind === "continue_from")
    if (!contEdge) break
    const chain = cycle.cycleShots
      .map((id) => shotDisplayLabel(shotById(nextPlan, id) ?? { id, frames: 1, prompt: "" }))
      .join(" → ")
    clearedSeams.push({
      shotId: contEdge.toShot,
      prevShotId: contEdge.fromShot,
      reason: `Switched ${shotDisplayLabel(shotById(nextPlan, contEdge.toShot) ?? { id: contEdge.toShot, frames: 1, prompt: "" })} seam to Hard Cut to avoid a cycle (${chain}).`,
    })
    nextPlan = removeDependencyEdge(nextPlan, contEdge)
    cycle = findCycles(nextPlan)
  }

  return { plan: nextPlan, clearedSeams, remainingCycle: cycle }
}

/** Human-readable action description for breaking a dependency edge (shared by Timeline & Causal views). */
export function describeDependencyEdge(plan: VideoPlanV2, edge: DepEdge): string {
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
  return `Remove <${edge.fromShot}:${sel}> from ${toLabel} References`
}

/** Remove one concrete dependency edge (`continue_from`, `refs[i]`, `keyframes[i]`, or `<shot:t>` / `<role:shot:t>` prompt mention). */
export function removeDependencyEdge(plan: VideoPlanV2, edge: DepEdge): VideoPlanV2 {
  const fromKey = shotNameKey(edge.fromShot)
  const toKey = shotNameKey(edge.toShot)
  return {
    ...plan,
    shots: plan.shots.map((shot) => {
      if (shotNameKey(shot.id) !== toKey) return shot
      if (edge.kind === "continue_from") {
        return { ...shot, continue_from: null }
      }
      if (edge.sourceKind === "ref" && edge.refIndex !== undefined && shot.refs) {
        const nextRefs = shot.refs.filter((_, i) => i !== edge.refIndex)
        return { ...shot, refs: nextRefs.length ? nextRefs : undefined }
      }
      if (edge.sourceKind === "keyframe" && edge.keyframeIndex !== undefined && shot.keyframes) {
        const nextKfs = shot.keyframes.filter((_, i) => i !== edge.keyframeIndex)
        return { ...shot, keyframes: nextKfs.length ? nextKfs : undefined }
      }
      if (edge.sourceKind === "prompt") {
        const cleaned = shot.prompt
          .replace(/<([^<>\s]+)>/g, (full, inner: string) => {
            const fp = framePointOf(inner)
            if (fp && shotNameKey(stripRolePrefix(fp.base)) === fromKey) return ""
            return full
          })
          .replace(/[ \t]{2,}/g, " ")
          .trim()
        return { ...shot, prompt: cleaned }
      }
      return shot
    }),
  }
}

/** Resolve pixel X coordinate of a specific shot frame on its placed clips (or primary clip center). */
function clipAnchorX(
  plan: VideoPlanV2,
  shotId: string,
  scale: number,
  mode: "start" | "end" | "center" | { readonly frame: number },
): number | null {
  const slices = clipsForShot(plan, shotId)
  if (!slices.length) return null
  if (typeof mode === "object") {
    const containing = slices.find((c) => mode.frame >= c.in && mode.frame <= c.out)
    const clip = containing ?? slices[0]!
    const localOffset = Math.max(0, Math.min(clip.out - clip.in, mode.frame - clip.in))
    const rawX = (clip.at + localOffset) * scale
    const minX = clip.at * scale + 6
    const maxX = Math.max(minX, (clip.at + (clip.out - clip.in)) * scale - 6)
    return Math.max(minX, Math.min(maxX, rawX))
  }
  const first = slices[0]!
  const last = slices[slices.length - 1]!
  if (mode === "start") return first.at * scale + 4
  if (mode === "end") return Math.max(last.at * scale + 4, (last.at + (last.out - last.in)) * scale - 4)
  return (first.at + (first.out - first.in) / 2) * scale
}

function makeBezierArc(
  x1: number,
  x2: number,
  y: number,
  isShortSeam: boolean,
  staggerIndex: number,
): { readonly cy: number; readonly d: string; readonly midX: number; readonly midY: number } {
  const dx = Math.abs(x2 - x1)
  const baseApex = isShortSeam ? 14 : Math.max(20, Math.min(40, 18 + Math.sqrt(dx) * 1.35))
  const stagger = staggerIndex === 0 ? 0 : (staggerIndex % 2 === 1 ? 1 : -1) * Math.ceil(staggerIndex / 2) * 4
  const apex = Math.max(10, Math.min(y - 4, baseApex + stagger))
  const cy = Math.max(4, y - apex)
  const d = `M ${x1.toFixed(1)} ${y.toFixed(1)} C ${x1.toFixed(1)} ${cy.toFixed(1)}, ${x2.toFixed(1)} ${cy.toFixed(1)}, ${x2.toFixed(1)} ${y.toFixed(1)}`
  // At t = 0.5 on cubic Bezier with vertical tangents (x1,y)-(x1,cy)-(x2,cy)-(x2,y):
  // midX = (x1 + x2) / 2, midY = 0.25 * y + 0.75 * cy
  return {
    cy,
    d,
    midX: (x1 + x2) / 2,
    midY: 0.25 * y + 0.75 * cy,
  }
}

/**
 * Option 2 SVG Bezier arc derivation (`cl-1847` §4):
 * - Zero clutter when idle (returns `[]` unless a cycle error exists!).
 * - When `activeShotId` is hovered/selected: emits incoming upstream arcs (teal), outgoing downstream
 *   blast-radius arcs (amber, direct + transitive in `blastRadiusMode`), and linked sibling-slice arcs
 *   (`linked_clip`, violet/select) connecting Razor slices of `activeShotId`.
 */
export function deriveArcGeometries(
  plan: VideoPlanV2,
  graph: DependencyGraph,
  options: {
    readonly activeShotId: string | null
    readonly blastRadiusMode?: boolean
    readonly scale: number
    readonly laneHeight?: number
  },
): ArcGeometry[] {
  const { activeShotId, blastRadiusMode = false, scale, laneHeight = ARC_LANE_HEIGHT } = options
  if (!(scale > 0)) return []

  const fps = rateOf(plan)
  const scc = findCyclicSccs(plan, graph)
  const cycleEdges = scc.cyclicSccs.flatMap((c) => c.edges)
  const cycleEdgeIds = new Set(cycleEdges.map((e) => e.id))
  const arcs: ArcGeometry[] = []
  const seenKeys = new Set<string>()
  let staggerCounter = 0

  const addDepArc = (edge: DepEdge, role: Exclude<ArcRole, "linked">) => {
    const dedupe = `${role}:${edge.id}`
    if (seenKeys.has(dedupe)) return
    const fromShot = shotById(plan, edge.fromShot)
    const toShot = shotById(plan, edge.toShot)
    if (!fromShot || !toShot) return

    const x1 =
      edge.kind === "continue_from"
        ? clipAnchorX(plan, fromShot.id, scale, "end")
        : edge.selector
          ? clipAnchorX(plan, fromShot.id, scale, { frame: resolveSelectorFrame(fromShot, edge.selector, fps) })
          : clipAnchorX(plan, fromShot.id, scale, "center")
    const x2 =
      edge.kind === "continue_from"
        ? clipAnchorX(plan, toShot.id, scale, "start")
        : edge.sourceKind === "keyframe" && edge.keyframeAtS !== undefined
          ? clipAnchorX(plan, toShot.id, scale, { frame: Math.round(edge.keyframeAtS * fps) })
          : clipAnchorX(plan, toShot.id, scale, "center")
    if (x1 === null || x2 === null) return

    seenKeys.add(dedupe)
    const isShortSeam = edge.kind === "continue_from" && Math.abs(x2 - x1) < 40
    const geom = makeBezierArc(x1, x2, laneHeight, isShortSeam, staggerCounter++)
    const fromLabel = shotDisplayLabel(fromShot)
    const toLabel = shotDisplayLabel(toShot)
    const label =
      role === "cycle"
        ? "⚠ Loop"
        : edge.kind === "continue_from"
          ? role === "downstream" || role === "downstream_transitive"
            ? `${toLabel} starts from this shot`
            : "Continue"
          : role === "downstream" || role === "downstream_transitive"
            ? `${toLabel} uses this shot`
            : `${fromLabel} @ ${edge.selector ? formatFramePoint(edge.selector) : "frame"}`

    arcs.push({
      id: dedupe,
      role,
      kind: edge.kind,
      fromShot: edge.fromShot,
      toShot: edge.toShot,
      x1,
      y1: laneHeight,
      x2,
      y2: laneHeight,
      ...geom,
      label,
      showLabel: role === "cycle" || Math.abs(x2 - x1) >= 84,
      edge,
    })
  }

  // Always show all cyclic SCC edges even when idle
  for (const edge of cycleEdges) {
    addDepArc(edge, "cycle")
  }

  if (!activeShotId) return arcs

  // Incoming upstream edges targeting `activeShotId`
  for (const edge of graph.upstreamByShot.get(activeShotId) ?? []) {
    if (cycleEdgeIds.has(edge.id)) continue
    addDepArc(edge, "upstream")
  }

  // Outgoing downstream edges from `activeShotId`
  const directDown = graph.downstreamByShot.get(activeShotId) ?? []
  for (const edge of directDown) {
    if (cycleEdgeIds.has(edge.id)) continue
    addDepArc(edge, "downstream")
  }

  // Transitive blast-radius hops when hovering Regenerate shot
  if (blastRadiusMode) {
    const blast = downstreamShots(graph, activeShotId)
    const frontier = [...blast.direct, ...blast.transitive]
    for (const srcId of frontier) {
      for (const edge of graph.downstreamByShot.get(srcId) ?? []) {
        if (cycleEdgeIds.has(edge.id)) continue
        addDepArc(edge, "downstream_transitive")
      }
    }
  }

  // Linked Razor sibling-slice arcs connecting consecutive slices of `activeShotId`
  const linkedSlices = graph.linkedClipGroups.get(activeShotId)
  if (linkedSlices && linkedSlices.length > 1) {
    const shot = shotById(plan, activeShotId)
    const label = shot ? `${shotDisplayLabel(shot)} · linked` : "Linked slice"
    for (let i = 0; i + 1 < linkedSlices.length; i++) {
      const a = linkedSlices[i]!
      const b = linkedSlices[i + 1]!
      const x1 = (a.at + (a.out - a.in) / 2) * scale
      const x2 = (b.at + (b.out - b.in) / 2) * scale
      const geom = makeBezierArc(x1, x2, laneHeight, false, staggerCounter++)
      arcs.push({
        id: `linked:${activeShotId}:${a.id}->${b.id}`,
        role: "linked",
        kind: "linked_clip",
        fromShot: activeShotId,
        toShot: activeShotId,
        x1,
        y1: laneHeight,
        x2,
        y2: laneHeight,
        ...geom,
        label,
        showLabel: Math.abs(x2 - x1) >= 84,
      })
    }
  }

  return arcs
}
