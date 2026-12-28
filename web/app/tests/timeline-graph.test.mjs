import assert from "node:assert/strict"
import { existsSync, readFileSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

import ts from "typescript"

registerHooks({
  resolve(specifier, context, nextResolve) {
    if ((specifier.startsWith("./") || specifier.startsWith("../")) && context.parentURL?.startsWith("file:")) {
      const baseDir = dirname(fileURLToPath(context.parentURL))
      for (const candidate of [
        resolve(baseDir, `${specifier}.ts`),
        resolve(baseDir, `${specifier}.tsx`),
        resolve(baseDir, specifier, "index.ts"),
      ]) {
        if (existsSync(candidate)) {
          return { url: pathToFileURL(candidate).href, shortCircuit: true }
        }
      }
    }
    return nextResolve(specifier, context)
  },
  load(url, context, nextLoad) {
    if (url.endsWith(".json")) {
      const source = `export default ${readFileSync(fileURLToPath(url), "utf8")};`
      return { format: "module", source, shortCircuit: true }
    }
    if (url.endsWith(".ts") || url.endsWith(".tsx")) {
      const raw = readFileSync(fileURLToPath(url), "utf8")
      const { outputText } = ts.transpileModule(raw, {
        compilerOptions: {
          module: ts.ModuleKind.ESNext,
          target: ts.ScriptTarget.ES2022,
          jsx: ts.JsxEmit.ReactJSX,
        },
        fileName: fileURLToPath(url),
      })
      return { format: "module", source: outputText, shortCircuit: true }
    }
    return nextLoad(url, context)
  },
})

const {
  buildDependencyGraph,
  deriveArcGeometries,
  downstreamShots,
  findCycles,
  removeDependencyEdge,
  reorderClipWithSeamRepair,
  toggleSeamContinuity,
  topoSchedule,
  waitingOnShots,
  wouldCreateCycle,
} = await import("../src/canvas/timeline/timelineGraph.ts")
const { razorSplitClip } = await import("../src/canvas/timeline/videoPlan.ts")

function makePlan(shots, clips, frames = 720) {
  return {
    version: 2,
    fps: { num: 24, den: 1 },
    frames,
    shots,
    clips,
  }
}

describe("timelineGraph: topological schedule, cycle detection, blast radius & seam repair", () => {
  it("computes topological generation order decoupled from editorial playback order (Shot 3 -> Shot 1 -> Shot 2)", () => {
    const plan = makePlan(
      [
        {
          id: "seg1",
          label: "Opening Close-Up",
          frames: 120,
          prompt: "Close-up matching lighting from <seg3:2.0s>",
          refs: [{ kind: "shot_frame", shot_id: "seg3", selector: { by: "seconds", at_s: 2.0 } }],
        },
        {
          id: "seg2",
          label: "Follow-Through",
          frames: 120,
          prompt: "Continues camera motion",
          continue_from: { shot_id: "seg1", carried_frames: 22 },
        },
        {
          id: "seg3",
          label: "Master Establishing",
          frames: 240,
          prompt: "Wide establishing alley shot",
        },
        {
          id: "seg4",
          label: "Independent Insert",
          frames: 120,
          prompt: "Rain hitting neon puddle",
        },
      ],
      [
        { id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "seg2", track: "V1", at: 120, in: 0, out: 120 },
        { id: "c3", shot_id: "seg3", track: "V1", at: 240, in: 0, out: 240 },
        { id: "c4", shot_id: "seg4", track: "V1", at: 480, in: 0, out: 120 },
      ],
    )

    const sched = topoSchedule(plan)
    assert.equal(sched.ok, true)
    assert.deepEqual(sched.waves, [["seg3", "seg4"], ["seg1"], ["seg2"]])
    assert.deepEqual(sched.order, ["seg3", "seg4", "seg1", "seg2"])

    const graph = buildDependencyGraph(plan)
    const waiting = waitingOnShots(
      plan,
      graph,
      new Map([
        ["seg1", "draft"],
        ["seg2", "draft"],
        ["seg3", "draft"],
        ["seg4", "ready"],
      ]),
    )
    assert.deepEqual(waiting.get("seg1"), ["seg3"])
    assert.deepEqual(waiting.get("seg2"), ["seg1"])
    assert.equal(waiting.get("seg3"), undefined)
  })

  it("detects 2-node, 3-node mixed continue_from + ref + keyframe cycles and self-loops, and unlinks cleanly", () => {
    const cyclic = makePlan(
      [
        {
          id: "seg1",
          frames: 120,
          prompt: "Shot 1",
          refs: [{ kind: "shot_frame", shot_id: "seg3", selector: { by: "seconds", at_s: 2.0 } }],
        },
        {
          id: "seg2",
          frames: 120,
          prompt: "Shot 2",
          continue_from: { shot_id: "seg1", carried_frames: 22 },
        },
        {
          id: "seg3",
          frames: 120,
          prompt: "Shot 3",
          keyframes: [{ image: "<seg2:1.0s>", at_s: 0.5 }],
        },
      ],
      [
        { id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "seg2", track: "V1", at: 120, in: 0, out: 120 },
        { id: "c3", shot_id: "seg3", track: "V1", at: 240, in: 0, out: 120 },
      ],
    )

    const cycle = findCycles(cyclic)
    assert.ok(cycle)
    assert.equal(cycle.cycleShots[0], cycle.cycleShots[cycle.cycleShots.length - 1])
    assert.equal(cycle.cycleShots.length, 4)
    assert.equal(cycle.participatingEdges.length, 3)

    // Unlink the keyframe edge and confirm DAG becomes acyclic immediately
    const kfEdge = cycle.participatingEdges.find((e) => e.sourceKind === "keyframe")
    assert.ok(kfEdge)
    const repaired = removeDependencyEdge(cyclic, kfEdge)
    assert.equal(findCycles(repaired), null)

    // Pre-flight cycle check blocks closing the loop again and blocks self-loops
    assert.ok(wouldCreateCycle(repaired, { fromShot: "seg2", toShot: "seg3" }))
    assert.ok(wouldCreateCycle(repaired, { fromShot: "seg1", toShot: "seg1" }))
    assert.equal(wouldCreateCycle(repaired, { fromShot: "seg3", toShot: "seg2" }), null)
  })

  it("computes direct & transitive blast radius while Hard Cuts isolate independent shots", () => {
    const plan = makePlan(
      [
        { id: "seg1", frames: 120, prompt: "A" },
        { id: "seg2", frames: 120, prompt: "B", continue_from: { shot_id: "seg1", carried_frames: 22 } },
        {
          id: "seg3",
          frames: 120,
          prompt: "C",
          keyframes: [{ image: "<seg2:last>", at_s: 0 }],
        },
        { id: "seg4", frames: 120, prompt: "D (Hard Cut)" },
      ],
      [
        { id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "seg2", track: "V1", at: 120, in: 0, out: 120 },
        { id: "c3", shot_id: "seg3", track: "V1", at: 240, in: 0, out: 120 },
        { id: "c4", shot_id: "seg4", track: "V1", at: 360, in: 0, out: 120 },
      ],
    )
    const graph = buildDependencyGraph(plan)
    const blast1 = downstreamShots(graph, "seg1")
    assert.deepEqual([...blast1.direct], ["seg2"])
    assert.deepEqual([...blast1.transitive], ["seg3"])
    assert.equal(blast1.direct.has("seg4") || blast1.transitive.has("seg4"), false)

    // Hard-cut isolated shot has empty blast radius
    const blast4 = downstreamShots(graph, "seg4")
    assert.equal(blast4.direct.size, 0)
    assert.equal(blast4.transitive.size, 0)
  })

  it("auto-clears separated continue_from seams on drag reorder and prevents cycle seams on toggle", () => {
    const plan = makePlan(
      [
        { id: "seg1", label: "Shot A", frames: 120, prompt: "A" },
        { id: "seg2", label: "Shot B", frames: 120, prompt: "B", continue_from: { shot_id: "seg1", carried_frames: 22 } },
        { id: "seg3", label: "Shot C", frames: 120, prompt: "C" },
      ],
      [
        { id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "seg2", track: "V1", at: 120, in: 0, out: 120 },
        { id: "c3", shot_id: "seg3", track: "V1", at: 240, in: 0, out: 120 },
      ],
    )

    // Drag Shot B onto V2 cutaway -> separates A->B seam and auto-clears continue_from with undoable reason
    const moved = reorderClipWithSeamRepair(plan, "c2", 60, "V2")
    assert.equal(moved.plan.shots.find((s) => s.id === "seg2")?.continue_from, null)
    assert.equal(moved.clearedSeams.length, 1)
    assert.match(moved.clearedSeams[0].reason, /Continue from Shot A/)
    assert.equal(moved.plan.clips.find((c) => c.id === "c2")?.track, "V2")

    // Toggling continue_from ON between adjoining V1 shots works when acyclic and rejects when cyclic
    const planWithBackRef = makePlan(
      [
        {
          id: "seg1",
          frames: 120,
          prompt: "A",
          refs: [{ kind: "shot_frame", shot_id: "seg2", selector: { by: "last" } }],
        },
        { id: "seg2", frames: 120, prompt: "B" },
      ],
      [
        { id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "seg2", track: "V1", at: 120, in: 0, out: 120 },
      ],
    )
    const refused = toggleSeamContinuity(planWithBackRef, "c1", "c2")
    assert.equal(refused.ok, false)
    assert.match(refused.message ?? "", /cycle/i)
  })
})

describe("timelineGraph: Option 2 hover/select curved SVG dependency arcs", () => {
  it("emits zero arcs when idle (acyclic), and emits upstream/downstream/linked_clip arcs on hover/select", () => {
    const base = makePlan(
      [
        {
          id: "seg1",
          label: "Shot A",
          frames: 240,
          prompt: "Master take",
          refs: [{ kind: "shot_frame", shot_id: "seg3", selector: { by: "seconds", at_s: 2.0 } }],
        },
        {
          id: "seg2",
          label: "Shot B",
          frames: 120,
          prompt: "Cont",
          continue_from: { shot_id: "seg1", carried_frames: 22 },
        },
        {
          id: "seg3",
          label: "Shot C",
          frames: 120,
          prompt: "Establishing",
        },
      ],
      [
        { id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 240 },
        { id: "c2", shot_id: "seg2", track: "V1", at: 240, in: 0, out: 120 },
        { id: "c3", shot_id: "seg3", track: "V1", at: 360, in: 0, out: 120 },
      ],
    )

    // Razor-split Shot A into two linked slices so linked_clip arc also appears
    const split = razorSplitClip(base, "c1", 120)
    assert.ok(split)
    const graph = buildDependencyGraph(split.plan)

    // Idle state: ZERO clutter
    const idleArcs = deriveArcGeometries(split.plan, graph, { activeShotId: null, scale: 2 })
    assert.equal(idleArcs.length, 0)

    // Hover/select Shot A: upstream frame_ref from Shot C (right-to-left!), downstream continue_from to Shot B, AND linked_clip between slices!
    const activeArcs = deriveArcGeometries(split.plan, graph, { activeShotId: "seg1", scale: 2 })
    const upstream = activeArcs.find((a) => a.role === "upstream" && a.kind === "frame_ref")
    const downstream = activeArcs.find((a) => a.role === "downstream" && a.kind === "continue_from")
    const linked = activeArcs.find((a) => a.role === "linked" && a.kind === "linked_clip")

    assert.ok(upstream, "expected upstream frame_ref arc from seg3 -> seg1")
    assert.ok(upstream.x1 > upstream.x2, "editorial backward dependency flows right-to-left")
    assert.ok(upstream.d.startsWith("M ") && upstream.d.includes(" C "))
    assert.equal(upstream.showLabel, true)

    assert.ok(downstream, "expected downstream continue_from arc seg1 -> seg2")
    assert.equal(downstream.fromShot, "seg1")
    assert.equal(downstream.toShot, "seg2")

    assert.ok(linked, "expected linked_clip arc connecting Razor sibling slices of seg1")
    assert.equal(linked.fromShot, "seg1")
    assert.equal(linked.toShot, "seg1")
  })

  it("always surfaces red cycle arcs even when idle", () => {
    const cyclic = makePlan(
      [
        { id: "seg1", frames: 120, prompt: "A", refs: [{ kind: "shot_frame", shot_id: "seg2", selector: { by: "last" } }] },
        { id: "seg2", frames: 120, prompt: "B", refs: [{ kind: "shot_frame", shot_id: "seg1", selector: { by: "last" } }] },
      ],
      [
        { id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "seg2", track: "V1", at: 120, in: 0, out: 120 },
      ],
    )
    const graph = buildDependencyGraph(cyclic)
    const idleArcs = deriveArcGeometries(cyclic, graph, { activeShotId: null, scale: 2 })
    assert.equal(idleArcs.length, 2)
    assert.ok(idleArcs.every((a) => a.role === "cycle"))
  })

  it("tracks and unlinks role-prefixed <first-frame:seg1:7.2s> mentions in prompt, refs & keyframes", () => {
    const cyclic = makePlan(
      [
        {
          id: "seg1",
          frames: 240,
          prompt: "Match <first-frame:seg2:1.5s> pose",
        },
        {
          id: "seg2",
          frames: 240,
          prompt: "Follow up",
          refs: [{ kind: "mention", mention: "<first-frame:seg1:7.2s>" }],
        },
      ],
      [
        { id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 240 },
        { id: "c2", shot_id: "seg2", track: "V1", at: 240, in: 0, out: 240 },
      ],
      480,
    )

    const graph = buildDependencyGraph(cyclic)
    assert.equal(graph.edges.length, 2)
    const cycle = findCycles(cyclic, graph)
    assert.ok(cycle)
    const promptEdge = cycle.participatingEdges.find((e) => e.sourceKind === "prompt")
    assert.ok(promptEdge)
    const unlinked = removeDependencyEdge(cyclic, promptEdge)
    assert.equal(findCycles(unlinked), null)
    assert.equal(unlinked.shots[0].prompt, "Match pose")
  })

  it("enforces Edit Source boundaries and clears edit_mode on V2 lift or drag off Edit Source", () => {
    const sha = `sha256:${"a".repeat(64)}`
    const plan = {
      version: 2,
      fps: { num: 24, den: 1 },
      frames: 360,
      shots: [
        { id: "seg1", label: "Edit 1", frames: 120, prompt: "Edit coat", edit_mode: "vfx_edit" },
        { id: "seg2", label: "Gen 2", frames: 120, prompt: "Follow", keyframes: [{ image: "<Hero>", at_s: 1.0 }] },
      ],
      clips: [
        { id: "c1", shot_id: "seg1", track: "V1", at: 0, in: 0, out: 120 },
        { id: "c2", shot_id: "seg2", track: "V1", at: 120, in: 0, out: 120 },
      ],
      edit_sources: [{ id: "es1", at: 0, in: 0, out: 120, sha256: sha }],
    }

    // Lifting Edit Shot onto V2 clears `edit_mode` (no `edit_shot_on_v2` / `edit_mode_without_edit_source`)
    const lifted = reorderClipWithSeamRepair(plan, "c1", 24, "V2")
    assert.equal(lifted.plan.shots.find((s) => s.id === "seg1")?.edit_mode, null)
    assert.equal(lifted.plan.clips.find((c) => c.id === "c1")?.track, "V2")
    assert.ok(lifted.clearedSeams.some((c) => /Edit Source lock/.test(c.reason)))

    // Dragging Edit Shot past its Edit Source on V1 clears `edit_mode` and never crosses [0, 120)
    const movedOff = reorderClipWithSeamRepair(plan, "c1", 240, "V1")
    const movedC1 = movedOff.plan.clips.find((c) => c.id === "c1")
    assert.ok(movedC1 && movedC1.at >= 120)
    assert.equal(movedOff.plan.shots.find((s) => s.id === "seg1")?.edit_mode, null)

    // Dragging keyframed Generate Shot to at: 40 (crossing Edit Source [0, 120)) pushes it cleanly >= 120
    const pushed = reorderClipWithSeamRepair(plan, "c2", 40, "V1")
    const pushedC2 = pushed.plan.clips.find((c) => c.id === "c2")
    assert.ok(pushedC2 && pushedC2.at >= 120, `expected keyframed clip to stay outside edit_source [0,120), got at=${pushedC2?.at}`)
  })
})
