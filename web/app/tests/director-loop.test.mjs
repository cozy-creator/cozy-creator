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
  canPauseLoop,
  canResumeLoop,
  canStartLoop,
  canStopLoop,
  candidateFilmMedia,
  describeApprovalSummary,
  describeBudgetProgress,
  describeOtherMachine,
  formatUsdMicros,
  groupCandidateFilmsByShot,
  parseUsdInputToMicros,
  usdMicrosToInput,
} = await import("../src/canvas/timeline/directorLoop.ts")

function baseLoop(overrides = {}) {
  return {
    box_id: "box-1",
    proposal_id: "prop-1",
    status: "proposed",
    shots: [
      { id: "s1", label: "Opening" },
      { id: "s2", label: "Harbor" },
    ],
    max_renders: 4,
    renders_used: 0,
    max_retries_per_shot: 1,
    estimated_per_render_usd_micros: 150_000,
    is_local_machine: false,
    target_machine: "gpu-pod-1",
    default_max_usd_micros: 600_000,
    max_usd_micros: 600_000,
    spent_usd_micros: 0,
    in_flight_reserved_usd_micros: 0,
    rationale: "Render and verify opening shots.",
    status_message: "Awaiting explicit approval click to start rendering.",
    candidate_films: [],
    ...overrides,
  }
}

describe("directorLoop view-model helpers", () => {
  it("formats and parses editable USD cap input accurately", () => {
    assert.equal(formatUsdMicros(150_000), "$0.15")
    assert.equal(formatUsdMicros(0), "$0.00")
    assert.equal(usdMicrosToInput(600_000), "0.60")
    assert.equal(parseUsdInputToMicros("0.35"), 350_000)
    assert.equal(parseUsdInputToMicros("$1.25"), 1_250_000)
    assert.equal(parseUsdInputToMicros("2"), 2_000_000)
    assert.equal(parseUsdInputToMicros("-1.00"), null)
    assert.equal(parseUsdInputToMicros("abc"), null)
    assert.equal(parseUsdInputToMicros(""), null)
  })

  it("shows exact scope, rewrite disclosure, overrun note, max renders, estimated cost, and editable cap on rental", () => {
    const summary = describeApprovalSummary(baseLoop())
    assert.equal(summary.shotsText, "Opening (s1), Harbor (s2)")
    assert.equal(summary.mayRewriteScriptsText, "May rewrite scripts of: Opening (s1), Harbor (s2)")
    assert.equal(summary.maxRendersText, "At most 4 renders (up to 1 retry/shot)")
    assert.equal(summary.estimatedCostText, "~$0.15 / render on gpu-pod-1")
    assert.match(summary.overrunNote, /under way isn't stopped at this sum/)
    assert.equal(summary.defaultCapInput, "0.60")
    assert.equal(summary.editableCap, true)
    assert.equal(canStartLoop(baseLoop(), "0.60"), true)
    assert.equal(canStartLoop(baseLoop(), "0.00"), false)
    assert.equal(canStartLoop(baseLoop(), "bad"), false)
  })

  it("makes no number up where nothing says how long a render takes", () => {
    const unknown = baseLoop({ estimated_per_render_usd_micros: null, default_max_usd_micros: null })
    const summary = describeApprovalSummary(unknown)
    assert.equal(summary.estimatedCostText, "Not known: nothing says yet how long a render takes on gpu-pod-1")
    assert.equal(summary.defaultCapInput, "")
    assert.equal(canStartLoop(unknown, ""), false, "the person says the sum")
    assert.equal(canStartLoop(unknown, "2"), true)
  })

  it("shows No cost on this computer ($0 local GPU) when targeting local GPU", () => {
    const local = baseLoop({
      is_local_machine: true,
      target_machine: "local",
      estimated_per_render_usd_micros: 0,
      default_max_usd_micros: 0,
      max_usd_micros: 0,
    })
    const summary = describeApprovalSummary(local)
    assert.equal(summary.estimatedCostText, "No cost on this computer ($0 local GPU)")
    assert.equal(summary.overrunNote, null)
    assert.equal(summary.editableCap, false)
    assert.equal(canStartLoop(local, "0.00"), true)
    assert.equal(
      describeBudgetProgress({ ...local, status: "running", renders_used: 1 }),
      "1/4 renders · No cost",
    )
  })

  it("enforces Stop vs Pause vs Go on button states across lifecycle", () => {
    const running = baseLoop({ status: "running", renders_used: 1, spent_usd_micros: 150_000 })
    assert.equal(canPauseLoop(running), true)
    assert.equal(canStopLoop(running), true)
    assert.equal(canResumeLoop(running), false)

    const paused = baseLoop({ status: "paused", renders_used: 1, spent_usd_micros: 150_000 })
    assert.equal(canPauseLoop(paused), false)
    assert.equal(canResumeLoop(paused), true)
    assert.equal(canStopLoop(paused), true)

    const stopped = baseLoop({ status: "stopped" })
    assert.equal(canResumeLoop(stopped), false)
    assert.equal(canPauseLoop(stopped), false)
    assert.equal(canStopLoop(stopped), false)
  })

  it("groups side-by-side candidate films by shot in attempt order and resolves media previews", () => {
    const grouped = groupCandidateFilmsByShot([
      {
        shot_id: "s1",
        film_id: "f2",
        attempt: 2,
        video_sha256: "sha256:bbbb",
        video_path: "files/bbbb.mp4",
        thumb_url: "/v1/projects/p1/thumbs/bbbb?w=320",
        video_url: "/v1/projects/p1/files/bbbb.mp4",
        diagnosis: "Take 2 diagnosis",
        plays: true,
      },
      {
        shot_id: "s1",
        film_id: "f1",
        attempt: 1,
        video_sha256: "sha256:aaaa",
        video_path: "files/aaaa.mp4",
        diagnosis: "Take 1 diagnosis",
        plays: false,
      },
    ])
    assert.equal(grouped.length, 1)
    assert.equal(grouped[0].shotId, "s1")
    assert.deepEqual(
      grouped[0].films.map((f) => f.film_id),
      ["f1", "f2"],
    )
    const m1 = candidateFilmMedia("p1", grouped[0].films[0])
    assert.equal(m1.thumbUrl, "/v1/projects/p1/thumbs/aaaa?w=320")
    assert.equal(m1.videoUrl, "/v1/projects/p1/files/aaaa.mp4")
    const m2 = candidateFilmMedia("p1", grouped[0].films[1])
    assert.equal(m2.thumbUrl, "/v1/projects/p1/thumbs/bbbb?w=320")
    assert.equal(m2.videoUrl, "/v1/projects/p1/files/bbbb.mp4")
  })

  it("names another machine and its price only while paused, and asks for a sum where none was needed before", () => {
    const loop = (more) => ({ status: "paused", max_usd_micros: 500_000, other_machine: { name: "sting", usd_micros_per_hour: 1_430_000, estimated_per_render_usd_micros: 30_000 }, ...more })
    assert.deepEqual(describeOtherMachine(loop()), { name: "sting", costText: "$1.43 an hour, ~$0.03 / render", needsSum: false })
    assert.equal(describeOtherMachine(loop({ max_usd_micros: 0 })).needsSum, true)
    assert.deepEqual(describeOtherMachine(loop({ max_usd_micros: 0, other_machine: { name: "local" } })), { name: "local", costText: "No cost on local", needsSum: false })
    assert.match(describeOtherMachine(loop({ other_machine: { name: "sting", usd_micros_per_hour: 1_430_000 } })).costText, /isn't known yet/)
    assert.equal(describeOtherMachine(loop({ status: "running" })), null)
    assert.equal(describeOtherMachine(loop({ other_machine: null })), null)
  })
})
