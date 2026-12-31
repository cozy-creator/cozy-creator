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
  describeOtherMachine,
  describeProgress,
  groupCandidateFilmsByShot,
} = await import("../src/canvas/timeline/directorLoop.ts")

function baseLoop(overrides = {}) {
  return {
    box_id: "box-1",
    proposal_id: "prop-1",
    status: "proposed",
    shots: [
      { id: "s1", label: "Opening", render_ms: 60_000 },
      { id: "s2", label: "Harbor", render_ms: 120_000 },
    ],
    max_renders: 4,
    renders_used: 0,
    max_retries_per_shot: 1,
    left_ms: 180_000,
    target_machine: "gpu-pod-1",
    rationale: "Render and verify opening shots.",
    status_message: "",
    candidate_films: [],
    ...overrides,
  }
}

describe("directorLoop view-model helpers", () => {
  it("shows the scope, the limits and how long each shot takes, and no price anywhere", () => {
    const summary = describeApprovalSummary(baseLoop())
    assert.equal(summary.shotsText, "Opening (s1), Harbor (s2)")
    assert.equal(summary.mayRewriteScriptsText, "Qwen4 may change the words of: Opening (s1), Harbor (s2)")
    assert.equal(summary.limitText, "4 renders (one second try per shot)")
    assert.equal(describeApprovalSummary(baseLoop({ max_renders: 1, max_retries_per_shot: 0 })).limitText, "1 render (no second tries)")
    assert.equal(describeApprovalSummary(baseLoop({ max_retries_per_shot: 2 })).limitText, "4 renders (2 more tries per shot)")
    assert.equal(summary.timeText, "About 3 min on gpu-pod-1: Opening about 60 s, Harbor about 2 min. Longer with Qwen4's looks and second tries.")
    const one = describeApprovalSummary(baseLoop({ shots: [{ id: "s1", render_ms: 60_000 }], left_ms: 60_000, target_machine: "local" }))
    assert.equal(one.timeText, "About 60 s on this computer. Longer with Qwen4's looks and second tries.")
    const counted = baseLoop({ answers_counted: true, left_ms: 240_000 })
    assert.equal(describeApprovalSummary(counted).timeText, "About 4 min on gpu-pod-1: Opening about 60 s, Harbor about 2 min, and Qwen4's looks. Longer with second tries.")
    assert.equal(describeApprovalSummary({ ...counted, shots: counted.shots.slice(0, 1), max_retries_per_shot: 0 }).timeText, "About 4 min on gpu-pod-1 with Qwen4's looks.")
    assert.equal(describeProgress({ ...counted, status: "running" }), "0/4 renders · about 4 min left")
    for (const said of [...Object.values(summary), ...Object.values(one)]) assert.doesNotMatch(said, /\$|cost|USD/i)
  })

  it("makes no time up, and can start all the same", () => {
    const unknown = baseLoop({ left_ms: null })
    assert.equal(describeApprovalSummary(unknown).timeText, "Not known yet on gpu-pod-1")
    assert.match(describeApprovalSummary(baseLoop({ target_machine: null, left_ms: null })).timeText, /no GPU machine is ready/)
    assert.equal(canStartLoop(unknown), true)
    assert.equal(canStartLoop(baseLoop({ shots: [] })), false)
  })

  it("says while it goes on how long the renders take that are left", () => {
    assert.equal(describeProgress(baseLoop({ status: "running", renders_used: 1, left_ms: 120_000 })), "1/4 renders · about 2 min of rendering left")
    assert.equal(describeProgress(baseLoop({ status: "paused", left_ms: null })), "0/4 renders · time left not known yet")
    assert.equal(describeProgress(baseLoop({ status: "running", renders_used: 2, left_ms: 0 })), "2/4 renders")
    assert.equal(describeProgress(baseLoop({ status: "completed", renders_used: 2, left_ms: 0 })), "2/4 renders")
  })

  it("enforces Stop vs Pause vs Go on button states across lifecycle", () => {
    const running = baseLoop({ status: "running", renders_used: 1 })
    assert.equal(canPauseLoop(running), true)
    assert.equal(canStopLoop(running), true)
    assert.equal(canResumeLoop(running), false)

    const paused = baseLoop({ status: "paused", renders_used: 1 })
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

  it("names another machine and its time only while paused", () => {
    const loop = (more) => baseLoop({ status: "paused", other_machine: { name: "sting", left_ms: 120_000 }, ...more })
    assert.deepEqual(describeOtherMachine(loop()), { name: "sting", timeText: "about 2 min of rendering left" })
    assert.equal(describeOtherMachine(loop({ other_machine: { name: "sting" } })).timeText, "time left not known yet")
    assert.equal(describeOtherMachine(loop({ other_machine: { name: "sting", left_ms: 0 } })).timeText, null)
    assert.equal(describeOtherMachine(loop({ status: "running" })), null)
    assert.equal(describeOtherMachine(loop({ other_machine: null })), null)
  })
})
