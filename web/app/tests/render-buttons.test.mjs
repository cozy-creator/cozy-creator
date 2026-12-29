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

const { shotButton, videoButton } = await import("../src/canvas/timeline/renderButtons.ts")
const { addShotRef, pinKeyframe, removeShot, trimClip, validPlanV2 } = await import("../src/canvas/timeline/videoPlan.ts")
const { toggleSeamContinuity, tooLong } = await import("../src/canvas/timeline/timelineGraph.ts")
const { ackRenderOverlay, reconcileRenderFromSnapshot, startRenderOverlay, watchTakeOverlay } = await import("../src/canvas/state/renderOverlay.ts")
const { QUIET_RENDER, watchTakeOf } = await import("../src/canvas/state/types.ts")

const shot = (id, label, more = {}) => ({ id, label, frames: 120, prompt: `${label} in fog`, ...more })
const plan = {
  version: 2, fps: { num: 24, den: 1 }, frames: 360,
  shots: [shot("seg1", "Harbour"), shot("seg2", "Street"), shot("seg3", "Window")],
  clips: ["seg1", "seg2", "seg3"].map((id, n) => ({ id: `c${n}`, shot_id: id, track: "V1", at: 120 * n, in: 0, out: 120 })),
}
const film = (shot) => ({ id: `f-${shot}`, shot, number: 1, plays: true, suits: true, offset: 0, holds: 120, frames: 120, main: { path: "files/a.mp4", sha256: "sha256:aa", field: "video" } })
const gap = "Nothing is shown from 0:05 to 0:07."

describe("What a render makes, said before it's paid (cl-1847)", () => {
  it("says for the whole video how many shots Calcifer will make, and which", () => {
    const will = (video) => ({ video, shots: {} })
    assert.deepEqual(videoButton(plan, will({ shots: ["seg3", "seg1"] })), { label: "Render video (2 shots)", title: "Renders Window and Harbour, then puts the video together.", makes: ["seg3", "seg1"] })
    assert.equal(videoButton(plan, will({ shots: ["seg1"] })).label, "Render video (1 shot)")
    const none = videoButton(plan, will({ shots: [] }))
    assert.deepEqual([none.label, none.makes, none.refused], ["Assemble video", [], undefined])
    assert.deepEqual(videoButton(plan, will({ shots: ["seg1"], refused: gap })), { label: "Render video", title: gap, refused: gap, makes: ["seg1"] })
  })

  it("says for one shot which others go first, and which films are of earlier words then", () => {
    const will = { video: { shots: [], refused: gap }, shots: { seg1: { shots: ["seg1"] }, seg2: { shots: ["seg1", "seg3", "seg2"] }, seg3: { shots: [], refused: "Window has no script yet." } } }
    const alone = shotButton(plan, "seg1", will, [film("seg1"), film("seg2")], ["seg2", "seg3"])
    assert.deepEqual(alone, { label: "Regenerate shot", title: "Renders Harbour only. Street keeps its film, marked as made for earlier words.", makes: ["seg1"] }, "a gap elsewhere refuses nothing here")
    const three = shotButton(plan, "seg2", will, [], ["seg3"])
    assert.deepEqual(three, { label: "Render 3 shots", title: "Street needs a picture of Harbour and Window, so those are rendered first.", makes: ["seg1", "seg3", "seg2"] })
    assert.equal(shotButton(plan, "seg3", will, [], []).refused, "Window has no script yet.")
    const loop = "Harbour and Street wait for each other."
    assert.equal(shotButton(plan, "seg1", { video: { shots: [], refused: loop }, shots: {} }, [], []).refused, loop)
    assert.ok(shotButton(plan, "seg9", will, [], []).refused, "one that Calcifer hasn't got yet isn't rendered on a guess")
  })

  it("names no number where the video goes the ordinary way", () => {
    const one = { ...plan, shots: [plan.shots[0]], clips: [plan.clips[0]] }
    assert.deepEqual(videoButton(one, null), { label: "Render video", title: "Render the video", refused: undefined })
    assert.ok(videoButton({ ...one, shots: [{ ...one.shots[0], prompt: " " }] }, undefined).refused)
  })

  it("takes one long shot alone, of any length", () => {
    const long = { ...plan, frames: 960, shots: [shot("seg1", "Harbour", { frames: 960 })], clips: [{ ...plan.clips[0], out: 960 }] }
    assert.ok(validPlanV2(long) && !tooLong(long))
    assert.deepEqual([-48, 240].map((by) => trimClip(long, "c0", "end", by).plan.shots[0].frames), [912, 1200])
    assert.equal(trimClip({ ...long, frames: 120, shots: [shot("seg1", "Harbour", { seed: 4 })], clips: [plan.clips[0]] }, "c0", "end", 900).plan.shots[0].frames, 360, "with a seed of its own it stays within 15 seconds")
  })

  it("leaves an old plan's long shots as they are beside others, to be shortened or taken out", () => {
    const [harbour, street, window] = [shot("seg1", "Harbour", { frames: 480 }), shot("seg2", "Street", { frames: 480 }), shot("seg3", "Window")]
    const old = { ...plan, frames: 1080, shots: [harbour, street, window], clips: [{ ...plan.clips[0], out: 480 }, { ...plan.clips[1], at: 480, out: 480 }, { ...plan.clips[2], at: 960 }] }
    assert.ok(validPlanV2(old) && !tooLong(old))
    const shorter = trimClip(old, "c0", "end", -200).plan
    assert.deepEqual([shorter.shots[0].frames, tooLong(shorter)], [280, undefined], "the other one doesn't stand in its way")
    assert.equal(trimClip(old, "c1", "end", 200).plan.shots[1].frames, 480, "no longer than it is")
    assert.equal(tooLong(removeShot(old, "seg2")), undefined)
    // What Calcifer doesn't let one have, by its rule.
    const wrong = [
      addShotRef(old, "seg1", { kind: "mention", mention: "<Mara>" }),
      { ...old, shots: [harbour, street, { ...window, prompt: "On from <seg2:last>" }] },
      { ...old, shots: [{ ...harbour, seed: 4 }, street, window] },
      { ...old, clips: [{ ...old.clips[0], out: 200 }, { ...old.clips[0], id: "c9", at: 200, in: 200 }, ...old.clips.slice(1)] },
      { ...old, edit_sources: [{ id: "es1", at: 0, in: 0, out: 480, sha256: `sha256:${"a".repeat(64)}` }] },
      toggleSeamContinuity(old, "c1", "c2").plan,
    ]
    assert.deepEqual(wrong.map((one) => tooLong(one)?.id), ["seg1", "seg2", "seg1", "seg1", "seg1", "seg2"])
    const pinned = pinKeyframe(old, "seg1", { image: "<Pier>", at_s: 1 })
    assert.equal(tooLong(pinned.plan)?.id, "seg1")
  })
})

describe("A render that had nothing to make (cl-1847)", () => {
  // Its take came and went between two looks, so the box is the very same as before: the page shows its video again, and doesn't wait for the take.
  it("lets go of its take though nothing about the box changed", () => {
    const asset = { name: "Film", kind: "video", standing: "current", version: 1, prefixes: [{ number: 1, id: "first" }] }
    const seen = (render, rowSeq) => reconcileRenderFromSnapshot(render, asset, { rowSeq, queued: false, here: true, madeHere: false, prevAsset: asset }).render
    const asked = watchTakeOverlay(startRenderOverlay(QUIET_RENDER, { takeId: "second" }), "second")
    assert.equal(watchTakeOf({ render: seen(asked, 7) }), "second", "nobody has answered yet")
    const answered = ackRenderOverlay(asked, { takeId: "second", ackSeq: 8 })
    assert.equal(watchTakeOf({ render: seen(answered, 7) }), "second", "the box is from before the ask")
    assert.equal(watchTakeOf({ render: seen(answered, 8) }), undefined)
  })
})
