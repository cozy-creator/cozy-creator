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

const { dividedAs, lengthIn, oneShot, partSaid, resized, retold, withoutShot, withShot } = await import("../src/canvas/timeline/shots.ts")
const spans = (plan) => plan.generate.map((shot) => [shot.id, shot.start / 24, shot.end / 24])

describe("a video as shots (cl-1746)", () => {
  it("reads how long all of it is, and nothing else", () => {
    const read = {
      "a 60 second shot of a fox walking through snow at dusk, it stops, looks back, runs off": 60,
      "A 12s clip: rain on a window": 12,
      "one minute video of a harbour": 60,
      "half a minute, slow push in on a lighthouse": 30,
      "1 minute 30 seconds, a train crosses the valley": 90,
      "A fox in the snow, 20 seconds": 20,
      "A fox in the snow. Make it about 15 seconds.": 15,
      "a slow, 45-second tracking shot through a market": 45,
      "a fox trots off, 8 s": 8,
    }
    for (const [words, seconds] of Object.entries(read)) assert.equal(lengthIn(words), seconds, words)
    for (const words of ["a fox in the snow", "after 3 seconds she turns", "She waits 10 seconds and leaves with 5 bags", "60 foxes run", "3 seconds later it stops", ""]) assert.equal(lengthIn(words), undefined, words)
  })

  it("lets the words set a shot's length, and moves those after it", () => {
    let plan = withShot(oneShot("", 5), "b", 10 * 24)
    plan = retold(plan, "shot-1", "a 60 second shot of a fox")
    assert.deepEqual(spans(plan), [["shot-1", 0, 60], ["b", 60, 70]])
    assert.equal(plan.frames, 70 * 24)
    // Pulled by hand it stays so, until the words name another length.
    plan = resized(plan, "shot-1", 42 * 24)
    plan = retold(plan, "shot-1", "a 60 second shot of a red fox")
    assert.deepEqual(spans(plan)[0], ["shot-1", 0, 42])
    plan = retold(plan, "shot-1", "a 30 second shot of a red fox")
    assert.deepEqual(spans(plan), [["shot-1", 0, 30], ["b", 30, 40]])
    plan = retold(plan, "shot-1", "a red fox")
    assert.deepEqual(spans(plan), [["shot-1", 0, 5], ["b", 5, 15]])
    assert.deepEqual(spans(withoutShot(plan, "shot-1")), [["b", 0, 10]])
    assert.deepEqual(spans(retold(plan, "shot-1", "a 3 second shot of a fox", 5, 5))[0], ["shot-1", 0, 5])
  })

  it("keeps a division with its shot, and drops it with the words or the length it was made of", () => {
    const parts = [{ start: 240, end: 480, prompt: "one", ends: "It stands." }, { start: 480, end: 720, prompt: "two" }]
    let plan = withShot(oneShot("first", 10), "b", 5 * 24)
    plan = dividedAs(retold(plan, "b", "second"), "b", { end: 720, segments: parts }, 240)
    assert.deepEqual(spans(plan)[1], ["b", 10, 30])
    plan = resized(plan, "shot-1", 5 * 24)
    assert.deepEqual(plan.generate[1].segments.map((part) => [part.start, part.end]), [[120, 360], [360, 600]])
    plan = partSaid(plan, "b", 1, "two, by hand")
    assert.deepEqual(plan.generate[1].segments.map((part) => part.prompt), ["one", "two, by hand"])
    assert.equal(plan.generate[1].segments[0].ends, "It stands.")
    assert.equal(retold(plan, "b", "second, other").generate[1].segments, undefined)
    assert.equal(resized(plan, "b", 100).generate[1].segments, undefined)
    // An answer that comes after its shot has moved moves with it, and one without parts still says how long.
    const late = dividedAs(resized(plan, "b", 100), "b", { end: 720, segments: parts }, 240)
    assert.deepEqual(late.generate[1].segments.map((part) => [part.start, part.end]), [[120, 360], [360, 600]])
    assert.deepEqual(spans(dividedAs(plan, "b", { end: 120 + 7 * 24 }, 120))[1], ["b", 5, 12])
  })
})

const { doneOf, markable, markedTo, shotsView, unrendered, withMark } = await import("../src/canvas/timeline/shotsView.ts")

const { QUIET_RENDER } = await import("../src/canvas/state/types.ts")

describe("what a video box is in Focus (cl-1746)", () => {
  const SHA = "a".repeat(64)
  const number = (field, more) => ({ field, type: "number", label: field, ...more })
  const tools = new Map([
    ["m/generate", { id: "m/generate", makes: "video", fields: [{ field: "prompt", type: "prompt", label: "Prompt" }, number("duration_s", { default: 5, min: 5, max: 15 })] }],
    ["m/upscale", { id: "m/upscale", makes: "video", role: "upscale", fields: [{ field: "prompt", type: "prompt", label: "Prompt" }, number("duration_s", { default: 5 })] }],
  ])
  const box = (fields, ui, more) => ({ id: "n", localName: "shot", render: QUIET_RENDER, overlay: { kind: "idle" }, ui: { here: true, ...ui }, asset: { name: "shot", kind: "video", tool: "m/generate", fields, prefixes: [], ...more } })
  const file = { path: "/clip.mp4", sha256: SHA, field: "video", fps: 24, frames: 240 }
  const filmed = (fields = {}) => box(fields, {}, { sha256: SHA, approved: 1, main: file, prefixes: [{ number: 1, id: "t1", main: file }] })

  it("is written as shots: one from its words and length, more from its timeline", () => {
    const one = shotsView(box({ prompt: "a fox", duration_s: 8 }, { hereWords: true }), tools)
    assert.equal(one.kind, "write")
    assert.deepEqual([one.plan.frames, one.plan.generate[0].prompt, one.least, one.most, one.usual, one.longer], [192, "a fox", 5, 15, 5, false])
    const plan = withShot(oneShot("a fox", 60), "b", 120)
    assert.deepEqual(shotsView(box({ prompt: "a fox", video_timeline: plan }, { hereWords: true }), tools).plan, plan)
    assert.equal(shotsView({ ...box({ prompt: "a fox" }, { hereWords: true }, { tool: "m/upscale" }) }, tools), undefined)
    assert.equal(shotsView(box({ video_timeline: { version: 9 } }, { hereWords: true }), tools).kind, "unreadable")
  })

  it("is changed by one mark no longer than can be made, and shows what a take was changed by", () => {
    const fresh = shotsView(filmed(), tools)
    assert.equal(fresh.kind, "change")
    assert.equal(fresh.mark, undefined)
    assert.deepEqual(markable(fresh.plan, 100), { start: 0, end: 240 })
    assert.deepEqual(markable({ ...fresh.plan, frames: 1440 }, 1300), { start: 1080, end: 1440 })
    assert.deepEqual(markedTo({ ...fresh.plan, frames: 1440 }, { start: 100, end: 220 }, "end", 900), { start: 100, end: 460 })
    assert.deepEqual(markedTo({ ...fresh.plan, frames: 1440 }, { start: 100, end: 400 }, "start", 390), { start: 280, end: 400 })
    const marked = withMark(fresh.plan, { id: "x", start: 0, end: 240, prompt: "green" })
    assert.equal(shotsView(filmed({ video_timeline: marked }), tools).mark.prompt, "green")
    const before = { ...marked, source: { ...marked.source, sha256: `sha256:${"b".repeat(64)}` } }
    const after = shotsView(filmed(), tools, before)
    assert.deepEqual([after.mark.prompt, after.from], ["green", "another video"])
    assert.match(shotsView(filmed({ video_timeline: oneShot("three shots", 60) }), tools).blocked, /aren't rendered yet/)
  })

  it("renders no more than Calcifer says it makes", () => {
    const [one, long, two] = [oneShot("a", 15), oneShot("a", 60), withShot(oneShot("a", 5), "b", 120)]
    const why = (plan, more) => unrendered(plan, { most: 15, longer: false, several: false, ...more })
    assert.deepEqual([one, long, two].map((plan) => Boolean(why(plan))), [false, true, true])
    assert.deepEqual([one, long, two].map((plan) => Boolean(why(plan, { longer: true }))), [false, false, true])
    assert.deepEqual([one, long, two].map((plan) => why(plan, { longer: true, several: true })), [undefined, undefined, undefined])
  })

  it("counts the parts a growing film has", () => {
    const [shot] = oneShot("a fox", 20).generate
    const parts = [{ start: 0, end: 240, prompt: "" }, { start: 240, end: 480, prompt: "" }]
    assert.deepEqual([0, 239, 480].map((frames) => doneOf([{ ...shot, segments: parts }], frames)), [0, 1, 2])
  })
})
