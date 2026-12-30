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

const { isNewVideo, makesShots, onTimeline, opensOnChat, timelineFromWords } = await import("../src/canvas/timeline/opens.ts")
const { validPlanV2 } = await import("../src/canvas/timeline/videoPlan.ts")
const { tooLong } = await import("../src/canvas/timeline/timelineGraph.ts")

const H3 = "_/minimax-h3"
const box = (fields = {}, asset = {}, ui = {}) => ({ id: "b", localName: "Walk", overlay: { kind: "idle" }, ui, asset: { name: "Walk", kind: "video", tool: H3, fields, ...asset } })
const plan = { version: 2, fps: { num: 24, den: 1 }, frames: 0, shots: [], clips: [] }

const planFromWords = (view) => timelineFromWords(view).video_timeline

describe("which video boxes open with the timeline (cl-1847)", () => {
  it("one that has a timeline; a new, empty H3 box only once somebody asks for one", () => {
    assert.ok(onTimeline(box({ video_timeline: plan })))
    assert.ok(!onTimeline(box()))
    assert.ok(isNewVideo(box()))
    assert.ok(isNewVideo(box({ node_kind: "video", prompt: "  ", lora: [], quality: "full", turbo: false })), "Quality and Turbo are on the timeline's page, too")
    assert.ok(onTimeline(box({}, {}, { newTimeline: true })))
  })

  it("a box that names H3's function has one as well", () => {
    for (const tool of ["minimax-h3", "minimax-h3/generate", "_/minimax-h3/generate"]) assert.ok(makesShots(box({}, { tool }).asset), tool)
  })

  it("an empty one whose chat with Qwen4 has begun, on that chat, and only as it's opened", () => {
    assert.ok(opensOnChat(box({}, { director: "begun" })) && opensOnChat(box({}, { director: "asks" })))
    for (const other of [box(), box({ prompt: "Fog" }, { director: "begun" }), box({ video_timeline: plan }, { director: "begun" }), box({}, { director: "begun", tool: "_/ltx-2.5/generate" })]) assert.ok(!opensOnChat(other))
    assert.ok(!onTimeline(box({}, { director: "begun" })), "open on its words, it stays there: cleared to be written anew, or as somebody writes in its chat elsewhere")
  })

  it("a new one that gets another model isn't on it any more", () => {
    assert.ok(!onTimeline(box({}, { tool: "_/ltx-2.5/generate" }, { newTimeline: true })))
  })

  it("no other: not one with words, a picture or a take, and no other tool's", () => {
    for (const one of [box({ prompt: "Fog" }), box({ seed: 12345 }), box({ duration_s: 9 }), box({ aspect_ratio: "9:16" }), box({ first_frame: "<Pier>" }), box({ keyframes: [{ image: "<Pier>", at_s: 1 }] }), box({}, { prefixes: [{ number: 1 }] }), box({}, { sha256: "sha256:aa" }), box({}, { making: ["take"] })]) {
      assert.ok(!isNewVideo(one) && !onTimeline(one), JSON.stringify(one.asset))
    }
    for (const tool of ["_/ltx-2.5", "_/minimax-h3/edit", "_/minimax-h3/upscale", "_/minimax-h3/retake", "cozy/auto", "cozy/edit", "alice/minimax-h3/generate", null]) {
      const other = box({}, { tool })
      assert.ok(!makesShots(other.asset) && !isNewVideo(other) && !onTimeline(other), String(tool))
    }
    assert.ok(!onTimeline(box({ video_timeline: plan }, { timeline: { tracks: [] } })), "an Edit of clips")
    assert.ok(!onTimeline(undefined))
  })

  it("a box's words, length, seed and pictures are its first shot", () => {
    const made = planFromWords(box({ prompt: "INT. PIER\n\n  <Mara>  waits.\n", duration_s: 7, seed: 41, quality: "high" }))
    assert.ok(validPlanV2(made))
    assert.deepEqual([made.frames, made.shots.length, made.shots[0].frames, made.shots[0].prompt, made.shots[0].seed], [168, 1, 168, "INT. PIER\n\n  <Mara>  waits.\n", 41])
    assert.deepEqual(made.clips.map((c) => [c.shot_id === made.shots[0].id, c.track, c.at, c.in, c.out]), [[true, "V1", 0, 0, 168]])
    assert.equal("quality" in made.shots[0], false, "the box's settings go for all its shots")

    const pinned = planFromWords(box({ prompt: "Fog", first_frame: "<Pier>", last_frame: "<Sea>", keyframes: [{ image: "<Boat>", at_s: 2 }] }))
    assert.ok(validPlanV2(pinned))
    assert.deepEqual(pinned.shots[0].keyframes.map((k) => [k.image, Math.round(k.at_s * 24)]), [["<Pier>", 0], ["<Boat>", 48], ["<Sea>", 119]])
    assert.equal("seed" in pinned.shots[0], false)

    // What its first shot has, the box has no more: Calcifer gives a box's own pictures to whichever shot opens and closes the video, and its seed to all.
    const fields = timelineFromWords(box({ prompt: "Fog", first_frame: "<Pier>", last_frame: "<Sea>", seed: 41, quality: "full", aspect_ratio: "9:16" }))
    assert.deepEqual({ ...fields, video_timeline: 0 }, { video_timeline: 0, first_frame: null, last_frame: null, seed: null })
    assert.deepEqual(Object.keys(timelineFromWords(box({ prompt: "Fog" }))), ["video_timeline"])

    // Qwen4 read a length and no sound out of the words, and the box shows it. What somebody set themselves comes first, and goes for all shots.
    const read = { duration_s: 12, generate_audio: false, hear_source_audio: false }
    const [shot] = timelineFromWords(box({ prompt: "Twelve seconds, no sound." }), read).video_timeline.shots
    assert.deepEqual([shot.frames, shot.generate_audio, "hear_source_audio" in shot], [288, false, false], "a song laid under it later is heard")
    const [own] = timelineFromWords(box({ prompt: "Fog", duration_s: 6, generate_audio: true }), read).video_timeline.shots
    assert.deepEqual([own.frames, "generate_audio" in own, "hear_source_audio" in own], [144, false, false])
    assert.equal(timelineFromWords(box({ prompt: "To the song" }), { hear_source_audio: true }).video_timeline.shots[0].hear_source_audio, true)
    const { video_timeline: read40 } = timelineFromWords(box({ prompt: "Fog" }), { ...read, duration_s: 40 })
    assert.ok(!tooLong(read40) && !("generate_audio" in read40.shots[0]), "a long one is rendered as its box, whose words are read")

    const long = planFromWords(box({ prompt: "Fog", duration_s: 40 }))
    assert.ok(validPlanV2(long) && !tooLong(long) && long.frames === 960, "one long shot stays whole")
    // Calcifer lets it have nothing of its own, and renders it as its box, which keeps the rest.
    const whole = timelineFromWords(box({ prompt: "Fog", duration_s: 40, first_frame: "<Pier>", seed: 41 }))
    assert.deepEqual([Object.keys(whole), tooLong(whole.video_timeline), Object.keys(whole.video_timeline.shots[0]).sort()], [["video_timeline"], undefined, ["color", "frames", "id", "label", "prompt"]])
  })
})

describe("The assets beside a Timeline", () => {
  const one = (name, field, words, more) => ({ name, shown: { field }, words: `${name} ${words}`.toLowerCase(), at: 0, x: 0, y: 0, used: 0, ...more })
  const all = [
    one("Ferry", "video", "A small blue boat comes in", { at: 1, y: 300, used: 2 }),
    one("Pier 10", "image", "Wood and rope", { at: 3, y: 0, x: 50 }),
    one("Pier 9", "image", "", { at: 2, y: 0, x: 0 }),
  ]
  const every = { order: "newest", noVideos: false, noPictures: false, unused: false, width: 268 }
  const names = async (typed, view) => (await vite.ssrLoadModule("/src/canvas/timeline/AssetsPanel.tsx")).listed(all, typed, { ...every, ...view }).map(({ name }) => name)
  it("are found by their names and by the words they were made from", async () => {
    assert.deepEqual(await names("boat"), ["Ferry"])
    assert.deepEqual(await names("rope pier"), ["Pier 10"])
    assert.deepEqual(await names("castle"), [])
  })
  it("are listed newest first, by name or as on the canvas, without what's left out", async () => {
    assert.deepEqual(await names(""), ["Pier 10", "Pier 9", "Ferry"])
    assert.deepEqual(await names("", { order: "name" }), ["Ferry", "Pier 9", "Pier 10"])
    assert.deepEqual(await names("", { order: "canvas" }), ["Pier 9", "Pier 10", "Ferry"])
    assert.deepEqual(await names("", { noPictures: true }), ["Ferry"])
    assert.deepEqual(await names("", { unused: true }), ["Pier 10", "Pier 9"])
  })
})
