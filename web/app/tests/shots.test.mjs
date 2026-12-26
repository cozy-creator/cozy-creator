import assert from "node:assert/strict"
import { existsSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

registerHooks({
  resolve(specifier, context, next) {
    if (specifier.startsWith(".") && context.parentURL?.startsWith("file:")) {
      const file = resolve(dirname(fileURLToPath(context.parentURL)), `${specifier}.ts`)
      if (existsSync(file)) return { url: pathToFileURL(file).href, shortCircuit: true }
    }
    return next(specifier, context)
  },
})

const { dividedAs, lengthIn, oneShot, partSaid, resized, said, withoutShot, withShot } = await import("../src/canvas/timeline/shots.ts")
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
    plan = said(plan, "shot-1", "a 60 second shot of a fox")
    assert.deepEqual(spans(plan), [["shot-1", 0, 60], ["b", 60, 70]])
    assert.equal(plan.frames, 70 * 24)
    // Pulled by hand it stays so, until the words name another length.
    plan = resized(plan, "shot-1", 42 * 24)
    plan = said(plan, "shot-1", "a 60 second shot of a red fox")
    assert.deepEqual(spans(plan)[0], ["shot-1", 0, 42])
    plan = said(plan, "shot-1", "a 30 second shot of a red fox")
    assert.deepEqual(spans(plan), [["shot-1", 0, 30], ["b", 30, 40]])
    plan = said(plan, "shot-1", "a red fox")
    assert.deepEqual(spans(plan), [["shot-1", 0, 5], ["b", 5, 15]])
    assert.deepEqual(spans(withoutShot(plan, "shot-1")), [["b", 0, 10]])
    assert.deepEqual(spans(withoutShot(withoutShot(plan, "shot-1"), "b")), [["shot-1", 0, 5]])
  })

  it("keeps a division with its shot, and drops it with the words or the length it was made of", () => {
    const parts = [{ start: 240, end: 480, prompt: "one" }, { start: 480, end: 720, prompt: "two" }]
    let plan = withShot(oneShot("first", 10), "b", 5 * 24)
    plan = dividedAs(said(plan, "b", "second"), "b", { end: 720, segments: parts })
    assert.deepEqual(spans(plan)[1], ["b", 10, 30])
    plan = resized(plan, "shot-1", 5 * 24)
    assert.deepEqual(plan.generate[1].segments.map((part) => [part.start, part.end]), [[120, 360], [360, 600]])
    plan = partSaid(plan, "b", 1, "two, by hand")
    assert.deepEqual(plan.generate[1].segments.map((part) => part.prompt), ["one", "two, by hand"])
    assert.equal(said(plan, "b", "second, other").generate[1].segments, undefined)
    assert.equal(resized(plan, "b", 100).generate[1].segments, undefined)
  })
})
