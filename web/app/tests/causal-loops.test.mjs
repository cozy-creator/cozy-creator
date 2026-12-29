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

const { computeCausalLayout } = await import("../src/canvas/timeline/causalLayout.ts")
const { summarizeEditorialSlices } = await import("../src/canvas/timeline/causalLayout.ts")
const shot = (id, ...reads) => ({ id, frames: 144, prompt: `${id} ${reads.map((r) => `<${r}:last>`).join(" ")}`, refs: reads.map((r) => ({ type: "shot_frame", shot_id: r, selector: { by: "last" } })) })
const film = (shots) => ({ version: 2, fps: { num: 24, den: 1 }, frames: 144 * shots.length, shots, clips: shots.map((s, n) => ({ id: `c-${s.id}`, shot_id: s.id, track: "V1", at: 144 * n, in: 0, out: 144 })), edit_sources: [], audio_tracks: [] })
const told = (shots) => {
  const l = computeCausalLayout(film(shots))
  return { columns: l.columns.map((c) => `${c.title}: ${c.shotIds.join(",")}`), loop: l.nodes.filter((n) => n.inCycle).map((n) => n.shotId), red: l.edges.filter((e) => e.isCycle).map((e) => `${e.fromShot}>${e.toShot}`), named: l.cycle?.cycleShots }
}

describe("a loop is shown as what it is", () => {
  it("one loop, one before it and one behind it", () => {
    const got = told([shot("start"), shot("a", "start", "b"), shot("b", "a"), shot("behind", "b")])
    console.log("one", JSON.stringify(got))
    assert.deepEqual([got.loop.sort(), got.red.sort()], [["a", "b"], ["a>b", "b>a"]])
  })
  it("two loops, and one that only waits behind the second", () => {
    const got = told([shot("a", "b"), shot("b", "a"), shot("x", "y"), shot("y", "x"), shot("behind", "y")])
    console.log("two", JSON.stringify(got))
    assert.deepEqual([got.loop.sort(), got.red.sort()], [["a", "b", "x", "y"], ["a>b", "b>a", "x>y", "y>x"]])
  })
  it("a link inside the loop's shots that closes no loop by itself", () => {
    const got = told([shot("a", "c"), shot("b", "a"), shot("c", "b", "a")])
    console.log("chord", JSON.stringify(got))
    // a reads c, c reads b, b reads a: that's a loop of all three beside the one of a and c.
    assert.deepEqual(got.loop.sort(), ["a", "b", "c"])
  })
})
