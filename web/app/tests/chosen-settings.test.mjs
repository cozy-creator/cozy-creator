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

const { chosenOf, grouped, promptSaved, settingsOf, settingWords } = await import("../src/canvas/chosen.ts")
const { extractTakeDetails } = await import("../src/canvas/takeDetailsData.ts")
const { EMPTY_SET, QUIET_RENDER, asNodeId } = await import("../src/canvas/state/types.ts")

const H3 = {
  id: "minimax-h3/generate", package: "minimax-h3", package_title: "MiniMax H3", function: "generate", release: "1", name: "generate", label: "MiniMax H3", makes: "video",
  fields: [
    { field: "prompt", type: "prompt", label: "Prompt" },
    { field: "duration_s", type: "number", label: "Duration s", min: 5, max: 15, unit: "s", auto: true, inferable: true, usual: 5 },
    { field: "aspect_ratio", type: "shape", label: "Aspect ratio", auto: true, inferable: true },
    { field: "hear_source_audio", type: "toggle", label: "Hear source audio", auto: true, inferable: true, usual: false },
    { field: "generate_audio", type: "toggle", label: "Generate audio", auto: true, inferable: true, usual: true },
    { field: "turbo", type: "toggle", label: "Turbo", default: true },
  ],
}
const tools = new Map([[H3.id, H3]])
const PROMPT = "A silent 15 second shot of a lighthouse"
const REWRITE = { basis: "b1", active: true, prompt: "[Shot 1] …", chosen: { duration_s: { value: 15, said: "15 second" }, hear_source_audio: { value: false, said: "silent" }, generate_audio: { value: false, said: "silent" }, aspect_ratio: { value: "16:9" } } }

const box = (fields, { basis = "b1", overlay = { kind: "idle" } } = {}) => ({
  id: asNodeId("shot"), localName: "shot", servedName: "shot",
  asset: { name: "shot", kind: "video", tool: H3.id, basis, fields: { prompt: PROMPT, enhanced: { [H3.id]: REWRITE }, ...fields } },
  overlay, render: QUIET_RENDER, ui: {}, missing: EMPTY_SET,
})
const said = (view) => settingsOf(view, tools).map(({ field, value, by }) => `${settingWords(field, value)} (${by})`)

describe("cl-1690: what a box says it will send", () => {
  it("shows everything the rewriter read, and what it chose by itself", () => {
    assert.deepEqual(said(box({})), ["15 s (words)", "16:9 (rewriter)", "Hear source audio: off (words)", "Generate audio: off (words)"])
    const read = grouped(settingsOf(box({}), tools).filter(({ by }) => by === "words"))
    assert.deepEqual(read.map(({ words, held }) => [words, held.length]), [["15 s", 1], ["silent", 2]])
  })
  it("leaves what a person set, a default picked on purpose too", () => {
    assert.deepEqual(said(box({ duration_s: 15, generate_audio: false })), ["15 s (person)", "16:9 (rewriter)", "Hear source audio: off (words)", "Generate audio: off (person)"])
  })
  it("a length given back to Auto is read anew, where the rewriter wasn't asked about it", () => {
    const enhanced = { [H3.id]: { ...REWRITE, chosen: { generate_audio: { value: false, said: "silent" } }, unasked: ["duration_s"] } }
    assert.deepEqual(said(box({ enhanced, duration_s: 8 })), ["8 s (person)", "Hear source audio: off (default)", "Generate audio: off (words)"])
    assert.equal(chosenOf(box({ enhanced, duration_s: null })), undefined)
  })
  it("a rewrite for a silent shot says nothing once sound is set by hand", () => {
    assert.deepEqual(said(box({ generate_audio: true })), ["5 s (default)", "Hear source audio: off (default)", "Generate audio: on (person)"])
  })
  it("doesn't show an older reading for other words, or none at all as if nothing was found", () => {
    const usual = ["5 s (default)", "Hear source audio: off (default)", "Generate audio: on (default)"]
    assert.deepEqual(said(box({}, { basis: "b2" })), usual)
    assert.equal(chosenOf(box({}, { basis: "b2" })), undefined)
    const typing = box({}, { overlay: { kind: "writing", fieldDrafts: { prompt: `${PROMPT}, at night` } } })
    assert.equal(promptSaved(typing, tools), false)
    assert.deepEqual(said(typing), usual)
  })
  it("a take shows what was sent and who chose it", () => {
    const take = { number: 1, state: "done", origin: "generated", tool: H3.id, fields: { prompt: PROMPT }, settings: { duration_s: { value: 15, by: "words" }, generate_audio: { value: true, by: "default" }, aspect_ratio: { value: "1:1", by: "person" } } }
    assert.deepEqual(extractTakeDetails(take, tools).settings.map(({ words, by }) => [words, by]), [["15 s", "from the prompt"], ["Generate audio: on", "usual"], ["1:1", null]])
  })
  it("a take says once, in the person's words, what one phrase turned, and nothing of a switch nobody turned on", () => {
    const of = (settings, chosen) => extractTakeDetails({ number: 1, state: "done", origin: "generated", tool: H3.id, fields: { prompt: PROMPT, enhanced: { [H3.id]: { ...REWRITE, chosen } } }, settings }, tools).settings.map(({ words, by }) => [words, by])
    const off = (by) => ({ value: false, by })
    assert.deepEqual(of({ generate_audio: off("words"), hear_source_audio: off("words") }, REWRITE.chosen), [["silent", "from the prompt"]])
    assert.deepEqual(of({ generate_audio: { value: true, by: "default" }, hear_source_audio: off("default") }, {}), [["Generate audio: on", "usual"]])
    assert.deepEqual(of({ generate_audio: off("person"), hear_source_audio: off("default") }, {}), [["Generate audio: off", null]])
  })
})
