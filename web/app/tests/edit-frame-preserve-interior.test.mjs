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

const { parseEditFrame, resolveInitialPreserveInterior } = await import("../src/canvas/cropMath.ts")
const { buildApplyEditFramePatch } = await import("../src/canvas/referenceColumn.ts")
const { EMPTY_SET, QUIET_RENDER, asNodeId } = await import("../src/canvas/state/types.ts")

const IMAGE_TOOL = {
  id: "pkg/image",
  package: "pkg",
  package_title: "Pkg",
  function: "gen",
  release: "1",
  name: "image",
  label: "Image",
  makes: "image",
  fields: [
    { field: "prompt", type: "prompt", label: "Prompt" },
    { field: "aspect_ratio", type: "shape", label: "Aspect", ratios: ["1:1", "4:3", "3:2", "16:9"] },
  ],
}

const TOOLS = new Map([[IMAGE_TOOL.id, IMAGE_TOOL]])

function makeImageNode(hereWords) {
  return {
    id: asNodeId("node:img"),
    localName: "img_1",
    serverName: "img_1",
    asset: {
      name: "img_1",
      kind: "image",
      noun: "take",
      standing: "ready",
      tool: IMAGE_TOOL.id,
      version: 1,
      versions: 1,
      prefixes: [],
      fields: {},
    },
    pose: { kind: "settled", card: { x: 0, y: 0, w: 300 } },
    overlay: { kind: "idle" },
    render: QUIET_RENDER,
    ui: {
      here: true,
      hereWords,
      selected: false,
      hot: false,
      editing: false,
      more: false,
      continuing: false,
      timelineOpen: false,
      slowOpen: false,
      refused: "",
      queued: false,
      waiting: EMPTY_SET,
    },
  }
}

describe("cr-584: parseEditFrame preserve_interior wire compatibility", () => {
  it("preserves explicit boolean preserve_interior on outpaint frames and keeps omitted frames backwards-compatible", () => {
    const omitted = parseEditFrame({ x: -0.25, y: 0, w: 1.5, h: 1 })
    assert.deepEqual(omitted, { x: -0.25, y: 0, w: 1.5, h: 1 })
    assert.equal("preserve_interior" in omitted, false)

    const locked = parseEditFrame({ x: -0.25, y: 0, w: 1.5, h: 1, preserve_interior: true })
    assert.deepEqual(locked, { x: -0.25, y: 0, w: 1.5, h: 1, preserve_interior: true })

    const unlocked = parseEditFrame({ x: -0.25, y: 0, w: 1.5, h: 1, preserve_interior: false })
    assert.deepEqual(unlocked, { x: -0.25, y: 0, w: 1.5, h: 1, preserve_interior: false })

    // Combined crop + outpaint still has outpaint edges, so preserve_interior is kept.
    const combined = parseEditFrame({ x: 0.2, y: 0, w: 1.2, h: 1, preserve_interior: true })
    assert.deepEqual(combined, { x: 0.2, y: 0, w: 1.2, h: 1, preserve_interior: true })

    // Non-boolean wire junk is ignored rather than leaking through.
    const nonBool = parseEditFrame({ x: -0.25, y: 0, w: 1.5, h: 1, preserve_interior: "yes" })
    assert.deepEqual(nonBool, { x: -0.25, y: 0, w: 1.5, h: 1 })
    assert.equal("preserve_interior" in nonBool, false)
  })

  it("drops preserve_interior on pure crops inside [0, 1]^2", () => {
    const pureCrop = parseEditFrame({ x: 0.1, y: 0.1, w: 0.5, h: 0.5, preserve_interior: true })
    assert.deepEqual(pureCrop, { x: 0.1, y: 0.1, w: 0.5, h: 0.5 })
    assert.equal("preserve_interior" in pureCrop, false)
  })
})

describe("cr-584: resolveInitialPreserveInterior workflow defaults & reopen behavior", () => {
  it("uses workflow default on fresh framing and pure crops, and restores saved lock state on outpaint reopen", () => {
    // Fresh framing
    assert.equal(resolveInitialPreserveInterior(null, true), true)
    assert.equal(resolveInitialPreserveInterior(null, false), false)

    // Saved pure crop uses workflow default if user later expands
    const pureCrop = { x: 0.1, y: 0.1, w: 0.5, h: 0.5 }
    assert.equal(resolveInitialPreserveInterior(pureCrop, true), true)
    assert.equal(resolveInitialPreserveInterior(pureCrop, false), false)

    // Reopening already-saved locked outpaint in crop_edit_target (default false) keeps interior locked
    const savedLocked = { x: -0.25, y: 0, w: 1.5, h: 1, preserve_interior: true }
    assert.equal(resolveInitialPreserveInterior(savedLocked, false), true)

    // Reopening already-saved unlocked outpaint (omitted or false) in crop_own_image (default true) stays unlocked
    const savedUnlockedOmitted = { x: -0.25, y: 0, w: 1.5, h: 1 }
    const savedUnlockedFalse = { x: -0.25, y: 0, w: 1.5, h: 1, preserve_interior: false }
    assert.equal(resolveInitialPreserveInterior(savedUnlockedOmitted, true), false)
    assert.equal(resolveInitialPreserveInterior(savedUnlockedFalse, true), false)
  })
})

describe("cr-584: buildApplyEditFramePatch two-workflow serialization", () => {
  const outpaint = { x: -0.25, y: 0, w: 1.5, h: 1 }

  it("defaults crop_own_image (hereWords: false) to preserve_interior: true and respects explicit false override", () => {
    const ownView = makeImageNode(false)

    const defaultPatch = buildApplyEditFramePatch({
      name: "img_1",
      view: ownView,
      tools: TOOLS,
      frame: outpaint,
      srcW: 1000,
      srcH: 1000,
      targetVersion: 1,
      currentValues: { prompt: "a cabin in the pines" },
    })
    assert.deepEqual(defaultPatch.edit_frame, { x: -0.25, y: 0, w: 1.5, h: 1, preserve_interior: true })
    assert.equal(defaultPatch.aspect_ratio, "3:2")
    assert.equal(defaultPatch.prompt, "<edit:self.1> a cabin in the pines")

    const explicitUnlocked = buildApplyEditFramePatch({
      name: "img_1",
      view: ownView,
      tools: TOOLS,
      frame: { ...outpaint, preserve_interior: false },
      srcW: 1000,
      srcH: 1000,
      targetVersion: 1,
      currentValues: { prompt: "a cabin in the pines" },
    })
    // xs-291: explicit `preserve_interior: false` from CropOverlay must be preserved so
    // parameter inference never treats an explicit uncheck as unset.
    assert.deepEqual(explicitUnlocked.edit_frame, { x: -0.25, y: 0, w: 1.5, h: 1, preserve_interior: false })
  })

  it("defaults crop_edit_target (hereWords: true) to unlocked and respects explicit true override", () => {
    const editView = makeImageNode(true)

    const defaultPatch = buildApplyEditFramePatch({
      name: "img_1",
      view: editView,
      tools: TOOLS,
      frame: outpaint,
      srcW: 1000,
      srcH: 1000,
      currentValues: { prompt: "<edit:hero> widen the hallway" },
    })
    assert.deepEqual(defaultPatch.edit_frame, { x: -0.25, y: 0, w: 1.5, h: 1 })
    assert.equal("preserve_interior" in defaultPatch.edit_frame, false)
    assert.equal(defaultPatch.aspect_ratio, "3:2")

    const explicitLocked = buildApplyEditFramePatch({
      name: "img_1",
      view: editView,
      tools: TOOLS,
      frame: { ...outpaint, preserve_interior: true },
      srcW: 1000,
      srcH: 1000,
      currentValues: { prompt: "<edit:hero> extend sky only" },
    })
    assert.deepEqual(explicitLocked.edit_frame, { x: -0.25, y: 0, w: 1.5, h: 1, preserve_interior: true })
  })

  it("never writes preserve_interior on pure crops inside [0, 1]^2", () => {
    const ownView = makeImageNode(false)
    const pureCrop = { x: 0.1, y: 0.1, w: 0.5, h: 0.5, preserve_interior: true }

    const patch = buildApplyEditFramePatch({
      name: "img_1",
      view: ownView,
      tools: TOOLS,
      frame: pureCrop,
      srcW: 1000,
      srcH: 1000,
      targetVersion: 1,
      defaultPreserveInterior: true,
      currentValues: { prompt: "tight framing" },
    })
    assert.deepEqual(patch.edit_frame, { x: 0.1, y: 0.1, w: 0.5, h: 0.5 })
    assert.equal("preserve_interior" in patch.edit_frame, false)
  })
})
