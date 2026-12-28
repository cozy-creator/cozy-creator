import assert from "node:assert/strict"
import { existsSync, readFileSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { after, before, describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

import ts from "typescript"
import { createServer } from "vite"

if (typeof globalThis.document === "undefined") {
  globalThis.document = {
    visibilityState: "visible",
    addEventListener() {},
    removeEventListener() {},
  }
}
if (typeof globalThis.window === "undefined") {
  globalThis.window = {
    addEventListener() {},
    removeEventListener() {},
  }
}
for (const kind of ["HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLTextAreaElement"]) {
  globalThis[kind] ??= class {}
}
for (const kind of ["localStorage", "sessionStorage"]) {
  if (!(kind in globalThis)) {
    Object.defineProperty(globalThis, kind, {
      value: { getItem: () => null, setItem() {}, removeItem() {} },
      configurable: true,
    })
  }
}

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
    if (url.endsWith(".css")) {
      return { format: "module", source: "export default {};", shortCircuit: true }
    }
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
  collectHiddenInferableOverrides,
  formatInferredParamChips,
  isHiddenInferableField,
} = await import("../src/canvas/inferredParams.ts")
const { selectActiveEnhancedEntry } = await import("../src/canvas/EnhancedPromptDrawer.tsx")
const { goingOn } = await import("../src/canvas/toolchange.ts")

const H3_GENERATE = {
  id: "_/minimax-h3/generate",
  package: "_/minimax-h3",
  package_title: "MiniMax H3",
  function: "generate",
  release: "0.30.0",
  name: "shot",
  label: "Generate",
  makes: "video",
  fields: [
    { field: "prompt", type: "prompt", label: "Prompt" },
    { field: "quality", type: "choice", label: "Quality", options: ["fast", "standard", "full"], default: "standard" },
    { field: "turbo", type: "toggle", label: "Turbo", default: true },
    { field: "aspect_ratio", type: "shape", label: "Aspect ratio", auto: true },
    { field: "duration_s", type: "number", label: "Duration", hidden: true, inferable: true, default: 5 },
    { field: "generate_audio", type: "toggle", label: "Generate audio", hidden: true, inferable: true, default: true },
    { field: "hear_source_audio", type: "toggle", label: "Hear source audio", hidden: true, inferable: true, default: false },
    { field: "carried_frames", type: "choice", label: "Carried frames", hidden: true, inferable: true, default: 22 },
    { field: "steps", type: "number", label: "Steps", hidden: true, inferable: false },
    { field: "first_frame", type: "slot", label: "First frame", hidden: true },
  ],
}

const H3_EDIT = {
  id: "_/minimax-h3/edit",
  package: "_/minimax-h3",
  package_title: "MiniMax H3",
  function: "edit",
  release: "0.30.0",
  name: "shot",
  label: "Edit",
  makes: "video",
  fields: [
    { field: "plate", type: "slot", label: "Plate", required: true, accept: "video" },
    { field: "prompt", type: "prompt", label: "Prompt" },
    { field: "quality", type: "choice", label: "Quality", options: ["fast", "standard", "full"], default: "standard" },
    { field: "turbo", type: "toggle", label: "Turbo", default: true },
    { field: "duration_s", type: "number", label: "Duration", hidden: true, inferable: true },
    { field: "generate_audio", type: "toggle", label: "Generate audio", hidden: true, inferable: true, default: false },
    { field: "hear_source_audio", type: "toggle", label: "Hear source audio", hidden: true, inferable: true, default: true },
    { field: "edit", type: "choice", label: "Edit mode", hidden: true, inferable: true, default: "vfx_edit" },
    { field: "composite", type: "choice", label: "Composite", hidden: true },
  ],
}

const LTX_GENERATE = {
  id: "_/ltx-2.5/generate",
  package: "_/ltx-2.5",
  package_title: "LTX 2.5",
  function: "generate",
  release: "0.30.0",
  name: "shot",
  label: "Generate",
  makes: "video",
  fields: [
    { field: "prompt", type: "prompt", label: "Prompt" },
    { field: "resolution", type: "choice", label: "Resolution", options: ["540p", "720p", "1080p"], default: "720p" },
    { field: "aspect_ratio", type: "shape", label: "Aspect ratio", auto: true },
    { field: "duration_s", type: "number", label: "Duration", default: 5 },
  ],
}

describe("cl-1844: inferred_params chip formatting and EnhancedPromptDrawer preservation", () => {
  it("formats compact read-only chips for duration, audio flags, source audio, edit mode, and carried frames", () => {
    assert.deepEqual(
      formatInferredParamChips(
        { duration_s: 10, generate_audio: true, hear_source_audio: false },
        H3_GENERATE.fields,
      ).map((c) => c.label),
      ["10 s", "Audio on"],
    )

    assert.deepEqual(
      formatInferredParamChips(
        { duration_s: 12, generate_audio: false, hear_source_audio: false },
        H3_GENERATE.fields,
      ).map((c) => c.label),
      ["12 s", "Audio off"],
    )

    assert.deepEqual(
      formatInferredParamChips(
        { duration_s: 8, generate_audio: false, hear_source_audio: true },
        H3_GENERATE.fields,
      ).map((c) => c.label),
      ["8 s", "Audio off", "Source audio"],
    )

    // On minimax-h3/edit where hear_source_audio defaults to true, inferring false is shown explicitly.
    assert.deepEqual(
      formatInferredParamChips(
        { duration_s: 7.5, edit: "character_swap", generate_audio: true, hear_source_audio: false },
        H3_EDIT.fields,
      ).map((c) => c.label),
      ["7.5 s", "Character swap", "Audio on", "Source audio off"],
    )

    assert.deepEqual(
      formatInferredParamChips({ aspect_ratio: "9:16", carried_frames: 39 }).map((c) => c.label),
      ["9:16", "39 carried frames"],
    )

    assert.deepEqual(formatInferredParamChips(null), [])
    assert.deepEqual(formatInferredParamChips([]), [])
  })

  it("preserves inferred_params on the active EnhancedPromptDrawer entry", () => {
    const entry = selectActiveEnhancedEntry(
      {
        "minimax-h3/generate": {
          prompt: "[Shot 1] Falling snow in quiet moonlight.",
          active: true,
          basis: "abc123",
          rewriter: "qwen4",
          rewriter_label: "Qwen-4",
          inferred_params: { duration_s: 12, generate_audio: false, hear_source_audio: false },
        },
      },
      "minimax-h3/generate",
      "abc123",
      "qwen4",
    )
    assert.ok(entry)
    assert.deepEqual(
      formatInferredParamChips(entry.inferred_params, H3_GENERATE.fields).map((c) => c.label),
      ["12 s", "Audio off"],
    )
  })
})

describe("cl-1844: legacy/CLI sticky hidden-inferable override detection", () => {
  it("surfaces only non-null hidden-inferable fields and ignores visible or non-inferable hidden fields", () => {
    // Clean draft has no overrides.
    assert.deepEqual(
      collectHiddenInferableOverrides(H3_GENERATE.fields, {
        prompt: "A steaming mug of coffee",
        quality: "full",
        turbo: false,
      }),
      [],
    )

    // Non-inferable hidden fields (`steps`, `first_frame`) never trigger the override pill.
    assert.deepEqual(
      collectHiddenInferableOverrides(H3_GENERATE.fields, {
        prompt: "A steaming mug of coffee",
        steps: 30,
        first_frame: "<img_1>",
      }),
      [],
    )

    // Explicit legacy/CLI overrides on hidden-inferable fields (including `false` or default-matching values) are surfaced.
    const overrides = collectHiddenInferableOverrides(H3_GENERATE.fields, {
      prompt: "A steaming mug of coffee",
      duration_s: 12,
      generate_audio: false,
      hear_source_audio: false,
    })
    assert.deepEqual(
      overrides.map((o) => [o.key, o.label]),
      [
        ["duration_s", "12 s"],
        ["generate_audio", "Audio off"],
        ["hear_source_audio", "Source audio off"],
      ],
    )

    // Works when Calcifer omits `inferable` on known hidden fields (pre-PR-1A / skip_serializing_if),
    // AND works for arbitrary custom tools declaring `hidden: true, inferable: true`.
    const withoutFlag = [
      { field: "duration_s", type: "number", label: "Duration", hidden: true },
      { field: "steps", type: "number", label: "Steps", hidden: true },
      { field: "motion_scale", type: "number", label: "Motion scale", hidden: true, inferable: true },
    ]
    assert.equal(isHiddenInferableField(withoutFlag[0]), true)
    assert.equal(isHiddenInferableField(withoutFlag[1]), false)
    assert.equal(isHiddenInferableField(withoutFlag[2]), true)
    assert.deepEqual(
      collectHiddenInferableOverrides(withoutFlag, { duration_s: 5, steps: 20, motion_scale: 1.25 }).map((o) => [
        o.key,
        o.label,
      ]),
      [
        ["duration_s", "5 s"],
        ["motion_scale", "Motion scale: 1.25"],
      ],
    )

    // Visible duration_s (e.g. LTX 2.5 before Phase 2) never triggers the hidden override pill.
    assert.deepEqual(collectHiddenInferableOverrides(LTX_GENERATE.fields, { duration_s: 12 }), [])
  })
})

describe("cl-1844: toolchange never copies hidden fields across tool switches", () => {
  it("clears hidden fields when switching into or out of a tool with hidden-inferable fields while keeping visible controls", () => {
    const asset = {
      name: "shot_1",
      kind: "video",
      noun: "take",
      standing: "missing",
      tool: LTX_GENERATE.id,
      versions: 0,
      last_number: 0,
      fields: {
        prompt: "Rain on neon streets",
        duration_s: 12,
        aspect_ratio: "9:16",
      },
    }

    // LTX (visible duration_s=12) -> MiniMax H3 (hidden duration_s): duration_s is cleared to null, aspect_ratio & prompt stay.
    const toH3 = goingOn(asset, asset.fields, LTX_GENERATE, H3_GENERATE)
    assert.equal(toH3.fields.duration_s, null)
    assert.equal("duration_s" in (toH3.row.fields ?? {}), false)
    assert.equal(toH3.row.fields?.prompt, "Rain on neon streets")
    assert.equal(toH3.row.fields?.aspect_ratio, "9:16")
    assert.equal(toH3.back.fields.duration_s, 12)

    // MiniMax H3 Generate (legacy hidden duration_s=12, generate_audio=false, visible quality=full, turbo=false) -> MiniMax H3 Edit:
    // hidden fields are cleared; quality, turbo, prompt, and edit_frame survive.
    const h3Asset = {
      ...asset,
      tool: H3_GENERATE.id,
      fields: {
        prompt: "Rain on neon streets",
        quality: "full",
        turbo: false,
        duration_s: 12,
        generate_audio: false,
        hear_source_audio: true,
        steps: 30,
        edit_frame: { x: 0, y: 0, w: 1, h: 1 },
      },
    }
    const toEdit = goingOn(h3Asset, h3Asset.fields, H3_GENERATE, H3_EDIT)
    assert.equal(toEdit.fields.duration_s, null)
    assert.equal(toEdit.fields.generate_audio, null)
    assert.equal(toEdit.fields.hear_source_audio, null)
    assert.equal(toEdit.fields.steps, null)
    assert.equal(toEdit.row.fields?.quality, "full")
    assert.equal(toEdit.row.fields?.turbo, false)
    assert.equal(toEdit.row.fields?.prompt, "Rain on neon streets")
    assert.deepEqual(toEdit.row.fields?.edit_frame, { x: 0, y: 0, w: 1, h: 1 })

    // MiniMax H3 Generate (legacy hidden duration_s=12) -> LTX (visible duration_s): hidden override on `from` is NOT copied!
    const toLtx = goingOn(h3Asset, h3Asset.fields, H3_GENERATE, LTX_GENERATE)
    assert.equal(toLtx.fields.duration_s, null)
    assert.equal("duration_s" in (toLtx.row.fields ?? {}), false)
  })
})

describe("cl-1844: Reset to Auto records an undoable ASCII-UUID step and handles non-ASCII node names", () => {
  let vite
  let CanvasStore
  let resetHiddenOverrides

  before(async () => {
    vite = await createServer({
      root: fileURLToPath(new URL("..", import.meta.url)),
      configFile: false,
      appType: "custom",
      logLevel: "error",
      server: { middlewareMode: true, ws: false },
    })
    ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
    ;({ resetHiddenOverrides } = await vite.ssrLoadModule("/src/canvas/AssetEdit.tsx"))
  })

  after(() => vite?.close())

  const tick = () => new Promise((done) => setImmediate(done))
  const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

  it("allocates a fresh ASCII UUID Cozy-Edit header, records an Undo step, and restores overrides on Undo (even for non-ASCII & comma node names)", async () => {
    const nodeName = "café_日本語_shot,1"
    const queue = []
    const patched = []
    const undone = []

    const client = {
      patchAsset: (_project, name, body, write) =>
        new Promise((resolve) => {
          patched.push({ name, body: structuredClone(body), write: { ...write } })
          resolve({
            name,
            etag: `e${patched.length + 1}`,
            was: `e${patched.length}`,
            heads: [`h${patched.length + 1}`],
            fields: { prompt: "Rain on neon streets", quality: "standard", turbo: true },
          })
        }),
      undo: (_project, target, write) =>
        new Promise((resolve) => {
          undone.push({ target: structuredClone(target), write: { ...write } })
          resolve({ lost: [] })
        }),
      history: async () => ({ entries: [], undo: null, redo: null }),
    }

    const store = new CanvasStore(client, { add: (action) => queue.push(action), edits: () => [] }, "p")
    store.attach(new Proxy({}, { get: () => () => undefined }))
    store.ports = { ...store.ports, readAgain() {}, onFirstRead() {} }
    store.applyCanvas({ [nodeName]: { x: 0, y: 0 } })
    const initialFields = {
      prompt: "Rain on neon streets",
      quality: "standard",
      turbo: true,
      duration_s: 12,
      generate_audio: false,
      hear_source_audio: true,
    }
    store.applyState({
      id: "p",
      name: "p",
      assets: [
        {
          name: nodeName,
          kind: "video",
          tool: H3_GENERATE.id,
          etag: "e1",
          versions: 0,
          prefixes: [],
          takes: [],
          making: [],
          fields: initialFields,
        },
      ],
      queue: [],
      entities: [],
      heads: ["h1"],
      seq: 1,
    })

    const overrides = collectHiddenInferableOverrides(H3_GENERATE.fields, initialFields)
    assert.deepEqual(
      overrides.map((o) => o.key),
      ["duration_s", "generate_audio", "hear_source_audio"],
    )

    // Trigger the exact Reset to Auto handler used by AssetEdit.tsx.
    void resetHiddenOverrides(store, nodeName, overrides)

    // 1. Outbox write received a fresh UUID edit ID (ASCII / ISO-8859-1 safe, no commas, never the node name).
    assert.equal(queue.length, 1)
    const firstWrite = queue.shift()
    const firstEdit = firstWrite.edit
    assert.match(firstEdit, UUID_RE)
    assert.equal(/[^\x20-\x7e]/.test(firstEdit), false)
    assert.equal(firstEdit.includes(","), false)

    // 2. PageHistory recorded an optimistic Undo step (would be missing if a 3rd arg bypassed writeStep).
    const nextUndo = store.history.nextUndo()
    assert.ok(nextUndo, "Reset to Auto must record a PageHistory Undo step")
    assert.equal(nextUndo.target.edit, firstEdit)

    // 3. Local values immediately clear all hidden overrides while preserving visible fields.
    assert.equal(store.valueOf(nodeName, "duration_s"), null)
    assert.equal(store.valueOf(nodeName, "generate_audio"), null)
    assert.equal(store.valueOf(nodeName, "hear_source_audio"), null)
    assert.equal(store.valueOf(nodeName, "quality"), "standard")
    assert.equal(store.valueOf(nodeName, "turbo"), true)
    assert.deepEqual(
      collectHiddenInferableOverrides(H3_GENERATE.fields, {
        duration_s: store.valueOf(nodeName, "duration_s"),
        generate_audio: store.valueOf(nodeName, "generate_audio"),
        hear_source_audio: store.valueOf(nodeName, "hear_source_audio"),
      }),
      [],
    )

    // 4. Flush the write to the mock API client and verify Cozy-Edit (`write.edit`) is that exact ASCII UUID.
    const writeRes = await firstWrite.send(nodeName, { once: "k1", action: "a1", edit: firstEdit })
    firstWrite.done(writeRes, 1)
    await tick()
    assert.equal(patched.length, 1)
    assert.deepEqual(patched[0].body.fields, {
      duration_s: null,
      generate_audio: null,
      hear_source_audio: null,
    })
    assert.equal(patched[0].write.edit, firstEdit)

    // 5. Pressing Undo optimistically restores every cleared override and targets the exact edit UUID.
    store.undo()
    assert.equal(store.valueOf(nodeName, "duration_s"), 12)
    assert.equal(store.valueOf(nodeName, "generate_audio"), false)
    assert.equal(store.valueOf(nodeName, "hear_source_audio"), true)
    assert.equal(queue.length, 1)
    const undoAction = queue.shift()
    const undoRes = await undoAction.send("u1", "a2", 2)
    undoAction.done(undoRes, 2)
    await tick()
    assert.equal(undone.length, 1)
    assert.deepEqual(undone[0].target, { edit: firstEdit })

    // 6. A second Reset to Auto allocates a distinct UUID (never colliding with earlier history entries).
    void resetHiddenOverrides(store, nodeName, overrides)
    assert.equal(queue.length, 1)
    const secondEdit = queue.shift().edit
    assert.match(secondEdit, UUID_RE)
    assert.notEqual(secondEdit, firstEdit)
  })
})
