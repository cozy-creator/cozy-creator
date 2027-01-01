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
  lengthAsked, lengthNotChosen,
  madeAsWritten,
} = await import("../src/canvas/inferredParams.ts")
const { selectActiveEnhancedEntry } = await import("../src/canvas/EnhancedPromptDrawer.tsx")
const { goingOn } = await import("../src/canvas/toolchange.ts")

const H3_GENERATE = {
  id: "_/minimax-h3",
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
    { field: "duration_s", type: "number", label: "Duration", hidden: true },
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
    assert.deepEqual(formatInferredParamChips({ aspect_ratio: "16:9", megapixels: 7.91015625 }).map((c) => c.label), ["16:9", "8 MP"])
    assert.deepEqual(formatInferredParamChips({ megapixels: 1.977539, keep_size: true }).map((c) => c.label), ["Same size as the original"])

    assert.deepEqual(formatInferredParamChips(null), [])
    assert.deepEqual(formatInferredParamChips([]), [])
  })

  it("preserves inferred_params on the active EnhancedPromptDrawer entry", () => {
    const entry = selectActiveEnhancedEntry(
      {
        "minimax-h3": {
          prompt: "[Shot 1] Falling snow in quiet moonlight.",
          active: true,
          rewriter: "qwen4",
          rewriter_label: "Qwen-4",
          inferred_params: { duration_s: 12, generate_audio: false, hear_source_audio: false },
        },
      },
      "minimax-h3",
      { model: "minimax-h3", by: "rewriter", holds: true },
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

    // What a tool hides and Qwen4 chooses is what Calcifer says, for a tool of somebody's own too, and never by a field's name.
    const own = [
      { field: "steps", type: "number", label: "Steps", hidden: true },
      { field: "motion_scale", type: "number", label: "Motion scale", hidden: true, inferable: true },
    ]
    assert.equal(isHiddenInferableField(own[0]), false)
    assert.deepEqual(collectHiddenInferableOverrides(own, { steps: 5, motion_scale: 1.25 }).map((o) => o.label), ["Motion scale: 1.25"])

    // An edit's length isn't chosen by Qwen4, and one that was set is still said.
    assert.deepEqual(collectHiddenInferableOverrides(H3_EDIT.fields, { duration_s: 8 }).map((o) => o.label), ["8 s"])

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

    // A timeline goes with the model that makes its shots, is said, and Undo has it back.
    const plan = { version: 2, fps: { num: 24, den: 1 }, frames: 120, shots: [{ id: "seg1", frames: 120, prompt: "Rain" }], clips: [] }
    const planned = { ...h3Asset.fields, video_timeline: plan }
    const off = goingOn(h3Asset, planned, H3_GENERATE, LTX_GENERATE)
    assert.deepEqual([off.fields.video_timeline, "video_timeline" in off.row.fields, off.lost, off.back.fields.video_timeline], [null, false, ["its timeline"], plan])
    assert.equal("video_timeline" in goingOn(h3Asset, planned, LTX_GENERATE, H3_GENERATE).fields, false)
    const auto = goingOn(h3Asset, planned, H3_GENERATE, { ...LTX_GENERATE, id: "cozy/auto" })
    assert.deepEqual(["video_timeline" in auto.fields, auto.lost], [false, []], "Auto leaves it, and says nothing of it")
    // So it is for a box without a model: an imported film, and one of words alone.
    for (const more of [{ prefixes: [{ number: 1 }] }, {}]) {
      const bare = { ...h3Asset, tool: undefined, ...more }
      const on = goingOn(bare, planned, undefined, LTX_GENERATE)
      assert.deepEqual([on.fields.video_timeline, "video_timeline" in on.row.fields, on.lost, on.back.fields.video_timeline], [null, false, ["its timeline"], plan])
      assert.deepEqual(goingOn(bare, planned, undefined, H3_GENERATE).lost, [])
    }

    // MiniMax H3 Generate (legacy hidden duration_s=12) -> LTX (visible duration_s): hidden override on `from` is NOT copied!
    const toLtx = goingOn(h3Asset, h3Asset.fields, H3_GENERATE, LTX_GENERATE)
    assert.equal(toLtx.fields.duration_s, null)
    assert.equal("duration_s" in (toLtx.row.fields ?? {}), false)
  })
})

describe("cl-1844: CanvasStore Reset to Auto and Focus model dropdown setTool", () => {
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

  function createStoreHarness(nodeName, initialTool, initialFields, tools = [H3_GENERATE, H3_EDIT, LTX_GENERATE]) {
    const queue = []
    const patched = []
    const undone = []

    const client = {
      patchAsset: (_project, name, body, write) =>
        new Promise((resolve) => {
          patched.push({ name, body: structuredClone(body), write: { ...write } })
          const merged = { ...initialFields, ...(body.fields ?? {}) }
          for (const [k, v] of Object.entries(merged)) {
            if (v === null) delete merged[k]
          }
          resolve({
            name,
            etag: `e${patched.length + 1}`,
            was: `e${patched.length}`,
            heads: [`h${patched.length + 1}`],
            fields: merged,
          })
        }),
      undo: (_project, target, write) =>
        new Promise((resolve) => {
          undone.push({ target: structuredClone(target), write: { ...write } })
          resolve({ lost: [] })
        }),
      history: async () => ({ entries: [], undo: null, redo: null }),
      canvas: async () => ({ seq: 1, cards: { [nodeName]: { x: 0, y: 0 } } }),
    }

    const store = new CanvasStore(client, { add: (action) => queue.push(action), edits: () => [] }, "p")
    store.attach(new Proxy({}, { get: () => () => undefined }))
    store.ports = { ...store.ports, readAgain() {}, onFirstRead() {} }
    store.tools.set(new Map(tools.map((t) => [t.id, t])))
    store.applyCanvas({ [nodeName]: { x: 0, y: 0 } })
    store.applyState({
      id: "p",
      name: "p",
      assets: [
        {
          name: nodeName,
          kind: "video",
          tool: initialTool,
          etag: "e1",
          versions: 0,
          prefixes: [],
          takes: [],
          making: [],
          fields: structuredClone(initialFields),
        },
      ],
      queue: [],
      entities: [],
      heads: ["h1"],
      seq: 1,
    })
    // Its box is open: Undo is the box's there.
    store.focusedName.set(nodeName)

    return { store, queue, patched, undone }
  }

  it("allocates a fresh ASCII UUID Cozy-Edit header, records an Undo step, and restores overrides on Undo (even for non-ASCII & comma node names)", async () => {
    const nodeName = "café_日本語_shot,1"
    const initialFields = {
      prompt: "Rain on neon streets",
      quality: "standard",
      turbo: true,
      duration_s: 12,
      generate_audio: false,
      hear_source_audio: true,
    }
    const { store, queue, patched, undone } = createStoreHarness(nodeName, H3_GENERATE.id, initialFields)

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
    assert.deepEqual(undone[0].target, { edit: firstEdit, scope: store.nodeScopeFor(nodeName) })

    // 6. A second Reset to Auto allocates a distinct UUID (never colliding with earlier history entries).
    void resetHiddenOverrides(store, nodeName, overrides)
    assert.equal(queue.length, 1)
    const secondEdit = queue.shift().edit
    assert.match(secondEdit, UUID_RE)
    assert.notEqual(secondEdit, firstEdit)
  })

  it("CanvasStore.setTool: LTX 2.5 (duration_s: 12) -> MiniMax H3 sends duration_s: null, leaves zero hidden override pill, and Undo restores both", async () => {
    const nodeName = "shot_1"
    const initialFields = {
      prompt: "Rain on neon streets",
      duration_s: 12,
      aspect_ratio: "9:16",
    }
    const { store, queue, patched, undone } = createStoreHarness(nodeName, LTX_GENERATE.id, initialFields)

    store.setTool(nodeName, H3_GENERATE.id)

    assert.equal(queue.length, 1)
    const switchAction = queue.shift()
    assert.match(switchAction.edit, UUID_RE)

    // Optimistic state switches to MiniMax H3 with duration_s removed and prompt/aspect_ratio intact.
    const rec = store.get(nodeName)
    assert.equal(rec?.asset?.tool, H3_GENERATE.id)
    assert.equal("duration_s" in (rec?.asset?.fields ?? {}), false)
    assert.equal(store.valueOf(nodeName, "duration_s"), undefined)
    assert.equal(store.valueOf(nodeName, "prompt"), "Rain on neon streets")
    assert.equal(store.valueOf(nodeName, "aspect_ratio"), "9:16")
    assert.deepEqual(collectHiddenInferableOverrides(H3_GENERATE.fields, rec?.asset?.fields), [])

    // PATCH payload explicitly sends duration_s: null so Calcifer's written.with_tool removes it.
    const patchRes = await switchAction.send(nodeName, { once: "k1", action: "a1", edit: switchAction.edit })
    switchAction.done(patchRes, 2)
    await tick()
    assert.equal(patched.length, 1)
    assert.equal(patched[0].body.tool, H3_GENERATE.id)
    assert.deepEqual(patched[0].body.fields, { duration_s: null })
    assert.equal(store.get(nodeName)?.asset?.tool, H3_GENERATE.id)
    assert.equal(store.valueOf(nodeName, "duration_s"), undefined)

    // Undo restores LTX 2.5 and duration_s: 12 cleanly.
    store.undo()
    assert.equal(store.get(nodeName)?.asset?.tool, LTX_GENERATE.id)
    assert.equal(store.valueOf(nodeName, "duration_s"), 12)
    assert.equal(store.valueOf(nodeName, "prompt"), "Rain on neon streets")
    assert.equal(store.valueOf(nodeName, "aspect_ratio"), "9:16")
    assert.equal(queue.length, 1)
    const undoAction = queue.shift()
    const undoRes = await undoAction.send("u1", "a2", 3)
    undoAction.done(undoRes, 3)
    await tick()
    assert.equal(undone.length, 1)
    assert.deepEqual(undone[0].target, { edit: switchAction.edit, scope: store.nodeScopeFor(nodeName) })
  })

  it("CanvasStore.setTool: MiniMax H3 -> MiniMax H3 Edit / LTX 2.5 / cozy/auto clears all 4 hidden fields while preserving prompt & shared fields, and Undo restores", async () => {
    const nodeName = "shot_h3"
    const initialFields = {
      prompt: "Rain on neon streets",
      quality: "full",
      turbo: false,
      aspect_ratio: "9:16",
      duration_s: 12,
      generate_audio: false,
      hear_source_audio: true,
      steps: 30,
      edit_frame: { x: 0, y: 0, w: 1, h: 1 },
    }

    for (const [targetId, targetTool] of [
      [H3_EDIT.id, H3_EDIT],
      [LTX_GENERATE.id, LTX_GENERATE],
      ["cozy/auto", undefined],
    ]) {
      const { store, queue, patched, undone } = createStoreHarness(nodeName, H3_GENERATE.id, initialFields)

      store.setTool(nodeName, targetId)

      assert.equal(queue.length, 1)
      const switchAction = queue.shift()

      // Optimistic state removes all 4 hidden fields and preserves prompt + non-hidden/OWN fields.
      const fields = store.get(nodeName)?.asset?.fields ?? {}
      assert.equal(store.get(nodeName)?.asset?.tool, targetId)
      for (const hiddenKey of ["duration_s", "generate_audio", "hear_source_audio", "steps"]) {
        assert.equal(hiddenKey in fields, false, `${targetId} must not retain hidden key ${hiddenKey}`)
        assert.equal(store.valueOf(nodeName, hiddenKey), undefined)
      }
      assert.equal(store.valueOf(nodeName, "prompt"), "Rain on neon streets")
      assert.equal(store.valueOf(nodeName, "quality"), "full")
      assert.equal(store.valueOf(nodeName, "turbo"), false)
      assert.equal(store.valueOf(nodeName, "aspect_ratio"), "9:16")
      assert.deepEqual(store.valueOf(nodeName, "edit_frame"), { x: 0, y: 0, w: 1, h: 1 })
      if (targetTool) {
        assert.deepEqual(collectHiddenInferableOverrides(targetTool.fields, fields), [])
      }

      // PATCH payload clears all 4 hidden keys with explicit nulls.
      const patchRes = await switchAction.send(nodeName, { once: "k1", action: "a1", edit: switchAction.edit })
      switchAction.done(patchRes, 2)
      await tick()
      assert.equal(patched.length, 1)
      assert.equal(patched[0].body.tool, targetId)
      assert.deepEqual(patched[0].body.fields, {
        duration_s: null,
        generate_audio: null,
        hear_source_audio: null,
        steps: null,
      })

      // Undo restores MiniMax H3 and all 4 hidden fields.
      store.undo()
      assert.equal(store.get(nodeName)?.asset?.tool, H3_GENERATE.id)
      assert.equal(store.valueOf(nodeName, "duration_s"), 12)
      assert.equal(store.valueOf(nodeName, "generate_audio"), false)
      assert.equal(store.valueOf(nodeName, "hear_source_audio"), true)
      assert.equal(store.valueOf(nodeName, "steps"), 30)
      assert.equal(queue.length, 1)
      const undoAction = queue.shift()
      const undoRes = await undoAction.send("u1", "a2", 3)
      undoAction.done(undoRes, 3)
      await tick()
      assert.equal(undone.length, 1)
      assert.deepEqual(undone[0].target, { edit: switchAction.edit, scope: store.nodeScopeFor(nodeName) })
    }
  })

  it("CanvasStore.setTool clears hidden fields before prompt migration so migrated prompts still win", async () => {
    const nodeName = "shot_legacy"
    const initialFields = {
      instructions: "A quiet mountain lake at dawn",
      duration_s: 12,
      aspect_ratio: "16:9",
    }
    const { store, queue, patched } = createStoreHarness(nodeName, LTX_GENERATE.id, initialFields)

    store.setTool(nodeName, H3_GENERATE.id)

    assert.equal(store.valueOf(nodeName, "prompt"), "A quiet mountain lake at dawn")
    assert.equal(store.valueOf(nodeName, "duration_s"), undefined)
    assert.equal(store.valueOf(nodeName, "instructions"), undefined)

    assert.equal(queue.length, 1)
    const switchAction = queue.shift()
    const patchRes = await switchAction.send(nodeName, { once: "k1", action: "a1", edit: switchAction.edit })
    switchAction.done(patchRes, 2)
    await tick()

    assert.equal(patched.length, 1)
    assert.deepEqual(patched[0].body.fields, {
      duration_s: null,
      instructions: null,
      prompt: "A quiet mountain lake at dawn",
    })
    assert.equal(store.valueOf(nodeName, "prompt"), "A quiet mountain lake at dawn")
    assert.equal(store.valueOf(nodeName, "duration_s"), undefined)
    assert.equal(store.valueOf(nodeName, "instructions"), undefined)
    assert.deepEqual(collectHiddenInferableOverrides(H3_GENERATE.fields, store.get(nodeName)?.asset?.fields), [])
  })

  it("what's done to a box from the canvas is undone there, then done again, and makes no notice", async () => {
    const { past } = await vite.ssrLoadModule("/src/ui/notes.ts")
    const before = past.get()
    const { store, queue, undone } = createStoreHarness("shot", LTX_GENERATE.id, { prompt: "a cat", duration_s: 12 })
    store.focusedName.set(null)
    store.putTool("shot", H3_GENERATE)
    assert.equal(store.get("shot").asset.tool, H3_GENERATE.id)
    const { edit } = queue.shift()
    assert.match(store.history.nextUndo().words, /^Switched shot to /)
    store.undo()
    assert.equal(store.get("shot").asset.tool, LTX_GENERATE.id)
    assert.equal(store.valueOf("shot", "duration_s"), 12)
    await queue.shift().send("u1", "a2", 2)
    assert.deepEqual(undone[0].target.edit, edit)
    assert.equal(store.history.nextUndo(), undefined)
    store.redo()
    assert.equal(store.get("shot").asset.tool, H3_GENERATE.id)
    queue.shift()

    store.star("shot", true)
    const star = queue.shift()
    store.undo()
    await queue.shift().send("u2", "a3", 3)
    assert.deepEqual(undone[1].target.edit, star.edit)
    assert.equal(past.get(), before)
  })

  it("what was done to a box from the canvas never stands in the way of what was done before it there", async () => {
    const { ApiError } = await vite.ssrLoadModule("/src/api/client.ts")
    const { store, queue } = createStoreHarness("shot", LTX_GENERATE.id, { prompt: "a cat" })
    store.focusedName.set(null)
    store.newStep("Deleted harbor")
    const next = () => store.history.nextUndo("canvas")?.words
    store.star("shot", true)
    assert.equal(next(), "Starred shot")
    // Something else was done in the box since: the star is its own history's, after that.
    store.focusedName.set("shot")
    store.setTool("shot", H3_GENERATE.id)
    assert.equal(next(), "Deleted harbor")
    store.undo()
    assert.equal(next(), "Starred shot")
    // Refused, it's let go.
    store.focusedName.set(null)
    store.undo()
    queue.at(-1).refused(new ApiError(409, { kind: "conflict", code: "history_conflict", message: "No.", next: [] }))
    assert.equal(next(), "Deleted harbor")
    // Its box gone for good, too.
    store.star("shot", true)
    assert.equal(next(), "Starred shot")
    store.history.holds = () => false
    assert.equal(next(), "Deleted harbor")
  })

  it("a refused Undo is said where it was asked for, and the box's edit is still there to undo", async () => {
    const { past } = await vite.ssrLoadModule("/src/ui/notes.ts")
    const { answers } = await vite.ssrLoadModule("/src/ui/inPlace.ts")
    const { ApiError } = await vite.ssrLoadModule("/src/api/client.ts")
    const { store, queue } = createStoreHarness("shot", LTX_GENERATE.id, { prompt: "a cat" })
    store.setTool("shot", H3_GENERATE.id)
    const { edit } = queue.shift()
    const before = past.get()
    store.undo()
    queue.shift().refused(new ApiError(409, { kind: "conflict", code: "history_conflict", message: "shot has changed since. Delete it instead.", next: [] }))
    assert.equal(answers.get().at(-1).words, "shot has changed since. Delete it instead.")
    assert.equal(past.get(), before)
    assert.equal(store.get("shot").asset.tool, H3_GENERATE.id)
    assert.equal(store.history.nextUndo().target.edit, edit)
  })

  it("a box that another pushed aside goes where Calcifer puts it later", () => {
    const { store } = createStoreHarness("shot", LTX_GENERATE.id, { prompt: "a cat" })
    const rec = store.get("shot")
    const target = { x: 300, y: 0, w: 240 }
    store.commitRecord({ ...rec, pose: { kind: "moving", target, from: { x: 0, y: 0, w: 240 }, baseCanvasSeq: 1, edits: new Set(["drop"]), stage: "in_flight" } })
    store.pushesSent({ moves: { shot: target }, ids: new Map([[rec.id, target]]), placed: {} })
    store.applyRows({ shot: { x: 0, y: 0, w: 240 } }, store.canvasSeq + 1)
    const { pose } = store.get("shot")
    assert.equal((pose.card ?? pose.target).x, 0)
  })
})

describe("cl-1844: a prompt sent as it's written, and the time before a length is chosen", () => {
  it("says what the box has, else what its tool has", () => {
    assert.equal(madeAsWritten(H3_GENERATE.fields, { prompt: "Snow, 12 seconds, silent" }), "5 s long, with sound")
    assert.equal(madeAsWritten(H3_GENERATE.fields, { duration_s: 12, generate_audio: false }), "12 s long, without sound")
    assert.equal(madeAsWritten(H3_EDIT.fields, {}), "VFX edit, with the source's sound")
    assert.equal(madeAsWritten(LTX_GENERATE.fields, {}), "")
    assert.equal(madeAsWritten(H3_GENERATE.fields, { video_timeline: { version: 1 } }), "with sound")
  })
  it("names the length a time holds for until Qwen4 or somebody has chosen one", () => {
    assert.equal(lengthNotChosen(H3_GENERATE.fields, {}, undefined), 5)
    assert.equal(lengthNotChosen(H3_GENERATE.fields, {}, { generate_audio: false }), 5)
    assert.equal(lengthNotChosen(H3_GENERATE.fields, {}, { duration_s: 12 }), undefined)
    assert.equal(lengthNotChosen(H3_GENERATE.fields, { duration_s: 8 }, undefined), undefined)
    assert.equal(lengthNotChosen(H3_EDIT.fields, {}, undefined), undefined)
    assert.equal(lengthNotChosen(LTX_GENERATE.fields, {}, undefined), undefined)
    assert.equal(lengthNotChosen(H3_GENERATE.fields, { video_timeline: { version: 1 } }, undefined), undefined)
  })
  it("says how long a video is asked to be: as it was set, else as its words were read, else as its tool has it where nobody reads them", () => {
    const asked = (values, chosen, asWritten = false, fields = H3_GENERATE.fields) => {
      const { seconds, by } = lengthAsked(fields, values, chosen, asWritten) ?? {}
      return [seconds, by]
    }
    assert.deepEqual(asked({}, undefined), [undefined, undefined])
    assert.deepEqual(asked({}, { duration_s: 12 }), [12, "words"])
    assert.deepEqual(asked({ duration_s: 8 }, { duration_s: 12 }), [8, "set"])
    assert.deepEqual(asked({}, { duration_s: 12 }, true), [5, "tool"])
    assert.deepEqual(asked({}, undefined, false, H3_EDIT.fields), [undefined, undefined])
    assert.equal(lengthAsked(H3_EDIT.fields, {}, undefined, true), undefined)
  })
})
