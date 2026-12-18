import assert from "node:assert/strict"
import { existsSync, readFileSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

import ts from "typescript"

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
    location: { origin: "http://127.0.0.1" },
  }
}

// Resolve extensionless TypeScript imports, Vite JSON imports, and TSX files in Node 24.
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
    if (url.endsWith(".css")) {
      return { format: "module", source: "export default {};", shortCircuit: true }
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
  BOX_LEVEL_FIELDS,
  EMPTY_NODE_DRAFTS,
  buildDraftFieldPatch,
  createDraftTake,
  ensureActiveDraft,
  loadProjectDraftTakes,
  normalizeVersionTool,
  removeDraftTake,
  resolveInheritedVersionState,
  saveProjectDraftTakes,
  selectDraftTake,
  setDraftPendingRender,
  snapshotDraftFields,
  updateDraftTake,
} = await import("../src/canvas/draftTakes.ts")

const { orderTakes, shouldShowRenderButton, shouldShowTakesRail } = await import("../src/canvas/takeOrder.ts")
const { addOptimisticTake, QUIET_RENDER, watchTakeOverlay } = await import("../src/canvas/state/index.ts")
const { takingOf, watched } = await import("../src/canvas/shown.ts")
const { framedOf } = await import("../src/canvas/AssetEdit.tsx")
const { RewriteStore, rewriteStore } = await import("../src/canvas/rewriteStore.ts")
const { CanvasStore } = await import("../src/canvas/CanvasStore.ts")

function memoryStorage() {
  const map = new Map()
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => {
      map.set(k, String(v))
    },
    removeItem: (k) => {
      map.delete(k)
    },
    dump: () => Object.fromEntries(map.entries()),
  }
}

describe("draftTakes pure state & persistence (cl-1406)", () => {
  it("creates multiple independent drafts, preserves edits on switch, and clones deeply", () => {
    let seq = 0
    const nextId = () => `draft-${++seq}`

    // Seed Draft 1 from initial live box state
    const first = ensureActiveDraft(
      EMPTY_NODE_DRAFTS,
      {
        tool: "qwen-image-2/image",
        fields: {
          instructions: "A red fox in snow",
          aspect_ratio: "16:9",
          seed: 42,
          rewriter: "qwen-official",
          node_kind: "image",
          description: "Hero character",
        },
      },
      nextId,
      1000,
    )
    assert.equal(first.created, true)
    assert.equal(first.draft.number, 1)
    assert.equal(first.state.activeDraftId, "draft-1")
    // Box-level metadata must never leak into draft snapshots
    assert.equal("node_kind" in first.draft.fields, false)
    assert.equal("description" in first.draft.fields, false)
    assert.equal(first.draft.fields.instructions, "A red fox in snow")
    assert.equal(first.draft.fields.rewriter, "qwen-official")

    // Click + New Take -> Draft 2 inherits Draft 1's state
    const second = createDraftTake(
      first.state,
      { tool: first.draft.tool, fields: first.draft.fields },
      nextId,
      2000,
    )
    assert.equal(second.draft.number, 2)
    assert.equal(second.state.activeDraftId, "draft-2")
    assert.deepEqual(
      second.state.drafts.map((d) => d.number),
      [2, 1],
    )
    assert.equal(second.draft.fields.instructions, "A red fox in snow")

    // Edit Draft 2 independently (different tool, prompt, parameters, enhanced draft)
    let state = updateDraftTake(second.state, "draft-2", {
      tool: "flux-2/image",
      fields: {
        instructions: "Cyberpunk rain street at night",
        aspect_ratio: "9:16",
        enhanced: {
          "flux-2/image": {
            prompt: "Detailed cyberpunk rain street at night, neon reflections",
            active: true,
            basis: "basis-2",
          },
        },
      },
    })

    // Click + New Take while on Draft 2 -> Draft 3 inherits Draft 2's state
    const third = createDraftTake(
      state,
      {
        tool: state.drafts[0].tool,
        fields: state.drafts[0].fields,
      },
      nextId,
      3000,
    )
    state = third.state
    assert.equal(third.draft.number, 3)
    assert.equal(third.draft.tool, "flux-2/image")
    assert.equal(third.draft.fields.instructions, "Cyberpunk rain street at night")
    assert.equal(third.draft.fields.aspect_ratio, "9:16")

    // Edit Draft 3 independently
    state = updateDraftTake(state, "draft-3", {
      tool: "flux-2/image",
      fields: {
        instructions: "Minimalist ceramic vase",
        aspect_ratio: "1:1",
      },
    })

    // Hop back to Draft 1 and verify Draft 1, Draft 2, Draft 3 all preserved their independent states
    state = selectDraftTake(state, "draft-1")
    assert.equal(state.activeDraftId, "draft-1")
    const byId = new Map(state.drafts.map((d) => [d.id, d]))
    assert.equal(byId.get("draft-1").tool, "qwen-image-2/image")
    assert.equal(byId.get("draft-1").fields.instructions, "A red fox in snow")
    assert.equal(byId.get("draft-1").fields.seed, 42)
    assert.equal(byId.get("draft-2").tool, "flux-2/image")
    assert.equal(byId.get("draft-2").fields.instructions, "Cyberpunk rain street at night")
    assert.equal(byId.get("draft-2").fields.aspect_ratio, "9:16")
    assert.equal(byId.get("draft-3").fields.instructions, "Minimalist ceramic vase")
    assert.equal(byId.get("draft-3").fields.aspect_ratio, "1:1")
  })

  it("computes minimal field patches without touching box-level fields", () => {
    const current = {
      node_kind: "image",
      description: "Keep this caption",
      instructions: "Draft 1 prompt",
      aspect_ratio: "16:9",
      seed: 123,
      rewriter: "native-1",
    }
    const target = {
      instructions: "Draft 2 prompt",
      aspect_ratio: "16:9",
      megapixels: 2,
    }
    const patch = buildDraftFieldPatch(current, target)
    assert.deepEqual(patch, {
      instructions: "Draft 2 prompt",
      megapixels: 2,
      seed: null,
      rewriter: null,
    })
    for (const key of BOX_LEVEL_FIELDS) {
      assert.equal(key in patch, false)
    }
    // Identical snapshots yield empty patch (zero redundant PATCH writes)
    assert.deepEqual(buildDraftFieldPatch(current, snapshotDraftFields(current)), {})
  })

  it("inherits recorded tool, prompt, parameters, rewriter, and enhanced draft from a viewed rendered take", () => {
    const knownTools = new Map([
      ["qwen-image-2/image", {}],
      ["flux-2/image", {}],
    ])
    assert.equal(normalizeVersionTool("qwen-image-2/image@1.4.2", knownTools), "qwen-image-2/image")
    assert.equal(normalizeVersionTool("cozy/auto", knownTools), "cozy/auto")
    assert.equal(normalizeVersionTool("cozy/cut", knownTools), null)

    const inherited = resolveInheritedVersionState(
      {
        made_by: "flux-2/image@2.0.1",
        fields: {
          instructions: "Rendered take v2 prompt",
          aspect_ratio: "4:3",
          rewriter: "flux-native",
          enhanced: { "flux-2/image": { prompt: "Enhanced v2", active: true, basis: "b2" } },
          description: "ignore box caption",
        },
      },
      {
        tool: "qwen-image-2/image",
        fields: { instructions: "Current box prompt" },
      },
      knownTools,
    )
    assert.equal(inherited.tool, "flux-2/image")
    assert.equal(inherited.fields.instructions, "Rendered take v2 prompt")
    assert.equal(inherited.fields.aspect_ratio, "4:3")
    assert.equal(inherited.fields.rewriter, "flux-native")
    assert.equal("description" in inherited.fields, false)

    // Uploaded/imported take with no saved version.fields falls back gracefully (preserving cl-1390)
    const fallback = resolveInheritedVersionState(
      { made_by: null, fields: null },
      { tool: "qwen-image-2/image", fields: { instructions: "<self.1> make it night" } },
      knownTools,
    )
    assert.equal(fallback.tool, "qwen-image-2/image")
    assert.equal(fallback.fields.instructions, "<self.1> make it night")
  })

  it("handles discarding drafts and render promotion cleanly", () => {
    let seq = 0
    const nextId = () => `d-${++seq}`
    let { state } = createDraftTake(EMPTY_NODE_DRAFTS, { tool: "t", fields: { instructions: "one" } }, nextId, 1)
    ;({ state } = createDraftTake(state, { tool: "t", fields: { instructions: "two" } }, nextId, 2))
    ;({ state } = createDraftTake(state, { tool: "t", fields: { instructions: "three" } }, nextId, 3))
    // Order is [d-3 (active), d-2, d-1]

    // Discard inactive draft d-2 -> active stays d-3
    const rmInactive = removeDraftTake(state, "d-2")
    assert.equal(rmInactive.wasActive, false)
    assert.equal(rmInactive.state.activeDraftId, "d-3")
    assert.deepEqual(
      rmInactive.state.drafts.map((d) => d.id),
      ["d-3", "d-1"],
    )

    // Promote active draft d-3 to Render -> d-3 removed, d-1 preserved untouched, activeDraftId cleared
    const promoted = removeDraftTake(rmInactive.state, "d-3", { clearActiveOnRemove: true })
    assert.equal(promoted.wasActive, true)
    assert.equal(promoted.nextDraft, null)
    assert.equal(promoted.state.activeDraftId, null)
    assert.deepEqual(
      promoted.state.drafts.map((d) => d.id),
      ["d-1"],
    )

    // Discard active draft when multiple remain -> selects adjacent remaining draft
    const withTwo = createDraftTake(promoted.state, { tool: "t", fields: { instructions: "four" } }, nextId, 4).state
    assert.equal(withTwo.activeDraftId, "d-4")
    const rmActive = removeDraftTake(withTwo, "d-4")
    assert.equal(rmActive.wasActive, true)
    assert.equal(rmActive.nextDraft?.id, "d-1")
    assert.equal(rmActive.state.activeDraftId, "d-1")

    // Discard last draft -> resets cleanly to empty state
    const rmLast = removeDraftTake(rmActive.state, "d-1")
    assert.deepEqual(rmLast.state, EMPTY_NODE_DRAFTS)
  })

  it("persists and reloads draft takes per project via storage", () => {
    const storage = memoryStorage()
    const { state } = createDraftTake(
      EMPTY_NODE_DRAFTS,
      { tool: "qwen-image-2/image", fields: { instructions: "Persisted draft", aspect_ratio: "16:9" } },
      () => "draft-abc",
      12345,
    )
    saveProjectDraftTakes("proj-1", { shot_1: state }, storage)
    const loaded = loadProjectDraftTakes("proj-1", storage)
    assert.equal(loaded.shot_1.drafts.length, 1)
    assert.equal(loaded.shot_1.drafts[0].id, "draft-abc")
    assert.equal(loaded.shot_1.drafts[0].fields.instructions, "Persisted draft")
    assert.equal(loaded.shot_1.activeDraftId, "draft-abc")
  })
})

describe("takes rail visibility (cl-1406)", () => {
  it("shows the takes rail on 0-take draft-capable nodes and hides it on plain text notes", () => {
    const blankImageNode = {
      ui: { here: true, hereWords: true },
      asset: { kind: "image", tool: "qwen-image-2/image", prefixes: [], making: [] },
      render: { kind: "quiet", suppressedTakes: new Set() },
    }
    assert.equal(shouldShowTakesRail(blankImageNode, 0), true)

    const plainTextNote = {
      ui: { here: true, hereWords: true },
      asset: { kind: "text", tool: null, prefixes: [], making: [] },
      render: { kind: "quiet", suppressedTakes: new Set() },
    }
    assert.equal(shouldShowTakesRail(plainTextNote, 0), false)
  })

  it("shows Render button ONLY inside an unrendered draft take slot (Owner decision 2026-12-18)", () => {
    const baseAsset = {
      kind: "image",
      tool: "qwen-image-2/image",
      prefixes: [{ number: 1, run: 1, main: { output: "image", field: "image", path: "v1.png", sha256: "s1" } }],
      making: [],
    }
    // Active unrendered draft slot -> Render IS shown
    assert.equal(
      shouldShowRenderButton({
        ui: { here: true, hereWords: true },
        asset: baseAsset,
        render: { kind: "quiet", suppressedTakes: new Set() },
      }),
      true,
    )
    // Viewing an already-rendered take -> Render is HIDDEN
    assert.equal(
      shouldShowRenderButton({
        ui: { here: true, hereWords: undefined, viewed: 1 },
        asset: baseAsset,
        render: { kind: "quiet", suppressedTakes: new Set() },
      }),
      false,
    )
    // Watching a currently rendering/queued take -> Render is HIDDEN
    const watchingRender = watchTakeOverlay(addOptimisticTake(QUIET_RENDER, "t-1"), "t-1", 2)
    assert.equal(
      shouldShowRenderButton({
        ui: { here: true, hereWords: true },
        asset: baseAsset,
        render: watchingRender,
      }),
      false,
    )
    // Viewing a failed take -> Render is HIDDEN
    assert.equal(
      shouldShowRenderButton({
        ui: { here: true, hereWords: undefined, viewed: 2 },
        asset: {
          ...baseAsset,
          prefixes: [...baseAsset.prefixes, { number: 2, run: 2, failure: { kind: "failed", code: "err", message: "boom" } }],
        },
        render: { kind: "quiet", suppressedTakes: new Set() },
      }),
      false,
    )
  })
})

describe("per-draft background prompt enhancement (rewriteStore, cl-1406)", () => {
  it("runs enhance on Draft 1 while user hops to Draft 2 without cancellation or token leakage, saving into Draft 1 on completion", async () => {
    const store = new RewriteStore()
    const draftFields = new Map([
      ["draft-1", { instructions: "fox in snow" }],
      ["draft-2", { instructions: "neon rain city" }],
    ])
    let activeDraftId = "draft-1"
    let liveFields = { ...draftFields.get("draft-1") }

    let releaseDraft1Stream
    const draft1Gate = new Promise((resolve) => {
      releaseDraft1Stream = resolve
    })

    const fakeClient = {
      async rewritePromptStream(_projectId, _req, hooks) {
        hooks.onDelta("A majestic red fox ")
        await draft1Gate
        hooks.onDelta("standing in sunlit snow.")
        hooks.onDone({
          prompt: "A majestic red fox standing in sunlit snow.",
          negative_prompt: "blurry",
          basis: "basis-fox",
          warnings: [],
        })
      },
    }

    const makeAdapter = (targetDraftId) => ({
      readValue: (field) =>
        activeDraftId === targetDraftId ? liveFields[field] : draftFields.get(targetDraftId)?.[field],
      readBasis: () => (activeDraftId === targetDraftId ? "basis-fox" : undefined),
      commitEnhanced: (nextMap) => {
        if (activeDraftId === targetDraftId) {
          liveFields = { ...liveFields, enhanced: nextMap }
        }
        draftFields.set(targetDraftId, { ...draftFields.get(targetDraftId), enhanced: nextMap })
      },
      commitInlineDraft: () => {},
    })

    // 1. Kick off Enhance on Draft 1
    const rewritePromise = store.startAccordionRewrite({
      projectId: "p1",
      nodeId: "e1",
      draftId: "draft-1",
      place: "instructions",
      modelKey: "qwen-image-2/image",
      client: fakeClient,
      request: { asset: "hero", tool: "qwen-image-2/image", field: "instructions", prompt: "fox in snow", mode: "auto" },
      target: makeAdapter("draft-1"),
    })

    // Draft 1 is rewriting; Draft 2 is NOT rewriting and sees zero streamed tokens
    assert.equal(store.isDraftRewriting("p1", "e1", "draft-1", "qwen-image-2/image"), true)
    assert.equal(store.isDraftRewriting("p1", "e1", "draft-2", "qwen-image-2/image"), false)
    assert.equal(store.getField("p1", "e1", "instructions", "draft-1")?.streamPrompt, "A majestic red fox ")
    assert.equal(store.getField("p1", "e1", "instructions", "draft-2"), undefined)

    // 2. User immediately hops to Draft 2 and edits Draft 2 (and even renders Draft 2 via resetDraft)
    activeDraftId = "draft-2"
    liveFields = { ...draftFields.get("draft-2"), instructions: "neon rain city edited" }
    draftFields.set("draft-2", { ...liveFields })
    store.resetDraft("p1", "e1", "draft-2")

    // Draft 1 must STILL be rewriting unaffected
    assert.equal(store.isDraftRewriting("p1", "e1", "draft-1", "qwen-image-2/image"), true)

    // 3. Draft 1 finishes enhancing while user is still on Draft 2
    releaseDraft1Stream()
    await rewritePromise

    assert.equal(store.isDraftRewriting("p1", "e1", "draft-1", "qwen-image-2/image"), false)
    // Enhanced prompt landed directly on Draft 1's snapshot, NOT Draft 2 or liveFields!
    assert.equal(
      draftFields.get("draft-1").enhanced["qwen-image-2/image"].prompt,
      "A majestic red fox standing in sunlit snow.",
    )
    assert.equal(draftFields.get("draft-1").enhanced["qwen-image-2/image"].active, true)
    assert.equal(draftFields.get("draft-1").enhanced["qwen-image-2/image"].basis, "basis-fox")
    assert.equal(draftFields.get("draft-2").enhanced, undefined)
    assert.equal(liveFields.enhanced, undefined)
    assert.equal(liveFields.instructions, "neon rain city edited")
  })

  it("supports concurrent background enhancements on Draft 1 and Draft 2 and aborts only the discarded draft", async () => {
    const store = new RewriteStore()
    const results = new Map()
    let release1
    let release2
    const gate1 = new Promise((resolve) => { release1 = resolve })
    const gate2 = new Promise((resolve) => { release2 = resolve })

    const makeClient = (gate, text) => ({
      async rewritePromptStream(_projectId, _req, hooks) {
        hooks.onDelta(text.slice(0, 6))
        await gate
        if (hooks.signal?.aborted) return
        hooks.onDone({ prompt: text, basis: `basis:${text}`, warnings: [] })
      },
    })

    const makeTarget = (draftId) => ({
      readValue: () => undefined,
      readBasis: () => undefined,
      commitEnhanced: (nextMap) => { results.set(draftId, nextMap) },
      commitInlineDraft: () => {},
    })

    const p1 = store.startAccordionRewrite({
      projectId: "p1",
      nodeId: "e1",
      draftId: "draft-1",
      place: "instructions",
      modelKey: "flux",
      client: makeClient(gate1, "Enhanced draft one"),
      request: { asset: "a", field: "instructions", prompt: "one", mode: "auto" },
      target: makeTarget("draft-1"),
    })
    const p2 = store.startAccordionRewrite({
      projectId: "p1",
      nodeId: "e1",
      draftId: "draft-2",
      place: "instructions",
      modelKey: "flux",
      client: makeClient(gate2, "Enhanced draft two"),
      request: { asset: "a", field: "instructions", prompt: "two", mode: "auto" },
      target: makeTarget("draft-2"),
    })

    assert.equal(store.isDraftRewriting("p1", "e1", "draft-1", "flux"), true)
    assert.equal(store.isDraftRewriting("p1", "e1", "draft-2", "flux"), true)

    // Discard Draft 1 -> aborts ONLY Draft 1, Draft 2 continues uninterrupted
    store.abortDraft("p1", "e1", "draft-1")
    assert.equal(store.isDraftRewriting("p1", "e1", "draft-1", "flux"), false)
    assert.equal(store.isDraftRewriting("p1", "e1", "draft-2", "flux"), true)

    release1()
    release2()
    await Promise.all([p1, p2])

    assert.equal(results.has("draft-1"), false)
    assert.equal(results.get("draft-2")?.flux?.prompt, "Enhanced draft two")
  })
})

describe("async render-after-enhance (cl-1407)", () => {
  it("strips ephemeral pendingRender flag when persisting drafts to storage", () => {
    const storage = memoryStorage()
    const created = createDraftTake(
      EMPTY_NODE_DRAFTS,
      { tool: "qwen-image-2/image", fields: { instructions: "fox" } },
      () => "d-1",
      100,
    )
    const pending = setDraftPendingRender(created.state, "d-1", true)
    assert.equal(pending.drafts[0].pendingRender, true)
    saveProjectDraftTakes("proj-1407", { hero: pending }, storage)
    const loaded = loadProjectDraftTakes("proj-1407", storage)
    assert.equal(loaded.hero.drafts[0].pendingRender, undefined)
    assert.equal(setDraftPendingRender(pending, "d-1", false).drafts[0].pendingRender, undefined)
  })

  it("emits completed/failed/canceled settled events after commitEnhanced", async () => {
    const store = new RewriteStore()
    const log = []
    const unsub = store.onSettled((ev) => log.push(`settled:${ev.draftId}:${ev.outcome}`))

    // 1. Completed: commitEnhanced runs BEFORE settled event
    await store.startAccordionRewrite({
      projectId: "p1",
      nodeId: "e1",
      draftId: "d1",
      place: "instructions",
      modelKey: "qwen",
      client: {
        async rewritePromptStream(_p, _r, hooks) {
          hooks.onDelta("Hello")
          hooks.onDone({ prompt: "Hello enhanced", basis: "b1", warnings: [] })
        },
      },
      request: { asset: "hero", field: "instructions", prompt: "hi", mode: "auto" },
      target: {
        readValue: () => undefined,
        readBasis: () => "b1",
        commitEnhanced: () => log.push("commit:d1"),
        commitInlineDraft: () => {},
      },
    })
    assert.deepEqual(log, ["commit:d1", "settled:d1:completed"])

    // 2. Failed: emits failed
    log.length = 0
    await store.startAccordionRewrite({
      projectId: "p1",
      nodeId: "e1",
      draftId: "d2",
      place: "instructions",
      modelKey: "qwen",
      client: {
        async rewritePromptStream(_p, _r, hooks) {
          hooks.onError({ kind: "unavailable", code: "vlm_down", message: "VLM offline" })
        },
      },
      request: { asset: "hero", field: "instructions", prompt: "hi", mode: "auto" },
      target: {
        readValue: () => undefined,
        readBasis: () => "b2",
        commitEnhanced: () => log.push("commit:d2"),
        commitInlineDraft: () => {},
      },
    })
    assert.deepEqual(log, ["settled:d2:failed"])

    // 3. Canceled via stopRewrite: emits canceled
    log.length = 0
    let release
    const gate = new Promise((r) => { release = r })
    const p = store.startAccordionRewrite({
      projectId: "p1",
      nodeId: "e1",
      draftId: "d3",
      place: "instructions",
      modelKey: "qwen",
      client: {
        async rewritePromptStream(_p, _r, hooks) {
          hooks.onDelta("partial")
          await gate
        },
      },
      request: { asset: "hero", field: "instructions", prompt: "hi", mode: "auto" },
      target: {
        readValue: () => undefined,
        readBasis: () => "b3",
        commitEnhanced: () => {},
        commitInlineDraft: () => {},
      },
    })
    store.stopRewrite("p1", "e1", "instructions", undefined, "d3")
    release()
    await p
    assert.deepEqual(log, ["settled:d3:canceled"])
    unsub()
  })

  it("queues Render while enhancing on Draft 1, lets user hop to Draft 2, then swaps-renders-restores Draft 1 with enhanced prompt without clobbering Draft 2", async () => {
    const ops = []
    let etagSeq = 1
    const serverState = {
      tool: "qwen-image-2/image",
      fields: { instructions: "fox in snow", node_kind: "image" },
    }
    const client = {
      async patchAsset(_projectId, _name, body) {
        ops.push({ op: "patch", body: structuredClone(body) })
        if (body.tool !== undefined) serverState.tool = body.tool
        if (body.fields) {
          for (const [k, v] of Object.entries(body.fields)) {
            if (v === null) delete serverState.fields[k]
            else serverState.fields[k] = structuredClone(v)
          }
        }
        return { etag: `etag-${++etagSeq}`, warnings: [] }
      },
      async render(_projectId, names, on, _once, also) {
        ops.push({
          op: "render",
          names,
          on,
          also,
          serverToolAtRender: serverState.tool,
          serverFieldsAtRender: structuredClone(serverState.fields),
        })
        return { run: 99 }
      },
    }
    const outbox = {
      add(action) {
        const ctrl = new AbortController()
        Promise.resolve()
          .then(() => action.send(`once-${Math.random()}`, ctrl.signal))
          .then((res) => action.done?.(res))
          .catch((err) => action.refused?.(err))
      },
    }
    const viewport = {
      nodes: new Map(),
      getNode(id) { return this.nodes.get(id) },
      replaceNodes(ns) { this.nodes = new Map(ns.map((n) => [n.id, n])) },
      upsertNodes(ns) { for (const n of ns) this.nodes.set(n.id, n) },
      updateNode() {},
      removeNodes() {},
    }

    const store = new CanvasStore(client, outbox, "proj-async", [], {
      machines: () => ["gpu-1"],
    })
    store.attach(viewport)
    store.applyCanvas({ hero: { x: 0, y: 0, w: 300 } }, 1)
    store.applyState({
      id: "proj-async",
      key: "P",
      assets: [
        {
          name: "hero",
          standing: "missing",
          kind: "image",
          noun: "version",
          tool: "qwen-image-2/image",
          versions: 0,
          status: "",
          fields: { instructions: "fox in snow", node_kind: "image" },
          chosen: [],
          basis: "basis-fox",
          etag: "etag-1",
        },
      ],
      began: 1,
    })
    store.patchUi("hero", { here: true, hereWords: true })
    const draft1 = store.ensureDraftForLive("hero")
    assert.ok(draft1)
    const nodeId = store.idOf("hero")

    // 1. Start Prompt Enhance on Draft 1
    let releaseEnhance
    const enhanceGate = new Promise((r) => { releaseEnhance = r })
    const enhancePromise = rewriteStore.startAccordionRewrite({
      projectId: "proj-async",
      nodeId,
      draftId: draft1.id,
      place: "instructions",
      modelKey: "qwen-image-2/image",
      client: {
        async rewritePromptStream(_p, _r, hooks) {
          hooks.onDelta("Enhanced crimson fox ")
          await enhanceGate
          hooks.onDone({
            prompt: "Enhanced crimson fox leaping through snow",
            basis: "basis-fox",
            warnings: [],
          })
        },
      },
      request: { asset: "hero", tool: "qwen-image-2/image", field: "instructions", prompt: "fox in snow", mode: "auto" },
      target: {
        readValue: (field) =>
          store.activeDraftIdOf("hero") === draft1.id
            ? store.valueOf("hero", field)
            : store.draftTakeById("hero", draft1.id)?.fields[field],
        readBasis: () => "basis-fox",
        commitEnhanced: (nextMap) => {
          if (store.activeDraftIdOf("hero") === draft1.id && store.isEditingDraft("hero")) {
            void store.setField("hero", "enhanced", nextMap)
          } else {
            store.commitBackgroundDraftFields("hero", draft1.id, (fields) => ({ ...fields, enhanced: nextMap }))
          }
        },
        commitInlineDraft: () => {},
      },
    })

    // 2. User hits Render while Draft 1 is still enhancing!
    store.run("hero")
    assert.equal(ops.filter((o) => o.op === "render").length, 0, "Must NOT render prematurely while enhancing")
    assert.equal(store.isPendingRenderAfterEnhance("hero", draft1.id), true)
    assert.equal(store.draftTakeById("hero", draft1.id)?.pendingRender, true)
    assert.equal(rewriteStore.isDraftRewriting("proj-async", nodeId, draft1.id), true, "Enhancement keeps running")

    // 3. User hops immediately to Draft 2 and edits Draft 2 independently (different tool + prompt)!
    const draft2 = await store.newDraftTake("hero")
    assert.ok(draft2)
    store.setTool("hero", "flux-2/image")
    store.setDraft("hero", "instructions", "Draft 2: neon rain street")
    await store.save("hero")
    // Let outbox settle Draft 2's edits
    await new Promise((r) => setTimeout(r, 20))
    assert.equal(store.activeDraftIdOf("hero"), draft2.id)
    assert.equal(store.isPendingRenderAfterEnhance("hero", draft2.id), false)
    assert.equal(store.isPendingRenderAfterEnhance("hero", draft1.id), true)

    // 4. Draft 1 finishes enhancing in the background -> automatically renders Draft 1 with enhanced prompt!
    releaseEnhance()
    await enhancePromise
    await new Promise((r) => setTimeout(r, 40))

    const renderOps = ops.filter((o) => o.op === "render")
    assert.equal(renderOps.length, 1, "Background Draft 1 automatically submitted Render once enhanced")
    assert.equal(renderOps[0].serverToolAtRender, "qwen-image-2/image", "Rendered with Draft 1's tool")
    assert.equal(
      renderOps[0].serverFieldsAtRender.enhanced?.["qwen-image-2/image"]?.prompt,
      "Enhanced crimson fox leaping through snow",
      "Rendered with Draft 1's freshly enhanced prompt!",
    )
    assert.equal(renderOps[0].serverFieldsAtRender.enhanced?.["qwen-image-2/image"]?.active, true)

    // Draft 2 remains active and untouched, and server state was restored to Draft 2!
    assert.equal(store.activeDraftIdOf("hero"), draft2.id)
    assert.equal(store.draftTakesOf("hero").length, 1, "Draft 1 promoted out of draft list; Draft 2 preserved")
    assert.equal(store.valueOf("hero", "instructions"), "Draft 2: neon rain street")
    assert.equal(store.get("hero")?.asset?.tool, "flux-2/image")
    assert.equal(serverState.tool, "flux-2/image", "Server restored to Draft 2's tool after submitting Draft 1")
    assert.equal(serverState.fields.instructions, "Draft 2: neon rain street", "Server restored to Draft 2's prompt")

    store.retire()
  })

  it("cancels queued render cleanly via cancelPendingRender or enhance failure without rendering unenhanced prompt", async () => {
    let renderCalls = 0
    const client = {
      async patchAsset() { return { etag: "e2", warnings: [] } },
      async render() { renderCalls += 1; return { run: 1 } },
    }
    const outbox = {
      add(action) {
        Promise.resolve().then(() => action.send("k", new AbortController().signal)).then((r) => action.done?.(r))
      },
    }
    const store = new CanvasStore(client, outbox, "proj-cancel", [], { machines: () => ["gpu-1"] })
    store.attach({ getNode: () => undefined, replaceNodes() {}, upsertNodes() {}, updateNode() {}, removeNodes() {} })
    store.applyCanvas({ hero: { x: 0, y: 0, w: 300 } }, 1)
    store.applyState({
      id: "proj-cancel",
      key: "C",
      assets: [
        {
          name: "hero",
          standing: "missing",
          kind: "image",
          noun: "version",
          tool: "qwen-image-2/image",
          versions: 0,
          status: "",
          fields: { instructions: "fox", node_kind: "image" },
          chosen: [],
          basis: "b",
          etag: "e1",
        },
      ],
      began: 1,
    })
    store.patchUi("hero", { here: true, hereWords: true })
    const draft1 = store.ensureDraftForLive("hero")
    const nodeId = store.idOf("hero")

    // Case A: Explicit cancelPendingRender keeps enhance running, does not render when done
    let releaseA
    const gateA = new Promise((r) => { releaseA = r })
    const pA = rewriteStore.startAccordionRewrite({
      projectId: "proj-cancel",
      nodeId,
      draftId: draft1.id,
      place: "instructions",
      modelKey: "qwen-image-2/image",
      client: {
        async rewritePromptStream(_p, _r, hooks) {
          await gateA
          hooks.onDone({ prompt: "Enhanced A", basis: "b", warnings: [] })
        },
      },
      request: { asset: "hero", field: "instructions", prompt: "fox", mode: "auto" },
      target: { readValue: () => undefined, readBasis: () => "b", commitEnhanced() {}, commitInlineDraft() {} },
    })
    store.run("hero")
    assert.equal(store.isPendingRenderAfterEnhance("hero", draft1.id), true)
    store.cancelPendingRender("hero", draft1.id)
    assert.equal(store.isPendingRenderAfterEnhance("hero", draft1.id), false)
    assert.equal(rewriteStore.isDraftRewriting("proj-cancel", nodeId, draft1.id), true)
    releaseA()
    await pA
    await new Promise((r) => setTimeout(r, 20))
    assert.equal(renderCalls, 0, "Canceled pending render must not fire after enhance completes")

    // Case B: Enhance fails -> clears pendingRender and never submits unenhanced Render
    let releaseB
    const gateB = new Promise((r) => { releaseB = r })
    const pB = rewriteStore.startAccordionRewrite({
      projectId: "proj-cancel",
      nodeId,
      draftId: draft1.id,
      place: "instructions",
      modelKey: "qwen-image-2/image",
      client: {
        async rewritePromptStream(_p, _r, hooks) {
          await gateB
          hooks.onError({ kind: "unavailable", code: "vlm_err", message: "boom" })
        },
      },
      request: { asset: "hero", field: "instructions", prompt: "fox", mode: "auto" },
      target: { readValue: () => undefined, readBasis: () => "b", commitEnhanced() {}, commitInlineDraft() {} },
    })
    store.run("hero")
    assert.equal(store.isPendingRenderAfterEnhance("hero", draft1.id), true)
    releaseB()
    await pB
    await new Promise((r) => setTimeout(r, 20))
    assert.equal(store.isPendingRenderAfterEnhance("hero", draft1.id), false)
    assert.equal(store.draftTakeById("hero", draft1.id)?.pendingRender, undefined)
    assert.equal(renderCalls, 0, "Failed enhancement must NOT render unenhanced prompt")

    store.retire()
  })
})

describe("unified vN chronological ordering, newest-take cloning, and in-place slot conversion (Owner decisions 2026-12-18)", () => {
  it("interleaves drafts in chronological vN position without floating older drafts back to the top", () => {
    const versions = [
      { number: 7, run: 7 },
      { number: 8, run: 8 },
    ]
    const draft9 = { id: "d-9", number: 9, createdAt: 1000 }
    const draft10 = { id: "d-10", number: 10, createdAt: 2000 }

    // Before rendering either draft: [v10 draft, v9 draft, v8, v7]
    const initial = orderTakes({ versions, drafts: [draft10, draft9] })
    assert.deepEqual(
      initial.map((i) => `${i.kind}:${i.number}`),
      ["draft:10", "draft:9", "version:8", "version:7"],
    )

    // Render v9 while v10 stays draft -> v9 transitions in place between v10 draft and v8!
    const renderingV9 = orderTakes({
      versions,
      pending: [{ id: "take-9", run: 9 }],
      drafts: [draft10],
    })
    assert.deepEqual(
      renderingV9.map((i) => `${i.kind}:${i.number}`),
      ["draft:10", "pending:9", "version:8", "version:7"],
    )

    const landedV9 = orderTakes({
      versions: [...versions, { number: 9, run: 9 }],
      drafts: [draft10],
    })
    assert.deepEqual(
      landedV9.map((i) => `${i.kind}:${i.number}`),
      ["draft:10", "version:9", "version:8", "version:7"],
    )

    // Render v10 FIRST while v9 stays unrendered -> newly rendered v9 stays at top, draft v9 stays below it above v8!
    const renderedTopFirst = orderTakes({
      versions: [...versions, { number: 9, run: 9 }],
      drafts: [draft9],
    })
    assert.deepEqual(
      renderedTopFirst.map((i) => `${i.kind}:${i.number}`),
      ["version:9", "draft:9", "version:8", "version:7"],
    )
  })

  it("assigns unified vN numbers, clones the top-most take beneath + New Take, and converts drafts in place on Render without cloning", async () => {
    let etagSeq = 1
    const client = {
      async asset() {
        return {
          versions: [
            { number: 1, made_by: "qwen-image-2/image", fields: { instructions: "old v1 prompt" } },
            { number: 2, made_by: "qwen-image-2/image", fields: { instructions: "newest v2 prompt", aspect_ratio: "16:9" } },
          ],
        }
      },
      async patchAsset() {
        return { etag: `e-${++etagSeq}`, warnings: [] }
      },
      async render() {
        return { run: 101 }
      },
    }
    const outbox = {
      add(action) {
        Promise.resolve().then(() => action.send("k", new AbortController().signal)).then((r) => action.done?.(r))
      },
    }
    const store = new CanvasStore(client, outbox, "proj-slots", [], { machines: () => ["gpu-1"] })
    store.attach({ getNode: () => undefined, replaceNodes() {}, upsertNodes() {}, updateNode() {}, removeNodes() {} })
    store.applyCanvas({ shot: { x: 0, y: 0, w: 300 } }, 1)
    store.applyState({
      id: "proj-slots",
      key: "S",
      assets: [
        {
          name: "shot",
          standing: "current",
          kind: "image",
          noun: "version",
          tool: "qwen-image-2/image",
          versions: 2,
          version: 2,
          status: "version 2",
          fields: { instructions: "box fallback", node_kind: "image" },
          prefixes: [
            { number: 1, run: 1, main: { output: "image", field: "image", path: "v1.png", sha256: "s1", width: 512, height: 512 } },
            { number: 2, run: 2, main: { output: "image", field: "image", path: "v2.png", sha256: "s2", width: 512, height: 512 } },
          ],
          chosen: [],
          etag: "e-1",
        },
      ],
      began: 1,
    })

    // User opens Focus and clicks older rendered take v1, then clicks + New Take:
    // MUST clone v2 (top-most take beneath + New Take), NOT v1, and get unified number v3!
    store.patchUi("shot", { here: true })
    store.pickTake("shot", 1)
    const d3 = await store.newDraftTake("shot")
    assert.ok(d3)
    assert.equal(d3.number, 3, "First draft after v1..v2 must be v3")
    assert.equal(d3.fields.instructions, "newest v2 prompt", "+ New Take clones top-most v2 even while viewing v1")
    assert.equal(d3.fields.aspect_ratio, "16:9")

    // Edit v3, create v4 (clones v3), edit v4, switch back to v3, then click + New Take:
    // MUST clone v4 (top-most take beneath + New Take), NOT v3, while preserving v3's edits!
    store.setDraft("shot", "instructions", "v3 custom edit")
    const d4 = await store.newDraftTake("shot")
    assert.ok(d4)
    assert.equal(d4.number, 4)
    assert.equal(d4.fields.instructions, "v3 custom edit")

    store.setDraft("shot", "instructions", "v4 top-most prompt")
    store.selectDraftTake("shot", d3.id)
    assert.equal(store.valueOf("shot", "instructions"), "v3 custom edit")
    store.setDraft("shot", "instructions", "v3 edited while inactive top is v4")

    const d5 = await store.newDraftTake("shot")
    assert.ok(d5)
    assert.equal(d5.number, 5)
    assert.equal(d5.fields.instructions, "v4 top-most prompt", "+ New Take copies top-most v4 even when editing v3")
    assert.equal(store.draftTakeById("shot", d3.id)?.fields.instructions, "v3 edited while inactive top is v4", "v3 unsaved edits snapshotted cleanly")

    // Now test in-place slot conversion on Render (zero duplicate/cloned draft!):
    // Select v3 and click Render -> 5 slots total BEFORE Render ([v5, v4, v3, v2, v1]) MUST remain 5 slots DURING Render ([v5, v4, pending v3, v2, v1])!
    store.selectDraftTake("shot", d3.id)
    const beforeCount = store.draftTakesOf("shot").length + (store.get("shot")?.asset?.prefixes?.length ?? 0)
    assert.equal(beforeCount, 5)

    store.run("shot")
    await new Promise((r) => setTimeout(r, 20))

    // Exact slot-count invariant: v3 was converted in place, NOT cloned!
    assert.equal(store.draftTakesOf("shot").length, 2, "Only v5 and v4 remain as drafts; zero phantom clone draft created")
    assert.deepEqual(
      store.draftTakesOf("shot").map((d) => d.number),
      [5, 4],
    )
    const recAfter = store.get("shot")
    assert.equal(recAfter?.ui.hereWords, undefined, "Focus switched to watching the converting slot")
    assert.ok(recAfter?.render.kind !== "quiet", "Converting slot is actively rendering/watched")

    // Render the last remaining draft on a 1-slot brand-new node -> must become 0 drafts + 1 rendering take (1 slot total)!
    store.discardDraftTake("shot", d5.id)
    store.discardDraftTake("shot", d4.id)
    const dSingle = await store.newDraftTake("shot")
    assert.equal(store.draftTakesOf("shot").length, 1)
    store.run("shot")
    await new Promise((r) => setTimeout(r, 20))
    assert.equal(store.draftTakesOf("shot").length, 0, "Converting the only draft must NOT spawn a phantom duplicate draft")

    store.retire()
  })
})

describe("rendering order preservation & exiting editable prompt mode on Render (Owner decision 2026-12-18)", () => {
  it("never hoists a rendering take above higher-numbered drafts or versions, even across concurrent out-of-order runs", () => {
    const versions = [
      { number: 1, run: 1 },
      { number: 2, run: 2 },
    ]
    const draft4 = { id: "d-4", number: 4, createdAt: 1000 }
    const draft5 = { id: "d-5", number: 5, createdAt: 2000 }

    // 1. Render v3 while v4 (version) and v5 (draft) exist -> v3 stays strictly BELOW v4 and v5!
    const belowHigherVersion = orderTakes({
      versions: [...versions, { number: 4, run: 101 }],
      pending: [{ id: "take-3", run: 102, slotNumber: 3 }],
      drafts: [draft5],
    })
    assert.deepEqual(
      belowHigherVersion.map((i) => `${i.kind}:${i.number}`),
      ["draft:5", "version:4", "pending:3", "version:2", "version:1"],
    )

    // 2. Render v5 first (run 101), then render v3 second (run 102) while v4 stays draft:
    // v3 (newer run 102) MUST stay below v4 (draft) and v5 (older run 101)!
    const concurrentOutOfOrder = orderTakes({
      versions,
      pending: [
        { id: "take-5", run: 101, slotNumber: 5 },
        { id: "take-3", run: 102, slotNumber: 3 },
      ],
      drafts: [draft4],
    })
    assert.deepEqual(
      concurrentOutOfOrder.map((i) => `${i.kind}:${i.number}`),
      ["pending:5", "draft:4", "pending:3", "version:2", "version:1"],
    )
  })

  it("immediately exits editable prompt mode on Render for BOTH image and video nodes (even during debounced save + SSE echo) and preserves slotNumber", async () => {
    let etagSeq = 1
    const submittedTakes = []
    let releasePatch
    const patchGate = new Promise((r) => { releasePatch = r })
    const client = {
      async patchAsset() {
        await patchGate
        return { etag: `e-${++etagSeq}`, warnings: [] }
      },
      async render(_projectId, names, _on, _once, also) {
        submittedTakes.push({ name: names[0], take: also?.takes?.[0] })
        return { run: 201 }
      },
      async run(_projectId, number) {
        return { number, status: "running", output: [] }
      },
      async asset() {
        return { versions: [] }
      },
    }
    const outbox = {
      add(action) {
        Promise.resolve().then(() => action.send("k", new AbortController().signal)).then((r) => action.done?.(r))
      },
    }
    const store = new CanvasStore(client, outbox, "proj-exit-edit", [], { machines: () => ["gpu-1"] })
    store.attach({ getNode: () => undefined, replaceNodes() {}, upsertNodes() {}, updateNode() {}, removeNodes() {} })
    store.applyCanvas({ img: { x: 0, y: 0, w: 300 }, vid: { x: 400, y: 0, w: 300 } }, 1)
    store.applyState({
      id: "proj-exit-edit",
      key: "E",
      assets: [
        {
          name: "img",
          standing: "current",
          kind: "image",
          noun: "version",
          tool: "qwen-image-2/image",
          versions: 2,
          version: 2,
          status: "version 2",
          fields: { instructions: "base img", node_kind: "image" },
          prefixes: [
            { number: 1, run: 1, main: { output: "image", field: "image", path: "v1.png", sha256: "s1" } },
            { number: 2, run: 2, main: { output: "image", field: "image", path: "v2.png", sha256: "s2" } },
          ],
          chosen: [],
          etag: "e-1",
        },
        {
          name: "vid",
          standing: "missing",
          kind: "video",
          noun: "take",
          tool: "ltx-2/video",
          versions: 0,
          status: "",
          fields: { prompt: "initial video prompt", node_kind: "video" },
          prefixes: [],
          chosen: [],
          etag: "e-2",
        },
      ],
      began: 1,
    })

    const promptFields = [{ field: "prompt", label: "Prompt", type: "prompt" }]

    // 1. Video node: edit prompt -> immediately click Render -> MUST exit hereWords & framedOf() === []!
    store.patchUi("vid", { here: true, hereWords: true })
    const vidDraft = store.ensureDraftForLive("vid")
    assert.ok(vidDraft)
    store.setDraft("vid", "prompt", "edited video prompt right before render")
    assert.equal(framedOf(store.get("vid"), promptFields).length, 1, "Prompt is editable before clicking Render")

    store.run("vid")
    const vidAfterRun = store.get("vid")
    assert.equal(vidAfterRun?.ui.hereWords, undefined, "Video node MUST clear hereWords immediately on Render")
    assert.ok(watched(vidAfterRun), "Video node immediately watches the rendering take")
    assert.equal(framedOf(vidAfterRun, promptFields).length, 0, "framedOf MUST be empty while watching rendering video")

    // Release debounced save & simulate SSE snapshot echoing the running take -> hereWords MUST stay cleared!
    releasePatch()
    await new Promise((r) => setTimeout(r, 25))
    const vidTakeId = submittedTakes.find((t) => t.name === "vid")?.take
    assert.ok(vidTakeId)
    store.applyState({
      id: "proj-exit-edit",
      key: "E",
      assets: [
        store.get("img").serverAsset,
        {
          ...store.get("vid").serverAsset,
          standing: "making",
          making: [201],
          takes: [{ id: vidTakeId, run: 201 }],
        },
      ],
      began: 2,
    })
    assert.equal(store.get("vid")?.ui.hereWords, undefined, "SSE snapshot during render must NOT flip hereWords back on")
    assert.equal(takingOf(store.get("vid"))[0]?.slotNumber, 1, "takeSlots preserves v1 slotNumber after Calcifer echoes asset.takes")

    // 2. Image node with [v4 Draft, v3 Draft, v2, v1]: edit v3 and render v3 -> exits edit mode & preserves slotNumber 3!
    store.patchUi("img", { here: true })
    const d3 = await store.newDraftTake("img")
    const d4 = await store.newDraftTake("img")
    assert.equal(d3.number, 3)
    assert.equal(d4.number, 4)
    store.selectDraftTake("img", d3.id)
    store.setDraft("img", "instructions", "v3 prompt edited right before render")
    store.run("img")

    const imgAfterRun = store.get("img")
    assert.equal(imgAfterRun?.ui.hereWords, undefined, "Image node clears hereWords immediately on Render")
    assert.ok(watched(imgAfterRun), "Image node immediately watches v3")
    const imgPending = takingOf(imgAfterRun)
    assert.equal(imgPending[0]?.slotNumber, 3, "v3 preserves slotNumber 3")
    const imgOrder = orderTakes({
      versions: imgAfterRun.asset.prefixes,
      pending: imgPending,
      drafts: store.draftTakesOf("img"),
    })
    assert.deepEqual(
      imgOrder.map((i) => `${i.kind}:${i.number}`),
      ["draft:4", "pending:3", "version:2", "version:1"],
      "v3 stays strictly below v4 Draft and above v2 Rendered!",
    )

    store.retire()
  })
})
