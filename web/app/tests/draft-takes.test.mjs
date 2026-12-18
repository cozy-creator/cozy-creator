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
    if (url.endsWith(".tsx")) {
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
  snapshotDraftFields,
  updateDraftTake,
} = await import("../src/canvas/draftTakes.ts")

const { shouldShowTakesRail } = await import("../src/canvas/takeOrder.ts")
const { RewriteStore } = await import("../src/canvas/rewriteStore.ts")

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
