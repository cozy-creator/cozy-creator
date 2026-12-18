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
  consumeRewriteStream,
  isEnhancedMatchingChoice,
  isSpeculativeDeferredError,
  isToolEnhancementEligible,
  resolveEnhancementChoice,
  rewriterDisplayLabel,
  rewriterRequestValue,
  shouldSkipSpeculativeDraft,
} = await import("../src/canvas/rewrite.ts")

const {
  readEnhancedMap,
  withEnhancedEntry,
  withFinalEnhancedEntry,
} = await import("../src/canvas/enhancedPrompts.ts")

const { RewriteStore, rewriteStore } = await import("../src/canvas/rewriteStore.ts")
const { CanvasStore } = await import("../src/canvas/CanvasStore.ts")

const NATIVE_TOOL = {
  id: "qwen-image-2/image@0.29.0",
  package: "qwen-image-2",
  function: "qwen-image-2/image",
  makes: "image",
  native_rewriter: { id: "qwen_pe", label: "Qwen-PE", description: "Official Qwen-Image prompt enhancer" },
}

const NON_NATIVE_VIDEO_TOOL = {
  id: "minimax-h3/generate@0.29.0",
  package: "minimax-h3",
  function: "minimax-h3/generate",
  makes: "video",
  native_rewriter: null,
}

const SDXL_TOOL = {
  id: "sdxl/image@1.0.0",
  package: "sdxl",
  function: "sdxl/image",
  makes: "image",
  native_rewriter: null,
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

describe("resolveEnhancementChoice & rewriter labels (cl-1425, Owner decision 2026-12-18)", () => {
  it("defaults Auto to Native on native-rewriter tools and to Qwen-4 on non-native tools (H3 video, SDXL)", () => {
    for (const raw of [null, undefined, "", "auto", "default"]) {
      const nativeChoice = resolveEnhancementChoice(raw, NATIVE_TOOL)
      assert.equal(nativeChoice.mode, "auto")
      assert.equal(nativeChoice.resolved, "native")
      assert.equal(nativeChoice.label, "Qwen-PE")
      assert.equal(nativeChoice.native?.id, "qwen_pe")
      assert.equal(rewriterRequestValue(nativeChoice), undefined)
      assert.equal(rewriterDisplayLabel(raw, NATIVE_TOOL), "Auto (Qwen-PE)")

      const h3Choice = resolveEnhancementChoice(raw, NON_NATIVE_VIDEO_TOOL)
      assert.equal(h3Choice.mode, "auto")
      assert.equal(h3Choice.resolved, "qwen4")
      assert.equal(h3Choice.label, "Qwen-4")
      assert.equal(h3Choice.native, null)
      assert.equal(rewriterRequestValue(h3Choice), undefined)
      assert.equal(rewriterDisplayLabel(raw, NON_NATIVE_VIDEO_TOOL), "Auto (Qwen-4)")

      const sdxlChoice = resolveEnhancementChoice(raw, SDXL_TOOL)
      assert.equal(sdxlChoice.mode, "auto")
      assert.equal(sdxlChoice.resolved, "qwen4")
      assert.equal(sdxlChoice.label, "Qwen-4")
    }
  })

  it("supports explicit Qwen-4 override on native tools, explicit native selector, and immediate Off (Raw)", () => {
    const qwenOverride = resolveEnhancementChoice("qwen4", NATIVE_TOOL)
    assert.equal(qwenOverride.mode, "qwen4")
    assert.equal(qwenOverride.resolved, "qwen4")
    assert.equal(qwenOverride.label, "Qwen-4")
    assert.equal(qwenOverride.native, null)
    assert.equal(rewriterRequestValue(qwenOverride), "qwen4")
    assert.equal(rewriterDisplayLabel("qwen4", NATIVE_TOOL), "Qwen-4")

    const nativeExplicit = resolveEnhancementChoice("native", NATIVE_TOOL)
    assert.equal(nativeExplicit.mode, "native")
    assert.equal(nativeExplicit.resolved, "native")
    assert.equal(nativeExplicit.label, "Qwen-PE")
    assert.equal(rewriterRequestValue(nativeExplicit), "native")

    const nativeById = resolveEnhancementChoice("qwen_pe", NATIVE_TOOL)
    assert.equal(nativeById.mode, "native")
    assert.equal(nativeById.resolved, "native")

    for (const offRaw of ["off", "raw", "none", "OFF"]) {
      const offNative = resolveEnhancementChoice(offRaw, NATIVE_TOOL)
      assert.equal(offNative.mode, "off")
      assert.equal(offNative.resolved, "off")
      assert.equal(offNative.label, "Off (Raw)")
      assert.equal(offNative.native, null)
      assert.equal(rewriterDisplayLabel(offRaw, NATIVE_TOOL), "Off (Raw)")

      const offSdxl = resolveEnhancementChoice(offRaw, SDXL_TOOL)
      assert.equal(offSdxl.mode, "off")
      assert.equal(offSdxl.resolved, "off")
    }
  })

  it("matches saved EnhancedEntry rewriter provenance against selected choice", () => {
    const autoNative = resolveEnhancementChoice(null, NATIVE_TOOL)
    const explicitQwen = resolveEnhancementChoice("qwen4", NATIVE_TOOL)
    const off = resolveEnhancementChoice("off", NATIVE_TOOL)

    assert.equal(isEnhancedMatchingChoice({ prompt: "x", rewriter: "native" }, autoNative), true)
    assert.equal(isEnhancedMatchingChoice({ prompt: "x", rewriter: "qwen_pe" }, autoNative), true)
    assert.equal(isEnhancedMatchingChoice({ prompt: "x", rewriter: "qwen4" }, autoNative), false)
    assert.equal(isEnhancedMatchingChoice({ prompt: "x", rewriter: "qwen4" }, explicitQwen), true)
    assert.equal(isEnhancedMatchingChoice({ prompt: "x", rewriter: "native" }, explicitQwen), false)
    assert.equal(isEnhancedMatchingChoice({ prompt: "x", rewriter: "qwen4" }, off), false)
  })
})

describe("isToolEnhancementEligible & shouldSkipSpeculativeDraft", () => {
  it("excludes non-generative utilities, routers, editors, and VLM tools while allowing generative models", () => {
    for (const excluded of [
      "cozy/auto",
      "cozy/edit",
      "cozy/frame",
      "qwen4/chat",
      "qwen3.5/generate",
      "gemma-4/chat",
      "upscale-models/upscale",
      "sdxl/upscale",
      "flux/quantize",
      "qwen-image-2/think",
      "ltx-2/retake",
      "birefnet/remove_background",
      "rmbg-3/remove_background",
      "face-identity/refine_faces",
      "relayvsr/upscale",
      "orbit/generate",
      { id: "custom/vlm", package: "custom", function: "custom/vlm", makes: "text" },
    ]) {
      assert.equal(
        isToolEnhancementEligible(excluded),
        false,
        `expected ${typeof excluded === "string" ? excluded : excluded.id} to be excluded`,
      )
    }

    for (const eligible of [
      NATIVE_TOOL,
      NON_NATIVE_VIDEO_TOOL,
      SDXL_TOOL,
      "minimax-h3/edit",
      "flux-2/image",
      "ltx-2.5/video",
      "cozy/p-h3-image@0.29.0",
    ]) {
      assert.equal(
        isToolEnhancementEligible(eligible),
        true,
        `expected ${typeof eligible === "string" ? eligible : eligible.id} to be eligible`,
      )
    }
  })

  it("skips empty, <3 char, IME composing, and unclosed <mention drafts while allowing complete mentions", () => {
    assert.equal(shouldSkipSpeculativeDraft("", false), true)
    assert.equal(shouldSkipSpeculativeDraft("   ", false), true)
    assert.equal(shouldSkipSpeculativeDraft("hi", false), true)
    assert.equal(shouldSkipSpeculativeDraft("a red fox", true), true)
    assert.equal(shouldSkipSpeculativeDraft("<hero", false), true)
    assert.equal(shouldSkipSpeculativeDraft("portrait of <hero", false), true)
    assert.equal(shouldSkipSpeculativeDraft("<hero> walking with <dog", false), true)
    assert.equal(shouldSkipSpeculativeDraft("cat", false), false)
    assert.equal(shouldSkipSpeculativeDraft("<hero> in snow", false), false)
    assert.equal(shouldSkipSpeculativeDraft("<edit:hero> wearing a red scarf", false), false)
  })
})

describe("EnhancedEntry provenance & RewriteDoneEvent parsing", () => {
  it("preserves beats, rewriter, rewriter_label, checkpoint, reused, timing_ms, and manual fields", async () => {
    const map = withFinalEnhancedEntry(
      undefined,
      "minimax-h3/generate",
      "Wide shot of snowy ridge",
      "blurry",
      "basis-1",
      {
        active: false,
        beats: ["Beat 1 enhanced", "Beat 2 enhanced"],
        rewriter: "qwen4",
        rewriter_label: "Qwen-4",
        checkpoint: "minimax-h3-base",
        reused: true,
        timing_ms: 420,
      },
    )
    const roundTripped = readEnhancedMap(map)
    const entry = roundTripped["minimax-h3/generate"]
    assert.equal(entry.active, undefined)
    assert.deepEqual(entry.beats, ["Beat 1 enhanced", "Beat 2 enhanced"])
    assert.equal(entry.rewriter, "qwen4")
    assert.equal(entry.rewriter_label, "Qwen-4")
    assert.equal(entry.checkpoint, "minimax-h3-base")
    assert.equal(entry.reused, true)
    assert.equal(entry.timing_ms, 420)

    const manuallyEdited = withEnhancedEntry(roundTripped, "minimax-h3/generate", {
      prompt: "User tweaked prompt",
      manual: true,
    })
    assert.equal(manuallyEdited["minimax-h3/generate"].manual, true)
    assert.equal(manuallyEdited["minimax-h3/generate"].rewriter_label, "Qwen-4")

    const payload = [
      "event: done",
      `data: ${JSON.stringify({
        text: "Final prompt",
        beats: ["B1", "B2"],
        checkpoint: "ckpt-1",
        reused: true,
        joined: true,
        timing_ms: 123,
        profile: "minimax-h3",
        profile_label: "MiniMax H3",
        warnings: [],
      })}`,
      "",
      "",
    ].join("\n")
    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(payload))
        controller.close()
      },
    })
    const parsed = await consumeRewriteStream(stream, {})
    assert.ok(parsed)
    assert.deepEqual(parsed.beats, ["B1", "B2"])
    assert.equal(parsed.checkpoint, "ckpt-1")
    assert.equal(parsed.reused, true)
    assert.equal(parsed.joined, true)
    assert.equal(parsed.timing_ms, 123)
    assert.equal(isSpeculativeDeferredError({ code: "speculative_deferred" }), true)
    assert.equal(isSpeculativeDeferredError({ code: "speculative_throttled" }), true)
    assert.equal(isSpeculativeDeferredError({ code: "vlm_unavailable" }), false)
  })
})

describe("RewriteStore speculative background preparation (cl-1426)", () => {
  it("coalesces rapid typing into a single speculative request without activating Enhanced view", async () => {
    const store = new RewriteStore()
    const calls = []
    let currentText = ""
    let enhanced = {}
    const target = {
      readValue: (f) => (f === "enhanced" ? enhanced : f === "prompt" ? currentText : null),
      readBasis: () => "b-final",
      readPrompt: () => currentText,
      readRewriter: () => null,
      commitEnhanced: (nextMap) => {
        enhanced = nextMap
      },
      commitInlineDraft: () => {},
    }
    const client = {
      async rewritePromptStream(_proj, req, hooks) {
        calls.push(req)
        hooks.onDone({
          text: `Enhanced: ${req.prompt}`,
          prompt: `Enhanced: ${req.prompt}`,
          basis: "b-final",
          rewriter: "qwen4",
          rewriter_label: "Qwen-4",
          timing_ms: 88,
          profile: "sdxl",
          profile_label: "SDXL",
          warnings: [],
        })
      },
    }

    for (const text of ["red", "red f", "red fox", "red fox in snow"]) {
      currentText = text
      store.scheduleSpeculativeRewrite({
        projectId: "p1",
        nodeId: "n1",
        draftId: "d1",
        place: "prompt",
        modelKey: "sdxl/image",
        rewriterKey: "auto:qwen4",
        snapshotText: text,
        snapshotBasis: "b-final",
        debounceMs: 25,
        client,
        buildRequest: () => ({ prompt: text, tool: "sdxl/image" }),
        target,
      })
    }

    await sleep(60)
    assert.equal(calls.length, 1, "rapid typing coalesced into exactly 1 speculative call")
    assert.equal(calls[0].speculative, true)
    assert.equal(calls[0].prompt, "red fox in snow")
    assert.equal(enhanced["sdxl/image"]?.prompt, "Enhanced: red fox in snow")
    assert.equal(enhanced["sdxl/image"]?.active, undefined, "background prep keeps Original focused/active")
    assert.equal(store.getField("p1", "n1", "prompt", "d1")?.prepStatus, "ready")
  })

  it("discards stale-basis and reverse-order late speculative responses silently", async () => {
    const store = new RewriteStore()
    let currentText = "first draft"
    let currentBasis = "b1"
    let enhanced = {}
    const releases = []
    const target = {
      readValue: (f) => (f === "enhanced" ? enhanced : f === "prompt" ? currentText : null),
      readBasis: () => currentBasis,
      readPrompt: () => currentText,
      readRewriter: () => null,
      commitEnhanced: (nextMap) => {
        enhanced = nextMap
      },
      commitInlineDraft: () => {},
    }
    const client = {
      async rewritePromptStream(_proj, req, hooks) {
        await new Promise((resolve) => releases.push(() => resolve()))
        hooks.onDone({
          text: `Enhanced(${req.prompt})`,
          prompt: `Enhanced(${req.prompt})`,
          basis: req.prompt === "first draft" ? "b1" : "b2",
          profile: "sdxl",
          profile_label: "SDXL",
          warnings: [],
        })
      },
    }

    // Start speculative #1 for "first draft" / b1
    const p1 = store.startAccordionRewrite({
      projectId: "p1",
      nodeId: "n1",
      draftId: "d1",
      place: "prompt",
      modelKey: "sdxl/image",
      speculative: true,
      snapshotText: "first draft",
      snapshotBasis: "b1",
      client,
      request: { prompt: "first draft", speculative: true },
      target,
    })

    // User updates prompt & basis -> start speculative #2 for "second draft" / b2
    currentText = "second draft"
    currentBasis = "b2"
    const p2 = store.startAccordionRewrite({
      projectId: "p1",
      nodeId: "n1",
      draftId: "d1",
      place: "prompt",
      modelKey: "sdxl/image",
      speculative: true,
      snapshotText: "second draft",
      snapshotBasis: "b2",
      client,
      request: { prompt: "second draft", speculative: true },
      target,
    })

    // Reverse order: #2 finishes first, then #1 tries to finish late!
    releases[1]()
    await p2
    assert.equal(enhanced["sdxl/image"]?.prompt, "Enhanced(second draft)")
    releases[0]()
    await p1
    assert.equal(enhanced["sdxl/image"]?.prompt, "Enhanced(second draft)", "late #1 response MUST NOT overwrite #2")

    // Also test basis changed mid-flight (e.g. reference picture swapped) while prompt text stayed same:
    let releaseBasis
    const p3 = store.startAccordionRewrite({
      projectId: "p1",
      nodeId: "n1",
      draftId: "d1",
      place: "prompt",
      modelKey: "sdxl/image",
      speculative: true,
      snapshotText: "second draft",
      snapshotBasis: "b2",
      client: {
        async rewritePromptStream(_proj, _req, hooks) {
          await new Promise((r) => { releaseBasis = r })
          hooks.onDone({
            text: "Stale basis output",
            prompt: "Stale basis output",
            basis: "b2",
            profile: "sdxl",
            profile_label: "SDXL",
            warnings: [],
          })
        },
      },
      request: { prompt: "second draft", speculative: true },
      target,
    })
    currentBasis = "b3-new-ref"
    releaseBasis()
    await p3
    assert.equal(enhanced["sdxl/image"]?.prompt, "Enhanced(second draft)", "stale-basis response discarded silently")
    assert.equal(store.getField("p1", "n1", "prompt", "d1")?.prepStatus, "stale")
  })

  it("cancels mid-flight speculative prep on opt-out (Off) and detaches late results", async () => {
    const store = new RewriteStore()
    let rewriterVal = null
    let enhanced = {}
    let aborted = false
    let releaseLate
    const target = {
      readValue: (f) => (f === "enhanced" ? enhanced : f === "rewriter" ? rewriterVal : "fox in snow"),
      readBasis: () => "b1",
      readPrompt: () => "fox in snow",
      readRewriter: () => rewriterVal,
      commitEnhanced: (nextMap) => {
        enhanced = nextMap
      },
      commitInlineDraft: () => {},
    }

    const p = store.startAccordionRewrite({
      projectId: "p1",
      nodeId: "n1",
      draftId: "d1",
      place: "prompt",
      modelKey: "sdxl/image",
      speculative: true,
      snapshotText: "fox in snow",
      snapshotBasis: "b1",
      client: {
        async rewritePromptStream(_proj, _req, hooks) {
          hooks.signal?.addEventListener("abort", () => {
            aborted = true
          })
          await new Promise((r) => { releaseLate = r })
          // Even if a stream ignores abort and delivers a late onDone, it MUST be detached!
          hooks.onDone({
            text: "Late output after Off",
            prompt: "Late output after Off",
            basis: "b1",
            profile: "sdxl",
            profile_label: "SDXL",
            warnings: [],
          })
        },
      },
      request: { prompt: "fox in snow", speculative: true },
      target,
    })

    rewriterVal = "off"
    store.optOutDraft("p1", "n1", "d1")
    assert.equal(aborted, true, "opt-out immediately aborts in-flight speculative stream")
    releaseLate()
    await p
    assert.equal(enhanced["sdxl/image"], undefined, "late result after opt-out MUST NOT commit")
    assert.equal(store.getField("p1", "n1", "prompt", "d1")?.prepStatus, "canceled")
  })

  it("never overwrites a manual: true edit and preserves unrelated draft preparation across draft switches", async () => {
    const store = new RewriteStore()
    let enhancedD1 = { "sdxl/image": { prompt: "My hand-crafted prompt", active: true, basis: "b1", manual: true } }
    let enhancedD2 = {}

    // 1. Manual edit protection on d1
    await store.startAccordionRewrite({
      projectId: "p1",
      nodeId: "n1",
      draftId: "d1",
      place: "prompt",
      modelKey: "sdxl/image",
      speculative: true,
      snapshotText: "fox",
      snapshotBasis: "b1",
      client: {
        async rewritePromptStream(_proj, _req, hooks) {
          hooks.onDone({
            text: "Overwriting speculative prompt",
            prompt: "Overwriting speculative prompt",
            basis: "b1",
            profile: "sdxl",
            profile_label: "SDXL",
            warnings: [],
          })
        },
      },
      request: { prompt: "fox", speculative: true },
      target: {
        readValue: (f) => (f === "enhanced" ? enhancedD1 : "fox"),
        readBasis: () => "b1",
        readPrompt: () => "fox",
        readRewriter: () => null,
        commitEnhanced: (nextMap) => {
          enhancedD1 = nextMap
        },
        commitInlineDraft: () => {},
      },
    })
    assert.equal(enhancedD1["sdxl/image"].prompt, "My hand-crafted prompt", "manual: true entry is never overwritten")

    // 2. Draft 2's speculative prep runs independently while Draft 1 is touched/canceled
    store.scheduleSpeculativeRewrite({
      projectId: "p1",
      nodeId: "n1",
      draftId: "d2",
      place: "prompt",
      modelKey: "sdxl/image",
      rewriterKey: "auto:qwen4",
      snapshotText: "neon alley",
      snapshotBasis: "b2",
      debounceMs: 20,
      client: {
        async rewritePromptStream(_proj, _req, hooks) {
          hooks.onDone({
            text: "Rain-slicked neon alley at midnight",
            prompt: "Rain-slicked neon alley at midnight",
            basis: "b2",
            profile: "sdxl",
            profile_label: "SDXL",
            warnings: [],
          })
        },
      },
      buildRequest: () => ({ prompt: "neon alley", tool: "sdxl/image" }),
      target: {
        readValue: (f) => (f === "enhanced" ? enhancedD2 : "neon alley"),
        readBasis: () => "b2",
        readPrompt: () => "neon alley",
        readRewriter: () => null,
        commitEnhanced: (nextMap) => {
          enhancedD2 = nextMap
        },
        commitInlineDraft: () => {},
      },
    })
    // Canceling d1 MUST NOT affect d2's scheduled background preparation!
    store.cancelDraft("p1", "n1", "d1")
    await sleep(50)
    assert.equal(enhancedD2["sdxl/image"]?.prompt, "Rain-slicked neon alley at midnight")
    assert.equal(store.getField("p1", "n1", "prompt", "d2")?.prepStatus, "ready")
  })

  it("handles speculative_deferred quietly and promotes in-flight speculative prep on Render (plus no_enhance Render Original)", async () => {
    const renderCalls = []
    let cancelRenderCalls = 0
    const client = {
      async patchAsset() {
        return { etag: "e2", warnings: [] }
      },
      async render(_projectId, names, on, _once, also) {
        renderCalls.push({ names, on, also })
        return { run: 77 }
      },
      async cancelRender() {
        cancelRenderCalls += 1
        return { canceled: [] }
      },
    }
    const outbox = {
      add(action) {
        Promise.resolve()
          .then(() => action.send("k", new AbortController().signal))
          .then((r) => action.done?.(r))
      },
    }
    const canvas = new CanvasStore(client, outbox, "proj-spec", [], { machines: () => ["gpu-1"] })
    canvas.attach({ getNode: () => undefined, replaceNodes() {}, upsertNodes() {}, updateNode() {}, removeNodes() {} })
    canvas.applyCanvas({ hero: { x: 0, y: 0, w: 300 } }, 1)
    canvas.applyState({
      id: "proj-spec",
      key: "S",
      assets: [
        {
          name: "hero",
          standing: "missing",
          kind: "image",
          noun: "version",
          tool: "sdxl/image",
          versions: 0,
          status: "",
          fields: { prompt: "fox in snow", node_kind: "image" },
          chosen: [],
          basis: "b-spec",
          etag: "e1",
        },
      ],
      began: 1,
    })
    canvas.patchUi("hero", { here: true, hereWords: true })
    const draft1 = canvas.ensureDraftForLive("hero")
    const nodeId = canvas.idOf("hero")

    // Case 1: Speculative in-flight returns speculative_deferred after Render promoted it ->
    // Render MUST submit immediately to Calcifer (not canceled/failed!).
    let releaseDeferred
    const pDef = rewriteStore.startAccordionRewrite({
      projectId: "proj-spec",
      nodeId,
      draftId: draft1.id,
      place: "prompt",
      modelKey: "sdxl/image",
      speculative: true,
      snapshotText: "fox in snow",
      snapshotBasis: "b-spec",
      client: {
        async rewritePromptStream(_p, _r, hooks) {
          await new Promise((r) => { releaseDeferred = r })
          hooks.onError({ code: "speculative_deferred", message: "GPU busy" })
        },
      },
      request: { prompt: "fox in snow", speculative: true },
      target: {
        readValue: () => undefined,
        readBasis: () => "b-spec",
        readPrompt: () => "fox in snow",
        readRewriter: () => null,
        commitEnhanced() {},
        commitInlineDraft() {},
      },
    })

    // User presses Render while speculative is in flight -> promoted & queued!
    canvas.run("hero", { on: "gpu-1" })
    assert.equal(canvas.isPendingRenderAfterEnhance("hero", draft1.id), true)
    assert.equal(rewriteStore.getField("proj-spec", nodeId, "prompt", draft1.id)?.speculative, false)
    assert.equal(renderCalls.length, 0)

    // Speculative comes back deferred -> queued Render immediately launches to Calcifer preserving `on`!
    releaseDeferred()
    await pDef
    await sleep(30)
    assert.equal(rewriteStore.getField("proj-spec", nodeId, "prompt", draft1.id)?.prepStatus, "idle")
    assert.equal(renderCalls.length, 1)
    assert.deepEqual(renderCalls[0].on, ["gpu-1"])

    // Case 2: Explicit "Render Original" (`no_enhance: true`) forwards `no_enhance` and bypasses waiting.
    const draft2 = await canvas.newDraftTake("hero")
    canvas.run("hero", { no_enhance: true })
    await sleep(30)
    assert.equal(renderCalls.length, 2)
    assert.equal(renderCalls[1].also.no_enhance, true)

    // Case 3: cancelRender cancels BOTH queued render AND in-flight rewrite together.
    const draft3 = await canvas.newDraftTake("hero")
    let aborted3 = false
    let release3
    const p3 = rewriteStore.startAccordionRewrite({
      projectId: "proj-spec",
      nodeId,
      draftId: draft3.id,
      place: "prompt",
      modelKey: "sdxl/image",
      speculative: true,
      snapshotText: "fox in snow",
      snapshotBasis: "b-spec",
      client: {
        async rewritePromptStream(_p, _r, hooks) {
          hooks.signal?.addEventListener("abort", () => { aborted3 = true })
          await new Promise((r) => { release3 = r })
        },
      },
      request: { prompt: "fox in snow", speculative: true },
      target: {
        readValue: () => undefined,
        readBasis: () => "b-spec",
        readPrompt: () => "fox in snow",
        readRewriter: () => null,
        commitEnhanced() {},
        commitInlineDraft() {},
      },
    })
    canvas.run("hero")
    assert.equal(canvas.isPendingRenderAfterEnhance("hero", draft3.id), true)
    canvas.cancelRender("hero")
    assert.equal(canvas.isPendingRenderAfterEnhance("hero", draft3.id), false)
    assert.equal(aborted3, true)
    release3()
    await p3
    await sleep(20)
    assert.equal(cancelRenderCalls, 1)

    canvas.retire()
  })
})
