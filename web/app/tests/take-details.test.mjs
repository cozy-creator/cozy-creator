import assert from "node:assert/strict"
import { existsSync, readFileSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

import React from "react"
import { renderToStaticMarkup } from "react-dom/server"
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

const { extractEnhancedPrompt, extractTakeDetails } = await import("../src/canvas/takeDetailsData.ts")
const {
  TakeDetailsView,
  createTakeDetailsUiState,
  isLongOriginalPrompt,
  reduceTakeDetailsUiState,
  resolveTakeDetailsUiState,
} = await import("../src/canvas/TakeDetails.tsx")
const { takeNow } = await import("../src/canvas/TakeProgress.tsx")
const { stageParts } = await import("../src/panels/runs/words.ts")
const { SAID, viewState } = await import("../src/canvas/StateDot.tsx")

const TOOLS = new Map([
  [
    "_/minimax-h3-image/generate",
    {
      id: "_/minimax-h3-image/generate",
      package: "_/minimax-h3-image",
      package_title: "MiniMax H3 Image",
      function: "generate",
      release: "0.2.0",
      name: "image",
      label: "Generate",
      makes: "image",
      fields: [{ field: "prompt", type: "prompt", label: "Prompt" }],
    },
  ],
  [
    "_/qwen-image-2/image",
    {
      id: "_/qwen-image-2/image",
      package: "_/qwen-image-2",
      package_title: "Qwen Image 2",
      function: "image",
      release: "0.4.0",
      name: "image",
      label: "Image",
      makes: "image",
      fields: [{ field: "prompt", type: "prompt", label: "Prompt" }],
    },
  ],
])

describe("a take on its way says what it's doing (cr-586)", () => {
  const now = (stage, completed, total, unit) =>
    takeNow({ status: "running", machine: "local", progress: { stage, completed, total, unit, bytes_done: 0, bytes_total: 0 } })

  it("names a stage that counts something else than steps, with its own share", () => {
    assert.deepEqual(now("seedvr2 vae encode", 248, 992, "slices"), { phase: "Reading the original", share: 0.25 })
    assert.deepEqual(now("seedvr2 denoise", 0, 0), { phase: "Restoring the details", share: undefined })
    assert.deepEqual(now("matching colors", 31, 124, "frames"), { phase: "Matching the colors", share: 0.25 })
  })

  it("shows a loop's steps as rendering", () => {
    assert.deepEqual(now("denoising", 2, 8), { phase: "Rendering", share: 0.25 })
  })

  it("says that it's paused, and how far it had got (cl-1707)", () => {
    assert.deepEqual(now("paused", 4, 8), { phase: "Paused", share: 0.5 })
    assert.deepEqual(stageParts({ stage: "paused", completed: 4, total: 8, bytes_done: 0, bytes_total: 0 }), { words: "Paused,", count: "step 4 of 8" })
    const dot = (stage) => SAID[viewState({ asset: { standing: "making", rendering: 0.5 }, run: { machine: "local", progress: { stage } }, ui: {}, overlay: { kind: "none" }, render: { kind: "idle" } })]
    assert.deepEqual([dot("paused"), dot("denoising")], ["Paused", "Rendering"])
    // A workflow whose picture is paused has no count of its own (cl-1729).
    assert.deepEqual(now("paused", 0, 0), { phase: "Paused", share: undefined })
    assert.deepEqual(stageParts({ stage: "paused", completed: 0, total: 0, bytes_done: 0, bytes_total: 0 }), { words: "Paused" })
  })
})

describe("takeDetailsData enhanced prompt provenance (cl-1629)", () => {
  it("selects the matching model_key when multiple models exist in fields.enhanced", () => {
    const take = {
      number: 24,
      state: "done",
      origin: "generated",
      tool: "_/qwen-image-2/image@0.4.0",
      fields: {
        prompt: "Replace the fighter in <edit:scene> with <Hero>",
        enhanced: {
          "minimax-h3-image/generate": {
            prompt: "Picture 1 shows the arena; Subject 1 replaces the fighter.",
            active: true,
            rewriter: "official",
            rewriter_label: "MiniMax-H3-Image PE",
          },
          "qwen-image-2/image": {
            prompt: "Edit <image1> to replace the fighter with the person from <image2> and <image3>.",
            active: true,
            rewriter: "qwen4",
            rewriter_label: "Qwen-4",
          },
        },
      },
    }

    const details = extractTakeDetails(take, TOOLS)
    assert.ok(details)
    assert.equal(details.originalPrompt, "Replace the fighter in <edit:scene> with <Hero>")
    assert.deepEqual(details.enhancedPrompt, {
      text: "Edit <image1> to replace the fighter with the person from <image2> and <image3>.",
      rewriterLabel: "Qwen-4",
    })

    // Switching the take tool to MiniMax selects MiniMax's entry instead.
    const minimaxDetails = extractTakeDetails(
      { ...take, tool: "_/minimax-h3-image/generate@0.2.0" },
      TOOLS,
    )
    assert.deepEqual(minimaxDetails?.enhancedPrompt, {
      text: "Picture 1 shows the arena; Subject 1 replaces the fighter.",
      rewriterLabel: "MiniMax-H3-Image PE",
    })
  })

  it("never cross-contaminates across different models, checkpoints, or inactive (active: false) entries", () => {
    // 1. Different model with active: true MUST NOT leak onto minimax-h3-image/generate.
    const crossModel = extractTakeDetails(
      {
        number: 30,
        state: "done",
        origin: "generated",
        tool: "_/minimax-h3-image/generate@0.2.0",
        fields: {
          prompt: "A stormy lighthouse",
          enhanced: {
            "qwen-image-2/image": {
              prompt: "Qwen-only expanded prompt",
              active: true,
              rewriter: "qwen4",
              rewriter_label: "Qwen-4",
            },
          },
        },
      },
      TOOLS,
    )
    assert.ok(crossModel)
    assert.equal(crossModel.enhancedPrompt, null)

    // 2. active: false MUST be skipped even on an exact tool match.
    const inactiveEntry = extractTakeDetails(
      {
        number: 31,
        state: "done",
        origin: "generated",
        tool: "_/minimax-h3-image/generate",
        fields: {
          prompt: "A stormy lighthouse",
          enhanced: {
            "minimax-h3-image/generate": {
              prompt: "Disabled draft rewrite",
              active: false,
              rewriter: "qwen4",
            },
          },
        },
      },
      TOOLS,
    )
    assert.equal(inactiveEntry?.enhancedPrompt, null)

    // 3. Wrong checkpoint MUST NOT leak when the take explicitly ran on checkpoint v2.
    const wrongCheckpoint = extractTakeDetails(
      {
        number: 32,
        state: "done",
        origin: "generated",
        tool: "cozy/auto",
        routed: {
          tool: "_/minimax-h3-image/generate@0.2.0",
          checkpoint: "_/minimax-h3-v2@1.0",
          loras: [],
        },
        fields: {
          prompt: "Sunset skyline",
          enhanced: {
            "minimax-h3-image/generate@_/minimax-h3-v1": {
              prompt: "Old v1 enhanced prompt",
              active: true,
              rewriter: "qwen4",
            },
          },
        },
      },
      TOOLS,
    )
    assert.equal(wrongCheckpoint?.enhancedPrompt, null)
  })

  it("prefers matching checkpoint key for Auto-routed takes and strictly prefers exact tool key over @ckpt when no checkpoint is set", () => {
    const routedTake = {
      number: 12,
      state: "done",
      origin: "generated",
      tool: "cozy/auto",
      routed: {
        tool: "_/minimax-h3-image/generate@0.2.0",
        checkpoint: "_/minimax-h3-v2@1.0",
        loras: [],
      },
      fields: {
        prompt: "Sunset skyline",
        enhanced: {
          "minimax-h3-image/generate@_/minimax-h3-v1": {
            prompt: "Old v1 enhanced prompt",
            active: true,
            rewriter: "qwen4",
          },
          "minimax-h3-image/generate@_/minimax-h3-v2": {
            prompt: "Golden hour skyline with warm clouds and glass reflections.",
            active: true,
            rewriter: "qwen4",
          },
        },
      },
    }

    const details = extractTakeDetails(routedTake, TOOLS)
    assert.deepEqual(details?.enhancedPrompt, {
      text: "Golden hour skyline with warm clouds and glass reflections.",
      rewriterLabel: "Qwen-4",
    })

    // Without a checkpoint override, bare `<tool>` strictly beats `<tool>@<checkpoint>` even if `@ckpt` comes first.
    const defaultCkptDetails = extractTakeDetails(
      {
        number: 13,
        state: "done",
        origin: "generated",
        tool: "_/minimax-h3-image/generate",
        fields: {
          prompt: "Sunset skyline",
          enhanced: {
            "minimax-h3-image/generate@_/minimax-h3-v1": {
              prompt: "Checkpoint override prompt",
              active: true,
              rewriter: "qwen4",
            },
            "minimax-h3-image/generate": {
              prompt: "Exact default-tool enhanced prompt",
              active: true,
              rewriter: "official",
            },
          },
        },
      },
      TOOLS,
    )
    assert.deepEqual(defaultCkptDetails?.enhancedPrompt, {
      text: "Exact default-tool enhanced prompt",
      rewriterLabel: "Official",
    })
  })

  it("falls back to active or sole entry ONLY when take tool provenance is absent, and refuses ambiguous maps", () => {
    const activeFallback = extractTakeDetails({
      number: 1,
      state: "done",
      origin: "generated",
      fields: {
        prompt: "A fox",
        enhanced: {
          "other-a/gen": { prompt: "Legacy draft", rewriter: "qwen4" },
          "other-b/gen": { prompt: "Active expanded fox prompt", active: true, rewriter: "official" },
        },
      },
    })
    assert.deepEqual(activeFallback?.enhancedPrompt, {
      text: "Active expanded fox prompt",
      rewriterLabel: "Official",
    })

    const soleFallback = extractTakeDetails({
      number: 2,
      state: "done",
      origin: "generated",
      fields: {
        prompt: "A fox",
        enhanced: {
          "legacy/gen": { prompt: "Sole expanded fox prompt", rewriter: "acme/my-enhancer/enhance@1.0.0" },
        },
      },
    })
    assert.deepEqual(soleFallback?.enhancedPrompt, {
      text: "Sole expanded fox prompt",
      rewriterLabel: "acme/my-enhancer/enhance",
    })

    const ambiguous = extractTakeDetails({
      number: 3,
      state: "done",
      origin: "generated",
      fields: {
        prompt: "A fox",
        enhanced: {
          "a/gen": { prompt: "One" },
          "b/gen": { prompt: "Two" },
        },
      },
    })
    assert.equal(ambiguous?.enhancedPrompt, null)
  })

  it("omits enhancedPrompt when absent, malformed, empty, identical to originalPrompt, or opted out via rewriter=off", () => {
    const baseTake = { number: 5, state: "done", origin: "generated", tool: "_/qwen-image-2/image" }

    assert.equal(
      extractEnhancedPrompt(baseTake, { prompt: "Hello", enhanced: null }, baseTake.tool, "Hello"),
      null,
    )
    assert.equal(
      extractEnhancedPrompt(baseTake, { prompt: "Hello", enhanced: ["bad"] }, baseTake.tool, "Hello"),
      null,
    )
    assert.equal(
      extractEnhancedPrompt(
        baseTake,
        { prompt: "Hello", enhanced: { "qwen-image-2/image": { prompt: "   ", active: true } } },
        baseTake.tool,
        "Hello",
      ),
      null,
    )
    assert.equal(
      extractEnhancedPrompt(
        baseTake,
        {
          prompt: "  Same prompt  ",
          enhanced: { "qwen-image-2/image": { prompt: "Same prompt", active: true, rewriter: "qwen4" } },
        },
        baseTake.tool,
        "Same prompt",
      ),
      null,
    )
    assert.equal(
      extractEnhancedPrompt(
        baseTake,
        {
          prompt: "Short",
          rewriter: "off",
          enhanced: {
            "qwen-image-2/image": { prompt: "Stale expanded text", active: true, rewriter: "qwen4" },
          },
        },
        baseTake.tool,
        "Short",
      ),
      null,
    )
  })

  it("treats enhancedPrompt as displayable provenance even when other take fields are absent", () => {
    const details = extractTakeDetails({
      number: 1,
      state: "done",
      origin: "generated",
      fields: {
        enhanced: {
          "qwen-image-2/image": {
            prompt: "Detailed expanded scene description",
            active: true,
            rewriter: "qwen4",
          },
        },
      },
    })
    assert.ok(details)
    assert.equal(details.originalPrompt, null)
    assert.deepEqual(details.enhancedPrompt, {
      text: "Detailed expanded scene description",
      rewriterLabel: "Qwen-4",
    })
  })
})

describe("TakeDetailsView post-generation original + expandable enhanced prompt UI (cl-1629)", () => {
  const sampleDetails = {
    model: {
      toolLabel: "Qwen Image 2",
      toolId: "_/qwen-image-2/image",
      routedViaAuto: true,
      checkpoint: null,
      extraModels: [],
    },
    loras: [{ ref: "acme/film-grain@1", label: "acme / film-grain", strength: 0.7 }],
    originalPrompt: "A fox under Kyoto lanterns",
    enhancedPrompt: {
      text: "A solitary red fox pauses along a wet cobblestone Kyoto alley under warm amber paper lanterns.",
      rewriterLabel: "Qwen-4",
    },
    negativePrompt: "blurry, watermark",
    seed: "42",
    selectedReferences: [],
    omittedReferences: [],
    routed: {
      tool: "_/qwen-image-2/image",
      checkpoint: null,
      loras: [{ model: "acme/film-grain@1", strength: 0.7 }],
    },
    inferredParams: [],
  }

  function renderView(uiState, details = sampleDetails) {
    return renderToStaticMarkup(
      React.createElement(TakeDetailsView, {
        versionNumber: 7,
        details,
        isLoading: false,
        isPlaceholderData: false,
        isError: false,
        isImported: false,
        uiState,
        panelId: "take-panel",
        expandedPanelId: "expanded-panel",
        onToggle() {},
        onClose() {},
        onPinAutoSetup() {},
      }),
    )
  }

  it("shows Original prompt immediately with a collapsed-by-default Expanded prompt disclosure", () => {
    const scope = "fox:7"
    const collapsed = createTakeDetailsUiState(scope)
    const html = renderView(collapsed)

    assert.match(html, /data-take-details="true"/)
    assert.match(html, /data-detail-section="original-prompt"/)
    assert.match(html, /Original prompt/)
    assert.match(html, /A fox under Kyoto lanterns/)
    assert.match(html, /aria-label="Copy original prompt"/)
    assert.match(html, /data-expanded-prompt-toggle="true"/)
    assert.match(html, /Expanded prompt/)
    assert.match(html, /Qwen-4/)
    assert.match(html, /aria-expanded="false"[^>]*aria-controls="expanded-panel"/)
    // Full enhanced prompt panel must stay hidden until expanded.
    assert.doesNotMatch(html, /data-detail-section="enhanced-prompt"/)
    assert.doesNotMatch(html, /solitary red fox pauses/)
  })

  it("expands on toggle, swaps cleanly with Take details, and never resurrects state on v7 -> v8 -> v7 round-trip", () => {
    const scopeA = "fox:7"
    const scopeB = "fox:8"
    const expanded = reduceTakeDetailsUiState(createTakeDetailsUiState(scopeA), {
      type: "toggle",
      panel: "expanded",
      scope: scopeA,
    })
    assert.equal(expanded.panel, "expanded")

    const expandedHtml = renderView(expanded)
    assert.match(expandedHtml, /data-detail-section="enhanced-prompt"/)
    assert.match(expandedHtml, /A solitary red fox pauses along a wet cobblestone Kyoto alley/)
    assert.match(expandedHtml, /aria-label="Copy expanded prompt"/)
    assert.match(expandedHtml, /Qwen-4/)
    // Original prompt stays visible once (not duplicated).
    assert.equal(expandedHtml.match(/data-detail-section="original-prompt"/g)?.length, 1)

    // Opening Take details closes Expanded prompt and preserves Model / LoRA / Seed / Pin setup / Negative prompt without duplicating Original prompt.
    const detailsOpen = reduceTakeDetailsUiState(expanded, {
      type: "toggle",
      panel: "details",
      scope: scopeA,
    })
    assert.equal(detailsOpen.panel, "details")
    const detailsHtml = renderView(detailsOpen)
    assert.doesNotMatch(detailsHtml, /data-detail-section="enhanced-prompt"/)
    assert.match(detailsHtml, /Pin setup/)
    assert.match(detailsHtml, /data-detail-row="model"/)
    assert.match(detailsHtml, /data-detail-row="lora"/)
    assert.match(detailsHtml, /data-detail-row="seed"/)
    assert.match(detailsHtml, /data-detail-section="negative-prompt"/)
    assert.equal(detailsHtml.match(/data-detail-section="original-prompt"/g)?.length, 1)

    // Switching fox:7 (expanded) -> fox:8 -> fox:7 MUST stay collapsed and never resurrect fox:7's old state.
    const onTakeB = reduceTakeDetailsUiState(expanded, { type: "sync_scope", scope: scopeB })
    assert.deepEqual(onTakeB, {
      scope: scopeB,
      panel: null,
    })
    const backOnTakeA = reduceTakeDetailsUiState(onTakeB, { type: "sync_scope", scope: scopeA })
    assert.deepEqual(backOnTakeA, {
      scope: scopeA,
      panel: null,
    })
    assert.deepEqual(resolveTakeDetailsUiState(backOnTakeA, scopeA), {
      scope: scopeA,
      panel: null,
    })
    const roundTripHtml = renderView(backOnTakeA)
    assert.doesNotMatch(roundTripHtml, /data-detail-section="enhanced-prompt"/)
  })

  it("omits Expanded prompt toggle when enhancedPrompt is null, handles 110+ char truncation, and opens one panel at a time", () => {
    const mediumLongOriginal = "A".repeat(120)
    assert.equal(isLongOriginalPrompt(mediumLongOriginal), true)
    assert.equal(isLongOriginalPrompt("Short prompt"), false)

    const scope = "fox:9"
    const html = renderView(createTakeDetailsUiState(scope), {
      ...sampleDetails,
      originalPrompt: mediumLongOriginal,
      enhancedPrompt: null,
    })
    assert.match(html, /data-detail-section="original-prompt"/)
    assert.match(html, /Show more/)
    assert.doesNotMatch(html, /data-expanded-prompt-toggle/)

    const expandedOriginal = reduceTakeDetailsUiState(createTakeDetailsUiState(scope), {
      type: "toggle",
      panel: "original",
      scope,
    })
    assert.equal(expandedOriginal.panel, "original")
    const expandedOriginalHtml = renderView(expandedOriginal, {
      ...sampleDetails,
      originalPrompt: mediumLongOriginal,
      enhancedPrompt: null,
    })
    assert.match(expandedOriginalHtml, /Show less/)
    assert.match(expandedOriginalHtml, /data-detail-section="whole-prompt"/)

    // One panel at a time.
    const openedDetails = reduceTakeDetailsUiState(expandedOriginal, {
      type: "toggle",
      panel: "details",
      scope,
    })
    assert.equal(openedDetails.panel, "details")
  })

  it("extracts and renders read-only inferred_params chips in Expanded prompt and Take details (cl-1844)", () => {
    const videoTools = new Map([
      [
        "_/minimax-h3/generate",
        {
          id: "_/minimax-h3/generate",
          package: "_/minimax-h3",
          package_title: "MiniMax H3",
          function: "generate",
          release: "0.3.0",
          name: "shot",
          label: "Generate",
          makes: "video",
          fields: [
            { field: "prompt", type: "prompt", label: "Prompt" },
            { field: "duration_s", type: "number", label: "Duration", hidden: true, default: 5 },
            { field: "generate_audio", type: "toggle", label: "Generate audio", hidden: true, default: true },
            { field: "hear_source_audio", type: "toggle", label: "Hear source audio", hidden: true, default: false },
          ],
        },
      ],
    ])
    const extracted = extractTakeDetails(
      {
        number: 3,
        state: "done",
        origin: "generated",
        tool: "_/minimax-h3/generate",
        inferred_params: {
          duration_s: 10,
          generate_audio: false,
          hear_source_audio: true,
        },
        fields: {
          prompt: "Dancer syncing to <Audio 1>",
          enhanced: {
            "minimax-h3/generate": {
              prompt: "[Shot 1] At 00:00.000, dancer moves in rhythm with <Audio 1>.",
              active: true,
              rewriter: "qwen4",
              rewriter_label: "Qwen-4",
            },
          },
        },
      },
      videoTools,
    )
    assert.ok(extracted)
    assert.deepEqual(
      extracted.inferredParams.map((chip) => chip.label),
      ["10 s", "Audio off", "Source audio"],
    )

    const scope = "shot:3"
    const expanded = reduceTakeDetailsUiState(createTakeDetailsUiState(scope), {
      type: "toggle",
      panel: "expanded",
      scope,
    })
    const expandedHtml = renderView(expanded, extracted)
    assert.match(expandedHtml, /data-inferred-params="true"/)
    assert.match(expandedHtml, />10 s</)
    assert.match(expandedHtml, />Audio off</)
    assert.match(expandedHtml, />Source audio</)
    assert.doesNotMatch(expandedHtml, /<input|<select/)

    const detailsOpen = reduceTakeDetailsUiState(createTakeDetailsUiState(scope), {
      type: "toggle",
      panel: "details",
      scope,
    })
    const detailsHtml = renderView(detailsOpen, extracted)
    assert.match(detailsHtml, /data-detail-row="inferred-params"/)
    assert.match(detailsHtml, />10 s</)
    assert.match(detailsHtml, />Audio off</)
    assert.match(detailsHtml, />Source audio</)
    assert.doesNotMatch(detailsHtml, /<input|<select/)
  })

  it("extracts and renders selected/omitted reference provenance on takes (cl-1851)", () => {
    const details = extractTakeDetails(
      {
        number: 41,
        state: "done",
        origin: "generated",
        tool: "_/qwen-image-2/image@0.4.0",
        selected_references: ["ashlyn.body"],
        omitted_references: ["ashlyn.face"],
        fields: {
          prompt: "Rear view of <Ashlyn> walking on a beach",
        },
      },
      TOOLS,
    )
    assert.ok(details)
    assert.deepEqual(details.selectedReferences, ["ashlyn.body"])
    assert.deepEqual(details.omittedReferences, ["ashlyn.face"])

    // Fallback to matched active fields.enhanced entry when top-level take fields are absent.
    const fallback = extractTakeDetails(
      {
        number: 42,
        state: "done",
        origin: "generated",
        tool: "_/qwen-image-2/image@0.4.0",
        fields: {
          prompt: "Solo ocean wave without <Ashlyn>",
          enhanced: {
            "qwen-image-2/image": {
              prompt: "Turquoise ocean wave crashing at sunset.",
              active: true,
              rewriter: "qwen4",
              selected_references: [],
              omitted_references: ["ashlyn.body", "ashlyn.face"],
            },
          },
        },
      },
      TOOLS,
    )
    assert.deepEqual(fallback?.selectedReferences, [])
    assert.deepEqual(fallback?.omittedReferences, ["ashlyn.body", "ashlyn.face"])

    const detailsOpen = reduceTakeDetailsUiState(createTakeDetailsUiState("shot:41"), {
      type: "toggle",
      panel: "details",
      scope: "shot:41",
    })
    const html = renderView(detailsOpen, details)
    assert.match(html, /data-detail-row="references"/)
    assert.match(html, /Used: ashlyn\.body/)
    assert.match(html, /Skipped: ashlyn\.face/)

    const noneUsedHtml = renderView(detailsOpen, fallback)
    assert.match(noneUsedHtml, /Used: none/)
    assert.match(noneUsedHtml, /Skipped: ashlyn\.body, ashlyn\.face/)
  })
})
