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
    if (url.endsWith(".tsx") || (url.endsWith(".ts") && !url.includes("/node_modules/"))) {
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

const { canHaveTakeDetails, extractTakeDetails, formatModelRefLabel } = await import("../src/canvas/takeDetailsData.ts")
const { clampedSelectionPoint, dragScrollVelocity, wheelDeltaPx } = await import("../src/canvas/dragSelectScroll.ts")
const { collectFocusReferences } = await import("../src/canvas/referenceColumn.ts")

const SAMPLE_TOOLS = new Map([
  [
    "cozy/p-h3-image@0.29.0",
    {
      id: "cozy/p-h3-image@0.29.0",
      package: "cozy/p-h3-image",
      package_title: "P-H3-Image",
      function: "cozy/p-h3-image",
      release: "0.29.0",
      name: "generate",
      label: "P-H3-Image",
      makes: "image",
      fields: [{ field: "prompt", type: "prompt", label: "Prompt" }],
      models: [{ slot: "checkpoint", kind: "base", default: "cozy/p-h3-base@1.0" }],
      native_rewriter: { id: "h3_upsampler", label: "H3 Prompt Upsampler" },
    },
  ],
  [
    "cozy/sdxl@1.0.0",
    {
      id: "cozy/sdxl@1.0.0",
      package: "cozy/sdxl",
      package_title: "SDXL",
      function: "cozy/sdxl",
      release: "1.0.0",
      name: "generate",
      label: "SDXL",
      makes: "image",
      fields: [
        { field: "prompt", type: "words", label: "Prompt" },
        { field: "negative_prompt", type: "words", label: "Negative prompt" },
      ],
      models: [{ slot: "checkpoint", kind: "base", default: "cozy/sdxl-base@1.0" }],
    },
  ],
])

describe("canHaveTakeDetails", () => {
  it("hides inspector for pure imported images with no tool and no run", () => {
    assert.equal(
      canHaveTakeDetails(
        { tool: undefined, timeline: undefined, prefixes: [{ number: 1, prefix: "a", run: null }] },
        1,
      ),
      false,
    )
  })

  it("shows inspector for generated takes, failed takes, or assets with a tool", () => {
    assert.equal(
      canHaveTakeDetails(
        { tool: "cozy/p-h3-image", timeline: undefined, prefixes: [{ number: 1, prefix: "a", run: 12 }] },
        1,
      ),
      true,
    )
    assert.equal(
      canHaveTakeDetails(
        { tool: undefined, timeline: undefined, prefixes: [{ number: 2, prefix: "b", run: 99 }] },
        2,
      ),
      true,
    )
    assert.equal(
      canHaveTakeDetails(
        {
          tool: undefined,
          timeline: undefined,
          prefixes: [{ number: 3, prefix: "c", failure: { kind: "internal", code: "err", message: "boom" } }],
        },
        3,
      ),
      true,
    )
  })

  it("hides inspector for timeline edits or missing version number", () => {
    assert.equal(
      canHaveTakeDetails(
        { tool: "cozy/edit", timeline: { tracks: [] }, prefixes: [{ number: 1, prefix: "a", run: 1 }] },
        1,
      ),
      false,
    )
    assert.equal(
      canHaveTakeDetails(
        { tool: "cozy/p-h3-image", timeline: undefined, prefixes: [{ number: 1, prefix: "a", run: 1 }] },
        undefined,
      ),
      false,
    )
  })
})

describe("extractTakeDetails", () => {
  it("returns null for imported takes", () => {
    const details = extractTakeDetails(
      {
        number: 1,
        state: "done",
        origin: "imported",
        fields: { prompt: "should not appear" },
      },
      SAMPLE_TOOLS,
    )
    assert.equal(details, null)
  })

  it("extracts model and original prompt while omitting auto-generated take.seed and inactive enhanced", () => {
    const details = extractTakeDetails(
      {
        number: 4,
        state: "done",
        origin: "generated",
        tool: "cozy/p-h3-image@0.29.0",
        // Auto-generated random seed from Calcifer — MUST NOT be displayed when fields.seed is unset!
        seed: 987654321,
        fields: {
          prompt: "A red fox sitting in fresh snow at dusk",
          models: {
            checkpoint: { ref: "cozy/p-h3-base@1.0" },
          },
          enhanced: {
            "cozy/p-h3-image": {
              prompt: "Draft enhanced prompt that was NOT active when rendered",
              active: false,
            },
          },
        },
      },
      SAMPLE_TOOLS,
    )
    assert.ok(details)
    assert.equal(details.model?.toolLabel, "P-H3-Image")
    assert.equal(details.model?.routedViaAuto, false)
    assert.equal(details.model?.checkpoint, null)
    assert.deepEqual(details.loras, [])
    assert.equal(details.originalPrompt, "A red fox sitting in fresh snow at dusk")
    assert.equal(details.enhancedPrompt, null)
    assert.equal(details.seed, null)
  })

  it("shows client-specified seed from fields.seed and active enhanced prompt with rewriter label", () => {
    const details = extractTakeDetails(
      {
        number: 5,
        state: "done",
        origin: "generated",
        tool: "cozy/p-h3-image@0.29.0",
        fields: {
          prompt: "cozy cabin in pine woods",
          seed: 4201337,
          rewriter: "h3_upsampler",
          enhanced: {
            "cozy/p-h3-image": {
              prompt: "Warm timber cabin nestled among snow-dusted pine trees under amber twilight",
              negative_prompt: "blurry, watermark",
              active: true,
            },
            "cozy/sdxl": {
              prompt: "Different model prompt",
              active: true,
            },
          },
        },
      },
      SAMPLE_TOOLS,
    )
    assert.ok(details)
    assert.equal(details.seed, "4201337")
    assert.equal(details.originalPrompt, "cozy cabin in pine woods")
    assert.deepEqual(details.enhancedPrompt, {
      prompt: "Warm timber cabin nestled among snow-dusted pine trees under amber twilight",
      negativePrompt: "blurry, watermark",
      label: "H3 Prompt Upsampler",
    })
  })

  it("extracts non-default checkpoint and LoRAs from models slots and top-level lora field", () => {
    const details = extractTakeDetails(
      {
        number: 2,
        state: "done",
        origin: "generated",
        tool: "cozy/sdxl@1.0.0",
        fields: {
          prompt: "studio portrait",
          models: {
            checkpoint: {
              ref: "community/juggernaut-xl@9.0",
              lora: [
                { ref: "alice/cinematic-lighting@1.0", strength: 0.75 },
                { ref: "bob/film-grain@2.0" },
              ],
            },
          },
          lora: [
            { ref: "alice/cinematic-lighting@1.0" },
            { ref: "carol/sharp-eyes@1.0", strength: 0.5 },
          ],
        },
      },
      SAMPLE_TOOLS,
    )
    assert.ok(details)
    assert.equal(details.model?.toolLabel, "SDXL")
    assert.deepEqual(details.model?.checkpoint, {
      ref: "community/juggernaut-xl@9.0",
      label: "community / juggernaut-xl",
    })
    assert.deepEqual(details.loras, [
      { ref: "alice/cinematic-lighting@1.0", label: "alice / cinematic-lighting", strength: 0.75 },
      { ref: "bob/film-grain@2.0", label: "bob / film-grain" },
      { ref: "carol/sharp-eyes@1.0", label: "carol / sharp-eyes", strength: 0.5 },
    ])
  })

  it("extracts Auto-routed tool, checkpoint, LoRAs, and compiled prompt", () => {
    const details = extractTakeDetails(
      {
        number: 7,
        state: "done",
        origin: "generated",
        tool: "cozy/auto",
        routed: {
          router_model: "cozy/qwen4-router@1.0",
          tool: "cozy/p-h3-image",
          checkpoint: "community/custom-base@1.2",
          loras: [{ model: "studio/painterly@1.0", strength: 0.85 }],
          prompt: "Oil painting of a lighthouse battered by Atlantic waves, dramatic chiaroscuro",
          negative_prompt: "photorealistic",
        },
        fields: {
          prompt: "lighthouse in a storm",
          seed: 77,
        },
      },
      SAMPLE_TOOLS,
    )
    assert.ok(details)
    assert.equal(details.model?.toolLabel, "P-H3-Image")
    assert.equal(details.model?.routedViaAuto, true)
    assert.equal(details.model?.checkpoint?.label, "community / custom-base")
    assert.deepEqual(details.loras, [
      { ref: "studio/painterly@1.0", label: "studio / painterly", strength: 0.85 },
    ])
    assert.equal(details.originalPrompt, "lighthouse in a storm")
    assert.deepEqual(details.enhancedPrompt, {
      prompt: "Oil painting of a lighthouse battered by Atlantic waves, dramatic chiaroscuro",
      negativePrompt: "photorealistic",
      label: "qwen4-router",
    })
    assert.equal(details.seed, "77")
  })

  it("formats multi-beat video prompts cleanly", () => {
    const details = extractTakeDetails(
      {
        number: 1,
        state: "done",
        origin: "generated",
        tool: "cozy/minimax-h3",
        fields: {
          beats: [
            { description: "Wide shot of a misty mountain ridge at sunrise." },
            { description: "Camera pushes in toward an eagle taking flight." },
          ],
        },
      },
      SAMPLE_TOOLS,
    )
    assert.ok(details)
    assert.equal(
      details.originalPrompt,
      "Beat 1: Wide shot of a misty mountain ridge at sunrise.\nBeat 2: Camera pushes in toward an eagle taking flight.",
    )
  })

  it("formats model refs cleanly", () => {
    assert.equal(formatModelRefLabel("_/flux-dev@1.0"), "flux-dev")
    assert.equal(formatModelRefLabel("org/my-lora@2.3"), "org / my-lora")
  })
})

describe("dragSelectScroll helpers", () => {
  it("computes smooth velocity inside edge bands and faster outside", () => {
    // Container top=100, bottom=300, edgeBand=24
    assert.equal(dragScrollVelocity(200, 100, 300), 0)
    assert.equal(dragScrollVelocity(124, 100, 300), 0)
    assert.equal(dragScrollVelocity(276, 100, 300), 0)

    const insideBottom = dragScrollVelocity(290, 100, 300)
    const outsideBottom = dragScrollVelocity(320, 100, 300)
    assert.ok(insideBottom > 0 && insideBottom < 160)
    assert.ok(outsideBottom > 180 && outsideBottom > insideBottom)

    const insideTop = dragScrollVelocity(110, 100, 300)
    const outsideTop = dragScrollVelocity(80, 100, 300)
    assert.ok(insideTop < 0 && insideTop > -160)
    assert.ok(outsideTop < -180 && outsideTop < insideTop)

    // Speed is capped even far outside the viewport.
    assert.equal(dragScrollVelocity(5000, 100, 300), 960)
    assert.equal(dragScrollVelocity(-5000, 100, 300), -960)
  })

  it("clamps selection sampling point while scrollable, and releases at boundaries", () => {
    const rect = { top: 100, bottom: 300, left: 50, right: 450 }
    // Dragging below bottom while scrollTop < maxScrollTop -> clamped to visible bottom edge.
    const mid = clampedSelectionPoint(180, 340, rect, rect, 40, 200)
    assert.deepEqual(mid, { x: 180, y: 298 })

    // Once scrolled all the way to the bottom -> raw Y passes through so placeIn selects end.
    const atBottom = clampedSelectionPoint(180, 340, rect, rect, 200, 200)
    assert.deepEqual(atBottom, { x: 180, y: 340 })

    // Dragging above top while scrollTop > 0 -> clamped to visible top edge.
    const scrollingUp = clampedSelectionPoint(180, 60, rect, rect, 40, 200)
    assert.deepEqual(scrollingUp, { x: 180, y: 102 })

    // At scrollTop === 0 -> raw Y passes through so placeIn selects start.
    const atTop = clampedSelectionPoint(180, 60, rect, rect, 0, 200)
    assert.deepEqual(atTop, { x: 180, y: 60 })
  })

  it("normalizes wheel deltas across pixel, line, and page modes", () => {
    assert.equal(wheelDeltaPx({ deltaY: 120, deltaMode: 0 }, 240), 120)
    assert.equal(wheelDeltaPx({ deltaY: 3, deltaMode: 1 }, 240), 60)
    assert.equal(wheelDeltaPx({ deltaY: -1, deltaMode: 2 }, 240), -240)
  })
})

describe("collectFocusReferences (take-scoped vs draft-scoped, cl-1411)", () => {
  function makeMockStore(liveFields, assetsByName) {
    return {
      valueOf(_name, field) {
        return liveFields[field]
      },
      toolFieldsOf() {
        return [{ field: "prompt", type: "prompt", label: "Prompt" }]
      },
      mentionOf(mention) {
        const clean = mention.replace(/^(?:edit|ref|slot:[^:]+):/i, "").split(".")[0]
        return assetsByName[clean] ? { name: clean } : null
      },
      get(targetName) {
        return assetsByName[targetName]
      },
      fileOf(mention) {
        const clean = mention.replace(/^(?:edit|ref|slot:[^:]+):/i, "").split(".")[0]
        const rec = assetsByName[clean]
        return rec?.asset?.sha256 ? { field: rec.asset.kind, sha256: rec.asset.sha256, width: 512, height: 512 } : null
      },
      kindOf(mention) {
        const clean = mention.replace(/^(?:edit|ref|slot:[^:]+):/i, "").split(".")[0]
        return assetsByName[clean]?.asset?.kind
      },
    }
  }

  const assets = {
    hero_shot: {
      localName: "hero_shot",
      asset: { name: "hero_shot", kind: "image", tool: "cozy/p-h3-image@0.29.0", fields: {} },
      overlay: { kind: "idle" },
      ui: {},
    },
    target: {
      localName: "target",
      asset: { name: "target", kind: "image", sha256: "sha256:1111" },
      overlay: { kind: "idle" },
      ui: {},
    },
    ref1: {
      localName: "ref1",
      asset: { name: "ref1", kind: "image", sha256: "sha256:2222" },
      overlay: { kind: "idle" },
      ui: {},
    },
    ref2: {
      localName: "ref2",
      asset: { name: "ref2", kind: "image", sha256: "sha256:3333" },
      overlay: { kind: "idle" },
      ui: {},
    },
  }

  it("shows v1's <edit:target> (Edit badge, first) + <ref1> even when live draft references <ref2>", () => {
    const store = makeMockStore({ prompt: "Draft using <edit:target> and <ref2>" }, assets)
    const refs = collectFocusReferences(store, "hero_shot", assets.hero_shot, SAMPLE_TOOLS, {
      origin: "generated",
      tool: "cozy/p-h3-image@0.29.0",
      fields: { prompt: "Take 1 using <ref1> to restyle <edit:target>" },
      includeEditTargets: true,
    })
    assert.deepEqual(
      refs.map((r) => ({ name: r.targetName, role: r.role, roleLabel: r.roleLabel, isEdit: Boolean(r.isEditTarget) })),
      [
        { name: "target", role: "edit", roleLabel: "Edit", isEdit: true },
        { name: "ref1", role: "reference", roleLabel: undefined, isEdit: false },
      ],
    )
  })

  it("shows ONLY v2's references (<ref2>) when viewing v2", () => {
    const store = makeMockStore({ prompt: "Draft using <ref1>" }, assets)
    const refs = collectFocusReferences(store, "hero_shot", assets.hero_shot, SAMPLE_TOOLS, {
      origin: "generated",
      tool: "cozy/p-h3-image@0.29.0",
      fields: { prompt: "Take 2 inspired by <ref2>" },
      includeEditTargets: true,
    })
    assert.deepEqual(
      refs.map((r) => r.targetName),
      ["ref2"],
    )
  })

  it("returns empty array when take snapshot is pending or imported (never leaks stale draft refs)", () => {
    const store = makeMockStore({ prompt: "Draft using <ref1>" }, assets)
    assert.deepEqual(
      collectFocusReferences(store, "hero_shot", assets.hero_shot, SAMPLE_TOOLS, { pending: true }),
      [],
    )
    assert.deepEqual(
      collectFocusReferences(store, "hero_shot", assets.hero_shot, SAMPLE_TOOLS, {
        origin: "imported",
        fields: { prompt: "<ref1>" },
        includeEditTargets: true,
      }),
      [],
    )
  })

  it("in draft mode (no takeOverride), uses live draft references and excludes <edit:...>", () => {
    const store = makeMockStore({ prompt: "Draft editing <edit:target> with <ref2>" }, assets)
    const refs = collectFocusReferences(store, "hero_shot", assets.hero_shot, SAMPLE_TOOLS)
    assert.deepEqual(
      refs.map((r) => r.targetName),
      ["ref2"],
    )
  })
})
