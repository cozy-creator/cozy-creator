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

const { findAutoTool, lookupTool, resolvePrimaryModelSlot, toolMapKey } = await import("../src/canvas/autoRoute.ts")
const { isFieldRelevant, matchesVisibleWhen } = await import("../src/canvas/fieldOptions.ts")
const { modelSwitcherOptions, operationOf, paletteEntries, toolFitsNode } = await import("../src/canvas/palette.ts")
const { clientWords, operationName, runName } = await import("../src/panels/machines/activity.ts")
const { workWords } = await import("../src/panels/runs/words.ts")

function sampleTool(overrides = {}) {
  return {
    id: "acme/synth/make",
    package: "acme/synth",
    function: "make",
    release: "1.0.0",
    name: "synth_1",
    label: "Make",
    package_title: "Acme Synth",
    makes: "image",
    fields: [{ field: "prompt", type: "prompt", label: "Prompt", required: true }],
    models: [],
    ...overrides,
  }
}

describe("manifest-driven palette, auto lookup, visibility predicates, and display_label", () => {
  it("routes palette categories and hidden_in_palette purely from manifest hints including audio", () => {
    const audioTool = sampleTool({
      id: "acme/music/compose",
      package: "acme/music",
      function: "compose",
      label: "Compose",
      package_title: "Acme Music",
      makes: "audio",
      category: "audio",
    })
    const hiddenUtility = sampleTool({
      id: "acme/internal/helper",
      package: "acme/internal",
      function: "helper",
      makes: "image",
      hidden_in_palette: true,
    })
    const customUpscaler = sampleTool({
      id: "acme/sharp/enhance",
      package: "acme/sharp",
      function: "enhance",
      makes: "image",
      role: "upscale",
      category: "upscale_image",
    })

    assert.equal(operationOf(audioTool), "audio")
    assert.equal(operationOf(hiddenUtility), null)
    assert.equal(toolFitsNode(hiddenUtility, { kind: "image" }), false)
    assert.equal(operationOf(customUpscaler), "upscale_image")

    // Audio group appears automatically when an audio tool is installed and stays omitted otherwise.
    assert.equal(paletteEntries([customUpscaler]).some((entry) => entry.key === "audio"), false)
    const withAudio = paletteEntries([customUpscaler, audioTool])
    const audioGroup = withAudio.find((entry) => entry.key === "audio")
    assert.ok(audioGroup)
    assert.equal(audioGroup.variants.length, 1)
    assert.equal(audioGroup.variants[0].id, "acme/music/compose")
  })

  it("lists a tool that makes text by its own name, and never one that isn't offered", () => {
    const text = (name, overrides) => sampleTool({ id: `acme/${name}`, package: "acme", function: name, label: name, package_title: `Acme ${name}`, makes: "text", ...overrides })
    const chat = text("Chat", { category: "chat", fields: [{ field: "messages", type: "json", label: "Messages", role: "chat_history" }] })
    const caption = text("Caption", { category: "text_tool", hidden_in_palette: true })
    // Its package's title says nothing of what it does.
    const haiku = text("Haiku", { category: "text_tool", package_title: "My VLM" })
    const rhyme = text("Rhyme", { package_title: "My VLM" })
    const entry = (tools) => paletteEntries(tools).find(({ key }) => key === "text_tool")
    assert.equal(entry([chat, caption]), undefined)
    assert.equal(entry([chat, caption, haiku]).label, "My VLM · Haiku")
    assert.deepEqual([entry([haiku, rhyme]).label, ...entry([haiku, rhyme]).labels.values()], ["Text Tools", "My VLM · Haiku", "My VLM · Rhyme"])
    // A box that holds one already can change to another, not back.
    assert.deepEqual(modelSwitcherOptions({ kind: "text", tool: caption.id }, [chat, caption, haiku]).map(({ label }) => label), ["Acme Chat", "My VLM · Haiku"])
  })

  it("looks up unified Calcifer cozy/auto descriptor per kind and falls back safely offline or on older Calcifer", () => {
    const unifiedAuto = sampleTool({
      id: "cozy/auto",
      package: "cozy",
      function: "auto",
      label: "Auto",
      package_title: "Cozy",
      makes: "image",
      hidden_in_palette: true,
      fields: [
        { field: "prompt", type: "prompt", label: "Prompt", required: true },
        { field: "aspect_ratio", type: "shape", label: "Aspect ratio", auto: true },
        { field: "megapixels", type: "number", label: "Megapixels", promoted: true },
        { field: "duration", type: "number", label: "Duration", max: 120 },
      ],
      kind_fields: {
        image: [
          { field: "prompt", type: "prompt", label: "Prompt", required: true },
          { field: "aspect_ratio", type: "shape", label: "Aspect ratio", auto: true },
          { field: "megapixels", type: "number", label: "Megapixels", promoted: true },
        ],
        video: [
          { field: "prompt", type: "prompt", label: "Prompt", required: true },
          { field: "aspect_ratio", type: "shape", label: "Aspect ratio", auto: true },
          { field: "duration", type: "number", label: "Duration", max: 20 },
        ],
        audio: [
          { field: "prompt", type: "prompt", label: "Prompt", required: true },
          { field: "duration", type: "number", label: "Duration", max: 120 },
        ],
      },
    })
    const videoGen = sampleTool({
      id: "acme/vid/generate",
      package: "acme/vid",
      function: "generate",
      makes: "video",
      category: "video",
    })

    const map = new Map([
      [toolMapKey(unifiedAuto), unifiedAuto],
      [toolMapKey(videoGen), videoGen],
    ])
    assert.equal(findAutoTool(map, "image").makes, "image")
    assert.equal(findAutoTool(map, "image").fields.some((f) => f.field === "megapixels"), true)
    assert.equal(findAutoTool(map, "video").makes, "video")
    assert.equal(findAutoTool(map, "video").fields.some((f) => f.field === "duration" && f.max === 20), true)
    assert.equal(findAutoTool(map, "video").fields.some((f) => f.field === "megapixels"), false)
    assert.equal(lookupTool(map, "cozy/auto", "audio")?.makes, "audio")
    assert.equal(lookupTool(map, "cozy/auto", "audio")?.fields.some((f) => f.field === "duration" && f.max === 120), true)
    assert.equal(lookupTool(map, "cozy/auto", "audio")?.fields.some((f) => f.field === "aspect_ratio"), false)

    const options = modelSwitcherOptions({ kind: "video", tool: "cozy/auto", timeline: null }, map)
    assert.equal(options[0].isAuto, true)
    assert.equal(options[0].tool.makes, "video")
    assert.equal(options[1].id, "acme/vid/generate")

    // Loading/offline empty tools map still keeps Auto in modelSwitcherOptions and per-kind fields intact.
    const emptyMap = new Map()
    const offlineOptions = modelSwitcherOptions({ kind: "video", tool: "cozy/auto", timeline: null }, emptyMap)
    assert.equal(offlineOptions.length, 1)
    assert.equal(offlineOptions[0].isAuto, true)
    assert.equal(offlineOptions[0].tool.makes, "video")
    assert.equal(offlineOptions[0].tool.fields.some((f) => f.field === "duration"), true)
    assert.equal(offlineOptions[0].tool.fields.some((f) => f.field === "megapixels"), false)

    // Older Calcifer returning only an image-only `cozy/auto` without `kind_fields` never serves
    // image fields (`megapixels`, no `duration`) to video or audio nodes.
    const legacyImageAuto = sampleTool({
      id: "cozy/auto",
      package: "cozy",
      function: "auto",
      label: "Auto",
      package_title: "Cozy",
      makes: "image",
      hidden_in_palette: true,
      fields: [{ field: "megapixels", type: "number", label: "Megapixels" }],
    })
    const legacyMap = new Map([["cozy/auto", legacyImageAuto]])
    const legacyVideo = findAutoTool(legacyMap, "video")
    assert.equal(legacyVideo.makes, "video")
    assert.equal(legacyVideo.fields.some((f) => f.field === "duration"), true)
    assert.equal(legacyVideo.fields.some((f) => f.field === "megapixels"), false)
    const legacyAudio = findAutoTool(legacyMap, "audio")
    assert.equal(legacyAudio.makes, "audio")
    assert.equal(legacyAudio.fields.some((f) => f.field === "duration"), true)
    assert.equal(legacyAudio.fields.some((f) => f.field === "aspect_ratio"), false)
  })

  it("prefers declared slot.primary and evaluates full visible_when predicates", () => {
    const customTool = sampleTool({
      models: [
        { slot: "text_encoder", default: "org/te" },
        { slot: "backbone", default: "org/backbone", primary: true },
      ],
    })
    assert.equal(resolvePrimaryModelSlot(customTool), "backbone")

    assert.equal(matchesVisibleWhen("!has_image_refs", { hasImageRefs: false }), true)
    assert.equal(matchesVisibleWhen("!has_image_refs", { hasImageRefs: true }), false)
    assert.equal(matchesVisibleWhen("has_image_refs", { hasImageRefs: true }), true)
    assert.equal(matchesVisibleWhen("has_edit_ref", { hasEditRef: true }), true)
    assert.equal(matchesVisibleWhen("has_edit_ref", { hasEditRef: false }), false)
    assert.equal(matchesVisibleWhen("has_refs", { hasRefs: true }), true)
    assert.equal(matchesVisibleWhen("mode==fast", { values: { mode: "fast" } }), true)
    assert.equal(matchesVisibleWhen("mode==fast", { values: { mode: "quality" } }), false)
    assert.equal(matchesVisibleWhen("mode!=quality", { values: { mode: "fast" } }), true)
    assert.equal(matchesVisibleWhen("!turbo", { values: { turbo: false } }), true)
    assert.equal(matchesVisibleWhen("!turbo", { values: { turbo: true } }), false)

    const fields = [
      { field: "prompt", type: "prompt", label: "Prompt" },
      { field: "strength", type: "number", label: "Strength", visible_when: "has_edit_ref" },
    ]
    assert.equal(isFieldRelevant(fields[1], fields, { prompt: "a quiet cabin" }), false)
    assert.equal(isFieldRelevant(fields[1], fields, { prompt: "recolor <edit:cabin>" }), true)
  })

  it("uses Calcifer display_label directly for operations, runs, and client runs", () => {
    assert.equal(
      operationName({
        id: "op-1",
        kind: "download",
        subject: "acme/prism-v2-base",
        display_label: "Prism Gen (VAE Encoder)",
        bytes_done: 0,
        bytes_total: 100,
        bytes_here: 0,
        started_at_ms: 0,
        runs: [],
        names: [],
      }),
      "Prism Gen (VAE Encoder)",
    )
    const enhancerRun = {
      id: "run-1",
      number: 1,
      kind: "call",
      target: "acme/custom-llm/rewrite",
      display_label: "Prompt Enhancer",
      hub: "",
      status: "in_progress",
      created_at_ms: 0,
      progress: {
        stage: "loading model",
        completed: 0,
        total: 0,
        bytes_done: 0,
        bytes_total: 0,
        step_ms: 0,
        step_steady_ms: 0,
        at_ms: 0,
      },
    }
    assert.equal(runName(enhancerRun, new Map()), "Prompt Enhancer")
    assert.match(workWords(enhancerRun), /Prompt Enhancer/)
    assert.equal(
      clientWords(
        {
          function: "acme/prism-gen/render",
          display_label: "Prism Gen",
          running: false,
          width: 1,
          step: 0,
          steps: 0,
          bytes_left: 2_000_000,
        },
        10_000,
      ),
      "Waiting for 2.0MB of Prism Gen to download",
    )
  })
})
