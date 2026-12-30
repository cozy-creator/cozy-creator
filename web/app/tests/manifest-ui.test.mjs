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
const { modelFor, modelSwitcherOptions, paletteEntries, toolFitsNode } = await import("../src/canvas/palette.ts")
const { sizeCalled, sizeField, takeActions, takeIn } = await import("../src/canvas/finished.ts")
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

const { shownOf, selectedOf } = await import("../src/canvas/shown.ts")
const { droppedFile } = await import("../src/canvas/timeline/opens.ts")
const { candidates, resolvePins } = await import("../src/canvas/compare.ts")

describe("a take's upscales", () => {
  const file = (sha256, more) => ({ output: "image", field: "image", path: sha256, sha256, ...more })
  const box = (...upscales) => ({ ui: {}, render: { optimisticTakes: [], suppressedTakes: new Set() }, asset: { kind: "image", version: 2, prefixes: [{ number: 1, id: "a", main: file("one") }, { number: 2, id: "b", main: file("two"), upscales }] } })
  const upscale = (id, more) => ({ id, size: "2K", nth: 1, main: file(id), ...more })

  it("are what the take shows once one is picked, and never what another box reads", () => {
    assert.equal(shownOf(box(upscale("large"))).sha256, "two")
    const picked = box(upscale("large"), upscale("larger", { picked: true, nth: 2 }))
    assert.deepEqual([shownOf(picked).sha256, shownOf(picked).number, selectedOf(picked).sha256], ["larger", 2, "two"])
    assert.equal(shownOf(box(upscale("large", { picked: true, main: file("large", { absent: true }) }))).sha256, "two", "its file isn't here yet")
  })

  it("go into no plan: a clip let go on a timeline is the take itself", () => {
    assert.equal(droppedFile(box(upscale("larger", { picked: true }))).sha256, "two")
  })

  it("are compared with their take and with each other, whichever is picked", () => {
    const { asset } = box(upscale("large", { picked: true }), upscale("larger", { nth: 2 }), upscale("coming", { nth: 3, main: file("coming", { absent: true }) }))
    const all = candidates([{ ...asset, name: "lamp" }])
    assert.deepEqual(all.map(({ label, id, sha256 }) => [label, id, sha256]), [["lamp.1", "a", "one"], ["lamp.2", "b", "two"], ["lamp.2 · 2K · 1", "b", "large"], ["lamp.2 · 2K · 2", "b", "larger"]])
    assert.deepEqual(resolvePins(all, [{ id: "b", sha256: "large" }, { id: "b", sha256: "two" }]).map(({ label }) => label), ["lamp.2 · 2K · 1", "lamp.2"])
  })
})

describe("manifest-driven palette, auto lookup, visibility predicates, and display_label", () => {
  const model = (id, makes, more) => sampleTool({ id, package: id, function: "", label: "Image", package_title: id, makes, ...more })
  const flow = (keyword, field, kinds, more) => ({ function: "f", makes: "image", gets: "field", keyword, does: `${keyword} it`, field, kinds, on_take: true, ...more })
  const file = (accept) => ({ field: accept, type: "slot", accept, label: accept, required: true })
  const cutout = sampleTool({ id: "birefnet/remove", package: "birefnet", function: "remove", label: "Remove background", fields: [file("image")], workflows: [flow("Cutout", "image", ["image"], { sets: { output_mode: "rgba" } })] })
  const orbit = sampleTool({ id: "orbit/orbit", package: "orbit", function: "orbit", label: "Orbit", makes: "video", workflows: [flow("Orbit", "prompt", ["image", "character"], { makes: "video" })] })
  const retake = sampleTool({ id: "h3/retake", package: "h3", function: "retake", label: "Retake", makes: "video", hidden_in_palette: true, fields: [file("video")], workflows: [flow("Retake", "video", ["video"], { makes: "video" })] })
  const upscale = sampleTool({ id: "seed/upscale", package: "seed", function: "upscale", label: "Upscale", role: "upscale", fields: [file("image")], workflows: [flow("Upscale", "image", ["image"])] })
  const theirs = sampleTool({ id: "acme/ink/trace", package: "acme/ink", function: "trace", label: "Trace", package_title: "Acme Ink", fields: [file("image")] })

  it("lists kinds of boxes and no tool, audio only while something makes it", () => {
    const image = model("qwen-image-2", "image"), edit = sampleTool({ id: "qwen-image-2/edit", function: "edit", hidden_in_palette: true })
    const tools = [image, edit, cutout, orbit, upscale, theirs, retake]
    const labels = (tools) => paletteEntries(tools).map(({ label }) => label)
    assert.deepEqual(labels(tools), ["Image", "Video", "Character", "Chat", "Text", "Timeline"])
    assert.deepEqual(labels([...tools, model("ace", "audio")]), ["Image", "Video", "Audio", "Character", "Chat", "Text", "Timeline"])
    assert.deepEqual(paletteEntries(tools)[0].models.map(({ id }) => id), ["qwen-image-2"], "what works on something finished is no model")
    assert.deepEqual([cutout, edit, theirs, image].map((tool) => toolFitsNode(tool, { kind: "image" })), [false, false, false, true])
  })

  it("holds the model of the project's newest such box, else the best ranked", () => {
    const tools = [model("a", "image"), model("b", "image", { router_priority: 5 }), model("both", "video", { kind_fields: { image: [], video: [] } })]
    const [image, video] = paletteEntries(tools)
    assert.equal(modelFor(image, []).id, "b")
    assert.equal(modelFor(image, [{ kind: "image", tool: "b" }, { kind: "image", tool: "a/edit" }, { kind: "video", tool: "both" }, { kind: "image" }]).id, "a")
    assert.deepEqual([modelFor(video, []).id, image.models.some(({ id }) => id === "both")], ["both", true])
    assert.equal(modelFor(paletteEntries([])[0], []), undefined)
  })

  it("puts what a chat can be in Chat, one that talks first", () => {
    const text = (name, more) => sampleTool({ id: `acme/${name}`, function: name, label: name, package_title: "My VLM", makes: "text", ...more })
    const chat = text("Chat", { fields: [{ field: "prompt", type: "prompt", label: "Prompt" }, { field: "messages", type: "json", label: "Messages", role: "chat_history" }] })
    const haiku = text("Haiku")
    const models = (tools) => paletteEntries(tools).find(({ key }) => key === "chat").models.map(({ id }) => id)
    assert.deepEqual([models([haiku, chat]), models([haiku])], [["acme/Chat"], ["acme/Haiku"]], "after a box of another text tool Chat is a chat all the same")
    assert.deepEqual(modelSwitcherOptions({ kind: "text", tool: chat.id }, [chat, haiku]).map(({ label }) => label).sort(), ["My VLM", "My VLM · Haiku"])
  })

  it("offers an upscale's size as 2K and 4K, however its tool counts it", () => {
    const offered = (field) => {
      const { options, words, default: usual } = sizeField({ fields: [{ field: "image", type: "slot" }, field] })
      return [options.map((option) => words?.[String(option)] ?? option), words?.[String(usual)] ?? usual]
    }
    assert.deepEqual(offered({ field: "to", type: "choice", options: ["1080p", "1440p", "2160p"], default: "1440p" }), [["2K", "4K"], "2K"])
    assert.deepEqual(offered({ field: "resolution", type: "choice", options: ["1080p", "1440p", "2160p"], default: "1080p" }), [["2K", "4K"], "2K"])
    assert.deepEqual(offered({ field: "megapixels", type: "choice", options: [2, 4], default: 4 }), [["2K"], "2K"])
    assert.deepEqual(offered({ field: "megapixels", type: "number", min: 1, max: 16, default: 8 }), [["2K", "4K"], "4K"])
    assert.deepEqual(offered({ field: "resolution", type: "choice", options: ["720p", "1080p"], default: "720p" }), [["720p", "1080p"], "720p"])
    assert.deepEqual([[1920, 1080], [2560, 1440], [2000, 2000], [3840, 2160]].map(([w, h]) => sizeCalled(w * h)), [undefined, "2K", "2K", "4K"])
  })

  it("offers on something finished what works on it, another maker's too, and what makes another take first", () => {
    const tools = [orbit, theirs, retake, cutout, upscale, model("qwen-image-2", "image")]
    const said = (kind) => takeActions(kind, tools).map(({ label, same }) => [label, same])
    assert.deepEqual(said("image"), [["Acme Ink · Trace", true], ["Remove background", true], ["Upscale", true], ["Orbit", false]])
    assert.deepEqual(said("video"), [["Retake", true]])
    assert.deepEqual(said("character"), [["Orbit", false]])
    assert.deepEqual(takeActions("image", [cutout])[0].sets, { output_mode: "rgba" }, "what its package gives it")
    // Two that do the same are one button: the box's own maker's first, then the better ranked.
    const other = { ...cutout, id: "acme/cut", package: "acme", router_priority: 3 }
    assert.deepEqual(takeActions("image", [cutout, other]).map(({ tool }) => tool.id), ["acme/cut"])
    assert.deepEqual(takeActions("image", [other, cutout], "birefnet").map(({ tool }) => tool.id), ["birefnet/remove"])
  })

  it("gives an upscaler that no word asks for a button of its own", () => {
    const large = sampleTool({ id: "acme/large/more", package: "acme/large", function: "more", label: "More", package_title: "Acme Large", role: "upscale", fields: [file("image")] })
    assert.deepEqual(takeActions("image", [large, upscale]).map(({ label, same }) => [label, same]), [["Acme Large · More", true], ["Upscale", true]])
  })

  it("lets a video from its first picture be a model and a button, and a package that needs a picture be a button as a model too", () => {
    const moves = sampleTool({ id: "acme/move/go", package: "acme/move", function: "go", label: "Go", package_title: "Acme Move", makes: "video", fields: [file("image")] })
    assert.equal(toolFitsNode(moves, { kind: "video" }), true)
    assert.deepEqual(takeActions("image", [moves]).map(({ label, same }) => [label, same]), [["Acme Move · Go", false]])
    const cut = { ...model("acme/cut", "image"), package_title: "Acme Cut", fields: [file("image")] }
    assert.deepEqual([takeActions("image", [cut]).length, toolFitsNode(cut, { kind: "image" })], [1, true])
  })

  it("gives the tool exactly the take looked at, before any words", () => {
    assert.deepEqual(takeIn(cutout, "image", "<self.3>", { edge: 2 }), { edge: 2, image: "<self.3>" })
    assert.deepEqual(takeIn(orbit, "prompt", "<harbour.3>", { prompt: " slowly " }), { prompt: "<harbour.3> slowly" })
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
