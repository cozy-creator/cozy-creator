import assert from "node:assert/strict"
import fs from "node:fs"
import { stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const srcDir = path.join(path.dirname(testsDir), "src")
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-enhanced-prompts-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

if (typeof globalThis.document === "undefined") {
  globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
}

const reactStub = path.join(tmpDir, "__react_stub.mjs")
fs.writeFileSync(reactStub, "export const useSyncExternalStore = (_sub, get) => get();\n")

let stubId = 0
function stubFor(importLine) {
  const names = [...(importLine.match(/\{([^}]+)\}/)?.[1] ?? "").split(",")]
    .map((s) => s.trim().split(/\s+as\s+/)[0].trim())
    .filter(Boolean)
  const file = path.join(tmpDir, `__pkg_stub_${stubId++}.mjs`)
  fs.writeFileSync(file, names.map((n) => `export const ${n} = () => undefined;`).join("\n") + "\nexport default {};\n")
  return file
}

const compiled = new Map()
function loadTs(rel) {
  const filename = path.join(srcDir, rel)
  const compile = (file) => {
    if (compiled.has(file)) return compiled.get(file)
    const relPath = path.relative(srcDir, file)
    const target = path.join(tmpDir, relPath.replace(/\.tsx?$/, ".mjs"))
    compiled.set(file, target)
    if (file.endsWith(".tsx")) {
      const src = fs.readFileSync(file, "utf8")
      const names = [...src.matchAll(/^export\s+(?:async\s+)?(?:const|let|function|class)\s+([A-Za-z_$][\w$]*)/gm)].map(
        (m) => m[1],
      )
      fs.mkdirSync(path.dirname(target), { recursive: true })
      fs.writeFileSync(target, names.map((n) => `export const ${n} = () => undefined;`).join("\n") + "\n")
      return target
    }
    let js = stripTypeScriptTypes(fs.readFileSync(file, "utf8"), { mode: "strip" })
    js = js.replace(/^(\s*import\b[^;\n]*?\bfrom\s+)(["'])([^"']+)\2/gm, (whole, head, quote, specifier) => {
      if (specifier === "react") return `${head}${quote}${pathToFileURL(reactStub).href}${quote}`
      if (!specifier.startsWith(".") && !specifier.startsWith("node:")) {
        return `${head}${quote}${pathToFileURL(stubFor(head)).href}${quote}`
      }
      if (!specifier.startsWith(".")) return whole
      const base = path.resolve(path.dirname(file), specifier)
      const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`].find(
        (c) => fs.existsSync(c) && fs.statSync(c).isFile(),
      )
      if (!found) return whole
      return `${head}${quote}${pathToFileURL(compile(found)).href}${quote}`
    })
    js = js.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
    fs.mkdirSync(path.dirname(target), { recursive: true })
    fs.writeFileSync(target, js)
    return target
  }
  return import(pathToFileURL(compile(filename)).href)
}

const {
  createRewriteSseState,
  parseRewriteSseChunk,
  consumeRewriteStream,
  enhancedModelKey,
} = await loadTs("canvas/rewrite.ts")

const {
  readEnhancedMap,
  getEnhancedEntry,
  hasActiveEnhanced,
  hasAnyEnhanced,
  hasEnhancedNegative,
  initialPromptViewMode,
  isRewriteShortcut,
  shouldResetToOriginal,
  showEnhancedFallbackCue,
  showUsingOriginalHint,
  shouldShowEnhancedNegative,
  toolSupportsNegativePrompt,
  withEnhancedEntry,
  withFinalEnhancedEntry,
  withoutEnhancedEntry,
  truncatePromptPreview,
  effectivePromptText,
} = await loadTs("canvas/enhancedPrompts.ts")

const { OWN, heldBeyond, fromFields } = await loadTs("canvas/controls.ts")
const { partitionAssetEditFields, shouldHideStandaloneNegativePrompt } = await loadTs("canvas/megapixelsBar.ts")
const { wordsChanged } = await loadTs("canvas/words.ts")
const { goingOn, comingOff } = await loadTs("canvas/toolchange.ts")

// ─── 1. enhancedModelKey parity with Rust rewrite::model_key ────────────────

test("enhancedModelKey strips @release and _/ or local/ prefixes and preserves dotted tool names", () => {
  assert.equal(enhancedModelKey("sdxl/image"), "sdxl/image")
  assert.equal(enhancedModelKey("sdxl/image@1.2.3"), "sdxl/image")
  assert.equal(enhancedModelKey("_/sdxl/image@1.0.0"), "sdxl/image")
  assert.equal(enhancedModelKey("local/qwen-image-2/image@0.4.0"), "qwen-image-2/image")
  assert.equal(enhancedModelKey("_/flux.3-klein/image@2.1.0"), "flux.3-klein/image")
  assert.equal(enhancedModelKey("flux.3-klein/image"), "flux.3-klein/image")
  assert.equal(enhancedModelKey(""), "")
  assert.equal(enhancedModelKey(undefined), "")
  assert.equal(enhancedModelKey(null), "")
})

test("enhancedModelKey distinguishes SDXL Base, Illustrious, and Pony while ignoring auxiliary slots", () => {
  const baseKey = enhancedModelKey("sdxl/image", undefined)
  const illustriousKey = enhancedModelKey("sdxl/image@1.0", {
    model: { ref: "civitai/illustrious-xl@1.0.0" },
  })
  const ponyKey = enhancedModelKey("_/sdxl/image@1.0", {
    checkpoint: "civitai/pony-diffusion-v6-xl@6.0",
  })

  assert.equal(baseKey, "sdxl/image")
  assert.equal(illustriousKey, "sdxl/image@civitai/illustrious-xl")
  assert.equal(ponyKey, "sdxl/image@civitai/pony-diffusion-v6-xl")
  assert.notEqual(baseKey, illustriousKey)
  assert.notEqual(illustriousKey, ponyKey)

  // All PRIMARY_MODEL_SLOTS work with string and `{ ref }` shapes (matching Rust model_ref_of: ref-only on objects).
  assert.equal(
    enhancedModelKey("sdxl/image", { base: { ref: "org/base-ckpt@2" } }),
    "sdxl/image@org/base-ckpt",
  )
  assert.equal(
    enhancedModelKey("flux.3-klein/image", { transformer: { ref: "bfl/flux.3-custom@0.1" } }),
    "flux.3-klein/image@bfl/flux.3-custom",
  )
  assert.equal(
    enhancedModelKey("sdxl/image", { unet: "org/custom-unet@1.0" }),
    "sdxl/image@org/custom-unet",
  )
  assert.equal(
    enhancedModelKey("sdxl/image", { dit: { ref: "org/dit-v2@1.0" } }),
    "sdxl/image@org/dit-v2",
  )
  // Non-`ref` object keys are ignored (matching Rust model_ref_of).
  assert.equal(enhancedModelKey("sdxl/image", { model: { model: "org/wrong", id: "org/also-wrong" } }), "sdxl/image")

  // Bare-string modelsField matches Rust primary_model_ref.
  assert.equal(enhancedModelKey("sdxl/image", "civitai/pony-v6@1.0"), "sdxl/image@civitai/pony-v6")
  assert.equal(enhancedModelKey("sdxl/image", "   "), "sdxl/image")

  // Leaf extraction after `.models.` for full path slot names.
  assert.equal(
    enhancedModelKey("sdxl/image", { "generate.models.checkpoint": { ref: "civitai/pony-v6@2" } }),
    "sdxl/image@civitai/pony-v6",
  )
  assert.equal(
    enhancedModelKey("sdxl/image", { "generate.models.model": { ref: "civitai/illustrious-xl@1" } }),
    "sdxl/image@civitai/illustrious-xl",
  )

  // Non-auxiliary fallback covers `full` (FLUX.3 / Fibo-2 / Krea-2 / Hunyuan) and `base_model` (MiniMax-H3).
  assert.equal(
    enhancedModelKey("flux.3-klein/image", { full: { ref: "bfl/flux.3-full@1.0" } }),
    "flux.3-klein/image@bfl/flux.3-full",
  )
  assert.equal(
    enhancedModelKey("minimax-h3/generate", { base_model: { ref: "minimax/h3-v2@1.0" } }),
    "minimax-h3/generate@minimax/h3-v2",
  )
  assert.equal(
    enhancedModelKey("minimax-h3/generate", { "segment.models.base_model": { ref: "minimax/h3-seg@1.0" } }),
    "minimax-h3/generate@minimax/h3-seg",
  )

  // Lexicographic multi-slot ordering is deterministic regardless of JS key insertion order.
  const orderA = { zeta: { ref: "org/zeta@1" }, alpha: { ref: "org/alpha@1" } }
  const orderB = { alpha: { ref: "org/alpha@1" }, zeta: { ref: "org/zeta@1" } }
  assert.equal(enhancedModelKey("sdxl/image", orderA), "sdxl/image@org/alpha")
  assert.equal(enhancedModelKey("sdxl/image", orderB), "sdxl/image@org/alpha")

  // Auxiliary slots (lora, adapter, controlnet, vae, clip, text_encoder, encoder, upscaler, refiner, mmproj) are ignored.
  assert.equal(
    enhancedModelKey("sdxl/image", {
      vae: { ref: "madebyollin/sdxl-vae-fp16-fix@1" },
      "generate.models.vae": { ref: "madebyollin/sdxl-vae@1" },
      lora: { ref: "org/style-lora@1" },
      adapter: { ref: "org/ip-adapter@1" },
      controlnet: { ref: "xinsir/controlnet-union@1" },
      text_encoder: { ref: "org/clip-l@1" },
      "text-encoder": { ref: "org/t5@1" },
      encoder: { ref: "org/img-enc@1" },
      clip: { ref: "org/clip-g@1" },
      upscaler: { ref: "org/esrgan@1" },
      refiner: { ref: "org/sdxl-refiner@1" },
      mmproj: { ref: "org/mmproj@1" },
    }),
    "sdxl/image",
  )
  assert.equal(
    enhancedModelKey("sdxl/image", {
      model: { lora: [{ ref: "org/detail-lora@1", strength: 0.8 }] },
    }),
    "sdxl/image",
  )
  // Primary slot wins over non-auxiliary fallback and auxiliary slots.
  assert.equal(
    enhancedModelKey("sdxl/image", {
      vae: { ref: "madebyollin/sdxl-vae" },
      full: { ref: "org/full-model@1" },
      model: { ref: "civitai/illustrious-xl@2.0", lora: [{ ref: "org/style-lora" }] },
    }),
    "sdxl/image@civitai/illustrious-xl",
  )
})

// ─── 2. SSE parsing for delta, negative_delta, and split/legacy done ────────

test("parseRewriteSseChunk and consumeRewriteStream handle positive delta, negative_delta, and split done", async () => {
  const state = createRewriteSseState()
  const wire = [
    'event: delta\ndata: {"delta":"masterpiece, best quality, "}\n\n',
    'event: delta\ndata: {"delta":"1girl in crimson kimono"}\n\n',
    'event: delta\ndata: {"negative_delta":"lowres, bad anatomy, "}\n\n',
    'event: delta\ndata: {"negative_delta":"watermark, blurry"}\n\n',
    'event: done\ndata: {"text":"masterpiece, best quality, 1girl in crimson kimono","prompt":"masterpiece, best quality, 1girl in crimson kimono","negative_prompt":"lowres, bad anatomy, watermark, blurry","profile":"illustrious-xl","profile_label":"Illustrious XL","model_key":"sdxl/image@civitai/illustrious-xl","supports_negative":true,"warnings":[]}\n\n',
  ].join("")

  const events = parseRewriteSseChunk(state, wire, true)
  assert.deepEqual(events, [
    { type: "delta", text: "masterpiece, best quality, " },
    { type: "delta", text: "1girl in crimson kimono" },
    { type: "negative_delta", text: "lowres, bad anatomy, " },
    { type: "negative_delta", text: "watermark, blurry" },
    {
      type: "done",
      done: {
        text: "masterpiece, best quality, 1girl in crimson kimono",
        prompt: "masterpiece, best quality, 1girl in crimson kimono",
        negative_prompt: "lowres, bad anatomy, watermark, blurry",
        profile: "illustrious-xl",
        profile_label: "Illustrious XL",
        model_key: "sdxl/image@civitai/illustrious-xl",
        supports_negative: true,
        warnings: [],
      },
    },
  ])

  const encoder = new TextEncoder()
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode(wire))
      controller.close()
    },
  })
  const pos = []
  const neg = []
  let doneSeen = null
  const result = await consumeRewriteStream(stream, {
    onDelta: (t) => pos.push(t),
    onNegativeDelta: (t) => neg.push(t),
    onDone: (d) => {
      doneSeen = d
    },
  })
  assert.equal(pos.join(""), "masterpiece, best quality, 1girl in crimson kimono")
  assert.equal(neg.join(""), "lowres, bad anatomy, watermark, blurry")
  assert.deepEqual(doneSeen, result)
  assert.equal(result.model_key, "sdxl/image@civitai/illustrious-xl")
  assert.equal(result.supports_negative, true)
})

test("parseRewriteSseChunk preserves backwards compatibility for legacy done.text-only and null negative_prompt", () => {
  const legacyState = createRewriteSseState()
  const legacyWire = [
    'event: delta\ndata: {"delta":"Cinematic harbor at dusk."}\n\n',
    'event: done\ndata: {"text":"Cinematic harbor at dusk.","profile":"qwen-image-2","profile_label":"Qwen-Image 2.1","warnings":[]}\n\n',
  ].join("")
  const legacyEvents = parseRewriteSseChunk(legacyState, legacyWire, true)
  assert.deepEqual(legacyEvents[1], {
    type: "done",
    done: {
      text: "Cinematic harbor at dusk.",
      profile: "qwen-image-2",
      profile_label: "Qwen-Image 2.1",
      warnings: [],
    },
  })

  const nullNegState = createRewriteSseState()
  const nullNegWire =
    'event: done\ndata: {"text":"Warm studio portrait","prompt":"Warm studio portrait","negative_prompt":null,"profile":"qwen-image-2","profile_label":"Qwen-Image 2.1","supports_negative":false,"warnings":[]}\n\n'
  const nullNegEvents = parseRewriteSseChunk(nullNegState, nullNegWire, true)
  assert.equal(nullNegEvents[0].done.negative_prompt, null)
  assert.equal(nullNegEvents[0].done.supports_negative, false)
})

// ─── 3. Pure accordion state & CRDT map helpers ─────────────────────────────

test("accordion view mode switches across SDXL Illustrious -> Qwen Image 2.1 -> SDXL Illustrious", () => {
  const illustriousKey = enhancedModelKey("sdxl/image", { model: { ref: "civitai/illustrious-xl@1.0" } })
  const qwenKey = enhancedModelKey("qwen-image-2/image", undefined)

  // Start with no Enhanced entries -> Original view.
  let enhanced = undefined
  assert.equal(initialPromptViewMode(getEnhancedEntry(enhanced, illustriousKey)), "original")

  // Rewrite on SDXL Illustrious saves positive + negative under illustriousKey.
  enhanced = withFinalEnhancedEntry(
    enhanced,
    illustriousKey,
    "masterpiece, best quality, <hero> standing in neon rain",
    "lowres, bad hands, watermark",
  )
  assert.equal(initialPromptViewMode(getEnhancedEntry(enhanced, illustriousKey)), "enhanced")
  assert.equal(hasActiveEnhanced(getEnhancedEntry(enhanced, illustriousKey)), true)
  assert.equal(hasEnhancedNegative(getEnhancedEntry(enhanced, illustriousKey)), true)

  // Switch model to Qwen Image 2.1 -> no entry yet -> flips cleanly to Original.
  assert.equal(initialPromptViewMode(getEnhancedEntry(enhanced, qwenKey)), "original")
  assert.equal(hasActiveEnhanced(getEnhancedEntry(enhanced, qwenKey)), false)

  // Switch back to SDXL Illustrious -> immediately restores Enhanced view with saved positive + negative.
  const restored = getEnhancedEntry(enhanced, illustriousKey)
  assert.equal(initialPromptViewMode(restored), "enhanced")
  assert.equal(restored.prompt, "masterpiece, best quality, <hero> standing in neon rain")
  assert.equal(restored.negative_prompt, "lowres, bad hands, watermark")

  // Also add a Qwen Enhanced entry -> both coexist independently.
  enhanced = withFinalEnhancedEntry(enhanced, qwenKey, "A cinematic portrait of <hero> in neon rain", null)
  assert.equal(Object.keys(readEnhancedMap(enhanced)).length, 2)
  assert.equal(getEnhancedEntry(enhanced, qwenKey).negative_prompt, undefined)
  assert.equal(getEnhancedEntry(enhanced, illustriousKey).negative_prompt, "lowres, bad hands, watermark")

  // Clear removes ONLY the active modelKey; clearing the last remaining entry returns null.
  const afterClearIllustrious = withoutEnhancedEntry(enhanced, illustriousKey)
  assert.ok(afterClearIllustrious !== null)
  assert.equal(getEnhancedEntry(afterClearIllustrious, illustriousKey), undefined)
  assert.equal(getEnhancedEntry(afterClearIllustrious, qwenKey).prompt, "A cinematic portrait of <hero> in neon rain")

  const afterClearAll = withoutEnhancedEntry(afterClearIllustrious, qwenKey)
  assert.equal(afterClearAll, null)
})

test("blank Enhanced triggers fallback cue and effectivePromptText falls back to Original", () => {
  const key = "sdxl/image@civitai/illustrious-xl"
  const original = "portrait of <hero> in the rain"

  // Non-empty Enhanced -> runs Enhanced for Backdrop, no fallback cue.
  const active = withEnhancedEntry(undefined, key, {
    prompt: "masterpiece, <hero> with <coat> in rain",
    negative_prompt: "blurry",
  })
  assert.equal(effectivePromptText(original, active, key), "masterpiece, <hero> with <coat> in rain")
  assert.equal(showEnhancedFallbackCue("enhanced", getEnhancedEntry(active, key), false), false)

  // User clears Enhanced positive text to whitespace -> fallback cue shows, Backdrop falls back to Original.
  const blankPos = withEnhancedEntry(active, key, { prompt: "   " })
  assert.equal(hasActiveEnhanced(getEnhancedEntry(blankPos, key)), false)
  assert.equal(hasAnyEnhanced(getEnhancedEntry(blankPos, key)), true)
  assert.equal(showEnhancedFallbackCue("enhanced", getEnhancedEntry(blankPos, key), false), true)
  assert.equal(showEnhancedFallbackCue("enhanced", getEnhancedEntry(blankPos, key), true), false)
  assert.equal(showEnhancedFallbackCue("original", getEnhancedEntry(blankPos, key), false), false)
  assert.equal(effectivePromptText(original, blankPos, key), original)

  // Undo or remote CRDT clear removes `savedEntry` completely -> resets to Original;
  // manual text clearing keeps `{ prompt: "" }` defined or editorFocused=true so the user is never yanked out mid-edit.
  assert.equal(shouldResetToOriginal(true, false, "enhanced", undefined), true)
  assert.equal(shouldResetToOriginal(true, false, "enhanced", undefined, true), false)
  assert.equal(shouldResetToOriginal(true, false, "enhanced", undefined, false), true)
  assert.equal(shouldResetToOriginal(true, true, "enhanced", undefined), false)
  assert.equal(shouldResetToOriginal(true, false, "enhanced", { prompt: "" }), false)
  assert.equal(shouldResetToOriginal(true, false, "original", undefined), false)
  assert.equal(shouldResetToOriginal(false, false, "enhanced", undefined), false)

  // Subtle "Using original prompt" cue while viewing Original without an active Enhanced positive prompt.
  assert.equal(showUsingOriginalHint("original", undefined, "portrait of <hero>", false), true)
  assert.equal(showUsingOriginalHint("original", { prompt: "   ", negative_prompt: "blurry" }, "portrait of <hero>", false), true)
  assert.equal(showUsingOriginalHint("original", undefined, "   ", false), false)
  assert.equal(showUsingOriginalHint("original", { prompt: "masterpiece, <hero>" }, "portrait of <hero>", false), false)
  assert.equal(showUsingOriginalHint("enhanced", undefined, "portrait of <hero>", false), false)
  assert.equal(showUsingOriginalHint("original", undefined, "portrait of <hero>", true), false)

  // Cmd/Ctrl+Shift+E rewrite shortcut matching.
  assert.equal(isRewriteShortcut({ key: "E", metaKey: true, ctrlKey: false, altKey: false, shiftKey: true }), true)
  assert.equal(isRewriteShortcut({ key: "e", metaKey: false, ctrlKey: true, altKey: false, shiftKey: true }), true)
  assert.equal(isRewriteShortcut({ key: "E", metaKey: true, ctrlKey: false, altKey: false, shiftKey: true, repeat: true }), false)
  assert.equal(isRewriteShortcut({ key: "e", metaKey: true, ctrlKey: false, altKey: false, shiftKey: false }), false)
  assert.equal(isRewriteShortcut({ key: "e", metaKey: true, ctrlKey: false, altKey: true, shiftKey: true }), false)
  assert.equal(isRewriteShortcut({ key: "e", metaKey: false, ctrlKey: false, altKey: false, shiftKey: true }), false)
  assert.equal(isRewriteShortcut({ key: "z", metaKey: true, ctrlKey: false, altKey: false, shiftKey: true }), false)

  // Negative prompt visibility gating.
  assert.equal(shouldShowEnhancedNegative(true, undefined, false), true)
  assert.equal(shouldShowEnhancedNegative(false, undefined, false), false)
  assert.equal(shouldShowEnhancedNegative(false, { prompt: "hi", negative_prompt: "blurry" }, false), true)
  assert.equal(shouldShowEnhancedNegative(false, { prompt: "hi" }, true), true)

  assert.equal(toolSupportsNegativePrompt([{ field: "prompt" }, { field: "negative_prompt" }]), true)
  assert.equal(toolSupportsNegativePrompt([{ field: "instructions" }, { field: "turbo" }]), false)

  // Preview truncation.
  assert.equal(truncatePromptPreview("  line one\n\nline two  ", 40), "line one line two")
  assert.equal(truncatePromptPreview("abcdefghij", 6), "abcde…")
  assert.equal(truncatePromptPreview("   "), "")
})

// ─── 4. Platform registries, wordsChanged dot-key safety, and negative_prompt hiding ──

test("controls.OWN includes enhanced so heldBeyond and fromFields ignore it, and wordsChanged guards dotted keys", () => {
  assert.ok(OWN.includes("enhanced"), "OWN must include enhanced")

  const declared = [{ field: "prompt", type: "words", label: "Prompt" }]
  const fields = {
    prompt: "a fox in snow",
    enhanced: { "sdxl/image": { prompt: "masterpiece, fox in snow", negative_prompt: "blurry" } },
  }
  assert.deepEqual(heldBeyond(fields, declared), [], "heldBeyond must never emit a HeldLine for enhanced")
  assert.equal(
    fromFields(fields).some((f) => f.field === "enhanced"),
    false,
    "fromFields must never synthesize a field for enhanced",
  )

  // Dot-containing modelKey (e.g. flux.3-klein/image) must return null from wordsChanged so CanvasStore sends plain fields.enhanced.
  assert.equal(
    wordsChanged(
      { "flux.3-klein/image": { prompt: "old" } },
      { "flux.3-klein/image": { prompt: "new" } },
    ),
    null,
    "wordsChanged must bail out on dot-containing map keys to avoid 409 words_moved",
  )
  // Non-dotted model keys still produce clean character-level splice paths.
  assert.deepEqual(
    wordsChanged({ "sdxl/image": { prompt: "old" } }, { "sdxl/image": { prompt: "new" } }),
    [{ path: "sdxl/image.prompt", from: "old", to: "new" }],
  )

  // toolchange.goingOn (model swap) and toolchange.comingOff (tool removal) preserve fields.enhanced untouched.
  const sdxlTool = {
    id: "sdxl/image",
    package: "sdxl",
    package_title: "SDXL",
    function: "image",
    release: "1",
    name: "image_1",
    label: "Image",
    makes: "image",
    fields: [
      { field: "prompt", type: "words", label: "Prompt" },
      { field: "negative_prompt", type: "words", label: "Negative prompt" },
    ],
  }
  const qwenTool = {
    id: "qwen-image-2/image",
    package: "qwen-image-2",
    package_title: "Qwen Image 2",
    function: "image",
    release: "1",
    name: "image_1",
    label: "Image",
    makes: "image",
    fields: [{ field: "instructions", type: "prompt", label: "Instructions" }],
  }
  const enhancedMap = {
    "sdxl/image@civitai/illustrious-xl": { prompt: "masterpiece, fox", negative_prompt: "blurry" },
  }
  const asset = {
    name: "shot",
    kind: "image",
    noun: "version",
    tool: sdxlTool.id,
    fields: { prompt: "a fox", enhanced: enhancedMap },
  }
  const swapped = goingOn(asset, asset.fields, sdxlTool, qwenTool)
  assert.equal("enhanced" in swapped.fields, false, "swap must not null out enhanced")
  assert.deepEqual(swapped.row.fields.enhanced, enhancedMap, "swap preserves enhanced map in view")

  const detached = comingOff(asset, asset.fields, sdxlTool)
  assert.deepEqual(detached.row.fields.enhanced, enhancedMap, "tool removal preserves enhanced map")
})

test("partitionAssetEditFields hides empty negative_prompt, suppresses duplicate when Enhanced exists, and preserves legacy manual negative_prompt", () => {
  const sdxlFields = [
    { field: "prompt", type: "words", label: "Prompt" },
    { field: "negative_prompt", type: "words", label: "Negative prompt" },
    { field: "steps", type: "number", label: "Steps", min: 1, max: 50, default: 25 },
  ]
  const inFrame = [sdxlFields[0]]
  const viewBase = { here: true, hereWords: true, placing: false, asset: { tool: "sdxl/image" } }

  // 1. Fresh SDXL box with empty negative_prompt -> standalone negative_prompt is hidden.
  const fresh = partitionAssetEditFields(viewBase, sdxlFields, inFrame, { prompt: "a cat" }, true)
  assert.deepEqual(fresh.shown.map((f) => f.field), [])
  assert.deepEqual(fresh.parameters.map((f) => f.field), ["steps"])
  assert.deepEqual(fresh.beyond, [])

  // 2. Legacy SDXL box with saved manual negative_prompt and NO Enhanced entry -> keep showing it!
  const legacy = partitionAssetEditFields(
    viewBase,
    sdxlFields,
    inFrame,
    { prompt: "a cat", negative_prompt: "blurry, lowres" },
    true,
  )
  assert.deepEqual(legacy.shown.map((f) => f.field), ["negative_prompt"])

  // 2b. Mid-edit backspace of legacy manual negative_prompt (draft is "" while persisted/sent is non-empty)
  // must NOT unmount the field under the user's cursor!
  const legacyMidEdit = partitionAssetEditFields(
    { ...viewBase, asset: { tool: "sdxl/image", fields: { prompt: "a cat", negative_prompt: "blurry, lowres" } } },
    sdxlFields,
    inFrame,
    { prompt: "a cat", negative_prompt: "" },
    true,
  )
  assert.deepEqual(legacyMidEdit.shown.map((f) => f.field), ["negative_prompt"])

  const legacyMidEditSent = partitionAssetEditFields(
    { ...viewBase, sent: { negative_prompt: "blurry, lowres" } },
    sdxlFields,
    inFrame,
    { prompt: "a cat", negative_prompt: "" },
    true,
  )
  assert.deepEqual(legacyMidEditSent.shown.map((f) => f.field), ["negative_prompt"])

  // Once the empty draft is saved/sent, standalone negative_prompt hides cleanly.
  const legacyCleared = partitionAssetEditFields(
    {
      ...viewBase,
      asset: { tool: "sdxl/image", fields: { prompt: "a cat", negative_prompt: "blurry, lowres" } },
      sent: { negative_prompt: "" },
    },
    sdxlFields,
    inFrame,
    { prompt: "a cat", negative_prompt: "" },
    true,
  )
  assert.deepEqual(legacyCleared.shown.map((f) => f.field), [])

  // 3. Same legacy box once Enhanced entry exists for current modelKey -> hide duplicate standalone negative_prompt!
  const withEnhanced = partitionAssetEditFields(
    viewBase,
    sdxlFields,
    inFrame,
    {
      prompt: "a cat",
      negative_prompt: "blurry, lowres",
      enhanced: { "sdxl/image": { prompt: "detailed cat", negative_prompt: "ugly, blurry" } },
    },
    true,
  )
  assert.deepEqual(withEnhanced.shown.map((f) => f.field), [])
  assert.deepEqual(withEnhanced.beyond, [])

  // 4. Enhanced entry saved ONLY for a different checkpoint (Pony) -> legacy manual negative_prompt still shows on Base, hidden on Pony.
  const ponyOnlyValues = {
    prompt: "a cat",
    negative_prompt: "blurry, lowres",
    models: { model: { ref: "civitai/pony-v6@1" } },
    enhanced: { "sdxl/image@civitai/pony-v6": { prompt: "score_9, cat", negative_prompt: "score_4" } },
  }
  assert.equal(
    shouldHideStandaloneNegativePrompt(sdxlFields[1], sdxlFields, ponyOnlyValues, "sdxl/image@civitai/pony-v6"),
    true,
  )
  assert.equal(
    shouldHideStandaloneNegativePrompt(sdxlFields[1], sdxlFields, { ...ponyOnlyValues, models: undefined }, "sdxl/image"),
    false,
  )
})

test("UI components and CSS follow accordion, dark-theme, reduced-motion, and clean-copy invariants", () => {
  const barSrc = fs.readFileSync(path.join(srcDir, "canvas/PromptRewriteBar.tsx"), "utf8")
  const editSrc = fs.readFileSync(path.join(srcDir, "canvas/AssetEdit.tsx"), "utf8")
  const cssSrc = fs.readFileSync(path.join(srcDir, "canvas/FocusParameters.css"), "utf8")
  const presSrc = fs.readFileSync(path.join(srcDir, "canvas/board/presentation.ts"), "utf8")

  // Never leak owner decision text into user-facing UI strings.
  assert.equal(/Owner decision/i.test(barSrc), false)
  assert.equal(/Owner decision/i.test(editSrc), false)
  assert.equal(/Owner decision/i.test(presSrc), false)
  assert.ok(
    presSrc.includes("const activeWords = run ? words : effectivePromptText("),
    "Queued board card resolves active Enhanced mentions while preserving authoritative run input",
  )

  // Required accordion copy, streaming guards, atomic CRDT commits, & keyboard handling.
  assert.ok(barSrc.includes("Enhanced (active)"), "Collapsed Enhanced bar displays active badge")
  assert.ok(barSrc.includes("Empty — Original prompt will run on Generate"), "Fallback cue text matches spec")
  assert.ok(barSrc.includes("Using original prompt"), "Original view displays subtle Using original prompt cue when unenhanced")
  assert.ok(barSrc.includes("Negative prompt"), "Inline negative prompt label present")
  assert.ok(barSrc.includes("e.stopPropagation()") || barSrc.includes("event.stopPropagation()"), "Compact bar buttons stop propagation")
  assert.ok(barSrc.includes("disabled={streaming}"), "Top Original toggle button disabled while streaming")
  assert.ok(barSrc.includes("shouldResetToOriginal("), "Undo/remote-clear resets viewMode back to Original")
  assert.ok(barSrc.includes("showUsingOriginalHint("), "Uses pure showUsingOriginalHint helper")
  assert.ok(barSrc.includes("isRewriteShortcut("), "Wires Cmd/Ctrl+Shift+E rewrite shortcut")
  assert.ok(barSrc.includes("void store.setField(name, \"enhanced\", nextMap)"), "Commits finalized rewrite atomically via store.setField for clean CRDT Undo/Redo")
  assert.ok(!barSrc.includes("writeStreamDraft"), "Streams into local preview rather than spamming CRDT drafts mid-stream")
  assert.match(
    barSrc,
    /event\.key === "Enter" && \(event\.metaKey \|\| event\.ctrlKey\) && onUserSubmit[\s\S]*?event\.preventDefault\(\)\s*event\.stopPropagation\(\)\s*onUserSubmit\(\)/,
    "Negative prompt Cmd/Ctrl+Enter stops propagation matching MentionText",
  )

  // Required CSS classes, dark-theme tokens, and reduced-motion rules.
  for (const selector of [
    ".prompt-accordion-bar",
    ".prompt-accordion-actions .prompt-rewrite-btn",
    ".prompt-active-badge",
    ".prompt-negative-wrap",
    ".prompt-negative-input",
    ".prompt-fallback-cue",
    ".prompt-original-hint",
    ':root[data-theme="dark"] .prompt-accordion-bar',
    ':root[data-theme="dark"] .prompt-active-badge',
    ':root[data-theme="dark"] .prompt-original-hint',
  ]) {
    assert.ok(cssSrc.includes(selector), `FocusParameters.css defines ${selector}`)
  }

  // Collapsed Enhanced bottom bar must not reserve redundant right padding (in-frame already clears .ratio-rest vertically)
  // and must wrap cleanly on narrow frames so the preview snippet never collapses to "….".
  const bottomBarRule = cssSrc.match(/\.prompt-field\.framed\s+\.prompt-accordion-bar\.prompt-accordion-bottom\s*\{([^}]*)\}/)
  assert.ok(bottomBarRule, "FocusParameters.css defines .prompt-accordion-bottom framed rule")
  assert.equal(
    /padding-right\s*:/.test(bottomBarRule[1]),
    false,
    "framed .prompt-accordion-bottom must not reserve redundant right padding that starves preview text",
  )
  const accordionBarRule = cssSrc.match(/\.prompt-accordion-bar\s*\{([^}]*)\}/)
  assert.ok(accordionBarRule && /flex-wrap:\s*wrap/.test(accordionBarRule[1]), ".prompt-accordion-bar wraps on narrow frames")
  const previewRule = cssSrc.match(/\.prompt-accordion-preview\s*\{([^}]*)\}/)
  assert.ok(
    previewRule && /text-overflow:\s*ellipsis/.test(previewRule[1]) && /min-width:\s*0/.test(previewRule[1]),
    ".prompt-accordion-preview truncates cleanly with ellipsis",
  )
})
