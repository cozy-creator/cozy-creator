import assert from "node:assert/strict"
import fs from "node:fs"
import { stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

if (typeof globalThis.document === "undefined") {
  globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
}

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const srcDir = path.join(path.dirname(testsDir), "src")
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-auto-route-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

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
      if (!specifier.startsWith(".") && !specifier.startsWith("node:"))
        return `${head}${quote}${pathToFileURL(stubFor(head)).href}${quote}`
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
  AUTO_TOOL,
  AUTO_TOOL_HINT,
  AUTO_TOOL_LABEL,
  AUTO_TOOL_TOOLTIP,
  autoToolForKind,
  buildPinSetupPatch,
  formatAutoRouteSummary,
  formatParamValue,
  isAutoEligibleKind,
  isAutoTool,
  resolvePrimaryModelSlot,
  resolveToolLabel,
  shortModelName,
} = await loadTs("canvas/autoRoute.ts")
const { madeHere, makes, paints, toolName } = await loadTs("canvas/shown.ts")
const { enhancedModelKey } = await loadTs("canvas/rewrite.ts")
const { fieldsOf } = await loadTs("canvas/controls.ts")
const { modelSwitcherOptions, operationOf, paletteEntries, toolFitsNode } = await loadTs("canvas/palette.ts")
const { FACE_IDENTITY_FIELD, shouldShowFaceIdentity, supportsFaceIdentity } = await loadTs("canvas/faceIdentity.ts")
const {
  megapixelsFieldOf,
  partitionAssetEditFields,
  resolveMegapixelsBarSpec,
  shouldPromoteMegapixels,
} = await loadTs("canvas/megapixelsBar.ts")

const fluxTool = {
  id: "flux-2/image",
  package: "flux-2",
  package_title: "FLUX.2 Klein",
  function: "image",
  release: "1.0.0",
  name: "image_1",
  label: "FLUX.2 Klein",
  makes: "image",
  models: [{ slot: "model", default: "bfl/flux-2-klein", family: "flux-2", kind: "base" }],
  fields: [
    { field: "instructions", type: "prompt", label: "Instructions", required: true, takes: ["image"] },
    { field: "aspect_ratio", type: "shape", label: "Shape", auto: true },
    { field: "megapixels", type: "choice", label: "Megapixels", options: [1, 2, 4], default: 4 },
  ],
}

const sdxlTool = {
  id: "sdxl/image",
  package: "sdxl",
  package_title: "SDXL",
  function: "image",
  release: "0.4.0",
  name: "image_1",
  label: "Image",
  makes: "image",
  models: [
    { slot: "vae", default: "madebyollin/sdxl-vae", family: "sdxl", kind: "component" },
    { slot: "checkpoint", default: "stabilityai/sdxl-base", family: "sdxl", kind: "base" },
  ],
  fields: [
    { field: "prompt", type: "words", label: "Prompt", required: true },
    { field: "negative_prompt", type: "words", label: "Negative Prompt" },
    { field: "steps", type: "number", label: "Steps", default: 30 },
    { field: "cfg", type: "number", label: "CFG", default: 7 },
  ],
}

const videoTool = {
  id: "minimax-h3/generate",
  package: "minimax-h3",
  package_title: "MiniMax H3",
  function: "generate",
  release: "1.0.0",
  name: "shot_1",
  label: "Video",
  makes: "video",
  models: [{ slot: "segment.models.base_model", default: "minimax/h3-base", family: "minimax-h3", kind: "base" }],
  fields: [{ field: "instructions", type: "prompt", label: "Instructions", required: true }],
}

const audioTool = {
  id: "ace-step/audio",
  package: "ace-step",
  package_title: "ACE-Step",
  function: "audio",
  release: "1.0.0",
  name: "audio_1",
  label: "Music",
  makes: "audio",
  fields: [{ field: "instructions", type: "prompt", label: "Prompt", required: true }],
}

const llmTool = {
  id: "qwen-3/write",
  package: "qwen-3",
  package_title: "Qwen3",
  function: "write",
  release: "1.0.0",
  name: "text_1",
  label: "Write",
  makes: "text",
  fields: [{ field: "instructions", type: "prompt", label: "Prompt", required: true }],
}

const editTool = {
  id: "cozy/edit",
  package: "cozy",
  package_title: "Cozy",
  function: "edit",
  release: "",
  name: "edit_1",
  label: "Video Timeline",
  makes: "video",
  fields: [],
}

const autoImageTool = autoToolForKind("image")
const autoVideoTool = autoToolForKind("video")
const autoAudioTool = autoToolForKind("audio")

const allTools = new Map(
  [autoImageTool, editTool, fluxTool, sdxlTool, videoTool, audioTool, llmTool].map((t) => [t.id, t]),
)

// ─── 1. isAutoTool & enhancedModelKey parity with Rust ──────────────────────

test("isAutoTool matches cozy/auto variants and rejects explicit or local-edit tools", () => {
  assert.equal(isAutoTool("cozy/auto"), true)
  assert.equal(isAutoTool(" cozy/auto "), true)
  assert.equal(isAutoTool("_/cozy/auto"), true)
  assert.equal(isAutoTool("cozy/auto@1.0.0"), true)
  assert.equal(isAutoTool("_/cozy/auto@0.29.0"), true)
  assert.equal(isAutoTool("local/cozy/auto"), true)

  assert.equal(isAutoTool("cozy/edit"), false)
  assert.equal(isAutoTool("cozy"), false)
  assert.equal(isAutoTool("flux-2/image"), false)
  assert.equal(isAutoTool(""), false)
  assert.equal(isAutoTool(null), false)
  assert.equal(isAutoTool(undefined), false)

  assert.equal(isAutoEligibleKind("image"), true)
  assert.equal(isAutoEligibleKind("video"), true)
  assert.equal(isAutoEligibleKind("audio"), true)
  assert.equal(isAutoEligibleKind("text"), false)
  assert.equal(isAutoEligibleKind(undefined), false)
})

test("enhancedModelKey returns undefined for cozy/auto (matching Rust active_model_key) while preserving concrete keys", () => {
  assert.equal(enhancedModelKey("cozy/auto"), undefined)
  assert.equal(enhancedModelKey("_/cozy/auto@1.0.0"), undefined)
  assert.equal(enhancedModelKey("cozy/auto", { model: { ref: "org/ckpt" } }), undefined)
  assert.equal(enhancedModelKey("local/cozy/auto", "org/ckpt"), undefined)

  // Concrete and empty keys remain intact
  assert.equal(enhancedModelKey("sdxl/image"), "sdxl/image")
  assert.equal(enhancedModelKey("sdxl/image", { checkpoint: { ref: "crody/nova-anime-xl" } }), "sdxl/image@crody/nova-anime-xl")
  assert.equal(enhancedModelKey(""), "")
  assert.equal(enhancedModelKey(undefined), "")
})

// ─── 2. shown.ts: cozy/auto makes === true, madeHere === false ──────────────

test("shown.ts treats cozy/auto as generative (makes=true, madeHere=false) and scopes paints to image nodes", () => {
  assert.equal(madeHere("cozy/auto"), false)
  assert.equal(madeHere("_/cozy/auto"), false)
  assert.equal(madeHere("cozy/auto@1.0.0"), false)
  assert.equal(madeHere("cozy/edit"), true)
  assert.equal(madeHere("cozy"), true)

  const imgView = { name: "img_1", asset: { name: "img_1", kind: "image", tool: "cozy/auto" } }
  const vidView = { name: "vid_1", asset: { name: "vid_1", kind: "video", tool: "cozy/auto" } }
  const audView = { name: "aud_1", asset: { name: "aud_1", kind: "audio", tool: "cozy/auto" } }
  const editView = { name: "ed_1", asset: { name: "ed_1", kind: "video", tool: "cozy/edit" } }

  assert.equal(makes(imgView), true)
  assert.equal(makes(vidView), true)
  assert.equal(makes(audView), true)
  assert.equal(makes(editView), false)

  assert.equal(paints(imgView, allTools), true)
  assert.equal(paints(vidView, allTools), false)
  assert.equal(paints(audView, allTools), false)

  assert.equal(toolName(autoImageTool), "Auto")
})

// ─── 3. palette.ts: toolFitsNode, paletteEntries, & modelSwitcherOptions ────

test("palette.ts toolFitsNode allows cozy/auto on image, video, and audio nodes only, without polluting ToolPanel", () => {
  assert.equal(toolFitsNode(autoImageTool, { kind: "image" }), true)
  assert.equal(toolFitsNode(autoImageTool, { kind: "video" }), true)
  assert.equal(toolFitsNode(autoImageTool, { kind: "audio" }), true)
  assert.equal(toolFitsNode(autoImageTool, { kind: "text" }), false)

  // ToolPanel paletteEntries must NOT be polluted by cozy/auto
  assert.equal(operationOf(autoImageTool), null)
  const entries = paletteEntries([autoImageTool, editTool, fluxTool, sdxlTool, videoTool, llmTool])
  for (const entry of entries) {
    assert.equal(
      entry.variants.some((tool) => isAutoTool(tool.id)),
      false,
      `ToolPanel operation "${entry.key}" must not contain cozy/auto`,
    )
  }
})

test("palette.ts modelSwitcherOptions puts Auto at the top for image/video/audio cards and omits it for text & timeline", () => {
  for (const kind of ["image", "video", "audio"]) {
    const options = modelSwitcherOptions({ kind, tool: "cozy/auto" }, allTools)
    assert.ok(options.length >= 2, `${kind} switcher should include Auto plus concrete tools`)
    assert.equal(options[0].id, AUTO_TOOL)
    assert.equal(options[0].label, AUTO_TOOL_LABEL)
    assert.equal(options[0].hint, AUTO_TOOL_HINT)
    assert.equal(options[0].isAuto, true)
    assert.equal(options[0].tool.makes, kind)

    // No duplicate cozy/auto entries anywhere in the rest of the list
    assert.equal(
      options.slice(1).some((opt) => isAutoTool(opt.id) || opt.isAuto),
      false,
      `${kind} switcher must not duplicate Auto`,
    )
    // Video switcher must not include cozy/edit
    assert.equal(
      options.some((opt) => opt.id === "cozy/edit"),
      false,
      `${kind} switcher must exclude Video Timeline`,
    )
  }

  // Text / LLM cards do NOT get Auto
  const textOptions = modelSwitcherOptions({ kind: "text", tool: "qwen-3/write" }, allTools)
  assert.equal(textOptions.some((opt) => opt.isAuto || isAutoTool(opt.id)), false)
  assert.deepEqual(
    textOptions.map((opt) => opt.id),
    ["qwen-3/write"],
  )

  // Video Timeline does NOT get Auto
  const timelineOptions = modelSwitcherOptions(
    { kind: "video", tool: "cozy/edit", timeline: { fps: 24, tracks: [] } },
    allTools,
  )
  assert.equal(timelineOptions.some((opt) => opt.isAuto), false)
})

// ─── 4. formatAutoRouteSummary ──────────────────────────────────────────────

test("formatAutoRouteSummary formats default checkpoint, custom checkpoint, and 0/1/2 LoRAs cleanly", () => {
  const defaultNoLoras = formatAutoRouteSummary(
    {
      router_model: "qwen4-35b",
      tool: "flux-2/image",
      checkpoint: null,
      loras: [],
      params: {},
      prompt: "cinematic portrait",
    },
    allTools,
  )
  assert.equal(defaultNoLoras.toolLabel, "FLUX.2 Klein")
  assert.equal(defaultNoLoras.checkpointShort, null)
  assert.equal(defaultNoLoras.loraCount, 0)
  assert.equal(defaultNoLoras.text, "Auto chose: FLUX.2 Klein")

  const customOneLora = formatAutoRouteSummary(
    {
      tool: "_/sdxl/image@0.4.0",
      checkpoint: "crody/nova-anime-xl@2.0",
      loras: [{ model: "org/cel-shading-lora", strength: 0.75 }],
      params: { steps: 28, cfg: 6.5 },
      prompt: "1girl, cel shaded, masterpiece",
    },
    allTools,
  )
  assert.equal(customOneLora.toolLabel, "SDXL · Image")
  assert.equal(customOneLora.checkpointShort, "nova-anime-xl")
  assert.equal(customOneLora.loraCount, 1)
  assert.equal(customOneLora.text, "Auto chose: SDXL · Image · nova-anime-xl · +1 LoRA")

  const defaultTwoLoras = formatAutoRouteSummary(
    {
      tool: "flux-2/image",
      checkpoint: undefined,
      loras: [
        { model: "org/film-grain", strength: 0.6 },
        { model: "org/anamorphic-lens", strength: 0.8 },
      ],
      params: {},
      prompt: "neon rain alley",
    },
    allTools,
  )
  assert.equal(defaultTwoLoras.loraCount, 2)
  assert.equal(defaultTwoLoras.text, "Auto chose: FLUX.2 Klein · +2 LoRAs")

  // Unknown tool falls back to canonical tool ID cleanly
  const unknownTool = formatAutoRouteSummary(
    {
      tool: "_/custom-studio/render@1.2",
      checkpoint: "hf://org/my-ckpt.safetensors",
      loras: [],
      params: {},
      prompt: "studio lighting",
    },
    allTools,
  )
  assert.equal(unknownTool.toolLabel, "custom-studio/render")
  assert.equal(unknownTool.checkpointShort, "my-ckpt")
  assert.equal(unknownTool.text, "Auto chose: custom-studio/render · my-ckpt")
  assert.equal(shortModelName("hf://org/my-ckpt.safetensors@1"), "my-ckpt")
  assert.equal(resolveToolLabel("flux-2/image", [fluxTool]), "FLUX.2 Klein")
  assert.equal(formatParamValue(6.5), "6.5")
  assert.equal(formatParamValue("16:9"), "16:9")
})

// ─── 5. buildPinSetupPatch ──────────────────────────────────────────────────

test("buildPinSetupPatch produces exact concrete tool, primary-slot models, Calcifer lora array, and params without touching Original prompt", () => {
  assert.equal(resolvePrimaryModelSlot(sdxlTool), "checkpoint")
  assert.equal(resolvePrimaryModelSlot(fluxTool), "model")
  assert.equal(resolvePrimaryModelSlot(videoTool), "base_model")

  const patch = buildPinSetupPatch(
    {
      router_model: "qwen4-35b",
      tool: "_/sdxl/image@0.4.0",
      checkpoint: "crody/nova-anime-xl",
      loras: [
        { model: "org/anime-lineart", strength: 0.85 },
        { model: "org/soft-bloom", strength: null },
      ],
      params: {
        steps: 28,
        cfg: 6.5,
        aspect_ratio: "16:9",
        // Adversarial injection check: must NEVER overwrite user's Original prompt or platform fields
        instructions: "SHOULD NOT COPY",
        prompt: "SHOULD NOT COPY",
        negative_prompt: "SHOULD NOT COPY",
        enhanced: { bad: {} },
        tool: "evil/tool",
      },
      prompt: "1girl, neon cyberpunk alley, masterpiece",
      negative_prompt: "lowres, blurry",
      rationale: "Anime style best served by Nova Anime XL checkpoint.",
    },
    allTools,
  )

  assert.equal(patch.tool, "sdxl/image")
  assert.deepEqual(patch.fields, {
    steps: 28,
    cfg: 6.5,
    aspect_ratio: "16:9",
    models: { checkpoint: { ref: "crody/nova-anime-xl" } },
    lora: [
      { ref: "org/anime-lineart", strength: 0.85 },
      { ref: "org/soft-bloom" },
    ],
  })
  assert.equal("instructions" in patch.fields, false)
  assert.equal("prompt" in patch.fields, false)
  assert.equal("negative_prompt" in patch.fields, false)
  assert.equal("enhanced" in patch.fields, false)

  // Pinning must match #4502's enhanced[model_key] slot computed by Rust PR 3
  assert.equal(enhancedModelKey(patch.tool, patch.fields.models), "sdxl/image@crody/nova-anime-xl")

  // Default checkpoint & no LoRAs: omits models and lora cleanly
  const defaultPatch = buildPinSetupPatch(
    {
      tool: "flux-2/image",
      checkpoint: null,
      loras: [],
      params: { megapixels: 2 },
      prompt: "golden hour portrait",
    },
    allTools,
  )
  assert.equal(defaultPatch.tool, "flux-2/image")
  assert.deepEqual(defaultPatch.fields, { megapixels: 2 })
  assert.equal("models" in defaultPatch.fields, false)
  assert.equal("lora" in defaultPatch.fields, false)

  // Unknown tool falls back to primary slot "model" when checkpoint is set
  const fallbackSlotPatch = buildPinSetupPatch(
    {
      tool: "uninstalled/gen",
      checkpoint: "org/custom-ckpt",
      loras: [],
      params: {},
      prompt: "hello",
    },
    allTools,
  )
  assert.equal(fallbackSlotPatch.tool, "uninstalled/gen")
  assert.deepEqual(fallbackSlotPatch.fields, { models: { model: { ref: "org/custom-ckpt" } } })
})

// ─── 6. FaceIdentityControl & MegapixelsBarControl on cozy/auto ─────────────

test("cozy/auto image cards support MegapixelsBarControl and FaceIdentityControl while video/audio get their own fields", () => {
  const imageAsset = { name: "scene_1", kind: "image", tool: "cozy/auto", fields: {} }
  const videoAsset = { name: "shot_1", kind: "video", tool: "cozy/auto", fields: {} }
  const audioAsset = { name: "sfx_1", kind: "audio", tool: "cozy/auto", fields: {} }

  const imgFields = fieldsOf(imageAsset, allTools)
  const vidFields = fieldsOf(videoAsset, allTools)
  const audFields = fieldsOf(audioAsset, allTools)

  assert.ok(imgFields.some((f) => f.field === "megapixels"))
  assert.ok(imgFields.some((f) => f.field === "aspect_ratio"))
  assert.ok(imgFields.some((f) => f.field === FACE_IDENTITY_FIELD))
  assert.equal(vidFields.some((f) => f.field === "megapixels"), false)
  assert.ok(vidFields.some((f) => f.field === "duration"))
  assert.ok(audFields.some((f) => f.field === "duration"))
  assert.equal(audFields.some((f) => f.field === "aspect_ratio"), false)

  // MegapixelsBarControl promotion on cozy/auto image card
  const focusComposing = { here: true, hereWords: true, placing: false, asset: imageAsset }
  const mpField = megapixelsFieldOf(imgFields)
  assert.ok(mpField, "cozy/auto image exposes promotable megapixels field")
  assert.equal(shouldPromoteMegapixels(focusComposing, mpField), true)
  const mpSpec = resolveMegapixelsBarSpec(mpField, undefined)
  assert.equal(mpSpec?.mode, "continuous")
  assert.equal(mpSpec?.isAuto, true)
  const partitioned = partitionAssetEditFields(focusComposing, imgFields, [imgFields[0]], {}, true)
  assert.equal(
    partitioned.parameters.some((f) => f.field === "megapixels"),
    false,
    "promoted megapixels is not duplicated in bottom AssetEdit parameters",
  )

  // FaceIdentityControl compatibility on cozy/auto image vs video cards
  assert.equal(supportsFaceIdentity(autoImageTool), true)
  assert.equal(supportsFaceIdentity(autoVideoTool), false)
  assert.equal(supportsFaceIdentity(autoAudioTool), false)

  const resolveKind = (mention) => (mention === "hero" ? "image" : mention === "notes" ? "text" : undefined)

  assert.equal(
    shouldShowFaceIdentity({
      view: focusComposing,
      tool: autoImageTool,
      fields: imgFields,
      values: { instructions: "A dramatic portrait of <hero> in neon rain" },
      resolveKind,
    }),
    true,
    "shows Match faces when cozy/auto image prompt mentions a plain <name> image ref",
  )
  assert.equal(
    shouldShowFaceIdentity({
      view: focusComposing,
      tool: autoImageTool,
      fields: imgFields,
      values: { instructions: "A landscape with no image references" },
      resolveKind,
    }),
    false,
    "hides Match faces on pure T2I cozy/auto prompt",
  )
  assert.equal(
    shouldShowFaceIdentity({
      view: focusComposing,
      tool: autoImageTool,
      fields: imgFields,
      values: { instructions: "Relight <edit:hero> at sunset" },
      resolveKind,
    }),
    false,
    "hides Match faces when only <edit:name> target is present",
  )
  assert.equal(
    shouldShowFaceIdentity({
      view: focusComposing,
      tool: autoVideoTool,
      fields: vidFields,
      values: { instructions: "<hero> walks down the street" },
      resolveKind,
    }),
    false,
    "hides Match faces on cozy/auto video cards",
  )
})

// ─── 7. UI Component, CSS, Case-Safety, & Copy Hygiene Invariants ───────────

test("ToolLine, AutoRouteBadge, PromptRewriteBar, AssetEdit, CanvasStore, and CSS wire Auto UI cleanly", () => {
  const toolLineSrc = fs.readFileSync(path.join(srcDir, "canvas/ToolLine.tsx"), "utf8")
  const badgeSrc = fs.readFileSync(path.join(srcDir, "canvas/AutoRouteBadge.tsx"), "utf8")
  const rewriteBarSrc = fs.readFileSync(path.join(srcDir, "canvas/PromptRewriteBar.tsx"), "utf8")
  const assetEditSrc = fs.readFileSync(path.join(srcDir, "canvas/AssetEdit.tsx"), "utf8")
  const storeSrc = fs.readFileSync(path.join(srcDir, "canvas/CanvasStore.ts"), "utf8")
  const cssSrc = fs.readFileSync(path.join(srcDir, "canvas/FocusParameters.css"), "utf8")

  // ToolLine invariants
  assert.ok(toolLineSrc.includes("AUTO_TOOL_TOOLTIP"), "ToolLine uses Auto (Qwen4-35B) tooltip")
  assert.ok(AUTO_TOOL_TOOLTIP.includes("Auto (Qwen4-35B)"), "AUTO_TOOL_TOOLTIP includes Auto (Qwen4-35B)")
  assert.ok(toolLineSrc.includes("store.setTool(name, nextToolId)"), "ToolLine switches models via store.setTool")
  assert.ok(toolLineSrc.includes("!auto && <ModelsButton"), "ToolLine hides Overrides button for cozy/auto")
  assert.ok(toolLineSrc.includes("!auto && <ModelConfig"), "ToolLine hides manual ModelConfig for cozy/auto")
  assert.ok(toolLineSrc.includes("<AutoRouteBadge name={name} view={view} />"), "ToolLine mounts AutoRouteBadge")

  // AutoRouteBadge invariants
  assert.ok(badgeSrc.includes("formatAutoRouteSummary"), "AutoRouteBadge formats collapsed summary pill")
  assert.ok(badgeSrc.includes("buildPinSetupPatch"), "AutoRouteBadge builds pin setup patch")
  assert.ok(badgeSrc.includes("store.pinAutoSetup(name, patch)"), "AutoRouteBadge applies pin patch via CanvasStore")
  assert.ok(badgeSrc.includes("Pin this setup"), "AutoRouteBadge exposes 1-click Pin this setup button")
  assert.ok(badgeSrc.includes("Compiled Prompt"), "AutoRouteBadge displays Compiled Prompt")
  assert.ok(badgeSrc.includes("Negative prompt"), "AutoRouteBadge displays Negative prompt when present")
  assert.ok(badgeSrc.includes("canvas-control"), "AutoRouteBadge marks interactive elements with canvas-control")

  // PromptRewriteBar & AssetEdit hide Rewrite accordion for cozy/auto
  assert.ok(assetEditSrc.includes("!isAutoTool(view.asset?.tool)"), "AssetEdit disables rewritable wrapper on cozy/auto")
  assert.ok(rewriteBarSrc.includes("const autoTool = isAutoTool(view.asset?.tool)"), "PromptRewriteBar guards cozy/auto")
  assert.ok(storeSrc.includes("pinAutoSetup("), "CanvasStore exposes pinAutoSetup")

  // CSS light + dark theme tokens and reduced motion
  for (const selector of [
    ".tool-switcher-menu",
    ".image-tool-auto-chip",
    ".auto-route-pill",
    ".auto-route-drawer",
    ".auto-route-pin",
    ':root[data-theme="dark"] .auto-route-pill',
    "@media (prefers-reduced-motion: reduce)",
  ]) {
    assert.ok(cssSrc.includes(selector), `FocusParameters.css defines ${selector}`)
  }

  // Zero "Owner decision" strings in any user-facing UI file
  for (const [label, content] of [
    ["autoRoute.ts", fs.readFileSync(path.join(srcDir, "canvas/autoRoute.ts"), "utf8")],
    ["AutoRouteBadge.tsx", badgeSrc],
    ["ToolLine.tsx", toolLineSrc],
    ["FocusParameters.css", cssSrc],
  ]) {
    assert.equal(/owner decision/i.test(content), false, `${label} must not contain owner-decision strings`)
  }

  // Case-safety check across web/app/src/canvas/ (macOS/Windows build.sh collision guard)
  const canvasFiles = fs.readdirSync(path.join(srcDir, "canvas"))
  const lowerSeen = new Map()
  for (const entry of canvasFiles) {
    const key = entry.toLowerCase()
    assert.equal(lowerSeen.has(key), false, `Case collision in src/canvas/: ${entry} vs ${lowerSeen.get(key)}`)
    lowerSeen.set(key, entry)
  }
})
