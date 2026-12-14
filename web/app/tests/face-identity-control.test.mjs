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
const repoRoot = path.resolve(testsDir, "..", "..", "..")
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-face-id-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const reactStub = path.join(tmpDir, "__react_stub.mjs")
fs.writeFileSync(reactStub, "export const useSyncExternalStore = (_sub, get) => get();\n")

let stubId = 0
function stubFor(importLine) {
  const names = [...(importLine.match(/\{([^}]+)\}/)?.[1] ?? "").split(",")].map((s) => s.trim().split(/\s+as\s+/)[0].trim()).filter(Boolean)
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
      const names = [...src.matchAll(/^export\s+(?:async\s+)?(?:const|let|function|class)\s+([A-Za-z_$][\w$]*)/gm)].map((m) => m[1])
      fs.mkdirSync(path.dirname(target), { recursive: true })
      fs.writeFileSync(target, names.map((n) => `export const ${n} = () => undefined;`).join("\n") + "\n")
      return target
    }
    let js = stripTypeScriptTypes(fs.readFileSync(file, "utf8"), { mode: "strip" })
    js = js.replace(/^(\s*import\b[^;\n]*?\bfrom\s+)(["'])([^"']+)\2/gm, (whole, head, quote, specifier) => {
      if (specifier === "react") return `${head}${quote}${pathToFileURL(reactStub).href}${quote}`
      if (!specifier.startsWith(".") && !specifier.startsWith("node:")) return `${head}${quote}${pathToFileURL(stubFor(head)).href}${quote}`
      if (!specifier.startsWith(".")) return whole
      const base = path.resolve(path.dirname(file), specifier)
      const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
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
  FACE_IDENTITY_FIELD,
  FACE_IDENTITY_LOCK_TOOLTIP,
  FACE_IDENTITY_REFINE_TOOLTIP,
  hasPlainImageReference,
  isMatchFacesOn,
  isStrongLockOn,
  parseFaceIdentity,
  plainPromptMentions,
  shouldShowFaceIdentity,
  supportsFaceIdentity,
  toggleMatchFaces,
  toggleStrongLock,
} = await loadTs("canvas/faceIdentityControl.ts")
const { OWN, fromFields, heldBeyond } = await loadTs("canvas/controls.ts")
const { partitionAssetEditFields } = await loadTs("canvas/megapixelsBar.ts")
const { modelLabel, operationOf, paletteEntries, toolFitsNode } = await loadTs("canvas/palette.ts")
const { goingOn } = await loadTs("canvas/toolchange.ts")

const focusComposing = { here: true, hereWords: true, placing: false }
const focusViewing = { here: true, hereWords: false, placing: false }
const onCanvas = { here: false, hereWords: false, placing: false }
const placing = { here: true, hereWords: true, placing: true }

const fluxTool = {
  id: "flux-2/image",
  package: "flux-2",
  package_title: "FLUX.2 Klein",
  function: "image",
  release: "1.0.0",
  name: "image_1",
  label: "FLUX.2 Klein",
  makes: "image",
  fields: [
    { field: "instructions", type: "prompt", label: "Instructions", required: true, takes: ["image"] },
    { field: "aspect_ratio", type: "shape", label: "Shape", auto: true },
    { field: "megapixels", type: "choice", label: "Megapixels", options: [1, 2, 4], default: 4 },
  ],
}

const qwenImageTool = {
  id: "qwen-image-2/image",
  package: "qwen-image-2",
  package_title: "Qwen Image 2",
  function: "image",
  release: "1.0.0",
  name: "image_1",
  label: "Image",
  makes: "image",
  fields: [
    { field: "instructions", type: "prompt", label: "Instructions", required: true, takes: ["image"] },
    { field: "aspect_ratio", type: "shape", label: "Shape", auto: true },
  ],
}

const qwenUpscaleTool = {
  id: "qwen-image-2/upscale",
  package: "qwen-image-2",
  package_title: "Qwen Image 2",
  function: "upscale",
  release: "1.0.0",
  name: "image_1",
  label: "Upscale",
  makes: "image",
  fields: [
    { field: "image", type: "slot", label: "Image", accept: "image", required: true },
    { field: "prompt", type: "prompt", label: "Prompt", takes: ["image"] },
  ],
}

const refineFacesTool = {
  id: "face-identity/refine_faces",
  package: "face-identity",
  package_title: "Face Identity",
  function: "refine_faces",
  release: "0.1.0",
  name: "image_1",
  label: "Refine faces",
  makes: "image",
  fields: [
    { field: "image", type: "slot", label: "Image", accept: "image", required: true },
    { field: "references", type: "slot", label: "References", accept: "image", multiple: true },
    { field: "strength", type: "number", label: "Strength", min: 0, max: 1, default: 0.45 },
  ],
}

const swapFaceTool = {
  id: "face-identity/swap_face",
  package: "face-identity",
  package_title: "Face Identity",
  function: "swap_face",
  release: "0.1.0",
  name: "image_1",
  label: "Swap face",
  makes: "image",
  fields: [
    { field: "image", type: "slot", label: "Image", accept: "image", required: true },
    { field: "references", type: "slot", label: "References", accept: "image", multiple: true, required: true },
    { field: "strength", type: "number", label: "Strength", min: 0, max: 1, default: 1.0 },
  ],
}

const birefnetTool = {
  id: "birefnet/remove_background",
  package: "birefnet",
  package_title: "BiRefNet",
  function: "remove_background",
  release: "0.10.1",
  name: "image_1",
  label: "Remove background",
  makes: "image",
  fields: [{ field: "image", type: "slot", label: "Image", accept: "image", required: true }],
}

const upscaleTool = {
  id: "upscale-models/upscale_image",
  package: "upscale-models",
  package_title: "Upscale Models",
  function: "upscale_image",
  release: "0.1.0",
  name: "image_1",
  label: "Upscale",
  makes: "image",
  fields: [{ field: "image", type: "slot", label: "Image", accept: "image", required: true }],
}

const videoTool = {
  id: "minimax-h3/generate",
  package: "minimax-h3",
  package_title: "MiniMax H3",
  function: "generate",
  release: "1.0.0",
  name: "shot_1",
  label: "Generate",
  makes: "video",
  fields: [{ field: "summary", type: "prompt", label: "Summary", takes: ["image", "video"] }],
}

const kinds = new Map([
  ["person_1", "image"],
  ["person_1.2", "image"],
  ["hero", "image"],
  ["scene", "image"],
  ["orbit:90deg", "image"],
  ["orbit:90deg-180deg", "video"],
  ["script_text", "text"],
  ["clip_video", "video"],
  ["voice_audio", "audio"],
])
const resolveKind = (mention) => kinds.get(mention)

test("parseFaceIdentity, state helpers, and toggle transitions cover off -> refine -> lock -> refine -> off", () => {
  assert.equal(FACE_IDENTITY_FIELD, "face_identity")

  assert.equal(parseFaceIdentity(undefined), "off")
  assert.equal(parseFaceIdentity(null), "off")
  assert.equal(parseFaceIdentity(""), "off")
  assert.equal(parseFaceIdentity("off"), "off")
  assert.equal(parseFaceIdentity("OFF"), "off")
  assert.equal(parseFaceIdentity("invalid"), "off")
  assert.equal(parseFaceIdentity(42), "off")

  assert.equal(parseFaceIdentity("refine"), "refine")
  assert.equal(parseFaceIdentity(" Refine "), "refine")
  assert.equal(parseFaceIdentity("lock"), "lock")
  assert.equal(parseFaceIdentity("LOCK"), "lock")

  assert.equal(isMatchFacesOn("off"), false)
  assert.equal(isMatchFacesOn("refine"), true)
  assert.equal(isMatchFacesOn("lock"), true)

  assert.equal(isStrongLockOn("off"), false)
  assert.equal(isStrongLockOn("refine"), false)
  assert.equal(isStrongLockOn("lock"), true)

  // Full toggle cycle: off -> refine -> lock -> refine -> off
  let current = undefined
  current = toggleMatchFaces(current)
  assert.equal(current, "refine")
  assert.equal(isMatchFacesOn(parseFaceIdentity(current)), true)
  assert.equal(isStrongLockOn(parseFaceIdentity(current)), false)

  current = toggleStrongLock(current)
  assert.equal(current, "lock")
  assert.equal(isMatchFacesOn(parseFaceIdentity(current)), true)
  assert.equal(isStrongLockOn(parseFaceIdentity(current)), true)

  current = toggleStrongLock(current)
  assert.equal(current, "refine")
  assert.equal(isStrongLockOn(parseFaceIdentity(current)), false)

  current = toggleMatchFaces(current)
  assert.equal(current, null)
  assert.equal(parseFaceIdentity(current), "off")
  assert.equal(isMatchFacesOn(parseFaceIdentity(current)), false)

  // Turning off directly from lock also clears back to null/off.
  assert.equal(toggleMatchFaces("lock"), null)
})

test("visibility hides for pure T2I, lone <edit:name>, and non-image mentions; shows for plain image refs", () => {
  // 1. Pure T2I prompt -> hidden
  assert.equal(
    shouldShowFaceIdentity({
      view: focusComposing,
      tool: fluxTool,
      values: { instructions: "A cinematic mountain sunrise in golden hour" },
      resolveKind,
    }),
    false,
  )

  // 2. Lone <edit:hero> (and uppercase / versioned edit target) -> hidden
  for (const prompt of [
    "Change lighting on <edit:hero> to sunset",
    "Relight <EDIT:hero.2> with soft studio glow",
    "<edit:scene> add autumn leaves",
  ]) {
    assert.deepEqual(plainPromptMentions(fluxTool.fields, { instructions: prompt }), [])
    assert.equal(
      shouldShowFaceIdentity({
        view: focusComposing,
        tool: fluxTool,
        values: { instructions: prompt },
        resolveKind,
      }),
      false,
      `lone edit prompt should hide control: ${prompt}`,
    )
  }

  // 3. <edit:scene> featuring <person_1> -> visible (<person_1> is a plain image ref!)
  assert.deepEqual(
    plainPromptMentions(fluxTool.fields, { instructions: "<edit:scene> featuring <person_1> smiling" }),
    ["person_1"],
  )
  assert.equal(
    shouldShowFaceIdentity({
      view: focusComposing,
      tool: fluxTool,
      values: { instructions: "<edit:scene> featuring <person_1> smiling" },
      resolveKind,
    }),
    true,
  )

  // 4. Plain <person_1>, versioned <person_1.2>, and single-angle orbit <orbit:90deg> -> visible
  for (const prompt of [
    "Portrait of <person_1> in a rainy Tokyo alley",
    "Close-up of <person_1.2> wearing a wool coat",
    "Studio portrait matching <orbit:90deg>",
    "Place <hero> beside <edit:hero>",
  ]) {
    assert.equal(
      shouldShowFaceIdentity({
        view: focusComposing,
        tool: fluxTool,
        values: { instructions: prompt },
        resolveKind,
      }),
      true,
      `plain image reference should show control: ${prompt}`,
    )
  }

  // 5. Non-image asset mentions (<script_text>, <clip_video>, <voice_audio>, <orbit:90deg-180deg>, unknown, slot-prefixed) -> hidden
  for (const prompt of [
    "Follow notes from <script_text>",
    "Storyboard frame from <clip_video>",
    "Visual inspired by <voice_audio>",
    "From orbit clip <orbit:90deg-180deg>",
    "Reference <missing_asset>",
    "Use <first-frame:person_1> only",
  ]) {
    assert.equal(
      shouldShowFaceIdentity({
        view: focusComposing,
        tool: fluxTool,
        values: { instructions: prompt },
        resolveKind,
      }),
      false,
      `non-image or slot mention must keep control hidden: ${prompt}`,
    )
  }

  // 6. Focus view states: only shown when composing in Focus
  assert.equal(
    shouldShowFaceIdentity({
      view: focusViewing,
      tool: fluxTool,
      values: { instructions: "Portrait of <person_1>" },
      resolveKind,
    }),
    false,
  )
  assert.equal(
    shouldShowFaceIdentity({
      view: onCanvas,
      tool: fluxTool,
      values: { instructions: "Portrait of <person_1>" },
      resolveKind,
    }),
    false,
  )
  assert.equal(
    shouldShowFaceIdentity({
      view: placing,
      tool: fluxTool,
      values: { instructions: "Portrait of <person_1>" },
      resolveKind,
    }),
    false,
  )
})

test("saved non-off face_identity stays visible without plain refs so users can turn it off cleanly", () => {
  // Saved "refine" or "lock" on pure T2I or lone <edit:hero> stays visible until turned off.
  for (const saved of ["refine", "lock", "Refine", "LOCK"]) {
    assert.equal(
      shouldShowFaceIdentity({
        view: focusComposing,
        tool: fluxTool,
        values: { instructions: "Pure text prompt after removing mention", face_identity: saved },
        resolveKind,
      }),
      true,
      `saved face_identity=${saved} must stay visible so user can turn it off`,
    )
    assert.equal(
      shouldShowFaceIdentity({
        view: focusComposing,
        tool: fluxTool,
        values: { instructions: "Relight <edit:hero>", face_identity: saved },
        resolveKind,
      }),
      true,
    )
  }

  // Once toggled off (null or "off"), it disappears immediately when no plain image reference exists.
  for (const cleared of [null, undefined, "off"]) {
    assert.equal(
      shouldShowFaceIdentity({
        view: focusComposing,
        tool: fluxTool,
        values: { instructions: "Pure text prompt", face_identity: cleared },
        resolveKind,
      }),
      false,
    )
  }

  // Bound prompt object with image reference is also detected cleanly.
  assert.equal(
    hasPlainImageReference(
      fluxTool.fields,
      { instructions: { text: "Portrait", references: [{ type: "image", file: "sha256:abc" }] } },
      resolveKind,
    ),
    true,
  )
  assert.equal(
    hasPlainImageReference(
      fluxTool.fields,
      { instructions: { text: "Notes", references: [{ type: "text", file: "sha256:abc" }] } },
      resolveKind,
    ),
    false,
  )
})

test("supportsFaceIdentity includes prompt-bearing image generators and excludes post-processors, upscalers, and non-image tools", () => {
  assert.equal(supportsFaceIdentity(fluxTool), true)
  assert.equal(supportsFaceIdentity(qwenImageTool), true)

  assert.equal(supportsFaceIdentity(undefined), false)
  assert.equal(supportsFaceIdentity(refineFacesTool), false)
  assert.equal(supportsFaceIdentity(swapFaceTool), false)
  assert.equal(supportsFaceIdentity(birefnetTool), false)
  assert.equal(supportsFaceIdentity(upscaleTool), false)
  assert.equal(supportsFaceIdentity(qwenUpscaleTool), false)
  assert.equal(supportsFaceIdentity(videoTool), false)

  // Even if a card holds face_identity="lock", switching to refine_faces/birefnet/upscale hides the toggle.
  for (const unsupported of [refineFacesTool, swapFaceTool, birefnetTool, upscaleTool, qwenUpscaleTool, videoTool]) {
    assert.equal(
      shouldShowFaceIdentity({
        view: focusComposing,
        tool: unsupported,
        values: { instructions: "<person_1>", prompt: "<person_1>", face_identity: "lock" },
        resolveKind,
      }),
      false,
      `${unsupported.id} must never show Match faces toggle`,
    )
  }

  // Verify against real builtin image manifests on disk.
  for (const [manifest, ep, expected] of [
    ["flux-2.json", "image", true],
    ["flux.3-klein.json", "image", true],
    ["qwen-image-2.json", "image", true],
    ["ideogram-4-6.json", "image", true],
    ["minimax-h3-image.json", "generate", true],
    ["p-h3-image.json", "generate", true],
    ["fibo-2.json", "image", true],
    ["sdxl.json", "image", true],
    ["anima.json", "image", true],
    ["krea-2.json", "image", true],
    ["moss-image.json", "image", true],
    ["hunyuan-image-3.json", "image", true],
    ["birefnet.json", "remove_background", false],
    ["upscale-models.json", "upscale_image", false],
    ["qwen-image-2.json", "upscale", false],
    ["flux-2.json", "upscale", false],
  ]) {
    const doc = JSON.parse(fs.readFileSync(path.join(repoRoot, "crates/api/builtins", manifest), "utf8"))
    const entry = doc.entrypoints.find((e) => e.name === ep)
    assert.ok(entry, `${manifest} missing ${ep}`)
    const pkg = manifest.replace(/\.json$/, "")
    const fields = entry.request.fields.map((f) => {
      const t = f.type?.union ? f.type.union.find((b) => b !== "null") : f.type
      if (t?.prompt) return { field: f.name, type: "prompt", label: f.name, takes: t.prompt }
      if (t?.asset) return { field: f.name, type: "slot", label: f.name, accept: t.asset, required: f.wire === "required" }
      return { field: f.name, type: "words", label: f.name }
    })
    const tool = {
      id: `${pkg}/${ep}`,
      package: pkg,
      package_title: pkg,
      function: ep,
      release: "1",
      name: "image_1",
      label: entry.tool?.label ?? ep,
      makes: entry.tool?.named ?? "image",
      fields,
    }
    assert.equal(supportsFaceIdentity(tool), expected, `${manifest}/${ep} supportsFaceIdentity`)
  }
})

test("controls.OWN preserves face_identity across image model switches and prevents raw HeldLine in AssetEdit", () => {
  assert.ok(OWN.includes("face_identity"), "OWN must include face_identity")

  const fields = { instructions: "<person_1> golden hour portrait", face_identity: "lock", megapixels: 4 }
  assert.deepEqual(heldBeyond(fields, fluxTool.fields), [])
  assert.equal(fromFields(fields).some((f) => f.field === "face_identity"), false)

  const partitioned = partitionAssetEditFields(focusComposing, fluxTool.fields, [fluxTool.fields[0]], fields, true)
  assert.deepEqual(partitioned.beyond, [])
  assert.equal(partitioned.hasContent, false)

  // Switching image models keeps face_identity intact.
  const asset = {
    name: "portrait_1",
    standing: "missing",
    kind: "image",
    noun: "version",
    tool: fluxTool.id,
    versions: 0,
    status: "no version yet",
    fields,
  }
  const swapped = goingOn(asset, fields, fluxTool, qwenImageTool)
  assert.equal("face_identity" in swapped.fields, false, "swap must not null out face_identity")
  assert.equal(swapped.row.fields.face_identity, "lock", "swap must preserve saved face_identity")
})

test("palette groups face-identity/refine_faces and face-identity/swap_face cleanly under Image", () => {
  assert.equal(operationOf(refineFacesTool), "image")
  assert.equal(operationOf(swapFaceTool), "image")
  assert.equal(modelLabel(refineFacesTool), "Refine faces")
  assert.equal(modelLabel(swapFaceTool), "Swap face")

  const entries = paletteEntries([fluxTool, qwenImageTool, birefnetTool, refineFacesTool, swapFaceTool, upscaleTool])
  const imageEntry = entries.find((entry) => entry.key === "image")
  assert.ok(imageEntry, "Image palette group exists")

  const ids = imageEntry.variants.map((t) => t.id)
  assert.ok(ids.includes("face-identity/refine_faces"), "Refine faces appears under Image")
  assert.ok(ids.includes("face-identity/swap_face"), "Swap face appears under Image")
  assert.equal(imageEntry.labels.get("face-identity/refine_faces"), "Refine faces")
  assert.equal(imageEntry.labels.get("face-identity/swap_face"), "Swap face")

  // Post-processing tools sort cleanly after image generators.
  assert.ok(ids.indexOf("flux-2/image") < ids.indexOf("face-identity/refine_faces"))
  assert.ok(ids.indexOf("qwen-image-2/image") < ids.indexOf("face-identity/swap_face"))

  // Both standalone tools attach cleanly to image nodes.
  const imageAsset = { name: "photo_1", kind: "image" }
  const videoAsset = { name: "clip_1", kind: "video" }
  assert.equal(toolFitsNode(refineFacesTool, imageAsset), true)
  assert.equal(toolFitsNode(swapFaceTool, imageAsset), true)
  assert.equal(toolFitsNode(refineFacesTool, videoAsset), false)
  assert.equal(toolFitsNode(swapFaceTool, videoAsset), false)
})

test("FaceIdentityControl.tsx and ToolLine.tsx wire Match faces, Strong lock, and tooltips cleanly", () => {
  const controlSrc = fs.readFileSync(path.join(srcDir, "canvas/FaceIdentityControl.tsx"), "utf8")
  const toolLineSrc = fs.readFileSync(path.join(srcDir, "canvas/ToolLine.tsx"), "utf8")

  assert.ok(toolLineSrc.includes("FaceIdentityControl"), "ToolLine imports and mounts FaceIdentityControl")
  assert.ok(toolLineSrc.includes("<FaceIdentityControl name={name} view={view} />"))
  assert.ok(controlSrc.includes("Match faces"), "primary toggle renders Match faces label")
  assert.ok(controlSrc.includes("Strong lock"), "secondary pill renders Strong lock label")
  assert.ok(controlSrc.includes("aria-pressed"), "toggle buttons expose aria-pressed")
  assert.ok(controlSrc.includes("FACE_IDENTITY_REFINE_TOOLTIP"))
  assert.ok(controlSrc.includes("FACE_IDENTITY_LOCK_TOOLTIP"))
  assert.equal(FACE_IDENTITY_REFINE_TOOLTIP, "Refine: zoomed face detailer (natural lighting)")
  assert.equal(FACE_IDENTITY_LOCK_TOOLTIP, "Strong lock: post-gen face swap for strict likeness")
})
