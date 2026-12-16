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
  FACE_IDENTITY_LABELS,
  FACE_IDENTITY_LOCK_TOOLTIP,
  FACE_IDENTITY_MODES,
  FACE_IDENTITY_OFF_TOOLTIP,
  FACE_IDENTITY_REFINE_TOOLTIP,
  activeFaceReferences,
  buildFaceRefTogglePatch,
  computeAnchoredMenuPlacement,
  effectiveFaceValues,
  faceIdentityWriteValue,
  faceRefKey,
  hasPlainImageReference,
  isFaceIdentityTool,
  isMatchFacesOn,
  isStrongLockOn,
  parseFaceIdentity,
  plainPromptMentions,
  primaryImagePromptTarget,
  projectMediaCandidates,
  shouldShowFaceIdentity,
  supportsFaceIdentity,
  toggleFaceReferenceInText,
  toggleMatchFaces,
  toggleStrongLock,
} = await loadTs("canvas/faceIdentity.ts")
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
  label: "Shot",
  makes: "video",
  fields: [
    { field: "summary", type: "prompt", label: "Summary", takes: ["audio", "image", "video"] },
    {
      field: "beats",
      type: "group",
      list: true,
      label: "Beats",
      members: [{ field: "description", type: "prompt", label: "Description", takes: ["audio", "image", "video"] }],
    },
  ],
}

const orbitTool = {
  id: "orbit/orbit",
  package: "orbit",
  package_title: "Orbit",
  function: "orbit",
  release: "1.0.0",
  name: "orbit_1",
  label: "Orbit",
  makes: "video",
  fields: [{ field: "instructions", type: "prompt", label: "Instructions", takes: ["image"] }],
}

const relayVsrTool = {
  id: "relayvsr/upscale",
  package: "relayvsr",
  package_title: "RelayVSR",
  function: "upscale",
  release: "1.0.0",
  name: "video_1",
  label: "Upscale",
  makes: "video",
  fields: [{ field: "video", type: "slot", label: "Video", accept: "video", required: true }],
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

test("parseFaceIdentity, state helpers, and mode write values cover off -> refine -> lock -> refine -> off", () => {
  assert.equal(FACE_IDENTITY_FIELD, "face_identity")
  assert.deepEqual(FACE_IDENTITY_MODES, ["off", "refine", "lock"])
  assert.deepEqual(FACE_IDENTITY_LABELS, { off: "Off", refine: "Refine", lock: "Lock" })
  assert.equal(faceIdentityWriteValue("off"), null)
  assert.equal(faceIdentityWriteValue("refine"), "refine")
  assert.equal(faceIdentityWriteValue("lock"), "lock")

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

test("supportsFaceIdentity includes prompt-bearing image & video generators and excludes post-processors, upscalers, and unsupported tools", () => {
  assert.equal(supportsFaceIdentity(fluxTool), true)
  assert.equal(supportsFaceIdentity(qwenImageTool), true)
  assert.equal(supportsFaceIdentity(videoTool), true)

  assert.equal(isFaceIdentityTool(refineFacesTool), true)
  assert.equal(isFaceIdentityTool(swapFaceTool), true)
  assert.equal(isFaceIdentityTool("face-identity/refine_faces"), true)
  assert.equal(isFaceIdentityTool("face-identity/swap_face"), true)
  assert.equal(isFaceIdentityTool(fluxTool), false)

  assert.equal(supportsFaceIdentity(undefined), false)
  assert.equal(supportsFaceIdentity(refineFacesTool), false)
  assert.equal(supportsFaceIdentity(swapFaceTool), false)
  assert.equal(supportsFaceIdentity(birefnetTool), false)
  assert.equal(supportsFaceIdentity(upscaleTool), false)
  assert.equal(supportsFaceIdentity(qwenUpscaleTool), false)
  assert.equal(supportsFaceIdentity(orbitTool), false)
  assert.equal(supportsFaceIdentity(relayVsrTool), false)

  // Video generation cards show Face: Off / Refine / Lock when mentioning an image ref or when image candidates exist.
  assert.equal(
    shouldShowFaceIdentity({
      view: focusComposing,
      tool: videoTool,
      values: { summary: "Tracking shot of <person_1> walking through a market" },
      resolveKind,
    }),
    true,
  )
  assert.equal(
    shouldShowFaceIdentity({
      view: focusComposing,
      tool: videoTool,
      values: { beats: [{ description: "Close-up on <hero> smiling" }] },
      resolveKind,
    }),
    true,
  )
  assert.equal(
    shouldShowFaceIdentity({
      view: focusComposing,
      tool: videoTool,
      values: { summary: "Empty street in rain" },
      resolveKind,
      hasImageCandidates: true,
    }),
    true,
  )
  assert.equal(
    shouldShowFaceIdentity({
      view: focusComposing,
      tool: videoTool,
      values: { summary: "Empty street in rain" },
      resolveKind,
      hasImageCandidates: false,
    }),
    false,
  )

  // Even if a card holds face_identity="lock", switching to refine_faces/birefnet/upscale/orbit/relayvsr hides the toggle.
  for (const unsupported of [refineFacesTool, swapFaceTool, birefnetTool, upscaleTool, qwenUpscaleTool, orbitTool, relayVsrTool]) {
    assert.equal(
      shouldShowFaceIdentity({
        view: focusComposing,
        tool: unsupported,
        values: { instructions: "<person_1>", prompt: "<person_1>", face_identity: "lock" },
        resolveKind,
        hasImageCandidates: true,
      }),
      false,
      `${unsupported.id} must never show Face identity toggle`,
    )
  }

  // Verify against real builtin image and video manifests on disk.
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
    ["minimax-h3.json", "generate", true],
    ["minimax-h3.json", "edit", true],
    ["minimax-h3.json", "retake", true],
    ["minimax-h3.json", "upscale", false],
    ["orbit.json", "orbit", false],
    ["hy-nomas.json", "generate", false],
    ["kandinsky-6.json", "generate", false],
    ["relayvsr.json", "upscale", false],
    ["face-identity.json", "refine_faces", false],
    ["face-identity.json", "swap_face", false],
    ["birefnet.json", "remove_background", false],
    ["upscale-models.json", "upscale_image", false],
    ["qwen-image-2.json", "upscale", false],
    ["flux-2.json", "upscale", false],
  ]) {
    const doc = JSON.parse(fs.readFileSync(path.join(repoRoot, "crates/api/builtins", manifest), "utf8"))
    const entry = doc.entrypoints.find((e) => e.name === ep)
    assert.ok(entry, `${manifest} missing ${ep}`)
    const pkg = manifest.replace(/\.json$/, "")
    const mapField = (f) => {
      const t = f.type?.union ? f.type.union.find((b) => b !== "null") : f.type
      if (t?.prompt) return { field: f.name, type: "prompt", label: f.name, takes: t.prompt }
      if (t?.asset) return { field: f.name, type: "slot", label: f.name, accept: t.asset, required: f.wire === "required" }
      if (t?.list?.fields) {
        return { field: f.name, type: "group", list: true, label: f.name, members: t.list.fields.map(mapField) }
      }
      return { field: f.name, type: "words", label: f.name }
    }
    const fields = entry.request.fields.map(mapField)
    const named = entry.tool?.named ?? "image"
    const makes = named === "shot" || named === "edit" || named === "retake" || named === "upscale" ? "video" : named
    const tool = {
      id: `${pkg}/${ep}`,
      package: pkg,
      package_title: pkg,
      function: ep,
      release: "1",
      name: `${named}_1`,
      label: entry.tool?.label ?? ep,
      makes,
      fields,
    }
    assert.equal(supportsFaceIdentity(tool), expected, `${manifest}/${ep} supportsFaceIdentity`)
  }
})

test("reference face picker helpers toggle <name> mentions cleanly without clobbering <edit:name> and list project image candidates", () => {
  assert.deepEqual(primaryImagePromptTarget(fluxTool.fields), { field: "instructions" })
  assert.deepEqual(primaryImagePromptTarget(videoTool.fields), { field: "summary" })
  assert.deepEqual(
    primaryImagePromptTarget([
      {
        field: "beats",
        type: "group",
        list: true,
        label: "Beats",
        members: [{ field: "description", type: "prompt", label: "Description", takes: ["image"] }],
      },
    ]),
    { field: "beats", member: "description" },
  )

  // Adding a reference appends cleanly.
  assert.deepEqual(toggleFaceReferenceInText("", "person_1"), { next: "<person_1>", added: true })
  assert.deepEqual(toggleFaceReferenceInText("Golden hour portrait", "person_1"), {
    next: "Golden hour portrait <person_1>",
    added: true,
  })
  // Removing strips only plain <person_1>, keeping surrounding text and <edit:person_1> intact!
  assert.deepEqual(toggleFaceReferenceInText("Relight <edit:person_1> with <person_1> smiling", "person_1"), {
    next: "Relight <edit:person_1> with smiling",
    added: false,
  })
  // Case-insensitive removal matching nameKey.
  assert.deepEqual(toggleFaceReferenceInText("Studio portrait <Person_1>", "person_1"), {
    next: "Studio portrait",
    added: false,
  })
  // Adding when only <edit:person_1> is present still adds plain <person_1>.
  assert.deepEqual(toggleFaceReferenceInText("Relight <edit:person_1>", "person_1"), {
    next: "Relight <edit:person_1> <person_1>",
    added: true,
  })

  // activeFaceReferences returns only plain image refs, deduplicated by base name.
  assert.deepEqual(
    activeFaceReferences(
      fluxTool.fields,
      { instructions: "<edit:scene> <person_1> <script_text> <hero> <person_1.2>" },
      resolveKind,
    ),
    ["person_1", "hero"],
  )

  // projectMediaCandidates filters to matching media kind, ignores edit:/slot: prefixes, and supports optional self.N.
  const files = new Map([
    ["person_1", { field: "image", sha256: "aaa111", absent: false }],
    ["hero", { field: "image", sha256: "bbb222", absent: false }],
    ["clip_video", { field: "video", sha256: "ccc333", absent: false }],
  ])
  const candidates = projectMediaCandidates({
    names: ["person_1", "hero", "script_text", "clip_video", "edit:person_1", "first-frame:hero"],
    kindOf: resolveKind,
    fileOf: (m) => files.get(m) ?? null,
    accept: "image",
    selfAsset: {
      name: "card_1",
      kind: "image",
      prefixes: [{ number: 2, prefix: "ddd444", main: { field: "image", sha256: "ddd444", absent: false } }],
    },
    includeSelfVersion: true,
  })
  assert.deepEqual(
    candidates.map((c) => ({ mention: c.mention, label: c.label, sha256: c.sha256, isSelf: Boolean(c.isSelf) })),
    [
      { mention: "self.2", label: "This image (v2)", sha256: "ddd444", isSelf: true },
      { mention: "person_1", label: "person_1", sha256: "aaa111", isSelf: false },
      { mention: "hero", label: "hero", sha256: "bbb222", isSelf: false },
    ],
  )

  // Versioned refs normalize to the same box key so SlotField & FaceIdentityControl recognize <person_1.2> as selected.
  assert.equal(faceRefKey("person_1.2"), faceRefKey("person_1"))
  assert.equal(faceRefKey("Person_1"), faceRefKey("person_1"))
})

test("buildFaceRefTogglePatch syncs active enhanced[modelKey].prompt, removes across all non-negative fields, and seeds newRow defaults", () => {
  // 1. P1: Active enhanced prompt takes precedence for activeFaceReferences and is updated alongside Original on add/remove.
  const enhancedValues = {
    instructions: "Woman in a cafe",
    enhanced: {
      "flux-2/image": {
        prompt: "Cinematic portrait of a woman in a warm Parisian cafe",
        negative_prompt: "blurry, <person_1>",
      },
      "sdxl/image": { prompt: "Other model entry stays intact" },
    },
  }
  const eff = effectiveFaceValues(fluxTool.fields, enhancedValues, "flux-2/image")
  assert.equal(eff.instructions, "Cinematic portrait of a woman in a warm Parisian cafe")
  assert.deepEqual(activeFaceReferences(fluxTool.fields, eff, resolveKind), [])

  const addPatch = buildFaceRefTogglePatch({
    fields: fluxTool.fields,
    values: enhancedValues,
    toolId: "flux-2/image",
    mention: "person_1",
    isSelected: false,
  })
  assert.equal(addPatch.instructions, "Woman in a cafe <person_1>")
  assert.equal(
    addPatch.enhanced["flux-2/image"].prompt,
    "Cinematic portrait of a woman in a warm Parisian cafe <person_1>",
  )
  assert.equal(addPatch.enhanced["flux-2/image"].negative_prompt, "blurry, <person_1>")
  assert.equal(addPatch.enhanced["sdxl/image"].prompt, "Other model entry stays intact")

  // Original's `<person_1>` stays active for Face Identity even when Enhanced uses natural prose with zero `<...>` brackets.
  const origAlreadyHas = {
    instructions: "Woman <person_1> in a cafe",
    enhanced: { "flux-2/image": { prompt: "Cinematic portrait of the woman from image 1 in a warm Parisian cafe" } },
  }
  const carriedEff = effectiveFaceValues(fluxTool.fields, origAlreadyHas, "flux-2/image")
  assert.deepEqual(activeFaceReferences(fluxTool.fields, carriedEff, resolveKind), ["person_1"])
  // Normalized dedup avoids prepending `<person_1>` ahead of `<person_1.2>` or `<edit:person_1>` in Enhanced.
  const versionedEnhanced = {
    instructions: "Woman <person_1> in a cafe",
    enhanced: { "flux-2/image": { prompt: "Portrait of <person_1.2> in a Parisian cafe" } },
  }
  const versionedEff = effectiveFaceValues(fluxTool.fields, versionedEnhanced, "flux-2/image")
  assert.equal(versionedEff.instructions, "Portrait of <person_1.2> in a Parisian cafe")
  assert.deepEqual(activeFaceReferences(fluxTool.fields, versionedEff, resolveKind), ["person_1.2"])
  const addOnlyEnhanced = buildFaceRefTogglePatch({
    fields: fluxTool.fields,
    values: origAlreadyHas,
    toolId: "flux-2/image",
    mention: "person_1",
    isSelected: false,
  })
  assert.equal("instructions" in addOnlyEnhanced, false)
  assert.equal(
    addOnlyEnhanced.enhanced["flux-2/image"].prompt,
    "Cinematic portrait of the woman from image 1 in a warm Parisian cafe <person_1>",
  )

  // Removing strips from BOTH Enhanced and Original while leaving negative_prompt untouched.
  const withRef = {
    instructions: "Woman <person_1> in a cafe",
    enhanced: {
      "flux-2/image": {
        prompt: "Cinematic portrait of <person_1> in a cafe",
        negative_prompt: "blurry, <person_1>",
      },
    },
  }
  const removePatch = buildFaceRefTogglePatch({
    fields: fluxTool.fields,
    values: withRef,
    toolId: "flux-2/image",
    mention: "person_1",
    isSelected: true,
  })
  assert.equal(removePatch.instructions, "Woman in a cafe")
  assert.equal(removePatch.enhanced["flux-2/image"].prompt, "Cinematic portrait of in a cafe")
  assert.equal(removePatch.enhanced["flux-2/image"].negative_prompt, "blurry, <person_1>")

  // 2. P2a: Removing cleans ALL non-negative image-accepting prompt fields (top-level + non-list group + all list rows), never negative_prompt.
  const multiFieldSpec = [
    { field: "summary", type: "prompt", label: "Summary", takes: ["image"] },
    { field: "negative_prompt", type: "prompt", label: "Negative", takes: ["image"] },
    {
      field: "framing",
      type: "group",
      label: "Framing",
      members: [{ field: "note", type: "prompt", label: "Note", takes: ["image"] }],
    },
    {
      field: "beats",
      type: "group",
      list: true,
      label: "Beats",
      members: [
        { field: "duration", type: "number", label: "Duration", default: 15 },
        { field: "description", type: "prompt", label: "Description", takes: ["image"] },
      ],
    },
  ]
  const multiRemove = buildFaceRefTogglePatch({
    fields: multiFieldSpec,
    values: {
      summary: "Scene with <person_1>",
      negative_prompt: "never strip <person_1>",
      framing: { note: "Keep <person_1> centered" },
      beats: [
        { duration: 10, description: "Beat 1 <person_1>" },
        { duration: 5, description: "Beat 2 <person_1> smiling" },
      ],
    },
    toolId: "minimax-h3/generate",
    mention: "person_1",
    isSelected: true,
  })
  assert.equal(multiRemove.summary, "Scene with")
  assert.equal("negative_prompt" in multiRemove, false)
  assert.deepEqual(multiRemove.framing, { note: "Keep centered" })
  assert.deepEqual(multiRemove.beats, [
    { duration: 10, description: "Beat 1" },
    { duration: 5, description: "Beat 2 smiling" },
  ])

  // 3. P2b: Inserting into an empty list-group seeds defaults via newRow(group).
  const beatsOnlyFields = [
    {
      field: "beats",
      type: "group",
      list: true,
      label: "Beats",
      members: [
        { field: "duration", type: "number", label: "Duration", default: 15 },
        { field: "description", type: "prompt", label: "Description", takes: ["image"] },
      ],
    },
  ]
  const seeded = buildFaceRefTogglePatch({
    fields: beatsOnlyFields,
    values: {},
    toolId: "custom/beats",
    mention: "person_1",
    isSelected: false,
  })
  assert.deepEqual(seeded.beats, [{ duration: 15, description: "<person_1>" }])
})

test("computeAnchoredMenuPlacement clamps to viewport and flips above when near bottom edge", () => {
  // Plenty of room below -> opens downward, right-aligned to anchor, clamped inside viewport.
  const below = computeAnchoredMenuPlacement(
    { left: 400, right: 480, top: 200, bottom: 228 },
    { width: 1280, height: 800 },
  )
  assert.equal(below.flipped, false)
  assert.equal(below.top, 234)
  assert.equal(below.bottom, undefined)
  assert.equal(below.left, 200)
  assert.equal(below.maxHeight, 320)

  // Near bottom of viewport -> flips above anchor cleanly.
  const above = computeAnchoredMenuPlacement(
    { left: 100, right: 160, top: 720, bottom: 748 },
    { width: 1280, height: 800 },
  )
  assert.equal(above.flipped, true)
  assert.equal(above.top, undefined)
  assert.equal(above.bottom, 86)
  assert.equal(above.left, 12, "clamps left to viewport margin when anchor is near left edge")
  assert.equal(above.maxHeight, 320)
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

test("FaceIdentityControl.tsx, AssetEdit.tsx, ToolLine.tsx, and CSS wire Face: Off / Refine / Lock and project pickers cleanly", () => {
  const controlSrc = fs.readFileSync(path.join(srcDir, "canvas/FaceIdentityControl.tsx"), "utf8")
  const assetEditSrc = fs.readFileSync(path.join(srcDir, "canvas/AssetEdit.tsx"), "utf8")
  const toolLineSrc = fs.readFileSync(path.join(srcDir, "canvas/ToolLine.tsx"), "utf8")
  const cssSrc = fs.readFileSync(path.join(srcDir, "canvas/FocusParameters.css"), "utf8")

  assert.ok(toolLineSrc.includes("FaceIdentityControl"), "ToolLine imports and mounts FaceIdentityControl")
  assert.ok(toolLineSrc.includes("<FaceIdentityControl name={name} view={view} />"))
  assert.ok(controlSrc.includes("FACE_IDENTITY_MODES"), "Focus control iterates Off / Refine / Lock modes")
  assert.ok(controlSrc.includes('role="radiogroup"'), "Focus control exposes radiogroup role")
  assert.ok(controlSrc.includes("data-face-mode={option}"), "Mode buttons expose data-face-mode attribute")
  assert.ok(controlSrc.includes("Reference face"), "Focus control exposes reference face image picker")
  assert.ok(controlSrc.includes("data-face-ref={candidate.mention}"), "Picker options expose data-face-ref")
  assert.ok(controlSrc.includes("useClosesInPlace"), "Reference face picker closes cleanly on outside click / Escape")

  assert.ok(assetEditSrc.includes("projectMediaCandidates"), "SlotField uses projectMediaCandidates for inline picking")
  assert.ok(assetEditSrc.includes("createPortal("), "SlotField portals .slot-picker-menu to document.body")
  assert.ok(assetEditSrc.includes("pickerMenu.current?.contains(element)"), "SlotField includes portaled menu ref in useClosesInPlace")
  assert.ok(assetEditSrc.includes("computeAnchoredMenuPlacement"), "SlotField clamps and flips portaled picker menu")
  assert.ok(assetEditSrc.includes("faceRefKey(one)"), "SlotField uses faceRefKey for versioned ref selection")
  assert.ok(assetEditSrc.includes("data-slot-picker={place}"), "SlotField exposes data-slot-picker button")
  assert.ok(assetEditSrc.includes("data-slot-option={candidate.mention}"), "SlotField picker options expose data-slot-option")
  assert.ok(controlSrc.includes("effectiveFaceValues"), "FaceIdentityControl reads active enhanced prompt via effectiveFaceValues")
  assert.ok(controlSrc.includes("buildFaceRefTogglePatch"), "FaceIdentityControl updates prompts/enhanced atomically via buildFaceRefTogglePatch")

  for (const selector of [
    ".face-id-bar",
    ".face-id-seg",
    ".face-id-ref-btn",
    ".face-id-picker",
    ".slot-picker-btn",
    ".slot-picker-menu",
    "position: fixed;",
    "z-index: 60;",
    ".focus-card > .image-controls:has(.face-id-picker)",
    ':root[data-theme="dark"] .face-id-bar',
  ]) {
    assert.ok(cssSrc.includes(selector), `FocusParameters.css defines ${selector}`)
  }

  assert.equal(FACE_IDENTITY_OFF_TOOLTIP, "Off: standard generation without face post-pass")
  assert.equal(FACE_IDENTITY_REFINE_TOOLTIP, "Refine: zoomed face detailer (natural lighting)")
  assert.equal(FACE_IDENTITY_LOCK_TOOLTIP, "Lock: post-gen face swap for strict likeness")
})
