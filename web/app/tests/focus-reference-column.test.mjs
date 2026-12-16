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
if (typeof globalThis.addEventListener === "undefined") {
  globalThis.addEventListener = () => {}
  globalThis.removeEventListener = () => {}
}
if (typeof globalThis.window === "undefined") {
  globalThis.window = {
    location: { origin: "http://127.0.0.1:8080", pathname: "/" },
    addEventListener() {},
    removeEventListener() {},
    setTimeout,
    clearTimeout,
  }
}

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const srcDir = path.join(appDir, "src")
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-focus-refs-"))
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
      const names = new Set([...src.matchAll(/^export\s+(?:async\s+)?(?:const|let|function|class)\s+([A-Za-z_$][\w$]*)/gm)].map((m) => m[1]))
      for (const m of src.matchAll(/^export\s*\{([^}]+)\}/gm)) {
        for (const item of m[1].split(",")) {
          const cleaned = item.trim()
          if (!cleaned || cleaned.startsWith("type ")) continue
          const exported = cleaned.split(/\s+as\s+/).at(-1).trim()
          if (/^[A-Za-z_$][\w$]*$/.test(exported)) names.add(exported)
        }
      }
      fs.mkdirSync(path.dirname(target), { recursive: true })
      const lines = [...names].map((n) =>
        n === "orbitOf"
          ? `export const orbitOf = (shown) => (shown?.metadata?.orbit ? { degrees: shown.metadata.orbit.degrees ?? 360, direction: "cw", loops: shown.metadata.orbit.loops !== false } : null);`
          : `export const ${n} = () => undefined;`,
      )
      fs.writeFileSync(target, lines.join("\n") + "\n")
      return target
    }
    let js = stripTypeScriptTypes(fs.readFileSync(file, "utf8"), { mode: "transform" })
    js = js.replace(/^(\s*import\b[\s\S]*?\bfrom\s+)(["'])([^"']+)\2/gm, (whole, head, quote, specifier) => {
      if (specifier === "react") return `${head}${quote}${pathToFileURL(reactStub).href}${quote}`
      if (!specifier.startsWith(".") && !specifier.startsWith("node:")) return `${head}${quote}${pathToFileURL(stubFor(head)).href}${quote}`
      if (!specifier.startsWith(".")) return whole
      const base = path.resolve(path.dirname(file), specifier)
      if (base.endsWith(".json") && fs.existsSync(base)) {
        const jsonTarget = path.join(tmpDir, path.relative(srcDir, base) + ".mjs")
        fs.mkdirSync(path.dirname(jsonTarget), { recursive: true })
        fs.writeFileSync(jsonTarget, `export default ${fs.readFileSync(base, "utf8")};\n`)
        return `${head}${quote}${pathToFileURL(jsonTarget).href}${quote}`
      }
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

const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
const { rewriteStore } = await loadTs("canvas/rewriteStore.ts")
const { collectFocusReferences, ensureEditTargetInPrompt, buildApplyEditFramePatch } = await loadTs("canvas/referenceColumn.ts")

function buildTestStore() {
  const store = new CanvasStore()
  const imageTool = {
    id: "qwen-image-2/image",
    package: "_/qwen-image-2",
    function: "image",
    release: "1",
    name: "image_1",
    label: "Image",
    package_title: "Qwen Image 2",
    makes: "image",
    fields: [
      { field: "instructions", type: "prompt", label: "Instructions", takes: ["image", "text"] },
      { field: "aspect_ratio", type: "shape", label: "Aspect ratio", ratios: ["1:1", "4:3", "3:4", "16:9", "9:16"], default: "1:1", auto: true },
    ],
  }
  const videoTool = {
    id: "minimax-h3/generate",
    package: "_/minimax-h3",
    function: "generate",
    release: "1",
    name: "shot_1",
    label: "Shot",
    package_title: "MiniMax H3",
    makes: "video",
    fields: [
      { field: "summary", type: "prompt", label: "Summary", takes: ["audio", "image", "video", "text"] },
      { field: "first_frame", type: "slot", label: "First frame", accept: "image" },
    ],
  }
  const upscaleTool = {
    id: "upscaler/upscale",
    package: "_/upscaler",
    function: "upscale",
    release: "1",
    name: "upscale_1",
    label: "Upscale",
    package_title: "Upscaler",
    makes: "image",
    fields: [{ field: "image", type: "slot", label: "Image", accept: "image", required: true }],
  }
  const tools = new Map([
    [imageTool.id, imageTool],
    [videoTool.id, videoTool],
    [upscaleTool.id, upscaleTool],
  ])
  store.tools.set(tools)

  const add = (name, asset) => {
    store.views.set(name, { id: `${name}-id`, name, asset, x: 0, y: 0, w: 300, h: 300 })
  }
  add("scene", {
    name: "scene",
    kind: "image",
    noun: "version",
    versions: 1,
    version: 1,
    prefixes: [{ number: 1, prefix: "aaa", main: { field: "image", sha256: "a".repeat(64), width: 1024, height: 1024 } }],
  })
  add("char1", {
    name: "char1",
    kind: "image",
    noun: "version",
    versions: 2,
    version: 2,
    prefixes: [
      { number: 1, prefix: "b11", main: { field: "image", sha256: "b".repeat(64), width: 768, height: 1024 } },
      { number: 2, prefix: "b22", main: { field: "image", sha256: "c".repeat(64), width: 768, height: 1024 } },
    ],
  })
  add("prop2", {
    name: "prop2",
    kind: "image",
    noun: "version",
    versions: 1,
    version: 1,
    prefixes: [{ number: 1, prefix: "ddd", main: { field: "image", sha256: "d".repeat(64), width: 512, height: 512 } }],
  })
  add("clip1", {
    name: "clip1",
    kind: "video",
    noun: "take",
    versions: 1,
    version: 1,
    prefixes: [{ number: 1, prefix: "eee", main: { field: "video", sha256: "e".repeat(64), width: 1280, height: 720, duration_ms: 4000, fps: 24 } }],
  })
  add("voice", {
    name: "voice",
    kind: "audio",
    noun: "take",
    versions: 1,
    version: 1,
    prefixes: [{ number: 1, prefix: "fff", main: { field: "audio", sha256: "f".repeat(64), duration_ms: 2500 } }],
  })
  add("style_note", {
    name: "style_note",
    kind: "text",
    noun: "version",
    versions: 0,
    fields: { node_kind: "text", text: "Warm golden hour lighting, shallow depth of field" },
  })
  return { store, tools }
}

test("collectFocusReferences separates non-edit references from <edit:target> cleanly", () => {
  const { store, tools } = buildTestStore()

  // 1. T2I with multiple references -> all appear in left column in mention order.
  store.views.set("draft_refs", {
    id: "draft_refs-id",
    name: "draft_refs",
    here: true,
    hereWords: true,
    x: 0,
    y: 0,
    w: 300,
    h: 300,
    asset: {
      name: "draft_refs",
      kind: "image",
      noun: "version",
      tool: "qwen-image-2/image",
      versions: 0,
      fields: {
        instructions: "<char1> holding <prop2> with <style_note> and <char1>",
      },
    },
  })
  const refs1 = collectFocusReferences(store, "draft_refs", store.get("draft_refs"), tools)
  assert.deepEqual(
    refs1.map((r) => ({ targetName: r.targetName, kind: r.kind, role: r.role, sha256: r.sha256 })),
    [
      { targetName: "char1", kind: "image", role: "reference", sha256: "c".repeat(64) },
      { targetName: "prop2", kind: "image", role: "reference", sha256: "d".repeat(64) },
      { targetName: "style_note", kind: "text", role: "reference", sha256: undefined },
    ],
  )
  assert.equal(refs1[2].snippet, "Warm golden hour lighting, shallow depth of field")

  // 2. Edit mode ONLY (`<edit:scene>`) -> 0 non-edit references (left column hidden!).
  store.views.set("edit_only", {
    id: "edit_only-id",
    name: "edit_only",
    here: true,
    hereWords: true,
    x: 0,
    y: 0,
    w: 300,
    h: 300,
    asset: {
      name: "edit_only",
      kind: "image",
      noun: "version",
      tool: "qwen-image-2/image",
      versions: 0,
      fields: { instructions: "<edit:scene> add rainbow in sky" },
    },
  })
  assert.equal(collectFocusReferences(store, "edit_only", store.get("edit_only"), tools).length, 0)
  assert.equal(store.editTargetImage("edit_only")?.targetName, "scene")

  // 3. Combined Edit + Reference (`<edit:scene>` + `<char1>` + `<ref:prop2>`):
  // `<edit:scene>` owns background canvas and is NOT in left column; `<char1>` & `<ref:prop2>` ARE in left column!
  store.views.set("edit_and_refs", {
    id: "edit_and_refs-id",
    name: "edit_and_refs",
    here: true,
    hereWords: true,
    x: 0,
    y: 0,
    w: 300,
    h: 300,
    asset: {
      name: "edit_and_refs",
      kind: "image",
      noun: "version",
      tool: "qwen-image-2/image",
      versions: 0,
      fields: { instructions: "<edit:scene> place <char1.1> beside <ref:prop2>" },
    },
  })
  const combinedRefs = collectFocusReferences(store, "edit_and_refs", store.get("edit_and_refs"), tools)
  assert.deepEqual(
    combinedRefs.map((r) => ({ targetName: r.targetName, version: r.version, roleLabel: r.roleLabel, sha256: r.sha256 })),
    [
      { targetName: "char1", version: 1, roleLabel: undefined, sha256: "b".repeat(64) },
      { targetName: "prop2", version: undefined, roleLabel: "Ref", sha256: "d".repeat(64) },
    ],
  )
  assert.equal(store.editTargetImage("edit_and_refs")?.targetName, "scene")

  // 4. Separate `<scene>` alongside `<edit:scene>` DOES appear in left column without duplicating `<edit:scene>`.
  store.views.set("edit_plus_sep", {
    id: "edit_plus_sep-id",
    name: "edit_plus_sep",
    here: true,
    hereWords: true,
    x: 0,
    y: 0,
    w: 300,
    h: 300,
    asset: {
      name: "edit_plus_sep",
      kind: "image",
      noun: "version",
      tool: "qwen-image-2/image",
      versions: 0,
      fields: { instructions: "<edit:scene> blend with <scene>" },
    },
  })
  const sepRefs = collectFocusReferences(store, "edit_plus_sep", store.get("edit_plus_sep"), tools)
  assert.equal(sepRefs.length, 1)
  assert.equal(sepRefs[0].targetName, "scene")

  // 5. Video slots, audio, video clips, and active Enhanced prompt mentions.
  store.views.set("shot_refs", {
    id: "shot_refs-id",
    name: "shot_refs",
    here: true,
    hereWords: true,
    x: 0,
    y: 0,
    w: 300,
    h: 300,
    asset: {
      name: "shot_refs",
      kind: "video",
      noun: "take",
      tool: "minimax-h3/generate",
      versions: 0,
      fields: {
        first_frame: "<char1>",
        summary: "<clip1:0-24> <voice>",
      },
    },
  })
  const shotRefs = collectFocusReferences(store, "shot_refs", store.get("shot_refs"), tools)
  assert.deepEqual(
    shotRefs.map((r) => ({ targetName: r.targetName, kind: r.kind, roleLabel: r.roleLabel })),
    [
      { targetName: "clip1", kind: "video", roleLabel: "Clip" },
      { targetName: "voice", kind: "audio", roleLabel: undefined },
      { targetName: "char1", kind: "image", roleLabel: "First frame" },
    ],
  )
})

test("collectFocusReferences & editTargetOf preserve #4612 Original refs and <edit:target> across model-native Enhanced rewrites", () => {
  const { store, tools } = buildTestStore()

  // Enhanced uses zero `<...>` angle brackets (qwen-image-2 positional prose), while Original carries
  // `<edit:scene>`, `<char1>`, `<prop2>`, and a `<style_note>` text box.
  store.views.set("edit_rewritten", {
    id: "edit_rewritten-id",
    name: "edit_rewritten",
    here: true,
    hereWords: true,
    x: 0,
    y: 0,
    w: 300,
    h: 300,
    asset: {
      name: "edit_rewritten",
      kind: "image",
      noun: "version",
      tool: "qwen-image-2/image",
      versions: 0,
      fields: {
        instructions: "<edit:scene> add <char1> holding <prop2> in <style_note>",
        enhanced: {
          "qwen-image-2/image": {
            prompt: "Edit image 1 to add the character from image 2 holding the prop from image 3",
          },
        },
      },
    },
  })

  // Darkened `<edit:scene>` backdrop & Edit Frame remain active.
  assert.equal(store.editTargetOf("edit_rewritten"), "edit:scene")
  assert.equal(store.editTargetImage("edit_rewritten")?.targetName, "scene")

  // Left References Column keeps char1 and prop2, excludes `<edit:scene>`, and skips carried-only text box `<style_note>`.
  const carriedRefs = collectFocusReferences(store, "edit_rewritten", store.get("edit_rewritten"), tools)
  assert.deepEqual(
    carriedRefs.map((r) => ({ targetName: r.targetName, kind: r.kind, sha256: r.sha256 })),
    [
      { targetName: "char1", kind: "image", sha256: "c".repeat(64) },
      { targetName: "prop2", kind: "image", sha256: "d".repeat(64) },
    ],
  )

  // Partial bracket preservation in Enhanced: keeps Enhanced mentions first and deduplicates carried Original refs.
  store.views.set("edit_partial", {
    id: "edit_partial-id",
    name: "edit_partial",
    here: true,
    hereWords: true,
    x: 0,
    y: 0,
    w: 300,
    h: 300,
    asset: {
      name: "edit_partial",
      kind: "image",
      noun: "version",
      tool: "minimax-h3/generate",
      versions: 0,
      fields: {
        summary: "<edit:scene> <char1> holding <prop2> in <style_note>",
        enhanced: {
          "minimax-h3/generate": {
            prompt: "Camera dollies in on <prop2> carried by <Char1>",
          },
        },
      },
    },
  })
  assert.equal(store.editTargetOf("edit_partial"), "edit:scene")
  const partialRefs = collectFocusReferences(store, "edit_partial", store.get("edit_partial"), tools)
  assert.deepEqual(
    partialRefs.map((r) => r.targetName),
    ["prop2", "char1"],
  )
})

test("ensureEditTargetInPrompt & buildApplyEditFramePatch auto-insert <edit:self.N> when outpainting on an existing take", () => {
  const { store, tools } = buildTestStore()

  // 1. Pure helper ensures `<edit:self.N>` cleanly across all cases.
  assert.equal(ensureEditTargetInPrompt("a golden temple", 2), "<edit:self.2> a golden temple")
  assert.equal(ensureEditTargetInPrompt("", 1), "<edit:self.1> ")
  assert.equal(ensureEditTargetInPrompt("<self.1> a golden temple", 1), "<edit:self.1> a golden temple")
  assert.equal(ensureEditTargetInPrompt("<hero.1> a golden temple", 1, "hero"), "<edit:self.1> a golden temple")
  assert.equal(ensureEditTargetInPrompt("<edit:scene> add clouds", 1), "<edit:scene> add clouds")

  // 2. Patch builder on existing take without `<edit:self.N>`:
  // Non-angle Enhanced model (`qwen-image-2/image`) inserts `<edit:self.1>` into Original only,
  // leaving positional Enhanced prose clean (#4612 binder carries Original's `<edit:self.1>` forward).
  const existingView = {
    id: "hero-id",
    name: "hero",
    x: 0,
    y: 0,
    w: 300,
    h: 300,
    asset: {
      name: "hero",
      kind: "image",
      noun: "version",
      tool: "qwen-image-2/image",
      versions: 1,
      version: 1,
      fields: {
        instructions: "a golden temple at sunset",
        enhanced: {
          "qwen-image-2/image": { prompt: "cinematic golden temple at sunset, ultra detailed" },
        },
      },
    },
  }
  const patch = buildApplyEditFramePatch({
    name: "hero",
    view: existingView,
    tools,
    frame: { x: -0.5, y: 0, w: 2, h: 1 },
    srcW: 1024,
    srcH: 1024,
    targetVersion: 1,
    currentValues: existingView.asset.fields,
  })
  assert.deepEqual(patch.edit_frame, { x: -0.5, y: 0, w: 2, h: 1 })
  assert.equal(patch.aspect_ratio, "16:9")
  assert.equal(patch.instructions, "<edit:self.1> a golden temple at sunset")
  assert.equal("enhanced" in patch, false, "Non-angle Enhanced stays clean while Original carries <edit:self.1>")

  // 2b. Angle-syntax model (`minimax-h3/generate`) updates both Original and active Enhanced when neither has `<edit:...>`.
  const minimaxView = {
    id: "shot_self-id",
    name: "shot_self",
    x: 0,
    y: 0,
    w: 300,
    h: 300,
    asset: {
      name: "shot_self",
      kind: "video",
      noun: "take",
      tool: "minimax-h3/generate",
      versions: 1,
      version: 1,
      fields: {
        summary: "wide pan over misty pine forest",
        enhanced: {
          "minimax-h3/generate": { prompt: "Slow sweeping drone pan over misty pine forest at dawn." },
        },
      },
    },
  }
  const patchMinimax = buildApplyEditFramePatch({
    name: "shot_self",
    view: minimaxView,
    tools,
    frame: { x: -0.5, y: 0, w: 2, h: 1 },
    srcW: 1024,
    srcH: 1024,
    targetVersion: 1,
    currentValues: minimaxView.asset.fields,
  })
  assert.equal(patchMinimax.summary, "<edit:self.1> wide pan over misty pine forest")
  assert.equal(
    patchMinimax.enhanced["minimax-h3/generate"].prompt,
    "<edit:self.1> Slow sweeping drone pan over misty pine forest at dawn.",
  )

  // 2c. Original already carries `<edit:scene>` while non-angle Enhanced has zero `<...>` brackets:
  // NEVER inject a conflicting `<edit:self.1>` into Enhanced or overwrite Original!
  const rewrittenEditView = {
    id: "rw_edit-id",
    name: "rw_edit",
    x: 0,
    y: 0,
    w: 300,
    h: 300,
    asset: {
      name: "rw_edit",
      kind: "image",
      noun: "version",
      tool: "qwen-image-2/image",
      versions: 1,
      version: 1,
      fields: {
        instructions: "<edit:scene> add lanterns along the bridge",
        enhanced: {
          "qwen-image-2/image": { prompt: "Edit image 1 to add glowing paper lanterns along the wooden bridge." },
        },
      },
    },
  }
  const patchRewrittenEdit = buildApplyEditFramePatch({
    name: "rw_edit",
    view: rewrittenEditView,
    tools,
    frame: { x: -0.5, y: -0.5, w: 2, h: 2 },
    srcW: 1024,
    srcH: 1024,
    targetVersion: 1,
    currentValues: rewrittenEditView.asset.fields,
  })
  assert.equal("instructions" in patchRewrittenEdit, false)
  assert.equal("enhanced" in patchRewrittenEdit, false)

  // 3. Patch builder when already editing `<edit:scene>` leaves prompt untouched.
  const editOtherView = {
    id: "ed-id",
    name: "ed",
    x: 0,
    y: 0,
    w: 300,
    h: 300,
    asset: {
      name: "ed",
      kind: "image",
      noun: "version",
      tool: "qwen-image-2/image",
      versions: 0,
      fields: { instructions: "<edit:scene> extend mountains" },
    },
  }
  const patchOther = buildApplyEditFramePatch({
    name: "ed",
    view: editOtherView,
    tools,
    frame: { x: -0.5, y: -0.5, w: 2, h: 2 },
    srcW: 1024,
    srcH: 1024,
    currentValues: editOtherView.asset.fields,
  })
  assert.deepEqual(patchOther.edit_frame, { x: -0.5, y: -0.5, w: 2, h: 2 })
  assert.equal(patchOther.aspect_ratio, "1:1")
  assert.equal("instructions" in patchOther, false)

  // 4. Slot-based tool (Upscale) gets `<self.1>` in slot when empty.
  const upscaleView = {
    id: "up-id",
    name: "up",
    x: 0,
    y: 0,
    w: 300,
    h: 300,
    asset: {
      name: "up",
      kind: "image",
      noun: "version",
      tool: "upscaler/upscale",
      versions: 1,
      version: 1,
      fields: {},
    },
  }
  const patchUpscale = buildApplyEditFramePatch({
    name: "up",
    view: upscaleView,
    tools,
    frame: { x: -0.5, y: -0.5, w: 2, h: 2 },
    srcW: 1024,
    srcH: 1024,
    targetVersion: 1,
    currentValues: {},
  })
  assert.equal(patchUpscale.image, "<self.1>")
})

test("Exclusive Edit-mode backdrop, Left Reference Column wiring, and CSS brace balances hold", () => {
  const assetEditTsx = fs.readFileSync(path.join(srcDir, "canvas/AssetEdit.tsx"), "utf8")
  const cardTsx = fs.readFileSync(path.join(srcDir, "canvas/Card.tsx"), "utf8")
  const viewportTsx = fs.readFileSync(path.join(srcDir, "canvas/FocusedViewport.tsx"), "utf8")
  const overlayTsx = fs.readFileSync(path.join(srcDir, "canvas/CropOverlay.tsx"), "utf8")
  const focusCss = fs.readFileSync(path.join(srcDir, "canvas/FocusedViewport.css"), "utf8")
  const paramsCss = fs.readFileSync(path.join(srcDir, "canvas/FocusParameters.css"), "utf8")
  const overlayCss = fs.readFileSync(path.join(srcDir, "canvas/CropOverlay.css"), "utf8")
  const appCss = fs.readFileSync(path.join(srcDir, "ui/app.css"), "utf8")

  // InFrame no longer renders <Backdrop> / <Spread> reference mosaics in card background.
  assert.equal(assetEditTsx.includes("<Backdrop"), false, "AssetEdit InFrame must not render reference <Backdrop>")
  assert.equal(assetEditTsx.includes("<Spread"), false, "AssetEdit must not render reference <Spread> in background")

  // Card mounts FocusReferences and EditTargetBackdrop exclusively for Edit mode and coordinates with rewriteStore.
  assert.ok(cardTsx.includes("<FocusReferences refs={focusRefs} />"), "Card renders dedicated FocusReferences left column")
  assert.ok(cardTsx.includes("<EditTargetBackdrop target={editTargetImg}"), "Card renders darkened EditTargetBackdrop exclusively when editTargetImg exists")
  assert.ok(cardTsx.includes("buildApplyEditFramePatch"), "Card applyEditFrame uses buildApplyEditFramePatch to ensure <edit:self.N>")
  assert.ok(cardTsx.includes("rewriteStore.abortNode"), "Card applyEditFrame aborts in-flight rewrites when inserting <edit:self.N>")

  // Video segments timeline clears column 1 when left reference column is open.
  assert.ok(focusCss.includes(".focus-card.plays.has-refs > .tl"), "Video timeline clears left references column")
  assert.ok(focusCss.includes(".focus-card.edits.has-refs > .tl"), "Edit timeline clears left references column")

  // Theme & z-index polish on Edit backdrop and center-snap guides.
  assert.ok(overlayCss.includes("background: var(--stage);"), "Edit backdrop uses var(--stage) across Dark and Paper themes")
  assert.match(overlayCss, /\.crop-center-guide\s*\{[^}]*z-index:\s*3;/, "Center-snap guides paint above Box 1 source mover")

  // FocusedViewport OWN includes .focus-references so clicks inside left ref column never dismiss Focus.
  const ownLine = viewportTsx.match(/const OWN = "([^"]+)"/)?.[1] ?? ""
  assert.ok(ownLine.includes(".focus-references"), "OWN includes .focus-references")

  // CropOverlay exposes interactive Box 1 move-source, Crop/Expand mode toggle, 1.5x/2x scale buttons, and Center button.
  assert.ok(overlayTsx.includes("move-source"), "CropOverlay supports dragging Box 1 inside Box 2")
  assert.ok(overlayTsx.includes("data-crop-source-mover"), "CropOverlay renders .crop-source-mover")
  assert.ok(overlayTsx.includes("data-crop-expand"), "CropOverlay renders quick 1.5x/2x expand buttons")
  assert.ok(overlayTsx.includes("data-crop-center"), "CropOverlay renders Center action when off-center")
  assert.ok(overlayTsx.includes("data-center-guide"), "CropOverlay renders center-snap guides")

  // CSS brace balance across all edited stylesheets.
  for (const [label, css] of [
    ["FocusedViewport.css", focusCss],
    ["FocusParameters.css", paramsCss],
    ["CropOverlay.css", overlayCss],
    ["app.css", appCss],
  ]) {
    let depth = 0
    for (const ch of css) {
      if (ch === "{") depth++
      else if (ch === "}") depth--
      assert.ok(depth >= 0, `${label} brace depth never goes negative`)
    }
    assert.equal(depth, 0, `${label} braces are balanced`)
  }
})

test("CanvasStore.writeNext(name, true) aborts active rewrites while keeping #4614 watch: undefined semantics", async () => {
  const client = {
    async patchAsset(_p, _n, body) {
      return { etag: "etag-1", fields: body.fields ?? {}, heads: ["h1"] }
    },
  }
  const outbox = {
    add(action) {
      Promise.resolve()
        .then(() => action.send(new AbortController().signal, "act-1"))
        .then(
          (res) => action.done?.(res),
          (err) => action.refused?.(err),
        )
    },
    owing: () => () => {},
    wait: () => Promise.resolve(),
  }
  const { tools } = buildTestStore()
  const store = new CanvasStore(client, outbox, "proj-rw", [])
  store.tools.set(tools)
  store.views.set("hero", {
    id: "hero-id",
    name: "hero",
    here: true,
    watch: 1,
    x: 0,
    y: 0,
    w: 300,
    h: 300,
    asset: {
      name: "hero",
      kind: "image",
      noun: "version",
      tool: "qwen-image-2/image",
      versions: 1,
      version: 1,
      prefixes: [{ number: 1, prefix: "aaa", main: { field: "image", sha256: "a".repeat(64), width: 1024, height: 1024 } }],
      fields: { instructions: "golden temple" },
    },
  })
  store.ids.set("hero", "hero-id")

  let aborted = 0
  const origAbort = rewriteStore.abortNode.bind(rewriteStore)
  rewriteStore.abortNode = (pid, nid) => {
    if (pid === "proj-rw" && nid === "hero-id") aborted++
    return origAbort(pid, nid)
  }
  try {
    store.writeNext("hero", false)
    assert.equal(aborted, 0, "Non-lead writeNext (New tile) preserves active rewrite")
    assert.equal(store.get("hero")?.watch, undefined, "writeNext clears watch per #4614")

    store.writeNext("hero", true)
    assert.equal(aborted, 1, "Lead writeNext(name, true) aborts active rewrite on node")
    assert.equal(store.get("hero")?.hereWords, true)
    assert.equal(store.get("hero")?.watch, undefined)
    await new Promise((r) => setTimeout(r, 30))
  } finally {
    rewriteStore.abortNode = origAbort
    store.retire()
  }
})
