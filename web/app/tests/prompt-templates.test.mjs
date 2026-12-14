import assert from "node:assert/strict"
import fs from "node:fs"
import { createRequire, stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const require = createRequire(path.join(appDir, "package.json"))
let ts = null
try {
  ts = require("typescript")
} catch {
  // Node 24 built-in stripTypeScriptTypes fallback when node_modules is absent.
}

if (typeof globalThis.addEventListener !== "function") globalThis.addEventListener = () => {}
if (typeof globalThis.removeEventListener !== "function") globalThis.removeEventListener = () => {}
if (typeof globalThis.window === "undefined") globalThis.window = globalThis
if (typeof globalThis.document === "undefined") globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
if (typeof globalThis.location === "undefined") globalThis.location = { origin: "http://127.0.0.1:8080", reload() {} }
if (typeof globalThis.requestAnimationFrame !== "function") globalThis.requestAnimationFrame = () => 0
if (typeof globalThis.cancelAnimationFrame !== "function") globalThis.cancelAnimationFrame = () => {}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-prompt-templates-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const reactStub = path.join(tmpDir, "__react_stub.mjs")
fs.writeFileSync(reactStub, "export const useSyncExternalStore = (_sub, get) => get();\nexport default {};\n")
let stubId = 0
function stubFor(specifier, head = "") {
  if (specifier === "react") return reactStub
  const names = [...(head.match(/\{([^}]+)\}/)?.[1] ?? "").split(",")].map((s) => s.trim().split(/\s+as\s+/)[0].trim()).filter(Boolean)
  const file = path.join(tmpDir, `__pkg_stub_${stubId++}.mjs`)
  fs.writeFileSync(file, names.map((n) => `export const ${n} = () => undefined;`).join("\n") + "\nexport default {};\n")
  return file
}

const compiled = new Map()
function compileTs(filename) {
  if (compiled.has(filename)) return compiled.get(filename)
  if (!filename.startsWith(path.join(appDir, "src") + path.sep)) return filename
  const rel = path.relative(path.join(appDir, "src"), filename)
  const target = path.join(tmpDir, rel.replace(/\.tsx?$/, ".mjs"))
  compiled.set(filename, target)
  const source = fs.readFileSync(filename, "utf8")
  if (!ts && filename.endsWith(".tsx")) {
    const names = new Set([
      ...[...source.matchAll(/^export\s+(?:async\s+)?(?:const|let|function|class)\s+([A-Za-z_$][\w$]*)/gm)].map((m) => m[1]),
      ...[...source.matchAll(/^export\s*\{([^}]+)\}/gm)].flatMap((m) =>
        m[1]
          .split(",")
          .map((s) => s.trim())
          .filter((s) => s && !/^type\s+/.test(s))
          .map((s) => s.split(/\s+as\s+/).pop().trim())
          .filter((s) => /^[A-Za-z_$][\w$]*$/.test(s)),
      ),
    ])
    fs.mkdirSync(path.dirname(target), { recursive: true })
    fs.writeFileSync(target, [...names].map((n) => `export const ${n} = () => undefined;`).join("\n") + "\n")
    return target
  }
  let outputText = ts
    ? ts.transpileModule(source, {
        compilerOptions: {
          target: ts.ScriptTarget.ES2022,
          module: ts.ModuleKind.ESNext,
          jsx: ts.JsxEmit.ReactJSX,
        },
      }).outputText
    : stripTypeScriptTypes(source, { mode: "transform" })
  outputText = outputText.replace(/^(\s*(?:import|export)\b[^;\n]*?\bfrom\s+)(["'])([^"']+)\2/gm, (whole, head, quote, specifier) => {
    if (specifier.endsWith(".css")) return whole
    let resolved
    if (specifier.startsWith(".")) {
      const base = path.resolve(path.dirname(filename), specifier)
      if (base.endsWith(".json") && fs.existsSync(base)) {
        const jsonTarget = path.join(tmpDir, path.relative(path.join(appDir, "src"), base) + ".mjs")
        fs.mkdirSync(path.dirname(jsonTarget), { recursive: true })
        fs.writeFileSync(jsonTarget, `export default ${fs.readFileSync(base, "utf8")};\n`)
        return `${head}${quote}${pathToFileURL(jsonTarget).href}${quote}`
      }
      const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
      if (!found) return whole
      resolved = compileTs(found)
    } else {
      try {
        resolved = require.resolve(specifier)
        if (resolved.endsWith(".cjs") && fs.existsSync(resolved.slice(0, -4) + ".js")) resolved = resolved.slice(0, -4) + ".js"
      } catch {
        resolved = stubFor(specifier, head)
      }
    }
    return `${head}${quote}${pathToFileURL(resolved).href}${quote}`
  })
  outputText = outputText.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
  fs.mkdirSync(path.dirname(target), { recursive: true })
  fs.writeFileSync(target, outputText)
  return target
}

const loadTs = (rel) => import(pathToFileURL(compileTs(path.join(appDir, "src", rel))).href)

const { canonicalToolId, promptPlaceholder, promptStarter, starterPromptFields } = await loadTs("canvas/promptTemplates.ts")
const { goingOn } = await loadTs("canvas/toolchange.ts")
const { Placer } = await loadTs("canvas/place.ts")

const h3ShotTool = {
  id: "minimax-h3/generate",
  package: "_/minimax-h3",
  package_title: "MiniMax H3",
  function: "generate",
  release: "0.16.0",
  name: "shot",
  label: "Shot",
  makes: "video",
  fields: [
    { field: "summary", type: "prompt", label: "Summary" },
    {
      field: "beats",
      type: "group",
      list: true,
      min_items: 1,
      label: "Beats",
      members: [
        { field: "duration", type: "number", label: "Duration", default: 15, total: true, unit: "s" },
        { field: "description", type: "prompt", label: "Description" },
      ],
    },
    { field: "soundscape", type: "prompt", label: "Soundscape", placeholder: "N/A" },
    { field: "music", type: "prompt", label: "Music", placeholder: "N/A" },
  ],
}

const h3EditTool = {
  id: "minimax-h3/edit",
  package: "_/minimax-h3",
  package_title: "MiniMax H3",
  function: "edit",
  release: "0.16.0",
  name: "edit",
  label: "MiniMax H3 Edit",
  makes: "video",
  fields: [
    { field: "plate", type: "slot", accept: "video", required: true, label: "Plate" },
    { field: "summary", type: "prompt", label: "Summary" },
    {
      field: "beats",
      type: "group",
      list: true,
      min_items: 1,
      label: "Beats",
      members: [
        { field: "duration", type: "number", label: "Duration", default: 15, total: true, unit: "s" },
        { field: "description", type: "prompt", label: "Description" },
      ],
    },
  ],
}

const imagePromptTool = (id, label = "Image") => ({
  id,
  package: `_/${id.split("/")[0]}`,
  package_title: label,
  function: id.split("/")[1],
  release: "0.1.0",
  name: "image",
  label,
  makes: "image",
  fields: [{ field: "instructions", type: "prompt", label: "Instructions" }],
})

const hyNomasTool = {
  id: "hy-nomas/generate",
  package: "_/hy-nomas",
  package_title: "Hy-Nomas",
  function: "generate",
  release: "0.1.0",
  name: "video",
  label: "Hy-Nomas",
  makes: "video",
  fields: [{ field: "prompt", type: "words", label: "Prompt" }],
}

test("canonicalToolId normalizes org, local, root namespace, and release suffixes", () => {
  assert.equal(canonicalToolId("_/minimax-h3/generate@0.16.0"), "minimax-h3/generate")
  assert.equal(canonicalToolId("cozy/minimax-h3/generate@0.16.0"), "minimax-h3/generate")
  assert.equal(canonicalToolId("local/minimax-h3-image/generate"), "minimax-h3-image/generate")
  assert.equal(canonicalToolId("my-org/Fibo-2/Image@0.2.0"), "fibo-2/image")
  assert.equal(canonicalToolId("Fibo-2/Image@0.2.0"), "fibo-2/image")
  assert.equal(canonicalToolId(null), "")
})

test("starterPromptFields populates verified starter templates for structured-template models only", () => {
  // MiniMax H3 Shot (official T2VA Case 1 from VIDEO_PROMPT_WRITING_GUIDE_base_en.md)
  const shot = starterPromptFields(h3ShotTool)
  assert.equal(shot.summary, undefined, "T2VA starter leaves summary empty per base guide §2.1")
  assert.ok(Array.isArray(shot.beats) && shot.beats.length === 1)
  assert.equal(shot.beats[0].duration, 15, "preserves schema beat duration default")
  assert.ok(shot.beats[0].description.startsWith("[Shot 1] Live-action, cinematic,"))
  assert.ok(shot.beats[0].description.includes("pushes in with small amplitude at slow speed"))
  assert.ok(shot.beats[0].description.includes("(S1)"))
  assert.ok(shot.beats[0].description.includes("<d>[English] First batch of the morning.</d>"))
  assert.equal(shot.beats[0].description.includes("<English>"), false, "must use [English], not <English>")
  assert.ok(shot.beats[0].description.includes("[Shot 2] At 00:05.000, the camera cuts to"))
  assert.equal(typeof shot.soundscape, "string")
  assert.ok(shot.soundscape.includes("Wooden shutters"))
  assert.equal(typeof shot.music, "string")
  assert.ok(shot.music.includes("acoustic-guitar"))

  // MiniMax H3 Edit (official video-editing structure aligned with Cozy's plate-edit pipeline: no unbound <Video 1>)
  const edit = starterPromptFields(h3EditTool)
  assert.equal(typeof edit.summary, "string")
  assert.ok(edit.summary.startsWith("[video editing] "))
  assert.equal(edit.summary.includes("<Video 1>"), false, "plate travels via DiT guide_rows, not Qwen <Video 1>")
  assert.equal(edit.summary.includes("audio reuse"), false, "no <Audio N> reference on blank edit box")
  assert.equal(edit.beats[0].duration, 15)
  assert.ok(edit.beats[0].description.startsWith("[Shot 1] Live-action, cinematic,"))
  assert.equal(edit.beats[0].description.includes("<Video 1>"), false, "no dangling <Video 1> in beat starter")
  assert.ok(edit.beats[0].description.includes("\nAt 00:05.000, "), "continuous change uses plain At MM:SS.mmm, without [Shot 2] cut")

  // Fibo 2.0 (valid structured JSON using canonical Bria keys)
  for (const id of ["fibo-2/image", "_/fibo-2/image@0.1.0"]) {
    const fibo = starterPromptFields(imagePromptTool(id, "Fibo 2.0"))
    const fiboParsed = JSON.parse(fibo.instructions)
    assert.equal(typeof fiboParsed.short_description, "string")
    assert.equal(typeof fiboParsed.lighting?.conditions, "string")
    assert.equal(typeof fiboParsed.style_medium, "string")
  }

  // Hy-Nomas (valid structured JSON matching HyNomasPromptSpec)
  const hy = starterPromptFields(hyNomasTool)
  const hyParsed = JSON.parse(hy.prompt)
  assert.equal(typeof hyParsed.Style, "string")
  assert.equal(typeof hyParsed.perspective_view, "string")
  assert.equal(typeof hyParsed.visual_description_long, "string")

  // MiniMax H3 Image (official T2I guide structure: task/viewpoint/contact/light/no-text)
  for (const id of ["minimax-h3-image/generate", "_/minimax-h3-image/generate@0.1.0", "cozy/minimax-h3-image/generate", "local/minimax-h3-image/generate"]) {
    const h3Img = starterPromptFields(imagePromptTool(id, "MiniMax-H3-Image"))
    assert.equal(typeof h3Img.instructions, "string")
    assert.ok(h3Img.instructions.includes("naturalistic photograph"))
    assert.ok(h3Img.instructions.includes("The image contains no text, letters, or numbers."))
  }

  // Plain natural-language models (including p-h3-image and SDXL) stay completely blank
  for (const plainId of [
    "p-h3-image/generate",
    "sdxl/image",
    "flux-2/image",
    "flux.3-klein/image",
    "qwen-image-2/image",
    "moss-image/image",
    "ltx-2.5/generate",
    "kandinsky-6/generate",
    "minimax-h3/upscale",
    "minimax-h3/retake",
  ]) {
    assert.deepEqual(starterPromptFields(imagePromptTool(plainId)), {}, `${plainId} must stay blank`)
  }

  // Mention-parser safety: no starter template may contain an unreserved `<name>` (including dotted/spanned
  // forms like `<name.1>`, `<name.part>`, `<name:0-10>`, `<name:90deg>`) that Calcifer's `graph::mention`
  // would flag as a missing project mention.
  const h3Reserved = new Set(["d", "scenetrans", "cutoff"])
  const collectStrings = (v) =>
    typeof v === "string" ? [v] : Array.isArray(v) ? v.flatMap(collectStrings) : v && typeof v === "object" ? Object.values(v).flatMap(collectStrings) : []
  for (const [label, fields, reserved] of [
    ["minimax-h3/generate", shot, h3Reserved],
    ["minimax-h3/edit", edit, h3Reserved],
    ["minimax-h3-image/generate", starterPromptFields(imagePromptTool("minimax-h3-image/generate")), new Set()],
    ["fibo-2/image", starterPromptFields(imagePromptTool("fibo-2/image")), new Set()],
    ["hy-nomas/generate", starterPromptFields(hyNomasTool), new Set()],
  ]) {
    for (const s of collectStrings(fields)) {
      for (const m of s.matchAll(/<([^<>\n]+)>/g)) {
        const inner = m[1]
        const nameMatch = inner.match(/^([\p{L}\p{N}_-]+)(?:[.:][^<>\s]*)?$/u)
        if (nameMatch) {
          assert.ok(reserved.has(nameMatch[1].toLowerCase()), `${label} starter contains unreserved Calcifer mention <${inner}>`)
        }
      }
    }
  }
})

test("promptPlaceholder returns multi-line template hints and preserves schema placeholders", () => {
  const h3GenSummaryHint = promptPlaceholder("minimax-h3/generate", "summary")
  assert.ok(h3GenSummaryHint?.includes("subject_definitions:"))
  assert.ok(h3GenSummaryHint?.includes("<asset> is the character shown in <Picture 1>."))
  assert.ok(h3GenSummaryHint?.includes("summary:\n[reference generation]"))
  assert.ok(h3GenSummaryHint?.includes("retention_analysis:"))
  assert.ok(h3GenSummaryHint?.includes("<asset>: fully_preserved"))
  assert.ok(promptPlaceholder("minimax-h3/generate", "beats.0.description")?.includes("[Shot 1]"))
  assert.ok(promptPlaceholder("minimax-h3/generate", "beats.3.description")?.includes("<d>[English]"))
  assert.ok(promptPlaceholder("minimax-h3/generate", "soundscape", "N/A")?.includes("ambient sound"))
  assert.ok(promptPlaceholder("minimax-h3/generate", "music", "N/A")?.includes("audience-only background music"))
  const h3EditSummaryHint = promptPlaceholder("minimax-h3/edit", "summary")
  assert.ok(h3EditSummaryHint?.includes("subject_definitions:"))
  assert.ok(h3EditSummaryHint?.includes("<asset> is the character shown in <Picture 1>."))
  assert.ok(h3EditSummaryHint?.includes("summary:\n[video editing + reference generation]"))
  assert.ok(h3EditSummaryHint?.includes("[video editing] for plate-only edits"))
  assert.ok(h3EditSummaryHint?.includes("retention_analysis:"))
  assert.ok(h3EditSummaryHint?.includes("<asset>: fully_preserved"))
  assert.equal(h3EditSummaryHint?.includes("<Video 1>"), false, "plate travels via DiT guide_rows, not Qwen <Video 1>")
  const h3EditBeatHint = promptPlaceholder("minimax-h3/edit", "beats.0.description")
  assert.ok(h3EditBeatHint?.includes("[Shot 1]") && h3EditBeatHint.includes("<d>[English]") && !h3EditBeatHint.includes("<Video 1>"))
  const h3ImgHint = promptPlaceholder("minimax-h3-image/generate", "instructions")
  assert.ok(h3ImgHint?.includes("<Subject 1>") && h3ImgHint.includes("The target image") && h3ImgHint.includes("quoted text"))
  assert.equal(h3ImgHint?.includes("subject_definitions:"), false, "minimax-h3-image must not suggest H3 video headers")
  assert.equal(promptPlaceholder("p-h3-image/generate", "instructions", null), undefined)
  assert.ok(promptPlaceholder("fibo-2/image", "instructions")?.includes('"short_description"'))
  assert.ok(promptPlaceholder("hy-nomas/generate", "prompt")?.includes('"visual_description_long"'))
  assert.equal(promptPlaceholder("sdxl/image", "instructions", null), undefined)
  assert.equal(promptPlaceholder("ltx-2.5/retake", "prompt", "What happens instead, and what is heard"), "What happens instead, and what is heard")
})

test("promptStarter returns on-demand examples per field for Insert example without pre-filling blank boxes", () => {
  assert.equal(promptStarter("minimax-h3/generate", "summary"), undefined)
  assert.ok(promptStarter("minimax-h3/generate", "beats.0.description")?.startsWith("[Shot 1] Live-action, cinematic,"))
  assert.ok(promptStarter("minimax-h3/generate", "beats.2.description")?.includes("<d>[English] First batch of the morning.</d>"))
  assert.ok(promptStarter("minimax-h3/generate", "soundscape")?.includes("Wooden shutters"))
  assert.ok(promptStarter("minimax-h3/generate", "music")?.includes("acoustic-guitar"))
  assert.ok(promptStarter("minimax-h3/edit", "summary")?.startsWith("[video editing] "))
  assert.ok(promptStarter("minimax-h3/edit", "beats.0.description")?.startsWith("[Shot 1] Live-action, cinematic,"))
  assert.ok(promptStarter("minimax-h3-image/generate", "instructions")?.includes("naturalistic photograph"))
  assert.ok(promptStarter("fibo-2/image", "instructions")?.includes('"short_description"'))
  assert.ok(promptStarter("hy-nomas/generate", "prompt")?.includes('"visual_description_long"'))
  assert.equal(promptStarter("sdxl/image", "instructions"), undefined)
  assert.equal(promptStarter("p-h3-image/generate", "instructions"), undefined)
  assert.equal(promptStarter(null, "instructions"), undefined)
})

test("Placer.addTool keeps new blank boxes empty so placeholders and Insert example show, and goingOn preserves user prompts", () => {
  const placed = []
  const fakeStore = {
    place(wanted, view) {
      placed.push({ wanted, view })
      return wanted
    },
  }
  const placer = new Placer(fakeStore, {}, { create: async () => ({ id: "p", code: "" }), adopt() {} })

  // 1. Brand-new blank structured boxes start empty (no pre-filled baker/potter/JSON trap).
  placer.addTool(imagePromptTool("fibo-2/image", "Fibo 2.0"), { x: 200, y: 200 })
  assert.equal(placed[0].view.asset.fields.instructions, undefined)

  // 2. Explicit caller-provided instructions are preserved.
  placer.addTool(imagePromptTool("fibo-2/image", "Fibo 2.0"), { x: 200, y: 200 }, { instructions: "custom prompt" })
  assert.equal(placed[1].view.asset.fields.instructions, "custom prompt")

  // 3. Brand-new blank MiniMax-H3-Image, MiniMax-H3 Shot, P-H3-Image, and SDXL all start blank.
  placer.addTool(imagePromptTool("minimax-h3-image/generate", "MiniMax-H3-Image"), { x: 200, y: 200 })
  assert.equal(placed[2].view.asset.fields.instructions, undefined)

  placer.addTool(h3ShotTool, { x: 200, y: 200 })
  assert.equal(placed[3].view.asset.fields.summary, undefined)
  assert.equal(placed[3].view.asset.fields.soundscape, undefined)
  assert.equal(placed[3].view.asset.fields.music, undefined)
  assert.equal(placed[3].view.asset.fields.beats?.[0]?.description, undefined)

  placer.addTool(imagePromptTool("p-h3-image/generate", "P-H3-Image"), { x: 200, y: 200 })
  assert.equal(placed[4].view.asset.fields.instructions, undefined)

  placer.addTool(imagePromptTool("sdxl/image", "SDXL"), { x: 200, y: 200 })
  assert.equal(placed[5].view.asset.fields.instructions, undefined)

  // 4. Attaching Fibo 2.0 onto an existing picture box (`goingOn`) injects `<edit:self.1>`, NOT the T2I JSON starter.
  const existingPhoto = {
    name: "photo",
    standing: "current",
    kind: "image",
    noun: "version",
    versions: 1,
    version: 1,
    sha256: "abcdef0123456789",
    path: "files/abcdef.png",
    field: "image",
    status: "version 1",
    fields: { node_kind: "image" },
  }
  const step = goingOn(existingPhoto, existingPhoto.fields, undefined, imagePromptTool("fibo-2/image", "Fibo 2.0"), 1)
  assert.equal(step.row.fields.instructions, "<edit:self.1>")

  // 5. Attaching a structured tool onto an empty box (`goingOn`) leaves prompt fields empty so placeholders show immediately.
  const blankVideo = {
    name: "clip",
    standing: "missing",
    kind: "video",
    noun: "take",
    versions: 0,
    status: "",
    fields: { node_kind: "video" },
  }
  const blankStep = goingOn(blankVideo, blankVideo.fields, undefined, h3ShotTool)
  assert.equal(blankStep.fields.summary, undefined)
  assert.equal(blankStep.fields.beats?.[0]?.description, undefined)
  assert.equal(blankStep.fields.soundscape, undefined)
  assert.equal(blankStep.fields.music, undefined)

  // 6. Swapping tools (`goingOn`) preserves user-written text in main prompt without leaking bakery starter text.
  const ltxTool = {
    id: "ltx-2.5/generate",
    package: "_/ltx-2.5",
    package_title: "LTX 2.5",
    function: "generate",
    release: "0.1.0",
    name: "shot",
    label: "LTX 2.5",
    makes: "video",
    fields: [{ field: "prompt", type: "prompt", label: "Prompt" }],
  }
  const authoredVideo = {
    ...blankVideo,
    tool: ltxTool.id,
    fields: { node_kind: "video", prompt: "My custom dragon scene" },
  }
  const swapStep = goingOn(authoredVideo, authoredVideo.fields, ltxTool, h3ShotTool)
  assert.equal(swapStep.row.fields.summary, "My custom dragon scene", "user prompt preserved on tool swap")
  assert.equal(swapStep.row.fields.beats?.[0]?.description, undefined, "no bakery starter injected on tool swap")
  assert.equal(swapStep.row.fields.soundscape, undefined, "blank-only bakery soundscape must not leak into tool swaps")
  assert.equal(swapStep.row.fields.music, undefined, "blank-only bakery music must not leak into tool swaps")

  // 7. Custom-duration or multi-beat empty beat arrays are NEVER clobbered.
  const customDurationVideo = {
    ...blankVideo,
    tool: h3EditTool.id,
    fields: { node_kind: "video", beats: [{ duration: 25 }] },
  }
  const customDurStep = goingOn(customDurationVideo, customDurationVideo.fields, h3EditTool, h3ShotTool)
  assert.deepEqual(customDurStep.row.fields.beats, [{ duration: 25 }], "custom beat duration preserved")

  const multiBeatVideo = {
    ...blankVideo,
    tool: h3EditTool.id,
    fields: { node_kind: "video", beats: [{ duration: 15 }, { duration: 15 }] },
  }
  const multiBeatStep = goingOn(multiBeatVideo, multiBeatVideo.fields, h3EditTool, h3ShotTool)
  assert.deepEqual(multiBeatStep.row.fields.beats, [{ duration: 15 }, { duration: 15 }], "multi-beat array preserved")
})

test("CanvasStore.madeFrom sets the <from> reference without injecting bakery starter text", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  const created = []
  const client = {
    async newAsset(_project, _once, body) {
      created.push(body)
      return { name: body.name, etag: "e1", kept: {} }
    },
    async moveCards() { return { seq: 2, kept: {} } },
  }
  const outbox = {
    add(action) { Promise.resolve().then(() => action.send(new AbortController().signal, "a1")).then((res) => action.done?.(res)) },
    owing: () => () => {},
    wait: () => Promise.resolve(),
  }
  const store = new CanvasStore(client, outbox, "proj-t", [])
  store.addTools([h3ShotTool, h3EditTool])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ hero: { x: 0, y: 0, w: 240 } }, 0, 1)
  const b0 = nextProjectOrder()
  store.applyState({
    id: "proj-t",
    assets: [{ name: "hero", standing: "current", kind: "image", noun: "version", versions: 1, status: "", fields: {}, chosen: [] }],
    entities: [],
    began: b0,
    wholeBegan: b0,
  })

  // Dropping MiniMax H3 Shot onto an image box creates a new Shot box reading <hero> in summary with empty beats.
  store.putTool("hero", h3ShotTool)
  await new Promise((r) => setTimeout(r, 15))
  assert.equal(created.length, 1)
  assert.equal(created[0].fields.summary, "<hero>")
  assert.equal(created[0].fields.beats?.[0]?.description, undefined, "no bakery starter injected into madeFrom drops")
  assert.equal(created[0].fields.soundscape, undefined, "blank-only bakery soundscape must not leak into madeFrom drops")
  assert.equal(created[0].fields.music, undefined, "blank-only bakery music must not leak into madeFrom drops")
  store.retire()
})
