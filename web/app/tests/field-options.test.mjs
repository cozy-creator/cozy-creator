import assert from "node:assert/strict"
import fs from "node:fs"
import { stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const srcDir = path.join(path.dirname(testsDir), "src")
const repoRoot = path.resolve(testsDir, "..", "..", "..")
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-field-options-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const compiled = new Map()
function loadTs(rel) {
  const filename = path.join(srcDir, rel)
  const compile = (file) => {
    if (compiled.has(file)) return compiled.get(file)
    const relPath = path.relative(srcDir, file)
    const target = path.join(tmpDir, relPath.replace(/\.tsx?$/, ".mjs"))
    compiled.set(file, target)
    let js = stripTypeScriptTypes(fs.readFileSync(file, "utf8"), { mode: "strip" })
    js = js.replace(/^(\s*import\b[^;\n]*?\bfrom\s+)(["'])([^"']+)\2/gm, (whole, head, quote, specifier) => {
      if (!specifier.startsWith(".")) return whole
      const base = path.resolve(path.dirname(file), specifier)
      const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
      if (!found) return whole
      return `${head}${quote}${pathToFileURL(compile(found)).href}${quote}`
    })
    fs.mkdirSync(path.dirname(target), { recursive: true })
    fs.writeFileSync(target, js)
    return target
  }
  return import(pathToFileURL(compile(filename)).href)
}

const { sortChoiceOptions, isFieldRelevant } = await loadTs("canvas/fieldOptions.ts")
const { fieldsOf, heldBeyond } = await loadTs("canvas/controls.ts")
const { chipWords, slotFieldFor, toolSlotsOf } = await loadTs("canvas/text.ts")

test("sortChoiceOptions sorts numeric and same-unit lists ascending without mutating input", () => {
  const raw = [1, 16, 4, 2, 8]
  assert.deepEqual(sortChoiceOptions(raw), [1, 2, 4, 8, 16])
  assert.deepEqual(raw, [1, 16, 4, 2, 8])

  assert.deepEqual(sortChoiceOptions(["1080p", "720p"]), ["720p", "1080p"])
  assert.deepEqual(sortChoiceOptions(["1080p", "1440p", "2160p", "768p"]), ["768p", "1080p", "1440p", "2160p"])
  assert.deepEqual(sortChoiceOptions(["2.25", "1"]), ["1", "2.25"])
  assert.deepEqual(sortChoiceOptions(["16 MP", "1 MP", "4 MP"]), ["1 MP", "4 MP", "16 MP"])
  assert.deepEqual(sortChoiceOptions([]), [])
  assert.deepEqual(sortChoiceOptions([4]), [4])
})

test("sortChoiceOptions preserves non-numeric, semantic, mixed-unit, and aspect-ratio orders", () => {
  assert.deepEqual(sortChoiceOptions(["draft", "standard", "full"]), ["draft", "standard", "full"])
  assert.deepEqual(sortChoiceOptions(["minimal", "low", "medium", "high", "xhigh"]), ["minimal", "low", "medium", "high", "xhigh"])
  assert.deepEqual(sortChoiceOptions(["720p", "4k"]), ["720p", "4k"])
  assert.deepEqual(sortChoiceOptions(["2.39:1", "1.85:1", "1.90:1", "1.43:1"]), ["2.39:1", "1.85:1", "1.90:1", "1.43:1"])
  assert.deepEqual(sortChoiceOptions(["16:9", "9:16", "1:1"]), ["16:9", "9:16", "1:1"])
})

const sdxlFields = [
  { field: "instructions", type: "prompt", label: "Instructions", required: false },
  { field: "image", type: "slot", accept: "image", label: "Image", required: false },
  { field: "strength", type: "number", label: "Strength", default: 0.9, advanced: true, min: 0, max: 1 },
  { field: "reference_strength", type: "number", label: "Reference strength", default: 0.4, advanced: true, min: 0, max: 2 },
  { field: "megapixels", type: "choice", label: "Megapixels", default: 4, options: [1, 2, 4, 8, 16] },
]

const strengthField = sdxlFields.find((f) => f.field === "strength")
const refStrengthField = sdxlFields.find((f) => f.field === "reference_strength")
const megapixelsField = sdxlFields.find((f) => f.field === "megapixels")

test("isFieldRelevant hides strength and reference_strength on pure text-to-image", () => {
  const values = { instructions: "a cabin in the snowy mountains" }
  assert.equal(isFieldRelevant(strengthField, sdxlFields, values), false)
  assert.equal(isFieldRelevant(refStrengthField, sdxlFields, values), false)
  assert.equal(isFieldRelevant(megapixelsField, sdxlFields, values), true)
})

test("isFieldRelevant shows only reference_strength for plain reference mentions", () => {
  const values = { instructions: "portrait of <hero> in golden light" }
  assert.equal(isFieldRelevant(strengthField, sdxlFields, values), false)
  assert.equal(isFieldRelevant(refStrengthField, sdxlFields, values), true)

  // A box literally named `edit` (without colon) is a plain reference, not an edit target.
  const boxNamedEdit = { instructions: "style of <edit>" }
  assert.equal(isFieldRelevant(strengthField, sdxlFields, boxNamedEdit), false)
  assert.equal(isFieldRelevant(refStrengthField, sdxlFields, boxNamedEdit), true)
})

test("isFieldRelevant shows only strength for <edit:...> mention or attached image slot", () => {
  const editMention = { instructions: "relight <edit:photo> at sunset" }
  assert.equal(isFieldRelevant(strengthField, sdxlFields, editMention), true)
  assert.equal(isFieldRelevant(refStrengthField, sdxlFields, editMention), false)

  const upperEdit = { instructions: "relight <EDIT:photo.2> at sunset" }
  assert.equal(isFieldRelevant(strengthField, sdxlFields, upperEdit), true)
  assert.equal(isFieldRelevant(refStrengthField, sdxlFields, upperEdit), false)

  const slotAttached = { instructions: "oil painting", image: "<photo>" }
  assert.equal(isFieldRelevant(strengthField, sdxlFields, slotAttached), true)
  assert.equal(isFieldRelevant(refStrengthField, sdxlFields, slotAttached), false)
})

test("isFieldRelevant shows both sliders when edit target and reference mention are both present", () => {
  const bothMentions = { instructions: "relight <edit:photo> with <hero>" }
  assert.equal(isFieldRelevant(strengthField, sdxlFields, bothMentions), true)
  assert.equal(isFieldRelevant(refStrengthField, sdxlFields, bothMentions), true)

  const slotAndRef = { instructions: "styled like <hero>", image: "<photo>" }
  assert.equal(isFieldRelevant(strengthField, sdxlFields, slotAndRef), true)
  assert.equal(isFieldRelevant(refStrengthField, sdxlFields, slotAndRef), true)
})

test("isFieldRelevant preserves explicitly customized non-default values and ignores default values", () => {
  assert.equal(isFieldRelevant(strengthField, sdxlFields, { instructions: "cabin", strength: 0.6 }), true)
  assert.equal(isFieldRelevant(strengthField, sdxlFields, { instructions: "cabin", strength: 0.9 }), false)
  assert.equal(isFieldRelevant(refStrengthField, sdxlFields, { instructions: "cabin", reference_strength: 0.8 }), true)
  assert.equal(isFieldRelevant(refStrengthField, sdxlFields, { instructions: "cabin", reference_strength: 0.4 }), false)
})

test("isFieldRelevant never hides strength on required-media upscale tools or control rows", () => {
  const h3UpscaleFields = [
    { field: "video", type: "slot", accept: "video", label: "Video", required: true },
    { field: "prompt", type: "prompt", label: "Prompt", required: false },
    { field: "to", type: "choice", label: "To", default: "1440p", options: ["1080p", "1440p", "2160p"] },
    { field: "strength", type: "number", label: "Strength", default: 0.7, advanced: true, min: 0.7, max: 0.909 },
  ]
  assert.equal(isFieldRelevant(h3UpscaleFields[3], h3UpscaleFields, {}), true)

  const controlMembers = [
    { field: "image", type: "slot", accept: "image", label: "Image", required: true },
    { field: "kind", type: "choice", label: "Kind", required: true, options: ["canny", "depth"] },
    { field: "strength", type: "number", label: "Strength", default: 1, min: 0, max: 2 },
  ]
  assert.equal(isFieldRelevant(controlMembers[2], controlMembers, {}), true)
})

test("builtin package manifests declare numeric and semantic option literals in order", () => {
  const readBuiltin = (name) => JSON.parse(fs.readFileSync(path.join(repoRoot, "crates/api/builtins", name), "utf8"))
  const findField = (doc, epName, fieldName) =>
    doc.entrypoints.find((e) => e.name === epName).request.fields.find((f) => f.name === fieldName)

  const sdxl = readBuiltin("sdxl.json")
  assert.deepEqual(findField(sdxl, "image", "megapixels").type.literal, [1, 2, 4, 8, 16])
  assert.equal(findField(sdxl, "image", "megapixels").default, 4)

  const ltx = readBuiltin("ltx-2.5.json")
  assert.deepEqual(findField(ltx, "generate", "resolution").type.literal, ["720p", "1080p"])

  const h3 = readBuiltin("minimax-h3.json")
  for (const ep of ["latent_upscale", "regenerate_shot"]) {
    assert.deepEqual(findField(h3, ep, "resolution").type.literal, ["768p", "1080p", "1440p", "2160p"])
  }
  for (const ep of ["edit", "fl2va_segment", "generate", "ref2va_segment", "regenerate_shot", "retake"]) {
    assert.deepEqual(findField(h3, ep, "quality").type.literal, ["draft", "standard", "full"])
  }
  const renderShotQuality = findField(h3, "render_shot", "shot").type.fields.find((f) => f.name === "quality")
  assert.deepEqual(renderShotQuality.type.literal, ["draft", "standard", "full"])

  const qwen3 = readBuiltin("qwen3.json")
  for (const ep of ["ask", "caption", "write"]) {
    assert.deepEqual(findField(qwen3, ep, "reasoning_effort").type.union[1].literal, ["minimal", "low", "medium", "high", "xhigh"])
  }
})

test("all 8 builtin image manifests mark prompt_upsampling/magic_prompt hidden while keeping API/CLI opt-in intact", () => {
  const readBuiltin = (name) => JSON.parse(fs.readFileSync(path.join(repoRoot, "crates/api/builtins", name), "utf8"))
  const expected = [
    ["qwen-image-2.json", "image", "prompt_upsampling", false],
    ["minimax-h3-image.json", "generate", "prompt_upsampling", false],
    ["ideogram-4-6.json", "image", "magic_prompt", false],
    ["hunyuan-image-3.json", "image", "prompt_upsampling", false],
    ["flux-2.json", "image", "prompt_upsampling", false],
    ["flux.3-klein.json", "image", "prompt_upsampling", false],
    ["p-h3-image.json", "generate", "prompt_upsampling", false],
    ["fibo-2.json", "image", "prompt_upsampling", true],
  ]

  for (const [manifest, epName, fieldName, expectedDefault] of expected) {
    const doc = readBuiltin(manifest)
    const ep = doc.entrypoints.find((entry) => entry.name === epName)
    assert.ok(ep, `${manifest} missing entrypoint ${epName}`)
    const field = ep.request.fields.find((entry) => entry.name === fieldName)
    assert.ok(field, `${manifest}/${epName} missing field ${fieldName}`)
    assert.equal(field.default, expectedDefault, `${manifest}/${epName}.${fieldName} default mismatch`)
    assert.equal(field.extra?.hidden, true, `${manifest}/${epName}.${fieldName} must set extra.hidden = true`)
    assert.equal(ep.invocable.defaults[`request/${fieldName}`], expectedDefault, `${manifest}/${epName} invocable default mismatch`)
    assert.ok(ep.invocable.parameters.includes(fieldName), `${manifest}/${epName} must keep ${fieldName} callable via API/CLI`)
  }
})

test("isFieldRelevant hides hidden upsampler toggles while keeping non-hidden toggles and preventing HeldLine fallback", () => {
  const qwenFields = [
    { field: "instructions", type: "prompt", label: "Instructions", required: false },
    { field: "megapixels", type: "choice", label: "Megapixels", default: 2, options: [1, 2, 4] },
    { field: "prompt_upsampling", type: "toggle", label: "Prompt upsampling", default: false, advanced: true, hidden: true },
  ]
  const ideogramFields = [
    { field: "instructions", type: "prompt", label: "Instructions", required: false },
    { field: "magic_prompt", type: "toggle", label: "Magic prompt", default: false, advanced: true, hidden: true },
  ]
  const fiboFields = [
    { field: "instructions", type: "prompt", label: "Instructions", required: false },
    { field: "prompt_upsampling", type: "toggle", label: "Prompt upsampling", default: true, advanced: true, hidden: true },
  ]
  const whenFixtureFields = [
    { field: "instructions", type: "prompt", label: "Instructions", required: false },
    { field: "prompt_upsampling", type: "toggle", label: "Prompt upsampling", default: true, advanced: true },
  ]

  assert.equal(isFieldRelevant(qwenFields[2], qwenFields, {}), false)
  assert.equal(isFieldRelevant(qwenFields[2], qwenFields, { prompt_upsampling: true }), false)
  assert.equal(isFieldRelevant(ideogramFields[1], ideogramFields, {}), false)
  assert.equal(isFieldRelevant(ideogramFields[1], ideogramFields, { magic_prompt: true }), false)
  assert.equal(isFieldRelevant(fiboFields[1], fiboFields, {}), false)
  assert.equal(isFieldRelevant(fiboFields[1], fiboFields, { prompt_upsampling: false }), false)
  assert.equal(isFieldRelevant(qwenFields[1], qwenFields, {}), true)
  // Non-hidden `prompt_upsampling` (e.g. local `when.py` fixture) stays visible.
  assert.equal(isFieldRelevant(whenFixtureFields[1], whenFixtureFields, {}), true)

  // Hidden fields remain declared in `fieldsOf`, so `heldBeyond` never renders a raw HeldLine for them.
  const tools = new Map([
    ["qwen-image-2/image", { id: "qwen-image-2/image", package: "qwen-image-2", package_title: "Qwen Image 2", function: "image", release: "1", name: "image_1", label: "Image", makes: "image", fields: qwenFields }],
  ])
  const declared = fieldsOf({ name: "still", kind: "image", tool: "qwen-image-2/image", fields: { prompt_upsampling: true } }, tools)
  assert.ok(declared.some((f) => f.field === "prompt_upsampling" && f.hidden === true))
  assert.deepEqual(heldBeyond({ prompt_upsampling: true, instructions: "a fox" }, declared), [])
})

test("isFieldRelevant hides empty single-asset slots on prompt-bearing tools, shows legacy values, and preserves mention chips", () => {
  const minimaxGenerateFields = [
    { field: "summary", type: "prompt", label: "Summary" },
    {
      field: "beats",
      type: "group",
      list: true,
      label: "Beats",
      members: [
        { field: "duration", type: "number", label: "Duration", default: 15, total: true },
        { field: "description", type: "prompt", label: "Description" },
      ],
    },
    { field: "first_frame", type: "slot", accept: "image", label: "First frame" },
    { field: "last_frame", type: "slot", accept: "image", label: "Last frame" },
  ]
  const firstFrame = minimaxGenerateFields[2]
  const lastFrame = minimaxGenerateFields[3]

  // Empty slots hidden on MiniMax-H3 Generate (inline `<first-frame:...>` / `<last-frame:...>` replace them).
  assert.equal(isFieldRelevant(firstFrame, minimaxGenerateFields, { summary: "A harbour at dusk." }), false)
  assert.equal(isFieldRelevant(lastFrame, minimaxGenerateFields, { summary: "<first-frame:opening> Pan left." }), false)

  // Legacy saved asset with explicit non-empty value still shows that slot so user can inspect or clear it.
  assert.equal(isFieldRelevant(firstFrame, minimaxGenerateFields, { first_frame: "<opening>" }), true)
  assert.equal(isFieldRelevant(lastFrame, minimaxGenerateFields, { first_frame: "<opening>" }), false)
  assert.equal(isFieldRelevant(firstFrame, minimaxGenerateFields, { first_frame: "" }), false)
  assert.equal(isFieldRelevant(firstFrame, minimaxGenerateFields, { first_frame: null }), false)

  // MiniMax-H3 Edit: required single `plate` slot is hidden when empty, visible when explicitly populated.
  const minimaxEditFields = [
    { field: "plate", type: "slot", accept: "video", label: "Plate", required: true, spans: "beats" },
    { field: "summary", type: "prompt", label: "Summary" },
  ]
  assert.equal(isFieldRelevant(minimaxEditFields[0], minimaxEditFields, { summary: "<plate:clip> Turn to rain." }), false)
  assert.equal(isFieldRelevant(minimaxEditFields[0], minimaxEditFields, { plate: "<clip>" }), true)

  // Group-nested prompt only (no top-level prompt) still counts as prompt-bearing.
  const beatsOnlyFields = [
    minimaxGenerateFields[1],
    firstFrame,
  ]
  assert.equal(isFieldRelevant(firstFrame, beatsOnlyFields, {}), false)
  assert.equal(isFieldRelevant(firstFrame, beatsOnlyFields, { first_frame: "<opening>" }), true)

  // Multi-asset list slots (`multiple: true`) stay visible on prompt-bearing tools.
  const multiSlot = { field: "references", type: "slot", accept: "image", label: "References", multiple: true }
  assert.equal(isFieldRelevant(multiSlot, [...minimaxGenerateFields, multiSlot], {}), true)

  // Declared slot fields stay intact in `fieldsOf` / `toolSlotsOf` / `slotFieldFor` / `chipWords` so inline mentions keep working.
  const tools = new Map([
    ["minimax-h3/generate", { id: "minimax-h3/generate", package: "minimax-h3", package_title: "MiniMax H3", function: "generate", release: "1", name: "shot_1", label: "Generate", makes: "video", fields: minimaxGenerateFields }],
  ])
  const declared = fieldsOf({ name: "shot_1", kind: "video", tool: "minimax-h3/generate", fields: {} }, tools)
  assert.deepEqual(toolSlotsOf(declared).map((f) => f.field), ["first_frame", "last_frame"])
  assert.equal(slotFieldFor(declared, "first-frame")?.label, "First frame")
  assert.equal(chipWords("first-frame:opening", declared), "First frame · Opening")
  assert.equal(chipWords("last-frame:ending.2", declared), "Last frame · Ending.2")
})

test("isFieldRelevant keeps slot boxes visible on promptless tools and plain-words tools", () => {
  const birefnetFields = [
    { field: "image", type: "slot", accept: "image", label: "Image", required: true },
  ]
  const upscaleFields = [
    { field: "image", type: "slot", accept: "image", label: "Image", required: true },
    { field: "scale", type: "choice", label: "Scale", default: 2, options: [2, 4] },
  ]
  const relayvsrFields = [
    { field: "video", type: "slot", accept: "video", label: "Video", required: true },
  ]
  // Plain `words` (`Type::Str`) tools do not support inline `<slot:name>` mentions in binder/autocomplete.
  const ltxFields = [
    { field: "prompt", type: "words", label: "Prompt" },
    { field: "first_frame", type: "slot", accept: "image", label: "First frame" },
  ]

  assert.equal(isFieldRelevant(birefnetFields[0], birefnetFields, {}), true)
  assert.equal(isFieldRelevant(upscaleFields[0], upscaleFields, {}), true)
  assert.equal(isFieldRelevant(relayvsrFields[0], relayvsrFields, {}), true)
  assert.equal(isFieldRelevant(ltxFields[1], ltxFields, {}), true)
})
