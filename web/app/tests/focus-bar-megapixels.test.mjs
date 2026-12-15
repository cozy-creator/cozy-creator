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
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-focus-mp-"))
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

const {
  formatMegapixelsValue,
  isPromotedMegapixelsField,
  megapixelsFieldOf,
  partitionAssetEditFields,
  resolveMegapixelsBarSpec,
  shouldPromoteMegapixels,
  stepMegapixelsValue,
} = await loadTs("canvas/megapixelsBar.ts")
const { fieldsOf, mainText } = await loadTs("canvas/controls.ts")

/** Minimal manifest-to-ToolField converter mirroring crates/api/src/calcifer/tool.rs for builtin assertions. */
function builtinFieldsOf(manifestFile, entrypointName) {
  const doc = JSON.parse(fs.readFileSync(path.join(repoRoot, "crates/api/builtins", manifestFile), "utf8"))
  const ep = doc.entrypoints.find((entry) => entry.name === entrypointName)
  assert.ok(ep, `${manifestFile} missing entrypoint ${entrypointName}`)
  const out = []
  for (const field of ep.request.fields) {
    const rawType = field.type
    const optional = Boolean(rawType?.union && rawType.union.includes("null"))
    const plain = optional ? rawType.union.find((branch) => branch !== "null") : rawType
    const extra = field.extra ?? {}
    const label = extra.label ?? field.name[0].toUpperCase() + field.name.slice(1).replaceAll("_", " ")
    const base = {
      field: field.name,
      label,
      required: field.wire === "required",
      default: field.default ?? undefined,
      auto: optional,
      advanced: extra.advanced === true,
      hidden: extra.hidden === true,
    }
    if (plain === "bool") {
      out.push({ ...base, type: "toggle" })
    } else if (plain === "str") {
      out.push({ ...base, type: "words", auto: false })
    } else if (plain?.prompt) {
      out.push({ ...base, type: "prompt", auto: false, default: undefined })
    } else if (plain?.input === "aspect_ratio") {
      out.push({ ...base, type: "shape", auto: true })
    } else if (plain?.input === "seed") {
      out.push({ ...base, type: "seed", auto: false })
    } else if (plain?.asset) {
      out.push({ ...base, type: "slot", accept: plain.asset, auto: false })
    } else if (plain?.literal) {
      const words = extra.options && typeof extra.options === "object"
        ? Object.fromEntries(Object.entries(extra.options).map(([k, v]) => [k, typeof v === "string" ? v : v.words]))
        : undefined
      out.push({ ...base, type: "choice", options: plain.literal, words, auto: false })
    } else if (plain === "float" || plain === "int") {
      const ge = field.constraints?.ge
      const le = field.constraints?.le
      if (typeof ge === "number" && typeof le === "number") {
        out.push({
          ...base,
          type: "number",
          min: ge,
          max: le,
          integer: plain === "int",
          step: extra.step ?? field.constraints?.multiple_of,
          unit: extra.unit,
        })
      }
    } else if (plain?.list?.fields) {
      out.push({ ...base, type: "group", list: true, auto: false, members: [] })
    }
  }
  return out
}

const focusComposing = { here: true, hereWords: true, placing: false }
const focusViewing = { here: true, hereWords: false, placing: false }

test("discrete MP models resolve in natural numeric order with active default", () => {
  const cases = [
    ["ideogram-4-6.json", "image", [1, 2, 4], ["1", "2", "4"], 2, true],
    ["qwen-image-2.json", "image", [1, 2, 4], ["1", "2", "4"], 2, true],
    ["flux-2.json", "image", [1, 2, 4], ["1", "2", "4"], 2, true],
    ["flux.3-klein.json", "image", [1, 2, 4], ["1", "2", "4"], 2, true],
    ["sdxl.json", "image", [1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"], 2, true],
    ["anima.json", "image", ["1", "2.25"], ["1 MP", "2.25 MP"], 1, false],
    ["krea-2.json", "image", [1, 2, 4], ["1", "2", "4"], 2, true],
    ["moss-image.json", "image", [1, 2], ["1", "2"], 1, true],
    ["fibo-2.json", "image", [1, 2, 4], ["1", "2", "4"], 0, true],
    ["qwen-image-2.json", "upscale", [2, 4], ["2", "4"], 1, true],
  ]

  for (const [manifest, ep, expectedOptions, expectedLabels, expectedActiveIndex, expectedTrailingUnit] of cases) {
    const fields = builtinFieldsOf(manifest, ep)
    const field = megapixelsFieldOf(fields)
    assert.ok(field, `${manifest}/${ep} must declare promoted megapixels field`)
    assert.equal(shouldPromoteMegapixels(focusComposing, field), true)
    assert.equal(shouldPromoteMegapixels(focusViewing, field), false)

    const spec = resolveMegapixelsBarSpec(field, undefined)
    assert.ok(spec && spec.mode === "discrete", `${manifest}/${ep} must resolve to discrete mode`)
    assert.deepEqual(spec.options, expectedOptions, `${manifest}/${ep} options order`)
    assert.deepEqual(spec.labels, expectedLabels, `${manifest}/${ep} labels`)
    assert.equal(spec.activeIndex, expectedActiveIndex, `${manifest}/${ep} default active index`)
    assert.equal(spec.showTrailingUnit, expectedTrailingUnit, `${manifest}/${ep} trailing unit flag`)
  }
})

test("discrete MP sorts unsorted choices, preserves explicit override, and matches Qwen Image 1 labels", () => {
  const unsortedSdxl = {
    field: "megapixels",
    type: "choice",
    label: "Megapixels",
    default: 4,
    options: [16, 1, 8, 4],
  }
  const defaultSpec = resolveMegapixelsBarSpec(unsortedSdxl, undefined)
  assert.deepEqual(defaultSpec.options, [1, 4, 8, 16])
  assert.equal(defaultSpec.activeIndex, 1)

  const overrideSpec = resolveMegapixelsBarSpec(unsortedSdxl, 16)
  assert.equal(overrideSpec.activeIndex, 3)

  // Saved non-listed value is inserted in numeric order and selected.
  const customSpec = resolveMegapixelsBarSpec(unsortedSdxl, 2)
  assert.deepEqual(customSpec.options, [1, 2, 4, 8, 16])
  assert.equal(customSpec.activeIndex, 1)

  // Qwen Image 1 explicit MP words suppress duplicate trailing unit.
  const qwen1 = {
    field: "megapixels",
    type: "choice",
    label: "Megapixels",
    default: 1.7,
    options: [1, 1.7, 2],
    words: { "1": "1 MP", "1.7": "1.7 MP", "2": "2 MP" },
  }
  const qwen1Spec = resolveMegapixelsBarSpec(qwen1, undefined)
  assert.equal(qwen1Spec.mode, "discrete")
  assert.deepEqual(qwen1Spec.labels, ["1 MP", "1.7 MP", "2 MP"])
  assert.equal(qwen1Spec.activeIndex, 1)
  assert.equal(qwen1Spec.showTrailingUnit, false)
})

test("continuous range MP models resolve to compact popover mode with bounds and Auto readout", () => {
  // MiniMax-H3-Image: 4–20 MP optional (Auto)
  const h3ImgFields = builtinFieldsOf("minimax-h3-image.json", "generate")
  const h3ImgMp = megapixelsFieldOf(h3ImgFields)
  assert.ok(h3ImgMp)
  const h3Auto = resolveMegapixelsBarSpec(h3ImgMp, undefined)
  assert.equal(h3Auto.mode, "continuous")
  assert.equal(h3Auto.min, 4)
  assert.equal(h3Auto.max, 20)
  assert.equal(h3Auto.step, 1)
  assert.equal(h3Auto.isAuto, true)
  assert.equal(h3Auto.pillLabel, "Auto · 4 MP")
  assert.equal(h3Auto.triggerAriaLabel, "Megapixels: Auto · 4 MP")

  const h3Set = resolveMegapixelsBarSpec(h3ImgMp, 12)
  assert.equal(h3Set.isAuto, false)
  assert.equal(h3Set.shown, 12)
  assert.equal(h3Set.pillLabel, "12 MP")
  assert.equal(stepMegapixelsValue(h3Set, 12, 1), 13)
  assert.equal(stepMegapixelsValue(h3Set, 20, 1), 20)
  assert.equal(stepMegapixelsValue(h3Set, 4, -1), 4)

  // P-H3-Image generate: 1–16 MP optional (Auto)
  const ph3Fields = builtinFieldsOf("p-h3-image.json", "generate")
  const ph3Mp = megapixelsFieldOf(ph3Fields)
  assert.ok(ph3Mp)
  const ph3Auto = resolveMegapixelsBarSpec(ph3Mp, undefined)
  assert.equal(ph3Auto.mode, "continuous")
  assert.equal(ph3Auto.min, 1)
  assert.equal(ph3Auto.max, 16)
  assert.equal(ph3Auto.isAuto, true)
  assert.equal(ph3Auto.pillLabel, "Auto · 1 MP")

  // P-H3-Image upscale: 1–16 MP non-optional with default 8
  const ph3UpscaleFields = builtinFieldsOf("p-h3-image.json", "upscale")
  const ph3UpscaleMp = megapixelsFieldOf(ph3UpscaleFields)
  assert.ok(ph3UpscaleMp)
  const ph3UpscaleSpec = resolveMegapixelsBarSpec(ph3UpscaleMp, undefined)
  assert.equal(ph3UpscaleSpec.mode, "continuous")
  assert.equal(ph3UpscaleSpec.isAuto, false)
  assert.equal(ph3UpscaleSpec.shown, 8)
  assert.equal(ph3UpscaleSpec.pillLabel, "8 MP")

  // Sub-1 MP lower bound with auto=true and no explicit default still falls back to 1 MP when 1 is in range
  const subOneAuto = { field: "megapixels", type: "number", label: "Megapixels", auto: true, min: 0.25, max: 4, step: 0.25 }
  const subOneSpec = resolveMegapixelsBarSpec(subOneAuto, undefined)
  assert.equal(subOneSpec.mode, "continuous")
  assert.equal(subOneSpec.isAuto, true)
  assert.equal(subOneSpec.fallback, 1)
  assert.equal(subOneSpec.shown, 1)
  assert.equal(subOneSpec.pillLabel, "Auto · 1 MP")

  // Unbounded float fallback (e.g. custom or future HiDream O1 float field)
  const unbounded = { field: "megapixels", type: "number", label: "Megapixels", auto: true }
  const unboundedSpec = resolveMegapixelsBarSpec(unbounded, undefined)
  assert.equal(unboundedSpec.mode, "continuous")
  assert.equal(unboundedSpec.isAuto, true)
  assert.equal(unboundedSpec.pillLabel, "Auto")
  assert.equal(unboundedSpec.min, 0.25)
  assert.equal(unboundedSpec.max, 16)
  assert.equal(formatMegapixelsValue(1.5000000001), "1.5")
})

test("video, non-MP, and hidden-megapixels models omit the Focus bar control", () => {
  const minimaxH3Fields = builtinFieldsOf("minimax-h3.json", "generate")
  assert.equal(megapixelsFieldOf(minimaxH3Fields), null)

  const birefnetFields = builtinFieldsOf("birefnet.json", "remove_background")
  assert.equal(megapixelsFieldOf(birefnetFields), null)

  const hiddenMp = { field: "megapixels", type: "choice", label: "Megapixels", default: 2, options: [1, 2, 4], hidden: true }
  assert.equal(isPromotedMegapixelsField(hiddenMp), false)
  assert.equal(megapixelsFieldOf([hiddenMp]), null)
  assert.equal(resolveMegapixelsBarSpec(hiddenMp, undefined), null)
})

test("bottom parameters card omits promoted megapixels, never duplicates it, and collapses empty cards cleanly", () => {
  // Ideogram 4.6: instructions (in-frame), aspect_ratio (corner), megapixels (promoted), magic_prompt (hidden), seed (stripped)
  // -> zero bottom parameters, zero empty card!
  const ideogramTool = {
    id: "ideogram-4-6/image",
    package: "ideogram-4-6",
    package_title: "Ideogram 4.6",
    function: "image",
    release: "1",
    name: "image_1",
    label: "Image",
    makes: "image",
    fields: builtinFieldsOf("ideogram-4-6.json", "image"),
  }
  const tools = new Map([[ideogramTool.id, ideogramTool]])
  const ideogramDeclared = fieldsOf({ name: "shot", kind: "image", tool: ideogramTool.id, fields: { megapixels: 2 } }, tools)
  const ideogramInFrame = [mainText(ideogramDeclared)].filter(Boolean)
  const ideogramBottom = partitionAssetEditFields(focusComposing, ideogramDeclared, ideogramInFrame, { megapixels: 2 }, true)
  assert.deepEqual(ideogramBottom.parameters.map((f) => f.field), [])
  assert.deepEqual(ideogramBottom.shown.map((f) => f.field), [])
  assert.deepEqual(ideogramBottom.beyond, [])
  assert.equal(ideogramBottom.hasContent, false, "Ideogram 4.6 bottom card must be completely empty so it disappears")

  // MiniMax-H3-Image & P-H3-Image generate: also collapse to empty bottom card once megapixels is promoted
  for (const [manifest, ep] of [["minimax-h3-image.json", "generate"], ["p-h3-image.json", "generate"]]) {
    const toolId = `${manifest.replace(".json", "")}/${ep}`
    const tool = {
      id: toolId,
      package: manifest.replace(".json", ""),
      package_title: toolId,
      function: ep,
      release: "1",
      name: "img_1",
      label: "Generate",
      makes: "image",
      fields: builtinFieldsOf(manifest, ep),
    }
    const declared = fieldsOf({ name: "img", kind: "image", tool: toolId, fields: {} }, new Map([[toolId, tool]]))
    const inFrame = [mainText(declared)].filter(Boolean)
    const bottom = partitionAssetEditFields(focusComposing, declared, inFrame, {}, true)
    assert.equal(bottom.hasContent, false, `${toolId} bottom card must collapse when no other visible fields remain`)
  }

  // Qwen-Image 2.1 & FLUX.2: keep turbo in bottom card, omit megapixels so it never appears twice
  for (const manifest of ["qwen-image-2.json", "flux-2.json"]) {
    const toolId = `${manifest.replace(".json", "")}/image`
    const tool = {
      id: toolId,
      package: manifest.replace(".json", ""),
      package_title: toolId,
      function: "image",
      release: "1",
      name: "img_1",
      label: "Image",
      makes: "image",
      fields: builtinFieldsOf(manifest, "image"),
    }
    const declared = fieldsOf({ name: "img", kind: "image", tool: toolId, fields: { megapixels: 4 } }, new Map([[toolId, tool]]))
    const inFrame = [mainText(declared)].filter(Boolean)
    const bottom = partitionAssetEditFields(focusComposing, declared, inFrame, { megapixels: 4 }, true)
    assert.ok(!bottom.parameters.some((f) => f.field === "megapixels"), `${toolId} must not duplicate megapixels in bottom card`)
    assert.deepEqual(bottom.parameters.map((f) => f.field), ["turbo"], `${toolId} keeps non-promoted turbo parameter`)
    assert.deepEqual(bottom.beyond, [], `${toolId} must not emit HeldLine for promoted megapixels`)
  }

  // When NOT promoted (e.g. non-Focus or viewing mode), partitionAssetEditFields does not hide megapixels unexpectedly
  const nonFocusBottom = partitionAssetEditFields({ here: false, hereWords: false }, ideogramDeclared, ideogramInFrame, {}, true)
  assert.deepEqual(nonFocusBottom.parameters.map((f) => f.field), ["megapixels"])
})
