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
const srcDir = path.join(path.dirname(testsDir), "src")
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-frame-role-mention-"))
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
    let js = stripTypeScriptTypes(fs.readFileSync(file, "utf8"), { mode: "strip" })
    js = js.replace(/^(\s*import\b[^;\n]*?\bfrom\s+)(["'])([^"']+)\2/gm, (whole, head, quote, specifier) => {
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

const ranges = await loadTs("canvas/ranges.ts")
const text = await loadTs("canvas/text.ts")
const versions = await loadTs("canvas/versions.ts")
const fieldOptions = await loadTs("canvas/fieldOptions.ts")
const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")

const minimaxGenerateFields = [
  { field: "summary", type: "prompt", label: "Summary", takes: ["audio", "image", "video"] },
  { field: "first_frame", type: "slot", label: "First frame", accept: "image" },
  { field: "last_frame", type: "slot", label: "Last frame", accept: "image" },
]

const minimaxEditFields = [
  { field: "plate", type: "slot", label: "Plate", accept: "video", required: true },
  { field: "summary", type: "prompt", label: "Summary", takes: ["audio", "image", "video"] },
]

const customMaskFields = [
  { field: "instructions", type: "prompt", label: "Instructions", takes: ["image"] },
  { field: "mask", type: "slot", label: "Mask", accept: "image" },
]

test("ranges.ts generalizes role/slot prefixes while preserving spans, bare boxes, ratios, and URLs", () => {
  assert.deepEqual(ranges.mentionRoleOf("hero"), { kind: "reference" })
  assert.deepEqual(ranges.mentionRoleOf("first-frame"), { kind: "reference" })
  assert.deepEqual(ranges.mentionRoleOf("edit"), { kind: "reference" })
  assert.deepEqual(ranges.mentionRoleOf("edit:hero"), { kind: "edit" })
  assert.deepEqual(ranges.mentionRoleOf("first-frame:hero"), { kind: "slot", raw: "first-frame", key: "first_frame" })
  assert.deepEqual(ranges.mentionRoleOf("LAST_FRAME:end.2"), { kind: "slot", raw: "LAST_FRAME", key: "last_frame" })
  assert.deepEqual(ranges.mentionRoleOf("plate:clip:48-120"), { kind: "slot", raw: "plate", key: "plate" })
  assert.deepEqual(ranges.mentionRoleOf("first-frame:orbit:90°"), { kind: "slot", raw: "first-frame", key: "first_frame" })

  // Existing spans, ratios, and URLs are NOT misclassified as slot roles
  assert.deepEqual(ranges.mentionRoleOf("clip:48-120"), { kind: "reference" })
  assert.deepEqual(ranges.mentionRoleOf("clip:48-"), { kind: "reference" })
  assert.deepEqual(ranges.mentionRoleOf("orbit:90°"), { kind: "reference" })
  assert.deepEqual(ranges.mentionRoleOf("orbit:90deg-180deg"), { kind: "reference" })
  assert.deepEqual(ranges.mentionRoleOf("16:9"), { kind: "reference" })
  assert.deepEqual(ranges.mentionRoleOf("https://example.com"), { kind: "reference" })

  assert.equal(ranges.isSlotMention("first-frame:hero"), true)
  assert.equal(ranges.isSlotMention("edit:hero"), false)
  assert.equal(ranges.isSlotMention("first-frame"), false)

  assert.equal(ranges.stripRolePrefix("first-frame:hero.2"), "hero.2")
  assert.equal(ranges.stripRolePrefix("plate:clip:48-120"), "clip:48-120")
  assert.equal(ranges.rolePrefixOf("first-frame:hero"), "first-frame:")
  assert.equal(ranges.rolePrefixOf("FIRST_FRAME:hero"), "FIRST_FRAME:")
  assert.equal(ranges.rolePrefixOf("EDIT:hero"), "edit:")
  assert.equal(ranges.rolePrefixOf("hero"), "")

  assert.equal(ranges.rawBaseOf("plate:clip:48-120"), "plate:clip")
  assert.equal(ranges.baseOf("plate:clip:48-120"), "clip")
  assert.equal(ranges.rawBaseOf("first-frame:orbit:90°"), "first-frame:orbit")
  assert.equal(ranges.baseOf("first-frame:orbit:90°"), "orbit")
  assert.equal(ranges.normalizeAngleMention("first-frame:orbit:90°"), "first-frame:orbit:90deg")
  assert.equal(ranges.ranged(ranges.rawBaseOf("plate:clip:0-24"), 12, 60, 120), "plate:clip:12-60")
})

test("text.ts chipWords renders interface-driven slot labels and mentionsMoved preserves slot prefixes", () => {
  assert.equal(text.chipWords("hero", minimaxGenerateFields), "<Hero>")
  assert.equal(text.chipWords("edit:hero", minimaxGenerateFields), "Edit · Hero")
  assert.equal(text.chipWords("first-frame:opening", minimaxGenerateFields), "First frame · Opening")
  assert.equal(text.chipWords("last-frame:ending.2", minimaxGenerateFields), "Last frame · Ending.2")
  assert.equal(text.chipWords("FIRST_FRAME:opening", minimaxGenerateFields), "First frame · Opening")
  assert.equal(text.chipWords("plate:clip", minimaxEditFields), "Plate · Clip")
  assert.equal(text.chipWords("mask:cutout", customMaskFields), "Mask · Cutout")
  // Graceful fallback when tool fields aren't passed
  assert.equal(text.chipWords("first-frame:opening"), "First frame · Opening")
  assert.equal(text.chipWords("last-frame:ending"), "Last frame · Ending")

  const moved = new Map([
    ["opening", "opening_2"],
    ["ending", "finale"],
    ["clip", "plate_cut"],
    ["first frame", "key_a"],
  ])
  const fields = {
    summary: "<first-frame:opening.2> <last_frame:ending> <plate:clip:12-48> <first-frame> <edit:opening>",
  }
  assert.deepEqual(text.mentionsMoved(fields, moved), {
    summary: "<first-frame:opening_2.2> <last_frame:finale> <plate:plate_cut:12-48> <key_a> <edit:opening_2>",
  })
})

test("versions.ts handles versionOf and isSelf across generalized slot prefixes", () => {
  assert.deepEqual(versions.versionOf("first-frame:shot.2"), { name: "shot", number: 2 })
  assert.deepEqual(versions.versionOf("last-frame:self.1"), { name: "self", number: 1 })
  assert.deepEqual(versions.versionOf("plate:clip.3"), { name: "clip", number: 3 })
  assert.equal(versions.versionOf("first-frame:shot"), null)

  assert.equal(versions.isSelf("first-frame:self"), true)
  assert.equal(versions.isSelf("last-frame:SELF"), true)
  assert.equal(versions.isSelf("first-frame:self.1"), false)
})

test("fieldOptions.ts treats slot mentions accurately for strength and reference_strength", () => {
  const sdxlFields = [
    { field: "instructions", type: "prompt", label: "Instructions", takes: ["image"] },
    { field: "image", type: "slot", label: "Image", accept: "image" },
    { field: "strength", type: "number", label: "Strength", default: 0.7 },
    { field: "reference_strength", type: "number", label: "Reference strength", default: 0.8 },
  ]
  const strengthField = sdxlFields[2]
  const refStrengthField = sdxlFields[3]

  assert.equal(fieldOptions.isFieldRelevant(strengthField, sdxlFields, { instructions: "<image:photo> make it rain" }), true)
  assert.equal(fieldOptions.isFieldRelevant(strengthField, sdxlFields, { instructions: "<first-frame:photo> pan" }), false)
  assert.equal(fieldOptions.isFieldRelevant(refStrengthField, sdxlFields, { instructions: "<first-frame:photo> pan" }), false)
  assert.equal(fieldOptions.isFieldRelevant(refStrengthField, sdxlFields, { instructions: "<first-frame:photo> <hero> pan" }), true)
})

test("CanvasStore interface-driven slot autocomplete filters by tool's declared slots and media kinds", () => {
  const store = new CanvasStore()
  const tools = new Map([
    [
      "minimax-h3/generate",
      {
        id: "minimax-h3/generate",
        package: "_/minimax-h3",
        function: "generate",
        release: "1",
        name: "shot_1",
        label: "Shot",
        package_title: "MiniMax H3",
        makes: "video",
        fields: minimaxGenerateFields,
      },
    ],
    [
      "minimax-h3/edit",
      {
        id: "minimax-h3/edit",
        package: "_/minimax-h3",
        function: "edit",
        release: "1",
        name: "edit_1",
        label: "Edit",
        package_title: "MiniMax H3",
        makes: "video",
        fields: minimaxEditFields,
      },
    ],
    [
      "custom/inpaint",
      {
        id: "custom/inpaint",
        package: "custom/inpaint",
        function: "inpaint",
        release: "1",
        name: "inpaint_1",
        label: "Inpaint",
        package_title: "Inpaint",
        makes: "image",
        fields: customMaskFields,
      },
    ],
  ])
  store.tools.set(tools)

  const addView = (name, asset) => {
    store.views.set(name, {
      id: `${name}-id`,
      name,
      asset,
      x: 0,
      y: 0,
      w: 240,
      h: 240,
    })
  }
  addView("opening", { name: "opening", kind: "image", noun: "version", versions: 2, version: 2, prefixes: [{ number: 1, prefix: "aaa", main: { field: "image", sha256: "a".repeat(64) } }, { number: 2, prefix: "bbb", main: { field: "image", sha256: "b".repeat(64) } }] })
  addView("ending", { name: "ending", kind: "image", noun: "version", versions: 1, version: 1, prefixes: [{ number: 1, prefix: "ccc", main: { field: "image", sha256: "c".repeat(64) } }] })
  addView("clip", { name: "clip", kind: "video", noun: "version", versions: 1, version: 1, prefixes: [{ number: 1, prefix: "ddd", main: { field: "video", sha256: "d".repeat(64) } }] })
  addView("orbit", { name: "orbit", kind: "video", noun: "version", versions: 1, version: 1, prefixes: [{ number: 1, prefix: "eee", main: { field: "video", sha256: "e".repeat(64), metadata: { orbit: { degrees: 360, loops: true } } } }] })
  addView("style", { name: "style", kind: "text", noun: "version", versions: 0 })
  addView("shot", { name: "shot", kind: "video", tool: "minimax-h3/generate", fields: { summary: "<first-frame:opening> Camera pushes in." }, noun: "version", versions: 0 })
  addView("vfx", { name: "vfx", kind: "video", tool: "minimax-h3/edit", fields: { summary: "" }, noun: "version", versions: 0 })
  addView("inpaint", { name: "inpaint", kind: "image", tool: "custom/inpaint", fields: { instructions: "" }, noun: "version", versions: 0 })

  // 1. Typing `<first-frame:` on minimax-h3/generate offers ONLY image boxes (no video or text)
  assert.deepEqual(store.namesLike("first-frame:", "shot"), ["first-frame:ending", "first-frame:inpaint", "first-frame:opening"])
  assert.deepEqual(store.namesLike("last-frame:en", "shot"), ["last-frame:ending"])
  assert.deepEqual(store.namesLike("first-frame:opening.", "shot"), ["first-frame:opening.2", "first-frame:opening.1"])

  // 2. Typing `<first-frame:orbit:` offers orbit frame angles (because an orbit angle resolves to an image)
  //    AND plain `<orbit:` / `<orbit:9` orbit angle autocomplete continues working!
  const orbitAngles = store.namesLike("first-frame:orbit:9", "shot")
  assert.deepEqual(orbitAngles, ["first-frame:orbit:90deg"])
  assert.deepEqual(store.namesLike("orbit:9", "shot"), ["orbit:90deg"])
  assert.deepEqual(store.namesLike("orbit:", "shot"), [
    "orbit:0deg",
    "orbit:45deg",
    "orbit:90deg",
    "orbit:135deg",
    "orbit:180deg",
    "orbit:225deg",
    "orbit:270deg",
    "orbit:315deg",
  ])

  // 3. Typing `<fi` or `<la` prioritizes `first-frame:` / `last-frame:` image options
  assert.deepEqual(store.namesLike("fi", "shot"), ["first-frame:ending", "first-frame:inpaint", "first-frame:opening"])
  assert.deepEqual(store.namesLike("la", "shot"), ["last-frame:ending", "last-frame:inpaint", "last-frame:opening"])

  // 4. Undeclared slot `<mask:` on minimax-h3/generate returns [], while on custom/inpaint returns image boxes
  assert.deepEqual(store.namesLike("mask:", "shot"), [])
  assert.deepEqual(store.namesLike("mask:", "inpaint"), ["mask:ending", "mask:opening"])

  // 5. Video slot `<plate:` on minimax-h3/edit offers ONLY video boxes (clip, orbit, shot; no images or text)
  assert.deepEqual(store.namesLike("plate:", "vfx"), ["plate:clip", "plate:orbit", "plate:shot"])

  // 6. `slotTargetsOf` tracks bound slot mentions and explicit slot values
  assert.deepEqual([...store.slotTargetsOf("shot").entries()], [["first_frame", "first-frame:opening"]])

  // 7. `autoOf` inherits aspect ratio from prompt `<first-frame:portrait>` on video tools
  const minimaxWithShape = {
    ...tools.get("minimax-h3/generate"),
    fields: [
      ...minimaxGenerateFields,
      { field: "aspect_ratio", type: "shape", label: "Aspect ratio", auto: true, default: null, min: 0.25, max: 4 },
    ],
  }
  tools.set("minimax-h3/generate", minimaxWithShape)
  store.tools.set(tools)
  addView("portrait", {
    name: "portrait",
    kind: "image",
    noun: "version",
    versions: 1,
    version: 1,
    width: 720,
    height: 1280,
    prefixes: [{ number: 1, prefix: "fff", main: { field: "image", sha256: "f".repeat(64), width: 720, height: 1280 } }],
  })
  addView("vertical_shot", {
    name: "vertical_shot",
    kind: "video",
    tool: "minimax-h3/generate",
    fields: { summary: "<first-frame:portrait> Camera rises slowly." },
    noun: "version",
    versions: 0,
  })
  const auto = store.autoOf(store.get("vertical_shot"))
  assert.equal(auto.from, "first frame")
  assert.ok(Math.abs(auto.ratio - 9 / 16) < 0.01)
})
