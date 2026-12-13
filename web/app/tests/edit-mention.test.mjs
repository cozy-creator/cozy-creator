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
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-edit-mention-"))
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
const toolchange = await loadTs("canvas/toolchange.ts")

test("ranges.ts edit-prefix helpers preserve box named `edit` and handle ranges/angles", () => {
  assert.equal(ranges.isEditMention("edit:hero"), true)
  assert.equal(ranges.isEditMention("EDIT:hero.2:48-120"), true)
  assert.equal(ranges.isEditMention("edit"), false)
  assert.equal(ranges.isEditMention("edit.2"), false)
  assert.equal(ranges.isEditMention("hero"), false)

  assert.equal(ranges.stripEditPrefix("edit:hero"), "hero")
  assert.equal(ranges.stripEditPrefix("EDIT:hero.2:48-120"), "hero.2:48-120")
  assert.equal(ranges.stripEditPrefix("edit"), "edit")
  assert.equal(ranges.stripEditPrefix("edit.2"), "edit.2")

  assert.equal(ranges.editPrefixOf("edit:hero"), "edit:")
  assert.equal(ranges.editPrefixOf("EDIT:hero"), "edit:")
  assert.equal(ranges.editPrefixOf("edit"), "")
  assert.equal(ranges.editPrefixOf("hero"), "")

  assert.equal(ranges.rawBaseOf("edit:clip:48-120"), "edit:clip")
  assert.equal(ranges.baseOf("edit:clip:48-120"), "clip")
  assert.equal(ranges.rawBaseOf("edit:orbit:90°"), "edit:orbit")
  assert.equal(ranges.baseOf("edit:orbit:90°"), "orbit")
  assert.equal(ranges.normalizeAngleMention("edit:orbit:90°"), "edit:orbit:90deg")
  assert.equal(ranges.normalizeAngleMention("edit:orbit:90°-180°"), "edit:orbit:90deg-180deg")

  // Dragging clip handles with `ranged(rawBaseOf(...), ...)` preserves `edit:`
  assert.equal(ranges.ranged(ranges.rawBaseOf("edit:clip:0-24"), 12, 60, 120), "edit:clip:12-60")
  assert.equal(ranges.ranged(ranges.rawBaseOf("edit:clip:0-24"), 0, 120, 120), "edit:clip")
})

test("text.ts chipWords renders `Edit · Name` and mentionsMoved preserves `edit:` across renames/copies", () => {
  assert.equal(text.chipWords("hero"), "<Hero>")
  assert.equal(text.chipWords("edit"), "<Edit>")
  assert.equal(text.chipWords("edit:hero"), "Edit · Hero")
  assert.equal(text.chipWords("EDIT:hero.2"), "Edit · Hero.2")
  assert.equal(text.chipWords("edit:self.1"), "Edit · Self.1")

  const moved = new Map([
    ["hero", "hero_2"],
    ["edit", "cut_2"],
  ])
  const fields = {
    summary: "Relight <edit:hero.2:48-120> with <hero> and <edit> and <EDIT:hero> and <other>",
    beats: [{ description: "Keep <edit:hero> and <edit.1>" }],
  }
  const updated = text.mentionsMoved(fields, moved)
  assert.deepEqual(updated, {
    summary: "Relight <edit:hero_2.2:48-120> with <hero_2> and <cut_2> and <edit:hero_2> and <other>",
    beats: [{ description: "Keep <edit:hero_2> and <cut_2.1>" }],
  })
})

test("versions.ts strips `edit:` in versionOf and isSelf", () => {
  assert.deepEqual(versions.versionOf("hero.2"), { name: "hero", number: 2 })
  assert.deepEqual(versions.versionOf("edit:hero.2"), { name: "hero", number: 2 })
  assert.deepEqual(versions.versionOf("EDIT:self.1"), { name: "self", number: 1 })
  assert.deepEqual(versions.versionOf("edit.3"), { name: "edit", number: 3 })
  assert.equal(versions.versionOf("edit:hero"), null)

  assert.equal(versions.isSelf("self"), true)
  assert.equal(versions.isSelf("edit:self"), true)
  assert.equal(versions.isSelf("EDIT:self"), true)
  assert.equal(versions.isSelf("edit:self.1"), false)
  assert.equal(versions.isSelf("edit"), false)
})

test("toolchange.ts goingOn uses `<edit:self.N>` for prompt fields and `<self.N>` for slots", () => {
  const photo = {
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
  const promptTool = {
    id: "qwen-image-2/image",
    package: "_/qwen-image-2",
    package_title: "Qwen Image 2",
    label: "Image",
    makes: "image",
    fields: [{ field: "instructions", type: "prompt", label: "Instructions", required: true }],
  }
  const slotTool = {
    id: "upscaler/upscale",
    package: "_/upscaler",
    package_title: "Upscaler",
    label: "Upscale",
    makes: "image",
    fields: [{ field: "image", type: "slot", accept: "image", label: "Image", required: true }],
  }

  const promptStep = toolchange.goingOn(photo, photo.fields, undefined, promptTool, 1)
  assert.equal(promptStep.row.fields.instructions, "<edit:self.1>")

  const slotStep = toolchange.goingOn(photo, photo.fields, undefined, slotTool, 1)
  assert.equal(slotStep.row.fields.image, "<self.1>")

  // Existing `<self.1>` or `<edit:self.1>` in prompt words is not duplicated
  const alreadySelf = toolchange.goingOn(photo, { node_kind: "image", instructions: "<self.1> keep crisp" }, undefined, promptTool, 1)
  assert.equal(alreadySelf.row.fields.instructions, "<self.1> keep crisp")

  const alreadyEditSelf = toolchange.goingOn(photo, { node_kind: "image", instructions: "<edit:self.1> keep crisp" }, undefined, promptTool, 1)
  assert.equal(alreadyEditSelf.row.fields.instructions, "<edit:self.1> keep crisp")

  // Existing `<edit:hero>` in retained prompt words inserts plain `<self.1>` so we never create two edit targets
  const hasOtherEdit = toolchange.goingOn(photo, { node_kind: "image", instructions: "relight <edit:hero>" }, undefined, promptTool, 1)
  assert.equal(hasOtherEdit.row.fields.instructions, "<self.1> relight <edit:hero>")
})
