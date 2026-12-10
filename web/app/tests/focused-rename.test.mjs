import assert from "node:assert/strict"
import fs from "node:fs"
import { createRequire } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const require = createRequire(path.join(appDir, "package.json"))
const ts = require("typescript")

if (typeof globalThis.addEventListener !== "function") globalThis.addEventListener = () => {}
if (typeof globalThis.removeEventListener !== "function") globalThis.removeEventListener = () => {}
if (typeof globalThis.window === "undefined") globalThis.window = globalThis
if (typeof globalThis.document === "undefined") globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
if (typeof globalThis.location === "undefined") globalThis.location = { origin: "http://127.0.0.1:8080", reload() {} }
if (typeof globalThis.requestAnimationFrame !== "function") globalThis.requestAnimationFrame = (fn) => setTimeout(() => fn(Date.now()), 0)
if (typeof globalThis.cancelAnimationFrame !== "function") globalThis.cancelAnimationFrame = (id) => clearTimeout(id)
if (typeof globalThis.localStorage === "undefined") {
  const mem = new Map()
  globalThis.localStorage = {
    getItem: (k) => (mem.has(k) ? mem.get(k) : null),
    setItem: (k, v) => void mem.set(k, String(v)),
    removeItem: (k) => void mem.delete(k),
    clear: () => mem.clear(),
  }
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-focused-rename-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const compiled = new Map()
function compileTs(filename) {
  if (compiled.has(filename)) return compiled.get(filename)
  if (!filename.startsWith(path.join(appDir, "src") + path.sep)) return filename
  const rel = path.relative(path.join(appDir, "src"), filename)
  const target = path.join(tmpDir, rel.replace(/\.tsx?$/, ".mjs"))
  compiled.set(filename, target)
  const source = fs.readFileSync(filename, "utf8")
  let { outputText } = ts.transpileModule(source, {
    compilerOptions: {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.ESNext,
      jsx: ts.JsxEmit.ReactJSX,
    },
  })
  outputText = outputText.replace(/\bfrom\s+(["'])([^"']+)\1/g, (whole, quote, specifier) => {
    if (specifier.endsWith(".css")) return whole
    let resolved
    if (specifier.startsWith(".")) {
      const base = path.resolve(path.dirname(filename), specifier)
      if (base.endsWith(".json") && fs.existsSync(base)) {
        const jsonTarget = path.join(tmpDir, path.relative(path.join(appDir, "src"), base) + ".mjs")
        fs.mkdirSync(path.dirname(jsonTarget), { recursive: true })
        fs.writeFileSync(jsonTarget, `export default ${fs.readFileSync(base, "utf8")};\n`)
        return `from ${quote}${pathToFileURL(jsonTarget).href}${quote}`
      }
      const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
      if (!found) return whole
      resolved = compileTs(found)
    } else {
      resolved = require.resolve(specifier)
      if (resolved.endsWith(".cjs") && fs.existsSync(resolved.slice(0, -4) + ".js")) resolved = resolved.slice(0, -4) + ".js"
    }
    return `from ${quote}${pathToFileURL(resolved).href}${quote}`
  })
  outputText = outputText.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
  fs.mkdirSync(path.dirname(target), { recursive: true })
  fs.writeFileSync(target, outputText)
  return target
}

const loadTs = (rel) => import(pathToFileURL(compileTs(path.join(appDir, "src", rel))).href)

test("focusedAssetPath encodes asset names for route updates", async () => {
  const { focusedAssetPath } = await loadTs("canvas/focusedRename.ts")
  assert.equal(focusedAssetPath("hero_shot"), "assets/hero_shot")
  assert.equal(focusedAssetPath("café_1"), "assets/caf%C3%A9_1")
})

test("resolveFocusedRename sanitizes, deduplicates, and reverts empty or unchanged drafts", async () => {
  const { resolveFocusedRename } = await loadTs("canvas/focusedRename.ts")

  assert.deepEqual(resolveFocusedRename("hero", "New Hero!", ["other"]), { nextName: "New_Hero", changed: true })
  assert.deepEqual(resolveFocusedRename("hero", "other", ["other"]), { nextName: "other_2", changed: true })
  assert.deepEqual(resolveFocusedRename("hero", "self", []), { nextName: "self_2", changed: true })
  assert.deepEqual(resolveFocusedRename("hero", "   ...  ", ["other"]), { nextName: "hero", changed: false })
  assert.deepEqual(resolveFocusedRename("hero", "hero", ["other"]), { nextName: "hero", changed: false })
})

test("shouldCloseFocusOnBackdropClick prevents closing Focus when clicking away to commit a rename", async () => {
  const { shouldCloseFocusOnBackdropClick } = await loadTs("canvas/focusedRename.ts")

  assert.equal(shouldCloseFocusOnBackdropClick(true, false, true), false)
  assert.equal(shouldCloseFocusOnBackdropClick(false, false, true), true)
  assert.equal(shouldCloseFocusOnBackdropClick(false, true, true), false)
  assert.equal(shouldCloseFocusOnBackdropClick(false, false, false), false)
})

test("isFocusedRenameShortcut matches plain F2 only", async () => {
  const { isFocusedRenameShortcut } = await loadTs("canvas/focusedRename.ts")

  assert.equal(isFocusedRenameShortcut({ key: "F2", metaKey: false, ctrlKey: false, altKey: false, shiftKey: false, repeat: false }), true)
  assert.equal(isFocusedRenameShortcut({ key: "F2", metaKey: false, ctrlKey: false, altKey: false, shiftKey: false, repeat: true }), false)
  assert.equal(isFocusedRenameShortcut({ key: "F2", metaKey: true, ctrlKey: false, altKey: false, shiftKey: false }), false)
  assert.equal(isFocusedRenameShortcut({ key: "F2", metaKey: false, ctrlKey: true, altKey: false, shiftKey: false }), false)
  assert.equal(isFocusedRenameShortcut({ key: "Enter", metaKey: false, ctrlKey: false, altKey: false, shiftKey: false }), false)
})

test("CanvasStore focused rename commits, updates route and focus state, cancels cleanly, and rolls back on error", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { Outbox } = await loadTs("api/outbox.ts")
  const { ApiError } = await loadTs("api/client.ts")
  const notes = await loadTs("ui/notes.ts")
  notes.clearHistory()

  const renamesSent = []
  let failNext = false
  const client = {
    async rename(projectId, from, to) {
      renamesSent.push({ projectId, from, to })
      if (failNext) {
        failNext = false
        throw new ApiError(409, { kind: "conflict", code: "name_taken", message: "Already taken" })
      }
      return { from, to, versions: 0 }
    },
    async history() {
      return { entries: [] }
    },
  }

  const outbox = new Outbox()
  const store = new CanvasStore(client, outbox.scoped(() => "proj-1", "proj-1"), "proj-1")
  store.attach(new Board())
  const routeUpdates = []
  store.hereRenamed = (name) => routeUpdates.push(name)

  // Seed two assets and focus `hero`.
  store.applyState({
    id: "proj-1",
    name: "Scratch",
    assets: [
      { name: "hero", kind: "image", noun: "image", versions: 0, status: "", standing: "current" },
      { name: "other", kind: "image", noun: "image", versions: 0, status: "", standing: "current" },
    ],
    entities: [],
    heads: [],
    machines: [],
  })
  store.applyCanvas({ hero: { x: 0, y: 0, w: 240 }, other: { x: 320, y: 0, w: 240 } }, 0, 1)
  store.inPlace = { name: "hero" }
  store.focusedName.set("hero")

  // Escape cancel leaves name untouched and issues zero API calls.
  store.openName("hero")
  assert.equal(store.get("hero")?.draft, "hero")
  store.draft("hero", "abandoned_name")
  store.patch("hero", { draft: undefined })
  assert.equal(store.get("hero")?.draft, undefined)
  assert.equal(store.focusedName.get(), "hero")
  assert.equal(renamesSent.length, 0)

  // Empty / punctuation-only commit reverts cleanly with zero API calls.
  store.openName("hero")
  store.acceptName("hero", "   ...  ")
  assert.equal(store.get("hero")?.draft, undefined)
  assert.equal(store.focusedName.get(), "hero")
  assert.equal(renamesSent.length, 0)

  // Valid focused rename updates focusedName, inPlace, route callback, and API.
  store.openName("hero")
  store.acceptName("hero", "My Cool Shot!")
  assert.equal(store.focusedName.get(), "My_Cool_Shot")
  assert.equal(store.inPlace?.name, "My_Cool_Shot")
  assert.deepEqual(routeUpdates, ["My_Cool_Shot"])
  await outbox.saved()
  assert.deepEqual(renamesSent, [{ projectId: "proj-1", from: "hero", to: "My_Cool_Shot" }])

  // Conflicting name auto-deduplicates to `other_2` and updates route smoothly.
  store.openName("My_Cool_Shot")
  store.acceptName("My_Cool_Shot", "other")
  assert.equal(store.focusedName.get(), "other_2")
  assert.equal(store.inPlace?.name, "other_2")
  assert.deepEqual(routeUpdates, ["My_Cool_Shot", "other_2"])
  await outbox.saved()
  assert.equal(renamesSent.at(-1)?.to, "other_2")

  // API refusal reverts focusedName, inPlace, route, and emits error notification.
  failNext = true
  store.openName("other_2")
  store.acceptName("other_2", "rejected_name")
  assert.equal(store.focusedName.get(), "rejected_name")
  await outbox.saved()
  assert.equal(store.focusedName.get(), "other_2")
  assert.equal(store.inPlace?.name, "other_2")
  assert.equal(routeUpdates.at(-1), "other_2")
  assert.ok(notes.past.get().some((n) => n.message.includes("Couldn't rename other_2")))
  store.retire()
  notes.clearHistory()
})
