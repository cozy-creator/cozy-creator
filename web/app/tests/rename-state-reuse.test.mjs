import assert from "node:assert/strict"
import fs from "node:fs"
import { stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const srcDir = path.join(appDir, "src")

// Minimal browser globals needed by CanvasStore under Node.
if (typeof globalThis.Element === "undefined") globalThis.Element = class Element {}
if (typeof globalThis.HTMLElement === "undefined") globalThis.HTMLElement = class HTMLElement extends globalThis.Element {}
if (typeof globalThis.addEventListener !== "function") globalThis.addEventListener = () => {}
if (typeof globalThis.removeEventListener !== "function") globalThis.removeEventListener = () => {}
if (typeof globalThis.window === "undefined") globalThis.window = globalThis
if (typeof globalThis.document === "undefined") {
  globalThis.document = {
    visibilityState: "visible",
    activeElement: null,
    addEventListener() {},
    removeEventListener() {},
    querySelector() { return null },
  }
}
if (typeof globalThis.location === "undefined") globalThis.location = { origin: "http://127.0.0.1:8080", reload() {} }
if (typeof globalThis.requestAnimationFrame !== "function") globalThis.requestAnimationFrame = () => 0
if (typeof globalThis.cancelAnimationFrame !== "function") globalThis.cancelAnimationFrame = () => {}
if (typeof globalThis.localStorage === "undefined") {
  const mem = new Map()
  globalThis.localStorage = {
    getItem: (k) => (mem.has(k) ? mem.get(k) : null),
    setItem: (k, v) => void mem.set(k, String(v)),
    removeItem: (k) => void mem.delete(k),
    clear: () => mem.clear(),
  }
}
if (typeof globalThis.sessionStorage === "undefined") {
  const mem = new Map()
  globalThis.sessionStorage = {
    getItem: (k) => (mem.has(k) ? mem.get(k) : null),
    setItem: (k, v) => void mem.set(k, String(v)),
    removeItem: (k) => void mem.delete(k),
    clear: () => mem.clear(),
  }
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-rename-reuse-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

// Lightweight stubs for React/JSX-only modules transitively imported by CanvasStore.ts so this test
// runs cleanly under pure Node 24 without requiring npm install or a bundler.
const stubs = new Map([
  [
    path.join(srcDir, "canvas/timeline/Player.tsx"),
    "export class VideoPlayback { constructor(fps = 24) { this.fps = fps } attach() {} }\n",
  ],
  [
    path.join(srcDir, "canvas/Orbit.tsx"),
    "export const orbitOf = () => null\n",
  ],
  [
    path.join(srcDir, "app/Connection.tsx"),
    "export const useConnection = () => ({ client: {} })\n",
  ],
  [
    path.join(srcDir, "ui/CopyError.tsx"),
    "export const bodyDiagnostics = () => ''; export const bodyText = (b) => b?.message ?? ''; export const errorText = (e) => String(e ?? '')\n",
  ],
  [
    path.join(srcDir, "ui/Tags.tsx"),
    "export const isNsfw = () => false; export const NSFW = 'nsfw'; export const useShowNsfw = () => [false, () => {}]\n",
  ],
  [
    path.join(srcDir, "canvas/ModelPicker.tsx"),
    "export const slotsOf = () => []; export const chooseModel = () => ({}); export const fitsSlot = () => false; export const withTriggers = () => ({})\n",
  ],
])

const bareStubs = new Map([
  ["@tanstack/react-query", "export const useQueries = () => []\n"],
  ["react", "export const useSyncExternalStore = (_sub, get) => get()\n"],
])

const compiled = new Map()
function compileTs(filename) {
  if (compiled.has(filename)) return compiled.get(filename)
  const rel = path.relative(srcDir, filename)
  const target = path.join(tmpDir, rel.replace(/\.tsx?$/, ".mjs"))
  compiled.set(filename, target)
  fs.mkdirSync(path.dirname(target), { recursive: true })
  if (stubs.has(filename)) {
    fs.writeFileSync(target, stubs.get(filename))
    return target
  }
  const source = fs.readFileSync(filename, "utf8")
  let js = stripTypeScriptTypes(source, { mode: "transform" })
  js = js.replace(/\b(import|export)\b([^;]*?)\bfrom\s+(["'])([^"']+)\3/g, (whole, kw, mid, quote, specifier) => {
    if (specifier.endsWith(".css")) return whole
    if (bareStubs.has(specifier)) {
      const stubPath = path.join(tmpDir, "__bare__", specifier.replace(/[^a-z0-9_-]/gi, "_") + ".mjs")
      fs.mkdirSync(path.dirname(stubPath), { recursive: true })
      fs.writeFileSync(stubPath, bareStubs.get(specifier))
      return `${kw}${mid}from ${quote}${pathToFileURL(stubPath).href}${quote}`
    }
    if (!specifier.startsWith(".")) return whole
    const base = path.resolve(path.dirname(filename), specifier)
    if (base.endsWith(".json") && fs.existsSync(base)) {
      const jsonTarget = path.join(tmpDir, path.relative(srcDir, base) + ".mjs")
      fs.mkdirSync(path.dirname(jsonTarget), { recursive: true })
      fs.writeFileSync(jsonTarget, `export default ${fs.readFileSync(base, "utf8")};\n`)
      return `${kw}${mid}from ${quote}${pathToFileURL(jsonTarget).href}${quote}`
    }
    const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
    if (!found) return whole
    return `${kw}${mid}from ${quote}${pathToFileURL(compileTs(found)).href}${quote}`
  })
  js = js.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
  fs.writeFileSync(target, js)
  return target
}

const loadTs = (rel) => import(pathToFileURL(compileTs(path.join(srcDir, rel))).href)

const tick = (ms = 0) => new Promise((resolve) => setTimeout(resolve, ms))

function makeSerialOutbox() {
  let chain = Promise.resolve()
  return {
    owed: { get: () => ({ count: 0, slow: false }), set() {}, subscribe: () => () => {} },
    add(action) {
      chain = chain.then(async () => {
        try {
          const answer = await action.send(new AbortController().signal, `act-${Math.random()}`)
          action.done?.(answer)
        } catch (error) {
          action.refused?.(error)
        }
      })
    },
    owing: () => () => {},
    back() {},
    wait: () => Promise.resolve(),
  }
}

const IMAGE_TOOL = {
  id: "qwen-image-2/image",
  label: "Qwen Image",
  name: "image",
  makes: "image",
  fields: [
    { field: "instructions", label: "Instructions", type: "prompt" },
    { field: "aspect_ratio", label: "Aspect ratio", type: "shape", default: "1:1" },
  ],
}

function makeAsset(name, overrides = {}) {
  return {
    name,
    standing: "missing",
    kind: "image",
    noun: "version",
    tool: IMAGE_TOOL.id,
    versions: 0,
    status: "",
    etag: `etag-${name}-0`,
    fields: { node_kind: "image" },
    chosen: [],
    ...overrides,
  }
}

test("rename image_3 -> person_1 then drop new image_3 while rename is in flight: image_3 starts 100% fresh and person_1 keeps all state", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  let resolveRename
  let resolveNewAsset
  let resolveFit
  const readAgainCalls = []
  const client = {
    rename(_project, from, to) {
      return new Promise((res) => { resolveRename = () => res({ from, to, versions: 1 }) })
    },
    newAsset(_project, _once, body) {
      return new Promise((res) => {
        resolveNewAsset = () => res({ name: "image_3", etag: "etag-fresh-image3", kept: {} })
      })
    },
    fit() {
      return new Promise((res) => { resolveFit = res })
    },
    async moveCards() { return { seq: 10, kept: {} } },
    async patchAsset(_project, _name, body) {
      return { etag: "etag-patched", fields: body.fields ?? {}, heads: ["h2"] }
    },
    async history() { return { entries: [] } },
    async run() { return { id: "run-42", project_id: "proj-rename-inflight", number: 42, status: "in_progress", output: [] } },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-rename-inflight", ["image_3"])
  store.readAgain = (names, fresh) => readAgainCalls.push({ names, fresh })
  store.addTools([IMAGE_TOOL])
  const board = new Board()
  store.attach(board)

  const b0 = nextProjectOrder()
  const richImage3 = makeAsset("image_3", {
    standing: "current",
    versions: 1,
    version: 1,
    sha256: "sha256:aaa111",
    prefixes: [{ number: 1, prefix: "aaa111", main: { sha256: "sha256:aaa111", field: "image", path: "files/aaa111.png", width: 1024, height: 1024 } }],
    making: [42],
    etag: "etag-image3-rich",
    fields: {
      node_kind: "image",
      instructions: "a tall samurai portrait in rain",
      aspect_ratio: "16:9",
      description: "main character portrait",
      models: { model: { ref: "custom/model@1" } },
    },
  })
  store.applyCanvas(
    { image: { x: 0, y: 0, w: 240 }, image_2: { x: 300, y: 0, w: 240 }, image_3: { x: 600, y: 0, w: 240 } },
    0,
    1,
  )
  store.applyState({
    id: "proj-rename-inflight",
    assets: [makeAsset("image"), makeAsset("image_2"), richImage3],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })

  // Give image_3 extra live UI state: an unsaved draft, an in-flight estimate, open menu/viewing, and a live run.
  store.setDraft("image_3", "instructions", "a tall samurai portrait in rain, cinematic")
  const estPromise = store.estimate("image_3")
  store.menu.set({ name: "image_3", x: 10, y: 20 })
  store.viewing.set("image_3")

  // 1. Rename image_3 -> person_1 (leave POST rename in flight!).
  store.openName("image_3")
  store.acceptName("image_3", "person_1")
  await tick()

  assert.equal(store.get("person_1")?.name, "person_1")
  assert.equal(store.get("person_1")?.asset?.name, "person_1")
  assert.equal(store.valueOf("person_1", "instructions"), "a tall samurai portrait in rain, cinematic")
  assert.equal(store.menu.get()?.name, "person_1")
  assert.equal(store.viewing.get(), "person_1")

  // 2. Immediately drop a new Image tool while rename is STILL in flight: default name is `image_3`!
  const blankAsset = makeAsset("", { fields: { node_kind: "image" } })
  const placedName = store.place(
    "image",
    { asset: blankAsset },
    { x: 900, y: 0, w: 240 },
    (at, write, pushes) => client.newAsset("proj-rename-inflight", "once-1", { name: "image", at, moves: pushes.moves, placed: pushes.placed }, write),
    () => {},
  )
  assert.equal(placedName, "image_3")

  // New image_3 must be 100% blank and distinct from person_1.
  assert.equal(store.resolveName("image_3"), "image_3")
  assert.equal(store.servedName("image_3"), "image_3")
  assert.equal(store.valueOf("image_3", "instructions"), undefined)
  assert.equal(store.valueOf("image_3", "description"), undefined)
  assert.equal(store.get("image_3")?.drafts, undefined)
  assert.equal(store.get("image_3")?.asset?.versions, 0)
  assert.equal(store.get("image_3")?.asset?.prefixes, undefined)
  assert.equal(store.position("image_3")?.x, 900)
  assert.equal(store.position("person_1")?.x, 600)

  // 3. Deliver a STALE pre-rename state read (still listing old rich `image_3`!), plus a run update for run #42,
  //    plus the in-flight estimate for old `image_3`, plus canvas row events!
  const staleBegan = nextProjectOrder()
  store.applyState({
    id: "proj-rename-inflight",
    assets: [makeAsset("image"), makeAsset("image_2"), richImage3],
    entities: [],
    heads: ["h0"],
    began: staleBegan,
    wholeBegan: b0,
  })
  store.applyRun({
    id: "run-42",
    project_id: "proj-rename-inflight",
    number: 42,
    status: "in_progress",
    output: [{ name: "image", index: 0, rev: 1, url: "/preview/42", media_type: "image/png" }],
  })
  resolveFit({ estimates: [{ seconds: 12, machine: "gpu-a" }] })
  await estPromise
  store.applyRows({ image_3: { x: 900, y: 0, w: 240 } }, 2)

  // CRITICAL: new `image_3` must STILL be 100% blank — zero state inherited from `person_1`!
  assert.equal(store.valueOf("image_3", "instructions"), undefined, "new image_3 must not inherit stale prompt")
  assert.equal(store.valueOf("image_3", "description"), undefined, "new image_3 must not inherit stale description")
  assert.equal(store.get("image_3")?.asset?.versions, 0, "new image_3 must not inherit versions")
  assert.equal(store.get("image_3")?.run, undefined, "new image_3 must not inherit person_1's active run")
  assert.equal(store.get("image_3")?.glimpse, undefined, "new image_3 must not inherit person_1's glimpse")
  assert.equal(store.estimates.get().get("image_3"), undefined, "new image_3 must not inherit person_1's estimate")
  assert.equal(store.position("image_3")?.x, 900)

  // Meanwhile `person_1` kept all of its state, its run/glimpse, its estimate, and its own position!
  assert.equal(store.valueOf("person_1", "instructions"), "a tall samurai portrait in rain, cinematic")
  assert.equal(store.get("person_1")?.run?.number, 42, "person_1 receives run #42 updates")
  assert.equal(store.get("person_1")?.glimpse?.number, 42, "person_1 receives run #42 glimpse")
  assert.equal(store.estimates.get().get("person_1")?.seconds, 12, "in-flight estimate lands on person_1")
  assert.equal(store.position("person_1")?.x, 600, "person_1 was not moved to image_3's position")

  // 4. Complete POST rename, then complete POST newAsset.
  resolveRename()
  await tick(10)
  readAgainCalls.length = 0
  resolveNewAsset()
  await tick(10)

  // placeAll.done must have requested a fresh read of BOTH image_3 and person_1!
  assert.ok(readAgainCalls.some((c) => c.fresh === true && c.names.includes("image_3") && c.names.includes("person_1")))

  // 5. Deliver a PARTIAL read (wholeBegan stays b0, NOT advanced!) containing BOTH person_1 AND fresh image_3.
  const bAfter = nextProjectOrder()
  const person1Server = { ...richImage3, name: "person_1", etag: "etag-person1-1" }
  const freshImage3Server = makeAsset("image_3", { etag: "etag-fresh-image3", fields: { node_kind: "image" } })
  store.applyState({
    id: "proj-rename-inflight",
    assets: [makeAsset("image"), makeAsset("image_2"), person1Server, freshImage3Server],
    entities: [],
    heads: ["h1"],
    began: bAfter,
    wholeBegan: b0, // Partial read: wholeBegan did NOT advance!
  })

  // Both boxes must now be live and unreconciled-stuck-free: subsequent updates to BOTH must apply!
  const bNext = nextProjectOrder()
  store.applyState({
    id: "proj-rename-inflight",
    assets: [
      makeAsset("image"),
      makeAsset("image_2"),
      { ...person1Server, etag: "etag-person1-2", fields: { ...person1Server.fields, description: "updated person" } },
      { ...freshImage3Server, etag: "etag-fresh-image3-2", fields: { node_kind: "image", instructions: "brand new prompt" } },
    ],
    entities: [],
    heads: ["h2"],
    began: bNext,
    wholeBegan: b0,
  })
  assert.equal(store.valueOf("person_1", "description"), "updated person", "person_1 continues reconciling after partial read")
  assert.equal(store.valueOf("image_3", "instructions"), "brand new prompt", "new image_3 continues reconciling after partial read")

  // Subsequent canvas row updates must route independently without cross-aliasing!
  store.applyRows({ person_1: { x: 620, y: 10, w: 240 }, image_3: { x: 940, y: 20, w: 240 } }, 5)
  assert.equal(store.position("person_1")?.x, 620)
  assert.equal(store.position("image_3")?.x, 940)

  store.retire()
  const notes = await loadTs("ui/notes.ts")
  notes.clearHistory()
})

test("rename image_3 -> person_1 settles, then drop new image_3: zero stale state, estimates, or triggers leak", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  const modelDetailCalls = []
  const client = {
    async rename(_project, from, to) { return { from, to, versions: 1 } },
    async newAsset() { return { name: "image_3", etag: "etag-new-image3", kept: {} } },
    async fit() { return { estimates: [{ seconds: 45, machine: "gpu-b" }] } },
    async model(ref) {
      modelDetailCalls.push(ref)
      return { kind: "lora", triggers: ["cyberpunk_style"] }
    },
    async patchAsset(_project, _name, body) {
      return { etag: "etag-p", fields: body.fields ?? {}, heads: ["h3"] }
    },
    async moveCards() { return { seq: 10, kept: {} } },
    async history() { return { entries: [] } },
    async run() { return { id: "run-42", project_id: "proj-rename-inflight", number: 42, status: "in_progress", output: [] } },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-rename-settled", [])
  store.addTools([IMAGE_TOOL])
  const board = new Board()
  store.attach(board)

  const b0 = nextProjectOrder()
  const oldImage3 = makeAsset("image_3", {
    standing: "current",
    versions: 1,
    version: 1,
    etag: "etag-old-3",
    chosen: [{ model: "org/cyberpunk-lora@1" }],
    fields: { node_kind: "image", instructions: "neon warrior, cyberpunk_style" },
  })
  store.applyCanvas({ image: { x: 0, y: 0, w: 240 }, image_2: { x: 300, y: 0, w: 240 }, image_3: { x: 600, y: 0, w: 240 } }, 0, 1)
  store.applyState({
    id: "proj-rename-settled",
    assets: [makeAsset("image"), makeAsset("image_2"), oldImage3],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })
  await store.estimate("image_3")
  assert.equal(store.estimates.get().get("image_3")?.seconds, 45)

  // Rename image_3 -> person_1 and let server + SSE partial read settle completely.
  store.openName("image_3")
  store.acceptName("image_3", "person_1")
  await tick(10)

  const b1 = nextProjectOrder()
  store.applyState({
    id: "proj-rename-settled",
    assets: [makeAsset("image"), makeAsset("image_2"), { ...oldImage3, name: "person_1", etag: "etag-p1" }],
    entities: [],
    heads: ["h1"],
    began: b1,
    wholeBegan: b0,
  })
  assert.equal(store.estimates.get().get("image_3"), undefined, "estimate migrated off image_3")
  assert.equal(store.estimates.get().get("person_1")?.seconds, 45, "estimate migrated onto person_1")

  // Drop new image_3 AFTER rename settled.
  const placed = store.place(
    "image",
    { asset: makeAsset("", { fields: { node_kind: "image" } }) },
    { x: 900, y: 0, w: 240 },
    (at, write, pushes) => client.newAsset("proj-rename-settled", "o2", { name: "image", at, moves: pushes.moves, placed: pushes.placed }, write),
    () => {},
  )
  assert.equal(placed, "image_3")
  await tick(10)

  // Read back fresh image_3 with chosen: [] — triggers.ts must NOT think `org/cyberpunk-lora` was removed from it!
  modelDetailCalls.length = 0
  const b2 = nextProjectOrder()
  store.applyState({
    id: "proj-rename-settled",
    assets: [
      makeAsset("image"),
      makeAsset("image_2"),
      { ...oldImage3, name: "person_1", etag: "etag-p1" },
      makeAsset("image_3", { etag: "etag-new-image3", chosen: [], fields: { node_kind: "image" } }),
    ],
    entities: [],
    heads: ["h2"],
    began: b2,
    wholeBegan: b0,
  })
  await tick(10)

  assert.equal(store.estimates.get().get("image_3"), undefined)
  assert.equal(store.valueOf("image_3", "instructions"), undefined)
  assert.equal(store.get("image_3")?.asset?.versions, 0)
  assert.equal(store.valueOf("person_1", "instructions"), "neon warrior, cyberpunk_style")
  assert.equal(modelDetailCalls.length, 0, "fresh image_3 did not inherit old image_3's chosen LoRA history")

  store.retire()
  const notes = await loadTs("ui/notes.ts")
  notes.clearHistory()
})

test("rename refusal while a new optimistic box reused old name does not clobber the new box", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")
  const { ApiError } = await loadTs("api/client.ts")

  let rejectRename
  let resolveNewAsset
  const client = {
    rename() {
      return new Promise((_, rej) => { rejectRename = () => rej(new ApiError(409, { kind: "conflict", code: "rename_taken", message: "Taken" })) })
    },
    newAsset() {
      return new Promise((res) => { resolveNewAsset = () => res({ name: "image_4", etag: "etag-img4", kept: {} }) })
    },
    async moveCards() { return { seq: 5, kept: {} } },
    async history() { return { entries: [] } },
    async run() { return { id: "run-42", project_id: "proj-rename-inflight", number: 42, status: "in_progress", output: [] } },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-rename-refused", [])
  store.addTools([IMAGE_TOOL])
  const board = new Board()
  store.attach(board)

  const b0 = nextProjectOrder()
  store.applyCanvas({ image: { x: 0, y: 0, w: 240 }, image_2: { x: 300, y: 0, w: 240 }, image_3: { x: 600, y: 0, w: 240 } }, 0, 1)
  store.applyState({
    id: "proj-rename-refused",
    assets: [
      makeAsset("image"),
      makeAsset("image_2"),
      makeAsset("image_3", { fields: { node_kind: "image", instructions: "original image_3" } }),
    ],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })

  // Start rename image_3 -> person_1, then immediately place a new tool (optimistically image_3).
  store.openName("image_3")
  store.acceptName("image_3", "person_1")
  store.place("image", { asset: makeAsset("", { fields: { node_kind: "image" } }) }, { x: 900, y: 0, w: 240 }, () => client.newAsset(), () => {})
  await tick()

  // Refuse rename: original box returns to image_3, new pending box moves cleanly to image_4 without losing either!
  rejectRename()
  await tick(10)
  resolveNewAsset()
  await tick(10)

  assert.equal(store.valueOf("image_3", "instructions"), "original image_3")
  assert.equal(store.get("image_4")?.name, "image_4")
  assert.equal(store.valueOf("image_4", "instructions"), undefined)
  assert.equal(board.byName("person_1"), undefined)
  assert.deepEqual(board.getNodes().map((n) => n.data.name).sort(), ["image", "image_2", "image_3", "image_4"])

  store.retire()
  const notes = await loadTs("ui/notes.ts")
  notes.clearHistory()
})

test("delete image_3 then immediately create new image_3: stale pre-delete read never overwrites fresh node", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  let resolveDelete
  let resolveCreate
  const client = {
    deleteAsset(_project, name) {
      return new Promise((res) => { resolveDelete = () => res({ name }) })
    },
    newAsset() {
      return new Promise((res) => { resolveCreate = () => res({ name: "image_3", etag: "etag-reborn", kept: {} }) })
    },
    async moveCards() { return { seq: 5, kept: {} } },
    async history() { return { entries: [] } },
    async run() { return { id: "run-42", project_id: "proj-rename-inflight", number: 42, status: "in_progress", output: [] } },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-delete-recreate", [])
  store.addTools([IMAGE_TOOL])
  const board = new Board()
  store.attach(board)

  const b0 = nextProjectOrder()
  const oldAsset = makeAsset("image_3", {
    standing: "current",
    versions: 1,
    etag: "etag-old",
    fields: { node_kind: "image", instructions: "deleted prompt" },
  })
  store.applyCanvas({ image: { x: 0, y: 0, w: 240 }, image_2: { x: 300, y: 0, w: 240 }, image_3: { x: 600, y: 0, w: 240 } }, 0, 1)
  store.applyState({
    id: "proj-delete-recreate",
    assets: [makeAsset("image"), makeAsset("image_2"), oldAsset],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })

  // Delete image_3, then immediately drop a new tool -> takes name image_3 while DELETE is in flight!
  store.remove(["image_3"])
  const created = store.place("image", { asset: makeAsset("", { fields: { node_kind: "image" } }) }, { x: 900, y: 0, w: 240 }, () => client.newAsset(), () => {})
  assert.equal(created, "image_3")
  await tick()

  // Stale read still holding the deleted image_3 must NOT overwrite the newly created blank image_3!
  const staleBegan = nextProjectOrder()
  store.applyState({
    id: "proj-delete-recreate",
    assets: [makeAsset("image"), makeAsset("image_2"), oldAsset],
    entities: [],
    heads: ["h0"],
    began: staleBegan,
    wholeBegan: staleBegan,
  })
  assert.equal(store.valueOf("image_3", "instructions"), undefined, "fresh image_3 must not inherit deleted box's prompt")
  assert.equal(store.get("image_3")?.asset?.versions, 0, "fresh image_3 must not inherit deleted box's versions")

  resolveDelete()
  await tick(10)
  resolveCreate()
  await tick(10)

  const freshBegan = nextProjectOrder()
  store.applyState({
    id: "proj-delete-recreate",
    assets: [
      makeAsset("image"),
      makeAsset("image_2"),
      makeAsset("image_3", { etag: "etag-reborn", fields: { node_kind: "image", instructions: "freshly written" } }),
    ],
    entities: [],
    heads: ["h1"],
    began: freshBegan,
    wholeBegan: b0,
  })
  assert.equal(store.valueOf("image_3", "instructions"), "freshly written")

  store.retire()
  const notes = await loadTs("ui/notes.ts")
  notes.clearHistory()
})

test("applyCanvas and applyRows preserve both boxes when new image_3 is created after rename answers but before SSE read", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  const client = {
    async rename(_project, from, to) { return { from, to, versions: 0 } },
    async newAsset() { return { name: "image_3", etag: "etag-new-3", kept: {} } },
    async moveCards() { return { seq: 10, kept: {} } },
    async history() { return { entries: [] } },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-between-answer-and-sse", [])
  store.addTools([IMAGE_TOOL])
  const board = new Board()
  store.attach(board)

  const b0 = nextProjectOrder()
  store.applyCanvas({ image: { x: 0, y: 0, w: 240 }, image_2: { x: 300, y: 0, w: 240 }, image_3: { x: 600, y: 0, w: 240 } }, 0, 1)
  store.applyState({
    id: "proj-between-answer-and-sse",
    assets: [
      makeAsset("image"),
      makeAsset("image_2"),
      makeAsset("image_3", { fields: { node_kind: "image", instructions: "person one prompt" } }),
    ],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })

  // 1. Rename image_3 -> person_1 and let POST rename complete (renamedAt is set, but NO SSE applyState yet!).
  store.openName("image_3")
  store.acceptName("image_3", "person_1")
  await tick(10)

  // 2. Drop new image_3 at (950, 120) BEFORE SSE read for rename lands.
  const placed = store.place("image", { asset: makeAsset("", { fields: { node_kind: "image" } }) }, { x: 950, y: 120, w: 240 }, () => client.newAsset(), () => {})
  assert.equal(placed, "image_3")
  await tick(10)

  // 3. Full canvas snapshot arrives containing both person_1 at (600, 0) and new image_3 at (950, 120):
  //    applyCanvas MUST NOT delete image_3 or redirect image_3's row onto person_1!
  store.applyCanvas(
    { image: { x: 0, y: 0, w: 240 }, image_2: { x: 300, y: 0, w: 240 }, person_1: { x: 600, y: 0, w: 240 }, image_3: { x: 950, y: 120, w: 240 } },
    performance.now(),
    5,
  )
  assert.equal(store.position("person_1")?.x, 600)
  assert.equal(store.position("person_1")?.y, 0)
  assert.equal(store.position("image_3")?.x, 950)
  assert.equal(store.position("image_3")?.y, 120)

  // 4. Stale delete row event `{ image_3: null }` from the earlier rename must not drop the pending new image_3 row,
  //    and answered `{ person_1: { x: 610, y: 5 } }` updates person_1 cleanly!
  store.applyRows({ image_3: null, person_1: { x: 610, y: 5, w: 240 } }, 6)
  assert.equal(store.position("person_1")?.x, 610)
  assert.equal(store.position("image_3")?.x, 950)

  // 5. Partial read lands with both boxes -> renames retires cleanly and both boxes keep distinct state.
  const b1 = nextProjectOrder()
  store.applyState({
    id: "proj-between-answer-and-sse",
    assets: [
      makeAsset("image"),
      makeAsset("image_2"),
      makeAsset("person_1", { etag: "etag-p1", fields: { node_kind: "image", instructions: "person one prompt" } }),
      makeAsset("image_3", { etag: "etag-new-3", fields: { node_kind: "image" } }),
    ],
    entities: [],
    heads: ["h1"],
    began: b1,
    wholeBegan: b0,
  })
  assert.equal(store.valueOf("person_1", "instructions"), "person one prompt")
  assert.equal(store.valueOf("image_3", "instructions"), undefined)

  store.retire()
  const notes = await loadTs("ui/notes.ts")
  notes.clearHistory()
})

test("chained (A -> B -> C) and round-trip (C -> D -> C) renames still collapse cleanly", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  const resolvers = []
  const client = {
    rename(_project, from, to) {
      return new Promise((res) => resolvers.push({ from, to, res }))
    },
    async history() { return { entries: [] } },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-chained", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ A: { x: 10, y: 20, w: 240 } }, 0, 1)
  const b0 = nextProjectOrder()
  const baseAsset = makeAsset("A", { etag: "e0", fields: { node_kind: "image", instructions: "keep me" } })
  store.applyState({ id: "proj-chained", assets: [baseAsset], entities: [], heads: ["h0"], began: b0, wholeBegan: b0 })

  store.openName("A"); store.acceptName("A", "B")
  store.openName("B"); store.acceptName("B", "C")
  await tick()

  const b1 = nextProjectOrder()
  store.applyState({ id: "proj-chained", assets: [baseAsset], entities: [], heads: ["h0"], began: b1, wholeBegan: b1 })
  assert.deepEqual(board.getNodes().map((n) => n.data.name), ["C"])
  assert.equal(store.valueOf("C", "instructions"), "keep me")

  resolvers.shift().res({ from: "A", to: "B", versions: 0 })
  await tick()
  const b2 = nextProjectOrder()
  store.applyState({ id: "proj-chained", assets: [{ ...baseAsset, name: "B" }], entities: [], heads: ["h0"], began: b2, wholeBegan: b2 })
  assert.deepEqual(board.getNodes().map((n) => n.data.name), ["C"])

  resolvers.shift().res({ from: "B", to: "C", versions: 0 })
  await tick()
  const b3 = nextProjectOrder()
  store.applyState({ id: "proj-chained", assets: [{ ...baseAsset, name: "C", etag: "e1" }], entities: [], heads: ["h1"], began: b3, wholeBegan: b3 })
  assert.deepEqual(board.getNodes().map((n) => n.data.name), ["C"])

  // Round-trip C -> D -> C.
  store.openName("C"); store.acceptName("C", "D")
  store.openName("D"); store.acceptName("D", "C")
  await tick()
  const b4 = nextProjectOrder()
  store.applyState({ id: "proj-chained", assets: [{ ...baseAsset, name: "C", etag: "e2", fields: { node_kind: "image", instructions: "updated ok" } }], entities: [], heads: ["h2"], began: b4, wholeBegan: b4 })
  assert.deepEqual(board.getNodes().map((n) => n.data.name), ["C"])
  assert.equal(store.valueOf("C", "instructions"), "updated ok")

  resolvers.shift().res({ from: "C", to: "D", versions: 0 })
  await tick()
  resolvers.shift().res({ from: "D", to: "C", versions: 0 })
  await tick()
  const b5 = nextProjectOrder()
  store.applyState({ id: "proj-chained", assets: [{ ...baseAsset, name: "C", etag: "e3", fields: { node_kind: "image", instructions: "final" } }], entities: [], heads: ["h3"], began: b5, wholeBegan: b5 })
  assert.deepEqual(board.getNodes().map((n) => n.data.name), ["C"])
  assert.equal(store.valueOf("C", "instructions"), "final")

  store.retire()
  const notes = await loadTs("ui/notes.ts")
  notes.clearHistory()
})

test("chained rename refusal after name reuse restores renamedAt so renames retires on the next partial read", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")
  const { ApiError } = await loadTs("api/client.ts")

  const renameQueue = []
  let resolveNewAsset
  const client = {
    rename(_project, from, to) {
      return new Promise((res, rej) => renameQueue.push({ from, to, res, rej }))
    },
    newAsset() {
      return new Promise((res) => { resolveNewAsset = () => res({ name: "image_3", etag: "etag-new-img3", kept: {} }) })
    },
    async moveCards() { return { seq: 5, kept: {} } },
    async history() { return { entries: [] } },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-chained-refusal", [])
  store.addTools([IMAGE_TOOL])
  const board = new Board()
  store.attach(board)

  const b0 = nextProjectOrder()
  const origImage3 = makeAsset("image_3", { etag: "etag-orig-3", fields: { node_kind: "image", instructions: "original person" } })
  store.applyCanvas({ image: { x: 0, y: 0, w: 240 }, image_2: { x: 300, y: 0, w: 240 }, image_3: { x: 600, y: 0, w: 240 } }, 0, 1)
  store.applyState({
    id: "proj-chained-refusal",
    assets: [makeAsset("image"), makeAsset("image_2"), origImage3],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })

  // 1. Rename 1 (image_3 -> person_1) settles on server before SSE arrives.
  store.openName("image_3")
  store.acceptName("image_3", "person_1")
  await tick()
  renameQueue.shift().res({ from: "image_3", to: "person_1", versions: 0 })
  await tick(5)

  // 2. Rename 2 (person_1 -> hero) is queued AND a new tool reuses image_3.
  store.openName("person_1")
  store.acceptName("person_1", "hero")
  const placed = store.place("image", { asset: makeAsset("", { fields: { node_kind: "image" } }) }, { x: 900, y: 0, w: 240 }, () => client.newAsset(), () => {})
  assert.equal(placed, "image_3")
  await tick()

  // 3. Rename 2 is refused; newAsset completes as image_3.
  renameQueue.shift().rej(new ApiError(409, { kind: "conflict", code: "rename_taken", message: "Taken" }))
  await tick(10)
  resolveNewAsset()
  await tick(10)

  // 4. Partial read (wholeBegan stays b0) containing both person_1 and fresh image_3 must retire renames cleanly!
  const b1 = nextProjectOrder()
  store.applyState({
    id: "proj-chained-refusal",
    assets: [
      makeAsset("image"),
      makeAsset("image_2"),
      makeAsset("person_1", { etag: "etag-p1-1", fields: { node_kind: "image", instructions: "original person" } }),
      makeAsset("image_3", { etag: "etag-new-img3", fields: { node_kind: "image" } }),
    ],
    entities: [],
    heads: ["h1"],
    began: b1,
    wholeBegan: b0,
  })

  // 5. Subsequent updates to BOTH person_1 and image_3 must reconcile (proving renames did NOT wedge!).
  const b2 = nextProjectOrder()
  store.applyState({
    id: "proj-chained-refusal",
    assets: [
      makeAsset("image"),
      makeAsset("image_2"),
      makeAsset("person_1", { etag: "etag-p1-2", fields: { node_kind: "image", instructions: "person updated" } }),
      makeAsset("image_3", { etag: "etag-new-img3-2", fields: { node_kind: "image", instructions: "fresh image updated" } }),
    ],
    entities: [],
    heads: ["h2"],
    began: b2,
    wholeBegan: b0,
  })
  assert.equal(store.valueOf("person_1", "instructions"), "person updated", "person_1 must not be wedged after chained rename refusal")
  assert.equal(store.valueOf("image_3", "instructions"), "fresh image updated", "new image_3 must not be wedged after chained rename refusal")

  store.retire()
  const notes = await loadTs("ui/notes.ts")
  notes.clearHistory()
})

test("chose captures node id synchronously so queued LoRA retrigger updates person_1 and never new image_3", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")
  const { chose } = await loadTs("canvas/triggers.ts")

  const patches = []
  const client = {
    async rename(_project, from, to) { return { from, to, versions: 0 } },
    async newAsset() { return { name: "image_3", etag: "etag-fresh-3", kept: {} } },
    async model() { return { kind: "lora", triggers: ["cyberpunk_style"] } },
    async patchAsset(_project, name, body) {
      patches.push({ name, fields: body.fields })
      return { etag: "etag-patched", fields: body.fields ?? {}, heads: ["h1"] }
    },
    async moveCards() { return { seq: 5, kept: {} } },
    async history() { return { entries: [] } },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-trigger-sync-id", [])
  store.addTools([IMAGE_TOOL])
  const board = new Board()
  store.attach(board)

  const b0 = nextProjectOrder()
  const richImage3 = makeAsset("image_3", {
    etag: "etag-old-3",
    chosen: [{ model: "org/cyberpunk-lora@1" }],
    fields: { node_kind: "image", instructions: "neon warrior" },
  })
  store.applyCanvas({ image: { x: 0, y: 0, w: 240 }, image_2: { x: 300, y: 0, w: 240 }, image_3: { x: 600, y: 0, w: 240 } }, 0, 1)
  store.applyState({
    id: "proj-trigger-sync-id",
    assets: [makeAsset("image"), makeAsset("image_2"), richImage3],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })

  // Queue LoRA retrigger on image_3, then IMMEDIATELY in the same tick rename image_3 -> person_1 and create a new image_3!
  chose(store, "image_3", [], [{ model: "org/cyberpunk-lora@1" }], true)
  store.openName("image_3")
  store.acceptName("image_3", "person_1")
  const placed = store.place("image", { asset: makeAsset("", { fields: { node_kind: "image" } }) }, { x: 900, y: 0, w: 240 }, () => client.newAsset(), () => {})
  assert.equal(placed, "image_3")

  await tick(15)

  assert.equal(store.valueOf("person_1", "instructions"), "neon warrior, cyberpunk_style", "retrigger must append trigger to renamed person_1")
  assert.equal(store.valueOf("image_3", "instructions"), undefined, "retrigger must NEVER write trigger onto fresh image_3")
  assert.ok(!patches.some((p) => p.name === "image_3"), "no patch should target fresh image_3")

  store.retire()
  const notes = await loadTs("ui/notes.ts")
  notes.clearHistory()
})

test("placeAll.done adopts server-assigned name even if an earlier rename refusal shifted the pending box aside", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")
  const { ApiError } = await loadTs("api/client.ts")

  let rejectRename
  let resolveNewAsset
  const client = {
    rename() {
      return new Promise((_, rej) => { rejectRename = () => rej(new ApiError(409, { kind: "conflict", code: "rename_taken", message: "Taken" })) })
    },
    newAsset() {
      return new Promise((res) => { resolveNewAsset = () => res({ name: "image_5", etag: "etag-img5", kept: {} }) })
    },
    async moveCards() { return { seq: 5, kept: {} } },
    async history() { return { entries: [] } },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-shift-adopt", [])
  store.addTools([IMAGE_TOOL])
  const board = new Board()
  store.attach(board)

  const b0 = nextProjectOrder()
  store.applyCanvas({ image: { x: 0, y: 0, w: 240 }, image_2: { x: 300, y: 0, w: 240 }, image_3: { x: 600, y: 0, w: 240 } }, 0, 1)
  store.applyState({
    id: "proj-shift-adopt",
    assets: [
      makeAsset("image"),
      makeAsset("image_2"),
      makeAsset("image_3", { fields: { node_kind: "image", instructions: "original image_3" } }),
    ],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })

  store.openName("image_3")
  store.acceptName("image_3", "person_1")
  store.place("image", { asset: makeAsset("", { fields: { node_kind: "image" } }) }, { x: 900, y: 0, w: 240 }, () => client.newAsset(), () => {})
  await tick()

  // Rename refused -> shifts pending box from image_3 to image_4.
  rejectRename()
  await tick(10)
  assert.equal(store.get("image_4")?.name, "image_4")

  // Server answers newAsset with image_5 -> shifted box adopts image_5 cleanly!
  resolveNewAsset()
  await tick(10)

  assert.equal(store.get("image_5")?.name, "image_5")
  assert.equal(board.byName("image_4"), undefined)
  assert.equal(store.valueOf("image_3", "instructions"), "original image_3")
  assert.equal(store.valueOf("image_5", "instructions"), undefined)

  store.retire()
  const notes = await loadTs("ui/notes.ts")
  notes.clearHistory()
})
