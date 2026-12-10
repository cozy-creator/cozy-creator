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

// Minimal browser globals for pure-TS CanvasStore/Interaction/Fade tests under Node.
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
    getItem: (k) => mem.get(k) ?? null,
    setItem: (k, v) => void mem.set(k, String(v)),
    removeItem: (k) => void mem.delete(k),
  }
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-prompt-focus-"))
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

/** Serial outbox matching real Outbox semantics (one in-flight action at a time), with optional manual stepping. */
function makeSerialOutbox() {
  const queue = []
  let busy = false
  const pump = () => {
    if (busy || !queue.length) return
    busy = true
    const action = queue.shift()
    Promise.resolve()
      .then(() => action.send(new AbortController().signal, `act-${Math.random().toString(36).slice(2)}`))
      .then(
        (res) => { action.done?.(res); busy = false; pump() },
        (err) => { action.refused?.(err); busy = false; pump() },
      )
  }
  return {
    add(action) { queue.push(action); pump() },
    owing: () => () => {},
    wait: () => Promise.resolve(),
  }
}

const tick = (ms = 10) => new Promise((r) => setTimeout(r, ms))

// ─── Category 1: Box Instructions / Prompt Loss ─────────────────────────────

test("#1: view.sent is guarded by sentUntil against stale reads and placeAll records made.etag in own", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  const readAgainCalls = []
  let resolvePatch
  const client = {
    async newAsset(_project, _once, body) {
      return { name: body.name, etag: "etag-placed", kept: {} }
    },
    patchAsset(_project, _name, _body) {
      return new Promise((res) => { resolvePatch = res })
    },
    async moveCards() { return { seq: 2, kept: {} } },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-1", [])
  store.readAgain = (names) => readAgainCalls.push(names)
  const board = new Board()
  store.attach(board)
  store.applyCanvas({}, 0, 1)
  store.applyState({ id: "proj-1", assets: [], entities: [], began: nextProjectOrder(), wholeBegan: nextProjectOrder() })

  const asset = {
    name: "box_a",
    standing: "missing",
    kind: "image",
    noun: "version",
    tool: "flux-2/image",
    versions: 0,
    status: "",
    fields: { instructions: "" },
    chosen: [],
  }
  store.place("box_a", { asset }, { x: 100, y: 100 }, async (at) => client.newAsset("proj-1", "o1", { name: "box_a", at }), () => {})
  await tick()

  // placeAll must have recorded made.etag in own.
  assert.equal(store.get("box_a")?.known, "etag-placed")

  // Capture a stale read order BEFORE write finishes.
  const staleBegan = nextProjectOrder()

  // User types instructions and saves -> write starts, sentUntil = Infinity.
  store.setDraft("box_a", "instructions", "cinematic harbor at dusk")
  const savePromise = store.save("box_a")
  assert.equal(store.valueOf("box_a", "instructions"), "cinematic harbor at dusk")
  assert.equal(store.get("box_a")?.sentUntil, Number.POSITIVE_INFINITY)

  // Stale read arriving while write is in flight must NOT wipe sent.
  store.applyState({
    id: "proj-1",
    assets: [{ ...asset, etag: "etag-old-other", fields: { instructions: "" } }],
    entities: [],
    heads: ["h0"],
    began: staleBegan,
    wholeBegan: staleBegan,
  })
  assert.equal(store.valueOf("box_a", "instructions"), "cinematic harbor at dusk")
  assert.equal(store.get("box_a")?.sent?.instructions, "cinematic harbor at dusk")

  // Write finishes -> sets sentUntil = nextProjectOrder(), schedules readAfter.
  await tick()
  readAgainCalls.length = 0
  resolvePatch({ etag: "etag-saved", fields: { instructions: "cinematic harbor at dusk" }, heads: ["h1"] })
  await savePromise
  assert.ok(Number.isFinite(store.get("box_a")?.sentUntil), "sentUntil becomes finite order on done")
  assert.ok(readAgainCalls.some((names) => names.includes("box_a")), "write done schedules readAfter")

  // A stale read begun BEFORE write finished (with an unrelated earlier etag) MUST NOT clear sent!
  store.applyState({
    id: "proj-1",
    assets: [{ ...asset, etag: "etag-even-older", fields: { instructions: "" } }],
    entities: [],
    heads: ["h0"],
    began: staleBegan,
    wholeBegan: staleBegan,
  })
  assert.equal(store.valueOf("box_a", "instructions"), "cinematic harbor at dusk")
  assert.equal(store.get("box_a")?.sent?.instructions, "cinematic harbor at dusk")

  // A fresh read begun AFTER sentUntil clears sent and adopts server fields.
  const freshBegan = nextProjectOrder()
  store.applyState({
    id: "proj-1",
    assets: [{ ...asset, etag: "etag-saved", fields: { instructions: "cinematic harbor at dusk" } }],
    entities: [],
    heads: ["h1"],
    began: freshBegan,
    wholeBegan: freshBegan,
  })
  assert.equal(store.get("box_a")?.sent, undefined)
  assert.equal(store.get("box_a")?.sentUntil, undefined)
  assert.equal(store.valueOf("box_a", "instructions"), "cinematic harbor at dusk")

  store.retire()
})

test("#2: moveName migrates own/typing/focusing/writeOnOpen/movedAt/told/hot/pulling and removeNode cleans them", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  let resolveRename
  const client = {
    async patchAsset(_project, _name, body) {
      return { etag: "etag-w1", fields: body.fields ?? { instructions: "hello" }, heads: ["h1"] }
    },
    rename() {
      return new Promise((res) => { resolveRename = res })
    },
    async deleteAsset(_project, name) { return { name } },
    async moveCards() { return { seq: 5, kept: {} } },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-2", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ alpha: { x: 0, y: 0, w: 240 } }, 0, 1)
  const b0 = nextProjectOrder()
  store.applyState({
    id: "proj-2",
    assets: [{ name: "alpha", standing: "missing", kind: "image", noun: "version", tool: "flux-2/image", versions: 0, status: "", etag: "etag-0", fields: { instructions: "" }, chosen: [] }],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })

  // Write so `own` and `typing` are populated under "alpha".
  store.setDraft("alpha", "instructions", "hello")
  await store.save("alpha")
  store.focusing = "alpha"
  store.writeOnOpen = "alpha"
  store.setHot("alpha")

  // Start rename alpha -> beta.
  store.openName("alpha")
  store.acceptName("alpha", "beta")

  // Verify per-name state migrated to "beta".
  assert.equal(store.focusing, "beta")
  assert.equal(store.writeOnOpen, "beta")
  assert.equal(store.get("beta")?.hot, true)
  await tick()
  resolveRename({ from: "alpha", to: "beta", versions: 0 })
  await tick()

  // Write a second edit under "beta" (known="etag-w2"), then deliver an older read with "etag-w1" (from pre-rename "alpha"!).
  // Because `this.own` migrated alpha -> beta, "etag-w1" is recognized as `between` even with a fresh began order!
  let writeCount = 0
  client.patchAsset = async (_p, _n, body) => ({ etag: `etag-w${++writeCount + 1}`, fields: body.fields ?? { instructions: "hello 2" }, heads: ["h2"] })
  store.setDraft("beta", "instructions", "hello 2")
  await store.save("beta")
  const bAfter = nextProjectOrder()
  store.applyState({
    id: "proj-2",
    assets: [{ name: "beta", standing: "missing", kind: "image", noun: "version", tool: "flux-2/image", versions: 0, status: "", etag: "etag-w1", fields: { instructions: "hello" }, chosen: [] }],
    entities: [],
    heads: ["h1"],
    began: bAfter,
    wholeBegan: bAfter,
  })
  assert.equal(store.valueOf("beta", "instructions"), "hello 2", "migrated own etag from alpha recognized as between under beta")

  // Remove "beta" and verify cleanup of hot/focusing/writeOnOpen.
  store.remove(["beta"])
  assert.equal(store.focusing, null)
  assert.equal(store.writeOnOpen, null)
  assert.equal(store.get("beta"), undefined)

  store.retire()
})

test("#3: retool prunes overwritten sent/typedFrom keys and showAs (Undo) clears drafts, pause timer, and typedFrom", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  const patchCalls = []
  const client = {
    async patchAsset(_project, _name, body) {
      patchCalls.push(body)
      return { etag: `etag-${patchCalls.length}`, fields: body.fields ?? {}, heads: [`h${patchCalls.length}`] }
    },
    async undo() { return { lost: [] } },
    async history() { return { entries: [] } },
  }

  const toolA = { id: "tool/a", label: "Tool A", makes: "image", fields: [{ field: "prompt", label: "Prompt", type: "prompt" }] }
  const toolB = { id: "tool/b", label: "Tool B", makes: "image", fields: [{ field: "instructions", label: "Instructions", type: "prompt" }] }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-3", [])
  store.addTools([toolA, toolB])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ card: { x: 0, y: 0, w: 300 } }, 0, 1)
  const b0 = nextProjectOrder()
  store.applyState({
    id: "proj-3",
    assets: [{ name: "card", standing: "missing", kind: "image", noun: "version", tool: "tool/a", versions: 0, status: "", etag: "etag-0", fields: { prompt: "old words" }, chosen: [] }],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })

  // Type into prompt, then immediately switch tool from tool/a (prompt) -> tool/b (instructions).
  store.setDraft("card", "prompt", "my prompt text")
  store.putTool("card", toolB)

  // Stale `prompt` must be pruned from `view.sent` so it doesn't mask toolB's cleared `prompt`!
  assert.equal(store.get("card")?.sent?.prompt, undefined, "retool pruned overwritten prompt from view.sent")
  assert.equal(store.valueOf("card", "instructions"), "my prompt text", "words moved cleanly to toolB's instructions")
  await tick(20)

  // Now type an unsaved draft and trigger Undo -> showAs must clear drafts and cancel pause timer!
  store.setDraft("card", "instructions", "unsaved draft before undo")
  assert.equal(store.get("card")?.drafts?.instructions, "unsaved draft before undo")
  const callsBeforeUndo = patchCalls.length
  store.undo()
  assert.equal(store.get("card")?.drafts, undefined, "showAs cleared pending drafts on Undo")
  assert.equal(store.get("card")?.sent, undefined, "showAs cleared sent on Undo")

  // Wait past TYPING_PAUSE_MS (300ms) to verify the canceled pause timer never fires a stale save!
  await tick(360)
  assert.equal(patchCalls.length, callsBeforeUndo, "canceled typing pause timer did not fire after Undo")

  store.retire()
})

test("#4: typedAnswered clears base.sent even when server omits cleared/empty fields from answer.fields", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  const patchBodies = []
  const client = {
    async patchAsset(_project, _name, body) {
      patchBodies.push(body)
      // Simulate Calcifer omitting empty/cleared `instructions` from response `fields`!
      const raw = body.typed?.to?.instructions ?? body.fields?.instructions
      return { etag: `etag-${patchBodies.length}`, fields: raw ? { instructions: raw } : {}, heads: [`h${patchBodies.length}`] }
    },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-4", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ note: { x: 0, y: 0, w: 300 } }, 0, 1)
  const b0 = nextProjectOrder()
  store.applyState({
    id: "proj-4",
    assets: [{ name: "note", standing: "missing", kind: "image", noun: "version", tool: "flux-2/image", versions: 0, status: "", etag: "etag-0", fields: { instructions: "initial words" }, chosen: [] }],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })

  // Clear instructions to empty string -> Calcifer omits `instructions` from `answer.fields`.
  store.setDraft("note", "instructions", "")
  await store.save("note")

  // Now type new words and save -> because base.sent was cleared, subsequent edits work cleanly and aren't stuck!
  store.setDraft("note", "instructions", "brand new prompt")
  await store.save("note")
  assert.equal(store.valueOf("note", "instructions"), "brand new prompt")
  assert.equal(patchBodies.length, 2)
  // Second write should carry the new text cleanly (either plain or typed splice from null/empty).
  const second = patchBodies[1]
  assert.equal(second.typed?.to?.instructions ?? second.fields?.instructions, "brand new prompt")

  store.retire()
})

test("#5: body() matches base.sent to plain vs typed and write() refused does not clobber newer queued edit", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  let call = 0
  let rejectFirst
  let resolveSecond
  const client = {
    patchAsset(_project, _name, _body) {
      call += 1
      if (call === 1) return new Promise((_, rej) => { rejectFirst = rej })
      return new Promise((res) => { resolveSecond = res })
    },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-5", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ box: { x: 0, y: 0, w: 300 } }, 0, 1)
  const b0 = nextProjectOrder()
  store.applyState({
    id: "proj-5",
    assets: [{ name: "box", standing: "missing", kind: "image", noun: "version", tool: "flux-2/image", versions: 0, status: "", etag: "etag-0", fields: { instructions: "base" }, chosen: [] }],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })

  // Write 1 starts with "first edit"
  store.setDraft("box", "instructions", "first edit")
  const p1 = store.save("box")

  // Before Write 1 fails, user types "second edit" and saves -> Write 2 queued!
  store.setDraft("box", "instructions", "second edit")
  const p2 = store.save("box")
  await tick()

  // Write 1 is refused! Must NOT overwrite "second edit" with "first edit" in drafts or delete it from sent!
  rejectFirst(new Error("transient conflict"))
  assert.equal(await p1, false)
  assert.equal(store.valueOf("box", "instructions"), "second edit", "newer queued edit survives older write refusal")
  assert.equal(store.get("box")?.sent?.instructions, "second edit")
  assert.equal(store.get("box")?.drafts, undefined, "older failed edit was NOT restored over newer queued write")

  // Write 2 succeeds.
  await tick()
  resolveSecond({ etag: "etag-2", fields: { instructions: "second edit" }, heads: ["h2"] })
  assert.equal(await p2, true)
  assert.equal(store.valueOf("box", "instructions"), "second edit")

  store.retire()
})

test("#6: chained (A -> B -> C) and round-trip (A -> B -> A) renames collapse cleanly without duplicating or hiding box", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  const resolvers = []
  const client = {
    rename(_project, from, to) {
      return new Promise((res) => resolvers.push({ from, to, res }))
    },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-6", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ A: { x: 10, y: 20, w: 240 } }, 0, 1)
  const b0 = nextProjectOrder()
  const baseAsset = { name: "A", standing: "missing", kind: "image", noun: "version", tool: "flux-2/image", versions: 0, status: "", etag: "e0", fields: { instructions: "keep me" }, chosen: [] }
  store.applyState({ id: "proj-6", assets: [baseAsset], entities: [], heads: ["h0"], began: b0, wholeBegan: b0 })

  // Chained rename A -> B -> C while A -> B is still in flight.
  store.openName("A"); store.acceptName("A", "B")
  store.openName("B"); store.acceptName("B", "C")
  await tick()

  // Intermediate read still showing A -> must keep single node C, no duplicate A!
  const b1 = nextProjectOrder()
  store.applyState({ id: "proj-6", assets: [baseAsset], entities: [], heads: ["h0"], began: b1, wholeBegan: b1 })
  assert.deepEqual(board.getNodes().map((n) => n.data.name), ["C"])
  assert.equal(store.valueOf("C", "instructions"), "keep me")

  // Complete A -> B, then read showing B -> still single node C, no duplicate B!
  resolvers.shift().res({ from: "A", to: "B", versions: 0 })
  await tick()
  const b2 = nextProjectOrder()
  store.applyState({ id: "proj-6", assets: [{ ...baseAsset, name: "B" }], entities: [], heads: ["h0"], began: b2, wholeBegan: b2 })
  assert.deepEqual(board.getNodes().map((n) => n.data.name), ["C"])

  // Complete B -> C, then read showing C -> converges cleanly!
  resolvers.shift().res({ from: "B", to: "C", versions: 0 })
  await tick()
  const b3 = nextProjectOrder()
  store.applyState({ id: "proj-6", assets: [{ ...baseAsset, name: "C", etag: "e1" }], entities: [], heads: ["h1"], began: b3, wholeBegan: b3 })
  assert.deepEqual(board.getNodes().map((n) => n.data.name), ["C"])

  // Round-trip rename C -> D -> C while C -> D is still in flight!
  store.openName("C"); store.acceptName("C", "D")
  store.openName("D"); store.acceptName("D", "C")
  await tick()

  // Read showing C while round-trip is pending must NOT ignore or lose C!
  const b4 = nextProjectOrder()
  store.applyState({ id: "proj-6", assets: [{ ...baseAsset, name: "C", etag: "e2", fields: { instructions: "updated ok" } }], entities: [], heads: ["h2"], began: b4, wholeBegan: b4 })
  assert.deepEqual(board.getNodes().map((n) => n.data.name), ["C"])
  assert.equal(store.valueOf("C", "instructions"), "updated ok")

  // Finish C -> D (intermediate read showing D must NOT duplicate!), then finish D -> C!
  resolvers.shift().res({ from: "C", to: "D", versions: 0 })
  await tick()
  const b5 = nextProjectOrder()
  store.applyState({ id: "proj-6", assets: [{ ...baseAsset, name: "D", etag: "e2" }], entities: [], heads: ["h2"], began: b5, wholeBegan: b5 })
  assert.deepEqual(board.getNodes().map((n) => n.data.name), ["C"])

  resolvers.shift().res({ from: "D", to: "C", versions: 0 })
  await tick()
  const b6 = nextProjectOrder()
  store.applyState({ id: "proj-6", assets: [{ ...baseAsset, name: "C", etag: "e3", fields: { instructions: "final" } }], entities: [], heads: ["h3"], began: b6, wholeBegan: b6 })
  assert.deepEqual(board.getNodes().map((n) => n.data.name), ["C"])
  assert.equal(store.valueOf("C", "instructions"), "final")

  store.retire()
})

// ─── Category 2: Box Disappearing / Focus Stuck Hidden / Canvas Frozen ──────

test("#7 & #8: Interaction guards Enter on non-asset/placing/draft nodes and blocks down/menu when props.disabled", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { createInteraction } = await loadTs("canvas/board/Interaction.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  const store = new CanvasStore({}, makeSerialOutbox(), "proj-7", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ card: { x: 0, y: 0, w: 240 }, ent: { x: 400, y: 0, w: 240 } }, 0, 1)
  const b0 = nextProjectOrder()
  store.applyState({
    id: "proj-7",
    assets: [{ name: "card", standing: "current", kind: "image", noun: "version", versions: 1, status: "", chosen: [] }],
    entities: [{ name: "ent", kind: "character", description: "hero", links: {} }],
    began: b0,
    wholeBegan: b0,
  })

  const opened = []
  store.openHere = (name) => opened.push(name)

  // Minimal event emitters for stage & root.
  const stageHandlers = new Map()
  const stage = {
    on(ev, fn) { stageHandlers.set(ev, fn) },
    off(ev) { stageHandlers.delete(ev) },
  }
  const rootHandlers = new Map()
  const winHandlers = new Map()
  const prevAdd = globalThis.window.addEventListener
  const prevRem = globalThis.window.removeEventListener
  globalThis.window.addEventListener = (ev, fn) => winHandlers.set(ev, fn)
  globalThis.window.removeEventListener = (ev) => winHandlers.delete(ev)

  const root = {
    style: { cursor: "" },
    focus() {},
    addEventListener(ev, fn) { rootHandlers.set(ev, fn) },
    removeEventListener(ev) { rootHandlers.delete(ev) },
  }

  let disabled = false
  const clicks = []
  const menus = []
  const interaction = createInteraction({
    root,
    stage,
    viewport: {},
    camera: {
      hold() {},
      getViewport: () => ({ x: 0, y: 0, zoom: 1 }),
      screenToWorld: (p) => p,
      worldToScreen: (p) => p,
      fitView: () => Promise.resolve(true),
      setViewport: () => Promise.resolve(true),
    },
    board,
    store,
    hitOf: (target) => target?._hit ?? null,
    scene: { setHover() {}, setResize() {}, setMarquee() {}, leadsOf: () => undefined },
    props: () => ({
      store,
      active: true,
      disabled,
      locked: false,
      onSelectionChange() {},
      onMoveEnd() {},
      onNodeClick(_e, n) { clicks.push(n.data.name) },
      onNodeDoubleClick() {},
      onPaneClick() {},
      onPaneDoubleClick() {},
      onNodeContextMenu(_e, n) { menus.push(n.data.name) },
      onDragStart() {},
      onDrag() {},
      onDragStop() {},
      onDragCancel() {},
    }),
    invalidate() {},
  })

  try {
    const keyDown = winHandlers.get("keydown")
    const entNode = board.byName("ent")
    const cardNode = board.byName("card")

    // #7: Pressing Enter on an entity (no asset) must NOT call openHere.
    board.select([entNode.id])
    keyDown({ key: "Enter", code: "Enter", target: root, preventDefault() {}, stopImmediatePropagation() {} })
    assert.deepEqual(opened, [], "Enter on entity does not open Focus")

    // #7: Pressing Enter on an asset while renaming (draft !== undefined) must NOT call openHere.
    board.select([cardNode.id])
    store.openName("card")
    keyDown({ key: "Enter", code: "Enter", target: root, preventDefault() {}, stopImmediatePropagation() {} })
    assert.deepEqual(opened, [], "Enter while draft is open does not open Focus")

    // #7: Pressing Enter on a ready asset calls openHere.
    store.patch("card", { draft: undefined })
    keyDown({ key: "Enter", code: "Enter", target: root, preventDefault() {}, stopImmediatePropagation() {} })
    assert.deepEqual(opened, ["card"], "Enter on ready asset calls openHere")

    // #8: When disabled=true (e.g. during Focus / focusEntering), pointerdown and contextmenu must NOT punch through.
    disabled = true
    stageHandlers.get("pointerover")({ target: { _hit: { name: "card", part: "delete" } }, pointerType: "mouse" })
    stageHandlers.get("pointerdowncapture")({
      button: 0,
      pointerId: 1,
      pointerType: "mouse",
      clientX: 10,
      clientY: 10,
      shiftKey: false,
      ctrlKey: false,
      metaKey: false,
      target: { _hit: { name: "card", part: "delete" } },
      nativeEvent: { target: null },
      preventDefault() {},
    })
    assert.equal(interaction.state().pointerDown, false, "disabled blocks pointerdown on canvas")
    assert.ok(store.get("card"), "disabled prevents delete punch-through")

    rootHandlers.get("contextmenu")({ clientX: 10, clientY: 10, preventDefault() {} })
    assert.deepEqual(menus, [], "disabled blocks contextmenu on canvas")
  } finally {
    interaction.destroy()
    globalThis.window.addEventListener = prevAdd
    globalThis.window.removeEventListener = prevRem
    store.retire()
  }
})

test("#9: removing the focused node exits Focus cleanly via leaveHere", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  const client = { async deleteAsset(_p, name) { return { name } } }
  const store = new CanvasStore(client, makeSerialOutbox(), "proj-9", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ a: { x: 0, y: 0, w: 240 }, b: { x: 320, y: 0, w: 240 } }, 0, 1)
  const b0 = nextProjectOrder()
  store.applyState({
    id: "proj-9",
    assets: [
      { name: "a", standing: "current", kind: "image", noun: "version", versions: 1, status: "", chosen: [] },
      { name: "b", standing: "current", kind: "image", noun: "version", versions: 1, status: "", chosen: [] },
    ],
    entities: [],
    began: b0,
    wholeBegan: b0,
  })

  let leftCount = 0
  store.leaveHere = () => {
    leftCount += 1
    store.inPlace = null
    store.focusEntering.set(false)
    store.focusedName.set(null)
    board.fade.show(0)
  }

  // Enter Focus on "a" and hide others.
  store.inPlace = { name: "a" }
  store.focusedName.set("a")
  board.fade.hide(store.idOf("a") ?? null, 0)
  assert.equal(board.fade.of(store.idOf("b")), 0, "b is faded out while a is focused")

  // Remove "a" (as AssetMenu Delete or remote delete does).
  store.remove(["a"])
  assert.equal(leftCount, 1, "leaveHere called when focused node is removed")
  assert.equal(store.focusedName.get(), null, "focusedName cleared")
  assert.equal(store.inPlace, null, "inPlace cleared")
  assert.equal(board.fade.of(store.idOf("b")), 1, "remaining node b is visible at alpha 1")

  store.retire()
})

test("#10-#13: Fade completes to exact alpha 1/0, CanvasHost/Stage/FocusedViewport invariants hold", async () => {
  const { Fade } = await loadTs("canvas/board/Fade.ts")

  // Fade behavior: hiding then showing advances cleanly to exact 0 and 1.
  let wakes = 0
  const fade = new Fade()
  fade.wake = () => { wakes += 1 }
  fade.hide("keep-1", 260)
  assert.equal(fade.moving, true)
  assert.equal(wakes, 1)
  fade.advance(130)
  assert.equal(fade.moving, true)
  assert.equal(fade.of("keep-1"), 1)
  assert.ok(fade.of("other-2") > 0 && fade.of("other-2") < 1)
  fade.advance(150)
  assert.equal(fade.moving, false)
  assert.equal(fade.of("other-2"), 0)

  fade.show(260)
  assert.equal(fade.moving, true)
  fade.advance(260)
  assert.equal(fade.moving, false)
  assert.equal(fade.of("other-2"), 1)

  // Verify CanvasHost.tsx has #7, #10, #11, #12 guards in place.
  const hostSrc = fs.readFileSync(path.join(appDir, "src/canvas/CanvasHost.tsx"), "utf8")
  assert.match(hostSrc, /store\.idOf\(travel\.owner\.name\) \?\? flow\.byName\(travel\.owner\.name\)\?\.id \?\? null/)
  assert.match(hostSrc, /store\.idOf\(name\) \?\? flow\.byName\(name\)\?\.id \?\? null/)
  assert.match(hostSrc, /setTimeout\(arrived, ms \+ 150\)/)
  assert.match(hostSrc, /const nextView = store\.get\(name\) \?\? view/)
  assert.match(hostSrc, /store\.openHere = \(name: string\) => \{\s*const key = store\.resolveName\(name\)\s*const view = store\.get\(key\)\s*if \(!view\?\.asset \|\| view\.placing \|\| view\.draft !== undefined\) return/)

  // Verify Stage.tsx ticks while board.fade.moving is true and renders the final fade landing frame.
  const stageSrc = fs.readFileSync(path.join(appDir, "src/canvas/board/Stage.tsx"), "utf8")
  assert.match(stageSrc, /fading = board\.fade\.moving/)
  assert.match(stageSrc, /if \(dirty \|\| moving \|\| animating \|\| fading \|\| board\.fade\.moving\)/)
  assert.match(stageSrc, /if \(!dirty && !moving && !animating && !board\.camera\.isMoving && !board\.fade\.moving\) stop\(\)/)

  // Verify FocusedViewport.tsx includes .focus-actions and .segments in OWN.
  const fvSrc = fs.readFileSync(path.join(appDir, "src/canvas/FocusedViewport.tsx"), "utf8")
  const ownLine = fvSrc.match(/const OWN = "([^"]+)"/)?.[1] ?? ""
  assert.ok(ownLine.includes(".focus-actions"), "OWN includes .focus-actions")
  assert.ok(ownLine.includes(".segments"), "OWN includes .segments")
})
