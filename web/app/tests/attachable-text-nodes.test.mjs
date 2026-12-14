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

// Minimal browser globals needed by CanvasStore under pure Node 24.
if (typeof globalThis.Element === "undefined") globalThis.Element = class Element {}
if (typeof globalThis.HTMLElement === "undefined") globalThis.HTMLElement = class HTMLElement extends globalThis.Element {}
if (typeof globalThis.addEventListener !== "function") globalThis.addEventListener = () => {}
if (typeof globalThis.removeEventListener !== "function") globalThis.removeEventListener = () => {}
if (typeof globalThis.window === "undefined") globalThis.window = globalThis
if (typeof globalThis.innerWidth === "undefined") globalThis.innerWidth = 1280
if (typeof globalThis.innerHeight === "undefined") globalThis.innerHeight = 800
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

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-attach-notes-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const stubs = new Map([
  [path.join(srcDir, "canvas/timeline/Player.tsx"), "export class VideoPlayback { constructor(fps = 24) { this.fps = fps } attach() {} }\n"],
  [path.join(srcDir, "canvas/Orbit.tsx"), "export const orbitOf = () => null\n"],
  [path.join(srcDir, "app/Connection.tsx"), "export const useConnection = () => ({ client: {} })\n"],
  [path.join(srcDir, "ui/CopyError.tsx"), "export const bodyDiagnostics = () => ''; export const bodyText = (b) => b?.message ?? ''; export const errorText = (e) => String(e ?? '')\n"],
  [path.join(srcDir, "ui/Tags.tsx"), "export const isNsfw = () => false; export const NSFW = 'nsfw'; export const useShowNsfw = () => [false, () => {}]\n"],
  [path.join(srcDir, "canvas/ModelPicker.tsx"), "export const slotsOf = () => []; export const chooseModel = () => ({}); export const fitsSlot = () => false; export const withTriggers = () => ({})\n"],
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
    wait: () => chain,
  }
}

function makeFakeBoard() {
  const nodes = new Map()
  return {
    fade: { of: () => 1, hide() {}, show() {}, moving: false },
    getNodes: () => [...nodes.values()],
    getNode: (id) => nodes.get(id),
    byName: (name) => [...nodes.values()].find((n) => n.data.name === name),
    upsertNodes(input) {
      for (const n of Array.isArray(input) ? input : [input]) nodes.set(n.id, n)
    },
    updateNode(id, patch) {
      const cur = nodes.get(id)
      if (!cur) return
      const upd = typeof patch === "function" ? patch(cur) : patch
      const bounds = upd.bounds ?? (upd.position
        ? { ...cur.bounds, x: cur.bounds.x + upd.position.x - cur.position.x, y: cur.bounds.y + upd.position.y - cur.position.y }
        : cur.bounds)
      nodes.set(id, { ...cur, ...upd, id, bounds })
    },
    replaceNodes(list) {
      nodes.clear()
      for (const n of list) nodes.set(n.id, n)
    },
    removeNodes(ids) {
      for (const id of ids) nodes.delete(id)
    },
    getViewport: () => ({ x: 0, y: 0, zoom: 1 }),
  }
}

function makeAsset(name, kind = "image", overrides = {}) {
  return {
    name,
    standing: kind === "text" ? "current" : "missing",
    kind,
    noun: kind === "video" ? "take" : "version",
    tool: kind === "text" ? undefined : "qwen-image-2/image",
    versions: 0,
    status: "",
    etag: `etag-${name}-0`,
    fields: kind === "text" ? { text: "Note text", node_kind: "text" } : { node_kind: kind },
    ...overrides,
  }
}

function makeHarness(initialCards = {}, initialAssets = []) {
  let seq = 1
  const serverCards = new Map(Object.entries(initialCards).map(([k, v]) => [k, { ...v }]))
  const calls = { moveCards: [], rename: [], deleteAsset: [], undo: [], redo: [] }
  const client = {
    canvas: async () => ({ seq, cards: Object.fromEntries([...serverCards.entries()].map(([k, v]) => [k, { ...v }])) }),
    moveCards: async (_id, cards, placed) => {
      seq += 1
      calls.moveCards.push({ cards, placed, seq })
      for (const [name, card] of Object.entries(cards)) {
        if (card) serverCards.set(name, { ...card })
        else serverCards.delete(name)
      }
      return { seq, kept: {} }
    },
    rename: async (_id, from, to) => {
      calls.rename.push({ from, to })
      const row = serverCards.get(from)
      if (row) {
        serverCards.delete(from)
        serverCards.set(to, row)
      }
      for (const [k, card] of serverCards) {
        if (card.attached_to === from) serverCards.set(k, { ...card, attached_to: to })
      }
      return { from, to, versions: 0 }
    },
    deleteAsset: async (_id, name) => {
      calls.deleteAsset.push({ name })
      const at = serverCards.get(name) ?? null
      serverCards.delete(name)
      for (const [k, card] of serverCards) {
        if (card.attached_to === name) serverCards.set(k, { ...card, attached_to: undefined })
      }
      return { name, at }
    },
    history: async () => ({ entries: [], undo: null, redo: null }),
    undo: async (_id, target) => { calls.undo.push(target); return { undone: 1 } },
    redo: async (_id, target) => { calls.redo.push(target); return { redone: 1 } },
  }
  return { client, calls, serverCards, getSeq: () => seq, initialAssets }
}

const attachMod = await loadTs("canvas/attach.ts")
const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
const { HEAD, heightFor } = await loadTs("canvas/shown.ts")
const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

test("pure attach geometry: stacking, right-edge snap, detach threshold, and connector segment", () => {
  const {
    ATTACH_GAP,
    ATTACH_STACK_GAP,
    DETACH_DISTANCE,
    computeAttachedLayouts,
    findAttachTarget,
    shouldDetachOnDrag,
    connectorSegment,
    isPlainTextNode,
    canAttachNode,
    canHostNode,
  } = attachMod

  assert.equal(isPlainTextNode({ kind: "text", tool: undefined }), true)
  assert.equal(isPlainTextNode({ kind: "text", tool: "llm/write" }), false)
  assert.equal(isPlainTextNode({ kind: "image", tool: undefined }), false)
  assert.equal(canAttachNode({ kind: "text", placing: false }), true)
  assert.equal(canAttachNode({ kind: "text", placing: true }), false)
  assert.equal(canAttachNode({ kind: "image", placing: false }), false)
  assert.equal(canHostNode("shot_1", "note_1", { placing: false, attachedTo: null }), true)
  assert.equal(canHostNode("note_1", "note_1", { placing: false, attachedTo: null }), false)
  assert.equal(canHostNode("other_note", "note_1", { placing: false, attachedTo: "shot_1" }), false)

  // Stacking two notes on one host
  const hostBox = { x: 100, y: 80, w: 300, h: 200 }
  const slots = computeAttachedLayouts(hostBox, [
    { name: "note_b", w: 240, h: 167, y: 300 },
    { name: "note_a", w: 240, h: 68, y: 80 },
  ])
  const a = slots.get("note_a")
  const b = slots.get("note_b")
  assert.equal(a.x, 100 + 300 + ATTACH_GAP)
  assert.equal(a.y, 80)
  assert.equal(b.x, 100 + 300 + ATTACH_GAP)
  assert.equal(b.y, 80 + 68 + ATTACH_STACK_GAP)

  // Snap target detection near host right edge
  const candidates = [{ name: "shot_1", box: hostBox, stackBottom: hostBox.y + hostBox.h, nextY: hostBox.y }]
  const near = findAttachTarget("note_1", { x: 430, y: 85, w: 240, h: 167 }, candidates)
  assert.equal(near?.host, "shot_1")
  assert.equal(near?.slot.x, 400 + ATTACH_GAP)
  assert.equal(near?.slot.y, 80)

  // Too far right does not snap
  const far = findAttachTarget("note_1", { x: 520, y: 85, w: 240, h: 167 }, candidates)
  assert.equal(far, null)

  // Self never snaps to self
  const selfSnap = findAttachTarget("shot_1", { x: 416, y: 80, w: 240, h: 167 }, candidates)
  assert.equal(selfSnap, null)

  // Detach threshold
  assert.equal(shouldDetachOnDrag({ x: 420, y: 80 }, { x: 416, y: 80 }), false)
  assert.equal(shouldDetachOnDrag({ x: 416 + DETACH_DISTANCE, y: 80 }, { x: 416, y: 80 }), true)

  // Connector bridge endpoints
  const seg = connectorSegment({ x: 100, y: 112, w: 300, h: 168 }, { x: 416, y: 112, w: 240, h: 135 })
  assert.equal(seg.x1, 400)
  assert.equal(seg.x2, 416)
  assert.equal(seg.y1, seg.y2)
})

test("dragging a floating text note near a host snaps/attaches, moves with host, resizes with host, and advances canvasSeq", async () => {
  const { ATTACH_GAP } = attachMod
  const h = makeHarness(
    {
      shot_1: { x: 100, y: 100, w: 300 },
      note_1: { x: 700, y: 100, w: 240 },
    },
    [makeAsset("shot_1", "image"), makeAsset("note_1", "text")],
  )
  const board = makeFakeBoard()
  const outbox = makeSerialOutbox()
  const store = new CanvasStore(h.client, outbox, "proj-1", [])
  store.attach(board)
  store.applyCanvas({ shot_1: { x: 100, y: 100, w: 300 }, note_1: { x: 700, y: 100, w: 240 } }, 1, 1)
  store.applyState({ id: "proj-1", path: "/tmp/p", assets: h.initialAssets, busy: false, began: 2 })

  // Drag note_1 close to shot_1's right edge (100 + 300 = 400 -> drag to x=430)
  const noteNode = board.byName("note_1")
  store.dragStarted([noteNode])
  board.updateNode(noteNode.id, { position: { x: 430, y: 105 } })
  const draggedNote = board.getNode(noteNode.id)
  store.updateDragSnap([draggedNote], false)
  assert.equal(store.snapPreview.get()?.host, "shot_1")

  store.dragStopped([draggedNote])
  assert.equal(store.snapPreview.get(), null)
  assert.equal(store.get("note_1")?.attachedTo, "shot_1")
  assert.equal(store.position("note_1")?.x, 400 + ATTACH_GAP)
  assert.equal(store.position("note_1")?.y, 100)

  await tick(5)
  await outbox.wait()
  assert.equal(h.serverCards.get("note_1")?.attached_to, "shot_1")

  // Drag host shot_1 by (+120, +60): note_1 follows in lockstep!
  const hostNode = board.byName("shot_1")
  const followers = store.attachedNodesOf([hostNode])
  assert.deepEqual(followers.map((n) => n.data.name), ["note_1"])
  store.dragStarted([hostNode])
  board.updateNode(hostNode.id, { position: { x: 220, y: 160 } })
  board.updateNode(followers[0].id, { position: { x: 220 + 300 + ATTACH_GAP, y: 160 } })
  store.dragStopped([board.getNode(hostNode.id)])
  assert.equal(store.position("shot_1")?.x, 220)
  assert.equal(store.position("note_1")?.x, 220 + 300 + ATTACH_GAP)
  assert.equal(store.position("note_1")?.y, 160)
  assert.equal(store.position("note_1")?.attached_to, "shot_1")

  // Resize host shot_1 wider (300 -> 420): note_1 shifts right cleanly with zero overlap!
  store.setWidth("shot_1", 420, false)
  assert.equal(store.position("note_1")?.x, 220 + 420 + ATTACH_GAP)
  store.setWidth("shot_1", 420, true)
  assert.equal(store.position("note_1")?.x, 220 + 420 + ATTACH_GAP)
  assert.equal(store.position("note_1")?.attached_to, "shot_1")

  await tick(5)
  await outbox.wait()
  assert.equal(h.serverCards.get("note_1")?.x, 220 + 420 + ATTACH_GAP)
  store.retire()
})

test("dragging attached note away detaches cleanly; tiny nudge stays latched; collapse reflows stacked notes", async () => {
  const { ATTACH_GAP, ATTACH_STACK_GAP, COLLAPSED_BODY_HEIGHT, DETACH_NUDGE_X } = attachMod
  const cards = {
    shot_1: { x: 100, y: 100, w: 300 },
    note_a: { x: 416, y: 100, w: 240, attached_to: "shot_1" },
    note_b: { x: 416, y: 300, w: 240, attached_to: "shot_1" },
  }
  const assets = [makeAsset("shot_1", "image"), makeAsset("note_a", "text"), makeAsset("note_b", "text")]
  const h = makeHarness(cards, assets)
  const board = makeFakeBoard()
  const outbox = makeSerialOutbox()
  const store = new CanvasStore(h.client, outbox, "proj-2", [])
  store.attach(board)
  store.applyCanvas(cards, 1, 1)
  store.applyState({ id: "proj-2", path: "/tmp/p2", assets, busy: false, began: 2 })

  // Collapse note_a: height shrinks to HEAD + COLLAPSED_BODY_HEIGHT, and note_b slides up to match!
  store.toggleCollapsed("note_a")
  assert.equal(store.get("note_a")?.collapsed, true)
  assert.equal(heightFor(store.get("note_a"), 240), HEAD + COLLAPSED_BODY_HEIGHT)
  assert.equal(store.position("note_b")?.y, 100 + HEAD + COLLAPSED_BODY_HEIGHT + ATTACH_STACK_GAP)

  // Tiny drag of note_a (< DETACH_DISTANCE) stays attached and glides back
  const nodeA = board.byName("note_a")
  store.dragStarted([nodeA])
  board.updateNode(nodeA.id, { position: { x: 430, y: 105 } })
  store.dragStopped([board.getNode(nodeA.id)])
  assert.equal(store.get("note_a")?.attachedTo, "shot_1")
  assert.equal(store.position("note_a")?.x, 400 + ATTACH_GAP)

  // Pull note_a far away (>= DETACH_DISTANCE): cleanly detaches and note_b moves up to top slot!
  store.dragStarted([board.byName("note_a")])
  board.updateNode(nodeA.id, { position: { x: 800, y: 120 } })
  store.dragStopped([board.getNode(nodeA.id)])
  assert.equal(store.get("note_a")?.attachedTo, undefined)
  assert.equal(store.position("note_a")?.attached_to, undefined)
  assert.equal(store.position("note_b")?.y, 100)

  // Explicit Detach button on note_b nudges right and detaches
  const beforeX = store.position("note_b").x
  store.detachNote("note_b")
  assert.equal(store.get("note_b")?.attachedTo, undefined)
  assert.equal(store.position("note_b")?.x, beforeX + DETACH_NUDGE_X)

  await tick(5)
  await outbox.wait()
  assert.equal(h.serverCards.get("note_a")?.attached_to, undefined)
  assert.equal(h.serverCards.get("note_b")?.attached_to, undefined)
  store.retire()
})

test("deleting host detaches note in place (never deletes note) and undo restores attachment", async () => {
  const cards = {
    shot_1: { x: 100, y: 100, w: 300 },
    note_1: { x: 416, y: 100, w: 240, attached_to: "shot_1" },
  }
  const assets = [makeAsset("shot_1", "image"), makeAsset("note_1", "text")]
  const h = makeHarness(cards, assets)
  const board = makeFakeBoard()
  const outbox = makeSerialOutbox()
  const store = new CanvasStore(h.client, outbox, "proj-3", [])
  store.attach(board)
  store.applyCanvas(cards, 1, 1)
  store.applyState({ id: "proj-3", path: "/tmp/p3", assets, busy: false, began: 2 })

  store.remove(["shot_1"])
  // Host is gone, note is STILL PRESENT and cleanly detached in place!
  assert.equal(store.get("shot_1"), undefined)
  assert.ok(store.get("note_1"))
  assert.equal(store.get("note_1")?.attachedTo, undefined)
  assert.equal(store.position("note_1")?.x, 416)

  // Undo restores both shot_1 and note_1's attachment!
  store.undo()
  assert.ok(store.get("shot_1"))
  assert.equal(store.get("note_1")?.attachedTo, "shot_1")
  store.retire()
})

test("renaming host updates attachment cleanly with zero #4473 stale-name reuse leakage", async () => {
  const cards = {
    shot_1: { x: 100, y: 100, w: 300 },
    note_1: { x: 416, y: 100, w: 240, attached_to: "shot_1" },
  }
  const assets = [makeAsset("shot_1", "image"), makeAsset("note_1", "text")]
  const h = makeHarness(cards, assets)
  const board = makeFakeBoard()
  const outbox = makeSerialOutbox()
  const store = new CanvasStore(h.client, outbox, "proj-4", [])
  store.attach(board)
  store.applyCanvas(cards, 1, 1)
  store.applyState({ id: "proj-4", path: "/tmp/p4", assets, busy: false, began: 2 })

  store.openName("shot_1")
  store.acceptName("shot_1", "hero_shot")
  // Immediately retargeted optimistically
  assert.equal(store.get("note_1")?.attachedTo, "hero_shot")
  assert.equal(store.position("note_1")?.attached_to, "hero_shot")
  assert.deepEqual(store.attachedTo("hero_shot"), ["note_1"])

  await tick(5)
  await outbox.wait()
  assert.equal(h.serverCards.get("note_1")?.attached_to, "hero_shot")

  // Settle rename via project read, then create a new box reusing the old name `shot_1` — it must NOT inherit `note_1`!
  const settled = nextProjectOrder()
  store.applyState({
    id: "proj-4",
    path: "/tmp/p4",
    assets: [makeAsset("hero_shot", "image"), makeAsset("note_1", "text")],
    busy: false,
    began: settled,
    wholeBegan: settled,
  })
  store.applyRows({ shot_1: { x: 900, y: 400, w: 300 } }, 10)
  const afterReuse = nextProjectOrder()
  store.applyState({
    id: "proj-4",
    path: "/tmp/p4",
    assets: [makeAsset("hero_shot", "image"), makeAsset("note_1", "text"), makeAsset("shot_1", "image")],
    busy: false,
    began: afterReuse,
    wholeBegan: afterReuse,
  })
  assert.ok(store.get("shot_1"), "reused shot_1 should exist as its own node")
  assert.equal(store.get("shot_1")?.name, "shot_1")
  assert.equal(store.get("note_1")?.attachedTo, "hero_shot")
  assert.deepEqual(store.attachedTo("shot_1"), [])
  assert.deepEqual(store.attachedTo("hero_shot"), ["note_1"])
  store.retire()
})

test("note attached to host whose canvas row hasn't flushed yet snaps cleanly once host lands", async () => {
  const { ATTACH_GAP } = attachMod
  // CLI created shot_1 (no canvas row yet) and note_1 (attached_to: shot_1 at 0,0)
  const cards = {
    note_1: { x: 0, y: 0, w: 240, attached_to: "shot_1" },
  }
  const assets = [makeAsset("shot_1", "image"), makeAsset("note_1", "text")]
  const h = makeHarness(cards, assets)
  const board = makeFakeBoard()
  const outbox = makeSerialOutbox()
  const store = new CanvasStore(h.client, outbox, "proj-5", [])
  store.attach(board)
  store.applyCanvas(cards, 1, 1)
  store.applyState({ id: "proj-5", path: "/tmp/p5", assets, busy: false, began: 2 })

  // Wait for findHomes to place shot_1 and snap note_1 beside it
  await tick(20)
  await outbox.wait()
  const hostPose = store.poseOf("shot_1")
  assert.ok(hostPose, "host shot_1 should be placed")
  assert.equal(store.get("note_1")?.attachedTo, "shot_1")
  assert.equal(store.position("note_1")?.x, Math.round(hostPose.x + hostPose.w + ATTACH_GAP))
  assert.equal(store.position("note_1")?.y, Math.round(hostPose.y))
  store.retire()
})

test("theme tokens define --note-bg, --note-edge, and --note-latch for both Paper light and Dark themes", () => {
  const tokensCss = fs.readFileSync(path.join(srcDir, "ui/tokens.css"), "utf8")
  const [lightPart, darkPart] = tokensCss.split(':root[data-theme="dark"]')
  assert.ok(lightPart && darkPart, "tokens.css should have both light and dark sections")
  for (const token of ["--note-bg:", "--note-edge:", "--note-latch:"]) {
    assert.ok(lightPart.includes(token), `light theme missing ${token}`)
    assert.ok(darkPart.includes(token), `dark theme missing ${token}`)
  }
})

test("prevent 2-hop chains: a text note that already hosts attached children cannot attach to another node", async () => {
  const { ATTACH_GAP, canAttachNode } = attachMod
  assert.equal(canAttachNode({ kind: "text", placing: false, hasChildren: true }), false)
  assert.equal(canAttachNode({ kind: "text", placing: false, hasChildren: false }), true)

  const cards = {
    shot_1: { x: 100, y: 100, w: 300 },
    note_host: { x: 100, y: 500, w: 240 },
    note_child: { x: 356, y: 500, w: 240, attached_to: "note_host" },
  }
  const assets = [makeAsset("shot_1", "image"), makeAsset("note_host", "text"), makeAsset("note_child", "text")]
  const h = makeHarness(cards, assets)
  const board = makeFakeBoard()
  const outbox = makeSerialOutbox()
  const store = new CanvasStore(h.client, outbox, "proj-6", [])
  store.attach(board)
  store.applyCanvas(cards, 1, 1)
  store.applyState({ id: "proj-6", path: "/tmp/p6", assets, busy: false, began: 2 })

  // Direct attachNote must refuse because note_host hosts note_child
  store.attachNote("note_host", "shot_1")
  assert.equal(store.get("note_host")?.attachedTo, undefined)

  // Dragging note_host near shot_1's right edge must show no snap preview and must not latch on drop
  const hostNoteNode = board.byName("note_host")
  store.dragStarted([hostNoteNode])
  board.updateNode(hostNoteNode.id, { position: { x: 400 + 24, y: 110 } })
  store.updateDragSnap([board.getNode(hostNoteNode.id)], false)
  assert.equal(store.snapPreview.get(), null)
  store.dragStopped([board.getNode(hostNoteNode.id)])
  assert.equal(store.get("note_host")?.attachedTo, undefined)
  assert.equal(store.get("note_child")?.attachedTo, "note_host")

  // Once note_child is detached, note_host CAN cleanly attach to shot_1
  store.detachNote("note_child")
  assert.equal(store.get("note_child")?.attachedTo, undefined)
  store.attachNote("note_host", "shot_1")
  assert.equal(store.get("note_host")?.attachedTo, "shot_1")
  assert.equal(store.position("note_host")?.x, 400 + ATTACH_GAP)
  store.retire()
})

test("multi-select drag of an attached note without its host snaps back on tiny drag and detaches + reflows on far drag", async () => {
  const { ATTACH_GAP } = attachMod
  const cards = {
    shot_1: { x: 100, y: 100, w: 300 },
    note_a: { x: 416, y: 100, w: 240, attached_to: "shot_1" },
    note_b: { x: 416, y: 350, w: 240, attached_to: "shot_1" },
    other: { x: 900, y: 100, w: 240 },
  }
  const assets = [makeAsset("shot_1", "image"), makeAsset("note_a", "text"), makeAsset("note_b", "text"), makeAsset("other", "image")]
  const h = makeHarness(cards, assets)
  const board = makeFakeBoard()
  const outbox = makeSerialOutbox()
  const store = new CanvasStore(h.client, outbox, "proj-7", [])
  store.attach(board)
  store.applyCanvas(cards, 1, 1)
  store.applyState({ id: "proj-7", path: "/tmp/p7", assets, busy: false, began: 2 })

  // 1. Small multi-select drag (< DETACH_DISTANCE) of [note_a, other] without shot_1: note_a snaps back, other moves
  const nodeA = board.byName("note_a")
  const otherNode = board.byName("other")
  store.dragStarted([nodeA, otherNode])
  board.updateNode(nodeA.id, { position: { x: 416 + 15, y: 100 + 10 } })
  board.updateNode(otherNode.id, { position: { x: 900 + 15, y: 100 + 10 } })
  store.dragStopped([board.getNode(nodeA.id), board.getNode(otherNode.id)])
  assert.equal(store.get("note_a")?.attachedTo, "shot_1")
  assert.equal(store.position("note_a")?.x, 400 + ATTACH_GAP)
  assert.equal(store.position("other")?.x, 915)

  // 2. Large multi-select drag (>= DETACH_DISTANCE) of [note_a, other] without shot_1: note_a cleanly detaches & note_b moves up to top slot!
  store.dragStarted([board.byName("note_a"), board.byName("other")])
  board.updateNode(nodeA.id, { position: { x: 800, y: 600 } })
  board.updateNode(otherNode.id, { position: { x: 1200, y: 600 } })
  store.dragStopped([board.getNode(nodeA.id), board.getNode(otherNode.id)])
  assert.equal(store.get("note_a")?.attachedTo, undefined)
  assert.equal(store.position("note_a")?.attached_to, undefined)
  assert.equal(store.position("note_a")?.x, 800)
  assert.equal(store.position("note_b")?.y, 100)
  assert.equal(store.position("other")?.x, 1200)

  await tick(5)
  await outbox.wait()
  assert.equal(h.serverCards.get("note_a")?.attached_to, undefined)
  assert.equal(h.serverCards.get("note_b")?.y, 100)
  store.retire()
})
