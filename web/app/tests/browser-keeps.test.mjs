import assert from "node:assert/strict"
import { it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

const kept = new Map()
globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
const storage = { getItem: (key) => kept.get(key) ?? null, setItem: (key, value) => kept.set(key, value), removeItem: (key) => kept.delete(key) }
Object.defineProperty(globalThis, "localStorage", { value: storage, configurable: true })
Object.defineProperty(globalThis, "sessionStorage", { value: storage, configurable: true })

const loads = async (does) => {
  const vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  try { await does((path) => vite.ssrLoadModule(path)) } finally { await vite.close() }
}

it("a card's address holds its id, never its name, and still opens by either", () => loads(async (load) => {
  const { CanvasStore } = await load("/src/canvas/CanvasStore.ts")
  const store = new CanvasStore({}, {}, "project")
  const card = (id, localName, asset) => store.commitRecord({ id, localName, serverName: localName, asset: { name: localName, id: asset }, pose: { kind: "settled", card: { x: 0, y: 0, w: 300 } }, render: {}, overlay: { kind: "idle" }, ui: {} })
  card("e1", "secret", "box-1")
  card("e2", "just made", "")
  assert.deepEqual([store.addressOf("secret"), store.nameAt("box-1"), store.nameAt("secret")], ["box-1", "secret", "secret"])
  assert.deepEqual([store.addressOf("just made"), store.nameAt("e2")], ["e2", "just made"])
  card("e1", "renamed", "box-1")
  assert.deepEqual([store.addressOf("renamed"), store.nameAt("box-1")], ["box-1", "renamed"])
  // A page's own id says nothing once Calcifer's is there: after a reload it may be another card's.
  assert.equal(store.nameAt("e1"), "e1")
}))

it("the browser's cache is cleared once for each time a project is encrypted", () => loads(async (load) => {
  const { clearKeptMedia, protectProjectView } = await load("/src/app/view.ts")
  let cleared = 0
  const seen = async (clear = async () => { cleared++ }) => {
    protectProjectView("p", true)
    await clearKeptMedia("p", clear)
  }
  await assert.rejects(seen(async () => { throw new Error("Calcifer is away") }))
  await seen()
  await seen()
  assert.equal(cleared, 1)
  protectProjectView("p", false)
  await seen()
  assert.equal(cleared, 2)
}))
