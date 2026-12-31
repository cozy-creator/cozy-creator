import assert from "node:assert/strict"
import { it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }

it("a crop has the number after a take just asked for, before Calcifer has said that take's (cl-1573)", async () => {
  const root = fileURLToPath(new URL("..", import.meta.url))
  const vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  try {
    const { CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts")
    const never = () => new Promise(() => {})
    const none = new Proxy({}, { get: () => () => undefined })
    const main = { path: "takes/pic/1.png", kind: "image", field: "image" }
    const pic = { name: "pic", kind: "image", noun: "version", versions: 1, last_number: 1, version: 1, prefixes: [{ number: 1, prefix: "", main }], sha256: "sha256:ab", standing: "current" }
    for (const [takes, number] of [[[], 2], [[{ id: "asked", queued: true }], 3]]) {
      const store = new CanvasStore(new Proxy({}, { get: () => never }), none, "a-project")
      store.attach(none)
      store.applyCanvas({ pic: { x: 0, y: 0 } })
      store.applyState({ id: "a-project", name: "p", assets: [{ ...pic, takes }], queue: [], entities: [] })
      store.cropTake("pic", 1, { x: 0, y: 0, width: 0.5, height: 0.5 }, { width: 8, height: 8 })
      assert.equal(store.get("pic").asset.prefixes.at(-1).number, number, JSON.stringify(takes))
    }
  } finally {
    await vite.close()
  }
})

it("a crop is cut from what's shown: a take's picked upscale, and the take itself while a prompt is written", async () => {
  const root = fileURLToPath(new URL("..", import.meta.url))
  const vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  try {
    const { CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts")
    const file = (sha256) => ({ path: `files/${sha256}.png`, output: "image", field: "image", sha256 })
    const cut = async (upscales, ui) => {
      const queue = [], sent = []
      const none = new Proxy({}, { get: () => () => undefined })
      const store = new CanvasStore(new Proxy({ cropAsset: async (_, __, body) => (sent.push(body), { version: 2 }) }, { get: (of, key) => of[key] ?? (() => new Promise(() => {})) }), { add: (action) => queue.push(action), edits: () => [] }, "a-project")
      store.attach(none)
      store.applyCanvas({ pic: { x: 0, y: 0 } })
      store.applyState({ id: "a-project", name: "p", assets: [{ name: "pic", kind: "image", noun: "version", versions: 1, last_number: 1, version: 1, sha256: "small", standing: "current", takes: [], prefixes: [{ number: 1, id: "a", prefix: "", main: file("small"), upscales }] }], queue: [], entities: [] })
      if (ui) store.patchUi("pic", ui)
      store.cropTake("pic", 1, { x: 0, y: 0, w: 0.5, h: 0.5 }, { width: 8, height: 8 })
      await queue.find((action) => action.brings).send(undefined, "a1", () => {})
      return sent[0]
    }
    const large = [{ id: "up-1", size: "4K", nth: 1, picked: true, main: file("large") }]
    assert.deepEqual(await cut(large), { version: 1, upscale: "up-1", x: 0, y: 0, w: 0.5, h: 0.5 })
    for (const own of [await cut([{ ...large[0], picked: false }]), await cut(large, { hereWords: true })]) assert.deepEqual(own, { version: 1, x: 0, y: 0, w: 0.5, h: 0.5 })
  } finally {
    await vite.close()
  }
})
