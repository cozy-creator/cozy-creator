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
