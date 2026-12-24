import assert from "node:assert/strict"
import { it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }

it("locking a project takes what its chats thought out of the page, and what still arrives stays out", async () => {
  const root = fileURLToPath(new URL("..", import.meta.url))
  const vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  try {
    const { CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts")
    const store = new CanvasStore({}, {}, "a-project")
    store.keepThought("a-turn", "a secret")
    assert.equal(store.thoughtOf("a-turn"), "a secret")
    store.retire()
    assert.equal(store.thoughtOf("a-turn"), undefined)
    store.keepThought("a-turn", "a secret, and more")
    assert.equal(store.thoughtOf("a-turn"), undefined)
  } finally {
    await vite.close()
  }
})
