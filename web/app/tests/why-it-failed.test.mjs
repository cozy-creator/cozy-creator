import assert from "node:assert/strict"
import { it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }

const FAILURE = { kind: "unavailable", code: "machine_unreachable", message: "roomy hasn't answered for 22s.", remedy: "Run it on another machine, or rent a new one." }
const any = () => new Proxy({}, { get: () => () => [] })

it("a box says why its last render failed after a reload too, until it's asked again", async () => {
  const root = fileURLToPath(new URL("..", import.meta.url))
  const vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  try {
    const { CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts")
    const { whyFailed } = await vite.ssrLoadModule("/src/canvas/shown.ts")
    const { viewState } = await vite.ssrLoadModule("/src/canvas/StateDot.tsx")
    const store = new CanvasStore(any(), any(), "a-project")
    let began = 0
    const read = (more) => store.applyState({ id: "a-project", began: ++began, assets: [{ name: "boat", kind: "image", tool: "a/model", standing: "missing", takes: [], making: [], prefixes: [], ...more }] })
    const says = () => [whyFailed(store.get("boat"))?.message, viewState(store.get("boat"))]
    store.attach(any())
    store.applyCanvas({ boat: { x: 0, y: 0, w: 400, h: 400 } })

    read({ failure: FAILURE })
    assert.deepEqual(says(), [FAILURE.message, "failed"], "as the page opens")
    read({ failure: FAILURE, fields: { prompt: "other words" } })
    assert.deepEqual(says(), [FAILURE.message, "failed"], "its words changed")
    read({ failure: FAILURE, pinned: true, prefixes: [{ number: 1, id: "take-1" }] })
    assert.deepEqual(says(), [FAILURE.message, "failed"], "with an approved take too")
    read({ failure: FAILURE, standing: "making" })
    assert.deepEqual(says(), [undefined, "queued"], "asked again, by whoever it was")
    read({})
    assert.deepEqual(says(), [undefined, null])
    read({ failure: FAILURE })
    store.run("boat", { on: "local" })
    assert.equal(says()[0], undefined, "asked again here")
  } finally {
    await vite.close()
  }
})
