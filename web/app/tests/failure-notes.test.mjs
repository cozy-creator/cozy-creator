import assert from "node:assert/strict"
import { it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }

const FAILURE = { kind: "conflict", code: "context_length_exceeded", message: "chat: this conversation is longer than its model can read." }
const OTHER = { ...FAILURE, message: "chat: its machine went away." }
const take = (number, failure) => ({ number, id: `take-${number}`, ...(failure && { failure }) })
const any = () => new Proxy({}, { get: () => () => [] })

it("a failure is told once, whichever of its take and its box says it first, and when it is asked again", async () => {
  const root = fileURLToPath(new URL("..", import.meta.url))
  const vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  try {
    const { CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts")
    const { past } = await vite.ssrLoadModule("/src/ui/notes.ts")
    const store = new CanvasStore(any(), any(), "a-project")
    let began = 0
    const read = (prefixes, failure) =>
      store.applyState({
        id: "a-project",
        began: ++began,
        assets: [{ name: "chat", kind: "text", tool: "a/model", standing: "current", takes: [], making: [], prefixes, ...(failure && { failure }) }],
      })
    const failures = () => past.get().flatMap((note) => note.all).filter((one) => one.what === "failed").map((one) => one.why)
    const told = () => failures().filter((why) => why.includes("didn't render")).length
    store.attach(any())
    store.applyCanvas({ chat: { x: 0, y: 0, w: 400, h: 400 } })
    read([take(1)])

    read([take(1), take(2, FAILURE)])
    assert.equal(told(), 1)
    read([take(1), take(2, FAILURE)], FAILURE)
    assert.equal(told(), 1, "the box says what its take said")

    read([take(1), take(2, FAILURE), take(3, FAILURE)], FAILURE)
    assert.equal(told(), 2, "asked again, it failed again")
    store.run("chat", { on: "local" })
    read([take(1), take(2, FAILURE), take(3, FAILURE)], FAILURE)
    assert.equal(told(), 2, "asked again, and read before that was taken")

    read([take(1), take(2, FAILURE), take(3, FAILURE)], OTHER)
    assert.equal(told(), 3, "another failure is another")

    // An upscale that failed is its take's to say, once, and no failed take.
    const upscales = () => failures().filter((why) => why.includes("Couldn't upscale")).length
    const larger = (id) => [{ ...take(1), upscale_failed: { id, error: FAILURE } }]
    read(larger("up-1"))
    read(larger("up-1"))
    assert.deepEqual([upscales(), told()], [1, 3])
    read(larger("up-2"))
    assert.equal(upscales(), 2, "upscaled again, it failed again")
    const later = new CanvasStore(any(), any(), "a-project")
    later.attach(any())
    later.applyCanvas({ chat: { x: 0, y: 0, w: 400, h: 400 } })
    later.applyState({ id: "a-project", began: 1, assets: [{ name: "chat", kind: "text", tool: "a/model", standing: "current", takes: [], making: [], prefixes: larger("up-2") }] })
    assert.equal(upscales(), 2, "it stays over a reload, and isn't news then")
  } finally {
    await vite.close()
  }
})
