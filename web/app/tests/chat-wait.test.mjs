import assert from "node:assert/strict"
import { it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }

it("a chat's question says whole what it waits for, by its box, where a render says its place in line", async () => {
  const root = fileURLToPath(new URL("..", import.meta.url))
  const vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  try {
    const { faceOf } = await vite.ssrLoadModule("/src/canvas/RunFace.tsx")
    const says = (whole, waiting) => {
      const run = { number: 13, name: "LAB2-13", status: "queued", machine: "local", queue_position: 1, waiting, output: [], created_at_ms: 0, progress: { stage: "", at_ms: 1 } }
      return faceOf({ view: { ui: {} }, run, whole, canceling: false, boxOf: (number) => (number === 12 ? "hero" : undefined), slot: `${whole} ${waiting}` }, Infinity).state
    }
    assert.equal(says(true, "queued: waiting for LAB2-12 to pause"), "Waiting for <hero> to pause")
    assert.equal(says(true, "queued: waiting for LAB2-11 to finish"), "Waiting for LAB2-11 to finish")
    assert.equal(says(true, "queued: waiting for another project's run to finish"), "Waiting for another project's run to finish")
    assert.equal(says(false, "queued: waiting for LAB2-12 to pause"), "Queued,")
  } finally {
    await vite.close()
  }
})
