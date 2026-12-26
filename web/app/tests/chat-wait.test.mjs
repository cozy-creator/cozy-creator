import assert from "node:assert/strict"
import { it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }

const faces = (use) => async () => {
  const vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  try {
    await use(await vite.ssrLoadModule("/src/canvas/RunFace.tsx"))
  } finally {
    await vite.close()
  }
}
const seen = (whole, waiting, slot) => {
  const run = { number: 13, name: "LAB2-13", status: "queued", machine: "local", queue_position: 1, waiting, output: [], created_at_ms: 0, progress: { stage: "", at_ms: 1 } }
  return { view: { ui: {}, localName: "chat" }, run, whole, canceling: false, boxOf: (number) => (number === 12 ? "hero" : undefined), slot }
}

it("a chat's question says whole what it waits for, by its box, where a render says its place in line", faces(({ faceOf }) => {
  const says = (whole, waiting) => faceOf(seen(whole, waiting, `${whole} ${waiting}`), Infinity).state
  assert.equal(says(true, "queued: waiting for LAB2-12 to pause"), "Waiting for <hero> to pause")
  assert.equal(says(true, "queued: waiting for LAB2-11 to finish"), "Waiting for LAB2-11 to finish")
  assert.equal(says(true, "queued: waiting for another project's run to finish"), "Waiting for another project's run to finish")
  assert.equal(says(false, "queued: waiting for LAB2-12 to pause"), "Queued,")
}))

it("a chat goes on saying it while the board draws the same box", faces(({ faceOf, faceSlot }) => {
  const waiting = "queued: waiting for LAB2-12 to pause", said = []
  for (let at = 1000; at < 3000; at += 50) {
    faceOf(seen(false, waiting), at)
    said.push(faceOf(seen(true, waiting, faceSlot("chat", true)), at).state)
  }
  assert.deepEqual([...new Set(said)], ["Waiting for <hero> to pause"])
}))
