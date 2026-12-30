import assert from "node:assert/strict"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }

let vite, told
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  told = await vite.ssrLoadModule("/src/panels/machines/told.ts")
})
after(() => vite.close())

const rental = (state, status) => ({ name: "pod", kind: "rental", state, status })

it("a rental is told once it's up and once it has ended, and not as somebody ends it", () => {
  assert.equal(told.turned(rental("booting"), rental("ready")), "ready")
  assert.equal(told.turned(rental("ready"), rental("ready")), null)
  assert.equal(told.turned(rental("ready"), rental("ended")), "ended")
  assert.equal(told.turned(rental("ending"), rental("ended")), null)
  assert.equal(told.turned({ ...rental("booting"), kind: "peer" }, rental("ready")), null)
})

it("a download is told when the model is there whole, and not when it was canceled", () => {
  const going = rental("ready", { activity: [{ id: "d", kind: "download", subject: "a/b", lane: "int8" }], models: [] })
  const model = (complete) => rental("ready", { activity: [], models: [{ repository: "a/b", checkpoints: [{ lane: "int8", complete }] }] })
  assert.deepEqual(told.arrived(going, model(true)).map(({ id }) => id), ["d"])
  assert.deepEqual(told.arrived(going, model(false)), [])
  assert.deepEqual(told.arrived(going, going), [])
})
