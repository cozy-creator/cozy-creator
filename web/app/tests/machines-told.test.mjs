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

const rental = (state, status) => ({ name: "pod", kind: "rental", rental_id: "r-1", hub: "h", state, status })
const list = (...machines) => ({ machines, signed_out: [] })
const names = ({ up, ended }) => [up.map(({ name }) => name), ended.map(({ name }) => name)]

it("a rental is told once it's up, and once it's off the list, unless it was ended here", () => {
  assert.deepEqual(names(told.turned([rental("booting")], list(rental("ready")))), [["pod"], []])
  assert.deepEqual(names(told.turned([rental("ready")], list(rental("ready")))), [[], []])
  // The list leaves an ended one out, and its Hub's own end goes through `ending`.
  assert.deepEqual(names(told.turned([rental("ready")], list(rental("ending")))), [[], []])
  for (const state of ["booting", "ready", "ending"]) assert.deepEqual(names(told.turned([rental(state)], list())), [[], ["pod"]], state)
  assert.deepEqual(names(told.turned([rental("ready")], { machines: [], signed_out: ["h"] })), [[], []], "signed out, it's only out of sight")
  assert.deepEqual(names(told.turned([{ ...rental("ready"), kind: "peer" }], list())), [[], []])
  told.endedHere.add("r-1")
  assert.deepEqual(names(told.turned([rental("ready")], list())), [[], []])
  told.endedHere.clear()
})

it("a download is told when the model is there whole, and not when it was canceled", () => {
  const going = rental("ready", { activity: [{ id: "d", kind: "download", subject: "a/b", lane: "int8" }], models: [] })
  const model = (complete) => rental("ready", { activity: [], models: [{ repository: "a/b", checkpoints: [{ lane: "int8", complete }] }] })
  assert.deepEqual(told.arrived(going, model(true)).map(({ id }) => id), ["d"])
  assert.deepEqual(told.arrived(going, model(false)), [])
  assert.deepEqual(told.arrived(going, going), [])
})
