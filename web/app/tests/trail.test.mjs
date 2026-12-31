import assert from "node:assert/strict"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = { history: { state: null, replaceState(state) { this.state = state } } }

let vite, viewBefore, followTrail, trail, cameBack, boxHere, showsBox
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  globalThis.document ??= { visibilityState: "visible", addEventListener() {} }
  ;({ viewBefore, followTrail, trail, cameBack, boxHere, showsBox } = await vite.ssrLoadModule("/src/app/trail.ts"))
})
after(() => vite.close())

const step = (path, box) => ({ path, box })
const boxes = { 1: "film", 2: "Pier", 3: "renamed" }
const called = ({ box }) => boxes[box]

it("goes to the nearest view before that's still there, and never out of the project", () => {
  const film = step("/p/A/nodes/film", "1")
  assert.deepEqual(viewBefore([step("/p/A"), film], "/p/A/nodes/Pier", "/p/A", called), { by: 1, name: "film" })
  assert.deepEqual(viewBefore([step("/p/A"), film, step("/p/A/nodes/gone", "9")], "/p/A/nodes/Pier", "/p/A", called), { by: 2, name: "film" })
  assert.deepEqual(viewBefore([step("/p/A/nodes/old", "3")], "/p/A/nodes/Pier", "/p/A", called), { by: 1, name: "renamed" })
  assert.deepEqual(viewBefore([film, step("/p/A")], "/p/A/nodes/Pier", "/p/A", called), { by: 1 })
  assert.equal(viewBefore([], "/p/A/nodes/Pier", "/p/A", called), null)
  assert.equal(viewBefore([film, step("/p/B")], "/p/A/nodes/Pier", "/p/A", called), null)
  assert.equal(viewBefore([step("/p/A/nodes/gone", "9")], "/p/A/nodes/Pier", "/p/A", called), null)
})

it("keeps with each entry of the history what stood before it", () => {
  let tell
  const entries = []
  const at = (pathname, historyAction, key) => {
    if (historyAction === "PUSH") window.history.state = null
    tell({ location: { pathname, key }, historyAction })
    entries.push(window.history.state)
  }
  followTrail({ state: { location: { pathname: "/p/A", key: "first" } }, subscribe: (listener) => (tell = listener) })
  at("/p/A/nodes/film", "PUSH", "k1")
  showsBox("1")
  entries[0] = window.history.state
  at("/p/A/nodes/Pier", "PUSH", "k2")
  assert.deepEqual(trail.get(), [{ path: "/p/A", box: undefined }, { path: "/p/A/nodes/film", box: "1" }])
  assert.equal(cameBack(), false)
  window.history.state = entries[0]
  at("/p/A/nodes/film", "POP", "k1")
  assert.deepEqual([trail.get().map(({ path }) => path), cameBack(), boxHere()], [["/p/A"], true, "1"])
  at("/p/B", "PUSH", "k3")
  at("/p/B/nodes/Pier", "PUSH", "k4")
  assert.deepEqual(trail.get().map(({ path }) => path), ["/p/B"])
})
