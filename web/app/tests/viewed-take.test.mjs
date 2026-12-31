import assert from "node:assert/strict"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
for (const kind of ["HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLTextAreaElement"]) globalThis[kind] ??= class {}
for (const kind of ["localStorage", "sessionStorage"]) Object.defineProperty(globalThis, kind, { value: { getItem: () => null, setItem() {}, removeItem() {} }, configurable: true })

let vite, CanvasStore, shownOf, view
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
  ;({ shownOf } = await vite.ssrLoadModule("/src/canvas/shown.ts"))
  view = await vite.ssrLoadModule("/src/app/view.ts")
})
after(() => vite.close())

const take = (number, more = { main: { sha256: `file-${number}`, path: `files/${number}.png`, field: "image" } }) => ({ number, id: `take-${number}`, ...more })
/** A card whose first take is the approved one. */
const card = (name, ...takes) => ({ name, kind: "image", noun: "take", etag: `e${takes.length}`, versions: takes.length, version: 1, approved: 1, pinned: true, prefixes: takes.map((held) => ({ ...held, id: held.id && `${name}-${held.id}` })), takes: [], making: [], fields: {} })
/** The project's page, as it's opened with what its view held. */
const open = (...boxes) => {
  const store = new CanvasStore({ patchProjectView: (_, patch) => { saved.push(patch.viewed) } }, { add: (action) => action.view && action.send("once", "action") }, "p", [], view.loadViewed("p"))
  store.attach(new Proxy({}, { get: () => () => undefined }))
  store.applyCanvas(Object.fromEntries(boxes.map(({ name }, i) => [name, { x: i * 400, y: 0 }])))
  let seq = 0
  const read = (...boxes) => store.applyState({ id: "p", name: "p", assets: boxes, queue: [], entities: [], heads: ["h"], seq: ++seq })
  read(...boxes)
  return { store, read, shows: (name) => shownOf(store.get(name))?.number }
}
let saved = []

it("shows each card as it was looked at last when the project is opened again", () => {
  view.rememberProjectView("p", { viewport: null, selection: [], viewed: [] })
  const boxes = [card("shot", take(1), take(2), take(3)), card("other", take(1), take(2)), card("failed", take(1), take(2, { failure: { code: "x", message: "x" } })), { ...card("cut", take(1), take(2)), version: 2, timeline: { tracks: [] } }]
  const first = open(...boxes)
  assert.deepEqual([first.shows("shot"), saved], [1, []])
  first.store.pickTake("shot", 3)
  first.store.pickTake("other", 2)
  first.store.pickTake("failed", 2)
  // An Edit at an earlier version: what's changed there goes on from that one, so it isn't where the next visit begins.
  first.store.pickTake("cut", 1)
  assert.equal(first.shows("cut"), 1)
  assert.deepEqual(saved.at(-1), ["shot-take-3", "other-take-2"])
  // What it says of itself is as it was: looking approves nothing.
  assert.equal(first.store.get("shot").asset.approved, 1)
  saved = []
  const again = open(...boxes)
  assert.deepEqual([again.shows("shot"), again.shows("other"), again.shows("failed"), again.shows("cut"), saved], [3, 2, 1, 2, []])
  // Back at the one that stands, there's nothing left to remember of it.
  again.store.pickTake("shot", 1)
  assert.deepEqual(saved, [["other-take-2"]])
  assert.equal(open(...boxes).shows("shot"), 1)
})

it("remembers a take dropped on a card once Calcifer has it", () => {
  view.rememberProjectView("p", { viewport: null, selection: [], viewed: [] })
  saved = []
  const { store, read } = open(card("shot", take(1), { ...take(2), id: undefined }))
  store.pickTake("shot", 2)
  assert.deepEqual(saved, [])
  read(card("shot", take(1), take(2)))
  assert.deepEqual(saved, [["shot-take-2"]])
})

it("shows a take made since then in place of the one looked at, and not one that failed", () => {
  view.rememberProjectView("p", { viewport: null, selection: [], viewed: [] })
  const made = (...takes) => ({ ...card("shot", ...takes), approved: undefined, pinned: false, version: takes.findLast((held) => !held.failure).number })
  const { store, read, shows } = open(made(take(1), take(2)))
  store.pickTake("shot", 1)
  read(made(take(1), take(2), take(3, { failure: { code: "x", message: "x" } })))
  assert.equal(shows("shot"), 1)
  read(made(take(1), take(2), take(3, { failure: { code: "x", message: "x" } }), take(4)))
  assert.equal(shows("shot"), 4)
})

it("notes a take made while an older one is looked at in Focus, until another is picked", () => {
  view.rememberProjectView("p", { viewport: null, selection: [], viewed: [] })
  const made = (...takes) => ({ ...card("shot", ...takes), approved: undefined, pinned: false, version: takes.length })
  const { store, read, shows } = open(made(take(1), take(2)))
  store.patchUi("shot", { here: true })
  store.pickTake("shot", 1)
  read(made(take(1), take(2), take(3)))
  assert.deepEqual([shows("shot"), store.get("shot").ui.newer], [1, true])
  store.pickTake("shot", 2)
  assert.deepEqual([shows("shot"), store.get("shot").ui.newer], [2, undefined])
})
