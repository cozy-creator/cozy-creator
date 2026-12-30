import assert from "node:assert/strict"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
for (const kind of ["HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLTextAreaElement"]) globalThis[kind] ??= class {}
for (const kind of ["localStorage", "sessionStorage"]) Object.defineProperty(globalThis, kind, { value: { getItem: () => null, setItem() {}, removeItem() {} }, configurable: true })

let vite, CanvasStore, notes
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
  notes = await vite.ssrLoadModule("/src/ui/notes.ts")
})
after(() => vite.close())

const main = { sha256: "f", path: "files/f.png", field: "image" }

/** Boxes on the canvas whose first take is on its way, and `land`, which brings it. */
function page(...names) {
  notes.remove(...notes.past.get().map(({ id }) => id))
  const queue = []
  const store = new CanvasStore(new Proxy({}, { get: () => async () => ({ entries: [] }) }), { add: (action) => queue.push(action), giveUp: () => false, edits: () => [] }, "p")
  store.attach(new Proxy({}, { get: () => () => undefined }))
  store.applyCanvas(Object.fromEntries(names.map((name, i) => [name, { x: i * 400, y: 0 }])))
  let seq = 0
  const box = (name, more) => ({ name, kind: "video", noun: "take", etag: `e${seq}`, versions: 0, version: 0, pinned: false, prefixes: [], takes: [], making: [], fields: {}, ...more })
  const read = (card) => store.applyState({ id: "p", name: "p", assets: names.map(card), queue: [], entities: [], heads: ["h"], seq: ++seq })
  read((name, i) => box(name, { making: [i + 1] }))
  return { store, land: () => read((name, i) => box(name, { versions: 1, version: 1, prefixes: [{ number: 1, id: `${name}-1`, run: i + 1, main }] })) }
}
const said = () => notes.notes.get().map((note) => note.message)

it("says a render that's done while its box is on the canvas, and opens the box at it", () => {
  const { store, land } = page("pier")
  const opened = []
  store.ports.openHere = (name) => opened.push(name)
  land()
  assert.deepEqual(said(), ["pier is done"])
  notes.open(notes.notes.get()[0])
  assert.deepEqual([opened, said()], [["pier"], []])
})

it("says nothing of one whose box is open in Focus, unless another tab is in front", async () => {
  const { store, land } = page("pier")
  store.focusedName.set("pier")
  land()
  assert.deepEqual(said(), [])
  const { tabShown } = await vite.ssrLoadModule("/src/ui/signal.ts")
  const away = page("pier")
  away.store.focusedName.set("pier")
  tabShown.set(false)
  away.land()
  tabShown.set(true)
  assert.deepEqual(said(), ["pier is done"])
})

it("says several at once in one line", () => {
  page("a", "b", "c", "d").land()
  assert.deepEqual(said(), ["4 videos are done"])
})

it("says nothing of what a person does: deleting, and taking it back", () => {
  const { store, land } = page("pier", "shore")
  store.focusedName.set("pier")
  land()
  store.focusedName.set(null)
  notes.remove(...notes.past.get().map(({ id }) => id))
  store.remove(["shore"])
  assert.equal(store.get("shore"), undefined)
  assert.equal(store.history.nextUndo().words, "Deleted shore")
  store.undo()
  assert.ok(store.get("shore"))
  assert.deepEqual([said(), notes.past.get()], [[], []])
})

it("keeps the reasons that stand nowhere else, each in a line of its own", () => {
  const { store } = page("pier")
  store.applyState({ id: "p", name: "p", assets: [], queue: [], entities: [], heads: ["h"], seq: 9, unsent: ["pier: no machine has room", "shore: its file is gone"].map((message) => ({ kind: "conflict", code: "x", message, remedy: "Rent one." })) })
  assert.deepEqual(said(), ["pier: no machine has room Rent one.", "shore: its file is gone Rent one."])
})

it("keeps every answer that comes late, and a locked project's go with it", async () => {
  const { answers, closeAnswers, here } = await vite.ssrLoadModule("/src/ui/inPlace.ts")
  closeAnswers(() => true)
  for (const name of ["a.png", "b.png"]) here(`${name} couldn't be added`, undefined, { project: "p" })
  here("A file wasn't saved", undefined, { project: "q" })
  assert.deepEqual(answers.get().map(({ words, stays }) => [words, stays]), [["a.png couldn't be added", true], ["b.png couldn't be added", true], ["A file wasn't saved", true]])
  closeAnswers(({ project }) => project === "p")
  assert.deepEqual(answers.get().map(({ words }) => words), ["A file wasn't saved"])
  closeAnswers(() => true)
})
