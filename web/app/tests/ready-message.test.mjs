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

it("says nothing of the assistant's own takes while its chat is open, done or failed, but all of what a person made", () => {
  const FAILURE = { kind: "internal", code: "out_of_memory", message: "ran out of memory" }
  const talk = { id: "a", name: "assistant", kind: "text", assistant: true, etag: "a", versions: 1, version: 1, takes: [], making: [], fields: {}, prefixes: [{ number: 1, id: "a1", calls: [
    { id: "c", name: "render", own: true, did: "Rendered pier and boat", arguments: JSON.stringify({ names: ["pier", "boat"] }), made: ["pier", "boat"].map((name) => ({ box: name, name, takes: [`${name}-1`] })) }] }] }
  const told = (open, changed, retaken) => {
    const { store } = page("pier", "boat", "gull")
    store.assistantOpen.set(open)
    if (retaken) store.retaken.set(new Map([["stopped", retaken]]))
    const row = (name, i, more) => ({ id: name, name, kind: "image", noun: "take", etag: JSON.stringify(more), versions: 1, version: 1, pinned: false, takes: [], making: [], fields: {}, prefixes: [], ...more })
    const read = (rows, seq) => store.applyState({ id: "p", name: "p", assets: [...rows, talk], queue: [], entities: [], heads: ["h"], seq })
    const boxes = ["pier", "boat", "gull"]
    read(boxes.map((name, i) => row(name, i, { making: [i + 1] })), 10)
    const landed = (name, i) => ({ number: 1, id: `${name}-1`, run: i + 1, ...(name === "boat" ? { failure: FAILURE } : { main }) })
    read(boxes.map((name, i) => row(name, i, { prefixes: [landed(name, i)] })), 11)
    // Somebody asks for the assistant's take larger, and that fails: its chat doesn't show it.
    if (changed) read(boxes.map((name, i) => row(name, i, { prefixes: [{ ...landed(name, i), ...(name === "pier" ? { upscale_failed: { id: "u", error: FAILURE } } : {}) }] })), 12)
    return notes.past.get().flatMap((note) => note.all).map((one) => `${one.at.name()} ${one.what}`).sort()
  }
  assert.deepEqual(told(true), ["gull done"])
  // Stopped and asked for again on its card, it shows there too.
  assert.deepEqual(told(true, false, "gull-1"), [])
  assert.deepEqual(told(false), ["boat failed", "gull done", "pier done"])
  assert.deepEqual(told(true, true), ["gull done", "pier failed"])
})

it("tells a person of their own take of a box that the assistant is rendering too", () => {
  const { store } = page("pier")
  store.assistantOpen.set(true)
  const talk = { id: "a", name: "assistant", kind: "text", assistant: true, etag: "a", versions: 1, version: 1, takes: [], making: [], fields: {}, work: [{ answer: "a1", renders: true }],
    prefixes: [{ number: 1, id: "a1", calls: [{ id: "c", name: "render", own: true, arguments: JSON.stringify({ names: ["pier"] }) }] }] }
  const read = (seq, more) => store.applyState({ id: "p", name: "p", assets: [{ id: "pier", name: "pier", kind: "image", noun: "take", etag: `${seq}`, versions: 0, version: 0, pinned: false, takes: [], making: [], fields: {}, prefixes: [], ...more }, talk], queue: [], entities: [], heads: ["h"], seq })
  read(10, { making: [7, 8] })
  store.run("pier", { take: "mine", on: "gpu" })
  const [its, mine] = [{ number: 1, id: "its", run: 7, main }, { number: 2, id: "mine", run: 8, main }]
  read(11, { making: [8], versions: 1, version: 1, prefixes: [its] })
  assert.deepEqual(said(), [])
  read(12, { versions: 2, version: 2, prefixes: [its, mine] })
  assert.deepEqual(said(), ["pier is done"])
})
