import assert from "node:assert/strict"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {}, setTimeout: (go) => setTimeout(go, 0) }
for (const kind of ["HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLTextAreaElement"]) globalThis[kind] ??= class {}
for (const kind of ["localStorage", "sessionStorage"]) Object.defineProperty(globalThis, kind, { value: { getItem: () => null, setItem() {}, removeItem() {} }, configurable: true })

let vite, CanvasStore, notes
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
  notes = await vite.ssrLoadModule("/src/ui/notes.ts")
})
after(() => vite.close())

const told = (reason, more) => ({ field: "prompt", kind: "warn", requested: "", applied: "", reason, source: "handler", ...more })
const RUNS = {
  1: [],
  2: [told("Nearly the same.")],
  3: [told("steps clamped", { kind: "clamp" }), told("a file isn't kept", { source: "runtime" })],
  4: [told("Nearly the same."), told("A side stayed empty.")],
}

/** The boxes `names`, each with take 1 on its way from the run of that number, and what the page says as they land. */
async function said(boxes, meanwhile) {
  notes.clearHistory()
  const client = { run: async ({ run }) => {
    if (run === 9) throw new Error("away")
    meanwhile?.(store)
    return { number: run, adjustments: RUNS[run] }
  } }
  const store = new CanvasStore(client, { add() {} }, "p")
  store.attach(new Proxy({}, { get: () => () => undefined }))
  const names = Object.keys(boxes)
  store.applyCanvas(Object.fromEntries(names.map((name, i) => [name, { x: i * 400, y: 0 }])))
  let seq = 0
  const read = (card) => store.applyState({ id: "p", name: "p", assets: names.map(card), queue: [], entities: [], heads: ["h"], seq: ++seq })
  const box = (name, more) => ({ name, kind: "image", noun: "version", etag: `e${seq}`, versions: 0, version: 0, pinned: false, prefixes: [], takes: [], making: [], fields: {}, ...more })
  read((name) => box(name, { making: [boxes[name]] }))
  const main = { sha256: "f", path: "files/f.png", field: "image" }
  read((name) => box(name, { versions: 1, version: 1, prefixes: [{ number: 1, id: `${name}-1`, run: boxes[name], main, said: RUNS[boxes[name]]?.length === 0 ? undefined : ["whatever its run said"] }] }))
  await new Promise((go) => setTimeout(go, 50))
  return notes.notes.get().map((note) => [note.message, note.remedy])
}

it("says a finished picture with what its tool told the person, and not what's for developers", async () => {
  assert.deepEqual(await said({ plain: 1 }), [["Version 1 of plain is ready", undefined]])
  assert.deepEqual(await said({ look: 2 }), [["Nearly the same. (look, version 1)", undefined]])
  assert.deepEqual(await said({ look: 3 }), [["Version 1 of look is ready", undefined]])
  assert.deepEqual(await said({ "the-woman-on-the-old-bridge": 4 }), [["Nearly the same. (the-woman-on-the-old-bridge, version 1, and 1 more)", "A side stayed empty."]])
  // Its run can't be read now: the picture is said all the same.
  assert.deepEqual(await said({ look: 9 }), [["Version 1 of look is ready", undefined]])
})

it("says those with a remark one by one, and the others that come with them in one line", async () => {
  assert.deepEqual(await said({ a: 1, look: 2, b: 1 }), [["Nearly the same. (look, version 1)", undefined], ["2 renders are ready: a, b", undefined]])
})

it("says nothing of a take that's looked at by the time its run is read", async () => {
  assert.deepEqual(await said({ look: 2 }, (store) => store.focusedName.set("look")), [])
})
