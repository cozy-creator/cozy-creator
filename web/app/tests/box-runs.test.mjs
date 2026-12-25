import assert from "node:assert/strict"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
for (const kind of ["HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLTextAreaElement"]) globalThis[kind] ??= class {}
for (const kind of ["localStorage", "sessionStorage"]) Object.defineProperty(globalThis, kind, { value: { getItem: () => null, setItem() {}, removeItem() {} }, configurable: true })

let vite, CanvasStore, faceOf, nextProjectOrder
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
  ;({ faceOf } = await vite.ssrLoadModule("/src/canvas/RunFace.tsx"))
  ;({ nextProjectOrder } = await vite.ssrLoadModule("/src/api/projectOrder.ts"))
})
after(() => vite.close())

/** A page with one box, `hero`: `read` is the project as Calcifer says it, with the runs that make its next versions, and `asked` the runs asked for. */
const page = (answer) => {
  const asked = []
  const store = new CanvasStore({ run: ({ run }) => { asked.push(run); return answer(run) } }, { add() {} }, "p")
  store.attach(new Proxy({}, { get: () => () => undefined }))
  store.applyCanvas({ hero: { x: 0, y: 0 } })
  let at = 0
  const read = async (...making) => {
    const began = nextProjectOrder()
    at++
    store.applyState({ id: "p", name: "p", assets: [{ name: "hero", kind: "image", tool: "a/paint", etag: `e${at}`, versions: 0, prefixes: [], takes: [], making, fields: {} }], queue: [], entities: [], heads: [`${at}`], began, wholeBegan: began })
    await new Promise((done) => setImmediate(done))
  }
  return { store, asked, read }
}

it("asks for a box's run as the page loads, and again after a read that failed", async () => {
  const { asked, read } = page(() => Promise.reject(new TypeError("Failed to fetch")))
  await read(5)
  assert.deepEqual(asked, [5])
  await read(5)
  assert.deepEqual(asked, [5, 5])
})

it("follows a box's next run once the first has ended", async () => {
  const { store, read } = page(async (number) => ({ number, project_id: "p", status: "in_progress", machine: `box${number}` }))
  await read(5, 6)
  assert.equal(store.get("hero").run.machine, "box5")
  await read(6)
  assert.equal(store.get("hero").run.machine, "box6")
})

it("follows a box's next run though the first was never read", async () => {
  const { store, read } = page((number) => number === 5 ? Promise.reject(new TypeError("Failed to fetch")) : Promise.resolve({ number, project_id: "p", status: "in_progress", machine: `box${number}` }))
  await read(5, 6)
  await read(6)
  assert.equal(store.get("hero").run?.machine, "box6")
})

it("says nothing of a machine before the run is read, canceling it too", async () => {
  const { store, read } = page(() => new Promise(() => {}))
  await read(5)
  const said = (canceling) => { const { machine, state } = faceOf({ view: store.get("hero"), canceling, boxOf: () => undefined }); return [machine, state] }
  assert.deepEqual([said(false), said(true)], [["", ""], ["", "Canceling…"]])
})
