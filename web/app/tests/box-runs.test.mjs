import assert from "node:assert/strict"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
for (const kind of ["HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLTextAreaElement"]) globalThis[kind] ??= class {}
for (const kind of ["localStorage", "sessionStorage"]) Object.defineProperty(globalThis, kind, { value: { getItem: () => null, setItem() {}, removeItem() {} }, configurable: true })

let vite, CanvasStore, faceOf
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
  ;({ faceOf } = await vite.ssrLoadModule("/src/canvas/RunFace.tsx"))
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
    at++
    store.applyState({ id: "p", name: "p", assets: [{ name: "hero", kind: "image", tool: "a/paint", etag: `e${at}`, versions: 0, prefixes: [], takes: [], making, fields: {} }], queue: [], entities: [], heads: [`${at}`], seq: at })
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

it("says a pause as soon as its dot does, and holds back only what flashes by (cl-1707)", async () => {
  const { viewState } = await vite.ssrLoadModule("/src/canvas/StateDot.tsx")
  const { store, read } = page(() => new Promise(() => {}))
  await read(5)
  const said = (at, stage, completed = 0, total = 0) => {
    const run = { number: 5, project_id: "p", status: "in_progress", machine: "local", progress: { stage, completed, total, bytes_done: 0, bytes_total: 0, at_ms: at } }
    const hero = store.get("hero"), view = { ...hero, asset: { ...hero.asset, standing: "making" }, run }
    const { state, count } = faceOf({ view, run, canceling: false, boxOf: () => undefined, slot: "pause" }, at)
    return [viewState(view), [state, count].filter(Boolean).join(" ")]
  }
  // As one ran on an RTX 4090, in ms.
  said(0, "denoising", 3, 8)
  assert.deepEqual(said(8000, "denoising", 4, 8), ["running", "Denoising, step 4 of 8"])
  assert.deepEqual(said(8150, "paused", 4, 8), ["paused", "Paused, step 4 of 8"])
  assert.deepEqual(said(12360, "denoising", 4, 8), ["running", "Denoising, step 4 of 8"])
  const loading = "loading minimax-h3 + 2 models (61.3GB) on GPU 0"
  assert.equal(said(13000, loading)[1], "Denoising, step 4 of 8")
  assert.match(said(13450, loading)[1], /^Loading/)
})
