import assert from "node:assert/strict"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

const storage = () => {
  const kept = new Map()
  return { getItem: (key) => kept.get(key) ?? null, setItem: (key, value) => kept.set(key, value), removeItem: (key) => kept.delete(key) }
}
globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
for (const kind of ["HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLTextAreaElement"]) globalThis[kind] ??= class {}
Object.defineProperty(globalThis, "localStorage", { value: storage(), configurable: true })
Object.defineProperty(globalThis, "sessionStorage", { value: storage(), configurable: true })

let vite, CanvasStore, ApiError, transitionOverlay
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
  ;({ ApiError } = await vite.ssrLoadModule("/src/api/client.ts"))
  ;({ transitionOverlay } = await vite.ssrLoadModule("/src/canvas/state/nodeOverlay.ts"))
})
after(() => vite.close())

const ID = "e1"

/** A page on box `hero` over a Calcifer that knows a row by its id: what's typed goes to its row, or the whole request is refused. */
const page = () => {
  const calcifer = { at: 0, prompt: "p", rows: [["r0", "a fox"], ["r1", "it rains"], ["r2", "the end"]] }
  const [rowsAt, queue, notes] = [new Map(), [], []]
  const heads = () => (rowsAt.set(`h${calcifer.at}`, calcifer.rows.map(([id]) => id)), [`h${calcifer.at}`])
  const fields = () => ({ prompt: calcifer.prompt, shots: calcifer.rows.map(([, prompt]) => ({ prompt, duration: 4 })) })
  const asset = () => ({ name: "hero", kind: "image", tool: "a/paint", etag: `e${calcifer.at}`, versions: 0, prefixes: [], takes: [], making: [], fields: fields() })
  const spliced = (text, splices) => splices.reduce((is, { at, delete: cut, insert }) => is.slice(0, at) + insert + is.slice(at + cut), text)
  const client = {
    patchAsset: async (_project, _name, body) => {
      const next = structuredClone(calcifer)
      for (const [path, splices] of Object.entries(body.typed?.fields ?? {})) {
        const [field, index] = path.split(".")
        if (field === "prompt") { next.prompt = spliced(next.prompt, splices); continue }
        const row = next.rows.find(([id]) => id === rowsAt.get(body.typed.heads[0])[index])
        if (!row) throw new ApiError(409, { kind: "conflict", code: "words_moved", message: `The row that ${path} was in is gone.` })
        row[1] = spliced(row[1], splices)
      }
      if (body.fields.shots) next.rows = body.fields.shots.map(({ prompt }, at) => next.rows.find(([, held]) => held === prompt) ?? [`n${calcifer.at}-${at}`, prompt])
      Object.assign(calcifer, next, { at: calcifer.at + 1 })
      return { name: "hero", etag: `e${calcifer.at}`, heads: heads(), fields: fields() }
    },
  }
  const store = new CanvasStore(client, { add: (action) => queue.push(action) }, "p")
  store.note = (text, error) => notes.push(error?.body?.code ?? text)
  store.ports = { ...store.ports, readAgain() {}, readWhole() {}, onFirstRead() {} }
  const first = asset()
  store.commitRecord({ id: ID, localName: "hero", serverName: "hero", asset: first, serverAsset: first, overlay: { kind: "idle" }, pose: { kind: "synced", card: { x: 0, y: 0 } }, render: { kind: "quiet", takes: [], suppressedTakes: new Set() }, ui: { hereWords: true } })
  store.state = { heads: heads(), assets: [first] }
  let seq = 1e9
  const hear = () => {
    const prev = store.getById(ID)
    const now = prev.serverAsset.etag === `e${calcifer.at}` ? prev.serverAsset : asset()
    store.state = { heads: heads(), assets: [now] }
    const { overlay, effects } = transitionOverlay(ID, prev.overlay, { type: "server_snapshot", present: true, asset: now, prevAssetEtag: prev.serverAsset.etag, snapshotSeq: ++seq, rowSeq: seq })
    store.commitRecord({ ...prev, overlay, serverAsset: now, asset: now })
    for (const { type, asset, mine, runTypedOver } of effects) {
      if (type === "reconcile_asset") store.applyReconciledAsset(ID, prev, asset, mine, runTypedOver, { began: seq, queued: new Set(), noRoom: new Map(), noGpu: new Map(), warnings: new Map() })
    }
  }
  const answer = async () => {
    for (let action; (action = queue.shift()); await new Promise((done) => setImmediate(done))) {
      try { action.done(await action.send(true, { action: "k" })) } catch (error) {
        if (!(error instanceof ApiError)) throw error
        action.refused(error)
      }
    }
  }
  const type = (field, value) => { store.setDraft("hero", field, value); void store.save("hero") }
  const typeRow = (at, prompt) => type("shots", store.valueOf("hero", "shots").map((row, i) => (i === at ? { ...row, prompt } : row)))
  return { store, calcifer, notes, hear, answer, type, typeRow }
}

for (const gone of [1, 2]) {
  for (const first of ["the news", "the refusal"]) {
    it(`saves what's typed after row ${gone + 1} was removed under an edit, ${first} first`, async () => {
      const { store, calcifer, notes, hear, answer, type, typeRow } = page()
      typeRow(gone, "typed")
      calcifer.rows.splice(gone, 1)
      calcifer.at++
      if (first === "the news") hear()
      await answer()
      if (first === "the refusal") hear()
      assert.deepEqual(notes, ["words_moved"])
      assert.equal(store.valueOf("hero", "shots")[gone].prompt, "typed")
      type("prompt", "p, and more")
      await answer()
      hear()
      typeRow(0, "a fox, fast")
      await answer()
      const rows = ["a fox, fast", "it rains", "the end"].with(gone, "typed")
      assert.deepEqual([calcifer.prompt, calcifer.rows.map(([, prompt]) => prompt), notes], ["p, and more", rows, ["words_moved"]])
    })
  }
}
