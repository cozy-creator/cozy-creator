import assert from "node:assert/strict"
import { after, before, describe, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }

const prompt = { field: "prompt", type: "prompt", label: "Prompt", takes: ["image", "video", "audio"] }
const flow = (of, keyword, kinds, more) => ({ function: of, makes: "video", gets: "marked", keyword, does: keyword, field: "plate", kinds, ...more })
const EDIT = flow("edit", "Edit", ["video"], { bare: true })
const MOTION = flow("edit", "Motion", ["video"], { beside: ["image", "character"] })
const UPSCALE = flow("upscale", "Upscale", ["video"], { on_take: true, gets: "field", field: "video" })
const RETAKE = flow("retake", "Retake", ["video"], { on_take: true, gets: "field", field: "video" })
const tool = (id, fields, more) => ({ id, package: id.split("/")[0], package_title: "MiniMax H3", function: id.split("/")[1] ?? "", name: "shot", label: "Shot", makes: "video", fields, workflows: [], ...more })
const slot = (field) => ({ field, type: "slot", label: field, required: true, accept: "video" })
const H3 = tool("minimax-h3", [prompt], { workflows: [EDIT, MOTION], router_priority: 100 })
const LTX = tool("ltx-2.5", [prompt], { package_title: "LTX 2.5" })
const SHARP = tool("seedvr2/upscale", [slot("video")], { package_title: "SeedVR2", hidden_in_palette: true, workflows: [UPSCALE] })
const AGAIN = tool("minimax-h3/retake", [slot("video"), { field: "start_s", type: "number", label: "Start", required: true }], { hidden_in_palette: true, workflows: [RETAKE] })

const take = (field = "video") => ({ number: 1, id: "take-1", prefix: "aa", main: { output: field, path: `files/aa.${field}`, sha256: "a".repeat(64), field, width: 1280, height: 720, duration_ms: 8000 } })
const box = (name, more) => ({ id: `id-${name}`, name, kind: "video", etag: "e1", versions: 0, prefixes: [], takes: [], making: [], fields: {}, ...more })

describe("a box's words say what its model does", () => {
  let vite, CanvasStore
  before(async () => {
    const root = fileURLToPath(new URL("..", import.meta.url))
    vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
    ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
  })
  after(() => vite.close())

  const project = (shot) => {
    const queue = []
    const store = new CanvasStore({ patchAsset: async (_project, name) => ({ name, etag: "e2", was: "e1", heads: [], fields: {} }), asset: async () => ({ versions: [] }), putDraft: async () => ({ rev: 1, takes: [] }), history: async () => ({ entries: [], undo: null, redo: null }) }, { add: (action) => queue.push(action), edits: () => [] }, "p")
    store.attach(new Proxy({}, { get: () => () => undefined }))
    store.ports = { ...store.ports, readAgain() {}, onFirstRead() {} }
    store.tools.set(new Map([H3, LTX, SHARP, AGAIN].map((one) => [one.id, one])))
    store.applyCanvas({ shot: { x: 0, y: 0 }, Clip: { x: 500, y: 0 }, Second: { x: 900, y: 0 }, Photo: { x: 0, y: 500 }, last: { x: 500, y: 500 } })
    store.applyState({
      id: "p", name: "p", queue: [], entities: [], heads: ["h1"], seq: 1,
      assets: [box("shot", shot), ...["Clip", "Second", "last"].map((name) => box(name, { prefixes: [take()], versions: 1 })), box("Photo", { kind: "image", prefixes: [take("image")], versions: 1 })],
    })
    return { store, queue, words: () => store.valueOf("shot", "prompt"), tool: () => store.get("shot").asset.tool }
  }
  const of = (text, model = H3) => project({ tool: model.id, fields: { prompt: text } })

  it("a new take of a clip gives it a model, and the clip is the one to change, in one step", () => {
    const { store, words, tool, queue } = project({ prefixes: [take()], versions: 1 })
    assert.ok(store.startsTakes("shot"))
    store.startTake("shot")
    assert.deepEqual([tool(), words(), queue.length], [H3.id, "<edit:self.1>", 1])
    // As the newest video box has another model.
    const other = project({ prefixes: [take()], versions: 1 })
    other.store.get("Second").asset.tool = LTX.id
    other.store.startTake("shot")
    assert.equal(other.tool(), LTX.id)
    assert.ok(!project({ kind: "text" }).store.startsTakes("shot"))
  })

  it("another model leaves the words as they are", () => {
    for (const text of ["<Edit:Clip> in the rain", "a film like <Clip>, but on the moon"]) for (const [from, to] of [[H3, LTX], [LTX, H3]]) {
      const { store, words, tool } = of(text, from)
      store.setTool("shot", to.id)
      assert.deepEqual([tool(), words()], [to.id, text])
    }
  })

  it("clips that are only mentioned are said to be references, and one can be changed itself", () => {
    const taken = (text, model) => of(text, model).store.wordsTakenFor("shot")
    assert.deepEqual(taken("<Clip:0-48> in the rain, as in <Photo>"), { clips: ["Clip"], change: "Edit" })
    assert.deepEqual(taken("<Clip> then <Second>"), { clips: ["Clip", "Second"], change: undefined })
    for (const text of ["a boat", "<Photo> in the rain", "it sails on from <Clip:last>", "<Edit:Clip> in the rain", "<Motion:Clip> <Photo>"]) assert.equal(taken(text), null, text)
    assert.deepEqual(taken("<Clip> in the rain", LTX), { clips: ["Clip"], change: undefined })

    const { store, words, queue } = of("<Clip:0-48> in the rain, as in <Photo>")
    store.changeClip("shot")
    assert.deepEqual([words(), queue.length, store.wordsTakenFor("shot")], ["<Edit:Clip:0-48> in the rain, as in <Photo>", 1, null])
    store.focusedName.set("shot")
    store.undo()
    assert.equal(words(), "<Clip:0-48> in the rain, as in <Photo>")
  })

  it("a box shows the settings of what its words run", async () => {
    const { fieldsOf } = await vite.ssrLoadModule("/src/canvas/controls.ts")
    const field = (name) => ({ field: name, type: "choice", label: name, options: ["a", "b"] })
    const model = { ...H3, fields: [prompt, field("aspect_ratio"), field("edit")] }
    const tools = new Map([model, tool("minimax-h3/generate", [prompt, field("aspect_ratio")]), tool("minimax-h3/edit", [slot("plate"), prompt, field("edit")], { workflows: [EDIT, { ...MOTION, sets: { edit: "b" } }] }), SHARP].map((one) => [one.id, one]))
    const shown = (runs) => fieldsOf(box("shot", { tool: H3.id, runs: runs && { tool: runs } }), tools).map((one) => one.field)
    assert.deepEqual(shown("minimax-h3/generate"), ["prompt", "aspect_ratio"])
    assert.deepEqual(shown("minimax-h3/edit"), ["prompt", "edit"])
    const kind = (keyword) => fieldsOf(box("shot", { tool: H3.id, runs: { tool: "minimax-h3/edit", keyword } }), tools).find((one) => one.field === "edit").default
    assert.deepEqual([kind("Motion"), kind("Edit")], ["b", undefined], "a word's own setting is the one shown")
    assert.deepEqual(shown(SHARP.id), ["prompt"], "its words stay, whatever it runs")
    assert.deepEqual(shown(undefined), ["prompt", "aspect_ratio", "edit"])
  })

  it("an upscale of another package says whose it is", () => {
    const says = (runs, text = "<Upscale:Clip>") => project({ tool: H3.id, fields: { prompt: text }, runs }).store.runsElsewhere("shot")
    assert.deepEqual(says({ tool: SHARP.id, by: "keyword", keyword: "Upscale", on: "Clip" }), { keyword: "Upscale", by: "SeedVR2" })
    assert.deepEqual(says({ tool: "acme/clean/sharpen", by: "keyword", keyword: "Enhance", on: "Clip" }), { keyword: "Enhance", by: "acme/clean" })
    assert.equal(says({ tool: "minimax-h3/edit", by: "keyword", keyword: "Edit", on: "Clip" }, "<Edit:Clip>"), null)
    // Only Calcifer says what runs.
    assert.equal(says(undefined), null)
  })

  it("the model's keywords are offered for what they take, and one that needs more than the file isn't", () => {
    const { store } = of("")
    // Not for the clip called last: <Motion:last> is a frame of a box called Motion.
    assert.deepEqual(store.namesLike("Mo", "shot"), ["Motion:Clip", "Motion:Second"])
    assert.deepEqual(store.namesLike("Motion:S", "shot"), ["Motion:Second"])
    assert.deepEqual(store.namesLike("upscale:", "shot"), ["Upscale:Clip", "Upscale:Second"])
    assert.deepEqual(store.namesLike("Ret", "shot"), [])
    assert.ok(store.namesLike("Cl", "shot").includes("Edit:Clip"))
    assert.deepEqual(of("", LTX).store.namesLike("Mo", "shot"), [])
    assert.ok(!store.namesLike("Pho", "shot").includes("Motion:Photo"))
  })
})
