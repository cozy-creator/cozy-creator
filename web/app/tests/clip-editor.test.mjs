import assert from "node:assert/strict"
import { after, before, describe, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }

const prompt = { field: "prompt", type: "prompt", label: "Prompt", takes: ["image", "video", "audio"] }
const tool = (id, label, fields, more) => ({ id, package: id.slice(0, id.lastIndexOf("/")), package_title: "MiniMax H3", function: id.split("/").at(-1), name: "shot", label, makes: "video", fields, ...more })
const MAKES = tool("_/minimax-h3/generate", "MiniMax H3", [prompt, { field: "duration_s", type: "number", label: "Duration", hidden: true }])
const EDITS = tool("_/minimax-h3/edit", "MiniMax H3 Edit", [
  { field: "plate", type: "slot", label: "Plate", required: true, accept: "video" }, prompt, { field: "duration_s", type: "number", label: "Duration", hidden: true, min: 5, max: 15 },
])
const UPSCALES = tool("_/minimax-h3/upscale", "Upscale", [{ field: "video", type: "slot", label: "Video", required: true, accept: "video" }, prompt])
const OTHER = tool("_/ltx-2.5/generate", "LTX 2.5", [prompt], { package_title: "LTX 2.5" })
const WORDS = tool("_/words/generate", "Words", [{ ...prompt, takes: [] }], { package_title: "Words" })

const take = (seconds, field = "video") => ({
  number: 1, id: "take-1", prefix: "aa", main: { output: field, path: `files/aa.${field}`, sha256: "a".repeat(64), field, width: 1280, height: 720, duration_ms: seconds * 1000 },
})
const box = (name, more) => ({ id: `id-${name}`, name, kind: "video", etag: "e1", versions: 0, prefixes: [], takes: [], making: [], fields: {}, ...more })

describe("a clip stays the one to change (cl-1887)", () => {
  let vite, CanvasStore, notes, chose
  before(async () => {
    const root = fileURLToPath(new URL("..", import.meta.url))
    vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
    ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
    ;({ notes } = await vite.ssrLoadModule("/src/ui/notes.ts"))
    ;({ chose } = await vite.ssrLoadModule("/src/canvas/triggers.ts"))
  })
  after(() => vite.close())

  /** A project of a clip of `seconds`, a picture, and `shot`; what `shot` sends as its tool changes. */
  const project = (shot, seconds = 8) => {
    const queue = []
    const client = { patchAsset: async (_project, name, body) => (sent.push({ name, ...structuredClone(body) }), { name, etag: "e2", was: "e1", heads: [], fields: {} }), history: async () => ({ entries: [], undo: null, redo: null }) }
    const sent = []
    const store = new CanvasStore(client, { add: (action) => queue.push(action), edits: () => [] }, "p")
    store.attach(new Proxy({}, { get: () => () => undefined }))
    store.ports = { ...store.ports, readAgain() {}, onFirstRead() {} }
    store.tools.set(new Map([MAKES, EDITS, UPSCALES, OTHER, WORDS].map((one) => [one.id, one])))
    store.applyCanvas({ shot: { x: 0, y: 0 }, Clip: { x: 500, y: 0 }, Second: { x: 900, y: 0 }, Photo: { x: 0, y: 500 } })
    store.applyState({
      id: "p", name: "p", queue: [], entities: [], heads: ["h1"], seq: 1,
      assets: [box("shot", shot), box("Clip", { prefixes: [take(seconds)], versions: 1 }), box("Second", { prefixes: [take(4)], versions: 1 }), box("Photo", { kind: "image", prefixes: [take(0, "image")], versions: 1 })],
    })
    const changed = async () => {
      assert.equal(queue.length, 1, "one step")
      const action = queue.shift()
      await action.send("shot", { once: "k", action: "a", edit: action.edit })
      return sent.at(-1)
    }
    return { store, queue, changed, words: () => store.valueOf("shot", "prompt"), tool: () => store.get("shot").asset.tool }
  }

  it("the tool that makes a new video, put on a clip, is the one that changes it, and a click makes a new video after all", async () => {
    const { store, changed, words, tool } = project({ prefixes: [take(8)], versions: 1 })
    store.putTool("shot", MAKES)
    assert.equal(tool(), EDITS.id)
    // Calcifer writes the same as the page shows (`with_tool`).
    assert.deepEqual([(await changed()).tool, store.valueOf("shot", "plate")], [EDITS.id, "<self.1>"])
    const said = notes.get().at(-1)
    assert.equal(said.message, "This changes your clip, so it's MiniMax H3 Edit")
    assert.deepEqual([said.action.label, said.other.label], ["Undo", "Make a new video from it"])

    said.other.run()
    assert.equal(tool(), MAKES.id)
    assert.equal(words(), "<self.1>")
    const again = await changed()
    assert.deepEqual([again.tool, again.fields.prompt, again.fields.plate], [MAKES.id, "<self.1>", null])
    const back = notes.get().at(-1)
    assert.deepEqual([back.message, back.action.label], ["shot now uses MiniMax H3", "Undo"])
  })

  it("the one clip the words mention is the one to change, trim and all, in one step", async () => {
    const { store, changed, words, queue } = project({ tool: MAKES.id, fields: { prompt: "<Clip:0-48> with a blue coat, as in <Photo>" } })
    store.setTool("shot", EDITS.id)
    assert.equal(words(), "<Edit:Clip:0-48> with a blue coat, as in <Photo>")
    assert.equal((await changed()).fields.prompt, words())
    store.focusedName.set("shot")
    store.undo()
    assert.deepEqual([store.get("shot").asset.tool, words(), queue.length], [MAKES.id, "<Clip:0-48> with a blue coat, as in <Photo>", 1])
  })

  it("dropped on the box it does the same; of two clips none is guessed; back, the mark goes", () => {
    const dropped = project({ tool: MAKES.id, fields: { prompt: "<Clip> in the rain" } })
    dropped.store.putTool("shot", EDITS)
    assert.equal(dropped.words(), "<Edit:Clip> in the rain")
    const two = project({ tool: MAKES.id, fields: { prompt: "<Clip> then <Second>" } })
    two.store.setTool("shot", EDITS.id)
    assert.equal(two.words(), "<Clip> then <Second>")
    const back = project({ tool: EDITS.id, fields: { prompt: "<Edit:Clip> in the rain" } })
    back.store.setTool("shot", MAKES.id)
    assert.deepEqual([back.tool(), back.words()], [MAKES.id, "<Clip> in the rain"])
  })

  it("words that mark a clip to change bring the tool that does it", () => {
    const { store, tool, words } = project({ tool: OTHER.id, fields: { prompt: "<Edit:Clip> in the rain" } })
    store.setTool("shot", MAKES.id)
    assert.deepEqual([tool(), words()], [EDITS.id, "<Edit:Clip> in the rain"])
  })

  it("the line under a box names it only where one clip is mentioned and nothing goes on from a take", () => {
    const line = (shot, seconds) => {
      const said = project(shot, seconds).store.clipEditorOf("shot")
      return said && { tool: said.tool.id, first: said.first }
    }
    const with_ = (prompt, more) => ({ tool: MAKES.id, fields: { prompt, ...more } })
    assert.deepEqual(line(with_("<Clip> in the rain")), { tool: EDITS.id, first: undefined })
    assert.deepEqual(line(with_("<Edit:Clip> in the rain")), { tool: EDITS.id, first: undefined })
    assert.deepEqual(line(with_("<Clip> in the rain"), 40), { tool: EDITS.id, first: 15 })
    assert.deepEqual(line(with_("<Clip:0-48> in the rain"), 40), { tool: EDITS.id, first: undefined })
    assert.equal(line(with_("a boat")), null)
    assert.equal(line(with_("<Photo> in the rain")), null)
    assert.equal(line(with_("<Clip> then <Second>")), null)
    assert.equal(line({ tool: UPSCALES.id, fields: { prompt: "<Clip>" } }), null)
    assert.equal(line({ tool: OTHER.id, fields: { prompt: "<Clip>" } }), null)
    assert.equal(line({ tool: EDITS.id, fields: { prompt: "<Edit:Clip>" } }), null)
  })

  it("what the box loses is said in the same note", () => {
    for (const pick of ["putTool", "setTool"]) {
      const { store, tool } = project({ tool: OTHER.id, fields: { prompt: "<Edit:Clip> in the rain", lora: [{ ref: "a/film-grain@1.0.0" }] } })
      store[pick]("shot", pick === "putTool" ? MAKES : MAKES.id)
      const said = notes.get().at(-1)
      assert.deepEqual([tool(), said.message], [EDITS.id, "It's MiniMax H3 Edit now, without the LoRA film-grain: this changes your clip"], pick)
      assert.deepEqual([said.action.label, said.other.label], ["Undo", "Make a new video from it"])
    }
  })

  it("the note goes once the box changes again, and an old one's click does nothing", () => {
    const { store, queue, tool } = project({ prefixes: [take(8)], versions: 1 })
    store.putTool("shot", MAKES)
    const said = notes.get().at(-1)
    store.putOn("shot", { prompt: "in the rain" })
    assert.ok(!notes.get().some((note) => note.id === said.id))
    store.setTool("shot", MAKES.id)
    const [steps, last] = [queue.length, notes.get().at(-1)?.id]
    said.other.run()
    assert.deepEqual([tool(), queue.length, notes.get().at(-1)?.id], [MAKES.id, steps, last])
  })

  it("the clip goes before the words only where they take one", () => {
    const edited = { tool: EDITS.id, prefixes: [take(8)], versions: 1, fields: { plate: "<self.1>", prompt: "make it rain" } }
    for (const [to, says] of [[OTHER, "<self.1> make it rain"], [WORDS, "make it rain"]]) for (const pick of ["putTool", "setTool"]) {
      const { store, words, tool } = project(edited)
      store[pick]("shot", pick === "putTool" ? to : to.id)
      assert.deepEqual([tool(), words()], [to.id, says], pick)
    }
  })

  describe("the word a tool's LoRA brings into the prompt", () => {
    const lora = [{ slot: "vfx_edit", model: "a/vfx-edit@1.0.0" }]
    const edits = () => {
      const held = project({ tool: MAKES.id, fields: { prompt: "<Clip> with a blue coat" }, chosen: lora })
      held.store.modelDetail = async () => ({ kind: "lora", triggers: ["vfx_edit:"] })
      held.store.focusedName.set("shot")
      held.store.setTool("shot", EDITS.id)
      /** The first read that has the tool, as `applyReconciledAsset` tells it. */
      const read = async () => {
        chose(held.store, "shot", [], lora, true, held.store.putBy(held.store.idOf("shot"), EDITS.id))
        await new Promise((done) => setTimeout(done, 20))
      }
      return { ...held, read }
    }

    it("is one step with the change of the tool", async () => {
      const { store, words, tool, read } = edits()
      await read()
      assert.equal(words(), "<Edit:Clip> with a blue coat, vfx_edit:")
      store.undo()
      assert.deepEqual([tool(), words()], [MAKES.id, "<Clip> with a blue coat"])
    })

    it("is a step of its own once something was typed since, saved or not", async () => {
      for (const saved of [true, false]) {
        const { store, queue, words, tool, read } = edits()
        const scope = store.nodeScopeFor("shot")
        const put = queue[0].edit
        store.setDraft("shot", "prompt", "<Edit:Clip> with a red coat")
        if (saved) void store.save("shot")
        const typed = saved && store.history.nextUndo(scope).target.edit
        await read()
        assert.equal(words(), "<Edit:Clip> with a red coat, vfx_edit:")
        const steps = []
        for (let i = 0; i < 3; i++) {
          steps.push(store.history.nextUndo(scope).target.edit)
          store.undo()
        }
        // The word, what was typed, the tool: each its own.
        assert.equal(new Set(steps).size, 3, String(saved))
        assert.equal(steps[2], put)
        if (saved) assert.equal(steps[1], typed)
        assert.deepEqual([tool(), words(), store.history.nextUndo(scope)], [MAKES.id, "<Clip> with a blue coat", undefined])
      }
    })
  })

  it("a box with shots of its own never becomes the one that changes a clip by itself", () => {
    const video_timeline = { version: 2, fps: { num: 24, den: 1 }, frames: 120, shots: [{ id: "s1", frames: 120, prompt: "Fog" }], clips: [{ id: "c1", shot_id: "s1", track: "V1", at: 0, in: 0, out: 120 }] }
    for (const shot of [
      { prefixes: [take(8)], versions: 1, fields: { video_timeline } },
      { tool: "cozy/auto", fields: { prompt: "<Edit:Clip> in the rain", video_timeline } },
    ]) for (const pick of ["putTool", "setTool"]) {
      const { store, tool } = project(shot)
      store[pick]("shot", pick === "putTool" ? MAKES : MAKES.id)
      assert.equal(tool(), MAKES.id, pick)
      assert.deepEqual(store.valueOf("shot", "video_timeline"), video_timeline, pick)
      assert.equal(store.clipEditorOf("shot"), null)
    }
  })

  it("no clip is offered to change with a tool that doesn't", () => {
    const offered = (id, typed) => project({ tool: id, fields: { prompt: "" } }).store.namesLike(typed, "shot").filter((name) => name.startsWith("Edit:"))
    assert.deepEqual(offered(MAKES.id, "Edit:"), ["Edit:Photo"])
    assert.ok(offered(EDITS.id, "Edit:").includes("Edit:Clip"))
    assert.ok(!offered(MAKES.id, "edi").some((name) => /Clip|Second|self/.test(name)))
  })
})
