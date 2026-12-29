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

describe("a clip gets the tool that changes it, and stays the one to change", () => {
  let vite, CanvasStore, notes
  before(async () => {
    const root = fileURLToPath(new URL("..", import.meta.url))
    vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
    ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
    ;({ notes } = await vite.ssrLoadModule("/src/ui/notes.ts"))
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

  const clip = { prefixes: [take(8)], versions: 1 }

  it("a tool that makes new videos, put on a clip, is followed by the one that changes it, and one Undo gives back the one picked", () => {
    const { store, queue, words, tool } = project(clip)
    store.putTool("shot", MAKES)
    assert.deepEqual([tool(), words()], [EDITS.id, "<Edit:self.1>"])
    const said = notes.get().at(-1)
    assert.deepEqual([said.message, said.action.label], ["This changes your clip, so it's MiniMax H3 Edit", "Undo"])
    assert.ok(!notes.get().some((note) => note.message.startsWith("shot now uses")), "said once")
    assert.equal(queue.length, 2)

    said.action.run()
    // Marked to change it would come back as it is.
    assert.deepEqual([tool(), words()], [MAKES.id, "<self.1>"])
    store.focusedName.set("shot")
    store.undo()
    assert.deepEqual([tool() ?? null, words() ?? null], [null, null])
  })

  it("Calcifer is sent the words of the tool picked, or it would mark the clip", async () => {
    const { store, queue } = project(clip)
    store.putTool("shot", MAKES)
    const sent = []
    store.client.patchAsset = async (_project, name, body) => (sent.push(structuredClone(body)), { name, etag: "e2", was: "e1", heads: [], fields: {} })
    for (const action of queue.splice(0)) await action.send("shot", { once: action.edit, action: "a", edit: action.edit })
    assert.deepEqual(sent.map((body) => [body.tool, body.fields.prompt]), [[MAKES.id, "<self.1>"], [EDITS.id, "<Edit:self.1>"]])
  })

  it("words that a tool left there: another clip in them switches nothing, and no clip stays marked on the tool that makes new videos", () => {
    for (const [left, first, editor] of [
      ["a film like <Clip>, but on the moon", "<self.1> a film like <Clip>, but on the moon"],
      ["<Edit:Clip> in the rain", "<self.1> <Clip> in the rain"],
      ["<Edit:self.1> make it winter", "<self.1> make it winter", "<Edit:self.1> make it winter"],
      ["<Edit:self.1:0-48> make it winter", "<self.1:0-48> make it winter", "<Edit:self.1:0-48> make it winter"],
      ["the boat sails on from <self.1:last>", "<self.1> the boat sails on from <self.1:last>", "<Edit:self.1> the boat sails on from <self.1:last>"],
      ["make it winter, as in <Photo>", "<self.1> make it winter, as in <Photo>", "<Edit:self.1> make it winter, as in <Photo>"],
    ]) {
      const { store, tool, words, queue } = project({ ...clip, fields: { prompt: left } })
      store.putTool("shot", MAKES)
      assert.deepEqual([tool(), words(), queue.length], [editor ? EDITS.id : MAKES.id, editor ?? first, editor ? 2 : 1], left)
      if (editor) notes.get().at(-1).action.run()
      assert.deepEqual([tool(), words()], [MAKES.id, first], left)
    }
  })

  it("a clip that's mentioned already isn't put before the words once more, by a package without an editor either", () => {
    for (const left of ["<Edit:self.1> make it winter", "<Edit:self.1:0-48> make it winter", "<self.1:0-48> make it winter"]) {
      const { store, words } = project({ ...clip, fields: { prompt: left } })
      store.putTool("shot", OTHER)
      assert.equal(words(), left)
    }
  })

  it("a step that Calcifer refuses takes its note with it", () => {
    const { store, queue } = project(clip)
    store.putTool("shot", MAKES)
    const said = notes.get().at(-1).id
    queue[1].refused({ code: "disk_failed", message: "no" })
    assert.ok(!notes.get().some((note) => note.id === said && note.action))
  })

  it("a longer clip says how much of it is edited", () => {
    const { store } = project({ prefixes: [take(40)], versions: 1 })
    store.putTool("shot", MAKES)
    assert.equal(notes.get().at(-1).message, "MiniMax H3 Edit changes your clip's first 15 s")
  })

  it("a tool that somebody picks on a box that has one stays, whatever its words mark", () => {
    for (const from of [OTHER, EDITS]) for (const prompt of ["<Edit:Clip> in the rain", "a film like <Clip>, but on the moon"]) for (const pick of ["putTool", "setTool"]) {
      const { store, tool, words, queue } = project({ tool: from.id, fields: { prompt } })
      store[pick]("shot", pick === "putTool" ? MAKES : MAKES.id)
      assert.deepEqual([tool(), words(), queue.length], [MAKES.id, prompt.replace("Edit:", ""), 1], `${pick} from ${from.id}`)
    }
  })

  it("Edit itself, put on a clip or anywhere else, is one step", () => {
    const { store, tool, queue } = project(clip)
    store.putTool("shot", EDITS)
    assert.deepEqual([tool(), store.valueOf("shot", "plate"), queue.length], [EDITS.id, "<self.1>", 1])
    const other = project(clip)
    other.store.putTool("shot", OTHER)
    assert.deepEqual([other.tool(), other.words(), other.queue.length], [OTHER.id, "<edit:self.1>", 1], "a package without one marks it as before")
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
    for (const frame of ["<Clip:last>", "<Clip:7.2s>"]) {
      assert.equal(line(with_(`the boat sails on from ${frame}`)), null, "one frame is a picture")
      const { store, words } = project(with_(`the boat sails on from ${frame}`))
      store.setTool("shot", EDITS.id)
      assert.equal(words(), `the boat sails on from ${frame}`)
    }
    assert.equal(line(with_("<Clip> then <Second>")), null)
    assert.equal(line({ tool: UPSCALES.id, fields: { prompt: "<Clip>" } }), null)
    assert.equal(line({ tool: OTHER.id, fields: { prompt: "<Clip>" } }), null)
    assert.equal(line({ tool: EDITS.id, fields: { prompt: "<Edit:Clip>" } }), null)
  })

  it("the clip goes before the words only where they take one", () => {
    const edited = { tool: EDITS.id, prefixes: [take(8)], versions: 1, fields: { plate: "<self.1>", prompt: "make it rain" } }
    for (const [to, says] of [[OTHER, "<self.1> make it rain"], [WORDS, "make it rain"]]) for (const pick of ["putTool", "setTool"]) {
      const { store, words, tool } = project(edited)
      store[pick]("shot", pick === "putTool" ? to : to.id)
      assert.deepEqual([tool(), words()], [to.id, says], pick)
    }
  })

  it("a box with shots of its own keeps the tool that's put on it", () => {
    const video_timeline = { version: 2, fps: { num: 24, den: 1 }, frames: 120, shots: [{ id: "s1", frames: 120, prompt: "Fog" }], clips: [{ id: "c1", shot_id: "s1", track: "V1", at: 0, in: 0, out: 120 }] }
    const { store, tool, queue } = project({ ...clip, fields: { video_timeline } })
    store.putTool("shot", MAKES)
    assert.deepEqual([tool(), queue.length, store.clipEditorOf("shot")], [MAKES.id, 1, null])
    assert.deepEqual(store.valueOf("shot", "video_timeline"), video_timeline)
  })
})
