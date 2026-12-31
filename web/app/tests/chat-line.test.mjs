import assert from "node:assert/strict"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
for (const kind of ["HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLTextAreaElement"]) globalThis[kind] ??= class {}
for (const kind of ["localStorage", "sessionStorage"]) Object.defineProperty(globalThis, kind, { value: { getItem: () => null, setItem() {}, removeItem() {} }, configurable: true })

let vite, CanvasStore, ApiError, chat
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
  ;({ ApiError } = await vite.ssrLoadModule("/src/api/client.ts"))
  chat = await vite.ssrLoadModule("/src/canvas/chat.ts")
})
after(() => vite.close())

const turn = (id, after) => ({ id, after, number: 1, asked: { text: id }, answer: "" })
const waits = (take, after, more) => ({ take, text: take, after, ...more })
const box = (asset, ui = {}) => ({ asset: { prefixes: [], takes: [], messages: [], ...asset }, ui: { chat: ui }, render: { kind: "quiet" } })

it("shows each message in its own conversation, and one whose answer is gone wherever one looks", () => {
  const here = [turn("a"), turn("b", "a")], there = [turn("x")]
  const line = [waits("one", "b"), waits("two", "one"), waits("other", "x"), waits("behind", "other"), waits("orphan", "gone"), waits("first", undefined)]
  const shown = (said) => chat.lineOf(box({ messages: line }), [...here, ...there], said).map(({ take }) => take)
  assert.deepEqual(shown(here), ["one", "two", "orphan", "first"])
  assert.deepEqual(shown(there), ["other", "behind", "orphan", "first"])
  assert.deepEqual(shown([]), ["orphan", "first"])
})

it("shows what waits for its person beside the answer asked anew, too", () => {
  const all = [turn("a"), turn("b", "a"), turn("c", "a"), turn("x")]
  const shown = (held, after, ...said) => chat.lineOf(box({ messages: [waits("m", after, { held }), waits("n", "m")] }), all, said).map(({ take }) => take)
  assert.deepEqual(shown(true, "b", all[0], all[2]), ["m", "n"])
  assert.deepEqual(shown(false, "b", all[0], all[2]), [])
  // Another conversation answers another question.
  assert.deepEqual(shown(true, "a", all[3]), [])
  assert.deepEqual(shown(true, "a", { ...turn("y"), asked: { text: "a" } }), ["m", "n"])
})

it("lets a message that waits for its person hold up only those behind it", () => {
  const moving = (...line) => chat.moving(line).map(({ take }) => take)
  assert.deepEqual(moving(waits("a", "x"), waits("b", "a")), ["a", "b"])
  assert.deepEqual(moving(waits("a", "x", { held: true }), waits("b", "a"), waits("c", "b"), waits("d", "y"), waits("e", "d")), ["d", "e"])
})

it("goes by what Calcifer has once it says so, and by this page's own until then", () => {
  const ui = { line: [waits("new", "a"), waits("told", "a"), waits("asked", "a")], back: ["gone", "taken"], sent: [{ take: "landed" }, { take: "going" }] }
  const view = box({ messages: [waits("told", "a"), waits("taken", "a")], prefixes: [{ id: "landed" }], takes: [{ id: "asked" }] }, ui)
  const heard = chat.heardOf(view, ui)
  assert.deepEqual([heard.line.map(({ take }) => take), heard.back, heard.sent.map(({ take }) => take)], [["new"], ["taken"], ["going"]])
  assert.equal(chat.heardOf(view, heard), heard)
  assert.deepEqual(chat.lineOf(view, [turn("a")], [turn("a")]).map(({ take }) => take), ["told", "new"])
})

it("puts a message that Calcifer refuses back where it was written, before what's been typed since", async () => {
  const queue = [], notes = []
  const sent = []
  const client = { lineUp: async (_project, _name, said) => { sent.push(said.on); throw new ApiError(422, { kind: "validation", code: "chat_empty", message: "No." }) } }
  const store = new CanvasStore(client, { add: (action) => queue.push(action), giveUp: () => false }, "p")
  store.attach(new Proxy({}, { get: () => () => undefined }))
  store.ports = { ...store.ports, readAgain() {}, onFirstRead() {}, machines: () => ["chosen"] }
  store.here = (said) => notes.push(said)
  const field = { field: "prompt", type: "prompt", role: "prompt" }
  store.addTools([{ id: "a/chat", package: "a", function: "chat", makes: "text", fields: [field, { field: "messages", type: "json", role: "chat_history" }] }])
  store.applyCanvas({ chat: { x: 0, y: 0 } })
  store.applyState({ id: "p", name: "p", assets: [{ name: "chat", kind: "text", tool: "a/chat", etag: "e", versions: 0, prefixes: [], takes: [], making: [], fields: {} }], queue: [], entities: [], heads: ["h"], seq: 1 })
  store.lineUp("chat", "and then?", "a", [[4, 8]])
  assert.deepEqual(store.get("chat").ui.chat.line.map(({ text }) => text), ["and then?"])
  store.setDraft("chat", "prompt", "half a thought")
  store.patchUi("chat", { chat: { ...store.get("chat").ui.chat, pasted: [[0, 4]] } })
  const action = queue.find((one) => one.uses?.length === 2)
  await action.send(new AbortController().signal, "k", () => {}).then(assert.fail, (error) => action.refused(error))
  assert.deepEqual([store.get("chat").ui.chat.line, store.valueOf("chat", "prompt"), notes], [[], "and then?\n\nhalf a thought", ["Couldn't send that to chat"]])
  // The project's machine is a preference, which Calcifer reads itself: only one a person picks is named.
  assert.deepEqual(sent, [[]])
  // What was pasted into either still is.
  assert.deepEqual(store.get("chat").ui.chat.pasted, [[4, 8], [11, 15]])
})

it("sends a message without an answer once more with the same parts pasted, and gives it back so when it's refused", async () => {
  const queue = [], sent = []
  const client = { tellAssistant: async (_project, said) => { sent.push(said); throw new ApiError(422, { kind: "validation", code: "chat_empty", message: "No." }) } }
  const store = new CanvasStore(client, { add: (action) => queue.push(action), giveUp: () => false }, "p")
  store.attach(new Proxy({}, { get: () => () => undefined }))
  store.here = () => {}
  // As Calcifer counts, `<Pier>` is one.
  const text = "<Pier> says: do it", asked = { text, pasted: [[8, 13]], at: { box: "b1", take: null, selected: [] } }
  await store.tellAgain({ id: "a", number: 1, asked, failure: { message: "Gone." } })
  await queue[0].send("k", "a").then(assert.fail, (error) => queue[0].refused(error))
  assert.deepEqual([sent[0].text, sent[0].pasted, sent[0].at.box, store.telling.get()], [text, [[8, 13]], "b1", []])
  const { text: back, pasted } = store.toAssistant.get()
  assert.deepEqual([back, pasted.map(([from, to]) => back.slice(from, to))], [text, ["do it"]])
})
