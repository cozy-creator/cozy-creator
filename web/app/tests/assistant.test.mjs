import assert from "node:assert/strict"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
globalThis.matchMedia = () => ({ matches: false })
for (const kind of ["HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLTextAreaElement"]) globalThis[kind] ??= class {}
for (const kind of ["localStorage", "sessionStorage"]) Object.defineProperty(globalThis, kind, { value: { getItem: () => null, setItem() {}, removeItem() {} }, configurable: true })

let vite, shownFor, assistant
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  assistant = await vite.ssrLoadModule("/src/canvas/assistant.ts")
  ;({ shownFor } = assistant)
})
after(() => vite.close())

// Every call has the same id, as a model gives them in each of its answers.
const call = (name, ...made) => ({ id: "call_1", name, arguments: "", own: true, made: made.map(([box, ...takes]) => ({ box, name: box, takes })) })
const card = { x: 16, y: 112, w: 372, h: 520 }
const cards = (calls) => calls.map((call) => shownFor(calls).get(call).map(({ box, take }) => (take ? `${box} ${take}` : box)))

it("shows a box that was written and then rendered once, as its take", () => {
  assert.deepEqual(cards([call("write", ["ferry"], ["nets"]), call("render", ["ferry", "t1", "t2"])]), [["nets"], ["ferry t1", "ferry t2"]])
  assert.deepEqual(cards([call("write", ["ferry"]), call("render", ["ferry", "t1"]), call("look")]), [[], ["ferry t1"], []])
  // Every take stays, and what's written after it is the next draft.
  assert.deepEqual(cards([call("render", ["ferry", "t1"]), call("write", ["ferry"]), call("write", ["nets"])]), [["ferry t1"], ["ferry"], ["nets"]])
})

it("places the first box where it can be seen", async () => {
  const { homesFor } = await vite.ssrLoadModule("/src/canvas/homes.ts")
  const on = { x: 400, y: 80, w: 760, h: 800 }
  const at = homesFor(["Ferry"], new Map(), () => ({ w: 300, h: 300 }), () => [], on).get("Ferry")
  assert.ok(at.x >= on.x && at.y >= on.y && at.x + 300 <= on.x + on.w && at.y + 300 <= on.y + on.h, JSON.stringify(at))
})

const does = (name, args, more) => ({ id: `${name} ${JSON.stringify(args)}`, name, arguments: JSON.stringify(args), own: true, did: "Done", ...more })

it("says what the assistant did, and what it was to do and in the end didn't", () => {
  const said = (...calls) => assistant.whatItDid(calls)
  const changed = does("write_box", { name: "Ferry" }, { did: "Changed Ferry: prompt" })
  const wrong = does("write_box", { name: "Ferry" }, { failed: true, did: "Couldn't change Ferry" })
  assert.deepEqual(said(does("read_box", { name: "Ferry" }), does("read_box", { name: "Nets" }, { failed: true })), [])
  assert.deepEqual(said(wrong, does("read_box", { name: "Ferry" }), changed), ["Changed Ferry: prompt"])
  assert.deepEqual(said(changed, wrong), ["Changed Ferry: prompt", "Couldn't change Ferry"])
  assert.deepEqual(said(wrong, does("write_box", { name: "Nets" }, { did: "Made Nets: prompt" })), ["Couldn't change Ferry", "Made Nets: prompt"])
  // Its words may say otherwise.
  assert.deepEqual(said(does("write_box", { name: "Ferry" }, { did: "Left Ferry as it was" })), ["Left Ferry as it was"])
  assert.deepEqual(said(does("write_box", { name: "Ferry" }, { did: "" })), [])
  assert.deepEqual(said(does("render", { names: ["Ferry"] }, { did: "Rendered Ferry" })), [])
  // A render that failed stands on its take, and a no is the person's own.
  assert.deepEqual(said(does("render", { names: ["Nets"], takes: 6 }, { failed: true, did: "You said no" })), [])
  assert.deepEqual(said(does("render", { names: ["Nets"] }, { failed: true, made: [{ box: "b1", name: "Nets", takes: ["t1"] }] })), [])
})

it("shows a take that the assistant stopped where it was begun, and says so once", () => {
  const begun = does("render", { names: ["Ferry"] }, { did: "Rendering Ferry", made: [{ box: "b1", name: "Ferry", takes: ["t1", "t2"] }] })
  const stop = does("cancel_render", { names: ["Ferry"] }, { did: "Stopped rendering Ferry", made: [{ box: "b1", name: "Ferry", takes: ["t2"] }] })
  const shown = assistant.shownFor([begun, stop])
  assert.deepEqual([shown.get(begun).map((card) => card.take), shown.get(stop)], [["t1", "t2"], []])
  assert.deepEqual([...assistant.stoppedBy([{ calls: [begun, stop] }])], ["t2"])
  // Its person stopped one: that one, and not another that they deleted.
  assert.deepEqual([...assistant.stoppedBy([{ calls: [begun] }, { ended: "You stopped it.", stopped: ["t1"] }])], ["t1"])
  assert.deepEqual(assistant.whatItDid([begun, stop, does("list_renders", {}, { did: "Looked at the renders" })]), ["Stopped rendering Ferry"])
})

it("knows the takes the assistant made and is making from a person's own", () => {
  const row = { prefixes: [
    { id: "a1", calls: [does("render", { names: ["Ferry"] }, { made: [{ box: "b1", name: "Ferry", takes: ["t1"] }] })] },
    { id: "a2", calls: [does("render", { names: ["Nets"] }, { did: undefined })] },
  ], work: [{ answer: "a2" }] }
  const its = (box, name, take) => assistant.madeByAssistant(row, box, name, take)
  assert.equal(its("b1", "Ferry", "t1"), true)
  assert.equal(its("b1", "Ferry", "t2"), false)
  assert.equal(its("b2", "Nets", "t3"), true)
  assert.equal(assistant.madeByAssistant({ ...row, work: [] }, "b2", "Nets", "t3"), false)
  assert.equal(assistant.madeByAssistant(undefined, "b1", "Ferry", "t1"), false)
})

it("moves the board only as far as no box is under the chat", async () => {
  const { asideOf } = await vite.ssrLoadModule("/src/canvas/room.ts")
  const box = (x, y = 300, w = 200, h = 200) => ({ x, y, w, h })
  assert.equal(asideOf([box(412), box(700)], card), 0)
  assert.equal(asideOf([box(100), box(700)], card), 312)
  // Below the card nothing is under it.
  assert.equal(asideOf([box(100, 700)], card), 0)
  // One further left would come under it as the first moves: both go.
  assert.equal(asideOf([box(300), box(-190)], card), 412)
  assert.equal(asideOf([box(300), box(-400)], card), 112)
  assert.equal(asideOf([], card), 0)
})

it("moves the board back also while it's still on its way", async () => {
  const { Aside } = await vite.ssrLoadModule("/src/canvas/hooks/useBoardAside.ts")
  const start = { x: 40, y: 0, zoom: 0.5 }
  let going = start
  const board = { getNodes: () => [{ bounds: { x: 0, y: 200, w: 200, h: 200 } }], getRect: () => ({ left: 0, top: 0 }), getDestination: () => going, setViewport: (to) => { going = to } }
  const aside = new Aside(board)
  aside.out(card)
  assert.equal(going.x, card.x + card.w + 24)
  aside.back()
  assert.deepEqual(going, start)
  // Moved by hand meanwhile, it stays.
  aside.out(card)
  going = { ...going, y: 5 }
  aside.back()
  assert.equal(going.y, 5)
  assert.notEqual(going.x, start.x)
})

it("is no box: it moves none out of its way", async () => {
  const { CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts")
  const any = () => new Proxy({}, { get: () => () => [] })
  const store = new CanvasStore(any(), any(), "p")
  store.attach(any())
  store.applyCanvas({ shore: { x: 0, y: 0, w: 300, h: 300 } })
  const row = { kind: "image", etag: "e", versions: 0, version: 0, prefixes: [], takes: [], making: [], fields: {} }
  store.applyState({ id: "p", name: "p", assets: [{ ...row, id: "s", name: "shore" }, { ...row, id: "a", name: "assistant", kind: "text", assistant: true }], queue: [], entities: [], heads: ["h"], seq: 1 })
  const { x, y } = store.poseOf("shore")
  assert.deepEqual([x, y], [0, 0])
})

it("says what it's writing from its name on, and its box once that's written", () => {
  const says = (name, args) => assistant.writingNow({ name, arguments: args })
  assert.deepEqual([says("write_box", "{}"), says("write_box", '{"name": "Shot_3"}'), says("edit", '{"name": "Shot_3"}')], ["Writing a box…", "Writing Shot_3…", "Writing Shot_3…"])
  assert.deepEqual([says("plan_timeline", "{}"), says("read_box", '{"name": "Pier"}'), says("list_boxes", "{}")], ["Planning a film…", "Looking at Pier…", "Looking around…"])
  // A render that's asked for hasn't begun: its takes say so themselves.
  assert.deepEqual([says("render", '{"names": ["Shot_3"]}'), assistant.writingNow(undefined)], [undefined, undefined])
})
