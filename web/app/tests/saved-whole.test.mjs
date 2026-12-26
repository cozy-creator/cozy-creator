import assert from "node:assert/strict"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
for (const kind of ["HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLTextAreaElement"]) globalThis[kind] ??= class {}
for (const kind of ["localStorage", "sessionStorage"]) Object.defineProperty(globalThis, kind, { value: { getItem: () => null, setItem() {}, removeItem() {} }, configurable: true })

let vite, CanvasStore, saveKey, edits, mergeValue, editLook, removeRaw, update
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
  ;({ saveKey } = await vite.ssrLoadModule("/src/api/client.ts"))
  ;({ edits, mergeValue } = await vite.ssrLoadModule("/src/canvas/words.ts"))
  ;({ editLook, removeRaw, update } = await vite.ssrLoadModule("/src/canvas/character/edit.ts"))
})
after(() => vite.close())

const nulls = (...photos) => ({ raws: photos.map((photo) => [photo].flat()[0]), rawPins: photos.map((photo) => [photo].flat()[1] ?? null), looks: [{ id: "default", name: "Default", prompt: "", takes: [] }] })
/** As Calcifer has it: without the list, if no photo has a pin. */
const hero = (...photos) => {
  const { rawPins, ...rest } = nulls(...photos)
  return rawPins.some(Boolean) ? { ...rest, rawPins } : rest
}
const pin = (of) => ({ sha256: of.repeat(64) })
const loras = (...names) => names.map((ref) => ({ ref, strength: 1 }))
const cut = (...clips) => ({ tracks: [{ clips }] })

/** The cases of `a_field_saved_whole_keeps_what_was_written_since_it_was_read`, by which Calcifer saves: the page has to show the same. */
it("makes of two saves what Calcifer makes of them", () => {
  for (const [field, was, theirs, mine, right] of [
    ["character", hero("<n1>", "<n2>", "<n3>"), hero("<n1>", "<n2>", "<n3>", "<hat>"), hero("<n2>", "<n3>"), hero("<n2>", "<n3>", "<hat>")],
    ["character", hero("<n1>", "<n2>", "<n3>"), hero("<n1>", "<n3>"), hero("<n2>", "<n3>"), hero("<n3>")],
    ["character", hero("<n1>", "<n2>"), nulls("<n1>", "<n2>", "<hat>"), hero("<n2>"), hero("<n2>", "<hat>")],
    ["character", hero("<n1>"), hero(), hero("<n1>", "<hat>"), hero("<hat>")],
    ["character", hero("<n1>"), hero("<n1>", "<n2>"), hero(), hero("<n2>")],
    ["character", hero("<n1>"), hero(), hero(), hero()],
    ["character", hero(["<n1.1>", pin("a")], "<n2>", "<n3>"), hero(["<n4.2>", pin("d")], ["<n1.1>", pin("a")], "<n2>", "<n3>", ["<n5.1>", pin("e")]),
      hero(["<n1.1>", pin("a")], "<n3>", ["<n6.1>", pin("f")]), hero(["<n4.2>", pin("d")], ["<n1.1>", pin("a")], "<n3>", ["<n6.1>", pin("f")], ["<n5.1>", pin("e")])],
    ["lora", null, loras("b"), loras("a"), loras("a", "b")],
    ["lora", loras("a"), loras("a", "b"), null, loras("b")],
    ["lora", loras("a"), null, loras("a", "b"), loras("b")],
    ["images", ["<a>", "<b>", "<c>"], ["<a>", "<c>"], ["<a>", "<b>", "<c>", "<d>"], ["<a>", "<c>", "<d>"]],
    ["images", ["<a>"], ["<b>"], ["<c>"], ["<c>", "<b>"]],
    ["aspect_ratio", "1:1", "4:3", "16:9", "16:9"],
    ["timeline", cut({ clip: "<a>" }, { clip: "<b>" }), cut({ clip: "<a>" }, { clip: "<b>", out: 9 }), cut({ clip: "<a>" }, { clip: "<b>" }, { clip: "<c>" }), cut({ clip: "<a>" }, { clip: "<b>", out: 9 }, { clip: "<c>" })],
    ["timeline", cut({ clip: "<a>" }, { clip: "<b>" }), cut({ clip: "<b>" }, { clip: "<d>" }), cut({ clip: "<a>" }, { clip: "<b>", in: 3 }), cut({ clip: "<b>", in: 3 }, { clip: "<d>" })],
    ["timeline", cut({ clip: "<a>" }, { clip: "<b>" }), cut({ clip: "<b>" }, { clip: "<a>" }), cut({ clip: "<a>", out: 40 }, { clip: "<b>" }), cut({ clip: "<b>" }, { clip: "<a>", out: 40 })],
    ["timeline", cut({ clip: "<a>" }, { clip: "<b>" }), cut({ clip: "<b>" }, { clip: "<a>" }), cut({ clip: "<b>" }), cut({ clip: "<b>" })],
    ["timeline", cut({ clip: "<a>" }, { clip: "<b>" }, { clip: "<c>" }), cut({ clip: "<a>", out: 40 }, { clip: "<b>" }, { clip: "<c>" }, { clip: "<d>" }), cut({ clip: "<b>" }, { clip: "<c>" }, { clip: "<a>" }),
      cut({ clip: "<b>" }, { clip: "<c>" }, { clip: "<a>", out: 40 }, { clip: "<d>" })],
    ["timeline", cut({ clip: "<a>", out: 9 }, { clip: "<a>", in: 9 }, { clip: "<b>" }), cut({ clip: "<a>", in: 9 }, { clip: "<b>" }, { clip: "<a>", out: 9 }), cut({ clip: "<a>", out: 5 }, { clip: "<a>", in: 9 }, { clip: "<b>" }),
      cut({ clip: "<a>", in: 9 }, { clip: "<b>" }, { clip: "<a>", out: 5 })],
    ["images", ["<a>", "<b>"], ["<b>", "<a>"], ["<b>"], ["<b>"]],
    ["timeline", cut({ clip: "<a>", out: 100 }), cut({ clip: "<a>", in: 50, out: 100 }), cut({ clip: "<a>", out: 40 }), cut({ clip: "<a>", out: 40 })],
    ["lora", [{ ref: "a", strength: 1 }, { ref: "b", strength: 1 }], [{ ref: "b", strength: 0.4 }], loras("a", "b", "c"), [{ ref: "b", strength: 0.4 }, { ref: "c", strength: 1 }]],
    ["lora", null, [{ ref: "a", strength: 0.4 }], [{ ref: "a", strength: 0.8 }], [{ ref: "a", strength: 0.8 }]],
    // Only here, as Calcifer has no such field without a tool that lists it: a map that wasn't there before.
    ["tools", null, { functions: ["render"] }, { functions: ["look"] }, { functions: ["look", "render"] }],
  ]) {
    assert.deepEqual(mergeValue(() => false, field, was, mine, theirs), right, `${field}: ${JSON.stringify([was, theirs, mine])}`)
  }
})

const tick = () => new Promise((done) => setImmediate(done))

/** A page that read box `name` with `fields` at `h1`, the saves it queued, and what it sent. */
const page = (name, kind, fields) => {
  const queue = [], sent = []
  let revision = 1
  const client = { patchAsset: (_project, _name, body) => new Promise((answer) => sent.push({ body: structuredClone(body), answer })) }
  const store = new CanvasStore(client, { add: (action) => queue.push(action) }, "p")
  store.attach(new Proxy({}, { get: () => () => undefined }))
  store.ports = { ...store.ports, readAgain() {}, onFirstRead() {} }
  store.applyCanvas({ [name]: { x: 0, y: 0 } })
  const row = (etag, fields) => ({ name, kind, etag, versions: 0, prefixes: [], takes: [], making: [], fields })
  store.applyState({ id: "p", name: "p", assets: [row("e1", fields)], queue: [], entities: [], heads: ["h1"], seq: 1 })
  /** The box as an event says it, at `heads`. */
  const news = (heads, fields) => store.applyState({ id: "p", name: "p", assets: [row(heads, fields)], queue: [], entities: [], heads: ["h1"], headsOf: { [name]: [heads] }, seq: 1, seqOf: { [name]: ++revision } })
  return { store, queue, sent, news }
}

it("saves what a chat may call like any other field", async () => {
  const { store, queue, sent } = page("chat", "text", { tools: { functions: [{ name: "own" }] } })
  store.giveFunctions("chat", ["look"])
  queue.shift().send(undefined, { action: "one" })
  await tick()
  assert.deepEqual(sent[0].body, { fields: { tools: { functions: ["look", { name: "own" }] } }, made_on: { tools: ["h1"] } })
})

it("says what a photo was taken out of, and saves the next one onto what came of the first", async () => {
  const { store, queue, sent } = page("hero", "image", { character: hero("<n1>", "<n2>", "<n3>") })
  const id = () => store.get("hero").id
  // Two removals, the second while the first is on its way.
  removeRaw(store, id(), "<n1>")
  const first = queue.shift(), said = first.send(undefined, { action: "one" })
  removeRaw(store, id(), "<n2>")
  await tick()
  assert.deepEqual(sent[0].body, { fields: { character: hero("<n2>", "<n3>") }, made_on: { character: ["h1"] } })
  // Meanwhile another writer added `<hat>`, and Calcifer kept it.
  sent[0].answer({ name: "hero", etag: "e3", was: "e2", heads: ["h3"], fields: { character: hero("<n2>", "<n3>", "<hat>") } })
  first.done(await said)
  queue.shift().send(undefined, { action: "two" })
  await tick()
  assert.deepEqual(sent[1].body, { fields: { character: hero("<n3>", "<hat>") }, made_on: { character: ["h3"] } })
})

/** An event about a box just saved isn't shown before the box is read (cl-1724): what's shown is made on the heads of the save's answer, not on the event's. */
it("takes out only what the person took out, with another writer's photo heard and not shown", async () => {
  for (const heard of ["after the answer", "before the answer"]) {
    const { store, queue, sent, news } = page("hero", "image", { character: hero("<n1>", "<n2>", "<n3>") })
    // Calcifer's project at each of its heads, and a save as it merges it.
    const at = { h1: hero("<n1>", "<n2>", "<n3>") }
    const last = () => Object.keys(at).at(-1)
    const write = (character) => { at[`h${Object.keys(at).length + 1}`] = character; return { name: "hero", etag: last(), heads: [last()], fields: { character } } }
    const saved = ({ fields, made_on }) => write(mergeValue(() => false, "character", at[made_on.character[0]], fields.character, at[last()]))
    const takeOut = async (photo, meanwhile = () => {}) => {
      removeRaw(store, store.get("hero").id, photo)
      const save = queue.shift(), said = save.send(undefined, { action: photo })
      await tick()
      const { body, answer } = sent.at(-1), answered = saved(body)
      meanwhile()
      answer(answered)
      save.done(await said)
    }
    const theirs = () => { write(hero("<n2>", "<n3>", "<hat>")); news(last(), { character: at[last()] }) }
    await takeOut("<n1>", heard === "before the answer" ? theirs : undefined)
    if (heard === "after the answer") theirs()
    await takeOut("<n2>")
    assert.deepEqual(at[last()], hero("<n3>", "<hat>"), heard)
    assert.deepEqual(store.valueOf("hero", "character"), hero("<n3>", "<hat>"), heard)
  }
})

it("sends what's typed in a Look as typed words", async () => {
  const { store, queue, sent } = page("hero", "image", { character: hero("<n1>", "<n2>") })
  void update(store, store.get("hero").id, editLook("default", (look) => ({ ...look, prompt: "in the rain" })), true)
  void store.save("hero")
  queue.shift().send(undefined, { action: "one" })
  await tick()
  assert.deepEqual([sent[0].body.fields, sent[0].body.made_on], [{}, undefined])
  assert.deepEqual(sent[0].body.typed.to, { "character.looks.0.prompt": "in the rain" })
})

it("keeps what's typed whole as a sync brings another text, and sends it on the heads it was typed on", async () => {
  const [lighthouse, storm] = ["A lighthouse on a cliff at dusk, heavy rain", "The storm is still far out and the sky is clear"]
  const { store, queue, sent, news } = page("shot", "image", { prompt: lighthouse })
  const typed = `${lighthouse}, wide shot`
  store.setDraft("shot", "prompt", typed)
  news("h2", { prompt: storm })
  assert.equal(store.valueOf("shot", "prompt"), typed)
  void store.save("shot")
  const save = queue.shift(), said = save.send(undefined, { action: "one" })
  await tick()
  assert.deepEqual(sent[0].body.typed, { heads: ["h1"], fields: { prompt: edits(lighthouse, typed) }, to: { prompt: typed } })
  sent[0].answer({ name: "shot", etag: "h3", heads: ["h3"], fields: { prompt: typed } })
  save.done(await said)
  // A change of the same text goes into what's typed, as before.
  store.setDraft("shot", "prompt", `${typed}, soft light`)
  news("h4", { prompt: `${typed.replace("dusk", "dawn")}` })
  assert.equal(store.valueOf("shot", "prompt"), `${typed.replace("dusk", "dawn")}, soft light`)
})

it("sends all that's typed in a field that was taken out meanwhile", async () => {
  for (const out of [undefined, ""]) {
    const { store, queue, sent, news } = page("shot", "image", { prompt: "a fox" })
    store.setDraft("shot", "prompt", "a fox on")
    news("h2", out === undefined ? {} : { prompt: out })
    assert.equal(store.valueOf("shot", "prompt"), "a fox on")
    void store.save("shot")
    queue.shift().send(undefined, { action: "one" })
    await tick()
    const { fields, typed } = sent[0].body
    assert.deepEqual([fields.prompt ?? typed.to.prompt, typed?.heads ?? ["h2"], typed?.fields.prompt ?? []], ["a fox on", ["h2"], out === undefined ? [] : edits("", "a fox on")])
  }
})

it("leaves the newest standing as the page goes with a save on its way, and names that save", async () => {
  const { store, queue, sent } = page("hero", "image", { character: hero("<n1>"), aspect_ratio: "1:1" })
  void store.setFields("hero", { character: hero("<n1>", "<hat>"), aspect_ratio: "16:9" })
  queue.shift().send(undefined, "one")
  await tick()
  assert.deepEqual(sent[0].body.made_on, { character: ["h1"], aspect_ratio: ["h1"] })
  void store.setFields("hero", { character: hero("<n1>"), aspect_ratio: "1:1" })
  store.leaving()
  const { after, ...body } = sent.at(-1).body
  assert.deepEqual(body, { fields: { character: hero("<n1>"), aspect_ratio: "1:1" }, made_on: { character: ["h1"], aspect_ratio: ["h1"] } })
  assert.deepEqual([after.key, after.fields], [saveKey("p", "hero", sent[0].body, "one"), sent[0].body.fields])
})

it("sends all of a list too long to be said twice as the page goes", async () => {
  const many = (...more) => hero(...Array.from({ length: 700 }, (_, at) => `<photo_number_${at}_of_a_long_list>`), ...more)
  const { store, queue, sent } = page("hero", "image", { character: many() })
  void store.setFields("hero", { character: many("<hat>") })
  queue.shift().send(undefined, "one")
  await tick()
  void store.setFields("hero", { character: many("<hat>", "<coat>") })
  store.leaving()
  assert.deepEqual(sent.at(-1).body, { fields: { character: many("<hat>", "<coat>") } })
  // The tab keeps the same for a reload, or it would count as another save.
  assert.deepEqual([...store.lastWords.values()][0].body, sent.at(-1).body)
})

it("saves by the heads read last, though the box says the same as before", async () => {
  const { store, queue, sent } = page("hero", "image", { aspect_ratio: "1:1" })
  // Put back from an older copy, the project has none of the heads from before: Calcifer would refuse words typed on them.
  store.applyState({ ...store.state, heads: ["h9"], seq: 9 })
  void store.setFields("hero", { aspect_ratio: "16:9" })
  queue.shift().send(undefined, { action: "one" })
  await tick()
  assert.deepEqual(sent[0].body.made_on, { aspect_ratio: ["h9"] })
})
