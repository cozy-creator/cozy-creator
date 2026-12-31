import assert from "node:assert/strict"
import { after, before, beforeEach, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

const storage = () => {
  const kept = new Map()
  return { getItem: (key) => kept.get(key) ?? null, setItem: (key, value) => kept.set(key, value), removeItem: (key) => kept.delete(key), kept }
}
globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
for (const kind of ["HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLTextAreaElement"]) globalThis[kind] ??= class {}
Object.defineProperty(globalThis, "localStorage", { value: storage(), configurable: true })
Object.defineProperty(globalThis, "sessionStorage", { value: storage(), configurable: true })

let vite, CanvasStore, ApiError
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
  ;({ ApiError } = await vite.ssrLoadModule("/src/api/client.ts"))
})
after(() => vite.close())
beforeEach(() => { localStorage.kept.clear(); sessionStorage.kept.clear() })

const KEY = "cozy:draft-takes:v1:p"
const ID = "e1"
const text = (id, number, prompt, active = false, tool = "a/paint") => ({ id, number, at_ms: number, active, tool, fields: { prompt } })
const settled = () => new Promise((done) => setImmediate(done))

/** Calcifer with card `hero`, which has a take: its drafts' routes as the real one's (draft_takes.rs). `asked`: every request, as it came. */
const calciferWith = ({ drafts, active = null, prompt, tool = "a/paint" }) => {
  const it = {
    rev: 1, drafts: structuredClone(drafts), active, tool, fields: { prompt }, asked: [], prefixes: [{ number: 1, id: "take-1" }], takes: [],
    view: () => ({ rev: it.rev, takes: structuredClone(it.drafts).map((draft) => ({ at_ms: draft.number, ...draft, active: draft.id === it.active })).sort((a, b) => b.at_ms - a.at_ms || b.number - a.number) }),
    row: () => ({ name: "hero", kind: "image", tool: it.tool, etag: "0", versions: it.prefixes.length, last_number: it.prefixes.length, prefixes: it.prefixes, takes: it.takes, making: [], fields: structuredClone(it.fields), drafts: it.view() }),
    says: () => Object.fromEntries(it.view().takes.map((draft) => [draft.active ? `${draft.id}*` : draft.id, (draft.active ? it.fields : draft.fields).prompt])),
  }
  const at = (id) => it.drafts.find((draft) => draft.id === id)
  const over = (held, fields = {}) => { for (const [field, value] of Object.entries(fields)) value === null ? delete held[field] : (held[field] = value) }
  const told = (what) => { it.asked.push(what); it.rev++ }
  const refuses = (what) => { if (it.refuses?.(what)) throw new Error("There's no room.") }
  it.client = {
    putDraft: async (_, __, id, body) => {
      refuses(["PUT", id, body]); told(["PUT", id])
      it.drafts = it.drafts.filter((draft) => draft.id !== id)
      if (body) { const { active, ...draft } = body; it.drafts.push({ ...draft, id }); if (active) it.active = id }
      if (!body && it.active === id) it.active = null
      return it.view()
    },
    patchAsset: async (_, __, body) => {
      refuses(["PATCH", null, body]); told(["PATCH", null])
      if (body.tool) it.tool = body.tool
      over(it.fields, body.fields)
      return { name: "hero", etag: `${it.rev}`, was: `${it.rev - 1}` }
    },
    patchDraft: async (_, __, id, body) => {
      refuses(["PATCH", id, body])
      const draft = at(id)
      if (!draft) throw new ApiError(404, { kind: "not_found", code: "draft_unknown", message: "That draft isn't there." })
      const was = JSON.stringify([it.active === id ? it.fields : draft.fields, it.active])
      told(["PATCH", id, ...(body.active ? ["open"] : [])])
      if (it.active === id) { if (body.tool) it.tool = body.tool; over(it.fields, body.fields) } else { if (body.tool) draft.tool = body.tool; over(draft.fields, body.fields) }
      if (body.active && it.active !== id) {
        const left = at(it.active)
        if (left) Object.assign(left, { tool: it.tool, fields: { ...it.fields } })
        // Words of no draft become one.
        else it.drafts.push({ id: `calcifer-${it.rev}`, number: Math.max(...it.drafts.map(({ number }) => number)) + 1, at_ms: it.rev + 100, tool: it.tool, fields: { ...it.fields } })
        Object.assign(it, { active: id, tool: draft.tool ?? it.tool, fields: { ...draft.fields } })
      }
      return { drafts: it.view(), etag: JSON.stringify([it.active === id ? it.fields : draft.fields, it.active]), was }
    },
  }
  return it
}

/** A window on `calcifer`, somebody writing in it: `turn` answers the next write owed, `read` brings the news. */
const page = async (calcifer, { writes = true } = {}) => {
  const queue = []
  const client = { patchProjectView: async () => ({}), history: async () => ({ entries: [], undo: [], redo: [] }), ...calcifer.client }
  const store = new CanvasStore(client, { add: (action) => queue.push(action), giveUp: () => false, edits: () => new Set() }, "p")
  const snapshot = { seqAt: () => calcifer.rev, queued: new Set(), noRoom: new Map(), noMachine: new Map(), asks: new Map(), rewriting: new Set(), fetching: new Map(), warnings: new Map() }
  store.commitRecord({ id: ID, localName: "hero", serverName: "hero", asset: calcifer.row(), serverAsset: calcifer.row(), overlay: { kind: "idle" }, pose: { kind: "synced", card: { x: 0, y: 0 } }, render: { kind: "quiet", takes: [], suppressedTakes: new Set() }, ui: { here: true } })
  const read = () => {
    const prev = store.getById(ID), asset = calcifer.row()
    store.state = { seq: calcifer.rev, assets: [asset] }
    for (const effect of store.applyOverlayEvent(ID, { type: "server_snapshot", present: true, asset, rowSeq: calcifer.rev })) if (effect.type === "reconcile_asset") store.applyReconciledAsset(ID, prev, asset, effect.mine, effect.runTypedOver, snapshot)
  }
  store.ports = { ...store.ports, readAgain() {}, machines: () => ["local"], focusFit() {} }
  store.inPlace = { name: "hero" }
  read()
  if (writes) store.openDraft("hero")
  const turn = async () => {
    const action = queue.shift()
    if (!action) return false
    await action.send(new AbortController().signal, "a").then((said) => action.done?.(said, calcifer.rev), (error) => action.refused(error))
    await settled()
    return true
  }
  const all = async () => { while (await turn()); read(); while (await turn()); }
  await all()
  calcifer.asked.length = 0
  return { store, client, queue, turn, read, all }
}
const words = (store) => Object.fromEntries(store.draftStateOf("hero").drafts.map(({ id, fields }) => [id === store.activeDraftIdOf("hero") ? `${id}*` : id, fields.prompt]))
const shows = (store) => store.valueOf("hero", "prompt")
const two = (tool = "a/paint") => calciferWith({ drafts: [text("a", 2, "one"), text("b", 3, "two", false, tool)], active: "a", prompt: "one" })
const said = async () => (await vite.ssrLoadModule("/src/ui/inPlace.ts")).answers.get().at(-1)?.words

it("opening another draft is one request, and every draft keeps its words wherever that stops", async () => {
  for (const tool of ["a/paint", "b/paint"]) {
    const calcifer = two(tool)
    const { store, queue, all } = await page(calcifer)
    store.selectDraftTake("hero", "b")
    assert.deepEqual([shows(store), store.get("hero").asset.tool], ["two", tool], "it shows at once")
    assert.equal(queue.length, 1)
    assert.deepEqual(calcifer.says(), { "a*": "one", b: "two" })
    await all()
    assert.deepEqual(calcifer.asked, [["PATCH", "b", "open"]])
    assert.deepEqual([calcifer.says(), calcifer.tool, words(store)], [{ a: "one", "b*": "two" }, tool, { a: "one", "b*": "two" }])
    assert.ok(store.evictable)
  }
})

it("typing in one window is one request for each save, to the draft that's written in", async () => {
  const calcifer = two()
  const { store, all } = await page(calcifer)
  for (const typed of ["one m", "one more"]) { store.setDraft("hero", "prompt", typed); void store.save("hero"); await all() }
  store.setField("hero", "steps", 20); await all()
  assert.deepEqual(calcifer.asked, [["PATCH", "a"], ["PATCH", "a"], ["PATCH", "a"]])
  assert.deepEqual([calcifer.says(), calcifer.fields.steps], [{ "a*": "one more", b: "two" }, 20])
  store.star("hero", true); await all()
  assert.deepEqual(calcifer.asked.at(-1), ["PATCH", null], "a star is the box's")
})

it("two windows on one box: each word stands in the draft its person saw", async () => {
  for (const news of [false, true]) {
    const calcifer = two()
    const here = await page(calcifer), there = await page(calcifer)
    here.store.setDraft("hero", "prompt", "one, typed")
    there.store.selectDraftTake("hero", "b"); await there.all()
    if (news) here.read()
    assert.equal(shows(here.store), "one, typed", "the other window's draft doesn't come up here")
    here.store.setDraft("hero", "prompt", "one, typed on"); void here.store.save("hero")
    there.store.setDraft("hero", "prompt", "two, theirs"); void there.store.save("hero")
    await there.turn(); await here.all(); await there.all(); here.read()
    assert.deepEqual(calcifer.says(), { a: "one, typed on", "b*": "two, theirs" }, `${news}`)
    assert.deepEqual([shows(here.store), shows(there.store)], ["one, typed on", "two, theirs"])
    here.store.setTool("hero", "c/paint"); await here.all(); there.read()
    assert.deepEqual([calcifer.tool, calcifer.drafts.find(({ id }) => id === "a").tool, there.store.get("hero").asset.tool], ["a/paint", "c/paint", "a/paint"])
    // Nobody writes here any more: the box is what every window sees.
    here.store.patchUi("hero", { hereWords: undefined }); await here.all()
    assert.equal(shows(here.store), "two, theirs")
  }
})

it("what's typed right before another draft is opened goes to the one it was typed in, there and back too", async () => {
  for (const way of [["b"], ["b", "a"], ["b", "a", "b"]]) for (const turns of [0, 1, 9]) {
    const calcifer = two()
    const { store, turn, all } = await page(calcifer)
    store.setDraft("hero", "prompt", "one, typed")
    for (const id of way) { store.selectDraftTake("hero", id); for (let i = 0; i < turns; i++) await turn() }
    assert.equal(shows(store), way.at(-1) === "a" ? "one, typed" : "two", `${way} ${turns}`)
    store.setDraft("hero", "prompt", `${shows(store)}, more`); void store.save("hero")
    await all()
    const [a, b] = way.at(-1) === "a" ? ["one, typed, more", "two"] : ["one, typed", "two, more"]
    const open = way.at(-1)
    assert.deepEqual(calcifer.says(), { [open === "a" ? "a*" : "a"]: a, [open === "b" ? "b*" : "b"]: b }, `${way} ${turns}`)
    assert.deepEqual(words(store), calcifer.says())
  }
})

it("a draft that another window deleted: what's typed in it stays as a new one, and one that's only looked at goes", async () => {
  for (const typed of [true, false]) for (const heard of [true, false]) {
    const calcifer = two()
    const here = await page(calcifer), there = await page(calcifer)
    there.store.selectDraftTake("hero", "b"); await there.all()
    if (typed) here.store.setDraft("hero", "prompt", "one, typed")
    there.store.discardDraftTake("hero", "a"); await there.all()
    assert.deepEqual(calcifer.says(), { "b*": "two" })
    if (!heard && typed) { void here.store.save("hero"); while (await here.turn()); }
    await here.all()
    if (typed) {
      assert.equal(shows(here.store), "one, typed")
      assert.deepEqual(Object.values(calcifer.says()).sort(), ["one, typed", "two"])
      assert.ok(!calcifer.drafts.some(({ id }) => id === "a"), "the deleted one stays deleted")
      assert.match(await said(), /^hero v2 was deleted in another window\. What you typed is in a new draft, v4\.$/)
      here.store.setDraft("hero", "prompt", "one, typed on"); await here.all(); void here.store.save("hero"); await here.all()
      assert.ok(Object.values(calcifer.says()).includes("one, typed on"))
      assert.equal(calcifer.drafts.length, 2)
    } else {
      assert.equal(shows(here.store), "two")
      assert.match(await said(), /^hero v2 was deleted in another window\.$/)
      assert.equal(calcifer.drafts.length, 1)
    }
  }
})

it("who has gone on to another draft by then stays in it, and what was typed in the deleted one is a new one all the same", async () => {
  const calcifer = two()
  const here = await page(calcifer), there = await page(calcifer)
  there.store.selectDraftTake("hero", "b"); await there.all()
  here.store.setDraft("hero", "prompt", "one, typed"); void here.store.save("hero")
  here.store.selectDraftTake("hero", "b")
  there.store.discardDraftTake("hero", "a"); await there.all()
  await here.all()
  assert.deepEqual([shows(here.store), here.store.activeDraftIdOf("hero")], ["two", "b"])
  assert.deepEqual(Object.values(calcifer.says()).sort(), ["one, typed", "two"])
  here.store.setDraft("hero", "prompt", "two, typed"); void here.store.save("hero"); await here.all()
  assert.deepEqual(Object.values(calcifer.says()).sort(), ["one, typed", "two, typed"])
})

it("a render of a draft that another window has deleted says so, and its words stay", async () => {
  for (const heard of [true, false]) {
    const calcifer = two()
    const here = await page(calcifer), there = await page(calcifer)
    here.client.render = async () => { throw new ApiError(404, { kind: "not_found", code: "draft_unknown", message: "That draft isn't there." }) }
    there.store.selectDraftTake("hero", "b"); await there.all()
    here.store.run("hero")
    there.store.discardDraftTake("hero", "a"); await there.all()
    if (heard) here.read()
    await here.all()
    assert.deepEqual(Object.values(calcifer.says()).sort(), ["one", "two"], `heard ${heard}`)
    assert.match(await said(), /^hero v2 was deleted in another window\. What you typed is in a new draft, v\d\.$/)
  }
})

it("what another page made of the drafts shows at once, but for what this one owes", async () => {
  const calcifer = calciferWith({ drafts: [text("a", 2, "one")], active: "a", prompt: "one" })
  const { store, turn, read, all } = await page(calcifer)
  const mine = await store.newDraftTake("hero")
  assert.equal(store.evictable, false)
  calcifer.drafts.push(text("c", 9, "theirs")); calcifer.rev++
  read()
  assert.equal(store.activeDraftIdOf("hero"), mine.id, "not while a write is owed")
  while (await turn());
  await all()
  assert.deepEqual(Object.keys(words(store)).sort(), ["a", "c", `${mine.id}*`].sort())
  store.hearDrafts(ID, { rev: 0, takes: [] })
  assert.equal(Object.keys(words(store)).length, 3, "an earlier answer that comes late changes nothing")
})

it("a page left right after a switch, there and back too, loses no draft's words", async () => {
  for (const [way, typed] of [[["b"], ""], [["b"], "more"], [["b", "a"], "more"]]) {
    const calcifer = two()
    const { store } = await page(calcifer)
    store.setDraft("hero", "prompt", "one, typed")
    for (const id of way) store.selectDraftTake("hero", id)
    if (typed) store.setDraft("hero", "prompt", typed)
    store.leaving()
    await settled()
    const { a, b, ...open } = calcifer.says()
    const now = { a: a ?? open["a*"], b: b ?? open["b*"] }
    assert.deepEqual(now, way.at(-1) === "a" ? { a: "more", b: "two" } : { a: "one, typed", b: typed || "two" }, `${way} ${typed}`)
  }
})

it("a draft that can't be opened stays as it was, with its words, and so does the one before", async () => {
  const calcifer = two()
  const { store, all } = await page(calcifer)
  store.setDraft("hero", "prompt", "one, typed")
  calcifer.refuses = ([, , body]) => body?.active
  store.selectDraftTake("hero", "b"); await all()
  assert.deepEqual(calcifer.says(), { "a*": "one, typed", b: "two" })
  assert.match(await said(), /^Couldn't open v3 of hero/)
  calcifer.refuses = undefined
  store.setDraft("hero", "prompt", "two, typed"); void store.save("hero"); await all()
  assert.deepEqual(calcifer.says(), { "a*": "one, typed", b: "two, typed" }, "what's typed goes on being that draft's")
})

it("Undo of a switch shows the draft before it here, and Undo of typing doesn't", async () => {
  const calcifer = two()
  const { store, client, all } = await page(calcifer)
  store.selectDraftTake("hero", "b"); await all()
  const edit = store.history.nextUndo(store.activeHistoryScope())?.target ?? store.history.nextUndo(store.nodeScopeFor("hero"))?.target
  client.undo = async () => { Object.assign(calcifer, { active: "a", fields: { prompt: "one" }, rev: calcifer.rev + 1 }); return {} }
  store.undo(edit)
  assert.equal(shows(store), "one")
  await all()
  assert.deepEqual([words(store), shows(store)], [{ "a*": "one", b: "two" }, "one"])
  // The words another window gives this draft are this draft's.
  calcifer.fields.prompt = "two"; calcifer.rev++; await all()
  assert.equal(store.activeDraftIdOf("hero"), "a")
})

it("a box's only draft is kept as that one once another is opened, and there's none beside", async () => {
  const calcifer = calciferWith({ drafts: [], prompt: "one" })
  calcifer.prefixes = []
  const { store, all } = await page(calcifer)
  assert.deepEqual([calcifer.drafts, Object.keys(words(store)).length], [[], 1], "until then it's what the box says")
  const first = store.activeDraftIdOf("hero")
  store.setDraft("hero", "prompt", "one, typed")
  const second = await store.newDraftTake("hero"); await all()
  store.setDraft("hero", "prompt", "two"); void store.save("hero"); await all()
  assert.deepEqual(calcifer.says(), { [first]: "one, typed", [`${second.id}*`]: "two" })
  store.selectDraftTake("hero", first); await all()
  assert.deepEqual([calcifer.says(), words(store)], [{ [`${first}*`]: "one, typed", [second.id]: "two" }, { [`${first}*`]: "one, typed", [second.id]: "two" }])
  store.discardDraftTake("hero", second.id); await all()
  assert.deepEqual(calcifer.says(), { [`${first}*`]: "one, typed" })
})

it("words no draft has yet become one before a switch", async () => {
  const calcifer = calciferWith({ drafts: [text("b", 3, "two")], prompt: "from elsewhere" })
  const { store, all } = await page(calcifer)
  store.selectDraftTake("hero", "b"); await all()
  const { "b*": open, ...rest } = calcifer.says()
  assert.deepEqual([open, Object.values(rest)], ["two", ["from elsewhere"]])
})

it("New Take on a box whose words no draft has is one draft, and one more once it's written on", async () => {
  const calcifer = calciferWith({ drafts: [], prompt: "from a file" })
  const { store, all } = await page(calcifer, { writes: false })
  store.fetchVersionInputs = async () => new Map()
  await store.newDraftTake("hero"); await all()
  assert.deepEqual(Object.values(calcifer.says()), ["from a file"])
  assert.deepEqual(Object.values(words(store)), ["from a file"])
  store.setDraft("hero", "prompt", "from a file, and on"); void store.save("hero"); await all()
  assert.deepEqual(Object.values(calcifer.says()), ["from a file, and on"])
  await store.newDraftTake("hero"); await all()
  assert.equal(calcifer.drafts.length, 2)
})

it("what an earlier build kept in the browser goes into the project once, and stays there until it's in", async () => {
  const stored = { hero: { nextNumber: 4, activeDraftId: "d", drafts: [{ id: "d", number: 3, tool: "a/paint", fields: { prompt: "typed here" }, createdAt: 3.5 }, { id: "c", number: 2, tool: "a/paint", fields: { prompt: "kept" }, createdAt: 2 }] }, gone: { nextNumber: 2, activeDraftId: null, drafts: [{ id: "g", number: 1, tool: null, fields: {}, createdAt: 1 }] } }
  localStorage.setItem(KEY, JSON.stringify(stored))
  const calcifer = calciferWith({ drafts: [], prompt: "one" })
  const first = await page(calcifer, { writes: false })
  first.store.takeOverDrafts()
  await first.turn()
  assert.deepEqual([localStorage.kept.size, calcifer.drafts.length], [1, 1], "one of two is in")

  calcifer.refuses = ([way]) => way === "PUT"
  const refused = await page(calcifer, { writes: false })
  refused.store.takeOverDrafts()
  await refused.turn()
  assert.equal(localStorage.kept.size, 1)

  calcifer.refuses = undefined
  const { store, all } = await page(calcifer, { writes: false })
  store.takeOverDrafts()
  await all()
  assert.equal(localStorage.kept.size, 0)
  assert.deepEqual(calcifer.drafts.map(({ id, at_ms, fields }) => [id, at_ms, fields.prompt]).sort(), [["c", 2, "kept"], ["d", 3, "typed here"]])
})

it("the words of drafts from the browser that no box can hold can still be copied", async () => {
  const drafts = [{ id: "g", number: 3, tool: null, fields: { prompt: "a red boat", steps: 20 }, createdAt: 1 }, { id: "h", number: 2, tool: null, fields: { prompt: "a\nblue one" }, createdAt: 1 }]
  localStorage.setItem(KEY, JSON.stringify({ gone: { nextNumber: 4, activeDraftId: "g", drafts } }))
  const { answers } = await vite.ssrLoadModule("/src/ui/inPlace.ts")
  const { store, all } = await page(calciferWith({ drafts: [], prompt: "one" }), { writes: false })
  store.takeOverDrafts()
  await all()
  await settled()
  const said = answers.get().at(-1)
  assert.ok(said.stays, "the only copy of the words goes with no press")
  assert.match(said.words, /^2 drafts .* are gone: gone\./)
  assert.equal(said.copy, "gone v3\nprompt: a red boat\nsteps: 20\n\ngone v2\nprompt: a\nblue one")
  assert.equal(localStorage.kept.size + sessionStorage.kept.size, 0)
})

it("preserves draft creation order across discards, renders, and Calcifer reload without forcing drafts to the top (cl-1854)", async () => {
  const { projectNodeTakes } = await vite.ssrLoadModule("/src/canvas/takeOrder.ts")
  const now = Date.now()
  const calcifer = calciferWith({
    drafts: [
      { id: "d1", number: 1, at_ms: now - 4000, tool: "a/paint", fields: { prompt: "draft one" } },
      { id: "d2", number: 2, at_ms: now - 2000, tool: "a/paint", fields: { prompt: "draft two" } },
    ],
    active: "d2",
    prompt: "draft two",
  })
  const { store, client, all } = await page(calcifer)
  const versionInputs = [
    { number: 1, made_by: "a/paint", fields: { prompt: "from take one" } },
    { number: 2, made_by: "a/paint", fields: { prompt: "from take two" } },
  ]
  client.asset = async () => ({ versions: versionInputs })
  // Simulate Calcifer's `ORDER BY at_ms DESC, number DESC` and real rendered takes with `created_at_ms`.
  const prefixes = [
    { number: 1, id: "take-1", prefix: "aaa", created_at_ms: now - 3000 },
    { number: 2, id: "take-2", prefix: "bbb", created_at_ms: now - 1000 },
  ]
  const applyPrefixes = async (list) => { calcifer.prefixes = list; await all() }
  await applyPrefixes([prefixes[0]])
  // Discard Draft 2 and create Draft 3 — Draft 3 must clone top-most Take 1 and not inflate above Take 2.
  store.discardDraftTake("hero", "d2")
  await all()
  assert.equal(store.draftStateOf("hero").nextNumber, 2)
  const d3 = await store.newDraftTake("hero")
  assert.equal(d3.number, 2)
  assert.equal(d3.fields.prompt, "from take one")
  // Place Take 2 chronologically after Draft 3 and verify order stays `[v2, d3, v1, d1]`.
  prefixes[1].created_at_ms = d3.createdAt + 500
  await applyPrefixes(prefixes)
  const railOf = (targetStore) =>
    projectNodeTakes(targetStore.getById(ID), targetStore.draftTakesOf("hero")).items.map((item) =>
      item.kind === "draft" ? `draft:${item.draft.id}` : `v${item.number}`,
    )
  assert.deepEqual(railOf(store), ["v2", `draft:${d3.id}`, "v1", "draft:d1"])
  await all()

  // Simulate full page reload from Calcifer (`ORDER BY at_ms DESC, number DESC`): order is identical.
  const reloaded = await page(calcifer, { writes: false })
  assert.deepEqual(railOf(reloaded.store), ["v2", `draft:${d3.id}`, "v1", "draft:d1"])
})

/** `hero`, on whose draft b another take is asked for, and the box read again with that take on its way or there, as Calcifer has it then. */
const rendered = async () => {
  const calcifer = two()
  const it = await page(calcifer)
  it.client.render = async (_, __, ___, ____, also) => { calcifer.rendered = also; calcifer.takes = [{ id: also.takes[0], draft: also.draft, queued: false }]; calcifer.rev++; return { seq: 1 } }
  it.client.cancelTakes = async () => { calcifer.takes = []; calcifer.rev++; return {} }
  it.store.selectDraftTake("hero", "b"); await it.all()
  it.store.render("hero", {})
  const take = it.store.getById(ID).render.takes[0].id
  /** Its take is there: Calcifer's draft of it goes, or, while it's open and says no more, is said to be made. */
  const lands = (failure) => {
    calcifer.takes = []
    calcifer.prefixes = [...calcifer.prefixes, { number: calcifer.prefixes.length + 1, id: take, ...(failure && { failure: { kind: "unavailable", code: "x", message: "x" } }) }]
    const draft = calcifer.drafts.find(({ id }) => id === "b")
    if (!failure && calcifer.active === "b") { if (calcifer.fields.prompt === "two") draft.made = take }
    else if (!failure && draft.fields.prompt === "two") calcifer.drafts = calcifer.drafts.filter((one) => one !== draft)
    calcifer.rev++
  }
  return { ...it, calcifer, take, lands }
}

it("a draft is rendered by its id: it's no draft while its take is on its way, one again if that's canceled or fails, and gone once it's there", async () => {
  for (const way of ["canceled here", "canceled elsewhere", "landed", "failed"]) {
    const { store, calcifer, take, lands, all } = await rendered()
    assert.deepEqual(words(store), { a: "one" }, `${way}: at once`)
    await all()
    assert.equal(calcifer.rendered.draft, "b")
    assert.deepEqual(words(store), { a: "one" }, way)
    assert.equal(store.sentTake("hero", take).fields.prompt, "two")
    if (way === "canceled here") store.cancelTake("hero", { id: take })
    else if (way === "canceled elsewhere") { calcifer.takes = []; calcifer.rev++ }
    else lands(way === "failed")
    await all()
    assert.deepEqual(words(store), way === "landed" ? { a: "one" } : { a: "one", ...(store.activeDraftIdOf("hero") === "b" ? { "b*": "two" } : { b: "two" }) }, way)
    assert.equal(store.isEditingDraft("hero"), way.startsWith("canceled"), way)
  }
})

it("a window opened while a draft renders knows what its take was asked with", async () => {
  const { calcifer, take, all } = await rendered()
  await all()
  const { store } = await page(calcifer, { writes: false })
  assert.deepEqual([words(store), store.sentTake("hero", take).fields.prompt], [{ a: "one" }, "two"])
})

it("a draft that another window rendered goes without a word once its take is there, and what's typed here meanwhile stays", async () => {
  for (const typed of [false, true]) {
    const calcifer = two()
    const here = await page(calcifer), there = await page(calcifer)
    there.store.selectDraftTake("hero", "b"); await there.all(); await here.all()
    const before = await said()
    calcifer.takes = [{ id: "take-2", draft: "a", queued: false }]; calcifer.rev++
    await here.all()
    assert.equal(shows(here.store), "one")
    if (typed) here.store.setDraft("hero", "prompt", "one, typed")
    Object.assign(calcifer, { takes: [], prefixes: [...calcifer.prefixes, { number: 2, id: "take-2" }], drafts: calcifer.drafts.filter(({ id }) => id !== "a"), rev: calcifer.rev + 1 })
    await here.all()
    assert.equal(shows(here.store), typed ? "one, typed" : "two")
    if (typed) assert.match(await said(), /^hero v2 was rendered in another window\. What you typed is in a new draft, v\d\.$/)
    else assert.equal(await said(), before)
  }
})

it("another window renders the draft that's written in here: what was typed since stays a draft", async () => {
  const calcifer = two()
  const here = await page(calcifer)
  here.store.setDraft("hero", "prompt", "one, typed"); void here.store.save("hero"); await here.all()
  // Asked of its words before those.
  calcifer.prefixes = [...calcifer.prefixes, { number: 2, id: "take-2" }]; calcifer.rev++
  await here.all()
  assert.deepEqual([shows(here.store), here.store.isEditingDraft("hero")], ["one, typed", true])
})
