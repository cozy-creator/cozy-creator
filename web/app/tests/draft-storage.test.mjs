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

let vite, CanvasStore
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
})
after(() => vite.close())
beforeEach(() => { localStorage.kept.clear(); sessionStorage.kept.clear() })

const KEY = "cozy:draft-takes:v1:p"
const ID = "e1"
const text = (id, number, prompt, active = false, tool = "a/paint") => ({ id, number, at_ms: number, active, tool, fields: { prompt } })
const settled = () => new Promise((done) => setImmediate(done))

/** A page on card `hero`, which has a take, over a Calcifer that keeps drafts as the real one does and `refuses` what it's told to: `turn` answers the next write owed, and what's read again for it. */
const page = async (calcifer = { rev: 1, takes: [], fields: { prompt: "one" } }) => {
  const queue = []
  const outbox = { add: (action) => queue.push(action), giveUp: () => false }
  const answer = () => ({ rev: ++calcifer.rev, takes: [...calcifer.takes].sort((a, b) => b.number - a.number) })
  const client = {
    putDraft: async (_, name, id, body) => {
      assert.equal(name, "hero")
      if (body?.active) calcifer.takes = calcifer.takes.map((take) => ({ ...take, active: false }))
      calcifer.takes = [...calcifer.takes.filter((take) => take.id !== id), ...(body ? [{ ...body, id }] : [])]
      return answer()
    },
    patchAsset: async (_, __, body) => {
      if (calcifer.refuses?.(body)) throw new Error("This box can't use it.")
      if (body.tool) calcifer.tool = body.tool
      Object.assign(calcifer.fields, body.fields)
      return { name: "hero", etag: `${calcifer.rev}` }
    },
  }
  const store = new CanvasStore(client, outbox, "p")
  const asset = () => ({ name: "hero", kind: "image", tool: calcifer.tool ?? "a/paint", etag: "0", versions: 1, last_number: 1, prefixes: [{ number: 1 }], takes: [], making: [], fields: { ...calcifer.fields } })
  store.commitRecord({ id: ID, localName: "hero", serverName: "hero", asset: asset(), serverAsset: asset(), overlay: { kind: "idle" }, pose: { kind: "synced", card: { x: 0, y: 0 } }, render: { kind: "quiet", takes: [], suppressedTakes: new Set() }, ui: { hereWords: true } })
  store.hearDrafts(ID, answer())
  const turn = async () => {
    const action = queue.shift()
    if (!action) return false
    await action.send(new AbortController().signal, "a").then((said) => action.done(said), (error) => action.refused(error))
    await settled()
    if (asked && !queue.length) reread()
    return true
  }
  let asked = false
  store.ports = { ...store.ports, readAgain: () => { asked = true } }
  /** The box as Calcifer has it now is read again. */
  const reread = () => {
    asked = false
    const prev = store.getById(ID)
    store.commitRecord({ ...prev, asset: asset(), serverAsset: asset(), overlay: { kind: "idle" } })
    store.applyReconciledAsset(ID, prev, asset(), false, false, { seqAt: () => 1, queued: new Set(), noRoom: new Map(), noMachine: new Map(), asks: new Map(), rewriting: new Set(), fetching: new Map(), warnings: new Map() })
  }
  return { store, calcifer, client, answer, queue, turn, reread, all: async () => { while (await turn()); } }
}
const words = (store) => store.draftStateOf("hero").drafts.map(({ id, fields }) => [id, fields.prompt])
/** What a page opened now shows, on the box's words: each draft, the active one with a star. */
const opened = async (calcifer) => {
  const { store } = await page(structuredClone({ ...calcifer, refuses: undefined }))
  store.sendLastWords()
  store.ensureDraftForLive("hero")
  return shown(store)
}
const shown = (store) => store.draftStateOf("hero").drafts.map(({ id, tool, fields }) => `${id.length > 9 ? "new" : id}${id === store.activeDraftIdOf("hero") ? "*" : ""} ${tool} ${fields.prompt}`).sort()
const two = (tool) => ({ rev: 5, takes: [text("a", 2, "one", true), text("b", 3, "two", false, tool)], fields: { prompt: "one" } })

it("switching drafts keeps each one's words, wherever it stops", async () => {
  const start = () => ({ rev: 5, takes: [text("a", 2, "old one", true), text("b", 3, "two")], fields: { prompt: "one" } })
  for (let turns = 0; turns <= 3; turns++) {
    const { store, calcifer, turn, all } = await page(start())
    assert.deepEqual(words(store), [["b", "two"], ["a", "one"]], "the active one says what the box says")
    store.selectDraftTake("hero", "b")
    for (let i = 0; i < turns; i++) await turn()
    const again = await page(structuredClone(calcifer))
    again.store.ensureDraftForLive("hero")
    assert.deepEqual(words(again.store), [["b", "two"], ["a", "one"]], `stopped after ${turns}`)
    await all()
    assert.deepEqual(calcifer.takes.map(({ id, active, fields }) => [id, active, fields.prompt]).sort(), [["a", false, "one"], ["b", true, "two"]])
    assert.equal(calcifer.fields.prompt, "two")
    assert.deepEqual(store.draftsHeld.get(ID).owed, [])
  }
  assert.equal(localStorage.kept.size, 0)
})

it("what another page made of the drafts stands once what this one owes is answered", async () => {
  const { store, calcifer, answer, turn, queue } = await page({ rev: 5, takes: [text("a", 2, "one", true)], fields: { prompt: "one" } })
  store.newDraftTake("hero")
  assert.equal(store.evictable, false)
  const mine = store.activeDraftIdOf("hero")
  calcifer.takes.push(text("c", 9, "theirs"))
  store.hearDrafts(ID, answer())
  assert.equal(store.activeDraftIdOf("hero"), mine, "not while a write is owed")
  while (await turn());
  assert.equal(queue.length, 0)
  assert.deepEqual(words(store).map(([id]) => id), ["c", mine, "a"])
  assert.equal(store.activeDraftIdOf("hero"), mine)
  store.hearDrafts(ID, { rev: 2, takes: [] })
  assert.equal(words(store).length, 3, "an earlier answer that comes late changes nothing")
})

it("what an earlier build kept in the browser goes into the project once, and stays there until it's in", async () => {
  const stored = { hero: { nextNumber: 4, activeDraftId: "d", drafts: [{ id: "d", number: 3, tool: "a/paint", fields: { prompt: "one" }, createdAt: 3.5 }, { id: "c", number: 2, tool: "a/paint", fields: { prompt: "kept" }, createdAt: 2 }] }, gone: { nextNumber: 2, activeDraftId: null, drafts: [{ id: "g", number: 1, tool: null, fields: {}, createdAt: 1 }] } }
  localStorage.setItem(KEY, JSON.stringify(stored))
  const first = await page()
  first.store.takeOverDrafts()
  await first.turn()
  assert.equal(localStorage.kept.size, 1, "one of two is in")
  assert.equal(first.calcifer.takes.length, 1)

  const refused = await page(first.calcifer)
  const { putDraft } = refused.client
  refused.client.putDraft = async () => { throw new Error("no room") }
  refused.store.takeOverDrafts()
  await refused.all()
  assert.equal(localStorage.kept.size, 1)
  assert.equal(words(refused.store).length, 2, "the page still has it")

  refused.client.putDraft = putDraft
  const { store, calcifer, all } = await page(first.calcifer)
  store.takeOverDrafts()
  await all()
  assert.equal(localStorage.kept.size, 0)
  assert.deepEqual(calcifer.takes.map(({ id, active, at_ms, fields }) => [id, active, at_ms, fields.prompt]).sort(), [["c", false, 2, "kept"], ["d", true, 3, "one"]])
})

it("a page left right after a switch, there and back too, loses no draft's words", async () => {
  for (const tool of ["a/paint", "b/paint"]) for (const [way, words] of [[["b"], "two"], [["b"], "two more"], [["b", "a"], "one"]]) {
    const { store, calcifer, client } = await page(two(tool))
    for (const id of way) store.selectDraftTake("hero", id)
    if (words === "two more") store.setDraft("hero", "prompt", words)
    const sent = [], { putDraft, patchAsset } = client
    client.putDraft = async (...args) => { sent.push(() => putDraft(...args)); return { rev: 0, takes: [] } }
    client.patchAsset = async (...args) => { sent.push(() => patchAsset(...args)); return {} }
    store.leaving()
    for (const order of [sent, [...sent].reverse()]) {
      const before = structuredClone(calcifer)
      for (const land of order) await land()
      const found = await opened(calcifer)
      const said = way.length > 1 ? "two" : words
      assert.ok(found.some((draft) => /^a\*? a\/paint one$/.test(draft)), `${tool} ${way} ${words}: ${found}`)
      assert.ok(found.some((draft) => draft.replace("*", "") === `b ${tool} ${said}`), `${tool} ${way} ${words}: ${found}`)
      Object.assign(calcifer, before)
    }
  }
})

it("a switch the box refuses leaves each draft its words, and the one the box still says is the active one", async () => {
  for (const tool of ["a/paint", "b/paint"]) {
    const { store, calcifer, all } = await page({ ...two(tool), refuses: (body) => body.tool === "b/paint" || body.fields?.prompt === "two" })
    store.selectDraftTake("hero", "b")
    await all()
    assert.deepEqual(await opened(calcifer), ["a* a/paint one", `b ${tool} two`])
    store.selectDraftTake("hero", "a")
    await all()
    assert.deepEqual(await opened(calcifer), ["a* a/paint one", `b ${tool} two`])
  }
})

it("a refused switch right after another one leaves every draft its words", async () => {
  for (const tool of ["a/paint", "b/paint"]) for (const typed of ["three", "typed"]) {
    const start = two(tool)
    start.takes.push(text("c", 4, "three"))
    const { store, calcifer, all } = await page({ ...start, refuses: (body) => body.tool === "b/paint" || body.fields?.prompt === "two" })
    store.selectDraftTake("hero", "c")
    if (typed === "typed") store.setDraft("hero", "prompt", typed)
    store.selectDraftTake("hero", "b")
    await all()
    const now = typed === "typed" ? ["a a/paint one", `b ${tool} two`, "c a/paint typed", "new* a/paint three"] : ["a a/paint one", `b ${tool} two`, "c* a/paint three"]
    assert.deepEqual(shown(store), now)
    assert.deepEqual(await opened(calcifer), now)
  }
})

it("Undo of a switch gives the box back to the draft before it, and Undo of typing doesn't", async () => {
  const { store, calcifer, all, reread } = await page(two())
  store.selectDraftTake("hero", "b")
  await all()
  calcifer.fields.prompt = "one"
  assert.deepEqual(await opened(calcifer), ["a* a/paint one", "b a/paint two"])
  reread()
  await all()
  assert.deepEqual(shown(store), ["a* a/paint one", "b a/paint two"])
  assert.deepEqual(calcifer.takes.filter((take) => take.active).map(({ id }) => id), ["a"])

  await store.newDraftTake("hero")
  await all()
  const mine = store.activeDraftIdOf("hero")
  calcifer.fields.prompt = "two and more"
  reread()
  calcifer.fields.prompt = "two"
  reread()
  assert.equal(store.activeDraftIdOf("hero"), mine)
})

it("words no draft has yet become one before a switch", async () => {
  const { store, calcifer, all } = await page({ rev: 5, takes: [text("b", 3, "two")], fields: { prompt: "from elsewhere" } })
  store.selectDraftTake("hero", "b")
  await all()
  assert.deepEqual(await opened(calcifer), ["b* a/paint two", "new a/paint from elsewhere"])
})

it("the words of drafts from the browser that no box can hold can still be copied", async () => {
  const drafts = [{ id: "g", number: 3, tool: null, fields: { prompt: "a red boat", steps: 20 }, createdAt: 1 }, { id: "h", number: 2, tool: null, fields: { prompt: "a\nblue one" }, createdAt: 1 }]
  localStorage.setItem(KEY, JSON.stringify({ gone: { nextNumber: 4, activeDraftId: "g", drafts } }))
  const { past } = await vite.ssrLoadModule("/src/ui/notes.ts")
  const { store, all } = await page()
  const before = past.get().length
  store.takeOverDrafts()
  await all()
  await settled()
  const said = past.get().slice(before)
  assert.equal(said.length, 1)
  assert.match(said[0].message, /^2 drafts .* are gone: gone\./)
  assert.equal(said[0].copy, "gone v3\nprompt: a red boat\nsteps: 20\n\ngone v2\nprompt: a\nblue one")
  assert.equal(said[0].technical, said[0].copy)
  assert.equal(localStorage.kept.size + sessionStorage.kept.size, 0)
})

it("a draft from the browser keeps its words when the box says something else by now", async () => {
  localStorage.setItem(KEY, JSON.stringify({ hero: { nextNumber: 4, activeDraftId: "d", drafts: [{ id: "d", number: 3, tool: "a/paint", fields: { prompt: "typed here" }, createdAt: 3 }] } }))
  const { store, calcifer, all } = await page({ rev: 1, takes: [], fields: { prompt: "from elsewhere" } })
  store.takeOverDrafts()
  assert.deepEqual(shown(store), ["d a/paint typed here", "new* a/paint from elsewhere"])
  await all()
  assert.equal(localStorage.kept.size, 0)
  assert.deepEqual(await opened(calcifer), ["d a/paint typed here", "new* a/paint from elsewhere"])
})

it("preserves draft creation order across discards, renders, and Calcifer reload without forcing drafts to the top (cl-1854)", async () => {
  const { projectNodeTakes } = await vite.ssrLoadModule("/src/canvas/takeOrder.ts")
  const now = Date.now()
  const base = {
    rev: 1,
    takes: [
      { id: "d1", number: 1, at_ms: now - 4000, active: false, tool: "a/paint", fields: { prompt: "draft one" } },
      { id: "d2", number: 2, at_ms: now - 2000, active: true, tool: "a/paint", fields: { prompt: "draft two" } },
    ],
    fields: { prompt: "draft two" },
  }
  const { store, calcifer, client, all } = await page(base)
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
  const applyPrefixes = (targetStore, list) => {
    const rec = targetStore.getById(ID)
    const asset = { ...rec.asset, versions: list.length, last_number: list.length, prefixes: list }
    targetStore.commitRecord({ ...rec, asset, serverAsset: asset })
  }
  applyPrefixes(store, [prefixes[0]])
  // Discard Draft 2 and create Draft 3 — Draft 3 must clone top-most Take 1 and not inflate above Take 2.
  store.discardDraftTake("hero", "d2")
  await all()
  assert.equal(store.draftStateOf("hero").nextNumber, 2)
  const d3 = await store.newDraftTake("hero")
  assert.equal(d3.number, 2)
  assert.equal(d3.fields.prompt, "from take one")
  // Place Take 2 chronologically after Draft 3 and verify order stays `[v2, d3, v1, d1]`.
  prefixes[1].created_at_ms = d3.createdAt + 500
  applyPrefixes(store, prefixes)
  const railOf = (targetStore) =>
    projectNodeTakes(targetStore.getById(ID), targetStore.draftTakesOf("hero")).items.map((item) =>
      item.kind === "draft" ? `draft:${item.draft.id}` : `v${item.number}`,
    )
  assert.deepEqual(railOf(store), ["v2", `draft:${d3.id}`, "v1", "draft:d1"])
  await all()

  // Simulate full page reload from Calcifer (`ORDER BY at_ms DESC, number DESC`): order is identical.
  const reloaded = await page({
    rev: calcifer.rev,
    takes: [...calcifer.takes].sort((a, b) => (b.at_ms - a.at_ms) || (b.number - a.number)),
    fields: { ...calcifer.fields },
  })
  applyPrefixes(reloaded.store, prefixes)
  assert.deepEqual(railOf(reloaded.store), ["v2", `draft:${d3.id}`, "v1", "draft:d1"])
})

/** `hero`, on whose newest draft b another take is asked for: its id, and the box read again with that take on its way or not, and with these takes there. */
const rendered = async (calcifer) => {
  const it = await page(calcifer)
  const { store, queue, client } = it
  store.ports = { ...store.ports, machines: () => ["local"], focusFit() {} }
  client.render = async () => ({ seq: 1 })
  client.cancelTakes = async () => ({})
  store.inPlace = { name: "hero" }
  store.selectDraftTake("hero", "b"); await it.all()
  store.render("hero", {})
  const take = queue.length && store.getById(ID).render.takes[0].id
  const read = (going, prefixes = []) => {
    const prev = store.getById(ID)
    const asset = { ...prev.serverAsset, prefixes: [{ number: 1 }, ...prefixes], takes: going ? [{ id: take, queued: false }] : [], fields: { ...it.calcifer.fields } }
    store.applyReconciledAsset(ID, prev, asset, true, false, { seqAt: () => 9, queued: new Set(), noRoom: new Map(), noMachine: new Map(), asks: new Map(), rewriting: new Set(), fetching: new Map(), warnings: new Map() })
  }
  return { ...it, take, read }
}

it("a draft sent to render is there again, open, if its take is canceled, and is gone once it's there", async () => {
  for (const way of ["canceled here", "canceled elsewhere", "landed", "failed"]) {
    const { store, calcifer, take, read, all } = await rendered(two())
    await all()
    calcifer.fields.enhanced = { "a/paint": { prompt: "two, rewritten" } }
    read(true); await all()
    assert.deepEqual(words(store), [["a", "one"]], `${way}: on its way, it's no draft`)
    assert.equal(calcifer.takes.find(({ id }) => id === take)?.fields.prompt, "two", `${way}: its words are kept`)
    if (way === "canceled here") store.cancelTake("hero", { id: take })
    else read(false, way === "landed" ? [{ number: 3, id: take }] : way === "failed" ? [{ number: 3, id: take, failure: { kind: "unavailable", code: "x", message: "x" } }] : [])
    await all()
    const back = way.startsWith("canceled")
    assert.deepEqual(words(store), [...(back ? [[take, "two"]] : []), ["a", "one"]], way)
    assert.deepEqual(calcifer.takes.map(({ id }) => id).sort(), ["a", ...(back ? [take] : [])].sort(), way)
    assert.equal(store.isEditingDraft("hero"), back, way)
    if (back) assert.equal(store.activeDraftIdOf("hero"), take, way)
  }
})

it("a canceled take's words come back beside what was opened since, and in a page opened since", async () => {
  const { store, calcifer, take, read, all } = await rendered(two())
  await all(); read(true)
  const rewritten = structuredClone({ ...calcifer, fields: { ...calcifer.fields, enhanced: { "a/paint": { prompt: "two, rewritten" } } } })
  assert.deepEqual(await opened(rewritten), ["a a/paint one", "new* a/paint two"], "opened on the box, it's the one draft of it")
  store.selectDraftTake("hero", "a"); await all()
  const later = await page(structuredClone(calcifer))
  store.cancelTake("hero", { id: take }); await all()
  assert.deepEqual(words(store), [[take, "two"], ["a", "one"]])
  assert.equal(store.activeDraftIdOf("hero"), "a")
  assert.equal(calcifer.fields.prompt, "one")
  assert.deepEqual(words(later.store), [[take, "two"], ["a", "one"]])
})

it("a draft whose take was missed for a moment goes once that take is there", async () => {
  const { store, calcifer, take, read, all } = await rendered(two())
  await all(); read(true); read(false); await all()
  assert.deepEqual(words(store), [[take, "two"], ["a", "one"]])
  read(true); await all()
  assert.deepEqual(words(store), [["a", "one"]])
  read(false); read(false, [{ number: 3, id: take }]); await all()
  assert.deepEqual(words(store), [["a", "one"]])
  assert.deepEqual(calcifer.takes.map(({ id }) => id), ["a"])
})

it("a returned draft that was written on is a draft of its own, and stays though its take lands after all", async () => {
  for (const other of [false, true]) {
    const { store, calcifer, take, read, all } = await rendered(two())
    await all(); read(true)
    store.cancelTake("hero", { id: take }); await all()
    const made = store.activeDraftOf("hero").createdAt
    store.setDraft("hero", "prompt", "two, in red")
    const own = store.activeDraftOf("hero")
    assert.ok(own.id !== take && own.createdAt === made, "its editor stays the same one")
    store.setDraft("hero", "prompt", "two, in red ink"); await all()
    assert.equal(store.activeDraftIdOf("hero"), own.id)
    if (other) { store.selectDraftTake("hero", "a"); await all() }
    read(false, [{ number: 3, id: take }]); await all()
    assert.deepEqual(words(store), [[own.id, "two, in red ink"], ["a", "one"]], `${other}`)
    assert.deepEqual(calcifer.takes.map(({ id }) => id).sort(), ["a", own.id].sort(), `${other}`)
  }
})

it("a returned draft stands where it was made, between an earlier and a later one, under a number of its own", async () => {
  const { store, calcifer, take, read, all } = await rendered(two())
  await all(); read(true)
  const later = await store.newDraftTake("hero"); await all()
  store.cancelTake("hero", { id: take }); await all()
  const drafts = (from) => from.draftStateOf("hero").drafts.map(({ id, number }) => [id, number])
  assert.deepEqual(drafts(store), [[later.id, 4], [take, 3], ["a", 2]])
  assert.equal(store.activeDraftIdOf("hero"), later.id)
  const { projectNodeTakes } = await vite.ssrLoadModule("/src/canvas/takeOrder.ts")
  const rail = projectNodeTakes(store.getById(ID), store.draftTakesOf("hero")).items
  assert.deepEqual(rail.filter(({ kind }) => kind === "draft").map(({ draft }) => draft.id), [later.id, take, "a"])
  const { store: again } = await page(structuredClone(calcifer))
  assert.deepEqual(drafts(again), [[later.id, 4], [take, 3], ["a", 2]])
})
