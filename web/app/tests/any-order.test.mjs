import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { QueryObserver } from "@tanstack/react-query"
import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
for (const kind of ["HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLTextAreaElement"]) globalThis[kind] ??= class {}
for (const kind of ["localStorage", "sessionStorage"]) Object.defineProperty(globalThis, kind, { value: { getItem: () => null, setItem() {}, removeItem() {} }, configurable: true })

let vite, Bridge, CanvasStore, Client, projectQuery, QueryClient, PLATFORM_FIELDS
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  ;({ Bridge } = await vite.ssrLoadModule("/src/app/Connection.tsx"))
  ;({ projectQuery } = await vite.ssrLoadModule("/src/api/queries.ts"))
  ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
  ;({ Client } = await vite.ssrLoadModule("/src/api/client.ts"))
  ;({ PLATFORM_FIELDS } = await vite.ssrLoadModule("/src/canvas/platformFields.ts"))
  ;({ QueryClient } = await vite.ssrLoadModule("@tanstack/react-query"))
})
after(() => vite.close())

const NAMES = ["hero", "far"]
const settled = () => new Promise((done) => setTimeout(done, 20))

/** What the person changed goes onto what's there now (cl-1684): here, one photo more. */
const morePhotos = (now, { fields }) => ({ photos: [...new Set([...now.photos, ...fields.photos])] })

/** Calcifer with two boxes that say `first`, and a page on it whose saves, reads and events each wait until the test lets them through. */
const open = async ({ first = { photos: [] }, tool, saved = morePhotos } = {}) => {
  const boxes = Object.fromEntries(NAMES.map((name) => [name, { fields: first, at: 1 }]))
  let seq = 1, told = 0
  const events = [], reads = [], saves = [], sent = [], queue = [], listeners = new Set()
  const row = (name) => ({ name, kind: "image", ...(boxes[name].unseen && { unseen: boxes[name].unseen }), ...(tool && { tool: tool.id }), etag: `${name} ${boxes[name].at}`, versions: 0, prefixes: [], takes: [], making: [], fields: structuredClone(boxes[name].fields) })
  const covered = () => ({ generation: "one", sequence: told })
  const change = (name, fields) => {
    seq++
    boxes[name] = { ...boxes[name], fields: { ...boxes[name].fields, ...fields }, at: seq }
    events.push({ type: "project.changed", id: "p", rev: `${seq}`, assets: [name], rows: [row(name)], gone: [], seq, heads: [`${seq}`], cursor: { generation: "one", sequence: ++told } })
  }
  // Something is said of a box though no one wrote it: a render's progress.
  const stir = (name) => events.push({ type: "project.changed", id: "p", rev: `s${told}`, assets: [name], rows: [row(name)], gone: [], seq, heads: [`${seq}`], cursor: { generation: "one", sequence: ++told } })
  /** A box is called otherwise from here on. */
  const rename = (from, to) => {
    seq++
    boxes[to] = { ...boxes[from], at: seq }
    delete boxes[from]
    events.push({ type: "project.changed", id: "p", rev: `${seq}`, assets: [to], rows: [row(to)], gone: [from], seq, heads: [`${seq}`], cursor: { generation: "one", sequence: ++told } })
  }
  const later = (list, make) => new Promise((answer) => { const said = make(); list.push(() => answer(said)) })
  const client = {
    moveCards: async () => ({ seq: 1 }),
    seen: () => new Promise((answer) => saves.push(() => answer())),
    deleteAsset: (_, name, write) => new Promise((answer) => {
      seq++
      delete boxes[name]
      const at = seq
      events.push({ type: "project.changed", id: "p", rev: `${seq}`, assets: [], rows: [], gone: [name], seq, heads: [`${seq}`], cursor: { generation: "one", sequence: ++told } })
      saves.push(() => { write.heard(at); answer({ name }) })
    }),
    rename: (_, from, to, write) => new Promise((answer) => {
      rename(from, to)
      const at = seq
      saves.push(() => { write.heard(at); answer({ from, to, versions: 0 }) })
    }),
    project: () => later(reads, () => ({ id: "p", name: "p", assets: NAMES.map(row), queue: [], entities: [], heads: [`${seq}`], seq, covered: covered() })),
    readAssets: (_, names) => later(reads, () => ({ found: names.map(row), gone: [], heads: [`${seq}`], seq, covered: covered() })),
    projectHead: () => later(reads, () => ({ id: "p", name: "p", assets: [], queue: [], heads: [`${seq}`], seq })),
    patchAsset: (_, name, body, write) => new Promise((answer) => {
      sent.push({ name, body: structuredClone(body) })
      change(name, saved(boxes[name].fields, body))
      const said = { name, etag: row(name).etag, was: "", heads: [`${seq}`], fields: row(name).fields }, at = seq
      saves.push(() => { write.heard(at); answer(said) })
    }),
  }
  const stream = { subscribe: (listener) => { listeners.add(listener); return () => listeners.delete(listener) }, setCursor() {}, whenShown: async () => {} }
  const queries = new QueryClient({ defaultOptions: { queries: { staleTime: Infinity, retry: false } } })
  const bridge = new Bridge(queries, client, stream, new Map(), () => {})
  listeners.add(bridge.handle)
  const store = new CanvasStore(client, { add: (action) => queue.push(action) }, "p")
  store.attach(new Proxy({}, { get: () => () => undefined }))
  store.ports = { ...store.ports, readAgain: (names, fresh) => bridge.readAgain("p", names, fresh), forget: (names) => bridge.forget("p", names), forgotten: (names) => bridge.forgotten("p", names), onFirstRead() {} }
  if (tool) store.addTools([tool])
  store.applyCanvas(Object.fromEntries(NAMES.map((name) => [name, { x: 0, y: 0 }])))
  const observer = new QueryObserver(queries, projectQuery(client, stream, "p"))
  const shown = Object.fromEntries(NAMES.map((name) => [name, []]))
  observer.subscribe(({ data }) => {
    if (!data) return
    store.applyState(data)
    look()
  })
  const look = () => { for (const name of NAMES) shown[name].push([...(store.valueOf(name, "photos") ?? [])]) }
  let going
  /** The next in the queue goes, `beside` one that's still on its way too. */
  const send = (beside) => {
    if ((going && beside !== true) || !queue.length) return
    const action = queue.shift()
    let at
    going = action.send(undefined, "k", (revision) => { at = revision }).then((said) => { action.done(said, at); going = undefined; look() })
  }
  const add = (name, photo) => { void store.setFields(name, { photos: [...(store.valueOf(name, "photos") ?? []), photo] }); look() }
  await settled()
  reads.shift()()
  await settled()
  for (send(); going || queue.length; send()) await settled()
  return { boxes, events, reads, saves, sent, change, stir, send, add, shown, store, look, say: () => { const event = events.shift(); if (event) for (const listener of [...listeners]) listener(event) }, busy: () => going || queue.length }
}

it("never shows a box as it was before what it has shown, in any order of saves, reads and events", async () => {
  for (const seed of [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1255]) {
    let state = seed * 2654435761 % 2 ** 32
    const any = (of) => { state = (state * 1664525 + 1013904223) % 2 ** 32; return Math.floor(state / 2 ** 32 * of) }
    const page = await open()
    let photo = 0
    const steps = [
      () => page.add(NAMES[any(2)], `mine${++photo}`),
      () => { const name = NAMES[any(2)]; page.change(name, { photos: [...page.boxes[name].fields.photos, `theirs${++photo}`] }) },
      () => page.stir(NAMES[any(2)]),
      page.send, page.send, page.say, page.say,
      () => page.saves.shift()?.(),
      () => page.reads.splice(any(page.reads.length), 1)[0]?.(),
    ]
    for (let i = 0; i < 40; i++) {
      steps[any(steps.length)]()
      if (any(3) === 0) await settled()
    }
    // A photo is only ever added here: one shown and then missing means that an older state was shown.
    while (page.events.length || page.busy() || page.saves.length || page.reads.length) {
      page.send(); page.say(); page.saves.shift()?.(); page.reads.shift()?.()
      await settled()
    }
    await settled()
    for (const name of NAMES) {
      for (const [i, now] of page.shown[name].entries()) {
        const gone = i ? page.shown[name][i - 1].filter((one) => !now.includes(one)) : []
        assert.deepEqual(gone, [], `seed ${seed}: ${name} lost ${gone} at ${i}`)
      }
      assert.deepEqual([...page.store.valueOf(name, "photos")].sort(), [...page.boxes[name].fields.photos].sort(), `seed ${seed}: ${name} at the end`)
    }
  }
})

const cut = (...clips) => ({ tracks: [{ clips: clips.map((clip) => ({ clip })) }] })
const hero = (...raws) => ({ raws, looks: [{ id: "default", name: "Default", prompt: "", takes: [] }] })
/** By type of field, and of the fields every box can have by name: what a box says, what the person makes of it, and what stands once another
 *  writer has changed it after that. */
const KINDS = {
  words: ["a", "a b", "a b, and theirs"],
  prompt: ["a fox", "a red fox", "a red fox at dusk"],
  toggle: [false, true, false],
  number: [1, 2, 3],
  choice: ["one", "two", "three"],
  shape: ["1:1", "4:3", "16:9"],
  slot: ["<a>", "<b>", "<theirs>"],
  group: [[{ ref: "a" }, { ref: "b" }], [{ ref: "b" }], [{ ref: "b" }, { ref: "theirs" }]],
  seed: [1, 2, 3],
  timeline: [cut("<a>", "<b>"), cut("<b>"), cut("<b>", "<theirs>")],
  mapping: [{ a: 1 }, { a: 2 }, { a: 2, theirs: 1 }],
  node_kind: ["image", "video", "audio"],
  asset_type: ["", "character", "look"],
  description: ["a", "a b", "a b, and theirs"],
  character: [hero("<a>", "<b>"), hero("<b>"), hero("<b>", "<theirs>")],
  video_timeline: [cut("<a>", "<b>"), cut("<b>"), cut("<b>", "<theirs>")],
  scene: [{ people: { Orla: {} } }, { people: { Orla: { pose: "sits" } } }, { people: { Orla: { pose: "sits" }, Theirs: {} } }],
  starred: [false, true, false],
  selected_version: [1, 2, 3],
  selected_version_id: ["a", "b", "theirs"],
  face_identity: [{ raws: ["<a>"] }, { raws: [] }, { raws: ["<theirs>"] }],
  edit_frame: [{ preserve_interior: false }, { preserve_interior: true }, { preserve_interior: true, theirs: 1 }],
}

it("has a second writer for each kind of field, so that none is left out", () => {
  const types = /export type FieldType = ([^;]+);/.exec(readFileSync(new URL("../src/api/calcifer.ts", import.meta.url), "utf8"))[1].split(" | ").map((said) => JSON.parse(said))
  assert.ok(types.length > 5, `${types}`)
  assert.deepEqual([...types, ...PLATFORM_FIELDS].filter((kind) => !(kind in KINDS)), [], "a kind of field with no second writer in KINDS")
})

/** What comes late of a save here and of another writer's change right after it. The read after the save always does, and brings only the save. */
const ORDERS = {
  "the answer after the save's own event": ["own event", "answer", "theirs", "their event"],
  "the answer after both events": ["own event", "theirs", "their event", "answer"],
  "both events after the answer": ["answer", "theirs", "own event", "their event"],
  "the answer between the events, which both come late": ["theirs", "own event", "answer", "their event"],
}

it("shows what another writer made of a field just saved here, whatever comes late", async () => {
  for (const [order, steps] of Object.entries(ORDERS)) for (const [kind, [was, mine, both]] of Object.entries(KINDS)) {
    const field = PLATFORM_FIELDS.includes(kind) ? kind : `a_${kind}`
    const tool = { id: "a/paint", label: "Paint", name: "Paint", makes: "image", fields: PLATFORM_FIELDS.includes(kind) ? [] : [{ field, type: kind, label: kind }] }
    const page = await open({ first: { [field]: was }, tool, saved: () => ({ [field]: mine }) })
    const says = () => page.store.valueOf("hero", field)
    void page.store.setFields("hero", { [field]: mine })
    page.send()
    assert.equal(page.saves.length, 1, `${kind} is saved`)
    const does = { "own event": page.say, "their event": page.say, answer: () => page.saves.shift()(), theirs: () => page.change("hero", { [field]: both }) }
    for (const step of steps) {
      does[step]()
      await settled()
      if (step !== steps.at(-1) && !(step === "their event")) assert.deepEqual(says(), mine, `${kind}, ${order}: ${step}`)
    }
    assert.deepEqual(says(), both, `${kind}, ${order}`)
    while (page.reads.length) { page.reads.shift()(); await settled() }
    assert.deepEqual(says(), both, `${kind}, ${order}, after the late read`)
  }
})

/** Every method of the page's client that a change goes by. */
const WRITES = {
  patchDraft: (client, write) => client.patchDraft("p", "hero", "d", { active: true }, write),
  patchProjectView: (client, write) => client.patchProjectView("p", {}, write),
  import: (client, write) => client.import("p", "key", {}, write),
  approve: (client, write) => client.approve("p", "hero", "1", write),
  unpin: (client, write) => client.unpin("p", "hero", write),
  render: (client, write) => client.render("p", ["hero"], [], "key", {}, write),
  chatWork: (client, write) => client.chatWork("p", "hero", { say: "go_on", answer: "a", on: [] }, write),
  tellAssistant: (client, write) => client.tellAssistant("p", { take: "t", text: "And then?" }, write),
  lineUp: (client, write) => client.lineUp("p", "chat", { take: "t", text: "And then?" }, write),
  changeMessage: (client, write) => client.changeMessage("p", "chat", "t", { text: "Then what?" }, write),
  sendDirectorMessage: (client, write) => client.sendDirectorMessage("p", "hero", { message: "Add a shot", on: [] }, write),
  stopDirector: (client, write) => client.stopDirector("p", "hero", write),
  clearDirectorThread: (client, write) => client.clearDirectorThread("p", "hero", write),
  startDirectorLoop: (client, write) => client.startDirectorLoop("p", "hero", { proposal_id: "prop-1" }, undefined, write),
  pauseDirectorLoop: (client, write) => client.pauseDirectorLoop("p", "hero", write),
  resumeDirectorLoop: (client, write) => client.resumeDirectorLoop("p", "hero", {}, write),
  toggleDirectorLoop: (client, write) => client.toggleDirectorLoop("p", "hero", { enabled: true }, write),
  newAsset: (client, write) => client.newAsset("p", "key", {}, write),
  copies: (client, write) => client.copies("p", "key", {}, write),
  patchAsset: (client, write) => client.patchAsset("p", "hero", { fields: {} }, write),
  deleteAsset: (client, write) => client.deleteAsset("p", "hero", write),
  addVersion: (client, write) => client.addVersion("p", "hero", "sha256:a", write),
  discardVersion: (client, write) => client.discardVersion("p", "hero", 1, write),
  chooseShotFilm: (client, write) => client.chooseShotFilm("p", "hero", "film-1", write),
  discardShotFilm: (client, write) => client.discardShotFilm("p", "hero", "film-1", write),
  seen: (client, write) => client.seen("p", "hero", 1, write),
  putDraft: (client, write) => client.putDraft("p", "hero", "a", null, write),
  cropAsset: (client, write) => client.cropAsset("p", "hero", {}, write),
  undo: (client, write) => client.undo("p", {}, write),
  redo: (client, write) => client.redo("p", {}, write),
  restoreDeleted: (client, write) => client.restoreDeleted("p", "e.hero.1", write),
  rename: (client, write) => client.rename("p", "hero", "heroine", write),
  moveCards: (client, write) => client.moveCards("p", {}, {}, write),
}

it("tells every change the revision its own answer names, by the page's real client", async () => {
  // Calcifer names one in its answer to each write with a key.
  const transport = { fetch: async (_, init) => new Response("{}", { headers: new Headers(init.headers).has("Idempotency-Key") ? { "Cozy-Revision": "7" } : {} }) }
  const client = new Client(transport, { signedOut() {}, attempt() {} })
  const source = readFileSync(new URL("../src/api/client.ts", import.meta.url), "utf8")
  const takes = [...source.matchAll(/^  (?:async )?(\w+)\(((?:[^()]|\([^()]*\))*)\): [^\n]*\{$/gm)].flatMap(([, name, given]) => (/\bWrite(InTurn)?\b/.test(given) ? [name] : []))
  assert.deepEqual(takes.sort(), Object.keys(WRITES).sort(), "each method that takes a Write is in WRITES")
  const silent = []
  for (const [name, ask] of Object.entries(WRITES)) {
    const heard = []
    await ask(client, { once: new AbortController().signal, action: "k", heard: (at) => heard.push(at) })
    if (heard.join() !== "7") silent.push(name)
  }
  // Said twice they are said once, so they have no key: what they change is settled by a row that has it.
  assert.deepEqual(silent, ["seen", "putDraft"])
})

it("lets each answer settle its own change, though one of a later change came first", async () => {
  // A rename: what its box's row brought meanwhile is shown once the rename is answered.
  const renaming = await open()
  renaming.store.rename(renaming.store.get("hero").id, "heroine")
  renaming.send()
  renaming.change("heroine", { photos: ["theirs"] })
  renaming.add("far", "mine")
  renaming.send(true)
  renaming.say(), renaming.say(), renaming.say()
  renaming.saves.pop()()
  await settled()
  renaming.saves.pop()()
  await settled()
  assert.deepEqual(renaming.store.valueOf("heroine", "photos"), ["theirs"])

  // A delete, and another writer's box by that name since.
  const deleting = await open()
  deleting.store.remove(["hero"])
  deleting.send()
  deleting.boxes.hero = { fields: {}, at: 0 }
  deleting.change("hero", { photos: ["theirs"] })
  deleting.add("far", "mine")
  deleting.send(true)
  deleting.say(), deleting.say(), deleting.say()
  deleting.saves.pop()()
  await settled()
  deleting.saves.pop()()
  await settled()
  assert.deepEqual(deleting.store.valueOf("hero", "photos"), ["theirs"])
})

it("keeps a change whose answer names no revision until a row has it", async () => {
  const page = await open()
  page.boxes.hero.unseen = [1, 2]
  page.stir("hero")
  page.say()
  await settled()
  const dots = () => page.store.get("hero").asset.unseen ?? []
  page.store.markSeen("hero", 1)
  page.send()
  page.saves.shift()()
  await settled()
  assert.deepEqual(dots(), [2], "after its answer")
  // Another take lands meanwhile, in a row from before the first was looked at.
  page.boxes.hero.unseen = [1, 2, 3]
  page.change("hero", { photos: ["theirs"] })
  page.say()
  await settled()
  assert.deepEqual(dots(), [2, 3], "beside a take that landed since")
  page.boxes.hero.unseen = [2, 3]
  page.stir("hero")
  page.say()
  await settled()
  assert.deepEqual([dots(), page.store.get("hero").overlay.kind], [[2, 3], "idle"])
})

it("saves a change made during a rename by what's shown, not by what came meanwhile and isn't shown yet", async () => {
  const [was] = KINDS.character
  const page = await open({ first: { character: was }, saved: (now, { fields }) => fields })
  page.store.rename(page.store.get("hero").id, "heroine")
  page.change("hero", { character: hero("<a>", "<b>", "<theirs>") })
  page.say()
  await settled()
  assert.deepEqual(page.store.valueOf("heroine", "character"), was, "held back while the rename is on its way")
  void page.store.setFields("heroine", { character: hero("<b>") })
  for (let i = 0; i < 2; i++) {
    page.send()
    page.saves.shift()()
    await settled()
  }
  assert.deepEqual(page.sent.at(-1), { name: "heroine", body: { fields: { character: hero("<b>") }, made_on: { character: ["1"] } } })
})

it("keeps what was saved when news of the same box comes that was told before", async () => {
  const page = await open()
  page.stir("hero")
  page.add("hero", "mine")
  page.send()
  page.saves.shift()()
  await settled()
  page.say()
  await settled()
  assert.deepEqual(page.store.valueOf("hero", "photos"), ["mine"])
})
