import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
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

let vite, CanvasStore, ApiError, carried, edits, merge, mergedOf, selectedIn
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  ;({ CanvasStore } = await vite.ssrLoadModule("/src/canvas/CanvasStore.ts"))
  ;({ carried, edits, merge, mergedOf, selectedIn } = await vite.ssrLoadModule("/src/canvas/words.ts"))
  ;({ ApiError } = await vite.ssrLoadModule("/src/api/client.ts"))
})
after(() => vite.close())

it("what's selected stays selected as the words change under it", () => {
  const at = (from, to, anchor, focus) => { const now = selectedIn(from, to, { anchor, focus }); return to.slice(Math.min(now.anchor, now.focus), Math.max(now.anchor, now.focus)) }
  const [old, chip] = ["A red boat.", "<edit:self.2> A red boat."]
  assert.equal(at(chip, old, 0, chip.length), old)
  assert.equal(at(old, chip, old.length, 0), chip)
  assert.equal(at(old, "A red boat at night.", 0, old.length), "A red boat at night.")
  assert.equal(at(old, chip, 2, 5), "red")
  assert.deepEqual(selectedIn(old, chip, { anchor: 5, focus: 2 }), { anchor: 19, focus: 16 })
})

let chosen = 0

/** Calcifer with one box, `hero`: it knows a row by its id, so what's typed goes to its row, or the whole request is refused. A choice is refused the first time. */
const serving = () => {
  const now = { at: 0, prompt: "p", rows: [["r0", "a fox"], ["r1", "it rains"], ["r2", "the end"]] }
  const was = []
  const pages = []
  const refused = new Set()
  const changed = (next, own) => {
    Object.assign(now, next, { at: now.at + 1 })
    was.push(structuredClone(now))
    for (const page of pages) if (page !== own) page.news.push({ row: said() })
  }
  const said = () => ({
    heads: [`${now.at}`],
    asset: { name: "hero", kind: "image", tool: "a/paint", etag: `e${now.at}`, versions: 0, prefixes: [], takes: [], making: [], fields: { prompt: now.prompt, shots: now.rows.map(([, prompt]) => ({ prompt, duration: 4 })) } },
  })
  was.push(structuredClone(now))
  const patch = (body, own) => {
    const next = structuredClone(now)
    const { choice } = body.fields
    if (choice && !refused.has(choice)) {
      refused.add(choice)
      throw new ApiError(400, { kind: "validation", code: "refused", message: "This box can't use it yet." })
    }
    const base = was[body.typed?.heads[0]]
    const put = (then, splices, is) => merge(then, splices.reduce((text, { at, delete: cut, insert }) => text.slice(0, at) + insert + text.slice(at + cut), then), is)
    for (const [path, splices] of Object.entries(body.typed?.fields ?? {})) {
      const [field, index] = path.split(".")
      if (field === "prompt") { next.prompt = put(base.prompt, splices, next.prompt); continue }
      const [id, then] = base.rows[index]
      const row = next.rows.find((row) => row[0] === id)
      if (!row) throw new ApiError(409, { kind: "conflict", code: "words_moved", message: `The row that ${path} was in is gone.` })
      row[1] = put(then, splices, row[1])
    }
    if ("prompt" in body.fields) next.prompt = body.fields.prompt
    if (body.fields.shots) next.rows = body.fields.shots.map(({ prompt }, at) => next.rows.find((row) => row[1] === prompt) ?? [`n${now.at}-${at}`, prompt])
    changed(next, own)
    const { heads, asset } = said()
    return { name: "hero", etag: asset.etag, heads, fields: asset.fields }
  }
  return { now, said, patch, pages, remove: (at) => changed({ rows: now.rows.toSpliced(at, 1) }) }
}

/** A window on it. A write goes in steps: `go` builds and sends it, `take` is Calcifer doing it, `answer` its answer; `hear` is the next news or read. While it's `unread`, a refused write can't read the box. */
const page = (calcifer) => {
  const [queue, notes, news] = [[], [], []]
  const own = { news, unread: false }
  let held, asking, going, wrote = 0
  const client = {
    patchAsset: (_project, _name, body) => new Promise((yes, no) => { held = { body, yes, no } }),
    readAssets: () => new Promise((yes, no) => {
      const { heads, asset } = calcifer.said()
      asking = () => (own.unread ? no(new TypeError("Failed to fetch")) : yes({ found: [asset], gone: [], heads }))
    }),
  }
  const store = new CanvasStore(client, { add: (action) => queue.push(action) }, "p")
  store.here = (text, error) => notes.push(error?.body?.code ?? text)
  store.attach(new Proxy({}, { get: () => () => undefined }))
  store.ports = { ...store.ports, readAgain() { news.push({ row: calcifer.said() }) }, onFirstRead() {} }
  store.applyCanvas({ hero: { x: 0, y: 0 } })
  const hear = () => {
    if (!news.length) return
    const { row: { heads, asset } } = news.shift()
    store.applyState({ id: "p", name: "p", assets: [asset], queue: [], entities: [], heads, seq: Number(heads[0]) })
  }
  news.push({ row: calcifer.said() })
  hear()
  const go = () => {
    if (going || !queue.length) return
    held = undefined
    const action = queue.shift()
    going = { action, said: action.send(undefined, { action: "k" }) }
    going.said.catch(() => {})
  }
  const take = () => {
    if (!going || going.taken) return
    going.taken = true
    if (!held) return // nothing of it had changed, so nothing was sent
    try { held.yes(calcifer.patch(held.body, own)) } catch (error) { if (!(error instanceof ApiError)) throw error; held.no(error) }
    wrote = calcifer.now.at
  }
  const answer = async () => {
    if (!going?.taken) return
    const { action, said } = going
    await new Promise((done) => setImmediate(done))
    asking?.()
    asking = going = undefined
    await said.then((said) => action.done(said, wrote), (error) => action.refused(error, wrote))
  }
  const settle = async () => { while (going || queue.length) { go(); take(); await answer() } }
  const type = (field, value) => { store.setDraft("hero", field, value); void store.save("hero") }
  const rows = () => store.valueOf("hero", "shots").map(({ prompt }) => prompt)
  const typeRow = (at, prompt) => type("shots", store.valueOf("hero", "shots").map((row, i) => (i === at ? { ...row, prompt } : row)))
  calcifer.pages.push(own)
  return { store, own, notes, news, hear, go, take, answer, settle, type, typeRow, rows, prompt: () => store.valueOf("hero", "prompt"), choose: () => void store.setField("hero", "choice", `c${++chosen}`) }
}

it("has the edits of a change, and two changes together, as Calcifer has them", () => {
  const cases = JSON.parse(readFileSync(new URL("../../../crates/calcifer/src/project/edits.json", import.meta.url), "utf8"))
  for (const { from, to, edits: right } of cases.edits) assert.deepEqual(edits(from, to), right, `${from} -> ${to}`)
  for (const { from, one, other, merged } of cases.merged) assert.deepEqual([merge(from, one, other), merge(from, other, one)], [merged, merged])
  const said = (made, turned = false) => (typeof made === "string" ? (turned ? { one: "other", other: "one" }[made] ?? made : made) : made.one && made.other ? "both anew" : made.one !== turned ? "one anew" : "other anew")
  for (const { from, one, other, made } of cases.two) if (made === "same") assert.equal(mergedOf(from, one, other), "one")
  else assert.deepEqual([said(mergedOf(from, one, other)), said(mergedOf(from, other, one), true)], [made, made], `${from} -> ${one} | ${other}`)
})

it("keeps the caret where it was in the words when both ends change", () => {
  const at = (from, to) => { const [was, right] = [from, to].map((text) => text.indexOf("|")); assert.equal(carried(from.replace("|", ""), to.replace("|", ""), was), right, `${from} -> ${to}`) }
  at("a re|fox on a pier", "at dusk, a re|fox on a pier, in rain")
  at("a fox on a pier|", "at dusk, a fox on a pier|, in rain")
  at("🦊 a |fox", "🌙🌙 a |fox, in rain")
  at("a red| fox", "a blue| fox")
  at("a fo|x on a pier", "a fo|g on a pier")
  at("a red fox| on a pier", "a red |on a pier")
})

for (const first of ["the news", "the save"]) {
  it(`puts words typed at both ends around what another window wrote between, ${first} first`, async () => {
    const calcifer = serving(), a = page(calcifer), b = page(calcifer), both = "at dusk, a red fox on a pier, in rain"
    a.type("prompt", "a fox on a pier")
    await a.settle()
    for (const one of [a, b]) one.hear()
    b.type("prompt", "a red fox on a pier")
    await b.settle()
    a.store.setDraft("hero", "prompt", "at dusk, a fox on a pier, in rain")
    if (first === "the news") a.hear()
    const shown = a.prompt()
    void a.store.save("hero")
    await a.settle()
    while (a.news.length) a.hear()
    assert.deepEqual([shown, calcifer.now.prompt, a.prompt()], [first === "the news" ? both : "at dusk, a fox on a pier, in rain", both, both])
  })
}

const standing = ({ now }) => [now.prompt, now.rows.map(([, prompt]) => prompt)]

for (const gone of [1, 2]) {
  for (const first of ["the news", "the refusal"]) {
    it(`saves what's typed after row ${gone + 1} was removed under an edit, ${first} first`, async () => {
      const calcifer = serving(), { notes, hear, settle, type, typeRow, rows } = page(calcifer)
      typeRow(gone, "typed")
      calcifer.remove(gone)
      if (first === "the news") hear()
      await settle()
      if (first === "the refusal") hear()
      assert.equal(rows()[gone], "typed")
      type("prompt", "p, and more")
      await settle()
      hear()
      typeRow(0, "a fox, fast")
      await settle()
      assert.deepEqual([...standing(calcifer), notes], ["p, and more", ["a fox, fast", "it rains", "the end"].with(gone, "typed"), ["words_moved"]])
    })
  }
}

it("keeps a save that was answered just before the refusal", async () => {
  const calcifer = serving(), { notes, hear, go, take, answer, settle, type, typeRow } = page(calcifer)
  typeRow(1, "it rains hard")
  go(); take()
  typeRow(1, "it rains hard and long")
  calcifer.remove(1)
  await answer()
  await settle()
  hear(); hear()
  type("prompt", "p, and more")
  await settle()
  assert.deepEqual([...standing(calcifer), notes], ["p, and more", ["a fox", "it rains hard and long", "the end"], ["words_moved"]])
})

it("puts nothing in twice when a choice is refused right after a save", async () => {
  const calcifer = serving(), { notes, choose, settle, type } = page(calcifer)
  type("prompt", "p, a red fox")
  choose()
  await settle()
  type("prompt", "p, a red fox in snow")
  await settle()
  assert.deepEqual([calcifer.now.prompt, notes], ["p, a red fox in snow", ["refused"]])
})

it("keeps another window's words in a field with nothing typed in it, though their news comes after a refusal", async () => {
  const calcifer = serving(), a = page(calcifer), b = page(calcifer)
  a.type("prompt", "p one")
  await a.settle()
  for (const one of [a, b]) one.hear()
  b.type("prompt", "p one, from B")
  await b.settle()
  a.typeRow(1, "it rains hard")
  calcifer.remove(1)
  await a.settle()
  a.type("prompt", `${a.prompt()}!`)
  await a.settle()
  while (a.news.length) a.hear()
  assert.deepEqual([...standing(calcifer), a.prompt(), a.notes], ["p one!, from B", ["a fox", "it rains hard", "the end"], "p one!, from B", ["words_moved"]])
})

it("saves another window's words once when they come while a save is on its way", async () => {
  const calcifer = serving(), a = page(calcifer), b = page(calcifer)
  a.type("prompt", "p one")
  await a.settle()
  for (const one of [a, b]) one.hear()
  a.typeRow(1, "it rains hard")
  a.go()
  b.type("prompt", "p one, from B")
  await b.settle()
  a.hear()
  a.type("prompt", `${a.prompt()}!`)
  await a.settle()
  while (a.news.length) a.hear()
  assert.deepEqual([...standing(calcifer), a.prompt()], ["p one, from B!", ["a fox", "it rains hard", "the end"], "p one, from B!"])
})

it("puts what's typed where it was typed when another window's words are held back", async () => {
  const calcifer = serving(), a = page(calcifer), b = page(calcifer)
  a.type("prompt", "p one")
  await a.settle()
  for (const one of [a, b]) one.hear()
  a.store.pinAutoSetup("hero", { tool: "a/other", fields: { steps: 8 } })
  a.go()
  b.type("prompt", "From B: p one")
  await b.settle()
  a.hear()
  assert.equal(a.prompt(), "p one")
  a.type("prompt", "p one!")
  await a.settle()
  while (a.news.length) a.hear()
  assert.deepEqual([calcifer.now.prompt, a.prompt()], ["From B: p one!", "From B: p one!"])
})

it("keeps what was saved when news of another box comes that was told before", async () => {
  const calcifer = serving(), { store, type, settle, prompt } = page(calcifer)
  const before = calcifer.said()
  type("prompt", "p, and more")
  await settle()
  const other = { ...before.asset, name: "other", etag: "o1" }
  store.applyState({ id: "p", name: "p", assets: [before.asset, other], queue: [], entities: [], heads: before.heads, seq: 0, seqOf: { other: 1 } })
  assert.equal(prompt(), "p, and more")
})

it("says that what's typed is lost with a box that was deleted, and only then", async () => {
  const { past, remove } = await vite.ssrLoadModule("/src/ui/notes.ts")
  for (const [does, said] of [[() => {}, []], [({ type }) => type("prompt", "p, and more"), ["hero was deleted, and what you typed in it is lost"]], [async ({ type, settle }) => { type("prompt", "p, and more"); await settle() }, []]]) {
    const hers = page(serving())
    await does(hers)
    hers.store.applyState({ id: "p", name: "p", assets: [], queue: [], entities: [], heads: ["9"], seq: 9 })
    assert.deepEqual(past.get().map((note) => note.message), said)
    remove(...past.get().map(({ id }) => id))
  }
})

it("keeps what's typed when the box can't be read after a refusal", async () => {
  const calcifer = serving(), { own, notes, hear, settle, type, typeRow, rows } = page(calcifer)
  own.unread = true
  typeRow(1, "it rains hard")
  calcifer.remove(1)
  await settle()
  assert.deepEqual([rows(), notes], [["a fox", "it rains hard", "the end"], ["words_moved"]])
  own.unread = false
  type("prompt", "p, and more")
  await settle()
  while (own.news.length) hear()
  type("prompt", "p, and more.")
  await settle()
  assert.deepEqual(standing(calcifer), ["p, and more.", ["a fox", "it rains hard", "the end"]])
})

it("saves each letter once, in any order of typing, saving, refusals and news in two windows", async () => {
  // Only one window types in the rows: a page knows a row by its words, so one that both changed can come twice once another is removed.
  const steps = ["row", "row", "prompt", "prompt", "go", "take", "answer", "answer", "remove"]
  const wrong = []
  let refusals = 0
  for (let seed = 1; seed <= 1000; seed++) {
    let rolled = seed * 7919
    const below = (n) => { rolled = (Math.imul(rolled, 1664525) + 1013904223) >>> 0; return Math.floor((rolled / 2 ** 32) * n) }
    const calcifer = serving(), windows = [page(calcifer), page(calcifer)]
    const log = [], typed = [], saved = new Set(), removed = new Set()
    const look = () => { for (const [letter] of JSON.stringify(standing(calcifer)).matchAll(/[A-Z]/g)) saved.add(letter) }
    // In every other run news is rare and only the newest is heard, as when a laptop wakes, in windows that have typed in both fields before.
    const late = seed % 2 === 0, next = [...steps, ...(late ? ["go", "take", "answer", "hear"] : ["hear", "hear", "hear", "choose"])]
    const skip = ({ news }) => { if (late) news.splice(0, news.length - 1) }
    const hearAll = () => { for (const one of windows) for (skip(one); one.news.length;) one.hear() }
    if (late) {
      windows[0].typeRow(0, "a fox.")
      for (const one of windows) {
        one.type("prompt", `${one.prompt()}.`)
        await one.settle()
        hearAll()
      }
    }
    for (let i = 0; i < 24; i++) {
      const what = next[below(next.length)], w = below(2), one = windows[w], letter = String.fromCharCode(65 + typed.length)
      let more = ""
      one.own.unread = below(4) === 0
      if (what === "row") {
        const rows = windows[0].rows()
        if (!rows.length) continue
        const at = below(rows.length)
        windows[0].typeRow(at, rows[at] + letter)
        typed.push(letter)
        more = `${at} ${letter}`
      } else if (what === "prompt") {
        one.type("prompt", one.prompt() + letter)
        typed.push(letter)
        more = letter
      } else if (what === "remove") {
        if (!calcifer.now.rows.length) continue
        const at = below(calcifer.now.rows.length)
        more = calcifer.now.rows[at][1]
        for (const [letter] of more.matchAll(/[A-Z]/g)) removed.add(letter)
        calcifer.remove(at)
      } else {
        if (what === "hear") skip(one)
        await one[what]()
      }
      look()
      log.push(`${w} ${what} ${more}`.trim())
    }
    // What a refusal gave back is saved with the next words.
    for (const end of ["", ".", "."]) {
      for (const one of windows) {
        one.own.unread = false
        if (end) one.type("prompt", one.prompt() + end)
        await one.settle()
        look()
        hearAll()
      }
    }
    const all = standing(calcifer), times = (letter) => JSON.stringify(all).split(letter).length - 1
    const never = typed.filter((letter) => !saved.has(letter)), lost = typed.filter((letter) => !times(letter) && !removed.has(letter)), twice = typed.filter((letter) => times(letter) > 1)
    const screens = windows.map((one) => [one.prompt(), one.rows()])
    refusals += windows.flatMap(({ notes }) => notes).length
    if (never.length || lost.length || twice.length || JSON.stringify(screens) !== JSON.stringify([all, all])) wrong.push({ seed, log, never, lost, twice, all, screens })
  }
  assert.ok(refusals > 1000)
  assert.deepEqual(wrong, [])
})
