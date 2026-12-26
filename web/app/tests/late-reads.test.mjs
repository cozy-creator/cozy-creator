import assert from "node:assert/strict"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { QueryObserver } from "@tanstack/react-query"
import { createServer } from "vite"

globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
for (const kind of ["HTMLElement", "HTMLInputElement", "HTMLSelectElement", "HTMLTextAreaElement"]) globalThis[kind] ??= class {}
for (const kind of ["localStorage", "sessionStorage"]) Object.defineProperty(globalThis, kind, { value: { getItem: () => null, setItem() {}, removeItem() {} }, configurable: true })

let vite, Bridge, projectQuery, QueryClient
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  ;({ Bridge } = await vite.ssrLoadModule("/src/app/Connection.tsx"))
  ;({ projectQuery } = await vite.ssrLoadModule("/src/api/queries.ts"))
  ;({ QueryClient } = await vite.ssrLoadModule("@tanstack/react-query"))
})
after(() => vite.close())

const at = (sequence, generation = "one") => ({ generation, sequence })
const box = (name, photos) => ({ name, kind: "image", fields: { photos } })
/** A project as Calcifer reads it at `sequence`, with `boxes`. */
const whole = (sequence, ...boxes) => ({ id: "p", assets: boxes, queue: [], heads: [`h${sequence}`], seq: sequence, covered: at(sequence) })
/** What the stream says as `rows` changed and `gone` went. */
const changed = (cursor, rows, gone = []) => ({ type: "project.changed", id: "p", rev: `${cursor.sequence}`, cursor, assets: rows.map(({ name }) => name), rows, gone, seq: cursor.sequence, heads: [`h${cursor.sequence}`] })
/** Of more boxes than one event names. */
const many = (cursor) => ({ type: "project.changed", id: "p", rev: `${cursor.sequence}`, cursor, whole: true })

/** A page with project `p` open. Each read waits in `asked` until the test answers it, and `say` is the stream. */
const page = async (first) => {
  const listeners = new Set(), asked = []
  const wait = (what) => new Promise((answer, refuse) => asked.push({ what, answer, refuse }))
  const stream = { subscribe: (listener) => { listeners.add(listener); return () => listeners.delete(listener) }, setCursor() {}, whenShown: async () => {} }
  const client = { project: () => wait("whole"), readAssets: (_, names) => wait(names.join()), projectHead: async () => undefined }
  const queries = new QueryClient({ defaultOptions: { queries: { staleTime: Infinity, retry: false } } })
  const bridge = new Bridge(queries, client, stream, new Map(), () => {})
  listeners.add(bridge.handle)
  const until = async (there) => {
    for (let rounds = 0; !there(); rounds++) {
      assert.ok(rounds < 5000, `never came: ${there}`)
      await new Promise((done) => setTimeout(done))
    }
  }
  const observer = new QueryObserver(queries, projectQuery(client, stream, "p"))
  observer.subscribe(() => {})
  const states = []
  queries.getQueryCache().subscribe(({ type, query }) => { if (type === "updated" && query.state.data) states.push(query.state.data) })
  const state = () => queries.getQueryData(["project", "p"])
  const next = async (what) => { await until(() => asked.length); const read = asked.shift(); assert.equal(read.what, what); return read }
  const say = (event) => { for (const listener of [...listeners]) listener(event) }
  if (first) { (await next("whole")).answer(first); await until(state) }
  return { bridge, listeners, say, next, state, states, until, photos: (name) => state()?.assets.find((asset) => asset.name === name)?.fields.photos, heads: (name) => state().headsOf?.[name] }
}

it("keeps what the stream said of a box after a read of it that's answered later", async () => {
  const { bridge, say, next, state, until, photos, heads, listeners } = await page(whole(1, box("hero", ["n1", "n2"]), box("other", ["a"])))
  bridge.readAgain("p", ["hero", "other"])
  const late = await next("hero,other")
  say(changed(at(3), [box("hero", ["n1", "n2", "hat"])]))
  await until(() => photos("hero").includes("hat"))
  late.answer({ found: [box("hero", ["n1", "n2"]), box("other", ["b"])], gone: [], heads: ["h2"], seq: 2, covered: at(2) })
  await until(() => photos("other")[0] === "b")
  assert.deepEqual(photos("hero"), ["n1", "n2", "hat"])
  assert.deepEqual([heads("hero"), heads("other")], [["h3"], ["h2"]])
  assert.equal(listeners.size, 1)
  // A read that covers what the stream said is the newer one.
  bridge.readAgain("p", ["hero"])
  const read = await next("hero")
  say(changed(at(4), [box("hero", ["hat"])]))
  read.answer({ found: [box("hero", ["hat", "n9"])], gone: [], heads: ["h5"], seq: 5, covered: at(5) })
  await until(() => photos("hero").includes("n9"))
})

it("brings no box back that went during a read, and keeps one made again under its name", async () => {
  const { bridge, say, next, until, photos } = await page(whole(1, box("hero", ["n1"]), box("other", ["a"])))
  bridge.readAgain("p", ["hero", "other"])
  const late = await next("hero,other")
  say(changed(at(3), [], ["hero"]))
  await until(() => !photos("hero"))
  late.answer({ found: [box("hero", ["n1"]), box("other", ["b"])], gone: [], heads: ["h2"], seq: 2, covered: at(2) })
  await until(() => photos("other")[0] === "b")
  assert.equal(photos("hero"), undefined)
  say(changed(at(4), [box("hero", ["new"])]))
  await until(() => photos("hero"))
  assert.deepEqual(photos("hero"), ["new"])
})

it("keeps a box made again before the read that would take it off", async () => {
  const { say, next, until, photos } = await page(whole(1, box("hero", ["n1"]), box("other", ["a"])))
  // Too much to say in one event: the page reads `other`, and takes `hero` off with it.
  const large = (cursor, assets, gone) => ({ ...changed(cursor, [], gone), assets, rows: undefined })
  say(large(at(2), ["other"], ["hero"]))
  const during = await next("other")
  say(changed(at(3), [box("hero", ["again"])]))
  await until(() => photos("hero")?.[0] === "again")
  during.answer({ found: [box("other", ["b"])], gone: [], heads: ["h2"], seq: 2, covered: at(2) })
  await until(() => photos("other")[0] === "b")
  assert.deepEqual(photos("hero"), ["again"])
  say(large(at(4), ["other"], ["hero"]))
  say(changed(at(5), [box("hero", ["third"])]))
  ;(await next("other")).answer({ found: [box("other", ["c"])], gone: [], heads: ["h5"], seq: 5, covered: at(5) })
  await until(() => photos("other")[0] === "c")
  assert.deepEqual(photos("hero"), ["third"])
  say(large(at(6), ["other"], ["hero"]))
  ;(await next("other")).answer({ found: [box("other", ["d"])], gone: [], heads: ["h6"], seq: 6, covered: at(6) })
  await until(() => photos("other")[0] === "d")
  assert.equal(photos("hero"), undefined)
})

it("takes a read of another Calcifer than the one the stream spoke of", async () => {
  const { bridge, say, next, until, photos } = await page(whole(8, box("hero", ["n1"])))
  bridge.readAgain("p", ["hero"])
  const read = await next("hero")
  say(changed(at(9), [box("hero", ["before"])]))
  await until(() => photos("hero")[0] === "before")
  read.answer({ found: [box("hero", ["after"])], gone: [], heads: ["h1"], seq: 1, covered: at(1, "two") })
  await until(() => photos("hero")[0] === "after")
})

it("lays what the stream said during a read of the whole project over it, the page's first one too", async () => {
  for (const first of [undefined, whole(1, box("hero", ["n1"]), box("old", []))]) {
    const { say, next, state, until, photos } = await page(first)
    if (first) say(many(at(2)))
    const late = await next("whole")
    say(changed(at(3), [box("hero", ["n1", "hat"])]))
    say(changed(at(4), [box("new", ["x"])], ["old"]))
    late.answer(whole(2, box("hero", ["n1"]), box("old", []), box("far", ["y"])))
    await until(() => photos("far"))
    assert.deepEqual(state().assets.map(({ name, fields }) => [name, ...fields.photos]), [["hero", "n1", "hat"], ["far", "y"], ["new", "x"]])
    assert.deepEqual(state().covered, at(4))
  }
})

it("still reads the whole project when a small change follows a big one", async () => {
  const { say, next, until, photos } = await page(whole(1, box("hero", ["n1"]), box("far", ["y"])))
  say(many(at(2)))
  say(changed(at(3), [box("hero", ["n2"])]))
  await until(() => photos("hero")[0] === "n2")
  const read = await next("whole")
  say(many(at(5)))
  say(changed(at(6), [box("hero", ["n3"])]))
  read.answer(whole(4, box("hero", ["n2"]), box("far", ["z"])))
  await until(() => photos("far")[0] === "z")
  assert.deepEqual(photos("hero"), ["n3"])
  ;(await next("whole")).answer(whole(6, box("hero", ["n3"]), box("far", ["big"])))
  await until(() => photos("far")[0] === "big")
})

it("puts nothing that waits for the next frame over a whole read that has it already", async () => {
  const { say, next, until, photos } = await page(whole(1, box("hero", ["n1"]), box("far", ["y"])))
  say(many(at(2)))
  const read = await next("whole")
  say(changed(at(3), [box("hero", ["n2"])]))
  read.answer(whole(4, box("hero", ["n3"]), box("far", ["y"])))
  await until(() => photos("hero")[0] === "n3")
  say(changed(at(5), [box("far", ["z"])]))
  await until(() => photos("far")[0] === "z")
  assert.deepEqual(photos("hero"), ["n3"])
})

it("never says that it's as new as a read with a box in it from before that", async () => {
  // What the stream says of `hero` during the read, and what the page shows of it then: what's in the event, or else what was read.
  for (const [event, shown] of [[changed(at(3), [box("hero", ["n3"])]), "n3"], [{ ...changed(at(3), []), assets: ["hero"], rows: undefined }, "n2"]]) {
    const { bridge, say, next, states, until, photos } = await page(whole(1, box("hero", ["n1"]), box("other", ["a"])))
    bridge.readAgain("p", ["hero", "other"])
    const read = await next("hero,other")
    say(event)
    read.answer({ found: [box("hero", ["n2"]), box("other", ["b"])], gone: [], heads: ["h2"], seq: 2, covered: at(2) })
    await until(() => photos("other")[0] === "b")
    const since = states.filter(({ seqOf }) => seqOf?.other).map(({ assets }) => assets.find(({ name }) => name === "hero").fields.photos[0])
    assert.deepEqual([...new Set(since)], [shown])
  }
})

it("takes nothing the stream says late of a box that was read since", async () => {
  const { bridge, say, next, until, photos } = await page(whole(1, box("hero", ["n1"]), box("other", ["a"])))
  bridge.readAgain("p", ["hero"])
  const read = await next("hero")
  read.answer({ found: [box("hero", ["n4"])], gone: [], heads: ["h4"], seq: 4, covered: at(4) })
  await until(() => photos("hero")[0] === "n4")
  say(changed(at(2), [box("hero", ["n2"]), box("other", ["b"])]))
  await until(() => photos("other")[0] === "b")
  assert.deepEqual(photos("hero"), ["n4"])
  say(changed(at(3), [box("other", ["c"])], ["hero"]))
  await until(() => photos("other")[0] === "c")
  assert.deepEqual(photos("hero"), ["n4"])
  say(changed(at(5), [box("hero", ["n5"])]))
  await until(() => photos("hero")[0] === "n5")
})

it("takes nothing older at the same revision, where only the stream's events tell which is newer", async () => {
  const { bridge, say, next, until, photos } = await page(whole(1, box("hero", ["0%"]), box("other", ["a"])))
  const progress = (sequence, photo) => ({ ...changed(at(sequence), [box("hero", [photo])]), seq: 1 })
  bridge.readAgain("p", ["hero", "other"])
  const late = await next("hero,other")
  say(progress(3, "50%"))
  await until(() => photos("hero")[0] === "50%")
  late.answer({ found: [box("hero", ["20%"]), box("other", ["b"])], gone: [], heads: ["h1"], seq: 1, covered: at(1) })
  // `other` has nothing newer, so the same read is news of it.
  await until(() => photos("other")[0] === "b")
  assert.deepEqual(photos("hero"), ["50%"])
  say(progress(4, "70%"))
  await until(() => photos("hero")[0] === "70%")
  bridge.readAgain("p", ["hero"])
  ;(await next("hero")).answer({ found: [box("hero", ["90%"])], gone: [], heads: ["h1"], seq: 1, covered: at(4) })
  await until(() => photos("hero")[0] === "90%")
})
