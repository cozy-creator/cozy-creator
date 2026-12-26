import assert from "node:assert/strict"
import { existsSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { beforeEach, describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

registerHooks({
  resolve(specifier, context, nextResolve) {
    const path = specifier.startsWith(".") && resolve(dirname(fileURLToPath(context.parentURL)), `${specifier}.ts`)
    return path && existsSync(path) ? { url: pathToFileURL(path).href, shortCircuit: true } : nextResolve(specifier, context)
  },
  load(url, context, nextLoad) {
    if (!url.endsWith(".ts")) return nextLoad(url, context)
    const { source } = nextLoad(url, { ...context, format: "module-typescript" })
    return { format: "module", source: ts.transpileModule(String(source), { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText, shortCircuit: true }
  },
})
import ts from "typescript"

globalThis.addEventListener ??= () => {}
globalThis.document ??= { visibilityState: "visible", addEventListener() {} }
globalThis.window ??= globalThis
const { Outbox } = await import("../src/api/outbox.ts")
const { ApiError } = await import("../src/api/client.ts")

const settle = () => new Promise((done) => setImmediate(done))

describe("Outbox: what waits for an upload", () => {
  let outbox, sent, refused, missed
  beforeEach(() => {
    missed = []
    outbox = new Outbox((...what) => missed.push(what))
    sent = []
    refused = []
  })
  const add = (name, changes, more = {}) =>
    outbox.add({ changes, project: "p", send: async () => void sent.push(name), refused: () => refused.push(name), ...more })
  const upload = (name, changes, more) => {
    const held = Promise.withResolvers()
    add(name, changes, { until: (refusal) => (refusal ? undefined : held.promise), ...more })
    return held
  }

  it("lets words and moves go on, and keeps the order around a render", async () => {
    const video = upload("video", ["a"])
    add("words in c", ["c"])
    add("a's name in c", [], { after: ["c", "a"] })
    add("move", undefined)
    add("words in a", ["a"])
    await settle()
    assert.deepEqual(sent.splice(0), ["words in c", "move"])
    add("render d", [], { uses: ["d"] })
    add("words in d", ["d"])
    add("what's selected", undefined, { view: "selection" })
    add("cancel", [], { atOnce: true })
    add("render in another project", [], { uses: ["a"], project: "q" })
    await settle()
    assert.deepEqual(sent.splice(0), ["what's selected", "cancel", "render in another project"])
    assert.equal(outbox.owed.get().count, 5)
    video.resolve()
    await settle()
    assert.deepEqual(sent, ["video", "a's name in c", "words in a", "render d", "words in d"])
    assert.equal(outbox.quiet.get(), true)
  })

  it("renders nothing without a file that won't come, whichever was asked after it", async () => {
    const [video, another] = [upload("video", ["a"], { brings: () => "video" }), upload("another", ["b"], { brings: () => "another" })]
    let why
    add("render d", [], { uses: ["d"], refused: (error) => (why = error.message) })
    add("words after a", [], { after: ["a"] })
    const later = upload("later", ["c"], { brings: () => "later" })
    later.reject(new Error("no room"))
    await settle()
    assert.deepEqual([refused.splice(0), why, sent], [["later"], undefined, []], "it was asked before that one")
    video.reject(new Error("no room"))
    await settle()
    assert.deepEqual([refused, why, sent], [["video"], "video wasn't saved", ["words after a"]])
    another.resolve()
  })

  it("never sends a render that's taken back, and none that waits when its project closes", async () => {
    const port = outbox.scoped(() => "p", "p")
    const video = upload("video", ["a"])
    add("render c", [], { uses: ["c", "take 1"] })
    add("render d", [], { uses: ["d", "take 2"] })
    add("words in c", ["c"])
    assert.deepEqual([port.giveUp(new Error(), "take 1"), port.giveUp(new Error(), "take 1"), refused], [true, false, ["render c"]])
    await settle()
    assert.deepEqual(sent, [])
    port.giveUp(new Error())
    await settle()
    assert.deepEqual([refused, sent], [["render c", "render d"], ["words in c"]])
    video.resolve()
  })

  it("doesn't try again what's taken back while Calcifer doesn't answer, whose earlier try may have landed", async () => {
    const port = outbox.scoped(() => "p", "p")
    const gone = () => new ApiError(0, { kind: "unavailable", code: "unreachable", message: "Cozy isn't answering" })
    let tries = 0
    add("render c", [], { uses: ["c"], send: async () => { tries++; throw gone() } })
    await settle()
    assert.deepEqual([port.giveUp(new Error(), "c"), refused], [false, []], "it may have landed")
    add("cancel c", [], { atOnce: true })
    await settle()
    assert.deepEqual([tries, refused, sent], [1, ["render c"], ["cancel c"]], "between two tries")
    const trying = [Promise.withResolvers(), Promise.withResolvers()]
    add("render d", [], { uses: ["d"], send: () => trying[0].promise })
    add("render e", [], { uses: ["e"], send: () => trying[1].promise.then(() => sent.push("render e")) })
    await settle()
    assert.equal(port.giveUp(new Error(), "d"), false)
    trying[0].reject(gone())
    await settle()
    assert.deepEqual(refused.splice(0), ["render c", "render d"], "in the middle of one that's lost")
    assert.equal(port.giveUp(new Error(), "e"), false)
    trying[1].resolve()
    await settle()
    assert.deepEqual([refused, sent], [[], ["cancel c", "render e"]], "in the middle of one that lands")
  })

  it("gives what's being made its new name before anything says it", async () => {
    const video = upload("video", ["a"])
    add("a's name in c", [], { after: ["c", "a"] })
    add("render c", [], { uses: ["c"] })
    add("first name", ["a"], { naming: true })
    add("second name", ["a"], { naming: true })
    video.resolve()
    await settle()
    assert.deepEqual(sent, ["video", "first name", "second name", "a's name in c", "render c"])
  })

  it("sends the bytes again when Calcifer no longer holds them", async () => {
    const again = Promise.withResolvers()
    let tries = 0
    add("video", ["a"], {
      until: (refusal) => (refusal ? again.promise : Promise.resolve()),
      send: async () => {
        if (++tries === 1) throw new Error("not held")
        sent.push("video")
      },
    })
    add("rename a", ["a"])
    add("words in b", ["b"])
    await settle()
    assert.deepEqual(sent, ["words in b"])
    again.resolve()
    await settle()
    assert.deepEqual([sent, refused], [["words in b", "video", "rename a"], []])
  })

  it("keeps a dropped file, and the render that waits for it, while the disk refuses the save", async () => {
    let full = true
    const video = upload("video", ["a"], {
      brings: () => "video",
      send: async () => {
        if (full) throw new ApiError(503, { kind: "unavailable", code: "disk_failed", message: "This computer's disk refused a save." })
        sent.push("video")
      },
    })
    add("render with a", [], { uses: ["a"] })
    video.resolve()
    await settle()
    assert.deepEqual([sent, refused, outbox.owed.get()], [[], [], { count: 2, slow: true, held: "This computer's disk refused a save." }])
    full = false
    outbox.back()
    await settle()
    assert.deepEqual([sent, refused, outbox.owed.get().count], [["video", "render with a"], [], 0])
  })

  it("sends nothing of a project that was locked, and says so once it's open again", async () => {
    const video = upload("video", ["a"], { brings: () => "video" })
    add("render with a", [], { uses: ["a"] })
    outbox.discardProject("p")
    video.resolve()
    await settle()
    assert.deepEqual([sent, refused, outbox.owed.get().count], [[], ["video", "render with a"], 0])
    assert.deepEqual(missed, [])
    outbox.allowProject("p")
    outbox.allowProject("p")
    assert.deepEqual(missed, [["p", 1]])
  })

  it("says so too of a file refused because the project was locked before the page heard", async () => {
    const video = upload("video", ["a"], { brings: () => "video" })
    upload("another", ["b"], { brings: () => "another" })
    video.reject(new ApiError(409, { kind: "conflict", code: "project_locked", message: "This project is locked" }))
    await settle()
    outbox.discardProject("p")
    outbox.allowProject("p")
    assert.deepEqual([refused, missed], [["video", "another"], [["p", 2]]])
  })
})
