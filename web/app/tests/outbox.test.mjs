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

const settle = () => new Promise((done) => setImmediate(done))

describe("Outbox: only what has to do with an upload waits for it", () => {
  let outbox, sent, refused
  beforeEach(() => {
    outbox = new Outbox()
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

  it("lets the rest go on, and keeps the order of what changes or needs the same", async () => {
    const video = upload("video", ["a"])
    add("words in c", ["c"])
    add("render c, with a and b", [], { needs: ["c", "a", "b"] })
    add("render d, with b", [], { needs: ["d", "b"] })
    add("more words in c", ["c"])
    add("move", undefined)
    add("a of another project", ["a"], { project: "q" })
    await settle()
    assert.deepEqual(sent, ["words in c", "render d, with b", "move", "a of another project"])
    assert.equal(outbox.owed.get().count, 3)
    video.resolve()
    await settle()
    assert.deepEqual(sent.slice(4), ["video", "render c, with a and b", "more words in c"])
    assert.equal(outbox.quiet.get(), true)
  })

  it("refuses what needs a file that won't come, and what waits for one when its project closes", async () => {
    const port = outbox.scoped(() => "p", "p")
    const video = upload("video", ["a"], { refused: () => port.giveUp(new Error(), ["a"]) })
    add("render with a", [], { needs: ["a"] })
    add("words after a", [], { after: ["a"] })
    video.reject(new Error("no room"))
    await settle()
    assert.deepEqual([refused, sent], [["render with a"], ["words after a"]])
    upload("another", ["b"])
    add("render with b", ["c"], { needs: ["b"] })
    add("words in c", ["c"])
    add("render d", [], { needs: ["d"] })
    port.giveUp(new Error())
    await settle()
    assert.deepEqual([refused.slice(1), sent.slice(1)], [["render with b"], ["render d", "words in c"]])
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
    add("render b", ["b"])
    await settle()
    assert.deepEqual(sent, ["render b"])
    again.resolve()
    await settle()
    assert.deepEqual([sent, refused], [["render b", "video", "rename a"], []])
  })

  it("sends nothing of a project that was locked", async () => {
    const video = upload("video", ["a"])
    add("render with a", [], { needs: ["a"] })
    outbox.discardProject("p")
    video.resolve()
    await settle()
    assert.deepEqual([sent, refused, outbox.owed.get().count], [[], ["video", "render with a"], 0])
  })
})
