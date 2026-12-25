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

describe("Outbox: only what's about an upload's boxes waits for it", () => {
  let outbox, sent, refused
  beforeEach(() => {
    outbox = new Outbox()
    sent = []
    refused = []
  })
  const add = (name, about, more = {}) =>
    outbox.add({ about, project: "p", send: async () => void sent.push(name), refused: () => refused.push(name), ...more })
  const upload = (name, about, more) => {
    const held = Promise.withResolvers()
    add(name, about, { until: (refusal) => (refusal ? undefined : held.promise), ...more })
    return held
  }

  it("lets the rest go on, and keeps the order of what names its box, by way of another box too", async () => {
    const video = upload("video", ["a"])
    add("render b", ["b"])
    add("c names a", ["c", "a"])
    add("rename c", ["c"])
    add("move", [])
    add("a of another project", ["a"], { project: "q" })
    await settle()
    assert.deepEqual(sent, ["render b", "move", "a of another project"])
    assert.equal(outbox.owed.get().count, 3)
    video.resolve()
    await settle()
    assert.deepEqual(sent.slice(3), ["video", "c names a", "rename c"])
    assert.equal(outbox.quiet.get(), true)
  })

  it("goes on past an upload that fails", async () => {
    const video = upload("video", ["a"])
    add("c names a", ["c", "a"])
    video.reject(new Error("no room"))
    await settle()
    assert.deepEqual([refused, sent], [["video"], ["c names a"]])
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
    add("c names a", ["c", "a"])
    outbox.discardProject("p")
    video.resolve()
    await settle()
    assert.deepEqual([sent, refused, outbox.owed.get().count], [[], ["video", "c names a"], 0])
  })
})
