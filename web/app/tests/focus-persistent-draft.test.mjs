import assert from "node:assert/strict"
import fs from "node:fs"
import { createRequire } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const srcDir = path.join(appDir, "src")
const require = createRequire(path.join(appDir, "package.json"))
const ts = require("typescript")

if (typeof globalThis.Element === "undefined") globalThis.Element = class Element {}
if (typeof globalThis.HTMLElement === "undefined") globalThis.HTMLElement = class HTMLElement extends globalThis.Element {}
if (typeof globalThis.addEventListener !== "function") globalThis.addEventListener = () => {}
if (typeof globalThis.removeEventListener !== "function") globalThis.removeEventListener = () => {}
if (typeof globalThis.window === "undefined") globalThis.window = globalThis
if (typeof globalThis.document === "undefined") {
  globalThis.document = {
    visibilityState: "visible",
    activeElement: null,
    addEventListener() {},
    removeEventListener() {},
    querySelector() { return null },
  }
}
if (typeof globalThis.location === "undefined") globalThis.location = { origin: "http://127.0.0.1:8080", reload() {} }
if (typeof globalThis.requestAnimationFrame !== "function") globalThis.requestAnimationFrame = () => 0
if (typeof globalThis.cancelAnimationFrame !== "function") globalThis.cancelAnimationFrame = () => {}
if (typeof globalThis.localStorage === "undefined") {
  const mem = new Map()
  globalThis.localStorage = {
    getItem: (k) => mem.get(k) ?? null,
    setItem: (k, v) => void mem.set(k, String(v)),
    removeItem: (k) => void mem.delete(k),
  }
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-focus-persistent-draft-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const compiled = new Map()
function compileTs(filename) {
  if (compiled.has(filename)) return compiled.get(filename)
  if (!filename.startsWith(srcDir + path.sep)) return filename
  const rel = path.relative(srcDir, filename)
  const target = path.join(tmpDir, rel.replace(/\.tsx?$/, ".mjs"))
  compiled.set(filename, target)
  const source = fs.readFileSync(filename, "utf8")
  let { outputText } = ts.transpileModule(source, {
    compilerOptions: {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.ESNext,
      jsx: ts.JsxEmit.ReactJSX,
    },
  })
  outputText = outputText.replace(/\bfrom\s+(["'])([^"']+)\1/g, (whole, quote, specifier) => {
    if (specifier.endsWith(".css")) return whole
    let resolved
    if (specifier.startsWith(".")) {
      const base = path.resolve(path.dirname(filename), specifier)
      if (base.endsWith(".json") && fs.existsSync(base)) {
        const jsonTarget = path.join(tmpDir, path.relative(srcDir, base) + ".mjs")
        fs.mkdirSync(path.dirname(jsonTarget), { recursive: true })
        fs.writeFileSync(jsonTarget, `export default ${fs.readFileSync(base, "utf8")};\n`)
        return `from ${quote}${pathToFileURL(jsonTarget).href}${quote}`
      }
      const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
      if (!found) return whole
      resolved = compileTs(found)
    } else {
      resolved = require.resolve(specifier)
      if (resolved.endsWith(".cjs") && fs.existsSync(resolved.slice(0, -4) + ".js")) resolved = resolved.slice(0, -4) + ".js"
    }
    return `from ${quote}${pathToFileURL(resolved).href}${quote}`
  })
  outputText = outputText.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
  fs.mkdirSync(path.dirname(target), { recursive: true })
  fs.writeFileSync(target, outputText)
  return target
}

const loadTs = (rel) => import(pathToFileURL(compileTs(path.join(srcDir, rel))).href)

const { RewriteStore, rewriteStore } = await loadTs("canvas/rewriteStore.ts")
const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
const { Board } = await loadTs("canvas/board/Board.ts")
const { nextProjectOrder } = await loadTs("api/projectOrder.ts")
const { resolveTargetName } = await loadTs("canvas/PromptRewriteBar.tsx")

function makeSerialOutbox() {
  const queue = []
  let busy = false
  const pump = () => {
    if (busy || !queue.length) return
    busy = true
    const action = queue.shift()
    Promise.resolve()
      .then(() => action.send(new AbortController().signal, `act-${Math.random().toString(36).slice(2)}`))
      .then(
        (res) => { action.done?.(res); busy = false; pump() },
        (err) => { action.refused?.(err); busy = false; pump() },
      )
  }
  return {
    add(action) { queue.push(action); pump() },
    owing: () => () => {},
    wait: () => Promise.resolve(),
  }
}

const tick = (ms = 15) => new Promise((r) => setTimeout(r, ms))

function createDeferredStream() {
  let resolveStream
  let handlersRef
  let aborted = false
  const streamPromise = new Promise((resolve) => {
    resolveStream = resolve
  })
  return {
    client: {
      rewritePromptStream(_projectId, _req, handlers) {
        handlersRef = handlers
        handlers.signal?.addEventListener("abort", () => {
          aborted = true
          resolveStream(null)
        }, { once: true })
        return streamPromise.then((res) => {
          if (aborted) throw new DOMException("The operation was aborted.", "AbortError")
          return res
        })
      },
    },
    emitDelta(chunk) {
      handlersRef?.onDelta?.(chunk)
    },
    emitNegativeDelta(chunk) {
      handlersRef?.onNegativeDelta?.(chunk)
    },
    finish(done) {
      handlersRef?.onDone?.(done)
      resolveStream(done)
    },
    fail(error) {
      handlersRef?.onError?.(error)
      resolveStream(null)
    },
    isAborted: () => aborted,
  }
}

test("RewriteStore persists streaming state across simulated navigation and commits finished enhanced prompt into CanvasStore even after node rename", async () => {
  const patchCalls = []
  const client = {
    async patchAsset(_project, name, body) {
      patchCalls.push({ name, body })
      return { etag: `etag-${patchCalls.length}`, fields: body.fields ?? {}, heads: [`h${patchCalls.length}`] }
    },
    async rename() {
      return { from: "alpha", to: "beta", versions: 0 }
    },
    async moveCards() {
      return { seq: 1, kept: {} }
    },
  }

  const store = new CanvasStore(client, makeSerialOutbox(), "proj-nav", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ alpha: { x: 0, y: 0, w: 300 } }, 0, 1)
  const b0 = nextProjectOrder()
  store.applyState({
    id: "proj-nav",
    assets: [{
      name: "alpha",
      standing: "current",
      kind: "image",
      noun: "version",
      tool: "sdxl/image",
      versions: 1,
      version: 1,
      status: "",
      etag: "etag-0",
      fields: { prompt: "lone ranger in rain" },
      prefixes: [{ number: 1, prefix: "aaaa", main: { output: "image", path: "v1.png", sha256: "a".repeat(64), field: "image" } }],
      chosen: [],
    }],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })

  const nodeId = store.idOf("alpha")
  assert.ok(nodeId, "node has stable UUID id")

  const rw = new RewriteStore()
  const stream = createDeferredStream()
  const runPromise = rw.startAccordionRewrite({
    projectId: "proj-nav",
    nodeId,
    place: "prompt",
    modelKey: "sdxl/image",
    hadPriorEntry: false,
    client: stream.client,
    request: { asset: "alpha", tool: "sdxl/image", field: "prompt", prompt: "lone ranger in rain", mode: "auto" },
    target: {
      readValue: (field) => {
        const cur = store.nameOfId(nodeId)
        return cur ? store.valueOf(cur, field) : undefined
      },
      commitEnhanced: (nextMap) => {
        const cur = store.nameOfId(nodeId)
        if (cur) void store.setField(cur, "enhanced", nextMap)
      },
      commitInlineDraft: () => {},
    },
  })

  assert.equal(rw.isNodeRewriting("proj-nav", nodeId, "sdxl/image"), true)
  stream.emitDelta("masterpiece, ")
  stream.emitNegativeDelta("blurry, ")
  assert.equal(rw.getField("proj-nav", nodeId, "prompt")?.streamPrompt, "masterpiece, ")
  assert.equal(rw.getField("proj-nav", nodeId, "prompt")?.streamNegative, "blurry, ")
  assert.equal(rw.getField("proj-nav", nodeId, "prompt")?.viewMode, "enhanced")

  // Simulate user clicking another take and leaving Focus mode, plus renaming the node on canvas.
  store.pickTake("alpha", 1)
  assert.equal(store.get("alpha")?.hereWords, undefined)
  store.openName("alpha")
  store.acceptName("alpha", "beta")

  // Stream finishes in the background while Focus is closed and node is now named "beta".
  stream.emitDelta("lone ranger in neon rain")
  stream.emitNegativeDelta("watermark")
  stream.finish({
    text: "masterpiece, lone ranger in neon rain",
    prompt: "masterpiece, lone ranger in neon rain",
    negative_prompt: "blurry, watermark",
    profile: "sdxl-natural",
    profile_label: "SDXL",
    warnings: [],
  })
  await runPromise
  await tick(30)

  assert.equal(stream.isAborted(), false)
  assert.equal(rw.isNodeRewriting("proj-nav", nodeId, "sdxl/image"), false)
  const finalState = rw.getField("proj-nav", nodeId, "prompt")
  assert.equal(finalState?.status, "idle")
  assert.equal(finalState?.viewMode, "enhanced")
  assert.equal(finalState?.done?.profile_label, "SDXL")
  assert.deepEqual(store.valueOf("beta", "enhanced"), {
    "sdxl/image": {
      prompt: "masterpiece, lone ranger in neon rain",
      negative_prompt: "blurry, watermark",
    },
  })
  assert.ok(patchCalls.some((c) => c.name === "beta" && c.body.fields?.enhanced), "patched finished enhanced map to renamed node")

  await tick(30)
  store.retire()
})

test("RewriteStore aborts cleanly on Stop, starting a new rewrite on the same node, project switch, or CanvasStore.run()", async () => {
  const rw = new RewriteStore()

  // 1. Explicit Stop preserves partial deltas in accordion mode.
  const s1 = createDeferredStream()
  let committed = null
  const p1 = rw.startAccordionRewrite({
    projectId: "proj-a",
    nodeId: "node-1",
    place: "prompt",
    modelKey: "sdxl/image",
    hadPriorEntry: false,
    client: s1.client,
    request: { prompt: "cat" },
    target: {
      readValue: () => undefined,
      commitEnhanced: (m) => { committed = m },
      commitInlineDraft: () => {},
    },
  })
  s1.emitDelta("fluffy cinematic cat")
  rw.stopRewrite("proj-a", "node-1", "prompt")
  await p1
  assert.equal(s1.isAborted(), true)
  assert.equal(rw.isNodeRewriting("proj-a", "node-1"), false)
  assert.deepEqual(committed, { "sdxl/image": { prompt: "fluffy cinematic cat" } })

  // 2. Starting a second rewrite on the same node aborts the first active stream.
  const s2a = createDeferredStream()
  const s2b = createDeferredStream()
  const p2a = rw.startAccordionRewrite({
    projectId: "proj-a",
    nodeId: "node-2",
    place: "prompt",
    modelKey: "sdxl/image",
    hadPriorEntry: false,
    client: s2a.client,
    request: { prompt: "old" },
    target: { readValue: () => undefined, commitEnhanced: () => {}, commitInlineDraft: () => {} },
  })
  const p2b = rw.startInlineRewrite({
    projectId: "proj-a",
    nodeId: "node-2",
    place: "beats.0.description",
    original: "new",
    client: s2b.client,
    request: { prompt: "new" },
    target: { readValue: () => undefined, commitEnhanced: () => {}, commitInlineDraft: () => {} },
  })
  assert.equal(s2a.isAborted(), true)
  assert.equal(s2b.isAborted(), false)
  s2b.finish({ text: "finished new", prompt: "finished new", profile: "p", profile_label: "P", warnings: [] })
  await Promise.all([p2a, p2b])

  // 3. Switching projects aborts proj-a while keeping proj-b intact.
  const sa = createDeferredStream()
  const sb = createDeferredStream()
  const pa = rw.startAccordionRewrite({
    projectId: "proj-a",
    nodeId: "node-3",
    place: "prompt",
    modelKey: "sdxl/image",
    hadPriorEntry: false,
    client: sa.client,
    request: { prompt: "proj a" },
    target: { readValue: () => undefined, commitEnhanced: () => {}, commitInlineDraft: () => {} },
  })
  const pb = rw.startAccordionRewrite({
    projectId: "proj-b",
    nodeId: "node-9",
    place: "prompt",
    modelKey: "sdxl/image",
    hadPriorEntry: false,
    client: sb.client,
    request: { prompt: "proj b" },
    target: { readValue: () => undefined, commitEnhanced: () => {}, commitInlineDraft: () => {} },
  })
  rw.abortProject("proj-a")
  await pa
  assert.equal(sa.isAborted(), true)
  assert.equal(sb.isAborted(), false)
  assert.equal(rw.isNodeRewriting("proj-a", "node-3"), false)
  assert.equal(rw.isNodeRewriting("proj-b", "node-9"), true)
  sb.finish({ text: "done b", prompt: "done b", profile: "p", profile_label: "P", warnings: [] })
  await pb

  // 4. Error state is surfaced by nodeRewriteError and cleared on dismiss.
  const serr = createDeferredStream()
  const perr = rw.startAccordionRewrite({
    projectId: "proj-b",
    nodeId: "node-err",
    place: "prompt",
    modelKey: "sdxl/image",
    hadPriorEntry: false,
    client: serr.client,
    request: { prompt: "fail" },
    target: { readValue: () => undefined, commitEnhanced: () => {}, commitInlineDraft: () => {} },
  })
  serr.fail({ code: "vlm_unavailable", message: "No VLM ready." })
  await perr
  assert.equal(rw.nodeRewriteError("proj-b", "node-err", "sdxl/image"), "No VLM ready.")
  rw.clearError("proj-b", "node-err", "prompt")
  assert.equal(rw.nodeRewriteError("proj-b", "node-err", "sdxl/image"), null)
})

test("CanvasStore writeNext clears watch, pickTake clears hereWords on all tools, and run resets singleton rewriteStore", async () => {
  const client = {
    async patchAsset(_p, _n, body) {
      return { etag: "etag-1", fields: body.fields ?? {}, heads: ["h1"] }
    },
    async render() {
      return { seq: 1 }
    },
    async run() {
      return { number: 99, status: "running", output: [] }
    },
    async moveCards() {
      return { seq: 1, kept: {} }
    },
  }
  const store = new CanvasStore(client, makeSerialOutbox(), "proj-store-sync", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ vid: { x: 0, y: 0, w: 360 }, txt: { x: 400, y: 0, w: 240 } }, 0, 1)
  const b0 = nextProjectOrder()
  store.applyState({
    id: "proj-store-sync",
    assets: [
      {
        name: "vid",
        standing: "making",
        kind: "video",
        noun: "take",
        tool: "minimax-h3/generate",
        versions: 1,
        version: 1,
        status: "",
        fields: { summary: "stormy coast" },
        takes: [{ id: "t-making", run: 99 }],
        making: [99],
        prefixes: [{ number: 1, prefix: "aaaa", main: { output: "video", path: "v1.mp4", sha256: "b".repeat(64), field: "video" } }],
        chosen: [],
      },
      {
        name: "txt",
        standing: "current",
        kind: "text",
        noun: "version",
        tool: "qwen3/text",
        versions: 1,
        version: 1,
        status: "",
        fields: { prompt: "summarize" },
        prefixes: [{ number: 1, prefix: "cccc", main: { output: "text", path: "v1.txt", sha256: "c".repeat(64), field: "text", text: "summary" } }],
        chosen: [],
      },
    ],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })
  store.machines(["gpu-1"])

  // writeNext must clear `watch` so returning to the New tile deselects any running take.
  store.patch("vid", { here: true, hereWords: true, watch: "t-making" })
  store.writeNext("vid")
  assert.equal(store.get("vid")?.hereWords, true)
  assert.equal(store.get("vid")?.watch, undefined)

  // pickTake must clear `hereWords` for text/audio tools as well as image/video.
  store.patch("txt", { here: true, hereWords: true })
  store.pickTake("txt", 1)
  assert.equal(store.get("txt")?.hereWords, undefined)

  // Submitting via store.run() resets active rewrite on that node in singleton rewriteStore.
  const nodeId = store.idOf("vid")
  const s = createDeferredStream()
  const p = rewriteStore.startAccordionRewrite({
    projectId: "proj-store-sync",
    nodeId,
    place: "summary",
    modelKey: "minimax-h3/generate",
    hadPriorEntry: false,
    client: s.client,
    request: { prompt: "stormy coast" },
    target: { readValue: () => undefined, commitEnhanced: () => {}, commitInlineDraft: () => {} },
  })
  assert.equal(rewriteStore.isNodeRewriting("proj-store-sync", nodeId), true)
  store.run("vid")
  await p
  assert.equal(s.isAborted(), true)
  assert.equal(rewriteStore.isNodeRewriting("proj-store-sync", nodeId), false)

  await tick(30)
  store.retire()
})

test("CanvasStore putTool, Undo (showAs), and remote reconcile tool changes abort active rewrites cleanly", async () => {
  const client = {
    async patchAsset(_p, _n, body) {
      return { etag: "etag-retool", fields: body.fields ?? {}, heads: ["h-retool"] }
    },
    async moveCards() {
      return { seq: 1, kept: {} }
    },
    async undo() {
      return { seq: 2 }
    },
    async history() {
      return { entries: [] }
    },
    async readAssets(_p, names) {
      return {
        found: names.map((name) => ({
          name,
          standing: "missing",
          kind: "image",
          noun: "version",
          tool: "sdxl/image",
          versions: 0,
          status: "",
          etag: "etag-0",
          fields: { prompt: "a cabin" },
          prefixes: [],
          chosen: [],
        })),
        gone: [],
        heads: ["h0"],
      }
    },
  }
  const store = new CanvasStore(client, makeSerialOutbox(), "proj-abort-guards", [])
  const board = new Board()
  store.attach(board)
  store.tools.set(new Map([
    ["sdxl/image", { id: "sdxl/image", package: "sdxl", function: "image", release: "1.0.0", name: "image", label: "Image", package_title: "SDXL", makes: "image", fields: [{ field: "prompt", type: "words", label: "Prompt" }] }],
    ["flux/image", { id: "flux/image", package: "flux", function: "image", release: "1.0.0", name: "image", label: "Image", package_title: "Flux", makes: "image", fields: [{ field: "prompt", type: "words", label: "Prompt" }] }],
  ]))
  store.applyCanvas({ box: { x: 0, y: 0, w: 300 } }, 0, 1)
  const b0 = nextProjectOrder()
  const baseAsset = {
    name: "box",
    standing: "missing",
    kind: "image",
    noun: "version",
    tool: "sdxl/image",
    versions: 0,
    status: "",
    etag: "etag-0",
    fields: { prompt: "a cabin" },
    prefixes: [],
    chosen: [],
  }
  store.applyState({ id: "proj-abort-guards", assets: [baseAsset], entities: [], heads: ["h0"], began: b0, wholeBegan: b0 })
  const nodeId = store.idOf("box")
  assert.ok(nodeId)

  // 1. Drag-and-drop putTool aborts active rewrite on the old tool.
  const sPut = createDeferredStream()
  const pPut = rewriteStore.startAccordionRewrite({
    projectId: "proj-abort-guards",
    nodeId,
    place: "prompt",
    modelKey: "sdxl/image",
    hadPriorEntry: false,
    client: sPut.client,
    request: { prompt: "a cabin" },
    target: { readValue: () => undefined, commitEnhanced: () => {}, commitInlineDraft: () => {} },
  })
  store.putTool("box", { id: "flux/image", package: "flux", function: "image", release: "1.0.0", name: "image", label: "Image", package_title: "Flux", makes: "image", fields: [{ field: "prompt", type: "words", label: "Prompt" }] })
  await pPut
  assert.equal(sPut.isAborted(), true)
  assert.equal(rewriteStore.isNodeRewriting("proj-abort-guards", nodeId), false)

  // 2. Undo (showAs) aborts an active rewrite on that box.
  const sUndo = createDeferredStream()
  const pUndo = rewriteStore.startAccordionRewrite({
    projectId: "proj-abort-guards",
    nodeId,
    place: "prompt",
    modelKey: "flux/image",
    hadPriorEntry: false,
    client: sUndo.client,
    request: { prompt: "a cabin" },
    target: { readValue: () => undefined, commitEnhanced: () => {}, commitInlineDraft: () => {} },
  })
  await tick(20)
  assert.ok(store.history.nextUndo(), "history recorded putTool step")
  // Trigger showAs via CanvasStore history Undo path.
  store.undo()
  await pUndo
  assert.equal(sUndo.isAborted(), true)
  assert.equal(rewriteStore.isNodeRewriting("proj-abort-guards", nodeId), false)

  // 3. Remote reconcile changing asset.tool aborts active rewrite on that node.
  const sRemote = createDeferredStream()
  const pRemote = rewriteStore.startAccordionRewrite({
    projectId: "proj-abort-guards",
    nodeId,
    place: "prompt",
    modelKey: store.get("box")?.asset?.tool ?? "sdxl/image",
    hadPriorEntry: false,
    client: sRemote.client,
    request: { prompt: "a cabin" },
    target: { readValue: () => undefined, commitEnhanced: () => {}, commitInlineDraft: () => {} },
  })
  const b1 = nextProjectOrder()
  store.applyState({
    id: "proj-abort-guards",
    assets: [{ ...baseAsset, etag: "etag-remote", tool: "qwen/image" }],
    entities: [],
    heads: ["h-remote"],
    began: b1,
    wholeBegan: b1,
  })
  await pRemote
  assert.equal(sRemote.isAborted(), true)
  assert.equal(rewriteStore.isNodeRewriting("proj-abort-guards", nodeId), false)

  await tick(30)
  store.retire()
})

test("resolveTargetName blocks deleted nodes even if fallbackName is reused, and RewriteStore resets viewMode & negative flags cleanly", async () => {
  const client = {
    async patchAsset(_p, _n, body) {
      return { etag: "etag-1", fields: body.fields ?? {}, heads: ["h1"] }
    },
    async deleteAsset() {
      return { deleted: true }
    },
    async moveCards() {
      return { seq: 1, kept: {} }
    },
  }
  const store = new CanvasStore(client, makeSerialOutbox(), "proj-del", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ reused_name: { x: 0, y: 0, w: 300 } }, 0, 1)
  const b0 = nextProjectOrder()
  store.applyState({
    id: "proj-del",
    assets: [{
      name: "reused_name",
      standing: "missing",
      kind: "image",
      noun: "version",
      tool: "sdxl/image",
      versions: 0,
      status: "",
      etag: "etag-0",
      fields: { prompt: "old node" },
      prefixes: [],
      chosen: [],
    }],
    entities: [],
    heads: ["h0"],
    began: b0,
    wholeBegan: b0,
  })
  const originalId = store.idOf("reused_name")
  assert.ok(originalId && originalId !== "reused_name")
  assert.equal(resolveTargetName(store, originalId, "reused_name"), "reused_name")

  // Delete original node and let Calcifer settle deletion, then create a new node carrying the same name.
  store.remove(["reused_name"])
  assert.equal(resolveTargetName(store, originalId, "reused_name"), null)
  await tick(25)
  const bDel = nextProjectOrder()
  store.applyState({
    id: "proj-del",
    assets: [],
    entities: [],
    heads: ["h-del"],
    began: bDel,
    wholeBegan: bDel,
  })
  store.applyCanvas({ reused_name: { x: 0, y: 0, w: 300 } }, 0, 2)
  const b1 = nextProjectOrder()
  store.applyState({
    id: "proj-del",
    assets: [{
      name: "reused_name",
      standing: "missing",
      kind: "image",
      noun: "version",
      tool: "sdxl/image",
      versions: 0,
      status: "",
      etag: "etag-new",
      fields: { prompt: "brand new node" },
      prefixes: [],
      chosen: [],
    }],
    entities: [],
    heads: ["h1"],
    began: b1,
    wholeBegan: b1,
  })
  const replacementId = store.idOf("reused_name")
  assert.notEqual(replacementId, originalId)
  assert.equal(resolveTargetName(store, originalId, "reused_name"), null, "deleted originalId must never fall back onto a new node reusing the same name")
  assert.equal(resolveTargetName(store, replacementId, "reused_name"), "reused_name")

  // Resetting viewMode on abortOtherActiveOnNode & resetNode when !hadPriorEntry + resetting receivedNegativeDelta on stop/cancelForManualEdit.
  const rw = new RewriteStore()
  const s1 = createDeferredStream()
  const p1 = rw.startAccordionRewrite({
    projectId: "proj-del",
    nodeId: "n1",
    place: "prompt",
    modelKey: "sdxl/image",
    hadPriorEntry: false,
    client: s1.client,
    request: { prompt: "x" },
    target: { readValue: () => undefined, commitEnhanced: () => {}, commitInlineDraft: () => {} },
  })
  s1.emitDelta("partial")
  s1.emitNegativeDelta("bad")
  assert.equal(rw.getField("proj-del", "n1", "prompt")?.receivedNegativeDelta, true)
  rw.stopRewrite("proj-del", "n1", "prompt")
  await p1
  assert.equal(rw.getField("proj-del", "n1", "prompt")?.receivedNegativeDelta, false)

  const s2 = createDeferredStream()
  const p2 = rw.startAccordionRewrite({
    projectId: "proj-del",
    nodeId: "n2",
    place: "prompt",
    modelKey: "sdxl/image",
    hadPriorEntry: false,
    client: s2.client,
    request: { prompt: "y" },
    target: { readValue: () => undefined, commitEnhanced: () => {}, commitInlineDraft: () => {} },
  })
  assert.equal(rw.getField("proj-del", "n2", "prompt")?.viewMode, "enhanced")
  rw.resetNode("proj-del", "n2")
  await p2
  assert.equal(rw.getField("proj-del", "n2", "prompt")?.viewMode, "original")

  const s3 = createDeferredStream()
  const s4 = createDeferredStream()
  const p3 = rw.startAccordionRewrite({
    projectId: "proj-del",
    nodeId: "n3",
    place: "prompt",
    modelKey: "sdxl/image",
    hadPriorEntry: false,
    client: s3.client,
    request: { prompt: "a" },
    target: { readValue: () => undefined, commitEnhanced: () => {}, commitInlineDraft: () => {} },
  })
  s3.emitNegativeDelta("neg")
  const p4 = rw.startInlineRewrite({
    projectId: "proj-del",
    nodeId: "n3",
    place: "beats.0.description",
    original: "beat",
    client: s4.client,
    request: { prompt: "beat" },
    target: { readValue: () => undefined, commitEnhanced: () => {}, commitInlineDraft: () => {} },
  })
  assert.equal(s3.isAborted(), true)
  assert.equal(rw.getField("proj-del", "n3", "prompt")?.viewMode, "original")
  assert.equal(rw.getField("proj-del", "n3", "prompt")?.receivedNegativeDelta, false)
  rw.cancelForManualEdit("proj-del", "n3", "beats.0.description")
  await Promise.all([p3, p4])
  assert.equal(rw.getField("proj-del", "n3", "beats.0.description")?.receivedNegativeDelta, false)

  await tick(30)
  store.retire()
})

test("Card.tsx, PromptRewriteBar.tsx, and Takes.css implement persistent 'New' tile and navigation-surviving rewrite invariants", () => {
  const cardSrc = fs.readFileSync(path.join(srcDir, "canvas/Card.tsx"), "utf8")
  const barSrc = fs.readFileSync(path.join(srcDir, "canvas/PromptRewriteBar.tsx"), "utf8")
  const takesCss = fs.readFileSync(path.join(srcDir, "canvas/Takes.css"), "utf8")
  const storeSrc = fs.readFileSync(path.join(srcDir, "canvas/rewriteStore.ts"), "utf8")
  const shellSrc = fs.readFileSync(path.join(srcDir, "app/Shell.tsx"), "utf8")

  // Never leak owner decision text into runtime source files.
  for (const src of [cardSrc, barSrc, takesCss, storeSrc, shellSrc]) {
    assert.equal(/Owner decision/i.test(src), false)
  }

  // Pinned 'New' tile always sits at the top of Takes above orderTakes() items for generative tools.
  assert.ok(cardSrc.includes("function canDraftNewTake("), "defines canDraftNewTake helper")
  assert.ok(cardSrc.includes("next.pinned"), "hasTakesRail and Takes use next.pinned even at 0 takes")
  assert.ok(cardSrc.includes('data-take-draft="true"'), "renders pinned New draft tile")
  assert.ok(cardSrc.includes("rewriteStore.isNodeRewriting("), "subscribes New tile to rewriteStore.isNodeRewriting")
  assert.ok(cardSrc.includes("data-rewriting={rewriting"), "exposes rewriting indicator attribute on New tile")
  const draftIdx = cardSrc.indexOf('data-take-draft="true"')
  const itemsMapIdx = cardSrc.indexOf("{items.map((item) => {")
  assert.ok(draftIdx > 0 && itemsMapIdx > draftIdx, "pinned New tile is rendered above ordered takes")

  // PromptRewriteBar no longer aborts streams on unmount or asset/model dependency effect.
  assert.equal(barSrc.includes("abortRef"), false, "no local component AbortController ref")
  assert.ok(barSrc.includes("useSyncExternalStore("), "PromptRewriteBar subscribes to persistent rewriteStore")

  // Shell aborts previous project rewrites on project switch.
  assert.ok(shellSrc.includes("rewriteStore.abortProject("), "Shell cleans up rewrites when switching projects")

  // CSS styles for pinned New tile and reduced-motion spinner/pulse.
  assert.ok(takesCss.includes(".here-side .take.add.take-draft"), "styles pinned New draft tile")
  assert.ok(takesCss.includes(".take-draft-spinner"), "styles rewriting spinner badge")
  assert.ok(takesCss.includes("@media (prefers-reduced-motion: reduce)"), "respects reduced motion")
})
