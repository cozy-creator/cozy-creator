import assert from "node:assert/strict"
import fs from "node:fs"
import { createRequire } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const webDir = path.dirname(appDir)
const require = createRequire(path.join(appDir, "package.json"))
const ts = require("typescript")

// Minimal browser globals needed by pure-TS modules in Node test runs.
if (typeof globalThis.addEventListener !== "function") globalThis.addEventListener = () => {}
if (typeof globalThis.removeEventListener !== "function") globalThis.removeEventListener = () => {}
if (typeof globalThis.window === "undefined") globalThis.window = globalThis
if (typeof globalThis.document === "undefined") globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
if (typeof globalThis.location === "undefined") globalThis.location = { origin: "http://127.0.0.1:8080", reload() {} }

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-audit-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const compiled = new Map()
function compileTs(filename) {
  if (compiled.has(filename)) return compiled.get(filename)
  if (!filename.startsWith(path.join(appDir, "src") + path.sep)) return filename
  const rel = path.relative(path.join(appDir, "src"), filename)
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
        const jsonTarget = path.join(tmpDir, path.relative(path.join(appDir, "src"), base) + ".mjs")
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
  // Strip bare CSS side-effect imports.
  outputText = outputText.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
  fs.mkdirSync(path.dirname(target), { recursive: true })
  fs.writeFileSync(target, outputText)
  return target
}

const loadTs = (rel) => import(pathToFileURL(compileTs(path.join(appDir, "src", rel))).href)

// P0-1: Rental quote stale error guard
test("P0-1: stale quote rejection does not clobber newer quoting/quoted/placing order", async () => {
  const { order, quote, dismiss } = await loadTs("panels/machines/order.ts")
  dismiss()

  let rejectFirst
  let resolveSecond
  const firstAsked = { sku: "h100" }
  const secondAsked = { sku: "b200" }
  const client = {
    rentalQuote(asked) {
      if (asked === firstAsked) return new Promise((_, rej) => { rejectFirst = rej })
      return new Promise((res) => { resolveSecond = res })
    },
  }

  const p1 = quote(client, firstAsked)
  assert.equal(order.get().state, "quoting")
  assert.equal(order.get().order, firstAsked)

  const p2 = quote(client, secondAsked)
  assert.equal(order.get().state, "quoting")
  assert.equal(order.get().order, secondAsked)

  // First quote fails after user moved to second SKU: must NOT overwrite second order!
  rejectFirst(new Error("network blip"))
  await p1
  assert.equal(order.get().state, "quoting")
  assert.equal(order.get().order, secondAsked)

  // Second quote succeeds.
  resolveSecond({ usd_micros_per_hour: 5_000_000, agreed: { usd_micros_per_hour: 5_000_000 } })
  await p2
  assert.equal(order.get().state, "quoted")
  assert.equal(order.get().order, secondAsked)

  // Active quote error still transitions to refused.
  const thirdAsked = { sku: "a100" }
  const errClient = { rentalQuote: async () => { throw new Error("sold out") } }
  await quote(errClient, thirdAsked)
  assert.equal(order.get().state, "refused")
  assert.equal(order.get().order, thirdAsked)
  dismiss()
})

// P0-6 & P2-5: cozy-webrtc.js SDP validation, malformed JSON guard, MSE tail eviction
test("P0-6: cozy-webrtc parseLink and answer reject SDP injection and malformed control JSON", async () => {
  const webrtc = await import(pathToFileURL(path.join(webDir, "player/cozy-webrtc.js")).href)
  const fpHex = "a".repeat(64)
  const fpColon = fpHex.toUpperCase().match(/../g).join(":")

  // Valid addresses pass.
  assert.equal(webrtc.parseLink(`#v=1&a=127.0.0.1:8443&f=${fpHex}&c=cap&r=1`).address, "127.0.0.1:8443")
  assert.equal(webrtc.parseLink(`#v=1&a=[::1]:8443&f=${fpHex}&c=cap&r=1`).address, "[::1]:8443")
  assert.equal(webrtc.parseLink(`#v=1&a=pod-1.cozy.test:443&f=${fpHex}&c=cap&r=1`).address, "pod-1.cozy.test:443")

  // Whitespace, CR/LF, and out-of-range ports are rejected.
  for (const bad of [
    "127.0.0.1\r\na=injected:8443",
    "127.0.0.1\n8443:8443",
    "127.0.0.1 9999:8443",
    "127.0.0.1:0",
    "127.0.0.1:70000",
  ]) {
    assert.throws(() => webrtc.parseLink(`#v=1&a=${encodeURIComponent(bad)}&f=${fpHex}&c=cap&r=1`), { name: "Error", code: "link" })
    assert.throws(() => webrtc.answer("a=mid:0", { address: bad, fingerprint: fpColon }, "cred"), { name: "Error", code: "link" })
  }

  // Session closes with protocol error instead of throwing on invalid JSON or non-object JSON (e.g. "null").
  for (const payload of ["{not valid json", "null", "123", "[]"]) {
    let closedPc = false
    const fakePc = { addEventListener() {}, close() { closedPc = true } }
    const fakeDc = { readyState: "open", send() {}, close() {} }
    const session = new webrtc.Session(fakePc, fakeDc, 1024)
    fakeDc.onmessage({ data: payload })
    const reason = await session.closed
    assert.equal(reason.code, "protocol")
    assert.equal(closedPc, true)
  }
})

// P1-1: Strassen native stages & media-agnostic decoding
test("P1-1: Strassen native stages and underscore fallback in runs/words.ts", async () => {
  const { stageName, stageOf, countsOf } = await loadTs("panels/runs/words.ts")
  assert.equal(stageName("denoising"), "Rendering")
  assert.equal(countsOf({ stage: "denoising", completed: 3, total: 10 }), "step")
  assert.equal(stageName("encoding_draft"), "Encoding draft")
  assert.equal(stageOf("encoding_draft")?.phase, "saving")
  assert.equal(stageName("upscaling_latents"), "Upscaling")
  assert.equal(stageName("muxing"), "Saving the video")
  assert.equal(stageOf("muxing")?.phase, "saving")
  assert.equal(stageName("upscaling"), "Upscaling")
  assert.equal(stageName("segmenting"), "Segmenting")
  assert.equal(stageName("decoding"), "Decoding")
  assert.equal(stageName("decoding image"), "Decoding the image")
  assert.equal(stageName("custom_native_pass"), "Custom native pass")
})

// P1-2: Legacy Python Runtime kernel warnings (`kernelsWords`) were retired in PR-CUTOVER-1;
// `slowWords` now reports only GPU heat/power throttling and ignores any legacy `runtime_kernels` field.
test("P1-2: slowWords reports GPU throttling and ignores legacy runtime_kernels", async () => {
  const { slowWords } = await loadTs("panels/machines/words.ts")
  assert.deepEqual(
    slowWords({
      state: "ready",
      status: { executor_backend: "strassen", runtime: "", runtime_kernels: "missing", heat: [] },
    }),
    [],
  )
  assert.deepEqual(
    slowWords({
      state: "ready",
      status: { executor_backend: undefined, runtime: "0.48.0", runtime_kernels: "no sm_90", heat: [] },
    }),
    [],
  )
  const throttled = slowWords({
    state: "ready",
    status: {
      executor_backend: "strassen",
      runtime_kernels: "no sm_90",
      heat: [{ gpu: 0, share: 0.5, temperature_max_c: 88, sm_mhz_mean: 1500, sm_mhz_limit: 2500 }],
    },
  })
  assert.equal(throttled.length, 1)
  assert.match(throttled[0], /GPU 0 slowed down from heat/)
})

// P1-3: Board.byName is strictly O(1) and preserves first-node semantics across renames
test("P1-3: Board.byName preserves first-node semantics on duplicate names and renames", async () => {
  const { Board } = await loadTs("canvas/board/Board.ts")
  const board = new Board()
  const makeNode = (id, name) => ({
    id,
    type: "element",
    data: { name, width: 240 },
    position: { x: 0, y: 0 },
    bounds: { x: 0, y: 0, w: 240, h: 160 },
  })
  board.replaceNodes([makeNode("n1", "hero"), makeNode("n2", "hero"), makeNode("n3", "other")])
  assert.equal(board.byName("hero")?.id, "n1")

  // Rename n1 away: n2 must take over "hero".
  board.upsertNodes(makeNode("n1", "moved"))
  assert.equal(board.byName("moved")?.id, "n1")
  assert.equal(board.byName("hero")?.id, "n2")

  // Rename n1 back to "hero": n1 is earlier in board order so n1 wins again.
  board.upsertNodes(makeNode("n1", "hero"))
  assert.equal(board.byName("hero")?.id, "n1")
  assert.equal(board.byName("moved"), undefined)
})

// P1-4: EventStream clears saving state on stream epoch change / reconnect
test("P1-4: EventStream clears stale saving entries when health changes or stream reconnects", async () => {
  const { EventStream } = await loadTs("api/events.ts")
  const stream = new EventStream({
    events: async () => null,
    show: async () => ({ shown: [] }),
    saved: async () => {},
  })
  // Seed a stale saving entry as if tab received project.saving on stream s1.
  stream.saving.set("proj-1", new Set(["tab-a"]))
  stream.stream = "s1"
  stream.heardHealth({ state: "live" }, "s1")
  assert.equal(stream.saving.size, 0)

  // Now simulate project.saving arriving on s1, then reconnecting with new stream s2 (exact bug: say() runs before dispatch(hello)).
  stream.saving.set("proj-1", new Set(["tab-a"]))
  assert.equal(stream.saving.size, 1)
  stream.stream = "s2"
  stream.say({ state: "live" })
  assert.equal(stream.saving.size, 0)

  // Also cleared when dropping to reconnecting.
  stream.saving.set("proj-2", new Set(["tab-b"]))
  stream.say({ state: "reconnecting", attempt: 1 })
  assert.equal(stream.saving.size, 0)
  stream.channel.close()
})

// P1-5: Outbox stops on 403, counts active long actions in unsent(), preserves slow banner
test("P1-5: Outbox refuses 403 immediately, counts active long actions, and keeps slow banner until done", async () => {
  const { Outbox, lost } = await loadTs("api/outbox.ts")
  const { ApiError } = await loadTs("api/client.ts")

  const err403 = new ApiError(403, { kind: "forbidden", code: "not_own_page", message: "forbidden" })
  assert.equal(lost(err403), false)
  assert.equal(lost(new ApiError(503, { kind: "unavailable", code: "down", message: "down" })), true)

  const outbox = new Outbox()
  let tries = 0
  let refusedErr = null
  await new Promise((done) => {
    outbox.add({
      send: async () => {
        tries++
        throw err403
      },
      refused: (err) => {
        refusedErr = err
        done()
      },
    })
  })
  assert.equal(tries, 1)
  assert.equal(refusedErr, err403)

  // Long action stays counted in unsent() and retains slow banner while active.
  let finishLong
  outbox.add({
    long: true,
    send: () => new Promise((res) => { finishLong = res }),
  })
  await Promise.resolve()
  assert.equal(outbox.unsent(), 1)
  assert.equal(outbox.quiet.get(), false)
  // Simulate slow banner set while long action is active, then drain completes for a short action.
  outbox.owed.set({ ...outbox.owed.get(), slow: true })
  await new Promise((done) => {
    outbox.add({ send: async () => "ok", done })
  })
  // Let drain() finish shifting the completed short action and exiting its loop.
  await new Promise((r) => setTimeout(r, 0))
  // Long action is still active -> slow must NOT have been cleared prematurely!
  assert.equal(outbox.unsent(), 1)
  assert.equal(outbox.owed.get().slow, true)
  finishLong("done")
  await outbox.saved()
  assert.equal(outbox.unsent(), 0)
  assert.equal(outbox.owed.get().slow, false)
  assert.equal(outbox.quiet.get(), true)
})

// P1-7: Orbit angle ° normalization
test("P1-7: angleOf and normalizeAngleMention handle ° and deg consistently", async () => {
  const { angleOf, normalizeAngleMention, baseOf } = await loadTs("canvas/ranges.ts")
  assert.deepEqual(angleOf("cat:90°"), { base: "cat", from: 90, to: undefined })
  assert.deepEqual(angleOf("cat.2:90°-180°"), { base: "cat.2", from: 90, to: 180 })
  assert.equal(normalizeAngleMention("cat:90°"), "cat:90deg")
  assert.equal(normalizeAngleMention("cat.2:90°-180°"), "cat.2:90deg-180deg")
  assert.equal(normalizeAngleMention("cat:120deg"), "cat:120deg")
  assert.equal(normalizeAngleMention("plain_box"), "plain_box")
  assert.equal(baseOf("cat:90°"), "cat")
})

// P1-8: RunFace steady map is project-scoped and cleared on vault lock
test("P1-8: RunFace steady state is project-scoped and cleared by clearSteady", async () => {
  const { faceOf, faceSettles, clearSteady } = await loadTs("canvas/RunFace.tsx")
  const view = { name: "hero", asset: { name: "hero", standing: "making", kind: "image", noun: "version", versions: 0, status: "" } }
  const run = { number: 7, status: "in_progress", machine: "pod-1", progress: { stage: "denoising", completed: 1, total: 10, at_ms: 1000 } }

  // Project A enters steady cache with a pending settle.
  faceOf({ view, run, canceling: false, boxOf: () => undefined, project: "proj-a" }, 1050)
  assert.notEqual(faceSettles("hero", "proj-a"), null)
  // Project B with same box name "hero" is isolated.
  assert.equal(faceSettles("hero", "proj-b"), null)

  faceOf({ view, run, canceling: false, boxOf: () => undefined, project: "proj-b" }, 1050)
  assert.notEqual(faceSettles("hero", "proj-b"), null)

  clearSteady("proj-a")
  assert.equal(faceSettles("hero", "proj-a"), null)
  assert.notEqual(faceSettles("hero", "proj-b"), null)
  clearSteady("proj-b")
})

// P2: client.ts pause() removes abort listener on normal completion
test("P2: pause() cleans up its abort listener after normal completion", async () => {
  const { pause } = await loadTs("api/client.ts")
  const controller = new AbortController()
  let added = 0
  let removed = 0
  const origAdd = controller.signal.addEventListener.bind(controller.signal)
  const origRemove = controller.signal.removeEventListener.bind(controller.signal)
  controller.signal.addEventListener = (...args) => { added++; return origAdd(...args) }
  controller.signal.removeEventListener = (...args) => { removed++; return origRemove(...args) }

  await pause(5, controller.signal)
  assert.equal(added, 1)
  assert.equal(removed, 1)
})

// Machine pill strip deterministic ordering across SSE/boot arrival permutations
test("byRelation keeps deterministic alphabetical order regardless of SSE/boot arrival order", async () => {
  const { byRelation } = await loadTs("panels/machines/activity.ts")
  const mk = (name, kind = "rental", state = "booting") => ({ name, kind, state, status: { runs: [], activity: [] } })

  assert.deepEqual(
    [mk("ristarte"), mk("local", "local", "ready"), mk("ramiris")].sort(byRelation("proj-1", [])).map((m) => m.name),
    ["local", "ramiris", "ristarte"],
  )
  assert.deepEqual(
    [mk("ramiris"), mk("ristarte"), mk("local", "local", "ready")].sort(byRelation("proj-1", [])).map((m) => m.name),
    ["local", "ramiris", "ristarte"],
  )
  assert.deepEqual(
    [mk("zephyr"), mk("ristarte"), mk("ramiris"), mk("alpha"), mk("local", "local", "ready")]
      .sort(byRelation("proj-1", ["ristarte", "alpha"]))
      .map((m) => m.name),
    ["local", "alpha", "ristarte", "ramiris", "zephyr"],
  )
})
