import assert from "node:assert/strict"
import fs from "node:fs"
import { stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

if (typeof globalThis.addEventListener !== "function") globalThis.addEventListener = () => {}
if (typeof globalThis.removeEventListener !== "function") globalThis.removeEventListener = () => {}
if (typeof globalThis.window === "undefined") globalThis.window = globalThis
if (typeof globalThis.document === "undefined") {
  globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
}
if (typeof globalThis.location === "undefined") {
  globalThis.location = { origin: "http://127.0.0.1:8080", reload() {} }
}

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const srcDir = path.join(appDir, "src")
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-cancel-progress-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

let stubId = 0
const stubCache = new Map()
function stubForPackage(specifier, importHead) {
  const names = [...(importHead.match(/\{([^}]+)\}/)?.[1] ?? "").split(",")]
    .map((part) => part.trim().split(/\s+as\s+/)[0].replace(/^type\s+/, "").trim())
    .filter(Boolean)
  const key = `${specifier}\0${names.join(",")}`
  if (stubCache.has(key)) return stubCache.get(key)
  const file = path.join(tmpDir, `__pkg_stub_${stubId++}.mjs`)
  fs.mkdirSync(path.dirname(file), { recursive: true })
  const lines = names.map((name) =>
    name === "useSyncExternalStore"
      ? "export const useSyncExternalStore = (_sub, get) => get();"
      : `export const ${name} = () => undefined;`
  )
  lines.push("export default {};")
  fs.writeFileSync(file, lines.join("\n") + "\n")
  stubCache.set(key, file)
  return file
}

const compiled = new Map()
function compileTs(file) {
  if (compiled.has(file)) return compiled.get(file)
  const rel = path.relative(srcDir, file)
  const target = path.join(tmpDir, rel.replace(/\.tsx?$/, ".mjs"))
  compiled.set(file, target)
  fs.mkdirSync(path.dirname(target), { recursive: true })

  if (file.endsWith(".json")) {
    fs.writeFileSync(target + ".mjs", `export default ${fs.readFileSync(file, "utf8")};\n`)
    compiled.set(file, target + ".mjs")
    return target + ".mjs"
  }

  if (file.endsWith(".tsx")) {
    const src = fs.readFileSync(file, "utf8")
    const names = new Set()
    for (const m of src.matchAll(/^export\s+(?:async\s+)?(?:const|let|function|class)\s+([A-Za-z_$][\w$]*)/gm)) names.add(m[1])
    for (const m of src.matchAll(/^export\s*\{([^}]+)\}/gm)) {
      for (const part of m[1].split(",")) {
        const clean = part.trim()
        if (!clean || clean.startsWith("type ")) continue
        const exported = clean.includes(" as ") ? clean.split(/\s+as\s+/)[1].trim() : clean
        if (/^[A-Za-z_$][\w$]*$/.test(exported)) names.add(exported)
      }
    }
    fs.writeFileSync(
      target,
      [...names].map((name) => `export function ${name}() {}\n`).join("") + "export default {};\n"
    )
    return target
  }

  let js = stripTypeScriptTypes(fs.readFileSync(file, "utf8"), { mode: "strip" })
  js = js.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
  js = js.replace(/^(\s*(?:import|export)\b[^;\n]*?\bfrom\s+)(["'])([^"']+)\2/gm, (whole, head, quote, specifier) => {
    if (specifier.endsWith(".css")) return whole
    if (specifier.startsWith(".")) {
      const base = path.resolve(path.dirname(file), specifier)
      const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`, `${base}.mjs`].find(
        (candidate) => fs.existsSync(candidate) && fs.statSync(candidate).isFile()
      )
      if (!found) return whole
      return `${head}${quote}${pathToFileURL(compileTs(found)).href}${quote}`
    }
    return `${head}${quote}${pathToFileURL(stubForPackage(specifier, head)).href}${quote}`
  })
  fs.writeFileSync(target, js)
  return target
}

const loadTs = (rel) => import(pathToFileURL(compileTs(path.join(srcDir, rel))).href)

const makeRun = (overrides = {}) => ({
  id: "run-110",
  project_id: "proj-1",
  number: 110,
  name: "FIR-110",
  kind: "call",
  status: "in_progress",
  cancel_requested: false,
  target: "ideogram-4-6/generate",
  machine: "pod-h200",
  created_at_ms: 100_000,
  started_at_ms: 100_000,
  output: [],
  progress: {
    stage: "expanding prompt",
    completed: 0,
    total: 0,
    bytes_done: 0,
    bytes_total: 0,
    step_ms: 0,
    step_steady_ms: 0,
    at_ms: 100_000,
    eta_s: null,
    eta_basis: "first_run",
  },
  ...overrides,
})

test("progress formatting NEVER prints 'time left unknown' or '0s left' and shows live elapsed time", async () => {
  const { eta, progressWords, secondsLeft, stageLine, workWords } = await loadTs("panels/runs/words.ts")

  const expanding = makeRun()
  const now = 114_000

  assert.equal(eta(expanding), "estimating (first run)")
  assert.doesNotMatch(eta(expanding) ?? "", /time left unknown/i)
  assert.equal(secondsLeft(expanding), undefined)

  // Machine popover / queue line shows stage + elapsed + first-run context.
  const work = workWords(expanding, now)
  assert.equal(work, "Expanding prompt · 14s (first run)")
  assert.doesNotMatch(work, /time left unknown/i)

  // Runs list with `now` shows live elapsed seconds on first-run instead of static estimating copy.
  const progWithNow = progressWords(expanding, { now })
  assert.equal(progWithNow, "Expanding prompt · 14s (first run)")
  assert.doesNotMatch(progWithNow, /time left unknown/i)

  // Without `now`, still falls back cleanly to estimating (first run), preserving existing behavior.
  const progNoNow = progressWords(expanding)
  assert.equal(progNoNow, "Expanding prompt · estimating (first run)")
  assert.doesNotMatch(progNoNow, /time left unknown/i)

  // Non-positive ETAs (0 or negative) NEVER print "0s left" — fall back to live elapsed time.
  for (const badEta of [0, -3]) {
    const overdue = makeRun({
      progress: {
        stage: "denoising",
        completed: 8,
        total: 8,
        bytes_done: 0,
        bytes_total: 0,
        step_ms: 700,
        step_steady_ms: 700,
        at_ms: 112_000,
        eta_s: badEta,
        eta_basis: "steps",
      },
    })
    assert.equal(secondsLeft(overdue), undefined)
    assert.equal(eta(overdue), null)
    const overdueWork = workWords(overdue, now)
    assert.equal(overdueWork, "Rendering, step 8 of 8 · 14s")
    assert.doesNotMatch(overdueWork, /0s left|time left unknown/i)
    const overdueProgress = progressWords(overdue, { now })
    assert.equal(overdueProgress, "Rendering · step 8 of 8 · 14s")
    assert.doesNotMatch(overdueProgress, /0s left|time left unknown/i)
  }

  // Positive ETA still formats cleanly.
  const stepping = makeRun({
    progress: {
      stage: "denoising",
      completed: 3,
      total: 8,
      bytes_done: 0,
      bytes_total: 0,
      step_ms: 800,
      step_steady_ms: 800,
      at_ms: 112_000,
      eta_s: 4,
      eta_basis: "steps",
    },
  })
  assert.equal(stageLine(stepping.progress), "Rendering, step 3 of 8")
  assert.equal(secondsLeft(stepping), 4)
  assert.equal(eta(stepping), "4s left")
  assert.equal(workWords(stepping, now), "Rendering, step 3 of 8 · 4s left")
  assert.equal(progressWords(stepping, { now }), "Rendering · step 3 of 8 · 4s left")
})

test("cancel_requested and canceled status immediately override stale stage, queue position, and ETA", async () => {
  const { eta, progressWords, secondsLeft, statusWord, workWords } = await loadTs("panels/runs/words.ts")

  // Queued run with cancel_requested shows "Canceling", NOT "Queued, 1st in line".
  const queuedCanceling = makeRun({
    status: "queued",
    queue_position: 1,
    cancel_requested: true,
    waiting: "queued: waiting for GPU",
  })
  assert.equal(statusWord(queuedCanceling), "Canceling")
  assert.equal(eta(queuedCanceling), null)
  assert.equal(secondsLeft(queuedCanceling), undefined)
  assert.equal(workWords(queuedCanceling, 120_000), "Canceling…")
  assert.equal(progressWords(queuedCanceling, { now: 120_000 }), "Canceling…")

  // Running run with cancel_requested suppresses stale "Expanding prompt" and ETA.
  const runningCanceling = makeRun({
    status: "in_progress",
    cancel_requested: true,
    progress: {
      ...makeRun().progress,
      eta_s: 30,
      eta_basis: "steps",
    },
  })
  assert.equal(statusWord(runningCanceling), "Canceling")
  assert.equal(eta(runningCanceling), null)
  assert.equal(secondsLeft(runningCanceling), undefined)
  assert.equal(workWords(runningCanceling, 120_000), "Canceling…")
  assert.equal(progressWords(runningCanceling, { now: 120_000 }), "Canceling…")

  // Settled canceled run shows "Canceled" (or its reason), never stale stage or ETA.
  const canceledNoReason = makeRun({
    status: "canceled",
    cancel_requested: true,
    reason: null,
  })
  assert.equal(statusWord(canceledNoReason), "Canceled")
  assert.equal(eta(canceledNoReason), null)
  assert.equal(workWords(canceledNoReason, 120_000), "Canceled")
  assert.equal(progressWords(canceledNoReason, { now: 120_000 }), "Canceled")

  const canceledWithReason = makeRun({
    status: "canceled",
    cancel_requested: true,
    reason: { code: "canceled", message: "canceled before it was sent" },
  })
  assert.equal(progressWords(canceledWithReason, { now: 120_000 }), "canceled before it was sent")
})

test("CanvasStore cancelTake and cancelRender show immediate optimistic Canceling, dedupe double-clicks, apply response, and roll back on error", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")

  const flushMicrotasks = async () => {
    for (let i = 0; i < 6; i++) await Promise.resolve()
  }

  const makeStore = (clientOverrides = {}) => {
    const outbox = {
      add(action) {
        const controller = new AbortController()
        Promise.resolve()
          .then(() => action.send(controller.signal, "act-1"))
          .then(
            (answer) => action.done?.(answer),
            (error) => action.refused?.(error)
          )
        return action
      },
      clear() {},
    }
    const client = {
      cancelRun: async () => makeRun({ status: "canceled", cancel_requested: true }),
      cancelTakes: async () => ({}),
      cancelRender: async () => ({ dropped: [], canceled: [110] }),
      asset: async () => ({}),
      project: async () => ({ id: "proj-1", assets: [], entities: [] }),
      ...clientOverrides,
    }
    const store = new CanvasStore(client, outbox)
    store.projectId = "proj-1"
    return store
  }

  // 1. cancelTake on a watched active run immediately marks run.cancel_requested + view.canceling,
  //    deduplicates double-clicks, and applies the server's returned Run (status: "canceled").
  let cancelRunCalls = 0
  let resolveCancelRun
  const store1 = makeStore({
    cancelRun: () => {
      cancelRunCalls += 1
      return new Promise((resolve) => {
        resolveCancelRun = resolve
      })
    },
  })
  const run110 = makeRun()
  store1.runs.set(110, run110)
  store1.owners.set(110, "hero")
  store1.ids.set("hero", "e1")
  store1.namesById.set("e1", "hero")
  store1.served.set("e1", "hero")
  store1.views.set("hero", {
    name: "hero",
    here: true,
    watch: "take-1",
    run: run110,
    asset: {
      name: "hero",
      standing: "making",
      kind: "image",
      noun: "version",
      tool: "ideogram-4-6/generate",
      versions: 0,
      status: "",
      fields: {},
      making: [110],
      takes: [{ id: "take-1", run: 110 }],
    },
  })

  store1.cancelTake("hero", { id: "take-1", run: 110 })
  const optimisticView = store1.get("hero")
  assert.equal(optimisticView.canceling, true, "sole active take cancel must immediately set view.canceling")
  assert.equal(optimisticView.run.cancel_requested, true, "optimistic run must immediately set cancel_requested")
  assert.equal(optimisticView.watch, undefined)
  assert.deepEqual(optimisticView.gone, ["take-1"])

  // Double-clicking cancelTake must be ignored once cancel_requested is set.
  store1.cancelTake("hero", { id: "take-1", run: 110 })
  await flushMicrotasks()
  assert.equal(cancelRunCalls, 1, "double-click must not issue a second cancelRun RPC")

  // Resolving cancelRun with settled status immediately updates view.run to "canceled" and clears canceling without waiting for SSE.
  resolveCancelRun(makeRun({ status: "canceled", cancel_requested: true }))
  await flushMicrotasks()
  assert.equal(store1.get("hero").run.status, "canceled")
  assert.equal(store1.get("hero").canceling, undefined, "terminal canceled run in applyRun must clear view.canceling")

  // 2. cancelTake rolls back optimistic state if the server refuses.
  const store2 = makeStore({
    cancelRun: async () => {
      throw new Error("network down")
    },
  })
  const run111 = makeRun({ id: "run-111", number: 111, name: "FIR-111" })
  store2.runs.set(111, run111)
  store2.owners.set(111, "hero")
  store2.ids.set("hero", "e1")
  store2.namesById.set("e1", "hero")
  store2.served.set("e1", "hero")
  store2.views.set("hero", {
    name: "hero",
    here: true,
    watch: "take-2",
    run: run111,
    asset: {
      name: "hero",
      standing: "making",
      kind: "image",
      noun: "version",
      tool: "ideogram-4-6/generate",
      versions: 0,
      status: "",
      fields: {},
      making: [111],
      takes: [{ id: "take-2", run: 111 }],
    },
  })

  store2.cancelTake("hero", { id: "take-2", run: 111 })
  assert.equal(store2.get("hero").canceling, true)
  assert.equal(store2.get("hero").run.cancel_requested, true)
  await flushMicrotasks()
  assert.equal(store2.get("hero").canceling, undefined, "failed cancelTake must clear optimistic canceling")
  assert.equal(store2.get("hero").run.cancel_requested, false, "failed cancelTake must restore prior run")
  assert.equal(store2.get("hero").watch, "take-2", "failed cancelTake must restore watch")
  assert.equal(store2.get("hero").gone, undefined, "failed cancelTake must remove take from gone")

  // 3. cancelRender sets canceling even on early asked/standing renders, blocks double-click, and rolls back on error.
  let cancelRenderCalls = 0
  let rejectCancelRender
  const store3 = makeStore({
    cancelRender: () => {
      cancelRenderCalls += 1
      return new Promise((_, reject) => {
        rejectCancelRender = reject
      })
    },
  })
  const run112 = makeRun({ id: "run-112", number: 112, name: "FIR-112" })
  store3.runs.set(112, run112)
  store3.owners.set(112, "hero")
  store3.ids.set("hero", "e1")
  store3.namesById.set("e1", "hero")
  store3.served.set("e1", "hero")
  store3.views.set("hero", {
    name: "hero",
    asked: 1,
    run: run112,
    asset: {
      name: "hero",
      standing: "making",
      kind: "image",
      noun: "version",
      tool: "ideogram-4-6/generate",
      versions: 0,
      status: "",
      fields: {},
      making: [],
    },
  })

  store3.cancelRender("hero")
  assert.equal(store3.get("hero").canceling, true)
  assert.equal(store3.get("hero").run.cancel_requested, true)
  store3.cancelRender("hero")
  await flushMicrotasks()
  assert.equal(cancelRenderCalls, 1, "double-clicking cancelRender must not issue duplicate RPC")

  rejectCancelRender(new Error("boom"))
  await flushMicrotasks()
  assert.equal(store3.get("hero").canceling, undefined)
  assert.equal(store3.get("hero").run.cancel_requested, false)

  // 4. applyRun delivers terminal status: "canceled" even when asset.making is already empty and no glimpse exists.
  store3.views.set("hero", {
    name: "hero",
    canceling: true,
    run: makeRun({ id: "run-112", number: 112, name: "FIR-112", cancel_requested: true }),
    asset: {
      name: "hero",
      standing: "making",
      kind: "image",
      noun: "version",
      tool: "ideogram-4-6/generate",
      versions: 0,
      status: "",
      fields: {},
      making: [],
    },
  })
  store3.applyRun(makeRun({ id: "run-112", number: 112, name: "FIR-112", status: "canceled", cancel_requested: true }))
  assert.equal(store3.get("hero").run.status, "canceled")
  assert.equal(store3.get("hero").canceling, undefined)

  // 5. SSE fresher/terminal Run arriving while cancelTake or cancelRender POST is in flight must NEVER be clobbered on POST rejection,
  //    and cancelTake rollback must preserve newly queued entries in `taking` and never restore `watch` onto a settled run.
  let rejectTakeCancel
  const store4 = makeStore({
    cancelRun: () =>
      new Promise((_, reject) => {
        rejectTakeCancel = reject
      }),
  })
  const run113 = makeRun({ id: "run-113", number: 113, name: "FIR-113" })
  store4.runs.set(113, run113)
  store4.owners.set(113, "hero")
  store4.ids.set("hero", "e1")
  store4.namesById.set("e1", "hero")
  store4.served.set("e1", "hero")
  store4.views.set("hero", {
    name: "hero",
    here: true,
    watch: "take-3",
    run: run113,
    taking: [{ id: "take-3", until: 999 }],
    asset: {
      name: "hero",
      standing: "making",
      kind: "image",
      noun: "version",
      tool: "ideogram-4-6/generate",
      versions: 0,
      status: "",
      fields: {},
      making: [113],
      takes: [{ id: "take-3", run: 113 }],
    },
  })

  store4.cancelTake("hero", { id: "take-3", run: 113 })
  await flushMicrotasks()
  // While cancel POST is in flight, a newer take is queued and SSE delivers terminal "completed" for run 113.
  store4.patch("hero", { taking: [{ id: "take-new", until: 1000 }] })
  const settled113 = makeRun({ id: "run-113", number: 113, name: "FIR-113", status: "completed", cancel_requested: false })
  store4.applyRun(settled113)
  rejectTakeCancel(new Error("late 500"))
  await flushMicrotasks()
  assert.equal(store4.runs.get(113).status, "completed", "refused cancelTake must NOT clobber fresher SSE run in store.runs")
  assert.equal(store4.get("hero").run.status, "completed", "refused cancelTake must NOT clobber fresher SSE run in view.run")
  assert.equal(store4.get("hero").watch, undefined, "refused cancelTake must NOT restore watch onto a settled run")
  assert.deepEqual(
    store4.get("hero").taking,
    [{ id: "take-new", until: 1000 }],
    "refused cancelTake must preserve newly queued takes and not re-add settled take"
  )

  // When cancelTake rejects while run is still live (non-settled) and a new take was added in flight, restore ONLY the removed take.
  let rejectTakeCancelLive
  const store4b = makeStore({
    cancelRun: () =>
      new Promise((_, reject) => {
        rejectTakeCancelLive = reject
      }),
  })
  const run114 = makeRun({ id: "run-114", number: 114, name: "FIR-114" })
  store4b.runs.set(114, run114)
  store4b.owners.set(114, "hero")
  store4b.ids.set("hero", "e1")
  store4b.namesById.set("e1", "hero")
  store4b.served.set("e1", "hero")
  store4b.views.set("hero", {
    name: "hero",
    here: true,
    watch: "take-4",
    run: run114,
    taking: [{ id: "take-4", until: 999 }],
    asset: {
      name: "hero",
      standing: "making",
      kind: "image",
      noun: "version",
      tool: "ideogram-4-6/generate",
      versions: 0,
      status: "",
      fields: {},
      making: [114],
      takes: [{ id: "take-4", run: 114 }],
    },
  })
  store4b.cancelTake("hero", { id: "take-4", run: 114 })
  await flushMicrotasks()
  store4b.patch("hero", { taking: [{ id: "take-fresh", until: 1001 }] })
  rejectTakeCancelLive(new Error("timeout"))
  await flushMicrotasks()
  assert.deepEqual(
    store4b.get("hero").taking.map((t) => t.id),
    ["take-fresh", "take-4"],
    "refused cancelTake must restore only the removed take without clobbering newly added takes"
  )

  // Same object-identity guard for cancelRender when SSE delivers a newer/terminal Run before POST rejects.
  let rejectRenderCancel
  const store5 = makeStore({
    cancelRender: () =>
      new Promise((_, reject) => {
        rejectRenderCancel = reject
      }),
  })
  const run115 = makeRun({ id: "run-115", number: 115, name: "FIR-115" })
  store5.runs.set(115, run115)
  store5.owners.set(115, "hero")
  store5.ids.set("hero", "e1")
  store5.namesById.set("e1", "hero")
  store5.served.set("e1", "hero")
  store5.views.set("hero", {
    name: "hero",
    run: run115,
    asset: {
      name: "hero",
      standing: "making",
      kind: "image",
      noun: "version",
      tool: "ideogram-4-6/generate",
      versions: 0,
      status: "",
      fields: {},
      making: [115],
    },
  })
  store5.cancelRender("hero")
  await flushMicrotasks()
  const sseCanceled115 = makeRun({ id: "run-115", number: 115, name: "FIR-115", status: "canceled", cancel_requested: true })
  store5.applyRun(sseCanceled115)
  rejectRenderCancel(new Error("transient 502"))
  await flushMicrotasks()
  assert.equal(store5.runs.get(115).status, "canceled", "refused cancelRender must NOT clobber fresher SSE run in store.runs")
  assert.equal(store5.get("hero").run.status, "canceled", "refused cancelRender must NOT clobber fresher SSE run in view.run")

  // 6. cancelRender resolving with `{ dropped: [], canceled: [] }` clears view.canceling immediately and triggers readAfter;
  //    store.run() also explicitly clears canceling so Undo never inherits a stuck Canceling state.
  let readAfterCalls = 0
  const store6 = makeStore({
    cancelRender: async () => ({ dropped: [], canceled: [] }),
    render: async () => ({}),
  })
  store6.readAfter = () => {
    readAfterCalls += 1
  }
  store6.machines = () => ["pod-h200"]
  store6.save = async () => true
  store6.ids.set("hero", "e1")
  store6.namesById.set("e1", "hero")
  store6.served.set("e1", "hero")
  store6.views.set("hero", {
    name: "hero",
    asked: 1,
    asset: {
      name: "hero",
      standing: "making",
      kind: "image",
      noun: "version",
      tool: "ideogram-4-6/generate",
      versions: 0,
      status: "",
      fields: {},
      making: [],
    },
  })
  store6.cancelRender("hero")
  assert.equal(store6.get("hero").canceling, true)
  await flushMicrotasks()
  assert.equal(store6.get("hero").canceling, undefined, "cancelRender with no live canceled runs must clear view.canceling")
  assert.equal(readAfterCalls, 1, "cancelRender done must trigger readAfter")

  // Clicking Undo / re-rendering via store.run() clears any lingering canceling flag immediately.
  store6.patch("hero", { canceling: true })
  store6.run("hero")
  assert.equal(store6.get("hero").canceling, undefined, "store.run() must clear canceling so Undo never strands Canceling")

  // 7. cancelTake must NOT set view.canceling when another optimistic entry remains in `taking`.
  const store7 = makeStore()
  const run116 = makeRun({ id: "run-116", number: 116, name: "FIR-116" })
  store7.runs.set(116, run116)
  store7.owners.set(116, "hero")
  store7.ids.set("hero", "e1")
  store7.namesById.set("e1", "hero")
  store7.served.set("e1", "hero")
  store7.views.set("hero", {
    name: "hero",
    run: run116,
    taking: [{ id: "take-a", until: 999 }, { id: "take-b", until: 999 }],
    asset: {
      name: "hero",
      standing: "making",
      kind: "image",
      noun: "version",
      tool: "ideogram-4-6/generate",
      versions: 0,
      status: "",
      fields: {},
      making: [116],
      takes: [{ id: "take-a", run: 116 }],
    },
  })
  store7.cancelTake("hero", { id: "take-a", run: 116 })
  assert.equal(store7.get("hero").canceling, undefined, "cancelTake must not mark whole box canceling while another optimistic take remains in taking")
})

test("RunFace, TakeProgress, RunDrawer, MachineTabs, and Queue handle canceled and canceling states explicitly", () => {
  const runFaceSrc = fs.readFileSync(path.join(srcDir, "canvas/RunFace.tsx"), "utf8")
  const canceledIdx = runFaceSrc.indexOf('run?.status === "canceled"')
  const cancelingIdx = runFaceSrc.indexOf("seen.canceling || run?.cancel_requested")
  assert.ok(canceledIdx > 0 && cancelingIdx > 0, "RunFace must handle both canceled and canceling")
  assert.ok(canceledIdx < cancelingIdx, "RunFace must check status === 'canceled' BEFORE canceling so settled canceled runs immediately show Canceled")
  assert.match(runFaceSrc, /const ENDS = \[[^\]]*"canceled"/)

  const takeProgressSrc = fs.readFileSync(path.join(srcDir, "canvas/TakeProgress.tsx"), "utf8")
  const tpCanceledIdx = takeProgressSrc.indexOf('run.status === "canceled"')
  const tpCancelingIdx = takeProgressSrc.indexOf("run.cancel_requested")
  assert.ok(tpCanceledIdx > 0 && tpCancelingIdx > 0 && tpCanceledIdx < tpCancelingIdx)
  assert.match(takeProgressSrc, /const stopped = now\.phase === "Canceled" \|\| now\.phase === "Canceling"/)

  const runDrawerSrc = fs.readFileSync(path.join(srcDir, "panels/runs/RunDrawer.tsx"), "utf8")
  assert.match(runDrawerSrc, /queries\.setQueryData\(\["project-run",\s*project,\s*updated\.number\],\s*updated\)/)
  assert.match(runDrawerSrc, /const canceling = Boolean\(live && \(run\.cancel_requested \|\| cancel\.busy\)\)/)

  const runsSrc = fs.readFileSync(path.join(srcDir, "panels/runs/Runs.tsx"), "utf8")
  assert.match(runsSrc, /progressWords\(run,\s*\{\s*now\s*\}\)/)

  const machineTabsSrc = fs.readFileSync(path.join(srcDir, "panels/machines/MachineTabs.tsx"), "utf8")
  assert.match(machineTabsSrc, /run\.status === "canceled"\s*\?\s*"Canceled"/)
  assert.match(machineTabsSrc, /canceling\s*\?\s*"Canceling…"/)

  const queueSrc = fs.readFileSync(path.join(srcDir, "panels/machines/Queue.tsx"), "utf8")
  assert.match(queueSrc, /run\.status === "canceled"\s*\?\s*"Canceled"/)
  assert.match(queueSrc, /canceling\s*\?\s*"Canceling…"/)
})
