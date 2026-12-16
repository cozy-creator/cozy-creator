import assert from "node:assert/strict"
import test from "node:test"
import { loadTs } from "./_ts_loader.mjs"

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
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { isRenderCanceling, optimisticTakesOf, suppressedTakesOf, watchTakeOf } = await loadTs("canvas/state/index.ts")
  const { nextProjectOrder } = await loadTs("api/projectOrder.ts")

  const flushMicrotasks = async () => {
    for (let i = 0; i < 6; i++) await Promise.resolve()
  }

  const makeStore = (clientOverrides = {}, ports = {}) => {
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
      render: async () => ({}),
      asset: async () => ({}),
      project: async () => ({ id: "proj-1", assets: [], entities: [] }),
      ...clientOverrides,
    }
    const store = new CanvasStore(client, outbox, "proj-1", [], ports)
    store.attach(new Board())
    return store
  }

  const seedHero = (store, { asset, run, watch, here = true } = {}) => {
    const began = nextProjectOrder()
    store.applyCanvas({ hero: { x: 0, y: 0, w: 300 } }, 1, 1)
    store.applyState({
      id: "proj-1",
      path: "/tmp/p",
      busy: false,
      began,
      wholeBegan: began,
      assets: [asset],
    })
    if (run) {
      store.applyRun(run)
    }
    if (here) store.patchUi("hero", { here: true })
    if (watch) store.watchTake("hero", watch)
  }

  // 1. cancelTake on a watched active run immediately marks run.cancel_requested + canceling,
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
  seedHero(store1, {
    run: run110,
    watch: "take-1",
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
  assert.equal(isRenderCanceling(optimisticView), true, "sole active take cancel must immediately set canceling")
  assert.equal(optimisticView.run.cancel_requested, true, "optimistic run must immediately set cancel_requested")
  assert.equal(watchTakeOf(optimisticView), undefined)
  assert.deepEqual([...suppressedTakesOf(optimisticView)], ["take-1"])

  // Double-clicking cancelTake must be ignored once cancel_requested is set.
  store1.cancelTake("hero", { id: "take-1", run: 110 })
  await flushMicrotasks()
  assert.equal(cancelRunCalls, 1, "double-click must not issue a second cancelRun RPC")

  // Resolving cancelRun with settled status immediately updates view.run to "canceled" and clears canceling without waiting for SSE.
  resolveCancelRun(makeRun({ status: "canceled", cancel_requested: true }))
  await flushMicrotasks()
  assert.equal(store1.get("hero").run.status, "canceled")
  assert.equal(isRenderCanceling(store1.get("hero")), false, "terminal canceled run in applyRun must clear canceling")

  // 2. cancelTake rolls back optimistic state if the server refuses.
  const store2 = makeStore({
    cancelRun: async () => {
      throw new Error("network down")
    },
  })
  const run111 = makeRun({ id: "run-111", number: 111, name: "FIR-111" })
  seedHero(store2, {
    run: run111,
    watch: "take-2",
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
  assert.equal(isRenderCanceling(store2.get("hero")), true)
  assert.equal(store2.get("hero").run.cancel_requested, true)
  await flushMicrotasks()
  assert.equal(isRenderCanceling(store2.get("hero")), false, "failed cancelTake must clear optimistic canceling")
  assert.equal(store2.get("hero").run.cancel_requested, false, "failed cancelTake must restore prior run")
  assert.equal(watchTakeOf(store2.get("hero")), "take-2", "failed cancelTake must restore watch")
  assert.equal(suppressedTakesOf(store2.get("hero")).size, 0, "failed cancelTake must remove take from suppressed")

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
  }, { machines: () => ["pod-h200"] })
  const run112 = makeRun({ id: "run-112", number: 112, name: "FIR-112" })
  seedHero(store3, {
    run: run112,
    here: false,
    asset: {
      name: "hero",
      standing: "making",
      kind: "image",
      noun: "version",
      tool: "ideogram-4-6/generate",
      versions: 0,
      status: "",
      fields: {},
      making: [112],
    },
  })

  store3.cancelRender("hero")
  assert.equal(isRenderCanceling(store3.get("hero")), true)
  assert.equal(store3.get("hero").run.cancel_requested, true)
  store3.cancelRender("hero")
  await flushMicrotasks()
  assert.equal(cancelRenderCalls, 1, "double-clicking cancelRender must not issue duplicate RPC")

  rejectCancelRender(new Error("boom"))
  await flushMicrotasks()
  assert.equal(isRenderCanceling(store3.get("hero")), false)
  assert.equal(store3.get("hero").run.cancel_requested, false)

  // 4. applyRun delivers terminal status: "canceled" even when asset.making is already empty and no glimpse exists.
  const store3b = makeStore({
    cancelRender: () => new Promise(() => {}),
  })
  const run112b = makeRun({ id: "run-112", number: 112, name: "FIR-112" })
  seedHero(store3b, {
    run: run112b,
    here: false,
    asset: {
      name: "hero",
      standing: "making",
      kind: "image",
      noun: "version",
      tool: "ideogram-4-6/generate",
      versions: 0,
      status: "",
      fields: {},
      making: [112],
    },
  })
  store3b.cancelRender("hero")
  // Server snapshot drops making[] while run 112 is still finishing cancellation
  const bEmpty = nextProjectOrder()
  store3b.applyState({
    id: "proj-1",
    path: "/tmp/p",
    busy: false,
    began: bEmpty,
    wholeBegan: bEmpty,
    assets: [{
      name: "hero",
      standing: "making",
      kind: "image",
      noun: "version",
      tool: "ideogram-4-6/generate",
      versions: 0,
      status: "",
      fields: {},
      making: [],
    }],
  })
  store3b.applyRun(makeRun({ id: "run-112", number: 112, name: "FIR-112", status: "canceled", cancel_requested: true }))
  assert.equal(store3b.get("hero").run.status, "canceled")
  assert.equal(isRenderCanceling(store3b.get("hero")), false)

  // 5. SSE fresher/terminal Run arriving while cancelTake or cancelRender POST is in flight must NEVER be clobbered on POST rejection,
  //    and cancelTake rollback must preserve newly queued entries in optimistic takes and never restore watch onto a settled run.
  let rejectTakeCancel
  const store4 = makeStore({
    cancelRun: () =>
      new Promise((_, reject) => {
        rejectTakeCancel = reject
      }),
    render: () => new Promise(() => {}),
  }, { machines: () => ["pod-h200"] })
  const run113 = makeRun({ id: "run-113", number: 113, name: "FIR-113" })
  seedHero(store4, {
    run: run113,
    watch: "take-3",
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
  store4.run("hero", { take: "take-new" })
  const settled113 = makeRun({ id: "run-113", number: 113, name: "FIR-113", status: "completed", cancel_requested: false })
  store4.applyRun(settled113)
  rejectTakeCancel(new Error("late 500"))
  await flushMicrotasks()
  assert.equal(store4.runs.get(113).status, "completed", "refused cancelTake must NOT clobber fresher SSE run in store.runs")
  assert.equal(store4.get("hero").run.status, "completed", "refused cancelTake must NOT clobber fresher SSE run in view.run")
  assert.equal(watchTakeOf(store4.get("hero")), undefined, "refused cancelTake must NOT restore watch onto a settled run")
  assert.deepEqual(
    optimisticTakesOf(store4.get("hero")).map((t) => t.id),
    ["take-new"],
    "refused cancelTake must preserve newly queued takes and not re-add settled take"
  )

  // When cancelTake rejects while run is still live (non-settled) and a new take was added in flight, restore ONLY the removed take.
  let rejectTakeCancelLive
  const store4b = makeStore({
    cancelRun: () =>
      new Promise((_, reject) => {
        rejectTakeCancelLive = reject
      }),
    render: () => new Promise(() => {}),
  }, { machines: () => ["pod-h200"] })
  const run114 = makeRun({ id: "run-114", number: 114, name: "FIR-114" })
  seedHero(store4b, {
    run: run114,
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
      takes: [],
    },
  })
  store4b.run("hero", { take: "take-4" })
  store4b.watchTake("hero", "take-4")
  store4b.cancelTake("hero", { id: "take-4", run: 114 })
  await flushMicrotasks()
  store4b.run("hero", { take: "take-fresh" })
  rejectTakeCancelLive(new Error("timeout"))
  await flushMicrotasks()
  assert.deepEqual(
    optimisticTakesOf(store4b.get("hero")).map((t) => t.id),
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
  seedHero(store5, {
    run: run115,
    here: false,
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

  // 6. cancelRender resolving with `{ dropped: [], canceled: [] }` clears canceling immediately and triggers readAfter;
  //    store.run() also explicitly clears canceling so Undo never inherits a stuck Canceling state.
  let readAfterCalls = 0
  const store6 = makeStore({
    cancelRender: async () => ({ dropped: [], canceled: [] }),
    render: async () => ({}),
  }, {
    machines: () => ["pod-h200"],
    readAgain: () => {
      readAfterCalls += 1
    },
  })
  store6.save = async () => true
  seedHero(store6, {
    here: false,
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
  store6.run("hero", { take: "take-early" })
  await flushMicrotasks()
  readAfterCalls = 0
  store6.cancelRender("hero")
  assert.equal(isRenderCanceling(store6.get("hero")), true)
  await flushMicrotasks()
  assert.equal(isRenderCanceling(store6.get("hero")), false, "cancelRender with no live canceled runs must clear canceling")
  assert.equal(readAfterCalls, 1, "cancelRender done must trigger readAgain/readAfter")

  // Clicking Undo / re-rendering via store.run() clears any lingering canceling flag immediately.
  let neverResolveCancel
  const store6b = makeStore({
    cancelRender: () => new Promise((r) => { neverResolveCancel = r }),
    render: async () => ({}),
  }, { machines: () => ["pod-h200"] })
  store6b.save = async () => true
  seedHero(store6b, {
    here: false,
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
  store6b.cancelRender("hero")
  assert.equal(isRenderCanceling(store6b.get("hero")), true)
  store6b.run("hero")
  assert.equal(isRenderCanceling(store6b.get("hero")), false, "store.run() must clear canceling so Undo never strands Canceling")
  void neverResolveCancel

  // 7. cancelTake must NOT set canceling when another optimistic entry remains in optimistic takes.
  const store7 = makeStore({ render: () => new Promise(() => {}) }, { machines: () => ["pod-h200"] })
  const run116 = makeRun({ id: "run-116", number: 116, name: "FIR-116" })
  seedHero(store7, {
    run: run116,
    here: false,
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
  store7.run("hero", { take: "take-b" })
  store7.cancelTake("hero", { id: "take-a", run: 116 })
  assert.equal(isRenderCanceling(store7.get("hero")), false, "cancelTake must not mark whole box canceling while another optimistic take remains")
  for (const s of [store1, store2, store3, store3b, store4, store4b, store5, store6, store6b, store7]) s.retire()
})

