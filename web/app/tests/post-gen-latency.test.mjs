import assert from "node:assert/strict"
import test from "node:test"
import { createTsLoader } from "./_ts_loader.mjs"

// Observe Bridge's unchanged production implementation without exporting it in the product (same as project-presence.mjs).
const { loadTs } = createTsLoader({
  transform: (rel, src) => (rel === "app/Connection.tsx" ? `${src}\nexport { Bridge };\n` : src),
})

const thumbs = await loadTs("api/thumbs.ts")
const { Bridge } = await loadTs("app/Connection.tsx")

test("thumbWait starts at 200ms and doubles up to 6400ms", () => {
  assert.equal(thumbs.thumbWait(1), 200)
  assert.equal(thumbs.thumbWait(2), 400)
  assert.equal(thumbs.thumbWait(3), 800)
  assert.equal(thumbs.thumbWait(4), 1600)
  assert.equal(thumbs.thumbWait(5), 3200)
  assert.equal(thumbs.thumbWait(6), 6400)
  assert.equal(thumbs.thumbWait(10), 6400)
})

test("asking() retries immediately when thumb SSE arrives while 202 is in flight", async () => {
  const project = "proj-race"
  const sha = "sha256:" + "a".repeat(64)
  let calls = 0
  let started = 0
  let resolveSecond
  const second = new Promise((res) => { resolveSecond = res })
  let asked
  asked = thumbs.asking(project, sha, `/v1/projects/${project}/thumbs/${sha}`, () => {
    calls++
    if (calls === 1) {
      // Simulate SSE thumb event arriving while the first HTTP 202 response is still in flight.
      thumbs.heardThumb({ type: "thumb", project, sha256: sha })
      started = performance.now()
      asked.pending()
    } else if (calls === 2) {
      resolveSecond(performance.now())
      // A second 202 with no new thumb event must NOT tight-loop; it sleeps thumbWait(1).
      asked.pending()
    }
  })

  asked.start()
  const at = await second
  assert.ok(at - started < 100, `expected immediate retry, took ${at - started}ms`)
  // Give microtasks a chance to flush and confirm no tight loop occurred.
  await new Promise((res) => setTimeout(res, 25))
  assert.equal(calls, 2)
  asked.stop()
})

test("asking() retries immediately when project.vault arrives while 202 is in flight", async () => {
  const project = "proj-vault-race"
  const sha = "sha256:" + "b".repeat(64)
  let calls = 0
  let started = 0
  let resolveSecond
  const second = new Promise((res) => { resolveSecond = res })
  let asked
  asked = thumbs.asking(project, sha, `/v1/projects/${project}/thumbs/${sha}`, () => {
    calls++
    if (calls === 1) {
      thumbs.heardThumb({ type: "project.vault", id: project, state: "unlocked" })
      started = performance.now()
      asked.pending()
    } else if (calls === 2) {
      resolveSecond(performance.now())
    }
  })

  asked.start()
  const at = await second
  assert.ok(at - started < 100, `expected immediate vault retry, took ${at - started}ms`)
  assert.equal(calls, 2)
  asked.stop()
})

function makeBridgeHarness(initialState) {
  let state = initialState
  const readCalls = []
  let wholeCalls = 0
  const waiters = []
  const notify = () => { while (waiters.length) waiters.shift()() }
  const waitCall = (pred) => new Promise((res) => {
    const check = () => { if (pred()) res(); else waiters.push(check) }
    check()
  })
  const queries = {
    getQueryCache: () => ({
      find: () => ({ getObserversCount: () => 1, promise: null, invalidate() {} }),
      findAll: () => [],
    }),
    getQueryData: () => state,
    setQueryData: (_key, updater) => {
      state = typeof updater === "function" ? updater(state) : updater
    },
    refetchQueries: async () => {
      wholeCalls++
      readCalls.push({ whole: true, at: performance.now() })
      notify()
    },
  }
  const client = {
    readAssets: async (_id, names) => {
      readCalls.push({ whole: false, names: [...names], at: performance.now() })
      notify()
      return { found: [], heads: [] }
    },
    projectHead: async () => undefined,
    allowProject() {},
    retireProject() {},
  }
  const bridge = new Bridge(queries, client, () => {})
  return { bridge, readCalls, waitCall, setState: (next) => { state = next }, getWholeCalls: () => wholeCalls }
}

test("Bridge bypasses READ_GAP_MS once for targeted landing newest absent version, then coalesces repeated bursts", async () => {
  const id = "proj-bridge-landing"
  const h = makeBridgeHarness({
    assets: [{ name: "hero", prefixes: [{ number: 1, main: { sha256: "sha256:111", absent: true } }] }],
  })

  // First read (ProjectChanged #1) runs immediately (`baseDelay === 0`) and records v1(absent: true).
  h.bridge.changed(id, { assets: ["hero"] })
  await h.waitCall(() => h.readCalls.length === 1)
  const t1 = h.readCalls[0].at

  // Second read (ProjectChanged #2) arrives right away while newest version v1 is still absent -> one-shot fast bypass (< 120ms, not 250ms).
  h.bridge.changed(id, { assets: ["hero"] })
  await h.waitCall(() => h.readCalls.length === 2)
  const dtFast = h.readCalls[1].at - t1
  assert.ok(dtFast < 120, `expected landing newest absent version to bypass READ_GAP_MS, took ${dtFast.toFixed(1)}ms`)

  // Repeated SSE burst while v1 stays absent (e.g. a permanently remote `stays` asset) MUST coalesce under READ_GAP_MS!
  const t2 = h.readCalls[1].at
  h.bridge.changed(id, { assets: ["hero"] })
  await h.waitCall(() => h.readCalls.length === 3)
  const dtCoalesced = h.readCalls[2].at - t2
  assert.ok(dtCoalesced >= 180, `expected repeated burst on same absent version to coalesce under READ_GAP_MS, took ${dtCoalesced.toFixed(1)}ms`)
  h.bridge.forgetProject(id)
})

test("Bridge preserves READ_GAP_MS coalescing for historical absent v1 and for held.whole refreshes", async () => {
  const id = "proj-bridge-coalesce"
  const h = makeBridgeHarness({
    assets: [
      {
        name: "hero",
        prefixes: [
          { number: 1, main: { sha256: "sha256:old", absent: true } },
          { number: 2, main: { sha256: "sha256:new", absent: false } },
        ],
      },
      {
        name: "remote",
        prefixes: [{ number: 1, main: { sha256: "sha256:rem", absent: true } }],
      },
    ],
  })

  // Kick off an initial read so held.read is recent.
  h.bridge.changed(id, { assets: ["hero"] })
  await h.waitCall(() => h.readCalls.length === 1)
  const t1 = h.readCalls[0].at

  // Historical absent v1 on hero (v2 is present) MUST NOT bypass READ_GAP_MS.
  h.bridge.changed(id, { assets: ["hero"] })
  await h.waitCall(() => h.readCalls.length === 2)
  const dtHistorical = h.readCalls[1].at - t1
  assert.ok(dtHistorical >= 180, `expected historical absent v1 to coalesce under READ_GAP_MS, took ${dtHistorical.toFixed(1)}ms`)

  // Whole-project refresh (`held.whole`) MUST NOT bypass READ_GAP_MS even though `remote` has an absent newest version.
  const t2 = h.readCalls[1].at
  h.bridge.changed(id, {})
  await h.waitCall(() => h.readCalls.length === 3)
  const dtWhole = h.readCalls[2].at - t2
  assert.equal(h.getWholeCalls(), 1)
  assert.ok(dtWhole >= 180, `expected held.whole refresh to coalesce under READ_GAP_MS, took ${dtWhole.toFixed(1)}ms`)
  h.bridge.forgetProject(id)
})

test("single-image glimpse bridges shown.absent once local output url lands (no blank flash or remote note)", async () => {
  const { QUIET_RENDER, reconcileRenderFromRun, glimpseOf } = await loadTs("canvas/state/index.ts")
  const { present } = await loadTs("canvas/board/presentation.ts")

  const exportedRun = {
    id: "run-42",
    project_id: "proj-glimpse",
    number: 42,
    status: "completed",
    created_at_ms: 1000,
    output: [{ name: "image", index: 0, rev: 1, url: "/v1/runs/run-42/outputs/image", media_type: "image/webp" }],
  }
  const next = reconcileRenderFromRun(QUIET_RENDER, exportedRun, {
    making: [],
    shownAbsent: true,
    currentRunNumber: 42,
  })
  assert.equal(next.render.kind, "arriving")
  assert.equal(glimpseOf({ render: next.render })?.number, 42)

  const store = {
    projectId: "proj-glimpse",
    tools: { get: () => new Map() },
    get: () => undefined,
    shownName: (n) => n,
    waitsFor: () => null,
    aheadOf: () => undefined,
    preparing: () => undefined,
    boxOfRun: () => undefined,
    mentionedPictures: () => [],
    mentionOf: () => undefined,
  }
  const node = {
    id: "n-glimpse",
    name: "hero",
    box: { x: 0, y: 0, w: 240, h: 240 },
    selected: false,
    view: {
      id: "n-glimpse",
      localName: "hero",
      serverName: "hero",
      asset: {
        name: "hero",
        standing: "current",
        kind: "image",
        noun: "version",
        tool: "flux-2/image",
        versions: 1,
        version: 1,
        absent: true,
        machine: "gpu-pod-1",
        status: "",
        prefixes: [{ number: 1, run: 42, prefix: "abc", main: { sha256: "sha256:abc", absent: true, field: "image", machine: "gpu-pod-1" } }],
        fields: { node_kind: "image" },
      },
      overlay: { kind: "idle" },
      pose: { kind: "synced", card: { x: 0, y: 0, w: 240 } },
      render: next.render,
      run: exportedRun,
      ui: {},
    },
  }
  const shown = present(store, node, 2000)
  assert.equal(shown.picture?.kind, "image")
  assert.equal(shown.picture?.glimpse?.number, 42)
  assert.equal(shown.note, "")
})

test("Bridge flushes completed run.updated immediately even when arriving <16ms after in_progress (no flushing deadlock)", async () => {
  const id = "proj-run-flush"
  const delivered = []
  const queries = {
    getQueryCache: () => ({
      find: () => ({ getObserversCount: () => 1, promise: null, invalidate() {} }),
      findAll: () => [],
    }),
    getQueryData: () => undefined,
    getQueriesData: () => [],
    setQueryData: () => {},
    isFetching: () => 0,
    invalidateQueries: async () => {},
    refetchQueries: async () => {},
  }
  const client = {
    readAssets: async () => ({ found: [], heads: [] }),
    projectHead: async () => undefined,
    allowProject() {},
    retireProject() {},
  }
  const bridge = new Bridge(queries, client, () => {})
  const unsubscribe = bridge.onRun((run) => delivered.push(run))

  // Simulate in_progress scheduling the 16ms timer, followed synchronously (<16ms) by completed.
  bridge.handle({
    type: "run.updated",
    run: { id: "run-99", project_id: id, number: 99, status: "in_progress", output: [] },
  })
  bridge.handle({
    type: "run.updated",
    run: { id: "run-99", project_id: id, number: 99, status: "completed", output: [] },
  })

  // Must flush on the very next microtask (never deadlocked and never delayed 16ms).
  await Promise.resolve()
  await Promise.resolve()
  assert.equal(delivered.length, 1)
  assert.equal(delivered[0].status, "completed")

  // Subsequent run updates must continue delivering normally.
  bridge.handle({
    type: "run.updated",
    run: { id: "run-100", project_id: id, number: 100, status: "completed", output: [] },
  })
  await Promise.resolve()
  await Promise.resolve()
  assert.equal(delivered.length, 2)
  assert.equal(delivered[1].number, 100)

  unsubscribe()
  bridge.forgetProject(id)
})
