import assert from "node:assert/strict"
import test from "node:test"
import { loadTs } from "./_ts_loader.mjs"

if (typeof globalThis.localStorage === "undefined") {
  const mem = new Map()
  globalThis.localStorage = {
    getItem: (k) => (mem.has(k) ? mem.get(k) : null),
    setItem: (k, v) => void mem.set(k, String(v)),
    removeItem: (k) => void mem.delete(k),
    clear: () => mem.clear(),
  }
}
if (typeof globalThis.sessionStorage === "undefined") {
  const mem = new Map()
  globalThis.sessionStorage = {
    getItem: (k) => (mem.has(k) ? mem.get(k) : null),
    setItem: (k, v) => void mem.set(k, String(v)),
    removeItem: (k) => void mem.delete(k),
    clear: () => mem.clear(),
  }
}

const { orderTakes } = await loadTs("canvas/takeOrder.ts")
const { shownOf, selectedOf, viewedFailedVersion, reshapes } = await loadTs("canvas/shown.ts")
const { numbersOf } = await loadTs("canvas/versions.ts")
const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
const { Board } = await loadTs("canvas/board/Board.ts")
const { reconcileRenderFromSnapshot } = await loadTs("canvas/state/renderOverlay.ts")
const notes = await loadTs("ui/notes.ts")

const OOM_ERROR = {
  kind: "unavailable",
  code: "version_failed",
  cause: "cuda_out_of_memory",
  message: "hero: cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY",
  remedy: "Try a lower resolution or a larger GPU.",
  metadata: { machine: "gpu-box-1" },
}

const okVersion = (number, run) => ({
  number,
  id: `take-${number}`,
  prefix: `sha${number}`.padEnd(12, "0"),
  run,
  main: {
    output: "image",
    path: `files/${String(number).repeat(64).slice(0, 64)}.png`,
    sha256: `sha256:${String(number).repeat(64).slice(0, 64)}`,
    field: "image",
    width: 1024,
    height: 1024,
  },
})

const failedVersion = (number, run, error = OOM_ERROR) => ({
  number,
  id: `take-${number}`,
  prefix: "",
  run,
  main: null,
  failure: {
    ...error,
    metadata: { ...(error.metadata ?? {}), run },
  },
})

function makeSerialOutbox() {
  let chain = Promise.resolve()
  return {
    owed: { get: () => ({ count: 0, slow: false }), set() {}, subscribe: () => () => {} },
    add(action) {
      chain = chain.then(async () => {
        try {
          const answer = await action.send(new AbortController().signal, `act-${Math.random()}`)
          action.done?.(answer)
        } catch (error) {
          action.refused?.(error)
        }
      })
    },
    owing: () => () => {},
    back() {},
    wait: () => Promise.resolve(),
  }
}

function makeAsset(name, overrides = {}) {
  return {
    name,
    standing: "current",
    kind: "image",
    noun: "version",
    tool: "qwen-image-2/image",
    versions: 0,
    prefixes: [],
    status: "",
    etag: `etag-${name}-0`,
    fields: { node_kind: "image", instructions: "A red panda in a forest" },
    chosen: [],
    ...overrides,
  }
}

function makeRecord(asset, ui = {}) {
  return {
    id: "e1",
    localName: asset.name,
    serverName: asset.name,
    serverAsset: asset,
    asset,
    overlay: { kind: "idle" },
    pose: { kind: "synced", card: { x: 0, y: 0, w: 300 } },
    render: { kind: "quiet", suppressedTakes: new Set() },
    ui,
  }
}

test.afterEach(() => {
  notes.clearHistory()
  notes.close()
})

test("orderTakes keeps failed versions contiguous with zero gaps (v4 failed, v3, v2 failed, v1)", () => {
  const ordered = orderTakes({
    versions: [
      okVersion(1, 101),
      failedVersion(2, 102),
      okVersion(3, 103),
      failedVersion(4, 104),
    ],
  })

  assert.deepEqual(
    ordered.map((item) =>
      item.kind === "version" ? `v${item.version.number}${item.version.failure ? "(failed)" : ""}` : item.kind,
    ),
    ["v4(failed)", "v3", "v2(failed)", "v1"],
  )

  // A pending take that just settled as failed v4 is deduplicated from pending and stays in slot v4.
  const settled = orderTakes({
    pending: [{ id: "take-4", run: 104 }, { id: "take-5", queued: true }],
    versions: [
      okVersion(1, 101),
      failedVersion(2, 102),
      okVersion(3, 103),
      failedVersion(4, 104),
    ],
  })
  assert.deepEqual(
    settled.map((item) =>
      item.kind === "pending"
        ? `pending:${item.take.id}`
        : `v${item.version.number}${item.version.failure ? "(failed)" : ""}`,
    ),
    ["pending:take-5", "v4(failed)", "v3", "v2(failed)", "v1"],
  )
})

test("shownOf skips failed versions by default and only yields failed state when explicitly viewed", () => {
  const asset = makeAsset("hero", {
    versions: 3,
    version: 1,
    prefixes: [okVersion(1, 101), failedVersion(2, 102)],
  })

  // Default view (no ui.viewed): shows v1, never failed v2.
  const defaultNode = makeRecord(asset, { here: true })
  assert.equal(shownOf(defaultNode)?.number, 1)
  assert.equal(viewedFailedVersion(defaultNode), null)
  assert.equal(selectedOf(defaultNode)?.number, 1)

  // Even when asset.version is omitted, fallback skips failed v2 and picks v1.
  const noStandingVersion = makeRecord({ ...asset, version: null }, { here: true })
  assert.equal(shownOf(noStandingVersion)?.number, 1)
  assert.equal(selectedOf(noStandingVersion)?.number, 1)

  // Explicitly clicking failed v2 in Focus: shownOf returns null (so Focus renders error panel),
  // viewedFailedVersion returns v2, reshapes is false, and selectedOf STILL returns v1 for downstream refs.
  const viewingFailed = makeRecord(asset, { here: true, viewed: 2 })
  assert.equal(shownOf(viewingFailed), null)
  assert.equal(viewedFailedVersion(viewingFailed)?.number, 2)
  assert.equal(viewedFailedVersion(viewingFailed)?.failure.code, "version_failed")
  assert.equal(reshapes(viewingFailed), false)
  assert.equal(selectedOf(viewingFailed)?.number, 1)

  // Switching to New draft (`hereWords: true`) hides the failed take panel cleanly.
  const onNewDraft = makeRecord(asset, { here: true, viewed: 2, hereWords: true })
  assert.equal(viewedFailedVersion(onNewDraft), null)

  // `numbersOf` excludes failed takes so mention autocomplete/approval never offers them.
  assert.deepEqual(numbersOf({ ...asset, prefixes: [okVersion(1, 101), failedVersion(2, 102), okVersion(3, 103)] }), [1, 3])
})

test("CanvasStore notifies on 1st failure, 2nd identical-message failure, and failure after input edits, without spamming pre-existing failures on initial load", () => {
  const opened = []
  const discarded = []
  const client = {
    discardVersion: async (_proj, name, number) => {
      discarded.push({ name, number })
      return { name, number, noun: "version", stands: 5 }
    },
    run: async (_addr) => ({
      id: "run-205",
      number: 205,
      status: "in_progress",
      created_at_ms: Date.now(),
      output: [],
    }),
  }
  const store = new CanvasStore(client, makeSerialOutbox(), "proj-1", [], {
    openHere: (name) => opened.push(name),
  })
  store.attach(new Board())

  const projectOf = (asset, began) => ({
    id: "proj-1",
    code: "PRJ000001",
    key: "PRJ",
    path: "/tmp/proj-1",
    busy: false,
    assets: [asset],
    warnings: [],
    unsent: [],
    began,
    wholeBegan: began,
  })
  store.applyCanvas({ hero: { x: 0, y: 0, w: 300 } }, 1, 1)

  // 1. Initial load already has a historical failed v1 + asset.failure: MUST NOT spam any toast.
  const initialAsset = makeAsset("hero", {
    versions: 1,
    version: null,
    standing: "missing",
    inputs: "inp-0",
    prefixes: [failedVersion(1, 201)],
    failure: { ...OOM_ERROR, metadata: { machine: "gpu-box-1", run: 201 } },
  })
  store.applyState(projectOf(initialAsset, 1))
  assert.equal(notes.past.get().length, 0, "initial load must not fire toasts for historical failed takes")

  // Unrelated snapshot update (e.g. user edits prompt) must still NOT re-toast historical v1.
  store.applyState(
    projectOf(
      {
        ...initialAsset,
        etag: "etag-hero-1",
        inputs: "inp-1",
        fields: { node_kind: "image", instructions: "Edited prompt" },
      },
      2,
    ),
  )
  assert.equal(notes.past.get().length, 0, "unrelated update must not re-toast seeded historical failure")

  // 2. First new failure (v2, run 202, OOM) fires a toast with a View v2 jump action.
  const v2 = failedVersion(2, 202)
  store.applyState(
    projectOf(
      {
        ...initialAsset,
        etag: "etag-hero-2",
        inputs: "inp-1",
        versions: 2,
        prefixes: [failedVersion(1, 201), v2],
        failure: v2.failure,
      },
      3,
    ),
  )
  assert.equal(notes.past.get().length, 1, "1st live failure must fire exactly 1 toast (no double-toast)")
  assert.equal(notes.past.get()[0].action?.label, "View v2")

  // Clicking the toast action jumps directly to the node & selects failed v2!
  notes.runAction(notes.past.get()[0])
  assert.deepEqual(opened, ["hero"])
  assert.equal(store.get("hero")?.ui.viewed, 2)

  // 3. Second failure with the EXACT SAME error message (v3, run 203, same OOM message) MUST also fire!
  const v3 = failedVersion(3, 203)
  store.applyState(
    projectOf(
      {
        ...initialAsset,
        etag: "etag-hero-3",
        inputs: "inp-1",
        versions: 3,
        prefixes: [failedVersion(1, 201), v2, v3],
        failure: v3.failure,
      },
      4,
    ),
  )
  assert.equal(notes.past.get().length, 2, "2nd identical-message failure must still fire a new toast")
  assert.equal(notes.past.get()[1].action?.label, "View v3")

  // 4. Failure after user changed inputs while run was in flight (v4, run 204, inputs changed to inp-2,
  //    even if asset.failure is cleared while another run is making!) MUST still fire!
  const v4 = failedVersion(4, 204)
  store.applyState(
    projectOf(
      {
        ...initialAsset,
        etag: "etag-hero-4",
        inputs: "inp-2",
        fields: { node_kind: "image", instructions: "Changed while in flight", face: "off" },
        versions: 4,
        making: [205],
        standing: "making",
        prefixes: [failedVersion(1, 201), v2, v3, v4],
        failure: null,
      },
      5,
    ),
  )
  assert.equal(notes.past.get().length, 3, "failure landing after input edit / while another run is making must still fire")
  assert.equal(notes.past.get()[2].action?.label, "View v4")

  // 5. Successful v5 landing does not fire a failure toast.
  store.applyState(
    projectOf(
      {
        ...initialAsset,
        etag: "etag-hero-5",
        inputs: "inp-2",
        versions: 5,
        version: 5,
        standing: "current",
        making: [],
        prefixes: [failedVersion(1, 201), v2, v3, v4, okVersion(5, 205)],
        failure: null,
      },
      6,
    ),
  )
  assert.equal(notes.past.get().length, 3)

  // 6. Discarding failed v2 removes it optimistically without breaking standing version v5.
  store.discardTake("hero", 2)
  assert.deepEqual(
    store.get("hero")?.asset?.prefixes?.map((v) => v.number),
    [1, 3, 4, 5],
  )
  assert.equal(store.get("hero")?.asset?.version, 5)
  assert.equal(store.get("hero")?.ui.viewed, undefined)

  store.retire()
})

test("CanvasStore notifies pre-submission asset.failure (no version created) including repeat after re-run", () => {
  const store = new CanvasStore({}, makeSerialOutbox(), "proj-2", [])
  store.attach(new Board())

  const projectOf = (asset, began) => ({
    id: "proj-2",
    code: "PRJ000002",
    key: "PRJ",
    path: "/tmp/proj-2",
    busy: false,
    assets: [asset],
    warnings: [],
    unsent: [],
    began,
    wholeBegan: began,
  })
  store.applyCanvas({ hero: { x: 0, y: 0, w: 300 } }, 1, 1)

  const validationFailure = {
    kind: "validation",
    code: "input_missing",
    message: "hero: <ghost> is missing",
  }

  store.applyState(projectOf(makeAsset("hero", { standing: "missing", failure: null }), 1))
  assert.equal(notes.past.get().length, 0)

  // 1st pre-submission failure
  store.applyState(projectOf(makeAsset("hero", { standing: "missing", failure: validationFailure }), 2))
  assert.equal(notes.past.get().length, 1)

  // Re-reading same unchanged failure does not duplicate
  store.applyState(projectOf(makeAsset("hero", { standing: "missing", etag: "etag-2", failure: validationFailure }), 3))
  assert.equal(notes.past.get().length, 1)

  // New attempt clears failure while in flight, then fails with the EXACT same validation message -> fires again!
  store.applyState(projectOf(makeAsset("hero", { standing: "making", etag: "etag-3", failure: null }), 4))
  store.applyState(projectOf(makeAsset("hero", { standing: "missing", etag: "etag-4", failure: validationFailure }), 5))
  assert.equal(notes.past.get().length, 2)

  store.retire()
})

test("P1 #1: discarding the viewed failed take on a node with 0 succeeded takes returns Focus to draft mode (hereWords: true)", () => {
  const client = {
    discardVersion: async (_proj, name, number) => ({ name, number, noun: "version", stands: null }),
  }
  const store = new CanvasStore(client, makeSerialOutbox(), "proj-p1-1", [])
  store.attach(new Board())

  const projectOf = (asset, began) => ({
    id: "proj-p1-1",
    code: "PRJ000011",
    key: "PRJ",
    path: "/tmp/proj-p1-1",
    busy: false,
    assets: [asset],
    warnings: [],
    unsent: [],
    began,
    wholeBegan: began,
  })
  store.applyCanvas({ hero: { x: 0, y: 0, w: 300 } }, 1, 1)
  store.applyState(
    projectOf(
      makeAsset("hero", {
        standing: "missing",
        versions: 1,
        version: null,
        prefixes: [failedVersion(1, 301)],
        failure: failedVersion(1, 301).failure,
      }),
      1,
    ),
  )

  // User opens Focus and selects the only failed take v1.
  store.patchUi("hero", { here: true, hereWords: undefined, viewed: 1 })
  assert.equal(store.get("hero")?.ui.viewed, 1)
  assert.equal(store.get("hero")?.ui.hereWords, undefined)

  // Discarding v1 leaves 0 succeeded takes: must clear viewed and restore hereWords: true.
  store.discardTake("hero", 1)
  assert.equal(store.get("hero")?.ui.viewed, undefined)
  assert.equal(store.get("hero")?.ui.hereWords, true)
  assert.deepEqual(store.get("hero")?.asset?.prefixes, [])

  store.retire()
})

test("P1 #3: out-of-order take landing after a higher-numbered failure still slides/notifies, and watched failed take clears watch without setting ui.viewed", () => {
  // Part A: reconcileRenderFromSnapshot with concurrent out-of-order completion (v3 fails before v2 finishes).
  const prevAsset = makeAsset("hero", {
    standing: "making",
    making: [402],
    takes: [{ id: "take-2", run: 402, queued: false }],
    versions: 2,
    version: 1,
    prefixes: [okVersion(1, 401), failedVersion(3, 403)],
  })
  const nextAsset = makeAsset("hero", {
    standing: "current",
    making: [],
    takes: [],
    versions: 3,
    version: 2,
    prefixes: [okVersion(1, 401), okVersion(2, 402), failedVersion(3, 403)],
  })
  const outOfOrder = reconcileRenderFromSnapshot(
    {
      kind: "streaming",
      runNumber: 402,
      takes: [],
      watchTakeId: "take-2",
      canceling: false,
      suppressedTakes: new Set(),
    },
    nextAsset,
    {
      snapshotSeq: 2,
      queued: false,
      here: true,
      madeHere: false,
      prevAsset,
      prevRun: undefined,
      latestRun: undefined,
    },
  )
  assert.equal(outOfOrder.slid, 2, "newly landed succeeded v2 below failed v3 must still trigger slid=2")
  assert.deepEqual(outOfOrder.viewedChange, { set: true, value: undefined })

  // Part B: watching a take that fails clears watchTakeId WITHOUT setting viewedChange.
  const prevBeforeFail = makeAsset("hero", {
    standing: "making",
    making: [403],
    takes: [{ id: "take-3", run: 403, queued: false }],
    versions: 1,
    version: 1,
    prefixes: [okVersion(1, 401)],
  })
  const afterFail = makeAsset("hero", {
    standing: "current",
    making: [],
    takes: [],
    versions: 2,
    version: 1,
    prefixes: [okVersion(1, 401), failedVersion(3, 403)],
  })
  const watchedFail = reconcileRenderFromSnapshot(
    {
      kind: "streaming",
      runNumber: 403,
      takes: [],
      watchTakeId: "take-3",
      canceling: false,
      suppressedTakes: new Set(),
    },
    afterFail,
    {
      snapshotSeq: 3,
      queued: false,
      here: true,
      madeHere: false,
      prevAsset: prevBeforeFail,
      prevRun: undefined,
      latestRun: undefined,
    },
  )
  assert.equal(watchedFail.viewedChange, undefined, "watched failed take must not leak into ui.viewed")
  assert.equal(watchedFail.slid, undefined)
  assert.equal(watchedFail.render.kind, "quiet")
})

test("P2 #4: failure toast action ignores deleted/reused node and discarded failed version", () => {
  const opened = []
  const store = new CanvasStore(
    {
      discardVersion: async (_proj, name, number) => ({ name, number, noun: "version", stands: 1 }),
      run: async () => ({ id: "run-502", number: 502, status: "in_progress", created_at_ms: Date.now(), output: [] }),
    },
    makeSerialOutbox(),
    "proj-p2-4",
    [],
    { openHere: (name) => opened.push(name) },
  )
  store.attach(new Board())

  const projectOf = (assets, began) => ({
    id: "proj-p2-4",
    code: "PRJ000024",
    key: "PRJ",
    path: "/tmp/proj-p2-4",
    busy: false,
    assets,
    warnings: [],
    unsent: [],
    began,
    wholeBegan: began,
  })
  store.applyCanvas({ hero: { x: 0, y: 0, w: 300 } }, 1, 1)
  store.applyState(projectOf([makeAsset("hero", { versions: 1, version: 1, prefixes: [okVersion(1, 501)] })], 1))

  // Failed v2 lands -> fires toast with View v2
  store.applyState(
    projectOf(
      [
        makeAsset("hero", {
          etag: "etag-2",
          versions: 2,
          version: 1,
          prefixes: [okVersion(1, 501), failedVersion(2, 502)],
          failure: failedVersion(2, 502).failure,
        }),
      ],
      2,
    ),
  )
  assert.equal(notes.past.get().length, 1)
  const toastNote = notes.past.get()[0]

  // Node is deleted and a brand-new node reuses the name "hero".
  store.applyState(projectOf([], 3))
  store.applyState(projectOf([makeAsset("hero", { etag: "etag-reused", versions: 0, prefixes: [] })], 4))

  // Clicking the old toast action must NOT jump to the new unrelated node reusing "hero".
  notes.runAction(toastNote)
  assert.deepEqual(opened, [])

  store.retire()
})
