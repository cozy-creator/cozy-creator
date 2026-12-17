import assert from "node:assert/strict"
import test from "node:test"
import { loadTs } from "./_ts_loader.mjs"

const { orderTakes, shouldShowTakesRail } = await loadTs("canvas/takeOrder.ts")
const { takingOf } = await loadTs("canvas/shown.ts")

const labelOf = (item) => {
  if (item.kind === "waiting") return "waiting"
  if (item.kind === "pending") return `pending:${item.take.id}`
  if (item.kind === "making") return `making:${item.run}`
  return `v${item.version.number}`
}

test("queuing 3 takes puts newest at top (8, 7, 6, v5, v4) across queued and running states", () => {
  const versions = [
    { number: 4, id: "take-4", run: 104 },
    { number: 5, id: "take-5", run: 105 },
  ]

  // All 3 newly queued (not yet assigned runs): LIFO click order at top.
  const allQueued = orderTakes({
    pending: [
      { id: "take-6", queued: true },
      { id: "take-7", queued: true },
      { id: "take-8", queued: true },
    ],
    versions,
  })
  assert.deepEqual(allQueued.map(labelOf), ["pending:take-8", "pending:take-7", "pending:take-6", "v5", "v4"])

  // Take 6 starts running (run 106) while 7 and 8 are still queued: zero jump.
  const oneRunning = orderTakes({
    pending: [
      { id: "take-6", run: 106, queued: false },
      { id: "take-7", queued: true },
      { id: "take-8", queued: true },
    ],
    versions,
  })
  assert.deepEqual(oneRunning.map(labelOf), ["pending:take-8", "pending:take-7", "pending:take-6", "v5", "v4"])

  // All 3 assigned runs (106, 107, 108): still 8, 7, 6, v5, v4.
  const allAssigned = orderTakes({
    pending: [
      { id: "take-6", run: 106 },
      { id: "take-7", run: 107 },
      { id: "take-8", run: 108 },
    ],
    versions,
  })
  assert.deepEqual(allAssigned.map(labelOf), ["pending:take-8", "pending:take-7", "pending:take-6", "v5", "v4"])
})

test("first queued take finishing produces zero reorder (8, 7, v6, v5, v4)", () => {
  const ordered = orderTakes({
    pending: [
      { id: "take-7", run: 107 },
      { id: "take-8", run: 108 },
    ],
    versions: [
      { number: 4, id: "take-4", run: 104 },
      { number: 5, id: "take-5", run: 105 },
      { number: 6, id: "take-6", run: 106 },
    ],
  })
  assert.deepEqual(ordered.map(labelOf), ["pending:take-8", "pending:take-7", "v6", "v5", "v4"])

  // Same when take-8 is still queued without a run number yet.
  const queuedTop = orderTakes({
    pending: [
      { id: "take-7", run: 107 },
      { id: "take-8", queued: true },
    ],
    versions: [
      { number: 4, id: "take-4", run: 104 },
      { number: 5, id: "take-5", run: 105 },
      { number: 6, id: "take-6", run: 106 },
    ],
  })
  assert.deepEqual(queuedTop.map(labelOf), ["pending:take-8", "pending:take-7", "v6", "v5", "v4"])
})

test("out-of-order completion on 2 GPUs keeps newest completed above older running take (v8, take 7, v6, v5)", () => {
  // Take 6 already completed; Take 7 (run 107) and Take 8 (run 108) run in parallel on 2 GPUs;
  // Take 8 finishes first -> v8 MUST stay above Take 7, never jumping below it.
  const outOfOrder = orderTakes({
    pending: [{ id: "take-7", run: 107 }],
    versions: [
      { number: 5, id: "take-5", run: 105 },
      { number: 6, id: "take-6", run: 106 },
      { number: 8, id: "take-8", run: 108 },
    ],
  })
  assert.deepEqual(outOfOrder.map(labelOf), ["v8", "pending:take-7", "v6", "v5"])

  // With a 9th take also queued on top: take-9 stays at the very top above v8 and take-7.
  const withQueuedOnTop = orderTakes({
    pending: [
      { id: "take-7", run: 107 },
      { id: "take-9", queued: true },
    ],
    versions: [
      { number: 5, id: "take-5", run: 105 },
      { number: 6, id: "take-6", run: 106 },
      { number: 8, id: "take-8", run: 108 },
    ],
  })
  assert.deepEqual(withQueuedOnTop.map(labelOf), ["pending:take-9", "v8", "pending:take-7", "v6", "v5"])

  // Finally take-7 finishes -> v8, v7, v6, v5 with zero jump.
  const allDone = orderTakes({
    pending: [],
    versions: [
      { number: 5, id: "take-5", run: 105 },
      { number: 6, id: "take-6", run: 106 },
      { number: 7, id: "take-7", run: 107 },
      { number: 8, id: "take-8", run: 108 },
    ],
  })
  assert.deepEqual(allDone.map(labelOf), ["v8", "v7", "v6", "v5"])
})

test("optimistic waiting and unnumbered pending takes stay at the very top in LIFO click order", () => {
  const onlyWaiting = orderTakes({
    waiting: true,
    versions: [
      { number: 1, run: 10 },
      { number: 2, run: 11 },
    ],
  })
  assert.deepEqual(onlyWaiting.map(labelOf), ["waiting", "v2", "v1"])

  // Unnumbered pending takes added after run-assigned pending takes stay above them in LIFO order.
  const mixed = orderTakes({
    pending: [
      { id: "take-3", run: 12 },
      { id: "click-4", queued: true },
      { id: "click-5", queued: true },
      { id: "click-6", queued: true },
    ],
    versions: [
      { number: 1, run: 10 },
      { number: 2, run: 11 },
    ],
  })
  assert.deepEqual(mixed.map(labelOf), [
    "pending:click-6",
    "pending:click-5",
    "pending:click-4",
    "pending:take-3",
    "v2",
    "v1",
  ])

  // If an earlier pending take temporarily has no run while a newer pending take already has a run,
  // the earlier unnumbered take stays anchored below the newer run-assigned take.
  const earlierUnnumbered = orderTakes({
    pending: [
      { id: "take-6", queued: true },
      { id: "take-7", run: 107 },
      { id: "take-8", queued: true },
    ],
    versions: [{ number: 5, run: 105 }],
  })
  assert.deepEqual(earlierUnnumbered.map(labelOf), ["pending:take-8", "pending:take-7", "pending:take-6", "v5"])
})

test("raw making runs interleave strictly by run number and deduplicate against pending", () => {
  const ordered = orderTakes({
    pending: [
      { id: "take-6", run: 106 },
      { id: "take-9", queued: true },
    ],
    making: [106, 107, 107],
    versions: [
      { number: 5, run: 105 },
      { number: 8, run: 108 },
    ],
  })
  assert.deepEqual(ordered.map(labelOf), ["pending:take-9", "v8", "making:107", "pending:take-6", "v5"])
})

test("run-less completed versions (imports, cuts, frames) stay in chronological order around runs", () => {
  const ordered = orderTakes({
    pending: [
      { id: "take-6", run: 106 },
      { id: "take-8", queued: true },
    ],
    versions: [
      { number: 1, run: null }, // initial dropped file
      { number: 2, run: 102 },
      { number: 3, run: null }, // dropped file between v2 and v4
      { number: 4, run: 104 },
      { number: 5, run: null }, // dropped file after v4, before take-6
      { number: 7, run: 107 }, // out-of-order completion above take-6
    ],
  })
  assert.deepEqual(ordered.map(labelOf), [
    "pending:take-8",
    "v7",
    "pending:take-6",
    "v5",
    "v4",
    "v3",
    "v2",
    "v1",
  ])
})

test("does not mutate inputs, handles unsorted versions, and omits already-landed pending ids", () => {
  const versions = [
    { number: 5, id: "take-5", run: 105 },
    { number: 3, id: "take-3", run: 103 },
    { number: 4, id: "take-4", run: 104 },
  ]
  const pending = [
    { id: "take-5", run: 105 }, // already landed in versions
    { id: "take-6", run: 106 },
    { id: "take-6", run: 106 }, // duplicate pending id
  ]
  const ordered = orderTakes({ pending, versions })
  assert.deepEqual(ordered.map(labelOf), ["pending:take-6", "v5", "v4", "v3"])
  // Inputs untouched
  assert.deepEqual(versions.map((v) => v.number), [5, 3, 4])
  assert.equal(pending.length, 3)
})

test("deduplicates pending and making by landed version.run during transient SSE handoff", () => {
  // Pending take still listed with run 106 when v6 already landed WITHOUT a matching version.id
  // -> must NOT render both a pending spinner and the completed v6 tile.
  const pendingHandoff = orderTakes({
    pending: [
      { id: "take-6", run: 106 },
      { id: "take-7", run: 107 },
    ],
    versions: [
      { number: 5, run: 105 },
      { number: 6, run: 106 }, // id omitted
    ],
  })
  assert.deepEqual(pendingHandoff.map(labelOf), ["pending:take-7", "v6", "v5"])

  // Raw asset.making still contains completed run 108 alongside still-running 107
  // -> must NOT render both a making spinner and completed v8.
  const makingHandoff = orderTakes({
    pending: [{ id: "take-7", run: 107 }],
    making: [107, 108, 109],
    versions: [
      { number: 6, id: "take-6", run: 106 },
      { number: 8, run: 108 },
    ],
  })
  assert.deepEqual(makingHandoff.map(labelOf), ["making:109", "v8", "pending:take-7", "v6"])
})

test("end-to-end takingOf(view) + orderTakes preserves strict queue order across full lifecycle", () => {
  const makeView = ({ takes = [], taking = [], making = [], prefixes = [] }) => ({
    id: "id-hero",
    localName: "hero",
    overlay: { kind: "idle" },
    pose: { kind: "synced", box: { x: 0, y: 0, w: 300 } },
    render: taking.length
      ? {
          kind: "queued",
          askSeq: 1,
          takes: taking.map((t) => ({ id: t.id, ackSeq: 1 })),
          canceling: false,
          suppressedTakes: new Set(),
        }
      : { kind: "quiet", suppressedTakes: new Set() },
    ui: { here: true },
    asset: {
      name: "hero",
      kind: "image",
      noun: "version",
      standing: takes.length || making.length ? "making" : "current",
      versions: prefixes.length,
      status: "",
      takes,
      making,
      prefixes,
    },
  })

  const basePrefixes = [
    { number: 4, id: "t4", run: 104, prefix: "aaaa" },
    { number: 5, id: "t5", run: 105, prefix: "bbbb" },
  ]

  // Step 1: User clicks Render for t6, t7, t8 — t6 already listed by Calcifer, t7 & t8 still optimistic in view.taking.
  const step1 = makeView({
    takes: [{ id: "t6", queued: true }],
    taking: [{ id: "t7", until: Infinity }, { id: "t8", until: Infinity }],
    prefixes: basePrefixes,
  })
  assert.deepEqual(
    orderTakes({ pending: takingOf(step1), making: step1.asset.making, versions: step1.asset.prefixes }).map(labelOf),
    ["pending:t8", "pending:t7", "pending:t6", "v5", "v4"],
  )

  // Step 2: Calcifer assigns runs 106, 107, 108.
  const step2 = makeView({
    takes: [{ id: "t6", run: 106 }, { id: "t7", run: 107 }, { id: "t8", run: 108 }],
    making: [106, 107, 108],
    prefixes: basePrefixes,
  })
  assert.deepEqual(
    orderTakes({ pending: takingOf(step2), making: step2.asset.making, versions: step2.asset.prefixes }).map(labelOf),
    ["pending:t8", "pending:t7", "pending:t6", "v5", "v4"],
  )

  // Step 3: t8 finishes BEFORE t6 and t7 on GPU 2!
  const step3 = makeView({
    takes: [{ id: "t6", run: 106 }, { id: "t7", run: 107 }],
    making: [106, 107],
    prefixes: [...basePrefixes, { number: 8, id: "t8", run: 108, prefix: "eeee" }],
  })
  assert.deepEqual(
    orderTakes({ pending: takingOf(step3), making: step3.asset.making, versions: step3.asset.prefixes }).map(labelOf),
    ["v8", "pending:t7", "pending:t6", "v5", "v4"],
  )

  // Step 4: t6 finishes next -> v8, t7, v6, v5, v4.
  const step4 = makeView({
    takes: [{ id: "t7", run: 107 }],
    making: [107],
    prefixes: [
      ...basePrefixes,
      { number: 6, id: "t6", run: 106, prefix: "cccc" },
      { number: 8, id: "t8", run: 108, prefix: "eeee" },
    ],
  })
  assert.deepEqual(
    orderTakes({ pending: takingOf(step4), making: step4.asset.making, versions: step4.asset.prefixes }).map(labelOf),
    ["v8", "pending:t7", "v6", "v5", "v4"],
  )
})

test("orderTakes assigns immediate take numbers (vN) to waiting, pending, and making takes with zero jump", () => {
  // Brand new asset with zero versions yet -> immediately v1 while waiting or queued.
  assert.deepEqual(
    orderTakes({ waiting: true }).map((item) => [item.kind, item.number]),
    [["waiting", 1]],
  )
  assert.deepEqual(
    orderTakes({ pending: [{ id: "t1", queued: true }] }).map((item) => [item.kind, item.number]),
    [["pending", 1]],
  )

  // Three parallel queued/running takes above v4..v5 -> v8, v7, v6, v5, v4 immediately.
  const threeQueued = orderTakes({
    pending: [
      { id: "t6", run: 106 },
      { id: "t7", queued: true },
      { id: "t8", queued: true },
    ],
    versions: [
      { number: 4, id: "t4", run: 104 },
      { number: 5, id: "t5", run: 105 },
    ],
  })
  assert.deepEqual(
    threeQueued.map((item) => `${labelOf(item)}#${item.number}`),
    ["pending:t8#8", "pending:t7#7", "pending:t6#6", "v5#5", "v4#4"],
  )

  // Out-of-order completion: v8 lands on GPU 2 while t6 and t7 are still running, and t9 is queued on top.
  const outOfOrder = orderTakes({
    pending: [
      { id: "t6", run: 106 },
      { id: "t7", run: 107 },
      { id: "t9", queued: true },
    ],
    versions: [
      { number: 4, id: "t4", run: 104 },
      { number: 5, id: "t5", run: 105 },
      { number: 8, id: "t8", run: 108 },
    ],
  })
  assert.deepEqual(
    outOfOrder.map((item) => `${labelOf(item)}#${item.number}`),
    ["pending:t9#9", "v8#8", "pending:t7#7", "pending:t6#6", "v5#5", "v4#4"],
  )

  // Raw making run interleaved between v5 and v8 gets v6; failed takes count contiguously.
  const withMakingAndFailed = orderTakes({
    making: [106],
    versions: [
      { number: 4, id: "t4", run: 104 },
      { number: 5, id: "t5", run: 105, failure: { code: "boom", message: "oom" } },
      { number: 7, id: "t7", run: 107 },
    ],
  })
  assert.deepEqual(
    withMakingAndFailed.map((item) => `${labelOf(item)}#${item.number}`),
    ["v7#7", "making:106#6", "v5#5", "v4#4"],
  )

  // Post-discard floor: if v2 was discarded in this session (prefixes only has v1, minNumber = 2),
  // the next queued take immediately gets v3 rather than reusing v2.
  const afterDiscard = orderTakes({
    pending: [{ id: "t3", queued: true }],
    versions: [{ number: 1, id: "t1", run: 101 }],
    minNumber: 2,
  })
  assert.deepEqual(
    afterDiscard.map((item) => `${labelOf(item)}#${item.number}`),
    ["pending:t3#3", "v1#1"],
  )

  // If all versions were discarded (prefixes empty, minNumber = 2), next take gets v3.
  const afterAllDiscarded = orderTakes({
    waiting: true,
    versions: [],
    minNumber: 2,
  })
  assert.deepEqual(
    afterAllDiscarded.map((item) => [item.kind, item.number]),
    [["waiting", 3]],
  )

  // Synthetic tight gap with no free number between v1 and v2 omits number instead of duplicating v2.
  const tightGap = orderTakes({
    pending: [{ id: "t-mid", run: 101.5 }],
    versions: [
      { number: 1, id: "t1", run: 101 },
      { number: 2, id: "t2", run: 102 },
    ],
  })
  assert.deepEqual(
    tightGap.map((item) => [item.kind, item.number]),
    [
      ["version", 2],
      ["pending", undefined],
      ["version", 1],
    ],
  )
})

test("shouldShowTakesRail hides empty 0-take generator rail but shows rail for imported/pinned media with a tool attached", () => {
  const makeNode = (asset, ui = {}) => ({
    id: "id-node",
    localName: "node",
    overlay: { kind: "idle" },
    pose: { kind: "synced", box: { x: 0, y: 0, w: 300 } },
    render: { kind: "quiet", suppressedTakes: new Set() },
    ui: { here: true, ...ui },
    asset: {
      name: "node",
      kind: "image",
      noun: "version",
      standing: "missing",
      versions: 0,
      status: "",
      prefixes: [],
      ...asset,
    },
  })

  // Blank 0-take generator node -> hide empty 280px Takes rail.
  assert.equal(shouldShowTakesRail(makeNode({ tool: "anima/image" })), false)

  // Blank imported image without tool and without prefixes -> hidden.
  assert.equal(shouldShowTakesRail(makeNode({ tool: null, sha256: "sha256:abc" })), false)

  // Imported/pinned media (sha256 set, prefixes=[]) WITH a draft-capable tool attached -> MUST show rail so user can click + New!
  assert.equal(shouldShowTakesRail(makeNode({ tool: "anima/image", sha256: "sha256:abc", prefixes: [] })), true)

  // Timeline or madeHere tool with sha256 and prefixes=[] -> cannot draft new take, stays hidden.
  assert.equal(shouldShowTakesRail(makeNode({ tool: "cozy/edit", timeline: { fps: 24, tracks: [] }, sha256: "sha256:abc", prefixes: [] })), false)

  // Blank generator node once a render starts (queued or making) -> shows rail immediately.
  assert.equal(shouldShowTakesRail(makeNode({ tool: "anima/image" }, { queued: true })), true)
  assert.equal(shouldShowTakesRail(makeNode({ tool: "anima/image", making: [12] })), true)
})

