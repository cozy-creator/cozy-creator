import assert from "node:assert/strict"
import fs from "node:fs"
import { stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const srcDir = path.join(path.dirname(testsDir), "src")
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-focus-takes-order-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const compiled = new Map()
function loadTs(rel) {
  const filename = path.join(srcDir, rel)
  const compile = (file) => {
    if (compiled.has(file)) return compiled.get(file)
    const relPath = path.relative(srcDir, file)
    const target = path.join(tmpDir, relPath.replace(/\.tsx?$/, ".mjs"))
    compiled.set(file, target)
    let js = stripTypeScriptTypes(fs.readFileSync(file, "utf8"), { mode: "strip" })
    js = js.replace(/^(\s*import\b[^;\n]*?\bfrom\s+)(["'])([^"']+)\2/gm, (whole, head, quote, specifier) => {
      if (!specifier.startsWith(".")) return whole
      const base = path.resolve(path.dirname(file), specifier)
      const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
      if (!found) return whole
      return `${head}${quote}${pathToFileURL(compile(found)).href}${quote}`
    })
    fs.mkdirSync(path.dirname(target), { recursive: true })
    fs.writeFileSync(target, js)
    return target
  }
  return import(pathToFileURL(compile(filename)).href)
}

const { orderTakes } = await loadTs("canvas/takeOrder.ts")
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
    name: "hero",
    here: true,
    taking,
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

test("Card.tsx Takes renders one unified orderTakes() list rather than separate status groups", () => {
  const cardSource = fs.readFileSync(path.join(srcDir, "canvas/Card.tsx"), "utf8")
  assert.match(cardSource, /import\s+\{\s*orderTakes\s*\}\s+from\s+"\.\/takeOrder"/)
  assert.match(cardSource, /const items = orderTakes\(\{ waiting, pending, making, versions: asset\.prefixes \?\? \[\] \}\)/)
  assert.match(cardSource, /\{items\.map\(\(item\) => \{/)
  assert.doesNotMatch(cardSource, /\{pending\.map\(/)
  assert.doesNotMatch(cardSource, /\{making\.map\(/)
  assert.doesNotMatch(cardSource, /\{versions\.map\(/)
})
