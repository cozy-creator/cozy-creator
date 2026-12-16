import assert from "node:assert/strict"
import fs from "node:fs"
import { createRequire } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const require = createRequire(path.join(appDir, "package.json"))
const ts = require("typescript")

// Minimal browser globals for pure-TS CanvasStore/clear tests under Node.
if (typeof globalThis.addEventListener !== "function") globalThis.addEventListener = () => {}
if (typeof globalThis.removeEventListener !== "function") globalThis.removeEventListener = () => {}
if (typeof globalThis.window === "undefined") globalThis.window = globalThis
if (typeof globalThis.document === "undefined") {
  globalThis.document = {
    visibilityState: "visible",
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

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-canvas-collision-"))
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
  outputText = outputText.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
  fs.mkdirSync(path.dirname(target), { recursive: true })
  fs.writeFileSync(target, outputText)
  return target
}

const loadTs = (rel) => import(pathToFileURL(compileTs(path.join(appDir, "src", rel))).href)

const overlaps = (a, b, pad = 0) =>
  a.x < b.x + b.w + pad && b.x < a.x + a.w + pad && a.y < b.y + b.h + pad && b.y < a.y + a.h + pad

function assertNoOverlaps(boxes, pad = 0, label = "layout") {
  const entries = [...boxes.entries()]
  for (const [name, b] of entries) {
    assert.ok(Number.isFinite(b.x) && Number.isFinite(b.y) && Number.isFinite(b.w) && Number.isFinite(b.h), `${label}: ${name} finite: ${JSON.stringify(b)}`)
    assert.ok(b.w > 0 && b.h > 0, `${label}: ${name} positive dims: ${JSON.stringify(b)}`)
  }
  for (let i = 0; i < entries.length; i++) {
    for (let j = i + 1; j < entries.length; j++) {
      const [na, ba] = entries[i]
      const [nb, bb] = entries[j]
      assert.equal(overlaps(ba, bb, pad), false, `${label}: ${na} ${JSON.stringify(ba)} overlaps ${nb} ${JSON.stringify(bb)} (pad=${pad})`)
    }
  }
}

function makeField(Field, map) {
  const field = new Field()
  for (const [name, box] of map) field.add(name, box)
  return field
}

test("dropping a node directly on 1, 2, and 5 clustered nodes keeps mover anchored at exact (x, y) with zero overlaps", async () => {
  const { Field, fit } = await loadTs("canvas/clear.ts")
  const { GAP } = await loadTs("canvas/shown.ts")

  const scenarios = [
    {
      label: "1 node (exact identical center)",
      others: new Map([["B", { x: 200, y: 100, w: 240, h: 216 }]]),
      mover: { x: 200, y: 100, w: 240, h: 216 },
    },
    {
      label: "2 overlapping clustered nodes",
      others: new Map([
        ["B", { x: 200, y: 100, w: 240, h: 216 }],
        ["C", { x: 320, y: 140, w: 240, h: 216 }],
      ]),
      mover: { x: 240, y: 110, w: 240, h: 216 },
    },
    {
      label: "5 densely clustered nodes (including stacked identical centers & mixed sizes)",
      others: new Map([
        ["N1", { x: 200, y: 200, w: 240, h: 216 }],
        ["N2", { x: 200, y: 200, w: 300, h: 260 }],
        ["N3", { x: 260, y: 180, w: 240, h: 180 }],
        ["N4", { x: 160, y: 240, w: 360, h: 220 }],
        ["N5", { x: 300, y: 260, w: 200, h: 200 }],
      ]),
      mover: { x: 220, y: 210, w: 240, h: 216 },
    },
  ]

  for (const { label, others, mover } of scenarios) {
    const field = makeField(Field, others)
    const res = fit(mover, field, { pushes: () => true })

    // Anchored mover stays strictly at exact target (x, y, w, h).
    assert.deepEqual({ x: res.x, y: res.y, w: res.w, h: res.h }, mover, `${label}: mover must stay at exact drop spot`)

    // Combine final layout.
    const final = new Map(others)
    for (const [k, v] of res.pushed) final.set(k, v)
    final.set("MOVER", { x: res.x, y: res.y, w: res.w, h: res.h })

    assertNoOverlaps(final, 0, `${label} (strict)`)
    assertNoOverlaps(final, GAP - 0.01, `${label} (with GAP)`)

    // Bounded displacement: nothing flew off to infinity.
    for (const [name, b] of final) {
      assert.ok(Math.abs(b.x) < 10_000 && Math.abs(b.y) < 10_000, `${label}: ${name} displacement bounded: ${JSON.stringify(b)}`)
    }
  }
})

test("row push (no-overlap) and vertical push (spacing) push cleanly along the collision axis", async () => {
  const { Field, fit } = await loadTs("canvas/clear.ts")
  const { GAP } = await loadTs("canvas/shown.ts")

  // Row A, B, C: drag A onto B -> B and C slide straight right along y = 0.
  const rowField = makeField(
    Field,
    new Map([
      ["B", { x: 300, y: 0, w: 240, h: 216 }],
      ["C", { x: 600, y: 0, w: 240, h: 216 }],
    ]),
  )
  const aDrop = { x: 200, y: 0, w: 240, h: 216 }
  const rowRes = fit(aDrop, rowField, { pushes: () => true })
  assert.deepEqual({ x: rowRes.x, y: rowRes.y, w: rowRes.w }, { x: 200, y: 0, w: 240 })
  assert.equal(rowRes.pushed.get("B")?.y, 0, "B slides horizontally along the row")
  assert.equal(rowRes.pushed.get("B")?.x, 200 + 240 + GAP)
  assert.equal(rowRes.pushed.get("C")?.y, 0, "C slides horizontally along the row")
  assert.equal(rowRes.pushed.get("C")?.x, rowRes.pushed.get("B").x + 240 + GAP)

  // Vertical pair: drag lower up into upper's bottom room -> upper goes straight up (x unchanged).
  const colField = makeField(Field, new Map([["upper", { x: 520, y: 0, w: 240, h: 230 }]]))
  const lowerDrop = { x: 520, y: 186, w: 240, h: 216 }
  const colRes = fit(lowerDrop, colField, { pushes: () => true })
  assert.deepEqual({ x: colRes.x, y: colRes.y, w: colRes.w }, { x: 520, y: 186, w: 240 })
  assert.equal(colRes.pushed.get("upper")?.x, 520, "upper goes straight up")
  assert.equal(colRes.pushed.get("upper")?.y, 186 - 230 - GAP)
})

test("idempotency: resolving an already-resolved layout twice yields identical rects and zero oscillation", async () => {
  const { Field, fit } = await loadTs("canvas/clear.ts")

  const initial = new Map([
    ["A", { x: 0, y: 0, w: 240, h: 200 }],
    ["B", { x: 240, y: 0, w: 240, h: 200 }],
    ["C", { x: 120, y: 100, w: 240, h: 200 }],
    ["D", { x: 60, y: 40, w: 300, h: 240 }],
  ])
  const mover = { x: 100, y: 60, w: 240, h: 200 }

  // Pass 1
  const f1 = makeField(Field, initial)
  const r1 = fit(mover, f1, { pushes: () => true })
  const after1 = new Map(initial)
  for (const [k, v] of r1.pushed) after1.set(k, v)
  const mover1 = { x: r1.x, y: r1.y, w: r1.w, h: r1.h }

  // Pass 2 on the resolved state for EVERY box
  const f2 = makeField(Field, after1)
  const r2 = fit(mover1, f2, { pushes: () => true })
  assert.equal(r2.pushed.size, 0, "second pass on mover pushes nothing")
  assert.deepEqual({ x: r2.x, y: r2.y, w: r2.w, h: r2.h }, mover1, "second pass on mover keeps exact rect")

  const all = new Map(after1)
  all.set("MOVER", mover1)
  for (const [name, box] of all) {
    const others = new Map(all)
    others.delete(name)
    const r = fit(box, makeField(Field, others), { pushes: () => true })
    assert.equal(r.pushed.size, 0, `second pass on ${name} pushes nothing`)
    assert.deepEqual({ x: r.x, y: r.y, w: r.w, h: r.h }, box, `second pass on ${name} is exact no-op`)
  }
})

test("live resize from pre-drag/pre-resize snapshot smoothly pushes and lets neighbors return when shrinking back", async () => {
  const { Field, pushAside } = await loadTs("canvas/clear.ts")

  const snapshot = makeField(
    Field,
    new Map([
      ["B", { x: 300, y: 0, w: 240, h: 200 }],
      ["C", { x: 580, y: 0, w: 240, h: 200 }],
      ["D", { x: 300, y: 240, w: 240, h: 200 }],
    ]),
  )
  const was = { x: 0, y: 0, w: 240, h: 200 }

  // Grow step-by-step across B, C, and D: B must never snap back underneath the growing box!
  let prevBx = 300
  for (let w = 260; w <= 700; w += 40) {
    const growing = { x: 0, y: 0, w, h: Math.round((w * 200) / 240) }
    const pushed = pushAside(growing, snapshot, () => true, was)
    const layout = new Map([
      ["A", growing],
      ["B", pushed.get("B") ?? snapshot.get("B")],
      ["C", pushed.get("C") ?? snapshot.get("C")],
      ["D", pushed.get("D") ?? snapshot.get("D")],
    ])
    assertNoOverlaps(layout, 0, `grow step w=${w}`)
    const bx = layout.get("B").x
    assert.ok(bx >= prevBx, `B moves monotonically outward while growing (w=${w}: ${bx} >= ${prevBx})`)
    prevBx = bx
  }

  // Shrink back to original size: neighbors return cleanly (empty pushed map, zero residual drift).
  const back = pushAside(was, snapshot, () => true, was)
  assert.equal(back.size, 0, "shrinking back to original size leaves zero displaced neighbors")
})

test("gentle shrinking fits tight multi-box gaps within NARROWEST bounds and never produces NaN/negative dims", async () => {
  const { Field, fit } = await loadTs("canvas/clear.ts")
  const { GAP, NARROWEST } = await loadTs("canvas/shown.ts")

  const tall = (w) => 32 + Math.round(w * 0.75)

  // Gap of 236px between B [0..240] and C [476..716]: 240px box overlaps both slightly,
  // while shrinking to 204px (85% >= 80%, >= NARROWEST=160) fits with GAP=16 on both sides and zero pushes!
  const gapField = makeField(
    Field,
    new Map([
      ["B", { x: 0, y: 0, w: 240, h: tall(240) }],
      ["C", { x: 476, y: 0, w: 240, h: tall(240) }],
    ]),
  )
  const drop = { x: 238, y: 0, w: 240, h: tall(240) }
  const res = fit(drop, gapField, { tall, pushes: () => true })
  assert.equal(res.pushed.size, 0, "tight gap shrinks gently instead of shoving neighbors")
  assert.ok(res.w >= NARROWEST && res.w >= 0.8 * 240 && res.w < 240, `shrunk width ${res.w} within [192, 240)`)
  assert.equal(res.h, tall(res.w), "preserves aspect ratio via tall(w)")
  assertNoOverlaps(
    new Map([
      ["A", { x: res.x, y: res.y, w: res.w, h: res.h }],
      ["B", gapField.get("B")],
      ["C", gapField.get("C")],
    ]),
    GAP - 0.01,
    "tight gap shrink",
  )

  // Already at NARROWEST: must never shrink below NARROWEST or produce negative/NaN sizes.
  const narrowField = makeField(
    Field,
    new Map([
      ["L", { x: 0, y: 0, w: NARROWEST, h: tall(NARROWEST) }],
      ["R", { x: NARROWEST + 10, y: 0, w: NARROWEST, h: tall(NARROWEST) }],
    ]),
  )
  const narrowDrop = { x: 80, y: 0, w: NARROWEST, h: tall(NARROWEST) }
  const narrowRes = fit(narrowDrop, narrowField, { tall, pushes: () => false })
  assert.ok(narrowRes.w >= NARROWEST && Number.isFinite(narrowRes.w) && narrowRes.h > 0)
  assertNoOverlaps(
    new Map([
      ["M", { x: narrowRes.x, y: narrowRes.y, w: narrowRes.w, h: narrowRes.h }],
      ["L", narrowField.get("L")],
      ["R", narrowField.get("R")],
    ]),
    0,
    "narrow immovable fallback",
  )
})

test("multi-node selection drag keeps all selected nodes intact relative to each other and pushes others cleanly", async () => {
  const { Field, fitGroup } = await loadTs("canvas/clear.ts")
  const { GAP } = await loadTs("canvas/shown.ts")

  // Two selected nodes A and B flanking a non-selected node M trapped directly between them, plus neighbor R.
  const anchors = new Map([
    ["A", { x: 0, y: 0, w: 240, h: 200 }],
    ["B", { x: 300, y: 0, w: 240, h: 200 }],
  ])
  const others = new Map([
    ["M", { x: 150, y: 0, w: 240, h: 200 }],
    ["R", { x: 500, y: 0, w: 240, h: 200 }],
  ])
  const res = fitGroup(anchors, makeField(Field, others), () => true)

  // Both selected nodes stay at their exact dragged positions!
  assert.deepEqual(res.anchors.get("A"), anchors.get("A"))
  assert.deepEqual(res.anchors.get("B"), anchors.get("B"))

  const final = new Map(others)
  for (const [k, v] of res.pushed) final.set(k, v)
  for (const [k, v] of res.anchors) final.set(k, v)
  assertNoOverlaps(final, GAP - 0.01, "multi-node drag")

  // Even when an immovable node blocks one of the selected nodes, the group shifts rigidly together!
  const blockedRes = fitGroup(anchors, makeField(Field, others), (name) => name !== "M")
  const aMoved = blockedRes.anchors.get("A")
  const bMoved = blockedRes.anchors.get("B")
  assert.equal(bMoved.x - aMoved.x, 300, "relative X offset between selected nodes preserved")
  assert.equal(bMoved.y - aMoved.y, 0, "relative Y offset between selected nodes preserved")
  const finalBlocked = new Map(others)
  for (const [k, v] of blockedRes.pushed) finalBlocked.set(k, v)
  for (const [k, v] of blockedRes.anchors) finalBlocked.set(k, v)
  assertNoOverlaps(finalBlocked, 0, "multi-node drag with immovable obstacle")
})

test("Paul live repro: renaming fibo2 from image_1 then dragging flux.2 never duplicates fibo2 or runs away leftward", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")

  const moveCalls = []
  const client = {
    async newAsset(_project, _key, body) {
      return { name: body.name, etag: `etag-${body.name}`, kept: {} }
    },
    async rename(_project, _from, to) {
      return { name: to }
    },
    async moveCards(_project, cards) {
      moveCalls.push(cards)
      return { seq: moveCalls.length + 10, kept: {} }
    },
    async canvas() {
      return { seq: 1, cards: {} }
    },
  }
  const outbox = {
    add(action) {
      Promise.resolve()
        .then(() => action.send(new AbortController().signal, "act-1"))
        .then((res) => action.done?.(res), (err) => action.refused?.(err))
    },
    owing: () => () => {},
    wait: () => Promise.resolve(),
  }

  const store = new CanvasStore(client, outbox, "proj-first", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({}, 0, 1)
  store.applyState({ id: "proj-first", assets: [], entities: [], began: 1, wholeBegan: 1 })

  const fiboAsset = { name: "", standing: "missing", kind: "image", noun: "version", tool: "fibo-2/image", versions: 0, status: "", fields: { node_kind: "image" }, chosen: [] }
  const fluxAsset = { name: "", standing: "missing", kind: "image", noun: "version", tool: "flux-2/image", versions: 0, status: "", fields: { node_kind: "image" }, chosen: [] }

  // 1. User drags out fibo-2 (default tool name "image_1") at (100, 100).
  const first = store.place("image_1", { asset: fiboAsset }, { x: 100, y: 100 }, async (at) => client.newAsset("proj-first", "k1", { name: "image_1", at }), () => {})
  assert.equal(first, "image_1")
  await new Promise((r) => setTimeout(r, 10))

  // 2. User renames image_1 -> fibo2!
  store.openName("image_1")
  store.acceptName("image_1", "fibo2")
  await new Promise((r) => setTimeout(r, 10))
  assert.equal(store.get("fibo2")?.name, "fibo2")
  assert.equal(store.get("fibo2")?.asset?.tool, "fibo-2/image")

  // 3. Now user drags out flux.2 (whose tool.name is ALSO "image_1"!) at (500, 100).
  const second = store.place("image_1", { asset: fluxAsset }, { x: 500, y: 100 }, async (at) => client.newAsset("proj-first", "k2", { name: "image_1", at }), () => {})
  assert.equal(second, "image_1", "flux.2 gets free name image_1, distinct from fibo2")
  assert.notEqual(second, "fibo2")

  // CRITICAL: resolveName("image_1") must resolve to "image_1" (NOT stale alias "fibo2"!),
  // and store.get("image_1") must return flux.2's view, NOT fibo2's view!
  assert.equal(store.resolveName("image_1"), "image_1")
  assert.equal(store.get("image_1")?.name, "image_1")
  assert.equal(store.get("image_1")?.asset?.tool, "flux-2/image")
  assert.equal(store.get("fibo2")?.name, "fibo2")
  assert.equal(store.get("fibo2")?.asset?.tool, "fibo-2/image")

  // Distinct positions (not collapsing onto fibo2's position!).
  assert.equal(store.position("fibo2")?.x, 100)
  assert.equal(store.position("image_1")?.x, 500)

  // 4. Simulate SSE canvas echoes for both boxes + drain microtasks/timers:
  //    must produce ZERO runaway moves and ZERO ping-pong!
  const callsBeforeEcho = moveCalls.length
  store.applyRows({ fibo2: { x: 100, y: 100, w: 300 }, image_1: { x: 500, y: 100, w: 300 } }, 2)
  await new Promise((r) => setTimeout(r, 20))
  assert.equal(moveCalls.length, callsBeforeEcho, "own SSE echo must not trigger any re-shove or PATCH loop")
  assert.equal(store.position("fibo2")?.x, 100)
  assert.equal(store.position("image_1")?.x, 500)

  // 5. Even if user drags flux.2 (image_1) directly on top of fibo2 at (100, 100) and drops it:
  //    image_1 lands at (100, 100), fibo2 moves aside ONCE, and SSE echoes settle with ZERO further moves!
  const fluxNode = board.byName("image_1")
  assert.ok(fluxNode)
  store.dragStarted([fluxNode])
  board.updateNode(fluxNode.id, { position: { x: 100, y: 100 } })
  store.dragStopped([board.getNode(fluxNode.id)])
  await new Promise((r) => setTimeout(r, 20))

  const posFlux = store.position("image_1")
  const posFibo = store.position("fibo2")
  assert.deepEqual({ x: posFlux.x, y: posFlux.y }, { x: 100, y: 100 }, "dropped flux.2 stays strictly at (100, 100)")
  assert.ok(Math.abs(posFibo.x) < 2000 && Math.abs(posFibo.y) < 2000, `fibo2 displaced cleanly, not runaway: ${JSON.stringify(posFibo)}`)
  assertNoOverlaps(
    new Map([
      ["fibo2", store.boxOf("fibo2")],
      ["image_1", store.boxOf("image_1")],
    ]),
    0,
    "fibo2 + flux.2 after direct drop",
  )

  // Echo back what moveCards sent — must converge immediately with 0 additional PATCHes!
  const callsBeforeDropEcho = moveCalls.length
  store.applyRows({ image_1: posFlux, fibo2: posFibo }, 5)
  await new Promise((r) => setTimeout(r, 20))
  assert.equal(moveCalls.length, callsBeforeDropEcho, "echo after drop must NOT trigger secondary shoving")
  assert.deepEqual(store.position("image_1"), posFlux)
  assert.deepEqual(store.position("fibo2"), posFibo)

  // 6. Dropping a dragged card into a mention/merge target (`dragDropped`) must glide the Board node
  //    back to its pre-drag position even though store.poses never moved during drag!
  const fluxNode2 = board.byName("image_1")
  const origPos = { ...fluxNode2.position }
  store.dragStarted([fluxNode2])
  board.updateNode(fluxNode2.id, { position: { x: posFibo.x, y: posFibo.y } })
  assert.equal(board.getNode(fluxNode2.id).position.x, posFibo.x)
  store.dragDropped([board.getNode(fluxNode2.id)])
  assert.deepEqual(board.getNode(fluxNode2.id).position, origPos, "dragDropped glides Board node back to its pre-drag position")

  store.retire()
})

test("CanvasStore.applyRows ignores own echoes & stale width echoes, but settles genuine remote CLI overlaps", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")

  const moveCalls = []
  const client = {
    async moveCards(_project, cards) {
      moveCalls.push(cards)
      return { seq: moveCalls.length + 10, kept: {} }
    },
  }
  const outbox = {
    add(action) {
      Promise.resolve()
        .then(() => action.send(new AbortController().signal, "act-1"))
        .then((res) => action.done?.(res), (err) => action.refused?.(err))
    },
    owing: () => () => {},
    wait: () => Promise.resolve(),
  }

  const store = new CanvasStore(client, outbox, "proj-sync", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas(
    {
      A: { x: 0, y: 0, w: 240 },
      B: { x: 300, y: 0, w: 240 },
    },
    0,
    1,
  )
  store.applyState({
    id: "proj-sync",
    assets: [
      { name: "A", standing: "current", kind: "image", noun: "version", versions: 1, status: "", width: 240, height: 150, sha256: "a".repeat(64), path: "a.png", field: "image", chosen: [] },
      { name: "B", standing: "current", kind: "image", noun: "version", versions: 1, status: "", width: 240, height: 150, sha256: "b".repeat(64), path: "b.png", field: "image", chosen: [] },
    ],
    entities: [],
    began: 1,
    wholeBegan: 1,
  })

  // Stale echo with same (x, y) but OLD width must NOT clear a newer resize mask!
  store.setWidth("A", 360, true)
  await new Promise((r) => setTimeout(r, 10))
  store.applyRows({ A: { x: 0, y: 0, w: 240 } }, 2)
  assert.equal(store.position("A")?.w, 360, "stale width echo does not revert resize")

  // Genuine remote CLI move placing A onto B's exact spot -> A stays where CLI put it, B gets pushed!
  // First clear A's mask with matching echo:
  store.applyRows({ A: { x: 0, y: 0, w: 360 } }, 3)
  await new Promise((r) => setTimeout(r, 10))
  const bPos = store.position("B")
  store.applyRows({ A: { x: bPos.x, y: bPos.y, w: 240 } }, 4)
  await new Promise((r) => setTimeout(r, 20))
  assert.deepEqual({ x: store.position("A").x, y: store.position("A").y }, { x: bPos.x, y: bPos.y }, "CLI-placed A keeps its spot")
  assertNoOverlaps(
    new Map([
      ["A", store.boxOf("A")],
      ["B", store.boxOf("B")],
    ]),
    0,
    "CLI remote overlap settled",
  )

  store.retire()
})

test("CanvasStore.separate() on project open separates overlapping image boxes while preserving wider v2 image anchors", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")

  const client = {
    async moveCards() {
      return { seq: 2, kept: {} }
    },
  }
  const outbox = {
    add(action) {
      Promise.resolve()
        .then(() => action.send(new AbortController().signal, "act-1"))
        .then((res) => action.done?.(res), (err) => action.refused?.(err))
    },
    owing: () => () => {},
    wait: () => Promise.resolve(),
  }

  const store = new CanvasStore(client, outbox, "proj-open", [])
  const board = new Board()
  store.attach(board)
  // Two image boxes saved overlapping at the exact same spot (0, 0).
  store.applyCanvas(
    {
      img1: { x: 0, y: 0, w: 240 },
      img2: { x: 0, y: 0, w: 240 },
    },
    0,
    1,
  )
  store.applyState({
    id: "proj-open",
    assets: [
      { name: "img1", standing: "current", kind: "image", noun: "version", versions: 1, status: "", width: 240, height: 150, sha256: "1".repeat(64), path: "1.png", field: "image", chosen: [] },
      { name: "img2", standing: "current", kind: "image", noun: "version", versions: 1, status: "", width: 240, height: 150, sha256: "2".repeat(64), path: "2.png", field: "image", chosen: [] },
    ],
    entities: [],
    began: 1,
    wholeBegan: 1,
  })
  await new Promise((r) => setTimeout(r, 10))
  assertNoOverlaps(
    new Map([
      ["img1", store.boxOf("img1", true)],
      ["img2", store.boxOf("img2", true)],
    ]),
    0,
    "overlapping images separated on project open",
  )

  store.retire()
})

test("fit() and grown() terminate cleanly on non-integer fractional widths (bodyWidth) and fitGroup skips non-finite boxes", async () => {
  const { Field, fit, fitGroup } = await loadTs("canvas/clear.ts")
  // Tight gap where box.w = 233.333333 shrinks slightly and grown() binary-searches up to most = 233.333333.
  const field = new Field()
  field.add("left", { x: 0, y: 0, w: 200, h: 200 })
  field.add("right", { x: 465, y: 0, w: 200, h: 200 })
  const fracBox = { x: 215, y: 0, w: 233.3333333, h: 200 }
  const fitted = fit(fracBox, field, {
    pushes: () => true,
    tall: (w) => (w * 200) / 233.3333333,
  })
  assert.ok(Number.isFinite(fitted.x) && Number.isFinite(fitted.w) && fitted.w > 0)
  assertNoOverlaps(
    new Map([
      ["left", fitted.pushed.get("left") ?? { x: 0, y: 0, w: 200, h: 200 }],
      ["right", fitted.pushed.get("right") ?? { x: 465, y: 0, w: 200, h: 200 }],
      ["mover", { x: fitted.x, y: fitted.y, w: fitted.w, h: fitted.h }],
    ]),
    0,
    "non-integer width fit",
  )

  // fitGroup gracefully ignores non-finite anchors.
  const res = fitGroup(new Map([["bad", { x: NaN, y: 0, w: 240, h: 200 }]]), field, () => true)
  assert.equal(res.anchors.size, 0)
})

test("stale applyCanvas preserves local move masks instead of clearing them prematurely", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")

  let moveCount = 0
  const client = {
    async moveCards() {
      moveCount++
      return { seq: moveCount + 10, kept: {} }
    },
  }
  const outbox = {
    add(action) {
      Promise.resolve()
        .then(() => action.send(new AbortController().signal, "act-1"))
        .then((res) => action.done?.(res), (err) => action.refused?.(err))
    },
    owing: () => () => {},
    wait: () => Promise.resolve(),
  }

  const store = new CanvasStore(client, outbox, "proj-mask", [])
  const board = new Board()
  store.attach(board)
  store.applyCanvas({ boxA: { x: 0, y: 0, w: 240 } }, 0, 1)
  store.applyState({
    id: "proj-mask",
    assets: [{ name: "boxA", standing: "missing", kind: "image", noun: "version", tool: "fibo-2/image", versions: 0, status: "", fields: { node_kind: "image" }, chosen: [] }],
    entities: [],
    began: 1,
    wholeBegan: 1,
  })

  // User drags boxA to (300, 100), installing a mask at (300, 100).
  const node = board.byName("boxA")
  store.dragStarted([node])
  board.updateNode(node.id, { position: { x: 300, y: 100 } })
  store.dragStopped([board.getNode(node.id)])
  await new Promise((r) => setTimeout(r, 15))
  const callsAfterDrag = moveCount

  // Stale full GET /canvas arrives with old position (0, 0) while mask is still active.
  store.applyCanvas({ boxA: { x: 0, y: 0, w: 240 } }, 0, 2)
  assert.equal(store.position("boxA")?.x, 300, "stale applyCanvas must not revert boxA")

  // Subsequent stale SSE echo (0, 0) must STILL be ignored because mask was NOT cleared by stale applyCanvas!
  store.applyRows({ boxA: { x: 0, y: 0, w: 240 } }, 3)
  assert.equal(store.position("boxA")?.x, 300, "stale SSE echo after stale applyCanvas must still be masked")
  assert.equal(moveCount, callsAfterDrag, "masked echoes must not re-trigger moves")

  // Finally our own echo (300, 100) arrives and cleanly clears the mask without re-settling.
  store.applyRows({ boxA: { x: 300, y: 100, w: 240 } }, 4)
  await new Promise((r) => setTimeout(r, 15))
  assert.equal(moveCount, callsAfterDrag)
  store.retire()
})

test("Project switch A -> B -> A rehydrates cached Board nodes and clamps runaway placements to [-25_000, +25_000]", async () => {
  const { CanvasStore } = await loadTs("canvas/CanvasStore.ts")
  const { Board } = await loadTs("canvas/board/Board.ts")
  const { WORLD_MIN, WORLD_MAX } = await loadTs("canvas/board/Camera.ts")

  const client = {
    async newAsset(_project, _key, body) {
      return { name: body.name, etag: `etag-${body.name}`, kept: {} }
    },
    async moveCards() {
      return { seq: 1, kept: {} }
    },
    async canvas() {
      return { seq: 1, cards: {} }
    },
  }
  const outbox = {
    add(action) {
      Promise.resolve()
        .then(() => action.send(new AbortController().signal, "act-1"))
        .then((res) => action.done?.(res), (err) => action.refused?.(err))
    },
    owing: () => () => {},
    wait: () => Promise.resolve(),
  }

  const storeA = new CanvasStore(client, outbox, "proj-a", ["alpha"])
  const boardA1 = new Board()
  storeA.attach(boardA1)
  storeA.applyCanvas(
    {
      alpha: { x: 100, y: 120, w: 240 },
      beta: { x: 500, y: 120, w: 240 },
    },
    0,
    1,
  )
  storeA.applyState({
    id: "proj-a",
    assets: [
      { name: "alpha", standing: "current", kind: "image", noun: "version", versions: 0, status: "", fields: {}, chosen: [] },
      { name: "beta", standing: "current", kind: "text", noun: "version", versions: 0, status: "", fields: { text: "hi" }, chosen: [] },
    ],
    entities: [],
    began: 1,
    wholeBegan: 1,
  })
  assert.deepEqual(
    boardA1.getNodes().map((n) => ({ name: n.data.name, selected: Boolean(n.selected), pos: n.position })),
    [
      { name: "alpha", selected: true, pos: { x: 100, y: 120 } },
      { name: "beta", selected: false, pos: { x: 500, y: 120 } },
    ],
  )

  // Unmount Project A (switching to Project B)
  storeA.detach()

  // Return to Project A with a brand-new empty Board (A -> B -> A)
  const boardA2 = new Board()
  assert.equal(boardA2.getNodes().length, 0)
  storeA.attach(boardA2)
  assert.equal(boardA2.getNodes().length, 2, "cached CanvasStore must rehydrate every node onto the fresh Board")
  assert.equal(boardA2.byName("alpha")?.selected, true, "selection survives A -> B -> A")
  assert.deepEqual(boardA2.byName("beta")?.position, { x: 500, y: 120 })

  // Placing far outside [-25_000, +25_000] clamps cleanly into bounded world coordinates
  const dropped = storeA.place(
    "gamma",
    { asset: { name: "", standing: "missing", kind: "text", noun: "version", versions: 0, status: "", fields: {}, chosen: [] } },
    { x: -238_671, y: 99_999, w: 240 },
    async (at) => client.newAsset("proj-a", "k-gamma", { name: "gamma", at }),
    () => {},
  )
  await new Promise((r) => setTimeout(r, 15))
  const placedNode = boardA2.byName(dropped)
  assert.ok(placedNode)
  assert.ok(placedNode.position.x >= WORLD_MIN && placedNode.position.x <= WORLD_MAX)
  assert.ok(placedNode.position.y >= WORLD_MIN && placedNode.position.y <= WORLD_MAX)
  storeA.retire()
})
