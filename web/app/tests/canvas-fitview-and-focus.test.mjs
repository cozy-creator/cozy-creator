import assert from "node:assert/strict"
import fs from "node:fs"
import { stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-fitview-focus-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const compiled = new Map()
function loadTs(rel) {
  const filename = path.join(appDir, "src", rel)
  if (compiled.has(filename)) return import(pathToFileURL(compiled.get(filename)).href)
  const target = path.join(tmpDir, rel.replace(/\.tsx?$/, ".mjs"))
  compiled.set(filename, target)
  const source = fs.readFileSync(filename, "utf8")
  let outputText = stripTypeScriptTypes(source, { mode: "transform" })
  outputText = outputText.replace(/\bfrom\s+(["'])([^"']+)\1/g, (whole, quote, specifier) => {
    if (!specifier.startsWith(".")) return whole
    const base = path.resolve(path.dirname(filename), specifier)
    const found = [base, `${base}.ts`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
    if (!found) return whole
    const childRel = path.relative(path.join(appDir, "src"), found)
    loadTs(childRel)
    return `from ${quote}${pathToFileURL(compiled.get(found)).href}${quote}`
  })
  outputText = outputText.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
  fs.mkdirSync(path.dirname(target), { recursive: true })
  fs.writeFileSync(target, outputText)
  return import(pathToFileURL(target).href)
}

const isVisibleInViewport = (box, view, width, height) => {
  const sx1 = box.x * view.zoom + view.x
  const sy1 = box.y * view.zoom + view.y
  const sx2 = (box.x + box.w) * view.zoom + view.x
  const sy2 = (box.y + box.h) * view.zoom + view.y
  return sx2 > 0 && sy2 > 0 && sx1 < width && sy1 < height
}

test("computeFitViewport keeps exact union fit when all boxes fit at or above minZoom", async () => {
  const { computeFitViewport } = await loadTs("canvas/board/Camera.ts")
  const bounds = [
    { x: 100, y: 200, w: 240, h: 180 },
    { x: 500, y: 200, w: 240, h: 180 },
    { x: 100, y: 500, w: 240, h: 180 },
  ]
  const padding = { left: 100, top: 60, right: 20, bottom: 40 }
  const view = computeFitViewport({ bounds, rectWidth: 1440, rectHeight: 900, padding, maxZoom: 1 })
  assert.ok(view)
  // Span: [100..740] (w=640) × [200..680] (h=480); usable: 1320 × 800 -> zoom capped at maxZoom = 1
  assert.equal(view.zoom, 1)
  assert.equal(view.x, 100 + 1320 / 2 - 420 * 1)
  assert.equal(view.y, 60 + 800 / 2 - 440 * 1)
  for (const box of bounds) assert.equal(isVisibleInViewport(box, view, 1440, 900), true)
})

test("computeFitViewport frames primary cluster cleanly instead of 5% dead zone when outliers sit 200,000px away", async () => {
  const { computeFitViewport, MIN_ZOOM } = await loadTs("canvas/board/Camera.ts")
  // 18 cards in a 2,500 × 2,800 cluster near (0, 0)
  const mainCluster = []
  for (let i = 0; i < 18; i++) {
    const col = i % 6
    const row = Math.floor(i / 6)
    mainCluster.push({ x: col * 420, y: row * 950, w: 240, h: 300 })
  }
  // 4 distant outliers 200,000 px away
  const outliers = [
    { x: 200_000, y: 0, w: 240, h: 300 },
    { x: 200_400, y: 0, w: 240, h: 300 },
    { x: 200_000, y: 400, w: 240, h: 300 },
    { x: -195_000, y: -150_000, w: 240, h: 300 },
  ]
  const view = computeFitViewport({
    bounds: [...outliers, ...mainCluster],
    rectWidth: 1440,
    rectHeight: 900,
    padding: { left: 260, top: 64, right: 24, bottom: 72 },
    maxZoom: 1,
  })
  assert.ok(view)
  // Must zoom neatly onto the 18-card main cluster (~30-45%), NEVER collapse to MIN_ZOOM (0.05) dead zone
  assert.ok(view.zoom > 0.25 && view.zoom <= 1, `expected comfortable zoom framing main cluster, got ${view.zoom}`)
  assert.ok(view.zoom > MIN_ZOOM * 4, `expected zoom well above MIN_ZOOM, got ${view.zoom}`)
  for (const box of mainCluster) {
    assert.equal(isVisibleInViewport(box, view, 1440, 900), true, `main cluster card at (${box.x},${box.y}) must be visible`)
  }
})

test("computeFitViewport handles vertical outliers 250,000px away", async () => {
  const { computeFitViewport } = await loadTs("canvas/board/Camera.ts")
  const mainCluster = Array.from({ length: 8 }, (_, i) => ({ x: (i % 4) * 300, y: Math.floor(i / 4) * 320, w: 240, h: 240 }))
  const outlier = { x: 0, y: 250_000, w: 240, h: 240 }
  const view = computeFitViewport({ bounds: [...mainCluster, outlier], rectWidth: 1280, rectHeight: 800, maxZoom: 1 })
  assert.ok(view)
  assert.ok(view.zoom > 0.8, `expected zoom framing main cluster, got ${view.zoom}`)
  for (const box of mainCluster) assert.equal(isVisibleInViewport(box, view, 1280, 800), true)
})

test("computeFitViewport centers on a single huge box at minZoom", async () => {
  const { computeFitViewport, MIN_ZOOM } = await loadTs("canvas/board/Camera.ts")
  const huge = { x: 10_000, y: 20_000, w: 60_000, h: 40_000 }
  const view = computeFitViewport({ bounds: [huge], rectWidth: 1440, rectHeight: 900 })
  assert.ok(view)
  assert.equal(view.zoom, MIN_ZOOM)
  // World center of huge box is (40_000, 40_000); must map to screen center (720, 450)
  const screenCenterX = 40_000 * view.zoom + view.x
  const screenCenterY = 40_000 * view.zoom + view.y
  assert.ok(Math.abs(screenCenterX - 720) < 1e-6)
  assert.ok(Math.abs(screenCenterY - 450) < 1e-6)
  assert.equal(isVisibleInViewport(huge, view, 1440, 900), true)
})

test("computeFitViewport breaks equal-count ties deterministically by density then origin regardless of input order", async () => {
  const { computeFitViewport } = await loadTs("canvas/board/Camera.ts")
  // Equal count (4 each): tightCluster spans 600×600 at (200_000, 0), looseCluster spans 3,000×2,000 at (0, 0)
  const tightCluster = [
    { x: 200_000, y: 0, w: 200, h: 200 },
    { x: 200_400, y: 0, w: 200, h: 200 },
    { x: 200_000, y: 400, w: 200, h: 200 },
    { x: 200_400, y: 400, w: 200, h: 200 },
  ]
  const looseCluster = [
    { x: 0, y: 0, w: 200, h: 200 },
    { x: 2800, y: 0, w: 200, h: 200 },
    { x: 0, y: 1800, w: 200, h: 200 },
    { x: 2800, y: 1800, w: 200, h: 200 },
  ]
  const v1 = computeFitViewport({ bounds: [...looseCluster, ...tightCluster], rectWidth: 1440, rectHeight: 900, maxZoom: 1 })
  const v2 = computeFitViewport({ bounds: [...tightCluster, ...looseCluster], rectWidth: 1440, rectHeight: 900, maxZoom: 1 })
  assert.deepEqual(v1, v2)
  for (const box of tightCluster) assert.equal(isVisibleInViewport(box, v1, 1440, 900), true)

  // Equal count AND equal span: cluster near origin wins deterministically regardless of order
  const nearOrigin = tightCluster.map((b) => ({ ...b, x: b.x - 200_000 }))
  const farAway = tightCluster
  const o1 = computeFitViewport({ bounds: [...farAway, ...nearOrigin], rectWidth: 1440, rectHeight: 900, maxZoom: 1 })
  const o2 = computeFitViewport({ bounds: [...nearOrigin, ...farAway], rectWidth: 1440, rectHeight: 900, maxZoom: 1 })
  assert.deepEqual(o1, o2)
  for (const box of nearOrigin) assert.equal(isVisibleInViewport(box, o1, 1440, 900), true)
})

test("computeFitViewport filters NaN/Infinity/overflow bounds and rejects empty inputs", async () => {
  const { computeFitViewport } = await loadTs("canvas/board/Camera.ts")
  assert.equal(computeFitViewport({ bounds: [], rectWidth: 1440, rectHeight: 900 }), null)
  assert.equal(
    computeFitViewport({
      bounds: [
        { x: Number.NaN, y: 0, w: 100, h: 100 },
        { x: Number.POSITIVE_INFINITY, y: 0, w: 100, h: 100 },
        { x: 0, y: 0, w: Number.NEGATIVE_INFINITY, h: 100 },
        { x: 1e308, y: 0, w: 1e308, h: 100 },
      ],
      rectWidth: 1440,
      rectHeight: 900,
    }),
    null,
  )
  const good = { x: 200, y: 300, w: 240, h: 180 }
  const view = computeFitViewport({
    bounds: [{ x: Number.NaN, y: 0, w: 100, h: 100 }, good, { x: 0, y: Number.POSITIVE_INFINITY, w: 100, h: 100 }],
    rectWidth: 1440,
    rectHeight: 900,
    maxZoom: 1,
  })
  assert.ok(view)
  assert.equal(view.zoom, 1)
  assert.equal(isVisibleInViewport(good, view, 1440, 900), true)
})

test("Camera.fitView updates viewport cleanly for outlier clusters via bound element", async () => {
  const { Camera } = await loadTs("canvas/board/Camera.ts")
  const camera = new Camera()
  const mockElement = { getBoundingClientRect: () => ({ left: 0, top: 0, width: 1440, height: 900 }) }
  // Bind element with null viewport so Camera measures rect and updates internal view synchronously
  camera.bind(mockElement, null)
  const main = Array.from({ length: 10 }, (_, i) => ({ x: i * 260, y: 0, w: 240, h: 240 }))
  const outlier = { x: 300_000, y: 0, w: 240, h: 240 }
  const ok = await camera.fitView({ bounds: [...main, outlier], maxZoom: 1 })
  assert.equal(ok, true)
  const view = camera.getViewport()
  assert.ok(view.zoom > 0.4, `expected Camera.fitView to frame main cluster, got zoom=${view.zoom}`)
  for (const box of main) assert.equal(isVisibleInViewport(box, view, 1440, 900), true)
})

test("computeFitViewport handles 5,000 sheared boxes (58k × 36k) in well under 100ms and frames the densest cluster deterministically", async () => {
  const { computeFitViewport } = await loadTs("canvas/board/Camera.ts")
  // 5,000 sheared boxes spanning ~58k × 36k, with a dense cluster of 1,500 boxes near (10_000, 8_000)
  const sheared = []
  for (let i = 0; i < 3500; i++) {
    const col = i % 70
    const row = Math.floor(i / 70)
    sheared.push({ x: col * 800 + row * 40, y: row * 720 + col * 10, w: 240, h: 240 })
  }
  const denseMain = []
  for (let i = 0; i < 1500; i++) {
    const col = i % 50
    const row = Math.floor(i / 50)
    denseMain.push({ x: 10_000 + col * 60, y: 8_000 + row * 60, w: 40, h: 40 })
  }
  const all = [...sheared, ...denseMain]
  const reversed = [...all].reverse()

  const t0 = performance.now()
  const view = computeFitViewport({ bounds: all, rectWidth: 1440, rectHeight: 900, maxZoom: 1 })
  const elapsedMs = performance.now() - t0

  assert.ok(view)
  assert.ok(elapsedMs < 100, `expected O(N) spatial-grid fitView on 5,000 sheared boxes to finish in <100ms, took ${elapsedMs.toFixed(1)}ms`)
  const visibleDense = denseMain.filter((box) => isVisibleInViewport(box, view, 1440, 900)).length
  assert.equal(visibleDense, denseMain.length, `all ${denseMain.length} dense main-cluster boxes must be visible`)

  // Order-independence check on the >250 spatial-grid path
  const viewRev = computeFitViewport({ bounds: reversed, rectWidth: 1440, rectHeight: 900, maxZoom: 1 })
  assert.deepEqual(view, viewRev)
})

test("computeFitViewport frames a large 500-card cluster cleanly when distant outliers exist", async () => {
  const { computeFitViewport } = await loadTs("canvas/board/Camera.ts")
  const main = Array.from({ length: 500 }, (_, i) => ({ x: (i % 25) * 260, y: Math.floor(i / 25) * 260, w: 240, h: 240 }))
  const outliers = Array.from({ length: 10 }, (_, i) => ({ x: 250_000 + i * 300, y: 0, w: 240, h: 240 }))
  const view = computeFitViewport({ bounds: [...outliers, ...main], rectWidth: 1440, rectHeight: 900, maxZoom: 1 })
  assert.ok(view)
  assert.ok(view.zoom > 0.12, `expected zoom framing 500-card cluster cleanly, got ${view.zoom}`)
  for (const box of main) assert.equal(isVisibleInViewport(box, view, 1440, 900), true)
})

test("Stage.tsx marks drawn after project read even when 0 cards are currently in view", () => {
  const stageSrc = fs.readFileSync(path.join(appDir, "src/canvas/board/Stage.tsx"), "utf8")
  const updateCallIdx = stageSrc.indexOf("const result = scene.update(")
  const updatedFlagIdx = stageSrc.indexOf("updatedScene = true")
  assert.ok(updateCallIdx > 0 && updatedFlagIdx > updateCallIdx, "Stage.tsx sets updatedScene = true only after scene.update(...) succeeds")
  assert.ok(
    stageSrc.includes("if (store.hasRead && updatedScene && frames > 0) readDrawn = true"),
    "Stage.tsx tracks readDrawn once store.hasRead, scene.update, and at least one rendered frame have completed",
  )
  assert.ok(
    stageSrc.includes("if (!board.camera.hasDrawn && (readDrawn || [...scene.views()].length > 0)) board.camera.markDrawn()"),
    "Stage.tsx calls markDrawn() when readDrawn is true even with 0 visible cards (preventing stuck blank yellow cream canvas)",
  )
})

test("CanvasHost.tsx and FocusedViewport.tsx guard focus/homing hotkeys and open dblclick Text immediately", () => {
  const hostSrc = fs.readFileSync(path.join(appDir, "src/canvas/CanvasHost.tsx"), "utf8")
  const focusSrc = fs.readFileSync(path.join(appDir, "src/canvas/FocusedViewport.tsx"), "utf8")

  // Bug C: Escape while entering still leaves Focus, while all other hotkeys are blocked during focusEntering or homing.
  const escIdx = hostSrc.indexOf('if (event.key === "Escape" && here && !store.menu.get() && store.get(here)?.draft === undefined) return leaveHere()')
  const guardIdx = hostSrc.indexOf("if (store.focusEntering.get() || motion.current.homing) return")
  assert.ok(escIdx > 0 && guardIdx > escIdx, "CanvasHost guards keydown against focusEntering and homing after Escape handling")

  // Bare 'f' only fires on open canvas (never while in Focus, never with Alt/Shift)
  assert.ok(
    hostSrc.includes('(event.key === "f" && !event.altKey && !event.shiftKey && !store.focusedName.get()) || (event.shiftKey && event.code === "Digit1")'),
    "CanvasHost guards bare f against focusedName/modifiers while preserving canvas f + Shift+1",
  )

  // Double-click on empty canvas opens brand-new TEXT_TOOL immediately without 260ms invisible entry glide
  assert.ok(
    hostSrc.includes("focusNode(placer.addTool(TEXT_TOOL, at), { immediate: true })"),
    "paneDoubleClicked opens new Text box immediately so keystrokes are never dropped during focusEntering",
  )

  // FocusedViewport focuses .mention-text reliably when entering/shown/hereWords settle, with 1-rAF retry
  assert.ok(
    focusSrc.includes("}, [entering, shown, hereWords, name, store])"),
    "FocusedViewport focus effect reacts to entering, shown, and hereWords transitions",
  )
  assert.ok(
    focusSrc.includes("if (!place()) frame = requestAnimationFrame(() => { place() })"),
    "FocusedViewport retries focus on next animation frame if editable element is not yet focused",
  )
})

test("computeFitViewport frames Paul's 27-card nexus at comfortable zoom instead of 5% when 4 outliers sit at -238,671..-30,887", async () => {
  const { computeFitViewport, MIN_ZOOM } = await loadTs("canvas/board/Camera.ts")
  // Reproduce the live `first` project layout: 27 clustered cards in x ∈ [-1853, 1312], y ∈ [-1400, 1328]
  const cluster = []
  for (let i = 0; i < 27; i++) {
    const col = i % 6
    const row = Math.floor(i / 6)
    const x = Math.round(-1853 + (col * (1312 - 240 - (-1853))) / 5)
    const y = Math.round(-1400 + (row * (1328 - 220 - (-1400))) / 4)
    cluster.push({ x, y, w: 240, h: 220 })
  }
  const fourOutliers = [
    { x: -238_671, y: -420, w: 240, h: 220 },
    { x: -120_400, y: 1200, w: 240, h: 220 },
    { x: -64_200, y: -15_000, w: 240, h: 220 },
    { x: -30_887, y: 800, w: 240, h: 220 },
  ]
  for (const [label, rectWidth, rectHeight, padding] of [
    ["1920x1080", 1920, 1080, { left: 260, top: 64, right: 24, bottom: 72 }],
    ["1440x900", 1440, 900, { left: 260, top: 64, right: 24, bottom: 72 }],
  ]) {
    const view = computeFitViewport({ bounds: [...cluster, ...fourOutliers], rectWidth, rectHeight, padding, maxZoom: 1 })
    assert.ok(view, `${label}: viewport returned`)
    assert.ok(view.zoom >= 0.25 && view.zoom <= 1, `${label}: expected readable nexus zoom >= 0.25, got ${view.zoom}`)
    assert.ok(view.zoom > MIN_ZOOM * 5, `${label}: zoom must never collapse near MIN_ZOOM (0.05), got ${view.zoom}`)
    for (const box of cluster) {
      assert.equal(isVisibleInViewport(box, view, rectWidth, rectHeight), true, `${label}: cluster box (${box.x}, ${box.y}) visible`)
    }
    // Single -30,887 outlier alone must also be pruned rather than pulling zoom down to 0.05
    const singleOutlierView = computeFitViewport({ bounds: [...cluster, fourOutliers[3]], rectWidth, rectHeight, padding, maxZoom: 1 })
    assert.ok(singleOutlierView && singleOutlierView.zoom >= 0.25, `${label}: single -30,887 outlier still frames nexus, got ${singleOutlierView?.zoom}`)
  }
})

test("shouldRecoverViewport auto-recovers 0.05 outlier views and empty void views while preserving intentional zoomed views", async () => {
  const { computeFitViewport, countVisibleBounds, shouldRecoverViewport } = await loadTs("canvas/board/Camera.ts")
  const cluster = Array.from({ length: 27 }, (_, i) => ({
    x: -1853 + (i % 6) * 580,
    y: -1400 + Math.floor(i / 6) * 620,
    w: 240,
    h: 220,
  }))
  const withOutliers = [...cluster, { x: -238_671, y: 0, w: 240, h: 220 }, { x: -30_887, y: 0, w: 240, h: 220 }]
  const padding = { left: 260, top: 64, right: 24, bottom: 72 }

  assert.equal(shouldRecoverViewport({ viewport: null, bounds: cluster, rectWidth: 1920, rectHeight: 1080, padding }), true)
  assert.equal(
    shouldRecoverViewport({ viewport: { x: 1830.39, y: 549.02, zoom: 0.05 }, bounds: withOutliers, rectWidth: 1920, rectHeight: 1080, padding }),
    true,
    "broken saved 5% outlier view recovers",
  )
  assert.equal(
    shouldRecoverViewport({ viewport: { x: 18_000, y: 18_000, zoom: 1 }, bounds: cluster, rectWidth: 1920, rectHeight: 1080, padding }),
    true,
    "empty void viewport with zero visible boxes recovers",
  )
  const nexus = computeFitViewport({ bounds: withOutliers, rectWidth: 1920, rectHeight: 1080, padding, maxZoom: 1 })
  assert.ok(nexus)
  assert.equal(shouldRecoverViewport({ viewport: nexus, bounds: withOutliers, rectWidth: 1920, rectHeight: 1080, padding }), false)

  // Healthy zoomed-out uniform grid where all cards already fit cleanly in viewport is preserved
  const denseGrid = Array.from({ length: 300 }, (_, i) => ({ x: (i % 18) * 280, y: Math.floor(i / 18) * 320, w: 240, h: 220 }))
  const farView = { x: 400, y: 200, zoom: 0.05 }
  assert.equal(countVisibleBounds(farView, denseGrid, 1920, 1080), denseGrid.length)
  assert.equal(shouldRecoverViewport({ viewport: farView, bounds: denseGrid, rectWidth: 1920, rectHeight: 1080, padding }), false)

  // Normal 10-card outlier-free board intentionally zoomed out to 0.05 must NOT snap back
  const tenCards = Array.from({ length: 10 }, (_, i) => ({ x: (i % 5) * 320, y: Math.floor(i / 5) * 300, w: 240, h: 220 }))
  const zoom5View = { x: 800, y: 500, zoom: 0.05 }
  assert.equal(countVisibleBounds(zoom5View, tenCards, 1920, 1080, padding), 10)
  assert.equal(shouldRecoverViewport({ viewport: zoom5View, bounds: tenCards, rectWidth: 1920, rectHeight: 1080, padding }), false)
})

test("computeFitViewport preserves pruneOutliers=false (Shift+2 selection) and whole horizontal storyboards (~0.16 zoom)", async () => {
  const { computeFitViewport } = await loadTs("canvas/board/Camera.ts")
  const padding = { left: 260, top: 64, right: 24, bottom: 72 }

  // 15 clustered refs on left + 6 horizontal storyboard shots spanning ~9,740px -> union zoom ≈ 0.168
  const refs = Array.from({ length: 15 }, (_, i) => ({
    x: (i % 3) * 300,
    y: Math.floor(i / 3) * 300,
    w: 240,
    h: 220,
  }))
  const shots = Array.from({ length: 6 }, (_, i) => ({
    x: 1500 + i * 1600,
    y: 300,
    w: 240,
    h: 220,
  }))
  const storyboard = [...refs, ...shots]
  const storyView = computeFitViewport({ bounds: storyboard, rectWidth: 1920, rectHeight: 1080, padding, maxZoom: 1 })
  assert.ok(storyView)
  assert.ok(storyView.zoom >= 0.12 && storyView.zoom < 0.25, `storyboard should fit whole around ~0.16 zoom, got ${storyView.zoom}`)
  for (const box of storyboard) {
    assert.equal(isVisibleInViewport(box, storyView, 1920, 1080), true, `storyboard box at x=${box.x} must stay visible`)
  }

  // Shift+2 explicit selection fit (pruneOutliers: false) must always frame 100% of selected cards
  const selected = [
    ...refs.slice(0, 4),
    { x: 24_000, y: 0, w: 240, h: 220 },
  ]
  const selView = computeFitViewport({ bounds: selected, rectWidth: 1920, rectHeight: 1080, padding, maxZoom: 2.5, pruneOutliers: false })
  assert.ok(selView)
  for (const box of selected) {
    assert.equal(isVisibleInViewport(box, selView, 1920, 1080), true, `selected card at x=${box.x} must be framed`)
  }
})

test("bounded world helpers clamp points, card boxes, and camera viewports inside [-25_000, +25_000], while Camera.fitView reaches legacy out-of-bounds boards", async () => {
  const { Camera, WORLD_MAX, WORLD_MIN, clampWorldPoint, clampCardBox, clampViewport } = await loadTs("canvas/board/Camera.ts")
  assert.equal(WORLD_MIN, -25_000)
  assert.equal(WORLD_MAX, 25_000)

  assert.deepEqual(clampWorldPoint({ x: -238_671, y: 99_999 }), { x: -25_000, y: 25_000 })
  assert.deepEqual(clampWorldPoint({ x: Number.NaN, y: Number.POSITIVE_INFINITY }), { x: 0, y: 0 })

  assert.deepEqual(clampCardBox({ x: -238_671, y: 30_000, w: 240 }, 300), { x: -25_000, y: 24_700, w: 240 })
  assert.deepEqual(clampCardBox({ x: 100, y: -200, w: 240 }, 220), { x: 100, y: -200, w: 240 })

  // Camera viewports attempting to pan outside [-25_000, +25_000] clamp to the world edge
  const tooLeft = clampViewport({ x: 50_000, y: 50_000, zoom: 1 }, 1920, 1080)
  assert.equal(tooLeft.x, 25_000)
  assert.equal(tooLeft.y, 25_000)
  const tooRight = clampViewport({ x: -50_000, y: -50_000, zoom: 1 }, 1920, 1080)
  assert.equal(tooRight.x, 1920 - 25_000)
  assert.equal(tooRight.y, 1080 - 25_000)

  // Legacy board whose every card sits outside [-25_000, +25_000] must not be stranded at world edge
  const camera = new Camera()
  camera.bind({ getBoundingClientRect: () => ({ left: 0, top: 0, width: 1440, height: 900 }) }, null)
  const legacyOnly = Array.from({ length: 4 }, (_, i) => ({ x: 120_000 + i * 300, y: 0, w: 240, h: 220 }))
  const ok = await camera.fitView({ bounds: legacyOnly, maxZoom: 1 })
  assert.equal(ok, true)
  const landed = camera.getViewport()
  for (const box of legacyOnly) {
    assert.equal(isVisibleInViewport(box, landed, 1440, 900), true, `legacy box at x=${box.x} must remain reachable`)
  }
})
