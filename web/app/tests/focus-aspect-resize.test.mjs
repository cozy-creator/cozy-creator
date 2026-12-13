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

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-focus-aspect-resize-"))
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

const approx = (actual, expected, eps = 1e-6, label = "") => {
  assert.ok(Math.abs(actual - expected) <= eps, `${label ? `${label}: ` : ""}expected ${actual} to be within ${eps} of ${expected}`)
}

test("ratioBoundsOf derives bounds from explicit ratios, numeric min/max, or safe defaults", async () => {
  const { ratioBoundsOf } = await loadTs("canvas/focusResizeMath.ts")

  const discrete = ratioBoundsOf({ ratios: ["16:9", "1:1", "9:16", "invalid", "0:4"] })
  approx(discrete.minRatio, 9 / 16, 1e-9, "discrete min")
  approx(discrete.maxRatio, 16 / 9, 1e-9, "discrete max")

  const locked = ratioBoundsOf({ ratios: ["4:3"] })
  approx(locked.minRatio, 4 / 3, 1e-9, "single ratio min")
  approx(locked.maxRatio, 4 / 3, 1e-9, "single ratio max")

  assert.deepEqual(ratioBoundsOf({ min: 0.5, max: 2.5 }), { minRatio: 0.5, maxRatio: 2.5 })
  assert.deepEqual(ratioBoundsOf({ min: 3, max: 0.5 }), { minRatio: 0.5, maxRatio: 3 })
  assert.deepEqual(ratioBoundsOf({}), { minRatio: 0.25, maxRatio: 4 })
  assert.deepEqual(ratioBoundsOf(undefined), { minRatio: 0.25, maxRatio: 4 })
})

test("computeCenterFitResize has zero initial jump at pointerdown grab position", async () => {
  const { computeCenterFitResize } = await loadTs("canvas/focusResizeMath.ts")
  // Viewer 1000x600 centered at (500, 300); initial 1:1 frame is 600x600 -> right=800, bottom=600.
  const stage = { centerX: 500, centerY: 300, maxWidth: 1000, maxHeight: 600 }
  const grabPoint = { clientX: 791, clientY: 589 }
  const grabOffset = { x: 800 - grabPoint.clientX, y: 600 - grabPoint.clientY }

  const initial = computeCenterFitResize(stage, grabPoint, grabOffset, { minRatio: 0.25, maxRatio: 4 })
  approx(initial.width, 600, 1e-6, "initial width")
  approx(initial.height, 600, 1e-6, "initial height")
  approx(initial.ratio, 1, 1e-6, "initial ratio")
})

test("computeCenterFitResize grows symmetrically inside room and fits without clipping past viewer edges", async () => {
  const { computeCenterFitResize } = await loadTs("canvas/focusResizeMath.ts")
  const stage = { centerX: 500, centerY: 300, maxWidth: 1000, maxHeight: 600 }
  const grabOffset = { x: 10, y: 10 }
  const bounds = { minRatio: 0.25, maxRatio: 4 }

  // Drag right by +100px from corner (800, 600) -> cornerX=900, rawW=800, rawH=600 -> fits directly.
  const wider = computeCenterFitResize(stage, { clientX: 890, clientY: 590 }, grabOffset, bounds)
  approx(wider.width, 800, 1e-6, "wider width")
  approx(wider.height, 600, 1e-6, "wider height")
  approx(wider.ratio, 800 / 600, 1e-6, "wider ratio")

  // Drag far past right edge (clientX=1600): must stay strictly inside 1000x600 while preserving ratio.
  const farRight = computeCenterFitResize(stage, { clientX: 1600, clientY: 590 }, grabOffset, bounds)
  assert.ok(farRight.width <= stage.maxWidth + 1e-9, `width ${farRight.width} <= ${stage.maxWidth}`)
  assert.ok(farRight.height <= stage.maxHeight + 1e-9, `height ${farRight.height} <= ${stage.maxHeight}`)
  approx(farRight.width, 1000, 1e-6, "farRight touches maxWidth cleanly")
  approx(farRight.width / farRight.height, farRight.ratio, 1e-6, "farRight preserves aspect ratio")
  assert.ok(farRight.ratio > wider.ratio, "dragging further right increases aspect ratio monotonically")

  // Drag far past bottom edge (clientY=1200): must shrink width cleanly and stay inside 1000x600.
  const farDown = computeCenterFitResize(stage, { clientX: 790, clientY: 1200 }, grabOffset, bounds)
  assert.ok(farDown.width <= stage.maxWidth + 1e-9, `width ${farDown.width} <= ${stage.maxWidth}`)
  assert.ok(farDown.height <= stage.maxHeight + 1e-9, `height ${farDown.height} <= ${stage.maxHeight}`)
  approx(farDown.height, 600, 1e-6, "farDown touches maxHeight cleanly")
  approx(farDown.width / farDown.height, farDown.ratio, 1e-6, "farDown preserves aspect ratio")
  assert.ok(farDown.ratio < 1, "dragging far down produces portrait aspect ratio")
})

test("computeCenterFitResize clamps ratio to [minRatio, maxRatio] and minimum extent past center", async () => {
  const { computeCenterFitResize } = await loadTs("canvas/focusResizeMath.ts")
  const stage = { centerX: 500, centerY: 300, maxWidth: 1000, maxHeight: 600 }
  const bounds = { minRatio: 9 / 16, maxRatio: 16 / 9 }

  // Extreme wide drag clamps ratio to 16:9.
  const ultraWide = computeCenterFitResize(stage, { clientX: 3000, clientY: 350 }, { x: 0, y: 0 }, bounds)
  approx(ultraWide.ratio, 16 / 9, 1e-6, "clamped max ratio")
  approx(ultraWide.width / ultraWide.height, 16 / 9, 1e-6, "displayed ratio matches clamped max")
  assert.ok(ultraWide.width <= stage.maxWidth && ultraWide.height <= stage.maxHeight)

  // Extreme tall drag clamps ratio to 9:16.
  const ultraTall = computeCenterFitResize(stage, { clientX: 540, clientY: 2000 }, { x: 0, y: 0 }, bounds)
  approx(ultraTall.ratio, 9 / 16, 1e-6, "clamped min ratio")
  approx(ultraTall.width / ultraTall.height, 9 / 16, 1e-6, "displayed ratio matches clamped min")
  assert.ok(ultraTall.width <= stage.maxWidth && ultraTall.height <= stage.maxHeight)

  // Dragging up-left past viewer center clamps both extents to minExtent=96 (1:1).
  const pastCenter = computeCenterFitResize(stage, { clientX: 100, clientY: 50 }, { x: 0, y: 0 }, bounds)
  approx(pastCenter.width, 96, 1e-6, "min extent width")
  approx(pastCenter.height, 96, 1e-6, "min extent height")
  approx(pastCenter.ratio, 1, 1e-6, "past-center ratio")
})

test("computeCenterFitResize + shapeNear matches discrete tool ratios monotonically across drag sweep", async () => {
  const { computeCenterFitResize, ratioBoundsOf } = await loadTs("canvas/focusResizeMath.ts")
  const { shapeNear } = await loadTs("canvas/controls.ts")

  const control = { field: "aspect_ratio", type: "shape", ratios: ["16:9", "1:1", "9:16"] }
  const bounds = ratioBoundsOf(control)
  const stage = { centerX: 500, centerY: 300, maxWidth: 1000, maxHeight: 600 }
  const grabOffset = { x: 0, y: 0 }

  // Sweep rightward from square (800, 600) to (960, 512) — matches e2e/cli/web/fields.spec.js gesture.
  let prevRatio = 0
  let finalShape = ""
  for (let step = 0; step <= 20; step++) {
    const t = step / 20
    const res = computeCenterFitResize(stage, { clientX: 800 + 160 * t, clientY: 600 - 88 * t }, grabOffset, bounds)
    assert.ok(res.ratio >= prevRatio - 1e-9, `monotonic wide sweep at step ${step}`)
    assert.ok(res.width <= stage.maxWidth && res.height <= stage.maxHeight, `unclipped at step ${step}`)
    prevRatio = res.ratio
    finalShape = shapeNear(control, res.ratio)
  }
  assert.equal(finalShape, "16:9")

  // Drag portrait (narrow X, tall Y) snaps to 9:16.
  const tall = computeCenterFitResize(stage, { clientX: 660, clientY: 700 }, grabOffset, bounds)
  assert.equal(shapeNear(control, tall.ratio), "9:16")
})

test("clampSizeToRoom defensively handles oversized, tiny, and zero/non-finite room dimensions", async () => {
  const { clampSizeToRoom } = await loadTs("canvas/focusResizeMath.ts")

  const scaled = clampSizeToRoom(1600, 900, 800, 600)
  approx(scaled.width, 800, 1e-6)
  approx(scaled.height, 450, 1e-6)

  const heightBound = clampSizeToRoom(600, 1200, 800, 600)
  approx(heightBound.width, 300, 1e-6)
  approx(heightBound.height, 600, 1e-6)

  const tinyRoom = clampSizeToRoom(96, 96, 60, 40)
  approx(tinyRoom.width, 40, 1e-6)
  approx(tinyRoom.height, 40, 1e-6)

  assert.deepEqual(clampSizeToRoom(0, 100, 800, 600), { width: 0, height: 0 })
  assert.deepEqual(clampSizeToRoom(Number.NaN, 100, 800, 600), { width: 0, height: 0 })
  assert.deepEqual(clampSizeToRoom(400, 300, 0, 600), { width: 0, height: 0 })
  assert.deepEqual(clampSizeToRoom(400, 300, 800, 0), { width: 0, height: 0 })
  assert.deepEqual(clampSizeToRoom(400, 300, -100, 600), { width: 0, height: 0 })
  assert.deepEqual(clampSizeToRoom(400, 300, Number.NaN, 600), { width: 0, height: 0 })
  assert.deepEqual(clampSizeToRoom(400, 300, Number.POSITIVE_INFINITY, 600), { width: 0, height: 0 })
})

test("computeCenterFitResize normalizes inverted ratio bounds and invalid minExtent defensively", async () => {
  const { computeCenterFitResize, DEFAULT_MIN_EXTENT } = await loadTs("canvas/focusResizeMath.ts")
  const stage = { centerX: 500, centerY: 300, maxWidth: 1000, maxHeight: 600 }

  // Inverted [minRatio, maxRatio] = [2, 0.5] should normalize to [0.5, 2].
  const wide = computeCenterFitResize(stage, { clientX: 2000, clientY: 350 }, { x: 0, y: 0 }, { minRatio: 2, maxRatio: 0.5 })
  approx(wide.ratio, 2, 1e-6, "inverted bounds clamp wide to 2")
  const tall = computeCenterFitResize(stage, { clientX: 520, clientY: 2000 }, { x: 0, y: 0 }, { minRatio: 2, maxRatio: 0.5 })
  approx(tall.ratio, 0.5, 1e-6, "inverted bounds clamp tall to 0.5")

  // Zero, negative, or NaN minExtent falls back to DEFAULT_MIN_EXTENT (96).
  for (const badExtent of [0, -20, Number.NaN, Number.POSITIVE_INFINITY]) {
    const res = computeCenterFitResize(stage, { clientX: 100, clientY: 50 }, { x: 0, y: 0 }, { minRatio: 0.5, maxRatio: 2, minExtent: badExtent })
    approx(res.width, DEFAULT_MIN_EXTENT, 1e-6, `minExtent=${badExtent} width`)
    approx(res.height, DEFAULT_MIN_EXTENT, 1e-6, `minExtent=${badExtent} height`)
  }
})

test("FocusFrame and Card Corner stay decoupled and guard unmount, same-batch end, capture, zoom offset, and click jitter", () => {
  const focusFrameSrc = fs.readFileSync(path.join(appDir, "src/canvas/FocusFrame.tsx"), "utf8")
  const cardSrc = fs.readFileSync(path.join(appDir, "src/canvas/Card.tsx"), "utf8")

  assert.equal(focusFrameSrc.includes("resize.from.width"), false, "no top-left translate offset hack in FocusFrame")
  assert.ok(focusFrameSrc.includes("data-resizing"), "FocusFrame exposes data-resizing")
  assert.ok(focusFrameSrc.includes("data-settling"), "FocusFrame exposes data-settling")
  assert.ok(focusFrameSrc.includes("useMemo<FocusResize>"), "FocusFrame memoizes ResizeContext value")
  assert.ok(focusFrameSrc.includes("unmountedRef"), "FocusFrame guards resize callbacks after unmount")
  assert.ok(focusFrameSrc.includes("resizeRev"), "FocusFrame bumps resizeRev so same-batch start/move/end resyncs DOM")
  assert.ok(focusFrameSrc.includes("wasZoomed"), "FocusFrame reports wasZoomed from startResize")

  assert.equal(cardSrc.includes("flushSync"), false, "Card Corner no longer uses flushSync")
  assert.equal(cardSrc.includes("store.drawShape"), false, "Card Corner no longer mutates board shape via store.drawShape")
  assert.ok(cardSrc.includes('className="corner canvas-control"'), "Corner preserves .corner.canvas-control")
  assert.ok(cardSrc.includes("data-output-aspect="), "Corner preserves [data-output-aspect]")
  assert.ok(cardSrc.includes("Math.hypot(event.clientX - active.start.x, event.clientY - active.start.y) < 2"), "Corner ignores sub-2px click jitter")
  assert.ok(cardSrc.includes("stage.wasZoomed"), "Corner avoids zoomed phantom grabOffset")
})
