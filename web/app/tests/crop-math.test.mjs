import assert from "node:assert/strict"
import fs from "node:fs"
import { stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-crop-math-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

if (typeof globalThis.document === "undefined") {
  globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
}

const reactStub = path.join(tmpDir, "__react_stub.mjs")
fs.writeFileSync(reactStub, "export const useSyncExternalStore = (_sub, get) => get();\n")

const compiled = new Map()
function compileTs(filename) {
  if (compiled.has(filename)) return compiled.get(filename)
  if (!filename.startsWith(path.join(appDir, "src") + path.sep)) return filename
  const rel = path.relative(path.join(appDir, "src"), filename)
  const target = path.join(tmpDir, rel.replace(/\.tsx?$/, ".mjs"))
  compiled.set(filename, target)
  const source = fs.readFileSync(filename, "utf8")
  let outputText = stripTypeScriptTypes(source, { mode: "transform" })
  outputText = outputText.replace(/\bfrom\s+(["'])([^"']+)\1/g, (whole, quote, specifier) => {
    if (specifier === "react") return `from ${quote}${pathToFileURL(reactStub).href}${quote}`
    if (!specifier.startsWith(".")) return whole
    const base = path.resolve(path.dirname(filename), specifier)
    const found = [base, `${base}.ts`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
    if (!found) return whole
    const resolved = compileTs(found)
    return `from ${quote}${pathToFileURL(resolved).href}${quote}`
  })
  outputText = outputText.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
  fs.mkdirSync(path.dirname(target), { recursive: true })
  fs.writeFileSync(target, outputText)
  return target
}

const loadTs = (rel) => import(pathToFileURL(compileTs(path.join(appDir, "src", rel))).href)

const approx = (actual, expected, eps = 1e-6, label = "") => {
  assert.ok(
    Math.abs(actual - expected) <= eps,
    `${label ? `${label}: ` : ""}expected ${actual} to be within ${eps} of ${expected}`,
  )
}

const assertInBounds = (rect, label = "") => {
  assert.ok(rect.x >= -1e-9, `${label}: x (${rect.x}) >= 0`)
  assert.ok(rect.y >= -1e-9, `${label}: y (${rect.y}) >= 0`)
  assert.ok(rect.w > 0, `${label}: w (${rect.w}) > 0`)
  assert.ok(rect.h > 0, `${label}: h (${rect.h}) > 0`)
  assert.ok(rect.x + rect.w <= 1 + 1e-9, `${label}: x+w (${rect.x + rect.w}) <= 1`)
  assert.ok(rect.y + rect.h <= 1 + 1e-9, `${label}: y+h (${rect.y + rect.h}) <= 1`)
}

test("clampCropRect and minCropFraction enforce [0,1] bounds, >=16px floor, and non-finite fallback", async () => {
  const { clampCropRect, minCropFraction, IDENTITY_CROP } = await loadTs("canvas/cropMath.ts")

  const mins = minCropFraction(1600, 800)
  approx(mins.minW, 16 / 1600, 1e-9, "minW")
  approx(mins.minH, 16 / 800, 1e-9, "minH")

  // Tiny rect expands to >= 16px floor and stays in [0, 1].
  const tiny = clampCropRect({ x: 0.999, y: 0.999, w: 0.001, h: 0.001 }, mins)
  assertInBounds(tiny, "tiny clamped")
  approx(tiny.w, mins.minW, 1e-9, "tiny w clamped to minW")
  approx(tiny.h, mins.minH, 1e-9, "tiny h clamped to minH")
  approx(tiny.x + tiny.w, 1, 1e-9, "tiny shifted inside right edge")
  approx(tiny.y + tiny.h, 1, 1e-9, "tiny shifted inside bottom edge")

  // Overflowing coordinates clamp cleanly.
  const over = clampCropRect({ x: -0.5, y: -0.2, w: 1.5, h: 1.4 }, mins)
  assert.deepEqual(over, IDENTITY_CROP)

  // Non-finite inputs safely reset to identity.
  const bad = clampCropRect({ x: Number.NaN, y: 0, w: 0.5, h: 0.5 }, mins)
  assert.deepEqual(bad, IDENTITY_CROP)

  // Uniform numeric minFrac works too.
  const uniform = clampCropRect({ x: 0.4, y: 0.4, w: 0.01, h: 0.01 }, 0.1)
  approx(uniform.w, 0.1, 1e-9, "uniform minW")
  approx(uniform.h, 0.1, 1e-9, "uniform minH")

  // Tiny source image (< 16px on a side) caps minFrac at 1 without producing w > 1.
  const tinySource = minCropFraction(10, 12)
  assert.equal(tinySource.minW, 1)
  assert.equal(tinySource.minH, 1)
})

test("moveCropRect pans smoothly and clamps strictly inside [0, 1] x [0, 1] without altering size", async () => {
  const { moveCropRect } = await loadTs("canvas/cropMath.ts")
  const start = { x: 0.2, y: 0.3, w: 0.4, h: 0.3 }

  const mid = moveCropRect(start, 0.1, -0.1)
  approx(mid.x, 0.3, 1e-9, "pan x")
  approx(mid.y, 0.2, 1e-9, "pan y")
  approx(mid.w, start.w, 1e-9, "pan preserves w")
  approx(mid.h, start.h, 1e-9, "pan preserves h")

  const topLeft = moveCropRect(start, -5, -5)
  approx(topLeft.x, 0, 1e-9, "clamped left")
  approx(topLeft.y, 0, 1e-9, "clamped top")
  approx(topLeft.w, start.w, 1e-9, "w unchanged at top-left")
  approx(topLeft.h, start.h, 1e-9, "h unchanged at top-left")

  const bottomRight = moveCropRect(start, 5, 5)
  approx(bottomRight.x, 0.6, 1e-9, "clamped right")
  approx(bottomRight.y, 0.7, 1e-9, "clamped bottom")
  approx(bottomRight.w, start.w, 1e-9, "w unchanged at bottom-right")
  approx(bottomRight.h, start.h, 1e-9, "h unchanged at bottom-right")
})

test("resizeCropRect freeform supports all 8 handles with exact opposite-anchor pinning and >=16px guard", async () => {
  const { resizeCropRect, cropPixels } = await loadTs("canvas/cropMath.ts")
  const start = { x: 0.2, y: 0.25, w: 0.5, h: 0.4 } // right=0.7, bottom=0.65
  const opts = { srcW: 1000, srcH: 800, targetAspect: null }

  // Zero delta produces zero jump for every handle.
  for (const handle of ["nw", "n", "ne", "e", "se", "s", "sw", "w"]) {
    const same = resizeCropRect(start, handle, 0, 0, opts)
    approx(same.x, start.x, 1e-9, `${handle} zero-delta x`)
    approx(same.y, start.y, 1e-9, `${handle} zero-delta y`)
    approx(same.w, start.w, 1e-9, `${handle} zero-delta w`)
    approx(same.h, start.h, 1e-9, `${handle} zero-delta h`)
  }

  // nw: right (0.7) and bottom (0.65) stay pinned.
  const nw = resizeCropRect(start, "nw", -0.1, -0.15, opts)
  approx(nw.x, 0.1, 1e-9, "nw x")
  approx(nw.y, 0.1, 1e-9, "nw y")
  approx(nw.x + nw.w, 0.7, 1e-9, "nw pins right")
  approx(nw.y + nw.h, 0.65, 1e-9, "nw pins bottom")

  // n: bottom pinned, horizontal edges untouched.
  const n = resizeCropRect(start, "n", 0.3, -0.1, opts)
  approx(n.x, 0.2, 1e-9, "n leaves x")
  approx(n.w, 0.5, 1e-9, "n leaves w")
  approx(n.y, 0.15, 1e-9, "n moves top")
  approx(n.y + n.h, 0.65, 1e-9, "n pins bottom")

  // ne: left (0.2) and bottom (0.65) stay pinned.
  const ne = resizeCropRect(start, "ne", 0.15, -0.1, opts)
  approx(ne.x, 0.2, 1e-9, "ne pins left")
  approx(ne.x + ne.w, 0.85, 1e-9, "ne moves right")
  approx(ne.y, 0.15, 1e-9, "ne moves top")
  approx(ne.y + ne.h, 0.65, 1e-9, "ne pins bottom")

  // e: left pinned, vertical edges untouched.
  const e = resizeCropRect(start, "e", 0.2, 0.3, opts)
  approx(e.x, 0.2, 1e-9, "e pins left")
  approx(e.w, 0.7, 1e-9, "e widens")
  approx(e.y, 0.25, 1e-9, "e leaves y")
  approx(e.h, 0.4, 1e-9, "e leaves h")

  // se: left (0.2) and top (0.25) stay pinned.
  const se = resizeCropRect(start, "se", 0.2, 0.25, opts)
  approx(se.x, 0.2, 1e-9, "se pins left")
  approx(se.y, 0.25, 1e-9, "se pins top")
  approx(se.w, 0.7, 1e-9, "se w")
  approx(se.h, 0.65, 1e-9, "se h")

  // s: top pinned, horizontal edges untouched.
  const s = resizeCropRect(start, "s", -0.2, 0.2, opts)
  approx(s.x, 0.2, 1e-9, "s leaves x")
  approx(s.w, 0.5, 1e-9, "s leaves w")
  approx(s.y, 0.25, 1e-9, "s pins top")
  approx(s.h, 0.6, 1e-9, "s h")

  // sw: right (0.7) and top (0.25) stay pinned.
  const sw = resizeCropRect(start, "sw", -0.1, 0.15, opts)
  approx(sw.x, 0.1, 1e-9, "sw moves left")
  approx(sw.x + sw.w, 0.7, 1e-9, "sw pins right")
  approx(sw.y, 0.25, 1e-9, "sw pins top")
  approx(sw.h, 0.55, 1e-9, "sw h")

  // w: right pinned, vertical edges untouched.
  const w = resizeCropRect(start, "w", 0.1, -0.3, opts)
  approx(w.x, 0.3, 1e-9, "w moves left")
  approx(w.x + w.w, 0.7, 1e-9, "w pins right")
  approx(w.y, 0.25, 1e-9, "w leaves y")
  approx(w.h, 0.4, 1e-9, "w leaves h")

  // Dragging past opposite edge stops cleanly at >= 16px without inverting or moving anchor.
  const collapsedNW = resizeCropRect(start, "nw", 2.0, 2.0, opts)
  approx(collapsedNW.x + collapsedNW.w, 0.7, 1e-9, "collapsed nw keeps right anchor")
  approx(collapsedNW.y + collapsedNW.h, 0.65, 1e-9, "collapsed nw keeps bottom anchor")
  const pxNW = cropPixels(collapsedNW, 1000, 800)
  assert.ok(pxNW.pxW >= 16 && pxNW.pxH >= 16, `collapsed nw stays >=16px: ${JSON.stringify(pxNW)}`)

  // Dragging far outside image clamps to [0, 1] while keeping anchor pinned.
  const outerSE = resizeCropRect(start, "se", 5.0, 5.0, opts)
  approx(outerSE.x, 0.2, 1e-9, "outer se keeps left anchor")
  approx(outerSE.y, 0.25, 1e-9, "outer se keeps top anchor")
  approx(outerSE.x + outerSE.w, 1, 1e-9, "outer se stops at 1")
  approx(outerSE.y + outerSE.h, 1, 1e-9, "outer se stops at 1")
})

test("aspect-ratio locking preserves exact pixel aspect ratio on non-square landscape (1920x1080) and portrait (1080x1920) images", async () => {
  const { aspectRatioForPreset, fitCropToAspect, resizeCropRect, IDENTITY_CROP, cropPixels } = await loadTs("canvas/cropMath.ts")

  const sources = [
    { label: "landscape 1920x1080", srcW: 1920, srcH: 1080 },
    { label: "portrait 1080x1920", srcW: 1080, srcH: 1920 },
  ]
  const presets = ["original", "1:1", "4:3", "3:4", "16:9", "9:16"]

  for (const { label, srcW, srcH } of sources) {
    for (const preset of presets) {
      const targetAspect = aspectRatioForPreset(preset, srcW, srcH)
      assert.ok(targetAspect && targetAspect > 0, `${label} ${preset} resolves aspect`)

      const fitted = fitCropToAspect(IDENTITY_CROP, targetAspect, srcW, srcH)
      assertInBounds(fitted, `${label} ${preset} fit`)
      const fittedPixelAspect = (fitted.w * srcW) / (fitted.h * srcH)
      approx(fittedPixelAspect, targetAspect, 1e-6, `${label} ${preset} fitted pixel aspect`)
      // Centered on identity image.
      approx(fitted.x + fitted.w / 2, 0.5, 1e-6, `${label} ${preset} centered x`)
      approx(fitted.y + fitted.h / 2, 0.5, 1e-6, `${label} ${preset} centered y`)

      // Test shrinking then growing from a centered interior rect across ALL 8 handles.
      const interior = fitCropToAspect({ x: 0.2, y: 0.2, w: 0.6, h: 0.6 }, targetAspect, srcW, srcH)
      const left = interior.x
      const right = interior.x + interior.w
      const top = interior.y
      const bottom = interior.y + interior.h

      for (const handle of ["nw", "n", "ne", "e", "se", "s", "sw", "w"]) {
        // Zero delta: zero jump!
        const still = resizeCropRect(interior, handle, 0, 0, { srcW, srcH, targetAspect })
        approx(still.x, interior.x, 1e-6, `${label} ${preset} ${handle} zero-delta x`)
        approx(still.y, interior.y, 1e-6, `${label} ${preset} ${handle} zero-delta y`)
        approx(still.w, interior.w, 1e-6, `${label} ${preset} ${handle} zero-delta w`)
        approx(still.h, interior.h, 1e-6, `${label} ${preset} ${handle} zero-delta h`)

        // Moderate drag inward and outward.
        for (const [dx, dy] of [
          [0.08, 0.08],
          [-0.08, -0.08],
          [0.12, -0.06],
          [-0.06, 0.12],
          [2.0, 2.0],
          [-2.0, -2.0],
        ]) {
          const next = resizeCropRect(interior, handle, dx, dy, { srcW, srcH, targetAspect })
          assertInBounds(next, `${label} ${preset} ${handle} (${dx},${dy})`)
          const pxAspect = (next.w * srcW) / (next.h * srcH)
          approx(pxAspect, targetAspect, 1e-5, `${label} ${preset} ${handle} (${dx},${dy}) pixel aspect`)

          const px = cropPixels(next, srcW, srcH)
          assert.ok(px.pxW >= 16 && px.pxH >= 16, `${label} ${preset} ${handle} >= 16px: ${JSON.stringify(px)}`)

          // Verify opposite corner / edge anchor stayed strictly pinned.
          if (handle === "nw") {
            approx(next.x + next.w, right, 1e-6, `${label} ${preset} nw pins right`)
            approx(next.y + next.h, bottom, 1e-6, `${label} ${preset} nw pins bottom`)
          } else if (handle === "ne") {
            approx(next.x, left, 1e-6, `${label} ${preset} ne pins left`)
            approx(next.y + next.h, bottom, 1e-6, `${label} ${preset} ne pins bottom`)
          } else if (handle === "se") {
            approx(next.x, left, 1e-6, `${label} ${preset} se pins left`)
            approx(next.y, top, 1e-6, `${label} ${preset} se pins top`)
          } else if (handle === "sw") {
            approx(next.x + next.w, right, 1e-6, `${label} ${preset} sw pins right`)
            approx(next.y, top, 1e-6, `${label} ${preset} sw pins top`)
          } else if (handle === "n") {
            approx(next.y + next.h, bottom, 1e-6, `${label} ${preset} n pins bottom`)
          } else if (handle === "s") {
            approx(next.y, top, 1e-6, `${label} ${preset} s pins top`)
          } else if (handle === "w") {
            approx(next.x + next.w, right, 1e-6, `${label} ${preset} w pins right`)
          } else if (handle === "e") {
            approx(next.x, left, 1e-6, `${label} ${preset} e pins left`)
          }
        }
      }
    }
  }

  // Spot check exact numbers: 1920x1080 cropped to 1:1 from full frame -> 1080x1080 centered at x=420.
  const squareFromHd = fitCropToAspect(IDENTITY_CROP, 1, 1920, 1080)
  assert.deepEqual(cropPixels(squareFromHd, 1920, 1080), { pxX: 420, pxY: 0, pxW: 1080, pxH: 1080 })

  // Spot check exact numbers: 1080x1920 cropped to 16:9 from full frame -> 1080x608 centered vertically.
  const wideFromVertical = fitCropToAspect(IDENTITY_CROP, 16 / 9, 1080, 1920)
  const pxWide = cropPixels(wideFromVertical, 1080, 1920)
  assert.equal(pxWide.pxX, 0)
  assert.equal(pxWide.pxW, 1080)
  assert.equal(pxWide.pxH, 608)
  assert.equal(pxWide.pxY, 656)
})

test("cropPixels rounds cleanly and never exceeds source dimensions; isIdentityCrop checks tolerance", async () => {
  const { cropPixels, isIdentityCrop, IDENTITY_CROP } = await loadTs("canvas/cropMath.ts")

  assert.deepEqual(cropPixels(IDENTITY_CROP, 1408, 1056), { pxX: 0, pxY: 0, pxW: 1408, pxH: 1056 })
  assert.deepEqual(cropPixels({ x: 0.25, y: 0.5, w: 0.5, h: 0.25 }, 1920, 1080), {
    pxX: 480,
    pxY: 540,
    pxW: 960,
    pxH: 270,
  })
  // Odd dimensions at right/bottom edge never overflow srcW/srcH.
  const odd = cropPixels({ x: 0.5, y: 0.5, w: 0.5, h: 0.5 }, 101, 101)
  assert.ok(odd.pxX + odd.pxW <= 101, "odd x+w <= 101")
  assert.ok(odd.pxY + odd.pxH <= 101, "odd y+h <= 101")
  assert.deepEqual(cropPixels(IDENTITY_CROP, 0, 0), { pxX: 0, pxY: 0, pxW: 0, pxH: 0 })

  assert.equal(isIdentityCrop(IDENTITY_CROP), true)
  assert.equal(isIdentityCrop({ x: 0.00001, y: 0, w: 0.99999, h: 1 }), true)
  assert.equal(isIdentityCrop({ x: 0.01, y: 0, w: 0.99, h: 1 }), false)
  assert.equal(isIdentityCrop({ x: 0, y: 0, w: 0.999, h: 1 }), false)
  assert.equal(isIdentityCrop({ x: 0, y: 0.002, w: 1, h: 0.998 }), false)
})

test("Client.cropAsset posts exact normalized JSON contract to /v1/projects/{id}/assets/{name}/crop", async () => {
  const { Client } = await loadTs("api/client.ts")
  const calls = []
  const transport = {
    channel: false,
    retireProject() {},
    allowProject() {},
    save() {},
    async fetch(url, init) {
      calls.push({ url, init })
      return new Response(JSON.stringify({ version: 3, width: 1080, height: 1080, sha256: "deadbeef" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    },
  }
  const client = new Client(transport, { signedOut() {}, attempt() {} })
  const res = await client.cropAsset("proj/1", "hero image", { version: 2, x: 0.21875, y: 0, w: 0.5625, h: 1 })

  assert.equal(calls.length, 1)
  assert.equal(calls[0].url, "/v1/projects/proj%2F1/assets/hero%20image/crop")
  assert.equal(calls[0].init.method, "POST")
  assert.deepEqual(JSON.parse(calls[0].init.body), { version: 2, x: 0.21875, y: 0, w: 0.5625, h: 1 })
  assert.deepEqual(res, { version: 3, width: 1080, height: 1080, sha256: "deadbeef" })
})

test("Focus crop overlay wiring preserves Focus invariants and CSS brace balance", () => {
  const cardTsx = fs.readFileSync(path.join(appDir, "src/canvas/Card.tsx"), "utf8")
  const frameTsx = fs.readFileSync(path.join(appDir, "src/canvas/FocusFrame.tsx"), "utf8")
  const viewportTsx = fs.readFileSync(path.join(appDir, "src/canvas/FocusedViewport.tsx"), "utf8")
  const overlayTsx = fs.readFileSync(path.join(appDir, "src/canvas/CropOverlay.tsx"), "utf8")
  const overlayCss = fs.readFileSync(path.join(appDir, "src/canvas/CropOverlay.css"), "utf8")
  const iconTsx = fs.readFileSync(path.join(appDir, "src/ui/Icon.tsx"), "utf8")

  // Crop icon registered in Icon.tsx.
  assert.ok(iconTsx.includes("crop:"), "Icon.tsx defines crop stroke icon")

  // FocusActions allows Crop for raw imported images (no tool) and generated takes alike.
  assert.ok(cardTsx.includes("if (!hasTool && !canCrop && !attachedTo) return null"), "FocusActions renders for raw images when canCrop")
  assert.ok(cardTsx.includes('className={`tb focus-crop ${cropping ? "on" : ""}`}'), "FocusActions renders Crop toggle button")
  assert.ok(cardTsx.includes("cropping={cropping}"), "Card passes cropping flag to FocusFrame")
  assert.ok(cardTsx.includes("{cropping && canCrop && shown?.width && shown?.height && ("), "CropOverlay only mounts while cropping")

  // FocusFrame keeps default non-cropping behavior untouched and disables zoom while cropping.
  assert.ok(frameTsx.includes("cropping = false"), "FocusFrame defaults cropping to false")
  assert.ok(frameTsx.includes("const zoomable = fitted && zooms && !cropping"), "FocusFrame disables zoom/pan while cropping")
  assert.ok(frameTsx.includes("{cropping && <div ref={setCropBar} className=\"focus-crop-bar canvas-control\" />}"), "FocusFrame only renders crop bar slot when cropping")

  // FocusedViewport OWN includes crop overlay and toolbar so drags/clicks never close Focus.
  const ownLine = viewportTsx.match(/const OWN = "([^"]+)"/)?.[1] ?? ""
  assert.ok(ownLine.includes(".crop-overlay"), "OWN includes .crop-overlay")
  assert.ok(ownLine.includes(".crop-toolbar"), "OWN includes .crop-toolbar")
  assert.ok(ownLine.includes(".focus-crop-bar"), "OWN includes .focus-crop-bar")
  assert.ok(ownLine.includes(".focus-actions"), "OWN still includes .focus-actions")
  assert.ok(ownLine.includes(".segments"), "OWN still includes .segments")

  // CropOverlay captures Escape without exiting Focus, applies on Enter, and refreshes version via store.pickTake + readAgain.
  assert.ok(overlayTsx.includes('event.key === "Escape"'), "CropOverlay handles Escape")
  assert.ok(overlayTsx.includes('event.key === "Enter"'), "CropOverlay handles Enter")
  assert.ok(overlayTsx.includes("store.pickTake(resolvedAfter, res.version)"), "CropOverlay selects newly cropped version")
  assert.ok(overlayTsx.includes("store.readAgain([store.servedName(resolvedAfter)])"), "CropOverlay refreshes asset versions")
  assert.ok(overlayTsx.includes("Cropping…"), "CropOverlay shows Cropping… in-flight state")

  // Verify CSS brace balance.
  let depth = 0
  for (const ch of overlayCss) {
    if (ch === "{") depth++
    else if (ch === "}") depth--
    assert.ok(depth >= 0, "CropOverlay.css brace depth never goes negative")
  }
  assert.equal(depth, 0, "CropOverlay.css braces are balanced")

  // Dual-Box Outpaint wiring checks across CropOverlay, FocusFrame, Card, and controls.
  assert.ok(overlayTsx.includes("Apply Outpaint Frame"), "CropOverlay switches CTA to Apply Outpaint Frame")
  assert.ok(overlayTsx.includes("crop-outpaint-region"), "CropOverlay renders outpaint margin strips")
  assert.ok(overlayTsx.includes("crop-source-outline"), "CropOverlay renders Box 1 reference outline")
  assert.ok(overlayTsx.includes("setCropStage"), "CropOverlay syncs Box 1 stage transform with FocusFrame")
  assert.ok(frameTsx.includes("setCropStage"), "FocusFrame exposes setCropStage on FocusLayer")
  assert.ok(cardTsx.includes("editTargetImage(name)"), "Card resolves <edit:name> target image for Dual-Box framing")
  assert.ok(cardTsx.includes("edit_frame"), "Card persists edit_frame onto the card")
})

test("Dual-Box outpaint predicates, clamping, parsing, and pixel readout handle outpaint and combined crop+outpaint", async () => {
  const {
    IDENTITY_CROP,
    isOutpaintRect,
    isPureCropRect,
    framePixelAspect,
    framePixels,
    parseEditFrame,
    clampEditFrame,
    moveEditFrame,
  } = await loadTs("canvas/cropMath.ts")

  assert.equal(isOutpaintRect(IDENTITY_CROP), false)
  assert.equal(isPureCropRect(IDENTITY_CROP), false)

  const pureCrop = { x: 0.1, y: 0.2, w: 0.5, h: 0.5 }
  assert.equal(isOutpaintRect(pureCrop), false)
  assert.equal(isPureCropRect(pureCrop), true)

  const outpaintWide = { x: -0.5, y: 0, w: 2.0, h: 1.0 }
  assert.equal(isOutpaintRect(outpaintWide), true)
  assert.equal(isPureCropRect(outpaintWide), false)
  approx(framePixelAspect(outpaintWide, 768, 1024), 1.5, 1e-9, "3:4 widened 2x -> 3:2")
  assert.deepEqual(framePixels(outpaintWide, 768, 1024), { pxX: -384, pxY: 0, pxW: 1536, pxH: 1024 })

  // Pure crop delegates cleanly to bounded cropPixels.
  assert.deepEqual(framePixels(pureCrop, 1000, 800), { pxX: 100, pxY: 160, pxW: 500, pxH: 400 })

  // clampEditFrame preserves positive overlap with Box 1 and respects maxSpan.
  const farRight = clampEditFrame({ x: 3.0, y: 0.0, w: 1.0, h: 1.0 }, 0.01, 4)
  assert.ok(farRight.x < 1 && farRight.x + farRight.w > 1, "farRight keeps positive overlap with Box 1")
  const huge = clampEditFrame({ x: -5, y: -5, w: 10, h: 10 }, 0.01, 4)
  approx(huge.w, 4, 1e-9, "maxSpan caps w")
  approx(huge.h, 4, 1e-9, "maxSpan caps h")
  assert.deepEqual(clampEditFrame({ x: Number.NaN, y: 0, w: 1, h: 1 }), IDENTITY_CROP)

  // moveEditFrame preserves exact size while keeping positive overlap with Box 1.
  const moved = moveEditFrame(outpaintWide, 0.25, -0.25)
  approx(moved.x, -0.25, 1e-9, "moved x")
  approx(moved.y, -0.25, 1e-9, "moved y")
  approx(moved.w, 2.0, 1e-9, "moved w unchanged")
  approx(moved.h, 1.0, 1e-9, "moved h unchanged")

  const clampedMove = moveEditFrame(outpaintWide, 20, 20)
  assert.ok(clampedMove.x < 1 && clampedMove.y < 1, "clamped move retains Box 1 overlap")
  approx(clampedMove.w, 2.0, 1e-9, "clamped move preserves w")
  approx(clampedMove.h, 1.0, 1e-9, "clamped move preserves h")

  // parseEditFrame accepts valid frames and rejects invalid / non-overlapping payloads.
  assert.deepEqual(parseEditFrame({ x: -0.5, y: 0, w: 2, h: 1 }), { x: -0.5, y: 0, w: 2, h: 1 })
  assert.equal(parseEditFrame(null), null)
  assert.equal(parseEditFrame("invalid"), null)
  assert.equal(parseEditFrame({ x: 1.5, y: 0, w: 1, h: 1 }), null)
  assert.equal(parseEditFrame({ x: 0, y: 0, w: 0, h: 1 }), null)
  assert.equal(parseEditFrame({ x: 0, y: 0, w: 9, h: 1 }), null)
})

test("resizeCropRect with allowOutpaint supports all 8 handles outward and aspect-locked without jumping anchors", async () => {
  const { resizeCropRect, fitEditFrameToAspect, isOutpaintRect, IDENTITY_CROP, framePixelAspect } =
    await loadTs("canvas/cropMath.ts")

  // Freeform outward expansion from identity on every handle.
  const opts = { srcW: 768, srcH: 1024, targetAspect: null, allowOutpaint: true }
  const expRight = resizeCropRect(IDENTITY_CROP, "e", 0.5, 0, opts)
  assert.equal(isOutpaintRect(expRight), true)
  approx(expRight.x, 0, 1e-9, "e pins left at 0")
  approx(expRight.w, 1.5, 1e-9, "e expands right to 1.5")

  const expLeft = resizeCropRect(IDENTITY_CROP, "w", -0.5, 0, opts)
  approx(expLeft.x, -0.5, 1e-9, "w expands left to -0.5")
  approx(expLeft.x + expLeft.w, 1, 1e-9, "w pins right at 1")

  const expTop = resizeCropRect(IDENTITY_CROP, "n", 0, -0.4, opts)
  approx(expTop.y, -0.4, 1e-9, "n expands top to -0.4")
  approx(expTop.y + expTop.h, 1, 1e-9, "n pins bottom at 1")

  const expBottom = resizeCropRect(IDENTITY_CROP, "s", 0, 0.6, opts)
  approx(expBottom.y, 0, 1e-9, "s pins top at 0")
  approx(expBottom.h, 1.6, 1e-9, "s expands bottom to 1.6")

  const expSE = resizeCropRect(IDENTITY_CROP, "se", 0.5, 0.25, opts)
  approx(expSE.x, 0, 1e-9, "se pins left")
  approx(expSE.y, 0, 1e-9, "se pins top")
  approx(expSE.w, 1.5, 1e-9, "se widens")
  approx(expSE.h, 1.25, 1e-9, "se tallens")

  // fitEditFrameToAspect in outpaint mode converts 3:4 portrait -> 16:9 containing full Box 1.
  const out16x9 = fitEditFrameToAspect(IDENTITY_CROP, 16 / 9, 768, 1024, "outpaint")
  assert.equal(isOutpaintRect(out16x9), true)
  approx(framePixelAspect(out16x9, 768, 1024), 16 / 9, 1e-6, "outpaint 3:4 -> 16:9 aspect")
  approx(out16x9.y, 0, 1e-6, "outpaint 3:4 -> 16:9 keeps full vertical height")
  approx(out16x9.h, 1, 1e-6, "outpaint 3:4 -> 16:9 h == 1")
  assert.ok(out16x9.x < 0 && out16x9.x + out16x9.w > 1, "expands symmetrically left & right")

  // Aspect-locked outpaint resize on all 8 handles preserves pixel aspect and opposite anchor.
  const lockedOpts = { srcW: 768, srcH: 1024, targetAspect: 16 / 9, allowOutpaint: true }
  const left = out16x9.x
  const right = out16x9.x + out16x9.w
  const top = out16x9.y
  const bottom = out16x9.y + out16x9.h
  for (const handle of ["nw", "n", "ne", "e", "se", "s", "sw", "w"]) {
    const next = resizeCropRect(out16x9, handle, 0.2, 0.2, lockedOpts)
    approx(framePixelAspect(next, 768, 1024), 16 / 9, 1e-5, `outpaint locked ${handle} aspect`)
    const ox = Math.min(next.x + next.w, 1) - Math.max(next.x, 0)
    const oy = Math.min(next.y + next.h, 1) - Math.max(next.y, 0)
    assert.ok(ox > 0.01 && oy > 0.01, `outpaint locked ${handle} keeps positive Box 1 overlap`)
    if (handle === "se") {
      approx(next.x, left, 1e-6, "se pins left")
      approx(next.y, top, 1e-6, "se pins top")
    } else if (handle === "nw") {
      approx(next.x + next.w, right, 1e-6, "nw pins right")
      approx(next.y + next.h, bottom, 1e-6, "nw pins bottom")
    }
  }
})

test("Dual-Box viewport transform, crop scrims, and outpaint strips partition Box 1 and Box 2 without overlap", async () => {
  const {
    IDENTITY_CROP,
    computeDualBoxViewport,
    toStageRect,
    computeCropScrims,
    computeOutpaintStrips,
  } = await loadTs("canvas/cropMath.ts")

  // Pure crop with pad=0 keeps identity viewport (scale=1, tx=0, ty=0).
  const vpPure = computeDualBoxViewport({ x: 0.1, y: 0.2, w: 0.5, h: 0.5 }, 0)
  approx(vpPure.scale, 1, 1e-9, "pure crop scale")
  approx(vpPure.tx, 0, 1e-9, "pure crop tx")
  approx(vpPure.ty, 0, 1e-9, "pure crop ty")

  // Outpaint 2x right with pad=0 shrinks uniformly to 0.5 and fits [0..2] inside [0..1].
  const rectRight = { x: 0, y: 0, w: 2, h: 1 }
  const vpRight = computeDualBoxViewport(rectRight, 0)
  approx(vpRight.scale, 0.5, 1e-9, "2x wide scale")
  const box1Stage = toStageRect(IDENTITY_CROP, vpRight)
  const box2Stage = toStageRect(rectRight, vpRight)
  approx(box1Stage.x, 0, 1e-9, "box1 left")
  approx(box1Stage.w, 0.5, 1e-9, "box1 width")
  approx(box1Stage.h, 0.5, 1e-9, "box1 height stays uniform (zero stretch)")
  approx(box2Stage.x, 0, 1e-9, "box2 left")
  approx(box2Stage.w, 1, 1e-9, "box2 fills stage width")

  // Combined crop + outpaint (crop top & bottom, outpaint left & right): exact area conservation.
  const combined = { x: -0.5, y: 0.1, w: 2.0, h: 0.8 }
  const scrims = computeCropScrims(combined)
  const strips = computeOutpaintStrips(combined)
  const scrimArea = scrims.reduce((sum, r) => sum + r.w * r.h, 0)
  const stripArea = strips.reduce((sum, r) => sum + r.w * r.h, 0)
  // Box 1 area = 1.0, overlap area = 1.0 * 0.8 = 0.8 -> scrim area must be 0.2.
  approx(scrimArea, 0.2, 1e-9, "scrim area == Box 1 \\ Box 2")
  // Box 2 area = 2.0 * 0.8 = 1.6, overlap area = 0.8 -> outpaint strip area must be 0.8.
  approx(stripArea, 0.8, 1e-9, "outpaint strip area == Box 2 \\ Box 1")

  // Full outpaint on all 4 sides: zero crop scrims, exact strip area == (2*2 - 1*1) = 3.0.
  const allSides = { x: -0.5, y: -0.5, w: 2.0, h: 2.0 }
  assert.equal(computeCropScrims(allSides).length, 0)
  const allStripArea = computeOutpaintStrips(allSides).reduce((sum, r) => sum + r.w * r.h, 0)
  approx(allStripArea, 3.0, 1e-9, "all-sides outpaint strip area == 3.0")
})

test("Edit-mode Box 1 move inside larger Box 2, symmetric 1:1->16:9 / 9:16 / 2x expand, and center snap", async () => {
  const {
    IDENTITY_CROP,
    anchoredMoveViewport,
    computeDualBoxViewport,
    expandEditFrameScale,
    fitEditFrameToAspect,
    framePixelAspect,
    isEditFrameCentered,
    moveSourceInEditFrame,
    outpaintMarginPixels,
    snapSourceMoveInEditFrame,
    toStageRect,
  } = await loadTs("canvas/cropMath.ts")

  // 1. Symmetric aspect-ratio expansion: 1:1 (1024x1024) -> 16:9 expands evenly left & right.
  const sqToWide = fitEditFrameToAspect(IDENTITY_CROP, 16 / 9, 1024, 1024, "outpaint")
  approx(framePixelAspect(sqToWide, 1024, 1024), 16 / 9, 1e-6, "1:1 -> 16:9 aspect")
  approx(sqToWide.y, 0, 1e-6, "1:1 -> 16:9 preserves full height")
  approx(sqToWide.h, 1, 1e-6, "1:1 -> 16:9 h == 1")
  approx(sqToWide.x, -(16 / 9 - 1) / 2, 1e-6, "1:1 -> 16:9 symmetric left margin")
  approx(sqToWide.x + sqToWide.w, 1 + (16 / 9 - 1) / 2, 1e-6, "1:1 -> 16:9 symmetric right margin")
  assert.deepEqual(isEditFrameCentered(sqToWide), { centerX: true, centerY: true })

  // 2. Symmetric aspect-ratio expansion: 1:1 -> 9:16 expands evenly top & bottom.
  const sqToTall = fitEditFrameToAspect(IDENTITY_CROP, 9 / 16, 1024, 1024, "outpaint")
  approx(framePixelAspect(sqToTall, 1024, 1024), 9 / 16, 1e-6, "1:1 -> 9:16 aspect")
  approx(sqToTall.x, 0, 1e-6, "1:1 -> 9:16 preserves full width")
  approx(sqToTall.w, 1, 1e-6, "1:1 -> 9:16 w == 1")
  approx(sqToTall.y, -(16 / 9 - 1) / 2, 1e-6, "1:1 -> 9:16 symmetric top margin")
  approx(sqToTall.y + sqToTall.h, 1 + (16 / 9 - 1) / 2, 1e-6, "1:1 -> 9:16 symmetric bottom margin")
  assert.deepEqual(isEditFrameCentered(sqToTall), { centerX: true, centerY: true })

  // Switching from an off-center crop to outpaint never clips Box 1 edges.
  const offCenterCrop = { x: 0.05, y: 0.05, w: 0.4, h: 0.4 }
  const expandedFromCrop = fitEditFrameToAspect(offCenterCrop, 16 / 9, 1024, 1024, "outpaint")
  assert.ok(expandedFromCrop.x <= 0 && expandedFromCrop.x + expandedFromCrop.w >= 1, "Box 1 horizontally contained")
  assert.ok(expandedFromCrop.y <= 0 && expandedFromCrop.y + expandedFromCrop.h >= 1, "Box 1 vertically contained")

  // 3. One-click Expand (1.5x / 2x): turning 1:1 into 2x 1:1 centered symmetrically on all 4 sides.
  const expand15 = expandEditFrameScale(IDENTITY_CROP, 1.5, 1, 1024, 1024)
  assert.deepEqual(expand15, { x: -0.25, y: -0.25, w: 1.5, h: 1.5 })
  const expand2x = expandEditFrameScale(IDENTITY_CROP, 2, 1, 1024, 1024)
  assert.deepEqual(expand2x, { x: -0.5, y: -0.5, w: 2, h: 2 })
  assert.deepEqual(outpaintMarginPixels(expand2x, 1024, 1024), {
    offsetX: 512,
    offsetY: 512,
    left: 512,
    top: 512,
    right: 512,
    bottom: 512,
    centered: true,
  })

  // Expanding 16:9 by 2x keeps exact 16:9 aspect centered on Box 1.
  const wide2x = expandEditFrameScale(sqToWide, 2, 16 / 9, 1024, 1024)
  approx(framePixelAspect(wide2x, 1024, 1024), 16 / 9, 1e-6, "2x 16:9 aspect")
  approx(wide2x.w, (16 / 9) * 2, 1e-6, "2x 16:9 width")
  approx(wide2x.h, 2, 1e-6, "2x 16:9 height")
  assert.deepEqual(isEditFrameCentered(wide2x), { centerX: true, centerY: true })

  // 4. Moving Box 1 freely inside larger Box 2 shifts edit_frame.{x, y} in the opposite direction.
  // Dragging Box 1 RIGHT (+0.5) inside 2x Box 2 places Box 1 on the right half -> edit_frame.x = -1.0.
  const movedRight = moveSourceInEditFrame(expand2x, 0.5, 0)
  approx(movedRight.x, -1.0, 1e-9, "Box 1 moved right -> edit_frame.x = -1.0")
  approx(movedRight.y, -0.5, 1e-9, "y unchanged")
  approx(movedRight.w, 2.0, 1e-9, "w unchanged")
  approx(movedRight.h, 2.0, 1e-9, "h unchanged")
  assert.deepEqual(outpaintMarginPixels(movedRight, 1024, 1024), {
    offsetX: 1024,
    offsetY: 512,
    left: 1024,
    top: 512,
    right: 0,
    bottom: 512,
    centered: false,
  })

  // Dragging Box 1 LEFT (-0.5) and UP (-0.5) places Box 1 in top-left -> edit_frame = { x: 0, y: 0, w: 2, h: 2 }.
  const movedTopLeft = moveSourceInEditFrame(expand2x, -0.5, -0.5)
  approx(movedTopLeft.x, 0, 1e-9, "Box 1 at top-left -> x = 0")
  approx(movedTopLeft.y, 0, 1e-9, "Box 1 at top-left -> y = 0")

  // Extreme drag still preserves strictly positive overlap with Box 1.
  const extreme = moveSourceInEditFrame(expand2x, 50, -50, 0.01, 4)
  const ox = Math.min(extreme.x + extreme.w, 1) - Math.max(extreme.x, 0)
  const oy = Math.min(extreme.y + extreme.h, 1) - Math.max(extreme.y, 0)
  assert.ok(ox > 0.01 && oy > 0.01, "moveSourceInEditFrame retains positive Box 1 overlap")

  // 5. Center-snap and flush-edge snap work accurately.
  const nearCenter = snapSourceMoveInEditFrame({ x: -0.492, y: -0.506, w: 2, h: 2 }, 0.02, 0.02)
  assert.equal(nearCenter.centerX, true)
  assert.equal(nearCenter.centerY, true)
  approx(nearCenter.rect.x, -0.5, 1e-9, "snapped x to dead-center")
  approx(nearCenter.rect.y, -0.5, 1e-9, "snapped y to dead-center")

  const nearLeftEdge = snapSourceMoveInEditFrame({ x: 0.008, y: -0.992, w: 2, h: 2 }, 0.02, 0.02)
  assert.equal(nearLeftEdge.edgeX, true)
  assert.equal(nearLeftEdge.edgeY, true)
  approx(nearLeftEdge.rect.x, 0, 1e-9, "snapped x flush to left edge")
  approx(nearLeftEdge.rect.y, -1, 1e-9, "snapped y flush to bottom edge")

  // 6. anchoredMoveViewport keeps Box 2 stationary on screen while Box 1 moves under pointer.
  const vpStart = computeDualBoxViewport(expand2x, 0.08)
  const vpNext = anchoredMoveViewport(vpStart, expand2x, movedRight)
  const box2Before = toStageRect(expand2x, vpStart)
  const box2After = toStageRect(movedRight, vpNext)
  const box1Before = toStageRect(IDENTITY_CROP, vpStart)
  const box1After = toStageRect(IDENTITY_CROP, vpNext)
  approx(box2After.x, box2Before.x, 1e-9, "Box 2 stays pinned in X during move-source drag")
  approx(box2After.y, box2Before.y, 1e-9, "Box 2 stays pinned in Y during move-source drag")
  approx(box1After.x - box1Before.x, 0.5 * vpStart.scale, 1e-9, "Box 1 visually shifts right by +0.5 * scale")
})
