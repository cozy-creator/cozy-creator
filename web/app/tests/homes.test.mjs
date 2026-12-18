import assert from "node:assert/strict"
import { existsSync, readFileSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

import ts from "typescript"

registerHooks({
  resolve(specifier, context, nextResolve) {
    if ((specifier.startsWith("./") || specifier.startsWith("../")) && context.parentURL?.startsWith("file:")) {
      const baseDir = dirname(fileURLToPath(context.parentURL))
      for (const candidate of [
        resolve(baseDir, `${specifier}.ts`),
        resolve(baseDir, `${specifier}.tsx`),
        resolve(baseDir, specifier, "index.ts"),
      ]) {
        if (existsSync(candidate)) {
          return { url: pathToFileURL(candidate).href, shortCircuit: true }
        }
      }
    }
    return nextResolve(specifier, context)
  },
  load(url, context, nextLoad) {
    if (url.endsWith(".ts") || url.endsWith(".tsx")) {
      const raw = readFileSync(fileURLToPath(url), "utf8")
      const { outputText } = ts.transpileModule(raw, {
        fileName: fileURLToPath(url),
        compilerOptions: {
          module: ts.ModuleKind.ESNext,
          target: ts.ScriptTarget.ES2022,
          jsx: ts.JsxEmit.ReactJSX,
        },
      })
      return { format: "module", source: outputText, shortCircuit: true }
    }
    return nextLoad(url, context)
  },
})

const { homesFor, tile, GAP_X, GAP_Y } = await import("../src/canvas/homes.ts")

const STD = { w: 240, h: 320 }

function assertNoOverlaps(boxes, minGapX = 0, minGapY = 0) {
  for (let i = 0; i < boxes.length; i++) {
    for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i]
      const b = boxes[j]
      const overlapX = a.x < b.x + b.w + minGapX - 1e-6 && b.x < a.x + a.w + minGapX - 1e-6
      const overlapY = a.y < b.y + b.h + minGapY - 1e-6 && b.y < a.y + a.h + minGapY - 1e-6
      assert.equal(
        overlapX && overlapY,
        false,
        `boxes ${i} (${JSON.stringify(a)}) and ${j} (${JSON.stringify(b)}) overlap`,
      )
    }
  }
}

function gridMetrics(boxes) {
  const xs = new Set(boxes.map((b) => Math.round(b.x)))
  const ys = new Set(boxes.map((b) => Math.round(b.y)))
  const left = Math.min(...boxes.map((b) => b.x))
  const top = Math.min(...boxes.map((b) => b.y))
  const right = Math.max(...boxes.map((b) => b.x + b.w))
  const bottom = Math.max(...boxes.map((b) => b.y + b.h))
  const w = right - left
  const h = bottom - top
  return { cols: xs.size, rows: ys.size, w, h, aspect: w / h }
}

describe("canvas 2D grid placement (homes.ts)", () => {
  describe("batch placement on empty canvas", () => {
    for (const [count, minCols, minRows] of [
      [1, 1, 1],
      [4, 2, 2],
      [6, 3, 2],
      [9, 3, 2],
      [12, 4, 2],
      [16, 4, 3],
      [30, 6, 3],
    ]) {
      it(`tiles ${count} uniform nodes into a balanced multi-column 2D grid`, () => {
        const names = Array.from({ length: count }, (_, i) => `node_${i + 1}`)
        const homes = homesFor(names, new Map(), () => STD, () => [])
        assert.equal(homes.size, count)
        const boxes = names.map((n) => {
          const c = homes.get(n)
          return { x: c.x, y: c.y, w: c.w ?? STD.w, h: STD.h }
        })
        assertNoOverlaps(boxes, GAP_X, GAP_Y)
        const m = gridMetrics(boxes)
        assert.ok(m.cols >= minCols, `N=${count}: expected >= ${minCols} cols, got ${m.cols} (${JSON.stringify(m)})`)
        assert.ok(m.rows >= minRows, `N=${count}: expected >= ${minRows} rows, got ${m.rows} (${JSON.stringify(m)})`)
        if (count >= 6) {
          assert.ok(
            m.aspect >= 1.0 && m.aspect <= 2.8,
            `N=${count}: expected balanced aspect ratio near 16:9, got ${m.aspect.toFixed(2)}`,
          )
        }
      })
    }

    it("handles mixed card widths and heights in reading order with zero overlaps", () => {
      const sizes = new Map()
      const names = Array.from({ length: 30 }, (_, i) => {
        const name = `item_${i + 1}`
        const kind = i % 5
        sizes.set(
          name,
          kind === 0
            ? { w: 240, h: 300 }
            : kind === 1
              ? { w: 360, h: 260 }
              : kind === 2
                ? { w: 240, h: 200 }
                : kind === 3
                  ? { w: 240, h: 120 }
                  : { w: 240, h: 380 },
        )
        return name
      })
      const homes = homesFor(names, new Map(), (n) => sizes.get(n), () => [])
      const boxes = names.map((n) => ({ ...homes.get(n), h: sizes.get(n).h }))
      assertNoOverlaps(boxes, GAP_X, GAP_Y)
      const m = gridMetrics(boxes)
      assert.ok(m.cols >= 6, `expected >= 6 cols for 30 mixed nodes, got ${m.cols}`)
      assert.ok(m.rows >= 3, `expected >= 3 rows for 30 mixed nodes, got ${m.rows}`)
      // Reading order preserved row by row: y never decreases, and within a row x strictly increases.
      for (let i = 1; i < boxes.length; i++) {
        const prev = boxes[i - 1]
        const cur = boxes[i]
        assert.ok(
          cur.y > prev.y || (cur.y === prev.y && cur.x > prev.x),
          `reading order broken at index ${i}: prev=${JSON.stringify(prev)}, cur=${JSON.stringify(cur)}`,
        )
      }
    })
  })

  describe("sequential one-by-one programmatic placement", () => {
    for (const [count, minCols, minRows] of [
      [4, 3, 2],
      [6, 3, 2],
      [9, 4, 2],
      [12, 4, 3],
      [16, 5, 3],
    ]) {
      it(`expands ${count} sequential nodes (no viewport) into a dense balanced 2D grid without hollow holes`, () => {
        const placed = new Map()
        for (let i = 0; i < count; i++) {
          const name = `seq_${i + 1}`
          const homes = homesFor([name], placed, () => STD, () => [])
          const card = homes.get(name)
          assert.ok(card, `missing home for ${name}`)
          placed.set(name, { x: card.x, y: card.y, w: card.w ?? STD.w, h: STD.h })
        }
        const boxes = [...placed.values()]
        assertNoOverlaps(boxes, GAP_X, GAP_Y)
        const m = gridMetrics(boxes)
        assert.ok(m.cols >= minCols, `N=${count}: expected >= ${minCols} cols, got ${m.cols}`)
        assert.ok(m.rows >= minRows, `N=${count}: expected >= ${minRows} rows, got ${m.rows}`)
        // Dense fill check: total bounding cells (cols * rows) must not have a hollow L-shape.
        assert.ok(
          count >= (m.cols - 1) * (m.rows - 1) + 1,
          `N=${count}: grid ${m.cols}x${m.rows} is too sparse (hollow L-shape detected)`,
        )
      })
    }

    it("expands 16 sequential nodes past a narrow/zoomed viewport instead of stacking in 1-2 columns", () => {
      // Viewport only fits 2 columns x 2 rows (simulates zoomed-in canvas while agent adds nodes).
      const on = { x: -47, y: -33, w: 620, h: 720 }
      const placed = new Map()
      for (let i = 0; i < 16; i++) {
        const name = `live_${i + 1}`
        const homes = homesFor([name], placed, () => STD, () => [], placed.size ? on : undefined)
        const card = homes.get(name)
        placed.set(name, { x: card.x, y: card.y, w: card.w ?? STD.w, h: STD.h })
      }
      const boxes = [...placed.values()]
      assertNoOverlaps(boxes, GAP_X, GAP_Y)
      const m = gridMetrics(boxes)
      assert.ok(m.cols >= 5, `expected >= 5 columns across 16 nodes with narrow viewport, got ${m.cols}`)
      assert.ok(m.rows >= 3, `expected >= 3 rows across 16 nodes with narrow viewport, got ${m.rows}`)
      // First two nodes should sit side-by-side on row 0 (row-major, aligned at y=0, not stacked vertically).
      assert.equal(boxes[0].y, 0)
      assert.equal(boxes[1].y, 0)
      assert.ok(boxes[1].x > boxes[0].x, "second node placed to the right of first node")
    })

    it("keeps sequential nodes aligned to hero's grid when camera centers hero inside a larger viewport", () => {
      // Mirrors live fitOnce() centering a single hero card at (0, 0) inside a 1440x900 viewport.
      const on = { x: -445, y: -289, w: 1150, h: 800 }
      const placed = new Map()
      for (let i = 0; i < 12; i++) {
        const name = i === 0 ? "hero" : `shot_${i}`
        const card = homesFor([name], placed, () => ({ w: 240, h: 210 }), () => [], placed.size ? on : undefined).get(name)
        placed.set(name, { x: card.x, y: card.y, w: 240, h: 210 })
      }
      const boxes = [...placed.values()]
      assertNoOverlaps(boxes, GAP_X, GAP_Y)
      const m = gridMetrics(boxes)
      assert.equal(m.cols, 4, `expected crisp 4-column grid, got ${m.cols}`)
      assert.equal(m.rows, 3, `expected crisp 3-row grid, got ${m.rows}`)
      assert.ok(
        boxes.every((b) => b.x >= 0 && b.y >= 0),
        "sequential nodes extend hero's grid from (0,0) instead of scattering above/left to viewport edges",
      )
    })

    it("starts a new local 2D grid inside the viewport when the user panned away to empty canvas", () => {
      const placed = new Map([["old_box", { x: 0, y: 0, w: 240, h: 320 }]])
      const on = { x: 5000, y: 5000, w: 1200, h: 800 }
      const added = []
      for (let i = 1; i <= 6; i++) {
        const name = `far_${i}`
        const card = homesFor([name], placed, () => STD, () => [], on).get(name)
        const box = { x: card.x, y: card.y, w: STD.w, h: STD.h }
        placed.set(name, box)
        added.push(box)
      }
      assertNoOverlaps([...placed.values()], GAP_X, GAP_Y)
      const m = gridMetrics(added)
      assert.equal(m.cols, 3, `expected 3x2 grid in panned viewport, got ${m.cols}x${m.rows}`)
      assert.equal(m.rows, 2, `expected 3x2 grid in panned viewport, got ${m.cols}x${m.rows}`)
      assert.equal(added[0].x, 5000)
      assert.equal(added[0].y, 5000)
    })

    it("handles tall card protruding into row 1 without overlaps or premature row-0 cramming", () => {
      const placed = new Map()
      // Row 0: tall (360) and short (120) — third card must NOT cram under the short card on row 0.
      const h0 = homesFor(["a"], placed, () => ({ w: 240, h: 360 }), () => []).get("a")
      placed.set("a", { x: h0.x, y: h0.y, w: 240, h: 360 })
      const h1 = homesFor(["b"], placed, () => ({ w: 240, h: 120 }), () => []).get("b")
      placed.set("b", { x: h1.x, y: h1.y, w: 240, h: 120 })
      const h2 = homesFor(["c"], placed, () => ({ w: 240, h: 120 }), () => []).get("c")
      assert.equal(h2.y, 0, "third card expands row 0 right instead of cramming under short card")
      placed.set("c", { x: h2.x, y: h2.y, w: 240, h: 120 })

      // Fill row 1 (y = 376) across 3 columns, then expand right with a tall card (h = 460) at col 3 row 0.
      for (const name of ["d", "e", "f"]) {
        const c = homesFor([name], placed, () => ({ w: 240, h: 300 }), () => []).get(name)
        placed.set(name, { x: c.x, y: c.y, w: 240, h: 300 })
      }
      const tallCol3 = homesFor(["g"], placed, () => ({ w: 240, h: 460 }), () => []).get("g")
      placed.set("g", { x: tallCol3.x, y: tallCol3.y, w: 240, h: 460 })
      const underTall = homesFor(["h"], placed, () => ({ w: 240, h: 200 }), () => []).get("h")
      placed.set("h", { x: underTall.x, y: underTall.y, w: 240, h: 200 })

      assertNoOverlaps([...placed.values()], GAP_X, GAP_Y)
      assert.equal(underTall.x, tallCol3.x, "card tucks cleanly below protruding tall card in col 3")
      assert.equal(underTall.y, tallCol3.y + 460 + GAP_Y)
    })

    it("expands 12 alternating text (182px) and image (210px) sequential nodes into a 4-column grid without cascading", () => {
      const placed = new Map()
      for (let i = 0; i < 12; i++) {
        const name = i === 0 ? "hero" : `shot_${i}`
        const h = i === 0 || i % 2 === 1 ? 182 : 210
        const card = homesFor([name], placed, () => ({ w: 240, h }), () => []).get(name)
        placed.set(name, { x: card.x, y: card.y, w: 240, h })
      }
      const boxes = [...placed.values()]
      assertNoOverlaps(boxes, GAP_X, GAP_Y)
      const m = gridMetrics(boxes)
      assert.ok(m.cols >= 4, `expected >= 4 cols for 12 alternating mixed-height nodes, got ${m.cols}`)
      assert.ok(m.aspect >= 1.2 && m.aspect <= 2.4, `expected balanced aspect ratio, got ${m.aspect.toFixed(2)}`)
    })
  })

  describe("dependent nodes reading an upstream node", () => {
    it("batch of hero + 12 shots reading <hero> expands into a balanced 2D grid (not 2 columns)", () => {
      const names = ["hero", ...Array.from({ length: 12 }, (_, i) => `shot_${i + 1}`)]
      const homes = homesFor(names, new Map(), () => STD, (n) => (n === "hero" ? [] : ["hero"]))
      const boxes = names.map((n) => ({ ...homes.get(n), h: STD.h }))
      assertNoOverlaps(boxes, GAP_X, GAP_Y)
      const m = gridMetrics(boxes)
      assert.ok(m.cols >= 4, `expected >= 4 cols for hero + 12 shots, got ${m.cols}`)
      assert.ok(m.rows >= 2, `expected >= 2 rows for hero + 12 shots, got ${m.rows}`)
    })

    it("sequential shots reading <hero> put shot_1 right of hero and expand shot_2..shot_12 into a 2D grid", () => {
      const placed = new Map()
      const hero = homesFor(["hero"], placed, () => STD, () => []).get("hero")
      placed.set("hero", { x: hero.x, y: hero.y, w: STD.w, h: STD.h })

      for (let i = 1; i <= 12; i++) {
        const name = `shot_${i}`
        const card = homesFor([name], placed, () => STD, () => ["hero"]).get(name)
        placed.set(name, { x: card.x, y: card.y, w: STD.w, h: STD.h })
      }

      const shot1 = placed.get("shot_1")
      assert.equal(shot1.x, hero.x + STD.w + GAP_X, "first derived shot sits right of hero")
      assert.equal(shot1.y, hero.y, "first derived shot is level with hero")

      const boxes = [...placed.values()]
      assertNoOverlaps(boxes, GAP_X, GAP_Y)
      const m = gridMetrics(boxes)
      assert.ok(m.cols >= 4, `expected >= 4 cols for sequential dependent shots (never 2-col stack), got ${m.cols}`)
      assert.ok(m.rows >= 3, `expected >= 3 rows for hero + 12 sequential shots, got ${m.rows}`)
    })
  })

  describe("tile() helper for multi-file drops", () => {
    it("tiles 20 mixed-aspect pictures with 32px drop gap cleanly near 16:9", () => {
      const sizes = Array.from({ length: 20 }, (_, i) => ({
        w: 240,
        h: i % 3 === 0 ? 200 : i % 3 === 1 ? 300 : 380,
      }))
      const block = tile(sizes, { gapX: 32, gapY: 32 })
      const boxes = block.at.map((pt, i) => ({ x: pt.x, y: pt.y, ...sizes[i] }))
      assertNoOverlaps(boxes, 32, 32)
      const m = gridMetrics(boxes)
      assert.ok(m.cols >= 6 && m.cols <= 9, `expected 6..9 cols for 20 pictures, got ${m.cols}`)
      assert.ok(block.w <= 2200 && block.h <= 1600, `20-picture drop (${block.w}x${block.h}) fits upload spec room`)
    })
  })
})
