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
    if (url.endsWith(".json")) {
      const source = `export default ${readFileSync(fileURLToPath(url), "utf8")};`
      return { format: "module", source, shortCircuit: true }
    }
    if (url.endsWith(".ts") || url.endsWith(".tsx")) {
      const raw = readFileSync(fileURLToPath(url), "utf8")
      const { outputText } = ts.transpileModule(raw, {
        compilerOptions: {
          module: ts.ModuleKind.ESNext,
          target: ts.ScriptTarget.ES2022,
          jsx: ts.JsxEmit.ReactJSX,
        },
        fileName: fileURLToPath(url),
      })
      return { format: "module", source: outputText, shortCircuit: true }
    }
    return nextLoad(url, context)
  },
})

const { frameParts, frameRate, framesIn, ranged, timecode: compactTimecode } = await import("../src/canvas/ranges.ts")
const { rulerLabel, span, timecode: fullTimecode } = await import("../src/canvas/timeline/model.ts")
const { clampTrimRange, frameAtClientX } = await import("../src/canvas/timeline/trim.ts")
const { BOX_METADATA_FIELDS, PLATFORM_FIELDS } = await import("../src/canvas/platformFields.ts")
const { fromFields, heldBeyond, OWN } = await import("../src/canvas/controls.ts")
const { BOX_LEVEL_FIELDS, buildDraftFieldPatch, snapshotDraftFields } = await import("../src/canvas/draftTakes.ts")
const { buildPinSetupPatch, lookupTool, toolName } = await import("../src/canvas/autoRoute.ts")
const { projectNodeTakes } = await import("../src/canvas/takeOrder.ts")
const { indefiniteArticle } = await import("../src/canvas/text.ts")
const { EMPTY_SET, QUIET_RENDER, asNodeId } = await import("../src/canvas/state/types.ts")

describe("Audit #4 — unified video frame counts and fractional-rate labels", () => {
  it("resolves 122-frame 24 fps clips consistently without off-by-one drop", () => {
    // 122 / 24 = 5.08333...s -> 5083 ms: Math.floor lost frame 122; unified framesIn returns 122 both with and without explicit frames.
    assert.equal(framesIn({ frames: 122, fps: 24, duration_ms: 5083 }, 24), 122)
    assert.equal(framesIn({ fps: 24, duration_ms: 5083 }, 24), 122)
    assert.equal(framesIn(5083, 24), 122)
    // 121 / 24 = 5.04166...s -> 5042 ms
    assert.equal(framesIn({ frames: 121, fps: 24, duration_ms: 5042 }, 24), 121)
    assert.equal(framesIn({ duration_ms: 5042 }, 24), 121)
    // Prefers explicit frame count when source rate matches even if duration_ms is slightly skewed.
    assert.equal(framesIn({ frames: 122, fps: 24, duration_ms: 5050 }, 24), 122)
  })

  it("handles 30000/1001 fps and keeps compact vs full timecode arithmetic aligned", () => {
    const ntsc = 30000 / 1001
    assert.equal(frameRate(ntsc), 30)
    // Exact frame count preserved for matching fractional rate (including float-rounded representation).
    assert.equal(framesIn({ frames: 120, fps: ntsc, duration_ms: 4004 }, 29.97002997), 120)
    assert.equal(framesIn({ duration_ms: 4004 }, ntsc), 120)

    // Frame 1000 and 2997 at 30000/1001 fps previously drifted between ranges.ts and timeline/model.ts
    // and ranges.ts overflowed to `.30` on frame 2997.
    assert.deepEqual(frameParts(1000, ntsc), { rate: 30, totalSeconds: 33, hours: 0, minutes: 0, seconds: 33, frames: 10 })
    assert.equal(compactTimecode(1000, ntsc), "0:33.10")
    assert.equal(fullTimecode(1000, ntsc), "00:00:33:10")
    assert.equal(rulerLabel(1000, ntsc), "0:33:10")

    assert.equal(compactTimecode(2997, ntsc), "1:39.27")
    assert.equal(fullTimecode(2997, ntsc), "00:01:39:27")
    assert.equal(rulerLabel(2997, ntsc), "1:39:27")
    assert.equal(rulerLabel(30, ntsc), "0:01")
  })

  it("applies explicit rate conversion when a multi-clip timeline targets a different fps", () => {
    // 122 frames at 24 fps -> 5.08333s -> 152.5 -> 153 frames at 30 fps
    assert.equal(framesIn({ frames: 122, fps: 24, duration_ms: 5083 }, 30), 153)
    // 120 frames at 30000/1001 fps -> 4.004s -> 96.096 -> 96 frames at 24 fps
    assert.equal(framesIn({ frames: 120, fps: 30000 / 1001, duration_ms: 4004 }, 24), 96)
    // NTSC 30000/1001 vs integer 30 fps (1/1001 ≈ 0.000999 > 1e-4) must convert explicitly, while 29.97 matches 30000/1001.
    assert.equal(framesIn({ frames: 1000, fps: 30000 / 1001 }, 30), 1001)
    assert.equal(framesIn({ frames: 1000, fps: 29.97 }, 30000 / 1001), 1000)
    assert.equal(framesIn({ frames: 1000, fps: 24000 / 1001 }, 24), 1001)
    assert.equal(framesIn({ frames: 1000, fps: 23.976 }, 24000 / 1001), 1000)
  })

  it("distinguishes the last frame from exclusive end in ranges and timeline spans", () => {
    const total = framesIn({ frames: 122, fps: 24, duration_ms: 5083 }, 24)
    assert.equal(ranged("shot", 0, total, total), "shot")
    assert.equal(ranged("shot", 0, total - 1, total), "shot:0-121")
    assert.deepEqual(span({ clip: "<shot>", name: "shot", field: "video", holds: total }, 24), { in: 0, out: 122 })
    assert.deepEqual(span({ clip: "<shot>", name: "shot", field: "video", holds: total, in: 121 }, 24), { in: 121, out: 122 })
  })
})

describe("Audit #5 — shared bounded trim range clamping", () => {
  it("clamps both handles within bounds while preserving minSpan and handles zero-width rect", () => {
    const bounds = { min: 0, max: 122, minSpan: 1 }
    assert.deepEqual(clampTrimRange(bounds, { from: 10, to: 80 }, "from", 95), { from: 79, to: 80 })
    assert.deepEqual(clampTrimRange(bounds, { from: 10, to: 80 }, "from", -5), { from: 0, to: 80 })
    assert.deepEqual(clampTrimRange(bounds, { from: 10, to: 80 }, "to", 5), { from: 10, to: 11 })
    assert.deepEqual(clampTrimRange(bounds, { from: 10, to: 80 }, "to", 200), { from: 10, to: 122 })
    assert.deepEqual(clampTrimRange({ min: 5, max: 5, minSpan: 1 }, { from: 5, to: 5 }, "from", 5), { from: 5, to: 5 })
    assert.equal(frameAtClientX({ left: 100, width: 0 }, 150, 0, 122), 0)
    assert.equal(frameAtClientX({ left: 100, width: 200 }, 200, 0, 122), 61)
  })
})

describe("A2 — unified platform metadata fields", () => {
  it("keeps character, asset_type, video_timeline, and starred out of synthesized prompts and draft patches", () => {
    for (const key of BOX_METADATA_FIELDS) {
      assert.equal(BOX_LEVEL_FIELDS.has(key), true, `BOX_LEVEL_FIELDS should contain ${key}`)
      assert.equal(OWN.includes(key), true, `OWN should contain ${key}`)
    }
    for (const key of PLATFORM_FIELDS) {
      assert.equal(OWN.includes(key), true, `OWN should contain ${key}`)
    }

    // Unprepared Character card fields must never synthesize a prompt from `asset_type: "character"` or `starred`.
    const rawFields = {
      node_kind: "image",
      asset_type: "character",
      character: { version: 1, looks: [] },
      video_timeline: { version: 1, spans: [] },
      starred: true,
      selected_version: 2,
    }
    const synthesized = fromFields(rawFields)
    assert.equal(synthesized.some((f) => f.field === "asset_type" || f.field === "starred" || f.field === "character"), false)
    assert.deepEqual(heldBeyond(rawFields, []), [])

    // Switching drafts must not null out starred, asset_type, video_timeline, selected_version, or character.
    const patch = buildDraftFieldPatch({ ...rawFields, prompt: "old" }, { prompt: "new" })
    assert.deepEqual(patch, { prompt: "new" })
    assert.deepEqual(snapshotDraftFields({ ...rawFields, prompt: "hello" }), { prompt: "hello" })

    // Pin setup must never copy platform fields from routed.params.
    const pin = buildPinSetupPatch({
      tool: "pkg/image",
      params: { steps: 20, character: "bad", video_timeline: "bad", starred: false, edit_frame: { x: 0 } },
    })
    assert.deepEqual(pin.fields, { steps: 20 })
  })
})

describe("Audit #7 — consolidated projectNodeTakes numbering and visibility", () => {
  const makeNode = (asset, ui = {}, render = QUIET_RENDER) => ({
    id: asNodeId("node:1"),
    localName: "shot_1",
    serverName: "shot_1",
    asset,
    pose: { kind: "settled", card: { x: 0, y: 0, w: 300 } },
    overlay: { kind: "idle" },
    render,
    ui: { here: true, ...ui },
  })

  it("preserves stable take numbers across draft deletion, late run ack, and failed takes", () => {
    const node = makeNode(
      {
        name: "shot_1",
        kind: "video",
        noun: "take",
        standing: "making",
        tool: "pkg/video",
        version: 2,
        making: [42, 43],
        takes: [{ id: "take-a", run: 42 }],
        prefixes: [
          { number: 1, prefix: "aaa", main: { output: "video", path: "files/a", sha256: "a".repeat(64), field: "video" }, run: 40 },
          { number: 2, prefix: "bbb", failure: { code: "oom", message: "OOM" }, run: 41 },
        ],
      },
      { maxVersionSeen: 2, takeSlots: { "take-a": 3 } },
    )
    const drafts = [{ id: "d1", number: 5, createdAt: 100 }]
    const proj = projectNodeTakes(node, drafts)
    assert.equal(proj.hasTakes, true)
    assert.equal(proj.minNumber, 2)
    assert.deepEqual(proj.making, [43])
    assert.equal(proj.highestNumber, 5)
    assert.deepEqual(
      proj.items.map((item) => [item.kind, item.number]),
      [
        ["draft", 5],
        ["making", 3],
        ["pending", 3],
        ["version", 2],
        ["version", 1],
      ],
    )

    // Deleting the draft keeps highestNumber anchored to the remaining takes without renumbering landed/failed takes.
    const afterDelete = projectNodeTakes(node, [])
    assert.equal(afterDelete.highestNumber, 3)
    assert.deepEqual(
      afterDelete.items.filter((i) => i.kind === "version").map((i) => i.number),
      [2, 1],
    )
  })
})

describe("C14 — deduplicated pure helpers", () => {
  it("resolves canonical tool IDs with lookupTool and formats toolName / indefiniteArticle", () => {
    const tools = new Map([
      [
        "pkg/gen@1.0",
        { id: "pkg/gen@1.0", package: "pkg", package_title: "Flux", function: "pkg/gen", release: "1.0", name: "gen", label: "Image", makes: "image", fields: [] },
      ],
    ])
    const found = lookupTool(tools, "_/pkg/gen@2.0")
    assert.equal(found?.id, "pkg/gen@1.0")
    assert.equal(toolName(found), "Flux")
    assert.equal(indefiniteArticle("image"), "an")
    assert.equal(indefiniteArticle("video"), "a")
    assert.equal(indefiniteArticle("LLM"), "an")
  })
})
