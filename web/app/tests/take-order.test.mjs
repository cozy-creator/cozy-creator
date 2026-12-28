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

const { orderTakes } = await import("../src/canvas/takeOrder.ts")
const { EMPTY_NODE_DRAFTS, createDraftTake, removeDraftTake } = await import("../src/canvas/draftTakes.ts")

const strip = (input) => orderTakes(input).map((item) => `v${item.number} ${item.kind}`)
const labels = (input) =>
  orderTakes(input).map((item) =>
    item.kind === "draft"
      ? `draft:${item.draft.id}`
      : item.kind === "version"
        ? `v${item.number}:version`
        : item.kind === "pending"
          ? `v${item.number}:pending:${item.take.id}`
          : `v${item.number}:${item.kind}`,
  )

describe("orderTakes", () => {
  it("keeps each take at the number it was asked with, whichever is sent and lands first (cl-1573)", () => {
    const first = { id: "a", number: 1, run: 9 }
    const second = { id: "b", number: 2, run: 8 }
    assert.deepEqual(strip({ pending: [second, { ...first, run: undefined }], lastNumber: 2 }), ["v2 pending", "v1 pending"])
    const landed = { id: "b", number: 2, run: 8 }
    assert.deepEqual(strip({ pending: [first], versions: [landed], lastNumber: 2 }), ["v2 version", "v1 pending"])
    assert.deepEqual(strip({ versions: [landed, first], lastNumber: 2 }), ["v2 version", "v1 version"])
  })

  it("gives nobody a canceled take's number", () => {
    const versions = [{ id: "a", number: 1, run: 7 }]
    assert.deepEqual(strip({ pending: [{ id: "c", number: 3 }], versions, lastNumber: 3 }), ["v3 pending", "v1 version"])
    assert.deepEqual(strip({ pending: [{ id: "d", queued: true }], versions, lastNumber: 3 }), ["v4 pending", "v1 version"])
  })

  it("has a rendered draft between the drafts and takes around it", () => {
    const drafts = [{ id: "x", number: 2 }, { id: "y", number: 4 }]
    assert.deepEqual(strip({ drafts, pending: [{ id: "c", number: 3 }], versions: [{ id: "a", number: 1 }], lastNumber: 3 }), ["v4 draft", "v3 pending", "v2 draft", "v1 version"])
  })

  it("preserves exact creation chronology across drafts, discards, and rendered takes (cl-1854)", () => {
    const seed = (prompt) => ({ tool: "pkg/image", fields: { prompt } })
    let state = EMPTY_NODE_DRAFTS
    // t=1000: Draft 1 created on empty box.
    ;({ state } = createDraftTake(state, seed("draft 1"), () => "d1", 1000, 0))
    // t=2000: Take 1 renders.
    const versions = [{ id: "t1", number: 1, created_at_ms: 2000 }]
    // t=3000: Draft 2 created, then discarded at t=3500 — must NOT ratchet nextNumber.
    ;({ state } = createDraftTake(state, seed("draft 2"), () => "d2", 3000, 1))
    assert.equal(state.drafts[0].number, 2)
    ;({ state } = removeDraftTake(state, "d2"))
    assert.equal(state.nextNumber, 2)
    // t=4000: Draft 3 created — gets number 2, not inflated 3.
    ;({ state } = createDraftTake(state, seed("draft 3"), () => "d3", 4000, 1))
    assert.equal(state.drafts[0].number, 2)
    // t=5000: Take 2 renders.
    versions.push({ id: "t2", number: 2, created_at_ms: 5000 })

    assert.deepEqual(labels({ drafts: state.drafts, versions, lastNumber: 2 }), [
      "v2:version",
      "draft:d3",
      "v1:version",
      "draft:d1",
    ])
  })

  it("never lets speculative draft.number pin an older draft above newer rendered takes (cl-1854)", () => {
    const versions = [
      { id: "t1", number: 1, created_at_ms: 1000 },
      { id: "t2", number: 2, created_at_ms: 4000 },
    ]
    // Draft B was created at t=3000 with speculative number 3 (or even legacy inflated 9), before v2 rendered at t=4000.
    const drafts = [
      { id: "draft-b", number: 3, createdAt: 3000 },
      { id: "draft-legacy", number: 9, createdAt: 1500 },
    ]
    assert.deepEqual(labels({ drafts, versions, lastNumber: 2 }), [
      "v2:version",
      "draft:draft-b",
      "draft:draft-legacy",
      "v1:version",
    ])
  })

  it("keeps a pending take in its exact chronological slot through landing without jumping (cl-1854)", () => {
    const drafts = [
      { id: "d-old", number: 2, createdAt: 1500 },
      { id: "d-new", number: 4, createdAt: 3500 },
    ]
    const v1 = { id: "t1", number: 1, created_at_ms: 1000 }
    // Pending v2 asked at t=2500 sits between d-new (3500) and d-old (1500).
    assert.deepEqual(
      labels({ drafts, versions: [v1], pending: [{ id: "t2", number: 2, createdAt: 2500 }], lastNumber: 2 }),
      ["draft:d-new", "v2:pending:t2", "draft:d-old", "v1:version"],
    )
    // Once v2 lands with its ask timestamp (2500), order is 100% unchanged.
    assert.deepEqual(
      labels({ drafts, versions: [v1, { id: "t2", number: 2, created_at_ms: 2500 }], lastNumber: 2 }),
      ["draft:d-new", "v2:version", "draft:d-old", "v1:version"],
    )
  })

  it("keeps older inflated drafts below newer untimestamped waiting/making takes and breaks same-ms ties cleanly", () => {
    const versions = [
      { id: "legacy", number: 1 },
      { id: "t2", number: 2, created_at_ms: 2000 },
    ]
    const drafts = [{ id: "old-inflated", number: 7, createdAt: 1500 }]
    assert.deepEqual(labels({ drafts, versions, waiting: true, lastNumber: 2 }), [
      "v3:waiting",
      "v2:version",
      "draft:old-inflated",
      "v1:version",
    ])

    // Same-millisecond tie: Draft 1 (v1) created before v1 stays below v1; Draft 2 (v2) created after v1 stays above v1.
    assert.deepEqual(
      labels({
        drafts: [
          { id: "d1", number: 1, createdAt: 1000 },
          { id: "d2", number: 2, createdAt: 1000 },
        ],
        versions: [{ id: "t1", number: 1, created_at_ms: 1000 }],
        lastNumber: 1,
      }),
      ["draft:d2", "v1:version", "draft:d1"],
    )
  })
})
