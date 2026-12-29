import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { describe, it } from "node:test"

import ts from "typescript"

const raw = readFileSync(new URL("../src/canvas/stands.ts", import.meta.url), "utf8")
const { outputText } = ts.transpileModule(raw, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } })
const { stands } = await import(`data:text/javascript,${encodeURIComponent(outputText)}`)

describe("what the page says of a render that made nothing (cl-1271, cl-1845)", () => {
  const job = { asset: "Film", state: "done", number: 2, why: "the seed is fixed" }

  it("says it of a take that stands", () => {
    assert.equal(stands(job), "Film: nothing new to render: the seed is fixed")
  })

  it("never of a shot that was just made and paid for", () => {
    assert.equal(stands({ asset: "Film", state: "done", why: "the shot is made" }), undefined)
  })

  it("nor of what its box says itself, a run, or a failure", () => {
    for (const other of [{ ...job, why: "nothing to do" }, { ...job, run: 7 }, { ...job, state: "failed" }]) assert.equal(stands(other), undefined)
  })
})
