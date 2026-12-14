import assert from "node:assert/strict"
import test from "node:test"
import { candidates, comparisonQuery, endOf, nominalFrame, readComparison, resolvePins, stepTime } from "../src/canvas/compare.ts"

const wide = { field: "video", sha256: "sha256:one", path: "wide.mp4", duration_ms: 8000, fps: 24, frames: 192 }
const tall = { field: "video", sha256: "sha256:two", path: "tall.mp4", duration_ms: 1000, fps: 30, frames: 30 }
const asset = { name: "Shot_1", approved: 1, prefixes: [{ number: 1, id: "a", main: wide }, { number: 2, id: "b", main: tall }] }

test("CLI source-time links resolve by id and digest in caller order across a rename", () => {
  const query = new URLSearchParams("compare=b&sha256=sha256%3Atwo&compare=a&sha256=sha256%3Aone&at=1&at=7.92")
  const comparison = readComparison(query)
  assert.equal(comparison.at, 1)
  assert.deepEqual(comparison.times, [1, 7.92])
  const held = resolvePins(candidates([{ ...asset, name: "new_name" }]), comparison.pins)
  assert.deepEqual(held.map((item) => [item.label, item.approved]), [["new_name.2", false], ["new_name.1", true]])
  const moved = { ...comparison, at: 190 / 24 }
  assert.deepEqual(readComparison(comparisonQuery(moved)), moved)
  assert.equal(resolvePins(candidates([asset]), [{ id: "a", sha256: "sha256:two" }]), null)
  assert.equal(resolvePins(candidates([asset]), [{ id: "replacement", sha256: wide.sha256 }]), null)
})

test("unknown and remote pins never fall back to the live take", () => {
  const unavailable = { ...asset, prefixes: [
    { id: "a", main: { ...wide, absent: true } },
    { id: "b", main: { ...tall, field: "audio" } },
    { id: "c" }, { main: wide },
  ] }
  assert.deepEqual(candidates([unavailable]), [])
  for (const query of ["compare=a", "compare=a&sha256=z&at=NaN", "compare=a&sha256=z&at=-1", "compare=a&compare=a&sha256=z&sha256=z"]) {
    assert.equal(readComparison(new URLSearchParams(query)), null)
  }
})

test("nominal step and exclusive gap boundary agree with CLI, even at fractional frame rates", () => {
  assert.equal(nominalFrame(wide, 7.92), 190)
  assert.equal(stepTime(7.92, 24, 1), 191 / 24)
  assert.equal(stepTime(0, 24, -1), 0)
  const ntsc = 24000 / 1001
  assert.equal(stepTime(190 / ntsc, ntsc, -1), 189 / ntsc)
  assert.equal(nominalFrame(tall, 1), undefined)
  assert.equal(nominalFrame(tall, 0.999), 29)
  assert.equal(endOf({ ...wide, duration_ms: null }), 8)
  assert.equal(endOf({ field: "video" }, 8.5), 8.5)
  assert.equal(endOf({ field: "image" }), undefined)
})
