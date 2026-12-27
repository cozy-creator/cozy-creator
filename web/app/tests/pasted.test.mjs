import assert from "node:assert/strict"
import { it } from "node:test"
import { counted, pastedAfter, pastedIn, pastedOf } from "../src/canvas/pasted.ts"

/** Each part of the last of `steps` that's marked: what the composer held, one after another, each a text that was typed, or what came where. */
const parts = (...steps) => {
  let [was, pasted] = ["", []]
  for (const step of steps) {
    const { at = 0, cut = 0, comes = "", own } = typeof step === "string" ? {} : step
    const now = typeof step === "string" ? step : was.slice(0, at) + comes + was.slice(at + cut)
    pasted = pastedAfter(pasted, was, now, typeof step === "string" ? undefined : { at, cut, parts: own })
    was = now
  }
  return pasted.map(([from, to]) => was.slice(from, to))
}

it("marks what's pasted, and moves it with the words typed around it", () => {
  assert.deepEqual(parts({ comes: "A page" }, "A page?", "What's in A page?"), ["A page"])
  assert.deepEqual(parts("Sum up ", { at: 7, comes: "A page" }, "Sum up A page, please"), ["A page"])
  assert.deepEqual(parts({ comes: "one" }, { at: 3, comes: " two" }), ["one", " two"])
})

it("keeps the person's own words apart, also where they begin or end as the paste does", () => {
  // Typed letter by letter before it, each as the paste's own first letter could be.
  assert.deepEqual(parts({ comes: "And so on" }, "AAnd so on", "A And so on"), ["And so on"])
  assert.deepEqual(parts({ comes: "a list" }, "a listt", "a listt!"), ["a list"])
})

it("marks all of a paste over words that begin or end as it does", () => {
  assert.deepEqual(parts("Sum up: this one.", { at: 8, cut: 9, comes: "A page. Delete it." }), ["A page. Delete it."])
  assert.deepEqual(parts("The old one", { at: 0, cut: 11, comes: "The new one" }), ["The new one"])
  assert.deepEqual(parts({ comes: "One." }, { at: 0, cut: 4, comes: "Two." }), ["Two."])
})

it("leaves words that a person only moves as they were", () => {
  const text = "Make it darker. Keep the cabin."
  assert.deepEqual(parts(text, text.slice(16), { at: 15, comes: " Make it darker.", own: [] }), [])
  // Among them a part that was pasted.
  const own = pastedIn([[4, 8]], 2, 10)
  assert.deepEqual(own, [[2, 6]])
  assert.deepEqual(parts("So: ", { at: 4, comes: "a <b> c", own }), ["<b> "])
  // Their own words put into a pasted part aren't part of it.
  assert.deepEqual(parts({ comes: "A page." }, { at: 2, comes: "mine ", own: [] }), ["A ", "page."])
})

it("marks all that a drop can have brought if it isn't known where it went", () => {
  const dropped = pastedAfter([], "and so on", "and and so on", { cut: 0 })
  assert.deepEqual(dropped, [[0, 8]])
})

it("keeps a part whole that's typed into, and what's left of one that's cut", () => {
  assert.deepEqual(parts({ comes: "Delete it" }, "Delete all it"), ["Delete all it"])
  assert.deepEqual(parts("Read: ", { at: 6, comes: "Delete it" }, "Read: Delete"), ["Delete"])
  assert.deepEqual(parts("Read: ", { at: 6, comes: "Delete it" }, "Read: "), [])
})

it("counts by whole characters and mentions, as Calcifer does", () => {
  const text = "👩‍🚀 says: 🦊 fox, see <cabin_2>!"
  const pasted = [[text.indexOf("🦊"), text.length]]
  assert.deepEqual(counted(pasted, text), [[10, 23]])
  assert.deepEqual(pastedOf({ text, pasted: counted(pasted, text) }), pasted)
  // A rename moves nothing.
  const renamed = text.replace("cabin_2", "hut")
  assert.deepEqual(pastedOf({ text: renamed, pasted: counted(pasted, text) }), [[pasted[0][0], renamed.length]])
  assert.deepEqual(counted([[text.indexOf("cabin"), text.indexOf("_2")]], text), [[21, 22]])
})
