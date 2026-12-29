import assert from "node:assert/strict"
import { after, before, it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

const kept = new Map()
globalThis.window = globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
Object.defineProperty(globalThis, "sessionStorage", { value: { getItem: (key) => kept.get(key) ?? null, setItem: (key, value) => kept.set(key, value) }, configurable: true })
Object.defineProperty(globalThis, "localStorage", { value: { getItem: () => null, setItem() {}, removeItem() {} }, configurable: true })

let vite, updating
before(async () => {
  vite = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)), configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  updating = await vite.ssrLoadModule("/src/panels/library/updating.ts")
})
after(() => vite.close())

const one = { package: "acme/lantern", cozy: "0.31.0", run: "r1" }

it("says how an install that waited for Cozy's update ended", () => {
  const ends = (run) => updating.endWords(one, run)
  assert.equal(ends({ status: "running" }), null)
  assert.equal(ends({ status: "completed", result: { from: "0.30.0", to: "0.31.0", installed: { version: "1.0.0" } } }), "Installed acme/lantern 1.0.0. Cozy is now 0.31.0.")
  assert.equal(ends({ status: "canceled" }), "The update was canceled, so acme/lantern isn't installed. Nothing has changed.")
  assert.equal(ends({ status: "failed", reason: { message: "Cozy is now 0.31.0, but acme/lantern couldn't be installed: It's gone." } }), "Cozy is now 0.31.0, but acme/lantern couldn't be installed: It's gone.")
})

it("keeps what it waits for in this tab, for the page of the new Cozy", () => {
  updating.follow(one)
  assert.deepEqual(JSON.parse(kept.get("cozy-updating")), [one])
  assert.deepEqual(updating.updating.get(), [one])
})
