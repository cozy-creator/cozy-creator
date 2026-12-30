import assert from "node:assert/strict"
import { after, before, describe, it } from "node:test"
import { createServer } from "vite"

let vite, takeFacts
before(async () => {
  vite = await createServer({ server: { middlewareMode: true }, appType: "custom", logLevel: "error" })
  ;({ takeFacts } = await vite.ssrLoadModule("/src/canvas/takeFacts.ts"))
})
after(() => vite.close())

describe("What a take was set to", () => {
  const fields = [
    { field: "prompt", type: "prompt", label: "Prompt" },
    { field: "turbo", type: "toggle", label: "Turbo", default: true },
    { field: "megapixels", type: "choice", label: "Megapixels", options: [1, 2, 4], default: 1, promoted: true, inferable: true },
    { field: "aspect_ratio", type: "shape", label: "Aspect ratio", auto: true },
    { field: "guidance", type: "number", label: "Guidance", default: 3.5, advanced: true },
    { field: "secret", type: "number", label: "Secret", default: 1, hidden: true },
  ]
  const said = (...args) => takeFacts(fields, ...args).map(({ label, value }) => `${label}: ${value}`)
  it("is its shape, its size and the rest, whether set, read from the words or left as usual", () => {
    assert.deepEqual(said({ prompt: "A boat", aspect_ratio: "9:16", megapixels: 4, turbo: false }), ["Shape: 9:16", "Size: 4 MP", "Turbo: Off"])
    assert.deepEqual(said({}, { aspect_ratio: "16:9", megapixels: 2 }), ["Shape: Auto · 16:9", "Size: Auto · 2 MP", "Turbo: On"])
    assert.deepEqual(said({}), ["Shape: Auto", "Size: Auto", "Turbo: On"])
  })
  it("names what's rarely set only when it was, and never what no draft shows", () => {
    assert.deepEqual(said({ guidance: 5, secret: 9 }).slice(-1), ["Guidance: 5"])
  })
})
