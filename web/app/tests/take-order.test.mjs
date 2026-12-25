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

const strip = (input) => orderTakes(input).map((item) => `v${item.number} ${item.kind}`)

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
})
