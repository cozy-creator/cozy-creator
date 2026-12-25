import assert from "node:assert/strict"
import { it } from "node:test"
import { fileURLToPath } from "node:url"

import { createServer } from "vite"

globalThis.document ??= { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
globalThis.window ??= { addEventListener() {}, removeEventListener() {} }

const root = fileURLToPath(new URL("..", import.meta.url))

it("says whether the GPU's or the machine's memory ran out", async () => {
  const vite = await createServer({ root, configFile: false, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false } })
  try {
    const { formatErrorNotice, formatRenderFailure } = await vite.ssrLoadModule("/src/ui/errorCopy.ts")
    const failure = (code, message) => ({ kind: "internal", code: "version_failed", cause: code, message })
    const ram = "The machine ran out of RAM (8.00 GiB is Cozy's limit): use a smaller size, close other programs, or use a machine with more RAM."
    const gpu = "The GPU ran out of memory (12.00 GiB asked for, 300 MiB free): use a smaller size or a larger GPU."
    const technical = "GPU out of memory: cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY"
    const headline = (code, message) => formatRenderFailure("Shot 1", failure(code, message)).headline

    assert.equal(headline("host_out_of_memory", ram), `Shot 1 didn't render — ${ram}`)
    assert.equal(headline("device_out_of_memory", gpu), `Shot 1 didn't render — ${gpu}`)
    assert.equal(headline("host_out_of_memory", technical), "Shot 1 didn't render — the machine ran out of RAM.")
    assert.equal(headline("device_out_of_memory", technical), "Shot 1 didn't render — the GPU ran out of memory.")
    assert.equal(formatErrorNotice("Couldn't render", new Error(technical)).headline, "Couldn't render — the GPU ran out of memory.")
  } finally {
    await vite.close()
  }
})
