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
    const ram = "The run ran out of RAM (12.00 GiB asked for, 300 MiB free, 44.80 GiB is Cozy's limit on this machine): use a smaller size, a larger GPU or a machine with more RAM."
    const gpu = "GPU 1 ran out of memory (12.00 GiB asked for, 300 MiB free), as other programs hold some of it: close them, leave out the LoRA, or use a smaller size or a larger GPU."
    const handover = "This run gives its GPU to a run it calls, and it didn't get there or didn't come back: start it again."
    const technical = "GPU out of memory: cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY"
    const headline = (code, message) => formatRenderFailure("Shot 1", failure(code, message)).headline

    assert.equal(headline("host_out_of_memory", ram), `Shot 1 didn't render — ${ram}`)
    assert.equal(headline("device_out_of_memory", gpu), `Shot 1 didn't render — ${gpu}`)
    const refused = "This run needs 7.48 GiB of GPU memory (7.32 GiB free, 8.00 GiB is Cozy's limit): use a smaller size, a shorter video or clip, or a larger GPU, such as a rental."
    assert.equal(headline("device_out_of_memory", refused), `Shot 1 didn't render — ${refused}`)
    const ended = "insufficient GPU memory: it needs 8.06 GiB free, and 8.00 GiB is the most it can get here. Make it smaller or shorter, or use a larger GPU, such as a rental."
    assert.equal(headline("device_out_of_memory", ended), `Shot 1 didn't render — ${ended}`)
    assert.equal(headline("gpu_handover_failed", handover), `Shot 1 didn't render — ${handover}`)
    assert.equal(headline("execution_failed", handover), "Shot 1 didn't render — the model failed while generating.")
    assert.equal(headline("host_out_of_memory", technical), "Shot 1 didn't render — the machine ran out of RAM.")
    assert.equal(headline("device_out_of_memory", technical), "Shot 1 didn't render — the GPU ran out of memory.")
    // Its name is said once, and what only looks like one stays.
    assert.equal(formatErrorNotice("Couldn't render poster", new Error("poster: Photo was deleted.")).headline, "Couldn't render poster: Photo was deleted.")
    assert.equal(formatErrorNotice("Couldn't render poster", new Error("Photo: it was deleted.")).headline, "Couldn't render poster: Photo: it was deleted.")
    assert.equal(formatErrorNotice("Couldn't render", new Error(technical)).headline, "Couldn't render — the GPU ran out of memory.")

    // Why a yes to a download didn't count stays in its own words (cl-1896).
    const changed = "It downloads 50 GB now, not what you agreed to."
    const { ApiError } = await vite.ssrLoadModule("/src/api/client.ts")
    assert.equal(formatErrorNotice("Couldn't go on with boat", new ApiError(409, { kind: "conflict", code: "downloads_changed", message: changed })).headline, `Couldn't go on with boat: ${changed}`)

    // A machine that refuses the connection didn't answer; nothing says a download failed (cl-1858).
    const refusedBy = (machine) => ({ kind: "unavailable", code: "machine_unreachable", message: `${machine} hasn't answered for 1m 53s: 10.0.0.4:36721: Connection refused (os error 111)., after 5 attempts in 24 s` })
    assert.equal(formatRenderFailure("Shot 1", refusedBy("studio")).headline, "Shot 1 didn't render — studio didn't answer.")
    assert.equal(formatRenderFailure("Shot 1", refusedBy("local")).headline, "Shot 1 didn't render — this computer's machine didn't answer.")

    const other = { kind: "unavailable", code: "machine_unreachable", message: "studio: Connection reset by peer (os error 104)" }
    assert.equal(formatRenderFailure("Shot 1", other).headline, "Shot 1 didn't render — studio didn't answer.")

    // What a package needs of cozy is said, and the host's own words are in the details (cl-978).
    const lacks = "acme/torch says it needs Cozy 0.99.0 or newer, and this is Cozy 0.30.0-dev."
    const host = "failed to link/instantiate .wasm component: component imports instance `cozy:package/host@0.3.0`, but a matching implementation was not found in the linker"
    for (const [code, message] of [["wasm_instantiate_failed", lacks], ["wasm_trap", `It crashed. ${lacks.slice(0, -1)}, which may be why.`]]) {
      const shown = formatRenderFailure("torch", { kind: "unavailable", code: "version_failed", cause: code, message: `torch: ${message}`, metadata: { detail: host } })
      assert.equal(shown.headline, `torch didn't render: ${message}`)
      assert.ok(shown.technical.includes(host))
    }

    // A function's own no comes out as it's written, and a retry can't change it (cl-1827).
    const long = "Use photos of the same person with one clear foreground subject in each. Crop group photos before adding them. ".repeat(3).trim()
    for (const no of ["Describe the new Look.", "This photo is forbidden here: its download timed out, and the GPU ran out of memory.", long]) {
      const shown = formatRenderFailure("Ari", { kind: "unavailable", code: "version_failed", cause: "request_refused", message: `Ari: ${no}` })
      assert.equal(shown.headline, `Ari didn't render: ${no}`)
      assert.equal(shown.retryable, false)
    }
  } finally {
    await vite.close()
  }
})
