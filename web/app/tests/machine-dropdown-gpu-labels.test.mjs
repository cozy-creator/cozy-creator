import assert from "node:assert/strict"
import { existsSync, readFileSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

import ts from "typescript"

if (typeof globalThis.document === "undefined") {
  globalThis.document = {
    visibilityState: "visible",
    addEventListener() {},
    removeEventListener() {},
  }
}
if (typeof globalThis.window === "undefined") {
  globalThis.window = {
    addEventListener() {},
    removeEventListener() {},
  }
}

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
    if (url.endsWith(".css")) {
      return { format: "module", source: "export default {};", shortCircuit: true }
    }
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

const {
  disambiguateModelName,
  doingOf,
  gpuLabel,
  isMultiGpu,
  modelWords,
  operationName,
  speculativeOf,
  speculativeSummary,
  speculativeWords,
} = await import("../src/panels/machines/activity.ts")
const { endsWords, isMachineBusy } = await import("../src/panels/machines/words.ts")

function makeGpu(index, name = "NVIDIA H100 80GB HBM3") {
  return {
    index,
    name,
    memory_bytes: 80 * 1024 ** 3,
    driver: "570.124",
    memory_limit_bytes: 0,
  }
}

function makeMachine(gpuCount, overrides = {}) {
  const { status: statusOverrides, ...machineOverrides } = overrides
  return {
    name: gpuCount > 1 ? "h100-duo" : "h100-solo",
    kind: "rental",
    state: "ready",
    running: 0,
    queued: 0,
    ...machineOverrides,
    status: {
      worker_id: "w-1",
      version: "0.29.0-rc.1",
      commit: "abcdef0",
      dev: false,
      capabilities: [],
      platform: "linux/x86_64",
      os_release: "Ubuntu 24.04",
      memory_bytes: 256 * 1024 ** 3,
      models_bytes: 0,
      started_at_ms: 1000,
      ssh_sessions: 0,
      phase: "ready",
      mode: "dedicated",
      gpus: Array.from({ length: gpuCount }, (_, i) => makeGpu(i)),
      disk_total_bytes: 500 * 1024 ** 3,
      disk_free_bytes: 300 * 1024 ** 3,
      disk_models_bytes: 0,
      disk_environments_bytes: 0,
      disk_runtime_bytes: 0,
      disk_runs_bytes: 0,
      disk_room_bytes: 300 * 1024 ** 3,
      disk_needs_bytes: 0,
      runs: [],
      models: [],
      environments: [],
      warm: [],
      ...statusOverrides,
    },
  }
}

function makeRun(number, overrides = {}) {
  return {
    id: `run-${number}`,
    number,
    name: `PRJ-${number}`,
    kind: "call",
    target: "cozy/qwen-image/generate",
    hub: "hub",
    machine: "h100-duo",
    project: "demo",
    project_id: "proj-1",
    status: "in_progress",
    cancel_requested: false,
    machine_state: "running",
    output: [],
    created_at_ms: 1000,
    started_at_ms: 2000,
    ...overrides,
  }
}

describe("machine dropdown multi-GPU labels (cl-1420)", () => {
  it("formats single, contiguous ranges, and non-contiguous GPU lists cleanly", () => {
    assert.equal(gpuLabel([0]), "GPU 0")
    assert.equal(gpuLabel([1]), "GPU 1")
    assert.equal(gpuLabel([0, 1]), "GPU 0\u20131")
    assert.equal(gpuLabel([0, 1, 2, 3]), "GPU 0\u20133")
    assert.equal(gpuLabel([0, 2]), "GPU 0, 2")
    assert.equal(gpuLabel([0, 1, 3]), "GPU 0\u20131, 3")
    assert.equal(gpuLabel([2, 0, 2]), "GPU 0, 2")
  })

  it("returns undefined for empty lists or single-GPU machines", () => {
    assert.equal(gpuLabel([]), undefined)
    assert.equal(gpuLabel(undefined), undefined)
    assert.equal(gpuLabel(null), undefined)
    assert.equal(gpuLabel([0], false), undefined)
    assert.equal(gpuLabel([0, 1], false), undefined)
  })

  it("detects multi-GPU machines from reported GPUs", () => {
    assert.equal(isMultiGpu(undefined), false)
    assert.equal(isMultiGpu(makeMachine(0)), false)
    assert.equal(isMultiGpu(makeMachine(1)), false)
    assert.equal(isMultiGpu(makeMachine(2)), true)
    assert.equal(isMultiGpu(makeMachine(4)), true)
  })

  it("propagates GPU indices through doingOf for runs, locked/other runs, and client runs", () => {
    const machine = makeMachine(2, {
      status: {
        runs: [
          { id: "r1", state: "running", run: makeRun(1), gpus: [0] },
          { id: "r2", state: "queued", run: makeRun(2, { status: "queued", machine_state: "queued", started_at_ms: null }) },
          { id: "r3", state: "running", run: makeRun(3, { project_id: "proj-other" }), gpus: [1] },
          { id: "", state: "running", locked: true, gpus: [0, 1] },
        ],
        others: [
          { function: "cozy/wan-2.2/generate", client: "studio", running: true, width: 2, step: 5, steps: 20, bytes_left: 0, gpus: [0, 1] },
        ],
      },
    })

    const doing = doingOf(machine, "proj-1", false)
    const run1 = doing.find((item) => item.kind === "run" && item.run.number === 1)
    const run2 = doing.find((item) => item.kind === "run" && item.run.number === 2)
    const otherProj = doing.find((item) => item.kind === "other" && !item.locked)
    const lockedRun = doing.find((item) => item.kind === "other" && item.locked)
    const clientRun = doing.find((item) => item.kind === "client")

    assert.deepEqual(run1?.gpus, [0])
    assert.equal(run2?.gpus, undefined)
    assert.deepEqual(otherProj?.gpus, [1])
    assert.deepEqual(lockedRun?.gpus, [0, 1])
    assert.deepEqual(clientRun?.other.gpus, [0, 1])
  })

  it("propagates GPU indices through speculativeOf for active GPU loads", () => {
    const machine = makeMachine(2, {
      status: {
        ahead: [
          {
            id: "cozy:prepare:qwen4",
            state: "succeeded",
            speculative: true,
            label: "Qwen-4",
            model: "openuncensored/qwen4-35b-a3b-uncensored",
            readiness: {
              stage: "loading",
              done: 0,
              total: 18_000_000_000,
              reason: "",
              gpus: [1],
            },
          },
        ],
      },
    })

    const preloads = speculativeOf(machine, "proj-1", false)
    assert.equal(preloads.length, 1)
    assert.equal(preloads[0].stage, "loading")
    assert.deepEqual(preloads[0].gpus, [1])
    assert.equal(gpuLabel(preloads[0].gpus, isMultiGpu(machine)), "GPU 1")
  })

  it("hides 'Ends in ...' idle countdown while a machine is actively running jobs (Owner decision 2026-12-18)", () => {
    const now = 1_000_000
    const idleRental = makeMachine(2, {
      running: 0,
      queued: 0,
      status: { idle_deadline_ms: now + 15 * 60_000 },
    })
    assert.equal(isMachineBusy(idleRental), false)
    assert.match(endsWords(idleRental, now), /^Ends in 15m/)

    // Speculative preload alone keeps the machine idle so the countdown still appears.
    const preloadingIdle = makeMachine(2, {
      running: 0,
      queued: 0,
      status: {
        idle_deadline_ms: now + 14 * 60_000,
        activity: [
          {
            id: "download openuncensored/qwen4-35b-a3b-uncensored",
            kind: "download",
            subject: "openuncensored/qwen4-35b-a3b-uncensored",
            bytes_done: 100,
            bytes_total: 1000,
            bytes_here: 0,
            started_at_ms: now - 1000,
            runs: [],
            names: [],
            speculative: true,
          },
        ],
      },
    })
    assert.equal(isMachineBusy(preloadingIdle), false)
    assert.match(endsWords(preloadingIdle, now), /^Ends in 14m/)

    // Active run or non-speculative download suppresses the idle countdown completely.
    const busyRental = makeMachine(2, {
      running: 1,
      queued: 0,
      status: {
        idle_deadline_ms: now + 14 * 60_000 + 59_000,
        runs: [{ id: "r1", state: "running", run: makeRun(1), gpus: [0] }],
      },
    })
    assert.equal(isMachineBusy(busyRental), true)
    assert.equal(endsWords(busyRental, now), "")
  })

  it("uses concise Preload wording without 'doesn't extend idle timer' clutter (Owner decision 2026-12-18)", () => {
    const item = {
      key: "cozy:prepare:qwen4",
      label: "Qwen-4",
      subject: "openuncensored/qwen4-35b-a3b-uncensored",
      stage: "loading",
      bytesDone: 0,
      bytesTotal: 0,
      gpus: [1],
    }
    const detail = speculativeWords(item)
    const summary = speculativeSummary(item)
    assert.equal(detail, "Loading Qwen-4 onto GPU")
    assert.equal(summary, "Preloading Qwen-4 (loading onto GPU)")
    assert.ok(!detail.includes("idle timer"))
    assert.ok(!summary.includes("idle timer"))
    assert.ok(!summary.toLowerCase().includes("speculative"))
  })

  it("disambiguates LoRAs, prompt enhancers, text encoders, and single-component downloads (Owner decision 2026-12-18)", () => {
    assert.equal(modelWords("minimaxai/minimax-h3"), "MiniMax H3")
    assert.equal(modelWords("alibaba-pai/minimax-h3-turbo-lora"), "MiniMax H3 Turbo LoRA")
    assert.equal(modelWords("minimaxai/minimax-h3-image-pe"), "MiniMax H3 Image PE")
    assert.equal(
      operationName({
        id: "download minimaxai/minimax-h3-image",
        kind: "download",
        subject: "minimaxai/minimax-h3-image",
        components: ["vae_encoder"],
        bytes_done: 200_000_000,
        bytes_total: 798_000_000,
        bytes_here: 0,
        started_at_ms: 1000,
        runs: [1],
        names: ["DEM-1"],
      }),
      "MiniMax H3 Image (VAE Encoder)",
    )
    assert.equal(
      operationName({
        id: "download llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic",
        kind: "download",
        subject: "llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic",
        components: ["text_encoder"],
        bytes_done: 1_000_000_000,
        bytes_total: 18_000_000_000,
        bytes_here: 0,
        started_at_ms: 1000,
        runs: [1],
        names: ["DEM-1"],
      }),
      "Qwen3 VL 32B (Text Encoder)",
    )
    assert.equal(disambiguateModelName("MiniMax H3 Image", ["transformer", "vae_decoder"]), "MiniMax H3 Image")

    // Even if an older backend sends collapsed label "MiniMax H3" for a LoRA preload, frontend keeps it disambiguated.
    const machine = makeMachine(2, {
      status: {
        activity: [
          {
            id: "download minimaxai/minimax-h3",
            kind: "download",
            subject: "minimaxai/minimax-h3",
            components: ["audio_vae", "transformer", "vae"],
            bytes_done: 5_000_000_000,
            bytes_total: 25_000_000_000,
            bytes_here: 0,
            started_at_ms: 1000,
            runs: [],
            names: [],
            speculative: true,
            label: "MiniMax H3",
          },
          {
            id: "download alibaba-pai/minimax-h3-turbo-lora",
            kind: "download",
            subject: "alibaba-pai/minimax-h3-turbo-lora",
            components: ["fl2va_turbo"],
            bytes_done: 200_000_000,
            bytes_total: 798_000_000,
            bytes_here: 0,
            started_at_ms: 1000,
            runs: [],
            names: [],
            speculative: true,
            label: "MiniMax H3",
          },
        ],
      },
    })
    const preloads = speculativeOf(machine, "proj-1", false)
    assert.deepEqual(
      preloads.map((p) => p.label),
      ["MiniMax H3", "MiniMax H3 Turbo LoRA"],
    )
  })
})
