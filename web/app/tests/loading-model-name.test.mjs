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

// Resolve extensionless TypeScript imports, Vite JSON imports, and TSX files in Node 24.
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
  formatModelSlug,
  phaseOf,
  progressWords,
  stageLine,
  stageName,
  stageOf,
  stageWords,
  targetModelName,
  workWords,
} = await import("../src/panels/runs/words.ts")

const { clientWords, modelWords, speculativeWords } = await import("../src/panels/machines/activity.ts")

function makeProgress(stage, overrides = {}) {
  return {
    stage,
    completed: 0,
    total: 0,
    bytes_done: 0,
    bytes_total: 0,
    step_ms: 0,
    step_steady_ms: 0,
    at_ms: 0,
    ...overrides,
  }
}

function makeRun(target, stage, progressOverrides = {}, runOverrides = {}) {
  return {
    id: "run-1",
    number: 1,
    name: "PRJ-1",
    kind: "call",
    target,
    hub: "hub",
    machine: "kamiomi",
    project: "demo",
    project_id: "proj-1",
    status: "in_progress",
    cancel_requested: false,
    machine_state: "running",
    output: [],
    created_at_ms: 1000,
    started_at_ms: 1000,
    progress: makeProgress(stage, progressOverrides),
    ...runOverrides,
  }
}

describe("loading model names in stages, runs, and machine activity (cl-1410)", () => {
  it("preserves {what} in stages.json for loading {what} and formats repo slugs cleanly", () => {
    const matched = stageOf("loading qwen/qwen-4-35b-a3b")
    assert.equal(matched?.phase, "loading")
    assert.equal(matched?.counts, "bytes")
    assert.equal(matched?.says, "Loading qwen/qwen-4-35b-a3b")

    assert.equal(stageName("loading qwen/qwen-4-35b-a3b"), "Loading Qwen 4 35B A3B")
    assert.equal(stageName("loading qwen/qwen-4-35b-a3b@0.1.0"), "Loading Qwen 4 35B A3B")
    assert.equal(stageWords(makeProgress("loading qwen/qwen-4-35b-a3b", { bytes_done: 4e9, bytes_total: 18e9 })), "Loading Qwen 4 35B A3B into the GPU")
    assert.equal(modelWords("minimax/minimax-h3-image@0.2.0"), "MiniMax H3 Image")
    assert.equal(formatModelSlug("ideogram-4-6"), "Ideogram 4.6")
  })

  it("extracts readable model names from run targets and ignores non-call job targets", () => {
    assert.equal(targetModelName("_/minimax-h3-image/image"), "MiniMax H3 Image")
    assert.equal(targetModelName("qwen4/ask"), "Qwen 4")
    assert.equal(targetModelName("_/qwen3.5/ask"), "Qwen 3.5")
    assert.equal(targetModelName("_/ideogram-4.6/image"), "Ideogram 4.6")
    assert.equal(targetModelName("_/ideogram-4-6/image"), "Ideogram 4.6")
    assert.equal(targetModelName("acme/flux-2/generate"), "Flux 2")
    assert.equal(targetModelName("install _/minimax-h3-image"), undefined)
    assert.equal(targetModelName("file.png → model"), undefined)
  })

  it("enriches generic loading model / loading the model / loading N model stages with run.target", () => {
    assert.equal(
      workWords(makeRun("_/qwen4/ask", "loading model", { bytes_done: 5e9, bytes_total: 18e9 })),
      "Loading Qwen 4 into the GPU, 5.0GB of 18GB",
    )
    assert.equal(
      workWords(makeRun("_/qwen4/ask", "loading the model")),
      "Loading Qwen 4",
    )
    assert.equal(
      workWords(makeRun("_/minimax-h3-image/image", "loading the models")),
      "Loading MiniMax H3 Image",
    )
    assert.equal(
      workWords(makeRun("_/minimax-h3-image/image", "loading 1 model (12.4GB) on GPU 0")),
      "Loading MiniMax H3 Image (12.4GB) on GPU 0",
    )
    assert.equal(
      workWords(makeRun("_/minimax-h3-image/image", "loading 2 models (24.5GB) on 2 GPUs")),
      "Loading MiniMax H3 Image (24.5GB) on 2 GPUs",
    )
    assert.equal(
      workWords(makeRun("_/minimax-h3-image/image", "loading 1 model (450MB)")),
      "Loading MiniMax H3 Image (450MB)",
    )
    assert.equal(
      workWords(makeRun("_/minimax-h3-image/image", "waiting on gpu 0: load")),
      "GPU 0 is loading MiniMax H3 Image",
    )
    assert.equal(
      progressWords(makeRun("_/qwen4/ask", "loading model", { bytes_done: 5e9, bytes_total: 18e9 }), { includeEta: false }),
      "Loading Qwen 4 into the GPU · 5.0GB of 18GB",
    )
    assert.equal(
      workWords(makeRun("_/qwen4/ask", "answering / loading model")),
      "Writing: Loading Qwen 4",
    )
  })

  it("enriches loading text encoder with run.target and preserves explicit text encoder model names", () => {
    assert.equal(
      workWords(makeRun("_/ideogram-4.6/image", "loading text encoder")),
      "Loading Ideogram 4.6 text encoder",
    )
    assert.equal(
      workWords(makeRun("_/minimax-h3-image/image", "loading text encoder (qwen3-vl-32b)")),
      "Loading text encoder (Qwen3 VL 32B)",
    )
    // Non-byte-counted so release-gate/suites/progress never requires bytes_total on this stage.
    const teMatched = stageOf("loading text encoder (qwen3-vl-32b)")
    assert.equal(teMatched?.phase, "loading")
    assert.equal(teMatched?.counts, undefined)
  })

  it("preserves explicit model name, size, and GPU lane without duplicating the model name", () => {
    assert.equal(
      workWords(makeRun("_/minimax-h3-image/image", "loading minimax-h3-image (24.5GB) on GPU 0")),
      "Loading MiniMax H3 Image (24.5GB) on GPU 0",
    )
    assert.equal(
      workWords(makeRun("_/minimax-h3-image/image", "loading MiniMax H3 Image (24.5GB) on GPU 0")),
      "Loading MiniMax H3 Image (24.5GB) on GPU 0",
    )
    assert.equal(
      workWords(makeRun("_/minimax-h3-image/image", "loading minimax-h3-image, qwen3-vl-8b (24.5GB) on GPU 0")),
      "Loading MiniMax H3 Image, Qwen3 VL 8B (24.5GB) on GPU 0",
    )
    assert.equal(
      workWords(makeRun("_/minimax-h3-image/image", "loading minimax-h3-image + 2 models (24.5GB) on GPU 0")),
      "Loading MiniMax H3 Image + 2 models (24.5GB) on GPU 0",
    )
    assert.equal(
      workWords(makeRun("_/minimax-h3-image/image", "loading minimax-h3-image (450MB)")),
      "Loading MiniMax H3 Image (450MB)",
    )
    // Non-byte-counted for size-only loading stage emitted when degree == 0.
    assert.equal(stageOf("loading minimax-h3-image (450MB)")?.counts, undefined)
    assert.equal(phaseOf("loading minimax-h3-image (24.5GB) on GPU 0"), "loading")
    // Never appends redundant "into the GPU" when GPU lane is already named.
    assert.equal(
      stageLine(makeProgress("loading minimax-h3-image (24.5GB) on GPU 0", { bytes_done: 1e9, bytes_total: 24.5e9 }), "MiniMax H3 Image"),
      "Loading MiniMax H3 Image (24.5GB) on GPU 0, 1.0GB of 25GB",
    )
  })

  it("keeps graceful fallbacks when no model target is known", () => {
    assert.equal(stageName("loading model"), "Loading the model")
    assert.equal(stageName("loading the models"), "Loading the models")
    assert.equal(stageName("loading text encoder"), "Loading text encoder")
    assert.equal(stageName("waiting on gpu 0: load"), "GPU 0 is loading the model")
    assert.equal(stageWords(makeProgress("loading transformer", { bytes_done: 1e9, bytes_total: 4e9 })), "Loading transformer into the GPU")
    assert.equal(stageWords(makeProgress("loading transformer", { bytes_done: 1e9, bytes_total: 4e9 }), "MiniMax H3 Image"), "Loading MiniMax H3 Image transformer into the GPU")
  })

  it("names the model in clientWords and speculativeWords for machine activity dropdowns", () => {
    assert.equal(
      clientWords(
        {
          function: "_/minimax-h3-image/image",
          client: "studio-mac",
          running: true,
          started_at_ms: 1000,
          width: 1,
          stage: "loading model",
          step: 0,
          steps: 0,
          bytes_left: 0,
        },
        16_000,
      ),
      "Loading MiniMax H3 Image · 15s",
    )
    // Owner decision (2026-12-18): omit "doesn't extend idle timer" clutter from speculative preload lines.
    assert.equal(
      speculativeWords({
        key: "cozy:prepare:qwen4",
        label: "Qwen-4",
        subject: "openuncensored/qwen4-35b-a3b-uncensored",
        stage: "loading",
        bytesDone: 0,
        bytesTotal: 0,
      }),
      "Loading Qwen-4 onto GPU",
    )
    assert.equal(
      speculativeWords({
        key: "cozy:prepare:qwen4",
        label: "Qwen-4",
        subject: "openuncensored/qwen4-35b-a3b-uncensored",
        stage: "loading",
        bytesDone: 0,
        bytesTotal: 0,
        reason: "into RAM: its executor and models",
      }),
      "Preparing Qwen-4 in RAM",
    )
  })
})
