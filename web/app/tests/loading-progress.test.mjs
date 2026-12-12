import assert from "node:assert/strict"
import fs from "node:fs"
import { createRequire } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const require = createRequire(path.join(appDir, "package.json"))
const ts = require("typescript")

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-loading-progress-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const compiled = new Map()
function compileTs(filename) {
  if (compiled.has(filename)) return compiled.get(filename)
  if (!filename.startsWith(path.join(appDir, "src") + path.sep)) return filename
  const rel = path.relative(path.join(appDir, "src"), filename)
  const target = path.join(tmpDir, rel.replace(/\.tsx?$/, ".mjs"))
  compiled.set(filename, target)
  const source = fs.readFileSync(filename, "utf8")
  let { outputText } = ts.transpileModule(source, {
    compilerOptions: {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.ESNext,
      jsx: ts.JsxEmit.ReactJSX,
    },
  })
  outputText = outputText.replace(/\bfrom\s+(["'])([^"']+)\1/g, (whole, quote, specifier) => {
    if (specifier.endsWith(".css")) return whole
    let resolved
    if (specifier.startsWith(".")) {
      const base = path.resolve(path.dirname(filename), specifier)
      if (base.endsWith(".json") && fs.existsSync(base)) {
        const jsonTarget = path.join(tmpDir, path.relative(path.join(appDir, "src"), base) + ".mjs")
        fs.mkdirSync(path.dirname(jsonTarget), { recursive: true })
        fs.writeFileSync(jsonTarget, `export default ${fs.readFileSync(base, "utf8")};\n`)
        return `from ${quote}${pathToFileURL(jsonTarget).href}${quote}`
      }
      const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
      if (!found) return whole
      resolved = compileTs(found)
    } else {
      resolved = require.resolve(specifier)
      if (resolved.endsWith(".cjs") && fs.existsSync(resolved.slice(0, -4) + ".js")) resolved = resolved.slice(0, -4) + ".js"
    }
    return `from ${quote}${pathToFileURL(resolved).href}${quote}`
  })
  outputText = outputText.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
  fs.mkdirSync(path.dirname(target), { recursive: true })
  fs.writeFileSync(target, outputText)
  return target
}

const loadTs = (rel) => import(pathToFileURL(compileTs(path.join(appDir, "src", rel))).href)

const makeRun = (overrides = {}) => ({
  id: "run-1",
  number: 70,
  name: "FIR-70",
  kind: "call",
  status: "in_progress",
  target: "minimax_h3",
  created_at_ms: 100_000,
  started_at_ms: 100_000,
  output: [],
  progress: {
    stage: "loading 3 models (24.5GB) on GPU 0",
    completed: 0,
    total: 0,
    bytes_done: 0,
    bytes_total: 0,
    step_ms: 0,
    step_steady_ms: 0,
    at_ms: 100_000,
    eta_basis: "first_run",
  },
  ...overrides,
})

test("stages.json matches descriptive engine & runtime loading stages without requiring bytes", async () => {
  const { stageName, stageOf } = await loadTs("panels/runs/words.ts")

  for (const [raw, expected] of [
    ["loading 3 models (24.5GB) on GPU 0", "Loading 3 models (24.5GB) on GPU 0"],
    ["loading 1 model (12.4GB) on GPU 1", "Loading 1 model (12.4GB) on GPU 1"],
    ["loading 2 models (18.2GB) on 2 GPUs", "Loading 2 models (18.2GB) on 2 GPUs"],
    ["loading 2 models on GPU 0", "Loading 2 models on GPU 0"],
    ["loading 1 model (450MB)", "Loading 1 model (450MB)"],
    ["loading 2 models (18.2GB)", "Loading 2 models (18.2GB)"],
    ["loading 1 model", "Loading 1 model"],
    ["loading 2 models", "Loading 2 models"],
    ["loading transformer on GPU 0", "Loading transformer on GPU 0"],
    ["loading transformer onto GPU 0", "Loading transformer onto GPU 0"],
    ["loading video decoder on GPU 0", "Loading video decoder on GPU 0"],
    ["loading audio decoder on GPU 0", "Loading audio decoder on GPU 0"],
    ["loading decoder on GPU 1", "Loading decoder on GPU 1"],
    ["loading the models", "Loading the models"],
  ]) {
    const entry = stageOf(raw)
    assert.ok(entry, `stage ${raw} must be known in stages.json`)
    assert.equal(entry.phase, "loading", `stage ${raw} must be in loading phase`)
    assert.equal(entry.counts, undefined, `stage ${raw} must not require byte counts`)
    assert.equal(stageName(raw), expected)
  }

  // Legacy byte-counted model load still matches with counts === "bytes".
  const legacy = stageOf("loading transformer")
  assert.equal(legacy?.phase, "loading")
  assert.equal(legacy?.counts, "bytes")
  assert.equal(legacy?.says, "Loading the model")
})

test("workWords and eta replace 'time left unknown' with informative first-run & elapsed context", async () => {
  const { eta, progressWords, workWords } = await loadTs("panels/runs/words.ts")

  const loadingRun = makeRun()
  assert.equal(eta(loadingRun), "estimating (first run)")
  assert.doesNotMatch(eta(loadingRun), /time left unknown/i)

  const popoverLine = workWords(loadingRun, 112_000)
  assert.equal(popoverLine, "Loading 3 models (24.5GB) on GPU 0 · 12s (first run)")
  assert.doesNotMatch(popoverLine, /time left unknown/i)

  // Without `now`, still gives first-run context cleanly.
  assert.equal(workWords(loadingRun), "Loading 3 models (24.5GB) on GPU 0 · first run")

  // Run drawer / Runs list progress line uses `eta()`.
  assert.equal(progressWords(loadingRun), "Loading 3 models (24.5GB) on GPU 0 · estimating (first run)")

  // Once ETA is known (e.g. stepping or warm history), shows time left cleanly.
  const steppingRun = makeRun({
    progress: {
      stage: "denoising",
      completed: 4,
      total: 20,
      bytes_done: 0,
      bytes_total: 0,
      step_ms: 850,
      step_steady_ms: 850,
      at_ms: 120_000,
      eta_s: 14,
      eta_basis: "steps",
    },
  })
  assert.equal(workWords(steppingRun, 120_000), "Rendering, step 4 of 20, 14s left")
  assert.equal(eta(steppingRun), "14s left")

  // Byte-streaming load with rate shows bytes, rate, and ETA.
  const streamingRun = makeRun({
    progress: {
      stage: "loading transformer",
      completed: 0,
      total: 0,
      bytes_done: 2_100_000_000,
      bytes_total: 7_000_000_000,
      bytes_per_s: 1_200_000_000,
      step_ms: 0,
      step_steady_ms: 0,
      at_ms: 105_000,
      eta_s: 4,
      eta_basis: "bytes",
    },
  })
  assert.equal(workWords(streamingRun, 105_000), "Loading the model into the GPU, 2.1GB of 7.0GB · 1.2GB/s · 4s left")

  // GPU wait reason still takes precedence over stage (cl-1197).
  const gpuWaitRun = makeRun({ waiting: "preparing: waiting for 2 GPUs, held by run FIR-69, about 2 min" })
  assert.equal(workWords(gpuWaitRun, 112_000), "Waiting for 2 GPUs, held by run FIR-69, about 2 min")
})

test("countWords omits '0 tokens' before token streaming starts", async () => {
  const { countWords, stageLine } = await loadTs("panels/runs/words.ts")
  const zeroTok = {
    stage: "upsampling prompt",
    completed: 0,
    total: 0,
    bytes_done: 0,
    bytes_total: 0,
    step_ms: 0,
    step_steady_ms: 0,
    at_ms: 100_000,
  }
  assert.equal(countWords(zeroTok), "")
  assert.equal(stageLine(zeroTok), "Rewriting the prompt")

  const liveTok = { ...zeroTok, completed: 42 }
  assert.equal(countWords(liveTok), "42 tokens")
  assert.equal(stageLine(liveTok), "Rewriting the prompt, 42 tokens")
})
