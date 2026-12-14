import assert from "node:assert/strict"
import fs from "node:fs"
import { stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

if (typeof globalThis.addEventListener !== "function") globalThis.addEventListener = () => {}
if (typeof globalThis.removeEventListener !== "function") globalThis.removeEventListener = () => {}
if (typeof globalThis.window === "undefined") globalThis.window = globalThis
if (typeof globalThis.document === "undefined") {
  globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
}
if (typeof globalThis.location === "undefined") {
  globalThis.location = { origin: "http://127.0.0.1:8080", reload() {} }
}

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const repoDir = path.resolve(appDir, "../..")
const srcDir = path.join(appDir, "src")
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-progress-cancel-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

let stubId = 0
const stubCache = new Map()
function stubForPackage(specifier, importHead) {
  const names = [...(importHead.match(/\{([^}]+)\}/)?.[1] ?? "").split(",")]
    .map((part) => part.trim().split(/\s+as\s+/)[0].replace(/^type\s+/, "").trim())
    .filter(Boolean)
  const key = `${specifier}\0${names.join(",")}`
  if (stubCache.has(key)) return stubCache.get(key)
  const file = path.join(tmpDir, `__pkg_stub_${stubId++}.mjs`)
  fs.mkdirSync(path.dirname(file), { recursive: true })
  const lines = names.map((name) =>
    name === "useSyncExternalStore"
      ? "export const useSyncExternalStore = (_sub, get) => get();"
      : `export const ${name} = () => undefined;`
  )
  lines.push("export default {};")
  fs.writeFileSync(file, lines.join("\n") + "\n")
  stubCache.set(key, file)
  return file
}

const compiled = new Map()
function compileTs(file) {
  if (compiled.has(file)) return compiled.get(file)
  const rel = path.relative(srcDir, file)
  const target = path.join(tmpDir, rel.replace(/\.tsx?$/, ".mjs"))
  compiled.set(file, target)
  fs.mkdirSync(path.dirname(target), { recursive: true })

  if (file.endsWith(".json")) {
    fs.writeFileSync(target + ".mjs", `export default ${fs.readFileSync(file, "utf8")};\n`)
    compiled.set(file, target + ".mjs")
    return target + ".mjs"
  }

  if (file.endsWith(".tsx")) {
    const src = fs.readFileSync(file, "utf8")
    const names = new Set()
    for (const m of src.matchAll(/^export\s+(?:async\s+)?(?:const|let|function|class)\s+([A-Za-z_$][\w$]*)/gm)) names.add(m[1])
    for (const m of src.matchAll(/^export\s*\{([^}]+)\}/gm)) {
      for (const part of m[1].split(",")) {
        const clean = part.trim()
        if (!clean || clean.startsWith("type ")) continue
        const exported = clean.includes(" as ") ? clean.split(/\s+as\s+/)[1].trim() : clean
        if (/^[A-Za-z_$][\w$]*$/.test(exported)) names.add(exported)
      }
    }
    fs.writeFileSync(
      target,
      [...names].map((name) => `export function ${name}() {}\n`).join("") + "export default {};\n"
    )
    return target
  }

  let js = stripTypeScriptTypes(fs.readFileSync(file, "utf8"), { mode: "strip" })
  js = js.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
  js = js.replace(/^(\s*(?:import|export)\b[^;\n]*?\bfrom\s+)(["'])([^"']+)\2/gm, (whole, head, quote, specifier) => {
    if (specifier.endsWith(".css")) return whole
    if (specifier.startsWith(".")) {
      const base = path.resolve(path.dirname(file), specifier)
      const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`, `${base}.mjs`].find(
        (candidate) => fs.existsSync(candidate) && fs.statSync(candidate).isFile()
      )
      if (!found) return whole
      return `${head}${quote}${pathToFileURL(compileTs(found)).href}${quote}`
    }
    return `${head}${quote}${pathToFileURL(stubForPackage(specifier, head)).href}${quote}`
  })
  fs.writeFileSync(target, js)
  return target
}

const loadTs = (rel) => import(pathToFileURL(compileTs(path.join(srcDir, rel))).href)

const BYTES_DONE = 6_514_343_936
const BYTES_TOTAL = 6_515_326_976 // 983,040 bytes (983KB decimal / 960KiB binary) remaining

test("percentOf and incompleteFraction cap incomplete progress at 99% and reach 100% only when complete", async () => {
  const { incompleteFraction, percentOf } = await loadTs("panels/format.ts")

  const rawRatio = BYTES_DONE / BYTES_TOTAL
  assert.ok(rawRatio > 0.9998 && rawRatio < 1)
  assert.equal(percentOf(rawRatio), 99)
  assert.equal(percentOf(0.99985), 99)
  assert.equal(percentOf(0.995), 99)
  assert.equal(percentOf(0.99), 99)
  assert.equal(percentOf(0.5), 50)
  assert.equal(percentOf(0), 0)
  assert.equal(percentOf(-0.2), 0)
  assert.equal(percentOf(Number.NaN), 0)
  assert.equal(percentOf(1.0), 100)
  assert.equal(percentOf(1.25), 100)

  assert.equal(incompleteFraction(BYTES_DONE, BYTES_TOTAL), 0.99)
  assert.equal(percentOf(incompleteFraction(BYTES_DONE, BYTES_TOTAL)), 99)
  assert.equal(incompleteFraction(BYTES_TOTAL, BYTES_TOTAL), 1)
  assert.equal(percentOf(incompleteFraction(BYTES_TOTAL, BYTES_TOTAL)), 100)
  assert.equal(incompleteFraction(0, BYTES_TOTAL), 0)
  assert.equal(incompleteFraction(10, 0), undefined)
})

test("byteProgress, fetchedWords, fractionOf, and countWords show remaining bytes instead of bare 6.5GB of 6.5GB", async () => {
  const { percentOf } = await loadTs("panels/format.ts")
  const { byteProgress, countWords } = await loadTs("panels/runs/words.ts")
  const { clientFraction, fetchedWords, fractionOf } = await loadTs("panels/machines/activity.ts")

  assert.equal(byteProgress(BYTES_DONE, BYTES_TOTAL), "6.5GB of 6.5GB (983KB left)")
  assert.equal(byteProgress(BYTES_TOTAL, BYTES_TOTAL), "6.5GB of 6.5GB")
  assert.equal(byteProgress(2_100_000_000, 7_000_000_000), "2.1GB of 7.0GB")

  const op = {
    id: "dl-1",
    kind: "download",
    subject: "qwen/qwen-image",
    bytes_done: BYTES_DONE,
    bytes_total: BYTES_TOTAL,
    bytes_here: 0,
    started_at_ms: 1000,
    runs: [1],
    names: ["FIR-1"],
  }
  assert.equal(fractionOf(op), 0.99)
  assert.equal(percentOf(fractionOf(op)), 99)
  assert.equal(fetchedWords(op), "6.5GB of 6.5GB (983KB left)")

  const doneOp = { ...op, bytes_done: BYTES_TOTAL }
  assert.equal(fractionOf(doneOp), 1)
  assert.equal(percentOf(fractionOf(doneOp)), 100)
  assert.equal(fetchedWords(doneOp), "6.5GB of 6.5GB")

  assert.equal(
    countWords({
      stage: "downloading",
      completed: 0,
      total: 0,
      bytes_done: BYTES_DONE,
      bytes_total: BYTES_TOTAL,
      step_ms: 0,
      step_steady_ms: 0,
      at_ms: 1000,
    }),
    "6.5GB of 6.5GB (983KB left)"
  )
  assert.equal(
    countWords({
      stage: "compiling",
      completed: 0,
      total: 0,
      bytes_done: 0,
      bytes_total: 0,
      stage_fraction: 0.99985,
      step_ms: 0,
      step_steady_ms: 0,
      at_ms: 1000,
    }),
    "99%"
  )
  assert.equal(
    countWords({
      stage: "compiling",
      completed: 0,
      total: 0,
      bytes_done: 0,
      bytes_total: 0,
      stage_fraction: 1.0,
      step_ms: 0,
      step_steady_ms: 0,
      at_ms: 1000,
    }),
    "100%"
  )

  assert.equal(clientFraction({ running: true, step: 999, steps: 1000, function: "f", client: "c", bytes_left: 0 }), 0.99)
  assert.equal(clientFraction({ running: true, step: 1000, steps: 1000, function: "f", client: "c", bytes_left: 0 }), 1)
})

test("runCancelTarget, operationCancelTargets, and isTargetCanceling resolve cancellable runs and operations", async () => {
  const { isTargetCanceling, operationCancelTargets, runCancelTarget } = await loadTs("panels/machines/activity.ts")

  const projectRun = {
    id: "run-42",
    project_id: "proj-1",
    number: 42,
    name: "FIR-42",
    kind: "call",
    status: "in_progress",
    cancel_requested: false,
    target: "flux/generate",
    created_at_ms: 1000,
    output: [],
  }
  const maintJob = {
    id: "job-7",
    project_id: null,
    number: 7,
    name: "",
    kind: "install",
    status: "queued",
    cancel_requested: false,
    target: "cozy/install",
    created_at_ms: 1000,
    output: [],
  }
  const settledRun = { ...projectRun, id: "run-43", number: 43, status: "completed" }

  assert.deepEqual(runCancelTarget(projectRun), {
    key: "run-42",
    project: "proj-1",
    run: "run-42",
    label: "run FIR-42",
  })
  assert.deepEqual(runCancelTarget(maintJob), {
    key: "job-7",
    project: null,
    run: "job-7",
    label: "cozy/install",
  })
  assert.equal(runCancelTarget(settledRun), null)

  const doing = [
    { kind: "run", key: "run proj-1 42", run: projectRun },
    { kind: "run", key: "run  7", run: maintJob },
    { kind: "run", key: "run proj-1 43", run: settledRun },
  ]

  const ownDownload = {
    id: "dl-own",
    kind: "download",
    subject: "qwen/qwen-image",
    bytes_done: BYTES_DONE,
    bytes_total: BYTES_TOTAL,
    bytes_here: 0,
    started_at_ms: 1000,
    runs: [42, 43],
    names: ["FIR-42", "FIR-43"],
    project: "proj-1",
  }
  assert.deepEqual(operationCancelTargets(ownDownload, doing), [
    { key: "run-42", project: "proj-1", run: "run-42", label: "run FIR-42" },
  ])

  const otherProjectDownload = {
    ...ownDownload,
    id: "dl-other",
    runs: [],
    names: [],
    unnamed: 2,
    project: null,
  }
  assert.deepEqual(operationCancelTargets(otherProjectDownload, doing), [])

  const target = runCancelTarget(projectRun)
  assert.equal(isTargetCanceling(target, doing, new Set()), false)
  assert.equal(isTargetCanceling(target, doing, new Set(["run-42"])), true)
  const confirmedDoing = [{ kind: "run", key: "run proj-1 42", run: { ...projectRun, cancel_requested: true } }]
  assert.equal(isTargetCanceling(target, confirmedDoing, new Set()), true)
})

test("MachineTabs dropdown renders inline cancel button with optimistic Canceling… feedback and rollback", () => {
  const src = fs.readFileSync(path.join(srcDir, "panels/machines/MachineTabs.tsx"), "utf8")
  assert.match(src, /className="row-cancel"/)
  assert.match(src, /type="button"/)
  assert.match(src, /aria-label="Cancel run"/)
  assert.match(src, /title="Cancel"/)
  assert.match(src, /event\.preventDefault\(\)/)
  assert.match(src, /event\.stopPropagation\(\)/)
  assert.match(src, /client\.cancelRun\(/)
  assert.match(src, /client\.cancelJob\(/)
  assert.match(src, /operationCancelTargets\(/)
  assert.match(src, /Canceling…/)
  assert.match(src, /say\(`Couldn't cancel \$\{cancelTarget\.label\}`/)

  const css = fs.readFileSync(path.join(srcDir, "ui/app.css"), "utf8")
  assert.match(css, /\.activity \.doing \.row-end\s*\{/)
  assert.match(css, /\.activity \.doing \.row-cancel\s*\{/)
})

test("Web UI and Rust progress sites never round incomplete progress up to 100%", () => {
  const webFiles = [
    "panels/common.tsx",
    "panels/runs/words.ts",
    "panels/FileDrop.tsx",
    "canvas/RunFace.tsx",
    "canvas/Media.tsx",
    "canvas/board/presentation.ts",
    "canvas/timeline/VideoEditor.tsx",
    "canvas/TakeProgress.tsx",
  ]
  for (const rel of webFiles) {
    const src = fs.readFileSync(path.join(srcDir, rel), "utf8")
    assert.ok(src.includes("percentOf("), `${rel} should use shared percentOf helper`)
    assert.doesNotMatch(
      src,
      /Math\.round\([^)]*(?:fraction|rendering|moving\.done|whole|stage_fraction)[^)]*\*\s*100\)/,
      `${rel} must not use Math.round(... * 100) for progress`
    )
  }

  const outputsRs = fs.readFileSync(path.join(repoDir, "crates/calcifer/src/outputs.rs"), "utf8")
  assert.match(outputsRs, /if done < total\s*\{\s*\(done as f64 \/ total as f64\)\.min\(0\.99\)/)

  const jobsRs = fs.readFileSync(path.join(repoDir, "crates/calcifer/src/project/jobs.rs"), "utf8")
  assert.match(jobsRs, /\(share \* 100\.0\)\.floor\(\)\.min\(99\.0\)/)
  assert.match(jobsRs, /if done < total && done_text == total_text/)

  const cliOutputRs = fs.readFileSync(path.join(repoDir, "crates/cli/src/output.rs"), "utf8")
  assert.match(cliOutputRs, /pub\(crate\) fn percent\(fraction: f64\) -> u64/)
  assert.match(cliOutputRs, /\(fraction \* 100\.0\)\.floor\(\)\.min\(99\.0\)/)
  assert.match(cliOutputRs, /pub\(crate\) fn byte_progress\(/)

  for (const rel of ["crates/cli/src/run/list.rs", "crates/cli/src/run/follow.rs", "crates/cli/src/run/watch.rs"]) {
    const src = fs.readFileSync(path.join(repoDir, rel), "utf8")
    assert.ok(src.includes("output::percent("), `${rel} should use output::percent`)
  }
})
