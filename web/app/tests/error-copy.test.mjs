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

if (typeof globalThis.addEventListener !== "function") globalThis.addEventListener = () => {}
if (typeof globalThis.removeEventListener !== "function") globalThis.removeEventListener = () => {}
if (typeof globalThis.window === "undefined") globalThis.window = globalThis
if (typeof globalThis.document === "undefined") globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
if (typeof globalThis.location === "undefined") globalThis.location = { origin: "http://127.0.0.1:8080", reload() {} }

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-error-copy-"))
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

const { formatRenderFailure, formatErrorNotice, looksTechnical } = await loadTs("ui/errorCopy.ts")
const { ApiError } = await loadTs("api/client.ts")
const notes = await loadTs("ui/notes.ts")

const SHA = "0d9637ef3fe082b2a8384238cf9dfbc9d14673fbea8d157085bcfb60a76c14d5"

test.afterEach(() => {
  notes.clearHistory()
  notes.close()
})

test("formatRenderFailure translates absent TensorFS object into crisp headline and preserves full diagnostics", () => {
  const raw = `shot_1: minimax-h3-fl2va (50 blocks) execution failed: weight resolution failed: read transformer_ref.transformer_blocks.0.adaln_proj.table: TensorFS object ${SHA} is absent (not downloaded locally)`
  const formatted = formatRenderFailure("shot_1", {
    kind: "unavailable",
    code: "version_failed",
    cause: "missing_weights",
    message: raw,
    metadata: { run: "calm-river", machine: "pluto", origin: "runtime" },
  })

  assert.equal(formatted.category, "missing_weights")
  assert.equal(formatted.headline, "shot_1 didn't render — model weights weren't fully downloaded on the machine.")
  assert.equal(formatted.retryable, true)
  assert.equal(formatted.headline.includes(SHA), false)
  assert.equal(formatted.headline.includes("transformer_blocks"), false)
  assert.ok(formatted.technical)
  assert.match(formatted.technical, new RegExp(SHA))
  assert.match(formatted.technical, /code: version_failed/)
  assert.match(formatted.technical, /cause: missing_weights/)
  assert.match(formatted.technical, /run: calm-river on pluto/)
  assert.equal(formatted.copy, formatted.technical)

  // Also classifies cleanly when cause is omitted (legacy Calcifer or persisted project.db failure).
  const legacy = formatRenderFailure("shot_1", {
    kind: "unavailable",
    code: "version_failed",
    message: raw,
  })
  assert.equal(legacy.category, "missing_weights")
  assert.equal(legacy.headline, "shot_1 didn't render — model weights weren't fully downloaded on the machine.")
  assert.equal(legacy.retryable, true)
})

test("formatRenderFailure translates GPU OOM errors cleanly with Retry", () => {
  const formatted = formatRenderFailure("hero_shot", {
    kind: "unavailable",
    code: "version_failed",
    cause: "device_out_of_memory",
    message: "hero_shot: cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY (CUresult 2)",
    metadata: { run: 19, machine: "gpu-box" },
  })

  assert.equal(formatted.category, "out_of_memory")
  assert.equal(formatted.headline, "hero_shot didn't render — the GPU ran out of memory.")
  assert.equal(formatted.retryable, true)
  assert.match(formatted.technical, /CUDA_ERROR_OUT_OF_MEMORY/)
  assert.match(formatted.technical, /cause: device_out_of_memory/)
  assert.match(formatted.technical, /run: 19 on gpu-box/)
})

test("formatRenderFailure translates network/download, disk full, and access denied failures", () => {
  const net = formatRenderFailure("clip_a", {
    kind: "unavailable",
    code: "version_failed",
    cause: "model_download_failed",
    message: "clip_a: TRANSFER_FAILED: connection reset by peer while fetching weights",
  })
  assert.equal(net.category, "download_failed")
  assert.equal(net.headline, "clip_a didn't render — couldn't download model weights.")
  assert.equal(net.retryable, true)

  const disk = formatRenderFailure("clip_b", {
    kind: "capacity",
    code: "version_failed",
    cause: "machine_disk_full",
    message: "clip_b: No space left on device (os error 28)",
  })
  assert.equal(disk.category, "disk_full")
  assert.equal(disk.headline, "clip_b didn't render — the machine ran out of disk space.")
  assert.equal(disk.retryable, false)

  const denied = formatRenderFailure("clip_c", {
    kind: "forbidden",
    code: "version_failed",
    message: "clip_c: HTTP 403 Forbidden from tensorhub.dev/api/v1/models/private",
  })
  assert.equal(denied.category, "access_denied")
  assert.equal(denied.headline, "clip_c didn't render — access denied to a private model on TensorHub.")
  assert.equal(denied.retryable, false)
})

test("formatRenderFailure summarizes generic internal traces / SHA-256 errors and keeps short validation messages direct", () => {
  const trace = formatRenderFailure("shot_9", {
    kind: "unavailable",
    code: "version_failed",
    cause: "execution_failed",
    message: `shot_9: minimax-h3 execution failed: crates/strassen/src/kernel.rs:412 panicked at object ${SHA}`,
  })
  assert.equal(trace.category, "execution_failed")
  assert.equal(trace.headline, "shot_9 didn't render — the model failed while generating.")
  assert.equal(trace.retryable, true)
  assert.equal(trace.headline.includes(SHA), false)
  assert.match(trace.technical, /kernel\.rs:412/)

  const validation = formatRenderFailure("shot_2", {
    kind: "validation",
    code: "version_failed",
    cause: "invalid_input",
    message: "shot_2: prompt is required",
  })
  assert.equal(validation.category, "human")
  assert.equal(validation.headline, "shot_2 didn't render: prompt is required")
  assert.equal(validation.technical, undefined)
  assert.equal(validation.retryable, false)
  assert.match(validation.copy, /cause: invalid_input/)

  const aspect = formatRenderFailure("shot_3", {
    kind: "unavailable",
    code: "version_failed",
    message: "shot_3: aspect ratio not supported",
  })
  assert.equal(aspect.category, "human")
  assert.equal(aspect.headline, "shot_3 didn't render: aspect ratio not supported")
  assert.equal(aspect.technical, undefined)
})

test("formatRenderFailure preserves MACHINE_LOST retry behavior", () => {
  const lost = formatRenderFailure("shot_4", {
    kind: "unavailable",
    code: "machine_lost",
    message: "pluto shut itself down while rendering shot_4",
  })
  assert.equal(lost.category, "machine_lost")
  assert.equal(lost.headline, "pluto shut itself down while rendering shot_4")
  assert.equal(lost.retryable, true)
})

test("formatErrorNotice and notes.say keep human import errors verbatim while sanitizing cryptic errors", () => {
  const importErr = new ApiError(400, {
    kind: "validation",
    code: "import_failed",
    message: "This file isn't an image, video or sound file.",
  })
  const humanNotice = formatErrorNotice("notes.txt", importErr)
  assert.equal(humanNotice.category, "human")
  assert.equal(humanNotice.headline, "notes.txt: This file isn't an image, video or sound file.")
  assert.equal(humanNotice.technical, undefined)
  assert.match(humanNotice.copy, /code: import_failed/)

  const rawTensorErr = new ApiError(503, {
    kind: "unavailable",
    code: "version_failed",
    cause: "missing_weights",
    message: `TensorFS object ${SHA} is absent (not downloaded locally)`,
  })
  const noteId = notes.say("Couldn't render shot_1", rawTensorErr)
  const note = notes.notes.get().find((item) => item.id === noteId)
  assert.ok(note)
  assert.equal(note.message, "Couldn't render shot_1 — model weights weren't fully downloaded on the machine.")
  assert.equal(note.message.includes(SHA), false)
  assert.ok(note.technical)
  assert.match(note.technical, new RegExp(SHA))
  assert.equal(notes.details(note), note.technical)
  assert.equal(notes.hasMore(note), true)

  // Expanded state cleans up cleanly on dismiss.
  notes.expanded.add(noteId)
  notes.dismiss(noteId, { viewed: true })
  assert.equal(notes.expanded.has(noteId), false)
})

test("looksTechnical accurately distinguishes raw diagnostics from human copy and versioned filenames", () => {
  assert.equal(looksTechnical("prompt is required"), false)
  assert.equal(looksTechnical("This file isn't an image, video or sound file."), false)
  assert.equal(looksTechnical("my_clip.v1.0.mp4"), false)
  assert.equal(looksTechnical("Couldn't import my_clip.v1.0.mp4"), false)
  assert.equal(looksTechnical(`TensorFS object ${SHA} is absent`), true)
  assert.equal(looksTechnical("read transformer_ref.transformer_blocks.0.adaln_proj.table"), true)
  assert.equal(looksTechnical("cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY"), true)
  assert.equal(looksTechnical("tensorfs::store::Error"), true)
})

test("bare 401 and 403 numbers never trigger false-positive access_denied classification", () => {
  const widthErr = formatRenderFailure("shot_1", {
    kind: "validation",
    code: "version_failed",
    message: "shot_1: width 403 must be divisible by 8",
  })
  assert.equal(widthErr.category, "human")
  assert.equal(widthErr.headline, "shot_1 didn't render: width 403 must be divisible by 8")
  assert.equal(widthErr.technical, undefined)

  const frameErr = formatRenderFailure("shot_2", {
    kind: "unavailable",
    code: "version_failed",
    message: "shot_2: frame 401 is out of range",
  })
  assert.equal(frameErr.category, "human")
  assert.equal(frameErr.headline, "shot_2 didn't render: frame 401 is out of range")
  assert.equal(frameErr.technical, undefined)

  const http401 = formatRenderFailure("shot_3", {
    kind: "unavailable",
    code: "version_failed",
    message: "shot_3: status 401 from tensorhub",
  })
  assert.equal(http401.category, "access_denied")
  assert.equal(http401.headline, "shot_3 didn't render — access denied to a private model on TensorHub.")
})

test("long or multi-line validation messages stay human and non-render notices use neutral wording", () => {
  const longValidation = formatRenderFailure("shot_1", {
    kind: "validation",
    code: "version_failed",
    message: "shot_1: Invalid settings:\n- width must be between 256 and 2048\n- height must be between 256 and 2048\n- duration must be 5 or 10 seconds\n- guidance scale must be positive for this tool",
  })
  assert.equal(longValidation.category, "human")
  assert.match(longValidation.headline, /Invalid settings/)
  assert.equal(longValidation.technical, undefined)

  const netNotice = formatErrorNotice("Couldn't save that move", new Error("request timed out"))
  assert.equal(netNotice.category, "download_failed")
  assert.equal(netNotice.headline, "Couldn't save that move — a network error occurred.")

  const permNotice = formatErrorNotice(
    "Couldn't rename shot_1",
    new ApiError(403, { kind: "forbidden", code: "permission_denied", message: "HTTP 403 Forbidden" }),
  )
  assert.equal(permNotice.category, "access_denied")
  assert.equal(permNotice.headline, "Couldn't rename shot_1 — permission was denied.")

  const genericNotice = formatErrorNotice(
    "Couldn't save the canvas view",
    new Error("panicked at crates/calcifer/src/view.rs:42"),
  )
  assert.equal(genericNotice.category, "execution_failed")
  assert.equal(genericNotice.headline, "Couldn't save the canvas view — something went wrong.")
  assert.equal(genericNotice.retryable, false)
})

test("runAction executes toast action strictly once even when invoked repeatedly during exit animation", () => {
  let runs = 0
  const id = notes.say("shot_1 didn't render — the GPU ran out of memory.", undefined, {
    action: { label: "Retry", run: () => { runs += 1 } },
    technical: "raw diagnostic",
  })
  const note = notes.notes.get().find((item) => item.id === id)
  assert.ok(note)

  assert.equal(notes.runAction(note), true)
  assert.equal(notes.runAction(note), false)
  assert.equal(notes.runAction(note), false)
  assert.equal(runs, 1)
  assert.equal(notes.notes.get().some((item) => item.id === id), false)
  assert.equal(notes.isUnviewed(id), false)
})
