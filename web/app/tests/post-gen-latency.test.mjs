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

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-post-gen-latency-"))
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

const thumbs = await loadTs("api/thumbs.ts")

test("thumbWait starts at 200ms and doubles up to 6400ms", () => {
  assert.equal(thumbs.thumbWait(1), 200)
  assert.equal(thumbs.thumbWait(2), 400)
  assert.equal(thumbs.thumbWait(3), 800)
  assert.equal(thumbs.thumbWait(4), 1600)
  assert.equal(thumbs.thumbWait(5), 3200)
  assert.equal(thumbs.thumbWait(6), 6400)
  assert.equal(thumbs.thumbWait(10), 6400)
})

test("asking() retries immediately when thumb SSE arrives while 202 is in flight", async () => {
  const project = "proj-race"
  const sha = "sha256:" + "a".repeat(64)
  let calls = 0
  let resolveSecond
  const second = new Promise((res) => { resolveSecond = res })
  let asked
  asked = thumbs.asking(project, sha, `/v1/projects/${project}/thumbs/${sha}`, () => {
    calls++
    if (calls === 1) {
      // Simulate SSE thumb event arriving while the first HTTP 202 response is still in flight.
      thumbs.heardThumb({ type: "thumb", project, sha256: sha })
      const started = performance.now()
      asked.pending()
      // Second call must happen immediately via microtask, not after thumbWait(1).
      void second.then((at) => {
        assert.ok(at - started < 100, `expected immediate retry, took ${at - started}ms`)
      })
    } else if (calls === 2) {
      resolveSecond(performance.now())
      // A second 202 with no new thumb event must NOT tight-loop; it sleeps thumbWait(1).
      asked.pending()
    }
  })

  asked.start()
  await second
  // Give microtasks a chance to flush and confirm no tight loop occurred.
  await new Promise((res) => setTimeout(res, 25))
  assert.equal(calls, 2)
  asked.stop()
})

test("asking() retries immediately when project.vault or resync arrives while 202 is in flight", async () => {
  const project = "proj-vault-race"
  const sha = "sha256:" + "b".repeat(64)
  let calls = 0
  let resolveSecond
  const second = new Promise((res) => { resolveSecond = res })
  let asked
  asked = thumbs.asking(project, sha, `/v1/projects/${project}/thumbs/${sha}`, () => {
    calls++
    if (calls === 1) {
      thumbs.heardThumb({ type: "project.vault", id: project, state: "unlocked" })
      asked.pending()
    } else if (calls === 2) {
      resolveSecond()
    }
  })

  asked.start()
  await second
  assert.equal(calls, 2)
  asked.stop()
})
