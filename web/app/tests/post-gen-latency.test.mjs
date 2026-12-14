import assert from "node:assert/strict"
import fs from "node:fs"
import { createRequire, stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const require = createRequire(path.join(appDir, "package.json"))

let ts = null
try {
  ts = require("typescript")
} catch {
  // Bare worktree without node_modules: fall back to Node's built-in TS stripping for pure-TS modules.
}

if (typeof globalThis.addEventListener !== "function") globalThis.addEventListener = () => {}
if (typeof globalThis.removeEventListener !== "function") globalThis.removeEventListener = () => {}
if (typeof globalThis.window === "undefined") globalThis.window = globalThis
if (typeof globalThis.document === "undefined") globalThis.document = { visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
if (typeof globalThis.location === "undefined") globalThis.location = { origin: "http://127.0.0.1:8080", reload() {} }

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-post-gen-latency-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const stubFiles = new Map()
function writeStub(name, body) {
  if (stubFiles.has(name)) return stubFiles.get(name)
  const target = path.join(tmpDir, "__stubs__", `${name}.mjs`)
  fs.mkdirSync(path.dirname(target), { recursive: true })
  fs.writeFileSync(target, body)
  stubFiles.set(name, target)
  return target
}

const compiled = new Map()
function compileTs(filename) {
  if (compiled.has(filename)) return compiled.get(filename)
  if (!filename.startsWith(path.join(appDir, "src") + path.sep)) return filename
  const rel = path.relative(path.join(appDir, "src"), filename)
  const target = path.join(tmpDir, rel.replace(/\.tsx?$/, ".mjs"))
  compiled.set(filename, target)
  let source = fs.readFileSync(filename, "utf8")
  // Observe Bridge's unchanged production implementation without exporting it in the product (same as project-presence.mjs).
  if (filename.endsWith("/app/Connection.tsx")) source += "\nexport { Bridge };\n"

  let outputText
  if (ts) {
    outputText = ts.transpileModule(source, {
      compilerOptions: {
        target: ts.ScriptTarget.ES2022,
        module: ts.ModuleKind.ESNext,
        jsx: ts.JsxEmit.ReactJSX,
      },
    }).outputText
  } else {
    // Strip unused JSX module imports when running without typescript installed.
    if (filename.endsWith("/app/Connection.tsx")) {
      source = source
        .replace(/^import \{ revokeProjectMedia \} from "\.\.\/canvas\/Media".*$/m, "const revokeProjectMedia = () => {}")
        .replace(/^import \{ clearSteady \} from "\.\.\/canvas\/RunFace".*$/m, "const clearSteady = () => {}")
        .replace(/^import \{ notes \} from "\.\.\/ui\/notes".*$/m, "const notes = { set() {} }")
    }
    outputText = stripTypeScriptTypes(source, { mode: "transform" })
  }

  outputText = outputText.replace(/\bfrom\s+(["'])([^"']+)\1(\s+with\s*\{[^}]*\})?/g, (whole, quote, specifier, attrs = "") => {
    if (specifier.endsWith(".css")) return whole
    let resolved
    if (specifier.startsWith(".")) {
      const base = path.resolve(path.dirname(filename), specifier)
      // JSON imports such as RunFace's stage labels are data. Leave the
      // original file intact and use Node's native JSON module loader.
      if (base.endsWith(".json")) return `from ${quote}${pathToFileURL(base).href}${quote} with { type: "json" }`
      const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
      if (!found) return whole
      resolved = compileTs(found)
    } else if (ts) {
      resolved = require.resolve(specifier)
      if (resolved.endsWith(".cjs") && fs.existsSync(resolved.slice(0, -4) + ".js")) resolved = resolved.slice(0, -4) + ".js"
    } else if (specifier === "@tanstack/react-query") {
      resolved = writeStub("react-query", "export class QueryClient {}\nexport const keepPreviousData = (x) => x;\nexport const queryOptions = (x) => x;\n")
    } else if (specifier === "react") {
      resolved = writeStub("react", "export const createContext = () => ({ Provider: null }); export const useContext = () => null; export const useSyncExternalStore = (_s, g) => g();\n")
    } else {
      return whole
    }
    return `from ${quote}${pathToFileURL(resolved).href}${quote}${attrs}`
  })
  outputText = outputText.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
  fs.mkdirSync(path.dirname(target), { recursive: true })
  fs.writeFileSync(target, outputText)
  return target
}

const loadTs = (rel) => import(pathToFileURL(compileTs(path.join(appDir, "src", rel))).href)

const thumbs = await loadTs("api/thumbs.ts")
const { Bridge } = await loadTs("app/Connection.tsx")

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
  let started = 0
  let resolveSecond
  const second = new Promise((res) => { resolveSecond = res })
  let asked
  asked = thumbs.asking(project, sha, `/v1/projects/${project}/thumbs/${sha}`, () => {
    calls++
    if (calls === 1) {
      // Simulate SSE thumb event arriving while the first HTTP 202 response is still in flight.
      thumbs.heardThumb({ type: "thumb", project, sha256: sha })
      started = performance.now()
      asked.pending()
    } else if (calls === 2) {
      resolveSecond(performance.now())
      // A second 202 with no new thumb event must NOT tight-loop; it sleeps thumbWait(1).
      asked.pending()
    }
  })

  asked.start()
  const at = await second
  assert.ok(at - started < 100, `expected immediate retry, took ${at - started}ms`)
  // Give microtasks a chance to flush and confirm no tight loop occurred.
  await new Promise((res) => setTimeout(res, 25))
  assert.equal(calls, 2)
  asked.stop()
})

test("asking() retries immediately when project.vault arrives while 202 is in flight", async () => {
  const project = "proj-vault-race"
  const sha = "sha256:" + "b".repeat(64)
  let calls = 0
  let started = 0
  let resolveSecond
  const second = new Promise((res) => { resolveSecond = res })
  let asked
  asked = thumbs.asking(project, sha, `/v1/projects/${project}/thumbs/${sha}`, () => {
    calls++
    if (calls === 1) {
      thumbs.heardThumb({ type: "project.vault", id: project, state: "unlocked" })
      started = performance.now()
      asked.pending()
    } else if (calls === 2) {
      resolveSecond(performance.now())
    }
  })

  asked.start()
  const at = await second
  assert.ok(at - started < 100, `expected immediate vault retry, took ${at - started}ms`)
  assert.equal(calls, 2)
  asked.stop()
})

function makeBridgeHarness(initialState) {
  let state = initialState
  const readCalls = []
  let wholeCalls = 0
  const waiters = []
  const notify = () => { while (waiters.length) waiters.shift()() }
  const waitCall = (pred) => new Promise((res) => {
    const check = () => { if (pred()) res(); else waiters.push(check) }
    check()
  })
  const queries = {
    getQueryCache: () => ({
      find: () => ({ getObserversCount: () => 1, promise: null, invalidate() {} }),
      findAll: () => [],
    }),
    getQueryData: () => state,
    setQueryData: (_key, updater) => {
      state = typeof updater === "function" ? updater(state) : updater
    },
    refetchQueries: async () => {
      wholeCalls++
      readCalls.push({ whole: true, at: performance.now() })
      notify()
    },
  }
  const client = {
    readAssets: async (_id, names) => {
      readCalls.push({ whole: false, names: [...names], at: performance.now() })
      notify()
      return { found: [], heads: [] }
    },
    projectHead: async () => undefined,
    allowProject() {},
    retireProject() {},
  }
  const bridge = new Bridge(queries, client, () => {})
  return { bridge, readCalls, waitCall, setState: (next) => { state = next }, getWholeCalls: () => wholeCalls }
}

test("Bridge bypasses READ_GAP_MS once for targeted landing newest absent version, then coalesces repeated bursts", async () => {
  const id = "proj-bridge-landing"
  const h = makeBridgeHarness({
    assets: [{ name: "hero", prefixes: [{ number: 1, main: { sha256: "sha256:111", absent: true } }] }],
  })

  // First read (ProjectChanged #1) runs immediately (`baseDelay === 0`) and records v1(absent: true).
  h.bridge.changed(id, { assets: ["hero"] })
  await h.waitCall(() => h.readCalls.length === 1)
  const t1 = h.readCalls[0].at

  // Second read (ProjectChanged #2) arrives right away while newest version v1 is still absent -> one-shot fast bypass (< 120ms, not 250ms).
  h.bridge.changed(id, { assets: ["hero"] })
  await h.waitCall(() => h.readCalls.length === 2)
  const dtFast = h.readCalls[1].at - t1
  assert.ok(dtFast < 120, `expected landing newest absent version to bypass READ_GAP_MS, took ${dtFast.toFixed(1)}ms`)

  // Repeated SSE burst while v1 stays absent (e.g. a permanently remote `stays` asset) MUST coalesce under READ_GAP_MS!
  const t2 = h.readCalls[1].at
  h.bridge.changed(id, { assets: ["hero"] })
  await h.waitCall(() => h.readCalls.length === 3)
  const dtCoalesced = h.readCalls[2].at - t2
  assert.ok(dtCoalesced >= 180, `expected repeated burst on same absent version to coalesce under READ_GAP_MS, took ${dtCoalesced.toFixed(1)}ms`)
  h.bridge.forgetProject(id)
})

test("Bridge preserves READ_GAP_MS coalescing for historical absent v1 and for held.whole refreshes", async () => {
  const id = "proj-bridge-coalesce"
  const h = makeBridgeHarness({
    assets: [
      {
        name: "hero",
        prefixes: [
          { number: 1, main: { sha256: "sha256:old", absent: true } },
          { number: 2, main: { sha256: "sha256:new", absent: false } },
        ],
      },
      {
        name: "remote",
        prefixes: [{ number: 1, main: { sha256: "sha256:rem", absent: true } }],
      },
    ],
  })

  // Kick off an initial read so held.read is recent.
  h.bridge.changed(id, { assets: ["hero"] })
  await h.waitCall(() => h.readCalls.length === 1)
  const t1 = h.readCalls[0].at

  // Historical absent v1 on hero (v2 is present) MUST NOT bypass READ_GAP_MS.
  h.bridge.changed(id, { assets: ["hero"] })
  await h.waitCall(() => h.readCalls.length === 2)
  const dtHistorical = h.readCalls[1].at - t1
  assert.ok(dtHistorical >= 180, `expected historical absent v1 to coalesce under READ_GAP_MS, took ${dtHistorical.toFixed(1)}ms`)

  // Whole-project refresh (`held.whole`) MUST NOT bypass READ_GAP_MS even though `remote` has an absent newest version.
  const t2 = h.readCalls[1].at
  h.bridge.changed(id, {})
  await h.waitCall(() => h.readCalls.length === 3)
  const dtWhole = h.readCalls[2].at - t2
  assert.equal(h.getWholeCalls(), 1)
  assert.ok(dtWhole >= 180, `expected held.whole refresh to coalesce under READ_GAP_MS, took ${dtWhole.toFixed(1)}ms`)
  h.bridge.forgetProject(id)
})
