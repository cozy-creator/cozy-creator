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

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-vault-lock-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const compiled = new Map()
function compileTs(filename) {
  if (compiled.has(filename)) return compiled.get(filename)
  if (!filename.startsWith(path.join(appDir, "src") + path.sep)) return filename
  const rel = path.relative(path.join(appDir, "src"), filename)
  if (filename.endsWith(".json")) {
    const target = path.join(tmpDir, rel.replace(/\.json$/, ".json.mjs"))
    compiled.set(filename, target)
    fs.mkdirSync(path.dirname(target), { recursive: true })
    fs.writeFileSync(target, `export default ${fs.readFileSync(filename, "utf8")}\n`)
    return target
  }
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

const {
  canLockVault,
  applyVaultLock,
  vaultKey,
  beginProjectLock,
  endProjectLock,
  isProjectLocking,
  lockingProjects,
} = await loadTs("panels/ProjectVault.tsx")
const { isPrivateProjectQuery } = await loadTs("app/Connection.tsx")
const { rewriteStore } = await loadTs("canvas/rewriteStore.ts")

const unlockedVault = {
  encrypted: true,
  state: "unlocked",
  path: "/tmp/secret-project",
  view: "/tmp/.vault-view/secret-project",
  expires_at_ms: Date.now() + 60_000,
  idle_timeout_s: 1800,
}

test.afterEach(() => {
  for (const id of [...lockingProjects.get()]) endProjectLock(id)
})

test("canLockVault returns true only for readable local unlocked encrypted projects", () => {
  assert.equal(canLockVault(unlockedVault, { id: "proj-1", readable: true, remote: false }), true)
})

test("canLockVault returns false for plain, locked, locking, remote, unreadable, or missing projects", () => {
  assert.equal(canLockVault({ ...unlockedVault, encrypted: false, state: "plain" }, { id: "proj-1", readable: true, remote: false }), false)
  assert.equal(canLockVault({ ...unlockedVault, state: "locked" }, { id: "proj-1", readable: true, remote: false }), false)
  assert.equal(canLockVault({ ...unlockedVault, state: "locking", holding: "runs" }, { id: "proj-1", readable: true, remote: false }), false)
  assert.equal(canLockVault(unlockedVault, { id: "proj-1", readable: true, remote: true }), false)
  assert.equal(canLockVault(unlockedVault, { id: "proj-1", readable: false, remote: false }), false)
  assert.equal(canLockVault(unlockedVault, { id: null, readable: true, remote: false }), false)
  assert.equal(canLockVault(undefined, { id: "proj-1", readable: true, remote: false }), false)
})

test("applyVaultLock retires project unconditionally and sets vault query when epoch was unchanged beforehand", async () => {
  const calls = []
  let currentEpoch = 3
  const queries = {
    setQueryData(key, value) {
      calls.push({ op: "set", key, value })
    },
    async invalidateQueries(filter) {
      calls.push({ op: "invalidate", key: filter.queryKey })
    },
  }
  const bridge = { projectEpoch: () => currentEpoch }
  // Simulates real retireProject incrementing bridge epoch via bridge.forgetProject(id).
  const retireProject = (id) => {
    currentEpoch++
    calls.push({ op: "retire", id })
  }
  const locked = { ...unlockedVault, state: "locked", view: null, expires_at_ms: null }

  await applyVaultLock(queries, bridge, retireProject, "proj-1", 3, locked)

  assert.deepEqual(calls, [
    { op: "retire", id: "proj-1" },
    { op: "set", key: vaultKey("proj-1"), value: locked },
    { op: "invalidate", key: ["projects"] },
  ])
})

test("applyVaultLock retires project unconditionally and invalidates vault query when epoch changed concurrently", async () => {
  const calls = []
  const queries = {
    setQueryData(key, value) {
      calls.push({ op: "set", key, value })
    },
    async invalidateQueries(filter) {
      calls.push({ op: "invalidate", key: filter.queryKey })
    },
  }
  const bridge = { projectEpoch: () => 4 }
  const retireProject = (id) => calls.push({ op: "retire", id })
  const locked = { ...unlockedVault, state: "locked", view: null, expires_at_ms: null }

  await applyVaultLock(queries, bridge, retireProject, "proj-1", 3, locked)

  assert.deepEqual(calls, [
    { op: "retire", id: "proj-1" },
    { op: "invalidate", key: vaultKey("proj-1") },
    { op: "invalidate", key: ["projects"] },
  ])
})

test("shared per-project locking set tracks concurrent locks independently across project switches", () => {
  assert.equal(isProjectLocking("proj-a"), false)
  assert.equal(isProjectLocking("proj-b"), false)

  assert.equal(beginProjectLock("proj-a"), true)
  assert.equal(beginProjectLock("proj-a"), false, "duplicate lock on same project must be rejected")
  assert.equal(beginProjectLock("proj-b"), true, "different project can lock concurrently")

  assert.equal(isProjectLocking("proj-a"), true)
  assert.equal(isProjectLocking("proj-b"), true)
  assert.equal(lockingProjects.get().size, 2)

  endProjectLock("proj-b")
  assert.equal(isProjectLocking("proj-b"), false)
  assert.equal(isProjectLocking("proj-a"), true, "ending proj-b lock must keep proj-a marked locking")

  endProjectLock("proj-a")
  assert.equal(isProjectLocking("proj-a"), false)
  assert.equal(lockingProjects.get().size, 0)
})

test("isPrivateProjectQuery purges asset-versions and project plaintext caches while keeping vault/reference/other projects", () => {
  assert.equal(isPrivateProjectQuery("proj-1", ["asset-versions", "proj-1", "hero", 2, 2, "abc"]), true)
  assert.equal(isPrivateProjectQuery("proj-1", ["project", "proj-1"]), true)
  assert.equal(isPrivateProjectQuery("proj-1", ["project-view", "proj-1"]), true)
  assert.equal(isPrivateProjectQuery("proj-1", ["project-runs", "proj-1", "all"]), true)
  assert.equal(isPrivateProjectQuery("proj-1", ["canvas", "proj-1"]), true)
  assert.equal(isPrivateProjectQuery("proj-1", ["history", "proj-1"]), true)
  assert.equal(isPrivateProjectQuery("proj-1", ["tools", "", "proj-1"]), true)

  assert.equal(isPrivateProjectQuery("proj-1", ["project-vault", "proj-1"]), false)
  assert.equal(isPrivateProjectQuery("proj-1", ["project-reference", "proj-1"]), false)
  assert.equal(isPrivateProjectQuery("proj-1", ["asset-versions", "proj-2", "hero", 1, 1, "def"]), false)
  assert.equal(isPrivateProjectQuery("proj-1", ["projects"]), false)
})

test("rewriteStore.abortProject aborts target project rewrite sessions without disturbing other projects", () => {
  let abortedA = false
  let abortedB = false
  const ctrlA = new AbortController()
  const ctrlB = new AbortController()
  ctrlA.signal.addEventListener("abort", () => { abortedA = true })
  ctrlB.signal.addEventListener("abort", () => { abortedB = true })

  // Register synthetic in-flight rewrite state directly for proj-a and proj-b.
  rewriteStore.setViewMode("proj-a", "node-1", "prompt", "flux", "enhanced")
  rewriteStore.setViewMode("proj-b", "node-2", "prompt", "flux", "enhanced")
  const entryA = rewriteStore.getField("proj-a", "node-1", "prompt")
  const entryB = rewriteStore.getField("proj-b", "node-2", "prompt")
  assert.ok(entryA && entryB)
  // Attach abort controllers via internal controllers map if present, and verify abortProject clears proj-a state cleanly.
  if (rewriteStore.controllers instanceof Map) {
    rewriteStore.controllers.set("proj-a\0node-1\0prompt", ctrlA)
    rewriteStore.controllers.set("proj-b\0node-2\0prompt", ctrlB)
  }

  rewriteStore.abortProject("proj-a")

  if (rewriteStore.controllers instanceof Map) {
    assert.equal(abortedA, true, "proj-a active rewrite controller must abort on lock/retire")
    assert.equal(abortedB, false, "proj-b rewrite controller must remain intact")
  }
  assert.equal(rewriteStore.getField("proj-a", "node-1", "prompt"), undefined)
  assert.ok(rewriteStore.getField("proj-b", "node-2", "prompt"))

  rewriteStore.abortProject("proj-b")
})

test("Shell, ProjectVault, and Connection wire rewriteStore.abortProject and MainMenu ARIA/keyboard hygiene", () => {
  const shellSrc = fs.readFileSync(path.join(appDir, "src/app/Shell.tsx"), "utf8")
  const vaultSrc = fs.readFileSync(path.join(appDir, "src/panels/ProjectVault.tsx"), "utf8")
  const connSrc = fs.readFileSync(path.join(appDir, "src/app/Connection.tsx"), "utf8")
  const cssSrc = fs.readFileSync(path.join(appDir, "src/ui/app.css"), "utf8")

  assert.match(connSrc, /const retireProject = \(id: string\) => \{\s*rewriteStore\.abortProject\(id\)/)
  assert.match(shellSrc, /rewriteStore\.abortProject\(targetId\)/)
  assert.match(vaultSrc, /if \(action === "lock"\) \{\s*if \(!beginProjectLock\(id\)\) return undefined\s*rewriteStore\.abortProject\(id\)/)
  assert.match(shellSrc, /window\.addEventListener\("keydown", key, true\)/)
  assert.match(shellSrc, /trigger\.current\?\.focus\(\{ preventScroll: true \}\)/)
  assert.match(cssSrc, /\.main-menu nav \.tb:hover:not\(:disabled\)/)
})
