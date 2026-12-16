import fs from "node:fs"
import { createRequire } from "node:module"
import os from "node:os"
import path from "node:path"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
export const appDir = path.dirname(testsDir)
export const srcDir = path.join(appDir, "src")
export const repoRoot = path.resolve(appDir, "../..")

if (typeof globalThis.Element === "undefined") globalThis.Element = class Element {}
if (typeof globalThis.HTMLElement === "undefined") globalThis.HTMLElement = class HTMLElement extends globalThis.Element {}
if (typeof globalThis.window === "undefined") globalThis.window = globalThis
if (typeof globalThis.window.addEventListener !== "function") globalThis.window.addEventListener = () => {}
if (typeof globalThis.window.removeEventListener !== "function") globalThis.window.removeEventListener = () => {}
if (!globalThis.window.location) globalThis.window.location = { origin: "http://127.0.0.1:8080", reload() {} }
if (typeof globalThis.innerWidth === "undefined") globalThis.innerWidth = 1280
if (typeof globalThis.innerHeight === "undefined") globalThis.innerHeight = 800
if (typeof globalThis.requestAnimationFrame !== "function") globalThis.requestAnimationFrame = () => 0
if (typeof globalThis.cancelAnimationFrame !== "function") globalThis.cancelAnimationFrame = () => {}
if (typeof globalThis.document === "undefined") {
  globalThis.document = {
    visibilityState: "visible",
    activeElement: null,
    addEventListener() {},
    removeEventListener() {},
    querySelector() { return null },
    documentElement: { style: { setProperty() {} } },
    createElement() {
      return { style: {}, setAttribute() {}, addEventListener() {}, removeEventListener() {} }
    },
  }
}

const require = createRequire(path.join(appDir, "package.json"))
const ts = require("typescript")

const tmpDirs = []
process.on("exit", () => {
  for (const dir of tmpDirs) fs.rmSync(dir, { recursive: true, force: true })
})

export function createTsLoader({ stubs = {}, transform } = {}) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-test-"))
  tmpDirs.push(tmpDir)
  const compiled = new Map()
  const bareStubFiles = new Map()

  function resolveBare(specifier) {
    if (Object.hasOwn(stubs, specifier)) {
      if (!bareStubFiles.has(specifier)) {
        const target = path.join(tmpDir, "__stubs__", specifier.replace(/[^a-z0-9_-]/gi, "_") + ".mjs")
        fs.mkdirSync(path.dirname(target), { recursive: true })
        fs.writeFileSync(target, stubs[specifier])
        bareStubFiles.set(specifier, target)
      }
      return bareStubFiles.get(specifier)
    }
    let resolved = require.resolve(specifier)
    if (resolved.endsWith(".cjs") && fs.existsSync(resolved.slice(0, -4) + ".js")) {
      resolved = resolved.slice(0, -4) + ".js"
    }
    return resolved
  }

  function resolveSpecifier(fromFile, specifier) {
    if (specifier.startsWith("node:")) return null
    if (specifier.startsWith(".")) {
      const base = path.resolve(path.dirname(fromFile), specifier)
      const found = [base, `${base}.ts`, `${base}.tsx`, `${base}.js`, `${base}.mjs`, path.join(base, "index.ts"), path.join(base, "index.tsx")]
        .find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
      return found ? pathToFileURL(compile(found)).href : null
    }
    return pathToFileURL(resolveBare(specifier)).href
  }

  function compile(filename) {
    if (compiled.has(filename)) return compiled.get(filename)
    const rel = path.relative(srcDir, filename).replace(/\\/g, "/")
    const outRel = rel.startsWith("..") ? path.join("__ext__", path.relative(repoRoot, filename)) : rel
    if (filename.endsWith(".json")) {
      const target = path.join(tmpDir, outRel + ".mjs")
      compiled.set(filename, target)
      fs.mkdirSync(path.dirname(target), { recursive: true })
      fs.writeFileSync(target, `export default ${fs.readFileSync(filename, "utf8")};\n`)
      return target
    }
    const target = path.join(tmpDir, outRel.replace(/\.(?:tsx?|js)$/, ".mjs"))
    compiled.set(filename, target)
    if (Object.hasOwn(stubs, rel)) {
      fs.mkdirSync(path.dirname(target), { recursive: true })
      fs.writeFileSync(target, stubs[rel])
      return target
    }
    let source = fs.readFileSync(filename, "utf8")
    if (transform) source = transform(rel, source) ?? source

    const rewriteImports = (ctx) => (sf) => {
      const f = ctx.factory
      const visit = (node) => {
        if (ts.isImportDeclaration(node) && ts.isStringLiteral(node.moduleSpecifier)) {
          const spec = node.moduleSpecifier.text
          if (spec.endsWith(".css")) return undefined
          const next = resolveSpecifier(filename, spec)
          if (next) return f.updateImportDeclaration(node, node.modifiers, node.importClause, f.createStringLiteral(next), node.attributes)
        } else if (ts.isExportDeclaration(node) && node.moduleSpecifier && ts.isStringLiteral(node.moduleSpecifier)) {
          const next = resolveSpecifier(filename, node.moduleSpecifier.text)
          if (next) return f.updateExportDeclaration(node, node.modifiers, node.isTypeOnly, node.exportClause, f.createStringLiteral(next), node.attributes)
        }
        return node
      }
      return ts.visitEachChild(sf, visit, ctx)
    }

    const { outputText } = ts.transpileModule(source, {
      fileName: filename,
      compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext, jsx: ts.JsxEmit.ReactJSX },
      transformers: { after: [rewriteImports] },
    })
    fs.mkdirSync(path.dirname(target), { recursive: true })
    fs.writeFileSync(target, outputText)
    return target
  }

  return {
    loadTs: (rel) => import(pathToFileURL(compile(path.join(srcDir, rel))).href),
    tmpDir,
  }
}

const defaultLoader = createTsLoader()
export const loadTs = defaultLoader.loadTs
