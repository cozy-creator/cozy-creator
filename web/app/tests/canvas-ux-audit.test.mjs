import assert from "node:assert/strict"
import fs from "node:fs"
import { stripTypeScriptTypes } from "node:module"
import os from "node:os"
import path from "node:path"
import test from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

const testsDir = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.dirname(testsDir)
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cozy-web-canvas-ux-audit-"))
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }))

const compiled = new Map()
function loadTs(rel) {
  const filename = path.join(appDir, "src", rel)
  if (compiled.has(filename)) return import(pathToFileURL(compiled.get(filename)).href)
  const target = path.join(tmpDir, rel.replace(/\.tsx?$/, ".mjs"))
  compiled.set(filename, target)
  const source = fs.readFileSync(filename, "utf8")
  let outputText = stripTypeScriptTypes(source, { mode: "transform" })
  outputText = outputText.replace(/\bfrom\s+(["'])([^"']+)\1/g, (whole, quote, specifier) => {
    if (!specifier.startsWith(".")) return whole
    const base = path.resolve(path.dirname(filename), specifier)
    if (base.endsWith(".json") && fs.existsSync(base)) {
      const jsonTarget = path.join(tmpDir, path.relative(path.join(appDir, "src"), base) + ".mjs")
      fs.mkdirSync(path.dirname(jsonTarget), { recursive: true })
      fs.writeFileSync(jsonTarget, `export default ${fs.readFileSync(base, "utf8")};\n`)
      return `from ${quote}${pathToFileURL(jsonTarget).href}${quote}`
    }
    const found = [base, `${base}.ts`, `${base}.js`].find((c) => fs.existsSync(c) && fs.statSync(c).isFile())
    if (!found) return whole
    const childRel = path.relative(path.join(appDir, "src"), found)
    loadTs(childRel)
    return `from ${quote}${pathToFileURL(compiled.get(found)).href}${quote}`
  })
  outputText = outputText.replace(/^\s*import\s+["'][^"']+\.css["'];?\s*$/gm, "")
  fs.mkdirSync(path.dirname(target), { recursive: true })
  fs.writeFileSync(target, outputText)
  return import(pathToFileURL(target).href)
}

test("compactAutoFrom strips angle brackets and role/edit prefixes cleanly without corrupting plain names", async () => {
  const { stripRolePrefix } = await loadTs("canvas/ranges.ts")
  const compactAutoFrom = (autoFrom) => stripRolePrefix(autoFrom.replace(/^<|>$/g, ""))
  assert.equal(compactAutoFrom("<edit:image_1>"), "image_1")
  assert.equal(compactAutoFrom("<EDIT:photo.2>"), "photo.2")
  assert.equal(compactAutoFrom("<plate:image_1>"), "image_1")
  assert.equal(compactAutoFrom("<first-frame:hero>"), "hero")
  assert.equal(compactAutoFrom("<image_1>"), "image_1")
  assert.equal(compactAutoFrom("<edit>"), "edit")
  assert.equal(compactAutoFrom("first frame"), "first frame")

  const presSrc = fs.readFileSync(path.join(appDir, "src/canvas/board/presentation.ts"), "utf8")
  assert.ok(presSrc.includes("export function compactAutoFrom("), "presentation.ts exports compactAutoFrom")
  assert.ok(presSrc.includes("stripRolePrefix("), "presentation.ts uses stripRolePrefix in compactAutoFrom")
  assert.ok(
    presSrc.includes("`Auto · ${ratioWords(view.auto)}${view.autoFrom ? ` · ${compactAutoFrom(view.autoFrom)}` : \"\"}`"),
    "presentation.ts uses compact auto-from format on canvas cards",
  )
})

test("modelChoiceLabel preserves version decimals and formats ControlNet and IP-Adapter cleanly", () => {
  const src = fs.readFileSync(path.join(appDir, "src/canvas/ModelPicker.tsx"), "utf8")
  const spelledMatch = src.match(/const SPELLED = new Map\([^\n]+\)/)
  const titleMatch = src.match(/const title = \(value: string\) =>[\s\S]*?\.replace\(\/\\bIP Adapter\\b\/g, "IP-Adapter"\)/)
  assert.ok(spelledMatch && titleMatch, "ModelPicker.tsx defines SPELLED and title formatter")

  const format = new Function(
    `${spelledMatch[0]};
     const identityOf = (ref) => ref.split("@")[0];
     const title = ${titleMatch[0].replace(/^const title = /, "").replace(/\(value: string\)/, "(value)")};
     const modelName = (ref) => title(identityOf(ref).split("/").filter(Boolean).at(-1)?.replace(/\\.safetensors$/, "") ?? ref);
     return (ref) => {
       const parts = identityOf(ref).split("/").filter(Boolean);
       const owner = parts.length > 1 ? parts.at(-2) : undefined;
       return owner ? owner + " / " + modelName(ref) : modelName(ref);
     };`,
  )()

  assert.equal(format("ideogram/ideogram-4-6"), "ideogram / Ideogram 4.6")
  assert.equal(format("ideogram/ideogram-4.6"), "ideogram / Ideogram 4.6")
  assert.equal(format("ideogram/ideogram-4-6-turbo@1.0.0"), "ideogram / Ideogram 4.6 Turbo")
  assert.equal(format("qwen/qwen-image-2.1-turbo"), "qwen / Qwen Image 2.1 Turbo")
  assert.equal(format("qwen/qwen-image-2512"), "qwen / Qwen Image 2512")
  assert.equal(format("sdxl/sdxl-controlnet-canny"), "sdxl / SDXL ControlNet Canny")
  assert.equal(format("sdxl/sdxl-ip-adapter-plus"), "sdxl / SDXL IP-Adapter Plus")
  assert.equal(format("ip_adapter"), "IP-Adapter")
  assert.equal(format("controlnet"), "ControlNet")
  assert.equal(format("alissonerdx/minimax-h3-vfx-edit"), "alissonerdx / Minimax H3 VFX Edit")
  assert.equal(format("nrdx/bfs-body-swap-selective-lora"), "nrdx / BFS Body Swap Selective LoRA")
})

test("ToolPanel indefiniteArticle picks a/an correctly for vowel-initial categories and acronyms", () => {
  const src = fs.readFileSync(path.join(appDir, "src/canvas/ToolPanel.tsx"), "utf8")
  const fnMatch = src.match(/export function indefiniteArticle\([\s\S]*?\n\}/)
  assert.ok(fnMatch, "ToolPanel.tsx exports indefiniteArticle")
  const fnSource = stripTypeScriptTypes(fnMatch[0].replace(/^export /, ""), { mode: "transform" })
  const indefiniteArticle = new Function(`${fnSource}; return indefiniteArticle;`)()

  assert.equal(indefiniteArticle("Image"), "an")
  assert.equal(indefiniteArticle("Upscale Image"), "an")
  assert.equal(indefiniteArticle("Upscale Video"), "an")
  assert.equal(indefiniteArticle("LLM"), "an")
  assert.equal(indefiniteArticle("Audio"), "an")
  assert.equal(indefiniteArticle("Video"), "a")
  assert.equal(indefiniteArticle("Video Timeline"), "a")
  assert.equal(indefiniteArticle("Text"), "a")
})

test("UX audit CSS and component invariants stay intact", () => {
  const appCss = fs.readFileSync(path.join(appDir, "src/ui/app.css"), "utf8")
  const focusCss = fs.readFileSync(path.join(appDir, "src/canvas/FocusedViewport.css"), "utf8")
  const focusTsx = fs.readFileSync(path.join(appDir, "src/canvas/FocusedViewport.tsx"), "utf8")
  const cardTsx = fs.readFileSync(path.join(appDir, "src/canvas/Card.tsx"), "utf8")
  const toolLineTsx = fs.readFileSync(path.join(appDir, "src/canvas/ToolLine.tsx"), "utf8")
  const modelConfigTsx = fs.readFileSync(path.join(appDir, "src/canvas/ModelConfig.tsx"), "utf8")
  const toolPanelTsx = fs.readFileSync(path.join(appDir, "src/canvas/ToolPanel.tsx"), "utf8")
  const assetMenuTsx = fs.readFileSync(path.join(appDir, "src/canvas/AssetMenu.tsx"), "utf8")
  const rewriteBarTsx = fs.readFileSync(path.join(appDir, "src/canvas/PromptRewriteBar.tsx"), "utf8")

  // P0 #1: .notes-bell clearance in Tools panel and Focus viewport
  assert.ok(appCss.includes("max-height: calc(100vh - var(--top) - var(--zoom-h) - 20px);"), ".tools reserves room above .notes-bell")
  assert.ok(focusCss.includes("inset: 60px 20px 20px calc(var(--zoom-h) + 20px);"), ".focus-viewport clears .notes-bell on the left")

  // P0 #2: .in-frame reserves bottom padding above .ratio-rest
  assert.ok(appCss.includes(".media:has(> .ratio-rest) .in-frame {\n  padding-bottom: 38px;\n}"), ".in-frame reserves safe bottom padding")
  assert.ok(focusCss.includes(".focus-card .media:has(> .ratio-rest) .in-frame {\n  padding-bottom: 48px;\n}"), "Focus .in-frame clears 18px .ratio-rest")

  // P1 #3: Center Focus view when a box has 0 takes
  assert.ok(cardTsx.includes("has-no-takes"), "CardBody marks focus-card with has-no-takes when takes rail is absent")
  assert.ok(focusCss.includes(".card.focus-card.has-no-takes {\n  grid-template-columns: minmax(0, 1fr);\n}"), "has-no-takes collapses column 2")
  assert.ok(focusCss.includes(".focus-card.has-no-takes > .focus-actions {\n  right: 60px;\n}"), "has-no-takes repositions focus-actions next to close button")

  // P1 #5: Exclude ruled default LoRAs from Overrides badge count + copy polish
  assert.ok(toolLineTsx.includes(".filter((row) => !row.ruled).length"), "ToolLine excludes ruled default LoRAs from override badge count")
  assert.ok(modelConfigTsx.includes("Strength {data?.strength ?? 1} (default)"), "ModelConfig uses '(default)' instead of '(its release's)'")
  assert.equal(modelConfigTsx.includes("(its release's)"), false, "ModelConfig no longer uses '(its release's)'")

  // P1 #6: On-demand Insert example button with stable prompt-field wrapper
  const assetEditTsx = fs.readFileSync(path.join(appDir, "src/canvas/AssetEdit.tsx"), "utf8")
  const carryTs = fs.readFileSync(path.join(appDir, "src/canvas/carry.ts"), "utf8")
  assert.ok(rewriteBarTsx.includes("Insert example"), "PromptRewriteBar renders Insert example button")
  assert.ok(assetEditTsx.includes(") : starter && insertExample ? ("), "AssetEdit keeps prompt-field wrapper mounted on first keystroke")
  assert.ok(carryTs.includes('if (!("pointerId" in ended)) {\n      ended.stopPropagation()\n      noClick()'), "carry.ts suppresses stray click after Escape drag cancel")

  // P1 #7: Keyboard-focusable and clickable ToolPanel items
  assert.ok(toolPanelTsx.includes('role="button"'), "ToolRow exposes role=button")
  assert.ok(toolPanelTsx.includes("tabIndex={0}"), "ToolRow is keyboard-focusable")
  assert.ok(toolPanelTsx.includes("onClick={() => onPlace?.(tool)}"), "ToolRow supports click-to-place")
  assert.ok(toolPanelTsx.includes('event.key !== "Enter" && event.key !== " "'), "ToolRow handles Enter and Space")

  // P2 #9: Warning pill preserves aria-label="Warnings"
  assert.ok(focusTsx.includes('aria-label="Warnings"'), "Focus warning pill preserves aria-label=Warnings")
  assert.ok(focusTsx.includes("focus-warning-pill"), "Focus warning pill uses styled pill class")

  // P2 #10: AssetMenu separator & danger styling
  assert.ok(assetMenuTsx.includes('className="asset-menu-sep"'), "AssetMenu renders separator above Delete")
  assert.ok(assetMenuTsx.includes('className="danger"'), "AssetMenu tints Delete destructive")

  // P2 #11: Focus corner grip tooltip
  assert.ok(cardTsx.includes('title="Drag to resize aspect ratio"'), "Focus resize corner grip exposes hover tooltip")
})
