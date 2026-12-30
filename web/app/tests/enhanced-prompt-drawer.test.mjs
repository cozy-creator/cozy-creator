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
      return { format: "module", source: `export default ${readFileSync(fileURLToPath(url), "utf8")};`, shortCircuit: true }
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
  activeEnhancedModelKey,
  buildEnhanceRequestBody,
  describeEnhancedDrawerState,
  mergePinnedReferences,
  removePinnedReference,
  selectActiveEnhancedEntry,
  selectActiveEnhancing,
  skippedRefsPillText,
} = await import("../src/canvas/EnhancedPromptDrawer.tsx")
const { matchOmittedReferenceLabel, readDraftOmittedReferences } = await import("../src/canvas/referenceColumn.ts")

describe("EnhancedPromptDrawer model-key parity and cross-model isolation (cl-1740)", () => {
  it("matches Rust format::model_key across prefixes, releases, primary checkpoints, and auxiliary slots", () => {
    assert.equal(activeEnhancedModelKey(null, null), null)
    assert.equal(activeEnhancedModelKey("", null), null)
    assert.equal(activeEnhancedModelKey("_/minimax-h3-image/generate@0.29.0", null), "minimax-h3-image/generate")
    assert.equal(activeEnhancedModelKey("local/qwen-image-2/image", null), "qwen-image-2/image")
    assert.equal(
      activeEnhancedModelKey("qwen-image-2/image", {
        vae: { ref: "org/custom-vae@0.1.0" },
        model: { ref: "org/qwen-custom@0.2.0" },
      }),
      "qwen-image-2/image@org/qwen-custom",
    )
    assert.equal(
      activeEnhancedModelKey("qwen-image-2/image", {
        vae: { ref: "org/custom-vae@0.1.0" },
        lora: { ref: "org/style-lora@0.1.0" },
      }),
      "qwen-image-2/image",
    )
    assert.equal(
      activeEnhancedModelKey("flux.3-klein/image", "org/klein-base@0.5.0"),
      "flux.3-klein/image@org/klein-base",
    )
  })

  it("never leaks another model's enhanced prompt when switching tools or checkpoints", () => {
    const enhancedMap = {
      "minimax-h3-image/generate": {
        prompt: "<Picture 1> shows the base scene. The woman in <Picture 2> is <Subject 1>.",
        active: true,
        basis: "basis-1",
        rewriter: "qwen4",
        rewriter_label: "Qwen-4",
      },
      "qwen-image-2/image": {
        prompt: "Edit <image1> to place <image2> in a lantern-lit courtyard.",
        active: true,
        basis: "basis-2",
        rewriter: "qwen4",
        rewriter_label: "Qwen-4",
      },
      "flux.3-klein/image": {
        prompt: "Inactive entry that must never be returned.",
        active: false,
        basis: "basis-3",
        rewriter: "qwen4",
      },
      "p-h3-image/generate": {
        prompt: "Inactive wire entry with omitted active field must never be returned.",
        basis: "basis-4",
        rewriter: "qwen4",
      },
    }

    // Switched optimistically from minimax-h3-image to qwen-image-2 while basis is still basis-1:
    // MUST NOT return minimax-h3-image's entry even though its basis matches basis-1!
    assert.equal(
      selectActiveEnhancedEntry(enhancedMap, "qwen-image-2/image", "basis-1", "qwen4"),
      undefined,
    )
    // Switched to a model with no active enhanced entry (omitted active on wire = inactive):
    assert.equal(
      selectActiveEnhancedEntry(enhancedMap, "p-h3-image/generate", "basis-4", "qwen4"),
      undefined,
    )
    // Matching model key + basis + rewriter returns ONLY that model's entry:
    assert.equal(
      selectActiveEnhancedEntry(enhancedMap, "qwen-image-2/image", "basis-2", "qwen4")?.prompt,
      "Edit <image1> to place <image2> in a lantern-lit courtyard.",
    )
    // Checkpoint override isolates from bare tool key:
    assert.equal(
      selectActiveEnhancedEntry(enhancedMap, "qwen-image-2/image@org/custom", "basis-2", "qwen4"),
      undefined,
    )
    // Explicitly inactive entry, mismatched rewriter, or off mode return undefined:
    assert.equal(
      selectActiveEnhancedEntry(enhancedMap, "flux.3-klein/image", "basis-3", "qwen4"),
      undefined,
    )
    assert.equal(
      selectActiveEnhancedEntry(enhancedMap, "qwen-image-2/image", "basis-2", "official"),
      undefined,
    )
    assert.equal(
      selectActiveEnhancedEntry(enhancedMap, "qwen-image-2/image", "basis-2", "off"),
      undefined,
    )
    // Legacy `_/`-prefixed map key still resolves for the matching model only:
    const prefixed = {
      "_/qwen-image-2/image": enhancedMap["qwen-image-2/image"],
    }
    assert.equal(
      selectActiveEnhancedEntry(prefixed, "qwen-image-2/image", "basis-2", "qwen4")?.prompt,
      "Edit <image1> to place <image2> in a lantern-lit courtyard.",
    )
  })

  it("honors cr-675 basis_holds for legacy bases while preserving cross-model isolation", () => {
    const enhancedMap = {
      "minimax-h3/generate": {
        prompt: "An earlier build's video rewrite without length/sound suffix.",
        active: true,
        basis: "991ae6150633f56e",
        rewriter: "qwen4",
      },
      "minimax-h3/edit": {
        prompt: "A silent video-edit rewrite.",
        active: true,
        basis: "991ae6150633f56e+generate_audio=false",
        rewriter: "qwen4",
      },
    }

    // Legacy basis (without `+`) stands across length/sound suffix changes for the same model:
    assert.equal(
      selectActiveEnhancedEntry(
        enhancedMap,
        "minimax-h3/generate",
        "991ae6150633f56e+duration_s=15,generate_audio=false",
        "qwen4",
      )?.prompt,
      "An earlier build's video rewrite without length/sound suffix.",
    )
    // One written before the megapixels were set by hand stands. One written since hasn't read them, so back on Auto it doesn't (cl-1806).
    const [unset, sized] = ["991ae6150633f56e+", "991ae6150633f56e++sized"]
    const stands = (basis, now) => Boolean(selectActiveEnhancedEntry({ "qwen-image-2/image": { ...enhancedMap["minimax-h3/generate"], basis } }, "qwen-image-2/image", now, "qwen4"))
    assert.deepEqual([stands(unset, sized), stands(sized, sized), stands(sized, unset)], [true, true, false])
    // Cross-model isolation still holds even when the legacy prefix matches another model's entry:
    assert.equal(
      selectActiveEnhancedEntry(
        enhancedMap,
        "qwen-image-2/image",
        "991ae6150633f56e+duration_s=15",
        "qwen4",
      ),
      undefined,
    )
    // Modern `+`-suffixed entry matches only the exact length/sound settings it was written for:
    assert.equal(
      selectActiveEnhancedEntry(
        enhancedMap,
        "minimax-h3/edit",
        "991ae6150633f56e+generate_audio=false",
        "qwen4",
      )?.prompt,
      "A silent video-edit rewrite.",
    )
    assert.equal(
      selectActiveEnhancedEntry(
        enhancedMap,
        "minimax-h3/edit",
        "991ae6150633f56e+generate_audio=true",
        "qwen4",
      ),
      undefined,
    )
    assert.equal(
      selectActiveEnhancedEntry(
        enhancedMap,
        "minimax-h3/edit",
        "991ae6150633f56e+",
        "qwen4",
      ),
      undefined,
    )
  })

  it("shows calm Queued for Qwen-4… -> Enhancing… -> Ready transitions with cross-model isolation (cl-1855)", () => {
    const queuedLive = {
      phase: "queued",
      rewriter_label: "Qwen-4",
      model_key: "_/minimax-h3-image/generate",
      machine: "pod-a",
    }

    // Cross-model isolation: queued status for minimax-h3-image must never leak onto qwen-image-2.
    assert.equal(selectActiveEnhancing(queuedLive, "qwen-image-2/image", "qwen4"), null)
    assert.equal(selectActiveEnhancing(queuedLive, "minimax-h3-image/generate", "off"), null)
    assert.deepEqual(
      selectActiveEnhancing(queuedLive, "minimax-h3-image/generate", "qwen4"),
      queuedLive,
    )

    // Queued behind an active render: calm badge, Refresh enabled (for promotion), Cancel available.
    const queued = describeEnhancedDrawerState({
      off: false,
      waits: false,
      outdated: false,
      hasPrompt: true,
      serverToolMatches: true,
      localBusy: true,
      rewrite: "",
      entryLabel: null,
      liveEnhancing: queuedLive,
    })
    assert.equal(queued.phase, "queued")
    assert.equal(queued.badge, "Queued for Qwen-4…")
    assert.match(queued.bodyNote, /Queued for Qwen-4…/)
    assert.equal(queued.canRefresh, true)
    assert.equal(queued.canCancel, true)

    // GPU opens -> Enhancing…
    const enhancing = describeEnhancedDrawerState({
      off: false,
      waits: false,
      outdated: false,
      hasPrompt: true,
      serverToolMatches: true,
      localBusy: true,
      rewrite: "",
      entryLabel: null,
      liveEnhancing: { ...queuedLive, phase: "enhancing" },
    })
    assert.equal(enhancing.phase, "enhancing")
    assert.equal(enhancing.badge, "Enhancing…")
    assert.equal(enhancing.canRefresh, false)
    assert.equal(enhancing.canCancel, true)

    // Enhanced prompt lands seamlessly -> Ready.
    const ready = describeEnhancedDrawerState({
      off: false,
      waits: false,
      outdated: false,
      hasPrompt: true,
      serverToolMatches: true,
      localBusy: false,
      rewrite: "Cinematic 35mm neon rain street.",
      entryLabel: "Qwen-4",
      liveEnhancing: null,
    })
    assert.equal(ready.phase, "ready")
    assert.equal(ready.badge, "Qwen-4")
    assert.equal(ready.canRefresh, true)
    assert.equal(ready.canCancel, false)
  })

  it("formats skipped-ref pills, deduplicates pinned_references, and labels omitted Focus reference chips (cl-1851)", () => {
    assert.equal(skippedRefsPillText(undefined), null)
    assert.equal(skippedRefsPillText([]), null)
    assert.equal(skippedRefsPillText(["ashlyn.face"]), "1 ref skipped")
    assert.equal(skippedRefsPillText(["ashlyn.body", "ashlyn.face"]), "2 refs skipped")

    assert.deepEqual(mergePinnedReferences(undefined, "ashlyn.face"), ["ashlyn.face"])
    assert.deepEqual(mergePinnedReferences(["ashlyn.face"], "ASHLYN.FACE"), ["ashlyn.face"])
    assert.deepEqual(mergePinnedReferences(["ashlyn.face"], "beach"), ["ashlyn.face", "beach"])

    assert.deepEqual(removePinnedReference(["ashlyn.face", "beach"], "ASHLYN.FACE"), ["beach"])
    assert.deepEqual(removePinnedReference(["ashlyn.face"], "ashlyn.face"), [])
    assert.deepEqual(removePinnedReference(undefined, "ashlyn.face"), [])

    // Omitting `pinnedReferences` leaves `pinned_references` absent (backend preserves pins);
    // explicit `[]` sends `pinned_references: []` so unpinning the last pin clears it cleanly.
    assert.deepEqual(buildEnhanceRequestBody({ speculative: true, force: false }), {
      speculative: true,
      force: false,
    })
    assert.deepEqual(
      buildEnhanceRequestBody({ speculative: false, force: true, pinnedReferences: [] }),
      { speculative: false, force: true, pinned_references: [] },
    )
    assert.deepEqual(
      buildEnhanceRequestBody({ speculative: false, force: true, pinnedReferences: ["ashlyn.face"] }),
      { speculative: false, force: true, pinned_references: ["ashlyn.face"] },
    )

    assert.equal(matchOmittedReferenceLabel(["ashlyn.face"], "Ashlyn"), "Face skipped")
    assert.equal(matchOmittedReferenceLabel(["ashlyn.body"], "Ashlyn"), "Body skipped")
    assert.equal(matchOmittedReferenceLabel(["ashlyn.body", "ashlyn.face"], "Ashlyn"), "Skipped")
    assert.equal(matchOmittedReferenceLabel(["ashlyn.face"], "Ashlyn", "default"), "Face skipped")
    assert.equal(matchOmittedReferenceLabel(["ashlyn.face"], "Ashlyn", "Default"), "Face skipped")
    assert.equal(matchOmittedReferenceLabel(["ashlyn.winter.face"], "Ashlyn", "winter"), "Face skipped")
    assert.equal(matchOmittedReferenceLabel(["ashlyn_girl.winter-coat.body"], "Ashlyn-Girl", "Winter_Coat"), "Body skipped")
    assert.equal(matchOmittedReferenceLabel(["beach-ref"], "Beach_Ref"), "Skipped")
    assert.equal(matchOmittedReferenceLabel(["ashlyn.face"], "Other"), undefined)
  })

  it("respects global Settings rewriter mode and entry.rewriter in readDraftOmittedReferences (cl-1851)", () => {
    const makeStore = (fields) => ({
      valueOf(_name, field) {
        return fields[field]
      },
    })
    const enhanced = {
      "ideogram-4-6/generate": {
        prompt: "{\"instruction_caption\":{\"high_level_instruction\":\"...\"}}",
        active: true,
        basis: "basis-1",
        rewriter: "qwen4",
        omitted_references: ["ashlyn.face"],
      },
    }
    const asset = { tool: "ideogram-4-6/generate", basis: "basis-1" }

    // Active qwen4 entry with global Settings = "qwen4" reports omitted refs.
    assert.deepEqual(
      readDraftOmittedReferences(makeStore({ enhanced }), "Shot", asset, "qwen4"),
      ["ashlyn.face"],
    )
    // Switching global Settings to "off" or "official" clears stale qwen4 skipped badges!
    assert.deepEqual(
      readDraftOmittedReferences(makeStore({ enhanced }), "Shot", asset, "off"),
      [],
    )
    assert.deepEqual(
      readDraftOmittedReferences(makeStore({ enhanced }), "Shot", asset, "official"),
      [],
    )
    // Explicit per-box rewriter override ("qwen4") still matches even if global Settings is "off".
    assert.deepEqual(
      readDraftOmittedReferences(makeStore({ enhanced, rewriter: "qwen4" }), "Shot", asset, "off"),
      ["ashlyn.face"],
    )
    // Explicit per-box rewriter = "off" suppresses badges even if global Settings is "qwen4".
    assert.deepEqual(
      readDraftOmittedReferences(makeStore({ enhanced, rewriter: "off" }), "Shot", asset, "qwen4"),
      [],
    )
    // Missing asset.basis returns [] (matching selectActiveEnhancedEntry).
    assert.deepEqual(
      readDraftOmittedReferences(makeStore({ enhanced }), "Shot", { tool: "ideogram-4-6/generate", basis: undefined }, "qwen4"),
      [],
    )
  })
})
