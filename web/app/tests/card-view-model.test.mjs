import assert from "node:assert/strict"
import { existsSync, readFileSync } from "node:fs"
import { registerHooks } from "node:module"
import { dirname, resolve } from "node:path"
import { describe, it } from "node:test"
import { fileURLToPath, pathToFileURL } from "node:url"

import ts from "typescript"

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
  autoWords,
  canCropOwnImage,
  canResolveEditTarget,
  compactAutoFrom,
  compactAutoWords,
  deriveCardViewModel,
  kindOf,
  resolveInspectedVersion,
  shapeFallback,
  shortAutoWords,
} = await import("../src/canvas/cardViewModel.ts")
const { EMPTY_SET, QUIET_RENDER, asNodeId } = await import("../src/canvas/state/types.ts")

const HASH_A = "a".repeat(64)
const HASH_B = "b".repeat(64)

const IMAGE_TOOL = {
  id: "pkg/image",
  package: "pkg",
  package_title: "Pkg",
  function: "gen",
  release: "1",
  name: "image",
  label: "Image",
  makes: "image",
  fields: [{ field: "prompt", type: "prompt", label: "Prompt" }],
}

const VIDEO_TOOL = {
  id: "pkg/video",
  package: "pkg",
  package_title: "Pkg",
  function: "vid",
  release: "1",
  name: "video",
  label: "Video",
  makes: "video",
  fields: [{ field: "prompt", type: "prompt", label: "Prompt" }],
}

const TEXT_TOOL = {
  id: "pkg/text",
  package: "pkg",
  package_title: "Pkg",
  function: "ask",
  release: "1",
  name: "text",
  label: "Text",
  makes: "text",
  fields: [{ field: "prompt", type: "prompt", label: "Prompt" }],
}

const AUDIO_TOOL = {
  id: "pkg/audio",
  package: "pkg",
  package_title: "Pkg",
  function: "snd",
  release: "1",
  name: "audio",
  label: "Audio",
  makes: "audio",
  fields: [{ field: "prompt", type: "prompt", label: "Prompt" }],
}

const TOOLS = new Map([
  [IMAGE_TOOL.id, IMAGE_TOOL],
  [VIDEO_TOOL.id, VIDEO_TOOL],
  [TEXT_TOOL.id, TEXT_TOOL],
  [AUDIO_TOOL.id, AUDIO_TOOL],
])

function makeMain(field, hash = HASH_A, overrides = {}) {
  const ext = field === "image" ? "png" : field === "video" ? "mp4" : field === "audio" ? "wav" : "bin"
  return {
    output: field,
    path: `files/${hash}.${ext}`,
    sha256: `sha256:${hash}`,
    field,
    ...(field === "image" ? { width: 1024, height: 768 } : {}),
    ...(field === "video" ? { width: 1280, height: 720, duration_ms: 4000 } : {}),
    ...overrides,
  }
}

function makeAsset(overrides = {}) {
  return {
    name: "card_1",
    kind: "image",
    noun: "take",
    fields: {},
    prefixes: [],
    ...overrides,
  }
}

function makeNode(overrides = {}) {
  const asset = overrides.asset === undefined ? makeAsset() : overrides.asset
  return {
    id: asNodeId("node-1"),
    localName: "card_1",
    serverName: "card_1",
    asset,
    overlay: { kind: "idle" },
    pose: { kind: "synced", card: { x: 0, y: 0, w: 300 } },
    render: QUIET_RENDER,
    ui: { here: true },
    ...overrides,
  }
}

function makeEditTarget(overrides = {}) {
  return {
    targetName: "source_img",
    version: 2,
    sha256: `sha256:${HASH_B}`,
    width: 1600,
    height: 900,
    ...overrides,
  }
}

function makeFailedVersion(number = 2, overrides = {}) {
  return {
    number,
    id: `take-fail-${number}`,
    run: 14,
    failure: { code: "oom", message: "Out of VRAM" },
    ...overrides,
  }
}

function derive(view, overrides = {}) {
  return deriveCardViewModel({
    view,
    tools: TOOLS,
    drawn: true,
    cropping: false,
    editTargetImg: null,
    hasRefs: false,
    ...overrides,
  })
}

function classesOf(vm) {
  return new Set(vm.cardClassName.split(" ").filter(Boolean))
}

describe("cardViewModel pure helpers", () => {
  it("kindOf classifies cozy/* madeHere, auto, imported, and tool assets", () => {
    assert.equal(kindOf(makeNode({ asset: undefined })), "")
    assert.equal(kindOf(makeNode({ asset: makeAsset({ kind: "video", tool: "cozy/edit" }) })), "edit")
    assert.equal(kindOf(makeNode({ asset: makeAsset({ kind: "image", tool: "cozy/frame" }) })), "frame")
    // Auto router is NOT madeHere, so a video tool classifies as "shot"
    assert.equal(kindOf(makeNode({ asset: makeAsset({ kind: "video", tool: "cozy/auto" }) })), "shot")
    assert.equal(kindOf(makeNode({ asset: makeAsset({ kind: "video", tool: VIDEO_TOOL.id }) })), "shot")
    // Imported video (field set, no tool) stays "video" rather than "shot"
    assert.equal(kindOf(makeNode({ asset: makeAsset({ kind: "video", field: "video" }) })), "video")
    assert.equal(kindOf(makeNode({ asset: makeAsset({ kind: "audio", tool: AUDIO_TOOL.id }) })), "audio")
    assert.equal(kindOf(makeNode({ asset: makeAsset({ kind: "text" }) })), "text")
  })

  it("canCropOwnImage and canResolveEditTarget enforce all Focus/image/dimension gates", () => {
    const viewImg = makeNode({
      asset: makeAsset({
        kind: "image",
        version: 1,
        prefixes: [{ number: 1, main: makeMain("image") }],
      }),
    })
    assert.equal(canCropOwnImage(viewImg), true)
    assert.equal(canResolveEditTarget(viewImg), false)

    // In hereWords mode, edit target lookup is eligible and direct own-image crop is off
    const editImg = makeNode({
      asset: viewImg.asset,
      ui: { here: true, hereWords: true },
    })
    assert.equal(canCropOwnImage(editImg), false)
    assert.equal(canResolveEditTarget(editImg), true)

    // Absent, missing dimensions, non-image, failed, timeline, or rest all return false
    const absentImg = makeNode({
      asset: makeAsset({
        kind: "image",
        version: 1,
        prefixes: [{ number: 1, main: makeMain("image", HASH_A, { absent: true }) }],
      }),
    })
    assert.equal(canCropOwnImage(absentImg), false)

    const noDimsImg = makeNode({
      asset: makeAsset({
        kind: "image",
        version: 1,
        prefixes: [{ number: 1, main: makeMain("image", HASH_A, { width: undefined, height: undefined }) }],
      }),
    })
    assert.equal(canCropOwnImage(noDimsImg), false)

    const restImg = makeNode({ asset: viewImg.asset, ui: { here: false } })
    assert.equal(canCropOwnImage(restImg), false)
    assert.equal(canResolveEditTarget(restImg), false)

    const failedImg = makeNode({
      asset: makeAsset({ kind: "image", prefixes: [makeFailedVersion(2)] }),
      ui: { here: true, viewed: 2 },
    })
    assert.equal(canCropOwnImage(failedImg), false)
  })

  it("a box with nothing but a failure shows it, and another try on its way or a timeline doesn't", () => {
    const failed = { number: 1, failure: { kind: "runtime", code: "version_failed", message: "out of memory" } }
    const asset = (more = {}) => makeAsset({ kind: "image", tool: IMAGE_TOOL.id, prefixes: [failed], ...more })
    const shows = (more, ui = {}) => derive(makeNode({ asset: asset(more), ui: { here: true, hereWords: false, ...ui } })).surface.kind
    assert.equal(shows(), "failed_take")
    assert.notEqual(shows({ standing: "making" }), "failed_take")
    assert.equal(shows({ failure: failed.failure }), "failed_take")
    assert.notEqual(shows({ failure: { ...failed.failure, code: "machine_unreachable", message: "no machine answers" } }), "failed_take", "a retry that wasn't sent says a newer reason")
    assert.notEqual(shows({}, { hereWords: true }), "failed_take")
    assert.notEqual(shows({ kind: "video", tool: "minimax-h3", fields: { video_timeline: {} } }), "failed_take")
  })

  it("resolveInspectedVersion returns viewed failed/shown version and ignores stale cropping when non-croppable", () => {
    const img = makeNode({
      asset: makeAsset({
        kind: "image",
        version: 3,
        prefixes: [{ number: 3, main: makeMain("image") }],
      }),
    })
    assert.equal(resolveInspectedVersion(img, false), 3)
    assert.equal(resolveInspectedVersion(img, true), undefined)
    assert.equal(resolveInspectedVersion({ ...img, ui: { here: true, hereWords: true } }, false), undefined)
    assert.equal(resolveInspectedVersion(undefined, false), undefined)

    // Failed take is not croppable, so stale cropping=true must NOT suppress TakeDetails version
    const failed = makeNode({
      asset: makeAsset({
        kind: "image",
        prefixes: [{ number: 1, main: makeMain("image") }, makeFailedVersion(2)],
      }),
      ui: { here: true, viewed: 2 },
    })
    assert.equal(resolveInspectedVersion(failed, true), 2)
  })

  it("autoWords, shortAutoWords, compactAutoWords, compactAutoFrom, and shapeFallback format ratios cleanly", () => {
    assert.equal(compactAutoFrom("<edit:image_1>"), "image_1")
    assert.equal(compactAutoFrom("<plate:hero_2>"), "hero_2")

    const withAuto = makeNode({ ui: { auto: 9 / 16, autoFrom: "<edit:image_1>" } })
    assert.equal(autoWords(withAuto), "Auto · 9:16 from <edit:image_1>")
    assert.equal(shortAutoWords(withAuto), "Auto · 9:16")
    assert.equal(compactAutoWords(withAuto), "Auto · 9:16 · image_1")

    const plainAuto = makeNode({ ui: {} })
    assert.equal(autoWords(plainAuto), "Auto")
    assert.equal(shortAutoWords(plainAuto), "Auto")
    assert.equal(compactAutoWords(plainAuto), "Auto")

    assert.equal(shapeFallback({ field: "aspect_ratio", type: "shape", label: "Shape", default: "16:9", ratios: ["1:1"] }), "16:9")
    assert.equal(shapeFallback({ field: "aspect_ratio", type: "shape", label: "Shape", ratios: ["bad", "4:3"] }), "4:3")
    assert.equal(shapeFallback({ field: "aspect_ratio", type: "shape", label: "Shape" }), "1:1")
  })
})

describe("deriveCardViewModel: all CardSurfaceMode variants", () => {
  it("1. video_editor handles timeline cuts with and without tool settings", () => {
    const cut = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: "cozy/edit",
        timeline: { tracks: [{ clips: [] }] },
      }),
    })
    const vm = derive(cut)
    assert.deepEqual(vm.surface, { kind: "video_editor", showSettings: true })
    assert.equal(vm.cut, true)
    assert.equal(vm.plays, false)
    assert.equal(vm.footerRoom, 0)
    assert.equal(vm.showFocusActions, false)
    assert.equal(vm.showToolLine, false)
    assert.equal(vm.showTakeDetails, false)
    assert.equal(vm.showUnder, false)
    assert.ok(classesOf(vm).has("edits"))
    assert.equal(vm.kind, "edit")

    const restCut = derive(makeNode({ asset: cut.asset, ui: { here: false } }))
    assert.deepEqual(restCut.surface, { kind: "video_editor", showSettings: false })
  })

  it("3. failed_take surfaces failed take panel, hides media/footer, and preserves TakeDetails version", () => {
    const failedVersion = makeFailedVersion(3)
    const node = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        prefixes: [{ number: 1, main: makeMain("image") }, failedVersion],
      }),
      ui: { here: true, viewed: 3 },
    })
    const vm = derive(node)
    assert.equal(vm.surface.kind, "failed_take")
    assert.equal(vm.surface.version.number, 3)
    assert.equal(vm.surface.canEditDraft, true)
    assert.equal(vm.fitted, false)
    assert.equal(vm.framePixels, undefined)
    assert.equal(vm.canCrop, false)
    assert.equal(vm.showUnder, false)
    assert.equal(vm.showTakeDetails, true)
    assert.equal(vm.inspectedVersion, 3)

    // Tool-less failed node cannot edit draft
    const noToolFailed = makeNode({
      asset: makeAsset({ kind: "image", prefixes: [failedVersion] }),
      ui: { here: true, viewed: 3 },
    })
    const vmNoTool = derive(noToolFailed)
    assert.equal(vmNoTool.surface.kind, "failed_take")
    assert.equal(vmNoTool.surface.canEditDraft, false)
  })

  it("4. crop_edit_target activates Dual-Box framing on edit target with self vs cross-node instant-crop flag", () => {
    const savedFrame = { x: -0.2, y: 0, w: 1.4, h: 1 }
    const node = makeNode({
      localName: "card_1",
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        fields: { edit_frame: savedFrame },
      }),
      ui: { here: true, hereWords: true },
    })
    const externalTarget = makeEditTarget({ targetName: "source_img", width: 1600, height: 900 })
    const vmExternal = derive(node, { cropping: true, editTargetImg: externalTarget })
    assert.deepEqual(vmExternal.surface, {
      kind: "crop_edit_target",
      target: externalTarget,
      canOutpaint: true,
      canInstantCrop: false,
      initialRect: savedFrame,
    })
    assert.equal(vmExternal.isCropping, true)
    assert.equal(vmExternal.frameAspect, 1600 / 900)
    assert.deepEqual(vmExternal.framePixels, { width: 1600, height: 900 })
    assert.equal(vmExternal.footerRoom, 0)
    assert.equal(vmExternal.showUnder, false)
    assert.equal(vmExternal.showToolLine, false)
    assert.equal(vmExternal.savedFramePill, null)

    // Self-edit target enables instant crop
    const selfTarget = makeEditTarget({ targetName: "card_1" })
    const vmSelf = derive(node, { name: "card_1", cropping: true, editTargetImg: selfTarget })
    assert.equal(vmSelf.surface.kind, "crop_edit_target")
    assert.equal(vmSelf.surface.canInstantCrop, true)
  })

  it("5. crop_own_image crops displayed image take directly and distinguishes tool vs imported canOutpaint", () => {
    const main = makeMain("image", HASH_A, { width: 1200, height: 800 })
    const toolNode = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        version: 1,
        prefixes: [{ number: 1, main }],
      }),
    })
    const vmTool = derive(toolNode, { cropping: true })
    assert.equal(vmTool.surface.kind, "crop_own_image")
    assert.equal(vmTool.surface.shown.width, 1200)
    assert.equal(vmTool.surface.shown.height, 800)
    assert.equal(vmTool.surface.canOutpaint, true)
    assert.equal(vmTool.isCropping, true)
    assert.equal(vmTool.footerRoom, 0)
    assert.equal(vmTool.showTakeDetails, false)
    assert.equal(vmTool.inspectedVersion, undefined)
    assert.equal(vmTool.showUnder, false)

    const importedNode = makeNode({
      asset: makeAsset({
        kind: "image",
        field: "image",
        version: 1,
        prefixes: [{ number: 1, main }],
      }),
    })
    const vmImported = derive(importedNode, { cropping: true })
    assert.equal(vmImported.surface.kind, "crop_own_image")
    assert.equal(vmImported.surface.canOutpaint, false)
  })

  it("6. image_editing exposes editTarget backdrop, savedFramePill (crop vs edit frame vs locked outpaint), Corner, ToolLine, and 320px footerRoom", () => {
    const target = makeEditTarget({ width: 1000, height: 1000 })
    const outpaintRect = { x: -0.25, y: 0, w: 1.5, h: 1 }
    const node = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        fields: { edit_frame: outpaintRect },
      }),
      ui: { here: true, hereWords: true },
    })
    const vm = derive(node, { editTargetImg: target })
    assert.deepEqual(vm.surface, { kind: "image_editing", editTarget: target })
    assert.equal(vm.editing, true)
    assert.equal(vm.canCrop, true)
    assert.equal(vm.frameAspect, 1.5)
    assert.deepEqual(vm.savedFramePill, {
      label: "Expanded",
      dimensions: "1500×1000",
      canAdjust: true,
    })

    const lockedNode = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        fields: { edit_frame: { ...outpaintRect, preserve_interior: true } },
      }),
      ui: { here: true, hereWords: true },
    })
    const vmLocked = derive(lockedNode, { editTargetImg: target })
    assert.deepEqual(vmLocked.savedFramePill, {
      label: "Expanded · picture kept",
      dimensions: "1500×1000",
      canAdjust: true,
    })
    assert.equal(vm.showCorner, true)
    assert.equal(vm.showToolLine, true)
    assert.equal(vm.showAssetEdit, true)
    assert.equal(vm.showUnder, true)
    assert.equal(vm.footerRoom, 320)
    assert.equal(vm.inFrameMode, "in_frame")

    // Pure crop rect without edit target uses shown dims for savedFramePill and suppresses identity crop
    const cropNode = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        version: 1,
        prefixes: [{ number: 1, main: makeMain("image", HASH_A, { width: 800, height: 600 }) }],
        fields: { edit_frame: { x: 0.1, y: 0.1, w: 0.5, h: 0.5 } },
      }),
      ui: { here: true, hereWords: true },
    })
    const vmCrop = derive(cropNode)
    assert.deepEqual(vmCrop.savedFramePill, {
      label: "Cropped",
      dimensions: "400×300",
      canAdjust: false,
    })

    const identityNode = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        fields: { edit_frame: { x: 0, y: 0, w: 1, h: 1 } },
      }),
      ui: { here: true, hereWords: true },
    })
    assert.equal(derive(identityNode).savedFramePill, null)
  })

  it("gives a tool that only asks for a picture that picture's shape while it's written", () => {
    const pictureInFrame = { width: 896, height: 1184 }
    const node = (hereWords) => makeNode({ asset: makeAsset({ kind: "image", tool: "birefnet/remove_background", fields: { image: "<woman>" } }), ui: { here: true, hereWords } })
    assert.equal(derive(node(true), { pictureInFrame }).frameAspect, 896 / 1184)
    assert.equal(derive(node(true), { pictureInFrame: null }).frameAspect, 16 / 9)
    assert.equal(derive(node(false), { pictureInFrame }).frameAspect, derive(node(false)).frameAspect)
  })

  it("7. image_viewing handles viewing rendered takes, rest state, and watching pending takes", () => {
    const node = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        version: 2,
        prefixes: [{ number: 2, main: makeMain("image") }],
      }),
    })
    const vm = derive(node)
    assert.deepEqual(vm.surface, { kind: "image_viewing", isWatching: false })
    assert.equal(vm.editing, false)
    assert.equal(vm.canCrop, true)
    assert.equal(vm.showTakeDetails, true)
    assert.equal(vm.inspectedVersion, 2)
    assert.equal(vm.showUnder, false)
    assert.equal(vm.footerRoom, 0)

    // Rest state (here: false)
    const vmRest = derive(makeNode({ asset: node.asset, ui: { here: false } }))
    assert.deepEqual(vmRest.surface, { kind: "image_viewing", isWatching: false })
    assert.equal(vmRest.inFrameMode, "none")
    assert.equal(vmRest.canCrop, false)
    assert.equal(vmRest.showTakesRail, false)
  })

  it("8. video_editing enables Corner, AssetEdit, and 320px footerRoom without legacy pickup controls", () => {
    const node = makeNode({
      asset: makeAsset({ kind: "video", tool: VIDEO_TOOL.id }),
      ui: { here: true, hereWords: true },
    })
    const vm = derive(node)
    assert.deepEqual(vm.surface, { kind: "video_editing" })
    assert.equal(vm.plays, false)
    assert.equal(vm.editing, true)
    assert.equal("showLeadIn" in vm, false)
    assert.equal("showContinueFrom" in vm, false)
    assert.equal(vm.showCorner, true)
    assert.equal(vm.showToolLine, true)
    assert.equal(vm.showAssetEdit, true)
    assert.equal(vm.showUnder, true)
    assert.equal(vm.footerRoom, 320)
    assert.ok(!classesOf(vm).has("plays"))
  })

  it("9. video_playing distinguishes active playback vs watching an in-progress video render", () => {
    const finishedVideo = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: VIDEO_TOOL.id,
        version: 1,
        prefixes: [{ number: 1, main: makeMain("video") }],
      }),
    })
    const vmPlay = derive(finishedVideo)
    assert.deepEqual(vmPlay.surface, { kind: "video_playing", plays: true, isWatching: false })
    assert.equal(vmPlay.plays, true)
    assert.ok(classesOf(vmPlay).has("plays"))
    assert.equal(vmPlay.showTakeDetails, true)
    assert.equal(vmPlay.inspectedVersion, 1)
    assert.equal(vmPlay.showUnder, false)
    assert.equal(vmPlay.showShapeLine, true)

    // Watching a rendering video take disables playback transport & segments (plays: false)
    const watchingVideo = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: VIDEO_TOOL.id,
        standing: "making",
        making: [9],
        takes: [{ id: "take-9", run: 9 }],
      }),
      render: {
        kind: "streaming",
        runNumber: 9,
        takes: [],
        watchTakeId: "take-9",
        canceling: false,
        suppressedTakes: EMPTY_SET,
      },
      ui: { here: true, hereWords: true },
    })
    const vmWatch = derive(watchingVideo)
    assert.deepEqual(vmWatch.surface, { kind: "video_playing", plays: false, isWatching: true })
    assert.equal(vmWatch.plays, false)
    assert.equal(vmWatch.editing, false)
    assert.equal(vmWatch.inFrameMode, "none")
    assert.ok(!classesOf(vmWatch).has("plays"))
  })

  it("9b. a video box with a timeline shows it, or its chat; an ordinary one keeps its page", () => {
    const plan = { version: 2, fps: { num: 24, den: 1 }, frames: 0, shots: [], clips: [] }
    const box = (ui, fields = {}) => makeNode({ asset: makeAsset({ kind: "video", tool: VIDEO_TOOL.id, fields }), ui: { here: true, ...ui } })
    for (const node of [box({}, { video_timeline: plan }), box({ hereWords: true }, { video_timeline: plan }), { ...box({ newTimeline: true }), asset: makeAsset({ kind: "video", tool: "_/minimax-h3" }) }]) {
      const vm = derive(node)
      assert.deepEqual(vm.surface, { kind: "video_timeline", isWatching: false })
      assert.deepEqual([vm.editing, vm.showCorner, vm.showToolLine, vm.showAssetEdit, vm.showUnder, vm.footerRoom], [false, false, false, false, false, 0])
      assert.ok(classesOf(vm).has("planning"))
      assert.deepEqual(derive({ ...node, ui: { ...node.ui, focusTab: "chat" } }).surface, { kind: "video_director_chat" })
    }
    assert.deepEqual(derive(box({ here: false }, { video_timeline: plan })).surface, { kind: "video_playing", plays: true, isWatching: false })
    assert.deepEqual(derive(box({ hereWords: true }, { prompt: "A boat" })).surface, { kind: "video_editing" })
    assert.deepEqual(derive(box({}, { prompt: "A boat" })).surface, { kind: "video_playing", plays: true, isWatching: false })
  })

  it("10. text_note uses text_asset in-frame, unfitted FocusFrame, and hides Takes rail", () => {
    const note = makeNode({
      asset: makeAsset({ kind: "text", fields: { text: "Director notes" } }),
    })
    const vm = derive(note)
    assert.deepEqual(vm.surface, { kind: "text_note" })
    assert.equal(vm.fitted, false)
    assert.equal(vm.inFrameMode, "text_asset")
    assert.equal(vm.showTakesRail, false)
    assert.equal(vm.hasTakes, false)
    assert.equal(vm.showUnder, true)
    assert.equal(vm.showUnderBody, false)
    assert.equal(vm.footerRoom, 0)
    assert.ok(classesOf(vm).has("has-no-takes"))
  })

  it("11. text_tool uses in_frame editor, unfitted FocusFrame, Takes rail, and 220px footerRoom when editing", () => {
    const editingTextTool = makeNode({
      asset: makeAsset({ kind: "text", tool: TEXT_TOOL.id }),
      ui: { here: true, hereWords: true },
    })
    const vmEdit = derive(editingTextTool)
    assert.deepEqual(vmEdit.surface, { kind: "text_tool", editing: true, isWatching: false })
    assert.equal(vmEdit.fitted, false)
    assert.equal(vmEdit.inFrameMode, "in_frame")
    assert.equal(vmEdit.showTakesRail, true)
    assert.equal(vmEdit.hasTakes, true)
    assert.equal(vmEdit.showToolLine, true)
    assert.equal(vmEdit.showAssetEdit, true)
    assert.equal(vmEdit.footerRoom, 220)

    const viewingTextTool = makeNode({
      asset: makeAsset({
        kind: "text",
        tool: TEXT_TOOL.id,
        version: 1,
        prefixes: [{ number: 1, main: makeMain("text", HASH_A, { text: "Answer" }) }],
      }),
      ui: { here: true, hereWords: false },
    })
    const vmView = derive(viewingTextTool)
    assert.deepEqual(vmView.surface, { kind: "text_tool", editing: false, isWatching: false })
    assert.equal(vmView.showTakeDetails, true)
    assert.equal(vmView.inspectedVersion, 1)
    assert.equal(vmView.showAssetEdit, false)
    assert.equal(vmView.footerRoom, 0)
  })

  it("12. media_card handles audio tools, imported audio, generic files, and asset-less nodes", () => {
    const audioEditing = makeNode({
      asset: makeAsset({ kind: "audio", tool: AUDIO_TOOL.id }),
      ui: { here: true, hereWords: true },
    })
    const vmAudioEdit = derive(audioEditing)
    assert.deepEqual(vmAudioEdit.surface, { kind: "media_card", editing: true, isWatching: false })
    assert.equal(vmAudioEdit.fitted, true)
    assert.equal(vmAudioEdit.showAssetEdit, true)
    assert.equal(vmAudioEdit.footerRoom, 220)

    const audioViewing = makeNode({
      asset: makeAsset({
        kind: "audio",
        tool: AUDIO_TOOL.id,
        version: 1,
        prefixes: [{ number: 1, main: makeMain("audio") }],
      }),
      ui: { here: true, hereWords: false },
    })
    const vmAudioView = derive(audioViewing)
    assert.deepEqual(vmAudioView.surface, { kind: "media_card", editing: false, isWatching: false })
    assert.equal(vmAudioView.showBar, true)
    assert.equal(vmAudioView.showUnder, true)

    const fileNode = makeNode({
      asset: makeAsset({ kind: "file", field: "file" }),
    })
    assert.equal(derive(fileNode).surface.kind, "media_card")
  })
})

describe("deriveCardViewModel: strict mode precedence and guards", () => {
  it("video_editor takes highest precedence even if cropping or failed version flags are set", () => {
    const node = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: "cozy/edit",
        timeline: { tracks: [{ clips: [] }] },
        prefixes: [makeFailedVersion(1)],
      }),
      ui: { here: true, viewed: 1 },
    })
    assert.equal(derive(node, { cropping: true }).surface.kind, "video_editor")
  })

  it("failed_take takes precedence over crop_own_image and media viewing even when cropping=true", () => {
    const node = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        prefixes: [{ number: 1, main: makeMain("image") }, makeFailedVersion(2)],
      }),
      ui: { here: true, viewed: 2 },
    })
    const vm = derive(node, { cropping: true })
    assert.equal(vm.surface.kind, "failed_take")
    assert.equal(vm.isCropping, false)
  })

  it("crop_edit_target requires hereWords while crop_own_image activates when !hereWords even if editTargetImg is passed", () => {
    const target = makeEditTarget()
    const baseAsset = makeAsset({
      kind: "image",
      tool: IMAGE_TOOL.id,
      version: 1,
      prefixes: [{ number: 1, main: makeMain("image") }],
    })

    const editingNode = makeNode({ asset: baseAsset, ui: { here: true, hereWords: true } })
    assert.equal(derive(editingNode, { cropping: true, editTargetImg: target }).surface.kind, "crop_edit_target")

    const viewingNode = makeNode({ asset: baseAsset, ui: { here: true, hereWords: false } })
    const vmViewingCrop = derive(viewingNode, { cropping: true, editTargetImg: target })
    assert.equal(vmViewingCrop.surface.kind, "crop_own_image")
  })

  it("stale cropping=true on a non-croppable image falls back cleanly to image_viewing with isCropping=false", () => {
    const absentNode = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        version: 1,
        prefixes: [{ number: 1, main: makeMain("image", HASH_A, { absent: true }) }],
      }),
    })
    const vm = derive(absentNode, { cropping: true })
    assert.deepEqual(vm.surface, { kind: "image_viewing", isWatching: false })
    assert.equal(vm.canCrop, false)
    assert.equal(vm.isCropping, false)
    assert.equal(vm.showTakeDetails, true)
  })

  it("isWatching belt-and-suspenders guard blocks editing even when ui.hereWords is true", () => {
    const watchingImage = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        standing: "making",
        making: [5],
        takes: [{ id: "take-5", run: 5 }],
      }),
      render: {
        kind: "streaming",
        runNumber: 5,
        takes: [],
        watchTakeId: "take-5",
        canceling: false,
        suppressedTakes: EMPTY_SET,
      },
      ui: { here: true, hereWords: true },
    })
    const vm = derive(watchingImage, { editTargetImg: makeEditTarget() })
    assert.deepEqual(vm.surface, { kind: "image_viewing", isWatching: true })
    assert.equal(vm.editing, false)
    assert.equal(vm.showAssetEdit, false)
    assert.equal(vm.inFrameMode, "none")
    assert.equal(vm.showCorner, false)
  })

  it("a box with a model has its row of takes before any lands, and one without has none", () => {
    const without = derive(makeNode({ asset: makeAsset({ kind: "image" }) }))
    assert.equal(without.hasTakes, false)
    assert.ok(classesOf(without).has("has-no-takes"))

    const withModel = derive(makeNode({ asset: makeAsset({ kind: "image", tool: IMAGE_TOOL.id }) }))
    assert.equal(withModel.hasTakes, true)
    assert.ok(!classesOf(withModel).has("has-no-takes"))
  })
})

describe("deriveCardViewModel: footerRoom, showApproved, cardClassName, and orthogonal flags", () => {
  it("footerRoom covers all 4 tiers: 0 (cut/cropping/idle), 160 (slowOpen), 220 (non-image/video fielded), 320 (image/video fielded)", () => {
    const imgEditing = makeNode({
      asset: makeAsset({ kind: "image", tool: IMAGE_TOOL.id }),
      ui: { here: true, hereWords: true },
    })
    assert.equal(derive(imgEditing).footerRoom, 320)

    const textEditing = makeNode({
      asset: makeAsset({ kind: "text", tool: TEXT_TOOL.id }),
      ui: { here: true, hereWords: true },
    })
    assert.equal(derive(textEditing).footerRoom, 220)

    const slowViewing = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        version: 1,
        prefixes: [{ number: 1, main: makeMain("image") }],
      }),
      ui: { here: true, hereWords: false, slowOpen: true },
    })
    const vmSlow = derive(slowViewing)
    assert.equal(vmSlow.footerRoom, 160)
    assert.equal(vmSlow.showStandaloneSlowNotice, true)
    assert.equal(vmSlow.showUnder, false)

    // When cropping while slowOpen, footerRoom drops to 0 and standalone slow notice hides
    const vmSlowCropping = derive(slowViewing, { cropping: true })
    assert.equal(vmSlowCropping.footerRoom, 0)
    assert.equal(vmSlowCropping.showStandaloneSlowNotice, false)

    // When under=true and slowOpen=true, SlowNotice lives inside under (not standalone)
    const vmEditSlow = derive(
      makeNode({
        asset: makeAsset({ kind: "image", tool: IMAGE_TOOL.id }),
        ui: { here: true, hereWords: true, slowOpen: true },
      }),
    )
    assert.equal(vmEditSlow.showUnder, true)
    assert.equal(vmEditSlow.showStandaloneSlowNotice, false)
  })

  it("showApproved and showing-approved class require focused, viewing, pinned, non-absent matching version", () => {
    const approvedNode = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        pinned: true,
        approved: 2,
        version: 2,
        prefixes: [
          { number: 1, main: makeMain("image", HASH_A) },
          { number: 2, main: makeMain("image", HASH_B) },
        ],
      }),
      ui: { here: true, hereWords: false },
    })
    const vmApproved = derive(approvedNode)
    assert.equal(vmApproved.showApproved, true)
    assert.ok(classesOf(vmApproved).has("showing-approved"))

    // Viewing a different version clears showApproved
    assert.equal(derive({ ...approvedNode, ui: { here: true, viewed: 1 } }).showApproved, false)
    // Editing words clears showApproved
    assert.equal(derive({ ...approvedNode, ui: { here: true, hereWords: true } }).showApproved, false)
    // Unpinned clears showApproved
    assert.equal(derive({ ...approvedNode, asset: { ...approvedNode.asset, pinned: false } }).showApproved, false)
    // Absent shown file clears showApproved
    const absentApproved = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        pinned: true,
        approved: 2,
        version: 2,
        prefixes: [{ number: 2, main: makeMain("image", HASH_B, { absent: true }) }],
      }),
    })
    assert.equal(derive(absentApproved).showApproved, false)
    // Missing approved version never falsely matches undefined === undefined
    const noApprovedNum = makeNode({
      asset: makeAsset({ kind: "image", pinned: true, prefixes: [] }),
    })
    assert.equal(derive(noApprovedNum).showApproved, false)
  })

  it("cardClassName composes has-refs, has-no-takes, showing-approved, here, hot, edits, plays accurately", () => {
    const videoPlayingHot = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: VIDEO_TOOL.id,
        pinned: true,
        approved: 1,
        version: 1,
        prefixes: [{ number: 1, main: makeMain("video") }],
      }),
      ui: { here: true, hot: true, refused: "GPU busy" },
    })
    const vm = derive(videoPlayingHot, { hasRefs: true })
    assert.equal(vm.cardClassName, "card focus-card has-refs showing-approved here hot plays")
    assert.equal(vm.refusedMessage, "GPU busy")

    const quietNote = makeNode({
      asset: makeAsset({ kind: "text" }),
      ui: { here: false },
    })
    assert.equal(derive(quietNote, { hasRefs: false }).cardClassName, "card focus-card has-no-takes")
  })

  it("looking (non-image node with image-making tool) hides draft controls and status in Focus", () => {
    // Non-image node using an image tool while viewing a take -> looking=true
    const lookingNode = makeNode({
      asset: makeAsset({
        kind: "text",
        tool: IMAGE_TOOL.id,
        version: 1,
        prefixes: [{ number: 1, main: makeMain("image") }],
      }),
      ui: { here: true, hereWords: false, warned: true, warnings: ["slow model"] },
    })
    const vmLooking = derive(lookingNode)
    assert.equal(vmLooking.showShapeLine, false)
    assert.equal(vmLooking.showAssetEdit, false)
    assert.equal(vmLooking.showStatus, false)
  })
})
