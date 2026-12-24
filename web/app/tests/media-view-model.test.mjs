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

const { absentStorageNote, activeMediaRun, deriveMediaState, downloadable, readOrbitMeta, sourceOf } = await import(
  "../src/canvas/mediaViewModel.ts"
)
const { EMPTY_SET, QUIET_RENDER, asNodeId } = await import("../src/canvas/state/types.ts")

const HASH_A = "a".repeat(64)
const HASH_B = "b".repeat(64)
const HASH_C = "c".repeat(64)
const HASH_D = "d".repeat(64)
const HASH_E = "e".repeat(64)
const HASH_F = "f".repeat(64)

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

function makeMain(field, hash, overrides = {}) {
  const ext = field === "image" ? "png" : field === "video" ? "mp4" : field === "audio" ? "wav" : "bin"
  return {
    output: field,
    path: `files/${hash}.${ext}`,
    sha256: `sha256:${hash}`,
    field,
    ...overrides,
  }
}

function makeAsset(overrides = {}) {
  return {
    name: "card_1",
    kind: "image",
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
    ui: {},
    ...overrides,
  }
}

function derive(node, overrides = {}) {
  return deriveMediaState({
    view: node,
    projectId: "proj-1",
    tools: TOOLS,
    fileUrl: (projectId, path) => `/api/projects/${projectId}/${path}`,
    ...overrides,
  })
}

function makeGlimpse(overrides = {}) {
  return {
    run: "run-uuid-1",
    number: 7,
    output: "video",
    index: 0,
    rev: 2,
    media: "video",
    label: "Shot 1",
    ...overrides,
  }
}

describe("mediaViewModel pure helpers", () => {
  it("downloadable accepts local files/<64-hex> paths and rejects absent or malformed paths", () => {
    assert.equal(downloadable({ path: `files/${HASH_A}.png`, absent: false }), true)
    assert.equal(downloadable({ path: `files/${HASH_A}`, absent: undefined }), true)
    assert.equal(downloadable({ path: `files/${HASH_A}.png`, absent: true }), false)
    assert.equal(downloadable({ path: "../etc/passwd", absent: false }), false)
    assert.equal(downloadable({ path: "files/short.png", absent: false }), false)
  })

  it("readOrbitMeta parses orbit metadata with safe defaults", () => {
    assert.equal(readOrbitMeta(null), null)
    assert.equal(readOrbitMeta({ metadata: {} }), null)
    assert.deepEqual(readOrbitMeta({ metadata: { orbit: {} } }), {
      degrees: 360,
      direction: "cw",
      loops: true,
    })
    assert.deepEqual(readOrbitMeta({ metadata: { orbit: { degrees: 180, direction: "ccw", loops: false } } }), {
      degrees: 180,
      direction: "ccw",
      loops: false,
    })
    assert.deepEqual(readOrbitMeta({ metadata: { orbit: { degrees: -10, direction: "sideways" } } }), {
      degrees: 360,
      direction: "cw",
      loops: true,
    })
  })

  it("sourceOf handles placing, live making videos, video glimpses, local files, and remote machines", () => {
    const placingNode = makeNode({
      asset: makeAsset({ kind: "video" }),
      overlay: {
        kind: "creating",
        tempId: asNodeId("node-1"),
        stage: "placing",
        seq: Number.POSITIVE_INFINITY,
        placing: { media: "video", stage: "sending", stem: "clip", abort: new AbortController() },
      },
    })
    assert.equal(sourceOf(placingNode, null), null)

    const makingVideo = makeNode({
      asset: makeAsset({ kind: "video", tool: VIDEO_TOOL.id, standing: "making", making: [12] }),
    })
    assert.deepEqual(sourceOf(makingVideo, null), { run: 12, output: "video" })

    const makingVideoWithGlimpse = makeNode({
      asset: makeAsset({ kind: "video", tool: VIDEO_TOOL.id, standing: "making", making: [12] }),
      render: {
        kind: "streaming",
        runNumber: 12,
        takes: [],
        glimpse: makeGlimpse({ number: 12, media: "video" }),
        canceling: false,
        suppressedTakes: EMPTY_SET,
      },
    })
    assert.equal(sourceOf(makingVideoWithGlimpse, null), null)

    const localVideo = makeMain("video", HASH_A)
    assert.deepEqual(sourceOf(makeNode({ asset: makeAsset({ kind: "video" }) }), localVideo), {
      path: localVideo.path,
    })

    const badPathVideo = makeMain("video", HASH_A, { path: "evil/path.mp4" })
    assert.equal(sourceOf(makeNode({ asset: makeAsset({ kind: "video" }) }), badPathVideo), null)

    const remoteVideo = makeMain("video", HASH_A, { absent: true, machine: "gremmy", run: 9, output: "video/0" })
    assert.deepEqual(sourceOf(makeNode({ asset: makeAsset({ kind: "video" }) }), remoteVideo), {
      run: 9,
      output: "video/0",
    })

    const absentNoMachine = makeMain("video", HASH_A, { absent: true, run: 9 })
    assert.equal(sourceOf(makeNode({ asset: makeAsset({ kind: "video" }) }), absentNoMachine), null)

    const localImage = makeMain("image", HASH_A)
    assert.equal(sourceOf(makeNode(), localImage), null)
  })

  it("activeMediaRun prefers makingRun when on its way and falls back to arriving", () => {
    const makingNode = makeNode({
      asset: makeAsset({ standing: "making", making: [5, 3] }),
    })
    assert.equal(activeMediaRun(makingNode, 99), 3)

    const idleNode = makeNode({ asset: makeAsset({ standing: undefined, making: [] }) })
    assert.equal(activeMediaRun(idleNode, 42), 42)
    assert.equal(activeMediaRun(idleNode, undefined), undefined)
  })

  it("absentStorageNote formats named and unnamed host machines", () => {
    assert.equal(absentStorageNote("gremmy"), "Stored on gremmy")
    assert.equal(absentStorageNote(undefined), "Stored on another computer")
    assert.equal(absentStorageNote(null), "Stored on another computer")
    assert.equal(absentStorageNote(""), "Stored on another computer")
  })
})

describe("deriveMediaState: all 11 MediaPrimaryState variants", () => {
  it("1. local_preview renders dropped file preview before upload and while matching sha256", () => {
    const beforeUpload = makeNode({
      asset: undefined,
      ui: { preview: { url: "blob:local-1" } },
    })
    const vm1 = derive(beforeUpload)
    assert.deepEqual(vm1.primary, { kind: "local_preview", url: "blob:local-1" })
    assert.equal(vm1.blank, false)

    const matchingSha = makeNode({
      asset: makeAsset({
        kind: "image",
        prefixes: [{ number: 1, main: makeMain("image", HASH_A) }],
        version: 1,
      }),
      ui: { preview: { url: "blob:local-2", sha256: HASH_A } },
    })
    const vm2 = derive(matchingSha)
    assert.deepEqual(vm2.primary, { kind: "local_preview", url: "blob:local-2" })
  })

  it("2. glimpse renders streaming preview, failed preview, and arriving absent preview", () => {
    const g = makeGlimpse({ number: 7, media: "video" })
    const streaming = makeNode({
      asset: makeAsset({ kind: "video", tool: VIDEO_TOOL.id, standing: "making", making: [7] }),
      render: {
        kind: "streaming",
        runNumber: 7,
        takes: [],
        glimpse: g,
        canceling: false,
        suppressedTakes: EMPTY_SET,
      },
      ui: { here: true },
    })
    const vmStream = derive(streaming)
    assert.deepEqual(vmStream.primary, { kind: "glimpse", glimpse: g, failed: false, open: true })
    assert.ok(vmStream.classNames.split(" ").includes("glimpsed"))
    assert.equal(vmStream.showFullShimmer, false)
    assert.equal(vmStream.showLatentPreview, false)

    const failed = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: VIDEO_TOOL.id,
        standing: undefined,
        failure: { message: "OOM" },
      }),
      render: {
        kind: "streaming",
        runNumber: 7,
        takes: [],
        glimpse: g,
        canceling: false,
        suppressedTakes: EMPTY_SET,
      },
    })
    const vmFailed = derive(failed)
    assert.deepEqual(vmFailed.primary, { kind: "glimpse", glimpse: g, failed: true, open: false })

    const arrivingAbsent = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: VIDEO_TOOL.id,
        version: 1,
        prefixes: [{ number: 1, run: 7, main: makeMain("video", HASH_A, { absent: true }) }],
      }),
      render: {
        kind: "arriving",
        runNumber: 7,
        glimpse: g,
        suppressedTakes: EMPTY_SET,
      },
    })
    const vmArriving = derive(arrivingAbsent, { arriving: 7 })
    assert.deepEqual(vmArriving.primary, { kind: "glimpse", glimpse: g, failed: false, open: false })

    // Glimpse belonging to a different run is ignored (cl-945)
    const mismatched = makeNode({
      asset: makeAsset({ kind: "video", tool: VIDEO_TOOL.id, standing: "making", making: [8] }),
      render: {
        kind: "streaming",
        runNumber: 7,
        takes: [],
        glimpse: g,
        canceling: false,
        suppressedTakes: EMPTY_SET,
      },
    })
    assert.notEqual(derive(mismatched).primary.kind, "glimpse")

    // Explicitly viewing a historical take suppresses glimpse
    const viewedOther = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: VIDEO_TOOL.id,
        standing: "making",
        making: [7],
        prefixes: [{ number: 1, main: makeMain("video", HASH_A) }],
      }),
      render: {
        kind: "streaming",
        runNumber: 7,
        takes: [],
        glimpse: g,
        canceling: false,
        suppressedTakes: EMPTY_SET,
      },
      ui: { viewed: 1 },
    })
    assert.notEqual(derive(viewedOther).primary.kind, "glimpse")
  })

  it("3. orbit_video activates for open local video with orbit metadata", () => {
    const main = makeMain("video", HASH_A, {
      metadata: { orbit: { degrees: 180, direction: "ccw", loops: false } },
    })
    const node = makeNode({
      asset: makeAsset({ kind: "video", version: 1, prefixes: [{ number: 1, main }] }),
      ui: { here: true },
    })
    const vm = derive(node)
    assert.equal(vm.primary.kind, "orbit_video")
    assert.equal(vm.primary.path, `/api/projects/proj-1/${main.path}`)
    assert.deepEqual(vm.primary.orbit, { degrees: 180, direction: "ccw", loops: false })
    assert.equal(vm.showOrbitBadge, false)
  })

  it("4. active_player covers local video, machine stream, open audio with backdrop, remote absent video, and playhead handoff", () => {
    const videoMain = makeMain("video", HASH_A, { fps: 30 })
    const openVideo = makeNode({
      asset: makeAsset({ kind: "video", version: 1, prefixes: [{ number: 1, run: 4, main: videoMain }] }),
      ui: { here: true },
    })
    const vmVideo = derive(openVideo, { playhead: { run: 4, at: 2.75 } })
    assert.equal(vmVideo.primary.kind, "active_player")
    assert.equal(vmVideo.primary.field, "video")
    assert.equal(vmVideo.primary.path, `/api/projects/proj-1/${videoMain.path}`)
    assert.equal(vmVideo.primary.machine, undefined)
    assert.equal(vmVideo.primary.playsOn, 2.75)
    assert.equal(vmVideo.primary.fps, 30)
    assert.equal(vmVideo.primary.backdrop, undefined)

    // Playhead for a different run is not handed off
    const vmMismatch = derive(openVideo, { playhead: { run: 99, at: 1.5 } })
    assert.equal(vmMismatch.primary.kind, "active_player")
    assert.equal(vmMismatch.primary.playsOn, undefined)

    // Audio in Focus carries waveform backdrop + FLAC conversion sound metadata
    const audioMain = makeMain("audio", HASH_B)
    const openAudio = makeNode({
      asset: makeAsset({ kind: "audio", version: 1, prefixes: [{ number: 1, main: audioMain }] }),
      ui: { here: true },
    })
    const vmAudio = derive(openAudio)
    assert.equal(vmAudio.primary.kind, "active_player")
    assert.equal(vmAudio.primary.field, "audio")
    assert.deepEqual(vmAudio.primary.sound, { project: "proj-1", sha256: audioMain.sha256 })
    assert.equal(vmAudio.primary.backdrop?.sha256, audioMain.sha256)
    assert.equal(vmAudio.primary.backdropOpen, true)

    // Absent remote video in Focus retains absentNote alongside machine player
    const remoteMain = makeMain("video", HASH_C, { absent: true, machine: "banshou", run: 11 })
    const openRemote = makeNode({
      asset: makeAsset({ kind: "video", version: 1, prefixes: [{ number: 1, run: 11, main: remoteMain }] }),
      ui: { here: true },
    })
    const vmRemote = derive(openRemote)
    assert.equal(vmRemote.primary.kind, "active_player")
    assert.deepEqual(vmRemote.primary.machine, { project: "proj-1", run: 11, output: "video" })
    assert.equal(vmRemote.primary.absentNote, "Stored on banshou")
  })

  it("5. buffered_image computes neighbor window, handles pending watched take, and falls through on mismatched preview", () => {
    const v1 = makeMain("image", HASH_A)
    const v2 = makeMain("image", HASH_B)
    const v3 = makeMain("image", HASH_C)
    const v4 = makeMain("image", HASH_D, { absent: true })
    const v5 = makeMain("image", HASH_E)
    const v6 = makeMain("image", HASH_F)
    const node = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        version: 3,
        prefixes: [
          { number: 1, main: v1 },
          { number: 2, main: v2 },
          { number: 3, main: v3 },
          { number: 4, main: v4 },
          { number: 5, main: v5 },
          { number: 6, main: v6 },
        ],
      }),
      // Mismatched preview sha256 (user switched from v1 to v3) must NOT trap in local_preview
      ui: { preview: { url: "blob:old", sha256: HASH_A } },
    })
    const vm = derive(node)
    assert.equal(vm.primary.kind, "buffered_image")
    assert.equal(vm.primary.drawn?.sha256, v3.sha256)
    assert.equal(vm.primary.near.sha256, v3.sha256)
    // Offsets [+1 (v4 absent -> skipped), -1 (v2), +2 (v5), -2 (v1)]
    assert.deepEqual(vm.primary.neighbors, [v2.sha256, v5.sha256, v1.sha256])
    assert.equal(vm.primary.neighborPaths[v2.sha256], v2.path)
    assert.equal(vm.primary.neighborPaths[v4.sha256], undefined)
    assert.equal(vm.hasImageReference, true)

    // Watching a pending image take keeps nearImage + neighbors warm with drawn=null
    const pendingWatch = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        standing: "making",
        making: [10],
        version: 3,
        takes: [{ id: "take-new", run: 10 }],
        prefixes: [
          { number: 2, main: v2 },
          { number: 3, main: v3 },
        ],
      }),
      render: {
        kind: "streaming",
        runNumber: 10,
        takes: [],
        watchTakeId: "take-new",
        canceling: false,
        suppressedTakes: EMPTY_SET,
      },
      ui: { here: true },
    })
    const vmPending = derive(pendingWatch)
    assert.equal(vmPending.primary.kind, "buffered_image")
    assert.equal(vmPending.primary.drawn, null)
    assert.equal(vmPending.primary.near.sha256, v3.sha256)
    assert.deepEqual(vmPending.primary.neighbors, [v3.sha256, v2.sha256])
    assert.ok(vmPending.classNames.split(" ").includes("pending-image"))
    assert.equal(vmPending.showImageEditAction, false)

    // Arriving absent image stays buffered_image with drawn=null (not absent_file)
    const arrivingImg = makeNode({
      asset: makeAsset({
        kind: "image",
        version: 1,
        prefixes: [{ number: 1, run: 15, main: makeMain("image", HASH_A, { absent: true }) }],
      }),
    })
    const vmArrivingImg = derive(arrivingImg, { arriving: 15 })
    assert.equal(vmArrivingImg.primary.kind, "buffered_image")
    assert.equal(vmArrivingImg.primary.drawn, null)
  })

  it("6. frame_picture renders non-video/image/text files (audio at rest or generic file)", () => {
    const audioMain = makeMain("audio", HASH_A)
    const restAudio = makeNode({
      asset: makeAsset({ kind: "audio", version: 1, prefixes: [{ number: 1, main: audioMain }] }),
      ui: { here: false },
    })
    const vmAudio = derive(restAudio)
    assert.equal(vmAudio.primary.kind, "frame_picture")
    assert.equal(vmAudio.primary.shown.sha256, audioMain.sha256)
    assert.equal(vmAudio.primary.open, false)

    const editingWordsAudio = makeNode({
      asset: makeAsset({ kind: "audio", version: 1, prefixes: [{ number: 1, main: audioMain }] }),
      ui: { here: true, hereWords: true },
    })
    const vmEditing = derive(editingWordsAudio)
    assert.equal(vmEditing.primary.kind, "frame_picture")
    assert.equal(vmEditing.primary.open, true)

    const fileMain = makeMain("file", HASH_B)
    const localFile = makeNode({
      asset: makeAsset({ kind: "file", version: 1, prefixes: [{ number: 1, main: fileMain }] }),
      ui: { here: true },
    })
    const vmFile = derive(localFile)
    assert.equal(vmFile.primary.kind, "frame_picture")
    assert.equal(vmFile.primary.shown.sha256, fileMain.sha256)
    assert.equal(vmFile.primary.open, true)
  })

  it("7. text_answer renders completed and streaming text tool output (and defers to InFrame while streaming in Focus)", () => {
    const textMain = makeMain("text", HASH_A, { text: "Final answer." })
    const completed = makeNode({
      asset: makeAsset({ kind: "text", tool: TEXT_TOOL.id, version: 2, prefixes: [{ number: 2, main: textMain }] }),
      ui: { here: true },
    })
    assert.deepEqual(derive(completed).primary, {
      kind: "text_answer",
      words: "Final answer.",
      version: 2,
      writing: false,
    })

    const streamingAtRest = makeNode({
      asset: makeAsset({ kind: "text", tool: TEXT_TOOL.id, standing: "making", making: [5] }),
      ui: { here: false },
    })
    assert.deepEqual(derive(streamingAtRest, { writing: "Streaming tokens..." }).primary, {
      kind: "text_answer",
      words: "Streaming tokens...",
      version: undefined,
      writing: true,
    })

    // In Focus while streaming: InFrame renders <Answer>, so Media falls back to blank_empty
    const streamingFocused = makeNode({
      asset: makeAsset({ kind: "text", tool: TEXT_TOOL.id, standing: "making", making: [5] }),
      ui: { here: true },
    })
    assert.deepEqual(derive(streamingFocused, { writing: "Streaming tokens..." }).primary, {
      kind: "blank_empty",
      note: undefined,
      glyph: undefined,
    })

    // Plain text note (no tool) does NOT become text_answer
    const plainNote = makeNode({
      asset: makeAsset({ kind: "text", version: 1, prefixes: [{ number: 1, main: textMain }] }),
    })
    assert.notEqual(derive(plainNote).primary.kind, "text_answer")
  })

  it("8. absent_file handles remote stored files (named/unnamed machine) and keeps image neighbor prewarm", () => {
    const absentVideo = makeNode({
      asset: makeAsset({
        kind: "video",
        version: 1,
        prefixes: [{ number: 1, main: makeMain("video", HASH_A, { absent: true, machine: "kuro" }) }],
      }),
    })
    assert.deepEqual(derive(absentVideo).primary, {
      kind: "absent_file",
      machine: "kuro",
      imageBuffer: undefined,
    })

    const absentUnnamed = makeNode({
      asset: makeAsset({
        kind: "file",
        version: 1,
        prefixes: [{ number: 1, main: makeMain("file", HASH_A, { absent: true }) }],
      }),
    })
    assert.deepEqual(derive(absentUnnamed).primary, {
      kind: "absent_file",
      machine: undefined,
      imageBuffer: undefined,
    })

    const v1 = makeMain("image", HASH_A)
    const v2Absent = makeMain("image", HASH_B, { absent: true, machine: "gremmy" })
    const absentImage = makeNode({
      asset: makeAsset({
        kind: "image",
        version: 2,
        prefixes: [
          { number: 1, main: v1 },
          { number: 2, main: v2Absent },
        ],
      }),
    })
    const vmImg = derive(absentImage)
    assert.equal(vmImg.primary.kind, "absent_file")
    assert.equal(vmImg.primary.machine, "gremmy")
    assert.deepEqual(vmImg.primary.imageBuffer?.neighbors, [v1.sha256])
  })

  it("9. timeline_cover shows first non-missing clip sha256 when no rendered film exists yet", () => {
    const editNode = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: "cozy/edit",
        timeline: {
          tracks: [
            {
              clips: [
                { sha256: HASH_A, missing: true },
                { sha256: HASH_B, missing: false },
                { sha256: HASH_C, missing: false },
              ],
            },
          ],
        },
      }),
    })
    const vm = derive(editNode)
    assert.deepEqual(vm.primary, { kind: "timeline_cover", sha256: HASH_B })
    assert.equal(vm.blank, false)
  })

  it("10. blank_words renders prompt text when blank and not covered by making backdrop or streaming text", () => {
    const blankPrompt = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        fields: { prompt: "A sunlit cedar workshop" },
      }),
    })
    const vm = derive(blankPrompt)
    assert.deepEqual(vm.primary, { kind: "blank_words", words: "A sunlit cedar workshop" })
    assert.equal(vm.blank, true)
    assert.ok(vm.classNames.split(" ").includes("blank"))

    // Draft field edits override asset.fields for blank_words
    const withDraft = makeNode({
      asset: makeAsset({ kind: "image", tool: IMAGE_TOOL.id, fields: { prompt: "Old" } }),
      overlay: {
        kind: "writing",
        patches: [],
        fieldDrafts: { prompt: "Updated draft prompt" },
        sentFields: {},
        inFlightCount: 0,
        baseRev: null,
        ownEtags: EMPTY_SET,
        lastOwnEtag: null,
        seq: -1,
      },
    })
    assert.deepEqual(derive(withDraft).primary, { kind: "blank_words", words: "Updated draft prompt" })
  })

  it("11. blank_empty covers timeline hint, file hint, media-kind glyphs, and quiet rest videos", () => {
    const emptyTimeline = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: "cozy/edit",
        timeline: { tracks: [{ clips: [] }] },
      }),
    })
    assert.deepEqual(derive(emptyTimeline).primary, {
      kind: "blank_empty",
      note: "Drag videos and images here",
      glyph: undefined,
    })

    const emptyFile = makeNode({ asset: makeAsset({ kind: "file" }) })
    assert.deepEqual(derive(emptyFile).primary, {
      kind: "blank_empty",
      note: "A file",
      glyph: undefined,
    })

    // Editable blank video & audio cards show their media glyphs
    const emptyVideoTool = makeNode({ asset: makeAsset({ kind: "video", tool: VIDEO_TOOL.id }) })
    assert.deepEqual(derive(emptyVideoTool).primary, { kind: "blank_empty", note: undefined, glyph: "video" })

    const emptyAudioTool = makeNode({ asset: makeAsset({ kind: "audio", tool: AUDIO_TOOL.id }) })
    assert.deepEqual(derive(emptyAudioTool).primary, { kind: "blank_empty", note: undefined, glyph: "sound" })

    // Image card only has faceOf === "edit" when hereWords is true
    const emptyImageEditing = makeNode({
      asset: makeAsset({ kind: "image", tool: IMAGE_TOOL.id }),
      ui: { hereWords: true },
    })
    assert.deepEqual(derive(emptyImageEditing).primary, { kind: "blank_empty", note: undefined, glyph: "picture" })

    // Video at rest (local shown, not open) is NOT blank, renders empty primary slot
    const restVideo = makeNode({
      asset: makeAsset({
        kind: "video",
        version: 1,
        prefixes: [{ number: 1, main: makeMain("video", HASH_A) }],
      }),
    })
    const vmRestVideo = derive(restVideo)
    assert.deepEqual(vmRestVideo.primary, { kind: "blank_empty", note: undefined, glyph: undefined })
    assert.equal(vmRestVideo.blank, false)
  })
})

describe("deriveMediaState: strict precedence rules", () => {
  it("glimpse > local_preview when a dropped image renders a watched pending take with an active glimpse", () => {
    const node = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        standing: "making",
        making: [7],
        version: 1,
        takes: [{ id: "t-pending", run: 7 }],
        prefixes: [{ number: 1, main: makeMain("image", HASH_A) }],
      }),
      render: {
        kind: "streaming",
        runNumber: 7,
        takes: [],
        watchTakeId: "t-pending",
        glimpse: makeGlimpse({ number: 7, media: "image" }),
        canceling: false,
        suppressedTakes: EMPTY_SET,
      },
      ui: { here: true, preview: { url: "blob:dropped", sha256: HASH_A } },
    })
    const vm = derive(node)
    assert.equal(vm.primary.kind, "glimpse")
    assert.ok(vm.classNames.split(" ").includes("glimpsed"))
  })

  it("local_preview > buffered_image when no glimpse is active", () => {
    const node = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        version: 1,
        prefixes: [{ number: 1, main: makeMain("image", HASH_A) }],
      }),
      ui: { here: true, preview: { url: "blob:dropped", sha256: HASH_A } },
    })
    const vm = derive(node)
    assert.equal(vm.primary.kind, "local_preview")
    assert.equal(vm.primary.url, "blob:dropped")
  })

  it("glimpse preserves <Player> for non-video glimpse on open video, suppresses <Player> on video glimpse, and falls back to active_player without glimpse", () => {
    const g = makeGlimpse({ number: 7, media: "image" })
    const streamingOpen = makeNode({
      asset: makeAsset({ kind: "video", tool: VIDEO_TOOL.id, standing: "making", making: [7] }),
      render: {
        kind: "streaming",
        runNumber: 7,
        takes: [],
        glimpse: g,
        canceling: false,
        suppressedTakes: EMPTY_SET,
      },
      ui: { here: true },
    })
    const vmStreaming = derive(streamingOpen)
    assert.equal(vmStreaming.primary.kind, "glimpse")
    assert.equal(vmStreaming.primary.player?.field, "video")
    assert.deepEqual(vmStreaming.primary.player?.machine, { project: "proj-1", run: 7, output: "video" })

    const streamingNoGlimpse = makeNode({
      asset: makeAsset({ kind: "video", tool: VIDEO_TOOL.id, standing: "making", making: [7] }),
      render: { kind: "streaming", runNumber: 7, takes: [], canceling: false, suppressedTakes: EMPTY_SET },
      ui: { here: true },
    })
    const vmNoGlimpse = derive(streamingNoGlimpse)
    assert.equal(vmNoGlimpse.primary.kind, "active_player")
    assert.deepEqual(vmNoGlimpse.primary.machine, { project: "proj-1", run: 7, output: "video" })

    const arrivingOpen = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: VIDEO_TOOL.id,
        version: 1,
        prefixes: [{ number: 1, run: 7, main: makeMain("video", HASH_A, { absent: true, machine: "gremmy" }) }],
      }),
      render: {
        kind: "arriving",
        runNumber: 7,
        glimpse: makeGlimpse({ number: 7, media: "video" }),
        suppressedTakes: EMPTY_SET,
      },
      ui: { here: true },
    })
    const vmArriving = derive(arrivingOpen, { arriving: 7 })
    assert.equal(vmArriving.primary.kind, "glimpse")
    assert.equal(vmArriving.primary.player, undefined)

    // sourceOf coverage for local/absent audio
    const localAudio = makeNode({
      asset: makeAsset({ kind: "audio", version: 1, prefixes: [{ number: 1, main: makeMain("audio", HASH_A) }] }),
    })
    assert.deepEqual(sourceOf(localAudio, { ...localAudio.asset.prefixes[0].main, number: 1 }), { path: `files/${HASH_A}.wav` })

    const absentAudio = makeNode({
      asset: makeAsset({
        kind: "audio",
        version: 1,
        prefixes: [{ number: 1, run: 9, main: makeMain("audio", HASH_A, { absent: true, machine: "gremmy" }) }],
      }),
    })
    assert.deepEqual(sourceOf(absentAudio, { ...absentAudio.asset.prefixes[0].main, number: 1, run: 9 }), { run: 9, output: "audio" })
  })

  it("orbit_video > active_player when open, and falls back cleanly when closed or without projectId", () => {
    const orbitMain = makeMain("video", HASH_A, { metadata: { orbit: { degrees: 360 } } })
    const openOrbit = makeNode({
      asset: makeAsset({ kind: "video", version: 1, prefixes: [{ number: 1, main: orbitMain }] }),
      ui: { here: true },
    })
    assert.equal(derive(openOrbit).primary.kind, "orbit_video")
    assert.equal(derive(openOrbit, { projectId: null }).primary.kind, "blank_empty")

    // When writing words over an orbit video in Focus, open=false so neither OrbitView nor Player mounts, and badge shows
    const writingOrbit = makeNode({
      asset: makeAsset({ kind: "video", version: 1, prefixes: [{ number: 1, main: orbitMain }] }),
      ui: { here: true, hereWords: true },
    })
    const vmWriting = derive(writingOrbit)
    assert.equal(vmWriting.primary.kind, "blank_empty")
    assert.equal(vmWriting.showOrbitBadge, true)
  })

  it("active_player > frame_picture for open audio, while closed audio resolves to frame_picture", () => {
    const audioMain = makeMain("audio", HASH_A)
    const focused = makeNode({
      asset: makeAsset({ kind: "audio", version: 1, prefixes: [{ number: 1, main: audioMain }] }),
      ui: { here: true },
    })
    assert.equal(derive(focused).primary.kind, "active_player")

    const closed = makeNode({
      asset: makeAsset({ kind: "audio", version: 1, prefixes: [{ number: 1, main: audioMain }] }),
      ui: { here: false },
    })
    assert.equal(derive(closed).primary.kind, "frame_picture")
  })
})

describe("deriveMediaState: makingBackdrop, shimmer, latent preview, progress, edit action, orbit badge, classes", () => {
  it("makingBackdrop selects making_media at rest and for watched pending takes in Focus, and made_from otherwise", () => {
    const restMakingImage = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        standing: "making",
        making: [5],
        fields: { prompt: "A rainy street" },
      }),
    })
    const vmRest = derive(restMakingImage)
    assert.equal(vmRest.makingBackdrop, "making_media")
    // Blank words suppressed when makingBackdrop is active
    assert.equal(vmRest.primary.kind, "blank_empty")
    assert.equal(vmRest.showFullShimmer, true)
    assert.equal(vmRest.showLatentPreview, true)

    // In Focus watching a pending take (without hereWords): still making_media
    const focusWatchingVideo = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: VIDEO_TOOL.id,
        standing: "making",
        making: [6],
        takes: [{ id: "t-6", run: 6 }],
      }),
      render: {
        kind: "streaming",
        runNumber: 6,
        takes: [],
        watchTakeId: "t-6",
        canceling: false,
        suppressedTakes: EMPTY_SET,
      },
      ui: { here: true },
    })
    assert.equal(derive(focusWatchingVideo).makingBackdrop, "making_media")

    // In Focus on a blank busy image WITHOUT watching a pending take: falls through to made_from
    const focusBlankBusy = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        standing: "making",
        making: [6],
        fields: { prompt: "A castle" },
      }),
      ui: { here: true },
    })
    const vmMadeFrom = derive(focusBlankBusy)
    assert.equal(vmMadeFrom.makingBackdrop, "made_from")
    assert.equal(vmMadeFrom.primary.kind, "blank_empty")

    // Text tool making while blank and not yet streaming: made_from, but showLatentPreview is false
    const textMaking = makeNode({
      asset: makeAsset({ kind: "text", tool: TEXT_TOOL.id, standing: "making", making: [8] }),
    })
    const vmText = derive(textMaking)
    assert.equal(vmText.makingBackdrop, "made_from")
    assert.equal(vmText.showFullShimmer, true)
    assert.equal(vmText.showLatentPreview, false)

    // Once text starts streaming, shimmer and made_from turn off
    const vmTextStreaming = derive(textMaking, { writing: "Hello" })
    assert.equal(vmTextStreaming.makingBackdrop, "none")
    assert.equal(vmTextStreaming.showFullShimmer, false)
    assert.equal(vmTextStreaming.primary.kind, "text_answer")
  })

  it("renderProgress exposes timeline rendering fraction when busy and disables making_media", () => {
    const renderingTimeline = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: "cozy/edit",
        standing: "making",
        rendering: 0.42,
        timeline: { tracks: [{ clips: [] }] },
      }),
    })
    const vm = derive(renderingTimeline)
    assert.equal(vm.renderProgress, 0.42)
    assert.equal(vm.makingBackdrop, "none")
    assert.equal(vm.showFullShimmer, true)

    // Zero progress is still defined
    const zeroProgress = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: "cozy/edit",
        standing: "making",
        rendering: 0,
        timeline: { tracks: [{ clips: [] }] },
      }),
    })
    assert.equal(derive(zeroProgress).renderProgress, 0)
  })

  it("showLatentPreview obeys pinned vs unpinned rules at rest and suppresses on viewed or glimpse", () => {
    const existingMain = makeMain("image", HASH_A)
    const restMakingPinned = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        standing: "making",
        making: [9],
        pinned: true,
        version: 1,
        prefixes: [{ number: 1, main: existingMain }],
      }),
    })
    // For visual media at rest, makingMedia is true so latent preview still shows over its references
    assert.equal(derive(restMakingPinned).showLatentPreview, true)

    // For pinned audio at rest (not visual, not busy because shown exists): latent preview stays off
    const restMakingPinnedAudio = makeNode({
      asset: makeAsset({
        kind: "audio",
        tool: AUDIO_TOOL.id,
        standing: "making",
        making: [9],
        pinned: true,
        version: 1,
        prefixes: [{ number: 1, main: makeMain("audio", HASH_A) }],
      }),
    })
    assert.equal(derive(restMakingPinnedAudio).showLatentPreview, false)

    // Unpinned audio at rest while making: latent preview is allowed
    const restMakingUnpinnedAudio = makeNode({
      asset: makeAsset({
        kind: "audio",
        tool: AUDIO_TOOL.id,
        standing: "making",
        making: [9],
        pinned: false,
        version: 1,
        prefixes: [{ number: 1, main: makeMain("audio", HASH_A) }],
      }),
    })
    assert.equal(derive(restMakingUnpinnedAudio).showLatentPreview, true)
  })

  it("showImageEditAction, showOrbitBadge, slid, alpha, writing, and image-editing classNames", () => {
    const imgMain = makeMain("image", HASH_A, { alpha: true })
    const focusedImage = makeNode({
      asset: makeAsset({
        kind: "image",
        tool: IMAGE_TOOL.id,
        version: 2,
        prefixes: [{ number: 2, main: imgMain }],
      }),
      ui: { here: true, slid: 2 },
    })
    const vm = derive(focusedImage)
    assert.equal(vm.showImageEditAction, true)
    assert.equal(vm.slid, true)
    assert.equal(vm.hasImageReference, true)
    assert.deepEqual(vm.classNames.split(" ").sort(), ["alpha", "image-asset", "media", "slid"])

    // Entering image editing words hides image edit action & image reference, adds image-editing + writing
    const editingImage = makeNode({
      asset: focusedImage.asset,
      ui: { here: true, hereWords: true, slid: 1 },
    })
    const vmEdit = derive(editingImage)
    assert.equal(vmEdit.showImageEditAction, false)
    assert.equal(vmEdit.slid, false)
    assert.equal(vmEdit.hasImageReference, false)
    assert.deepEqual(vmEdit.classNames.split(" ").sort(), ["alpha", "image-asset", "image-editing", "media", "writing"])

    // Imported image without tool never shows Edit button
    const noToolImage = makeNode({
      asset: makeAsset({ kind: "image", version: 1, prefixes: [{ number: 1, main: imgMain }] }),
      ui: { here: true },
    })
    assert.equal(derive(noToolImage).showImageEditAction, false)

    // Orbit badge shows at rest when not busy, hides while busy
    const orbitMain = makeMain("video", HASH_A, { metadata: { orbit: { degrees: 360 } } })
    const restOrbit = makeNode({
      asset: makeAsset({ kind: "video", version: 1, prefixes: [{ number: 1, main: orbitMain }] }),
    })
    assert.equal(derive(restOrbit).showOrbitBadge, true)

    const busyOrbit = makeNode({
      asset: makeAsset({
        kind: "video",
        tool: VIDEO_TOOL.id,
        standing: "making",
        making: [3],
        takes: [{ id: "t-3", run: 3 }],
        version: 1,
        prefixes: [{ number: 1, main: orbitMain }],
      }),
      render: {
        kind: "streaming",
        runNumber: 3,
        takes: [],
        watchTakeId: "t-3",
        canceling: false,
        suppressedTakes: EMPTY_SET,
      },
      ui: { here: true, hereWords: true },
    })
    assert.equal(derive(busyOrbit).showOrbitBadge, false)
  })
})
