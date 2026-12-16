import assert from "node:assert/strict"
import test from "node:test"
import { loadTs } from "./_ts_loader.mjs"

function createTestHarness(views, poses, tools) {
  const stageHandlers = new Map()
  const winListeners = new Map()
  const prevWindow = globalThis.window
  const prevDocument = globalThis.document
  const prevElement = globalThis.Element

  class FakeElement {
    closest() { return null }
    setPointerCapture() {}
    hasPointerCapture() { return false }
    releasePointerCapture() {}
  }

  globalThis.Element = FakeElement
  globalThis.document = { activeElement: null, body: new FakeElement(), visibilityState: "visible", addEventListener() {}, removeEventListener() {} }
  globalThis.window = {
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, new Set())
      winListeners.get(type).add(fn)
    },
    removeEventListener(type, fn) {
      winListeners.get(type)?.delete(fn)
    },
  }

  const stage = {
    on(ev, fn) { stageHandlers.set(ev, fn) },
    off(ev) { stageHandlers.delete(ev) },
  }

  const root = {
    style: { cursor: "" },
    focus() {},
    addEventListener() {},
    removeEventListener() {},
  }

  const calls = {
    setWidth: [],
    setShape: [],
    drawShape: [],
    cancelPull: [],
    setResize: [],
    invalidates: 0,
  }

  const nodes = Object.keys(views).map((name, i) => ({
    id: `n_${i}`,
    data: { name },
    selected: false,
    position: { x: poses[name].x, y: poses[name].y },
    bounds: { x: poses[name].x, y: poses[name].y, w: poses[name].w, h: poses[name].h },
  }))

  const board = {
    getNodes: () => nodes,
    getNode: (id) => nodes.find((n) => n.id === id),
    byName: (name) => nodes.find((n) => n.data.name === name),
    select() {},
    upsertNodes() {},
    query: () => [],
  }

  const store = {
    tools: { get: () => tools },
    inPlace: null,
    get: (name) => views[name],
    poseOf: (name) => poses[name],
    setWidth(name, width, keep = true) {
      calls.setWidth.push({ name, width, keep })
      poses[name] = { ...poses[name], w: width }
    },
    setShape(name, control, width, shape) {
      calls.setShape.push({ name, control, width, shape })
    },
    drawShape(name, width, height) {
      calls.drawShape.push({ name, width, height })
    },
    cancelPull(name, width) {
      calls.cancelPull.push({ name, width })
    },
    boxOf: () => undefined,
  }

  const restore = () => {
    globalThis.window = prevWindow
    globalThis.document = prevDocument
    globalThis.Element = prevElement
  }

  const emitWindow = (type, event) => {
    for (const fn of [...(winListeners.get(type) ?? [])]) fn(event)
  }

  return {
    stage,
    stageHandlers,
    root,
    board,
    store,
    calls,
    emitWindow,
    restore,
    options: {
      root,
      stage,
      viewport: {},
      camera: {
        hold() {},
        getViewport: () => ({ x: 0, y: 0, zoom: 1 }),
        screenToWorld: (p) => p,
        worldToScreen: (p) => p,
        fitView: () => Promise.resolve(true),
        setViewport: () => Promise.resolve(true),
      },
      board,
      store,
      hitOf: (target) => target?._hit ?? null,
      scene: {
        setHover() {},
        setResize(name, label) { calls.setResize.push({ name, label }) },
        setMarquee() {},
        leadsOf: () => undefined,
      },
      props: () => ({
        store,
        active: true,
        disabled: false,
        locked: false,
        onSelectionChange() {},
        onMoveEnd() {},
        onNodeClick() {},
        onNodeDoubleClick() {},
        onPaneClick() {},
        onPaneDoubleClick() {},
        onNodeContextMenu() {},
        onDragStart() {},
        onDrag() {},
        onDragStop() {},
        onDragCancel() {},
      }),
      invalidate() { calls.invalidates += 1 },
    },
  }
}

test("Canvas-mode corner resize is strictly fixed-aspect proportional for generating tool nodes and rendered media", async () => {
  const tools = new Map([
    [
      "img-gen/draw",
      {
        id: "img-gen/draw",
        label: "Draw",
        makes: "image",
        fields: [{ field: "aspect_ratio", type: "shape", label: "Aspect ratio", ratios: ["16:9", "1:1", "9:16"], default: "1:1" }],
      },
    ],
    [
      "vid-gen/shot",
      {
        id: "vid-gen/shot",
        label: "Shot",
        makes: "video",
        fields: [{ field: "aspect_ratio", type: "shape", label: "Aspect ratio", min: 0.25, max: 4, default: "16:9" }],
      },
    ],
  ])

  const views = {
    empty_img: {
      id: "id-empty_img",
      localName: "empty_img",
      overlay: { kind: "idle" },
      pose: { kind: "synced", box: { x: 0, y: 0, w: 300 } },
      render: { kind: "quiet" },
      ui: {},
      asset: { name: "empty_img", kind: "image", tool: "img-gen/draw", fields: { aspect_ratio: "1:1" } },
    },
    empty_vid: {
      id: "id-empty_vid",
      localName: "empty_vid",
      overlay: { kind: "idle" },
      pose: { kind: "synced", box: { x: 400, y: 0, w: 360 } },
      render: { kind: "quiet" },
      ui: {},
      asset: { name: "empty_vid", kind: "video", tool: "vid-gen/shot", fields: { aspect_ratio: "16:9" } },
    },
    rendered_photo: {
      id: "id-rendered_photo",
      localName: "rendered_photo",
      overlay: { kind: "idle" },
      pose: { kind: "synced", box: { x: 900, y: 0, w: 240 } },
      render: { kind: "quiet" },
      ui: {},
      asset: { name: "rendered_photo", kind: "image", sha256: "sha256:abc", path: "photo.png", field: "image", width: 1200, height: 800 },
    },
  }
  const poses = {
    empty_img: { x: 0, y: 0, w: 300, h: 332 },
    empty_vid: { x: 400, y: 0, w: 360, h: 235 },
    rendered_photo: { x: 900, y: 0, w: 240, h: 192 },
  }

  const h = createTestHarness(views, poses, tools)
  const { createInteraction } = await loadTs("canvas/board/Interaction.ts")
  const { aspectOf, NARROWEST, WIDEST } = await loadTs("canvas/shown.ts")
  const interaction = createInteraction(h.options)

  try {
    // 1. Empty generating image tool node (1:1): drag wide-and-short (+150px X, -100px Y).
    //    Must scale proportionally via setWidth only, never drawShape / setShape, never show ratio pill.
    const imgTarget = { _hit: { name: "empty_img", part: "corner" } }
    const aspectBefore = aspectOf(views.empty_img)
    assert.equal(aspectBefore, 1)

    h.stageHandlers.get("pointerdowncapture")({
      button: 0,
      pointerId: 1,
      pointerType: "mouse",
      clientX: 300,
      clientY: 300,
      target: imgTarget,
      nativeEvent: { target: null },
      preventDefault() {},
    })
    assert.equal(interaction.state().resizing, "empty_img")

    h.emitWindow("pointermove", { pointerId: 1, clientX: 450, clientY: 200 })
    h.stageHandlers.get("pointerup")({
      button: 0,
      pointerId: 1,
      pointerType: "mouse",
      clientX: 450,
      clientY: 200,
      target: imgTarget,
      nativeEvent: { target: null },
    })

    assert.equal(h.calls.drawShape.length, 0, "Canvas drag never calls store.drawShape")
    assert.equal(h.calls.setShape.length, 0, "Canvas drag never calls store.setShape")
    assert.equal(views.empty_img.asset.fields.aspect_ratio, "1:1", "aspect_ratio field untouched")
    assert.equal(aspectOf(views.empty_img), aspectBefore, "displayed aspect ratio stays fixed 1:1")
    assert.deepEqual(h.calls.setWidth, [
      { name: "empty_img", width: 450, keep: false },
      { name: "empty_img", width: 450, keep: true },
    ])
    for (const entry of h.calls.setResize) {
      assert.equal(entry.label, undefined, `Canvas setResize never passes a ratio pill label: ${JSON.stringify(entry)}`)
    }
    assert.deepEqual(h.calls.setResize.at(-1), { name: null, label: undefined })

    // 2. Empty generating video tool node (16:9): drag far past max width and far below min width.
    //    Clamps cleanly to [NARROWEST, WIDEST], still never mutating output aspect ratio.
    h.calls.setWidth.length = 0
    h.calls.setResize.length = 0
    const vidTarget = { _hit: { name: "empty_vid", part: "corner" } }
    h.stageHandlers.get("pointerdowncapture")({
      button: 0,
      pointerId: 2,
      pointerType: "mouse",
      clientX: 360,
      clientY: 202.5,
      target: vidTarget,
      nativeEvent: { target: null },
      preventDefault() {},
    })
    // Drag way down-right (+3000px) -> clamped to WIDEST
    h.emitWindow("pointermove", { pointerId: 2, clientX: 3360, clientY: 1200 })
    // Drag way up-left (-1000px) -> clamped to NARROWEST
    h.emitWindow("pointermove", { pointerId: 2, clientX: -640, clientY: -800 })
    h.stageHandlers.get("pointerup")({
      button: 0,
      pointerId: 2,
      pointerType: "mouse",
      clientX: -640,
      clientY: -800,
      target: vidTarget,
      nativeEvent: { target: null },
    })

    assert.equal(h.calls.drawShape.length, 0, "video tool Canvas drag never calls store.drawShape")
    assert.equal(h.calls.setShape.length, 0, "video tool Canvas drag never calls store.setShape")
    assert.equal(views.empty_vid.asset.fields.aspect_ratio, "16:9", "video tool aspect_ratio untouched")
    assert.deepEqual(h.calls.setWidth, [
      { name: "empty_vid", width: WIDEST, keep: false },
      { name: "empty_vid", width: NARROWEST, keep: false },
      { name: "empty_vid", width: NARROWEST, keep: true },
    ])
    for (const entry of h.calls.setResize) {
      assert.equal(entry.label, undefined, "video tool Canvas drag never shows a ratio pill label")
    }

    // 3. Rendered image node: Escape cancels resize cleanly via cancelPull without committing width or shape.
    h.calls.setWidth.length = 0
    h.calls.cancelPull.length = 0
    const photoTarget = { _hit: { name: "rendered_photo", part: "corner" } }
    h.stageHandlers.get("pointerdowncapture")({
      button: 0,
      pointerId: 3,
      pointerType: "mouse",
      clientX: 240,
      clientY: 160,
      target: photoTarget,
      nativeEvent: { target: null },
      preventDefault() {},
    })
    h.emitWindow("pointermove", { pointerId: 3, clientX: 360, clientY: 240 })
    assert.equal(h.calls.setWidth.length, 1)
    assert.equal(h.calls.setWidth[0].width, 360)
    assert.equal(h.calls.setWidth[0].keep, false)

    h.emitWindow("keydown", { key: "Escape", target: null, preventDefault() {} })
    assert.deepEqual(h.calls.cancelPull, [{ name: "rendered_photo", width: 240 }])
    assert.equal(h.calls.setShape.length, 0)
    assert.equal(interaction.state().resizing, null)
  } finally {
    interaction.destroy()
    h.restore()
  }
})

test("Variable aspect ratio resizing stays strictly scoped to Focus mode when composing a new image/video take", async () => {
  const { reshapes } = await loadTs("canvas/shown.ts")

  // Empty generating tool node -> reshapes (in Focus, hereWords is true so Corner mounts).
  const emptyTool = {
    id: "id-gen",
    localName: "gen",
    overlay: { kind: "idle" },
    pose: { kind: "synced", box: { x: 0, y: 0, w: 300 } },
    render: { kind: "quiet" },
    ui: {},
    asset: { name: "gen", kind: "image", tool: "img-gen/draw", fields: {} },
  }
  assert.equal(reshapes(emptyTool), true)

  // Tool node that already has a rendered image, viewing that take (!hereWords) -> does NOT reshape.
  const renderedTake = {
    id: "id-gen",
    localName: "gen",
    overlay: { kind: "idle" },
    pose: { kind: "synced", box: { x: 0, y: 0, w: 300 } },
    render: { kind: "quiet" },
    ui: { here: true },
    asset: {
      name: "gen",
      kind: "image",
      tool: "img-gen/draw",
      version: 1,
      prefixes: [{ number: 1, main: { output: "image", path: "v1.png", sha256: "sha256:111", field: "image", width: 1024, height: 1024 } }],
    },
  }
  assert.equal(reshapes(renderedTake), false)

  // Same tool node after clicking "+ New take" / "Edit" in Focus (hereWords: true) -> reshapes for the new take.
  assert.equal(reshapes({ ...renderedTake, ui: { ...renderedTake.ui, hereWords: true } }), true)

  // Raw imported image (no tool) -> NEVER reshapes, even if hereWords were somehow set.
  const rawImage = {
    id: "id-photo",
    localName: "photo",
    overlay: { kind: "idle" },
    pose: { kind: "synced", box: { x: 0, y: 0, w: 300 } },
    render: { kind: "quiet" },
    ui: { here: true, hereWords: true },
    asset: { name: "photo", kind: "image", sha256: "sha256:222", path: "p.png", field: "image", width: 800, height: 600 },
  }
  assert.equal(reshapes(rawImage), false)
})
