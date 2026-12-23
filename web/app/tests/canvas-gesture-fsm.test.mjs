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
  DEFAULT_MAX_WIDTH,
  DEFAULT_MIN_WIDTH,
  DOUBLE_MS,
  DOUBLE_PX,
  DRAG_PX,
  INITIAL_GESTURE_STATE,
  PART_TAP_HANDLERS,
  TAP_PX,
  activePointerId,
  clampDragDelta,
  computeResizeWidth,
  isCameraHeld,
  readingOrder,
  stepGesture,
} = await import("../src/canvas/board/gestureFsm.ts")

const { WORLD_MAX, WORLD_MIN } = await import("../src/canvas/board/Camera.ts")

function makeNode(id, name, { x = 100, y = 100, w = 240, h = 180, selected = false } = {}) {
  return {
    id,
    type: "element",
    data: { name, width: w },
    position: { x, y },
    bounds: { x, y, w, h },
    selected,
  }
}

function makeEnv(overrides = {}) {
  const nodes = overrides.nodes ?? [
    makeNode("n1", "image_1", { x: 100, y: 100, w: 240, h: 180, selected: false }),
    makeNode("n2", "image_2", { x: 420, y: 100, w: 240, h: 180, selected: false }),
  ]
  const followersById = overrides.followersById ?? {}
  const viewport = overrides.viewport ?? { x: 0, y: 0, zoom: 1 }
  return {
    active: true,
    disabled: false,
    locked: false,
    spaceHeld: false,
    activeTouchCount: 0,
    lastCardTap: null,
    lastPaneTap: null,
    selectedIds: () => new Set(nodes.filter((n) => n.selected).map((n) => n.id)),
    nodesForIds: (ids) => nodes.filter((n) => ids.has(n.id)),
    followersOf: (picked) => picked.flatMap((n) => followersById[n.id] ?? []),
    nodeById: (id) => nodes.find((n) => n.id === id),
    getViewport: () => viewport,
    screenToWorld: (p) => ({ x: (p.x - viewport.x) / viewport.zoom, y: (p.y - viewport.y) / viewport.zoom }),
    queryBox: (box) =>
      nodes
        .filter(
          (n) =>
            n.bounds.x <= box.x + box.w &&
            n.bounds.x + n.bounds.w >= box.x &&
            n.bounds.y <= box.y + box.h &&
            n.bounds.y + n.bounds.h >= box.y,
        )
        .map((n) => n.id),
    resizeStartOf: (name) => {
      const node = nodes.find((n) => n.data.name === name)
      return node ? { startW: node.bounds.w, startBodyW: node.bounds.w, startH: node.bounds.h } : null
    },
    isPointOnBox: (pt) =>
      nodes.some(
        (n) =>
          pt.x >= n.bounds.x &&
          pt.x <= n.bounds.x + n.bounds.w &&
          pt.y >= n.bounds.y &&
          pt.y <= n.bounds.y + n.bounds.h,
      ),
    ...overrides,
  }
}

function downEvent(overrides = {}) {
  return {
    type: "pointer_down",
    pointerId: 1,
    pointerType: "mouse",
    button: 0,
    client: { x: 200, y: 200 },
    shiftKey: false,
    ctrlKey: false,
    metaKey: false,
    altKey: false,
    hit: null,
    node: null,
    leftField: false,
    now: 1000,
    ...overrides,
  }
}

function moveEvent(overrides = {}) {
  return {
    type: "pointer_move",
    pointerId: 1,
    client: { x: 200, y: 200 },
    altKey: false,
    ...overrides,
  }
}

function upEvent(overrides = {}) {
  return {
    type: "pointer_up",
    pointerId: 1,
    pointerType: "mouse",
    client: { x: 200, y: 200 },
    shiftKey: false,
    ctrlKey: false,
    metaKey: false,
    altKey: false,
    now: 1050,
    ...overrides,
  }
}

const cmdTypes = (step) => step.commands.map((c) => c.type)
const findCmd = (step, type) => step.commands.find((c) => c.type === type)

describe("GestureState panning transitions (space, middle, background, touch_card)", () => {
  it("ignores right-click, disabled, and locked pointer_down from idle", () => {
    const env = makeEnv()
    assert.deepEqual(stepGesture(INITIAL_GESTURE_STATE, downEvent({ button: 2 }), env), {
      next: INITIAL_GESTURE_STATE,
      commands: [],
    })
    assert.deepEqual(stepGesture(INITIAL_GESTURE_STATE, downEvent(), makeEnv({ disabled: true })), {
      next: INITIAL_GESTURE_STATE,
      commands: [],
    })
    assert.deepEqual(stepGesture(INITIAL_GESTURE_STATE, downEvent(), makeEnv({ locked: true })), {
      next: INITIAL_GESTURE_STATE,
      commands: [],
    })
  })

  it("handles space-held pan, translates viewport on move, and commits on up", () => {
    const env = makeEnv({ spaceHeld: true, viewport: { x: 50, y: -20, zoom: 1.5 } })
    const s1 = stepGesture(INITIAL_GESTURE_STATE, downEvent({ client: { x: 100, y: 100 } }), env)
    assert.equal(s1.next.kind, "panning")
    assert.equal(s1.next.source, "space")
    assert.equal(isCameraHeld(s1.next), true)
    assert.ok(cmdTypes(s1).includes("capture_pointer"))
    assert.ok(cmdTypes(s1).includes("prevent_default"))

    const s2 = stepGesture(s1.next, moveEvent({ client: { x: 140, y: 75 } }), env)
    assert.equal(s2.next.kind, "panning")
    assert.deepEqual(findCmd(s2, "set_viewport")?.viewport, { x: 90, y: -45, zoom: 1.5 })

    const s3 = stepGesture(s2.next, upEvent({ client: { x: 140, y: 75 } }), env)
    assert.equal(s3.next.kind, "idle")
    assert.equal(isCameraHeld(s3.next), false)
  })

  it("handles middle-button pan and reverts startCamera on Escape", () => {
    const env = makeEnv({ viewport: { x: 10, y: 20, zoom: 2 } })
    const s1 = stepGesture(INITIAL_GESTURE_STATE, downEvent({ button: 1, client: { x: 300, y: 300 } }), env)
    assert.equal(s1.next.kind, "panning")
    assert.equal(s1.next.source, "middle")
    assert.equal(isCameraHeld(s1.next), true)

    const s2 = stepGesture(s1.next, moveEvent({ client: { x: 350, y: 320 } }), env)
    assert.deepEqual(findCmd(s2, "set_viewport")?.viewport, { x: 60, y: 40, zoom: 2 })

    const s3 = stepGesture(s2.next, { type: "escape" }, env)
    assert.equal(s3.next.kind, "idle")
    assert.deepEqual(findCmd(s3, "set_viewport")?.viewport, { x: 10, y: 20, zoom: 2 })
    assert.ok(cmdTypes(s3).includes("prevent_default"))
    assert.ok(cmdTypes(s3).includes("clear_transient"))
  })

  it("handles background pan without holding Pixi camera and distinguishes tap vs drag", () => {
    const env = makeEnv()
    const s1 = stepGesture(INITIAL_GESTURE_STATE, downEvent({ client: { x: 10, y: 10 } }), env)
    assert.equal(s1.next.kind, "panning")
    assert.equal(s1.next.source, "background")
    assert.equal(isCameraHeld(s1.next), false)
    assert.ok(!cmdTypes(s1).includes("prevent_default"))

    // Tap (< TAP_PX) clears selection, calls pane_click, and records lastPaneTap.
    const tapUp = stepGesture(s1.next, upEvent({ client: { x: 11, y: 11 }, now: 1050 }), env)
    assert.equal(tapUp.next.kind, "idle")
    assert.deepEqual(findCmd(tapUp, "select")?.ids, [])
    assert.ok(cmdTypes(tapUp).includes("pane_click"))
    assert.deepEqual(findCmd(tapUp, "record_pane_tap")?.tap, { at: 1050, x: 11, y: 11 })

    // Drag (>= TAP_PX) does not clear selection and resets lastPaneTap.
    const dragUp = stepGesture(s1.next, upEvent({ client: { x: 10 + TAP_PX + 1, y: 10 }, now: 1060 }), env)
    assert.equal(dragUp.next.kind, "idle")
    assert.equal(findCmd(dragUp, "select"), undefined)
    assert.equal(findCmd(dragUp, "pane_click"), undefined)
    assert.equal(findCmd(dragUp, "record_pane_tap")?.tap, null)
  })

  it("handles touch on unselected card as touch_card pan (not held) and taps if released within TAP_PX", () => {
    const node = makeNode("n1", "image_1", { selected: false })
    const env = makeEnv({ nodes: [node], activeTouchCount: 1 })
    const s1 = stepGesture(
      INITIAL_GESTURE_STATE,
      downEvent({
        pointerType: "touch",
        client: { x: 150, y: 150 },
        hit: { name: "image_1", part: "body" },
        node,
      }),
      env,
    )
    assert.equal(s1.next.kind, "panning")
    assert.equal(s1.next.source, "touch_card")
    assert.equal(isCameraHeld(s1.next), false)
    assert.deepEqual(findCmd(s1, "select")?.ids, ["n1"])

    // Moving >= TAP_PX clears lastCardTap without dragging node.
    const moved = stepGesture(s1.next, moveEvent({ client: { x: 160, y: 150 } }), env)
    assert.equal(moved.next.kind, "panning")
    assert.equal(findCmd(moved, "record_card_tap")?.tap, null)
    assert.equal(findCmd(moved, "drag_start"), undefined)

    // Lifting within TAP_PX fires tap_card.
    const tapped = stepGesture(s1.next, upEvent({ pointerType: "touch", client: { x: 151, y: 150 }, now: 1040 }), env)
    assert.equal(tapped.next.kind, "idle")
    const tapCmd = findCmd(tapped, "tap_card")
    assert.equal(tapCmd?.name, "image_1")
    assert.equal(tapCmd?.part, "body")
    assert.equal(tapCmd?.doubleTap, false)
  })

  it("handles touch on already-selected card as draggable card_pressed (camera held)", () => {
    const node = makeNode("n1", "image_1", { selected: true })
    const env = makeEnv({ nodes: [node], activeTouchCount: 1 })
    const s1 = stepGesture(
      INITIAL_GESTURE_STATE,
      downEvent({
        pointerType: "touch",
        client: { x: 150, y: 150 },
        hit: { name: "image_1", part: "body" },
        node,
      }),
      env,
    )
    assert.equal(s1.next.kind, "card_pressed")
    assert.equal(s1.next.draggable, true)
    assert.equal(isCameraHeld(s1.next), true)
  })
})

describe("GestureState marquee_selecting", () => {
  it("supports Shift marquee selection, additive Ctrl/Meta preservation, and clean finish/cancel", () => {
    const n1 = makeNode("n1", "image_1", { x: 50, y: 50, w: 100, h: 100, selected: true })
    const n2 = makeNode("n2", "image_2", { x: 300, y: 300, w: 100, h: 100, selected: false })
    const env = makeEnv({ nodes: [n1, n2] })

    // Shift+Ctrl keeps n1 in additive set while sweeping n2 (dragging up-left to verify box normalization).
    const s1 = stepGesture(
      INITIAL_GESTURE_STATE,
      downEvent({ shiftKey: true, ctrlKey: true, client: { x: 420, y: 420 } }),
      env,
    )
    assert.equal(s1.next.kind, "marquee_selecting")
    assert.equal(isCameraHeld(s1.next), true)
    assert.deepEqual([...s1.next.additive], ["n1"])

    const s2 = stepGesture(s1.next, moveEvent({ client: { x: 280, y: 280 } }), env)
    assert.equal(s2.next.kind, "marquee_selecting")
    assert.deepEqual(s2.next.box, { x: 280, y: 280, w: 140, h: 140 })
    assert.deepEqual(findCmd(s2, "select")?.ids, ["n1", "n2"])
    assert.deepEqual(findCmd(s2, "set_marquee")?.box, { x: 280, y: 280, w: 140, h: 140 })

    // Release clears marquee overlay and returns to idle.
    const s3 = stepGesture(s2.next, upEvent({ client: { x: 280, y: 280 } }), env)
    assert.equal(s3.next.kind, "idle")
    assert.equal(findCmd(s3, "set_marquee")?.box, null)

    // Blur mid-marquee clears marquee overlay too.
    const sBlur = stepGesture(s2.next, { type: "blur" }, env)
    assert.equal(sBlur.next.kind, "idle")
    assert.equal(findCmd(sBlur, "set_marquee")?.box, null)
    assert.ok(cmdTypes(sBlur).includes("clear_transient"))
  })

  it("does not enter marquee on Shift + touch", () => {
    const env = makeEnv({ activeTouchCount: 1 })
    const s1 = stepGesture(INITIAL_GESTURE_STATE, downEvent({ pointerType: "touch", shiftKey: true }), env)
    assert.equal(s1.next.kind, "panning")
    assert.equal(s1.next.source, "background")
  })
})

describe("GestureState card_pressed -> dragging_nodes -> followers, clamping, Alt-copy, cancel", () => {
  it("transitions card_pressed -> dragging_nodes past DRAG_PX, carries followers with updated selection, supports Alt-copy commit & Escape cancel", () => {
    const host = makeNode("n1", "image_1", { x: 100, y: 100, w: 200, h: 150, selected: false })
    // Follower was previously selected while host was unselected; clicking host selects host and deselects follower.
    const note = makeNode("n_note", "note_1", { x: 310, y: 100, w: 180, h: 120, selected: true })
    const env = makeEnv({ nodes: [host, note], followersById: { n1: [note] } })

    const s1 = stepGesture(
      INITIAL_GESTURE_STATE,
      downEvent({ client: { x: 150, y: 150 }, hit: { name: "image_1", part: "body" }, node: host }),
      env,
    )
    assert.equal(s1.next.kind, "card_pressed")
    assert.equal(s1.next.draggable, true)
    assert.equal(s1.next.followers.length, 1)
    assert.deepEqual(findCmd(s1, "select")?.ids, ["n1"])

    // Below DRAG_PX stays card_pressed.
    const tiny = stepGesture(s1.next, moveEvent({ client: { x: 150 + DRAG_PX - 1, y: 150 } }), env)
    assert.equal(tiny.next.kind, "card_pressed")
    assert.equal(findCmd(tiny, "drag_start"), undefined)

    // Reaching exact DRAG_PX (still < TAP_PX) enters dragging_nodes AND clears lastCardTap so a micro-drag never double-taps.
    const microDrag = stepGesture(s1.next, moveEvent({ client: { x: 150 + DRAG_PX, y: 150 } }), env)
    assert.equal(microDrag.next.kind, "dragging_nodes")
    assert.equal(findCmd(microDrag, "record_card_tap")?.tap, null)
    const microMove = findCmd(microDrag, "drag_move")
    assert.equal(microMove?.all[0].selected, true, "dragged unselected card must stay selected on first drag_move")
    assert.equal(microMove?.all[1].selected, false, "unselected follower must not retain stale selected=true")

    // Larger drag move with Alt-copy carries follower with accurate selection flags.
    const started = stepGesture(s1.next, moveEvent({ client: { x: 180, y: 170 }, altKey: true }), env)
    assert.equal(started.next.kind, "dragging_nodes")
    assert.equal(findCmd(started, "record_card_tap")?.tap, null)
    assert.equal(findCmd(started, "drag_start")?.nodes.length, 1)
    const moveCmd = findCmd(started, "drag_move")
    assert.equal(moveCmd?.altCopy, true)
    assert.equal(moveCmd?.all.length, 2)
    assert.equal(moveCmd?.all[0].selected, true)
    assert.equal(moveCmd?.all[1].selected, false)
    assert.deepEqual(moveCmd?.all[0].position, { x: 130, y: 120 })
    assert.deepEqual(moveCmd?.all[1].position, { x: 340, y: 120 })

    // Alt-copy release emits drag_stop with altCopy: true.
    const committed = stepGesture(started.next, upEvent({ client: { x: 180, y: 170 }, altKey: true }), env)
    assert.equal(committed.next.kind, "idle")
    assert.equal(findCmd(committed, "drag_stop")?.altCopy, true)

    // Escape mid-drag emits drag_cancel with original unmoved snapshots.
    const aborted = stepGesture(started.next, { type: "escape" }, env)
    assert.equal(aborted.next.kind, "idle")
    assert.deepEqual(findCmd(aborted, "drag_cancel")?.nodes[0].position, { x: 100, y: 100 })
    assert.ok(cmdTypes(aborted).includes("prevent_default"))
  })

  it("prevents drag on Shift/Ctrl toggle and on action parts (delete/cancel/untool/waits/collapse/detach)", () => {
    const n1 = makeNode("n1", "image_1", { selected: true })
    const n2 = makeNode("n2", "image_2", { selected: false })
    const env = makeEnv({ nodes: [n1, n2] })

    // Modified click toggles selection and marks draggable: false.
    const modPress = stepGesture(
      INITIAL_GESTURE_STATE,
      downEvent({ shiftKey: true, hit: { name: "image_2", part: "body" }, node: n2 }),
      env,
    )
    assert.equal(modPress.next.kind, "card_pressed")
    assert.equal(modPress.next.draggable, false)
    assert.deepEqual(findCmd(modPress, "select")?.ids, ["n1", "n2"])
    const modMove = stepGesture(modPress.next, moveEvent({ client: { x: 300, y: 300 } }), env)
    assert.equal(modMove.next.kind, "card_pressed")

    // Action parts are non-draggable.
    for (const part of ["delete", "cancel", "untool", "waits", "collapse", "detach"]) {
      const s = stepGesture(
        INITIAL_GESTURE_STATE,
        downEvent({ hit: { name: "image_1", part }, node: n1 }),
        env,
      )
      assert.equal(s.next.kind, "card_pressed")
      assert.equal(s.next.draggable, false, `${part} should not be draggable`)
    }
  })

  it("clamps group drag delta strictly inside [WORLD_MIN, WORLD_MAX]", () => {
    const n1 = makeNode("n1", "image_1", { x: WORLD_MAX - 300, y: WORLD_MIN + 20, w: 240, h: 180 })
    const clamped = clampDragDelta([n1], 10_000, -10_000)
    assert.equal(clamped.x, 60)
    assert.equal(clamped.y, -20)
  })
})

describe("GestureState pinch abort", () => {
  it("aborts an active touch drag on 2nd finger pointer_down without wiping touch tracking", () => {
    const node = makeNode("n1", "image_1", { selected: true })
    const env1 = makeEnv({ nodes: [node], activeTouchCount: 1 })
    const s1 = stepGesture(
      INITIAL_GESTURE_STATE,
      downEvent({ pointerId: 10, pointerType: "touch", client: { x: 150, y: 150 }, hit: { name: "image_1", part: "body" }, node }),
      env1,
    )
    const s2 = stepGesture(s1.next, moveEvent({ pointerId: 10, client: { x: 180, y: 180 } }), env1)
    assert.equal(s2.next.kind, "dragging_nodes")

    // Second finger arrives -> pinch abort.
    const env2 = makeEnv({ nodes: [node], activeTouchCount: 2 })
    const s3 = stepGesture(
      s2.next,
      downEvent({ pointerId: 11, pointerType: "touch", client: { x: 250, y: 250 } }),
      env2,
    )
    assert.equal(s3.next.kind, "idle")
    assert.ok(cmdTypes(s3).includes("drag_cancel"))
    assert.equal(findCmd(s3, "record_card_tap")?.tap, null)
    assert.equal(findCmd(s3, "record_pane_tap")?.tap, null)
    assert.ok(!cmdTypes(s3).includes("clear_transient"))
  })

  it("supports explicit pinch_abort event from resizing_node", () => {
    const node = makeNode("n1", "image_1", { w: 300, h: 200 })
    const env = makeEnv({ nodes: [node] })
    const s1 = stepGesture(
      INITIAL_GESTURE_STATE,
      downEvent({ hit: { name: "image_1", part: "corner" }, node }),
      env,
    )
    assert.equal(s1.next.kind, "resizing_node")
    const s2 = stepGesture(s1.next, { type: "pinch_abort" }, env)
    assert.equal(s2.next.kind, "idle")
    assert.deepEqual(findCmd(s2, "cancel_resize"), { type: "cancel_resize", name: "image_1", restoreWidth: 300 })
  })
})

describe("GestureState resizing_node & corner clamp", () => {
  it("scales proportionally with zoom, clamps to [NARROWEST, WIDEST], commits on up, and restores on cancel", () => {
    const node = makeNode("n1", "image_1", { w: 400, h: 200 })
    const env = makeEnv({ nodes: [node], viewport: { x: 0, y: 0, zoom: 2 } })

    const s1 = stepGesture(
      INITIAL_GESTURE_STATE,
      downEvent({ client: { x: 500, y: 300 }, hit: { name: "image_1", part: "corner" }, node }),
      env,
    )
    assert.equal(s1.next.kind, "resizing_node")
    assert.equal(isCameraHeld(s1.next), true)
    assert.deepEqual(findCmd(s1, "start_resize"), { type: "start_resize", name: "image_1" })

    // Move +200 screen px at zoom 2 => +100 world px on 400w => 1.25x => 500w.
    const s2 = stepGesture(s1.next, moveEvent({ client: { x: 700, y: 300 } }), env)
    assert.equal(s2.next.kind, "resizing_node")
    assert.equal(s2.next.currentW, 500)
    assert.deepEqual(findCmd(s2, "resize_preview"), { type: "resize_preview", name: "image_1", width: 500 })

    // Extreme shrink clamps to DEFAULT_MIN_WIDTH (160).
    const shrunk = stepGesture(s2.next, moveEvent({ client: { x: -5000, y: -5000 } }), env)
    assert.equal(shrunk.next.currentW, DEFAULT_MIN_WIDTH)

    // Extreme grow clamps to DEFAULT_MAX_WIDTH (1600).
    const grown = stepGesture(s2.next, moveEvent({ client: { x: 99999, y: 300 } }), env)
    assert.equal(grown.next.currentW, DEFAULT_MAX_WIDTH)

    // Commit emits final width.
    const up = stepGesture(grown.next, upEvent({ client: { x: 99999, y: 300 } }), env)
    assert.equal(up.next.kind, "idle")
    assert.deepEqual(findCmd(up, "commit_resize"), { type: "commit_resize", name: "image_1", width: DEFAULT_MAX_WIDTH })

    // Cancel restores startW (400).
    const cancelled = stepGesture(s2.next, { type: "pointer_cancel", pointerId: 1 }, env)
    assert.equal(cancelled.next.kind, "idle")
    assert.deepEqual(findCmd(cancelled, "cancel_resize"), { type: "cancel_resize", name: "image_1", restoreWidth: 400 })
  })

  it("ignores invalid zoom or missing resizeStartOf", () => {
    assert.equal(computeResizeWidth({ x: 0, y: 0 }, { x: 10, y: 10 }, 0, 300, 300, 200), null)
    assert.equal(computeResizeWidth({ x: 0, y: 0 }, { x: 10, y: 10 }, Number.NaN, 300, 300, 200), null)

    const node = makeNode("n1", "image_1")
    const env = makeEnv({ nodes: [node], resizeStartOf: () => null })
    const s = stepGesture(INITIAL_GESTURE_STATE, downEvent({ hit: { name: "image_1", part: "corner" }, node }), env)
    assert.equal(s.next.kind, "idle")
  })
})

describe("Double-tap detection (card & open canvas)", () => {
  it("triggers card double-tap within DOUBLE_MS and DOUBLE_PX, and suppresses when stale or on action parts", () => {
    const node = makeNode("n1", "image_1", { selected: true })
    const env1 = makeEnv({ nodes: [node], lastCardTap: null })

    // First tap records lastCardTap.
    const p1 = stepGesture(INITIAL_GESTURE_STATE, downEvent({ client: { x: 150, y: 150 }, hit: { name: "image_1", part: "body" }, node }), env1)
    const u1 = stepGesture(p1.next, upEvent({ client: { x: 150, y: 150 }, now: 1000 }), env1)
    assert.equal(findCmd(u1, "tap_card")?.doubleTap, false)
    const recorded = findCmd(u1, "record_card_tap")?.tap
    assert.deepEqual(recorded, { name: "image_1", at: 1000, x: 150, y: 150 })

    // Second tap within DOUBLE_MS and DOUBLE_PX fires doubleTap: true and clears record.
    const env2 = makeEnv({ nodes: [node], lastCardTap: recorded })
    const p2 = stepGesture(INITIAL_GESTURE_STATE, downEvent({ client: { x: 155, y: 152 }, hit: { name: "image_1", part: "body" }, node }), env2)
    const u2 = stepGesture(p2.next, upEvent({ client: { x: 155, y: 152 }, now: 1000 + DOUBLE_MS - 10 }), env2)
    assert.equal(findCmd(u2, "tap_card")?.doubleTap, true)
    assert.equal(findCmd(u2, "record_card_tap")?.tap, null)

    // Too far (>= DOUBLE_PX) does not fire doubleTap.
    const uFar = stepGesture(p2.next, upEvent({ client: { x: 150 + DOUBLE_PX, y: 150 }, now: 1100 }), env2)
    assert.equal(findCmd(uFar, "tap_card"), undefined) // moved >= TAP_PX from p2 origin (155,152) -> no tap at all
    const pFar = stepGesture(INITIAL_GESTURE_STATE, downEvent({ client: { x: 150 + DOUBLE_PX, y: 150 }, hit: { name: "image_1", part: "body" }, node }), env2)
    const uFarTap = stepGesture(pFar.next, upEvent({ client: { x: 150 + DOUBLE_PX, y: 150 }, now: 1100 }), env2)
    assert.equal(findCmd(uFarTap, "tap_card")?.doubleTap, false)

    // Action part (delete) never triggers doubleTap and never records card tap.
    const pDel = stepGesture(INITIAL_GESTURE_STATE, downEvent({ client: { x: 150, y: 150 }, hit: { name: "image_1", part: "delete" }, node }), env2)
    const uDel = stepGesture(pDel.next, upEvent({ client: { x: 150, y: 150 }, now: 1100 }), env2)
    assert.equal(findCmd(uDel, "tap_card")?.doubleTap, false)
    assert.equal(findCmd(uDel, "record_card_tap"), undefined)
  })

  it("creates text node on open-canvas double-tap, but suppresses on box hit or after leaving a text field", () => {
    const envOpen = makeEnv({
      lastPaneTap: { at: 1000, x: 20, y: 20 },
      viewport: { x: 10, y: 10, zoom: 2 },
      isPointOnBox: () => false,
    })
    const d1 = stepGesture(INITIAL_GESTURE_STATE, downEvent({ client: { x: 22, y: 22 } }), envOpen)
    const u1 = stepGesture(d1.next, upEvent({ client: { x: 22, y: 22 }, now: 1200 }), envOpen)
    assert.deepEqual(findCmd(u1, "pane_double_click")?.world, { x: 6, y: 6 })
    assert.equal(findCmd(u1, "record_pane_tap")?.tap, null)

    // Suppresses when point falls on a box's extended room.
    const envOnBox = makeEnv({ lastPaneTap: { at: 1000, x: 20, y: 20 }, isPointOnBox: () => true })
    const d2 = stepGesture(INITIAL_GESTURE_STATE, downEvent({ client: { x: 22, y: 22 } }), envOnBox)
    const u2 = stepGesture(d2.next, upEvent({ client: { x: 22, y: 22 }, now: 1200 }), envOnBox)
    assert.equal(findCmd(u2, "pane_double_click"), undefined)

    // Suppresses when dismissing an active text field (`leftField: true`).
    const d3 = stepGesture(INITIAL_GESTURE_STATE, downEvent({ client: { x: 22, y: 22 }, leftField: true }), envOpen)
    const u3 = stepGesture(d3.next, upEvent({ client: { x: 22, y: 22 }, now: 1200 }), envOpen)
    assert.equal(findCmd(u3, "pane_double_click"), undefined)
    assert.equal(findCmd(u3, "record_pane_tap")?.tap, null)
  })
})

describe("GestureState cropping, Escape/blur cancellation, and pointer mismatches", () => {
  it("enters cropping cleanly, ignores pointer events while cropping, and exits cleanly", () => {
    const env = makeEnv()
    const s1 = stepGesture(INITIAL_GESTURE_STATE, { type: "enter_crop", name: "image_1" }, env)
    assert.deepEqual(s1.next, { kind: "cropping", name: "image_1" })
    assert.equal(isCameraHeld(s1.next), true)
    assert.equal(activePointerId(s1.next), null)

    assert.deepEqual(stepGesture(s1.next, downEvent(), env), { next: s1.next, commands: [] })
    assert.deepEqual(stepGesture(s1.next, moveEvent(), env), { next: s1.next, commands: [] })
    assert.deepEqual(stepGesture(s1.next, upEvent(), env), { next: s1.next, commands: [] })

    const s2 = stepGesture(s1.next, { type: "exit_crop" }, env)
    assert.equal(s2.next.kind, "idle")
    assert.equal(isCameraHeld(s2.next), false)
  })

  it("keeps Escape a no-op when idle and ignores mismatched pointerId events", () => {
    const env = makeEnv()
    assert.deepEqual(stepGesture(INITIAL_GESTURE_STATE, { type: "escape" }, env), {
      next: INITIAL_GESTURE_STATE,
      commands: [],
    })

    const s1 = stepGesture(INITIAL_GESTURE_STATE, downEvent({ pointerId: 1, shiftKey: true }), env)
    assert.equal(s1.next.kind, "marquee_selecting")
    assert.deepEqual(stepGesture(s1.next, moveEvent({ pointerId: 2 }), env), { next: s1.next, commands: [] })
    assert.deepEqual(stepGesture(s1.next, upEvent({ pointerId: 2 }), env), { next: s1.next, commands: [] })
    assert.deepEqual(stepGesture(s1.next, { type: "pointer_cancel", pointerId: 2 }, env), { next: s1.next, commands: [] })
  })
})

describe("PART_TAP_HANDLERS exhaustive dispatch table & readingOrder", () => {
  it("routes every Part to the exact handler and consumption semantics", () => {
    const log = []
    const ctx = (modified = false) => ({
      name: "hero",
      modified,
      remove: (names) => log.push(["remove", names]),
      takeToolOff: (name) => log.push(["untool", name]),
      toggleCollapsed: (name) => log.push(["collapse", name]),
      detachNote: (name) => log.push(["detach", name]),
      showWaited: (name) => log.push(["waits", name]),
      cancelNode: (name) => log.push(["cancel", name]),
      openName: (name) => log.push(["openName", name]),
    })

    assert.equal(PART_TAP_HANDLERS.delete(ctx()), true)
    assert.equal(PART_TAP_HANDLERS.untool(ctx()), true)
    assert.equal(PART_TAP_HANDLERS.collapse(ctx()), true)
    assert.equal(PART_TAP_HANDLERS.detach(ctx()), true)
    assert.equal(PART_TAP_HANDLERS.waits(ctx()), true)
    assert.equal(PART_TAP_HANDLERS.cancel(ctx()), true)
    assert.equal(PART_TAP_HANDLERS.title(ctx(false)), false)
    assert.equal(PART_TAP_HANDLERS.title(ctx(true)), false) // modified title click does not open inline rename
    assert.equal(PART_TAP_HANDLERS.body(ctx()), false)
    assert.equal(PART_TAP_HANDLERS.dot(ctx()), false)
    assert.equal(PART_TAP_HANDLERS.corner(ctx()), false)

    assert.deepEqual(log, [
      ["remove", ["hero"]],
      ["untool", "hero"],
      ["collapse", "hero"],
      ["detach", "hero"],
      ["waits", "hero"],
      ["cancel", "hero"],
      ["openName", "hero"],
    ])
  })

  it("orders multi-row cards top-to-bottom, left-to-right within each visual row", () => {
    const a = makeNode("a", "a", { x: 400, y: 10, w: 100, h: 100 })
    const b = makeNode("b", "b", { x: 50, y: 40, w: 100, h: 100 }) // same row as a (40 < 10 + 50)
    const c = makeNode("c", "c", { x: 10, y: 200, w: 100, h: 100 })
    const d = makeNode("d", "d", { x: 200, y: 210, w: 100, h: 100 })
    assert.deepEqual(
      readingOrder([d, a, c, b]).map((n) => n.id),
      ["b", "a", "c", "d"],
    )
  })
})
