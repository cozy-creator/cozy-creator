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
  FOCUS_DURATION_MS,
  FOCUS_FALLBACK_BUFFER_MS,
  INITIAL_FOCUS_CAMERA_STATE,
  computeFocusViewport,
  focusedNameOf,
  isFocusedOrEntering,
  isHomingState,
  isWanderState,
  sameViewport,
  savedViewportOf,
  stepFocusCamera,
} = await import("../src/canvas/hooks/focusCameraFsm.ts")

const V_WANDER = { x: 120, y: -45, zoom: 0.75 }
const V_FOCUS_A = { x: -300, y: -150, zoom: 2.2 }
const V_FOCUS_B = { x: -800, y: 110, zoom: 1.8 }
const V_MID_GLIDE = { x: -40, y: -90, zoom: 1.4 }

const cmdTypes = (step) => step.commands.map((c) => c.type)
const findCmd = (step, type) => step.commands.find((c) => c.type === type)

describe("focusCameraFsm pure helpers", () => {
  it("sameViewport compares coordinates within sub-pixel and zoom tolerance", () => {
    assert.equal(sameViewport({ x: 10, y: 20, zoom: 1 }, { x: 10.49, y: 19.51, zoom: 1.00049 }), true)
    assert.equal(sameViewport({ x: 10, y: 20, zoom: 1 }, { x: 10.5, y: 20, zoom: 1 }), false)
    assert.equal(sameViewport({ x: 10, y: 20, zoom: 1 }, { x: 10, y: 20.5, zoom: 1 }), false)
    assert.equal(sameViewport({ x: 10, y: 20, zoom: 1 }, { x: 10, y: 20, zoom: 1.0006 }), false)
  })

  it("computeFocusViewport centers card body inside focus room relative to canvas pane", () => {
    // 400x200 card body fit into 800x600 room => zoom = min(800/400, 600/200) = 2
    // Centered inside room (100, 50) relative to pane (20, 10):
    // x = 100 - 20 + (800 - 400*2)/2 - 50*2 = 80 + 0 - 100 = -20
    // y = 50 - 10 + (600 - 200*2)/2 - 30*2 = 40 + 100 - 60 = 80
    const view = computeFocusViewport(
      { x: 100, y: 50, width: 800, height: 600 },
      { left: 20, top: 10 },
      { x: 50, y: 30, w: 400, h: 200 },
    )
    assert.deepEqual(view, { x: -20, y: 80, zoom: 2 })

    // Invalid inputs return null rather than NaN/Infinity.
    assert.equal(computeFocusViewport(null, { left: 0, top: 0 }, { x: 0, y: 0, w: 100, h: 100 }), null)
    assert.equal(computeFocusViewport({ x: 0, y: 0, width: 0, height: 400 }, { left: 0, top: 0 }, { x: 0, y: 0, w: 100, h: 100 }), null)
    assert.equal(computeFocusViewport({ x: 0, y: 0, width: 400, height: -5 }, { left: 0, top: 0 }, { x: 0, y: 0, w: 100, h: 100 }), null)
    assert.equal(computeFocusViewport({ x: 0, y: 0, width: 400, height: 400 }, null, { x: 0, y: 0, w: 100, h: 100 }), null)
    assert.equal(computeFocusViewport({ x: 0, y: 0, width: 400, height: 400 }, { left: 0, top: 0 }, { x: 0, y: 0, w: 0, h: 100 }), null)
  })

  it("exposes accurate state predicates across all 4 states", () => {
    const entering = { kind: "entering_focus", name: "shot_1", savedViewport: V_WANDER, savedToolsShut: false, token: 1 }
    const focused = { kind: "focused", name: "shot_1", savedViewport: V_WANDER, savedToolsShut: false }
    const homing = { kind: "homing_to_wander", targetViewport: V_WANDER, token: 2 }

    assert.equal(isWanderState(INITIAL_FOCUS_CAMERA_STATE), true)
    assert.equal(isFocusedOrEntering(INITIAL_FOCUS_CAMERA_STATE), false)
    assert.equal(isHomingState(INITIAL_FOCUS_CAMERA_STATE), false)
    assert.equal(focusedNameOf(INITIAL_FOCUS_CAMERA_STATE), null)
    assert.equal(savedViewportOf(INITIAL_FOCUS_CAMERA_STATE), null)

    assert.equal(isWanderState(entering), false)
    assert.equal(isFocusedOrEntering(entering), true)
    assert.equal(isHomingState(entering), false)
    assert.equal(focusedNameOf(entering), "shot_1")
    assert.deepEqual(savedViewportOf(entering), V_WANDER)

    assert.equal(isWanderState(focused), false)
    assert.equal(isFocusedOrEntering(focused), true)
    assert.equal(isHomingState(focused), false)
    assert.equal(focusedNameOf(focused), "shot_1")
    assert.deepEqual(savedViewportOf(focused), V_WANDER)

    assert.equal(isWanderState(homing), false)
    assert.equal(isFocusedOrEntering(homing), false)
    assert.equal(isHomingState(homing), true)
    assert.equal(focusedNameOf(homing), null)
    assert.deepEqual(savedViewportOf(homing), V_WANDER)
  })
})

describe("FocusCameraState full 4-state lifecycle", () => {
  it("walks wander -> entering_focus -> focused -> homing_to_wander -> wander with exact commands", () => {
    // 1. wander -> entering_focus
    const s1 = stepFocusCamera(INITIAL_FOCUS_CAMERA_STATE, {
      type: "enter_focus",
      name: "card_a",
      currentViewport: V_WANDER,
      currentToolsShut: false,
      token: 1,
      hasTravel: true,
    })
    assert.deepEqual(s1.next, {
      kind: "entering_focus",
      name: "card_a",
      savedViewport: V_WANDER,
      savedToolsShut: false,
      token: 1,
    })
    assert.deepEqual(cmdTypes(s1), [
      "clear_enter_fallback",
      "set_rest_zoom",
      "set_tools_shut",
      "activate_focused",
    ])
    assert.equal(findCmd(s1, "set_rest_zoom")?.zoom, V_WANDER.zoom)
    assert.equal(findCmd(s1, "set_tools_shut")?.shut, true)
    assert.deepEqual(findCmd(s1, "activate_focused"), {
      type: "activate_focused",
      name: "card_a",
      entering: true,
      token: 1,
    })

    // 2. entering_focus + room_measured (animated) -> stays entering_focus, starts glide + fallback timer
    const s2 = stepFocusCamera(s1.next, {
      type: "room_measured",
      token: 1,
      targetViewport: V_FOCUS_A,
      durationMs: FOCUS_DURATION_MS,
    })
    assert.deepEqual(s2.next, s1.next)
    assert.deepEqual(cmdTypes(s2), ["fade_hide", "schedule_enter_fallback", "move_viewport"])
    assert.deepEqual(findCmd(s2, "fade_hide"), { type: "fade_hide", name: "card_a", durationMs: FOCUS_DURATION_MS })
    assert.deepEqual(findCmd(s2, "schedule_enter_fallback"), {
      type: "schedule_enter_fallback",
      delayMs: FOCUS_DURATION_MS + FOCUS_FALLBACK_BUFFER_MS,
      token: 1,
    })
    assert.deepEqual(findCmd(s2, "move_viewport"), {
      type: "move_viewport",
      viewport: V_FOCUS_A,
      durationMs: FOCUS_DURATION_MS,
      clamp: false,
      token: 1,
      phase: "enter",
    })

    // 3. entering_focus + enter_settled (matching token) -> focused
    const s3 = stepFocusCamera(s2.next, {
      type: "enter_settled",
      token: 1,
      targetViewport: V_FOCUS_A,
    })
    assert.deepEqual(s3.next, {
      kind: "focused",
      name: "card_a",
      savedViewport: V_WANDER,
      savedToolsShut: false,
    })
    assert.deepEqual(cmdTypes(s3), ["clear_enter_fallback", "snap_viewport", "set_focus_entering"])
    assert.deepEqual(findCmd(s3, "snap_viewport"), { type: "snap_viewport", viewport: V_FOCUS_A, clamp: false })
    assert.equal(findCmd(s3, "set_focus_entering")?.entering, false)

    // 4. focused + leave_focus (animated) -> homing_to_wander
    const s4 = stepFocusCamera(s3.next, {
      type: "leave_focus",
      token: 2,
      durationMs: FOCUS_DURATION_MS,
    })
    assert.deepEqual(s4.next, {
      kind: "homing_to_wander",
      targetViewport: V_WANDER,
      token: 2,
    })
    assert.deepEqual(cmdTypes(s4), [
      "clear_enter_fallback",
      "release_focused",
      "set_tools_shut",
      "save_viewport",
      "fade_show",
      "move_viewport",
    ])
    assert.equal(findCmd(s4, "release_focused")?.name, "card_a")
    assert.equal(findCmd(s4, "set_tools_shut")?.shut, false)
    assert.deepEqual(findCmd(s4, "save_viewport")?.viewport, V_WANDER)
    assert.equal(findCmd(s4, "fade_show")?.durationMs, FOCUS_DURATION_MS)
    assert.deepEqual(findCmd(s4, "move_viewport"), {
      type: "move_viewport",
      viewport: V_WANDER,
      durationMs: FOCUS_DURATION_MS,
      clamp: true,
      token: 2,
      phase: "home",
    })

    // 5. homing_to_wander + home_settled (matching token) -> wander
    const s5 = stepFocusCamera(s4.next, { type: "home_settled", token: 2 })
    assert.deepEqual(s5.next, INITIAL_FOCUS_CAMERA_STATE)
    assert.deepEqual(cmdTypes(s5), ["snap_viewport", "clear_rest_zoom"])
    assert.deepEqual(findCmd(s5, "snap_viewport"), { type: "snap_viewport", viewport: V_WANDER, clamp: true })
  })

  it("handles immediate focus entry (hasTravel: false) and missing room rect without holding Focus hidden", () => {
    // Immediate entry (e.g. pane double-click Text card or missing pose).
    const immediate = stepFocusCamera(INITIAL_FOCUS_CAMERA_STATE, {
      type: "enter_focus",
      name: "text_1",
      currentViewport: V_WANDER,
      currentToolsShut: true,
      token: 1,
      hasTravel: false,
    })
    assert.deepEqual(immediate.next, {
      kind: "focused",
      name: "text_1",
      savedViewport: V_WANDER,
      savedToolsShut: true,
    })
    assert.deepEqual(cmdTypes(immediate), [
      "clear_enter_fallback",
      "set_rest_zoom",
      "set_tools_shut",
      "activate_focused",
      "fade_hide",
    ])
    assert.equal(findCmd(immediate, "activate_focused")?.entering, false)
    assert.equal(findCmd(immediate, "fade_hide")?.durationMs, 0)

    // Missing room rect during entering_focus immediately reveals Focus.
    const entering = stepFocusCamera(INITIAL_FOCUS_CAMERA_STATE, {
      type: "enter_focus",
      name: "card_a",
      currentViewport: V_WANDER,
      currentToolsShut: false,
      token: 2,
      hasTravel: true,
    })
    const noRoom = stepFocusCamera(entering.next, {
      type: "room_measured",
      token: 2,
      targetViewport: null,
      durationMs: FOCUS_DURATION_MS,
    })
    assert.deepEqual(noRoom.next, {
      kind: "focused",
      name: "card_a",
      savedViewport: V_WANDER,
      savedToolsShut: false,
    })
    assert.deepEqual(cmdTypes(noRoom), ["clear_enter_fallback", "fade_hide", "set_focus_entering"])
    assert.equal(findCmd(noRoom, "fade_hide")?.durationMs, 0)
    assert.equal(findCmd(noRoom, "set_focus_entering")?.entering, false)
  })
})

describe("Reduced-motion instant transitions (focusMs() === 0)", () => {
  it("settles entering_focus -> focused immediately on room_measured(durationMs: 0) with no fallback timer", () => {
    const s1 = stepFocusCamera(INITIAL_FOCUS_CAMERA_STATE, {
      type: "enter_focus",
      name: "card_a",
      currentViewport: V_WANDER,
      currentToolsShut: false,
      token: 1,
      hasTravel: true,
    })
    const s2 = stepFocusCamera(s1.next, {
      type: "room_measured",
      token: 1,
      targetViewport: V_FOCUS_A,
      durationMs: 0,
    })
    assert.deepEqual(s2.next, {
      kind: "focused",
      name: "card_a",
      savedViewport: V_WANDER,
      savedToolsShut: false,
    })
    assert.deepEqual(cmdTypes(s2), ["clear_enter_fallback", "fade_hide", "move_viewport", "set_focus_entering"])
    assert.equal(findCmd(s2, "schedule_enter_fallback"), undefined)
    assert.equal(findCmd(s2, "fade_hide")?.durationMs, 0)
    assert.deepEqual(findCmd(s2, "move_viewport"), {
      type: "move_viewport",
      viewport: V_FOCUS_A,
      durationMs: 0,
      clamp: false,
      token: null,
      phase: "enter",
    })
    assert.equal(findCmd(s2, "set_focus_entering")?.entering, false)
  })

  it("settles focused -> wander AND entering_focus -> wander immediately on leave_focus(durationMs: 0)", () => {
    const focused = { kind: "focused", name: "card_a", savedViewport: V_WANDER, savedToolsShut: false }
    const leftFromFocused = stepFocusCamera(focused, { type: "leave_focus", token: 2, durationMs: 0 })
    assert.deepEqual(leftFromFocused.next, INITIAL_FOCUS_CAMERA_STATE)
    assert.deepEqual(cmdTypes(leftFromFocused), [
      "clear_enter_fallback",
      "release_focused",
      "set_tools_shut",
      "save_viewport",
      "fade_show",
      "move_viewport",
      "clear_rest_zoom",
    ])
    assert.equal(findCmd(leftFromFocused, "fade_show")?.durationMs, 0)
    assert.deepEqual(findCmd(leftFromFocused, "move_viewport"), {
      type: "move_viewport",
      viewport: V_WANDER,
      durationMs: 0,
      clamp: true,
      token: null,
      phase: "home",
    })

    const entering = { kind: "entering_focus", name: "card_a", savedViewport: V_WANDER, savedToolsShut: true, token: 3 }
    const leftFromEntering = stepFocusCamera(entering, { type: "leave_focus", token: 4, durationMs: 0 })
    assert.deepEqual(leftFromEntering.next, INITIAL_FOCUS_CAMERA_STATE)
    assert.equal(findCmd(leftFromEntering, "set_tools_shut")?.shut, true)
    assert.ok(cmdTypes(leftFromEntering).includes("clear_rest_zoom"))
  })
})

describe("Stale token rejection & race protection", () => {
  it("ignores stale room_measured, enter_settled, and home_settled tokens across every state", () => {
    // 1. In wander: all completion events are no-ops.
    assert.deepEqual(
      stepFocusCamera(INITIAL_FOCUS_CAMERA_STATE, { type: "room_measured", token: 1, targetViewport: V_FOCUS_A, durationMs: 260 }),
      { next: INITIAL_FOCUS_CAMERA_STATE, commands: [] },
    )
    assert.deepEqual(
      stepFocusCamera(INITIAL_FOCUS_CAMERA_STATE, { type: "enter_settled", token: 1, targetViewport: V_FOCUS_A }),
      { next: INITIAL_FOCUS_CAMERA_STATE, commands: [] },
    )
    assert.deepEqual(
      stepFocusCamera(INITIAL_FOCUS_CAMERA_STATE, { type: "home_settled", token: 1 }),
      { next: INITIAL_FOCUS_CAMERA_STATE, commands: [] },
    )

    // 2. In entering_focus(token: 2): token 1 room_measured/enter_settled and any home_settled are ignored.
    const entering = { kind: "entering_focus", name: "card_b", savedViewport: V_WANDER, savedToolsShut: false, token: 2 }
    assert.deepEqual(
      stepFocusCamera(entering, { type: "room_measured", token: 1, targetViewport: V_FOCUS_A, durationMs: 260 }),
      { next: entering, commands: [] },
    )
    assert.deepEqual(
      stepFocusCamera(entering, { type: "enter_settled", token: 1, targetViewport: V_FOCUS_A }),
      { next: entering, commands: [] },
    )
    assert.deepEqual(
      stepFocusCamera(entering, { type: "home_settled", token: 2 }),
      { next: entering, commands: [] },
    )

    // 3. In focused: duplicate enter_settled (e.g. fallback timer racing animation finish) is ignored.
    const focused = { kind: "focused", name: "card_b", savedViewport: V_WANDER, savedToolsShut: false }
    assert.deepEqual(
      stepFocusCamera(focused, { type: "enter_settled", token: 2, targetViewport: V_FOCUS_B }),
      { next: focused, commands: [] },
    )
    assert.deepEqual(
      stepFocusCamera(focused, { type: "room_measured", token: 2, targetViewport: V_FOCUS_B, durationMs: 260 }),
      { next: focused, commands: [] },
    )
    assert.deepEqual(
      stepFocusCamera(focused, { type: "home_settled", token: 2 }),
      { next: focused, commands: [] },
    )

    // 4. In homing_to_wander(token: 4): stale home_settled(token: 2) and enter_settled(token: 3) are ignored.
    const homing = { kind: "homing_to_wander", targetViewport: V_WANDER, token: 4 }
    assert.deepEqual(
      stepFocusCamera(homing, { type: "home_settled", token: 2 }),
      { next: homing, commands: [] },
    )
    assert.deepEqual(
      stepFocusCamera(homing, { type: "enter_settled", token: 3, targetViewport: V_FOCUS_B }),
      { next: homing, commands: [] },
    )
    assert.deepEqual(
      stepFocusCamera(homing, { type: "room_measured", token: 3, targetViewport: V_FOCUS_B, durationMs: 260 }),
      { next: homing, commands: [] },
    )
  })
})

describe("Direct card-to-card switching & canceling homing_to_wander", () => {
  it("preserves original savedViewport and savedToolsShut across card_a -> card_b -> card_c switches", () => {
    // Open card_a from Wander with tools OPEN (savedToolsShut: false).
    const s1 = stepFocusCamera(INITIAL_FOCUS_CAMERA_STATE, {
      type: "enter_focus",
      name: "card_a",
      currentViewport: V_WANDER,
      currentToolsShut: false,
      token: 1,
      hasTravel: true,
    })

    // Re-entering same card while entering_focus is a no-op.
    assert.deepEqual(
      stepFocusCamera(s1.next, {
        type: "enter_focus",
        name: "card_a",
        currentViewport: V_MID_GLIDE,
        currentToolsShut: true,
        token: 99,
        hasTravel: true,
      }),
      { next: s1.next, commands: [] },
    )

    // Switch mid-entry from card_a directly to card_b while tools are shut (currentToolsShut: true) and camera moved.
    const s2 = stepFocusCamera(s1.next, {
      type: "enter_focus",
      name: "card_b",
      currentViewport: V_MID_GLIDE,
      currentToolsShut: true,
      token: 2,
      hasTravel: false,
    })
    assert.deepEqual(s2.next, {
      kind: "focused",
      name: "card_b",
      savedViewport: V_WANDER,
      savedToolsShut: false,
    })
    assert.deepEqual(findCmd(s2, "commit_previous"), { type: "commit_previous", name: "card_a" })
    assert.equal(findCmd(s2, "set_rest_zoom")?.zoom, V_WANDER.zoom)

    // Re-entering card_b while already focused on card_b is a no-op.
    assert.deepEqual(
      stepFocusCamera(s2.next, {
        type: "enter_focus",
        name: "card_b",
        currentViewport: V_FOCUS_B,
        currentToolsShut: true,
        token: 99,
        hasTravel: true,
      }),
      { next: s2.next, commands: [] },
    )

    // Switch from focused card_b to card_c (with travel).
    const s3 = stepFocusCamera(s2.next, {
      type: "enter_focus",
      name: "card_c",
      currentViewport: V_FOCUS_B,
      currentToolsShut: true,
      token: 3,
      hasTravel: true,
    })
    assert.deepEqual(s3.next, {
      kind: "entering_focus",
      name: "card_c",
      savedViewport: V_WANDER,
      savedToolsShut: false,
      token: 3,
    })
    assert.deepEqual(findCmd(s3, "commit_previous"), { type: "commit_previous", name: "card_b" })

    // Leaving card_c restores the ORIGINAL V_WANDER and savedToolsShut: false.
    const s4 = stepFocusCamera(s3.next, { type: "leave_focus", token: 4, durationMs: FOCUS_DURATION_MS })
    assert.deepEqual(s4.next, { kind: "homing_to_wander", targetViewport: V_WANDER, token: 4 })
    assert.equal(findCmd(s4, "release_focused")?.name, "card_c")
    assert.equal(findCmd(s4, "set_tools_shut")?.shut, false)
    assert.deepEqual(findCmd(s4, "save_viewport")?.viewport, V_WANDER)
  })

  it("cancels homing_to_wander on re-entry while preserving targetViewport as savedViewport", () => {
    const homing = { kind: "homing_to_wander", targetViewport: V_WANDER, token: 2 }

    // Duplicate leave_focus while already homing is a no-op (return continues undisturbed).
    assert.deepEqual(
      stepFocusCamera(homing, { type: "leave_focus", token: 3, durationMs: FOCUS_DURATION_MS }),
      { next: homing, commands: [] },
    )
    assert.deepEqual(
      stepFocusCamera(INITIAL_FOCUS_CAMERA_STATE, { type: "leave_focus", token: 3, durationMs: FOCUS_DURATION_MS }),
      { next: INITIAL_FOCUS_CAMERA_STATE, commands: [] },
    )

    // User opens card_b mid-return (currentViewport is V_MID_GLIDE, NOT V_WANDER).
    const reentered = stepFocusCamera(homing, {
      type: "enter_focus",
      name: "card_b",
      currentViewport: V_MID_GLIDE,
      currentToolsShut: false,
      token: 3,
      hasTravel: true,
    })
    assert.deepEqual(reentered.next, {
      kind: "entering_focus",
      name: "card_b",
      savedViewport: V_WANDER,
      savedToolsShut: false,
      token: 3,
    })
    // No commit_previous since no card was open while homing.
    assert.equal(findCmd(reentered, "commit_previous"), undefined)
    // Old homing animation completion is ignored.
    assert.deepEqual(stepFocusCamera(reentered.next, { type: "home_settled", token: 2 }), {
      next: reentered.next,
      commands: [],
    })
  })
})

describe("rename_focused, interrupt_homing, and reset", () => {
  it("updates focused name in place during entering_focus and focused while preserving viewport, tools, and token", () => {
    const entering = { kind: "entering_focus", name: "old_shot", savedViewport: V_WANDER, savedToolsShut: false, token: 7 }
    const renamedEntering = stepFocusCamera(entering, { type: "rename_focused", from: "old_shot", to: "hero_shot" })
    assert.deepEqual(renamedEntering.next, {
      kind: "entering_focus",
      name: "hero_shot",
      savedViewport: V_WANDER,
      savedToolsShut: false,
      token: 7,
    })
    assert.deepEqual(renamedEntering.commands, [])

    // Mismatched `from` is a no-op.
    assert.deepEqual(
      stepFocusCamera(renamedEntering.next, { type: "rename_focused", from: "wrong_name", to: "other" }),
      { next: renamedEntering.next, commands: [] },
    )

    // Settle, then rename without explicit `from` (matching `hereRenamed(to)` port).
    const settled = stepFocusCamera(renamedEntering.next, { type: "enter_settled", token: 7, targetViewport: V_FOCUS_A })
    assert.equal(settled.next.kind, "focused")
    const renamedFocused = stepFocusCamera(settled.next, { type: "rename_focused", to: "final_shot" })
    assert.deepEqual(renamedFocused.next, {
      kind: "focused",
      name: "final_shot",
      savedViewport: V_WANDER,
      savedToolsShut: false,
    })
    // Same-name rename is a no-op.
    assert.equal(stepFocusCamera(renamedFocused.next, { type: "rename_focused", to: "final_shot" }).next, renamedFocused.next)

    // Leaving releases the renamed card name.
    const left = stepFocusCamera(renamedFocused.next, { type: "leave_focus", token: 8, durationMs: FOCUS_DURATION_MS })
    assert.equal(findCmd(left, "release_focused")?.name, "final_shot")

    // No-op in wander and homing_to_wander.
    assert.deepEqual(stepFocusCamera(INITIAL_FOCUS_CAMERA_STATE, { type: "rename_focused", to: "x" }), {
      next: INITIAL_FOCUS_CAMERA_STATE,
      commands: [],
    })
    assert.deepEqual(stepFocusCamera(left.next, { type: "rename_focused", to: "x" }), {
      next: left.next,
      commands: [],
    })
  })

  it("interrupt_homing exits homing_to_wander without snapping back and invalidates late home_settled", () => {
    const homing = { kind: "homing_to_wander", targetViewport: V_WANDER, token: 5 }
    const interrupted = stepFocusCamera(homing, { type: "interrupt_homing" })
    assert.deepEqual(interrupted.next, INITIAL_FOCUS_CAMERA_STATE)
    assert.deepEqual(cmdTypes(interrupted), ["clear_rest_zoom"])
    assert.equal(findCmd(interrupted, "snap_viewport"), undefined)
    assert.equal(findCmd(interrupted, "move_viewport"), undefined)

    // Late animation settlement from the aborted homing glide must NEVER snap the camera back.
    const late = stepFocusCamera(interrupted.next, { type: "home_settled", token: 5 })
    assert.deepEqual(late, { next: INITIAL_FOCUS_CAMERA_STATE, commands: [] })

    // No-op in non-homing states.
    for (const s of [
      INITIAL_FOCUS_CAMERA_STATE,
      { kind: "entering_focus", name: "a", savedViewport: V_WANDER, savedToolsShut: false, token: 1 },
      { kind: "focused", name: "a", savedViewport: V_WANDER, savedToolsShut: false },
    ]) {
      assert.deepEqual(stepFocusCamera(s, { type: "interrupt_homing" }), { next: s, commands: [] })
    }
  })

  it("reset cleanly tears down every active state on project switch / unmount", () => {
    // wander -> no-op
    assert.deepEqual(stepFocusCamera(INITIAL_FOCUS_CAMERA_STATE, { type: "reset" }), {
      next: INITIAL_FOCUS_CAMERA_STATE,
      commands: [],
    })

    // entering_focus -> wander with full release, tools restore, immediate fade_show, clear_rest_zoom
    const entering = { kind: "entering_focus", name: "card_a", savedViewport: V_WANDER, savedToolsShut: false, token: 1 }
    const resetEntering = stepFocusCamera(entering, { type: "reset" })
    assert.deepEqual(resetEntering.next, INITIAL_FOCUS_CAMERA_STATE)
    assert.deepEqual(cmdTypes(resetEntering), [
      "clear_enter_fallback",
      "release_focused",
      "set_tools_shut",
      "fade_show",
      "clear_rest_zoom",
    ])
    assert.equal(findCmd(resetEntering, "release_focused")?.name, "card_a")
    assert.equal(findCmd(resetEntering, "set_tools_shut")?.shut, false)
    assert.equal(findCmd(resetEntering, "fade_show")?.durationMs, 0)

    // focused -> wander with full release & savedToolsShut: true preserved
    const focused = { kind: "focused", name: "card_b", savedViewport: V_WANDER, savedToolsShut: true }
    const resetFocused = stepFocusCamera(focused, { type: "reset" })
    assert.deepEqual(resetFocused.next, INITIAL_FOCUS_CAMERA_STATE)
    assert.equal(findCmd(resetFocused, "release_focused")?.name, "card_b")
    assert.equal(findCmd(resetFocused, "set_tools_shut")?.shut, true)

    // homing_to_wander -> wander without re-releasing focus or overwriting tools
    const homing = { kind: "homing_to_wander", targetViewport: V_WANDER, token: 3 }
    const resetHoming = stepFocusCamera(homing, { type: "reset" })
    assert.deepEqual(resetHoming.next, INITIAL_FOCUS_CAMERA_STATE)
    assert.deepEqual(cmdTypes(resetHoming), ["clear_enter_fallback", "fade_show", "clear_rest_zoom"])
    assert.equal(findCmd(resetHoming, "release_focused"), undefined)
    assert.equal(findCmd(resetHoming, "set_tools_shut"), undefined)

    // Stale completion after reset is ignored.
    assert.deepEqual(stepFocusCamera(resetHoming.next, { type: "home_settled", token: 3 }), {
      next: INITIAL_FOCUS_CAMERA_STATE,
      commands: [],
    })
  })

  it("handles enter_settled without targetViewport and multi-cycle enter -> leave -> re-enter -> rename -> interrupt -> reset", () => {
    // enter_settled with null targetViewport clears fallback and sets focusEntering=false without snap_viewport.
    const entering = { kind: "entering_focus", name: "a", savedViewport: V_WANDER, savedToolsShut: false, token: 1 }
    const settledNoSnap = stepFocusCamera(entering, { type: "enter_settled", token: 1, targetViewport: null })
    assert.equal(settledNoSnap.next.kind, "focused")
    assert.deepEqual(cmdTypes(settledNoSnap), ["clear_enter_fallback", "set_focus_entering"])
    assert.equal(findCmd(settledNoSnap, "snap_viewport"), undefined)

    // Multi-cycle sequence exercising every transition path back-to-back.
    let s = INITIAL_FOCUS_CAMERA_STATE
    s = stepFocusCamera(s, { type: "enter_focus", name: "a", currentViewport: V_WANDER, currentToolsShut: false, token: 1, hasTravel: true }).next
    assert.equal(s.kind, "entering_focus")
    // Leave mid-entry -> homing_to_wander
    s = stepFocusCamera(s, { type: "leave_focus", token: 2, durationMs: FOCUS_DURATION_MS }).next
    assert.equal(s.kind, "homing_to_wander")
    // Stale enter_settled(1) ignored
    assert.equal(stepFocusCamera(s, { type: "enter_settled", token: 1, targetViewport: V_FOCUS_A }).commands.length, 0)
    // Re-enter b mid-return -> preserves V_WANDER
    s = stepFocusCamera(s, { type: "enter_focus", name: "b", currentViewport: V_MID_GLIDE, currentToolsShut: false, token: 3, hasTravel: true }).next
    assert.equal(s.kind, "entering_focus")
    assert.deepEqual(s.savedViewport, V_WANDER)
    // Rename while still entering
    s = stepFocusCamera(s, { type: "rename_focused", to: "b_renamed" }).next
    assert.equal(s.name, "b_renamed")
    // Reduced-motion room_measured settles immediately
    s = stepFocusCamera(s, { type: "room_measured", token: 3, targetViewport: V_FOCUS_B, durationMs: 0 }).next
    assert.deepEqual(s, { kind: "focused", name: "b_renamed", savedViewport: V_WANDER, savedToolsShut: false })
    // Leave animated -> interrupt_homing -> back to wander
    s = stepFocusCamera(s, { type: "leave_focus", token: 4, durationMs: FOCUS_DURATION_MS }).next
    assert.equal(s.kind, "homing_to_wander")
    s = stepFocusCamera(s, { type: "interrupt_homing" }).next
    assert.deepEqual(s, INITIAL_FOCUS_CAMERA_STATE)
    // Stale home_settled(4) ignored
    assert.equal(stepFocusCamera(s, { type: "home_settled", token: 4 }).commands.length, 0)
  })
})
