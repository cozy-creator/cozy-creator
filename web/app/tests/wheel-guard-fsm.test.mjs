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
  INITIAL_WHEEL_GUARD_STATE,
  WHEEL_GAP_FRAMES,
  WHEEL_GAP_MS,
  WHEEL_UNLOCK_CARRY_MS,
  isWheelBlocked,
  stepWheelGuard,
} = await import("../src/canvas/board/WheelGuard.ts")

describe("WheelGuard 3-state FSM (cl-955 / e2e 43977862491)", () => {
  it("allows open-canvas scrolling and never blocks Focus open/close when no wheel happened in Focus", () => {
    let s = INITIAL_WHEEL_GUARD_STATE
    assert.equal(isWheelBlocked(s), false)

    // Normal wheel while canvas is enabled.
    let step = stepWheelGuard(s, { type: "wheel", now: 100, disabled: false })
    assert.equal(step.next.kind, "open")
    assert.equal(step.blockWheel, false)
    assert.equal(step.needsFrame, false)

    // Enter Focus, never wheel, exit Focus -> stays open and immediately allows canvas scroll.
    step = stepWheelGuard(step.next, { type: "set_disabled", disabled: true, now: 200 })
    assert.equal(step.next.kind, "open")
    assert.equal(step.blockWheel, false)

    step = stepWheelGuard(step.next, { type: "set_disabled", disabled: false, now: 500 })
    assert.equal(step.next.kind, "open")
    assert.equal(step.blockWheel, false)

    step = stepWheelGuard(step.next, { type: "wheel", now: 510, disabled: false })
    assert.equal(step.next.kind, "open")
    assert.equal(step.blockWheel, false)
  })

  it("e2e 43977862491: holds trackpad inertia across Focus close and a 500 ms UI stall until BOTH time and frames pause", () => {
    // 1. User scrolls trackpad inside Focus (disabled: true).
    let step = stepWheelGuard(INITIAL_WHEEL_GUARD_STATE, { type: "wheel", now: 1000, disabled: true })
    assert.equal(step.next.kind, "holding_inertia")
    assert.equal(step.blockWheel, true)
    assert.equal(step.needsFrame, true)

    // Ongoing inertia events while still in Focus.
    step = stepWheelGuard(step.next, { type: "wheel", now: 1032, disabled: true })
    assert.equal(step.next.kind, "holding_inertia")
    assert.equal(step.next.framesSince, 0)

    // 2. Focus closes after a 500 ms runner stall (< WHEEL_UNLOCK_CARRY_MS = 1000 ms).
    // Even though 500 ms > WHEEL_GAP_MS (200 ms), the guard transitions to `draining_after_unlock`
    // and resets the pause clock + frame counter from unlock time so queued glide events stay blocked.
    step = stepWheelGuard(step.next, { type: "set_disabled", disabled: false, now: 1532 })
    assert.equal(step.next.kind, "draining_after_unlock")
    assert.equal(step.next.lastEventAt, 1532)
    assert.equal(step.next.framesSince, 0)
    assert.equal(step.blockWheel, true)
    assert.equal(step.needsFrame, true)
    assert.equal(isWheelBlocked(step.next), true)

    // 3. Delayed inertia events arrive right after Focus closed -> MUST stay blocked.
    step = stepWheelGuard(step.next, { type: "wheel", now: 1550, disabled: false })
    assert.equal(step.next.kind, "draining_after_unlock")
    assert.equal(step.blockWheel, true)
    assert.equal(step.next.framesSince, 0)

    step = stepWheelGuard(step.next, { type: "wheel", now: 1680, disabled: false })
    assert.equal(step.next.kind, "draining_after_unlock")
    assert.equal(step.blockWheel, true)
    assert.equal(step.next.lastEventAt, 1680)

    // 4. Stalled runner draws only 2 frames over 400 ms (> WHEEL_GAP_MS, but < WHEEL_GAP_FRAMES): still blocked!
    step = stepWheelGuard(step.next, { type: "frame", now: 1850 })
    assert.equal(step.next.kind, "draining_after_unlock")
    assert.equal(step.next.framesSince, 1)
    assert.equal(step.needsFrame, true)

    step = stepWheelGuard(step.next, { type: "frame", now: 2050 })
    assert.equal(step.next.kind, "draining_after_unlock")
    assert.equal(step.next.framesSince, 2)
    assert.equal(step.needsFrame, true)

    // Wheel arriving with only 2 frames observed is still treated as inertia.
    const stalledWheel = stepWheelGuard(step.next, { type: "wheel", now: 2060, disabled: false })
    assert.equal(stalledWheel.next.kind, "draining_after_unlock")
    assert.equal(stalledWheel.blockWheel, true)

    // 5. Third frame arrives past WHEEL_GAP_MS -> drains cleanly to `open`!
    step = stepWheelGuard(step.next, { type: "frame", now: 2070 })
    assert.equal(step.next.kind, "open")
    assert.equal(step.blockWheel, false)
    assert.equal(step.needsFrame, false)
  })

  it("requires BOTH WHEEL_GAP_FRAMES and WHEEL_GAP_MS before a fresh wheel unlocks after fast frames", () => {
    // Scroll in Focus, then unlock immediately.
    let step = stepWheelGuard(INITIAL_WHEEL_GUARD_STATE, { type: "wheel", now: 1000, disabled: true })
    step = stepWheelGuard(step.next, { type: "set_disabled", disabled: false, now: 1010 })
    assert.equal(step.next.kind, "draining_after_unlock")

    // 3 fast 16 ms frames pass (48 ms <= WHEEL_GAP_MS): RAF stops, but guard stays in draining_after_unlock.
    for (let i = 1; i <= WHEEL_GAP_FRAMES; i++) {
      step = stepWheelGuard(step.next, { type: "frame", now: 1010 + i * 16 })
      assert.equal(step.next.kind, "draining_after_unlock")
      assert.equal(step.blockWheel, true)
      assert.equal(step.needsFrame, i < WHEEL_GAP_FRAMES)
    }

    // Wheel inside WHEEL_GAP_MS is still blocked and restarts frame counting.
    const early = stepWheelGuard(step.next, { type: "wheel", now: 1010 + WHEEL_GAP_MS, disabled: false })
    assert.equal(early.next.kind, "draining_after_unlock")
    assert.equal(early.blockWheel, true)
    assert.equal(early.needsFrame, true)

    // Wheel strictly after WHEEL_GAP_MS with WHEEL_GAP_FRAMES already observed unlocks immediately!
    const fresh = stepWheelGuard(step.next, { type: "wheel", now: 1010 + WHEEL_GAP_MS + 1, disabled: false })
    assert.equal(fresh.next.kind, "open")
    assert.equal(fresh.blockWheel, false)
    assert.equal(fresh.needsFrame, false)
  })

  it("unlocks straight to open when Focus closes long after the last wheel (>= WHEEL_UNLOCK_CARRY_MS and >= 3 frames)", () => {
    let step = stepWheelGuard(INITIAL_WHEEL_GUARD_STATE, { type: "wheel", now: 1000, disabled: true })
    for (let i = 1; i <= WHEEL_GAP_FRAMES; i++) {
      step = stepWheelGuard(step.next, { type: "frame", now: 1000 + i * 16 })
    }
    assert.equal(step.next.kind, "holding_inertia")
    assert.equal(step.next.framesSince, WHEEL_GAP_FRAMES)
    assert.equal(step.needsFrame, false)

    // Unlock >= 1000 ms later -> immediately open, no artificial block!
    step = stepWheelGuard(step.next, { type: "set_disabled", disabled: false, now: 1000 + WHEEL_UNLOCK_CARRY_MS })
    assert.equal(step.next.kind, "open")
    assert.equal(step.blockWheel, false)
    assert.equal(step.needsFrame, false)
  })

  it("stays draining if Focus closes >= 1000 ms later while fewer than WHEEL_GAP_FRAMES frames rendered", () => {
    let step = stepWheelGuard(INITIAL_WHEEL_GUARD_STATE, { type: "wheel", now: 1000, disabled: true })
    step = stepWheelGuard(step.next, { type: "frame", now: 1500 })
    assert.equal(step.next.framesSince, 1)

    step = stepWheelGuard(step.next, { type: "set_disabled", disabled: false, now: 2500 })
    assert.equal(step.next.kind, "draining_after_unlock")
    assert.equal(step.next.framesSince, 1)
    assert.equal(step.blockWheel, true)
    assert.equal(step.needsFrame, true)
  })

  it("re-locks back to holding_inertia when Focus re-opens during draining_after_unlock", () => {
    let step = stepWheelGuard(INITIAL_WHEEL_GUARD_STATE, { type: "wheel", now: 1000, disabled: true })
    step = stepWheelGuard(step.next, { type: "set_disabled", disabled: false, now: 1050 })
    assert.equal(step.next.kind, "draining_after_unlock")

    // Re-lock via set_disabled(true).
    step = stepWheelGuard(step.next, { type: "set_disabled", disabled: true, now: 1080 })
    assert.equal(step.next.kind, "holding_inertia")
    assert.equal(step.blockWheel, true)

    // Unlock again, then receive a wheel event while disabled: true.
    step = stepWheelGuard(step.next, { type: "set_disabled", disabled: false, now: 1100 })
    assert.equal(step.next.kind, "draining_after_unlock")
    step = stepWheelGuard(step.next, { type: "wheel", now: 1120, disabled: true })
    assert.equal(step.next.kind, "holding_inertia")
    assert.equal(step.next.lastWheelAt, 1120)
    assert.equal(step.blockWheel, true)
  })

  it("defensively handles an unlocked wheel arriving directly in holding_inertia", () => {
    let step = stepWheelGuard(INITIAL_WHEEL_GUARD_STATE, { type: "wheel", now: 1000, disabled: true })
    // Still inside gap -> drains.
    const within = stepWheelGuard(step.next, { type: "wheel", now: 1050, disabled: false })
    assert.equal(within.next.kind, "draining_after_unlock")
    assert.equal(within.blockWheel, true)

    // After 3 frames and > WHEEL_GAP_MS -> unlocks immediately.
    for (let i = 1; i <= WHEEL_GAP_FRAMES; i++) {
      step = stepWheelGuard(step.next, { type: "frame", now: 1000 + i * 16 })
    }
    const paused = stepWheelGuard(step.next, { type: "wheel", now: 1000 + WHEEL_GAP_MS + 10, disabled: false })
    assert.equal(paused.next.kind, "open")
    assert.equal(paused.blockWheel, false)
  })
})
