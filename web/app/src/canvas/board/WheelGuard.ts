// Trackpad wheel-inertia guard FSM (cl-955 / e2e 43977862491).
// A wheel stream that began while the canvas was disabled (Focus, or homing back from Focus) stays held until
// it pauses for both WHEEL_GAP_MS and WHEEL_GAP_FRAMES frames — counted from its last event or from unlock,
// whichever is later, so a 400–600 ms UI stall while Focus closes never lets stale inertia scroll the canvas.

/** A wheel event this soon after the last is the same gesture: a trackpad's stream, its glide after the hand has gone. */
export const WHEEL_GAP_MS = 200
/** And this many frames: a stalled page draws none, so its stall is no pause. */
export const WHEEL_GAP_FRAMES = 3
/** Carry a held inertia stream across unlock when its last wheel event was within this window. */
export const WHEEL_UNLOCK_CARRY_MS = 1000

export type WheelGuardState =
  | { readonly kind: "open" }
  | { readonly kind: "holding_inertia"; readonly lastWheelAt: number; readonly framesSince: number }
  | { readonly kind: "draining_after_unlock"; readonly lastEventAt: number; readonly framesSince: number }

export const INITIAL_WHEEL_GUARD_STATE: WheelGuardState = { kind: "open" }

export type WheelGuardEvent =
  | { readonly type: "wheel"; readonly now: number; readonly disabled: boolean }
  | { readonly type: "frame"; readonly now: number }
  | { readonly type: "set_disabled"; readonly disabled: boolean; readonly now: number }

export interface WheelGuardStep {
  readonly next: WheelGuardState
  /** Whether the canvas element must stop & preventDefault wheel events right now. */
  readonly blockWheel: boolean
  /** Whether an animation frame counter tick is needed to observe frame progress. */
  readonly needsFrame: boolean
}

export const isWheelBlocked = (state: WheelGuardState): boolean => state.kind !== "open"

/** Pure 3-state transition function (`open` | `holding_inertia` | `draining_after_unlock`), testable without DOM. */
export function stepWheelGuard(state: WheelGuardState, event: WheelGuardEvent): WheelGuardStep {
  switch (state.kind) {
    case "open": {
      if (event.type === "wheel" && event.disabled) {
        return {
          next: { kind: "holding_inertia", lastWheelAt: event.now, framesSince: 0 },
          blockWheel: true,
          needsFrame: true,
        }
      }
      return { next: state, blockWheel: false, needsFrame: false }
    }

    case "holding_inertia": {
      switch (event.type) {
        case "wheel": {
          if (event.disabled) {
            return {
              next: { kind: "holding_inertia", lastWheelAt: event.now, framesSince: 0 },
              blockWheel: true,
              needsFrame: true,
            }
          }
          if (event.now - state.lastWheelAt > WHEEL_GAP_MS && state.framesSince >= WHEEL_GAP_FRAMES) {
            return { next: INITIAL_WHEEL_GUARD_STATE, blockWheel: false, needsFrame: false }
          }
          return {
            next: { kind: "draining_after_unlock", lastEventAt: event.now, framesSince: 0 },
            blockWheel: true,
            needsFrame: true,
          }
        }
        case "frame": {
          const framesSince = Math.min(WHEEL_GAP_FRAMES, state.framesSince + 1)
          return {
            next: { kind: "holding_inertia", lastWheelAt: state.lastWheelAt, framesSince },
            blockWheel: true,
            needsFrame: framesSince < WHEEL_GAP_FRAMES,
          }
        }
        case "set_disabled": {
          if (event.disabled) {
            return { next: state, blockWheel: true, needsFrame: state.framesSince < WHEEL_GAP_FRAMES }
          }
          if (event.now - state.lastWheelAt < WHEEL_UNLOCK_CARRY_MS) {
            return {
              next: { kind: "draining_after_unlock", lastEventAt: event.now, framesSince: 0 },
              blockWheel: true,
              needsFrame: true,
            }
          }
          if (state.framesSince < WHEEL_GAP_FRAMES) {
            return {
              next: { kind: "draining_after_unlock", lastEventAt: state.lastWheelAt, framesSince: state.framesSince },
              blockWheel: true,
              needsFrame: true,
            }
          }
          return { next: INITIAL_WHEEL_GUARD_STATE, blockWheel: false, needsFrame: false }
        }
      }
    }

    case "draining_after_unlock": {
      switch (event.type) {
        case "wheel": {
          if (event.disabled) {
            return {
              next: { kind: "holding_inertia", lastWheelAt: event.now, framesSince: 0 },
              blockWheel: true,
              needsFrame: true,
            }
          }
          if (event.now - state.lastEventAt > WHEEL_GAP_MS && state.framesSince >= WHEEL_GAP_FRAMES) {
            return { next: INITIAL_WHEEL_GUARD_STATE, blockWheel: false, needsFrame: false }
          }
          return {
            next: { kind: "draining_after_unlock", lastEventAt: event.now, framesSince: 0 },
            blockWheel: true,
            needsFrame: true,
          }
        }
        case "frame": {
          const framesSince = Math.min(WHEEL_GAP_FRAMES, state.framesSince + 1)
          if (framesSince >= WHEEL_GAP_FRAMES && event.now - state.lastEventAt > WHEEL_GAP_MS) {
            return { next: INITIAL_WHEEL_GUARD_STATE, blockWheel: false, needsFrame: false }
          }
          return {
            next: { kind: "draining_after_unlock", lastEventAt: state.lastEventAt, framesSince },
            blockWheel: true,
            needsFrame: framesSince < WHEEL_GAP_FRAMES,
          }
        }
        case "set_disabled": {
          if (event.disabled) {
            return {
              next: { kind: "holding_inertia", lastWheelAt: state.lastEventAt, framesSince: state.framesSince },
              blockWheel: true,
              needsFrame: state.framesSince < WHEEL_GAP_FRAMES,
            }
          }
          return { next: state, blockWheel: true, needsFrame: state.framesSince < WHEEL_GAP_FRAMES }
        }
      }
    }
  }
}

export interface WheelGuardController {
  syncDisabled(disabled: boolean): void
  state(): WheelGuardState
  destroy(): void
}

/** DOM controller binding `stepWheelGuard` onto `window` (capture follow) and the canvas element (capture block). */
export function createWheelGuard(options: {
  element: HTMLElement
  isDisabled(): boolean
}): WheelGuardController {
  const { element, isDisabled } = options
  let current: WheelGuardState = INITIAL_WHEEL_GUARD_STATE
  let counting = 0

  const scheduleFrame = (needed: boolean) => {
    if (!needed) {
      if (counting) {
        cancelAnimationFrame(counting)
        counting = 0
      }
      return
    }
    counting ||= requestAnimationFrame(onFrame)
  }

  const dispatch = (event: WheelGuardEvent) => {
    const step = stepWheelGuard(current, event)
    current = step.next
    scheduleFrame(step.needsFrame)
    return step
  }

  const onFrame = () => {
    counting = 0
    dispatch({ type: "frame", now: performance.now() })
  }

  // Followed on window in capture phase so gestures starting over Focus are tracked before the element listener runs.
  const followWheel = () => {
    dispatch({ type: "wheel", now: performance.now(), disabled: isDisabled() })
  }

  // The held stream's events stop here; the page's own (Focus's zoom) go on.
  const blockElementWheel = (event: WheelEvent) => {
    if (isWheelBlocked(current)) {
      event.stopImmediatePropagation()
      event.preventDefault()
    }
  }

  addEventListener("wheel", followWheel, { capture: true, passive: true })
  element.addEventListener("wheel", blockElementWheel, { capture: true, passive: false })

  return {
    syncDisabled(disabled: boolean) {
      dispatch({ type: "set_disabled", disabled, now: performance.now() })
    },
    state: () => current,
    destroy() {
      removeEventListener("wheel", followWheel, { capture: true })
      element.removeEventListener("wheel", blockElementWheel, { capture: true })
      cancelAnimationFrame(counting)
      counting = 0
    },
  }
}
