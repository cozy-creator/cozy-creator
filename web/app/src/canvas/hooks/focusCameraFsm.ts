// Pure, zero-DOM/zero-React 4-state Focus camera finite state machine (#4650 §3.1).
// Every transition is deterministic: `stepFocusCamera(state, event) -> { next, commands }`.
import type { Viewport } from "../board/Camera"
import type { Box } from "../graph"

/** How long a canvas camera action, including entering or leaving Focus, takes (ms). */
export const FOCUS_DURATION_MS = 260
/** Extra margin past the animation duration before the focus-entry fallback timer settles Focus. */
export const FOCUS_FALLBACK_BUFFER_MS = 150

export type FocusCameraState =
  | { readonly kind: "wander" }
  | {
      readonly kind: "entering_focus"
      readonly name: string
      readonly savedViewport: Viewport
      readonly savedToolsShut: boolean
      readonly token: number
    }
  | {
      readonly kind: "focused"
      readonly name: string
      readonly savedViewport: Viewport
      readonly savedToolsShut: boolean
    }
  | {
      readonly kind: "homing_to_wander"
      readonly targetViewport: Viewport
      readonly token: number
    }

export const INITIAL_FOCUS_CAMERA_STATE: FocusCameraState = { kind: "wander" }

export interface FocusRoom {
  readonly x: number
  readonly y: number
  readonly width: number
  readonly height: number
}

export interface FocusPane {
  readonly left: number
  readonly top: number
}

export type FocusCameraEvent =
  | {
      readonly type: "enter_focus"
      readonly name: string
      readonly currentViewport: Viewport
      readonly currentToolsShut: boolean
      readonly token: number
      /** True when the card has a board pose to glide from (`!options?.immediate && Boolean(pose)`). */
      readonly hasTravel: boolean
    }
  | {
      readonly type: "room_measured"
      readonly token: number
      readonly targetViewport: Viewport | null
      readonly durationMs: number
    }
  | {
      readonly type: "enter_settled"
      readonly token: number
      readonly targetViewport?: Viewport | null
    }
  | {
      readonly type: "leave_focus"
      readonly token: number
      readonly durationMs: number
    }
  | {
      readonly type: "home_settled"
      readonly token: number
    }
  | {
      readonly type: "rename_focused"
      readonly to: string
      readonly from?: string
    }
  | { readonly type: "interrupt_homing" }
  | { readonly type: "reset" }

export type FocusCameraCommand =
  | { readonly type: "clear_enter_fallback" }
  | { readonly type: "commit_previous"; readonly name: string }
  | { readonly type: "set_rest_zoom"; readonly zoom: number }
  | { readonly type: "clear_rest_zoom" }
  | { readonly type: "set_tools_shut"; readonly shut: boolean }
  | {
      readonly type: "activate_focused"
      readonly name: string
      readonly entering: boolean
      readonly token: number | null
    }
  | { readonly type: "set_focus_entering"; readonly entering: boolean }
  | { readonly type: "release_focused"; readonly name: string }
  | { readonly type: "fade_hide"; readonly name: string; readonly durationMs: number }
  | { readonly type: "fade_show"; readonly durationMs: number }
  | {
      readonly type: "move_viewport"
      readonly viewport: Viewport
      readonly durationMs: number
      readonly clamp: boolean
      readonly token: number | null
      readonly phase: "enter" | "home"
    }
  | { readonly type: "snap_viewport"; readonly viewport: Viewport; readonly clamp: boolean }
  | { readonly type: "schedule_enter_fallback"; readonly delayMs: number; readonly token: number }
  | { readonly type: "save_viewport"; readonly viewport: Viewport }

export interface FocusCameraStep {
  readonly next: FocusCameraState
  readonly commands: readonly FocusCameraCommand[]
}

/** The same view, to a pixel. */
export const sameViewport = (a: Viewport, b: Viewport): boolean =>
  Math.abs(a.x - b.x) < 0.5 && Math.abs(a.y - b.y) < 0.5 && Math.abs(a.zoom - b.zoom) < 0.0005

/** Compute the Wander camera viewport that aligns `body` behind `.focus-viewer` (`room`) within `.canvas-root` (`pane`). */
export function computeFocusViewport(
  room: FocusRoom | null,
  pane: FocusPane | null,
  body: Box,
): Viewport | null {
  if (!room || room.width <= 0 || room.height <= 0 || !pane || body.w <= 0 || body.h <= 0) return null
  const zoom = Math.min(room.width / body.w, room.height / body.h)
  if (!Number.isFinite(zoom) || zoom <= 0) return null
  return {
    x: room.x - pane.left + (room.width - body.w * zoom) / 2 - body.x * zoom,
    y: room.y - pane.top + (room.height - body.h * zoom) / 2 - body.y * zoom,
    zoom,
  }
}

export const isWanderState = (state: FocusCameraState): boolean => state.kind === "wander"
export const isHomingState = (state: FocusCameraState): boolean => state.kind === "homing_to_wander"
export const isFocusedOrEntering = (state: FocusCameraState): boolean =>
  state.kind === "entering_focus" || state.kind === "focused"

export const focusedNameOf = (state: FocusCameraState): string | null =>
  state.kind === "entering_focus" || state.kind === "focused" ? state.name : null

export const savedViewportOf = (state: FocusCameraState): Viewport | null =>
  state.kind === "entering_focus" || state.kind === "focused"
    ? state.savedViewport
    : state.kind === "homing_to_wander"
      ? state.targetViewport
      : null

const noop = (state: FocusCameraState): FocusCameraStep => ({ next: state, commands: [] })

/** Pure 4-state transition function (`wander` | `entering_focus` | `focused` | `homing_to_wander`). */
export function stepFocusCamera(state: FocusCameraState, event: FocusCameraEvent): FocusCameraStep {
  switch (event.type) {
    case "enter_focus": {
      if ((state.kind === "entering_focus" || state.kind === "focused") && state.name === event.name) {
        return noop(state)
      }
      // Once a visit, at its first box: one opened from another, or again on the way back, keeps the original Wander viewport (cl-955).
      const savedViewport =
        state.kind === "entering_focus" || state.kind === "focused"
          ? state.savedViewport
          : state.kind === "homing_to_wander"
            ? state.targetViewport
            : event.currentViewport
      const savedToolsShut =
        state.kind === "entering_focus" || state.kind === "focused"
          ? state.savedToolsShut
          : event.currentToolsShut
      const previousName =
        state.kind === "entering_focus" || state.kind === "focused" ? state.name : null

      const commands: FocusCameraCommand[] = [{ type: "clear_enter_fallback" }]
      if (previousName !== null) commands.push({ type: "commit_previous", name: previousName })
      commands.push({ type: "set_rest_zoom", zoom: savedViewport.zoom })
      commands.push({ type: "set_tools_shut", shut: true })

      if (!event.hasTravel) {
        commands.push({ type: "activate_focused", name: event.name, entering: false, token: null })
        commands.push({ type: "fade_hide", name: event.name, durationMs: 0 })
        return {
          next: { kind: "focused", name: event.name, savedViewport, savedToolsShut },
          commands,
        }
      }

      commands.push({ type: "activate_focused", name: event.name, entering: true, token: event.token })
      return {
        next: {
          kind: "entering_focus",
          name: event.name,
          savedViewport,
          savedToolsShut,
          token: event.token,
        },
        commands,
      }
    }

    case "room_measured": {
      if (state.kind !== "entering_focus" || state.token !== event.token) return noop(state)
      const focused: FocusCameraState = {
        kind: "focused",
        name: state.name,
        savedViewport: state.savedViewport,
        savedToolsShut: state.savedToolsShut,
      }
      // No room to draw in on: Focus shows where it is, never held hidden.
      if (!event.targetViewport) {
        return {
          next: focused,
          commands: [
            { type: "clear_enter_fallback" },
            { type: "fade_hide", name: state.name, durationMs: 0 },
            { type: "set_focus_entering", entering: false },
          ],
        }
      }
      // Reduced motion (`focusMs() === 0`): move and settle immediately with no fallback timer.
      if (event.durationMs <= 0) {
        return {
          next: focused,
          commands: [
            { type: "clear_enter_fallback" },
            { type: "fade_hide", name: state.name, durationMs: 0 },
            {
              type: "move_viewport",
              viewport: event.targetViewport,
              durationMs: 0,
              clamp: false,
              token: null,
              phase: "enter",
            },
            { type: "set_focus_entering", entering: false },
          ],
        }
      }
      return {
        next: state,
        commands: [
          { type: "fade_hide", name: state.name, durationMs: event.durationMs },
          {
            type: "schedule_enter_fallback",
            delayMs: event.durationMs + FOCUS_FALLBACK_BUFFER_MS,
            token: state.token,
          },
          {
            type: "move_viewport",
            viewport: event.targetViewport,
            durationMs: event.durationMs,
            clamp: false,
            token: state.token,
            phase: "enter",
          },
        ],
      }
    }

    case "enter_settled": {
      if (state.kind !== "entering_focus" || state.token !== event.token) return noop(state)
      const commands: FocusCameraCommand[] = [{ type: "clear_enter_fallback" }]
      if (event.targetViewport) {
        commands.push({ type: "snap_viewport", viewport: event.targetViewport, clamp: false })
      }
      commands.push({ type: "set_focus_entering", entering: false })
      return {
        next: {
          kind: "focused",
          name: state.name,
          savedViewport: state.savedViewport,
          savedToolsShut: state.savedToolsShut,
        },
        commands,
      }
    }

    case "leave_focus": {
      // Nothing open: a return already on its way goes on as it was.
      if (state.kind === "wander" || state.kind === "homing_to_wander") return noop(state)
      const targetViewport = state.savedViewport
      const commands: FocusCameraCommand[] = [
        { type: "clear_enter_fallback" },
        { type: "release_focused", name: state.name },
        { type: "set_tools_shut", shut: state.savedToolsShut },
        { type: "save_viewport", viewport: targetViewport },
      ]
      if (event.durationMs <= 0) {
        commands.push(
          { type: "fade_show", durationMs: 0 },
          {
            type: "move_viewport",
            viewport: targetViewport,
            durationMs: 0,
            clamp: true,
            token: null,
            phase: "home",
          },
          { type: "clear_rest_zoom" },
        )
        return { next: INITIAL_FOCUS_CAMERA_STATE, commands }
      }
      commands.push(
        { type: "fade_show", durationMs: event.durationMs },
        {
          type: "move_viewport",
          viewport: targetViewport,
          durationMs: event.durationMs,
          clamp: true,
          token: event.token,
          phase: "home",
        },
      )
      return {
        next: { kind: "homing_to_wander", targetViewport, token: event.token },
        commands,
      }
    }

    case "home_settled": {
      if (state.kind !== "homing_to_wander" || state.token !== event.token) return noop(state)
      return {
        next: INITIAL_FOCUS_CAMERA_STATE,
        commands: [
          { type: "snap_viewport", viewport: state.targetViewport, clamp: true },
          { type: "clear_rest_zoom" },
        ],
      }
    }

    case "rename_focused": {
      if (state.kind !== "entering_focus" && state.kind !== "focused") return noop(state)
      if (event.from !== undefined && state.name !== event.from) return noop(state)
      if (state.name === event.to) return noop(state)
      return { next: { ...state, name: event.to }, commands: [] }
    }

    case "interrupt_homing": {
      if (state.kind !== "homing_to_wander") return noop(state)
      return {
        next: INITIAL_FOCUS_CAMERA_STATE,
        commands: [{ type: "clear_rest_zoom" }],
      }
    }

    case "reset": {
      if (state.kind === "wander") return noop(state)
      if (state.kind === "homing_to_wander") {
        return {
          next: INITIAL_FOCUS_CAMERA_STATE,
          commands: [
            { type: "clear_enter_fallback" },
            { type: "fade_show", durationMs: 0 },
            { type: "clear_rest_zoom" },
          ],
        }
      }
      return {
        next: INITIAL_FOCUS_CAMERA_STATE,
        commands: [
          { type: "clear_enter_fallback" },
          { type: "release_focused", name: state.name },
          { type: "set_tools_shut", shut: state.savedToolsShut },
          { type: "fade_show", durationMs: 0 },
          { type: "clear_rest_zoom" },
        ],
      }
    }
  }
}
