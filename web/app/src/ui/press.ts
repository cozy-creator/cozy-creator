/** Where the last press began. A surface a click off closes closes only when the press began off it too: a selection or a drag that starts
 *  inside it and ends outside never closes it (Paul, 11-12). Surfaces that close on a press outside (`pointerdown`) keep the rule as they are. */
let began: Element | null = null

window.addEventListener("pointerdown", (event) => void (began = event.target instanceof Element ? event.target : null), true)

/** Whether the press that ended in a click began outside what `inside` says is the surface's own. One on what's gone since (a control that
 *  shut itself, as a Confirm's Not now does) began inside what held it. */
export const pressBeganOutside = (inside: (element: Element) => boolean) => began !== null && began.isConnected && !inside(began)

/** A control: a press, a drag or the wheel on it is its own, never the canvas's, a frame's pan or zoom, or a card's. Native controls, and
 *  what's marked `.canvas-control` (a corner, a timeline, a bar or toolbar over a picture). What's looked at (`data-looked-at`: a video, an
 *  orbit) isn't, though the canvas leaves its keys to it: it zooms and pans with the frame, and its own drag (an orbit's turn) is its own. */
const CONTROL = "button, input, select, textarea, a, audio, [contenteditable]:not([contenteditable=false]), .canvas-control"
export const isControl = (target: EventTarget | null) => {
  const held = target instanceof Element ? target.closest(CONTROL) : null
  return Boolean(held && !held.matches("[data-looked-at]"))
}

const TEXT_INPUT_TYPES = new Set(["text", "search", "url", "email", "number", "password", "tel"])

/**
 * Whether `target` accepts typed text (contenteditable, textarea, text-like `<input>`, or optionally `<select>`).
 * Excludes non-typing `<input>` controls such as range sliders and checkboxes so player shortcuts (F/M/B) and
 * canvas undo/redo keep working.
 */
export function isTextInput(target: EventTarget | null, options?: { includeSelect?: boolean }): boolean {
  if (!(target instanceof HTMLElement)) return false
  if (target.isContentEditable || target.tagName === "TEXTAREA") return true
  if (options?.includeSelect && target.tagName === "SELECT") return true
  return target instanceof HTMLInputElement && TEXT_INPUT_TYPES.has(target.type)
}

/**
 * Whether `target` is any native form control or editable field (`contenteditable`, `<input>`, `<textarea>`, `<select>`).
 * Used to keep destructive/global canvas shortcuts (Delete, Backspace, arrows, copy/paste) from hijacking sliders or switches.
 */
export function isFormControl(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName))
}

/** Where typed keys go to what has the focus, not to the canvas's keys: text being written and the canvas's own controls. A plain button
 *  isn't: Space still pans over one, as the pan's press takes the focus to the canvas. */
const KEY_HOST = "[contenteditable]:not([contenteditable=false]), .canvas-control"
export const takesKeys = (target: EventTarget | null) =>
  isFormControl(target) || (target instanceof Element && Boolean(target.closest(KEY_HOST)))
