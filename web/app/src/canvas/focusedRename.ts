import { asName, freeName } from "./names"

/** Relative route path for a focused asset (`assets/<encoded>`). */
export function focusedAssetPath(name: string): string {
  return `assets/${encodeURIComponent(name)}`
}

/** Resolve what a focused-node rename commits to using the canvas's exact naming rules. */
export function resolveFocusedRename(currentName: string, draft: string, taken: Iterable<string>): { nextName: string; changed: boolean } {
  const cleaned = asName(draft)
  const nextName = cleaned ? freeName(cleaned, taken) : currentName
  return { nextName, changed: nextName !== currentName }
}

/** Whether a click on Focus's backdrop should close Focus. Clicking away from an active name edit commits the rename instead of closing Focus. */
export function shouldCloseFocusOnBackdropClick(wasEditingName: boolean, clickedOwn: boolean, beganOutsideOwn: boolean): boolean {
  return !wasEditingName && !clickedOwn && beganOutsideOwn
}

/** Plain F2 starts inline rename for the focused node. */
export function isFocusedRenameShortcut(event: { key: string; metaKey: boolean; ctrlKey: boolean; altKey: boolean; shiftKey: boolean; repeat?: boolean }): boolean {
  return event.key === "F2" && !event.metaKey && !event.ctrlKey && !event.altKey && !event.shiftKey && !event.repeat
}
