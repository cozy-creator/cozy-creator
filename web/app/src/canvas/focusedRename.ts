/** Relative route path for a focused asset (`assets/<encoded>`). */
export function focusedAssetPath(name: string): string {
  return `assets/${encodeURIComponent(name)}`
}

/** Plain F2 starts inline rename for the focused node. */
export function isFocusedRenameShortcut(event: { key: string; metaKey: boolean; ctrlKey: boolean; altKey: boolean; shiftKey: boolean; repeat?: boolean }): boolean {
  return event.key === "F2" && !event.metaKey && !event.ctrlKey && !event.altKey && !event.shiftKey && !event.repeat
}
