/** Relative route path for a focused node. By its id, never its name: the browser keeps addresses in its history. */
export function focusedAssetPath(id: string): string {
  return `nodes/${encodeURIComponent(id)}`
}

/** Plain F2 starts inline rename for the focused node. */
export function isFocusedRenameShortcut(event: { key: string; metaKey: boolean; ctrlKey: boolean; altKey: boolean; shiftKey: boolean; repeat?: boolean }): boolean {
  return event.key === "F2" && !event.metaKey && !event.ctrlKey && !event.altKey && !event.shiftKey && !event.repeat
}
