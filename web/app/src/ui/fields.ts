const FIELDS = "input:not([autocomplete]), textarea:not([autocomplete]), select:not([autocomplete])"

/** What's typed is the project's, not the browser's: every field that names no other kind gets `autocomplete="off"` as it's added. */
export function keepFieldsOut(page: HTMLElement) {
  const off = (within: ParentNode) => { for (const field of within.querySelectorAll(FIELDS)) field.setAttribute("autocomplete", "off") }
  off(page)
  new MutationObserver((changes) => {
    for (const { addedNodes } of changes) for (const node of addedNodes) if (node instanceof Element) off(node.matches(FIELDS) ? node.parentNode ?? node : node)
  }).observe(page, { childList: true, subtree: true })
}
