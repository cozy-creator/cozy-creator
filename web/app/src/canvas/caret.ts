/** Where a cursor is in words that hold names as chips, and what the words say. */

/** What the box says, as the file will hold it: plain text, `<name>` for each chip. */
export function read(box: HTMLElement): string {
  let text = ""
  const walk = (parent: globalThis.Node) => {
    for (const child of parent.childNodes) {
      if (child instanceof Text) text += child.data
      else if (child instanceof HTMLElement && child.dataset.mention) text += `<${child.dataset.mention}>`
      else if (child instanceof HTMLBRElement) text += child === box.lastChild ? "" : "\n"
      else walk(child)
    }
  }
  walk(box)
  return text
}

/** Plain-text length of a DOM node inside `box`, matching `read(box)`. */
export function nodeLength(node: globalThis.Node, box: HTMLElement): number {
  if (node instanceof Text) return node.data.length
  if (node instanceof HTMLElement && node.dataset.mention) return node.dataset.mention.length + 2
  if (node instanceof HTMLBRElement) return node === box.lastChild ? 0 : 1
  let total = 0
  for (const child of node.childNodes) total += nodeLength(child, box)
  return total
}

/** Plain-text character offset of `(target, targetOffset)` inside `box`, or null if outside. */
export function offsetIn(box: HTMLElement, target: globalThis.Node, targetOffset: number): number | null {
  if (target === box) {
    let total = 0
    for (let i = 0; i < targetOffset && i < box.childNodes.length; i++) total += nodeLength(box.childNodes[i], box)
    return total
  }
  if (!box.contains(target)) return null
  let total = 0
  let found = false
  const walk = (parent: globalThis.Node) => {
    for (const child of parent.childNodes) {
      if (found) return
      if (child === target) {
        if (child instanceof Text) total += Math.min(targetOffset, child.data.length)
        else if (child instanceof HTMLElement && child.dataset.mention) {
          if (targetOffset > 0) total += child.dataset.mention.length + 2
        } else {
          for (let i = 0; i < targetOffset && i < child.childNodes.length; i++) total += nodeLength(child.childNodes[i], box)
        }
        found = true
        return
      }
      if (child instanceof HTMLElement && child.dataset.mention) {
        if (child.contains(target)) {
          total += child.dataset.mention.length + 2
          found = true
          return
        }
        total += child.dataset.mention.length + 2
      } else if (child instanceof Text) {
        total += child.data.length
      } else if (child instanceof HTMLBRElement) {
        total += child === box.lastChild ? 0 : 1
      } else {
        walk(child)
      }
    }
  }
  walk(box)
  return found ? total : null
}

/** Current selection `(anchor, focus)` as plain-text offsets inside `box`, or null if selection is outside. */
export function selectionOffsets(box: HTMLElement): { anchor: number; focus: number } | null {
  const selection = document.getSelection()
  if (!selection?.rangeCount || !selection.anchorNode || !selection.focusNode) return null
  const anchor = offsetIn(box, selection.anchorNode, selection.anchorOffset)
  const focus = offsetIn(box, selection.focusNode, selection.focusOffset)
  return anchor !== null && focus !== null ? { anchor, focus } : null
}

/** A place in the words: a node, and an offset in it. */
export interface Place {
  node: globalThis.Node
  offset: number
}

/** The DOM place corresponding to plain-text `offset` in `box`: before a chip at its start, after it when past its start. */
export function placeAtOffset(box: HTMLElement, offset: number): Place {
  let left = Math.max(0, offset)
  const children = [...box.childNodes]
  for (let at = 0; at < children.length; at++) {
    const child = children[at]
    if (child instanceof Text) {
      if (left <= child.data.length) return { node: child, offset: left }
      left -= child.data.length
    } else if (child instanceof HTMLElement && child.dataset.mention) {
      if (left === 0) return { node: box, offset: at }
      const length = child.dataset.mention.length + 2
      if (left <= length) return { node: box, offset: at + 1 }
      left -= length
    } else if (child instanceof HTMLBRElement) {
      if (left === 0) return { node: box, offset: at }
      const length = child === box.lastChild ? 0 : 1
      if (left <= length) return { node: box, offset: at + 1 }
      left -= length
    } else {
      const length = nodeLength(child, box)
      if (left <= length) return { node: box, offset: left === 0 ? at : at + 1 }
      left -= length
    }
  }
  return { node: box, offset: children.length }
}

/** Sets selection inside `box` to plain-text offsets `[anchor, focus]`. */
export function selectOffsets(box: HTMLElement, anchor: number, focus = anchor) {
  const selection = document.getSelection()
  if (!selection) return
  const start = placeAtOffset(box, anchor)
  if (anchor === focus) {
    selection.collapse(start.node, start.offset)
  } else {
    const end = placeAtOffset(box, focus)
    selection.setBaseAndExtent(start.node, start.offset, end.node, end.offset)
  }
}
