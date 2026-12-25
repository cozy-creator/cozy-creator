import { type ClipboardEvent, type KeyboardEvent, type MouseEvent, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { createPortal } from "react-dom"
import type { ToolField, Unused } from "../api/calcifer"
import { say } from "../ui/notes"
import { useSignal } from "../ui/signal"
import type { CanvasStore } from "./CanvasStore"
import { characterOf, resolveLook } from "./character/model"
import { LET_GO, type LetGo } from "./carry"
import { ClipRange } from "./ClipRange"
import { useCanvasStore, useElement } from "./context"
import { clampedSelectionPoint, dragScrollVelocity, findScrollContainer, wheelDeltaPx } from "./dragSelectScroll"
import { Thumb } from "./Media"
import { nameKey } from "./names"
import { angleOf, baseOf, degrees, FPS, framesIn, isEditMention, mentionRoleOf, normalizeAngleMention, rangeOf, ranged, rawBaseOf, retext, slotFieldKey, stripRolePrefix, timecode } from "./ranges"
import { chipWords, isEditPlate, mentionsIn, slotDisplayLabel, slotFieldFor, withMentions } from "./text"
import { paintTriggers, takesWords, typedIn, unpaint, useTriggers } from "./triggers"
import { UNSUPPORTED, UnsupportedNote, usable } from "./Unsupported"
import { isSelf, mentionFrom, NO_BARE_SELF } from "./versions"

/** A character span `[start, end)` in what the box says as plain text (`read(box)`). */
interface TextSpan {
  start: number
  end: number
}

const sameSpan = (a: TextSpan | null, b: TextSpan | null) => (a === null && b === null) || (a !== null && b !== null && a.start === b.start && a.end === b.end)

interface Snapshot {
  text: string
  open: TextSpan | null
  anchor: number
  focus: number
}

type EditKind = "insert" | "delete" | "other"

interface HistoryState {
  entries: Snapshot[]
  index: number
  lastEditAt: number
  lastEditKind: EditKind | null
}

const COALESCE_MS = 800
const MAX_HISTORY = 200

/** What a chip says: its name in its brackets, a range of a video as timecode, and an orbit's angle in degrees. */
function chipSaid(store: CanvasStore, name: string, asset: string): string {
  const toolFields = store.toolFieldsOf(asset)
  const angled = angleOf(name)
  if (angled) return `${chipWords(angled.base, toolFields)} ${degrees(angled)}`
  const range = rangeOf(name)
  if (!range) return chipWords(name, toolFields)
  const file = store.fileOf(name, asset)
  const fps = file?.fps ?? FPS
  return `${chipWords(range.base, toolFields)} ${timecode(range.from, fps)}–${timecode(range.to ?? framesIn(file?.duration_ms, fps), fps)}`
}

/** Why its tool can't use `name` in this text, as Calcifer found it (cl-944), or null. */
const leftOut = (unused: Unused[], name: string): string | null => unused.find((one) => one.mention === name)?.why ?? null

/** A name as a chip: one gone is struck through, saying whether it was deleted, and so is one its tool can't use here, `unused`, saying why. */
function chip(name: string, words: string, missing: boolean, unused: string | null, deleted = false): HTMLElement {
  const el = document.createElement("span")
  const role = mentionRoleOf(name)
  const roleClass = role.kind === "edit" ? " edit" : role.kind === "slot" ? " slot" : ""
  el.className = missing ? `chip${roleClass} missing` : unused ? `chip${roleClass} ${UNSUPPORTED}` : `chip${roleClass}`
  el.contentEditable = "false"
  el.dataset.mention = name
  if (role.kind === "slot") el.dataset.slot = role.key
  el.textContent = words
  const gone = isSelf(name) ? NO_BARE_SELF : deleted ? `${baseOf(name)} was deleted` : `${baseOf(name)} is no longer here`
  el.title = missing ? gone : (unused ?? name)
  return el
}

/** A mention's chip, as loading, typing and pasting all make it: one gone, or one its tool can't use here, struck through; none for a name this
 *  project doesn't know, which stays words. */
function chipFor(store: CanvasStore, name: string, asset: string, missing: string[], unused: Unused[]): HTMLElement | null {
  const said = store.mentionOf(name, asset)
  // A deleted box's name is struck at once, as Calcifer will say it (cl-919).
  const deleted = !said && store.deletedName(name)
  if (missing.includes(name) || said?.gone || deleted || (isSelf(name) && !said)) return chip(name, chipSaid(store, name, asset), true, null, deleted)
  return said ? chip(name, chipSaid(store, name, asset), false, leftOut(unused, name)) : null
}

/** Text as the box shows it: each `<name>` its chip (except one opened for editing in `open`), the rest words. */
function nodesOf(
  store: CanvasStore,
  text: string,
  asset: string,
  missing: string[],
  unused: Unused[],
  literal: boolean,
  open: TextSpan | null = null,
): (HTMLElement | Text)[] {
  if (literal) return text ? [document.createTextNode(text)] : []
  const nodes: (HTMLElement | Text)[] = []
  const pushText = (chunk: string) => {
    if (!chunk) return
    const prev = nodes[nodes.length - 1]
    if (prev instanceof Text) prev.data += chunk
    else nodes.push(document.createTextNode(chunk))
  }
  let pos = 0
  for (const part of withMentions(text)) {
    const end = pos + part.text.length
    const isOpen = open !== null && open.start < open.end && pos < open.end && end > open.start
    if (!part.mention || isOpen) {
      pushText(part.text)
    } else {
      const normalized = normalizeAngleMention(part.text.slice(1, -1))
      const made = chipFor(store, normalized, asset, missing, unused)
      if (made) nodes.push(made)
      else pushText(part.text)
    }
    pos = end
  }
  return nodes
}

/** Plain-text length of a DOM node inside `box`, matching `read(box)`. */
function nodeLength(node: globalThis.Node, box: HTMLElement): number {
  if (node instanceof Text) return node.data.length
  if (node instanceof HTMLElement && node.dataset.mention) return node.dataset.mention.length + 2
  if (node instanceof HTMLBRElement) return node === box.lastChild ? 0 : 1
  let total = 0
  for (const child of node.childNodes) total += nodeLength(child, box)
  return total
}

/** Plain-text character offset of `(target, targetOffset)` inside `box`, or null if outside. */
function offsetIn(box: HTMLElement, target: globalThis.Node, targetOffset: number): number | null {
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

/** Where the caret is in what `box` says, counted as the file holds it, or null when it isn't in it. */
function caretIn(box: HTMLElement): number | null {
  const selection = document.getSelection()
  if (!selection?.rangeCount || !selection.anchorNode || !box.contains(selection.anchorNode)) return null
  return offsetIn(box, selection.anchorNode, selection.anchorOffset)
}

/** Current selection `(anchor, focus)` as plain-text offsets inside `box`, or null if selection is outside. */
function selectionOffsets(box: HTMLElement): { anchor: number; focus: number } | null {
  const selection = document.getSelection()
  if (!selection?.rangeCount || !selection.anchorNode || !selection.focusNode) return null
  const anchor = offsetIn(box, selection.anchorNode, selection.anchorOffset)
  const focus = offsetIn(box, selection.focusNode, selection.focusOffset)
  return anchor !== null && focus !== null ? { anchor, focus } : null
}

/** The caret at the end of `el`'s words. Where a browser puts no selection (WebKit, in what isn't shown yet: Focus while it enters), there's
 *  none and nothing throws; Focus puts the caret there once it's shown (cl-973). */
export function caretToEnd(el: HTMLElement) {
  const selection = document.getSelection()
  if (!selection) return
  const end = document.createRange()
  end.selectNodeContents(el)
  end.collapse(false)
  selection.removeAllRanges()
  selection.addRange(end)
}

/** A place in the words: a node, and an offset in it. */
interface Place {
  node: globalThis.Node
  offset: number
}

/** The DOM place corresponding to plain-text `offset` in `box`: before a chip at its start, after it when past its start. */
function placeAtOffset(box: HTMLElement, offset: number): Place {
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
function selectOffsets(box: HTMLElement, anchor: number, focus = anchor) {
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

/** The caret `offset` into what `box` says: in words where it falls in them, before a chip at its start, else just after it. */
function caretAt(box: HTMLElement, offset: number) {
  selectOffsets(box, offset, offset)
}

/** The chip starting at plain-text `offset` in `box`, or null. */
function chipAtOffset(box: HTMLElement, offset: number): HTMLElement | null {
  let pos = 0
  const walk = (parent: globalThis.Node): HTMLElement | null => {
    for (const child of parent.childNodes) {
      if (child instanceof HTMLElement && child.dataset.mention) {
        if (pos === offset) return child
        pos += child.dataset.mention.length + 2
      } else if (child instanceof Text) {
        pos += child.data.length
      } else if (child instanceof HTMLBRElement) {
        pos += child === box.lastChild ? 0 : 1
      } else {
        const found = walk(child)
        if (found) return found
      }
    }
    return null
  }
  return walk(box)
}

/** The closed chip immediately to the `dir` of a collapsed selection inside `box`, or null. */
function adjacentChip(box: HTMLElement, selection: Selection, dir: "left" | "right"): HTMLElement | null {
  if (!selection.isCollapsed || !selection.rangeCount || !selection.anchorNode || !box.contains(selection.anchorNode)) return null
  const node = selection.anchorNode
  const offset = selection.anchorOffset

  const stepFrom = (current: globalThis.Node): globalThis.Node | null => {
    let cursor: globalThis.Node | null = current
    while (cursor && cursor !== box) {
      let sibling: globalThis.Node | null = dir === "right" ? cursor.nextSibling : cursor.previousSibling
      while (sibling) {
        if (sibling instanceof Text && sibling.data.length === 0) {
          sibling = dir === "right" ? sibling.nextSibling : sibling.previousSibling
          continue
        }
        return sibling
      }
      cursor = cursor.parentNode
    }
    return null
  }

  let candidate: globalThis.Node | null = null
  if (node instanceof Text) {
    if (dir === "right" && offset < node.data.length) return null
    if (dir === "left" && offset > 0) return null
    candidate = stepFrom(node)
  } else if (node instanceof Element) {
    const children = node.childNodes
    if (dir === "right") {
      for (let i = offset; i < children.length; i++) {
        const child = children[i]
        if (child instanceof Text && child.data.length === 0) continue
        candidate = child
        break
      }
    } else {
      for (let i = offset - 1; i >= 0; i--) {
        const child = children[i]
        if (child instanceof Text && child.data.length === 0) continue
        candidate = child
        break
      }
    }
    if (!candidate) candidate = stepFrom(node)
  }

  return candidate instanceof HTMLElement && candidate.dataset.mention ? candidate : null
}

/** The interior caret bounds `[min, max]` of an open mention span: inside `<` and `>` when those brackets are present. */
function openBounds(text: string, range: TextSpan): [number, number] {
  const min = range.start < range.end && text[range.start] === "<" ? range.start + 1 : range.start
  const max = range.start < range.end && text[range.end - 1] === ">" ? range.end - 1 : range.end
  return [Math.min(min, max), Math.max(min, max)]
}

/** Minimal changed slice `[start, fromEnd)` -> `[start, toEnd)` between `from` and `to`. */
function diffBounds(from: string, to: string): { start: number; fromEnd: number; toEnd: number } {
  let prefix = 0
  const maxPrefix = Math.min(from.length, to.length)
  while (prefix < maxPrefix && from[prefix] === to[prefix]) prefix++
  let suffix = 0
  const maxSuffix = Math.min(from.length - prefix, to.length - prefix)
  while (suffix < maxSuffix && from[from.length - 1 - suffix] === to[to.length - 1 - suffix]) suffix++
  return { start: prefix, fromEnd: from.length - suffix, toEnd: to.length - suffix }
}

/** Updates an open mention span after an edit from `prevText` to `nextText`. */
function adjustOpenRange(prevText: string, nextText: string, open: TextSpan | null): TextSpan | null {
  if (!open) return null
  if (prevText === nextText) return open
  const { start, fromEnd, toEnd } = diffBounds(prevText, nextText)
  const delta = nextText.length - prevText.length
  if (fromEnd < open.start) return { start: open.start + delta, end: open.end + delta }
  if (start > open.end) return open
  if (start === open.end && fromEnd === open.end && delta > 0) {
    const inserted = nextText.slice(start, toEnd)
    if (prevText[open.end - 1] !== ">" && /^\s/.test(inserted)) return open
  }
  if (start >= open.start && fromEnd <= open.end) {
    const nextEnd = open.end + delta
    return nextEnd > open.start ? { start: open.start, end: nextEnd } : null
  }
  return null
}

// Highlight for a mention chip opened for in-place editing (cl-1389): plain text nodes with no wrapper span, so editing never fights the browser.
const openHighlights = new Map<HTMLElement, Range>()
const EDIT_HIGHLIGHT = "mention-editing"

function repaintOpen() {
  const highlights = (globalThis.CSS as { highlights?: Map<string, unknown> } | undefined)?.highlights
  const Made = (globalThis as { Highlight?: new (...ranges: Range[]) => unknown }).Highlight
  if (!highlights || !Made) return
  const all = [...openHighlights.values()]
  if (all.length) highlights.set(EDIT_HIGHLIGHT, new Made(...all))
  else highlights.delete(EDIT_HIGHLIGHT)
}

function paintOpen(el: HTMLElement, span: TextSpan | null) {
  if (!span || span.start >= span.end) {
    if (openHighlights.delete(el)) repaintOpen()
    return
  }
  const len = read(el).length
  const s = Math.max(0, Math.min(span.start, len))
  const e = Math.max(s, Math.min(span.end, len))
  if (s >= e) {
    if (openHighlights.delete(el)) repaintOpen()
    return
  }
  const start = placeAtOffset(el, s)
  const end = placeAtOffset(el, e)
  const range = document.createRange()
  range.setStart(start.node, start.offset)
  range.setEnd(end.node, end.offset)
  openHighlights.set(el, range)
  repaintOpen()
}

/** The caret's place under the point, as the browser finds it. */
function caretFromPoint(x: number, y: number): Place | null {
  const found = document as Document & {
    caretPositionFromPoint?: (x: number, y: number) => { offsetNode: globalThis.Node; offset: number } | null
    caretRangeFromPoint?: (x: number, y: number) => Range | null
  }
  const position = found.caretPositionFromPoint?.(x, y)
  if (position) return { node: position.offsetNode, offset: position.offset }
  const range = found.caretRangeFromPoint?.(x, y)
  return range ? { node: range.startContainer, offset: range.startOffset } : null
}

/** Caret offset inside `<mention>` corresponding to a click at `(clientX, clientY)` on `chipEl`, clamped inside the brackets. */
function clickOffsetInChip(chipEl: HTMLElement, clientX: number, clientY: number): number {
  const mention = chipEl.dataset.mention ?? ""
  const raw = `<${mention}>`
  const shown = chipEl.textContent ?? ""
  const maxInner = Math.max(1, raw.length - 1)
  const rect = chipEl.getBoundingClientRect()
  if (clientX === 0 && clientY === 0 && (rect.left > 0 || rect.top > 0)) return maxInner
  const hit = caretFromPoint(clientX, clientY)
  if (hit && chipEl.contains(hit.node) && shown.length > 0) {
    let charIndex: number
    if (hit.node instanceof Text) {
      charIndex = hit.offset
      for (let prev = hit.node.previousSibling; prev; prev = prev.previousSibling) {
        charIndex += (prev.textContent ?? "").length
      }
    } else {
      charIndex = hit.offset > 0 ? shown.length : 0
    }
    if (shown.toLowerCase() === raw.toLowerCase()) {
      return Math.max(1, Math.min(maxInner, charIndex))
    }
    const ratio = Math.max(0, Math.min(1, charIndex / shown.length))
    return Math.max(1, Math.min(maxInner, Math.round(1 + ratio * Math.max(0, raw.length - 2))))
  }
  const rects = [...chipEl.getClientRects()]
  const totalWidth = rects.reduce((sum, r) => sum + r.width, 0)
  if (totalWidth > 0) {
    let covered = 0
    for (const r of rects) {
      if (clientY >= r.top && clientY <= r.bottom) {
        const within = Math.max(0, Math.min(r.width, clientX - r.left))
        const ratio = Math.max(0, Math.min(1, (covered + within) / totalWidth))
        return Math.max(1, Math.min(maxInner, Math.round(1 + ratio * Math.max(0, raw.length - 2))))
      }
      covered += r.width
    }
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)))
    return Math.max(1, Math.min(maxInner, Math.round(1 + ratio * Math.max(0, raw.length - 2))))
  }
  return maxInner
}

function rangeFromPoint(x: number, y: number): Range | null {
  const at = caretFromPoint(x, y)
  if (!at) return null
  const range = document.createRange()
  range.setStart(at.node, at.offset)
  range.collapse(true)
  return range
}

/** Where in `box`'s words the point is: there, else, off them, their nearer end; on a name, just after it. */
function placeIn(box: HTMLElement, x: number, y: number): Place {
  const rect = box.getBoundingClientRect()
  const [start, end] = [{ node: box, offset: 0 }, { node: box, offset: box.childNodes.length }]
  if (y > rect.bottom || (y >= rect.top && x > rect.right)) return end
  if (y < rect.top || x < rect.left) return start
  // In its padding, above its first line or below its last, a point is taken on that line, as a browser's own selection takes it: asked
  // there, the browser answered the words' start for every point, and a drag along the top of a box selected nothing (cl-1051).
  const words = document.createRange()
  words.selectNodeContents(box)
  const lines = words.getBoundingClientRect()
  if (lines.height && y > lines.bottom) return end
  const at = caretFromPoint(x, lines.height ? Math.max(lines.top + 1, y) : y)
  if (!at || !box.contains(at.node)) return end
  const name = (at.node instanceof Element ? at.node : at.node.parentElement)?.closest("[data-mention]")
  if (name?.parentNode && box.contains(name)) return { node: name.parentNode, offset: [...name.parentNode.childNodes].indexOf(name) + 1 }
  return at
}

/** Where `at`, in `from`, falls in `to`: moved by what changed before it, and to the end of what changed if it was in it. */
function carried(from: string, to: string, at: number): number {
  let prefix = 0
  while (prefix < from.length && prefix < to.length && from[prefix] === to[prefix]) prefix++
  let suffix = 0
  while (suffix < from.length - prefix && suffix < to.length - prefix && from[from.length - 1 - suffix] === to[to.length - 1 - suffix]) suffix++
  if (at <= prefix) return at
  if (at >= from.length - suffix) return at + to.length - from.length
  return to.length - suffix
}

/** What the box says, as the file will hold it: plain text, `<name>` for each chip. */
function read(box: HTMLElement): string {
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

interface Menu {
  options: string[]
  chosen: number
  x: number
  y: number
  /** What it replaces, the `<` and what's typed after it (including trailing `>` when editing an open mention). */
  range: Range
}

/** Hand-typed aliases can bypass the menu. Let Calcifer decide the final binding. */
function targetWarning(store: CanvasStore, asset: string, text: string): string | undefined {
  const fields = store.toolFieldsOf(asset)
  const plate = fields.find(isEditPlate)
  const targets = store.slotTargetsOf(asset)
  const keyOf = (mention: string) => {
    const raw = stripRolePrefix(normalizeAngleMention(mention))
    const file = store.fileOf(mention, asset)
    return file ? file.sha256 + raw.slice(rawBaseOf(raw).length) : nameKey(raw)
  }
  let edit: string | undefined
  const selections = new Map<string, string>()
  for (const mention of mentionsIn(text)) {
    const role = mentionRoleOf(mention)
    const face = role.kind === "slot" && role.key === "face" && !slotFieldFor(fields, "face")
    if (face || role.kind === "reference") {
      const said = store.mentionOf(mention, asset)
      const character = said && characterOf(store.valueOf(said.name, "character"))
      if (face && !character) return "Use Face with a Character that has a prepared Look."
      if (said && character) {
        const look = said.look ? resolveLook(character, said.look) : character.looks[0]
        if (!look?.approved || said.number !== undefined || rangeOf(mention) || angleOf(mention)) return "Choose a prepared Look by name."
        const selected = (face ? "face:" : "full:") + look.id
        const previous = selections.get(said.name)
        if (previous && previous !== selected) return "Choose one Look and use either Face or full references for " + said.name + "."
        selections.set(said.name, selected)
        continue
      }
    }
    if (role.kind === "edit") {
      if (edit && keyOf(edit) !== keyOf(mention)) return "Use one Edit target."
      edit = mention
    }
    const slot = role.kind === "edit" ? plate : role.kind === "slot" ? slotFieldFor(fields, role.key) : undefined
    if (!slot || slot.multiple) continue
    const kind = store.kindOf(mention, asset)
    const label = slotDisplayLabel(slot.field, fields)
    if (kind && slot.accept && slot.accept !== "file" && slot.accept !== kind) {
      return `${label} requires ${slot.accept === "video" ? "a video" : "an " + slot.accept}.`
    }
    const key = slotFieldKey(slot.field)
    const bound = targets.get(key)
    if (bound && keyOf(bound) !== keyOf(mention)) return `Choose one ${label} target. Remove the other selection or use the same take and range.`
    targets.set(key, mention)
  }
}

/**
 * Text with each `<name>` shown as a chip, and the file still holding plain text. Built with the DOM's text calls, so what anyone wrote
 * is never HTML. A chip means a name of this project, or a missing one when Calcifer says so; anything else in `<>` stays words.
 */
export function MentionText({
  asset,
  place,
  field,
  value,
  label,
  placeholder,
  missing,
  focus,
  thumbs = true,
  literal = false,
  enterSubmits = false,
  onDraft,
  onSave,
  onBlur,
  onSubmit,
  onCompositionChange,
}: {
  asset: string
  place: string
  /** The tool's field it is: `<` offers only what that can use. None: a Text box's words, which take anything. */
  field?: ToolField
  value: string
  label: string
  /** What it reads when it's empty, its label if nothing else. */
  placeholder?: string
  missing: string[]
  focus?: boolean
  /** The pictures it mentions, small, under it: none where they're behind it. A video's range is under it either way. */
  thumbs?: boolean
  /** Enhanced words can include native model labels such as `<image1>`. Edit these as text. */
  literal?: boolean
  /** Enter submits, and Shift+Enter is a new line: a chat's message. */
  enterSubmits?: boolean
  onDraft: (text: string) => void
  onSave: () => void
  onBlur?: () => void
  onSubmit?: () => void
  onCompositionChange?: (composing: boolean) => void
}) {
  const store = useCanvasStore()
  const box = useRef<HTMLDivElement>(null)
  const caret = useRef<Range | null>(null)
  const menuEl = useRef<HTMLUListElement>(null)
  const endDrag = useRef<(() => void) | null>(null)
  const openRangeRef = useRef<TextSpan | null>(null)
  const lastTextRef = useRef(value)
  const lastSelectionRef = useRef<{ anchor: number; focus: number } | null>(null)
  const composingRef = useRef(false)
  const scopeRef = useRef(`${asset}\u0000${place}\u0000${literal}`)
  const historyRef = useRef<HistoryState>({ entries: [], index: -1, lastEditAt: 0, lastEditKind: null })
  const [menu, setMenu] = useState<Menu | null>(null)
  const names = useSignal(store.names)
  // What its tool can't use here, as Calcifer said it: struck through, never sent.
  const told = useElement(asset)?.asset?.unused
  const unused = useMemo(() => (told ?? []).filter((one) => one.at === place), [told, place])
  const warning = !literal && field?.type === "prompt" && value.includes("<") && targetWarning(store, asset, value)
  // Its box's LoRAs' trigger words, drawn where it says them, typed or appended (cl-968).
  const triggers = useTriggers(store, asset)
  const triggerKey = triggers.join("\u0000")
  const paint = useCallback(() => { if (box.current) paintTriggers(box.current, triggerKey ? triggerKey.split("\u0000") : []) }, [triggerKey])

  const recordHistory = useCallback(
    (
      kind: EditKind,
      text: string,
      open: TextSpan | null,
      anchor: number,
      focus: number,
      prevSelection?: { anchor: number; focus: number } | null,
    ) => {
      const history = historyRef.current
      const now = Date.now()
      const clonedOpen = open ? { ...open } : null
      if (!history.entries.length) {
        history.entries = [{ text, open: clonedOpen, anchor, focus }]
        history.index = 0
        history.lastEditAt = now
        history.lastEditKind = kind
        return
      }
      const current = history.entries[history.index]
      if (current.text === text && sameSpan(current.open, clonedOpen)) {
        current.anchor = anchor
        current.focus = focus
        return
      }
      const canCoalesce =
        (kind === "insert" || kind === "delete") &&
        history.lastEditKind === kind &&
        history.index === history.entries.length - 1 &&
        now - history.lastEditAt < COALESCE_MS &&
        (current.open !== null) === (clonedOpen !== null) &&
        Math.abs(text.length - current.text.length) === 1 &&
        anchor === focus &&
        Math.abs(anchor - current.anchor) <= 1
      if (canCoalesce) {
        current.text = text
        current.open = clonedOpen
        current.anchor = anchor
        current.focus = focus
        history.lastEditAt = now
        return
      }
      if (prevSelection) {
        current.anchor = Math.max(0, Math.min(prevSelection.anchor, current.text.length))
        current.focus = Math.max(0, Math.min(prevSelection.focus, current.text.length))
      }
      history.entries.length = history.index + 1
      history.entries.push({ text, open: clonedOpen, anchor, focus })
      if (history.entries.length > MAX_HISTORY) history.entries.shift()
      history.index = history.entries.length - 1
      history.lastEditAt = now
      history.lastEditKind = kind
    },
    [],
  )

  // While it's being typed in, what it holds is what's typed. Left alone it shows names as they now stand, painted only if that differs,
  // so its caret survives a blur and a drop can still land there.
  // biome-ignore lint/correctness/useExhaustiveDependencies: names tells it a chip may have come or gone
  useLayoutEffect(() => {
    const el = box.current
    if (!el) return
    const scope = `${asset}\u0000${place}\u0000${literal}`
    if (scopeRef.current !== scope) {
      scopeRef.current = scope
      openRangeRef.current = null
      paintOpen(el, null)
      historyRef.current = { entries: [], index: -1, lastEditAt: 0, lastEditKind: null }
    }
    // What ends a text is its file's to say: what's typed, and the caret in it, stand. Only its marks follow what's now known (a box made, a
    // name Calcifer says is nothing), as they would loaded.
    const focused = document.activeElement === el
    const current = read(el)
    const typing = focused && current.trimEnd() === value.trimEnd()
    const activeOpen = typing ? openRangeRef.current : null
    if (!typing && openRangeRef.current) {
      openRangeRef.current = null
      paintOpen(el, null)
    }
    const nodes = nodesOf(store, typing ? current : value, asset, missing, unused, literal, activeOpen)
    const mark = (node: globalThis.Node) => (node instanceof HTMLElement ? `\u0000${node.className}:${node.dataset.mention}:${node.textContent}:${node.title}\u0000` : node.textContent)
    const trimmed = (said: string) => said.replace(/\s+$/, "")
    // Typed, only its chips count: the line breaks a browser keeps as it types are its own.
    const shown = typing ? [...el.querySelectorAll("[data-mention]")] : [...el.childNodes]
    const wanted = typing ? nodes.filter((node) => node instanceof HTMLElement) : nodes
    if (trimmed(shown.map(mark).join("")) === trimmed(wanted.map(mark).join(""))) {
      const history = historyRef.current
      if (!history.entries.length) {
        const seed = typing ? current : value
        history.entries = [{ text: seed, open: activeOpen ? { ...activeOpen } : null, anchor: seed.length, focus: seed.length }]
        history.index = 0
        history.lastEditKind = null
      }
      lastTextRef.current = current
      return
    }
    // Typed in, and what it says moved under the caret (another's words merged in): the caret stays where it was in the words.
    const said = focused ? current : null
    const at = said === null ? null : caretIn(el)
    el.replaceChildren(...nodes)
    const after = read(el)
    lastTextRef.current = after
    paintOpen(el, activeOpen)
    if (!typing) {
      const history = historyRef.current
      const curEntry = history.entries[history.index]
      if (!curEntry || curEntry.text.trimEnd() !== after.trimEnd()) {
        const nextAt = at !== null && said !== null ? carried(said, value, at) : after.length
        history.entries = [{ text: after, open: null, anchor: nextAt, focus: nextAt }]
        history.index = 0
        history.lastEditKind = null
      }
    }
    if (at !== null && said !== null) {
      const targetAt = typing ? at : carried(said, value, at)
      caretAt(el, targetAt)
      const selection = document.getSelection()
      caret.current = selection?.rangeCount ? selection.getRangeAt(0).cloneRange() : null
      lastSelectionRef.current = { anchor: targetAt, focus: targetAt }
      return
    }
    // What it pointed into is gone: a name dropped now goes at the end.
    caret.current = null
  }, [value, missing, store, names, asset, place, unused, literal])

  // biome-ignore lint/correctness/useExhaustiveDependencies: what it says, painted again whenever it's shown anew
  useLayoutEffect(() => paint(), [paint, value, names, missing])
  useEffect(() => {
    const el = box.current
    return () => {
      if (el) {
        unpaint(el)
        paintOpen(el, null)
      }
    }
  }, [])

  const emit = useCallback(() => {
    const el = box.current
    if (!el) return
    const text = read(el)
    // Chromium leaves a trailing `<br>` after clearing multi-line contentEditable text, hiding `:empty::before` placeholders.
    if (!text && el.childNodes.length) el.replaceChildren()
    onDraft(text)
  }, [onDraft])

  const applySnapshot = useCallback(
    (snap: Snapshot) => {
      const el = box.current
      if (!el) return
      setMenu(null)
      const nextOpen = snap.open ? { ...snap.open } : null
      openRangeRef.current = nextOpen
      const nodes = nodesOf(store, snap.text, asset, missing, unused, literal, nextOpen)
      el.replaceChildren(...nodes)
      const actualText = read(el)
      lastTextRef.current = actualText
      paintOpen(el, nextOpen)
      if (document.activeElement === el) {
        const anchor = Math.max(0, Math.min(snap.anchor, actualText.length))
        const focusOffset = Math.max(0, Math.min(snap.focus, actualText.length))
        selectOffsets(el, anchor, focusOffset)
        const selection = document.getSelection()
        caret.current = selection?.rangeCount ? selection.getRangeAt(0).cloneRange() : null
        lastSelectionRef.current = { anchor, focus: focusOffset }
      } else {
        caret.current = null
      }
      emit()
      paint()
    },
    [asset, emit, literal, missing, paint, store, unused],
  )

  const undo = useCallback(() => {
    const history = historyRef.current
    if (history.index <= 0) return
    history.index -= 1
    history.lastEditKind = null
    applySnapshot(history.entries[history.index])
  }, [applySnapshot])

  const redo = useCallback(() => {
    const history = historyRef.current
    if (history.index < 0 || history.index >= history.entries.length - 1) return
    history.index += 1
    history.lastEditKind = null
    applySnapshot(history.entries[history.index])
  }, [applySnapshot])

  /** Closes the currently open mention, re-parsing it via `chipFor`. Pass `null` on blur to avoid restoring selection. */
  const closeOpenMention = useCallback(
    (targetCaret: number | null): number => {
      const el = box.current
      const open = openRangeRef.current
      if (!el || !open) return targetCaret ?? 0
      const beforeText = read(el)
      const editedSlice = beforeText.slice(open.start, open.end)
      for (const name of mentionsIn(editedSlice)) {
        const normalized = normalizeAngleMention(name)
        if (isSelf(normalized) && !store.nameOf(normalized)) say(NO_BARE_SELF)
      }
      openRangeRef.current = null
      paintOpen(el, null)
      setMenu(null)
      const nodes = nodesOf(store, beforeText, asset, missing, unused, literal, null)
      el.replaceChildren(...nodes)
      const afterText = read(el)
      lastTextRef.current = afterText
      const fallbackCaret = carried(beforeText, afterText, open.end)
      const nextCaret = targetCaret === null ? fallbackCaret : carried(beforeText, afterText, targetCaret)
      if (targetCaret !== null && document.activeElement === el) {
        selectOffsets(el, nextCaret, nextCaret)
        const selection = document.getSelection()
        caret.current = selection?.rangeCount ? selection.getRangeAt(0).cloneRange() : null
        lastSelectionRef.current = { anchor: nextCaret, focus: nextCaret }
      } else {
        caret.current = null
      }
      recordHistory("other", afterText, null, nextCaret, nextCaret)
      emit()
      paint()
      return nextCaret
    },
    [asset, emit, literal, missing, paint, recordHistory, store, unused],
  )

  /** Opens a closed chip as its exact raw `<mention>` text with the caret at `innerOffset` inside the brackets. */
  const openChip = useCallback(
    (chipEl: HTMLElement, innerOffset: number): Place | null => {
      const el = box.current
      if (!el || literal || !el.contains(chipEl)) return null
      const mention = chipEl.dataset.mention
      if (!mention) return null
      const start = offsetIn(el, chipEl, 0)
      if (start === null) return null
      const prevSel = selectionOffsets(el) ?? lastSelectionRef.current
      const raw = `<${mention}>`
      const end = start + raw.length
      const clampedInner = Math.max(1, Math.min(Math.max(1, raw.length - 1), innerOffset))
      const caretOffset = start + clampedInner
      const history = historyRef.current
      if (!history.entries.length) {
        const currentText = read(el)
        const seedAt = prevSel?.anchor ?? end
        history.entries = [{ text: currentText, open: null, anchor: seedAt, focus: prevSel?.focus ?? seedAt }]
        history.index = 0
        history.lastEditKind = null
      }
      setMenu(null)
      chipEl.replaceWith(document.createTextNode(raw))
      el.normalize()
      const text = read(el)
      lastTextRef.current = text
      const nextOpen: TextSpan = { start, end }
      openRangeRef.current = nextOpen
      paintOpen(el, nextOpen)
      paint()
      const placed = placeAtOffset(el, caretOffset)
      const selection = document.getSelection()
      selection?.collapse(placed.node, placed.offset)
      caret.current = selection?.rangeCount ? selection.getRangeAt(0).cloneRange() : null
      lastSelectionRef.current = { anchor: caretOffset, focus: caretOffset }
      recordHistory("other", text, nextOpen, caretOffset, caretOffset, prevSel)
      return placed
    },
    [literal, paint, recordHistory],
  )

  // Intercept browser Edit -> Undo / Redo (`beforeinput` historyUndo / historyRedo) so all undo walks our stack cleanly.
  useEffect(() => {
    const el = box.current
    if (!el) return
    const onBeforeInput = (event: InputEvent) => {
      if (event.inputType === "historyUndo") {
        event.preventDefault()
        undo()
      } else if (event.inputType === "historyRedo") {
        event.preventDefault()
        redo()
      }
    }
    el.addEventListener("beforeinput", onBeforeInput)
    return () => el.removeEventListener("beforeinput", onBeforeInput)
  }, [undo, redo])

  /** Closes any open mention while re-anchoring a DOM Range `at` to the matching plain-text offset. */
  const closeAndReanchor = useCallback(
    (at: Range | null): Range | null => {
      const el = box.current
      if (!el || !openRangeRef.current) return at
      const savedOffset = at && el.contains(at.startContainer) ? offsetIn(el, at.startContainer, at.startOffset) : null
      const before = read(el)
      closeOpenMention(savedOffset)
      const after = read(el)
      if (savedOffset === null) return null
      const p = placeAtOffset(el, carried(before, after, savedOffset))
      const fresh = document.createRange()
      fresh.setStart(p.node, p.offset)
      fresh.collapse(true)
      return fresh
    },
    [closeOpenMention],
  )

  /** Words where `at` says, else at the end, spaced from what's beside them: a trigger clicked on its LoRA's row. */
  const insertWords = useCallback(
    (words: string, at: Range | null) => {
      const el = box.current
      if (!el) return
      const target = closeAndReanchor(at)
      const prevSel = selectionOffsets(el) ?? lastSelectionRef.current
      const inside = target && el.contains(target.startContainer)
      const before = inside ? (target.startContainer.textContent ?? "").slice(0, target.startOffset) : read(el)
      const after = inside ? (target.endContainer.textContent ?? "").slice(target.endOffset) : ""
      const node = document.createTextNode(`${before && !/\s$/.test(before) ? " " : ""}${words}${after && !/^\s/.test(after) ? " " : ""}`)
      if (inside && target) {
        target.deleteContents()
        target.insertNode(node)
      } else el.append(node)
      if (document.activeElement === el) document.getSelection()?.collapse(node, node.length)
      const nextText = read(el)
      lastTextRef.current = nextText
      const nextPos = caretIn(el) ?? nextText.length
      lastSelectionRef.current = { anchor: nextPos, focus: nextPos }
      recordHistory("other", nextText, null, nextPos, nextPos, prevSel)
      emit()
      paint()
      onSave()
    },
    [closeAndReanchor, emit, paint, onSave, recordHistory],
  )
  useEffect(() => takesWords(asset, place, (words) => insertWords(words, caret.current)), [asset, place, insertWords])

  const remember = useCallback(() => {
    const el = box.current
    const selection = document.getSelection()
    const at = selection?.anchorNode
    if (!el || !selection?.rangeCount || !at || !el.contains(at)) return
    // A caret in a name is in no text: a click on one, or End with one last, and what's typed would go nowhere. It goes just after.
    const name = selection.isCollapsed ? (at instanceof Element ? at : at.parentElement)?.closest("[data-mention]") : null
    if (name?.parentNode) return selection.collapse(name.parentNode, [...name.parentNode.childNodes].indexOf(name) + 1)
    if (openRangeRef.current && selection.isCollapsed && !endDrag.current && !composingRef.current) {
      const pos = offsetIn(el, at, selection.anchorOffset)
      const text = read(el)
      const [min, max] = openBounds(text, openRangeRef.current)
      if (pos !== null && (pos < min || pos > max)) {
        closeOpenMention(pos)
        return
      }
    }
    caret.current = selection.getRangeAt(0).cloneRange()
    const offsets = selectionOffsets(el)
    if (offsets) lastSelectionRef.current = offsets
  }, [closeOpenMention])

  /** A chip where `at` says, or else at the end, with a space after it to go on typing (unless `addSpace` is false). */
  const put = useCallback(
    (name: string, at: Range | null, addSpace = true) => {
      const el = box.current
      if (!el) return
      if (openRangeRef.current) {
        openRangeRef.current = null
        paintOpen(el, null)
      }
      const prevSel = selectionOffsets(el) ?? lastSelectionRef.current
      const made = chipFor(store, name, asset, missing, unused) ?? chip(name, chipSaid(store, name, asset), true, null)
      const after = addSpace ? document.createTextNode(" ") : null
      if (at && el.contains(at.startContainer)) {
        at.deleteContents()
        if (after) at.insertNode(after)
        at.insertNode(made)
      } else {
        if (el.textContent && !/\s$/.test(el.textContent)) el.append(" ")
        if (after) el.append(made, after)
        else el.append(made)
      }
      if (document.activeElement === el) {
        const selection = document.getSelection()
        if (after) selection?.collapse(after, 1)
        else if (made.parentNode) selection?.collapse(made.parentNode, [...made.parentNode.childNodes].indexOf(made) + 1)
        caret.current = selection?.rangeCount ? selection.getRangeAt(0).cloneRange() : null
      }
      const nextText = read(el)
      lastTextRef.current = nextText
      const nextPos = caretIn(el) ?? nextText.length
      lastSelectionRef.current = { anchor: nextPos, focus: nextPos }
      recordHistory("other", nextText, null, nextPos, nextPos, prevSel)
      emit()
      paint()
    },
    [emit, paint, store, asset, missing, unused, recordHistory],
  )

  /** Inserts a chip from an external drop/pick, closing any open mention cleanly first. */
  const putExternal = useCallback(
    (name: string, at: Range | null) => {
      put(name, closeAndReanchor(at))
    },
    [closeAndReanchor, put],
  )

  // A drop, or anything else asking this text to take a name, goes where its caret last was.
  useEffect(() => {
    if (!literal) return store.openCaret(asset, place, (name) => putExternal(name, caret.current))
  }, [store, asset, place, putExternal, literal])

  useEffect(() => {
    const el = box.current
    if (!el || literal) return
    store.dropTargets.set(el, {
      over: () => {},
      drop: (names) => {
        for (const name of names) if (name !== asset) putExternal(name, caret.current)
        onSave()
      },
    })
    return () => void store.dropTargets.delete(el)
  }, [store, asset, putExternal, onSave, literal])

  // A take carried out of a box and let go in this text: that version, where it was let go.
  useEffect(() => {
    const el = box.current
    if (!el || literal) return
    const heard = (event: Event) => {
      const { load, x, y } = (event as LetGo).detail
      if (!load.take?.from || !load.take.number) return
      event.stopPropagation()
      putExternal(mentionFrom(asset, load.take.from, load.take.number), rangeFromPoint(x, y) ?? caret.current)
      onSave()
    }
    el.addEventListener(LET_GO, heard)
    return () => el.removeEventListener(LET_GO, heard)
  }, [asset, putExternal, onSave, literal])

  useEffect(() => {
    if (!focus || !box.current) return
    box.current.focus({ preventScroll: true })
    // Typing goes on from what it says.
    caretToEnd(box.current)
  }, [focus])

  useEffect(() => {
    document.addEventListener("selectionchange", remember)
    return () => document.removeEventListener("selectionchange", remember)
  }, [remember])

  useEffect(() => () => endDrag.current?.(), [])

  useLayoutEffect(() => {
    const el = menuEl.current
    if (!menu || !el) return
    const rect = el.getBoundingClientRect()
    const x = Math.max(8, Math.min(menu.x, window.innerWidth - rect.width - 8))
    const y = Math.max(8, Math.min(menu.y, window.innerHeight - rect.height - 8))
    if (x !== menu.x || y !== menu.y) setMenu((now) => (now && now.x === menu.x && now.y === menu.y ? { ...now, x, y } : now))
  }, [menu])

  const startDrag = (el: HTMLElement, from: Place, startX: number, startY: number) => {
    endDrag.current?.()
    let scrollEl = findScrollContainer(el)
    let lastX = startX
    let lastY = startY
    let hasDragged = false
    let raf = 0
    let lastFrame = 0
    let carry = 0
    let active = true

    const resolveScrollEl = () => {
      if (scrollEl.scrollHeight <= scrollEl.clientHeight + 1) {
        const next = findScrollContainer(el)
        if (next !== scrollEl) {
          scrollEl.removeEventListener("scroll", onScroll)
          scrollEl = next
          scrollEl.addEventListener("scroll", onScroll)
        }
      }
      return scrollEl
    }

    const updateSelection = () => {
      if (!active || !el.isConnected) return
      const scroller = resolveScrollEl()
      const elRect = el.getBoundingClientRect()
      const scrollRect = scroller.getBoundingClientRect()
      const maxScroll = Math.max(0, scroller.scrollHeight - scroller.clientHeight)
      const point = clampedSelectionPoint(lastX, lastY, elRect, scrollRect, scroller.scrollTop, maxScroll)
      const to = placeIn(el, point.x, point.y)
      document.getSelection()?.setBaseAndExtent(from.node, from.offset, to.node, to.offset)
    }

    const stopLoop = () => {
      if (raf) {
        cancelAnimationFrame(raf)
        raf = 0
      }
      lastFrame = 0
      carry = 0
    }

    const tick = (now: number) => {
      raf = 0
      if (!active || !el.isConnected) return
      const scroller = resolveScrollEl()
      const maxScroll = Math.max(0, scroller.scrollHeight - scroller.clientHeight)
      if (maxScroll <= 0) {
        stopLoop()
        return
      }
      const rect = scroller.getBoundingClientRect()
      const velocity = dragScrollVelocity(lastY, rect.top, rect.bottom)
      if (velocity === 0) {
        stopLoop()
        return
      }
      const dt = lastFrame ? Math.min(0.05, Math.max(0, (now - lastFrame) / 1000)) : 1 / 60
      lastFrame = now
      carry += velocity * dt
      const step = Math.trunc(carry)
      if (step !== 0) {
        carry -= step
        const prev = scroller.scrollTop
        scroller.scrollTop = Math.max(0, Math.min(maxScroll, prev + step))
        if (scroller.scrollTop !== prev) {
          updateSelection()
        }
      }
      raf = requestAnimationFrame(tick)
    }

    const syncLoop = () => {
      const scroller = resolveScrollEl()
      if (scroller.scrollHeight <= scroller.clientHeight + 1) {
        stopLoop()
        return
      }
      const rect = scroller.getBoundingClientRect()
      const outside = lastY < rect.top || lastY > rect.bottom
      if (!hasDragged && !outside) {
        stopLoop()
        return
      }
      const velocity = dragScrollVelocity(lastY, rect.top, rect.bottom)
      if (velocity !== 0) {
        if (!raf) {
          lastFrame = 0
          raf = requestAnimationFrame(tick)
        }
      } else {
        stopLoop()
      }
    }

    const move = (moved: globalThis.MouseEvent) => {
      if (!(moved.buttons & 1)) return end()
      lastX = moved.clientX
      lastY = moved.clientY
      if (!hasDragged && Math.hypot(lastX - startX, lastY - startY) >= 3) {
        hasDragged = true
      }
      updateSelection()
      syncLoop()
    }

    const onScroll = () => {
      if (!active) return
      updateSelection()
    }

    const onWheel = (event: globalThis.WheelEvent) => {
      if (!active) return
      const scroller = resolveScrollEl()
      const maxScroll = Math.max(0, scroller.scrollHeight - scroller.clientHeight)
      if (maxScroll <= 0) return
      const delta = wheelDeltaPx(event, scroller.clientHeight)
      if (delta === 0) return
      event.preventDefault()
      event.stopPropagation()
      const prev = scroller.scrollTop
      scroller.scrollTop = Math.max(0, Math.min(maxScroll, prev + delta))
      if (scroller.scrollTop !== prev) {
        hasDragged = true
        updateSelection()
      }
    }

    const end = () => {
      active = false
      stopLoop()
      if (endDrag.current === end) endDrag.current = null
      window.removeEventListener("mousemove", move, true)
      window.removeEventListener("mouseup", end, true)
      window.removeEventListener("blur", end)
      window.removeEventListener("wheel", onWheel, true)
      scrollEl.removeEventListener("scroll", onScroll)
    }
    endDrag.current = end
    window.addEventListener("mousemove", move, true)
    window.addEventListener("mouseup", end, true)
    window.addEventListener("blur", end)
    window.addEventListener("wheel", onWheel, { capture: true, passive: false })
    scrollEl.addEventListener("scroll", onScroll)
  }

  const openChipFromPointer = (chipEl: HTMLElement, clientX: number, clientY: number): Place | null => {
    const el = box.current
    if (!el || !el.contains(chipEl)) return null
    const inner = clickOffsetInChip(chipEl, clientX, clientY)
    const chipStart = offsetIn(el, chipEl, 0)
    el.focus({ preventScroll: true })
    let target: HTMLElement | null = chipEl
    if (openRangeRef.current && chipStart !== null) {
      const before = read(el)
      closeOpenMention(chipStart)
      const after = read(el)
      target = chipAtOffset(el, carried(before, after, chipStart))
    }
    return target ? openChip(target, inner) : null
  }

  /** Programmatic `.click()` fallback: real pointer clicks already open the chip on `mousedown`. */
  const clickName = (event: MouseEvent) => {
    const el = box.current
    const name = !literal ? (event.target as Element).closest<HTMLElement>("[data-mention]") : null
    if (!el || !name || !el.contains(name)) return
    if (event.shiftKey || event.altKey || event.metaKey || event.ctrlKey) return
    openChipFromPointer(name, event.clientX, event.clientY)
  }

  /**
   * A press on a chip opens it for in-place editing at the click point (cl-1389). A press in the words, dragged, selects from where it was
   * pressed to where the pointer is, out past the words too, as in any text. The page does this, not the browser: with a name in its words,
   * Chrome put the caret at the pointer on every move of a drag and selected nothing, with no script or change of the words between (cl-973).
   * A double or triple click, Shift, or a press on words already selected (to drag them) stay the browser's.
   */
  const pressWords = (event: MouseEvent) => {
    const el = box.current
    if (!el || event.button !== 0 || event.detail > 1 || event.shiftKey || event.altKey || event.metaKey || event.ctrlKey) return
    const chipEl = !literal ? (event.target as Element).closest<HTMLElement>("[data-mention]") : null
    if (chipEl && el.contains(chipEl)) {
      event.preventDefault()
      const from = openChipFromPointer(chipEl, event.clientX, event.clientY)
      if (from) startDrag(el, from, event.clientX, event.clientY)
      return
    }
    const selection = document.getSelection()
    let from = placeIn(el, event.clientX, event.clientY)
    if (selection && !selection.isCollapsed && selection.rangeCount && selection.getRangeAt(0).isPointInRange(from.node, from.offset)) return
    event.preventDefault()
    el.focus({ preventScroll: true })
    if (openRangeRef.current) {
      const fromOffset = offsetIn(el, from.node, from.offset)
      const [min, max] = openBounds(read(el), openRangeRef.current)
      if (fromOffset !== null && (fromOffset < min || fromOffset > max)) {
        const finalOffset = closeOpenMention(fromOffset)
        from = placeAtOffset(el, finalOffset)
      }
    }
    selection?.collapse(from.node, from.offset)
    if (selection?.rangeCount) caret.current = selection.getRangeAt(0).cloneRange()
    const pos = offsetIn(el, from.node, from.offset)
    if (pos !== null) lastSelectionRef.current = { anchor: pos, focus: pos }
    startDrag(el, from, event.clientX, event.clientY)
  }

  /** After each keystroke: `<name>` finished by hand is a chip, and a `<` being typed offers names. Returns whether it auto-chipped. */
  const look = (): boolean => {
    const el = box.current
    const selection = document.getSelection()
    const at = selection?.anchorNode
    if (!el || !selection?.isCollapsed || !(at instanceof Text) || !el.contains(at)) {
      setMenu(null)
      return false
    }
    const before = at.data.slice(0, selection.anchorOffset)
    const after = at.data.slice(selection.anchorOffset)
    const editingOpen = openRangeRef.current !== null
    if (!editingOpen) {
      const closed = before.match(/<([^<>\s]+)>$/)
      const closedName = closed ? normalizeAngleMention(closed[1]) : null
      if (closedName && isSelf(closedName) && !store.nameOf(closedName)) say(NO_BARE_SELF)
      if (closed && closedName && chipFor(store, closedName, asset, missing, unused)) {
        const range = document.createRange()
        range.setStart(at, selection.anchorOffset - closed[0].length)
        range.setEnd(at, selection.anchorOffset)
        setMenu(null)
        put(closedName, range)
        return true
      }
    }
    const open = before.match(/<([^<>\s]*)$/)
    const trailing = editingOpen ? after.match(/^([^<>\s]*)>/) : null
    const query = open ? (trailing ? `${open[1]}${trailing[1]}` : open[1]) : ""
    const roleKey = (mention: string) => nameKey(stripRolePrefix(normalizeAngleMention(mention)))
    const toolFields = store.toolFieldsOf(asset)
    const plate = toolFields.find(isEditPlate)
    const currentMentions = mentionsIn(read(el))
    const existingEdit = currentMentions.find(isEditMention) ?? store.editTargetOf(asset)
    const existingEditKey = existingEdit ? roleKey(existingEdit) : null
    const existingSlots = new Map(store.slotTargetsOf(asset))
    for (const mention of currentMentions) {
      const role = mentionRoleOf(mention)
      if (role.kind === "slot" && !existingSlots.has(role.key)) existingSlots.set(role.key, mention)
    }
    const options = open
      ? store
          .namesLike(query, asset)
          .filter((name) => {
            const role = mentionRoleOf(name)
            const kind = store.kindOf(name, asset)
            if (role.kind === "reference") return usable(field, kind)
            if (field?.type !== "prompt") return false
            if (role.kind === "edit") {
              if (plate) return kind === "video" && !existingEdit && !existingSlots.has(plate.field)
              if (!usable(field, kind)) return false
              if (kind !== "image" && kind !== "video") return false
              return !existingEditKey || roleKey(name) === existingEditKey
            }
            const slot = slotFieldFor(toolFields, role.key)
            if (role.key === "face" && !slot) return usable(field, "image")
            if (!slot) return false
            if (!kind || kind === "text") return false
            if (slot.accept && slot.accept !== "file" && kind !== slot.accept) return false
            if (slot.multiple) return true
            const bound = existingSlots.get(role.key)
            return !bound || roleKey(bound) === roleKey(name)
          })
          .slice(0, 8)
      : []
    if (!open || !options.length || (editingOpen && trailing && options.length === 1 && options[0].toLowerCase() === query.toLowerCase())) {
      setMenu(null)
      return false
    }
    const range = document.createRange()
    range.setStart(at, selection.anchorOffset - open[0].length)
    range.setEnd(at, selection.anchorOffset + (trailing ? trailing[0].length : 0))
    const shown = range.getBoundingClientRect()
    const estWidth = 220
    const estHeight = Math.min(260, options.length * 30 + 12)
    const x = Math.max(8, Math.min(shown.left, window.innerWidth - estWidth - 8))
    const below = shown.bottom + 4
    const y = below + estHeight <= window.innerHeight - 8 ? below : Math.max(8, shown.top - estHeight - 4)
    setMenu({ options, chosen: 0, x, y, range })
    return false
  }

  const choose = (name: string) => {
    if (menu) {
      const el = box.current
      let addSpace = true
      if (openRangeRef.current && el && el.contains(menu.range.endContainer)) {
        const endOffset = offsetIn(el, menu.range.endContainer, menu.range.endOffset)
        const text = read(el)
        if (endOffset !== null && endOffset < text.length && /\s/.test(text[endOffset])) addSpace = false
      }
      put(name, menu.range, addSpace)
    }
    setMenu(null)
  }

  const handleInput = () => {
    const el = box.current
    if (!el) return
    const prevText = lastTextRef.current
    const prevOpen = openRangeRef.current
    const prevSel = lastSelectionRef.current
    const nextText = read(el)
    const nextOpen = adjustOpenRange(prevText, nextText, prevOpen)
    openRangeRef.current = nextOpen
    lastTextRef.current = nextText
    const sel = selectionOffsets(el)
    if (nextOpen && sel && sel.anchor === sel.focus) {
      const [min, max] = openBounds(nextText, nextOpen)
      if (sel.anchor < min || sel.anchor > max) {
        closeOpenMention(sel.anchor)
        return
      }
    }
    emit()
    const chipped = !literal && look()
    if (!chipped) {
      const pos = sel ?? { anchor: nextText.length, focus: nextText.length }
      const kind: EditKind = nextText.length > prevText.length ? "insert" : nextText.length < prevText.length ? "delete" : "other"
      recordHistory(kind, nextText, openRangeRef.current, pos.anchor, pos.focus, prevSel)
      lastSelectionRef.current = pos
      paintOpen(el, openRangeRef.current)
      paint()
    }
  }

  const keys = (event: KeyboardEvent) => {
    // `selectionchange` comes late: a key right after End would still find the caret in a name.
    remember()
    if (event.nativeEvent.isComposing || composingRef.current) return
    if ((event.metaKey || event.ctrlKey) && !event.altKey) {
      const letter = event.key.toLowerCase()
      if (letter === "z") {
        event.preventDefault()
        event.stopPropagation()
        if (event.shiftKey) redo()
        else undo()
        return
      }
      if (letter === "y" && !event.shiftKey) {
        event.preventDefault()
        event.stopPropagation()
        redo()
        return
      }
    }
    if (event.ctrlKey && event.key.toLowerCase() === "j") {
      event.preventDefault()
      event.stopPropagation()
      const el = box.current
      if (el && openRangeRef.current) {
        const at = caretIn(el)
        closeOpenMention(at)
      }
      const selection = document.getSelection()
      if (el && selection?.rangeCount) {
        const prevSel = selectionOffsets(el) ?? lastSelectionRef.current
        const range = selection.getRangeAt(0)
        range.deleteContents()
        const line = document.createTextNode("\n")
        range.insertNode(line)
        selection.collapse(line, 1)
        const nextText = read(el)
        lastTextRef.current = nextText
        const nextPos = caretIn(el) ?? nextText.length
        lastSelectionRef.current = { anchor: nextPos, focus: nextPos }
        recordHistory("other", nextText, null, nextPos, nextPos, prevSel)
        emit()
        paint()
      }
      setMenu(null)
      return
    }
    if (event.key === "Enter" && event.shiftKey) {
      event.stopPropagation()
      setMenu(null)
      return
    }
    if (menu) {
      const move = event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : 0
      if (move) {
        event.preventDefault()
        setMenu({ ...menu, chosen: (menu.chosen + move + menu.options.length) % menu.options.length })
        return
      }
      if (!event.metaKey && !event.ctrlKey && (event.key === "Enter" || event.key === "Tab")) {
        event.preventDefault()
        event.stopPropagation()
        choose(menu.options[menu.chosen])
        return
      }
      if (event.key === "Escape") {
        event.preventDefault()
        event.stopPropagation()
        setMenu(null)
        return
      }
    }
    if (openRangeRef.current) {
      const plain = !event.metaKey && !event.ctrlKey && !event.altKey && !event.shiftKey
      if (plain && (event.key === "Escape" || event.key === "Enter" || event.key === "Tab")) {
        event.preventDefault()
        event.stopPropagation()
        closeOpenMention(openRangeRef.current.end)
        return
      }
      if (plain && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
        const el = box.current
        const selection = document.getSelection()
        if (el && selection?.isCollapsed && selection.anchorNode && el.contains(selection.anchorNode)) {
          const pos = offsetIn(el, selection.anchorNode, selection.anchorOffset)
          const [min, max] = openBounds(read(el), openRangeRef.current)
          if (event.key === "ArrowLeft" && pos !== null && pos <= min) {
            event.preventDefault()
            closeOpenMention(openRangeRef.current.start)
            return
          }
          if (event.key === "ArrowRight" && pos !== null && pos >= max) {
            event.preventDefault()
            closeOpenMention(openRangeRef.current.end)
            return
          }
        }
      }
    } else if (!literal && (event.key === "ArrowLeft" || event.key === "ArrowRight") && !event.shiftKey && !event.altKey && !event.metaKey && !event.ctrlKey) {
      const el = box.current
      const selection = document.getSelection()
      if (el && selection) {
        const dir = event.key === "ArrowRight" ? "right" : "left"
        const chipEl = adjacentChip(el, selection, dir)
        if (chipEl) {
          event.preventDefault()
          const mention = chipEl.dataset.mention ?? ""
          const inner = dir === "right" ? 1 : Math.max(1, mention.length + 1)
          openChip(chipEl, inner)
          return
        }
      }
    }
    const submits = enterSubmits && event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing && event.keyCode !== 229
    if (event.key === "Enter" && !submits && !event.metaKey && !event.ctrlKey && !event.altKey) {
      // Plain Enter inserts a newline; Cmd/Ctrl+Enter renders (Paul, 11-12, cl-934 / cl-1400 UX-1).
      event.stopPropagation()
      return
    }
    if (submits || (event.metaKey || event.ctrlKey) && (event.key === "Enter" || event.key.toLowerCase() === "s")) {
      event.preventDefault()
      setMenu(null)
      if (openRangeRef.current) closeOpenMention(openRangeRef.current.end)
      // A sent message is cleared as it's asked, and that save is enough.
      if (!(submits && onSubmit)) onSave()
      // Cmd/Ctrl+Enter in any prompt renders (Paul, 11-12).
      if (event.key === "Enter" && onSubmit) {
        event.stopPropagation()
        onSubmit()
      }
    }
  }

  // What's copied is what the file holds, so a name keeps its brackets.
  const copy = (event: ClipboardEvent) => {
    const selection = document.getSelection()
    if (!selection?.rangeCount || selection.isCollapsed) return
    const held = document.createElement("div")
    held.append(selection.getRangeAt(0).cloneContents())
    event.clipboardData.setData("text/plain", read(held))
    event.preventDefault()
  }

  const cut = (event: ClipboardEvent) => {
    copy(event)
    if (!event.defaultPrevented) return
    const el = box.current
    if (!el) return
    const prevText = lastTextRef.current
    const prevOpen = openRangeRef.current
    const prevSel = selectionOffsets(el) ?? lastSelectionRef.current
    document.getSelection()?.getRangeAt(0).deleteContents()
    const nextText = read(el)
    const nextOpen = adjustOpenRange(prevText, nextText, prevOpen)
    openRangeRef.current = nextOpen
    lastTextRef.current = nextText
    const pos = selectionOffsets(el) ?? { anchor: nextText.length, focus: nextText.length }
    lastSelectionRef.current = pos
    recordHistory("other", nextText, nextOpen, pos.anchor, pos.focus, prevSel)
    paintOpen(el, nextOpen)
    emit()
    paint()
  }

  // What's pasted is marked as it would be loaded: its mentions are chips at once, however many lines, whatever program it came from.
  const paste = (event: ClipboardEvent) => {
    event.preventDefault()
    const el = box.current
    const selection = document.getSelection()
    if (!el || !selection?.rangeCount) return
    const pastedText = event.clipboardData.getData("text/plain")
    const prevText = lastTextRef.current
    const prevOpen = openRangeRef.current
    const prevSel = selectionOffsets(el) ?? lastSelectionRef.current
    if (prevOpen && prevSel) {
      const [min, max] = openBounds(prevText, prevOpen)
      const selMin = Math.min(prevSel.anchor, prevSel.focus)
      const selMax = Math.max(prevSel.anchor, prevSel.focus)
      const insideOpen = selMin >= min && selMax <= max
      if (insideOpen) {
        const range = selection.getRangeAt(0)
        range.deleteContents()
        const node = document.createTextNode(pastedText)
        range.insertNode(node)
        selection.collapse(node, node.length)
        el.normalize()
        const nextText = read(el)
        const nextOpen = adjustOpenRange(prevText, nextText, prevOpen)
        openRangeRef.current = nextOpen
        lastTextRef.current = nextText
        const pos = selectionOffsets(el) ?? { anchor: nextText.length, focus: nextText.length }
        lastSelectionRef.current = pos
        recordHistory("other", nextText, nextOpen, pos.anchor, pos.focus, prevSel)
        paintOpen(el, nextOpen)
        emit()
        if (!literal) look()
        paint()
        return
      }
      if (selMax <= prevOpen.start || selMin >= prevOpen.end) {
        const beforeClose = read(el)
        closeOpenMention(selMin)
        const afterClose = read(el)
        selectOffsets(el, carried(beforeClose, afterClose, selMin), carried(beforeClose, afterClose, selMax))
      } else {
        openRangeRef.current = null
        paintOpen(el, null)
      }
    }
    const freshSelection = document.getSelection()
    if (!freshSelection?.rangeCount) return
    const range = freshSelection.getRangeAt(0)
    const beforePasteSel = selectionOffsets(el) ?? lastSelectionRef.current
    range.deleteContents()
    const end = document.createTextNode("")
    const pasted = document.createDocumentFragment()
    pasted.append(...nodesOf(store, pastedText, asset, missing, unused, literal), end)
    range.insertNode(pasted)
    freshSelection.collapse(end, 0)
    const nextText = read(el)
    lastTextRef.current = nextText
    const pos = selectionOffsets(el) ?? { anchor: nextText.length, focus: nextText.length }
    lastSelectionRef.current = pos
    recordHistory("other", nextText, null, pos.anchor, pos.focus, beforePasteSel)
    emit()
    paint()
  }

  return (
    <>
      <div
        ref={box}
        className="mention-text canvas-control"
        role="textbox"
        aria-multiline="true"
        aria-label={label}
        data-drop-target={literal ? undefined : ""}
        data-field={place}
        data-placeholder={placeholder || undefined}
        contentEditable="plaintext-only"
        suppressContentEditableWarning
        spellCheck={false}
        onCompositionStart={() => {
          composingRef.current = true
          onCompositionChange?.(true)
        }}
        onCompositionEnd={() => {
          composingRef.current = false
          onCompositionChange?.(false)
          handleInput()
        }}
        onInput={(event) => {
          if (composingRef.current || ("isComposing" in event.nativeEvent && Boolean(event.nativeEvent.isComposing))) return
          handleInput()
        }}
        onFocus={() => typedIn(asset, place)}
        onKeyDown={keys}
        onMouseDown={pressWords}
        onClick={clickName}
        onCopy={copy}
        onCut={cut}
        onPaste={paste}
        onBlur={() => {
          setMenu(null)
          if (openRangeRef.current) closeOpenMention(null)
          onSave()
          onBlur?.()
        }}
      />
      {menu &&
        createPortal(
          <ul ref={menuEl} className="name-menu" style={{ left: menu.x, top: menu.y }} role="listbox">
            {menu.options.map((name, i) => {
              const role = mentionRoleOf(name)
              const optionClass = role.kind === "edit" ? " edit-option" : role.kind === "slot" ? " slot-option" : ""
              const toolFields = store.toolFieldsOf(asset)
              return (
                <li
                  key={name}
                  role="option"
                  aria-selected={i === menu.chosen}
                  className={`${i === menu.chosen ? "on" : ""}${optionClass}`.trim()}
                  onMouseDown={(event) => {
                    event.preventDefault()
                    choose(name)
                  }}
                >
                  {role.kind === "edit" ? (
                    <>
                      <span className="edit-badge">Edit</span>
                      <span>{stripRolePrefix(name)}</span>
                    </>
                  ) : role.kind === "slot" ? (
                    <>
                      <span className="slot-badge">{slotDisplayLabel(role.key, toolFields)}</span>
                      <span>{stripRolePrefix(name)}</span>
                    </>
                  ) : (
                    name
                  )}
                </li>
              )
            })}
          </ul>,
          document.body,
        )}
      {!literal && <MentionThumbs
        text={value}
        besides={asset}
        unused={unused}
        pictures={thumbs}
        onRange={(old, now) => {
          onDraft(retext(box.current ? read(box.current) : value, old, now))
          onSave()
        }}
      />}
      {warning && <p className="unsupported-note" role="alert">{warning}</p>}
      {!literal && <UnsupportedNote unused={unused} />}
    </>
  )
}

function MentionThumb({ name, asset, unused, pictures, onRange }: { name: string; asset: string; unused: Unused[]; pictures: boolean; onRange(old: string, now: string): void }) {
  const store = useCanvasStore()
  const said = store.mentionOf(name, asset)
  useElement(said?.name ?? baseOf(name))
  const shown = store.fileOf(name, asset)
  // Words go in as words (xs-204): no picture of them.
  if (!shown || shown.absent || shown.field === "audio" || shown.field === "text" || leftOut(unused, name)) return null
  // An orbit's angle has no in and out to drag: its chip says it.
  if (angleOf(name)) return null
  if (shown.field === "video") {
    const fps = shown.fps ?? FPS
    const frames = framesIn(shown.duration_ms, fps)
    const range = rangeOf(name)
    return (
      <span className="mention-clip" title={name}>
        <ClipRange sha256={shown.sha256} frames={frames} fps={fps} from={range?.from ?? 0} to={range?.to ?? frames} width={240} label={baseOf(name)} onSet={(from, to) => onRange(name, ranged(rawBaseOf(name), from, to, frames))} />
      </span>
    )
  }
  if (!pictures) return null
  return (
    <span className="mention-thumb" title={name}>
      <Thumb sha256={shown.sha256} cardWidth={120} />
    </span>
  )
}

/** The pictures a text mentions, small, under it, and each video's frames with its in and out. */
function MentionThumbs({ text, besides, unused, pictures, onRange }: { text: string; besides: string; unused: Unused[]; pictures: boolean; onRange(old: string, now: string): void }) {
  const seen = new Map<string, string>()
  for (const name of mentionsIn(text)) {
    if (name === besides) continue
    const key = nameKey(stripRolePrefix(name))
    if (!seen.has(key) || mentionRoleOf(name).kind !== "reference") seen.set(key, name)
  }
  const mentioned = [...seen.values()]
  if (!mentioned.length) return null
  return (
    <div className="mention-thumbs">
      {/* By place and what it names: a new range is the same strip, and keeps its handle's focus. */}
      {mentioned.map((name, i) => (
        <MentionThumb key={`${i}:${baseOf(name)}`} name={name} asset={besides} unused={unused} pictures={pictures} onRange={onRange} />
      ))}
    </div>
  )
}
