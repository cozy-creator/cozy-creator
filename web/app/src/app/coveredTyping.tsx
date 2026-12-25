import { useLayoutEffect, useRef, useState, type ReactNode } from "react"

import { read, selectionOffsets, selectOffsets } from "../canvas/caret"
import { carried } from "../canvas/words"
import { say as note } from "../ui/notes"
import { useReloadHold } from "./reload"

/** The field a person was typing in as the cover fell, what it said, and where in it they were. */
interface Left {
  field: HTMLElement
  words: string
  anchor: number
  focus: number
}

/** What was typed since: the letters, and how many times Backspace was pressed with none of them left to take back. */
interface Typed {
  words: string
  back: number
  /** Where the person went meanwhile, such as a menu: they stay there. */
  elsewhere?: HTMLElement
}

const isInput = (field: HTMLElement): field is HTMLInputElement | HTMLTextAreaElement => field instanceof HTMLInputElement || field instanceof HTMLTextAreaElement

function leftIn(field: Element | null): Left | null {
  if (!(field instanceof HTMLElement)) return null
  if (isInput(field)) return field.selectionStart === null ? null : { field, words: field.value, anchor: field.selectionStart, focus: field.selectionEnd ?? field.selectionStart }
  if (!field.isContentEditable) return null
  const words = read(field)
  return { field, words, ...(selectionOffsets(field) ?? { anchor: words.length, focus: words.length }) }
}

/** `typed` in `field`, where the person left it, as if typed there; the cursor after it. */
function goOn(field: HTMLElement, { words, anchor, focus }: Left, typed: Typed) {
  field.focus({ preventScroll: true })
  const now = isInput(field) ? field.value : read(field)
  const [from, to] = [anchor, focus].map((at) => carried(words, now, at))
  if (isInput(field)) field.setSelectionRange(Math.min(from, to), Math.max(from, to))
  else selectOffsets(field, from, to)
  for (let n = 0; n < typed.back; n++) document.execCommand("delete")
  typed.words.split("\n").forEach((line, at) => {
    if (at) document.execCommand("insertLineBreak")
    if (line) document.execCommand("insertText", false, line)
  })
  typed.elsewhere?.focus({ preventScroll: true })
}

/** What waits for the field that comes in the place of the one left: a box in Focus is built anew after the cover. */
let waiting: { box: string; place: string; left: Left; typed: Typed } | null = null

/** Goes on in `field`, the words at `place` of box `box`, if a person was typing there as the cover fell. */
export function typeOn(field: HTMLElement, box: string, place: string) {
  if (waiting?.box !== box || waiting.place !== place) return
  const { left, typed } = waiting
  waiting = null
  goOn(field, left, typed)
}

const lost = (why: string) => `What you typed just now is lost: ${why}.`

/**
 * What a person types while their project is covered waits in the cover, in the page's memory only, and goes in where they were once the
 * project shows again (cl-1694). If the project turns out locked, or the field is gone, it's dropped, and the page says so. Answers what the
 * cover holds: a field nobody sees, and that what's typed is kept; and for a locked project's page, that it's lost.
 */
export function useCoveredTyping(state: "shown" | "covered" | "locked" | "gone"): ReactNode {
  const left = useRef<Left | null>(null)
  const before = useRef(state)
  const under = useRef<HTMLDivElement>(null)
  const typed = useRef<Typed>({ words: "", back: 0 })
  const [said, setSaid] = useState<"kept" | "lost" | null>(null)
  useReloadHold(said === "kept")
  // Read while rendering: Chromium takes the focus from what's covered before any effect runs.
  if (state === "covered" && before.current !== "covered") left.current = leftIn(document.activeElement)
  useLayoutEffect(() => {
    before.current = state
    setSaid(null)
    if (state === "covered") {
      if (left.current) under.current?.focus({ preventScroll: true })
      return
    }
    const [was, now] = [left.current, typed.current]
    left.current = null
    typed.current = { words: "", back: 0 }
    if (!was) return
    if (state === "locked") return setSaid(now.words ? "lost" : null)
    const say = (why: string) => { if (now.words) note(lost(why)) }
    if (state === "gone") return say("another one is open")
    const on = document.activeElement
    if (on instanceof HTMLElement && on !== document.body && on !== was.field) {
      if (!now.words && !now.back) return
      now.elsewhere = on
    }
    if (was.field.isConnected) return goOn(was.field, was, now)
    const [box, place] = [was.field.closest<HTMLElement>("[data-focused-asset]")?.dataset.focusedAsset, was.field.dataset.field]
    if (!box || !place) return say("its field is gone")
    const mine = { box, place, left: was, typed: now }
    waiting = mine
    // The field is back before the next key or press, or it doesn't come.
    const next = () => {
      for (const type of ["keydown", "pointerdown"]) window.removeEventListener(type, next, true)
      if (waiting !== mine) return
      waiting = null
      say("its field is gone")
    }
    for (const type of ["keydown", "pointerdown"]) window.addEventListener(type, next, true)
  }, [state])
  const heard = () => {
    if (under.current) typed.current.words = read(under.current)
    setSaid(typed.current.words || typed.current.back ? "kept" : null)
  }
  if (state !== "covered") return said === "lost" ? <p role="status">{lost("the project is locked")}</p> : null
  return (
    <>
      <div
        ref={under}
        className="sr-only"
        style={{ whiteSpace: "pre-wrap" }}
        role="textbox"
        aria-label="What you type meanwhile"
        contentEditable="plaintext-only"
        suppressContentEditableWarning
        spellCheck={false}
        onInput={heard}
        onKeyDown={(event) => {
          if (event.key !== "Backspace" || typed.current.words || event.nativeEvent.isComposing) return
          typed.current.back++
          heard()
        }}
      />
      {said === "kept" && <p role="status">What you type is kept, and goes in when this project is back.</p>}
    </>
  )
}
