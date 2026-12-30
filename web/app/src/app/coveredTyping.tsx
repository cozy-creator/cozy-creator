import { useLayoutEffect, useRef, useState, type ReactNode } from "react"

import { read, selectionOffsets, selectOffsets } from "../canvas/caret"
import { carried } from "../canvas/words"
import { here as note } from "../ui/inPlace"
import { useReloadHold } from "./reload"

/** The field a person was typing in as the cover fell, whose project's it is, what it said, and where in it they were. */
interface Left {
  project: string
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

const NOWHERE = -1
const isInput = (field: HTMLElement): field is HTMLInputElement | HTMLTextAreaElement => field instanceof HTMLInputElement || field instanceof HTMLTextAreaElement

function leftIn(project: string, field: Element | null): Left | null {
  if (!(field instanceof HTMLElement)) return null
  // Some, one for a number, do not say where the cursor is.
  if (isInput(field)) return ["checkbox", "radio", "range", "button", "submit", "color", "file"].includes(field.type) ? null : { project, field, words: field.value, anchor: field.selectionStart ?? NOWHERE, focus: field.selectionEnd ?? NOWHERE }
  if (!field.isContentEditable) return null
  const words = read(field)
  return { project, field, words, ...(selectionOffsets(field) ?? { anchor: words.length, focus: words.length }) }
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
let waiting: { box: string; place: string; left: Left; typed: Typed; done(): void } | null = null

/** What waits, and nothing of it stays here. */
function taken() {
  const is = waiting
  waiting = null
  is?.done()
  return is
}

/** Goes on in `field`, the words at `place` of box `box` of `project`, if a person was typing there as the cover fell. */
export function typeOn(field: HTMLElement, project: string | null, box: string, place: string) {
  if (!waiting || waiting.left.project !== project || waiting.box !== box || waiting.place !== place) return
  const { left, typed } = taken()!
  goOn(field, left, typed)
}

const lost = (why: string) => `What you typed just now is lost: ${why}.`

/**
 * What a person types while `project` is covered waits in the cover, in the page's memory only, and goes in where they were once that project
 * shows again (cl-1694). If it turns out locked, another one opens, or the field is gone, it's dropped, and the page says so. Answers what
 * the cover holds: a field nobody sees, and that what's typed is kept; and on a page without notes, that it's lost.
 */
export function useCoveredTyping(project: string | null, state: "shown" | "covered" | "locked" | "gone"): ReactNode {
  const left = useRef<Left | null>(null)
  const before = useRef({ project, state })
  const under = useRef<HTMLDivElement>(null)
  const typed = useRef<Typed>({ words: "", back: 0 })
  const [kept, setKept] = useState(false)
  const [gone, setGone] = useState<string | null>(null)
  useReloadHold(kept)
  // Read while rendering: Chromium takes the focus from what's covered before any effect runs. Not as another project opens covered: the field
  // is still the last one's then.
  if (project && state === "covered" && before.current.state === "shown" && before.current.project === project) left.current = leftIn(project, document.activeElement)
  /** What `gone` says, for the state after this one: only a locked project's page stays long enough to be read. */
  const told = useRef<string | null>(null)
  useLayoutEffect(() => {
    const earlier = before.current.state === "locked" ? null : told.current
    before.current = { project, state }
    told.current = null
    setKept(false)
    setGone(null)
    const tell = (text: string) => {
      if (state === "shown") return void note(text)
      told.current = text
      setGone(text)
    }
    const say = ({ words }: Typed, why: string) => { if (words) tell(lost(why)) }
    if (earlier) tell(earlier)
    const unclaimed = taken()
    if (unclaimed) say(unclaimed.typed, "its field is gone")
    const was = left.current
    if (state === "covered" && (!was || was.project === project)) return was ? under.current?.focus({ preventScroll: true }) : undefined
    const now = typed.current
    left.current = null
    typed.current = { words: "", back: 0 }
    if (!was) return
    if (was.project !== project || state === "gone") return say(now, project ? "another project is open" : "the project isn't open any more")
    if (state === "locked") return say(now, "the project is locked")
    const on = document.activeElement
    if (on instanceof HTMLElement && on !== document.body && on !== was.field) {
      if (!now.words && !now.back) return
      now.elsewhere = on
    }
    if (was.anchor === NOWHERE) return say(now, "type it again")
    if (was.field.isConnected) return goOn(was.field, was, now)
    const [box, place] = [was.field.closest<HTMLElement>("[data-focused-asset]")?.dataset.focusedAsset, was.field.dataset.field]
    if (!box || !place) return say(now, "its field is gone")
    // The field is back before the next key or press, or it doesn't come.
    const next = () => { if (taken()) say(now, "its field is gone") }
    const types = ["keydown", "pointerdown"]
    waiting = { box, place, left: was, typed: now, done: () => types.forEach((type) => window.removeEventListener(type, next, true)) }
    types.forEach((type) => window.addEventListener(type, next, true))
  }, [project, state])
  useLayoutEffect(() => () => {
    taken()
    if (typed.current.words) note(lost("another page is open"))
  }, [])
  const heard = () => {
    if (under.current) typed.current.words = read(under.current)
    setKept(Boolean(typed.current.words || typed.current.back))
  }
  const said = gone && <p role="status">{gone}</p>
  if (state !== "covered") return said
  return (
    <>
      <div
        key={project}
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
      {kept ? <p role="status">What you type is kept, and goes in when this project is back.</p> : said}
    </>
  )
}
