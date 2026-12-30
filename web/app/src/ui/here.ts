import { formatErrorNotice } from "./errorCopy"
import { signal } from "./signal"

/** What a person did and can't be done, said where they did it: at the box, else at the button, the field or the place they pressed last. */
export interface Answer {
  id: number
  words: string
  remedy?: string
  /** An error's whole text, to paste. */
  copy?: string
  project?: string
  /** Where it stands on the screen now; null: out of sight, and it waits at the nearest edge it can. */
  rect: () => DOMRect
  /** At a box: it stays until it's closed, as the person may be elsewhere by then. */
  stays: boolean
}

export const answer = signal<Answer | null>(null)
let last = 0
let acted: () => DOMRect = () => new DOMRect(innerWidth / 2, innerHeight / 3, 0, 0)
/** The screen's rect of a box on the canvas; null: it's not drawn there. */
let boxRect: (name: string) => DOMRect | null = () => null
export const setBoxRect = (find: typeof boxRect) => void (boxRect = find)

const CONTROL = "button, a, input, select, textarea, [contenteditable], [role=button], [role=menuitem], [role=option]"
const remember = (event: Event) => {
  const control = event.target instanceof Element ? event.target.closest(CONTROL) : null
  const at = "clientX" in event ? new DOMRect((event as MouseEvent).clientX, (event as MouseEvent).clientY, 0, 0) : (control?.getBoundingClientRect() ?? acted())
  // A menu's row is gone by the time its answer comes.
  acted = () => (control?.isConnected && control.checkVisibility() ? control.getBoundingClientRect() : at)
}
for (const type of ["pointerdown", "pointerup", "keydown", "drop"]) document.addEventListener(type, remember, true)

export function here(message: string, error?: unknown, at?: { box?: string; project?: string; copy?: string }): void {
  const said = error === undefined ? undefined : formatErrorNotice(message, error)
  const { box } = at ?? {}
  const there = box !== undefined && boxRect(box) ? () => boxRect(box) ?? acted() : undefined
  answer.set({ id: ++last, words: said?.headline ?? message, remedy: said?.remedy, copy: at?.copy ?? said?.copy, project: at?.project, rect: there ?? acted, stays: Boolean(there) })
}
