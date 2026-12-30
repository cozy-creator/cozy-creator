import { formatErrorNotice } from "./errorCopy"
import { noteProject } from "./notes"
import { signal } from "./signal"

/** What a person did and can't be done, said where they did it: at the box, else at the button, the field or the place they pressed last. */
export interface Answer {
  id: number
  words: string
  remedy?: string
  /** An error's whole text, or the words it couldn't keep, to paste. */
  copy?: string
  project?: string
  /** What it's said at: those of one place stand together. */
  at: string
  /** Where that is on the screen now. */
  rect: () => DOMRect
  /** It's there until it's closed: it came later than the press, so the person may be elsewhere by now. */
  stays: boolean
  /** It has the only copy of what somebody wrote: its own × alone closes it. */
  holds: boolean
}

/** Oldest first. None goes unread: only one that came at once goes with the next press. */
export const answers = signal<readonly Answer[]>([])
/** So long after a press what's said is still its answer, and stands there. */
const ITS_ANSWER_MS = 5_000
let last = 0
let press = { id: 0, at: Number.NEGATIVE_INFINITY, now: false, rect: () => new DOMRect() }
/** The screen's rect of a box on the canvas; null: it's not drawn there. */
let boxRect: (name: string) => DOMRect | null = () => null
export const setBoxRect = (find: typeof boxRect) => void (boxRect = find)

const CONTROL = "button, a, input, select, textarea, [contenteditable], [role=button], [role=menuitem], [role=option]"
const pressed = (event: Event) => {
  const control = event.target instanceof Element ? event.target.closest(CONTROL) : null
  const { rect } = press
  const at = "clientX" in event ? new DOMRect((event as MouseEvent).clientX, (event as MouseEvent).clientY, 0, 0) : (control?.getBoundingClientRect() ?? rect())
  const id = ++press.id
  // A menu's row is gone by the time its answer comes.
  press = { id, at: performance.now(), now: true, rect: () => (control?.isConnected && control.checkVisibility() ? control.getBoundingClientRect() : at) }
  setTimeout(() => { if (press.id === id) press.now = false })
}
for (const type of ["pointerdown", "pointerup", "keydown", "drop"]) document.addEventListener(type, pressed, true)
/** Under the middle of the top bar: for what comes long after any press, and is of no box in sight. */
const aside = () => new DOMRect(innerWidth / 2 - 200, 60, 400, 0)

interface At {
  box?: string
  project?: string
  /** Words that it would lose. */
  copy?: string
  /** It only says that it's done: it needs no closing. */
  passing?: boolean
}

export function here(message: string, error?: unknown, { box, project = noteProject.get(), copy, passing = false }: At = {}): void {
  const said = error === undefined ? undefined : formatErrorNotice(message, error)
  const own = press
  const [at, rect] = box !== undefined && boxRect(box) ? [`box ${box}`, () => boxRect(box) ?? aside()] as const
    : performance.now() - own.at < ITS_ANSWER_MS ? [`press ${own.id}`, own.rect] as const : ["", aside] as const
  const answer: Answer = { id: ++last, words: said?.headline ?? message, remedy: said?.remedy, copy: copy ?? said?.copy, project, at, rect, stays: !passing && (!own.now || copy !== undefined), holds: copy !== undefined }
  // Said again, it stands once.
  answers.set([...answers.get().filter((held) => held.copy !== answer.copy || held.words !== answer.words || held.project !== project), answer])
}

export const closeAnswers = (which: (answer: Answer) => boolean) => answers.set(answers.get().filter((answer) => !which(answer)))
