import { type ClipboardEvent, type FormEvent, useEffect, useRef } from "react"
import { selectionOffsets } from "./caret"
import { type Coming, pastedAfter, type Pasted, pastedIn } from "./pasted"

/** What a copy made in a chat composer carries besides its words. */
const COPIED = "application/x-cozy-words"
/** The last such copy: its words, and what of them was pasted. */
let copied: { id: string; words: string; parts: Pasted } | undefined
/** Words as a clipboard may give them back: Windows ends lines its own way. */
const clip = (words: string) => words.replace(/\r\n?/g, "\n").trimEnd()

/**
 * Tracks pasted ranges (`Pasted`) across typing, clipboard copy/cut/paste, drag-drop, and MentionText
 * undo/redo snapshots so composers send accurate `pasted` ranges matching `ChatCard`.
 */
export function usePastedRanges({
  getText,
  getPasted,
  onChange,
}: {
  getText: () => string
  getPasted: () => Pasted
  onChange: (text: string, pasted: Pasted) => void
}) {
  const containerRef = useRef<HTMLDivElement>(null)
  const coming = useRef<(Coming & { drops?: boolean }) | undefined>(undefined)
  const dragged = useRef<Pasted | undefined>(undefined)

  const selected = () => {
    const held = containerRef.current?.querySelector<HTMLElement>("[contenteditable]")
    const at = held && selectionOffsets(held)
    return at && ([Math.min(at.anchor, at.focus), Math.max(at.anchor, at.focus)] as const)
  }

  const taken = () => {
    const at = selected()
    return at && at[0] < at[1] ? { words: getText().slice(...at), parts: pastedIn(getPasted(), ...at) } : undefined
  }

  const copies = (event: ClipboardEvent) => {
    const what = taken()
    if (!what) return
    copied = { id: crypto.randomUUID(), ...what }
    event.clipboardData.setData(COPIED, copied.id)
  }

  const pastes = (event: ClipboardEvent) => {
    const at = selected()
    const own =
      copied &&
      event.clipboardData.getData(COPIED) === copied.id &&
      clip(event.clipboardData.getData("text/plain")) === clip(copied.words)
    if (at) coming.current = { at: at[0], cut: at[1] - at[0], parts: own ? copied?.parts : undefined }
  }

  const comes = (was: string, text: string): Coming | undefined => {
    const next = coming.current
    if (!next?.drops) return next
    // What's dragged from here goes from there first. Once dropped, it's what is selected.
    const at = selected()
    if (text.length <= was.length) return undefined
    return { at: at && at[1] - at[0] === text.length - was.length ? at[0] : undefined, cut: 0, parts: next.parts }
  }

  // Words that are dropped say so just before they're put in. A file or a box dropped here never does: the canvas takes those.
  useEffect(() => {
    const held = containerRef.current
    const drops = (event: InputEvent) => {
      if (event.inputType === "insertFromDrop") coming.current = { cut: 0, parts: dragged.current, drops: true }
    }
    held?.addEventListener("beforeinput", drops, true)
    return () => held?.removeEventListener("beforeinput", drops, true)
  }, [])

  const onDraft = (text: string, pasted?: Pasted) => {
    const was = getText()
    const parts = pasted ?? pastedAfter(getPasted(), was, text, comes(was, text))
    onChange(text, parts)
  }

  const containerProps = {
    ref: containerRef,
    onCopyCapture: copies,
    onCutCapture: copies,
    onPasteCapture: pastes,
    onPaste: () => void (coming.current = undefined),
    onDragStartCapture: () => void (dragged.current = taken()?.parts),
    onDragEndCapture: () => void (dragged.current = undefined),
    onInput: (event: FormEvent) => {
      if ((event.nativeEvent as InputEvent).inputType === "insertFromDrop") coming.current = undefined
    },
  }

  return { containerRef, containerProps, onDraft }
}
