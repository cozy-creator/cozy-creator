import { type ChangeEvent, type KeyboardEvent, useEffect, useLayoutEffect, useRef } from "react"
import { useCanvasStore, useElement } from "./context"
import { typingName } from "./names"

/** The name as it will be, as it's typed. Enter or clicking away accepts; Esc cancels an import, or a rename. */
export function NameField({ name, draft: drawn, onCancel }: { name: string; draft: string; onCancel: () => void }) {
  const store = useCanvasStore()
  // The canvas draws the field a frame late: a letter typed within that frame would be lost.
  const draft = useElement(name)?.ui.draftName ?? drawn
  const input = useRef<HTMLInputElement>(null)
  const caret = useRef<number | null>(null)
  const cancelled = useRef(false)

  useLayoutEffect(() => {
    input.current?.focus({ preventScroll: true })
    input.current?.select()
  }, [])

  useLayoutEffect(() => {
    if (caret.current === null) return
    input.current?.setSelectionRange(caret.current, caret.current)
    caret.current = null
  }, [draft])

  // Panned out of view, the field unmounts with no blur; an import mustn't wait on a field nobody can see.
  useEffect(() => {
    const field = input.current
    return () => {
      if (field && !field.isConnected && !cancelled.current) store.acceptName(name, field.value)
    }
  }, [store, name])

  const change = (event: ChangeEvent<HTMLInputElement>) => {
    const { value, selectionStart } = event.target
    if ((event.nativeEvent as InputEvent).isComposing) return store.draft(name, value)
    const next = typingName(value)
    caret.current = Math.max(0, next.length - (value.length - (selectionStart ?? value.length)))
    store.draft(name, next)
  }

  const key = (event: KeyboardEvent<HTMLInputElement>) => {
    event.stopPropagation()
    if (event.key === "Enter") {
      event.preventDefault()
      input.current?.blur()
    }
    if (event.key === "Escape") {
      event.preventDefault()
      cancelled.current = true
      onCancel()
    }
  }

  return (
    <input
      ref={input}
      className="nm-field canvas-control"
      aria-label="Name"
      spellCheck={false}
      value={draft}
      onChange={change}
      onCompositionEnd={(event) => store.draft(name, typingName(event.currentTarget.value))}
      onKeyDown={key}
      onKeyUp={(event) => event.stopPropagation()}
      onBlur={(event) => {
        // A cover hiding or freezing the canvas (a new project's lock read) takes focus without anyone clicking away: the name waits.
        const field = event.currentTarget
        if (!field.checkVisibility() || field.closest("[inert]")) return
        if (!cancelled.current) store.acceptName(name, field.value)
      }}
    />
  )
}
