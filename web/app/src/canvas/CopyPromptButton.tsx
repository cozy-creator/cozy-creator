import { useEffect, useRef, useState } from "react"
import { Icon } from "../ui/Icon"

async function writeClipboardText(text: string): Promise<boolean> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text)
      return true
    } catch {
      // Fall through to execCommand fallback (e.g. non-secure context or restricted permissions).
    }
  }
  if (typeof document === "undefined") return false
  const area = document.createElement("textarea")
  area.value = text
  area.setAttribute("readonly", "")
  area.style.position = "fixed"
  area.style.top = "-9999px"
  area.style.left = "-9999px"
  document.body.appendChild(area)
  const prevSelection = document.getSelection()
  const savedRanges: Range[] = []
  if (prevSelection) {
    for (let i = 0; i < prevSelection.rangeCount; i++) {
      savedRanges.push(prevSelection.getRangeAt(i).cloneRange())
    }
  }
  area.select()
  let ok = false
  try {
    ok = document.execCommand("copy")
  } catch {
    ok = false
  }
  document.body.removeChild(area)
  if (prevSelection && savedRanges.length) {
    prevSelection.removeAllRanges()
    for (const range of savedRanges) prevSelection.addRange(range)
  }
  return ok
}

export interface CopyPromptButtonProps {
  text: string
  /** Accessible subject, e.g. "original prompt" or "enhanced prompt". */
  label?: string
  className?: string
}

/** Compact icon-only button that copies prompt text to the clipboard with brief checkmark feedback. */
export function CopyPromptButton({ text, label = "prompt", className = "" }: CopyPromptButtonProps) {
  // Derive `copied` from the copied text snapshot rather than resetting a boolean in `useEffect([text])`:
  // calling `setState` in a passive effect on every keystroke queues a `DefaultLane` update during
  // `SyncLane` `useSyncExternalStore` commits, hitting React's 50-update depth limit under rapid typing.
  const [copiedText, setCopiedText] = useState<string | null>(null)
  const timerRef = useRef<number | undefined>(undefined)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      if (timerRef.current !== undefined) {
        window.clearTimeout(timerRef.current)
        timerRef.current = undefined
      }
    }
  }, [])

  const copied = copiedText !== null && copiedText === text

  const onCopy = async (event: React.MouseEvent<HTMLButtonElement>) => {
    event.stopPropagation()
    const snapshot = text
    const ok = await writeClipboardText(snapshot)
    if (!ok || !mountedRef.current) return
    setCopiedText(snapshot)
    if (timerRef.current !== undefined) window.clearTimeout(timerRef.current)
    timerRef.current = window.setTimeout(() => {
      timerRef.current = undefined
      setCopiedText(null)
    }, 1500)
  }

  return (
    <button
      type="button"
      className={`prompt-copy-btn canvas-control ${copied ? "copied" : ""} ${className}`.trim()}
      data-copied={copied ? "true" : undefined}
      aria-label={copied ? `Copied ${label}` : `Copy ${label}`}
      title={copied ? "Copied!" : `Copy ${label}`}
      onMouseDown={(event) => event.preventDefault()}
      onClick={(event) => void onCopy(event)}
    >
      <Icon name={copied ? "check" : "copy"} />
    </button>
  )
}
