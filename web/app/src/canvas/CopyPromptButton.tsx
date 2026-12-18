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
  const [copied, setCopied] = useState(false)
  const timerRef = useRef<number | undefined>(undefined)

  useEffect(() => {
    return () => {
      if (timerRef.current !== undefined) window.clearTimeout(timerRef.current)
    }
  }, [])

  useEffect(() => {
    setCopied(false)
  }, [text])

  const onCopy = async (event: React.MouseEvent<HTMLButtonElement>) => {
    event.stopPropagation()
    const ok = await writeClipboardText(text)
    if (!ok) return
    setCopied(true)
    if (timerRef.current !== undefined) window.clearTimeout(timerRef.current)
    timerRef.current = window.setTimeout(() => {
      timerRef.current = undefined
      setCopied(false)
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
