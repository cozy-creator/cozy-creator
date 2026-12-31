import { m } from "framer-motion"
import { type MouseEvent, type ReactNode, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { POPOVER_TRANSITION } from "./motion"

/** A right click's menu at the pointer, over everything: a click off it or Esc shuts it. The keys go to its first item, the arrows,
 *  Home and End move between its items, and shut, it gives the keys back to what had them when it opened (cl-1052). */
export function Menu({ x, y, label, close, children }: { x: number; y: number; label: string; close: () => void; children: ReactNode }) {
  const shell = useRef<HTMLDivElement>(null)
  const items = () => [...(shell.current?.querySelectorAll<HTMLElement>("[role=menuitem]:not(:disabled)") ?? [])]
  useEffect(() => {
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null
    items()[0]?.focus({ preventScroll: true })
    // Shut, the keys go back where they were, unless something else has taken them meanwhile (an item that opens a field, a click elsewhere).
    return () => {
      if ((!document.activeElement || document.activeElement === document.body) && opener?.isConnected) opener.focus({ preventScroll: true })
    }
  }, [])
  useEffect(() => {
    const away = (event: Event) => {
      if (!shell.current?.contains(event.target as globalThis.Node)) close()
    }
    const key = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault()
        return close()
      }
      if (!shell.current?.contains(document.activeElement)) return
      const rows = items(), at = rows.indexOf(document.activeElement as HTMLElement)
      const to = ({ ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: rows.length - 1 } as Record<string, number>)[event.key]
      if (to === undefined || !rows.length) return
      event.preventDefault()
      rows[(to + rows.length) % rows.length].focus({ preventScroll: true })
    }
    window.addEventListener("pointerdown", away)
    // Before what's under it hears the key: Esc shuts the menu alone, not Focus too.
    window.addEventListener("keydown", key, true)
    return () => {
      window.removeEventListener("pointerdown", away)
      window.removeEventListener("keydown", key, true)
    }
  }, [close])
  // At the pointer, and moved only as far as it needs to be whole, also when a longer line comes into it later.
  const [{ left, top }, setAt] = useState({ left: x, top: y })
  useLayoutEffect(() => {
    const held = shell.current!
    const fit = () => setAt({ left: Math.max(8, Math.min(x, window.innerWidth - held.offsetWidth - 8)), top: Math.max(8, Math.min(y, window.innerHeight - held.offsetHeight - 8)) })
    fit()
    const grows = new ResizeObserver(fit)
    grows.observe(held)
    return () => grows.disconnect()
  }, [x, y])
  return createPortal(
    <m.div
      ref={shell}
      className="asset-menu"
      role="menu"
      aria-label={label}
      // Opened by a key that some systems answer as it's let go: its own menu is there by then.
      onContextMenu={(event) => {
        event.preventDefault()
        event.stopPropagation()
      }}
      initial={{ opacity: 0, y: -4, scale: 0.96 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={POPOVER_TRANSITION}
      style={{ left, top, transformOrigin: "top left" }}
    >
      {children}
    </m.div>,
    document.body,
  )
}

/** Where a right click opened a menu held here, if one is open. */
export function useMenuAt() {
  const [at, setAt] = useState<{ x: number; y: number } | null>(null)
  const open = (event: MouseEvent) => {
    event.preventDefault()
    event.stopPropagation()
    setAt({ x: event.clientX, y: event.clientY })
  }
  const close = useCallback(() => setAt(null), [])
  return { at, open, close }
}
