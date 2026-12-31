import { useEffect, useRef, useState } from "react"
import { useSignal } from "../../ui/signal"
import { loadViewport } from "../../app/view"
import type { Board } from "../board/Board"
import type { Viewport } from "../board/Camera"
import type { CanvasStore } from "../CanvasStore"
import type { Box } from "../graph"
import { asideOf } from "../room"
import { focusMs } from "./useFocusCameraController"

/** Moves the canvas's boxes out from under a card, and back, unless somebody has moved the canvas since. */
export class Aside {
  private moved: { to: Viewport; by: number } | null = null

  constructor(private readonly board: Pick<Board, "getNodes" | "getRect" | "getDestination" | "setViewport">) {}

  /** From under `card`, on the screen. */
  out(card: Box) {
    const now = this.board.getDestination()
    const rect = this.board.getRect()
    const by = asideOf(this.board.getNodes().map(({ bounds }) => ({
      x: bounds.x * now.zoom + now.x + (rect?.left ?? 0), y: bounds.y * now.zoom + now.y + (rect?.top ?? 0),
      w: bounds.w * now.zoom, h: bounds.h * now.zoom,
    })), card)
    this.moved = by > 0 ? this.go(now, by) : null
  }

  back() {
    const { moved } = this
    this.moved = null
    const now = this.board.getDestination()
    if (moved && moved.to.x === now.x && moved.to.y === now.y && moved.to.zoom === now.zoom) this.go(now, -moved.by)
  }

  private go(from: Viewport, by: number) {
    void this.board.setViewport({ ...from, x: from.x + by }, { duration: focusMs() })
    const to = this.board.getDestination()
    return { to, by: to.x - from.x }
  }
}

const from = (aside: Aside) => {
  const card = document.querySelector<HTMLElement>(".assistant")
  const inside = card?.querySelector<HTMLElement>(".assistant-inside")
  if (!card || !inside || innerWidth < 760) return
  const at = card.getBoundingClientRect()
  aside.out({ x: at.left, y: at.top, w: at.width, h: inside.offsetHeight })
}

/** The canvas's boxes move out from under the assistant's chat as it opens over them, and back as it shuts. Opened in Focus, once Focus is left;
 *  open from the start, the first time the project is looked at: as soon as its boxes are there, `settled`. */
export function useBoardAside(store: CanvasStore, board: Board, homing: boolean, settled: boolean) {
  const open = useSignal(store.assistantOpen)
  const focused = useSignal(store.focusedName)
  const [aside] = useState(() => new Aside(board))
  /** Whether it was open as the boxes last moved for it. None: nobody has looked at them yet. */
  const was = useRef(loadViewport(store.projectId) ? open : undefined)
  useEffect(() => {
    if (focused || homing || was.current === open) return
    if (!open) {
      was.current = false
      return aside.back()
    }
    if (was.current === undefined && !settled) return
    was.current = true
    from(aside)
  }, [store, aside, open, focused, homing, settled])
  // Pulled wider or narrower, they stand beside it again once that's over, or once Focus is left.
  const width = useSignal(store.chatWidth)
  const wide = useRef(width)
  useEffect(() => {
    if (wide.current === width || focused || homing) return
    if (!was.current) return void (wide.current = width)
    const over = setTimeout(() => {
      wide.current = width
      aside.back()
      from(aside)
    }, 250)
    return () => clearTimeout(over)
  }, [aside, width, focused, homing])
}
