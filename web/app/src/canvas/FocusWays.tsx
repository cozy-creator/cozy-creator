import { useLocation } from "react-router-dom"
import { trail } from "../app/trail"
import { Icon } from "../ui/Icon"
import { useSignal } from "../ui/signal"
import { useCanvasStore } from "./context"
import "./FocusWays.css"

export interface Ways {
  before: () => { by: number; name?: string } | null
  goBack: () => void
}

/** Out of a box in Focus: back to the view it was opened from, or up to the canvas. */
export function FocusWays({ before, goBack, onClose }: Ways & { onClose: () => void }) {
  const store = useCanvasStore()
  useLocation()
  useSignal(trail)
  useSignal(store.names)
  const from = before()?.name
  const back = `Back to ${from ?? "the canvas"}`
  return (
    <div className="focus-ways tb" role="group" aria-label="Leave this box">
      <button type="button" aria-label={back} title={back} onClick={goBack}><Icon name="left" /></button>
      <button type="button" aria-label="Up to the canvas" title="Up to the canvas (Esc)" onClick={onClose}><Icon name="canvas" />Canvas</button>
    </div>
  )
}
