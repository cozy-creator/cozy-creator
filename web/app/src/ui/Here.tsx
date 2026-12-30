import { useEffect, useLayoutEffect, useRef } from "react"
import { CopyError } from "./CopyError"
import { answer, type Answer } from "./here"
import { Icon } from "./Icon"
import { useSignal } from "./signal"
import "./Here.css"

const EDGE = 8

/** Why what was just done can't be, beside where it was done. */
export function Here({ project }: { project: string | null }) {
  const said = useSignal(answer)
  return said && (!said.project || said.project === project) ? <Said key={said.id} said={said} /> : null
}

function Said({ said }: { said: Answer }) {
  const own = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    let frame = 0
    const place = () => {
      const box = own.current
      if (!box) return
      const at = said.rect()
      const below = at.bottom + EDGE + box.offsetHeight <= innerHeight - EDGE
      const left = Math.min(Math.max(EDGE, at.left), innerWidth - box.offsetWidth - EDGE)
      const top = Math.min(Math.max(EDGE, below ? at.bottom + EDGE : at.top - EDGE - box.offsetHeight), innerHeight - box.offsetHeight - EDGE)
      box.style.translate = `${Math.round(left)}px ${Math.round(top)}px`
      frame = requestAnimationFrame(place)
    }
    place()
    return () => cancelAnimationFrame(frame)
  }, [said])
  useEffect(() => {
    const shut = () => answer.set(null)
    const press = (event: Event) => {
      if (!said.stays && event.target instanceof Node && !own.current?.contains(event.target)) shut()
    }
    const key = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return
      event.preventDefault()
      event.stopPropagation()
      shut()
    }
    window.addEventListener("pointerdown", press, true)
    window.addEventListener("keydown", key, true)
    return () => {
      window.removeEventListener("pointerdown", press, true)
      window.removeEventListener("keydown", key, true)
    }
  }, [said])
  return (
    <div ref={own} className="said-here" role="alert">
      <p>
        {said.words}
        {said.remedy && <span className="muted"> {said.remedy}</span>}
      </p>
      {said.copy && <CopyError text={said.copy} />}
      <button type="button" className="iconb" aria-label="Close" title="Close" onClick={() => answer.set(null)}>
        <Icon name="close" />
      </button>
    </div>
  )
}
