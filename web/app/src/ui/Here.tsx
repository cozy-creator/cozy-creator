import { useEffect, useLayoutEffect, useRef } from "react"
import { CopyError } from "./CopyError"
import { Icon } from "./Icon"
import { type Answer, answers, closeAnswers } from "./inPlace"
import { useSignal } from "./signal"
import "./Here.css"

const EDGE = 8

/** Why what was done can't be, each beside where it was done. */
export function Here({ project }: { project: string | null }) {
  const said = useSignal(answers).filter((answer) => !answer.project || answer.project === project)
  const own = useRef<HTMLDivElement>(null)
  const places = [...new Set(said.map(({ at }) => at))].map((at) => said.filter((answer) => answer.at === at))
  const now = useRef(places)
  now.current = places
  const some = places.length > 0
  useLayoutEffect(() => {
    if (!some) return
    let frame = 0
    const place = () => {
      let under = 0
      ;[...(own.current?.children ?? [])].forEach((child, i) => {
        const [box, held] = [child as HTMLElement, now.current[i]]
        if (!held) return
        const at = held[0].rect()
        const below = at.bottom + EDGE + box.offsetHeight <= innerHeight - EDGE
        const left = Math.min(Math.max(EDGE, at.left), innerWidth - box.offsetWidth - EDGE)
        const top = Math.min(Math.max(EDGE, below ? at.bottom + EDGE : at.top - EDGE - box.offsetHeight), innerHeight - box.offsetHeight - EDGE)
        box.style.translate = `${Math.round(left)}px ${Math.round(top)}px`
        box.style.zIndex = String(++under)
      })
      frame = requestAnimationFrame(place)
    }
    place()
    return () => cancelAnimationFrame(frame)
  }, [some])
  useEffect(() => {
    if (!some) return
    const press = (event: Event) => {
      if (event.target instanceof Node && !own.current?.contains(event.target)) closeAnswers((answer) => !answer.stays)
    }
    // The newest first, before what's under it hears the key.
    const key = (event: KeyboardEvent) => {
      const newest = now.current.flat().filter(({ holds }) => !holds).sort((a, b) => a.id - b.id).at(-1)?.at
      if (event.key !== "Escape" || newest === undefined) return
      event.preventDefault()
      event.stopPropagation()
      closeAnswers((answer) => !answer.holds && answer.at === newest && now.current.some((held) => held.includes(answer)))
    }
    window.addEventListener("pointerdown", press, true)
    window.addEventListener("keydown", key, true)
    return () => {
      window.removeEventListener("pointerdown", press, true)
      window.removeEventListener("keydown", key, true)
    }
  }, [some])
  return (
    <div ref={own}>
      {places.map((held) => (
        <div key={held[0].at} className="said-here" role="alert">
          {held.map((answer) => <Line key={answer.id} answer={answer} />)}
        </div>
      ))}
    </div>
  )
}

function Line({ answer: { id, words, remedy, copy } }: { answer: Answer }) {
  return (
    <div className="said-line">
      <p>
        {words}
        {remedy && <span className="muted"> {remedy}</span>}
      </p>
      {copy && <CopyError text={copy} />}
      <button type="button" className="iconb" aria-label="Close" title="Close" onClick={() => closeAnswers((answer) => answer.id === id)}>
        <Icon name="close" />
      </button>
    </div>
  )
}
