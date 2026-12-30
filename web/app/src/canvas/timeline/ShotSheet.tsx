import type { ClipNow } from "../../api/calcifer"
import { Icon } from "../../ui/Icon"
import { useSignal } from "../../ui/signal"
import type { CanvasStore } from "../CanvasStore"
import { useCanvasStore, useElement } from "../context"
import { fieldsOf, mainText } from "../controls"
import { ControlRow } from "../AssetEdit"
import { RenderTime } from "../RenderTime"
import { valueIn } from "../shown"
import { comesNow } from "./FilmActions"
import { boxOf } from "./model"

/** What a shot is asked for, as its box says it. */
function wordsOf(store: CanvasStore, clip: ClipNow): string {
  const view = store.get(boxOf(clip))
  const field = view?.asset && mainText(fieldsOf(view.asset, store.tools.get()))
  const said = field ? valueIn(view, field.field) : undefined
  return typeof said === "string" ? said.trim() : ""
}

/** On the track, as they're written. */
export function PlannedWords({ clip }: { clip: ClipNow }) {
  const store = useCanvasStore()
  useElement(boxOf(clip))
  useSignal(store.tools)
  return <span className="tl-planned-words">{wordsOf(store, clip)}</span>
}

/** In the film's place while the playhead is on a shot that isn't made yet: its words, written right here as in its own box, and its Render. */
export function ShotSheet({ clip }: { clip: ClipNow }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const shot = boxOf(clip)
  const view = useElement(shot)
  if (!view?.asset) return null
  const field = mainText(fieldsOf(view.asset, tools))
  const comes = comesNow(store, shot)
  const words = wordsOf(store, clip)
  return (
    <section className="tl-sheet canvas-control" aria-label={`${view.localName} isn't made yet`} onClick={(event) => event.stopPropagation()}>
      <header>
        <b>{view.localName}</b>
        {comes ? <span className="muted">Being made</span> : words && <RenderTime name={view.localName} view={view} />}
        {!comes && (
          <button type="button" className="run canvas-control" disabled={!words} title={words ? undefined : "Say what's to be seen first"} onClick={(event) => event.detail < 2 && store.run(view.localName)}>
            <Icon name="play" />
            Render this shot
          </button>
        )}
      </header>
      {field && !comes ? <ControlRow key={view.id} name={view.localName} field={field} view={view} focus={false} named={false} framed /> : <p>{words}</p>}
    </section>
  )
}
