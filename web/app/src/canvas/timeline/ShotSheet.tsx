import type { ClipNow } from "../../api/calcifer"
import { Icon } from "../../ui/Icon"
import { useSignal } from "../../ui/signal"
import type { CanvasStore } from "../CanvasStore"
import { useCanvasStore, useElement } from "../context"
import { fieldsOf, mainText } from "../controls"
import { ControlRow } from "../AssetEdit"
import { readable } from "../names"
import { RenderTime } from "../RenderTime"
import { valueIn } from "../shown"
import { Status } from "../card/FocusFooter"
import { isRenderAsked } from "../state"
import { boxOf } from "./model"

/** What a shot is asked for, as its box says it. */
function wordsOf(store: CanvasStore, shot: string): string {
  const view = store.get(shot)
  const field = view?.asset && mainText(fieldsOf(view.asset, store.tools.get()))
  const said = field ? valueIn(view, field.field) : undefined
  return typeof said === "string" ? said.trim() : ""
}

/** How a shot that has no take yet stands: it's being made or in line, it waits for its person (no machine, no room, a question), it has no
 *  words, or it can be rendered. */
export function shotIs(store: CanvasStore, shot: string): "making" | "waiting" | "wordless" | "ready" {
  const view = store.get(shot)
  if (view?.ui.waiting || view?.ui.noMachine || view?.ui.noRoom || view?.ui.asks) return "waiting"
  if (view && (view.asset?.standing === "making" || view.ui.queued || isRenderAsked(view))) return "making"
  return wordsOf(store, shot) ? "ready" : "wordless"
}

/** On the track, as they're written. */
export function PlannedWords({ clip }: { clip: ClipNow }) {
  const store = useCanvasStore()
  useElement(boxOf(clip))
  useSignal(store.tools)
  return <span className="tl-planned-words">{wordsOf(store, boxOf(clip))}</span>
}

/** In the film's place while the playhead is on a shot that isn't made yet: its words, written right here as in its own box, and its Render. */
export function ShotSheet({ clip }: { clip: ClipNow }) {
  const store = useCanvasStore()
  const tools = useSignal(store.tools)
  const shot = boxOf(clip)
  const view = useElement(shot)
  if (!view?.asset) return null
  const field = mainText(fieldsOf(view.asset, tools))
  const is = shotIs(store, shot)
  const words = wordsOf(store, boxOf(clip))
  return (
    <section className="tl-sheet canvas-control" aria-label={`${view.localName} isn't made yet`} onClick={(event) => event.stopPropagation()}>
      <header>
        <b title={view.localName}>{readable(view.localName)}</b>
        {is === "making" ? <span className="muted">Being made</span> : is !== "waiting" && words && <RenderTime name={view.localName} view={view} />}
        {is !== "making" && is !== "waiting" && (
          <button type="button" className="run canvas-control" disabled={!words} title={words ? undefined : "Say what's to be seen first"} onClick={(event) => event.detail < 2 && store.run(view.localName)}>
            <Icon name="play" />
            Render this shot
          </button>
        )}
      </header>
      {/* What it waits for, and the ways on, as in its own box. */}
      {is === "waiting" && <div className="tl-waits"><Status name={view.localName} view={view} /></div>}
      {field && is !== "making" && is !== "waiting" ? <ControlRow key={view.id} name={view.localName} field={field} view={view} focus={false} named={false} framed /> : <p>{words}</p>}
    </section>
  )
}
