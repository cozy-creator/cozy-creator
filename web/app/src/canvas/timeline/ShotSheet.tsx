import { useSyncExternalStore } from "react"
import type { ClipNow } from "../../api/calcifer"
import { Icon } from "../../ui/Icon"
import { useSignal } from "../../ui/signal"
import type { CanvasStore } from "../CanvasStore"
import { useCanvasStore, useElement } from "../context"
import { fieldsOf, mainText } from "../controls"
import { ControlRow } from "../AssetEdit"
import { Thumb } from "../media/Thumb"
import { readable } from "../names"
import { rolePrefixOf } from "../ranges"
import { RenderTime } from "../RenderTime"
import { shownOf, valueIn } from "../shown"
import { Status } from "../card/FocusFooter"
import { isRenderAsked } from "../state"
import { mentionsIn } from "../text"
import { versionIn } from "../versions"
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

/** The picture a shot begins on, as its words name it (`<first-frame:Pier>`) or its box's own field does: that box's, and its file. */
export function beginsOn(store: CanvasStore, shot: string): { sha256: string; aspect: number } | undefined {
  const own = valueIn(store.get(shot), "first_frame")
  const first = mentionsIn(wordsOf(store, shot)).find((mention) => /^first[-_]frame:$/i.test(rolePrefixOf(mention))) ?? (typeof own === "string" ? mentionsIn(own)[0] : undefined)
  const of = first && store.mentionOf(first, shot)
  const box = of ? store.get(of.name) : undefined
  if (!of || of.gone || !box?.asset) return undefined
  const picture = of.number === undefined ? shownOf(box, true) : versionIn(box.asset, of.number)?.main
  return picture?.field === "image" && picture.sha256 ? { sha256: picture.sha256, aspect: picture.width && picture.height ? picture.width / picture.height : 16 / 9 } : undefined
}

/** On the track: its words as they're written, behind the picture it begins on, if they name one. */
export function PlannedWords({ clip }: { clip: ClipNow }) {
  const store = useCanvasStore()
  const shot = boxOf(clip)
  useElement(shot)
  useSignal(store.tools)
  // The picture is another box's, which changes by itself.
  const first = useSyncExternalStore(store.sceneRevision.subscribe, () => { const on = beginsOn(store, shot); return on && `${on.sha256} ${on.aspect}` })
  const [sha256, aspect] = first?.split(" ") ?? []
  return (
    <>
      {sha256 && <span className="tl-begins" title="It begins on this picture" style={{ aspectRatio: aspect }}><Thumb sha256={sha256} cardWidth={128} pulse /></span>}
      <span className="tl-planned-words">{wordsOf(store, shot)}</span>
    </>
  )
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
