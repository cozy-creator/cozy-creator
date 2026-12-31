import { type KeyboardEvent, type PointerEvent, type ReactNode, type RefObject, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from "react"
import type { ClipNow, Tool } from "../../api/calcifer"
import { type AssetsView, loadAssetsView, saveAssetsView } from "../../app/view"
import { Icon } from "../../ui/Icon"
import { useSignal } from "../../ui/signal"
import type { CanvasStore } from "../CanvasStore"
import { carryOnMove } from "../carry"
import { useCanvasStore } from "../context"
import { fieldsOf, mainText } from "../controls"
import { Preview, Thumb, usePreview } from "../Media"
import { projectMediaCandidates } from "../mediaPicker"
import { nameKey, readable } from "../names"
import { onlyHere } from "../pageFiles"
import { shownOf, type Shown, valueIn } from "../shown"
import { clock } from "../text"
import { boxOf, filmMs } from "./model"

const GAP = 8
/** An asset's name under its picture. */
const NAME = 24
/** A picture is about this wide, however wide the panel is. */
const WIDE = 116
const [NARROWEST, WIDEST] = [240, 640]

export interface Held {
  name: string
  shown: Shown
  lasts?: number
  /** What it's found by: its name and the words it was made from. */
  words: string
  at: number
  x: number
  y: number
  used: number
}

/** What the project has to put on the Timeline `name`, each as its box shows it now. */
export function heldOf(store: CanvasStore, name: string, tools: Map<string, Tool>): Held[] {
  return projectMediaCandidates({
    names: store.takenBesides(name),
    kindOf: (one) => store.kindOf(one, name),
    fileOf: () => null,
  }).flatMap(({ mention }): Held[] => {
    const view = store.get(mention)
    const shown = view && shownOf(view)
    if (!view?.asset || !shown || shown.absent || (shown.field !== "video" && shown.field !== "image")) return []
    const said = mainText(fieldsOf(view.asset, tools))
    const words = [view.localName, said && valueIn(view, said.field), valueIn(view, "description")].filter((one) => typeof one === "string").join(" ")
    const pose = store.poseOf(view.localName)
    return [{
      name: view.localName,
      shown,
      lasts: view.asset.timeline ? filmMs(store, view.asset) : (shown.duration_ms ?? undefined),
      words: words.toLowerCase(),
      at: Math.max(0, ...(view.asset.prefixes ?? []).map((take) => take.created_at_ms ?? 0)),
      x: pose?.x ?? 0,
      y: pose?.y ?? 0,
      used: 0,
    }]
  })
}

/** Changes when any box besides `name` comes, goes, or has other words or another take. */
const stateOf = (store: CanvasStore, name: string) =>
  store
    .takenBesides(name)
    .map((one) => {
      const view = store.get(one)
      const shown = view && shownOf(view)
      return `${one} ${view?.asset?.etag} ${shown?.sha256} ${shown?.duration_ms}`
    })
    .join("\n")

const ORDERS: Record<AssetsView["order"], { said: string; by(a: Held, b: Held): number }> = {
  newest: { said: "Newest", by: (a, b) => b.at - a.at },
  name: { said: "Name", by: (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }) },
  canvas: { said: "As on the canvas", by: (a, b) => a.y - b.y || a.x - b.x },
}

/** Every word typed is in its name or its words, in any order. */
export function listed(all: Held[], typed: string, view: AssetsView): Held[] {
  const wanted = typed.toLowerCase().split(/\s+/).filter(Boolean)
  return all
    .filter((one) => !(one.shown.field === "video" ? view.noVideos : view.noPictures) && !(view.unused && one.used) && wanted.every((word) => one.words.includes(word)))
    .sort(ORDERS[view.order].by)
}

/** `pointed`: by a click, not by the keys. */
type Add = (name: string, pointed: boolean) => void

/** `cuts`: the film as it was cut before, on a tab of its own.
 *  `room`: folded, it keeps its width for now.
 *  What the project has for the Timeline `name`: dragged onto it, or put behind the selected clip by a click. Files from the computer come in here
 *  too, each a box of its own. */
export function AssetsPanel({ name, clips, cuts, open, room, toggle, panel, onKeyDown, onAdd, onNewShot }: { name: string; clips: ClipNow[]; cuts?: ReactNode; open: boolean; room: boolean; toggle(): void; panel: RefObject<HTMLElement | null>; onKeyDown(event: KeyboardEvent): void; onAdd: Add; onNewShot(): void }) {
  const store = useCanvasStore()
  const landed = useSignal(store.filesChanged)
  const state = useSyncExternalStore(store.sceneRevision.subscribe, () => (open ? stateOf(store, name) : ""))
  const tools = useSignal(store.tools)
  const [typed, setTyped] = useState("")
  const [onCuts, setOnCuts] = useState(false)
  const [view, setView] = useState(() => loadAssetsView(store.projectId))
  const files = useRef<HTMLInputElement>(null)
  // biome-ignore lint/correctness/useExhaustiveDependencies: `state` and `landed` say that boxes or their files changed
  const held = useMemo(() => (open ? heldOf(store, name, tools) : []), [open, store, name, tools, state, landed])
  const all = useMemo(() => {
    const uses = new Map<string, number>()
    for (const clip of clips) uses.set(nameKey(boxOf(clip)), (uses.get(nameKey(boxOf(clip))) ?? 0) + 1)
    return held.map((one) => ({ ...one, used: uses.get(nameKey(one.name)) ?? 0 }))
  }, [held, clips])
  const shown = useMemo(() => listed(all, typed, view), [all, typed, view])
  const change = (next: Partial<AssetsView>) => {
    setView({ ...view, ...next })
    saveAssetsView(store.projectId, { ...view, ...next })
  }
  // What stands beside it makes room by its width (timeline.css).
  useLayoutEffect(() => {
    const card = open || room ? panel.current?.parentElement : null
    card?.style.setProperty("--assets-w", `${view.width}px`)
    return () => void card?.style.removeProperty("--assets-w")
  }, [open, room, panel, view.width])
  const widen = (event: PointerEvent<HTMLElement>) => {
    const [from, was] = [event.clientX, panel.current?.offsetWidth ?? view.width]
    const handle = event.currentTarget
    handle.setPointerCapture(event.pointerId)
    let width = was
    handle.onpointermove = (moved) => setView((now) => ({ ...now, width: (width = Math.max(NARROWEST, Math.min(WIDEST, was + from - moved.clientX))) }))
    handle.onpointerup = handle.onpointercancel = () => {
      handle.onpointermove = handle.onpointerup = handle.onpointercancel = null
      change({ width })
    }
  }
  if (!open)
    return (
      <div ref={panel as RefObject<HTMLDivElement | null>} className="tl-assets folded canvas-control" style={room ? { width: view.width } : undefined} onKeyDown={onKeyDown}>
        <button type="button" className="tb" aria-expanded={false} aria-label="Assets" title="Assets" onClick={toggle}>
          <Icon name="picture" />
        </button>
      </div>
    )
  const kind = (said: string, off: "noVideos" | "noPictures") => (
    <button type="button" className="tl-kind" aria-pressed={!view[off]} onClick={() => change({ [off]: !view[off] })}>
      {said}
    </button>
  )
  return (
    <section ref={panel} className="tl-assets canvas-control" aria-label="Assets" style={{ width: view.width }} onKeyDown={onKeyDown}>
      <header>
        {cuts ? (
          <span className="segments" role="tablist" aria-label="Assets or cuts">
            {["Assets", "Cuts"].map((said, at) => (
              <button key={said} type="button" role="tab" aria-selected={onCuts === Boolean(at)} title={at ? "The film as it was cut before" : undefined} className={`seg canvas-control ${onCuts === Boolean(at) ? "on" : ""}`} onClick={() => setOnCuts(Boolean(at))}>
                {said}
              </button>
            ))}
          </span>
        ) : (
          <b>Assets</b>
        )}
        <button type="button" className="tb" aria-expanded aria-label="Hide assets" title="Hide" onClick={toggle}>
          <Icon name="forward" />
        </button>
      </header>
      {cuts && onCuts ? (
        <div className="tl-cuts">{cuts}</div>
      ) : (
        <>
          <div className="tl-new">
            <button type="button" onClick={onNewShot}>
              <Icon name="plus" />
              New shot
            </button>
            <button type="button" onClick={() => files.current?.click()}>
              <Icon name="upload" />
              Files
            </button>
            <input
              ref={files}
              type="file"
              accept="video/*,image/*"
              multiple
              hidden
              aria-label="Files from this computer"
              onChange={(event) => {
                store.ports.placeFiles([...(event.target.files ?? [])], {}, name)
                event.target.value = ""
              }}
            />
          </div>
          <div className="tl-find">
            <input className="field" type="search" aria-label="Search assets" placeholder="Search" value={typed} onChange={(event) => setTyped(event.target.value)} />
            <select aria-label="Sort assets" value={view.order} onChange={(event) => change({ order: event.target.value as AssetsView["order"] })}>
              {Object.entries(ORDERS).map(([order, { said }]) => (
                <option key={order} value={order}>
                  {said}
                </option>
              ))}
            </select>
          </div>
          <div className="tl-kinds">
            {kind("Videos", "noVideos")}
            {kind("Pictures", "noPictures")}
            <button type="button" className="tl-kind" aria-pressed={view.unused} onClick={() => change({ unused: !view.unused })}>
              Not used
            </button>
          </div>
          <List shown={shown} onAdd={onAdd} none={all.length ? "Nothing found" : "Nothing here yet"} />
        </>
      )}
      <i className="tl-widen" onPointerDown={widen} />
    </section>
  )
}

/** Only the rows in view are drawn, so only their pictures are asked for. */
function List({ shown, onAdd, none }: { shown: Held[]; onAdd: Add; none: string }) {
  const box = useRef<HTMLDivElement>(null)
  const [seen, setSeen] = useState({ top: 0, width: 0, height: 0 })
  useLayoutEffect(() => {
    const held = box.current
    if (!held) return
    const measure = () => setSeen({ top: held.scrollTop, width: held.clientWidth, height: held.clientHeight })
    measure()
    const watch = new ResizeObserver(measure)
    watch.observe(held)
    held.addEventListener("scroll", measure, { passive: true })
    return () => {
      watch.disconnect()
      held.removeEventListener("scroll", measure)
    }
  }, [])
  const across = Math.max(1, Math.floor((seen.width + GAP) / (WIDE + GAP)))
  const width = (seen.width - GAP * (across - 1)) / across
  const row = (width * 9) / 16 + NAME + GAP
  const from = Math.max(0, Math.floor(seen.top / row) - 1) * across
  const to = seen.width ? (Math.ceil((seen.top + seen.height) / row) + 1) * across : 0
  return (
    <div ref={box} className="tl-assets-list">
      {!shown.length && <p className="muted">{none}</p>}
      <div style={{ position: "relative", height: seen.width ? Math.ceil(shown.length / across) * row : 0 }}>
        {shown.slice(from, to).map((one, n) => {
          const at = from + n
          return <One key={one.name} {...one} onAdd={onAdd} style={{ width, transform: `translate(${(at % across) * (width + GAP)}px, ${Math.floor(at / across) * row}px)` }} />
        })}
      </div>
    </div>
  )
}

function One({ name, shown, lasts, used, onAdd, style }: Held & { onAdd: Add; style: { width: number; transform: string } }) {
  const { on, hover } = usePreview(shown.field === "video" && !onlyHere(shown.sha256))
  return (
    <button type="button" className="tl-one" data-name={name} title={name} style={style} onPointerDownCapture={(event) => carryOnMove(event.nativeEvent, { name }, event.currentTarget)} onClick={(event) => onAdd(name, event.detail > 0)}>
      <span className="tl-one-picture" {...hover}>
        <Thumb sha256={shown.sha256} cardWidth={128} />
        {on && <Preview sha256={shown.sha256} />}
        {used > 0 && <span className="tl-used" title={`On the timeline ${used === 1 ? "once" : `${used} times`}`}>{used}×</span>}
        {lasts ? <span className="tl-lasts">{clock(lasts)}</span> : null}
      </span>
      <span className="tl-one-name">{readable(name)}</span>
    </button>
  )
}
