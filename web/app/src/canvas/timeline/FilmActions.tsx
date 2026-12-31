import { type ReactNode, useEffect, useRef, useState, useSyncExternalStore } from "react"
import { createPortal } from "react-dom"
import type { Asset, ClipNow, VersionPrefix } from "../../api/calcifer"
import { useConnection } from "../../app/Connection"
import { Icon } from "../../ui/Icon"
import { useSignal } from "../../ui/signal"
import { useCanvasStore } from "../context"
import { CloseInPlace, useClosesInPlace } from "../RenderOnNew"
import { whyFailed } from "../shown"
import { took } from "../text"
import { exportFilm, exports } from "./exportFilm"
import { boxOf, filmOf, GONE, leftOut, lookOf, UNMADE } from "./model"
import { shotIs } from "./ShotSheet"

const many = (names: string[], what: string) => (names.length > 3 ? `${names.length} ${what}` : names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : (names[0] ?? ""))
const are = (names: string[], one: string, more: string) => (names.length === 1 ? one : more)

/** What a film goes without, a sentence for each reason. */
export function lacks(clips: ClipNow[]): string[] {
  const why = new Map<string, Set<string>>()
  for (const clip of clips) if (clip.missing) why.set(clip.missing, (why.get(clip.missing) ?? new Set()).add(boxOf(clip)))
  return [...why].map(([missing, boxes]) => {
    const names = [...boxes]
    const said = many(names, "clips")
    if (missing === UNMADE) return `${said} ${are(names, "isn't", "aren't")} made yet.`
    if (missing === GONE) return `${said} ${are(names, "isn't", "aren't")} in the project any more.`
    return `${said} ${are(names, "is", "are")} ${missing}.`
  })
}

/** How long making `shots` takes, one after the other, where each would go now. */
function useTime(shots: string[], of: string): number | undefined {
  const { client } = useConnection()
  const store = useCanvasStore()
  const [found, setFound] = useState<{ of: string; ms: number }>()
  // biome-ignore lint/correctness/useExhaustiveDependencies: `of` is the shots, which are under way and all that's written in them
  useEffect(() => {
    if (!store.projectId || !shots.length) return
    let over = false
    void client.fit(store.projectId, shots.map((shot) => store.get(shot)?.serverName ?? shot)).then(
      ({ estimates }) => !over && setFound({ of, ms: estimates?.length === shots.length ? estimates.reduce((sum, one) => sum + (one.run_ms ?? Number.NaN), 0) : Number.NaN }),
      () => {},
    )
    return () => {
      over = true
    }
  }, [client, store, of])
  return found?.of === of && Number.isFinite(found.ms) ? found.ms : undefined
}

/** At the top right of a Timeline: Render makes the shots that aren't made yet, Export puts the film together and saves it. */
export function FilmActions({ name, asset, clips, film: looked, settled, settings, slot, onShow }: { name: string; asset: Asset; clips: ClipNow[]; /** The one looked at, where that isn't the Timeline as it is now. */ film?: VersionPrefix; /** All that was changed is in the project. */ settled: boolean; settings?: ReactNode; slot: HTMLElement; /** Shows this shot in the film's place. */ onShow: (shot: string) => void }) {
  const store = useCanvasStore()
  const { client } = useConnection()
  const unmade = [...new Set(clips.filter((clip) => clip.missing === UNMADE).map(boxOf))]
  // Their boxes change while this one doesn't.
  const now = useSyncExternalStore(store.sceneRevision.subscribe, () => unmade.map((shot) => `${shot} ${shotIs(store, shot)} ${store.get(shot)?.asset?.etag}`).join("\n"))
  const of = (is: ReturnType<typeof shotIs>) => unmade.filter((shot) => shotIs(store, shot) === is)
  const [ready, waiting, wordless, making] = [of("ready"), of("waiting"), of("wordless"), of("making")]
  const ms = useTime(ready, now)
  const [open, setOpen] = useState(false)
  const panel = useRef<HTMLSpanElement>(null)
  useClosesInPlace(open, (element) => Boolean(panel.current?.contains(element)), () => setOpen(false))
  const goes = useSignal(exports).has(store.idOf(name)!)
  const view = store.get(name)
  const why = view && whyFailed(view)
  const look = settled ? lookOf(asset.timeline) : undefined
  const stands = look === undefined ? undefined : filmOf(asset, look)
  // One that's elsewhere is put together here. An older cut can't be: that's said.
  const film = looked ?? (stands?.main.absent ? undefined : stands)
  const without = lacks(clips)
  const unread = leftOut(film, asset)
  const left = [...new Set(clips.filter((clip) => clip.missing).map(boxOf))]
  const shots = (count: number) => (count === 1 ? "1 shot" : `${count} shots`)
  return createPortal(
    <span className="tl-film-actions canvas-control">
      {waiting.length > 0 && (
        <button type="button" className="act canvas-control" title={`Shows what ${waiting[0]} waits for`} onClick={() => onShow(waiting[0])}>
          {shots(waiting.length)} {are(waiting, "waits", "wait")}
        </button>
      )}
      {ready.length > 0 ? (
        <span className="render-time" title={ms === undefined ? undefined : "Typical time once they start, one after the other"}>
          {shots(ready.length)}
          {ms !== undefined && `, ${took(ms)}`}
        </span>
      ) : (
        making.length > 0 && !waiting.length && <span className="render-time">{shots(making.length)} {are(making, "is", "are")} being made</span>
      )}
      <span ref={panel} className="tl-export-at">
        <button type="button" className="tb" aria-expanded={open} disabled={!clips.some((clip) => !clip.missing)} onClick={() => setOpen(!open)}>
          <Icon name="download" />
          {goes ? "Exporting" : "Export"}
        </button>
        {open && (
          <div className="tl-export" role="group" aria-label="Export">
            <header>
              <b>Export</b>
              <CloseInPlace onClose={() => setOpen(false)} />
            </header>
            {settings}
            {without.length > 0 && <p role="note" className="tl-lacks">{without.join(" ")} Without {are(left, "it", "them")} the film goes straight on to what follows.</p>}
            {unread.length > 0 && <p role="note" className="tl-lacks">{unread.join(". ")}.</p>}
            <button type="button" className="run canvas-control" disabled={goes} onClick={() => void exportFilm(store, client, name, { film, look })}>
              <Icon name="download" />
              {goes ? "Putting it together" : left.length ? `Export without ${many(left, "clips")}` : "Save the film"}
            </button>
            {why && !goes && <p role="alert" className="tl-lacks">The film wasn't put together: {why.message}</p>}
            {goes && <p className="muted">It's saved as soon as it's there, also with this shut.</p>}
          </div>
        )}
      </span>
      <button
        type="button"
        className="run canvas-control"
        disabled={!ready.length}
        title={
          ready.length === 1 ? `Makes ${ready[0]}`
            : ready.length ? "Makes every shot that isn't made yet"
            : waiting.length ? `${many(waiting, "shots")} ${are(waiting, "waits", "wait")} already`
            : wordless.length ? `Say what's to be seen in ${many(wordless, "shots")} first`
            : making.length ? "They're being made"
            : clips.length ? "Every shot is made" : "There's no shot on the timeline yet"
        }
        // The rest of a double click is for whatever stands here by then.
        onClick={(event) => event.detail < 2 && ready.forEach((shot) => store.run(shot))}
      >
        <Icon name="play" />
        Render all
      </button>
    </span>,
    slot,
  )
}
