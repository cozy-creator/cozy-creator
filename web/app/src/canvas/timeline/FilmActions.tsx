import { type ReactNode, useEffect, useRef, useState, useSyncExternalStore } from "react"
import { createPortal } from "react-dom"
import type { Asset, ClipNow, MainFile } from "../../api/calcifer"
import { useConnection } from "../../app/Connection"
import { Icon } from "../../ui/Icon"
import type { CanvasStore } from "../CanvasStore"
import { useCanvasStore } from "../context"
import { CloseInPlace, useClosesInPlace } from "../RenderOnNew"
import { isRenderAsked } from "../state"
import { took } from "../text"
import { boxOf, plannedOf, standingFilm } from "./model"

/** Whether a shot is being made, or waits its turn. */
export function comesNow(store: CanvasStore, shot: string): boolean {
  const view = store.get(shot)
  return Boolean(view && (view.asset?.standing === "making" || view.ui.queued || view.ui.waiting || isRenderAsked(view)))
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
export function FilmActions({ name, asset, clips, film, settled, settings, slot }: { name: string; asset: Asset; clips: ClipNow[]; /** The one looked at, where that isn't the Timeline as it is now. */ film?: MainFile; /** All that was changed is in the project. */ settled: boolean; settings?: ReactNode; slot: HTMLElement }) {
  const store = useCanvasStore()
  const unmade = [...new Set(clips.filter((clip) => plannedOf(clip)).map(boxOf))]
  // Their boxes change while this one doesn't.
  const waits = useSyncExternalStore(store.sceneRevision.subscribe, () => unmade.map((shot) => `${shot} ${comesNow(store, shot)} ${store.get(shot)?.asset?.etag}`).join("\n"))
  const missing = unmade.filter((shot) => !comesNow(store, shot))
  const ms = useTime(missing, waits)
  const [open, setOpen] = useState(false)
  const panel = useRef<HTMLSpanElement>(null)
  useClosesInPlace(open, (element) => Boolean(panel.current?.contains(element)), () => setOpen(false))
  const left = unmade.map((shot) => (unmade.length > 3 ? undefined : shot)).filter(Boolean).join(unmade.length === 2 ? " and " : ", ") || `${unmade.length} shots`
  return createPortal(
    <span className="tl-film-actions canvas-control">
      {unmade.length > 0 && (
        <span className="render-time" title={ms === undefined ? undefined : "Typical time once they start, one after the other"}>
          {missing.length ? (missing.length === 1 ? "1 shot" : `${missing.length} shots`) : unmade.length === 1 ? "1 shot is being made" : `${unmade.length} shots are being made`}
          {ms !== undefined && `, ${took(ms)}`}
        </span>
      )}
      <span ref={panel} className="tl-export-at">
        <button type="button" className="tb" aria-expanded={open} disabled={!clips.some((clip) => !clip.missing)} onClick={() => setOpen(!open)}>
          <Icon name="download" />
          Export
        </button>
        {open && (
          <div className="tl-export" role="group" aria-label="Export">
            <header>
              <b>Export</b>
              <CloseInPlace onClose={() => setOpen(false)} />
            </header>
            {settings}
            {unmade.length > 0 && <p role="note" className="tl-lacks">{left} {unmade.length === 1 ? "isn't" : "aren't"} made yet. Without {unmade.length === 1 ? "it" : "them"} the film goes straight on to what follows.</p>}
            <Save name={name} asset={asset} film={film} settled={settled} label={unmade.length ? `Export without ${left}` : "Save the film"} />
          </div>
        )}
      </span>
      <button
        type="button"
        className="run canvas-control"
        disabled={!missing.length}
        title={missing.length === 1 ? `Makes ${missing[0]}` : missing.length ? "Makes every shot that isn't made yet" : unmade.length ? "They're being made" : clips.length ? "Every shot is made" : "There's no shot on the timeline yet"}
        // The rest of a double click is for whatever stands here by then.
        onClick={(event) => event.detail < 2 && missing.forEach((shot) => store.run(shot))}
      >
        <Icon name="play" />
        Render
      </button>
    </span>,
    slot,
  )
}

/** Saves the film as the timeline is now: at once if it's put together, else as soon as it is. */
function Save({ name, asset, film: looked, settled, label }: { name: string; asset: Asset; film?: MainFile; settled: boolean; label: string }) {
  const { client } = useConnection()
  const store = useCanvasStore()
  const [wanted, setWanted] = useState(false)
  const film = looked ?? (settled && asset.standing !== "making" ? standingFilm(asset) : undefined)
  const path = film?.path
  useEffect(() => {
    if (!wanted) return
    if (asset.failure) return setWanted(false)
    if (!path || !store.projectId) return
    setWanted(false)
    client.download(client.file(store.projectId, path), name)
  }, [wanted, path, asset.failure, client, store, name])
  return (
    <button
      type="button"
      className="run canvas-control"
      disabled={wanted}
      onClick={() => {
        setWanted(true)
        if (settled && !path && asset.standing !== "making") store.join(name)
      }}
    >
      <Icon name="download" />
      {wanted ? "Putting it together" : label}
    </button>
  )
}
